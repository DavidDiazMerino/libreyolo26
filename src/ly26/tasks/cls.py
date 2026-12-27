"""Image classification: the LibreYOLO26 backbone with a small head.

It does not depend on `ly26.core`.

License: Apache-2.0 (see LICENSE and NOTICE).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
import timm


@dataclass(frozen=True)
class ClsModelSpec:
    name: str
    backbone_name: str
    head_dim: int = 0            # 0 = direct GAP -> Linear(C, num_classes)
    fast_stem: bool = False
    fast_stem_mid_ch: int = 24
    backbone_trim_s2: int = 0
    drop_rate: float = 0.0
    drop_path_rate: float = 0.0


# Canonical 6-rung LibreYOLO26-Cls ladder (N / S / M / L / XL / 2XL)
CLS_LADDER_SPECS: Dict[str, ClsModelSpec] = {
    "n": ClsModelSpec(
        name="libreyolo26n-cls",
        backbone_name="hgnetv2_b0.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=True,
        fast_stem_mid_ch=24,
        drop_rate=0.0,
        drop_path_rate=0.0,
    ),
    "s": ClsModelSpec(
        name="libreyolo26s-cls",
        backbone_name="hgnetv2_b1.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=False,
        fast_stem_mid_ch=24,
        backbone_trim_s2=0,
        drop_rate=0.1,
        drop_path_rate=0.05,
    ),
    "m": ClsModelSpec(
        name="libreyolo26m-cls",
        backbone_name="hgnetv2_b2.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=False,
        fast_stem_mid_ch=32,
        drop_rate=0.1,
        drop_path_rate=0.1,
    ),
    "l": ClsModelSpec(
        name="libreyolo26l-cls",
        backbone_name="hgnetv2_b4.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=False,
        fast_stem_mid_ch=32,
        drop_rate=0.2,
        drop_path_rate=0.15,
    ),
    "xl": ClsModelSpec(
        name="libreyolo26xl-cls",
        backbone_name="hgnetv2_b5.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=False,
        fast_stem_mid_ch=32,
        drop_rate=0.2,
        drop_path_rate=0.2,
    ),
    "2xl": ClsModelSpec(
        name="libreyolo26_2xl-cls",
        backbone_name="hgnetv2_b6.ssld_stage2_ft_in1k",
        head_dim=0,
        fast_stem=False,
        fast_stem_mid_ch=48,
        drop_rate=0.3,
        drop_path_rate=0.25,
    ),
}

CLS_SIZE_ALIASES: Dict[str, str] = {"xxl": "2xl"}


def resolve_cls_size(size: str) -> str:
    key = str(size).strip().lower()
    return CLS_SIZE_ALIASES.get(key, key)


def _make_act(act_type: str = "relu") -> nn.Module:
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported act_type={act_type!r}; choose 'relu' or 'silu'.")


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + Act block (fuses)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: bool = True,
        act_type: str = "relu",
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=padding,
            groups=groups, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-3, momentum=0.03)
        self.act = _make_act(act_type) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class FastStem(nn.Module):
    """Two 3x3 convolutions of stride 2 in place of the first layers of HGNetv2."""

    def __init__(
        self,
        in_ch: int = 3,
        mid_ch: int = 32,
        out_ch: int = 32,
        act_type: str = "relu",
    ) -> None:
        super().__init__()
        self.c1 = ConvBNAct(in_ch, mid_ch, kernel_size=3, stride=2, act_type=act_type)
        self.c2 = ConvBNAct(mid_ch, out_ch, kernel_size=3, stride=2, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2(self.c1(x))


class AnnealedLABBias(nn.Module):
    """Frozen pretrained HGNetv2 LAB bias annealed 1.0 -> 0.0, then collapsed on fuse."""

    def __init__(self, bias_val: float = 0.0, init_alpha: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("bias", torch.tensor(float(bias_val), dtype=torch.float32))
        self.register_buffer("alpha", torch.tensor(float(init_alpha), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.bias * self.alpha).to(dtype=x.dtype)


@torch.no_grad()
def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Merge a BatchNorm2d layer into the preceding Conv2d layer."""
    return fuse_conv_bn_eval(conv.eval(), bn.eval())


@torch.no_grad()
def fuse_cls_module(module: nn.Module) -> nn.Module:
    """Recursively fold Conv2d+BatchNorm2d and zeroed AnnealedLABBias across HGNetv2."""
    module.eval()
    for m in module.modules():
        if (
            hasattr(m, "conv")
            and hasattr(m, "bn")
            and isinstance(m.conv, nn.Conv2d)
            and isinstance(m.bn, nn.BatchNorm2d)
        ):
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            m.bn = nn.Identity()
        if hasattr(m, "lab") and isinstance(m.lab, AnnealedLABBias):
            alpha_val = abs(float(m.lab.alpha.detach().item()))
            eff_bias = abs(float(m.lab.bias.detach().item())) * alpha_val
            if eff_bias <= 1e-4 or alpha_val <= 1e-3:
                m.lab = nn.Identity()
    return module


class ClsHead(nn.Module):
    """Lean classification head: GAP -> optional 1x1 Conv+Act -> Dropout -> Linear."""

    def __init__(
        self,
        in_ch: int,
        num_classes: int = 1000,
        head_dim: int = 0,
        drop_rate: float = 0.0,
        act_type: str = "relu",
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.head_dim = int(head_dim)
        self.num_classes = int(num_classes)
        self.pool = nn.AdaptiveAvgPool2d(1)
        if self.head_dim > 0:
            self.last_conv: nn.Module = nn.Conv2d(self.in_ch, self.head_dim, kernel_size=1, bias=False)
            self.act: nn.Module = _make_act(act_type)
            fc_in = self.head_dim
        else:
            self.last_conv = nn.Identity()
            self.act = nn.Identity()
            fc_in = self.in_ch
        self.drop = nn.Dropout(p=float(drop_rate)) if drop_rate > 0.0 else nn.Identity()
        self.fc = nn.Linear(fc_in, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.act(self.last_conv(x))
        x = x.flatten(1)
        x = self.drop(x)
        return self.fc(x)


class LibreYOLO26Classifier(nn.Module):
    """Pure-CNN LibreYOLO26 Image Classifier built on the shared HGNetv2 trunk."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 1000,
        pretrained: bool = True,
        head_dim: int = 0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        strip_lab: bool = True,
        lab_anneal_epochs: int = 0,
        fast_stem: bool = False,
        fast_stem_mid_ch: int = 24,
        fast_stem_act: str = "relu",
        backbone_trim_s2: int = 0,
        normalize_input: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.num_classes = int(num_classes)
        self.head_dim = int(head_dim)
        self.strip_lab = bool(strip_lab)
        self.lab_anneal_epochs = max(0, int(lab_anneal_epochs))
        self.fast_stem = bool(fast_stem)
        self.backbone_trim_s2 = max(0, int(backbone_trim_s2))
        self.normalize_input = bool(normalize_input)
        self._teacher_stem_ref: Optional[List[nn.Module]] = None

        self.backbone = timm.create_model(
            self.backbone_name,
            pretrained=bool(pretrained),
            features_only=True,
            drop_path_rate=float(drop_path_rate),
        )
        if self.backbone_trim_s2 > 0:
            blocks = list(self.backbone.stages_2.blocks)
            if len(blocks) <= self.backbone_trim_s2:
                raise ValueError(
                    f"Cannot trim {self.backbone_trim_s2} blocks from stages_2 ({len(blocks)} blocks)"
                )
            self.backbone.stages_2.blocks = nn.Sequential(*blocks[:-self.backbone_trim_s2])

        if self.strip_lab:
            self._strip_hgnet_lab(
                anneal_bias=self.lab_anneal_epochs > 0,
                pretrained=bool(pretrained),
            )

        if self.fast_stem:
            old_stem = self.backbone.stem
            stem_out = int(old_stem.stem4.conv.out_channels)
            if pretrained:
                for p in old_stem.parameters():
                    p.requires_grad_(False)
                old_stem.eval().cpu()
                self._teacher_stem_ref = [old_stem]
            self.backbone.stem = FastStem(
                in_ch=3,
                mid_ch=int(fast_stem_mid_ch),
                out_ch=stem_out,
                act_type=str(fast_stem_act),
            )

        self.num_features = int(self.backbone.feature_info.channels()[-1])
        self.head = ClsHead(
            in_ch=self.num_features,
            num_classes=self.num_classes,
            head_dim=self.head_dim,
            drop_rate=float(drop_rate),
        )

        self.register_buffer(
            "img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def _strip_hgnet_lab(self, anneal_bias: bool = False, pretrained: bool = True) -> int:
        stripped = 0
        for m in self.backbone.modules():
            if hasattr(m, "lab") and not isinstance(m.lab, (nn.Identity, AnnealedLABBias)):
                lab = m.lab
                bias_val = 0.0
                if hasattr(lab, "scale") and hasattr(m, "bn") and isinstance(m.bn, nn.BatchNorm2d):
                    sc = float(lab.scale.detach().item())
                    if sc > 0.0 and m.bn.weight is not None:
                        m.bn.weight.mul_(sc)
                        if m.bn.bias is not None:
                            m.bn.bias.mul_(sc)
                if anneal_bias and hasattr(lab, "bias"):
                    bias_val = float(lab.bias.detach().item()) if pretrained else 0.0
                    m.lab = AnnealedLABBias(bias_val=bias_val, init_alpha=1.0 if pretrained else 0.0)
                else:
                    m.lab = nn.Identity()
                stripped += 1
        return stripped

    @torch.no_grad()
    def set_lab_anneal_alpha(self, alpha: float) -> None:
        val = max(0.0, min(1.0, float(alpha)))
        for m in self.backbone.modules():
            if isinstance(m, AnnealedLABBias):
                m.alpha.fill_(val)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            x = (x - self.img_mean) / self.img_std
        return self.backbone(x)[-1]

    def forward(self, x: torch.Tensor, return_stem: bool = False):
        if return_stem:
            if self.normalize_input:
                x = (x - self.img_mean) / self.img_std
            stem_feat = self.backbone.stem(x)
            feat = stem_feat
            for k in ("stages_0", "stages_1", "stages_2", "stages_3"):
                feat = getattr(self.backbone, k)(feat)
            return self.head(feat), stem_feat
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def fuse(self) -> "LibreYOLO26Classifier":
        self._teacher_stem_ref = None
        fuse_cls_module(self)
        return self


def build_cls_model(
    size: str = "m",
    *,
    num_classes: int = 1000,
    pretrained: bool = True,
    strip_lab: bool = True,
    lab_anneal_epochs: int = 0,
    backbone_name: Optional[str] = None,
    head_dim: Optional[int] = None,
    fast_stem: Optional[bool] = None,
    fast_stem_mid_ch: Optional[int] = None,
    backbone_trim_s2: Optional[int] = None,
    drop_rate: Optional[float] = None,
    drop_path_rate: Optional[float] = None,
    normalize_input: bool = False,
) -> LibreYOLO26Classifier:
    key = resolve_cls_size(size)
    if key not in CLS_LADDER_SPECS:
        raise ValueError(f"Unknown cls size {size!r}; valid: {sorted(CLS_LADDER_SPECS)}")
    spec = CLS_LADDER_SPECS[key]
    return LibreYOLO26Classifier(
        backbone_name=backbone_name or spec.backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        head_dim=spec.head_dim if head_dim is None else head_dim,
        drop_rate=spec.drop_rate if drop_rate is None else drop_rate,
        drop_path_rate=spec.drop_path_rate if drop_path_rate is None else drop_path_rate,
        strip_lab=strip_lab,
        lab_anneal_epochs=lab_anneal_epochs,
        fast_stem=spec.fast_stem if fast_stem is None else fast_stem,
        fast_stem_mid_ch=spec.fast_stem_mid_ch if fast_stem_mid_ch is None else fast_stem_mid_ch,
        backbone_trim_s2=spec.backbone_trim_s2 if backbone_trim_s2 is None else backbone_trim_s2,
        normalize_input=normalize_input,
    )


@torch.no_grad()
def count_params_and_flops(model: nn.Module, imgsz: int = 224) -> Tuple[float, float]:
    """Return (params_millions, true_gflops_at_imgsz) where GFLOPs = 2 * GMACs."""
    was_training = model.training
    model.eval()
    flops = [0]
    hooks = []

    def _conv_hook(m: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        _, cout, hout, wout = out.shape
        kh, kw = m.kernel_size
        flops[0] += 2 * hout * wout * cout * (m.in_channels // m.groups) * kh * kw

    def _lin_hook(m: nn.Linear, _inp, _out: torch.Tensor) -> None:
        flops[0] += 2 * m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_lin_hook))

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model(torch.randn(1, 3, imgsz, imgsz, device=device, dtype=dtype))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return params_m, flops[0] / 1e9


__all__ = [
    "AnnealedLABBias",
    "CLS_LADDER_SPECS",
    "CLS_SIZE_ALIASES",
    "ClsHead",
    "ClsModelSpec",
    "ConvBNAct",
    "FastStem",
    "LibreYOLO26Classifier",
    "build_cls_model",
    "count_params_and_flops",
    "fuse_cls_module",
    "fuse_conv_and_bn",
    "resolve_cls_size",
]
