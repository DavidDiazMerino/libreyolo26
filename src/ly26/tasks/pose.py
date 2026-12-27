"""Keypoints: decoding, label assignment, losses, scoring and the COCO dataset.

Sources:
  - OKS, the 17 keypoints and their sigmas: COCO.
  - Label assignment: TOOD, Feng et al., ICCV 2021.
  - Predicted quality: IoU-Net and Mask Scoring R-CNN.
  - Coordinate classification (DynamicCoordinateClassifier, FusedSkeletonGAU, MLECCLoss): adapted from RTMO in
    OpenMMLab MMPose, Lu et al., CVPR 2024, Apache-2.0.
  - Heatmap loss: CornerNet, Law and Deng, ECCV 2018, and FocalHeatmapLoss in MMPose, Apache-2.0.

The heatmap head, the proxy keypoints and the sigma layer are only used in training. `fuse_model()` removes them.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as tv_ops
from PIL import Image
from torch.utils.data import Dataset

from ly26.augment import mosaic_tile
from ly26.boxes import boxes_from_distances, cell_centers, distances_from_boxes

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


# =============================================================================
# 1. Constants, Locked Warm-Start Ladder & Parameter Routing Helpers
# =============================================================================

COCO_PERSON_CAT_ID: int = 1
COCO17_NUM_KEYPOINTS: int = 17

# Official COCO 17-keypoint OKS per-joint standard deviations (Lin et al., 2014)
COCO17_OKS_SIGMAS: Tuple[float, ...] = (
    0.026,  # 0: nose
    0.025,  # 1: left_eye
    0.025,  # 2: right_eye
    0.035,  # 3: left_ear
    0.035,  # 4: right_ear
    0.079,  # 5: left_shoulder
    0.079,  # 6: right_shoulder
    0.072,  # 7: left_elbow
    0.072,  # 8: right_elbow
    0.062,  # 9: left_wrist
    0.062,  # 10: right_wrist
    0.107,  # 11: left_hip
    0.107,  # 12: right_hip
    0.087,  # 13: left_knee
    0.087,  # 14: right_knee
    0.089,  # 15: left_ankle
    0.089,  # 16: right_ankle
)

# Exact horizontal-flip index permutation for COCO 17-keypoint skeleton
COCO17_FLIP_IDX: Tuple[int, ...] = (
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15
)

POSE_HEAD_PREFIXES: Tuple[str, ...] = (
    "head.kpt_stems.",
    "head.kpt_towers.",
    "head.kpt_preds.",
    "head.kpt_proxy_preds.",
    "head.kpt_vis_preds.",
    "head.kpt_pose_projs.",
    "head.kpt_ctx_s16_to_s8.",
    "head.kpt_ctx_s32_to_s16.",
    "head.box_to_kpt.",
    "head.kpt_oks_preds.",
    "head.kpt_hm_aux.",
    "head.dcc.",
)


def is_pose_head_param(pname: str) -> bool:
    """True for freshly added pose branch parameters (1.0x LR, excluded from L2-SP, active during probe)."""
    return any(pname.startswith(prefix) for prefix in POSE_HEAD_PREFIXES)


def parse_dcc_bins(raw: str | Sequence[int] | None, fallback: Tuple[int, int] = (192, 256)) -> Tuple[int, int]:
    """Parse DCC (bins_x, bins_y) tuple from '192,256' string or 2-int sequence."""
    if not raw:
        return fallback
    if isinstance(raw, str):
        vals = [int(v.strip()) for v in raw.split(",") if v.strip()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != 2 or vals[0] < 16 or vals[1] < 16:
        raise ValueError(f"pose_dcc_bins must be two ints >= 16 (bins_x,bins_y), got {raw!r}")
    return (vals[0], vals[1])


def get_oks_sigmas(num_keypoints: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return per-keypoint OKS sigmas (official COCO17 values when K==17, uniform 0.05 fallback otherwise)."""
    if num_keypoints == COCO17_NUM_KEYPOINTS:
        return torch.tensor(COCO17_OKS_SIGMAS, device=device, dtype=dtype)
    return torch.full((num_keypoints,), 0.05, device=device, dtype=dtype)


def get_flip_indices(num_keypoints: int) -> Tuple[int, ...]:
    """Return left/right horizontal-flip permutation (COCO17 standard when K==17, identity otherwise)."""
    if num_keypoints == COCO17_NUM_KEYPOINTS:
        return COCO17_FLIP_IDX
    return tuple(range(num_keypoints))


def remap_det_to_pose_state_dict(
    init_sd: Dict[str, torch.Tensor],
    cur_sd: Dict[str, torch.Tensor],
    person_idx: int = 0,
    p45_only: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Map pretrained 3-scale (P3, P4, P5) detection head weights onto a 1-class pose head:
      - Slices `head.cls_preds.{s}.{weight,bias}` at `person_idx` (0 in COCO / Objects365v2).
      - When `p45_only=True` (2-scale P4/P5 head), shifts source scale index `s+1 -> s` for
        `head.box_towers`, `head.cls_stems`, `head.scale_aligns`, and `head.cls_preds` so
        P4 (`det.1 -> pose.0`) and P5 (`det.2 -> pose.1`) transfer all pretrained weights.
    """
    mapped: Dict[str, torch.Tensor] = {}
    idx = int(person_idx)
    shift = 1 if p45_only else 0

    for key, tgt in cur_sd.items():
        if key.startswith("head.cls_preds."):
            parts = key.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                src_s = int(parts[2]) + shift
                src_key = ".".join(["head", "cls_preds", str(src_s), *parts[3:]])
                src = init_sd.get(src_key)
                if (
                    src is not None
                    and src.ndim == tgt.ndim
                    and tgt.shape[0] == 1
                    and src.shape[0] > idx
                    and tuple(src.shape[1:]) == tuple(tgt.shape[1:])
                ):
                    mapped[key] = src[idx : idx + 1].to(dtype=tgt.dtype).clone()
        elif p45_only and (
            key.startswith("head.box_towers.")
            or key.startswith("head.cls_stems.")
            or key.startswith("head.scale_aligns.")
        ):
            parts = key.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                src_s = int(parts[2]) + shift
                src_key = ".".join([parts[0], parts[1], str(src_s), *parts[3:]])
                src = init_sd.get(src_key)
                if src is not None and tuple(src.shape) == tuple(tgt.shape):
                    mapped[key] = src.to(dtype=tgt.dtype).clone()
    return mapped


# =============================================================================
# 2. Keypoint Decoding & Exact-Area OKS Math
# =============================================================================

def decode_keypoints_raw(
    kpt_cat: torch.Tensor,      # [B, N, K*3] float32
    anchors: torch.Tensor,      # [N, 2] grid centers (gx + 0.5, gy + 0.5)
    strides: torch.Tensor,      # [N, 1] stride in pixels
    num_keypoints: int = COCO17_NUM_KEYPOINTS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decode raw unbounded keypoint offsets into pixel coordinates and raw visibility logits.
      xy_px = (raw_xy * 2.0 + anchor_grid) * stride
    Unbounded linear xy handles keypoints outside the anchor cell or image edge.
    """
    bs, num_anchors, _ = kpt_cat.shape
    kpt_view = kpt_cat.view(bs, num_anchors, num_keypoints, 3)
    raw_xy = kpt_view[..., :2]
    vis_logits = kpt_view[..., 2]
    pred_xy = (raw_xy * 2.0 + anchors.view(1, num_anchors, 1, 2)) * strides.view(1, num_anchors, 1, 1)
    return pred_xy, vis_logits


def compute_oks(
    pred_xy: torch.Tensor,      # [..., K, 2] pixels
    gt_xy: torch.Tensor,        # [..., K, 2] pixels
    vis_mask: torch.Tensor,     # [..., K] float in {0, 1}
    gt_area: torch.Tensor,      # [...] exact COCO area in px^2
    sigmas: torch.Tensor,       # [K]
    eps: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Official COCO Object Keypoint Similarity (OKS):
      e_k = ((dx_k)^2 + (dy_k)^2) / (2 * (2 * sigma_k)^2 * (area + eps))
      OKS = sum_k(exp(-e_k) * vis_k) / max(sum_k(vis_k), 1)
    Returns `(oks, has_kpts)` where `has_kpts = (vis_sum > 0.5)`.
    """
    diff = pred_xy - gt_xy
    d2 = diff[..., 0].square() + diff[..., 1].square()  # [..., K]
    vars_k = (2.0 * sigmas).square()                    # [K]
    denom = 2.0 * vars_k * (gt_area.clamp(min=1.0).unsqueeze(-1) + eps)
    e = (d2 / denom).clamp(max=80.0)
    vis_f = vis_mask.float()
    vis_sum = vis_f.sum(dim=-1)
    oks = (torch.exp(-e) * vis_f).sum(dim=-1) / vis_sum.clamp(min=1.0)
    has_kpts = vis_sum > 0.5
    return oks, has_kpts


# =============================================================================
# 3. Coordinate classification from RTMO (MMPose, Apache-2.0)
#    and the heatmap head, which is only for training
# =============================================================================

class FusedSkeletonGAU(nn.Module):
    """Attention between the 17 joints of a person, as a gated attention unit.

    Adapted from RTMCCBlock in OpenMMLab MMPose, Apache-2.0.
    """

    def __init__(
        self,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
        dim: int = 128,
        s: int = 128,
        expansion: int = 2,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.dim = int(dim)
        self.e = int(dim * expansion)
        self.s = int(s)
        self.eps = float(eps)
        self.sqrt_s = math.sqrt(float(s))

        self.norm_g = nn.Parameter(torch.ones(1))
        self.uv = nn.Linear(self.dim, 2 * self.e + self.s, bias=False)
        self.o = nn.Linear(self.e, self.dim, bias=False)
        self.gamma_q = nn.Parameter(torch.ones(self.s))
        self.gamma_k = nn.Parameter(torch.ones(self.s))
        # Per-joint learnable positional offsets folded directly into q/k biases
        self.beta_q = nn.Parameter(torch.empty(self.num_keypoints, self.s))
        self.beta_k = nn.Parameter(torch.empty(self.num_keypoints, self.s))
        self.res_scale = nn.Parameter(torch.ones(self.dim))

        nn.init.xavier_uniform_(self.uv.weight)
        nn.init.xavier_uniform_(self.o.weight)
        nn.init.normal_(self.beta_q, mean=0.0, std=0.02)
        nn.init.normal_(self.beta_k, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., K, D]
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True).clamp(min=self.eps))
        x_norm = (x / rms) * self.norm_g

        uv = F.silu(self.uv(x_norm))
        u, v, base = torch.split(uv, [self.e, self.e, self.s], dim=-1)
        q = base * self.gamma_q + self.beta_q
        k = base * self.gamma_k + self.beta_k

        qk = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / self.sqrt_s)
        attn = F.relu(qk)
        attn = attn * attn
        out = self.o(u * torch.matmul(attn, v))
        return x * self.res_scale + out


class DynamicCoordinateClassifier(nn.Module):
    """Turns the features of a person into keypoints, by classifying x and y over bins inside the enlarged box.

    Adapted from RTMO in OpenMMLab MMPose (Lu et al., CVPR 2024), Apache-2.0. `fuse()` merges the normalization and
    removes the sigma layer, which is only for training.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
        feat_channels: int = 128,
        spe_channels: int = 128,
        num_bins: Tuple[int, int] = (192, 256),
        bbox_padding: float = 1.25,
        spe_temperature: float = 300.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.feat_channels = int(feat_channels)
        self.spe_channels = int(spe_channels)
        self.num_bins = (int(num_bins[0]), int(num_bins[1]))
        self.bbox_padding = float(bbox_padding)
        self.spe_temperature = float(spe_temperature)

        out_kpt_dim = self.num_keypoints * self.feat_channels
        self.pose_to_kpts_fc = nn.Linear(self.in_channels, out_kpt_dim, bias=True)
        self.pose_to_kpts_bn: Optional[nn.BatchNorm1d] = nn.BatchNorm1d(out_kpt_dim)
        self.gau = FusedSkeletonGAU(
            num_keypoints=self.num_keypoints,
            dim=self.feat_channels,
            s=self.feat_channels,
            expansion=2,
        )
        self.x_fc = nn.Linear(self.spe_channels, self.feat_channels, bias=True)
        self.y_fc = nn.Linear(self.spe_channels, self.feat_channels, bias=True)
        # Training-only learned Laplace scale head (stripped to None in fuse())
        self.sigma_fc: Optional[nn.Linear] = nn.Linear(self.in_channels, self.num_keypoints, bias=True)
        nn.init.normal_(self.sigma_fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.sigma_fc.bias)

        self.register_buffer("x_base", torch.linspace(-0.5, 0.5, self.num_bins[0], dtype=torch.float32))
        self.register_buffer("y_base", torch.linspace(-0.5, 0.5, self.num_bins[1], dtype=torch.float32))
        half = self.spe_channels // 2
        dim_t = self.spe_temperature ** (torch.arange(half, dtype=torch.float32) / float(half))
        self.register_buffer("inv_dim_t", (1.0 / dim_t).to(torch.float32))

    def fuse(self) -> "DynamicCoordinateClassifier":
        """Analytically fold BatchNorm1d into pose_to_kpts_fc and strip training-only sigma_fc."""
        if self.pose_to_kpts_bn is not None:
            bn = self.pose_to_kpts_bn
            fc = self.pose_to_kpts_fc
            with torch.no_grad():
                std = (bn.running_var + bn.eps).sqrt()
                scale = bn.weight / std
                fc.weight.mul_(scale.unsqueeze(1))
                if fc.bias is None:
                    fc.bias = nn.Parameter(bn.bias - bn.running_mean * scale)
                else:
                    fc.bias.copy_(bn.bias + (fc.bias - bn.running_mean) * scale)
            self.pose_to_kpts_bn = None
        self.sigma_fc = None
        return self

    def forward_decode(
        self,
        pose_vecs: torch.Tensor,   # [..., C]
        boxes_xyxy: torch.Tensor,  # [..., 4] px
        grids: torch.Tensor,       # [..., 2] px
        return_train_extras: bool = False,
    ):
        """
        Decode pose embeddings into pixel coordinates `[..., K, 2]`.
        Handles arbitrary leading dims (`[N, C]` or `[B, M, C]`) and `N == 1` BN1d safety.
        """
        lead_shape = pose_vecs.shape[:-1]
        n_tot = int(pose_vecs[..., 0].numel())
        flat_pv = pose_vecs.reshape(n_tot, self.in_channels)

        h = self.pose_to_kpts_fc(flat_pv)
        if self.pose_to_kpts_bn is not None:
            bn = self.pose_to_kpts_bn
            if self.training and n_tot > 1:
                h = bn(h)
            else:
                h = F.batch_norm(
                    h, bn.running_mean, bn.running_var, bn.weight, bn.bias,
                    training=False, momentum=bn.momentum, eps=bn.eps,
                )
        kpt_feats = h.reshape(*lead_shape, self.num_keypoints, self.feat_channels)
        kpt_feats = self.gau(kpt_feats)

        cx = 0.5 * (boxes_xyxy[..., 0:1] + boxes_xyxy[..., 2:3]) - grids[..., 0:1]
        cy = 0.5 * (boxes_xyxy[..., 1:2] + boxes_xyxy[..., 3:4]) - grids[..., 1:2]
        sx = (boxes_xyxy[..., 2:3] - boxes_xyxy[..., 0:1]).clamp(min=16.0) * self.bbox_padding
        sy = (boxes_xyxy[..., 3:4] - boxes_xyxy[..., 1:2]).clamp(min=16.0) * self.bbox_padding

        view_ones = (1,) * len(lead_shape)
        x_base = self.x_base.to(device=pose_vecs.device, dtype=pose_vecs.dtype).view(*view_ones, -1)
        y_base = self.y_base.to(device=pose_vecs.device, dtype=pose_vecs.dtype).view(*view_ones, -1)
        inv_dt = self.inv_dim_t.to(device=pose_vecs.device, dtype=pose_vecs.dtype).view(*view_ones, 1, -1)

        x_bins_rel = x_base * sx + cx  # [..., Bx]
        y_bins_rel = y_base * sy + cy  # [..., By]

        fx = x_bins_rel.unsqueeze(-1) * inv_dt
        fy = y_bins_rel.unsqueeze(-1) * inv_dt
        spe_x = torch.cat((torch.cos(fx), torch.sin(fx)), dim=-1)
        spe_y = torch.cat((torch.cos(fy), torch.sin(fy)), dim=-1)

        x_enc = self.x_fc(spe_x).transpose(-1, -2).contiguous()  # [..., D, Bx]
        y_enc = self.y_fc(spe_y).transpose(-1, -2).contiguous()  # [..., D, By]

        x_logits = torch.matmul(kpt_feats, x_enc).clamp(-50.0, 50.0)
        y_logits = torch.matmul(kpt_feats, y_enc).clamp(-50.0, 50.0)
        x_prob = F.softmax(x_logits, dim=-1)
        y_prob = F.softmax(y_logits, dim=-1)

        px = (x_prob * x_bins_rel.unsqueeze(-2)).sum(dim=-1) + grids[..., 0:1]
        py = (y_prob * y_bins_rel.unsqueeze(-2)).sum(dim=-1) + grids[..., 1:2]
        pred_xy = torch.stack((px, py), dim=-1)

        if not return_train_extras:
            return pred_xy

        x_bins_abs = x_bins_rel + grids[..., 0:1]
        y_bins_abs = y_bins_rel + grids[..., 1:2]
        if self.sigma_fc is not None:
            sigmas = (0.1 * torch.sigmoid(self.sigma_fc(pose_vecs))).clamp(min=1e-3)
        else:
            sigmas = pred_xy.new_full((*lead_shape, self.num_keypoints), 0.05)
        return pred_xy, x_prob, y_prob, x_bins_abs, y_bins_abs, sigmas

    @staticmethod
    def mle_cc_loss(
        x_prob: torch.Tensor,      # [P, K, Bx] FP32
        y_prob: torch.Tensor,      # [P, K, By] FP32
        x_bins_abs: torch.Tensor,  # [P, Bx] FP32
        y_bins_abs: torch.Tensor,  # [P, By] FP32
        gt_xy: torch.Tensor,       # [P, K, 2] FP32
        vis_mask: torch.Tensor,    # [P, K] FP32 {0, 1}
        gt_area: torch.Tensor,     # [P] FP32
        sigmas: torch.Tensor,      # [P, K] FP32 in [1e-3, 0.1]
        anc_weight: torch.Tensor,  # [P] FP32
        norm_denom: torch.Tensor,  # scalar FP32
    ) -> torch.Tensor:
        """
        Apache-2.0 MMPose RTMO MLE Coordinate Classification Loss (`MLECCLoss`, mode='log').
        Computes `-log(E_{b~pred}[Laplace(gt | b, sigma * sqrt(area))] + 1e-4)` per visible joint.
        """
        dist_x = (gt_xy[..., 0:1] - x_bins_abs.unsqueeze(1)).abs()
        dist_y = (gt_xy[..., 1:2] - y_bins_abs.unsqueeze(1)).abs()
        s_area = gt_area.clamp(min=1.0).sqrt().clamp(min=8.0).view(-1, 1, 1)
        sig = sigmas.clamp(min=1e-3).unsqueeze(2)
        hm_x = torch.exp(-(dist_x / s_area / sig).clamp(max=80.0) * 0.5) / sig
        hm_y = torch.exp(-(dist_y / s_area / sig).clamp(max=80.0) * 0.5) / sig

        prob = (x_prob * hm_x).sum(dim=-1) * (y_prob * hm_y).sum(dim=-1)
        nll = -torch.log(prob.clamp(min=0.0) + 1e-4)
        nll = torch.where(torch.isfinite(nll), nll, torch.zeros_like(nll))

        vis_f = vis_mask.float()
        vis_cnt = vis_f.sum(dim=-1).clamp(min=1.0)
        loss_per_anc = (nll * vis_f).sum(dim=-1) / vis_cnt
        return (loss_per_anc * anc_weight).sum() / norm_denom.clamp(min=1.0)


class KeypointHeatmapAuxHead(nn.Module):
    """Predicts a heatmap for each joint from P3. Only used in training."""

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
        hidden_channels: int = 128,
        act_type: str = "silu",
    ) -> None:
        super().__init__()
        from ly26.core import ConvBNAct

        self.stem = ConvBNAct(in_channels, hidden_channels, kernel_size=3, act_type=act_type)
        self.out = nn.Conv2d(hidden_channels, int(num_keypoints), kernel_size=1)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.out.bias, -2.19)  # sigmoid(-2.19) ~= 0.10 focal prior

    def forward(self, p3: torch.Tensor) -> torch.Tensor:
        return self.out(self.stem(p3))


def keypoint_heatmap_focal_loss(
    pred_logits: torch.Tensor,   # [B, K, H, W] FP32
    gt_kpts: torch.Tensor,       # [B, M, K, 3] px
    gt_areas: torch.Tensor,      # [B, M] px^2
    gt_mask: torch.Tensor,       # [B, M, 1] bool
    stride: float = 8.0,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """
    Vectorized GPU CornerNet/CenterNet modified focal loss on P3 17-channel Gaussian
    keypoint heatmaps (FP32, background-safe normalization).
    """
    bs, num_k, h, w = pred_logits.shape
    device = pred_logits.device
    pred_f = pred_logits.float()
    target = torch.zeros((bs, num_k, h, w), device=device, dtype=torch.float32)

    valid_inst = gt_mask.squeeze(-1)  # [B, M]
    vis = (gt_kpts[..., 2] > 0.0) & valid_inst.unsqueeze(-1)  # [B, M, K]
    b_idx, m_idx, k_idx = vis.nonzero(as_tuple=True)
    num_pos = int(b_idx.numel())

    if num_pos > 0:
        # Pixel centers at +0.5, as in cell_centers
        gx = gt_kpts[b_idx, m_idx, k_idx, 0].float() / float(stride) - 0.5
        gy = gt_kpts[b_idx, m_idx, k_idx, 1].float() / float(stride) - 0.5
        ix = gx.round().long().clamp(0, w - 1)
        iy = gy.round().long().clamp(0, h - 1)
        sigma = (0.03 * gt_areas[b_idx, m_idx].float().clamp(min=1.0).sqrt() / float(stride)).clamp(1.0, 3.5)

        # Render local 15x15 Gaussian patch (radius=7 covers >2*sigma even at max sigma=3.5)
        r = 7
        offs = torch.arange(-r, r + 1, device=device, dtype=torch.long)
        dy_g, dx_g = torch.meshgrid(offs, offs, indexing="ij")  # [15, 15]
        py = iy[:, None, None] + dy_g[None, :, :]
        px = ix[:, None, None] + dx_g[None, :, :]
        in_b = (py >= 0) & (py < h) & (px >= 0) & (px < w)

        dist2 = (px.float() - gx[:, None, None]).square() + (py.float() - gy[:, None, None]).square()
        g_vals = torch.exp(-dist2 / (2.0 * sigma[:, None, None].square()))
        # Ensure exact 1.0 peak at rounded joint center for focal positive indicator
        g_vals[:, r, r] = 1.0

        flat_target = target.view(-1)
        flat_idx = (
            ((b_idx[:, None, None] * num_k + k_idx[:, None, None]) * h + py.clamp(0, h - 1)) * w
            + px.clamp(0, w - 1)
        )
        m_valid = in_b.reshape(-1)
        flat_target.scatter_reduce_(
            0, flat_idx.reshape(-1)[m_valid], g_vals.reshape(-1)[m_valid], reduce="amax", include_self=True
        )

    pred = torch.sigmoid(pred_logits.float()).clamp(1e-6, 1.0 - 1e-6)
    pos_inds = (target >= 0.999).float()
    neg_inds = 1.0 - pos_inds
    neg_w = (1.0 - target).clamp(min=0.0).pow(beta)

    pos_loss = -torch.log(pred) * (1.0 - pred).pow(alpha) * pos_inds
    neg_loss = -torch.log(1.0 - pred) * pred.pow(alpha) * neg_w * neg_inds

    pos_cnt = pos_inds.sum()
    # Floor denominator at `bs` to avoid a 3,000x spike on an anomalous 1-keypoint microbatch
    loss_has_pos = (pos_loss.sum() + neg_loss.sum()) / pos_cnt.clamp(min=float(max(1, bs)))
    loss_no_pos = neg_loss.sum() / float(max(1, bs * num_k))
    loss = torch.where(pos_cnt > 0.5, loss_has_pos, loss_no_pos)
    return loss + pred_logits.sum() * 0.0


# =============================================================================
# 4. Pose-Aware Task-Aligned Assigner & Unified PoseLoss
# =============================================================================

class PoseTaskAlignedAssigner(nn.Module):
    """Task-aligned label assignment (TOOD) that can also rank candidates by their keypoints.

    People without labelled keypoints are ranked by their box alone, so they are not treated as background. Objects
    too small to contain a cell center get the nearest cells of P3.
    """

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 1,
        alpha: float = 0.5,
        beta: float = 6.0,
        small_p3_conflict: bool = False,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.small_p3_conflict = bool(small_p3_conflict)
        self.num_keypoints = int(num_keypoints)

    @torch.no_grad()
    def _forward_chunk(
        self,
        pred_scores: torch.Tensor,      # [B, C, N] logits
        pred_boxes: torch.Tensor,       # [B, N, 4] px
        anchor_xy: torch.Tensor,        # [N, 2] px
        gt_labels: torch.Tensor,        # [B, M, 1]
        gt_boxes: torch.Tensor,         # [B, M, 4] px
        gt_mask: torch.Tensor,          # [B, M, 1] bool
        stride_t: Optional[torch.Tensor],
        is_p3: torch.Tensor,
        pred_kpts_xy: Optional[torch.Tensor],  # [B, N, K, 2] px
        gt_kpts: Optional[torch.Tensor],       # [B, M, K, 3] px
        gt_areas: Optional[torch.Tensor],      # [B, M] px^2
        sigmas: torch.Tensor,
        pose_tal_weight: float,
    ):
        from ly26.geometry import box_iou_aligned

        bs, _, num_anchors = pred_scores.shape
        num_gt = gt_boxes.shape[1]
        device = pred_scores.device

        # 1. Anchor centers inside GT boxes + SmallBoxRescue
        ax = anchor_xy[None, None, :, 0]
        ay = anchor_xy[None, None, :, 1]
        in_gts = (
            ((ax - gt_boxes[:, :, None, 0]) > 1e-9)
            & ((ay - gt_boxes[:, :, None, 1]) > 1e-9)
            & ((gt_boxes[:, :, None, 2] - ax) > 1e-9)
            & ((gt_boxes[:, :, None, 3] - ay) > 1e-9)
        )

        gt_centers = 0.5 * (gt_boxes[:, :, :2] + gt_boxes[:, :, 2:])
        gt_wh = (gt_boxes[:, :, 2:] - gt_boxes[:, :, :2]).clamp(min=0.0)
        is_tiny = (gt_wh[:, :, 0] < 8.0) | (gt_wh[:, :, 1] < 8.0)
        in_gts = in_gts & (~is_tiny[:, :, None] | is_p3[None, None, :])

        exp_half = torch.where(gt_wh < 8.0, torch.full_like(gt_wh, 8.0), 0.5 * gt_wh)
        in_exp_p3 = (
            ((ax - (gt_centers[:, :, None, 0] - exp_half[:, :, None, 0])) > 1e-9)
            & ((ay - (gt_centers[:, :, None, 1] - exp_half[:, :, None, 1])) > 1e-9)
            & (((gt_centers[:, :, None, 0] + exp_half[:, :, None, 0]) - ax) > 1e-9)
            & (((gt_centers[:, :, None, 1] + exp_half[:, :, None, 1]) - ay) > 1e-9)
            & is_tiny[:, :, None]
            & is_p3[None, None, :]
        )

        has_cand = (in_gts | in_exp_p3).any(dim=-1, keepdim=True)
        dist2 = (ax - gt_centers[:, :, None, 0]).pow(2) + (ay - gt_centers[:, :, None, 1]).pow(2)
        dist2 = dist2.masked_fill(~is_p3[None, None, :], float("inf"))
        nearest_idx = dist2.argmin(dim=-1)
        fallback_mask = F.one_hot(nearest_idx, num_classes=num_anchors).bool() & (~has_cand)

        rescue_mask = (in_exp_p3 | fallback_mask) & (~in_gts)
        cand_mask = in_gts | rescue_mask

        # 2. Pairwise Box IoU [B, M, N] and class prob [B, M, N]
        ious = box_iou_aligned(
            gt_boxes[:, :, None, :], pred_boxes[:, None, :, :], complete=False
        ).clamp(min=0.0)
        batch_idx = torch.arange(bs, device=device)[:, None].expand(bs, num_gt)
        cls_idx = gt_labels.squeeze(-1).clamp(min=0, max=self.num_classes - 1)
        gt_cls_scores = pred_scores[batch_idx, cls_idx, :].float().sigmoid()

        valid_gt = gt_mask.squeeze(-1)[:, :, None]
        has_rescue_for_gt = rescue_mask.any(dim=-1, keepdim=True)
        rescue_floor_mask = cand_mask & has_rescue_for_gt
        metric_ious = torch.where(rescue_floor_mask, ious.clamp(min=0.05), ious)
        metric_cls = torch.where(rescue_floor_mask, gt_cls_scores.clamp(min=1e-3), gt_cls_scores)
        align_metric = (metric_cls.pow(self.alpha) * metric_ious.pow(self.beta)) * (cand_mask & valid_gt)

        # 2b. Optional OKS-modulated top-3k reranking with strict num_keypoints==0 fallback to pure IoU
        rank_metric = align_metric
        w_pt = min(max(float(pose_tal_weight), 0.0), 0.75)
        if (
            w_pt > 0.0
            and pred_kpts_xy is not None
            and gt_kpts is not None
            and gt_areas is not None
            and num_gt > 0
        ):
            k_cand = min(max(self.topk * 3, self.topk), num_anchors)
            cand_vals, cand_idx = torch.topk(align_metric, k=k_cand, dim=-1, largest=True)  # [B, M, k_cand]
            # Gather predicted keypoints for the top-3k candidates: [B, M, k_cand, K, 2]
            b_exp = torch.arange(bs, device=device).view(bs, 1, 1).expand(bs, num_gt, k_cand)
            cand_pred_xy = pred_kpts_xy[b_exp, cand_idx]  # [B, M, k_cand, K, 2]
            gt_xy_exp = gt_kpts[:, :, None, :, :2]        # [B, M, 1, K, 2]
            gt_vis_exp = (gt_kpts[:, :, None, :, 2] > 0.0).float()  # [B, M, 1, K]
            gt_area_exp = gt_areas[:, :, None]            # [B, M, 1]
            oks_c, has_kpts_c = compute_oks(cand_pred_xy, gt_xy_exp, gt_vis_exp, gt_area_exp, sigmas)
            orig_iou_c = metric_ious.gather(2, cand_idx)  # [B, M, k_cand]
            comb_q = torch.where(
                has_kpts_c,
                orig_iou_c.clamp(min=1e-4).pow(1.0 - w_pt) * oks_c.clamp(min=1e-4).pow(w_pt),
                orig_iou_c,
            )
            ratio_c = (comb_q / orig_iou_c.clamp(min=1e-4)).pow(self.beta).clamp(min=1e-4, max=16.0)
            new_vals = torch.where(cand_vals > 0.0, cand_vals * ratio_c, torch.zeros_like(cand_vals))
            # Restrict labelled GTs to the OKS-scored top-3k shortlist so unscored anchors
            # outside top-3k can never bypass OKS reranking; preserve pure box align for 0-kpt GTs.
            gt_has_kpts = (gt_kpts[..., 2] > 0.0).any(dim=-1, keepdim=True)  # [B, M, 1]
            shortlist_metric = torch.zeros_like(align_metric)
            shortlist_metric.scatter_(2, cand_idx, new_vals)
            rank_metric = torch.where(gt_has_kpts, shortlist_metric, align_metric)

        # 3. Top-k positive selection per GT
        k = min(self.topk, num_anchors)
        topk_vals, topk_idx = torch.topk(rank_metric, k=k, dim=-1, largest=True)
        is_topk = torch.zeros_like(rank_metric, dtype=torch.bool)
        is_topk.scatter_(-1, topk_idx, topk_vals > 0)
        mask_pos = is_topk & cand_mask & valid_gt

        # 4. Branchless multi-GT conflict resolution
        fg_count = mask_pos.sum(dim=1)
        best_gt = torch.where(mask_pos, ious, torch.full_like(ious, -1.0)).argmax(dim=1)
        if self.small_p3_conflict and stride_t is not None:
            gt_area_box = (gt_wh[:, :, 0] * gt_wh[:, :, 1]).clamp(min=1.0)
            small_prio = (1e6 / gt_area_box[:, :, None]) + ious
            best_gt_p3 = torch.where(mask_pos, small_prio, torch.full_like(ious, -1.0)).argmax(dim=1)
            best_gt = torch.where(is_p3[None, :], best_gt_p3, best_gt)
        one_hot = F.one_hot(best_gt, num_classes=num_gt).permute(0, 2, 1).bool()
        mask_pos = torch.where((fg_count > 1)[:, None, :], one_hot & mask_pos, mask_pos)

        fg_mask = mask_pos.any(dim=1)
        rescued_mask = (rescue_floor_mask & mask_pos).any(dim=1)
        assigned_gt_idx = mask_pos.to(torch.int64).argmax(dim=1)

        # 5. Gather assigned GT targets and box-IoU normalized alignment quality
        b_idx = torch.arange(bs, device=device)[:, None]
        target_boxes = gt_boxes[b_idx, assigned_gt_idx]
        target_labels = gt_labels.squeeze(-1)[b_idx, assigned_gt_idx].clamp(0, self.num_classes - 1)

        masked_align = align_metric * mask_pos
        pos_max = masked_align.amax(dim=-1, keepdim=True)
        safe_pos_max = torch.where(pos_max > 0, pos_max, torch.ones_like(pos_max))
        norm_ratio = torch.where(pos_max > 0, masked_align / safe_pos_max, torch.zeros_like(masked_align))
        max_iou = (ious * mask_pos).amax(dim=-1, keepdim=True)
        norm_align = (norm_ratio * max_iou).amax(dim=1) * fg_mask
        return target_boxes, target_labels, norm_align, fg_mask, rescued_mask, assigned_gt_idx

    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,
        pred_boxes: torch.Tensor,
        anchor_xy: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_mask: torch.Tensor,
        stride_t: Optional[torch.Tensor] = None,
        pred_kpts_xy: Optional[torch.Tensor] = None,
        gt_kpts: Optional[torch.Tensor] = None,
        gt_areas: Optional[torch.Tensor] = None,
        sigmas: Optional[torch.Tensor] = None,
        pose_tal_weight: float = 0.0,
    ):
        bs, _, num_anchors = pred_scores.shape
        num_gt = gt_boxes.shape[1]
        device = pred_scores.device

        if num_gt == 0:
            empty_bool = torch.zeros((bs, num_anchors), device=device, dtype=torch.bool)
            z_b = torch.zeros((bs, num_anchors, 4), device=device, dtype=pred_boxes.dtype)
            z_lbl = torch.zeros((bs, num_anchors), device=device, dtype=torch.long)
            z_aln = torch.zeros((bs, num_anchors), device=device, dtype=torch.float32)
            return z_b, z_lbl, z_aln, empty_bool, empty_bool, z_lbl

        if stride_t is not None:
            s_flat = stride_t.squeeze(-1)
            is_p3 = s_flat <= (s_flat.amin() + 0.5)
        else:
            is_p3 = torch.ones((num_anchors,), device=device, dtype=torch.bool)

        if sigmas is None:
            sigmas = get_oks_sigmas(self.num_keypoints, device=device, dtype=torch.float32)

        chunk_bs = max(4, min(bs, 768 // max(1, num_gt)))
        if chunk_bs >= bs:
            return self._forward_chunk(
                pred_scores, pred_boxes, anchor_xy, gt_labels, gt_boxes, gt_mask,
                stride_t, is_p3, pred_kpts_xy, gt_kpts, gt_areas, sigmas, pose_tal_weight,
            )

        outs = [
            self._forward_chunk(
                pred_scores[s : s + chunk_bs],
                pred_boxes[s : s + chunk_bs],
                anchor_xy,
                gt_labels[s : s + chunk_bs],
                gt_boxes[s : s + chunk_bs],
                gt_mask[s : s + chunk_bs],
                stride_t,
                is_p3,
                pred_kpts_xy[s : s + chunk_bs] if pred_kpts_xy is not None else None,
                gt_kpts[s : s + chunk_bs] if gt_kpts is not None else None,
                gt_areas[s : s + chunk_bs] if gt_areas is not None else None,
                sigmas,
                pose_tal_weight,
            )
            for s in range(0, bs, chunk_bs)
        ]
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(len(outs[0])))


class PoseLoss(nn.Module):
    """Loss for pose: box, person score, keypoints (OKS), visibility and the predicted quality.

    With `pose_dcc`, the keypoints also get the coordinate classification loss from RTMO. The heatmap loss is optional.
    """

    def __init__(
        self,
        num_classes: int = 1,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
        strides: Sequence[int] = (8, 16, 32),
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        l1_weight: float = 0.75,
        kpt_weight: float = 12.0,
        kobj_weight: float = 1.0,
        pose_uncert_loss: str = "none",
        pose_uncert_weight: float = 0.0,
        pose_oks_iou_weight: float = 1.0,
        pose_tal_weight: float = 0.25,
        pose_cls_oks_weight: float = 0.5,
        pose_dcc: bool = False,
        pose_mle_weight: float = 5.0,
        pose_dcc_oks_weight: float = 6.0,
        pose_hm_aux_weight: float = 0.0,
        dcc_module: Optional[DynamicCoordinateClassifier] = None,
        signed_ltrb: bool = True,
        cls_loss: str = "bce",
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        small_p3_conflict: bool = False,
        small_box_boost: float = 0.0,
        nwd_weight: float = 0.0,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
    ) -> None:
        super().__init__()
        if cls_loss not in ("bce", "vfl"):
            raise ValueError(f"Unsupported cls_loss={cls_loss!r}; choose 'bce' or 'vfl'.")
        mode = str(pose_uncert_loss or "none").lower()
        if mode != "none":
            raise ValueError(f"Unsupported pose_uncert_loss={pose_uncert_loss!r}; only 'none' is supported.")
        self.num_classes = int(num_classes)
        self.num_keypoints = int(num_keypoints)
        self.strides = tuple(int(s) for s in strides)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.l1_weight = float(l1_weight)
        self.kpt_weight = float(kpt_weight)
        self.kobj_weight = float(kobj_weight)
        self.pose_dcc = bool(pose_dcc)
        self.pose_mle_weight = float(pose_mle_weight)
        self.pose_dcc_oks_weight = float(pose_dcc_oks_weight)
        self.pose_hm_aux_weight = float(pose_hm_aux_weight)
        self.proxy_target_cc = False
        # Store non-owning reference so DCC parameters live only inside model.head.dcc
        # (never duplicated inside criterion.parameters() or criterion.state_dict()).
        self._dcc_ref: List[Optional[DynamicCoordinateClassifier]] = [dcc_module]
        self.pose_uncert_mode = "none"
        self.pose_uncert_weight = 0.0
        self.pose_oks_iou_weight = float(pose_oks_iou_weight)
        self.pose_tal_weight = float(pose_tal_weight)
        self.cur_pose_tal_weight = float(pose_tal_weight)
        self.pose_cls_oks_weight = float(pose_cls_oks_weight)
        self.cur_cls_oks_weight = float(pose_cls_oks_weight)
        self.signed_ltrb = bool(signed_ltrb)
        self.cls_loss = str(cls_loss)
        self.vfl_alpha = float(vfl_alpha)
        self.vfl_gamma = float(vfl_gamma)
        self.small_p3_conflict = bool(small_p3_conflict)
        self.small_box_boost = float(small_box_boost)
        self.nwd_weight = float(nwd_weight)

        self.assigner = PoseTaskAlignedAssigner(
            topk=10,
            num_classes=self.num_classes,
            alpha=float(tal_alpha),
            beta=float(tal_beta),
            small_p3_conflict=self.small_p3_conflict,
            num_keypoints=self.num_keypoints,
        )
        self.register_buffer(
            "oks_sigmas",
            get_oks_sigmas(self.num_keypoints, device=torch.device("cpu"), dtype=torch.float32),
            persistent=False,
        )

    def set_pose_tal_weight(self, w: float) -> None:
        self.cur_pose_tal_weight = max(0.0, float(w))

    def set_cls_oks_weight(self, w: float) -> None:
        self.cur_cls_oks_weight = max(0.0, min(1.0, float(w)))

    def set_proxy_target_cc(self, enabled: bool) -> None:
        self.proxy_target_cc = bool(enabled)

    def _zero_dcc_graph(self, dcc: Optional[DynamicCoordinateClassifier], ref: torch.Tensor) -> torch.Tensor:
        z = ref.new_zeros(())
        if dcc is not None:
            for p in dcc.parameters():
                z = z + p.sum() * 0.0
        return z

    def forward(
        self,
        preds,
        gt_boxes: torch.Tensor,   # [B, M, 4] px
        gt_labels: torch.Tensor,  # [B, M, 1] long
        gt_mask: torch.Tensor,    # [B, M, 1] bool
        gt_kpts: torch.Tensor,    # [B, M, K, 3] px
        gt_areas: torch.Tensor,   # [B, M] exact COCO area in px^2
    ):
        from ly26.geometry import box_iou_aligned
        from ly26.core import bbox_nwd_xyxy

        kpt_hm_logits: Optional[torch.Tensor] = None
        kpt_pose_vecs: Optional[List[torch.Tensor]] = None
        kpt_vis_outs: Optional[List[torch.Tensor]] = None

        if self.pose_dcc:
            box_outs, cls_outs, kpt_outs, kpt_vis_outs, kpt_pose_vecs, kpt_oks_outs, kpt_hm_logits = preds
        elif len(preds) == 6:
            box_outs, cls_outs, kpt_outs, kpt_oks_outs, _, kpt_hm_logits = preds
        elif len(preds) == 5:
            box_outs, cls_outs, kpt_outs, kpt_oks_outs, _ = preds
        else:
            box_outs, cls_outs, kpt_outs, kpt_oks_outs = preds

        bs = box_outs[0].shape[0]
        device = box_outs[0].device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            anchors, stride_t = cell_centers([x.shape[-2:] for x in box_outs], self.strides, device)
            pred_dist = torch.cat([x.flatten(2) for x in box_outs], dim=2).float().transpose(1, 2)  # [B, N, 4]
            cls_cat = torch.cat([x.flatten(2) for x in cls_outs], dim=2).float()                    # [B, C, N]

            pred_oks_logits = (
                torch.cat([x.flatten(2) for x in kpt_oks_outs], dim=2).float().squeeze(1)           # [B, N]
                if kpt_oks_outs is not None
                else None
            )

            pred_ltrb = pred_dist if self.signed_ltrb else F.relu(pred_dist)
            pred_boxes_grid = boxes_from_distances(pred_ltrb, anchors.unsqueeze(0))
            pred_boxes_px = pred_boxes_grid * stride_t.unsqueeze(0)
            anchor_xy_px = anchors * stride_t  # [N, 2]

            if self.pose_dcc:
                assert kpt_vis_outs is not None and kpt_pose_vecs is not None
                proxy_cat = torch.cat([x.flatten(2) for x in kpt_outs], dim=2).float().transpose(1, 2)  # [B, N, K*2]
                proxy_xy_raw = proxy_cat.view(bs, -1, self.num_keypoints, 2)
                pred_kpt_xy = (proxy_xy_raw * 2.0 + anchors.view(1, -1, 1, 2)) * stride_t.view(1, -1, 1, 1)
                pred_kpt_vis_logits = (
                    torch.cat([x.flatten(2) for x in kpt_vis_outs], dim=2).float().transpose(1, 2)
                )  # [B, N, K]
                pose_vecs_cat = (
                    torch.cat([x.flatten(2) for x in kpt_pose_vecs], dim=2).float().transpose(1, 2)
                )  # [B, N, C_p]
            else:
                kpt_cat = torch.cat([x.flatten(2) for x in kpt_outs], dim=2).float().transpose(1, 2)  # [B, N, K*3]
                pred_kpt_xy, pred_kpt_vis_logits = decode_keypoints_raw(
                    kpt_cat, anchors, stride_t, num_keypoints=self.num_keypoints
                )
                pose_vecs_cat = None

            sigmas = self.oks_sigmas.to(device=device, dtype=torch.float32)
            gt_kpts_f = gt_kpts.float()
            gt_areas_f = gt_areas.float()

            target_boxes_px, target_labels, norm_align, fg_mask, rescued_mask, assigned_gt_idx = self.assigner(
                pred_scores=cls_cat.detach(),
                pred_boxes=pred_boxes_px.detach(),
                anchor_xy=anchor_xy_px,
                gt_labels=gt_labels,
                gt_boxes=gt_boxes.float(),
                gt_mask=gt_mask,
                stride_t=stride_t,
                pred_kpts_xy=pred_kpt_xy.detach() if self.cur_pose_tal_weight > 0.0 else None,
                gt_kpts=gt_kpts_f if self.cur_pose_tal_weight > 0.0 else None,
                gt_areas=gt_areas_f if self.cur_pose_tal_weight > 0.0 else None,
                sigmas=sigmas,
                pose_tal_weight=self.cur_pose_tal_weight,
            )

            # Gather assigned GT keypoints & exact area for all anchors [B, N, ...]
            num_gt = int(gt_boxes.shape[1])
            if num_gt > 0:
                b_idx = torch.arange(bs, device=device)[:, None]
                target_kpts = gt_kpts_f[b_idx, assigned_gt_idx]             # [B, N, K, 3]
                target_areas = gt_areas_f[b_idx, assigned_gt_idx]           # [B, N]
            else:
                target_kpts = pred_kpt_xy.new_zeros((bs, pred_kpt_xy.shape[1], self.num_keypoints, 3))
                target_areas = pred_kpt_xy.new_ones((bs, pred_kpt_xy.shape[1]))

            target_kpt_xy = target_kpts[..., :2]                            # [B, N, K, 2]
            target_vis_mask = (target_kpts[..., 2] > 0.0).float()           # [B, N, K]
            oks_live, has_kpts = compute_oks(pred_kpt_xy, target_kpt_xy, target_vis_mask, target_areas, sigmas)
            oks_det = oks_live.detach().clamp(0.0, 1.0)
            pos_has_kpts = fg_mask & has_kpts

            # Pre-run DCC on positive anchors with keypoints when pose_dcc=True so both
            # MLE loss and OKS-quality rescoring (and optional cls calibration) use DCC's OKS
            dcc = self._dcc_ref[0] if self.pose_dcc else None
            dcc_pred_xy: Optional[torch.Tensor] = None
            dcc_oks_live: Optional[torch.Tensor] = None
            dcc_x_prob = dcc_y_prob = dcc_xb = dcc_yb = dcc_sigmas = None
            oks_for_quality = oks_det

            if self.pose_dcc:
                assert dcc is not None and pose_vecs_cat is not None
                if pos_has_kpts.any():
                    pos_pv = pose_vecs_cat[pos_has_kpts]                       # [P, C_p]
                    # Detach boxes so DCC sinusoidal bin encoding never destabilizes pretrained box towers
                    pos_bx = pred_boxes_px.detach()[pos_has_kpts]              # [P, 4]
                    grids_exp = anchor_xy_px.unsqueeze(0).expand(bs, -1, -1)
                    pos_gr = grids_exp[pos_has_kpts]                           # [P, 2]
                    (
                        dcc_pred_xy,
                        dcc_x_prob,
                        dcc_y_prob,
                        dcc_xb,
                        dcc_yb,
                        dcc_sigmas,
                    ) = dcc.forward_decode(pos_pv, pos_bx, pos_gr, return_train_extras=True)
                    dcc_oks_live, _ = compute_oks(
                        dcc_pred_xy,
                        target_kpt_xy[pos_has_kpts],
                        target_vis_mask[pos_has_kpts],
                        target_areas[pos_has_kpts],
                        sigmas,
                    )
                    oks_for_quality = oks_det.clone()
                    oks_for_quality[pos_has_kpts] = dcc_oks_live.detach().clamp(0.0, 1.0)

            # Optional OKS-calibrated person cls target (strict 0-kpt fallback to pure IoU)
            if self.cur_cls_oks_weight > 0.0:
                w_co = self.cur_cls_oks_weight
                cal_align = torch.where(
                    pos_has_kpts,
                    norm_align.clamp(min=1e-6).pow(1.0 - w_co) * oks_for_quality.clamp(min=1e-6).pow(w_co),
                    norm_align,
                )
                target_align = torch.where(fg_mask, cal_align, torch.zeros_like(cal_align))
            else:
                target_align = norm_align

            # 1. Person classification loss (BCE or VFL)
            if self.cls_loss == "bce":
                norm = target_align.sum().clamp(min=1.0)
                pos_logits = cls_cat.gather(1, target_labels.unsqueeze(1)).squeeze(1)
                neg_softplus = sum(F.softplus(x.float()).sum() for x in cls_outs)
                loss_cls = (neg_softplus - (target_align * pos_logits).sum()) / norm
                fg_score = target_align
            else:
                pred_logits = cls_cat.transpose(1, 2)  # [B, N, C]
                target_scores = torch.zeros_like(pred_logits)
                target_scores.scatter_(-1, target_labels.unsqueeze(-1), target_align.unsqueeze(-1))
                norm = target_scores.sum().clamp(min=1.0)
                pred_prob = pred_logits.detach().sigmoid()
                pos_m = (target_scores > 0.0).to(pred_logits.dtype)
                vfl_w = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - pos_m) + target_scores * pos_m
                loss_cls = (F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="none") * vfl_w).sum() / norm
                fg_score = target_scores.sum(dim=-1)

            # 2. Box CIoU (+ optional NWD) + L1 (applies to all people, including num_keypoints == 0)
            fg_score = torch.where(rescued_mask, fg_score.clamp(min=0.05), fg_score)
            fg_weight = torch.where(fg_mask, fg_score, torch.zeros_like(fg_score))
            reg_weight = fg_weight
            if self.small_box_boost > 0.0:
                t_wh_px = (target_boxes_px[..., 2:] - target_boxes_px[..., :2]).clamp(min=1.0)
                t_short = t_wh_px.amin(dim=-1)
                boost = (32.0 / t_short).pow(self.small_box_boost).clamp(min=1.0, max=2.2)
                reg_weight = fg_weight * boost
            reg_norm = reg_weight.sum().clamp(min=1.0)

            target_boxes_grid = target_boxes_px / stride_t.unsqueeze(0)
            ciou = box_iou_aligned(pred_boxes_grid, target_boxes_grid, complete=True)
            box_err = 1.0 - ciou
            if self.nwd_weight > 0.0:
                nwd = bbox_nwd_xyxy(pred_boxes_px, target_boxes_px, c=12.8)
                box_err = (1.0 - self.nwd_weight) * box_err + self.nwd_weight * (1.0 - nwd)
            loss_box = (box_err * reg_weight).sum() / reg_norm

            target_ltrb = distances_from_boxes(target_boxes_grid, anchors.unsqueeze(0))
            if not self.signed_ltrb:
                target_ltrb = target_ltrb.clamp(min=0.0)
            l1_per_anchor = F.l1_loss(pred_ltrb, target_ltrb, reduction="none").mean(dim=-1)
            loss_l1 = (l1_per_anchor * reg_weight).sum() / reg_norm

            # 3. Keypoint Localization (Direct OKS or DCC MLE + DCC OKS + Proxy OKS) & Visibility BCE
            kpt_pos_w = torch.where(pos_has_kpts, fg_weight, torch.zeros_like(fg_weight))
            kpt_norm = kpt_pos_w.sum().clamp(min=1.0)

            kobj_bce = F.binary_cross_entropy_with_logits(
                pred_kpt_vis_logits, target_vis_mask, reduction="none"
            ).mean(dim=-1)
            loss_kobj = (kobj_bce * kpt_pos_w).sum() / kpt_norm + pred_kpt_vis_logits.sum() * 0.0

            loss_dcc_oks = loss_kobj.new_zeros(())
            if self.pose_dcc:
                assert dcc is not None and pose_vecs_cat is not None
                if pos_has_kpts.any() and dcc_pred_xy is not None and dcc_oks_live is not None:
                    pos_w = kpt_pos_w[pos_has_kpts]
                    pos_gt_xy = target_kpt_xy[pos_has_kpts]
                    pos_vis = target_vis_mask[pos_has_kpts]
                    pos_area = target_areas[pos_has_kpts]

                    loss_mle = dcc.mle_cc_loss(
                        dcc_x_prob, dcc_y_prob, dcc_xb, dcc_yb,
                        pos_gt_xy, pos_vis, pos_area, dcc_sigmas, pos_w, kpt_norm,
                    )
                    loss_dcc_oks = ((1.0 - dcc_oks_live) * pos_w).sum() / kpt_norm

                    # Proxy regression loss: GT targets in Stage 1, or RTMO DCC distillation in Stage 2
                    if self.proxy_target_cc:
                        pos_reg_xy = pred_kpt_xy[pos_has_kpts]
                        with torch.no_grad():
                            diff_cc = torch.norm(dcc_pred_xy.detach() - pos_gt_xy, dim=-1)
                            diff_reg = torch.norm(pos_reg_xy.detach() - pos_gt_xy, dim=-1)
                            better_cc = (diff_reg > diff_cc).float()
                            distill_vis = pos_vis * better_cc
                        oks_distill, has_d = compute_oks(
                            pos_reg_xy, dcc_pred_xy.detach(), distill_vis, pos_area, sigmas
                        )
                        d_w = torch.where(has_d, pos_w, torch.zeros_like(pos_w))
                        loss_proxy = ((1.0 - oks_distill) * d_w).sum() / d_w.sum().clamp(min=1.0)
                    else:
                        loss_proxy = ((1.0 - oks_live) * kpt_pos_w).sum() / kpt_norm

                    loss_kpt = (
                        loss_proxy
                        + pred_kpt_xy.sum() * 0.0
                        + pose_vecs_cat.sum() * 0.0
                        + self._zero_dcc_graph(dcc, pred_kpt_xy)
                    )
                    loss_uncert = loss_mle + self._zero_dcc_graph(dcc, pred_kpt_xy)
                else:
                    loss_kpt = pred_kpt_xy.sum() * 0.0 + pose_vecs_cat.sum() * 0.0 + self._zero_dcc_graph(dcc, pred_kpt_xy)
                    loss_uncert = self._zero_dcc_graph(dcc, pred_kpt_xy)
                uncert_gain = self.pose_mle_weight
            else:
                loss_kpt = ((1.0 - oks_live) * kpt_pos_w).sum() / kpt_norm + pred_kpt_xy.sum() * 0.0
                loss_uncert = loss_kpt.new_zeros(())
                uncert_gain = 0.0

            # 4. Tiny Post-NMS OKS-Quality Rescoring Head BCE Loss (DCC OKS in DCC mode, Direct OKS otherwise)
            if pred_oks_logits is not None and self.pose_oks_iou_weight > 0.0:
                oks_iou_bce = F.binary_cross_entropy_with_logits(
                    pred_oks_logits, oks_for_quality, reduction="none"
                )
                loss_oks_iou = (oks_iou_bce * kpt_pos_w).sum() / kpt_norm + pred_oks_logits.sum() * 0.0
            elif pred_oks_logits is not None:
                loss_oks_iou = pred_oks_logits.sum() * 0.0
            else:
                loss_oks_iou = loss_kpt.new_zeros(())

            # 5. Optional training-only P3 17-channel Gaussian Keypoint Heatmap Aux Loss
            if kpt_hm_logits is not None and self.pose_hm_aux_weight > 0.0:
                loss_hm_aux = keypoint_heatmap_focal_loss(
                    kpt_hm_logits, gt_kpts_f, gt_areas_f, gt_mask, stride=8.0
                )
            elif kpt_hm_logits is not None:
                loss_hm_aux = kpt_hm_logits.sum() * 0.0
            else:
                loss_hm_aux = loss_kpt.new_zeros(())

            total = (
                self.box_weight * loss_box
                + self.cls_weight * loss_cls
                + self.l1_weight * loss_l1
                + self.kpt_weight * loss_kpt
                + self.pose_dcc_oks_weight * loss_dcc_oks
                + self.kobj_weight * loss_kobj
                + uncert_gain * loss_uncert
                + self.pose_oks_iou_weight * loss_oks_iou
                + self.pose_hm_aux_weight * loss_hm_aux
            )
            kpt_log = loss_dcc_oks.detach() if self.pose_dcc else loss_kpt.detach()
            return total, (
                total.detach(),
                loss_box.detach(),
                loss_cls.detach(),
                loss_l1.detach(),
                kpt_log,
                loss_kobj.detach(),
                loss_uncert.detach(),
                loss_oks_iou.detach(),
            )


# =============================================================================
# 5. Keypoint-Aware Transforms, Datasets, Collate & GPU Aug
# =============================================================================

def _zero_invisible_kpts_np(kpts: np.ndarray) -> np.ndarray:
    """Enforce invariant: whenever visibility v <= 0, zero (x, y, v)."""
    if len(kpts) == 0:
        return kpts
    inv = kpts[..., 2] <= 0.0
    if np.any(inv):
        kpts[inv] = 0.0
    return kpts


def letterbox_pose_np(
    img: np.ndarray,
    boxes: np.ndarray,
    kpts: np.ndarray,
    areas: np.ndarray,
    imgsz: int,
    pad_val: int = 114,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Aspect-preserving resize + center pad synchronized across image, boxes, keypoints, and COCO areas."""
    h, w = img.shape[:2]
    r = min(imgsz / float(h), imgsz / float(w))
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    if (nw, nh) != (w, h):
        if cv2 is not None:
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    else:
        resized = img
    canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.uint8)
    px = (imgsz - nw) // 2
    py = (imgsz - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized

    if len(boxes) > 0:
        b = boxes.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * r + px
        b[:, [1, 3]] = b[:, [1, 3]] * r + py
        k = kpts.copy()
        vis = k[..., 2] > 0.0
        k[..., 0] = np.where(vis, k[..., 0] * r + px, 0.0)
        k[..., 1] = np.where(vis, k[..., 1] * r + py, 0.0)
        k[..., 2] = np.where(vis, k[..., 2], 0.0)
        a = areas.copy() * (r * r)
    else:
        b = np.zeros((0, 4), dtype=np.float32)
        k = np.zeros((0, kpts.shape[1] if kpts.ndim == 3 else COCO17_NUM_KEYPOINTS, 3), dtype=np.float32)
        a = np.zeros((0,), dtype=np.float32)
    return canvas, b, k, a, float(r), float(px), float(py)


def _apply_affine_pose(
    img: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    kpts: np.ndarray,
    areas: np.ndarray,
    imgsz: int,
    scale_jitter: float = 0.5,
    translate_jitter: float = 0.1,
    scale_min: float = 0.0,
    scale_max: float = 0.0,
    degrees: float = 0.0,
    pad_val: int = 114,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random scale/translate/(optional rotation) affine warp synchronized for boxes, keypoints & COCO areas."""
    h_in, w_in = img.shape[:2]
    if scale_min > 0.0 and scale_max > 0.0:
        s_lo, s_hi = float(scale_min), float(scale_max)
    else:
        s_lo = max(0.1, 1.0 - float(scale_jitter))
        s_hi = 1.0 + float(scale_jitter)
    scale = random.uniform(s_lo, s_hi) if s_hi > s_lo else s_lo
    angle = random.uniform(-float(degrees), float(degrees)) if float(degrees) > 0.0 else 0.0
    tx = random.uniform(-float(translate_jitter), float(translate_jitter)) * imgsz
    ty = random.uniform(-float(translate_jitter), float(translate_jitter)) * imgsz

    rad = math.radians(angle)
    ca = math.cos(rad) * scale
    sa = math.sin(rad) * scale
    cx_in, cy_in = 0.5 * w_in, 0.5 * h_in
    cx_out, cy_out = 0.5 * imgsz + tx, 0.5 * imgsz + ty
    M = np.array(
        [
            [ca, -sa, cx_out - (ca * cx_in - sa * cy_in)],
            [sa, ca, cy_out - (sa * cx_in + ca * cy_in)],
        ],
        dtype=np.float32,
    )

    if cv2 is not None:
        out_img = cv2.warpAffine(
            img,
            M,
            (imgsz, imgsz),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(pad_val, pad_val, pad_val),
        )
    else:
        # Pure-PIL fallback for environments without cv2
        M_inv = np.linalg.inv(np.vstack([M, [0.0, 0.0, 1.0]]))[:2].reshape(-1).tolist()
        out_img = np.asarray(
            Image.fromarray(img).transform(
                (imgsz, imgsz),
                Image.AFFINE,
                M_inv,
                resample=Image.BILINEAR,
                fillcolor=(pad_val, pad_val, pad_val),
            ),
            dtype=np.uint8,
        )

    n_k = kpts.shape[1] if kpts.ndim == 3 else COCO17_NUM_KEYPOINTS
    if len(boxes) == 0:
        return (
            out_img,
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, n_k, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    # Transform 4 box corners accurately under scale/rotation/translation
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    corners = np.stack(
        [
            np.stack([x1, y1], axis=-1),
            np.stack([x2, y1], axis=-1),
            np.stack([x2, y2], axis=-1),
            np.stack([x1, y2], axis=-1),
        ],
        axis=1,
    )  # [N, 4, 2]
    c_t = corners @ M[:, :2].T + M[:, 2]
    nb = np.stack(
        [
            c_t[..., 0].min(axis=1),
            c_t[..., 1].min(axis=1),
            c_t[..., 0].max(axis=1),
            c_t[..., 1].max(axis=1),
        ],
        axis=-1,
    ).astype(np.float32)
    nb[:, [0, 2]] = np.clip(nb[:, [0, 2]], 0.0, float(imgsz))
    nb[:, [1, 3]] = np.clip(nb[:, [1, 3]], 0.0, float(imgsz))
    bw = nb[:, 2] - nb[:, 0]
    bh = nb[:, 3] - nb[:, 1]
    keep = (bw >= 2.0) & (bh >= 2.0)
    if not np.any(keep):
        return (
            out_img,
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, n_k, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    nb = nb[keep]
    nl = labels[keep]
    nk = kpts[keep].copy()
    na = areas[keep].copy() * (scale * scale)
    # Clamp area for heavily clipped edge persons so OKS denominator stays accurate
    box_area = np.maximum(1.0, (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1]))
    na = np.minimum(na, box_area).astype(np.float32)

    vis = nk[..., 2] > 0.0
    kxy = nk[..., :2] @ M[:, :2].T + M[:, 2]
    in_bounds = (
        (kxy[..., 0] >= 0.0)
        & (kxy[..., 0] < float(imgsz))
        & (kxy[..., 1] >= 0.0)
        & (kxy[..., 1] < float(imgsz))
    )
    valid_k = vis & in_bounds
    nk[..., 0] = np.where(valid_k, kxy[..., 0], 0.0)
    nk[..., 1] = np.where(valid_k, kxy[..., 1], 0.0)
    nk[..., 2] = np.where(valid_k, nk[..., 2], 0.0)
    return out_img, nb, nl, nk, na


def hflip_pose_np(
    img: np.ndarray,
    boxes: np.ndarray,
    kpts: np.ndarray,
    flip_idx: Sequence[int] = COCO17_FLIP_IDX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU synchronized horizontal flip: flips image, boxes, keypoint x, swaps L/R joints, zeros v==0."""
    w = float(img.shape[1])
    img_f = np.ascontiguousarray(img[:, ::-1])
    b_f = boxes.copy()
    if len(b_f) > 0:
        x1_old = b_f[:, 0].copy()
        b_f[:, 0] = w - b_f[:, 2]
        b_f[:, 2] = w - x1_old
    k_f = kpts.copy()
    if len(k_f) > 0:
        w_max = float(img.shape[1] - 1)
        vis = k_f[..., 2] > 0.0
        k_f[..., 0] = np.where(vis, w_max - k_f[..., 0], 0.0)
        k_f[..., 1] = np.where(vis, k_f[..., 1], 0.0)
        k_f[..., 2] = np.where(vis, k_f[..., 2], 0.0)
        k_f = k_f[:, list(flip_idx), :]
    return img_f, b_f, k_f


class BasePoseDataset(Dataset):
    """
    Base class for 2D Pose datasets supporting keypoint-aware 4-image Mosaic, MixUp,
    affine scale/translate/(rotation), and synchronized CPU/GPU horizontal flip with
    left-right keypoint permutation.
    """

    def __init__(
        self,
        imgsz: int = 640,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.0,
        scale_jitter: float = 0.5,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        degrees: float = 0.0,
        gpu_augment: bool = True,
        hsv_aug: bool = True,
        hflip_aug: bool = True,
        hwc_output: bool = False,
    ) -> None:
        self.imgsz = int(imgsz)
        self.num_keypoints = int(num_keypoints)
        self.flip_idx = get_flip_indices(self.num_keypoints)
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob) if augment else 0.0
        self.mixup_prob = float(mixup_prob) if augment else 0.0
        self.scale_jitter = float(scale_jitter)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.clean_scale_jitter = float(clean_scale_jitter)
        self.translate_jitter = float(translate_jitter)
        self.degrees = float(degrees)
        self.gpu_augment = bool(gpu_augment)
        self.hsv_aug = bool(hsv_aug)
        self.hflip_aug = bool(hflip_aug)
        self.hwc_output = bool(hwc_output)
        self.copy_paste_prob = 0.0  # exposed for endgame aug switcher parity

    def load_raw_pose_np(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        raise NotImplementedError

    def _load_mosaic4_pose(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = self.imgsz
        yc = int(random.uniform(0.5 * s, 1.5 * s))
        xc = int(random.uniform(0.5 * s, 1.5 * s))
        indices = [idx] + [random.randint(0, len(self) - 1) for _ in range(3)]
        mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        all_boxes, all_labels, all_kpts, all_areas = [], [], [], []

        for i, sample_idx in enumerate(indices):
            img, boxes, labels, kpts, areas, _ = self.load_raw_pose_np(sample_idx)
            h, w = img.shape[:2]
            r = min(s / float(h), s / float(w))
            if abs(r - 1.0) > 1e-3:
                nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
                if cv2 is not None:
                    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                else:
                    img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
                if len(boxes) > 0:
                    boxes = boxes * r
                    vis = kpts[..., 2] > 0.0
                    kpts = kpts.copy()
                    kpts[..., 0] = np.where(vis, kpts[..., 0] * r, 0.0)
                    kpts[..., 1] = np.where(vis, kpts[..., 1] * r, 0.0)
                    areas = areas * (r * r)
                h, w = nh, nw

            (x1, y1, x2, y2), (shift_x, shift_y) = mosaic_tile(i, (xc, yc), (w, h), (s * 2, s * 2))
            mosaic_img[y1:y2, x1:x2] = img[y1 - shift_y:y2 - shift_y, x1 - shift_x:x2 - shift_x]

            if len(boxes) > 0:
                b = boxes.copy()
                b[:, [0, 2]] += shift_x
                b[:, [1, 3]] += shift_y
                # Clip to this tile's visible region so out-of-tile joints aren't leaked onto neighbor tiles
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], float(x1), float(x2))
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], float(y1), float(y2))
                keep = ((b[:, 2] - b[:, 0]) >= 2.0) & ((b[:, 3] - b[:, 1]) >= 2.0)
                if np.any(keep):
                    b = b[keep]
                    l = labels[keep]
                    k = kpts[keep].copy()
                    a = areas[keep].copy()
                    vis = k[..., 2] > 0.0
                    kx = k[..., 0] + shift_x
                    ky = k[..., 1] + shift_y
                    in_tile = (kx >= float(x1)) & (kx < float(x2)) & (ky >= float(y1)) & (ky < float(y2))
                    valid_k = vis & in_tile
                    k[..., 0] = np.where(valid_k, kx, 0.0)
                    k[..., 1] = np.where(valid_k, ky, 0.0)
                    k[..., 2] = np.where(valid_k, k[..., 2], 0.0)
                    box_area = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
                    a = np.minimum(a, box_area).astype(np.float32)
                    all_boxes.append(b)
                    all_labels.append(l)
                    all_kpts.append(k)
                    all_areas.append(a)

        if all_boxes:
            mb = np.concatenate(all_boxes, axis=0)
            ml = np.concatenate(all_labels, axis=0)
            mk = np.concatenate(all_kpts, axis=0)
            ma = np.concatenate(all_areas, axis=0)
        else:
            mb = np.zeros((0, 4), dtype=np.float32)
            ml = np.zeros((0,), dtype=np.int64)
            mk = np.zeros((0, self.num_keypoints, 3), dtype=np.float32)
            ma = np.zeros((0,), dtype=np.float32)

        return _apply_affine_pose(
            mosaic_img, mb, ml, mk, ma,
            imgsz=s,
            scale_jitter=self.scale_jitter,
            translate_jitter=self.translate_jitter,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            degrees=self.degrees,
        )

    def _to_tensor_sample(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
        kpts: np.ndarray,
        areas: np.ndarray,
        meta: Dict[str, Any],
    ):
        if self.hwc_output:
            img_t = torch.from_numpy(np.ascontiguousarray(img))
        else:
            img_t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return (
            img_t,
            torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)),
            meta,
            torch.from_numpy(np.ascontiguousarray(kpts, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(areas, dtype=np.float32)),
        )

    def __getitem__(self, idx: int):
        if self.augment and random.random() < self.mosaic_prob:
            img, boxes, labels, kpts, areas = self._load_mosaic4_pose(idx)
            if self.mixup_prob > 0.0 and random.random() < self.mixup_prob:
                img2, b2, l2, k2, a2 = self._load_mosaic4_pose(random.randint(0, len(self) - 1))
                lam = float(np.random.beta(32.0, 32.0))
                img = np.clip(img.astype(np.float32) * lam + img2.astype(np.float32) * (1.0 - lam), 0, 255).astype(np.uint8)
                if len(b2) > 0:
                    boxes = np.concatenate([boxes, b2], axis=0) if len(boxes) > 0 else b2
                    labels = np.concatenate([labels, l2], axis=0) if len(labels) > 0 else l2
                    kpts = np.concatenate([kpts, k2], axis=0) if len(kpts) > 0 else k2
                    areas = np.concatenate([areas, a2], axis=0) if len(areas) > 0 else a2
            meta = {"img_id": idx, "scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "orig_h": self.imgsz, "orig_w": self.imgsz}
        else:
            img_raw, boxes, labels, kpts, areas, img_id = self.load_raw_pose_np(idx)
            oh, ow = img_raw.shape[:2]
            img, boxes, kpts, areas, scale, px, py = letterbox_pose_np(img_raw, boxes, kpts, areas, self.imgsz)
            if self.augment and (self.clean_scale_jitter > 0.0 or self.degrees > 0.0):
                img, boxes, labels, kpts, areas = _apply_affine_pose(
                    img, boxes, labels, kpts, areas,
                    imgsz=self.imgsz,
                    scale_jitter=self.clean_scale_jitter,
                    translate_jitter=min(0.05, self.translate_jitter),
                    degrees=self.degrees,
                )
            meta = {"img_id": int(img_id), "scale": scale, "pad_x": px, "pad_y": py, "orig_h": oh, "orig_w": ow}

        if self.augment and not self.gpu_augment:
            if self.hflip_aug and random.random() < 0.5:
                img, boxes, kpts = hflip_pose_np(img, boxes, kpts, flip_idx=self.flip_idx)
            if self.hsv_aug:
                v_gain = random.uniform(0.65, 1.35)
                s_gain = random.uniform(0.50, 1.50)
                f = img.astype(np.float32)
                gray = f.mean(axis=2, keepdims=True)
                img = np.clip((gray + (f - gray) * s_gain) * v_gain, 0.0, 255.0).astype(np.uint8)

        return self._to_tensor_sample(img, boxes, labels, kpts, areas, meta)


class COCOPoseDataset(BasePoseDataset):
    """COCO 2017 person keypoints.

    People without labelled keypoints stay, for the box and the score. Training uses every image with people and some
    without (`pose_bg_ratio`).
    """

    def __init__(
        self,
        images_dir: str | Path,
        ann_json: str | Path,
        imgsz: int = 640,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.0,
        scale_jitter: float = 0.5,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        degrees: float = 0.0,
        filter_empty: bool = True,
        pose_bg_ratio: float = 0.05,
        seed: int = 42,
        gpu_augment: bool = True,
        ram_cache: bool = False,
        hwc_output: bool = False,
        max_images: int = 0,
    ) -> None:
        super().__init__(
            imgsz=imgsz,
            num_keypoints=COCO17_NUM_KEYPOINTS,
            augment=augment,
            mosaic_prob=mosaic_prob,
            mixup_prob=mixup_prob,
            scale_jitter=scale_jitter,
            scale_min=scale_min,
            scale_max=scale_max,
            clean_scale_jitter=clean_scale_jitter,
            translate_jitter=translate_jitter,
            degrees=degrees,
            gpu_augment=gpu_augment,
            hwc_output=hwc_output,
        )
        self.images_dir = Path(images_dir)
        self.num_classes = 1
        with open(ann_json, "r", encoding="utf-8") as f:
            coco = json.load(f)

        anns_by_img: Dict[int, List[Tuple[List[float], np.ndarray, float]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) or int(ann.get("category_id", -1)) != COCO_PERSON_CAT_ID:
                continue
            bx, by, bw, bh = ann["bbox"]
            if bw <= 1.0 or bh <= 1.0:
                continue
            raw_k = ann.get("keypoints")
            if raw_k and len(raw_k) == COCO17_NUM_KEYPOINTS * 3:
                k_arr = np.asarray(raw_k, dtype=np.float32).reshape(COCO17_NUM_KEYPOINTS, 3)
                k_arr = _zero_invisible_kpts_np(k_arr)
            else:
                k_arr = np.zeros((COCO17_NUM_KEYPOINTS, 3), dtype=np.float32)
            area_val = float(ann.get("area", 0.0) or 0.0)
            if area_val <= 0.0:
                area_val = 0.53 * float(bw) * float(bh)
            anns_by_img.setdefault(int(ann["image_id"]), []).append(
                ([float(bx), float(by), float(bx + bw), float(by + bh)], k_arr, area_val)
            )

        all_images = coco.get("images", [])
        pos_images = []
        bg_images = []
        for info in all_images:
            iid = int(info["id"])
            if anns_by_img.get(iid):
                pos_images.append(info)
            else:
                bg_images.append(info)

        if filter_empty:
            selected = list(pos_images)
            bg_frac = max(0.0, min(1.0, float(pose_bg_ratio)))
            if bg_frac > 0.0 and bg_images:
                rng = random.Random(int(seed))
                bg_shuf = list(bg_images)
                rng.shuffle(bg_shuf)
                n_bg = min(len(bg_shuf), max(1, int(round(len(pos_images) * bg_frac))))
                selected.extend(bg_shuf[:n_bg])
        else:
            selected = list(all_images)

        if max_images > 0:
            selected = selected[: int(max_images)]

        sample_ids: List[int] = []
        sample_fnames: List[str] = []
        ann_boxes: List[List[float]] = []
        ann_kpts: List[np.ndarray] = []
        ann_areas: List[float] = []
        img_offs: List[int] = [0]

        for info in selected:
            iid = int(info["id"])
            w_img = float(info.get("width", 1e6))
            h_img = float(info.get("height", 1e6))
            sample_ids.append(iid)
            sample_fnames.append(str(info["file_name"]))
            for box, k_arr, area_val in anns_by_img.get(iid, []):
                # Clip visible keypoints to image bounds
                k_clean = k_arr.copy()
                vis = k_clean[:, 2] > 0.0
                if np.any(vis):
                    k_clean[vis, 0] = np.clip(k_clean[vis, 0], 0.0, w_img)
                    k_clean[vis, 1] = np.clip(k_clean[vis, 1], 0.0, h_img)
                ann_boxes.append(box)
                ann_kpts.append(k_clean)
                ann_areas.append(area_val)
            img_offs.append(len(ann_boxes))

        self.sample_ids = np.asarray(sample_ids, dtype=np.int64)
        self.sample_fnames = tuple(sample_fnames)
        self._img_ann_offs = np.asarray(img_offs, dtype=np.int64)
        self._ann_boxes = (
            np.asarray(ann_boxes, dtype=np.float32).reshape(-1, 4)
            if ann_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        self._ann_kpts = (
            np.stack(ann_kpts, axis=0).astype(np.float32)
            if ann_kpts
            else np.zeros((0, COCO17_NUM_KEYPOINTS, 3), dtype=np.float32)
        )
        self._ann_areas = (
            np.asarray(ann_areas, dtype=np.float32)
            if ann_areas
            else np.zeros((0,), dtype=np.float32)
        )

        self.jpeg_cache: Optional[List[bytes]] = None
        if ram_cache:
            self.jpeg_cache = [(self.images_dir / fn).read_bytes() for fn in self.sample_fnames]

    def __len__(self) -> int:
        return len(self.sample_fnames)

    def load_raw_pose_np(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        from ly26.core import _load_rgb_fast

        img_id = int(self.sample_ids[idx])
        raw_bytes = self.jpeg_cache[idx] if self.jpeg_cache is not None else None
        img_np = _load_rgb_fast(self.images_dir / self.sample_fnames[idx], raw_bytes=raw_bytes)
        a0, a1 = int(self._img_ann_offs[idx]), int(self._img_ann_offs[idx + 1])
        if a1 > a0:
            boxes = self._ann_boxes[a0:a1].copy()
            labels = np.zeros((a1 - a0,), dtype=np.int64)
            kpts = self._ann_kpts[a0:a1].copy()
            areas = self._ann_areas[a0:a1].copy()
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
            kpts = np.zeros((0, COCO17_NUM_KEYPOINTS, 3), dtype=np.float32)
            areas = np.zeros((0,), dtype=np.float32)
        return img_np, boxes, labels, kpts, areas, img_id


class SyntheticPoseDataset(BasePoseDataset):
    """
    Deterministic zero-download synthetic 2D pose dataset for unit/smoke tests.
    Draws 1-3 stick-figure people with 17 anatomical keypoints (and occasional
    `num_keypoints == 0` crowd-free person instances to exercise the 0-kpt guard).
    """

    # Normalized (u, v) body template inside a person bounding box for COCO-17 joints
    _TEMPLATE_UV: Tuple[Tuple[float, float], ...] = (
        (0.50, 0.10),  # 0: nose
        (0.55, 0.08),  # 1: left_eye
        (0.45, 0.08),  # 2: right_eye
        (0.60, 0.10),  # 3: left_ear
        (0.40, 0.10),  # 4: right_ear
        (0.68, 0.25),  # 5: left_shoulder
        (0.32, 0.25),  # 6: right_shoulder
        (0.78, 0.45),  # 7: left_elbow
        (0.22, 0.45),  # 8: right_elbow
        (0.84, 0.62),  # 9: left_wrist
        (0.16, 0.62),  # 10: right_wrist
        (0.62, 0.56),  # 11: left_hip
        (0.38, 0.56),  # 12: right_hip
        (0.64, 0.76),  # 13: left_knee
        (0.36, 0.76),  # 14: right_knee
        (0.66, 0.94),  # 15: left_ankle
        (0.34, 0.94),  # 16: right_ankle
    )

    def __init__(
        self,
        num_samples: int = 64,
        imgsz: int = 320,
        seed: int = 42,
        augment: bool = False,
        num_keypoints: int = COCO17_NUM_KEYPOINTS,
    ) -> None:
        super().__init__(
            imgsz=imgsz,
            num_keypoints=num_keypoints,
            augment=augment,
            mosaic_prob=0.5 if augment else 0.0,
            mixup_prob=0.0,
            scale_jitter=0.25,
            translate_jitter=0.05,
            gpu_augment=False,
        )
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.num_classes = 1

    def __len__(self) -> int:
        return self.num_samples

    def load_raw_pose_np(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        rng = np.random.default_rng(self.seed + idx)
        s = self.imgsz
        img = rng.integers(20, 60, size=(s, s, 3), dtype=np.uint8)
        n_people = int(rng.integers(1, 4))
        boxes, kpts, areas = [], [], []
        for pi in range(n_people):
            bw = int(rng.integers(max(24, s // 7), max(40, s // 3)))
            bh = int(rng.integers(max(40, s // 4), max(64, int(s * 0.65))))
            x1 = int(rng.integers(4, max(5, s - bw - 4)))
            y1 = int(rng.integers(4, max(5, s - bh - 4)))
            x2, y2 = x1 + bw, y1 + bh
            color = rng.integers(140, 245, size=(3,), dtype=np.uint8)
            img[y1:y2, x1:x2] = (img[y1:y2, x1:x2].astype(np.int32) + color) // 2

            k_arr = np.zeros((self.num_keypoints, 3), dtype=np.float32)
            # Exercise the 0-keypoint person guard on ~20% of multi-person extras
            if pi > 0 and rng.random() < 0.2:
                pass
            else:
                for ki in range(self.num_keypoints):
                    u, v = self._TEMPLATE_UV[ki % len(self._TEMPLATE_UV)]
                    kx = float(x1 + u * bw)
                    ky = float(y1 + v * bh)
                    vis = 2.0 if rng.random() > 0.1 else 0.0
                    if vis > 0.0:
                        k_arr[ki] = (kx, ky, vis)
                        ix, iy = int(round(kx)), int(round(ky))
                        img[max(0, iy - 2) : min(s, iy + 3), max(0, ix - 2) : min(s, ix + 3)] = (255, 220, 60)
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            kpts.append(k_arr)
            areas.append(0.53 * float(bw * bh))

        return (
            img,
            np.asarray(boxes, dtype=np.float32),
            np.zeros((len(boxes),), dtype=np.int64),
            np.stack(kpts, axis=0).astype(np.float32),
            np.asarray(areas, dtype=np.float32),
            int(idx + 1),
        )


def collate_pose_batch(batch):
    """Pad variable-length GT boxes, labels, keypoints [B, M, K, 3], and exact COCO areas [B, M]."""
    imgs = torch.stack([b[0] for b in batch], dim=0)
    metas = [b[3] for b in batch]
    max_gt = max((len(b[1]) for b in batch), default=0)
    bs = len(batch)
    num_k = int(batch[0][4].shape[1]) if batch[0][4].ndim == 3 else COCO17_NUM_KEYPOINTS

    gt_boxes = torch.zeros((bs, max_gt, 4), dtype=torch.float32)
    gt_labels = torch.zeros((bs, max_gt, 1), dtype=torch.long)
    gt_mask = torch.zeros((bs, max_gt, 1), dtype=torch.bool)
    gt_kpts = torch.zeros((bs, max_gt, num_k, 3), dtype=torch.float32)
    gt_areas = torch.zeros((bs, max_gt), dtype=torch.float32)

    for i, (_, boxes, labels, _, kpts, areas) in enumerate(batch):
        n = len(boxes)
        if n > 0:
            gt_boxes[i, :n] = boxes
            gt_labels[i, :n, 0] = labels
            gt_mask[i, :n, 0] = True
            gt_kpts[i, :n] = kpts
            gt_areas[i, :n] = areas
    return imgs, gt_boxes, gt_labels, gt_mask, gt_kpts, gt_areas, metas


@torch.no_grad()
def gpu_prepare_pose_batch(
    imgs: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_mask: torch.Tensor,
    gt_kpts: torch.Tensor,
    gt_areas: torch.Tensor,
    device: torch.device,
    imgsz: int,
    augment: bool = False,
    channels_last: bool = False,
    hsv_aug: bool = True,
    hflip_aug: bool = True,
    flip_idx: Optional[Sequence[int]] = None,
):
    """
    Async GPU transfer + /255.0 + HSV jitter + synchronized branchless HFlip that flips
    image, boxes, keypoint x-coordinates, swaps left/right keypoint slots via `COCO17_FLIP_IDX`,
    and zeroes (kx, ky) wherever visibility v <= 0.
    """
    imgs = imgs.to(device, non_blocking=True)
    if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
        imgs = imgs.permute(0, 3, 1, 2)
    gt_boxes = gt_boxes.to(device, non_blocking=True)
    gt_labels = gt_labels.to(device, non_blocking=True)
    gt_mask = gt_mask.to(device, non_blocking=True)
    gt_kpts = gt_kpts.to(device, non_blocking=True)
    gt_areas = gt_areas.to(device, non_blocking=True)

    if imgs.dtype == torch.uint8:
        imgs = imgs.float().mul_(1.0 / 255.0)

    if augment:
        b = imgs.shape[0]
        if hsv_aug:
            v = torch.empty((b, 1, 1, 1), device=device).uniform_(0.65, 1.35)
            s = torch.empty((b, 1, 1, 1), device=device).uniform_(0.50, 1.50)
            c_gain = torch.empty((b, 3, 1, 1), device=device).uniform_(0.94, 1.06)
            gray = imgs.mean(dim=1, keepdim=True)
            imgs = ((gray + (imgs - gray) * s) * v * c_gain).clamp_(0.0, 1.0)

        if hflip_aug:
            flip = torch.rand((b,), device=device) < 0.5
            imgs = torch.where(flip.view(b, 1, 1, 1), imgs.flip(-1), imgs)
            if gt_boxes.shape[1] > 0:
                x1_f = float(imgsz) - gt_boxes[..., 2]
                x2_f = float(imgsz) - gt_boxes[..., 0]
                flipped_boxes = torch.stack((x1_f, gt_boxes[..., 1], x2_f, gt_boxes[..., 3]), dim=-1)
                gt_boxes = torch.where(flip.view(b, 1, 1), flipped_boxes, gt_boxes)

                num_k = int(gt_kpts.shape[2])
                f_idx = tuple(flip_idx) if flip_idx is not None else get_flip_indices(num_k)
                flip_idx_t = torch.tensor(f_idx, device=device, dtype=torch.long)
                vis = gt_kpts[..., 2] > 0.0
                kx_f = torch.where(vis, float(imgsz - 1) - gt_kpts[..., 0], torch.zeros_like(gt_kpts[..., 0]))
                ky_f = torch.where(vis, gt_kpts[..., 1], torch.zeros_like(gt_kpts[..., 1]))
                kv_f = torch.where(vis, gt_kpts[..., 2], torch.zeros_like(gt_kpts[..., 2]))
                flipped_kpts = torch.stack((kx_f, ky_f, kv_f), dim=-1).index_select(2, flip_idx_t)
                gt_kpts = torch.where(flip.view(b, 1, 1, 1), flipped_kpts, gt_kpts)

    if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
        imgs = imgs.to(memory_format=torch.channels_last)
    return imgs, gt_boxes, gt_labels, gt_mask, gt_kpts, gt_areas


def resolve_coco_split_dir(root: Path, split: str) -> Path:
    """Resolve COCO image split directory supporting both `<root>/<split>` and `<root>/images/<split>`."""
    direct = root / split
    if direct.is_dir():
        return direct
    nested = root / "images" / split
    if nested.is_dir():
        return nested
    return direct


def resolve_coco_root(data_dir: Path) -> Path:
    """
    Resolve COCO 2017 directory supporting:
      - direct COCO root (`<data_dir>/annotations` + `val2017` or `images/val2017`), and
      - standard nested layout (`<data_dir>/coco2017` via `prepare_coco2017`).
    """
    if (data_dir / "annotations").is_dir() and (
        (data_dir / "val2017").is_dir() or (data_dir / "images" / "val2017").is_dir()
    ):
        return data_dir
    from ly26.core import prepare_coco2017

    return prepare_coco2017(data_dir)


# =============================================================================
# 6. Post-Processing (Standard NMS + OKS Rescoring) & Official COCOeval Keypoints
# =============================================================================

@torch.no_grad()
def postprocess_pose(
    boxes_xyxy: torch.Tensor,               # [B, N, 4]
    scores: torch.Tensor,                   # [B, N, C]
    keypoints: torch.Tensor,                # [B, N, K, 3]
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    pose_oks: Optional[torch.Tensor] = None,  # optional [B, N, 1] predicted OKS in [0, 1]
):
    """Standard NMS (o2m) keeping matched keypoints and optional OKS-quality predictions."""
    results = []
    has_oks = pose_oks is not None
    oks_iter = pose_oks if has_oks else [None] * len(boxes_xyxy)
    num_k = int(keypoints.shape[2])

    for boxes, cls_scores, kpts, poks in zip(boxes_xyxy, scores, keypoints, oks_iter):
        cand_a, cand_c = (cls_scores > conf_thresh).nonzero(as_tuple=True)
        if cand_a.numel() == 0:
            empty = (
                boxes.new_zeros((0, 4)),
                cls_scores.new_zeros((0,)),
                cand_c.new_zeros((0,)),
                kpts.new_zeros((0, num_k, 3)),
            )
            results.append((*empty, cls_scores.new_zeros((0,))) if has_oks else empty)
            continue

        b = boxes[cand_a]
        s = cls_scores[cand_a, cand_c]
        c = cand_c
        kp = kpts[cand_a]
        po = poks[cand_a, 0] if (has_oks and poks is not None) else None

        valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        if not valid.all():
            b, s, c, kp = b[valid], s[valid], c[valid], kp[valid]
            if po is not None:
                po = po[valid]
            if s.numel() == 0:
                empty = (
                    boxes.new_zeros((0, 4)),
                    cls_scores.new_zeros((0,)),
                    cand_c.new_zeros((0,)),
                    kpts.new_zeros((0, num_k, 3)),
                )
                results.append((*empty, cls_scores.new_zeros((0,))) if has_oks else empty)
                continue

        if s.numel() > 10_000:
            top_idx = torch.topk(s, 10_000).indices
            b, s, c, kp = b[top_idx], s[top_idx], c[top_idx], kp[top_idx]
            if po is not None:
                po = po[top_idx]

        min_xy = b.amin()
        b_nms = b - min_xy if min_xy < 0.0 else b
        keep = tv_ops.batched_nms(b_nms, s, c, iou_thresh)[:max_det]
        if po is not None:
            results.append((b[keep], s[keep], c[keep], kp[keep], po[keep]))
        else:
            results.append((b[keep], s[keep], c[keep], kp[keep]))
    return results


@torch.no_grad()
def postprocess_pose_dcc(
    boxes_xyxy: torch.Tensor,                 # [B, N, 4]
    scores: torch.Tensor,                     # [B, N, C]
    pose_vecs: torch.Tensor,                  # [B, N, C_p]
    kpt_vis: torch.Tensor,                    # [B, N, K]
    grids: torch.Tensor,                      # [N, 2] px
    dcc: DynamicCoordinateClassifier,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    pose_oks: Optional[torch.Tensor] = None,  # optional [B, N, 1] predicted OKS in [0, 1]
):
    """Standard NMS (o2m) followed by zero-recall-loss post-NMS DCC keypoint decoding."""
    results = []
    has_oks = pose_oks is not None
    oks_iter = pose_oks if has_oks else [None] * len(boxes_xyxy)
    num_k = int(kpt_vis.shape[2])

    for boxes, cls_scores, pvecs, vis, poks in zip(boxes_xyxy, scores, pose_vecs, kpt_vis, oks_iter):
        cand_a, cand_c = (cls_scores > conf_thresh).nonzero(as_tuple=True)
        if cand_a.numel() == 0:
            empty = (
                boxes.new_zeros((0, 4)),
                cls_scores.new_zeros((0,)),
                cand_c.new_zeros((0,)),
                boxes.new_zeros((0, num_k, 3)),
            )
            results.append((*empty, cls_scores.new_zeros((0,))) if has_oks else empty)
            continue

        b = boxes[cand_a]
        s = cls_scores[cand_a, cand_c]
        c = cand_c
        pv = pvecs[cand_a]
        kv = vis[cand_a]
        gr = grids[cand_a]
        po = poks[cand_a, 0] if (has_oks and poks is not None) else None

        valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        if not valid.all():
            b, s, c, pv, kv, gr = b[valid], s[valid], c[valid], pv[valid], kv[valid], gr[valid]
            if po is not None:
                po = po[valid]
            if s.numel() == 0:
                empty = (
                    boxes.new_zeros((0, 4)),
                    cls_scores.new_zeros((0,)),
                    cand_c.new_zeros((0,)),
                    boxes.new_zeros((0, num_k, 3)),
                )
                results.append((*empty, cls_scores.new_zeros((0,))) if has_oks else empty)
                continue

        if s.numel() > 10_000:
            top_idx = torch.topk(s, 10_000).indices
            b, s, c, pv, kv, gr = b[top_idx], s[top_idx], c[top_idx], pv[top_idx], kv[top_idx], gr[top_idx]
            if po is not None:
                po = po[top_idx]

        min_xy = b.amin()
        b_nms = b - min_xy if min_xy < 0.0 else b
        keep = tv_ops.batched_nms(b_nms, s, c, iou_thresh)[:max_det]
        b_k, s_k, c_k = b[keep], s[keep], c[keep]
        pv_k, kv_k, gr_k = pv[keep], kv[keep], gr[keep]
        if b_k.shape[0] > 0:
            with torch.amp.autocast(device_type=b_k.device.type, enabled=False):
                xy_k = dcc.forward_decode(pv_k.float(), b_k.float(), gr_k.float(), return_train_extras=False)
            kp_k = torch.cat((xy_k, kv_k.float().unsqueeze(-1)), dim=-1)
        else:
            kp_k = b_k.new_zeros((0, num_k, 3))
        if po is not None:
            results.append((b_k, s_k, c_k, kp_k, po[keep]))
        else:
            results.append((b_k, s_k, c_k, kp_k))
    return results


@torch.inference_mode()
def evaluate_pose_model(
    model: nn.Module,
    val_loader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    coco_ann_json: Optional[Path] = None,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    channels_last: bool = False,
    pose_oks_alpha: float = 0.35,
) -> Dict[str, float]:
    """
    Batched validation for LibreYOLO26 Pose using official `pycocotools` (`iouType="keypoints"`
    and `iouType="bbox"`), with automatic `imgIds` scoping for subset smoke evaluations and
    zero-dependency synthetic OKS + box mAP fallback. Supports both Direct and post-NMS DCC models.
    """
    from ly26.core import _get_cached_coco_gt, compute_map_pure

    model.eval()
    is_dcc = bool(getattr(model, "pose_dcc", False))
    dcc_mod = getattr(getattr(model, "head", None), "dcc", None) if is_dcc else None
    strides_m = tuple(getattr(getattr(model, "head", None), "strides", (8, 16, 32)))
    cached_grids_hw: Optional[Tuple[int, int]] = None
    cached_grids_px: Optional[torch.Tensor] = None

    need_pure = coco_ann_json is None
    preds_pure, gts_pure = [], []
    synth_oks_list: List[float] = []
    coco_box_results: List[Dict[str, Any]] = []
    coco_kpt_results: List[Dict[str, Any]] = []
    seen_img_ids: List[int] = []
    sigmas_cpu = get_oks_sigmas(
        int(getattr(model, "num_keypoints", COCO17_NUM_KEYPOINTS)),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    for batch in val_loader:
        imgs, gt_boxes, gt_labels, gt_mask, gt_kpts, gt_areas, metas = batch
        imgs = imgs.to(device, non_blocking=True)
        if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
            imgs = imgs.permute(0, 3, 1, 2)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().mul_(1.0 / 255.0)
        if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
            imgs = imgs.to(memory_format=torch.channels_last)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(imgs)

        if is_dcc and dcc_mod is not None:
            if len(out) == 5:
                boxes_xyxy, scores, pose_vecs, kpt_vis, poks_all = out
            else:
                boxes_xyxy, scores, pose_vecs, kpt_vis = out
                poks_all = None
            hw = (int(imgs.shape[-2]), int(imgs.shape[-1]))
            if cached_grids_hw != hw or cached_grids_px is None:
                centers, cell_strides = cell_centers([(hw[0] // s, hw[1] // s) for s in strides_m], strides_m, device)
                cached_grids_px = centers * cell_strides
                cached_grids_hw = hw
            dets = postprocess_pose_dcc(
                boxes_xyxy.float(),
                scores.float(),
                pose_vecs.float(),
                kpt_vis.float(),
                cached_grids_px,
                dcc_mod,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                pose_oks=(poks_all.float() if poks_all is not None else None),
            )
        else:
            if len(out) == 4:
                boxes_xyxy, scores, kpts_all, poks_all = out
            else:
                boxes_xyxy, scores, kpts_all = out
                poks_all = None

            dets = postprocess_pose(
                boxes_xyxy.float(),
                scores.float(),
                kpts_all.float(),
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                pose_oks=(poks_all.float() if poks_all is not None else None),
            )

        for i, det in enumerate(dets):
            if len(det) == 5:
                b, s, c, kp, po = det
                po_np = po.cpu().numpy()
            else:
                b, s, c, kp = det
                po_np = None
            b_np = b.cpu().numpy()
            s_np = s.cpu().numpy()
            c_np = c.cpu().numpy()
            kp_np = kp.cpu().numpy()
            meta = metas[i]
            img_id_i = int(meta["img_id"])
            seen_img_ids.append(img_id_i)

            if need_pure:
                preds_pure.append((b_np, s_np, c_np))
                m = gt_mask[i, :, 0].bool()
                gts_pure.append((gt_boxes[i, m].numpy(), gt_labels[i, m, 0].numpy()))
                if len(b_np) > 0 and m.any():
                    top_k = min(len(b_np), 20)
                    gb_np = gt_boxes[i, m].numpy()
                    gk_t = gt_kpts[i, m].float()
                    ga_t = gt_areas[i, m].float()
                    pk_t = torch.from_numpy(kp_np[:top_k, :, :2]).float()
                    for gi in range(len(gb_np)):
                        vis_g = (gk_t[gi, :, 2] > 0.0).float()
                        if vis_g.sum().item() < 0.5:
                            continue
                        ix1 = np.maximum(b_np[:top_k, 0], gb_np[gi, 0])
                        iy1 = np.maximum(b_np[:top_k, 1], gb_np[gi, 1])
                        ix2 = np.minimum(b_np[:top_k, 2], gb_np[gi, 2])
                        iy2 = np.minimum(b_np[:top_k, 3], gb_np[gi, 3])
                        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                        ab = np.maximum(0.0, b_np[:top_k, 2] - b_np[:top_k, 0]) * np.maximum(0.0, b_np[:top_k, 3] - b_np[:top_k, 1])
                        ag = max(1e-6, float((gb_np[gi, 2] - gb_np[gi, 0]) * (gb_np[gi, 3] - gb_np[gi, 1])))
                        bi = int(np.argmax(inter / (ab + ag - inter + 1e-6)))
                        oks_v, _ = compute_oks(pk_t[bi], gk_t[gi, :, :2], vis_g, ga_t[gi], sigmas_cpu)
                        synth_oks_list.append(float(oks_v.item()))
                continue

            if len(b_np) == 0:
                continue

            scale, px, py = float(meta["scale"]), float(meta["pad_x"]), float(meta["pad_y"])
            orig_b = b_np.copy()
            orig_b[:, [0, 2]] = (orig_b[:, [0, 2]] - px) / scale
            orig_b[:, [1, 3]] = (orig_b[:, [1, 3]] - py) / scale

            orig_k = kp_np.copy()
            orig_k[..., 0] = (orig_k[..., 0] - px) / scale
            orig_k[..., 1] = (orig_k[..., 1] - py) / scale

            if "orig_w" in meta and "orig_h" in meta:
                ow, oh = float(meta["orig_w"]), float(meta["orig_h"])
                orig_b[:, [0, 2]] = np.clip(orig_b[:, [0, 2]], 0.0, ow)
                orig_b[:, [1, 3]] = np.clip(orig_b[:, [1, 3]], 0.0, oh)
                orig_k[..., 0] = np.clip(orig_k[..., 0], 0.0, ow)
                orig_k[..., 1] = np.clip(orig_k[..., 1], 0.0, oh)

            ws = orig_b[:, 2] - orig_b[:, 0]
            hs = orig_b[:, 3] - orig_b[:, 1]
            valid_mask = (ws > 0.0) & (hs > 0.0)
            if not np.any(valid_mask):
                continue

            valid_idx = np.nonzero(valid_mask)[0]
            # Optional OKS-quality rescoring for keypoint ranking (mirroring Mask-IoU rescoring)
            if po_np is not None and pose_oks_alpha > 0.0:
                a_o = float(pose_oks_alpha)
                pose_scores = np.power(np.clip(s_np, 1e-7, 1.0), 1.0 - a_o) * np.power(np.clip(po_np, 1e-7, 1.0), a_o)
            else:
                pose_scores = s_np

            for di in valid_idx:
                x1, y1 = round(float(orig_b[di, 0]), 2), round(float(orig_b[di, 1]), 2)
                bw_i, bh_i = round(float(ws[di]), 2), round(float(hs[di]), 2)
                coco_box_results.append(
                    {
                        "image_id": img_id_i,
                        "category_id": COCO_PERSON_CAT_ID,
                        "bbox": [x1, y1, bw_i, bh_i],
                        "score": round(float(s_np[di]), 5),
                    }
                )
                k_flat = np.round(orig_k[di].reshape(-1), 2).tolist()
                coco_kpt_results.append(
                    {
                        "image_id": img_id_i,
                        "category_id": COCO_PERSON_CAT_ID,
                        "keypoints": k_flat,
                        "score": round(float(pose_scores[di]), 5),
                    }
                )

    if coco_ann_json is not None:
        empty = {
            "mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0,
            "APm": 0.0, "APl": 0.0, "AR50_95": 0.0,
            "box_mAP50_95": 0.0, "box_mAP50": 0.0, "box_mAP75": 0.0,
        }
        if not coco_kpt_results:
            return empty

        use_faster = False
        COCOevalCls = None
        if os.environ.get("LY26_DISABLE_FASTER_COCO_EVAL", "0") != "1":
            try:
                from faster_coco_eval import COCOeval_faster  # type: ignore

                use_faster = True
                COCOevalCls = COCOeval_faster
            except ImportError:
                use_faster = False
        if not use_faster:
            try:
                from pycocotools.cocoeval import COCOeval

                COCOevalCls = COCOeval
            except ImportError:
                COCOevalCls = None

        if COCOevalCls is not None:
            coco_gt = _get_cached_coco_gt(coco_ann_json, use_faster=use_faster)
            unique_img_ids = sorted(set(seen_img_ids))

            coco_dt_kpt = coco_gt.loadRes(coco_kpt_results)
            ce_kpt = COCOevalCls(coco_gt, coco_dt_kpt, "keypoints")
            if unique_img_ids and len(unique_img_ids) < len(coco_gt.imgs):
                ce_kpt.params.imgIds = unique_img_ids
            ce_kpt.evaluate()
            ce_kpt.accumulate()
            ce_kpt.summarize()

            coco_dt_box = coco_gt.loadRes(coco_box_results)
            ce_box = COCOevalCls(coco_gt, coco_dt_box, "bbox")
            if unique_img_ids and len(unique_img_ids) < len(coco_gt.imgs):
                ce_box.params.imgIds = unique_img_ids
            ce_box.evaluate()
            ce_box.accumulate()
            ce_box.summarize()

            return {
                "mAP50_95": float(ce_kpt.stats[0]),
                "mAP50": float(ce_kpt.stats[1]),
                "mAP75": float(ce_kpt.stats[2]),
                "APm": float(ce_kpt.stats[3]),
                "APl": float(ce_kpt.stats[4]),
                "AR50_95": float(ce_kpt.stats[5]),
                "box_mAP50_95": float(ce_box.stats[0]),
                "box_mAP50": float(ce_box.stats[1]),
                "box_mAP75": float(ce_box.stats[2]),
            }
        print("[eval] faster-coco-eval/pycocotools not installed; falling back to pure-PyTorch mAP", flush=True)

    res = compute_map_pure(preds_pure, gts_pure)
    res["mean_oks"] = float(np.mean(synth_oks_list)) if synth_oks_list else 0.0
    return res
