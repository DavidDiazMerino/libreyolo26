"""The convolution block that every part of the model is made of."""

from typing import Optional

import torch
from torch import nn


def _make_act(act_type: str = "silu") -> nn.Module:
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported act_type={act_type!r}; choose 'silu' or 'relu'.")


class ConvBNAct(nn.Module):
    """Convolution, batch normalization and activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: bool = True,
        act_type: str = "silu",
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
