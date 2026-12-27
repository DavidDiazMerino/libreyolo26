"""Self-attention for a feature map, on half of its channels.

Based on timm (Apache-2.0). The attention step is adapted from `Attention` in levit.py,
Copyright 2021 Ross Wightman and Copyright (c) 2015-present Facebook, Inc. The position step
follows `PosConv` in twins.py, Copyright (c) 2021 Meituan.
"""

import math

import torch
from torch import Tensor, nn

from ly26.blocks import ConvBNAct

HEADS = 4


class PartialAttention(nn.Module):
    """Attention over all positions for half of the channels. The other half waits.

    Takes and returns [B, channels, H, W]. `channels` must be divisible by 8.

    Three published ideas together:
    - attention on only half of the channels: YOLOv10, arXiv 2405.14458, section 3.2;
    - a depthwise convolution before attention, to tell it where things are: CPVT,
      arXiv 2102.10882;
    - convolutions with batch normalization, small queries and keys: LeViT, arXiv 2104.01136.
    """

    def __init__(self, channels: int, act_type: str = "silu") -> None:
        super().__init__()
        if channels % 8:
            raise ValueError(f"channels must be divisible by 8, got {channels}")
        half = channels // 2
        value_size = half // HEADS
        # Half the value size without remainder, rounded up to a multiple of 16, at least 16.
        key_size = max(16, 16 * math.ceil(value_size // 2 / 16))
        self.halves = [half, half]
        self.head_sizes = [key_size, key_size, value_size]
        self.scale = key_size**-0.5

        # The trained weights use these six names.
        self.in_proj = ConvBNAct(channels, channels, 1, act_type=act_type)
        self.pos_embed = ConvBNAct(half, half, 3, groups=half, act=False)
        self.qkv_proj = ConvBNAct(half, HEADS * sum(self.head_sizes), 1, act=False)
        self.attn_proj = ConvBNAct(half, half, 1, act=False)
        self.mlp = nn.Sequential(
            ConvBNAct(half, 2 * half, 1, act_type=act_type),
            ConvBNAct(2 * half, half, 1, act=False),
        )
        self.out_proj = ConvBNAct(channels, channels, 1, act_type=act_type)

    def attend(self, x: Tensor) -> Tensor:
        """Every position gathers values from all positions. Same shape in and out."""
        batch, _, height, width = x.shape
        per_head = self.qkv_proj(x).reshape(batch, HEADS, -1, height * width)
        queries, keys, values = per_head.split(self.head_sizes, dim=2)

        scores = (queries.transpose(2, 3) @ keys) * self.scale
        weights = scores.softmax(dim=-1)
        gathered = values @ weights.transpose(2, 3)
        return self.attn_proj(gathered.reshape(batch, -1, height, width))

    def forward(self, x: Tensor) -> Tensor:
        # Fixed sizes export as one Split. `chunk` would work out the size in the network.
        waiting, active = self.in_proj(x).split(self.halves, dim=1)
        active = active + self.pos_embed(active)
        active = active + self.attend(active)
        active = active + self.mlp(active)
        return self.out_proj(torch.cat([waiting, active], dim=1))
