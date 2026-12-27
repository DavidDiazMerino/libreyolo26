"""Overlap of boxes in PyTorch, and average precision in numpy."""

import math

import numpy as np
import torch
from torch import Tensor


def box_iou_aligned(
    pred: Tensor, target: Tensor, complete: bool = False, eps: float = 1e-7
) -> Tensor:
    """IoU of boxes [..., 4], x1 y1 x2 y2, whose leading dimensions match or broadcast.

    With `complete` it is CIoU, from Zheng et al., "Distance-IoU Loss", AAAI 2020, arXiv 1911.08287.
    Half precision boxes give a float32 result, because the area of a large one overflows float16.
    """
    dtype = torch.promote_types(torch.promote_types(pred.dtype, target.dtype), torch.float32)
    pred_min, pred_max = pred.to(dtype).split(2, dim=-1)
    target_min, target_max = target.to(dtype).split(2, dim=-1)
    pred_w, pred_h = (pred_max - pred_min).clamp(min=eps).unbind(-1)
    target_w, target_h = (target_max - target_min).clamp(min=eps).unbind(-1)

    shared = torch.minimum(pred_max, target_max) - torch.maximum(pred_min, target_min)
    shared_w, shared_h = shared.clamp(min=0).unbind(-1)
    overlap = shared_w * shared_h
    iou = overlap / (pred_w * pred_h + target_w * target_h - overlap + eps)
    if not complete:
        return iou

    around = torch.maximum(pred_max, target_max) - torch.minimum(pred_min, target_min)
    between = (pred_min + pred_max - target_min - target_max) / 2
    distance = between.square().sum(-1) / (around.square().sum(-1) + eps)
    v = 4 / math.pi**2 * (torch.atan(target_w / target_h) - torch.atan(pred_w / pred_h)).square()
    a = (v / (1 - iou + v + eps)).detach()
    return iou - distance - a * v


def average_precision_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """Average precision as the COCO evaluation defines it: a mean over 101 levels of recall.

    `recall` and `precision` are the values after each detection, in order of falling score.
    """
    highest = np.maximum.accumulate(precision[::-1])[::-1]
    reached = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(highest, 0)[reached].mean())
