"""Oriented boxes: decoding, label assignment, losses, NMS, scoring and the DOTA dataset.

A box is `(cx, cy, w, h, theta)` in pixels, with theta between -pi/2 and pi/2. A positive angle turns it clockwise
in the image, as in OpenCV.

Sources:
  - ProbIoU: Llerena et al., arXiv 2106.06072.
  - Overlaps and NMS for scoring: OpenCV (`cv2.rotatedRectangleIntersection`).
  - Weight of the angle loss: YOLO26 paper, arXiv 2606.03748, equation 15.
  - Boxes from distances: see `ly26.boxes`.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ly26.augment import mosaic_tile
from ly26.boxes import cell_centers, distances_from_rotated_boxes, rotated_boxes_from_distances


DOTA15_NAMES: Tuple[str, ...] = (
    "plane",
    "ship",
    "storage tank",
    "baseball diamond",
    "tennis court",
    "basketball court",
    "ground track field",
    "harbor",
    "bridge",
    "large vehicle",
    "small vehicle",
    "helicopter",
    "roundabout",
    "soccer ball field",
    "swimming pool",
)

# The 6 rarest classes of DOTA-v1.0, pasted more often
DOTA15_RARE_CLASS_IDS: Tuple[int, ...] = (3, 5, 6, 11, 12, 13)


# =============================================================================
# 1. Geometry
# =============================================================================

def decode_obb_ltrb_uv(
    ltrb: torch.Tensor,          # [..., 4] (l, t, r, b) in grid units
    raw_uv: torch.Tensor,        # [..., 2] unconstrained 2D orientation vector (u, v)
    anchor_points: torch.Tensor, # [..., 2] grid centers (ax, ay)
    strides: torch.Tensor,       # [..., 1] pixel stride
    eps: float = 1e-4,
    return_cs: bool = False,
):
    """Turned boxes from four distances and a direction `(u, v)`, which is scaled to length 1.

    The network needs no sine or cosine, and only one arctangent. Its input is limited, so FP16 can hold it.
    """
    u = raw_uv[..., 0:1]
    v = raw_uv[..., 1:2]
    inv_n = torch.rsqrt(u * u + v * v + eps)
    c = u * inv_n
    s = v * inv_n

    cx, cy, w, h = rotated_boxes_from_distances(ltrb, c, s, anchor_points, strides)
    if return_cs:
        return cx, cy, w, h, c, s
    c_safe = torch.where(c >= 0.0, c.clamp(min=1e-4), c.clamp(max=-1e-4))
    theta = torch.atan(s / c_safe)
    return torch.cat((cx, cy, w, h, theta), dim=-1)


def decode_obb_ltrb_angle(
    ltrb: torch.Tensor,          # [..., 4] (l, t, r, b) in grid units
    raw_angle: torch.Tensor,     # [..., 1] or [..., 2]
    anchor_points: torch.Tensor, # [..., 2] grid centers (ax, ay)
    strides: torch.Tensor,       # [..., 1] pixel stride
) -> torch.Tensor:
    """The same as `decode_obb_ltrb_uv`, but the angle may also be a single number that goes through a sigmoid."""
    if raw_angle.shape[-1] == 2:
        return decode_obb_ltrb_uv(ltrb, raw_angle, anchor_points, strides, return_cs=False)
    theta = (torch.sigmoid(raw_angle) - 0.5) * math.pi  # [..., 1]
    box = rotated_boxes_from_distances(ltrb, torch.cos(theta), torch.sin(theta), anchor_points, strides)
    return torch.cat((*box, theta), dim=-1)


def obb_covariance_cs(
    w: torch.Tensor,
    h: torch.Tensor,
    c: torch.Tensor,
    s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert `(w, h, cos theta, sin theta)` into 2D uniform-box covariance `(sxx, syy, sxy)`."""
    a = (w * w) / 12.0
    b = (h * h) / 12.0
    c2 = c * c
    s2 = s * s
    sxx = a * c2 + b * s2
    syy = a * s2 + b * c2
    sxy = (a - b) * s * c
    return sxx, syy, sxy


def obb_covariance(
    w: torch.Tensor,
    h: torch.Tensor,
    theta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert `(w, h, theta)` into 2D uniform-box Gaussian covariance `(sxx, syy, sxy)`."""
    return obb_covariance_cs(w, h, torch.cos(theta), torch.sin(theta))


def probiou_cs(
    x1: torch.Tensor, y1: torch.Tensor, w1: torch.Tensor, h1: torch.Tensor, c1: torch.Tensor, s1: torch.Tensor,
    x2: torch.Tensor, y2: torch.Tensor, w2: torch.Tensor, h2: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """ProbIoU of two sets of boxes, in FP32. Takes the cosine and sine of the angles."""
    x1, y1 = x1.float(), y1.float()
    w1, h1 = w1.float().clamp(min=1e-3), h1.float().clamp(min=1e-3)
    c1, s1 = c1.float(), s1.float()
    x2, y2 = x2.float(), y2.float()
    w2, h2 = w2.float().clamp(min=1e-3), h2.float().clamp(min=1e-3)
    c2, s2 = c2.float(), s2.float()

    a1, b1, g1 = obb_covariance_cs(w1, h1, c1, s1)
    a2, b2, g2 = obb_covariance_cs(w2, h2, c2, s2)

    dx = x1 - x2
    dy = y1 - y2
    sa = a1 + a2
    sb = b1 + b2
    sg = g1 + g2
    # det(Sigma1 + Sigma2) as a sum of positive terms, which stays accurate
    # for very long boxes: det(S1+S2) = det(S1)+det(S2)+(vw1*vh2+vh1*vw2)*c_d^2+(vw1*vw2+vh1*vh2)*s_d^2
    vw1, vh1 = (w1 * w1) / 12.0, (h1 * h1) / 12.0
    vw2, vh2 = (w2 * w2) / 12.0, (h2 * h2) / 12.0
    cd = c1 * c2 + s1 * s2
    sd = s1 * c2 - c1 * s2
    denom = (
        vw1 * vh1
        + vw2 * vh2
        + (vw1 * vh2 + vh1 * vw2) * (cd * cd)
        + (vw1 * vw2 + vh1 * vh2) * (sd * sd)
    ).clamp(min=eps)

    b1_term = 0.25 * (sb * dx * dx + sa * dy * dy - 2.0 * sg * dx * dy) / denom
    sqrt_det12 = ((w1 * h1) * (w2 * h2) / 144.0).clamp(min=eps)
    det_ratio = (0.25 * denom / sqrt_det12).clamp(min=1.0)
    b2_term = 0.5 * torch.log(det_ratio)

    bd = (b1_term + b2_term).clamp(min=0.0, max=100.0)
    hd = torch.sqrt((1.0 - torch.exp(-bd)).clamp(min=eps))
    return (1.0 - hd).clamp(min=0.0, max=1.0)


def angle_cos4_loss_cs(
    c1: torch.Tensor, s1: torch.Tensor,
    c2: torch.Tensor, s2: torch.Tensor,
) -> torch.Tensor:
    """Angle loss `sin^2(2 d)`, where d is the difference between the angles.

    It is 0 when the boxes differ by a multiple of 90 degrees and 1 at 45 degrees. ProbIoU alone cannot see how a
    square is turned.
    """
    c1, s1 = c1.float(), s1.float()
    c2, s2 = c2.float(), s2.float()
    dot = c1 * c2 + s1 * s2
    cross = c1 * s2 - s1 * c2
    return 4.0 * (dot * dot) * (cross * cross)


def probiou(
    obb1: torch.Tensor,   # [..., 5] (cx, cy, w, h, theta)
    obb2: torch.Tensor,   # [..., 5] (cx, cy, w, h, theta)
    eps: float = 1e-7,
) -> torch.Tensor:
    """Differentiable ProbIoU between `[..., 5]` `(cx, cy, w, h, theta)` boxes in FP32."""
    o1 = obb1.float()
    o2 = obb2.float()
    x1, y1, w1, h1, t1 = o1.unbind(dim=-1)
    x2, y2, w2, h2, t2 = o2.unbind(dim=-1)
    return probiou_cs(
        x1, y1, w1, h1, torch.cos(t1), torch.sin(t1),
        x2, y2, w2, h2, torch.cos(t2), torch.sin(t2),
        eps=eps,
    )


def pairwise_probiou(
    obbs_gt: torch.Tensor,   # [G, 5]
    obbs_pred: torch.Tensor, # [N, 5]
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise ProbIoU matrix `[G, N]` in FP32."""
    g = obbs_gt.float()
    p = obbs_pred.float()
    return probiou_cs(
        g[:, 0:1], g[:, 1:2], g[:, 2:3], g[:, 3:4], torch.cos(g[:, 4:5]), torch.sin(g[:, 4:5]),
        p[:, 0].unsqueeze(0), p[:, 1].unsqueeze(0), p[:, 2].unsqueeze(0), p[:, 3].unsqueeze(0),
        torch.cos(p[:, 4]).unsqueeze(0), torch.sin(p[:, 4]).unsqueeze(0),
        eps=eps,
    )


@torch.no_grad()
def exact_poly_iou_torch(
    x1: torch.Tensor, y1: torch.Tensor, w1: torch.Tensor, h1: torch.Tensor, c1: torch.Tensor, s1: torch.Tensor,
    x2: torch.Tensor, y2: torch.Tensor, w2: torch.Tensor, h2: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Overlap of K pairs of turned boxes, on the GPU. Agrees with OpenCV to about 1e-6. Not for gradients."""
    x1, y1 = x1.float().reshape(-1), y1.float().reshape(-1)
    w1, h1 = w1.float().reshape(-1).clamp(min=1e-3), h1.float().reshape(-1).clamp(min=1e-3)
    c1, s1 = c1.float().reshape(-1), s1.float().reshape(-1)
    x2, y2 = x2.float().reshape(-1), y2.float().reshape(-1)
    w2, h2 = w2.float().reshape(-1).clamp(min=1e-3), h2.float().reshape(-1).clamp(min=1e-3)
    c2, s2 = c2.float().reshape(-1), s2.float().reshape(-1)

    k = x1.shape[0]
    if k == 0:
        return x1.new_zeros((0,))

    def _corners(cx, cy, w, h, c, s):
        dx_w = 0.5 * w * c
        dy_w = 0.5 * w * s
        dx_h = -0.5 * h * s
        dy_h = 0.5 * h * c
        p0 = torch.stack((cx - dx_w - dx_h, cy - dy_w - dy_h), dim=-1)
        p1 = torch.stack((cx + dx_w - dx_h, cy + dy_w - dy_h), dim=-1)
        p2 = torch.stack((cx + dx_w + dx_h, cy + dy_w + dy_h), dim=-1)
        p3 = torch.stack((cx - dx_w + dx_h, cy - dy_w + dy_h), dim=-1)
        return torch.stack((p0, p1, p2, p3), dim=1)  # [K, 4, 2]

    # Translate by (x1, y1) for high FP32 precision at large coordinates (e.g. 1024px)
    c1_pts = _corners(torch.zeros_like(x1), torch.zeros_like(y1), w1, h1, c1, s1)  # [K, 4, 2]
    dx2, dy2 = x2 - x1, y2 - y1
    c2_pts = _corners(dx2, dy2, w2, h2, c2, s2)                                    # [K, 4, 2]

    # 1. Corners of B1 inside B2
    rel1 = c1_pts - torch.stack((dx2, dy2), dim=-1).unsqueeze(1)  # [K, 4, 2]
    lx1 = rel1[..., 0] * c2.unsqueeze(1) + rel1[..., 1] * s2.unsqueeze(1)
    ly1 = -rel1[..., 0] * s2.unsqueeze(1) + rel1[..., 1] * c2.unsqueeze(1)
    m1 = (lx1.abs() <= 0.5 * w2.unsqueeze(1) + 1e-4) & (ly1.abs() <= 0.5 * h2.unsqueeze(1) + 1e-4)  # [K, 4]

    # 2. Corners of B2 inside B1 (B1 centered at origin)
    lx2 = c2_pts[..., 0] * c1.unsqueeze(1) + c2_pts[..., 1] * s1.unsqueeze(1)
    ly2 = -c2_pts[..., 0] * s1.unsqueeze(1) + c2_pts[..., 1] * c1.unsqueeze(1)
    m2 = (lx2.abs() <= 0.5 * w1.unsqueeze(1) + 1e-4) & (ly2.abs() <= 0.5 * h1.unsqueeze(1) + 1e-4)  # [K, 4]

    # 3. All 4x4 = 16 segment-segment intersections
    a = c1_pts.unsqueeze(2)                          # [K, 4, 1, 2]
    b = c1_pts.roll(-1, dims=1).unsqueeze(2)         # [K, 4, 1, 2]
    c_p = c2_pts.unsqueeze(1)                        # [K, 1, 4, 2]
    d_p = c2_pts.roll(-1, dims=1).unsqueeze(1)       # [K, 1, 4, 2]

    r = b - a                                        # [K, 4, 1, 2]
    sv = d_p - c_p                                   # [K, 1, 4, 2]
    ca = c_p - a                                     # [K, 4, 4, 2]

    denom = r[..., 0] * sv[..., 1] - r[..., 1] * sv[..., 0]          # [K, 4, 4]
    valid_d = denom.abs() > 1e-7
    safe_d = torch.where(valid_d, denom, torch.ones_like(denom))
    t = (ca[..., 0] * sv[..., 1] - ca[..., 1] * sv[..., 0]) / safe_d
    u = (ca[..., 0] * r[..., 1] - ca[..., 1] * r[..., 0]) / safe_d
    m_int = valid_d & (t >= -1e-5) & (t <= 1.0 + 1e-5) & (u >= -1e-5) & (u <= 1.0 + 1e-5)  # [K, 4, 4]
    inter_pts = (a + t.clamp(0.0, 1.0).unsqueeze(-1) * r).reshape(k, 16, 2)
    m_int_flat = m_int.reshape(k, 16)

    # Combine 24 candidate vertices
    pts = torch.cat((c1_pts, c2_pts, inter_pts), dim=1)          # [K, 24, 2]
    mask = torch.cat((m1, m2, m_int_flat), dim=1)                # [K, 24]
    cnt = mask.sum(dim=1)                                        # [K]
    has_poly = cnt >= 3

    # Centroid of valid vertices
    mf = mask.float().unsqueeze(-1)                              # [K, 24, 1]
    mu = (pts * mf).sum(dim=1, keepdim=True) / cnt.clamp(min=1).float().view(k, 1, 1)
    diff = pts - mu
    ang = torch.atan2(diff[..., 1], diff[..., 0])
    ang = torch.where(mask, ang, torch.full_like(ang, 10.0))     # push invalid slots after +pi
    order = torch.argsort(ang, dim=1)                            # [K, 24]
    sp = torch.gather(pts, 1, order.unsqueeze(-1).expand(-1, -1, 2))  # [K, 24, 2]
    sm = torch.gather(mask, 1, order)                            # [K, 24]

    # Repeat vertex 0 in all trailing invalid slots -> wrap-around edge v_{cnt-1}->v0 + zero-area v0->v0
    v0 = sp[:, 0:1, :].expand_as(sp)
    sp = torch.where(sm.unsqueeze(-1), sp, v0)
    sp_next = sp.roll(-1, dims=1)
    cross = sp[..., 0] * sp_next[..., 1] - sp[..., 1] * sp_next[..., 0]
    inter_area = 0.5 * cross.sum(dim=1).abs()
    inter_area = torch.where(has_poly, inter_area, torch.zeros_like(inter_area))

    union = (w1 * h1 + w2 * h2 - inter_area).clamp(min=eps)
    return (inter_area / union).clamp(0.0, 1.0)


def regularize_xywhr_np(cx: float, cy: float, w: float, h: float, theta_rad: float) -> Tuple[float, float, float, float, float]:
    """Canonicalize an OBB to `w >= h > 0, theta in [-pi/2, pi/2)`."""
    t = (theta_rad + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    if w < h:
        w, h = h, w
        t = t + 0.5 * math.pi
        if t >= 0.5 * math.pi:
            t -= math.pi
    return float(cx), float(cy), float(max(w, 1e-3)), float(max(h, 1e-3)), float(t)


def corners_to_xywhr_np(pts4x2: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Convert 4 polygon corners `[4, 2]` (pixels) into canonical `(cx, cy, w, h, theta_rad)`."""
    pts = np.asarray(pts4x2, dtype=np.float32).reshape(4, 2)
    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(pts)
    return regularize_xywhr_np(cx, cy, w, h, math.radians(angle_deg))


def xywhr_to_corners_np(obb: np.ndarray) -> np.ndarray:
    """Convert `[N, 5]` `(cx, cy, w, h, theta_rad)` into `[N, 4, 2]` polygon corners."""
    obb = np.asarray(obb, dtype=np.float32).reshape(-1, 5)
    if len(obb) == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)
    cx, cy, w, h, th = obb[:, 0], obb[:, 1], obb[:, 2], obb[:, 3], obb[:, 4]
    c = np.cos(th)
    s = np.sin(th)
    dx_w = 0.5 * w * c
    dy_w = 0.5 * w * s
    dx_h = -0.5 * h * s
    dy_h = 0.5 * h * c
    p0 = np.stack((cx - dx_w - dx_h, cy - dy_w - dy_h), axis=-1)
    p1 = np.stack((cx + dx_w - dx_h, cy + dy_w - dy_h), axis=-1)
    p2 = np.stack((cx + dx_w + dx_h, cy + dy_w + dy_h), axis=-1)
    p3 = np.stack((cx - dx_w + dx_h, cy - dy_w + dy_h), axis=-1)
    return np.stack((p0, p1, p2, p3), axis=1)


def polygon_visible_ratio_np(
    pts4x2: np.ndarray, x0: float, y0: float, x1: float, y1: float
) -> float:
    """Exact fraction of quad area lying inside axis-aligned clip rect `[x0, x1] x [y0, y1]`."""
    pts = np.asarray(pts4x2, dtype=np.float32).reshape(4, 2)
    xs = pts[:, 0]
    ys = pts[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    if max_x <= x0 or min_x >= x1 or max_y <= y0 or min_y >= y1:
        return 0.0
    if min_x >= x0 and max_x <= x1 and min_y >= y0 and max_y <= y1:
        # Inside clip rect: still verify non-degenerate area (> 1e-4)
        e1x, e1y = float(xs[1] - xs[0]), float(ys[1] - ys[0])
        e2x, e2y = float(xs[2] - xs[0]), float(ys[2] - ys[0])
        e3x, e3y = float(xs[3] - xs[0]), float(ys[3] - ys[0])
        area2 = abs(e1x * e2y - e1y * e2x) + abs(e2x * e3y - e2y * e3x)
        return 1.0 if area2 > 2e-4 else 0.0
    hull_p = cv2.convexHull(pts, returnPoints=True)
    orig_area = float(cv2.contourArea(hull_p))
    if orig_area <= 1e-4:
        return 0.0
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    inter_area, _ = cv2.intersectConvexConvex(hull_p, rect)
    return float(max(0.0, min(1.0, inter_area / orig_area)))


def exact_rotated_iou_and_iomin(obbs1: np.ndarray, obbs2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overlap of every box in `obbs1` with every box in `obbs2`, with OpenCV.

    Returns the intersection over the union, and the intersection over the smaller box.
    """
    n, m = len(obbs1), len(obbs2)
    out_iou = np.zeros((n, m), dtype=np.float32)
    out_iomin = np.zeros((n, m), dtype=np.float32)
    if n == 0 or m == 0:
        return out_iou, out_iomin

    o1 = np.asarray(obbs1, dtype=np.float32).reshape(n, 5)
    o2 = np.asarray(obbs2, dtype=np.float32).reshape(m, 5)

    def _aabb(o: np.ndarray) -> np.ndarray:
        c = np.abs(np.cos(o[:, 4]))
        s = np.abs(np.sin(o[:, 4]))
        hw = 0.5 * (o[:, 2] * c + o[:, 3] * s)
        hh = 0.5 * (o[:, 2] * s + o[:, 3] * c)
        return np.stack((o[:, 0] - hw, o[:, 1] - hh, o[:, 0] + hw, o[:, 1] + hh), axis=-1)

    b1 = _aabb(o1)
    b2 = _aabb(o2)
    ov = (
        (b1[:, None, 0] < b2[None, :, 2])
        & (b1[:, None, 2] > b2[None, :, 0])
        & (b1[:, None, 1] < b2[None, :, 3])
        & (b1[:, None, 3] > b2[None, :, 1])
    )
    ii, jj = np.nonzero(ov)
    if len(ii) == 0:
        return out_iou, out_iomin

    deg1 = np.degrees(o1[:, 4])
    deg2 = np.degrees(o2[:, 4])
    area1 = np.maximum(o1[:, 2] * o1[:, 3], 1e-6)
    area2 = np.maximum(o2[:, 2] * o2[:, 3], 1e-6)

    for i, j in zip(ii.tolist(), jj.tolist()):
        r1 = ((float(o1[i, 0]), float(o1[i, 1])), (float(o1[i, 2]), float(o1[i, 3])), float(deg1[i]))
        r2 = ((float(o2[j, 0]), float(o2[j, 1])), (float(o2[j, 2]), float(o2[j, 3])), float(deg2[j]))
        rtype, pts = cv2.rotatedRectangleIntersection(r1, r2)
        if rtype == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
            continue
        hull = cv2.convexHull(pts, returnPoints=True)
        inter = float(cv2.contourArea(hull))
        if inter <= 0.0:
            continue
        union = float(area1[i] + area2[j] - inter)
        if union > 0.0:
            out_iou[i, j] = min(1.0, max(0.0, inter / union))
        min_a = float(min(area1[i], area2[j]))
        if min_a > 0.0:
            out_iomin[i, j] = min(1.0, max(0.0, inter / min_a))
    return out_iou, out_iomin


def exact_rotated_iou_matrix(obbs1: np.ndarray, obbs2: np.ndarray) -> np.ndarray:
    """Overlap `[N, M]` of turned boxes `(cx, cy, w, h, theta_rad)`."""
    return exact_rotated_iou_and_iomin(obbs1, obbs2)[0]


def rotated_nms_exact_np(
    obbs: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
) -> np.ndarray:
    """NMS for the turned boxes of one class. Returns the kept indices, best score first.

    `cv2.dnn.NMSBoxesRotated` in OpenCV 4 is wrong when one box lies inside another, so this does not use it.
    """
    n = len(scores)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    o = np.asarray(obbs, dtype=np.float32).reshape(n, 5)
    sc = np.asarray(scores, dtype=np.float32).reshape(n)
    order = np.argsort(-sc, kind="mergesort")
    if n == 1:
        return order.astype(np.int64)

    c = np.abs(np.cos(o[:, 4]))
    s = np.abs(np.sin(o[:, 4]))
    hw = 0.5 * (o[:, 2] * c + o[:, 3] * s)
    hh = 0.5 * (o[:, 2] * s + o[:, 3] * c)
    x1 = o[:, 0] - hw
    y1 = o[:, 1] - hh
    x2 = o[:, 0] + hw
    y2 = o[:, 1] + hh
    deg = np.degrees(o[:, 4])
    areas = np.maximum(o[:, 2] * o[:, 3], 1e-6)
    rects = [
        ((float(o[i, 0]), float(o[i, 1])), (float(max(o[i, 2], 1e-3)), float(max(o[i, 3], 1e-3))), float(deg[i]))
        for i in range(n)
    ]

    suppressed = np.zeros(n, dtype=bool)
    kept: List[int] = []
    thr = float(iou_thresh)
    for pos in range(n):
        i = int(order[pos])
        if suppressed[i]:
            continue
        kept.append(i)
        rem = order[pos + 1:]
        if rem.size == 0:
            break
        rem = rem[~suppressed[rem]]
        if rem.size == 0:
            break
        ov_mask = (x1[i] < x2[rem]) & (x2[i] > x1[rem]) & (y1[i] < y2[rem]) & (y2[i] > y1[rem])
        cand = rem[ov_mask]
        if cand.size == 0:
            continue
        ri = rects[i]
        ai = float(areas[i])
        for j in cand.tolist():
            rtype, pts = cv2.rotatedRectangleIntersection(ri, rects[j])
            if rtype == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
                continue
            hull = cv2.convexHull(pts, returnPoints=True)
            inter = float(cv2.contourArea(hull))
            if inter <= 0.0:
                continue
            union = ai + float(areas[j]) - inter
            if union > 0.0 and (inter / union) > thr:
                suppressed[j] = True
    return np.asarray(kept, dtype=np.int64)


# =============================================================================
# 2. Label assignment
# =============================================================================

def _compute_in_obb_masks(
    ax: torch.Tensor, ay: torch.Tensor,
    gx: torch.Tensor, gy: torch.Tensor, gw: torch.Tensor, gh: torch.Tensor,
    gc: torch.Tensor, gs: torch.Tensor,
    margin: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused point-in-OBB (+ optional 1-stride near-OBB exclusion) mask computation."""
    dx = ax - gx
    dy = ay - gy
    abs_lx = (dx * gc + dy * gs).abs()
    abs_ly = (-dx * gs + dy * gc).abs()
    half_w = 0.5 * gw
    half_h = 0.5 * gh
    in_obb = (abs_lx <= half_w) & (abs_ly <= half_h)
    if margin is not None:
        near_any = ((abs_lx <= half_w + margin) & (abs_ly <= half_h + margin)).any(dim=0)
        return in_obb, near_any
    return in_obb, None


class OBBTaskAlignedAssigner(nn.Module):
    """Task-aligned label assignment (TOOD, arXiv 2108.07755) for turned boxes.

    Overlaps are only computed for cells inside a box, which saves most of the memory. Objects too small to contain
    a cell center get the nearest cells of P3. Candidates are ranked by the mean of ProbIoU and the real overlap, and
    the class targets use 0.25 and 0.75 of them.
    """

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 15,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
        small_box_rescue: bool = True,
        small_p3_conflict: bool = True,
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)
        self.small_box_rescue = bool(small_box_rescue)
        self.small_p3_conflict = bool(small_p3_conflict)

    @torch.no_grad()
    def forward(
        self,
        pd_scores: torch.Tensor,                      # [B, N, C] sigmoid probs
        pd_obbs: torch.Tensor,                        # [B, N, 5] or [B, N, 6] (cx,cy,w,h,c,s)
        anc_points: torch.Tensor,                     # [N, 2] px
        gt_labels: torch.Tensor,                      # [B, M, 1] long
        gt_obbs: torch.Tensor,                        # [B, M, 5] px (cx, cy, w, h, theta)
        gt_mask: torch.Tensor,                        # [B, M, 1] bool/float
        anc_strides: Optional[torch.Tensor] = None,   # [N] or [N, 1] stride per anchor
        return_in_any_gt: bool = False,
        return_fg_exact_iou: bool = False,
        p3_meta: Optional[Tuple[Any, ...]] = None,
        probiou_fn: Any = None,
        exact_iou_fn: Any = None,
        in_obb_fn: Any = None,
    ):
        bs, n_anc, nc = pd_scores.shape
        device = pd_scores.device
        _probiou = probiou_cs if probiou_fn is None else probiou_fn
        _exact_iou = exact_poly_iou_torch if exact_iou_fn is None else exact_iou_fn
        _in_obb = _compute_in_obb_masks if in_obb_fn is None else in_obb_fn

        target_obbs = torch.zeros((bs, n_anc, 5), device=device, dtype=torch.float32)
        target_scores = torch.zeros((bs, n_anc, nc), device=device, dtype=torch.float32)
        fg_mask = torch.zeros((bs, n_anc), device=device, dtype=torch.bool)
        assigned_gt_idx = torch.zeros((bs, n_anc), device=device, dtype=torch.long)
        rescued_mask = torch.zeros((bs, n_anc), device=device, dtype=torch.bool)
        in_any_gt = torch.zeros((bs, n_anc), device=device, dtype=torch.bool) if return_in_any_gt else None
        fg_exact_iou = torch.zeros((bs, n_anc), device=device, dtype=torch.float32) if return_fg_exact_iou else None

        ax = anc_points[:, 0].unsqueeze(0)  # [1, N]
        ay = anc_points[:, 1].unsqueeze(0)  # [1, N]
        p3_hw: Optional[Tuple[int, int]] = None
        p3_base_idx = 0
        p3_is_contig = False
        if p3_meta is not None:
            str_1d, min_s, p3_mask, p3_indices, p3_hw = p3_meta[:5]
            if len(p3_meta) >= 7:
                p3_base_idx, p3_is_contig = int(p3_meta[5]), bool(p3_meta[6])
        elif anc_strides is not None:
            str_1d = anc_strides.reshape(-1)
            min_s = float(str_1d.min().item())
            p3_mask = (str_1d <= min_s + 1e-3)
            p3_indices = p3_mask.nonzero(as_tuple=False).squeeze(-1)
        else:
            str_1d = None
            min_s = 8.0
            p3_mask = torch.ones((n_anc,), device=device, dtype=torch.bool)
            p3_indices = torch.arange(n_anc, device=device)
        has_p3_grid = (
            p3_hw is not None
            and anc_strides is not None
            and int(p3_indices.numel()) == int(p3_hw[0] * p3_hw[1])
        )
        if has_p3_grid and p3_meta is None and p3_hw is not None and p3_indices.numel() > 0:
            p3_base_idx = int(p3_indices[0].item())
            p3_is_contig = bool(int(p3_indices[-1].item()) - p3_base_idx + 1 == p3_hw[0] * p3_hw[1])

        has_cs = (pd_obbs.shape[-1] == 6)
        n_gts_cpu = gt_mask[:, :, 0].bool().sum(dim=1).tolist()

        # Pass 1: build sparse (g, n) candidate pairs per image, then batch ProbIoU + ExactPolyIoU
        # across the ENTIRE batch in a single GPU call (eliminates bs-1 redundant kernel launch storms).
        per_img: List[Dict[str, Any]] = []
        cat_gx: List[torch.Tensor] = []
        cat_gy: List[torch.Tensor] = []
        cat_gw: List[torch.Tensor] = []
        cat_gh: List[torch.Tensor] = []
        cat_gc: List[torch.Tensor] = []
        cat_gs: List[torch.Tensor] = []
        cat_px: List[torch.Tensor] = []
        cat_py: List[torch.Tensor] = []
        cat_pw: List[torch.Tensor] = []
        cat_ph: List[torch.Tensor] = []
        cat_pc: List[torch.Tensor] = []
        cat_ps: List[torch.Tensor] = []
        pair_counts: List[int] = []

        for bi in range(bs):
            n_gt = int(n_gts_cpu[bi])
            if n_gt == 0:
                continue
            valid = gt_mask[bi, :, 0].bool()
            g_obb = gt_obbs[bi, valid].float()         # [G, 5]
            g_cls = gt_labels[bi, valid, 0].long()     # [G]
            p_obb = pd_obbs[bi].float()                # [N, 5 or 6]
            p_sc = pd_scores[bi].float()               # [N, C]

            gx, gy, gw, gh, gt_th = g_obb[:, 0:1], g_obb[:, 1:2], g_obb[:, 2:3], g_obb[:, 3:4], g_obb[:, 4:5]
            gc = torch.cos(gt_th)
            gs = torch.sin(gt_th)
            margin_t = (str_1d.unsqueeze(0) if str_1d is not None else ax.new_full((1, 1), 8.0)) if in_any_gt is not None else None
            in_obb, near_any = _in_obb(ax, ay, gx, gy, gw, gh, gc, gs, margin_t)

            # P3-only SmallBoxRescue: tiny aerial objects (< 2*min_s) never get hijacked by
            # coincident stride-16 P4 centers (16k+8) sitting between stride-8 P3 centers (8k+4).
            dx = dy = None
            if self.small_box_rescue:
                if anc_strides is not None:
                    hijacked = (torch.maximum(gw[:, 0], gh[:, 0]) < (2.0 * min_s)) & (~in_obb[:, p3_indices].any(dim=1))
                    in_obb = in_obb & (~hijacked).unsqueeze(1)
                empty_gt = ~in_obb.any(dim=1)
                if has_p3_grid and p3_hw is not None:
                    h_p3, w_p3 = p3_hw
                    ix_e = ((g_obb[:, 0] / min_s) - 0.5).round().long().clamp(0, w_p3 - 1)
                    iy_e = ((g_obb[:, 1] / min_s) - 0.5).round().long().clamp(0, h_p3 - 1)
                    ng_col = p3_indices[iy_e * w_p3 + ix_e].unsqueeze(1)
                    in_obb.scatter_(1, ng_col, in_obb.gather(1, ng_col) | empty_gt.unsqueeze(1))
                    rescued_gt = empty_gt
                elif empty_gt.any():
                    dx = ax - gx
                    dy = ay - gy
                    e_idx = empty_gt.nonzero(as_tuple=False).squeeze(-1)
                    dx_p3 = dx[e_idx][:, p3_indices]
                    dy_p3 = dy[e_idx][:, p3_indices]
                    nearest_local = (dx_p3 * dx_p3 + dy_p3 * dy_p3).argmin(dim=1)
                    nearest_global = p3_indices[nearest_local]
                    in_obb[e_idx, nearest_global] = True
                    rescued_gt = empty_gt
                else:
                    rescued_gt = empty_gt
            else:
                rescued_gt = torch.zeros((n_gt,), device=device, dtype=torch.bool)

            if in_any_gt is not None and near_any is not None:
                in_any_gt[bi] = in_obb.any(dim=0) | near_any

            g_idx, n_idx = in_obb.nonzero(as_tuple=True)
            k_i = int(g_idx.numel())
            if k_i == 0:
                continue

            if has_cs:
                px, py, pw, ph, pc, ps = p_obb[n_idx].unbind(dim=-1)
            else:
                px, py, pw, ph, pth = p_obb[n_idx].unbind(dim=-1)
                pc, ps = torch.cos(pth), torch.sin(pth)
            cat_gx.append(g_obb[g_idx, 0])
            cat_gy.append(g_obb[g_idx, 1])
            cat_gw.append(g_obb[g_idx, 2])
            cat_gh.append(g_obb[g_idx, 3])
            cat_gc.append(gc[g_idx, 0])
            cat_gs.append(gs[g_idx, 0])
            cat_px.append(px)
            cat_py.append(py)
            cat_pw.append(pw)
            cat_ph.append(ph)
            cat_pc.append(pc)
            cat_ps.append(ps)
            pair_counts.append(k_i)
            per_img.append({
                "bi": bi,
                "n_gt": n_gt,
                "g_obb": g_obb,
                "g_cls": g_cls,
                "p_obb": p_obb,
                "p_sc": p_sc,
                "gc": gc,
                "gs": gs,
                "dx": dx if not has_p3_grid else None,
                "dy": dy if not has_p3_grid else None,
                "in_obb": in_obb,
                "rescued_gt": rescued_gt,
                "g_idx": g_idx,
                "n_idx": n_idx,
            })

        if not per_img:
            out: Tuple[Any, ...] = (target_obbs, target_scores, fg_mask, assigned_gt_idx, rescued_mask)
            if return_in_any_gt:
                out = (*out, in_any_gt)
            if return_fg_exact_iou:
                out = (*out, fg_exact_iou)
            return out

        # Single batched GPU call for all sparse candidate pairs across all B images
        all_gx = torch.cat(cat_gx, dim=0)
        all_gy = torch.cat(cat_gy, dim=0)
        all_gw = torch.cat(cat_gw, dim=0)
        all_gh = torch.cat(cat_gh, dim=0)
        all_gc = torch.cat(cat_gc, dim=0)
        all_gs = torch.cat(cat_gs, dim=0)
        all_px = torch.cat(cat_px, dim=0)
        all_py = torch.cat(cat_py, dim=0)
        all_pw = torch.cat(cat_pw, dim=0)
        all_ph = torch.cat(cat_ph, dim=0)
        all_pc = torch.cat(cat_pc, dim=0)
        all_ps = torch.cat(cat_ps, dim=0)

        all_piou = _probiou(all_gx, all_gy, all_gw, all_gh, all_gc, all_gs, all_px, all_py, all_pw, all_ph, all_pc, all_ps)
        all_eiou = _exact_iou(all_gx, all_gy, all_gw, all_gh, all_gc, all_gs, all_px, all_py, all_pw, all_ph, all_pc, all_ps)
        piou_splits = all_piou.split(pair_counts)
        eiou_splits = all_eiou.split(pair_counts)

        # Pass 2a: per-image topk, conflict resolution, and O(16) P3 retry candidate collection
        # (retries wait, so those of all images run in one call)
        p3_idx_cpu_cached = None if (p3_is_contig or not has_p3_grid) else p3_indices.cpu().numpy()

        pass2_recs: List[Dict[str, Any]] = []
        rcat_gx: List[torch.Tensor] = []
        rcat_gy: List[torch.Tensor] = []
        rcat_gw: List[torch.Tensor] = []
        rcat_gh: List[torch.Tensor] = []
        rcat_gc: List[torch.Tensor] = []
        rcat_gs: List[torch.Tensor] = []
        rcat_px: List[torch.Tensor] = []
        rcat_py: List[torch.Tensor] = []
        rcat_pw: List[torch.Tensor] = []
        rcat_ph: List[torch.Tensor] = []
        rcat_pc: List[torch.Tensor] = []
        rcat_ps: List[torch.Tensor] = []
        retry_counts: List[int] = []

        for rec, sp_piou, sp_eiou in zip(per_img, piou_splits, eiou_splits):
            bi = rec["bi"]
            n_gt = rec["n_gt"]
            g_obb = rec["g_obb"]
            g_cls = rec["g_cls"]
            p_obb = rec["p_obb"]
            p_sc = rec["p_sc"]
            gc = rec["gc"]
            gs = rec["gs"]
            in_obb = rec["in_obb"]
            rescued_gt = rec["rescued_gt"]
            g_idx = rec["g_idx"]
            n_idx = rec["n_idx"]

            sp_rank_iou = 0.5 * sp_piou + 0.5 * sp_eiou
            sp_cal_iou = 0.25 * sp_piou + 0.75 * sp_eiou
            sp_cls = p_sc[n_idx, g_cls[g_idx]]
            sp_align = sp_cls.pow(self.alpha) * sp_rank_iou.pow(self.beta)

            align_metric = torch.zeros((n_gt, n_anc), device=device, dtype=torch.float32)
            align_metric[g_idx, n_idx] = sp_align

            k = min(self.topk, n_anc)
            topk_vals, topk_idx = torch.topk(align_metric, k, dim=1, largest=True)
            is_pos = torch.zeros((n_gt, n_anc), device=device, dtype=torch.bool)
            is_pos.scatter_(1, topk_idx, topk_vals > 0.0)

            zero_pos = ~is_pos.any(dim=1)
            pos_count_pre = is_pos.sum(dim=0)
            has_zero, has_conf = torch.stack((zero_pos.any(), (pos_count_pre > 1).any())).tolist()
            if has_zero:
                z_idx = zero_pos.nonzero(as_tuple=False).squeeze(-1)
                z_map = torch.full((n_gt,), -1, device=device, dtype=torch.long)
                z_map[z_idx] = torch.arange(z_idx.numel(), device=device, dtype=torch.long)
                z_rows = z_map[g_idx]
                z_valid = z_rows >= 0
                z_rank = in_obb[z_idx].float() * 2.0
                if z_valid.any():
                    z_rank[z_rows[z_valid], n_idx[z_valid]] += sp_rank_iou[z_valid]
                best_in = z_rank.argmax(dim=1)
                is_pos[z_idx, best_in] = True
                pos_count = is_pos.sum(dim=0)
                has_conf = bool((pos_count > 1).any().item())
            else:
                pos_count = pos_count_pre

            # Resolve multi-GT anchor conflicts (protect tiny vehicles on P3 overlapping large harbors)
            if has_conf:
                c_pos = (pos_count > 1).nonzero(as_tuple=False).squeeze(-1)
                if self.small_p3_conflict:
                    c_is_p3 = p3_mask[c_pos]
                    p3_c = c_pos[c_is_p3]
                    hi_c = c_pos[~c_is_p3]
                    if p3_c.numel() > 0:
                        gt_areas = (g_obb[:, 2] * g_obb[:, 3]).unsqueeze(1)  # [G, 1]
                        masked_area = torch.where(
                            is_pos[:, p3_c],
                            gt_areas.expand(-1, p3_c.numel()),
                            torch.full((n_gt, p3_c.numel()), 1e18, device=device),
                        )
                        best_small = masked_area.argmin(dim=0)
                        is_pos[:, p3_c] = False
                        is_pos[best_small, p3_c] = True
                else:
                    hi_c = c_pos

                if hi_c.numel() > 0:
                    col_map = torch.full((n_anc,), -1, device=device, dtype=torch.long)
                    col_map[hi_c] = torch.arange(hi_c.numel(), device=device, dtype=torch.long)
                    c_cols = col_map[n_idx]
                    c_valid = c_cols >= 0
                    hi_cal = torch.zeros((n_gt, hi_c.numel()), device=device, dtype=torch.float32)
                    if c_valid.any():
                        hi_cal[g_idx[c_valid], c_cols[c_valid]] = sp_cal_iou[c_valid]
                    best_hi = (hi_cal * is_pos[:, hi_c].float()).argmax(dim=0)
                    is_pos[:, hi_c] = False
                    is_pos[best_hi, hi_c] = True

            # Bounded nearest-free P3 retry for tiny GTs displaced by crowded P3 anchor collisions
            retry_g_t: Optional[torch.Tensor] = None
            retry_n_t: Optional[torch.Tensor] = None
            if self.small_box_rescue and p3_indices.numel() > 0:
                lost_gt = ~is_pos.any(dim=1)
                if lost_gt.any():
                    taken_p3 = is_pos[:, p3_indices].any(dim=0)
                    lost_ids = lost_gt.nonzero(as_tuple=False).squeeze(-1)
                    gt_areas_lost = g_obb[lost_ids, 2] * g_obb[lost_ids, 3]
                    lost_ids = lost_ids[torch.argsort(gt_areas_lost)]
                    base_s = min_s if anc_strides is not None else 8.0
                    max_d2 = (1.5 * base_s) ** 2
                    retry_g: List[int] = []
                    retry_n: List[int] = []

                    if has_p3_grid and p3_hw is not None:
                        h_p3, w_p3 = p3_hw
                        taken_np = taken_p3.view(h_p3, w_p3).cpu().numpy()
                        lost_ids_cpu = lost_ids.cpu().tolist()
                        lost_xy_cpu = g_obb[lost_ids, :2].cpu().numpy()
                        inv_s = 1.0 / base_s
                        for li, g_i in enumerate(lost_ids_cpu):
                            gx_v = float(lost_xy_cpu[li, 0])
                            gy_v = float(lost_xy_cpu[li, 1])
                            fx = gx_v * inv_s - 0.5
                            fy = gy_v * inv_s - 0.5
                            ix0 = max(0, int(math.floor(fx - 1.5)))
                            ix1 = min(w_p3 - 1, int(math.ceil(fx + 1.5)))
                            iy0 = max(0, int(math.floor(fy - 1.5)))
                            iy1 = min(h_p3 - 1, int(math.ceil(fy + 1.5)))
                            best_d2 = max_d2 + 1.0
                            best_iy = -1
                            best_ix = -1
                            for iy in range(iy0, iy1 + 1):
                                ay_v = (iy + 0.5) * base_s
                                dy_v = ay_v - gy_v
                                dy2 = dy_v * dy_v
                                if dy2 > best_d2:
                                    continue
                                row_taken = taken_np[iy]
                                for ix in range(ix0, ix1 + 1):
                                    if row_taken[ix]:
                                        continue
                                    dx_v = (ix + 0.5) * base_s - gx_v
                                    d2_v = dx_v * dx_v + dy2
                                    if d2_v <= max_d2 and d2_v < best_d2:
                                        best_d2 = d2_v
                                        best_iy = iy
                                        best_ix = ix
                            if best_iy >= 0:
                                taken_np[best_iy, best_ix] = True
                                loc_flat = best_iy * w_p3 + best_ix
                                n_i = (p3_base_idx + loc_flat) if p3_is_contig else int(p3_idx_cpu_cached[loc_flat])  # type: ignore[index]
                                retry_g.append(g_i)
                                retry_n.append(n_i)
                    else:
                        dx_all = rec["dx"] if rec["dx"] is not None else (ax - g_obb[:, 0:1])
                        dy_all = rec["dy"] if rec["dy"] is not None else (ay - g_obb[:, 1:2])
                        d2_l = (dx_all[lost_ids][:, p3_indices].pow(2) + dy_all[lost_ids][:, p3_indices].pow(2)).cpu().numpy()
                        taken_np = taken_p3.cpu().numpy()
                        lost_ids_cpu = lost_ids.cpu().tolist()
                        p3_idx_cpu = p3_indices.cpu().numpy()
                        for li, g_i in enumerate(lost_ids_cpu):
                            row_d2 = np.where(taken_np, 1e18, d2_l[li])
                            best_loc = int(row_d2.argmin())
                            if float(row_d2[best_loc]) <= max_d2:
                                taken_np[best_loc] = True
                                retry_g.append(g_i)
                                retry_n.append(int(p3_idx_cpu[best_loc]))

                    if retry_g:
                        retry_g_t = torch.tensor(retry_g, device=device, dtype=torch.long)
                        retry_n_t = torch.tensor(retry_n, device=device, dtype=torch.long)
                        is_pos[retry_g_t, retry_n_t] = True
                        rescued_gt[retry_g_t] = True
                        if has_cs:
                            rpx, rpy, rpw, rph, rpc, rps = p_obb[retry_n_t].unbind(dim=-1)
                        else:
                            rpx, rpy, rpw, rph, rpth = p_obb[retry_n_t].unbind(dim=-1)
                            rpc, rps = torch.cos(rpth), torch.sin(rpth)
                        rcat_gx.append(g_obb[retry_g_t, 0])
                        rcat_gy.append(g_obb[retry_g_t, 1])
                        rcat_gw.append(g_obb[retry_g_t, 2])
                        rcat_gh.append(g_obb[retry_g_t, 3])
                        rcat_gc.append(gc[retry_g_t, 0])
                        rcat_gs.append(gs[retry_g_t, 0])
                        rcat_px.append(rpx)
                        rcat_py.append(rpy)
                        rcat_pw.append(rpw)
                        rcat_ph.append(rph)
                        rcat_pc.append(rpc)
                        rcat_ps.append(rps)
                        retry_counts.append(len(retry_g))
                    else:
                        retry_counts.append(0)
                else:
                    retry_counts.append(0)
            else:
                retry_counts.append(0)

            pass2_recs.append({
                "bi": bi, "n_gt": n_gt, "g_obb": g_obb, "g_cls": g_cls, "p_sc": p_sc,
                "rescued_gt": rescued_gt, "g_idx": g_idx, "n_idx": n_idx,
                "sp_cal_iou": sp_cal_iou, "sp_eiou": sp_eiou,
                "align_metric": align_metric, "is_pos": is_pos,
                "retry_g_t": retry_g_t, "retry_n_t": retry_n_t,
            })

        # One call for the retries of all images
        if rcat_gx:
            r_all_piou = _probiou(
                torch.cat(rcat_gx), torch.cat(rcat_gy), torch.cat(rcat_gw), torch.cat(rcat_gh),
                torch.cat(rcat_gc), torch.cat(rcat_gs), torch.cat(rcat_px), torch.cat(rcat_py),
                torch.cat(rcat_pw), torch.cat(rcat_ph), torch.cat(rcat_pc), torch.cat(rcat_ps),
            )
            r_all_eiou = _exact_iou(
                torch.cat(rcat_gx), torch.cat(rcat_gy), torch.cat(rcat_gw), torch.cat(rcat_gh),
                torch.cat(rcat_gc), torch.cat(rcat_gs), torch.cat(rcat_px), torch.cat(rcat_py),
                torch.cat(rcat_pw), torch.cat(rcat_ph), torch.cat(rcat_pc), torch.cat(rcat_ps),
            )
            r_piou_splits = r_all_piou.split(retry_counts)
            r_eiou_splits = r_all_eiou.split(retry_counts)
        else:
            r_piou_splits = [None] * len(pass2_recs)  # type: ignore[assignment]
            r_eiou_splits = [None] * len(pass2_recs)  # type: ignore[assignment]

        # Pass 2b: finalize sparse soft targets on positive anchors
        for rrec, r_piou, r_eiou_t in zip(pass2_recs, r_piou_splits, r_eiou_splits):
            bi = rrec["bi"]
            n_gt = rrec["n_gt"]
            g_obb = rrec["g_obb"]
            g_cls = rrec["g_cls"]
            p_sc = rrec["p_sc"]
            rescued_gt = rrec["rescued_gt"]
            g_idx = rrec["g_idx"]
            n_idx = rrec["n_idx"]
            sp_cal_iou = rrec["sp_cal_iou"]
            sp_eiou = rrec["sp_eiou"]
            align_metric = rrec["align_metric"]
            is_pos = rrec["is_pos"]
            retry_g_t = rrec["retry_g_t"]
            retry_n_t = rrec["retry_n_t"]
            r_cal_t: Optional[torch.Tensor] = None
            if retry_g_t is not None and retry_n_t is not None and r_piou is not None and r_eiou_t is not None:
                r_rank = 0.5 * r_piou + 0.5 * r_eiou_t
                r_cal_t = 0.25 * r_piou + 0.75 * r_eiou_t
                r_cls = p_sc[retry_n_t, g_cls[retry_g_t]]
                align_metric[retry_g_t, retry_n_t] = r_cls.pow(self.alpha) * r_rank.pow(self.beta)

            fg = is_pos.any(dim=0)  # [N]
            fg_idx = fg.nonzero(as_tuple=False).squeeze(-1)
            if fg_idx.numel() == 0:
                continue
            gt_idx_per_anc = is_pos.float().argmax(dim=0)  # [N]
            fg_mask[bi] = fg
            assigned_gt_idx[bi] = gt_idx_per_anc
            target_obbs[bi] = g_obb[gt_idx_per_anc]
            rescued_mask[bi] = fg & rescued_gt[gt_idx_per_anc]

            fg_gt = gt_idx_per_anc[fg_idx]  # [K_fg]
            fg_align = align_metric[fg_gt, fg_idx]
            fg_cal = torch.zeros_like(fg_align)
            fg_ei = torch.zeros_like(fg_align) if fg_exact_iou is not None else None

            anc_to_fg = torch.full((n_anc,), -1, device=device, dtype=torch.long)
            anc_to_fg[fg_idx] = torch.arange(fg_idx.numel(), device=device, dtype=torch.long)
            sp_is_fg = is_pos[g_idx, n_idx]
            sp_fg_pos = sp_is_fg.nonzero(as_tuple=False).squeeze(-1)
            if sp_fg_pos.numel() > 0:
                slot = anc_to_fg[n_idx[sp_fg_pos]]
                fg_cal[slot] = sp_cal_iou[sp_fg_pos]
                if fg_ei is not None:
                    fg_ei[slot] = sp_eiou[sp_fg_pos]
            if retry_n_t is not None and r_cal_t is not None:
                r_slot = anc_to_fg[retry_n_t]
                valid_r = (r_slot >= 0).nonzero(as_tuple=False).squeeze(-1)
                if valid_r.numel() > 0:
                    fg_cal[r_slot[valid_r]] = r_cal_t[valid_r]
                    if fg_ei is not None and r_eiou_t is not None:
                        fg_ei[r_slot[valid_r]] = r_eiou_t[valid_r]

            if fg_exact_iou is not None and fg_ei is not None:
                fg_exact_iou[bi, fg_idx] = fg_ei

            max_align_g = torch.zeros((n_gt,), device=device, dtype=torch.float32)
            max_align_g.scatter_reduce_(0, fg_gt, fg_align, reduce="amax", include_self=True)
            max_iou_g = torch.zeros((n_gt,), device=device, dtype=torch.float32)
            max_iou_g.scatter_reduce_(0, fg_gt, fg_cal, reduce="amax", include_self=True)
            norm_fg = fg_align * max_iou_g[fg_gt] / max_align_g[fg_gt].clamp(min=self.eps)
            target_scores[bi, fg_idx, g_cls[fg_gt]] = norm_fg.clamp(0.0, 1.0)

        out = (target_obbs, target_scores, fg_mask, assigned_gt_idx, rescued_mask)
        if return_in_any_gt:
            out = (*out, in_any_gt)
        if return_fg_exact_iou:
            out = (*out, fg_exact_iou)
        return out


# =============================================================================
# 3. Loss
# =============================================================================

class OBBLoss(nn.Module):
    """Loss for oriented boxes: classes, ProbIoU with an angle term, distances, and the predicted overlap."""

    def __init__(
        self,
        num_classes: int = 15,
        strides: Sequence[int] = (8, 16, 32),
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        obb_iou_weight: float = 1.0,
        obb_iou_neg_weight: float = 0.0,
        ltrb_l1_weight: float = 0.0,
        angle_cos4_weight: float = 0.15,
        uv_norm_weight: float = 0.005,
        signed_ltrb: bool = True,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
        small_box_rescue: bool = True,
        small_p3_conflict: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.strides = tuple(int(s) for s in strides)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.obb_iou_weight = float(obb_iou_weight)
        self.obb_iou_neg_weight = float(obb_iou_neg_weight)
        self.ltrb_l1_weight = float(ltrb_l1_weight)
        self.angle_cos4_weight = float(angle_cos4_weight)
        self.uv_norm_weight = float(uv_norm_weight)
        self.signed_ltrb = bool(signed_ltrb)
        self.assigner = OBBTaskAlignedAssigner(
            topk=10,
            num_classes=self.num_classes,
            alpha=float(tal_alpha),
            beta=float(tal_beta),
            small_box_rescue=small_box_rescue,
            small_p3_conflict=small_p3_conflict,
        )
        self._anchor_cache: Dict[Tuple[Any, ...], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[Any, ...]]] = {}
        self._probiou_fn: Any = probiou_cs
        self._exact_iou_fn: Any = exact_poly_iou_torch
        self._in_obb_fn: Any = _compute_in_obb_masks

    def enable_compiled_loss(self, mode: str = "default") -> None:
        """Fuse ProbIoU, ExactPolyIoU, and point-in-OBB geometry chains with TorchInductor (dynamic shapes)."""
        if hasattr(torch, "compile"):
            self._probiou_fn = torch.compile(probiou_cs, mode="default", dynamic=True)
            self._exact_iou_fn = torch.compile(exact_poly_iou_torch, mode="default", dynamic=True)
            self._in_obb_fn = torch.compile(_compute_in_obb_masks, mode="default", dynamic=True)

    def _get_anchors_cached(self, feats: Sequence[torch.Tensor], device: torch.device):
        shapes = tuple((int(f.shape[-2]), int(f.shape[-1])) for f in feats)
        key = (shapes, str(device))
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        anc_grid, str_t = cell_centers(shapes, self.strides, device)
        anc_px = anc_grid * str_t
        str_1d = str_t.reshape(-1)
        min_s = float(min(self.strides))
        p3_mask = str_1d <= min_s + 1e-3
        p3_indices = p3_mask.nonzero(as_tuple=False).squeeze(-1)
        p3_hw = shapes[self.strides.index(min(self.strides))]
        p3_base_idx = int(p3_indices[0].item()) if p3_indices.numel() > 0 else 0
        p3_is_contig = bool(
            p3_indices.numel() == p3_hw[0] * p3_hw[1]
            and int(p3_indices[-1].item()) - p3_base_idx + 1 == p3_hw[0] * p3_hw[1]
        )
        cached = (anc_grid, str_t, anc_px, (str_1d, min_s, p3_mask, p3_indices, p3_hw, p3_base_idx, p3_is_contig))
        self._anchor_cache[key] = cached
        return cached

    def _make_anchors(self, feats: Sequence[torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        anc_grid, str_t, _, _ = self._get_anchors_cached(feats, device)
        return anc_grid, str_t

    def forward(
        self,
        raw_out: Tuple,
        gt_obbs: torch.Tensor,    # [B, M, 5] px (cx, cy, w, h, theta)
        gt_labels: torch.Tensor,  # [B, M, 1] long
        gt_mask: torch.Tensor,    # [B, M, 1] bool
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if len(raw_out) == 4:
            box_outs, cls_outs, ang_outs, oi_outs = raw_out
        else:
            box_outs, cls_outs, ang_outs = raw_out
            oi_outs = None

        bs = box_outs[0].shape[0]
        device = box_outs[0].device
        ang_ch = int(ang_outs[0].shape[1])

        with torch.amp.autocast(device_type=device.type, enabled=False):
            anc_grid, str_t, anc_px, p3_meta = self._get_anchors_cached(box_outs, device)

            box_cat = torch.cat([o.reshape(bs, 4, -1) for o in box_outs], dim=2).float()
            ltrb_raw = box_cat.transpose(1, 2)
            ltrb_flat = ltrb_raw if self.signed_ltrb else F.relu(ltrb_raw)

            cls_flat = torch.cat([o.reshape(bs, self.num_classes, -1) for o in cls_outs], dim=2).transpose(1, 2).float()
            ang_flat = torch.cat([o.reshape(bs, ang_ch, -1) for o in ang_outs], dim=2).transpose(1, 2).float()
            oi_flat = (
                torch.cat([o.reshape(bs, 1, -1) for o in oi_outs], dim=2).transpose(1, 2).float()
                if oi_outs is not None
                else None
            )

            if ang_ch == 2:
                cx, cy, pw, ph, pc, ps = decode_obb_ltrb_uv(
                    ltrb_flat, ang_flat, anc_grid.unsqueeze(0), str_t.unsqueeze(0), eps=1e-8, return_cs=True
                )
                pred_cs = torch.cat((cx, cy, pw, ph, pc, ps), dim=-1)  # [B, N, 6]
            else:
                pred_5 = decode_obb_ltrb_angle(ltrb_flat, ang_flat, anc_grid.unsqueeze(0), str_t.unsqueeze(0))
                pth = pred_5[..., 4:5]
                pred_cs = torch.cat((pred_5[..., :4], torch.cos(pth), torch.sin(pth)), dim=-1)

            pd_scores = cls_flat.sigmoid().detach()
            want_oi_fg = oi_flat is not None and self.obb_iou_weight > 0.0
            want_oi_neg = want_oi_fg and self.obb_iou_neg_weight > 0.0
            asgn_out = self.assigner(
                pd_scores, pred_cs.detach(), anc_px, gt_labels, gt_obbs, gt_mask,
                anc_strides=str_t,
                return_in_any_gt=want_oi_neg,
                return_fg_exact_iou=want_oi_fg,
                p3_meta=p3_meta,
                probiou_fn=self._probiou_fn,
                exact_iou_fn=self._exact_iou_fn,
                in_obb_fn=self._in_obb_fn,
            )
            target_obbs, target_scores, fg_mask, _, rescued_mask = asgn_out[:5]
            idx_extra = 5
            if want_oi_neg:
                in_any_gt = asgn_out[idx_extra]
                idx_extra += 1
            else:
                in_any_gt = None
            fg_exact_iou = asgn_out[idx_extra] if want_oi_fg else None

            target_scores_sum = target_scores.sum().clamp(min=1.0)
            loss_cls = F.binary_cross_entropy_with_logits(cls_flat, target_scores, reduction="sum") / target_scores_sum

            loss_box = pred_cs.new_tensor(0.0)
            loss_l1 = pred_cs.new_tensor(0.0)
            loss_oi = pred_cs.new_tensor(0.0)
            # One nonzero() for all indexing below
            fg_b, fg_n = fg_mask.nonzero(as_tuple=True)
            if fg_b.numel() > 0:
                w_fg = target_scores.sum(dim=-1)[fg_b, fg_n]
                w_fg = torch.where(rescued_mask[fg_b, fg_n], w_fg.clamp(min=0.05), w_fg)
                w_sum = w_fg.sum().clamp(min=1.0)

                p_fg = pred_cs[fg_b, fg_n]        # [K, 6] (cx, cy, w, h, c, s)
                t_fg = target_obbs[fg_b, fg_n]    # [K, 5] (cx, cy, w, h, theta)
                tc = torch.cos(t_fg[:, 4])
                ts = torch.sin(t_fg[:, 4])

                p_ious = self._probiou_fn(
                    p_fg[:, 0], p_fg[:, 1], p_fg[:, 2], p_fg[:, 3], p_fg[:, 4], p_fg[:, 5],
                    t_fg[:, 0], t_fg[:, 1], t_fg[:, 2], t_fg[:, 3], tc, ts,
                )
                reg_err = 1.0 - p_ious
                if self.angle_cos4_weight > 0.0:
                    cos4 = angle_cos4_loss_cs(p_fg[:, 4], p_fg[:, 5], tc, ts)
                    log_ar = torch.log(t_fg[:, 2].clamp(min=1e-3) / t_fg[:, 3].clamp(min=1e-3))
                    # The angle matters less for long boxes: YOLO26 paper, arXiv 2606.03748, equation 15
                    ar_w = torch.exp(-(log_ar * log_ar) / 9.0)
                    reg_err = reg_err + self.angle_cos4_weight * ar_w * cos4
                if ang_ch == 2 and self.uv_norm_weight > 0.0:
                    uv_fg = ang_flat[fg_b, fg_n]
                    uv_norm = torch.sqrt(uv_fg[:, 0] ** 2 + uv_fg[:, 1] ** 2 + 1e-8)
                    reg_err = reg_err + self.uv_norm_weight * (uv_norm - 1.0).pow(2)
                loss_box = (reg_err * w_fg).sum() / w_sum

                if self.ltrb_l1_weight > 0.0:
                    with torch.no_grad():
                        pc_d = p_fg[:, 4].detach()
                        ps_d = p_fg[:, 5].detach()
                        d0 = pc_d * tc + ps_d * ts
                        d1 = -pc_d * ts + ps_d * tc
                        use_swap = d1.abs() > d0.abs()
                        sgn0 = torch.where(d0 >= 0.0, torch.ones_like(d0), -torch.ones_like(d0))
                        sgn1 = torch.where(d1 >= 0.0, torch.ones_like(d1), -torch.ones_like(d1))
                        ac = torch.where(use_swap, -sgn1 * ts, sgn0 * tc)
                        as_ = torch.where(use_swap, sgn1 * tc, sgn0 * ts)
                        aw_px = torch.where(use_swap, t_fg[:, 3], t_fg[:, 2])
                        ah_px = torch.where(use_swap, t_fg[:, 2], t_fg[:, 3])

                        anc_fg = anc_grid[fg_n]
                        str_fg = str_t[fg_n, 0]
                        target_ltrb = distances_from_rotated_boxes(
                            t_fg[:, 0] / str_fg, t_fg[:, 1] / str_fg, aw_px / str_fg, ah_px / str_fg, ac, as_, anc_fg
                        )
                        if not self.signed_ltrb:
                            target_ltrb = target_ltrb.clamp(min=0.0)
                    l1_per_fg = F.l1_loss(ltrb_flat[fg_b, fg_n], target_ltrb, reduction="none").mean(dim=-1)
                    loss_l1 = (l1_per_fg * w_fg).sum() / w_sum

                if want_oi_fg and oi_flat is not None:
                    exact_ious = fg_exact_iou[fg_b, fg_n] if fg_exact_iou is not None else self._exact_iou_fn(
                        p_fg[:, 0].detach(), p_fg[:, 1].detach(), p_fg[:, 2].detach(), p_fg[:, 3].detach(),
                        p_fg[:, 4].detach(), p_fg[:, 5].detach(),
                        t_fg[:, 0], t_fg[:, 1], t_fg[:, 2], t_fg[:, 3], tc, ts,
                    )
                    loss_oi = (
                        F.binary_cross_entropy_with_logits(
                            oi_flat[fg_b, fg_n, 0], exact_ious, reduction="none"
                        )
                        * w_fg
                    ).sum() / w_sum
            else:
                loss_box = pred_cs.sum() * 0.0 + ang_flat.sum() * 0.0
                if want_oi_fg and oi_flat is not None:
                    loss_oi = oi_flat.sum() * 0.0

            if want_oi_neg and in_any_gt is not None and oi_flat is not None:
                # Teach the predicted overlap that background is 0
                # (~fg_mask & ~in_any_gt): mathematically identical to per-image top-k_neg BCE mean.
                bg_elig = (~fg_mask) & (~in_any_gt)
                oi_sq = oi_flat.squeeze(-1)
                n_anc_cur = oi_sq.shape[1]
                k_cap = min(512, n_anc_cur)
                k_vec = (2 * fg_mask.sum(dim=1)).clamp(min=32, max=k_cap)  # [B]
                masked_cls = pd_scores.amax(dim=-1).masked_fill(~bg_elig, -1.0)
                top_vals, top_idx = torch.topk(masked_cls, k_cap, dim=1, largest=True)
                rank_ids = torch.arange(k_cap, device=device).unsqueeze(0)
                sel_valid = (rank_ids < k_vec.unsqueeze(1)) & (top_vals >= 0.0)
                oi_neg = oi_sq.gather(1, top_idx)
                bce_neg = F.binary_cross_entropy_with_logits(
                    oi_neg, torch.zeros_like(oi_neg), reduction="none"
                ) * sel_valid.float()
                cnt_per_img = sel_valid.sum(dim=1)
                has_img = cnt_per_img > 0
                per_img_mean = torch.where(
                    has_img,
                    bce_neg.sum(dim=1) / cnt_per_img.clamp(min=1).float(),
                    torch.zeros_like(cnt_per_img, dtype=torch.float32),
                )
                n_has = has_img.sum().float()
                neg_loss = torch.where(
                    n_has > 0.0,
                    per_img_mean.sum() / n_has.clamp(min=1.0),
                    per_img_mean.new_tensor(0.0),
                )
                loss_oi = loss_oi + self.obb_iou_neg_weight * neg_loss

            total = (
                self.box_weight * loss_box
                + self.ltrb_l1_weight * loss_l1
                + self.cls_weight * loss_cls
                + self.obb_iou_weight * loss_oi
            )
        return total, (total.detach(), loss_box.detach(), loss_cls.detach(), loss_oi.detach())


# =============================================================================
# 4. NMS and scoring
# =============================================================================

@torch.no_grad()
def postprocess_obb(
    pred_obbs: torch.Tensor,                 # [B, N, 5] (cx, cy, w, h, theta_rad)
    scores: torch.Tensor,                    # [B, N, C] sigmoid probs
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.45,
    max_det: int = 1000,
    obb_iou: Optional[torch.Tensor] = None,  # optional [B, N, 1]
    obb_iou_alpha: float = 0.0,
    cls_gate: bool = True,
    cls_gate_thresh: Optional[float] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-class exact rotated NMS using `rotated_nms_exact_np` (exact OpenCV polygon IoU).

    When `cls_gate=True` (default), enforces both a low raw-class candidate floor
    (`cls > min(conf_thresh, 0.01)` unless overridden via `cls_gate_thresh`) to block
    background anchors from flooding NMS AND the final fused-score threshold (`sc > conf_thresh`)
    so production thresholds (`e.g. 0.25`) always match the returned confidence scores.
    """
    results: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    has_oi = obb_iou is not None and obb_iou_alpha > 0.0
    gate_thr = float(cls_gate_thresh) if cls_gate_thresh is not None else min(float(conf_thresh), 0.01)
    for bi in range(pred_obbs.shape[0]):
        cls_sc = scores[bi]
        if has_oi:
            a = float(obb_iou_alpha)
            oi = obb_iou[bi].clamp(1e-7, 1.0)
            sc = cls_sc.clamp(1e-7, 1.0).pow(1.0 - a) * oi.pow(a)
        else:
            sc = cls_sc
        if cls_gate and has_oi:
            cand_mask = (cls_sc > gate_thr) & (sc > conf_thresh)
        else:
            cand_mask = sc > conf_thresh
        cand_a, cand_c = cand_mask.nonzero(as_tuple=True)
        if cand_a.numel() == 0:
            results.append((np.zeros((0, 5), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)))
            continue
        o_t = pred_obbs[bi, cand_a]
        s_t = sc[cand_a, cand_c]
        c_t = cand_c
        if s_t.numel() > 5000:
            top = torch.topk(s_t, 5000).indices
            o_t, s_t, c_t = o_t[top], s_t[top], c_t[top]

        o_np = o_t.cpu().numpy().astype(np.float32)
        s_np = s_t.cpu().numpy().astype(np.float32)
        c_np = c_t.cpu().numpy().astype(np.int64)

        finite = np.isfinite(o_np).all(axis=1) & np.isfinite(s_np) & (o_np[:, 2] > 1e-3) & (o_np[:, 3] > 1e-3)
        if not np.all(finite):
            o_np, s_np, c_np = o_np[finite], s_np[finite], c_np[finite]
        if len(s_np) == 0:
            results.append((np.zeros((0, 5), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)))
            continue

        keep_all: List[int] = []
        for cls_id in np.unique(c_np):
            idx = np.nonzero(c_np == cls_id)[0]
            kept_local = rotated_nms_exact_np(o_np[idx], s_np[idx], iou_thresh=float(iou_thresh))
            if len(kept_local) > 0:
                keep_all.extend(idx[kept_local].tolist())
        if not keep_all:
            results.append((np.zeros((0, 5), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)))
            continue
        keep_arr = np.asarray(keep_all, dtype=np.int64)
        order = np.argsort(-s_np[keep_arr])[:max_det]
        keep_arr = keep_arr[order]
        results.append((o_np[keep_arr], s_np[keep_arr], c_np[keep_arr]))
    return results


def compute_obb_map(
    predictions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ground_truths: List[Tuple[np.ndarray, np.ndarray]],
    num_classes: int = 15,
) -> Dict[str, float]:
    """
    Exact rotated-polygon COCO mAP50:95, mAP50, mAP75 (exact 101-point pycocotools interpolation).
    predictions[i] = (obbs [P, 5], scores [P], labels [P])
    ground_truths[i] = (obbs [G, 5], labels [G])
    """
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    ap_matrix = []
    ap50_per_cls: Dict[int, float] = {}

    for cls_id in range(num_classes):
        gt_by_img: Dict[int, np.ndarray] = {}
        total_gt = 0
        for img_i, (go, gl) in enumerate(ground_truths):
            m = gl == cls_id
            if np.any(m):
                gt_by_img[img_i] = go[m]
                total_gt += int(m.sum())
        if total_gt == 0:
            continue

        det_img, det_sc, det_obb = [], [], []
        for img_i, (po, ps, pl) in enumerate(predictions):
            m = pl == cls_id
            if np.any(m):
                det_img.append(np.full(int(m.sum()), img_i, dtype=np.int64))
                det_sc.append(ps[m])
                det_obb.append(po[m])
        if not det_sc:
            ap_matrix.append(np.zeros(len(iou_thresholds), dtype=np.float64))
            ap50_per_cls[cls_id] = 0.0
            continue

        det_img_a = np.concatenate(det_img)
        det_sc_a = np.concatenate(det_sc)
        det_obb_a = np.concatenate(det_obb, axis=0)
        order = np.argsort(-det_sc_a)
        det_img_a = det_img_a[order]
        det_obb_a = det_obb_a[order]

        iou_cache: Dict[int, np.ndarray] = {}
        img_det_local_idx = np.zeros(len(det_img_a), dtype=np.int64)
        for img_i in np.unique(det_img_a):
            if int(img_i) not in gt_by_img:
                continue
            d_pos = np.nonzero(det_img_a == img_i)[0]
            img_det_local_idx[d_pos] = np.arange(len(d_pos), dtype=np.int64)
            iou_cache[int(img_i)] = exact_rotated_iou_matrix(det_obb_a[d_pos], gt_by_img[int(img_i)])

        cls_aps = np.zeros(len(iou_thresholds), dtype=np.float64)
        x101 = np.linspace(0.0, 1.0, 101)
        for ti, thr in enumerate(iou_thresholds):
            matched = {img_i: np.zeros(len(g), dtype=bool) for img_i, g in gt_by_img.items()}
            tp = np.zeros(len(det_img_a), dtype=np.float64)
            fp = np.zeros(len(det_img_a), dtype=np.float64)
            for di, img_i in enumerate(det_img_a.tolist()):
                if img_i not in iou_cache:
                    fp[di] = 1.0
                    continue
                row = iou_cache[img_i][img_det_local_idx[di]]
                unmatched_row = np.where(matched[img_i], -1.0, row)
                best_j = int(np.argmax(unmatched_row))
                if unmatched_row[best_j] >= thr:
                    matched[img_i][best_j] = True
                    tp[di] = 1.0
                else:
                    fp[di] = 1.0
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec = cum_tp / float(total_gt)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            mpre = np.maximum.accumulate(prec[::-1])[::-1]
            inds = np.searchsorted(rec, x101, side="left")
            q = np.zeros(len(x101), dtype=np.float64)
            valid_i = inds < len(mpre)
            q[valid_i] = mpre[inds[valid_i]]
            cls_aps[ti] = float(np.mean(q))
        ap_matrix.append(cls_aps)
        ap50_per_cls[cls_id] = float(cls_aps[0])

    if not ap_matrix:
        return {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0}
    mat = np.stack(ap_matrix, axis=0)
    return {
        "mAP50_95": float(mat.mean()),
        "mAP50": float(mat[:, 0].mean()),
        "mAP75": float(mat[:, 5].mean()),
    }


@torch.inference_mode()
def evaluate_obb_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.45,
    max_det: int = 1000,
    channels_last: bool = False,
    obb_iou_alpha: float = 0.0,
) -> Dict[str, float]:
    """Evaluate LibreYOLO26-OBB on validation loader using exact rotated polygon IoU."""
    model.eval()
    preds_all: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    gts_all: List[Tuple[np.ndarray, np.ndarray]] = []
    num_classes = int(getattr(model, "num_classes", 15))

    for imgs, gt_obbs, gt_labels, gt_mask, metas in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
            imgs = imgs.permute(0, 3, 1, 2)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().mul_(1.0 / 255.0)
        if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
            imgs = imgs.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(imgs)
        if len(out) == 3:
            obbs_p, scores_p, oi_p = out
        else:
            obbs_p, scores_p = out
            oi_p = None
        dets = postprocess_obb(
            obbs_p.float(), scores_p.float(),
            conf_thresh=conf_thresh, iou_thresh=iou_thresh,
            max_det=max_det,
            obb_iou=(oi_p.float() if oi_p is not None else None),
            obb_iou_alpha=obb_iou_alpha,
        )
        for i, det in enumerate(dets):
            preds_all.append(det)
            m = gt_mask[i, :, 0].bool()
            gts_all.append((gt_obbs[i, m].numpy(), gt_labels[i, m, 0].numpy()))

    return compute_obb_map(preds_all, gts_all, num_classes=num_classes)


# =============================================================================
# 5. Dataset
# =============================================================================

class YOLOOBBDataset(Dataset):
    """Images in `images/{split}` and labels in `labels/{split}/*.txt`, one object per line:
    `class x1 y1 x2 y2 x3 y3 x4 y4`, the four corners divided by the image size.

    In training, objects cut by the mosaic or the image border stay if enough of them is visible (40% and 35%).
    Without augmentation no object is dropped.
    """

    def __init__(
        self,
        img_dir: Path,
        lbl_dir: Path,
        imgsz: int = 1024,
        augment: bool = True,
        mosaic_prob: float = 0.80,
        mixup_prob: float = 0.10,
        copy_paste_prob: float = 0.25,
        degrees: float = 180.0,
        scale_jitter: float = 0.50,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        clean_scale_jitter: float = 0.0,
        vflip_prob: float = 0.50,
        hflip_prob: float = 0.50,
        rot90_prob: float = 0.50,
        rawfull_mult: int = 1,
        rare_mult: int = 1,
        min_side: float = 1.0,
        min_long_side: float = 2.0,
        rare_classes: Sequence[int] = DOTA15_RARE_CLASS_IDS,
        hwc_output: bool = True,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.imgsz = int(imgsz)
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob) if augment else 0.0
        self.mixup_prob = float(mixup_prob) if augment else 0.0
        self.copy_paste_prob = float(copy_paste_prob) if augment else 0.0
        self.degrees = float(degrees) if augment else 0.0
        self.scale_jitter = float(scale_jitter) if augment else 0.0
        self.scale_min = float(scale_min) if augment else 0.0
        self.scale_max = float(scale_max) if augment else 0.0
        self.clean_scale_jitter = float(clean_scale_jitter) if augment else 0.0
        self.vflip_prob = float(vflip_prob) if augment else 0.0
        self.hflip_prob = float(hflip_prob) if augment else 0.0
        self.rot90_prob = float(rot90_prob) if augment else 0.0
        self.rawfull_mult = max(1, int(rawfull_mult)) if augment else 1
        self.rare_mult = max(1, int(rare_mult)) if augment else 1
        self.min_side = float(min_side)
        self.min_long_side = float(min_long_side)
        self.hsv_aug = bool(augment)
        self.hwc_output = bool(hwc_output)
        self.rare_classes = set(int(c) for c in rare_classes)

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        base_paths = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in exts)
        if not base_paths:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

        # Single-pass scan for rare-class presence (used for rare_mult oversampling + class-balanced Copy-Paste)
        need_rare_scan = bool(self.augment and self.rare_classes and (self.rare_mult > 1 or self.copy_paste_prob > 0.0))
        rare_cls_per_base: Dict[str, set] = {}
        if need_rare_scan:
            for p in base_paths:
                lp = self.lbl_dir / f"{p.stem}.txt"
                if not lp.exists():
                    continue
                found = set()
                for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 9:
                        cid = int(float(parts[0]))
                        if cid in self.rare_classes:
                            found.add(cid)
                if found:
                    rare_cls_per_base[p.stem] = found

        if self.rawfull_mult > 1 or self.rare_mult > 1:
            expanded: List[Path] = []
            for p in base_paths:
                is_rf = p.stem.endswith("__rawfull")
                rf_r = self.rawfull_mult if is_rf else 1
                rare_found = rare_cls_per_base.get(p.stem)
                if rare_found and self.rare_mult > 1 and not is_rf:
                    # Extra +1 repeat for ultra-rare helicopter (cls 11, <2% of tiles)
                    rare_r = self.rare_mult + (1 if 11 in rare_found else 0)
                else:
                    rare_r = 1
                reps = max(rf_r, rare_r)
                expanded.extend([p] * reps)
            self.img_paths = expanded
        else:
            self.img_paths = base_paths

        # Index images containing rare classes for O(1) class-balanced OBB Copy-Paste donor sampling.
        # Prefer unique full-res tiled images over shrunken __rawfull scenes so pasted patches stay crisp.
        self.rare_img_indices: List[int] = []
        self.rare_by_cls: Dict[int, List[int]] = {}
        if self.augment and self.copy_paste_prob > 0.0:
            seen_stems = set()
            non_raw_rare: List[int] = []
            raw_rare: List[int] = []
            non_raw_by_cls: Dict[int, List[int]] = {}
            raw_by_cls: Dict[int, List[int]] = {}
            for idx, ip in enumerate(self.img_paths):
                if ip.stem in seen_stems:
                    continue
                seen_stems.add(ip.stem)
                found = rare_cls_per_base.get(ip.stem)
                if not found:
                    continue
                if ip.stem.endswith("__rawfull"):
                    raw_rare.append(idx)
                    for c in found:
                        raw_by_cls.setdefault(c, []).append(idx)
                else:
                    non_raw_rare.append(idx)
                    for c in found:
                        non_raw_by_cls.setdefault(c, []).append(idx)
            self.rare_img_indices = non_raw_rare if non_raw_rare else raw_rare
            for c in sorted(self.rare_classes):
                lst = non_raw_by_cls.get(c) or raw_by_cls.get(c)
                if lst:
                    self.rare_by_cls[c] = lst

    def __len__(self) -> int:
        return len(self.img_paths)

    def _load_image_and_corners(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ip = self.img_paths[idx]
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {ip}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        lp = self.lbl_dir / f"{ip.stem}.txt"
        corners_l: List[np.ndarray] = []
        labels_l: List[int] = []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 9:
                    continue
                cls_id = int(float(parts[0]))
                coords = np.array([float(x) for x in parts[1:9]], dtype=np.float32).reshape(4, 2)
                coords[:, 0] *= float(w)
                coords[:, 1] *= float(h)
                corners_l.append(coords)
                labels_l.append(cls_id)
        if corners_l:
            corners = np.stack(corners_l, axis=0)
            labels = np.array(labels_l, dtype=np.int64)
        else:
            corners = np.zeros((0, 4, 2), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        return img, corners, labels

    def _letterbox(self, img: np.ndarray, corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        h, w = img.shape[:2]
        s = float(self.imgsz) / float(max(h, w))
        nw, nh = int(round(w * s)), int(round(h * s))
        if (nw, nh) != (w, h):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        px = (self.imgsz - nw) // 2
        py = (self.imgsz - nh) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[py:py + nh, px:px + nw] = img
        if len(corners) > 0:
            sx = float(nw) / float(w)
            sy = float(nh) / float(h)
            corners = corners.copy()
            corners[..., 0] = corners[..., 0] * sx + px
            corners[..., 1] = corners[..., 1] * sy + py
        return canvas, corners, s, float(px), float(py)

    def _load_mosaic_2x(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build 2*sz x 2*sz Mosaic filtering every quadrant's boxes by exact visible area >= 0.40."""
        sz = self.imgsz
        s2 = 2 * sz
        yc = int(random.uniform(0.5 * sz, 1.5 * sz))
        xc = int(random.uniform(0.5 * sz, 1.5 * sz))
        canvas = np.full((s2, s2, 3), 114, dtype=np.uint8)
        indices = [idx] + [random.randint(0, len(self.img_paths) - 1) for _ in range(3)]
        all_c, all_l = [], []
        for qi, i_q in enumerate(indices):
            img, cor, lbl = self._load_image_and_corners(i_q)
            h, w = img.shape[:2]
            sc = float(sz) / float(max(h, w))
            nw, nh = int(round(w * sc)), int(round(h * sc))
            if (nw, nh) != (w, h):
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                if len(cor) > 0:
                    cor = cor.copy()
                    cor[..., 0] *= float(nw) / float(w)
                    cor[..., 1] *= float(nh) / float(h)
            (x1, y1, x2, y2), (shift_x, shift_y) = mosaic_tile(qi, (xc, yc), (nw, nh), (s2, s2))
            canvas[y1:y2, x1:x2] = img[y1 - shift_y:y2 - shift_y, x1 - shift_x:x2 - shift_x]
            if len(cor) > 0:
                cor = cor.copy()
                cor[..., 0] += float(shift_x)
                cor[..., 1] += float(shift_y)
                keep_q = []
                for j in range(len(cor)):
                    cx_q = float(cor[j, :, 0].mean())
                    cy_q = float(cor[j, :, 1].mean())
                    if (
                        float(x1) <= cx_q <= float(x2)
                        and float(y1) <= cy_q <= float(y2)
                        and polygon_visible_ratio_np(cor[j], float(x1), float(y1), float(x2), float(y2)) >= 0.40
                    ):
                        keep_q.append(j)
                if keep_q:
                    all_c.append(cor[keep_q])
                    all_l.append(lbl[keep_q])
        if all_c:
            return canvas, np.concatenate(all_c, axis=0), np.concatenate(all_l, axis=0)
        return canvas, np.zeros((0, 4, 2), np.float32), np.zeros((0,), np.int64)

    def _apply_obb_copy_paste(
        self, img: np.ndarray, corners: np.ndarray, labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Paste 1-3 rotated rare-class object patches onto non-overlapping background areas."""
        target_cls: Optional[int] = None
        if self.rare_by_cls:
            target_cls = random.choice(list(self.rare_by_cls.keys()))
            donor_idx = random.choice(self.rare_by_cls[target_cls])
        else:
            pool = self.rare_img_indices if self.rare_img_indices else list(range(len(self.img_paths)))
            if not pool:
                return img, corners, labels
            donor_idx = random.choice(pool)
        d_img, d_cor, d_lbl = self._load_image_and_corners(donor_idx)
        if len(d_cor) == 0:
            return img, corners, labels
        d_img, d_cor, _, _, _ = self._letterbox(d_img, d_cor)
        sz = self.imgsz
        if target_cls is not None:
            cand = [i for i, l in enumerate(d_lbl.tolist()) if l == target_cls]
            if not cand:
                cand = [i for i, l in enumerate(d_lbl.tolist()) if l in self.rare_classes]
        else:
            cand = [i for i, l in enumerate(d_lbl.tolist()) if l in self.rare_classes] if self.rare_img_indices else list(range(len(d_lbl)))
        if not cand:
            cand = list(range(len(d_lbl)))
        random.shuffle(cand)

        exist_obbs = (
            np.array([corners_to_xywhr_np(c) for c in corners], dtype=np.float32).reshape(-1, 5)
            if len(corners) > 0
            else np.zeros((0, 5), dtype=np.float32)
        )
        added_c, added_l = [], []
        pasted = 0
        for ci in cand:
            if pasted >= 3:
                break
            c4 = d_cor[ci]
            if polygon_visible_ratio_np(c4, 0.0, 0.0, float(sz), float(sz)) < 0.90:
                continue
            x0 = max(0, int(math.floor(float(c4[:, 0].min()))) - 1)
            y0 = max(0, int(math.floor(float(c4[:, 1].min()))) - 1)
            x1 = min(sz, int(math.ceil(float(c4[:, 0].max()))) + 1)
            y1 = min(sz, int(math.ceil(float(c4[:, 1].max()))) + 1)
            pw, ph = x1 - x0, y1 - y0
            if pw < 8 or ph < 8 or pw > sz // 2 or ph > sz // 2:
                continue

            # Try up to 4 random placements with max rotated IoU < 0.05
            for _ in range(4):
                tx = random.randint(0, sz - pw)
                ty = random.randint(0, sz - ph)
                new_c4 = c4.copy()
                new_c4[:, 0] += float(tx - x0)
                new_c4[:, 1] += float(ty - y0)
                new_obb = np.array([corners_to_xywhr_np(new_c4)], dtype=np.float32)
                if len(exist_obbs) > 0:
                    iou_m, iomin_m = exact_rotated_iou_and_iomin(new_obb, exist_obbs)
                    if float(iou_m.max()) > 0.05 or float(iomin_m.max()) > 0.20:
                        continue
                # Paste inside the rotated convex quad mask (pixel-center aligned)
                mask = np.zeros((ph, pw), dtype=np.uint8)
                local_poly = np.round(c4 - np.array([x0 + 0.5, y0 + 0.5], dtype=np.float32)).astype(np.int32)
                cv2.fillConvexPoly(mask, local_poly, 255)
                m_bool = mask > 0
                if not np.any(m_bool):
                    continue
                patch = d_img[y0:y1, x0:x1]
                roi = img[ty:ty + ph, tx:tx + pw]
                roi[m_bool] = patch[m_bool]
                img[ty:ty + ph, tx:tx + pw] = roi
                added_c.append(new_c4)
                added_l.append(int(d_lbl[ci]))
                exist_obbs = np.concatenate((exist_obbs, new_obb), axis=0) if len(exist_obbs) > 0 else new_obb
                pasted += 1
                break

        if added_c:
            corners = np.concatenate((corners, np.stack(added_c, axis=0)), axis=0) if len(corners) > 0 else np.stack(added_c, axis=0)
            labels = np.concatenate((labels, np.array(added_l, dtype=np.int64)), axis=0) if len(labels) > 0 else np.array(added_l, dtype=np.int64)
        return img, corners, labels

    def _augment_affine_flip(
        self, img: np.ndarray, corners: np.ndarray, labels: np.ndarray, from_mosaic: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sz = self.imgsz
        if from_mosaic:
            # Warp 2*sz x 2*sz mosaic into sz x sz with exact pixel-center alignment:
            # OpenCV warpAffine operates on integer pixel centers (0..W-1), whereas continuous
            # extent coordinates [0..W] satisfy ix = x - 0.5 -> transform (corners - 0.5) @ M.T + 0.5.
            ang = random.uniform(-self.degrees, self.degrees) if self.degrees > 0.0 else 0.0
            if self.scale_min > 0.0 and self.scale_max > 0.0:
                sc = random.uniform(self.scale_min, self.scale_max)
            elif self.scale_jitter > 0.0:
                sc = random.uniform(max(0.15, 1.0 - self.scale_jitter), 1.0 + self.scale_jitter)
            else:
                sc = 1.0
            tx = random.uniform(-0.10, 0.10) * sz
            ty = random.uniform(-0.10, 0.10) * sz
            m = cv2.getRotationMatrix2D((float(sz) - 0.5, float(sz) - 0.5), ang, sc)
            m[0, 2] += -0.5 * sz + tx
            m[1, 2] += -0.5 * sz + ty
            img = cv2.warpAffine(img, m, (sz, sz), borderValue=(114, 114, 114))
            if len(corners) > 0:
                pts = corners - 0.5
                ones = np.ones((pts.shape[0], 4, 1), dtype=np.float32)
                corners = (np.concatenate((pts, ones), axis=-1) @ m.T) + 0.5
        else:
            # Single-image mode: skip warpAffine completely during close_mosaic (mosaic_prob==0,
            # degrees==0, clean_scale_jitter==0) to preserve lossless D4 pixels.
            in_clean_close = self.mosaic_prob <= 0.0
            if in_clean_close:
                s_lo = max(0.50, 1.0 - self.clean_scale_jitter) if self.clean_scale_jitter > 0.0 else 1.0
                s_hi = (1.0 + self.clean_scale_jitter) if self.clean_scale_jitter > 0.0 else 1.0
                need_scale = self.clean_scale_jitter > 0.0
            elif self.scale_min > 0.0 and self.scale_max > 0.0:
                s_lo = max(0.35, self.scale_min)
                s_hi = min(1.50, max(s_lo, self.scale_max))
                need_scale = (s_hi - s_lo) > 1e-6 or abs(s_lo - 1.0) > 1e-6
            else:
                s_jit = min(0.50, self.scale_jitter)
                s_lo = max(0.50, 1.0 - s_jit)
                s_hi = 1.0 + min(0.35, s_jit)
                need_scale = s_jit > 0.0
            if self.degrees > 0.0 or need_scale:
                ang = random.uniform(-self.degrees, self.degrees) if self.degrees > 0.0 else 0.0
                sc = random.uniform(s_lo, s_hi) if need_scale else 1.0
                tx = random.uniform(-0.06, 0.06) * sz
                ty = random.uniform(-0.06, 0.06) * sz
                c_mid = 0.5 * float(sz) - 0.5
                m = cv2.getRotationMatrix2D((c_mid, c_mid), ang, sc)
                m[0, 2] += tx
                m[1, 2] += ty
                img = cv2.warpAffine(img, m, (sz, sz), borderValue=(114, 114, 114))
                if len(corners) > 0:
                    pts = corners - 0.5
                    ones = np.ones((pts.shape[0], 4, 1), dtype=np.float32)
                    corners = (np.concatenate((pts, ones), axis=-1) @ m.T) + 0.5

        # Exact lossless dihedral D4 symmetries in continuous pixel-extent coordinates [0, sz]:
        # pixel index j has center j + 0.5 -> flipped pixel (sz - 1 - j) has center sz - (j + 0.5).
        if self.rot90_prob > 0.0 and random.random() < self.rot90_prob:
            k = random.randint(1, 3)
            img = np.ascontiguousarray(np.rot90(img, k))
            if len(corners) > 0:
                for _ in range(k):
                    x_old = corners[..., 0].copy()
                    y_old = corners[..., 1].copy()
                    corners[..., 0] = y_old
                    corners[..., 1] = float(sz) - x_old

        if random.random() < self.hflip_prob:
            img = np.ascontiguousarray(img[:, ::-1])
            if len(corners) > 0:
                corners[..., 0] = float(sz) - corners[..., 0]
        if random.random() < self.vflip_prob:
            img = np.ascontiguousarray(img[::-1, :])
            if len(corners) > 0:
                corners[..., 1] = float(sz) - corners[..., 1]

        # Post-affine exact visibility filter (eliminates any partially clipped ghosts on edges)
        if len(corners) > 0:
            keep = [
                i for i in range(len(corners))
                if polygon_visible_ratio_np(corners[i], 0.0, 0.0, float(sz), float(sz)) >= 0.35
            ]
            if keep:
                corners = corners[keep]
                labels = labels[keep]
            else:
                corners = np.zeros((0, 4, 2), dtype=np.float32)
                labels = np.zeros((0,), dtype=np.int64)

        if self.copy_paste_prob > 0.0 and random.random() < self.copy_paste_prob:
            img, corners, labels = self._apply_obb_copy_paste(img, corners, labels)

        if self.hsv_aug:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-3.0, 3.0)) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.65, 1.35), 0.0, 255.0)
            hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.70, 1.30), 0.0, 255.0)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return img, corners, labels

    def __getitem__(self, idx: int):
        if self.augment and random.random() < self.mosaic_prob:
            img, corners, labels = self._load_mosaic_2x(idx)
            scale, px, py = 1.0, 0.0, 0.0
            img, corners, labels = self._augment_affine_flip(img, corners, labels, from_mosaic=True)
            if self.mixup_prob > 0.0 and random.random() < self.mixup_prob:
                img2, cor2, lbl2 = self._load_mosaic_2x(random.randint(0, len(self.img_paths) - 1))
                img2, cor2, lbl2 = self._augment_affine_flip(img2, cor2, lbl2, from_mosaic=True)
                lam = float(np.random.beta(32.0, 32.0))
                img = (img.astype(np.float32) * lam + img2.astype(np.float32) * (1.0 - lam)).astype(np.uint8)
                if len(cor2) > 0:
                    corners = np.concatenate((corners, cor2), axis=0) if len(corners) > 0 else cor2
                    labels = np.concatenate((labels, lbl2), axis=0) if len(labels) > 0 else lbl2
        else:
            raw_img, corners, labels = self._load_image_and_corners(idx)
            img, corners, scale, px, py = self._letterbox(raw_img, corners)
            if self.augment:
                img, corners, labels = self._augment_affine_flip(img, corners, labels, from_mosaic=False)

        obbs_l: List[Tuple[float, float, float, float, float]] = []
        lbls_l: List[int] = []
        sz = float(self.imgsz)
        for c4, lb in zip(corners, labels.tolist()):
            cx, cy, w, h, th = corners_to_xywhr_np(c4)
            if self.augment:
                if 0.0 <= cx < sz and 0.0 <= cy < sz and min(w, h) >= self.min_side and max(w, h) >= self.min_long_side:
                    obbs_l.append((cx, cy, w, h, th))
                    lbls_l.append(lb)
            else:
                # Validation keeps every box, however small
                if w > 0.0 and h > 0.0:
                    obbs_l.append((cx, cy, w, h, th))
                    lbls_l.append(lb)

        obbs_arr = np.array(obbs_l, dtype=np.float32).reshape(-1, 5) if obbs_l else np.zeros((0, 5), np.float32)
        lbls_arr = np.array(lbls_l, dtype=np.int64) if lbls_l else np.zeros((0,), np.int64)
        img_t = torch.from_numpy(img) if self.hwc_output else torch.from_numpy(img.transpose(2, 0, 1).copy())
        meta = {"idx": idx, "path": str(self.img_paths[idx]), "scale": scale, "pad_x": px, "pad_y": py}
        return img_t, torch.from_numpy(obbs_arr), torch.from_numpy(lbls_arr), meta


class SyntheticOBBDataset(Dataset):
    """Deterministic rotated-rectangle synthetic dataset for fast unit, smoke & DDP tests."""

    def __init__(
        self,
        num_samples: int = 64,
        imgsz: int = 640,
        num_classes: int = 15,
        seed: int = 42,
        augment: bool = True,
        hwc_output: bool = True,
    ) -> None:
        self.num_samples = int(num_samples)
        self.imgsz = int(imgsz)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.mosaic_prob = 0.0
        self.mixup_prob = 0.0
        self.copy_paste_prob = 0.0
        self.hsv_aug = False
        self.hwc_output = bool(hwc_output)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 1009)
        sz = self.imgsz
        img = rng.integers(15, 45, size=(sz, sz, 3), dtype=np.uint8)
        n_obj = int(rng.integers(2, 7))
        obbs = np.zeros((n_obj, 5), dtype=np.float32)
        lbls = np.zeros((n_obj,), dtype=np.int64)
        for i in range(n_obj):
            cls_id = int(rng.integers(0, self.num_classes))
            cx = float(rng.uniform(0.15 * sz, 0.85 * sz))
            cy = float(rng.uniform(0.15 * sz, 0.85 * sz))
            w = float(rng.uniform(0.06 * sz, 0.22 * sz))
            h = float(rng.uniform(0.025 * sz, 0.09 * sz))
            th = float(rng.uniform(-0.5 * math.pi, 0.5 * math.pi))
            cx, cy, w, h, th = regularize_xywhr_np(cx, cy, w, h, th)
            obbs[i] = (cx, cy, w, h, th)
            lbls[i] = cls_id
            pts = xywhr_to_corners_np(obbs[i:i + 1])[0].astype(np.int32)
            color = (
                int((cls_id * 53 + 90) % 256),
                int((cls_id * 97 + 120) % 256),
                int((cls_id * 151 + 150) % 256),
            )
            cv2.fillConvexPoly(img, pts, color)
        img_t = torch.from_numpy(img) if self.hwc_output else torch.from_numpy(img.transpose(2, 0, 1).copy())
        return img_t, torch.from_numpy(obbs), torch.from_numpy(lbls), {"idx": idx}


@torch.no_grad()
def gpu_prepare_obb_batch(
    imgs: torch.Tensor,
    gt_obbs: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_mask: torch.Tensor,
    device: torch.device,
    channels_last: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Async uint8->GPU transfer + /255.0 + channels_last (all OBB geometric augs run exact on CPU)."""
    imgs = imgs.to(device, non_blocking=True)
    if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
        imgs = imgs.permute(0, 3, 1, 2)
    if imgs.dtype == torch.uint8:
        imgs = imgs.float().mul_(1.0 / 255.0)
    if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
        imgs = imgs.to(memory_format=torch.channels_last)
    gt_obbs = gt_obbs.to(device, non_blocking=True)
    gt_labels = gt_labels.to(device, non_blocking=True)
    gt_mask = gt_mask.to(device, non_blocking=True)
    return imgs, gt_obbs, gt_labels, gt_mask


def collate_obb_batch(batch):
    imgs, obbs_l, lbls_l, metas = zip(*batch)
    img_t = torch.stack(imgs, dim=0)
    max_gt = max((len(o) for o in obbs_l), default=0)
    bs = len(imgs)
    gt_obbs = torch.zeros((bs, max_gt, 5), dtype=torch.float32)
    gt_labels = torch.zeros((bs, max_gt, 1), dtype=torch.long)
    gt_mask = torch.zeros((bs, max_gt, 1), dtype=torch.bool)
    for i, (o, l) in enumerate(zip(obbs_l, lbls_l)):
        n = len(o)
        if n > 0:
            gt_obbs[i, :n] = o
            gt_labels[i, :n, 0] = l
            gt_mask[i, :n, 0] = True
    return img_t, gt_obbs, gt_labels, gt_mask, list(metas)


# =============================================================================
# 6. Det -> OBB Warm-Start Remapper
# =============================================================================

def remap_det_to_obb_state_dict(
    src_sd: Dict[str, torch.Tensor],
    dst_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Weights of a detector for an oriented box model. The class outputs and the angle branch start fresh."""
    matched: Dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape):
            matched[k] = v
    return matched
