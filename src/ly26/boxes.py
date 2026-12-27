"""Boxes on a grid of cells: from distances to boxes and back.

Positions are in cells: x to the right, y down, the middle of the first cell is (0.5, 0.5).
The distances of a box go from the middle of its cell to the left, top, right and bottom
side, in that order. They may be negative.

Parts are adapted from MMDetection and MMRotate, Copyright (c) OpenMMLab, Apache-2.0.
The functions say which.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

MIN_SIDE = 0.001  # shortest side of a turned box, in cells


def cell_centers(
    sizes: Sequence[tuple[int, int]],
    strides: Sequence[int],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Middle and stride of every cell.

    Takes one (height, width) in cells and one stride per grid. Returns the middles as
    [N, 2], x then y, in cells, and the strides as [N, 1]. The order is grid by grid, row by
    row from the top, left to right.

    Adapted from `PointGenerator` in MMDetection (Apache-2.0).
    """
    centers, cell_strides = [], []
    for (height, width), stride in zip(sizes, strides, strict=True):
        columns = torch.arange(width, device=device, dtype=dtype) + 0.5
        rows = torch.arange(height, device=device, dtype=dtype) + 0.5
        # `repeat_interleave` would be shorter for y, but the newer ONNX exporter fails on it.
        x = columns.repeat(height)
        y = rows.unsqueeze(1).repeat(1, width).reshape(-1)
        centers.append(torch.stack([x, y], dim=1))
        cell_strides.append(torch.full_like(x, stride).unsqueeze(1))
    return torch.cat(centers), torch.cat(cell_strides)


def boxes_from_distances(
    distances: Tensor,
    centers: Tensor,
    scale: Tensor | float | None = None,
    dim: int = -1,
) -> Tensor:
    """Box corners from the four distances.

    `distances` has its four numbers along `dim` and `centers` its two. The other dimensions
    broadcast. Returns x and y of the top left corner, then of the bottom right corner, along
    `dim`. If `scale` is given, every corner is multiplied by it.

    Adapted from `distance2bbox` in MMDetection (Apache-2.0).
    """
    # The exported network depends on the order: one corner with its scale, then the other.
    top_left = centers - distances.narrow(dim, 0, 2)
    if scale is not None:
        top_left = top_left * scale

    bottom_right = centers + distances.narrow(dim, 2, 2)
    if scale is not None:
        bottom_right = bottom_right * scale

    return torch.cat([top_left, bottom_right], dim=dim)


def distances_from_boxes(boxes: Tensor, centers: Tensor) -> Tensor:
    """The way back from `boxes_from_distances`, without scale.

    `boxes` is [..., 4], top left corner then bottom right corner, and `centers` is [..., 2].
    Returns left, top, right, bottom as [..., 4].

    Adapted from `bbox2distance` in MMDetection (Apache-2.0).
    """
    x, y = centers.unbind(dim=-1)
    x_min, y_min, x_max, y_max = boxes.unbind(dim=-1)
    return torch.stack([x - x_min, y - y_min, x_max - x, y_max - y], dim=-1)


def rotated_boxes_from_distances(
    distances: Tensor,
    cos: Tensor,
    sin: Tensor,
    centers: Tensor,
    strides: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Turned boxes from distances measured along their own sides.

    `distances` is [..., 4], `centers` is [..., 2]. `cos` and `sin` of the angle and `strides`
    are [..., 1]. Returns x and y of the middle of the box, its width and its height, in
    pixels, each [..., 1].
    """
    left, top, right, bottom = distances.split(1, dim=-1)
    cell_x, cell_y = centers.split(1, dim=-1)

    # From the middle of the cell to the middle of the box, along the box and across it.
    along = 0.5 * (right - left)
    across = 0.5 * (bottom - top)
    x = (cell_x + along * cos - across * sin) * strides
    y = (cell_y + along * sin + across * cos) * strides

    width = (left + right).clamp(min=MIN_SIDE) * strides
    height = (top + bottom).clamp(min=MIN_SIDE) * strides
    return x, y, width, height


def distances_from_rotated_boxes(
    x: Tensor,
    y: Tensor,
    width: Tensor,
    height: Tensor,
    cos: Tensor,
    sin: Tensor,
    centers: Tensor,
) -> Tensor:
    """The way back from `rotated_boxes_from_distances`, with everything in cells.

    `centers` is [K, 2], the rest is [K]. Returns left, top, right, bottom as [K, 4].

    Adapted from `DistanceAnglePointCoder.obb2distance` in MMRotate (Apache-2.0).
    """
    cell_x, cell_y = centers.unbind(dim=-1)
    shift_x = x - cell_x
    shift_y = y - cell_y
    along = shift_x * cos + shift_y * sin
    across = shift_y * cos - shift_x * sin

    half_width = width / 2
    half_height = height / 2
    return torch.stack(
        [half_width - along, half_height - across, half_width + along, half_height + across],
        dim=-1,
    )
