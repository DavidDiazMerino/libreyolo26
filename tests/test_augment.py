"""Compare each function with a slow and obvious version of itself."""

import importlib
import pickle
import random
import sys
import time

import cv2
import numpy as np
import pytest
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou, complete_box_iou, complete_box_iou_loss

from ly26.augment import copy_paste, cut_boxes, mosaic_tile
from ly26.geometry import average_precision_101, box_iou_aligned

NO_BOXES = np.zeros((0, 4), np.float32)
NO_OBJECTS = NO_BOXES, np.zeros(0, np.int64), []


def test_import_without_cv2(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.delitem(sys.modules, "ly26.augment")
    assert importlib.import_module("ly26.augment").mosaic_tile(3, (2, 3), (4, 5), (9, 9))


# mosaic_tile


@pytest.mark.parametrize("slot", range(4))
def test_mosaic_tile_against_oversized_canvas(slot):
    numbers = np.random.default_rng(slot)
    for _ in range(200):
        canvas_width, canvas_height, width, height = numbers.integers(1, 40, 4)
        px, py = numbers.integers(0, canvas_width + 1), numbers.integers(0, canvas_height + 1)
        tile = numbers.integers(1, 256, (height, width), np.uint8)

        left = px - width if slot in (0, 2) else px
        top = py - height if slot in (0, 1) else py
        oversized = np.zeros((canvas_height + 80, canvas_width + 80), np.uint8)
        oversized[40 + top : 40 + top + height, 40 + left : 40 + left + width] = tile

        size = canvas_width, canvas_height
        (x1, y1, x2, y2), (dx, dy) = mosaic_tile(slot, (px, py), (width, height), size)
        canvas = np.zeros((canvas_height, canvas_width), np.uint8)
        canvas[y1:y2, x1:x2] = tile[y1 - dy : y2 - dy, x1 - dx : x2 - dx]
        assert (canvas == oversized[40:-40, 40:-40]).all()
        assert (dx, dy) == (left, top)


@pytest.mark.parametrize("slot", [-1, 4])
def test_mosaic_tile_rejects_other_slots(slot):
    with pytest.raises(ValueError):
        mosaic_tile(slot, (5, 5), (10, 10), (20, 20))


# cut_boxes


@pytest.mark.parametrize("seed", range(20))
def test_cut_boxes_against_loop(seed):
    numbers = np.random.default_rng(seed)
    corners = numbers.integers(-5, 25, (100, 2, 2)) + numbers.choice([0, 0.25], (100, 2, 2))
    boxes = np.sort(corners, axis=1).reshape(-1, 4).astype(np.float32)
    boxes[:20, 2] = boxes[:20, 0]  # no area
    boxes.flags.writeable = False
    left, top, right, bottom = window = 0, 2, 20, 15
    min_side, min_visible = numbers.integers(0, 4), numbers.choice([0, 0.1, 0.3, 0.5, 1])

    expected, indices = [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
        area = (x2 - x1) * (y2 - y1)
        x1, x2 = max(x1, left), min(x2, right)
        y1, y2 = max(y1, top), min(y2, bottom)
        if area > 0 and x2 - x1 >= min_side and y2 - y1 >= min_side:
            if (x2 - x1) * (y2 - y1) >= min_visible * area:
                expected.append([x1, y1, x2, y2])
                indices.append(i)

    kept, index = cut_boxes(boxes, window, min_side, min_visible)
    assert kept.dtype == np.float32 and index.dtype == np.int64
    assert kept.tolist() == expected and index.tolist() == indices


def test_cut_boxes_exactly_at_the_limits():
    box, window = np.float32([[0, 0, 10, 10]]), (0, 0, 3, 10)
    assert cut_boxes(box, window, 3, 0.3)[0].tolist() == [[0, 0, 3, 10]]
    assert len(cut_boxes(box, window, 3.01, 0.3)[0]) == 0
    assert len(cut_boxes(box, window, 3, 0.31)[0]) == 0


def test_cut_boxes_without_boxes():
    kept, index = cut_boxes(NO_BOXES, (0, 0, 9, 9), 1, 0.1)
    assert kept.shape == (0, 4) and index.shape == (0,)


# copy_paste


class PasteAll(random.Random):
    """Whole numbers are always the highest possible, so every object of the donor is pasted."""

    def randint(self, low, high):
        return high


def rectangle(x1, y1, x2, y2):
    return np.float32([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def ellipse(centre, radii):
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return np.float32(np.stack((np.cos(angle), np.sin(angle)), axis=1) * radii + centre)


def scene(numbers, count, first_label=0):
    """Noise with `count` objects. Each is a union of up to two L shapes, or only a box.

    Coordinates are close to whole numbers, so it is clear which pixels are inside.
    """
    height, width = numbers.integers(30, 90, 2)
    boxes, polygons = np.zeros((count, 4), np.float32), []
    for i in range(count):
        outlines = []
        for _ in range(numbers.integers(0, 3)):
            corners = np.sort(numbers.integers(-9, (width + 9, height + 9), (3, 2)), axis=0)
            (x1, y1), (x2, y2), (x3, y3) = corners + numbers.uniform(-0.2, 0.2, (3, 2))
            shape = (x1, y1), (x3, y1), (x3, y2), (x2, y2), (x2, y3), (x1, y3)
            outlines.append(np.float32(shape))
        points = np.concatenate(outlines or [numbers.integers(0, 30, (2, 2))])
        points = points.clip(0, (width, height))
        boxes[i] = *points.min(axis=0), *points.max(axis=0)
        polygons.append(outlines)
    image = numbers.integers(0, 256, (height, width, 3), np.uint8)
    labels = np.arange(count) + first_label
    for array in image, boxes, labels, *(points for outlines in polygons for points in outlines):
        array.flags.writeable = False
    return image, boxes, labels, polygons


def full_mask(outlines, height, width):
    """Pixels whose centre is inside an outline: an odd number of edges lies to its right."""
    x, y = np.arange(width) + 0.5, np.arange(height)[:, None] + 0.5
    union = np.zeros((height, width), bool)
    for points in outlines:
        inside = np.zeros((height, width), bool)
        for (x1, y1), (x2, y2) in zip(points.tolist(), np.roll(points, 1, axis=0).tolist()):
            if y1 != y2:
                edge = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                inside ^= ((y1 <= y) != (y2 <= y)) & (x < edge)
        union |= inside
    return union


def box_around(mask):
    rows, columns = np.nonzero(mask)
    return [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]


def read_move(result, donor):
    """How the donor was moved, from outlines before and after. Its labels are 100, 101 and so on."""
    _, _, labels, polygons, pasted = result
    before = np.concatenate([points for i in labels[-pasted:] - 100 for points in donor[3][i]])
    after = np.concatenate([points for outlines in polygons[-pasted:] for points in outlines])
    sx, dx = np.polyfit(before[:, 0], after[:, 0], 1)
    sy, dy = np.polyfit(before[:, 1], after[:, 1], 1)
    np.testing.assert_allclose(after, before * (sx, sy) + (dx, dy), atol=1e-3)
    assert abs(sx) == pytest.approx(sy, abs=1e-5)

    # Along each side the donor fits in the image, or covers it.
    sides = zip(result[0].shape, donor[0].shape, (sy, sx), (dy, dx))
    for length, donor_length, scale, shift in sides:
        free = length - abs(scale) * donor_length
        start = min(shift, shift + scale * donor_length)
        assert min(free, 0) - 1e-3 <= start <= max(free, 0) + 1e-3
    return sx, dx, sy, dy


def slow_paste(image, donor_image, polygons, sx, dx, sy, dy):
    """The new image and a full mask per object. Looks up every pixel of the image in the donor."""
    height, width = image.shape[:2]
    donor_height, donor_width = donor_image.shape[:2]
    x, y = (np.arange(width) + 0.5 - dx) / sx, (np.arange(height) + 0.5 - dy) / sy
    on_donor = ((y > 0) & (y < donor_height))[:, None] & (x > 0) & (x < donor_width)
    masks = [full_mask(outlines, height, width) & on_donor for outlines in polygons]

    x, y = (x - 0.5).clip(0, donor_width - 1), (y - 0.5).clip(0, donor_height - 1)
    x1, y1 = np.floor(x).astype(int), np.floor(y).astype(int)
    x2, y2 = np.ceil(x).astype(int), np.ceil(y).astype(int)
    right, down = (x - x1)[None, :, None], (y - y1)[:, None, None]
    upper = donor_image[y1][:, x1] * (1 - right) + donor_image[y1][:, x2] * right
    lower = donor_image[y2][:, x1] * (1 - right) + donor_image[y2][:, x2] * right
    moved_donor = upper * (1 - down) + lower * down
    return np.where(np.any(masks, axis=0)[..., None], moved_donor, image), masks


@pytest.mark.parametrize("seed", range(300))
def test_copy_paste_against_full_masks(seed):
    numbers = np.random.default_rng(seed)
    old, donor = scene(numbers, numbers.integers(0, 6)), scene(numbers, 5, first_label=100)
    image, boxes, labels, polygons = old
    limits = dict(moved=numbers.uniform(0, 12), min_left=numbers.integers(0, 500))
    before = pickle.dumps((old, donor))
    result = copy_paste(*old, donor, rng=random.Random(seed), scale_range=(1, 1), **limits)
    assert pickle.dumps((old, donor)) == before
    new_image, new_boxes, new_labels, new_polygons, pasted = result
    if not pasted:
        assert all(new is given for new, given in zip(result, old))
        return

    move = np.rint(read_move(result, donor))
    expected_image, masks = slow_paste(image, donor[0], new_polygons[-pasted:], *move)
    assert (new_image == expected_image).all()

    covered = np.any(masks, axis=0)
    expected_boxes, kept = [], []
    for i, box in enumerate(boxes.tolist()):
        mask = full_mask(polygons[i] or [rectangle(*box)], *covered.shape)
        rest = mask & ~covered
        if (mask & covered).any():
            if not rest.any():
                continue
            now = box_around(rest)
            off = [abs(a - b) > limits["moved"] for a, b in zip(now, box)]
            if any(off) and rest.sum() <= limits["min_left"]:
                continue
            box = [a if is_off else b for a, b, is_off in zip(now, box, off)]
        expected_boxes.append(box)
        kept.append(i)
    expected_boxes += [box_around(mask) for mask in masks]

    assert new_boxes.dtype == np.float32 and new_labels.dtype == np.int64
    assert (new_boxes == np.float32(expected_boxes)).all()
    assert new_labels[:-pasted].tolist() == labels[kept].tolist()
    assert len(set(new_labels[-pasted:])) == pasted
    assert len(new_polygons) == len(kept) + pasted
    assert all(new is polygons[i] for new, i in zip(new_polygons, kept))


@pytest.mark.parametrize("seed", range(100))
def test_copy_paste_at_any_scale(seed):
    """Paste ellipses from a donor whose colours tell the position."""
    numbers = np.random.default_rng(seed)
    height, width = numbers.integers(20, 64, 2)
    colours = np.zeros((height, width, 3), np.uint8)
    colours[..., 0], colours[..., 1] = 4 * np.arange(width), 4 * np.arange(height)[:, None]
    centres = numbers.uniform((5, 5), (width - 5, height - 5), (4, 2))
    polygons = [[ellipse(centre, numbers.uniform(4, 15, 2))] for centre in centres]
    donor = colours, np.zeros((4, 4), np.float32), np.arange(4) + 100, polygons

    image = np.full((*numbers.integers(40, 90, 2), 3), 255, np.uint8)
    result = copy_paste(image, *NO_OBJECTS, donor, rng=random.Random(seed), scale_range=(0.5, 2))
    new_image, boxes, _, new_polygons, pasted = result
    if not pasted:
        return

    move = read_move(result, donor)
    assert 0.5 <= abs(move[0]) <= 2
    expected, masks = slow_paste(image, colours, new_polygons, *move)
    assert np.abs(boxes - [box_around(mask) for mask in masks]).max() <= 1

    # On slanted edges the two may disagree about pixels whose centre is close to the edge.
    inside, square = np.any(masks, axis=0).astype(np.uint8), np.ones((3, 3), np.uint8)
    sure = cv2.erode(inside, square) == cv2.dilate(inside, square)
    assert np.abs(new_image.astype(float) - expected)[sure].max() <= 1
    assert ((new_image[..., 2] == 0) == inside).mean() > 0.95


OLD = 10, 10, 40, 40


@pytest.mark.parametrize("has_outline", [True, False])
@pytest.mark.parametrize(
    "old, pasted, expected",
    [
        (OLD, (50, 10, 60, 40), OLD),  # apart
        (OLD, (40, 10, 60, 40), OLD),  # side by side
        (OLD, (0, 0, 20, 50), OLD),  # the left side is off by 10, which is not more than 10
        (OLD, (0, 0, 21, 50), (21, 10, 40, 40)),
        (OLD, (0, 29, 50, 50), (10, 10, 40, 29)),
        (OLD, (0, 0, 29, 50), (29, 10, 40, 40)),  # 330 pixels are left
        (OLD, (0, 0, 30, 50), None),  # 300 pixels are left
        (OLD, (0, 0, 50, 50), None),  # nothing is left
        (OLD, (11, 11, 39, 39), OLD),  # 116 pixels are left, but no side is off
        ((10, 10, 20, 20), (0, 0, 15, 50), (10, 10, 20, 20)),  # 50 pixels, off by 5
        ((10.5, 10.25, 40.75, 40), (0, 0, 25, 50), (25, 10.25, 40.75, 40)),
    ],
)
def test_hidden_objects(old, pasted, expected, has_outline):
    image = np.zeros((70, 70, 3), np.uint8)
    objects = np.float32([old]), np.array([3]), [[rectangle(*old)] if has_outline else []]
    donor = image, np.float32([pasted]), np.array([5]), [[rectangle(*pasted)]]
    in_place = dict(rng=PasteAll(), flip_prob=0, scale_range=(1, 1))
    _, boxes, labels, _, count = copy_paste(image, *objects, donor, **in_place)
    kept = [] if expected is None else [list(expected)]
    assert boxes.tolist() == [*kept, list(pasted)]
    assert labels.tolist() == [3] * len(kept) + [5] and count == 1


def test_objects_under_two_pixels_are_not_pasted():
    old = scene(np.random.default_rng(0), 3)
    shapes = (5, 5, 6, 20), (5, 5, 20, 6), (-9, 0, 1, 9), (5, 5, 7, 7)
    polygons = [[rectangle(*shape)] for shape in shapes]
    donor = old[0], np.float32(shapes), np.arange(4), polygons
    in_place = dict(rng=PasteAll(), flip_prob=0, scale_range=(1, 1))
    new_image, boxes, labels, _, pasted = copy_paste(*old, donor, **in_place)
    assert pasted == 1 and labels[-1] == 3 and boxes[-1].tolist() == [5, 5, 7, 7]

    donor = old[0], np.float32(shapes[:3]), np.arange(3), polygons[:3]
    result = copy_paste(*old, donor, **in_place)
    assert all(new is given for new, given in zip(result, old)) and result[4] == 0


@pytest.mark.parametrize("smallest_first", [False, True])
@pytest.mark.parametrize("count", [0, 2])
def test_donor_without_outlines(count, smallest_first):
    old = scene(np.random.default_rng(0), 3)
    donor = old[0], np.zeros((count, 4), np.float32), np.arange(count), [[]] * count
    result = copy_paste(*old, donor, smallest_first=smallest_first)
    assert all(new is given for new, given in zip(result, old)) and result[4] == 0


def test_choice_of_objects():
    """All numbers of objects are equally likely, and objects without an outline are left out."""
    image = np.zeros((99, 99, 3), np.uint8)
    shapes = (0, 0, 50, 50), (60, 0, 70, 10), (0, 60, 5, 65), (60, 60, 90, 80)
    polygons = [[rectangle(*shape)] for shape in shapes]
    polygons[2] = []
    donor = image, np.float32(shapes), np.arange(4), polygons
    options = dict(rng=random.Random(0), scale_range=(1, 1))

    chosen = [tuple(copy_paste(image, *NO_OBJECTS, donor, **options)[2]) for _ in range(1000)]
    assert min(np.bincount([len(labels) for labels in chosen], minlength=4)) > 200
    groups = {(), (0,), (1,), (3,), (0, 1), (0, 3), (1, 3), (0, 1, 3)}
    assert {tuple(sorted(labels)) for labels in chosen} == groups

    options["smallest_first"] = True
    chosen = {tuple(copy_paste(image, *NO_OBJECTS, donor, **options)[2]) for _ in range(100)}
    assert chosen == {(), (1,), (1, 3), (1, 3, 0)}


@pytest.mark.parametrize("size, donor_size", [(22, 20), (20, 22)])
def test_every_place_and_both_sides_are_used(size, donor_size):
    image, donor_image = (np.zeros((side, side, 3), np.uint8) for side in (size, donor_size))
    donor = donor_image, NO_BOXES, np.arange(1), [[rectangle(0, 0, 9, 9)]]
    options = dict(rng=random.Random(0), scale_range=(1, 1))
    seen = set()
    for _ in range(500):
        _, _, _, polygons, pasted = copy_paste(image, *NO_OBJECTS, donor, **options)
        if pasted:
            x, y = polygons[0][0].T
            mirrored = x[0] > x[1]
            seen.add((mirrored, x[0] - donor_size if mirrored else x[0], y[0]))
    places = (0, 1, 2) if size > donor_size else (0, -1, -2)
    assert seen == {(mirrored, x, y) for mirrored in (False, True) for x in places for y in places}


def test_copy_paste_repeats_with_the_same_seed():
    numbers = np.random.default_rng(0)
    old, donor = scene(numbers, 5), scene(numbers, 5)
    state = random.getstate()
    first, second = (
        [pickle.dumps(copy_paste(*old, donor, rng=rng)) for _ in range(20)]
        for rng in (random.Random(7), random.Random(7))
    )
    assert first == second and len(set(first)) > 1
    assert random.getstate() == state


def test_copy_paste_time(capsys):
    """Print the time on one core, for 640 x 640 images with 10 objects of 40 to 160 pixels each."""
    numbers = np.random.default_rng(0)
    scenes = []
    for _ in range(2):
        image = numbers.integers(0, 256, (640, 640, 3), np.uint8)
        centres, radii = numbers.uniform(80, 560, (10, 2)), numbers.uniform(20, 80, (10, 2))
        boxes = np.float32(np.concatenate((centres - radii, centres + radii), axis=1))
        polygons = [[ellipse(centre, radius)] for centre, radius in zip(centres, radii)]
        scenes.append((image, boxes, np.arange(10), polygons))
    old, donor = scenes

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    for name, rng in ("a random number", random.Random(0)), ("all 10", PasteAll()):
        times = []
        for _ in range(500):
            start = time.perf_counter()
            copy_paste(*old, donor, rng=rng)
            times.append(time.perf_counter() - start)
        with capsys.disabled():
            print(f"\ncopy_paste of {name} of 10 objects: {1000 * np.mean(times):.2f} ms", end=" ")
    cv2.setNumThreads(threads)


# box_iou_aligned


def random_boxes(*shape):
    corners = torch.rand(*shape, 2, 2, dtype=torch.float64) * 100
    return corners.sort(dim=-2).values.flatten(-2)


@pytest.mark.parametrize("complete, reference", [(False, box_iou), (True, complete_box_iou)])
def test_iou_against_torchvision(complete, reference):
    torch.manual_seed(0)
    pred, target = random_boxes(3, 50), random_boxes(3, 50)
    expected = torch.stack([reference(p, t) for p, t in zip(pred, target)])
    result = box_iou_aligned(pred[:, :, None], target[:, None], complete)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)
    result, expected = box_iou_aligned(pred, target, complete), expected.diagonal(dim1=1, dim2=2)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)


def test_iou_gradients():
    torch.manual_seed(0)
    pred, target = random_boxes(100).requires_grad_(), random_boxes(100)
    assert torch.autograd.gradcheck(box_iou_aligned, (pred, target))
    # In torchvision no gradient flows through `a` either.
    (ours,) = torch.autograd.grad(-box_iou_aligned(pred, target, complete=True).sum(), pred)
    (theirs,) = torch.autograd.grad(complete_box_iou_loss(pred, target).sum(), pred)
    torch.testing.assert_close(ours, theirs, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("complete", [False, True])
def test_iou_of_empty_and_inverted_boxes(complete):
    points = [0, 0, 0, 0], [5, 5, 5, 9], [5, 5, 9, 5], [9, 9, 5, 5], [9, 5, 5, 9], [0, 0, 9, 9]
    boxes = torch.tensor(points, dtype=torch.float32)
    pred = boxes[:, None].clone().requires_grad_()
    result = box_iou_aligned(pred, boxes, complete)
    result.sum().backward()
    assert result.isfinite().all() and pred.grad.isfinite().all()
    assert result[5, 5] == 1
    assert complete or result.sum() == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_iou_dtypes(dtype):
    pred = torch.tensor([[0, 0, 640, 640], [0, 0, 640, 320]], dtype=dtype, requires_grad=True)
    result = box_iou_aligned(pred, pred[:1].detach())
    result.sum().backward()
    assert result.tolist() == pytest.approx([1, 0.5]) and pred.grad.isfinite().all()


@pytest.mark.parametrize("complete", [False, True])
def test_iou_compiled_under_autocast(complete):
    torch.manual_seed(0)
    pred, target = random_boxes(2, 5, 1).float().requires_grad_(), random_boxes(2, 1, 7).float()
    compiled = torch.compile(box_iou_aligned, backend="aot_eager", fullgraph=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = compiled(pred, target, complete)
    expected = box_iou_aligned(pred, target, complete)
    torch.testing.assert_close(result, expected)
    (ours,), (theirs,) = (torch.autograd.grad(iou.sum(), pred) for iou in (result, expected))
    torch.testing.assert_close(ours, theirs)


# average_precision_101


def random_detections(seed):
    """Which of 90 detections hit, in order of falling score, and how many objects there are."""
    numbers = np.random.default_rng(seed)
    objects = numbers.choice([7, 20, 50, 100])  # with 20 and more, recall is often exactly a level
    hits = numbers.random(90) < numbers.uniform(0.2, 0.9)
    return hits & (hits.cumsum() <= objects), objects


@pytest.mark.parametrize("seed", range(50))
def test_average_precision_against_loop(seed):
    hits, objects = random_detections(seed)
    recall, precision = hits.cumsum() / objects, hits.cumsum() / np.arange(1, 91)
    total = 0
    for level in np.linspace(0, 1, 101):
        reached = [i for i in range(90) if recall[i] >= level]
        if reached:
            total += max(precision[reached[0] :])
    assert average_precision_101(recall, precision) == pytest.approx(total / 101, abs=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_average_precision_against_pycocotools(seed):
    hits, objects = random_detections(seed)
    recall, precision = hits.cumsum() / objects, hits.cumsum() / np.arange(1, 91)

    # Objects lie side by side. A hit is exactly on one of them, a miss is far below.
    same = {"image_id": 1, "category_id": 1}
    truth = COCO()
    truth.dataset = {"images": [{"id": 1}], "categories": [{"id": 1}], "annotations": []}
    for i in range(objects):
        annotation = {"id": i + 1, "bbox": [20 * i, 0, 10, 10], "area": 100, "iscrowd": 0, **same}
        truth.dataset["annotations"].append(annotation)
    truth.createIndex()
    detections = []
    for i, hit in enumerate(hits):
        box = [20 * hits[:i].sum(), 0, 10, 10] if hit else [0, 500, 10, 10]
        detections.append({"bbox": box, "score": 1 - i / 100, **same})

    evaluation = COCOeval(truth, truth.loadRes(detections), "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    expected = evaluation.eval["precision"][0, :, 0, 0, 2].mean()
    assert average_precision_101(recall, precision) == pytest.approx(expected, abs=1e-12)


def test_average_precision_of_nothing():
    result = average_precision_101(np.zeros(0), np.zeros(0))
    assert result == 0 and isinstance(result, float)
