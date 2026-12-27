"""Comprehensive unit, geometry, warm-start, export & training tests for LibreYOLO26-OBB."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = SRC_ROOT / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from ly26 import core
from ly26.boxes import boxes_from_distances
from ly26.config import config_to_cli_args, load_config
from ly26.tasks.obb import (
    DOTA15_NAMES,
    OBBLoss,
    OBBTaskAlignedAssigner,
    SyntheticOBBDataset,
    YOLOOBBDataset,
    angle_cos4_loss_cs,
    collate_obb_batch,
    compute_obb_map,
    corners_to_xywhr_np,
    decode_obb_ltrb_angle,
    decode_obb_ltrb_uv,
    evaluate_obb_model,
    exact_poly_iou_torch,
    exact_rotated_iou_matrix,
    pairwise_probiou,
    postprocess_obb,
    probiou,
    probiou_cs,
    regularize_xywhr_np,
    remap_det_to_obb_state_dict,
    xywhr_to_corners_np,
)


def test_probiou_exact_invariants_and_finite_grads():
    rng = np.random.default_rng(123)
    cx = torch.tensor(rng.uniform(50.0, 500.0, size=32), dtype=torch.float32)
    cy = torch.tensor(rng.uniform(50.0, 500.0, size=32), dtype=torch.float32)
    w = torch.tensor(rng.uniform(8.0, 120.0, size=32), dtype=torch.float32)
    h = torch.tensor(rng.uniform(4.0, 80.0, size=32), dtype=torch.float32)
    th = torch.tensor(rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=32), dtype=torch.float32)
    obb = torch.stack((cx, cy, w, h, th), dim=-1)

    # 1. Self-IoU == 1.0 (within sqrt(eps) ~= 3.16e-4)
    self_iou = probiou(obb, obb)
    assert torch.allclose(self_iou, torch.ones_like(self_iou), atol=1e-3), f"min self_iou={self_iou.min().item()}"

    # 2. 90-degree width/height swap invariance: (w, h, theta) == (h, w, theta +- pi/2)
    # (On extreme 25:1 aspect-ratio boxes in FP32, sqrt(O(1e-6)) ULP rounding in sa*sb - sc^2 is ~1.2e-3.)
    obb_swap_plus = torch.stack((cx, cy, h, w, th + 0.5 * math.pi), dim=-1)
    obb_swap_minus = torch.stack((cx, cy, h, w, th - 0.5 * math.pi), dim=-1)
    assert torch.allclose(probiou(obb, obb_swap_plus), torch.ones_like(self_iou), atol=2e-3)
    assert torch.allclose(probiou(obb, obb_swap_minus), torch.ones_like(self_iou), atol=2e-3)

    # 3. 180-degree flip invariance: (w, h, theta) == (w, h, theta + pi)
    obb_flip = torch.stack((cx, cy, w, h, th + math.pi), dim=-1)
    assert torch.allclose(probiou(obb, obb_flip), torch.ones_like(self_iou), atol=2e-3)

    # 4. Symmetry & pairwise consistency
    obb2 = obb.roll(1, dims=0)
    assert torch.allclose(probiou(obb, obb2), probiou(obb2, obb), atol=1e-6)
    pw = pairwise_probiou(obb[:8], obb2[:8])
    assert torch.allclose(pw.diag(), probiou(obb[:8], obb2[:8]), atol=1e-6)

    # 5. Gradients finite at exact zero distance, tiny offset, and large offset (incl. BF16 inputs)
    for delta in (0.0, 1e-4, 5.0, 200.0):
        p = (obb + delta).clone().detach().requires_grad_(True)
        loss = (1.0 - probiou(p.bfloat16(), obb.bfloat16())).mean()
        loss.backward()
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad at delta={delta}"

    # 6. Extreme 30:1 aspect ratio stability (non-cancelling analytical sqrt_det12) & 4-fold cos4 symmetry
    extreme = torch.tensor([[200.0, 200.0, 300.0, 10.0, 0.78]], dtype=torch.float32)
    assert abs(float(probiou(extreme, extreme).item()) - 1.0) < 1e-3
    u1 = torch.tensor([[1.0, 0.0], [math.cos(0.3), math.sin(0.3)], [1.0, 0.0]], dtype=torch.float32)
    u2 = torch.tensor([[0.0, 1.0], [math.cos(0.3 + math.pi / 2), math.sin(0.3 + math.pi / 2)], [math.cos(math.pi / 4), math.sin(math.pi / 4)]], dtype=torch.float32)
    c4 = angle_cos4_loss_cs(u1[:, 0:1], u1[:, 1:2], u2[:, 0:1], u2[:, 1:2])
    assert float(c4[0].item()) < 1e-6  # 90 deg -> exact 0 (4-fold invariant)
    assert float(c4[1].item()) < 1e-6  # +90 deg -> exact 0
    assert abs(float(c4[2].item()) - 1.0) < 1e-5  # 45 deg -> exact peak 1.0

    # 7. Vectorized pure-PyTorch exact_poly_iou_torch vs OpenCV C++ parity across 200 diverse OBB pairs
    n_pairs = 200
    a_np = np.stack(
        [
            rng.uniform(50.0, 450.0, n_pairs),
            rng.uniform(50.0, 450.0, n_pairs),
            rng.uniform(4.0, 180.0, n_pairs),
            rng.uniform(4.0, 180.0, n_pairs),
            rng.uniform(-0.5 * math.pi, 0.5 * math.pi, n_pairs),
        ],
        axis=-1,
    ).astype(np.float32)
    b_np = a_np.copy()
    # Half moderately perturbed, half extreme 30:1 / 45-deg / disjoint
    b_np[:100, :2] += rng.uniform(-15.0, 15.0, (100, 2)).astype(np.float32)
    b_np[:100, 4] += rng.uniform(-0.6, 0.6, 100).astype(np.float32)
    b_np[100:150, 2] = 150.0
    b_np[100:150, 3] = 5.0
    a_np[100:150, 2] = 150.0
    a_np[100:150, 3] = 5.0
    b_np[100:150, 4] += rng.uniform(-0.15, 0.15, 50).astype(np.float32)
    b_np[150:, 0] += 300.0  # guaranteed disjoint
    cv_ious = np.array([exact_rotated_iou_matrix(a_np[i:i + 1], b_np[i:i + 1])[0, 0] for i in range(n_pairs)], dtype=np.float32)
    a_t, b_t = torch.from_numpy(a_np), torch.from_numpy(b_np)
    th_ious = exact_poly_iou_torch(
        a_t[:, 0], a_t[:, 1], a_t[:, 2], a_t[:, 3], torch.cos(a_t[:, 4]), torch.sin(a_t[:, 4]),
        b_t[:, 0], b_t[:, 1], b_t[:, 2], b_t[:, 3], torch.cos(b_t[:, 4]), torch.sin(b_t[:, 4]),
    ).numpy()
    max_err = float(np.max(np.abs(cv_ious - th_ious)))
    assert max_err < 1e-4, f"exact_poly_iou_torch max error vs OpenCV = {max_err:.2e}"


def test_unrotated_boxes_match_plain_boxes():
    ltrb = torch.tensor([[[1.5, 2.0, 3.5, 4.0], [-0.2, 0.5, 2.2, 1.5]]], dtype=torch.float32)
    anc = torch.tensor([[[10.5, 20.5], [5.5, 8.5]]], dtype=torch.float32)
    stride = torch.tensor([[[8.0], [16.0]]], dtype=torch.float32)

    # Test both 2ch unit-vector (1, 0) and older 1ch sigmoid (0)
    raw_uv_zero = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)
    raw_ang_zero = torch.zeros((1, 2, 1), dtype=torch.float32)
    xyxy = boxes_from_distances(ltrb, anc, stride)
    exp_cx = 0.5 * (xyxy[..., 0] + xyxy[..., 2])
    exp_cy = 0.5 * (xyxy[..., 1] + xyxy[..., 3])
    exp_w = xyxy[..., 2] - xyxy[..., 0]
    exp_h = xyxy[..., 3] - xyxy[..., 1]

    for raw in (raw_uv_zero, raw_ang_zero):
        obbs = decode_obb_ltrb_angle(ltrb, raw, anc, stride)
        assert torch.allclose(obbs[..., 0], exp_cx, atol=1e-4)
        assert torch.allclose(obbs[..., 1], exp_cy, atol=1e-4)
        assert torch.allclose(obbs[..., 2], exp_w, atol=1e-4)
        assert torch.allclose(obbs[..., 3], exp_h, atol=1e-4)
        assert torch.allclose(obbs[..., 4], torch.zeros_like(obbs[..., 4]), atol=1e-5)

    # FP16 safety check at exact +-90 deg (u=0, v=+-1) and exact zero vector (0, 0)
    raw_sing = torch.tensor([[[0.0, 1.0], [0.0, -1.0], [0.0, 0.0]]], dtype=torch.float16)
    obbs_fp16 = decode_obb_ltrb_uv(
        ltrb[:, [0, 1, 0]].half(), raw_sing, anc[:, [0, 1, 0]].half(), stride[:, [0, 1, 0]].half()
    )
    assert torch.isfinite(obbs_fp16).all(), f"Non-finite FP16 decode at +-90 deg: {obbs_fp16}"
    assert abs(float(obbs_fp16[0, 0, 4].item()) - math.pi / 2.0) < 2e-2
    assert abs(float(obbs_fp16[0, 1, 4].item()) + math.pi / 2.0) < 2e-2


def test_corners_roundtrip_and_exact_rotated_iou_geometry():
    rng = np.random.default_rng(7)
    obbs = []
    for _ in range(40):
        cx, cy = rng.uniform(50.0, 500.0, size=2)
        w, h = rng.uniform(10.0, 120.0, size=2)
        th = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
        obbs.append(regularize_xywhr_np(cx, cy, w, h, th))
    obbs_arr = np.array(obbs, dtype=np.float32)
    corners = xywhr_to_corners_np(obbs_arr)
    recovered = np.array([corners_to_xywhr_np(c) for c in corners], dtype=np.float32)

    # Exact polygon IoU between original and minAreaRect round-trip must be 1.000
    diag_iou = np.diag(exact_rotated_iou_matrix(obbs_arr, recovered))
    assert np.all(diag_iou > 0.999), f"Round-trip min IoU = {diag_iou.min()}"

    # Exact analytical IoU of two unit-sized squares rotated by 45 degrees:
    # Intersection is a regular octagon of area 2*(sqrt(2) - 1) ~= 0.828427,
    # Union = 2 - 2*(sqrt(2) - 1) = 4 - 2*sqrt(2) ~= 1.171573,
    # Exact IoU = (sqrt(2) - 1) / (2 - sqrt(2)) = 1 / sqrt(2) ~= 0.70710678.
    sq0 = np.array([[100.0, 100.0, 40.0, 40.0, 0.0]], dtype=np.float32)
    sq45 = np.array([[100.0, 100.0, 40.0, 40.0, math.pi / 4.0]], dtype=np.float32)
    iou_45 = exact_rotated_iou_matrix(sq0, sq45)[0, 0]
    assert abs(iou_45 - (1.0 / math.sqrt(2.0))) < 1e-4, f"Expected 0.7071, got {iou_45}"

    # Axis-aligned case matches standard box IoU exactly
    a = np.array([[50.0, 50.0, 20.0, 20.0, 0.0]], dtype=np.float32)  # [40, 40, 60, 60]
    b = np.array([[60.0, 50.0, 20.0, 20.0, 0.0]], dtype=np.float32)  # [50, 40, 70, 60] -> inter=200, union=600 -> 1/3
    assert abs(exact_rotated_iou_matrix(a, b)[0, 0] - (1.0 / 3.0)) < 1e-5


def test_obb_assigner_rotated_point_in_obb_and_small_box_rescue():
    assigner = OBBTaskAlignedAssigner(topk=10, num_classes=15, small_box_rescue=True)
    # 8x8 grid at stride 8 -> centers at 4, 12, 20, ...
    gy, gx = torch.meshgrid(torch.arange(8) * 8.0 + 4.0, torch.arange(8) * 8.0 + 4.0, indexing="ij")
    anc_px = torch.stack((gx, gy), dim=-1).reshape(-1, 2)  # [64, 2]
    n = anc_px.shape[0]
    # P3-only SmallBoxRescue check: add a P4 grid anchor outside the tiny 3x2px GT at (8, 8)
    # yet MUCH closer (dist=2.5px at (8, 10.5)) than any P3 anchor (dist=5.66px at (4, 4)),
    # and verify P3-only SmallBoxRescue assigns P3 (stride 8), never P4 (stride 16)
    anc_p4 = torch.tensor([[8.0, 10.5]], dtype=torch.float32)
    anc_all = torch.cat((anc_px, anc_p4), dim=0)
    strides_all = torch.cat((torch.full((n,), 8.0), torch.tensor([16.0])), dim=0)
    n_all = anc_all.shape[0]
    pd_scores = torch.full((1, n_all, 15), 0.25)
    pd_obbs = torch.cat((anc_all, torch.full((n_all, 2), 16.0), torch.zeros((n_all, 1))), dim=-1).unsqueeze(0)

    # Tiny 3x2px GT sitting between P3 grid centers (8.0, 8.0) -> 0 P3 anchors inside, rescued on P3
    gt_obbs = torch.tensor([[[8.0, 8.0, 3.0, 2.0, 0.4], [36.0, 36.0, 28.0, 10.0, -0.7]]], dtype=torch.float32)
    gt_labels = torch.tensor([[[3], [7]]], dtype=torch.long)
    gt_mask = torch.ones((1, 2, 1), dtype=torch.bool)

    t_obbs, t_scores, fg_mask, assigned, rescued = assigner(
        pd_scores, pd_obbs, anc_all, gt_labels, gt_obbs, gt_mask, anc_strides=strides_all
    )
    assert fg_mask[0].any()
    assert rescued[0].any()
    # Both GT 0 (tiny rescued) and GT 1 (rotated strip) must get at least 1 assigned anchor
    fg_gt_ids = set(assigned[0, fg_mask[0]].tolist())
    assert 0 in fg_gt_ids and 1 in fg_gt_ids
    # Every rescued anchor for tiny GT 0 must be on P3 (stride 8), never the closer P4 anchor at index n
    gt0_ancs = torch.nonzero(fg_mask[0] & (assigned[0] == 0), as_tuple=False).squeeze(-1)
    assert (strides_all[gt0_ancs] <= 8.5).all(), f"Tiny GT 0 assigned to non-P3 stride: {strides_all[gt0_ancs]}"
    assert (t_scores[0, fg_mask[0]].sum(dim=-1) > 0).all()

    # Empty GT image returns all zeros
    _, t_sc_empty, fg_empty, _, _ = assigner(
        pd_scores, pd_obbs, anc_all, gt_labels, gt_obbs, torch.zeros_like(gt_mask), anc_strides=strides_all
    )
    assert not fg_empty.any()
    assert float(t_sc_empty.sum().item()) == 0.0


def test_obb_model_forward_backward_fuse_onnx_and_ort_parity(tmp_path: Path):
    model = core.LibreYOLO26(
        size="n",
        num_classes=15,
        pretrained=False,
        head_type="dw_cls",
        signed_ltrb=True,
        strip_lab=True,
        fast_stem=True,
        fast_stem_mid_ch=24,
        neck_channels="64,128,192",
        neck_depth=1,
        task="obb",
        obb_angle_ch=48,
        obb_angle_tower_type="stride_aware_strip",
        box_to_angle=True,
        obb_iou=True,
    )
    crit = OBBLoss(
        num_classes=15, strides=model.head.strides,
        obb_iou_weight=1.0, angle_cos4_weight=0.15, signed_ltrb=True,
    )
    x = torch.rand(2, 3, 256, 256)
    gt_obbs = torch.tensor(
        [
            [[64.0, 64.0, 40.0, 14.0, 0.5], [160.0, 140.0, 50.0, 20.0, -0.8]],
            [[120.0, 120.0, 30.0, 12.0, 0.2], [0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    gt_labels = torch.tensor([[[0], [10]], [[5], [0]]], dtype=torch.long)
    gt_mask = torch.tensor([[[True], [True]], [[True], [False]]], dtype=torch.bool)

    model.train()
    raw = model(x)
    assert len(raw) == 4  # box, cls, ang(2ch), obb_iou
    assert all(a.shape[1] == 2 for a in raw[2]), "v2 angle_preds must emit 2ch (u, v) unit vector"
    loss, parts = crit(raw, gt_obbs, gt_labels, gt_mask)
    assert torch.isfinite(loss) and all(torch.isfinite(p) for p in parts)
    loss.backward()
    # Every angle/obb_iou/box/cls param receives finite gradient
    for name, p in model.head.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on head.{name}"

    # Empty GT batch backward must stay finite (DDP safe)
    model.zero_grad(set_to_none=True)
    loss_empty, _ = crit(model(x), gt_obbs, gt_labels, torch.zeros_like(gt_mask))
    assert torch.isfinite(loss_empty)
    loss_empty.backward()

    # Eval, fuse, CleanExportWrapper, and ONNX Runtime CPU parity (<1e-4)
    model.eval()
    x1 = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        ref_obbs, ref_scores, ref_oi = model(x1)
        m_fused = copy.deepcopy(model).eval().fuse()
        f_obbs, f_scores, f_oi = m_fused(x1)
        wrapper = core.CleanExportWrapper(model, imgsz=256, include_norm=True).eval()
        w_obbs, w_scores, w_oi = wrapper(x1)

    assert ref_obbs.shape == (1, 32 * 32 + 16 * 16 + 8 * 8, 5)
    assert ref_scores.shape == (1, 32 * 32 + 16 * 16 + 8 * 8, 15)
    assert ref_oi.shape == (1, 32 * 32 + 16 * 16 + 8 * 8, 1)
    assert (ref_obbs - f_obbs).abs().max().item() < 1e-4
    assert (ref_scores - f_scores).abs().max().item() < 1e-4
    assert (ref_oi - f_oi).abs().max().item() < 1e-4
    assert (ref_obbs - w_obbs).abs().max().item() < 1e-4
    assert (ref_scores - w_scores).abs().max().item() < 1e-4
    assert (ref_oi - w_oi).abs().max().item() < 1e-4

    onnx_path = tmp_path / "ly26_n_obb.onnx"
    torch.onnx.export(
        wrapper,
        (x1,),
        str(onnx_path),
        input_names=["images"],
        output_names=["obbs", "scores", "obb_iou"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert onnx_path.exists() and onnx_path.stat().st_size > 100_000
    # Verify ONNX opset 17 graph has no Atan2, Sin, Cos, LayerNorm or Gelu
    try:
        import onnx

        om = onnx.load(str(onnx_path))
        op_types = {n.op_type for n in om.graph.node}
        for forbidden in ("Atan2", "Sin", "Cos", "LayerNormalization", "Gelu"):
            assert forbidden not in op_types, f"Forbidden op {forbidden!r} found in OBB v2 ONNX graph!"
        assert "Atan" in op_types, "Expected single FP16-safe Atan op in OBB v2 UnitVec decode"
    except ImportError:
        pass
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_obbs, ort_scores, ort_oi = sess.run(None, {"images": x1.numpy()})
        assert float(np.max(np.abs(ort_obbs - w_obbs.numpy()))) < 1e-4
        assert float(np.max(np.abs(ort_scores - w_scores.numpy()))) < 1e-4
        assert float(np.max(np.abs(ort_oi - w_oi.numpy()))) < 1e-4
    except ImportError:
        pass


def test_obb_map_gt_oracle_and_yolo_obb_dataset(tmp_path: Path):
    # Write tiny 4-image YOLO-OBB dataset and verify loader + GT-oracle mAP == 1.000
    img_dir = tmp_path / "images" / "val"
    lbl_dir = tmp_path / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    sz = 512
    gt_list = []
    pred_list = []
    for i in range(4):
        img = np.full((sz, sz, 3), 30, dtype=np.uint8)
        obb = np.array(
            [
                regularize_xywhr_np(160.0 + i * 20.0, 180.0, 80.0, 24.0, 0.35 * (i - 1)),
                regularize_xywhr_np(340.0, 320.0 - i * 15.0, 60.0, 18.0, -0.60),
            ],
            dtype=np.float32,
        )
        cls_ids = np.array([i % 3, (i + 1) % 3], dtype=np.int64)
        corners = xywhr_to_corners_np(obb)
        lines = []
        for c_id, c4 in zip(cls_ids.tolist(), corners):
            cv2.fillConvexPoly(img, c4.astype(np.int32), (200, 180, 120))
            norm = (c4 / float(sz)).reshape(-1)
            lines.append(f"{c_id} " + " ".join(f"{v:.6f}" for v in norm.tolist()))
        cv2.imwrite(str(img_dir / f"im_{i}.png"), img)
        (lbl_dir / f"im_{i}.txt").write_text("\n".join(lines) + "\n")
        gt_list.append((obb, cls_ids))
        pred_list.append((obb.copy(), np.array([0.95, 0.85], dtype=np.float32), cls_ids.copy()))

    ds_val = YOLOOBBDataset(img_dir, lbl_dir, imgsz=512, augment=False)
    ds_trn = YOLOOBBDataset(img_dir, lbl_dir, imgsz=512, augment=True, mosaic_prob=1.0, mixup_prob=0.5, rot90_prob=1.0)
    assert len(ds_val) == 4
    im_t, obbs_t, lbls_t, _ = ds_val[0]
    assert im_t.shape == (512, 512, 3) and obbs_t.shape == (2, 5)
    im_aug, obbs_aug, lbls_aug, _ = ds_trn[0]
    assert im_aug.shape == (512, 512, 3) and obbs_aug.ndim == 2 and obbs_aug.shape[1] == 5

    # Exact oracle mAP == 1.000
    m = compute_obb_map(pred_list, gt_list, num_classes=3)
    assert abs(m["mAP50_95"] - 1.0) < 1e-5 and abs(m["mAP50"] - 1.0) < 1e-5 and abs(m["mAP75"] - 1.0) < 1e-5


def test_obb_mosaic_has_no_boxes_on_empty_areas(tmp_path: Path):
    """Verify 2*sz Mosaic + exact polygon clipping achieves 0.0% phantom gray GTs & lossless D4 closeout."""
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    sz = 512
    # Fill every real image with bright green (20, 210, 40), never gray (114, 114, 114)
    for i in range(6):
        img = np.full((sz, sz, 3), (20, 210, 40), dtype=np.uint8)
        obbs = np.array(
            [
                regularize_xywhr_np(40.0, 40.0, 40.0, 16.0, 0.25),
                regularize_xywhr_np(470.0, 470.0, 44.0, 14.0, -0.45),
                regularize_xywhr_np(256.0, 256.0, 60.0, 20.0, 0.6),
                regularize_xywhr_np(120.0, 420.0, 24.0, 10.0, -1.1),
            ],
            dtype=np.float32,
        )
        cls_ids = [3, 6, 0, 11]  # includes rare classes 3, 6, 11 to exercise rare Copy-Paste
        corners = xywhr_to_corners_np(obbs)
        lines = []
        for cid, c4 in zip(cls_ids, corners):
            cv2.fillConvexPoly(img, c4.astype(np.int32), (240, 60, 20))
            norm = (c4 / float(sz)).reshape(-1)
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in norm.tolist()))
        cv2.imwrite(str(img_dir / f"im_{i}.png"), img)
        (lbl_dir / f"im_{i}.txt").write_text("\n".join(lines) + "\n")

    ds = YOLOOBBDataset(
        img_dir, lbl_dir, imgsz=512, augment=True,
        mosaic_prob=1.0, mixup_prob=0.0, copy_paste_prob=0.50,
        degrees=180.0, scale_jitter=0.50, rot90_prob=0.50,
    )
    ds.hsv_aug = False  # disable color jitter so gray padding (114,114,114) stays exact for phantom check
    total_gt = 0
    phantom_gt = 0
    for k in range(18):
        im_t, obbs_t, _, _ = ds[k % len(ds)]
        im_np = im_t.numpy()
        for row in obbs_t.numpy():
            cx = int(np.clip(round(row[0]), 0, sz - 1))
            cy = int(np.clip(round(row[1]), 0, sz - 1))
            px = im_np[cy, cx]
            total_gt += 1
            if int(px[0]) == 114 and int(px[1]) == 114 and int(px[2]) == 114:
                phantom_gt += 1
    assert total_gt > 20
    assert phantom_gt == 0, f"Detected {phantom_gt}/{total_gt} phantom GTs on gray padding!"

    # Clean close_mosaic: degrees=0, mosaic=0, clean_scale_jitter=0 -> lossless D4 (no warpAffine blur)
    ds.mosaic_prob = 0.0
    ds.copy_paste_prob = 0.0
    ds.degrees = 0.0
    ds.clean_scale_jitter = 0.0
    im_clean, obbs_clean, _, _ = ds[0]
    assert obbs_clean.shape[0] == 4
    # In RGB/BGR lossless D4, pixel values remain from original palette (no 114 border or affine blur)
    arr = im_clean.numpy()
    assert not np.any((arr[..., 0] == 114) & (arr[..., 1] == 114) & (arr[..., 2] == 114))


def test_obb_configs_and_start_from_detector():
    cfg_dir = SRC_ROOT / "configs" / "obb"
    for name in ("n.yaml", "s.yaml", "m.yaml", "l.yaml", "xl.yaml"):
        cfg = load_config(cfg_dir / name)
        assert cfg["task"] == "obb"
        assert cfg["num_classes"] == 15
        assert cfg["imgsz"] == 1024
        cli = config_to_cli_args(cfg)
        old_argv = sys.argv
        try:
            sys.argv = ["core.py", *cli]
            args = core.parse_args()
        finally:
            sys.argv = old_argv
        assert args.task == "obb" and args.dataset == "dota1" and args.imgsz == 1024
        m_obb = core.LibreYOLO26(
            size=args.size,
            num_classes=15,
            pretrained=False,
            head_type=args.head_type,
            head_act=args.head_act,
            dense_p45_cls=args.dense_p45_cls,
            head_cls_widths=args.head_cls_widths or None,
            head_box_widths=args.head_box_widths or None,
            p2_bridge=args.p2_bridge,
            fast_stem=args.fast_stem,
            fast_stem_act=args.fast_stem_act,
            fast_stem_mid_ch=args.fast_stem_mid_ch,
            fast_stem_refine=args.fast_stem_refine,
            backbone_override=args.backbone,
            p2_fusion=args.p2_fusion,
            neck_type=args.neck_type,
            neck_act=args.neck_act,
            neck_depth=args.neck_depth or None,
            neck_channels=args.neck_channels or None,
            p5_context=args.p5_context,
            neck_down=args.neck_down,
            pan_p5_context=args.pan_p5_context,
            signed_ltrb=args.signed_ltrb,
            strip_lab=args.strip_lab,
            task="obb",
            obb_angle_ch=args.obb_angle_ch,
            obb_angle_tower_type=args.obb_angle_tower_type,
            box_to_angle=args.box_to_angle,
            obb_iou=args.obb_iou,
        )
        # Every backbone, neck, box and class tower weight of the detector is reused
        m_det = core.LibreYOLO26(
            size=args.size,
            num_classes=80,
            pretrained=False,
            head_type=args.head_type,
            head_act=args.head_act,
            dense_p45_cls=args.dense_p45_cls,
            head_cls_widths=args.head_cls_widths or None,
            head_box_widths=args.head_box_widths or None,
            p2_bridge=args.p2_bridge,
            fast_stem=args.fast_stem,
            fast_stem_act=args.fast_stem_act,
            fast_stem_mid_ch=args.fast_stem_mid_ch,
            fast_stem_refine=args.fast_stem_refine,
            backbone_override=args.backbone,
            p2_fusion=args.p2_fusion,
            neck_type=args.neck_type,
            neck_act=args.neck_act,
            neck_depth=args.neck_depth or None,
            neck_channels=args.neck_channels or None,
            p5_context=args.p5_context,
            neck_down=args.neck_down,
            pan_p5_context=args.pan_p5_context,
            signed_ltrb=args.signed_ltrb,
            strip_lab=args.strip_lab,
            task="det",
        )
        matched = remap_det_to_obb_state_dict(m_det.state_dict(), m_obb.state_dict())
        missing = [
            k for k in m_obb.state_dict()
            if k not in matched
            and not core._is_obb_head_param(k)
            and not k.startswith("head.cls_preds.")
        ]
        assert len(missing) == 0, f"{name}: unexpected unmatched trunk keys: {missing[:10]}"

        # Verify MuAdamW optimizer routing + OBB probe group separation
        opt = core.build_optimizer(
            m_obb,
            lr=args.lr,
            lr_backbone_mult=args.lr_backbone_mult,
            weight_decay=args.weight_decay,
            optimizer=args.optimizer,
            lr_neck_mult=args.lr_neck_mult,
            lr_head_trunk_mult=args.lr_head_trunk_mult,
            include_cls_in_head_trunk=False,
            pretrained_fast_stem=True,
        )
        assert any(g.get("is_obb_head", False) for g in opt.param_groups)
        assert any(g.get("is_backbone", False) for g in opt.param_groups)
        # Verify N's FastStem is grouped in backbone LR (not full head LR)
        if args.fast_stem:
            stem_p = next(m_obb.backbone.net.stem.parameters())
            stem_grp = next(g for g in opt.param_groups if any(p is stem_p for p in g["params"]))
            assert stem_grp["is_backbone"] is True


def test_obb_end_to_end_synthetic_train_2_epochs(tmp_path: Path):
    out_dir = tmp_path / "obb_smoke_run"
    old_argv = sys.argv
    try:
        sys.argv = [
            "core.py",
            "--task", "obb",
            "--dataset", "synthetic",
            "--num-classes", "5",
            "--synthetic-train", "8",
            "--synthetic-val", "4",
            "--size", "n",
            "--backbone", "hgnetv2_b0.ssld_stage2_ft_in1k",
            "--no-pretrained",
            "--head-type", "dw_cls",
            "--signed-ltrb",
            "--strip-lab",
            "--neck-channels", "64,128,192",
            "--neck-depth", "1",
            "--obb-angle-ch", "32",
            "--box-to-angle",
            "--obb-iou",
            "--obb-iou-weight", "1.0",
            "--obb-iou-alpha", "0.35",
            "--obb-probe-epochs", "1",
            "--optimizer", "muadamw",
            "--imgsz", "256",
            "--epochs", "2",
            "--batch", "4",
            "--workers", "0",
            "--close-mosaic", "1",
            "--eval-interval", "1",
            "--precise-bn", "4",
            "--device", "cpu",
            "--output-dir", str(out_dir),
        ]
        args = core.parse_args()
        core.run_train(args)
    finally:
        sys.argv = old_argv

    assert (out_dir / "best.pt").exists()
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()
    loaded, meta = core.load_model_from_checkpoint(out_dir / "best.pt", device="cpu", use_ema=True)
    assert loaded.task == "obb" and loaded.box_to_angle and loaded.obb_iou and loaded.obb_angle_ch == 32
    assert meta["task"] == "obb" and meta["num_classes"] == 5


def test_obb_map_crowded_unmatched_gt_and_exact_nms_containment():
    from ly26.tasks.obb import exact_rotated_iou_and_iomin, rotated_nms_exact_np

    # 1. Crowded greedy matching: pred2 has higher IoU with already-matched GT1,
    #    must still match unmatched GT2 -> AP50 == 1.000
    gt_obbs = np.array(
        [
            [50.0, 50.0, 20.0, 10.0, 0.0],   # GT1
            [58.0, 50.0, 20.0, 10.0, 0.0],   # GT2
        ],
        dtype=np.float32,
    )
    gt_lbl = np.array([0, 0], dtype=np.int64)
    pred_obbs = np.array(
        [
            [47.0, 50.0, 20.0, 10.0, 0.0],   # higher score, matches GT1
            [53.0, 50.0, 20.0, 10.0, 0.0],   # lower score, higher IoU w/ GT1 than GT2, must match GT2
        ],
        dtype=np.float32,
    )
    pred_sc = np.array([0.95, 0.85], dtype=np.float32)
    pred_lbl = np.array([0, 0], dtype=np.int64)
    m = compute_obb_map([(pred_obbs, pred_sc, pred_lbl)], [(gt_obbs, gt_lbl)], num_classes=1)
    assert m["mAP50"] > 0.999, f"Expected AP50==1.0 on unmatched-GT fallback, got {m}"

    # 2. Nested / contained box NMS: inner box IoU=0.05 << 0.45 must not be suppressed
    nested_obbs = np.array(
        [
            [100.0, 100.0, 40.0, 40.0, 0.25],  # area 1600
            [100.0, 100.0, 10.0, 8.0, 0.25],   # area 80, fully contained -> IoU = 0.05
        ],
        dtype=np.float32,
    )
    kept = rotated_nms_exact_np(nested_obbs, np.array([0.9, 0.8], dtype=np.float32), iou_thresh=0.45)
    assert list(kept) == [0, 1], f"Contained low-IoU box erroneously suppressed: {kept}"

    # 3. Copy-paste small-object erasure guard: 48x32 over 8x5 -> IoU=0.026, IoMin=1.0
    donor = np.array([[50.0, 50.0, 48.0, 32.0, 0.0]], dtype=np.float32)
    tiny = np.array([[50.0, 50.0, 8.0, 5.0, 0.0]], dtype=np.float32)
    iou_m, iomin_m = exact_rotated_iou_and_iomin(donor, tiny)
    assert float(iou_m[0, 0]) < 0.05
    assert float(iomin_m[0, 0]) > 0.99, f"Expected IoMin~1.0 for erased tiny object, got {iomin_m[0, 0]}"


def test_obb_config_overrides():
    from ly26.config import load_config

    src_root = Path(__file__).resolve().parents[1]
    cfg_p = src_root / "configs" / "obb" / "m.yaml"
    for ovs, exp_cos4 in [
        (["run_name=a", "epochs=36", "close_mosaic=6", "obb_angle_cos4_weight=0.15"], 0.15),
        (["run_name=b", "epochs=50", "close_mosaic=8", "obb_angle_cos4_weight=0.15"], 0.15),
        (["run_name=c", "epochs=36", "close_mosaic=6", "obb_angle_cos4_weight=0.35"], 0.35),
    ]:
        cfg = load_config(cfg_p, overrides=ovs)
        assert abs(float(cfg["obb_angle_cos4_weight"]) - exp_cos4) < 1e-9


def test_obb_flip_rotate_and_warp_alignment(tmp_path: Path):
    """0.000 px centroid error on HFlip, VFlip, rot90 k=1..3,
    and pixel-center-aligned warpAffine (both 1x single and 2x mosaic) in [0, sz] extent coords."""
    sz = 512
    # Crisp 40x20 rectangle covering pixel indices x in [100..139], y in [160..179]
    # Continuous pixel-extent box: [100, 140] x [160, 180] -> true center (120.0, 170.0)
    base_img = np.zeros((sz, sz, 3), dtype=np.uint8)
    base_img[160:180, 100:140] = 255
    base_cor = np.array([[[100.0, 160.0], [140.0, 160.0], [140.0, 180.0], [100.0, 180.0]]], dtype=np.float32)
    base_lbl = np.array([0], dtype=np.int64)

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    cv2.imwrite(str(img_dir / "im0.png"), base_img)
    (lbl_dir / "im0.txt").write_text(
        "0 " + " ".join(f"{v:.6f}" for v in (base_cor[0] / float(sz)).reshape(-1).tolist()) + "\n"
    )

    def _extent_centroid(im: np.ndarray) -> Tuple[float, float]:
        # Soft-weighted pixel centroid, with pixel centers at +0.5
        w = im[..., 0].astype(np.float64)
        ys, xs = np.nonzero(w > 0)
        wv = w[ys, xs]
        return float(np.sum((xs + 0.5) * wv) / np.sum(wv)), float(np.sum((ys + 0.5) * wv) / np.sum(wv))

    ds = YOLOOBBDataset(
        img_dir, lbl_dir, imgsz=sz, augment=True,
        mosaic_prob=0.0, mixup_prob=0.0, copy_paste_prob=0.0,
        degrees=0.0, scale_jitter=0.0, clean_scale_jitter=0.0,
        hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0,
    )
    ds.hsv_aug = False

    # 1. HFlip == exact 0.000 px error
    ds.hflip_prob = 1.0
    im_h, cor_h, _ = ds._augment_affine_flip(base_img.copy(), base_cor.copy(), base_lbl.copy(), from_mosaic=False)
    cx, cy, *_ = corners_to_xywhr_np(cor_h[0])
    ix, iy = _extent_centroid(im_h)
    assert abs(cx - ix) < 1e-4 and abs(cy - iy) < 1e-4, f"HFlip shift: ({cx-ix:.4f}, {cy-iy:.4f})"
    ds.hflip_prob = 0.0

    # 2. VFlip == exact 0.000 px error
    ds.vflip_prob = 1.0
    im_v, cor_v, _ = ds._augment_affine_flip(base_img.copy(), base_cor.copy(), base_lbl.copy(), from_mosaic=False)
    cx, cy, *_ = corners_to_xywhr_np(cor_v[0])
    ix, iy = _extent_centroid(im_v)
    assert abs(cx - ix) < 1e-4 and abs(cy - iy) < 1e-4, f"VFlip shift: ({cx-ix:.4f}, {cy-iy:.4f})"
    ds.vflip_prob = 0.0

    # 3. rot90 k=1,2,3 (20 trials cover all k in {1,2,3}) == exact 0.000 px error
    ds.rot90_prob = 1.0
    for _ in range(20):
        im_r, cor_r, _ = ds._augment_affine_flip(base_img.copy(), base_cor.copy(), base_lbl.copy(), from_mosaic=False)
        cx, cy, *_ = corners_to_xywhr_np(cor_r[0])
        ix, iy = _extent_centroid(im_r)
        assert abs(cx - ix) < 1e-4 and abs(cy - iy) < 1e-4, f"rot90 shift: ({cx-ix:.4f}, {cy-iy:.4f})"
    ds.rot90_prob = 0.0

    # 4. warpAffine exact pixel-center alignment at 90/180 (0.000px exact) & 45/-37 deg bilinear (<0.10px)
    for ang, sc, tol in [(180.0, 1.0, 1e-4), (90.0, 1.0, 1e-4), (45.0, 0.5, 0.10), (-37.0, 1.25, 0.10)]:
        c_mid = 0.5 * float(sz) - 0.5
        m = cv2.getRotationMatrix2D((c_mid, c_mid), ang, sc)
        im_w = cv2.warpAffine(base_img, m, (sz, sz), borderValue=(0, 0, 0))
        pts = base_cor - 0.5
        ones = np.ones((1, 4, 1), dtype=np.float32)
        cor_w = (np.concatenate((pts, ones), axis=-1) @ m.T) + 0.5
        cx, cy, *_ = corners_to_xywhr_np(cor_w[0])
        ix, iy = _extent_centroid(im_w)
        assert abs(cx - ix) < tol and abs(cy - iy) < tol, f"warp({ang},{sc}) shift: ({cx-ix:.4f}, {cy-iy:.4f})"

    # 5. Full dataset random affine + scale_min=0.25, scale_max=1.65 (2x mosaic) -> 0.0% phantom & sub-0.1px accuracy
    s2 = 2 * sz
    mos_img = np.zeros((s2, s2, 3), dtype=np.uint8)
    mos_img[420:460, 440:500] = 255
    mos_cor = np.array([[[440.0, 420.0], [500.0, 420.0], [500.0, 460.0], [440.0, 460.0]]], dtype=np.float32)
    ds.mosaic_prob = 1.0
    ds.degrees = 180.0
    ds.scale_min = 0.25
    ds.scale_max = 1.65
    ds.hflip_prob = 0.5
    ds.vflip_prob = 0.5
    ds.rot90_prob = 0.5
    checked = 0
    for _ in range(30):
        im_m, cor_m, _ = ds._augment_affine_flip(mos_img.copy(), mos_cor.copy(), base_lbl.copy(), from_mosaic=True)
        if len(cor_m) == 0:
            continue
        # Only check boxes fully inside canvas (not clipped at edge)
        if cor_m[0, :, 0].min() > 5 and cor_m[0, :, 0].max() < sz - 5 and cor_m[0, :, 1].min() > 5 and cor_m[0, :, 1].max() < sz - 5:
            # Exclude gray border (114) by thresholding white object (>200)
            fg_mask_im = np.where(im_m[..., 0:1] > 200, im_m, 0)
            cx, cy, *_ = corners_to_xywhr_np(cor_m[0])
            ix, iy = _extent_centroid(fg_mask_im)
            assert abs(cx - ix) < 0.15 and abs(cy - iy) < 0.15, f"mosaic full aug shift: ({cx-ix:.4f}, {cy-iy:.4f})"
            checked += 1
    assert checked >= 5

    # 6. close_mosaic must skip warpAffine even when scale_min/scale_max are set
    ds.mosaic_prob = 0.0
    ds.degrees = 0.0
    ds.clean_scale_jitter = 0.0
    ds.hflip_prob = 0.5
    ds.vflip_prob = 0.5
    ds.rot90_prob = 0.5
    im_cl, cor_cl, _ = ds._augment_affine_flip(base_img.copy(), base_cor.copy(), base_lbl.copy(), from_mosaic=False)
    # Zero gray (114) border and binary {0, 255} pixels (zero bilinear blur)
    uniq = set(np.unique(im_cl).tolist())
    assert uniq == {0, 255}, f"close_mosaic invoked warpAffine (found intermediate pixel values: {sorted(uniq)[:10]})"
    cx, cy, *_ = corners_to_xywhr_np(cor_cl[0])
    ix, iy = _extent_centroid(im_cl)
    assert abs(cx - ix) < 1e-4 and abs(cy - iy) < 1e-4


def test_obb_oversampling_tiny_boxes_and_score_gate(tmp_path: Path):
    """Verify rawfull_mult oversampling, crisp Copy-Paste donor selection, min_side=1.0/2.0 retention,
    and cls-gated postprocess_obb background suppression."""
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    sz = 512
    img = np.full((sz, sz, 3), 40, dtype=np.uint8)
    # Tile has rare class 3 (24x12px); rawfull has rare class 3 + tiny 1.6x3.2px storage tank (class 2)
    c_rare = xywhr_to_corners_np(np.array([[200.0, 200.0, 24.0, 12.0, 0.3]], dtype=np.float32))[0] / float(sz)
    c_tiny = xywhr_to_corners_np(np.array([[300.0, 300.0, 3.2, 1.6, 0.0]], dtype=np.float32))[0] / float(sz)
    cv2.imwrite(str(img_dir / "P0001__r1p00__0_0.jpg"), img)
    (lbl_dir / "P0001__r1p00__0_0.txt").write_text("3 " + " ".join(f"{v:.6f}" for v in c_rare.reshape(-1)) + "\n")
    cv2.imwrite(str(img_dir / "P0001__rawfull.jpg"), img)
    (lbl_dir / "P0001__rawfull.txt").write_text(
        "3 " + " ".join(f"{v:.6f}" for v in c_rare.reshape(-1)) + "\n"
        + "2 " + " ".join(f"{v:.6f}" for v in c_tiny.reshape(-1)) + "\n"
    )

    ds_tr = YOLOOBBDataset(
        img_dir, lbl_dir, imgsz=sz, augment=True, mosaic_prob=0.0, copy_paste_prob=0.5,
        degrees=0.0, scale_jitter=0.0, rawfull_mult=4, min_side=1.0, min_long_side=2.0,
    )
    ds_va = YOLOOBBDataset(img_dir, lbl_dir, imgsz=sz, augment=False, rawfull_mult=4)
    assert len(ds_tr) == 1 + 4, f"Expected 5 samples with rawfull_mult=4, got {len(ds_tr)}"
    assert len(ds_va) == 2, "Validation must NEVER oversample __rawfull!"
    # Copy-Paste rare donor pool must prefer non-rawfull full-res tile
    assert len(ds_tr.rare_img_indices) == 1
    assert not ds_tr.img_paths[ds_tr.rare_img_indices[0]].stem.endswith("__rawfull")

    # Tiny 1.6x3.2px GT is kept under min_side=1.0/min_long_side=2.0 (was deleted under 2.0/4.0)
    ds_tr.copy_paste_prob = 0.0
    ds_tr.hsv_aug = False
    raw_idx = next(i for i, p in enumerate(ds_tr.img_paths) if p.stem.endswith("__rawfull"))
    _, obbs_r, lbls_r, _ = ds_tr[raw_idx]
    assert 2 in lbls_r.tolist(), f"Tiny 1.6x3.2px class-2 GT was erroneously dropped: {lbls_r.tolist()}"

    # cls_gate=True blocks background (cls=0.0001, oi=0.95) from passing conf_thresh=0.001
    obbs = torch.tensor([[[100.0, 100.0, 20.0, 10.0, 0.0], [200.0, 200.0, 20.0, 10.0, 0.0]]], dtype=torch.float32)
    scores = torch.tensor([[[0.0001, 0.0001], [0.50, 0.0001]]], dtype=torch.float32)
    oi = torch.tensor([[[0.95], [0.85]]], dtype=torch.float32)
    gated = postprocess_obb(obbs, scores, conf_thresh=0.001, obb_iou=oi, obb_iou_alpha=0.40, cls_gate=True)
    ungated = postprocess_obb(obbs, scores, conf_thresh=0.001, obb_iou=oi, obb_iou_alpha=0.40, cls_gate=False)
    assert len(gated[0][1]) == 1, f"cls_gate=True let background anchor through: {gated[0]}"
    assert len(ungated[0][1]) == 4, f"Expected ungated to inflate all 4 (anchor,cls) pairs > 0.001: {ungated[0]}"


def test_obb_symmetric_l1_and_hard_negatives():
    """Verify 4-fold symmetry-aligned rotated L1(ltrb) gives exact 0.0 loss across all 4 equivalent
    OBB frames, and hard-negative OBB-IoU loss excludes anchors inside any GT & stays DDP-safe."""
    crit = OBBLoss(
        num_classes=3, strides=(8,),
        box_weight=7.5, cls_weight=0.5, obb_iou_weight=1.0,
        obb_iou_neg_weight=0.25, ltrb_l1_weight=0.50, angle_cos4_weight=0.15,
        signed_ltrb=True,
    )
    # 8x8 grid at stride 8: anchor (3, 3) has pixel center (28.0, 28.0) -> grid (3.5, 3.5)
    H, W = 8, 8
    gt_cx, gt_cy, gt_w, gt_h, gt_th = 30.0, 26.0, 24.0, 10.0, 0.42
    gt_obbs = torch.tensor([[[gt_cx, gt_cy, gt_w, gt_h, gt_th]]], dtype=torch.float32)
    gt_labels = torch.tensor([[[1]]], dtype=torch.long)
    gt_mask = torch.tensor([[[True]]], dtype=torch.bool)

    # Check all 4 equivalent symmetry frames: k=0 (0 deg), k=1 (+90 deg swap), k=2 (+180 deg), k=3 (-90 deg swap)
    for k, (th_k, w_k, h_k) in enumerate([
        (gt_th, gt_w, gt_h),
        (gt_th + 0.5 * math.pi, gt_h, gt_w),
        (gt_th + math.pi, gt_w, gt_h),
        (gt_th - 0.5 * math.pi, gt_h, gt_w),
    ]):
        c_k, s_k = math.cos(th_k), math.sin(th_k)
        box_map = torch.zeros((1, 4, H, W), dtype=torch.float32)
        ang_map = torch.zeros((1, 2, H, W), dtype=torch.float32)
        ang_map[:, 0, :, :] = c_k
        ang_map[:, 1, :, :] = s_k
        for gy in range(H):
            for gx in range(W):
                dx_g = gt_cx / 8.0 - (gx + 0.5)
                dy_g = gt_cy / 8.0 - (gy + 0.5)
                xf = dx_g * c_k + dy_g * s_k
                yf = -dx_g * s_k + dy_g * c_k
                box_map[0, 0, gy, gx] = 0.5 * (w_k / 8.0) - xf
                box_map[0, 1, gy, gx] = 0.5 * (h_k / 8.0) - yf
                box_map[0, 2, gy, gx] = 0.5 * (w_k / 8.0) + xf
                box_map[0, 3, gy, gx] = 0.5 * (h_k / 8.0) + yf
        cls_map = torch.full((1, 3, H, W), -4.0, dtype=torch.float32)
        cls_map[0, 1, 3, 3] = 4.0
        oi_map = torch.full((1, 1, H, W), -4.0, dtype=torch.float32)
        oi_map[0, 0, 3, 3] = 4.0

        box_map.requires_grad_(True)
        ang_map.requires_grad_(True)
        cls_map.requires_grad_(True)
        oi_map.requires_grad_(True)

        # Isolate pure ltrb_l1 loss: with exact match in frame k, total box+l1 error must be ~0
        crit_l1_only = OBBLoss(
            num_classes=3, strides=(8,),
            box_weight=0.0, cls_weight=0.0, obb_iou_weight=0.0,
            ltrb_l1_weight=1.0, angle_cos4_weight=0.0, signed_ltrb=True,
        )
        loss_l1_exact, _ = crit_l1_only(([box_map], [cls_map], [ang_map], [oi_map]), gt_obbs, gt_labels, gt_mask)
        assert float(loss_l1_exact.item()) < 1e-4, f"Symmetry frame k={k} had nonzero L1={loss_l1_exact.item()}"

        # The full loss (ProbIoU + cos4 + L1 + oi_fg + oi_neg) must be finite with valid grads everywhere
        loss_full, parts = crit(([box_map], [cls_map], [ang_map], [oi_map]), gt_obbs, gt_labels, gt_mask)
        assert torch.isfinite(loss_full) and all(torch.isfinite(p) for p in parts)
        loss_full.backward()
        assert box_map.grad is not None and torch.isfinite(box_map.grad).all()
        assert oi_map.grad is not None and torch.isfinite(oi_map.grad).all()
        # Hard-negative oi gradient must be positive (pushing logit down) on outside-GT anchors
        # and zero on non-fg anchors that lie inside the GT box (if any)
        assert float(oi_map.grad[0, 0, 0, 0].item()) > 0.0, "Expected hard-neg oi push on true-bg corner (0, 0)"

    # Empty-GT batch must remain finite and backprop through oi_neg (DDP-safe)
    b0 = torch.randn((1, 4, H, W), requires_grad=True)
    c0 = torch.randn((1, 3, H, W), requires_grad=True)
    a0 = torch.randn((1, 2, H, W), requires_grad=True)
    o0 = torch.randn((1, 1, H, W), requires_grad=True)
    loss_empty, _ = crit(([b0], [c0], [a0], [o0]), gt_obbs, gt_labels, torch.zeros_like(gt_mask))
    assert torch.isfinite(loss_empty) and float(loss_empty.item()) > 0.0
    loss_empty.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (b0, c0, a0, o0))


def test_obb_regressions(tmp_path: Path):
    """Bugs that were fixed and must not come back:
      - 1-stride expanded GT exclusion keeps near-GT anchors out of hard-neg obb_iou
      - coincident P4 center (8,8) does not hijack tiny 2x1 GT from P3 + crowded tiny-GT retry
      - production conf_thresh=0.25 filters on fused score while blocking cls=0.0001 bg
      - fuse_model folds box_to_angle.bias into StripContext2D.pw.bias -> id=0 static ONNX
    """
    assigner = OBBTaskAlignedAssigner(topk=10, num_classes=15, small_box_rescue=True, small_p3_conflict=True)
    # Build real 4x4 P3 (stride 8 -> 4,12,20,28) + 2x2 P4 (stride 16 -> 8,24) grid
    gy3, gx3 = torch.meshgrid(torch.arange(4) * 8.0 + 4.0, torch.arange(4) * 8.0 + 4.0, indexing="ij")
    p3 = torch.stack((gx3, gy3), dim=-1).reshape(-1, 2)
    gy4, gx4 = torch.meshgrid(torch.arange(2) * 16.0 + 8.0, torch.arange(2) * 16.0 + 8.0, indexing="ij")
    p4 = torch.stack((gx4, gy4), dim=-1).reshape(-1, 2)
    anc = torch.cat((p3, p4), dim=0)
    strides = torch.cat((torch.full((len(p3),), 8.0), torch.full((len(p4),), 16.0)), dim=0)
    n_anc = len(anc)
    pd_scores = torch.full((1, n_anc, 15), 0.25)
    pd_obbs = torch.cat((anc, torch.full((n_anc, 2), 6.0), torch.zeros((n_anc, 1))), dim=-1).unsqueeze(0)

    # A 2x1 box centered on a P4 cell must still get a P3 cell
    gt_obbs_a = torch.tensor([[[8.0, 8.0, 2.0, 1.0, 0.0]]], dtype=torch.float32)
    gt_lbl_a = torch.tensor([[[2]]], dtype=torch.long)
    gt_m_a = torch.ones((1, 1, 1), dtype=torch.bool)
    _, _, fg_a, asg_a, resc_a, in_any_a = assigner(
        pd_scores, pd_obbs, anc, gt_lbl_a, gt_obbs_a, gt_m_a, anc_strides=strides, return_in_any_gt=True
    )
    fg_idx_a = fg_a[0].nonzero(as_tuple=False).squeeze(-1)
    assert fg_idx_a.numel() == 1 and float(strides[fg_idx_a[0]].item()) == 8.0, (
        f"Tiny 2x1 GT at (8,8) was hijacked onto stride {strides[fg_idx_a]}"
    )
    assert bool(resc_a[0, fg_idx_a[0]].item())
    # adjacent P3 anchor (12, 4) is within 1 stride (8px) of (8, 8) -> must be excluded from hard-neg
    idx_12_4 = int(((anc[:, 0] == 12.0) & (anc[:, 1] == 4.0)).nonzero(as_tuple=False).item())
    assert bool(in_any_a[0, idx_12_4].item()), "1-stride neighbor of GT must be excluded from hard-neg oi!"
    # Far corner (28, 28) (>20px away) must remain eligible as true background
    idx_28_28 = int(((anc[:, 0] == 28.0) & (anc[:, 1] == 28.0)).nonzero(as_tuple=False).item())
    assert not bool(in_any_a[0, idx_28_28].item()), "Far background anchor wrongly excluded!"

    # Two 3x3 boxes closest to the same P3 cell must get one cell each
    gt_obbs_b = torch.tensor([[[5.0, 5.0, 3.0, 3.0, 0.0], [6.5, 5.5, 3.0, 3.0, 0.0]]], dtype=torch.float32)
    gt_lbl_b = torch.tensor([[[2], [2]]], dtype=torch.long)
    gt_m_b = torch.ones((1, 2, 1), dtype=torch.bool)
    _, _, fg_b, asg_b, _ = assigner(pd_scores, pd_obbs, anc, gt_lbl_b, gt_obbs_b, gt_m_b, anc_strides=strides)
    assigned_gts = set(asg_b[0, fg_b[0]].tolist())
    assert assigned_gts == {0, 1}, f"Crowded tiny GT dropped despite free nearby P3 anchor: {assigned_gts}"
    assert (strides[fg_b[0]] <= 8.5).all()

    # Production conf_thresh=0.25 with alpha=0.40 keeps (cls=0.20, oi=0.90 -> 0.365) and drops (cls=0.30, oi=0.01 -> 0.077)
    obbs_p = torch.tensor([[[100.0, 100.0, 20.0, 10.0, 0.0], [200.0, 200.0, 20.0, 10.0, 0.0], [300.0, 300.0, 20.0, 10.0, 0.0]]])
    sc_p = torch.tensor([[[0.20], [0.30], [0.0001]]])
    oi_p = torch.tensor([[[0.90], [0.01], [0.99]]])
    out_prod = postprocess_obb(obbs_p, sc_p, conf_thresh=0.25, obb_iou=oi_p, obb_iou_alpha=0.40, cls_gate=True)
    assert len(out_prod[0][1]) == 1 and abs(float(out_prod[0][0][0, 0]) - 100.0) < 1e-3, f"Bad prod gating: {out_prod[0]}"
    assert float(out_prod[0][1][0]) > 0.25

    # Identical learned biases in angle_strip_ctx.pw and box_to_angle fold -> id=0 ONNX
    m = core.LibreYOLO26(
        size="n", num_classes=15, pretrained=False, head_type="dw_cls",
        signed_ltrb=True, strip_lab=True,
        neck_channels="64,128,192", neck_depth=1, task="obb",
        obb_angle_ch=32, obb_angle_tower_type="stride_aware_strip",
        box_to_angle=True, obb_iou=True,
    ).eval()
    # Simulate a trained checkpoint where all weights/biases are distinct EXCEPT identical learned
    # biases in angle_strip_ctx.pw and box_to_angle
    rng_g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=rng_g, dtype=p.dtype) * 0.05)
        for s_idx, (sc_mod, tap) in enumerate(zip(m.head.angle_strip_ctx, m.head.box_to_angle)):
            shared_b = torch.linspace(-0.2, 0.2, sc_mod.pw.bias.numel()) + 0.1 * float(s_idx)
            sc_mod.pw.bias.copy_(shared_b)
            tap.bias.copy_(shared_b)
    x1 = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        ref = m(x1)
        m_f = copy.deepcopy(m).fuse()
        fused = m_f(x1)
    for r_t, f_t in zip(ref, fused):
        assert (r_t - f_t).abs().max().item() < 1e-4
    assert all(tap.bias is None for tap in m_f.head.box_to_angle)
    wrapper = core.CleanExportWrapper(m_f, imgsz=256, include_norm=True).eval()
    onnx_p = tmp_path / "obb_id0_check.onnx"
    torch.onnx.export(
        wrapper, (x1,), str(onnx_p),
        input_names=["images"], output_names=["obbs", "scores", "obb_iou"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    try:
        import onnx
        om = onnx.load(str(onnx_p))
        id_nodes = [n for n in om.graph.node if n.op_type == "Identity"]
        assert len(id_nodes) == 0, f"Expected 0 Identity nodes after bias fold, got {len(id_nodes)}"
    except ImportError:
        pass


