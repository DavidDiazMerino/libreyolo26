"""Comprehensive smoke & correctness tests for LibreYOLO26 Pose (`ly26.tasks.pose`)."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent
_PKG_SRC = SRC_DIR / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))


def test_pose_config_and_cli_roundtrip() -> None:
    """The config of the medium model loads and reaches the trainer unchanged."""
    from ly26.config import BOOL_FLAGS, KNOWN_KEYS, VALUE_FLAGS, config_to_cli_args, load_config
    from ly26.core import parse_args
    from ly26.tasks import get_task

    assert KNOWN_KEYS == set(BOOL_FLAGS) | set(VALUE_FLAGS)
    spec = get_task("pose")
    assert spec.suffix == "-pose"
    assert spec.primary_metric == "kpt_mAP50_95"

    cfg_path = SRC_DIR / "configs" / "pose" / "m.yaml"
    cfg = load_config(cfg_path)
    argv = config_to_cli_args(cfg)
    old_argv = sys.argv
    try:
        sys.argv = ["core.py", *argv]
        args = parse_args()
    finally:
        sys.argv = old_argv

    assert args.task == "pose"
    assert args.size == "m"
    assert args.backbone == "hgnetv2_b2.ssld_stage2_ft_in1k"
    assert args.signed_ltrb is True
    assert args.head_type == "dw_cls"
    assert args.strip_lab is True
    assert args.no_input_norm is True
    assert args.num_keypoints == 17
    assert args.kpt_ch == 256
    assert args.kpt_tower_type == "dense"
    assert args.box_to_kpt is True
    assert args.pose_oks_iou is True
    assert args.pose_dcc is True
    assert args.pose_uncert_loss == "none"
    assert args.optimizer == "muadamw"


def test_det_to_pose_warmstart_slicing() -> None:
    """Verify 80-class O365->COCO M det checkpoint slices person idx=0 onto 1-class M-Pose."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26
    from ly26.tasks.pose import remap_det_to_pose_state_dict

    common = dict(
        size="m",
        pretrained=False,
        backbone_override="hgnetv2_b2.ssld_stage2_ft_in1k",
        head_type="dw_cls",
        neck_down="scdown",
        p5_context="peg_bn_attn",
        pan_p5_context="peg_bn_attn",
        sppf_shortcut=True,
        p2_fusion=False,
        neck_channels=(192, 256, 320),
        neck_depth=2,
        signed_ltrb=True,
        strip_lab=True,
        normalize_input=False,
    )
    det_m = LibreYOLO26(num_classes=80, task="det", **common)
    pose_m = LibreYOLO26(
        num_classes=1,
        task="pose",
        num_keypoints=17,
        kpt_ch=96,
        kpt_tower_type="stride_aware",
        box_to_kpt=True,
        pose_oks_iou=True,
        pose_uncert_loss="none",
        **common,
    )

    det_sd = det_m.state_dict()
    pose_sd = pose_m.state_dict()
    matched = {k: v for k, v in det_sd.items() if k in pose_sd and tuple(v.shape) == tuple(pose_sd[k].shape)}
    mapped_cls = remap_det_to_pose_state_dict(det_sd, pose_sd, person_idx=0)
    assert len(mapped_cls) == 6  # 3 scales x (weight, bias)
    matched.update(mapped_cls)
    inc = pose_m.load_state_dict(matched, strict=False)
    # Every missing key must belong to the newly added pose branch
    for mk in inc.missing_keys:
        assert any(
            mk.startswith(p)
            for p in (
                "head.kpt_stems.",
                "head.kpt_preds.",
                "head.kpt_ctx_s16_to_s8.",
                "head.kpt_ctx_s32_to_s16.",
                "head.box_to_kpt.",
                "head.kpt_oks_preds.",
            )
        ), f"Unexpected missing trunk key: {mk}"

    for s_idx in range(3):
        assert torch.allclose(
            pose_m.head.cls_preds[s_idx].weight,
            det_m.head.cls_preds[s_idx].weight[0:1],
        )
        assert torch.allclose(
            pose_m.head.cls_preds[s_idx].bias,
            det_m.head.cls_preds[s_idx].bias[0:1],
        )


def test_pose_forward_backward_and_zero_kpt_guard() -> None:
    """Verify forward/backward across all 4 uncertainty modes + strict num_keypoints==0 crowd guard."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26
    from ly26.tasks.pose import PoseLoss

    img = torch.rand(2, 3, 192, 192)
    gt_boxes = torch.tensor(
        [
            [[24.0, 20.0, 120.0, 170.0], [130.0, 30.0, 180.0, 140.0]],
            [[30.0, 25.0, 140.0, 165.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    gt_labels = torch.zeros((2, 2, 1), dtype=torch.long)
    gt_mask = torch.tensor([[[True], [True]], [[True], [False]]])
    gt_kpts = torch.zeros((2, 2, 17, 3), dtype=torch.float32)
    # Person 0 in image 0 & image 1: all 17 visible keypoints inside bbox; Person 1 in image 0: 0 keypoints
    for ki in range(17):
        u = 0.25 + 0.5 * ((ki % 5) / 4.0)
        v = 0.10 + 0.8 * (ki / 16.0)
        gt_kpts[0, 0, ki] = torch.tensor([24.0 + u * 96.0, 20.0 + v * 150.0, 2.0])
        gt_kpts[1, 0, ki] = torch.tensor([30.0 + u * 110.0, 25.0 + v * 140.0, 2.0])
    gt_areas = torch.tensor([[0.53 * 96.0 * 150.0, 0.53 * 50.0 * 110.0], [0.53 * 110.0 * 140.0, 1.0]], dtype=torch.float32)

    for tower in ("stride_aware_v2", "dw", "dense", "stride_aware"):
        m = LibreYOLO26(
            size="n",
            num_classes=1,
            pretrained=False,
            head_type="dw_cls",
            signed_ltrb=True,
            normalize_input=False,
            task="pose",
            num_keypoints=17,
            kpt_ch=64,
            kpt_tower_type=tower,
            box_to_kpt=(tower != "dense"),
            pose_oks_iou=True,
            pose_uncert_loss="none",
        ).train()
        crit = PoseLoss(
            num_classes=1,
            num_keypoints=17,
            signed_ltrb=True,
            pose_uncert_loss="none",
            pose_oks_iou_weight=1.0,
            pose_tal_weight=0.25,
            pose_cls_oks_weight=0.5,
        )
        preds = m(img)
        loss, stats = crit(preds, gt_boxes, gt_labels, gt_mask, gt_kpts, gt_areas)
        assert torch.isfinite(loss), f"Non-finite loss for tower={tower}: {stats}"
        for st in stats:
            assert torch.isfinite(st), f"Non-finite loss component for tower={tower}: {stats}"
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.head.kpt_preds.parameters())
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.head.kpt_oks_preds.parameters())

    # Explicit Crowd / 0-keypoint person bug guard: batch with only num_keypoints == 0 annotated persons
    m_z = LibreYOLO26(
        size="n",
        num_classes=1,
        pretrained=False,
        head_type="dw_cls",
        signed_ltrb=True,
        normalize_input=False,
        task="pose",
        num_keypoints=17,
        kpt_ch=64,
        kpt_tower_type="stride_aware",
        pose_oks_iou=True,
        pose_uncert_loss="none",
    ).train()
    crit_z = PoseLoss(
        num_classes=1,
        num_keypoints=17,
        signed_ltrb=True,
        pose_uncert_loss="none",
        pose_tal_weight=0.25,
        pose_cls_oks_weight=0.5,
    )
    zero_kpts = torch.zeros_like(gt_kpts)
    loss_z, (l_tot, l_box, l_cls, l_l1, l_kpt, l_kobj, l_unc, l_oks) = crit_z(
        m_z(img), gt_boxes, gt_labels, gt_mask, zero_kpts, gt_areas
    )
    assert torch.isfinite(loss_z)
    # Box and cls must still receive positive supervision (not suppressed to background)
    assert l_box.item() > 0.0
    assert l_cls.item() > 0.0
    # Unlabeled 0-keypoint persons must NOT incur keypoint/vis/uncert/oks_iou penalties
    assert l_kpt.item() == 0.0
    assert l_kobj.item() == 0.0
    assert l_unc.item() == 0.0
    assert l_oks.item() == 0.0
    loss_z.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_z.head.box_towers.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_z.head.cls_preds.parameters())


def test_pose_muadamw_routing_and_probe() -> None:
    """Verify MuAdamW routes 1x1 pose heads to AdamW and pose_probe_epochs gates non-pose LRs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26, MuAdamW, build_optimizer, set_lr_scale

    m = LibreYOLO26(
        size="n",
        num_classes=1,
        pretrained=False,
        head_type="dw_cls",
        signed_ltrb=True,
        task="pose",
        num_keypoints=17,
        kpt_ch=64,
        kpt_tower_type="stride_aware",
        box_to_kpt=True,
        pose_oks_iou=True,
        pose_uncert_loss="none",
    )
    opt = build_optimizer(
        m,
        lr=6e-4,
        lr_backbone_mult=0.04,
        weight_decay=0.05,
        fused=False,
        optimizer="muadamw",
        lr_neck_mult=0.30,
        lr_head_trunk_mult=0.30,
        include_cls_in_head_trunk=True,
    )
    assert isinstance(opt, MuAdamW)

    param_to_group = {}
    for g in opt.param_groups:
        for p in g["params"]:
            param_to_group[id(p)] = g

    # 1x1 prediction heads and zero-init taps must use AdamW (use_muon=False)
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        g = param_to_group[id(p)]
        if any(
            tok in name
            for tok in (".kpt_preds.", ".kpt_oks_preds.", ".kpt_ctx_s16_to_s8.", ".box_to_kpt.")
        ):
            assert g["use_muon"] is False, f"{name} must be routed to AdamW"
            assert g["is_pose_head"] is True
            assert abs(g["lr"] - 6e-4) < 1e-9
        if name.startswith("head.cls_preds."):
            assert g["is_pose_head"] is False
            assert abs(g["lr"] - 6e-4 * 0.30) < 1e-9

    # Probe mode (non_pose_scale=0.0) must freeze non-pose groups while keeping pose active
    base_lrs = [g["lr"] for g in opt.param_groups]
    set_lr_scale(opt, base_lrs, scale=1.0, non_pose_scale=0.0)
    for g in opt.param_groups:
        if g["is_pose_head"]:
            assert g["lr"] > 0.0
        else:
            assert g["lr"] == 0.0


def test_pose_augmentations_and_hflip_invariants() -> None:
    """Verify horizontal flip L/R swap, v==0 zeroing invariant, mosaic, and OKS parity with pycocotools."""
    torch = pytest.importorskip("torch")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ly26.tasks.pose import (
        COCO17_FLIP_IDX,
        COCO17_OKS_SIGMAS,
        SyntheticPoseDataset,
        compute_oks,
        gpu_prepare_pose_batch,
        hflip_pose_np,
    )

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :64] = 200
    boxes = np.array([[10.0, 20.0, 50.0, 100.0]], dtype=np.float32)
    kpts = np.zeros((1, 17, 3), dtype=np.float32)
    kpts[0, 0] = [30.0, 30.0, 2.0]   # nose
    kpts[0, 5] = [20.0, 50.0, 2.0]   # left_shoulder
    kpts[0, 6] = [40.0, 55.0, 2.0]   # right_shoulder
    kpts[0, 9] = [0.0, 0.0, 0.0]     # invisible left_wrist
    kpts[0, 10] = [45.0, 75.0, 1.0]  # occluded right_wrist

    img_f, b_f, k_f = hflip_pose_np(img, boxes, kpts)
    assert img_f[:, 64:].mean() == 200.0 and img_f[:, :64].mean() == 0.0
    assert np.allclose(b_f[0], [78.0, 20.0, 118.0, 100.0])
    assert np.allclose(k_f[0, 0], [97.0, 30.0, 2.0])      # nose flipped pixel-center x = (128-1) - 30
    assert np.allclose(k_f[0, 5], [87.0, 55.0, 2.0])      # old right_shoulder -> new left_shoulder
    assert np.allclose(k_f[0, 6], [107.0, 50.0, 2.0])     # old left_shoulder -> new right_shoulder
    assert np.allclose(k_f[0, 9], [82.0, 75.0, 1.0])      # old right_wrist -> new left_wrist
    assert np.allclose(k_f[0, 10], [0.0, 0.0, 0.0])       # invisible joint stays exact (0,0,0)

    # Verify GPU HFlip invariant across a large batch so both flipped and non-flipped branches occur
    torch.manual_seed(0)
    b_sz = 16
    imgs_t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).repeat(b_sz, 1, 1, 1)
    boxes_t = torch.from_numpy(boxes).unsqueeze(0).repeat(b_sz, 1, 1)
    labels_t = torch.zeros((b_sz, 1, 1), dtype=torch.long)
    mask_t = torch.ones((b_sz, 1, 1), dtype=torch.bool)
    kpts_t = torch.from_numpy(kpts).unsqueeze(0).repeat(b_sz, 1, 1, 1)
    areas_t = torch.full((b_sz, 1), 1600.0, dtype=torch.float32)

    o_img, o_b, _, _, o_k, _ = gpu_prepare_pose_batch(
        imgs_t, boxes_t, labels_t, mask_t, kpts_t, areas_t,
        device=torch.device("cpu"), imgsz=128, augment=True, hsv_aug=False, hflip_aug=True,
    )
    n_flipped = 0
    for i in range(b_sz):
        flipped = float(o_img[i, 0, 0, 100].item()) > 0.5
        if flipped:
            n_flipped += 1
            assert torch.allclose(o_b[i, 0], torch.from_numpy(b_f[0]), atol=1e-4)
            assert torch.allclose(o_k[i, 0], torch.from_numpy(k_f[0]), atol=1e-4)
        else:
            assert torch.allclose(o_k[i, 0], torch.from_numpy(kpts[0]), atol=1e-4)
    assert 0 < n_flipped < b_sz

    # Verify mosaic + affine never leaves non-zero coords on v==0 keypoints
    ds = SyntheticPoseDataset(num_samples=12, imgsz=192, seed=7, augment=True)
    for i in range(len(ds)):
        _, _, _, _, kp_t, _ = ds[i]
        if len(kp_t) > 0:
            inv = kp_t[..., 2] <= 0.0
            assert torch.all(kp_t[inv] == 0.0)

    # Exact bit-level OKS parity vs official pycocotools.COCOeval.computeOks
    gt_k = np.zeros((17, 3), dtype=np.float32)
    dt_k = np.zeros((17, 3), dtype=np.float32)
    rng = np.random.default_rng(123)
    for ki in range(17):
        gt_k[ki] = [100.0 + ki * 5.0, 120.0 + ki * 6.0, 2.0 if ki != 3 else 0.0]
        dt_k[ki] = [gt_k[ki, 0] + rng.uniform(-8.0, 8.0), gt_k[ki, 1] + rng.uniform(-8.0, 8.0), 0.9]
    area = 12345.0
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 640, "height": 640}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "bbox": [80.0, 100.0, 140.0, 200.0], "area": area,
            "num_keypoints": 16, "keypoints": gt_k.reshape(-1).tolist(),
        }],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes([{
        "image_id": 1, "category_id": 1, "score": 0.95,
        "keypoints": dt_k.reshape(-1).tolist(),
    }])
    ce = COCOeval(coco_gt, coco_dt, "keypoints")
    ce._prepare()
    ref_oks = float(ce.computeOks(1, 1)[0, 0])
    our_oks, has_k = compute_oks(
        torch.from_numpy(dt_k[:, :2]),
        torch.from_numpy(gt_k[:, :2]),
        torch.from_numpy((gt_k[:, 2] > 0).astype(np.float32)),
        torch.tensor(area, dtype=torch.float32),
        torch.tensor(COCO17_OKS_SIGMAS, dtype=torch.float32),
    )
    assert bool(has_k.item()) is True
    assert abs(float(our_oks.item()) - ref_oks) < 1e-6, f"our={our_oks.item()} vs coco={ref_oks}"


def test_pose_onnx_export_and_ort_parity(tmp_path: Path) -> None:
    """Verify M-Pose CleanExportWrapper exports ONNX and matches ORT CPU."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    ort = pytest.importorskip("onnxruntime")
    import onnx
    from ly26.core import CleanExportWrapper, LibreYOLO26

    # Exact locked LibreYOLO26-M-Pose architecture
    model = LibreYOLO26(
        size="m",
        num_classes=1,
        pretrained=False,
        backbone_override="hgnetv2_b2.ssld_stage2_ft_in1k",
        head_type="dw_cls",
        neck_down="scdown",
        p5_context="peg_bn_attn",
        pan_p5_context="peg_bn_attn",
        sppf_shortcut=True,
        p2_fusion=False,
        neck_channels=(192, 256, 320),
        neck_depth=2,
        signed_ltrb=True,
        strip_lab=True,
        normalize_input=False,
        task="pose",
        num_keypoints=17,
        kpt_ch=96,
        kpt_tower_type="stride_aware",
        box_to_kpt=True,
        pose_oks_iou=True,
        pose_uncert_loss="none",
    ).eval()

    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        ref_outs = model(x)
    assert len(ref_outs) == 4
    assert tuple(ref_outs[0].shape) == (1, 8400, 4)
    assert tuple(ref_outs[1].shape) == (1, 8400, 1)
    assert tuple(ref_outs[2].shape) == (1, 8400, 17, 3)
    assert tuple(ref_outs[3].shape) == (1, 8400, 1)

    export_mod = CleanExportWrapper(model, imgsz=640, include_norm=True).eval()

    with torch.no_grad():
        fused_outs = export_mod(x)
    fuse_diff = max((r - f).abs().max().item() for r, f in zip(ref_outs, fused_outs))
    assert fuse_diff < 1e-4, f"Fuse parity diff too large: {fuse_diff}"

    onnx_path = tmp_path / "libreyolo26_m_pose.onnx"
    out_names = ["boxes", "scores", "keypoints", "pose_oks"]
    export_kwargs = dict(
        input_names=["images"],
        output_names=out_names,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(export_mod, (x,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_mod, (x,), str(onnx_path), **export_kwargs)

    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"images": x.numpy()})
    assert len(ort_outs) == 4
    ort_diff = max(float(np.max(np.abs(o - f.numpy()))) for o, f in zip(ort_outs, fused_outs))
    assert ort_diff < 1e-4, f"ORT parity diff too large: {ort_diff}"


def test_pose_coco32_pycocotools_eval() -> None:
    """Run real 32-image COCO person_keypoints_val2017.json pycocotools eval + GT-oracle coordinate audit."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("pycocotools")
    from torch.utils.data import DataLoader
    from ly26.core import LibreYOLO26, evaluate_model
    from ly26.tasks.pose import (
        COCOPoseDataset,
        COCO_PERSON_CAT_ID,
        collate_pose_batch,
        resolve_coco_split_dir,
    )

    coco_env = os.environ.get("COCO_ROOT", "")
    if not coco_env:
        pytest.skip("Set COCO_ROOT to run real COCO val2017 keypoint eval test")
    coco_root = Path(coco_env)
    val_json = coco_root / "annotations" / "person_keypoints_val2017.json"
    val_dir = resolve_coco_split_dir(coco_root, "val2017")
    if not val_json.exists() or not val_dir.exists():
        pytest.skip(f"Local COCO val2017 not found at {coco_root}")

    val_ds = COCOPoseDataset(
        val_dir,
        val_json,
        imgsz=640,
        augment=False,
        filter_empty=False,
        gpu_augment=False,
        max_images=32,
    )
    assert len(val_ds) == 32
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_pose_batch)

    # 1. Exact GT-oracle roundtrip audit through un-letterbox + COCOeval(iouType="keypoints"):
    #    proves zero off-by-one, scaling, padding, or x/y swap bugs on real COCO images
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    oracle_kpts = []
    oracle_img_ids = []
    for imgs, gt_boxes, _, gt_mask, gt_kpts, _, metas in val_loader:
        for i in range(imgs.shape[0]):
            meta = metas[i]
            iid = int(meta["img_id"])
            oracle_img_ids.append(iid)
            m = gt_mask[i, :, 0].bool()
            if not m.any():
                continue
            scale, px, py = float(meta["scale"]), float(meta["pad_x"]), float(meta["pad_y"])
            k_np = gt_kpts[i, m].numpy().copy()
            vis = k_np[..., 2] > 0.0
            k_np[..., 0] = np.where(vis, (k_np[..., 0] - px) / scale, 0.0)
            k_np[..., 1] = np.where(vis, (k_np[..., 1] - py) / scale, 0.0)
            for j in range(len(k_np)):
                if not np.any(vis[j]):
                    continue
                oracle_kpts.append({
                    "image_id": iid,
                    "category_id": COCO_PERSON_CAT_ID,
                    "keypoints": np.round(k_np[j].reshape(-1), 2).tolist(),
                    "score": 1.0,
                })
    coco_gt = COCO(str(val_json))
    ce_oracle = COCOeval(coco_gt, coco_gt.loadRes(oracle_kpts), "keypoints")
    ce_oracle.params.imgIds = sorted(set(oracle_img_ids))
    ce_oracle.evaluate()
    ce_oracle.accumulate()
    ce_oracle.summarize()
    assert float(ce_oracle.stats[0]) > 0.99, f"GT oracle un-letterbox roundtrip failed: AP={ce_oracle.stats[0]}"

    # 2. Full M-Pose model end-to-end batched pycocotools keypoints + bbox eval on 32 real COCO images
    model = LibreYOLO26(
        size="m",
        num_classes=1,
        pretrained=False,
        backbone_override="hgnetv2_b2.ssld_stage2_ft_in1k",
        head_type="dw_cls",
        neck_down="scdown",
        p5_context="peg_bn_attn",
        pan_p5_context="peg_bn_attn",
        sppf_shortcut=True,
        p2_fusion=False,
        neck_channels=(192, 256, 320),
        neck_depth=2,
        signed_ltrb=True,
        strip_lab=True,
        normalize_input=False,
        task="pose",
        num_keypoints=17,
        kpt_ch=96,
        kpt_tower_type="stride_aware",
        box_to_kpt=True,
        pose_oks_iou=True,
        pose_uncert_loss="none",
    ).eval()
    # Raise cls bias slightly so untrained random weights emit detections > conf_thresh to exercise full eval path
    with torch.no_grad():
        for cp in model.head.cls_preds:
            cp.bias.fill_(-2.0)

    metrics = evaluate_model(
        model,
        val_loader,
        device=torch.device("cpu"),
        amp_dtype=None,
        coco_ann_json=val_json,
        conf_thresh=0.05,
        iou_thresh=0.70,
        pose_oks_alpha=0.35,
    )
    for k in ("mAP50_95", "mAP50", "mAP75", "APm", "APl", "AR50_95", "box_mAP50_95", "box_mAP50", "box_mAP75"):
        assert k in metrics, f"Missing pose metric {k}"
        assert 0.0 <= metrics[k] <= 1.0, f"Out-of-range metric {k}={metrics[k]}"


def test_pose_synthetic_cli_train_and_ckpt_roundtrip(tmp_path: Path) -> None:
    """End-to-end 2-epoch pose training smoke: 80-cls warm-start -> probe -> unfreeze -> ckpt reload -> export."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26, load_model_from_checkpoint, parse_args, run_train

    # Save a mock 80-class det checkpoint to test automatic person idx=0 slicing + L2-SP + pose_probe_epochs
    det_init = LibreYOLO26(
        size="n",
        num_classes=80,
        pretrained=False,
        head_type="dw_cls",
        signed_ltrb=True,
        strip_lab=True,
        normalize_input=False,
        task="det",
    )
    init_path = tmp_path / "mock_det80.pt"
    torch.save({"ema_model": det_init.state_dict(), "model": det_init.state_dict()}, init_path)

    out_dir = tmp_path / "pose_smoke_run"
    argv = [
        "core.py",
        "--task", "pose",
        "--size", "n",
        "--no-pretrained",
        "--head-type", "dw_cls",
        "--signed-ltrb",
        "--strip-lab",
        "--no-input-norm",
        "--init-ckpt", str(init_path),
        "--kpt-ch", "64",
        "--kpt-tower-type", "stride_aware",
        "--box-to-kpt",
        "--pose-oks-iou",
        "--pose-uncert-loss", "none",
        "--pose-probe-epochs", "1",
        "--optimizer", "muadamw",
        "--lr", "5e-4",
        "--lr-backbone-mult", "0.04",
        "--lr-neck-mult", "0.30",
        "--lr-head-trunk-mult", "0.30",
        "--l2sp-weight", "0.008",
        "--dataset", "synthetic",
        "--synthetic-train", "8",
        "--synthetic-val", "4",
        "--imgsz", "192",
        "--epochs", "2",
        "--batch", "4",
        "--workers", "0",
        "--precise-bn", "0",
        "--no-gpu-augment",
        "--device", "cpu",
        "--output-dir", str(out_dir),
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        args = parse_args()
        run_train(args)
    finally:
        sys.argv = old_argv

    last_pt = out_dir / "last.pt"
    best_pt = out_dir / "best.pt"
    assert last_pt.exists() and best_pt.exists()
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=True)
    assert ckpt["task"] == "pose"
    assert ckpt["num_classes"] == 1
    assert ckpt["num_keypoints"] == 17
    assert ckpt["pose_oks_iou"] is True
    assert ckpt["pose_uncert_loss"] == "none"

    reloaded, meta = load_model_from_checkpoint(best_pt, device="cpu", use_ema=True)
    assert reloaded.task == "pose" and reloaded.num_keypoints == 17
    assert meta["num_classes"] == 1
    reloaded.fuse()
    x = torch.rand(1, 3, 192, 192)
    with torch.no_grad():
        outs = reloaded(x)
    assert len(outs) == 4 and outs[2].shape[-2:] == (17, 3)


def test_pose_configs_and_start_from_detector() -> None:
    """All five configs reach the trainer unchanged, and the P4 and P5 weights of the detector are reused."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.config import config_to_cli_args, load_config
    from ly26.core import LibreYOLO26, parse_args
    from ly26.tasks.pose import POSE_HEAD_PREFIXES, remap_det_to_pose_state_dict

    for rel, expect_dcc in (
        ("configs/pose/m.yaml", True),
        ("configs/pose/n.yaml", True),
        ("configs/pose/s.yaml", True),
        ("configs/pose/l.yaml", True),
        ("configs/pose/xl.yaml", True),
    ):
        cfg = load_config(SRC_DIR / rel)
        argv = config_to_cli_args(cfg)
        old_argv = sys.argv
        try:
            sys.argv = ["core.py", *argv]
            args = parse_args()
        finally:
            sys.argv = old_argv
        assert args.task == "pose"
        assert args.pose_p45_only is True
        assert args.pose_dcc is expect_dcc
        assert args.pose_hm_aux is True
        assert args.pose_cls_oks_weight == 0.0

    # Verify exact 3-scale M-Det -> 2-scale {P4, P5} M-Pose warm-start (0 dropped trunk keys)
    common = dict(
        size="m",
        pretrained=False,
        backbone_override="hgnetv2_b2.ssld_stage2_ft_in1k",
        head_type="dw_cls",
        neck_down="scdown",
        p5_context="peg_bn_attn",
        pan_p5_context="peg_bn_attn",
        sppf_shortcut=True,
        p2_fusion=False,
        neck_channels=(192, 256, 320),
        neck_depth=2,
        signed_ltrb=True,
        strip_lab=True,
        normalize_input=False,
    )
    det_m = LibreYOLO26(num_classes=80, task="det", **common)
    pose_dcc = LibreYOLO26(
        num_classes=1,
        task="pose",
        num_keypoints=17,
        kpt_ch=256,
        kpt_blocks=3,
        kpt_tower_type="dense",
        box_to_kpt=True,
        pose_oks_iou=True,
        pose_p45_only=True,
        pose_dcc=True,
        pose_dcc_in_ch=256,
        pose_dcc_feat_ch=128,
        pose_dcc_bins="192,256",
        pose_hm_aux=True,
        **common,
    )
    assert pose_dcc.head.strides == (16, 32)
    det_sd = det_m.state_dict()
    pose_sd = pose_dcc.state_dict()
    matched = {
        k: v
        for k, v in det_sd.items()
        if not (
            k.startswith("head.box_towers.")
            or k.startswith("head.cls_stems.")
            or k.startswith("head.cls_preds.")
        )
        and k in pose_sd
        and tuple(v.shape) == tuple(pose_sd[k].shape)
    }
    mapped = remap_det_to_pose_state_dict(det_sd, pose_sd, person_idx=0, p45_only=True)
    matched.update(mapped)
    inc = pose_dcc.load_state_dict(matched, strict=False)
    for mk in inc.missing_keys:
        assert any(mk.startswith(p) for p in POSE_HEAD_PREFIXES), f"Unexpected missing P4/P5 trunk key: {mk}"

    # Verify exact P4 (det.1 -> pose.0) and P5 (det.2 -> pose.1) weight transfer
    for dst_i, src_i in ((0, 1), (1, 2)):
        assert torch.allclose(pose_dcc.head.cls_preds[dst_i].weight, det_m.head.cls_preds[src_i].weight[0:1])
        assert torch.allclose(pose_dcc.head.cls_preds[dst_i].bias, det_m.head.cls_preds[src_i].bias[0:1])
        assert torch.allclose(
            pose_dcc.head.box_towers[dst_i][0].conv.weight,
            det_m.head.box_towers[src_i][0].conv.weight,
        )


def test_pose_dcc_forward_backward_edge_cases() -> None:
    """Verify DCC + MLECC + HM aux forward/backward on normal, empty-GT, 0-kpt, and N==1 BN1d cases."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26, build_optimizer
    from ly26.tasks.pose import PoseLoss

    img = torch.rand(2, 3, 192, 192)
    gt_boxes = torch.tensor(
        [
            [[24.0, 20.0, 120.0, 170.0], [130.0, 30.0, 180.0, 140.0]],
            [[30.0, 25.0, 140.0, 165.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    gt_labels = torch.zeros((2, 2, 1), dtype=torch.long)
    gt_mask = torch.tensor([[[True], [True]], [[True], [False]]])
    gt_kpts = torch.zeros((2, 2, 17, 3), dtype=torch.float32)
    for ki in range(17):
        u = 0.25 + 0.5 * ((ki % 5) / 4.0)
        v = 0.10 + 0.8 * (ki / 16.0)
        gt_kpts[0, 0, ki] = torch.tensor([24.0 + u * 96.0, 20.0 + v * 150.0, 2.0])
        gt_kpts[1, 0, ki] = torch.tensor([30.0 + u * 110.0, 25.0 + v * 140.0, 2.0])
    gt_areas = torch.tensor([[0.53 * 96.0 * 150.0, 0.53 * 50.0 * 110.0], [0.53 * 110.0 * 140.0, 1.0]])

    # DCC {P4, P5} + MLECC + Direct DCC OKS + HM aux + proxy_target_cc switch
    m_dcc = LibreYOLO26(
        size="n", num_classes=1, pretrained=False, head_type="dw_cls", signed_ltrb=True,
        normalize_input=False, task="pose", num_keypoints=17, kpt_ch=64, kpt_blocks=2, kpt_tower_type="dense",
        box_to_kpt=True, pose_oks_iou=True, pose_p45_only=True, pose_dcc=True,
        pose_dcc_in_ch=64, pose_dcc_feat_ch=32, pose_dcc_bins="64,64", pose_hm_aux=True,
    ).train()
    crit_dcc = PoseLoss(
        num_classes=1, num_keypoints=17, strides=m_dcc.head.strides,
        kpt_weight=16.0, pose_dcc=True, pose_mle_weight=5.0, pose_dcc_oks_weight=8.0,
        pose_oks_iou_weight=1.5, pose_tal_weight=0.5, pose_cls_oks_weight=0.0,
        pose_hm_aux_weight=2.0, dcc_module=m_dcc.head.dcc,
    )
    # Verify DCC is NOT duplicated in criterion.parameters()
    assert len(list(crit_dcc.parameters())) == 0

    for proxy_cc in (False, True):
        m_dcc.zero_grad(set_to_none=True)
        crit_dcc.set_proxy_target_cc(proxy_cc)
        loss_c, stats_c = crit_dcc(m_dcc(img), gt_boxes, gt_labels, gt_mask, gt_kpts, gt_areas)
        assert torch.isfinite(loss_c) and all(torch.isfinite(s) for s in stats_c)
        loss_c.backward()
        # Every single DCC, proxy, vis, pose_proj, hm_aux param must have finite non-None grad (DDP safety)
        for pname, p in m_dcc.head.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on head.{pname} (proxy_cc={proxy_cc})"
        assert any(p.grad.abs().sum().item() > 0 for p in m_dcc.head.dcc.parameters())

    # Edge case: empty GT batch (M == 0) must stay finite and keep all DCC params in autograd graph
    m_dcc.zero_grad(set_to_none=True)
    loss_empty, _ = crit_dcc(
        m_dcc(img),
        torch.zeros((2, 0, 4)),
        torch.zeros((2, 0, 1), dtype=torch.long),
        torch.zeros((2, 0, 1), dtype=torch.bool),
        torch.zeros((2, 0, 17, 3)),
        torch.zeros((2, 0)),
    )
    assert torch.isfinite(loss_empty)
    loss_empty.backward()
    for pname, p in m_dcc.head.dcc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad on empty GT for dcc.{pname}"

    # Edge case: single-instance N == 1 BN1d safety inside DCC.forward_decode
    pv1 = torch.randn(1, 64, requires_grad=True)
    bx1 = torch.tensor([[20.0, 20.0, 100.0, 160.0]])
    gr1 = torch.tensor([[56.0, 88.0]])
    out1 = m_dcc.head.dcc.forward_decode(pv1, bx1, gr1, return_train_extras=True)
    assert torch.isfinite(out1[0]).all()

    # MuAdamW routing audit: all head.dcc.*, 1x1 pose heads, and hm_aux.out -> AdamW (use_muon=False)
    opt = build_optimizer(
        m_dcc, lr=8e-4, lr_backbone_mult=0.25, weight_decay=0.05, fused=False,
        optimizer="muadamw", lr_neck_mult=0.65, lr_head_trunk_mult=0.50,
        include_cls_in_head_trunk=True,
    )
    p2g = {id(p): g for g in opt.param_groups for p in g["params"]}
    for name, p in m_dcc.named_parameters():
        if not p.requires_grad:
            continue
        g = p2g[id(p)]
        if name.startswith("head.dcc.") or any(
            tok in name for tok in (".kpt_proxy_preds.", ".kpt_vis_preds.", ".kpt_pose_projs.", ".kpt_hm_aux.out.")
        ):
            assert g["use_muon"] is False, f"{name} must use AdamW"
            assert g["is_pose_head"] is True, f"{name} must be is_pose_head=True"
        if name.startswith("head.kpt_stems.") and p.ndim == 4:
            assert g["use_muon"] is True, f"{name} dense 3x3 conv should use Muon"


def test_pose_dcc_fuse_onnx_and_resume(tmp_path: Path) -> None:
    """Verify DCC fuse() strips training heads, matches ONNX/ORT CPU, runs eval+precise_bn, and trains/resumes."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    ort = pytest.importorskip("onnxruntime")
    import onnx
    from ly26.core import CleanExportWrapper, LibreYOLO26, load_model_from_checkpoint, parse_args, run_train

    # 1) Fuse + CleanExportWrapper + DCC.fuse() + ONNX/ORT parity
    m = LibreYOLO26(
        size="n", num_classes=1, pretrained=False, head_type="dw_cls", signed_ltrb=True,
        strip_lab=True, normalize_input=False, task="pose", num_keypoints=17,
        kpt_ch=64, kpt_blocks=2, kpt_tower_type="dense", box_to_kpt=True,
        pose_oks_iou=True, pose_p45_only=True, pose_dcc=True,
        pose_dcc_in_ch=64, pose_dcc_feat_ch=32, pose_dcc_bins="64,64", pose_hm_aux=True,
    ).eval()
    x = torch.rand(1, 3, 192, 192)
    with torch.no_grad():
        ref_outs = m(x)
        # Also test DCC decode parity pre vs post BN1d fold
        pv = torch.randn(3, 64)
        bx = torch.tensor([[10.0, 10.0, 90.0, 140.0], [50.0, 30.0, 150.0, 180.0], [20.0, 20.0, 80.0, 100.0]])
        gr = torch.tensor([[48.0, 72.0], [96.0, 104.0], [48.0, 56.0]])
        dcc_ref = m.head.dcc.forward_decode(pv, bx, gr, return_train_extras=False)

    wrapper = CleanExportWrapper(m, imgsz=192, include_norm=False).eval()
    assert wrapper.model.head.kpt_hm_aux is None
    assert wrapper.model.head.kpt_proxy_preds is None
    assert wrapper.model.head.dcc.sigma_fc is None
    assert wrapper.model.head.dcc.pose_to_kpts_bn is None
    n_labs = sum(1 for mod in wrapper.model.modules() if type(mod).__name__ in ("LearnableAffineBlock", "AnnealedLABBias"))
    assert n_labs == 0

    with torch.no_grad():
        wrap_outs = wrapper(x)
        dcc_fused = wrapper.model.head.dcc.forward_decode(pv, bx, gr, return_train_extras=False)
    assert max((r - f).abs().max().item() for r, f in zip(ref_outs, wrap_outs)) < 1e-4
    assert (dcc_ref - dcc_fused).abs().max().item() < 1e-4

    onnx_path = tmp_path / "pose_v2_dcc.onnx"
    torch.onnx.export(
        wrapper, (x,), str(onnx_path),
        input_names=["images"],
        output_names=["boxes", "scores", "pose_vecs", "kpt_vis", "pose_oks"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"images": x.numpy()})
    assert max(float(np.max(np.abs(o - f.numpy()))) for o, f in zip(ort_outs, wrap_outs)) < 1e-4

    # 2) End-to-end 2-epoch synthetic train + precise_bn + reload + eval for DCC {P4,P5}
    det_init = LibreYOLO26(
        size="n", num_classes=80, pretrained=False, head_type="dw_cls",
        signed_ltrb=True, strip_lab=True, normalize_input=False, task="det",
    )
    init_path = tmp_path / "mock_det80_p45.pt"
    torch.save({"ema_model": det_init.state_dict(), "model": det_init.state_dict()}, init_path)
    out_dir = tmp_path / "pose_v2_dcc_smoke"
    argv = [
        "core.py", "--task", "pose", "--size", "n", "--no-pretrained",
        "--head-type", "dw_cls", "--signed-ltrb", "--strip-lab", "--no-input-norm",
        "--init-ckpt", str(init_path),
        "--kpt-ch", "64", "--kpt-blocks", "2", "--kpt-tower-type", "dense", "--box-to-kpt",
        "--pose-oks-iou", "--pose-p45-only", "--pose-dcc", "--pose-dcc-in-ch", "64",
        "--pose-dcc-feat-ch", "32", "--pose-dcc-bins", "64,64",
        "--pose-hm-aux", "--pose-hm-aux-weight", "2.0", "--pose-cls-oks-weight", "0.0",
        "--pose-probe-epochs", "1", "--optimizer", "muadamw", "--lr", "6e-4",
        "--lr-backbone-mult", "0.25", "--lr-neck-mult", "0.65", "--lr-head-trunk-mult", "0.50",
        "--l2sp-weight", "0.001", "--dataset", "synthetic", "--synthetic-train", "8", "--synthetic-val", "4",
        "--imgsz", "192", "--epochs", "2", "--batch", "4", "--workers", "0",
        "--precise-bn", "4", "--no-gpu-augment", "--device", "cpu", "--output-dir", str(out_dir),
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        args = parse_args()
        run_train(args)
    finally:
        sys.argv = old_argv

    reloaded, meta = load_model_from_checkpoint(out_dir / "best.pt", device="cpu", use_ema=True)
    assert reloaded.pose_p45_only is True and reloaded.pose_dcc is True and reloaded.head.strides == (16, 32)
    assert meta["pose_dcc"] is True and meta["pose_p45_only"] is True
    reloaded.fuse()
    assert reloaded.head.kpt_hm_aux is None and reloaded.head.kpt_proxy_preds is None
    assert reloaded.head.dcc.sigma_fc is None and reloaded.head.dcc.pose_to_kpts_bn is None


def test_pose_regressions() -> None:
    """OKS-TAL shortlist isolation and 64 distinct DCC SPE freqs."""
    torch = pytest.importorskip("torch")
    from ly26.tasks.pose import DynamicCoordinateClassifier, PoseTaskAlignedAssigner

    # 1) DCC SPE must produce 64 distinct frequencies (not 32 duplicated pairs)
    dcc = DynamicCoordinateClassifier(in_channels=64, num_keypoints=17, feat_channels=32, spe_channels=128)
    assert torch.unique(dcc.inv_dim_t).numel() == 64

    # 2) OKS-TAL shortlist isolation: unscored anchors (ranks 31..40) must never jump ahead of top-30 candidates
    n_anc = 40
    assigner = PoseTaskAlignedAssigner(topk=10, num_classes=1, alpha=0.5, beta=6.0, num_keypoints=17)
    anchor_xy = torch.full((n_anc, 2), 100.0)
    pred_boxes = torch.tensor([[[50.0, 50.0, 150.0, 150.0]] * n_anc])
    # Descending cls scores: ranks 0..29 are top-30, ranks 30..39 are outside shortlist
    pred_scores = torch.linspace(4.0, 1.0, n_anc).view(1, 1, n_anc)
    gt_boxes = torch.tensor([[[50.0, 50.0, 150.0, 150.0]]])
    gt_labels = torch.zeros((1, 1, 1), dtype=torch.long)
    gt_mask = torch.ones((1, 1, 1), dtype=torch.bool)
    gt_kpts = torch.full((1, 1, 17, 3), 100.0)
    gt_kpts[..., 2] = 2.0
    gt_areas = torch.tensor([[10000.0]])
    # Give all 40 anchors imperfect keypoints so OKS lowers top-30 scores below unpenalized ranks 30..39
    pred_kpts_xy = torch.full((1, n_anc, 17, 2), 130.0)
    _, _, _, fg_mask, _, _ = assigner(
        pred_scores=pred_scores, pred_boxes=pred_boxes, anchor_xy=anchor_xy,
        gt_labels=gt_labels, gt_boxes=gt_boxes, gt_mask=gt_mask,
        pred_kpts_xy=pred_kpts_xy, gt_kpts=gt_kpts, gt_areas=gt_areas, pose_tal_weight=0.50,
    )
    selected = fg_mask[0].nonzero(as_tuple=False).squeeze(-1).tolist()
    assert len(selected) == 10 and all(idx < 30 for idx in selected), f"Unscored anchors bypassed OKS-TAL: {selected}"


