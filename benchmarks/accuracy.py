"""Score the released COCO weights: all 5,000 val2017 images, merged weights, FP16, pycocotools.

    python benchmarks/accuracy.py --weights <dir with the .pt files> --coco <coco dir> --out accuracy.json [--only LibreYOLO26n]

Pose is scored twice: on all 5,000 images, and on the 2,346 with labelled people that other YOLO families use.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ["LY26_DISABLE_FASTER_COCO_EVAL"] = "1"  # use pycocotools
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _load as build
import torch
from torch.utils.data import DataLoader, Subset


def score(file, coco, people_only=False):
    from ly26 import core
    from ly26.tasks.pose import COCOPoseDataset, collate_pose_batch
    ck = torch.load(file, map_location="cpu", weights_only=True)
    pose = ck["task"] == "pose"
    ann = coco / "annotations" / ("person_keypoints_val2017.json" if pose else "instances_val2017.json")
    kw = dict(imgsz=640, augment=False, mosaic_prob=0.0, mixup_prob=0.0, gpu_augment=False, hwc_output=True)
    if pose:
        data = COCOPoseDataset(coco / "images/val2017", ann, filter_empty=False, **kw)
    else:
        data = core.COCODetDataset(coco / "images/val2017", ann, **kw)
    if people_only:
        labelled = {a["image_id"] for a in json.loads(ann.read_text())["annotations"] if a["num_keypoints"] > 0}
        data = Subset(data, [i for i, img in enumerate(data.sample_ids) if int(img) in labelled])
    loader = DataLoader(data, batch_size=16, num_workers=2, pin_memory=True,
                        collate_fn=collate_pose_batch if pose else core.collate_det_batch)
    model = build.load(ck["arch"], ck["model"])
    model.fuse()
    model = model.cuda().to(memory_format=torch.channels_last)
    r = core.evaluate_model(model, loader, torch.device("cuda"), torch.float16, coco_ann_json=ann, conf_thresh=0.001,
                            iou_thresh=ck["nms_iou"], channels_last=True, mask_iou_alpha=ck.get("mask_iou_alpha", 0.0),
                            pose_oks_alpha=ck.get("pose_oks_alpha", 0.0))
    return {"images": len(data), **{k: round(v * 100, 3) for k, v in r.items() if isinstance(v, float)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    files = {f.stem: f for f in a.weights.rglob("LibreYOLO26*.pt") if "-obj365" not in f.stem and "-cls" not in f.stem and "-obb" not in f.stem}
    done = json.loads(a.out.read_text()) if a.out.exists() else {}
    for name in a.only.split(",") if a.only else sorted(files):
        t = time.time()
        done[name] = {"sha256": hashlib.sha256(files[name].read_bytes()).hexdigest(), "all": score(files[name], a.coco)}
        if name.endswith("-pose"):
            done[name]["people"] = score(files[name], a.coco, people_only=True)
        a.out.write_text(json.dumps(done, indent=1))
        print(name, done[name], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
