"""Score the released DOTA-v1.0 OBB weights: all 458 val images, untiled, 1024 px, merged weights, FP16.

    python benchmarks/accuracy_obb.py --weights <dir with the .pt files> --dota <DOTAv1 dir> --out accuracy_obb.json [--only LibreYOLO26m-obb]
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _load as build
import torch
from torch.utils.data import DataLoader


def score(file, dota):
    from ly26.tasks.obb import YOLOOBBDataset, collate_obb_batch, evaluate_obb_model

    ck = torch.load(file, map_location="cpu", weights_only=True)
    data = YOLOOBBDataset(dota / "images/val", dota / "labels/val", imgsz=ck["imgsz"], augment=False, hwc_output=True)
    loader = DataLoader(data, batch_size=8, num_workers=0, collate_fn=collate_obb_batch)
    model = build.load(ck["arch"], ck["model"])
    model.fuse()
    model = model.cuda()
    r = evaluate_obb_model(
        model,
        loader,
        torch.device("cuda"),
        torch.float16,
        conf_thresh=0.001,
        iou_thresh=ck["nms_iou"],
        max_det=1500,
        obb_iou_alpha=ck.get("obb_iou_alpha", 0.0),
    )
    return {"images": len(data), **{k: round(v * 100, 3) for k, v in r.items() if isinstance(v, float)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--dota", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    files = {f.stem: f for f in a.weights.rglob("LibreYOLO26*-obb.pt")}
    done = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    for name in a.only.split(",") if a.only else sorted(files):
        t = time.time()
        done[name] = {"sha256": hashlib.sha256(files[name].read_bytes()).hexdigest(), "all": score(files[name], a.dota)}
        a.out.write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(name, done[name], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
