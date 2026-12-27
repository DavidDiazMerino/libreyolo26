"""Export released LibreYOLO26 weights to the ONNX files that t4.py times.

    python benchmarks/export.py --out onnx LibreYOLO26n.pt LibreYOLO26n-seg.pt LibreYOLO26n-cls.pt

The graph holds the whole model with its layers merged, and the box decoding. NMS is not part of it.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _load as build
import torch


def load(file):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    if ck["task"] != "classify":
        from ly26.core import CleanExportWrapper
        return CleanExportWrapper(build.load(ck["arch"], ck["model"]), imgsz=ck["imgsz"]).eval(), ck["imgsz"]
    from ly26.tasks.cls import build_cls_model
    arch = {k: v for k, v in ck["arch"].items() if k in ("head_dim", "fast_stem", "fast_stem_mid_ch", "backbone_trim_s2", "strip_lab")}
    model = build_cls_model(ck["size"], pretrained=False, backbone_name=ck["arch"]["backbone"], **arch).eval()
    is_fused = bool(ck["arch"].get("fused", False)) or not any(k.endswith(".running_mean") for k in ck["model"])
    if is_fused:
        model.fuse()
        model.load_state_dict(ck["model"], strict=True)
    else:
        model.load_state_dict(ck["model"], strict=True)
        model.fuse()
    return model.eval(), ck["imgsz"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("onnx"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.weights:
        model, size = load(f)
        x = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(7))
        torch.onnx.export(model, x, str(a.out / f"{f.stem}.onnx"), opset_version=17, input_names=["images"],
                          do_constant_folding=True, dynamo=False)
        print(a.out / f"{f.stem}.onnx", flush=True)
