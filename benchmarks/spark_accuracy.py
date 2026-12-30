"""Check the exact batch-one engines from spark.py on COCO val2017."""
import argparse
import json
import os
from pathlib import Path

os.environ["LY26_DISABLE_FASTER_COCO_EVAL"] = "1"

import _load  # adds the same project sources to sys.path as accuracy.py
from ly26 import core
from spark import LOG, NAMES, bind, sha, torch, trt


class Detector(torch.nn.Module):
    """Serve the existing COCO evaluator without changing its postprocessing."""

    def __init__(self, path):
        super().__init__()
        self.runtime = trt.Runtime(LOG)
        self.engine, self.context, self.io = bind(self.runtime, path)
        self.outputs = sorted((t for k, t in self.io.items() if k != "images"), key=lambda t: t.size(-1))
        if [tuple(t.shape) for t in self.outputs] != [(1, 8400, 4), (1, 8400, 80)]:
            raise ValueError(f"{path}: unexpected detection outputs")

    def forward(self, images):
        boxes, scores = [t.new_empty((len(images), *t.shape[1:])) for t in self.outputs]
        stream = torch.cuda.current_stream()
        for i in range(len(images)):
            self.io["images"].copy_(images[i:i + 1])
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed")
            boxes[i].copy_(self.outputs[0][0])
            scores[i].copy_(self.outputs[1][0])
        if not (torch.isfinite(boxes).all() and torch.isfinite(scores).all()):
            raise ValueError("Non-finite predictions")
        return boxes, scores


def score(path, coco):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["engine_sha256"] != sha(path):
        raise ValueError(f"Engine digest mismatch for {path}")
    ann = coco / "annotations/instances_val2017.json"
    data = core.COCODetDataset(coco / "images/val2017", ann, imgsz=640, augment=False,
                               mosaic_prob=0.0, mixup_prob=0.0, gpu_augment=False, hwc_output=True)
    if len(data) != 5000:
        raise ValueError("Expected 5,000 val2017 images")
    loader = torch.utils.data.DataLoader(data, batch_size=16, num_workers=2, pin_memory=True,
                                         collate_fn=core.collate_det_batch)
    metrics = core.evaluate_model(Detector(path), loader, torch.device("cuda"), torch.float16,
                                  coco_ann_json=ann, conf_thresh=0.001, iou_thresh=0.70, channels_last=True)
    summary = {k: round(v * 100, 3) for k, v in metrics.items() if isinstance(v, float)}
    return {**meta, "all": {"images": len(data), **summary}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--only", choices=NAMES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    results = {}
    for name in [args.only] if args.only else NAMES:
        with torch.cuda.stream(torch.cuda.Stream()):
            results[name] = score(args.engines / (name + ".engine"), args.coco)
        args.out.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
        print(name, results[name], flush=True)
