"""Score any YOLO on COCO with the code that scores LibreYOLO26, so that every family is measured the same way.

    pip install onnxruntime-gpu
    python benchmarks/accuracy_onnx.py --coco <coco dir> --out accuracy_onnx.json yolov8n.onnx yolo26n-seg.onnx

Reads detection and segmentation models exported to ONNX with a 640 x 640 input and batch 1. Two output layouts work:
4 + classes (+ 32) rows for every box, and lists of finished boxes from models without NMS. Those skip our NMS too.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ["LY26_DISABLE_FASTER_COCO_EVAL"] = "1"  # use pycocotools
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

CLASSES = 80


class Onnx(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.net = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        shapes = [o.shape for o in self.net.get_outputs()]
        self.task, self.num_masks = ("seg", 32) if len(shapes) == 2 else ("det", 0)
        self.finished = shapes[0][-1] == 6 + self.num_masks

    def forward(self, images):
        out, *protos = [torch.from_numpy(o) for o in self.net.run(None, {self.input: images.float().cpu().numpy()})]
        if self.finished:  # x1, y1, x2, y2, score, class
            boxes, masks = out[..., :4], out[..., 6:]
            scores = torch.zeros(*out.shape[:2], CLASSES).scatter_(2, out[..., 5:6].long(), out[..., 4:5])
        else:  # center x, center y, width, height, one score per class
            out = out.transpose(1, 2)
            center, half = out[..., :2], out[..., 2:4] / 2
            boxes, scores, masks = torch.cat([center - half, center + half], -1), out[..., 4:4 + CLASSES], out[..., 4 + CLASSES:]
        out = (boxes, scores, masks, *protos) if self.num_masks else (boxes, scores)
        return tuple(t.to(images.device) for t in out)


def score(file, coco):
    from ly26 import core
    ann = coco / "annotations/instances_val2017.json"
    data = core.COCODetDataset(coco / "images/val2017", ann, imgsz=640, augment=False, mosaic_prob=0.0, mixup_prob=0.0,
                               gpu_augment=False, hwc_output=True)
    loader = DataLoader(data, batch_size=1, num_workers=4, collate_fn=core.collate_det_batch)
    model = Onnx(file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = core.evaluate_model(model, loader, device, None, coco_ann_json=ann, conf_thresh=0.001,
                            iou_thresh=1.0 if model.finished else 0.70, mask_iou_alpha=0.0)
    return {"images": len(data), **{k: round(v * 100, 3) for k, v in r.items() if isinstance(v, float)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    done = json.loads(a.out.read_text()) if a.out.exists() else {}
    for f in a.files:
        t = time.time()
        done[f.stem] = {"onnx_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "all": score(f, a.coco)}
        a.out.write_text(json.dumps(done, indent=1))
        print(f.stem, done[f.stem]["all"], f"{time.time() - t:.0f} s", flush=True)
