"""Score the released classification weights: all 50,000 ImageNet-1K val images, 224 px center crop, merged weights, FP16.

    python benchmarks/accuracy_cls.py --weights <dir with the .pt files> --imagenet <dir with the .parquet files> --out accuracy_cls.json [--only LibreYOLO26m-cls]

The images are the files data/validation-*.parquet of ILSVRC/imagenet-1k on Hugging Face. Reading them needs pyarrow.
"""
import argparse, hashlib, json, sys, time
from multiprocessing.pool import ThreadPool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export
import pyarrow.parquet as pq
import torch
from PIL import Image


def batches(imagenet, size):
    from ly26.tasks.train_cls import _decode_jpeg_rgb, build_cpu_transforms

    transform = build_cpu_transforms(size, is_train=False)
    with ThreadPool(8) as pool:
        for file in sorted(imagenet.rglob("validation-*.parquet")):
            for rows in pq.ParquetFile(file).iter_batches(128, columns=["image", "label"]):
                raw = [image["bytes"] for image in rows["image"].to_pylist()]
                images = pool.map(lambda b: transform(Image.fromarray(_decode_jpeg_rgb(b))), raw)
                yield torch.stack(images), torch.tensor(rows["label"].to_pylist())


@torch.no_grad()
def score(file, imagenet, dtype=torch.float16):
    from ly26.tasks.train_cls import GPUBatchAugment

    model, size = export.load(file)
    model = model.cuda().to(memory_format=torch.channels_last)
    normalize = GPUBatchAugment(num_classes=1000, device=torch.device("cuda")).normalize
    n = top1 = top5 = 0
    for images, labels in batches(imagenet, size):
        x = normalize(images.cuda()).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(x)
        hit = logits.float().topk(5).indices == labels.cuda()[:, None]
        n += len(labels)
        top1 += int(hit[:, 0].sum())
        top5 += int(hit.sum())
    return {"images": n, "top1": round(top1 / n * 100, 3), "top5": round(top5 / n * 100, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imagenet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    files = {f.stem: f for f in a.weights.rglob("LibreYOLO26*-cls.pt")}
    done = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    for name in a.only.split(",") if a.only else sorted(files):
        t = time.time()
        done[name] = {"sha256": hashlib.sha256(files[name].read_bytes()).hexdigest(), "all": score(files[name], a.imagenet)}
        a.out.write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(name, done[name], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
