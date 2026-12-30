# LibreYOLO26 detection on NVIDIA DGX Spark

These measurements keep the GB10 separate from the [T4 tables](README.md).
They cover the five released COCO detectors. Accuracy and latency are measured separately.

* **Accuracy** uses all 5,000 COCO val2017 images. The standard PyTorch FP16
  run uses `accuracy.py`. A second evaluation uses the exact TensorRT engines
  timed below. Both use the same project loader, confidence threshold 0.001,
  NMS IoU 0.70 and pycocotools. The loader groups 16 images for efficiency,
  but the engine sees one image at a time.
* **Latency** uses CUDA events around a single TensorRT enqueue, batch 1,
  fixed 640 × 640 input, merged layers and box decoding. Synthetic inputs
  and output buffers are already on the GPU. Loading, image preprocessing,
  host transfers and NMS are excluded. This is not application throughput.

## Reproduction

Use an idle GB10 with the project's benchmark dependencies and TensorRT 11.1
for CUDA 13. Download the five detection checkpoints from the LibreYOLO
Hugging Face organization into `weights/`. Check their SHA-256 digests
against [the accuracy records](records/accuracy.json). Start in the repo root.
The COCO directory must contain `annotations/instances_val2017.json` and
`images/val2017/`. Use fresh output directories for each build.

```bash
for size in n s m l xl; do
  python benchmarks/accuracy.py --coco coco --weights weights \
    --only "LibreYOLO26${size}" --out gb10-coco.json
done
python benchmarks/export.py --fp16 --out onnx weights/LibreYOLO26{n,s,m,l,xl}.pt
for size in n s m l xl; do
  python benchmarks/spark.py --onnx onnx --engines engines --build "LibreYOLO26${size}"
done
python benchmarks/spark.py --onnx onnx --engines engines --out gb10.json
python benchmarks/spark_accuracy.py --coco coco --engines engines --out gb10-trt-coco.json
```

The builder uses optimization level 3, 2 GiB workspace and a strongly typed
FP16 ONNX graph. FP16 is applied after fusing the exported model.
The optional export flag leaves the default export unchanged. Builds share a local timing cache. Only load engines built
locally from trusted sources.

The session warms the GPU for 150 seconds on LibreYOLO26m. It measures models
in ascending and then descending size order. Each measurement warms up for
at least 80 iterations and one second, samples the GPU state, runs another
20 iterations, then times 300 synchronized calls on the same CUDA stream.
The reported value is the mean of the two per-pass medians. Each pass also
records its p95 and all individual times.

Three additional runs of LibreYOLO26m bracket the two passes. Reject a session
if the range of those medians divided by their mean exceeds 2%. Rejected
runs still produce a JSON file with `ok: false` and a nonzero exit status.
These are raw device times. No cross-device multiplier or T4 reference
latency is applied. Clocks, cooling and desktop activity can affect results.

## Measured results

DGX Spark, NVIDIA GB10, driver 580.196.07, PyTorch 2.14.0+cu130, CUDA 13.0,
TensorRT 11.1.0.106, torchvision 0.29.0+cu130, timm 1.0.32, ONNX 1.19.1,
NumPy 2.5.2, pycocotools 2.0.11, Python 3.12.3, Linux aarch64. The display
session remained active. GPU clocks were not locked for this experiment.

| Model | PyTorch AP | TensorRT AP | Pass 1 (ms) | Pass 2 (ms) | Mean of medians (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n | 41.787 | 41.766 | 1.0068 | 1.0148 | 1.0108 |
| LibreYOLO26s | 50.698 | 50.743 | 2.0007 | 2.0045 | 2.0026 |
| LibreYOLO26m | 52.384 | 52.378 | 2.3692 | 2.3738 | 2.3715 |
| LibreYOLO26l | 55.976 | 55.909 | 3.3298 | 3.2968 | 3.3133 |
| LibreYOLO26xl | 57.727 | 57.724 | 5.3405 | 5.2899 | 5.3152 |

AP is the COCO box mAP at IoU 0.50 to 0.95 on a 0–100 scale. The largest
absolute change between the two evaluators was 0.067 AP points. The PyTorch
run was within 0.014 points of [the published results](records/accuracy.json).
The range of the three reference medians was 0.930% of
their mean. The largest relative gap between the two passes for a detector
was 1.00%. This is one accepted session on one device.

* [TensorRT scores and engine digests](records/spark_trt_coco.json)
* [PyTorch scores and checkpoint digests](records/spark_coco.json)
* [Raw CUDA timings, GPU state and ONNX/engine digests](records/spark.json)
