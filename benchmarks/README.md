# Benchmarks

Scripts, raw results and charts behind the LibreYOLO26 numbers.

| File | |
|:--|:--|
| [`results.json`](results.json) | All results, with their sources |
| [`records/`](records/) | Raw output of every run, with the checksum of the released file |
| [`accuracy.py`](accuracy.py) | COCO accuracy of LibreYOLO26 |
| [`accuracy_obb.py`](accuracy_obb.py) | DOTA accuracy of the oriented box models |
| [`accuracy_cls.py`](accuracy_cls.py) | ImageNet accuracy of the classification models |
| [`accuracy_onnx.py`](accuracy_onnx.py) | COCO accuracy of any other YOLO, from ONNX |
| [`export.py`](export.py) | Export LibreYOLO26 to ONNX |
| [`onnx_cost.py`](onnx_cost.py) | Parameters and FLOPs of an ONNX file |
| [`t4.py`](t4.py) | Latency on an NVIDIA T4 |
| [`update.py`](update.py) | Copy new results into `results.json` and the README tables |
| [`charts.py`](charts.py) | Draw the charts |

[DGX Spark detection measurements](SPARK.md) use a separate, unscaled GB10 protocol.

## Usage

Python 3.11 or newer, an NVIDIA GPU for accuracy, and a [Modal](https://modal.com) account for the T4.

```bash
pip install torch torchvision timm onnx onnxruntime pycocotools pyarrow huggingface_hub modal

# accuracy
python benchmarks/accuracy.py --weights weights/ --coco coco/ --out accuracy.json --only LibreYOLO26n
python benchmarks/accuracy_obb.py --weights weights/ --dota DOTAv1/ --out accuracy_obb.json --only LibreYOLO26m-obb
python benchmarks/accuracy_cls.py --weights weights/ --imagenet imagenet/ --out accuracy_cls.json --only LibreYOLO26m-cls

# parameters, FLOPs and latency
python benchmarks/export.py --out onnx weights/LibreYOLO26n.pt
python benchmarks/onnx_cost.py onnx/LibreYOLO26n.onnx
modal setup
modal run benchmarks/t4.py --onnx onnx --out t4.json
```

`t4.py` times every ONNX file in the folder and needs `yolov8m.onnx` as a reference. A few models cost cents, all 139 a bit more than 5 dollars.

## Accuracy

| Task | Data | Metric |
|:--|:--|:--|
| Detection | COCO val2017, 5,000 images, 640 px | box mAP 50:95 |
| Segmentation | COCO val2017, 5,000 images, 640 px | mask mAP 50:95 |
| Pose | COCO val2017, 5,000 images, 640 px | keypoint mAP 50:95 |
| Oriented boxes | DOTA-v1.0 val, 458 whole images, 1024 px | rotated mAP 50:95 |
| Classification | ImageNet-1K val, 50,000 images, 224 px center crop | top-1 |

COCO scores use `pycocotools` and the released weights in FP16, with confidence 0.001, NMS IoU 0.70 and one pass per image. Classification also uses the released weights in FP16. The images are the validation files of [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k).

- Segmentation, pose and oriented boxes multiply each score by a predicted quality raised to a power. The power is stored in the weights. It was chosen on the validation set, which favors LibreYOLO26 slightly.
- Segmentation keeps up to 300 detections per image. Oriented boxes keep up to 1,500, with NMS IoU 0.45.
- Ultralytics scores pose only on the 2,346 images with labelled people, which gives higher numbers. On those images LibreYOLO26 gets 57.3 to 72.7 (`acc_people_images` in `results.json`).
- The oriented box images are resized, not cut into tiles. About a quarter of our training images were whole scenes too, which may help here.

## Latency

| | |
|:--|:--|
| Hardware | NVIDIA T4 on Modal |
| Software | TensorRT 10.9.0.34, optimization level 3 |
| Settings | Batch 1, FP16 including inputs and outputs, trained weights |
| Timed | The network and box decoding, without image loading or NMS |
| Warm-up | 150 s for the card, then at least 1 s and 80 runs per model |
| Result | Median of 300 runs, averaged over two passes, the second in reverse order |

All models of a task run in one session on the same card. T4s differ by up to 15% depending on cooling, so YOLOv8m is timed again after every 15 models and all times are scaled to put it at 6.787 ms. A session where YOLOv8m drifts more than 2% is discarded. Because of the scaling, compare these times with each other and not with other tables.

LibreYOLO26 and YOLO26 are timed without the NMS they need by default. YOLO26 also has a mode without NMS, slightly less accurate according to its authors, and YOLOv10 never needs it. Pose includes decoding the keypoints of 20 people.

Raw data: `t4.json` for detection, segmentation and pose, `t4_cls.json` for classification, `t4_obb.json` for oriented boxes.

## Parameters and FLOPs

Both are counted on the exported model, after batch normalization and parallel branches are merged.

FLOPs are 2 x multiply-adds, the same as the GFLOPs in most YOLO papers. Only convolutions and linear layers count. Attention products add 0.05 to 0.30 G and are printed separately by `onnx_cost.py`.

## Fine-tuning

[RF100-VL](https://rf100-vl.org) is a set of 100 datasets, each with its own training, validation and test images. The score is the mean of the 100 test scores.

| | |
|:--|:--|
| Start | Released COCO weights with a new class layer |
| Training | 100 epochs, batch 16, 640 px, same settings for every dataset and size |
| Checkpoint | Best epoch on the validation images |
| Scoring | mAP 50:95, 500 detections per image, confidence 0.001, NMS IoU 0.65 |

Settings and the score of every dataset are in `records/rf100vl.json`. The training script is not in this repository.

The YOLO26 and YOLO11 scores are published by Roboflow in [RF-DETR](https://github.com/roboflow/rf-detr) and use other training settings, so small differences mean little.

## Other models

Accuracy, parameters and FLOPs are the published ones, with the source in `results.json`. There are two exceptions. YOLO-NAS parameters and FLOPs are our own count, and the oriented box models were scored by us with Ultralytics 8.4.254 on the same 458 images, in FP32 with NMS IoU 0.45 (`records/accuracy_obb_others.json`). All latencies are measured by us. Our own count of parameters and FLOPs for every model is in `records/cost.json`.

They were exported with opset 17 and a fixed input size, without simplification:

| Model | Export |
|:--|:--|
| YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO26 | `yolo export model=yolov8m.pt format=onnx opset=17 simplify=False`, Ultralytics 8.4.254 |
| YOLOv12 | [sunsmarterjie/yolov12](https://github.com/sunsmarterjie/yolov12), commits `64d5ffc` (detection, turbo), `97a5f2c` (segmentation), `726014c` (classification) |
| YOLOv13 | [iMoonLab/yolov13](https://github.com/iMoonLab/yolov13) |
| YOLO-NAS | [`export_yolonas_refs.py`](export_yolonas_refs.py), all blocks merged |

## Training data

The COCO models are pretrained on ImageNet and Objects365. YOLO26 and YOLO-NAS use Objects365 too. The oriented box models are trained on DOTA.
