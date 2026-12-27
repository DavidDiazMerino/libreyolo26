"""Task registry for LibreYOLO26 (det, seg, pose, obb, cls)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class TaskSpec:
    name: str
    suffix: str
    primary_metric: str
    configs_dir: str


TASK_REGISTRY: Dict[str, TaskSpec] = {
    "det": TaskSpec(
        name="det",
        suffix="",
        primary_metric="mAP50_95",
        configs_dir="configs/det",
    ),
    "seg": TaskSpec(
        name="seg",
        suffix="-seg",
        primary_metric="mask_mAP50_95",
        configs_dir="configs/seg",
    ),
    "pose": TaskSpec(
        name="pose",
        suffix="-pose",
        primary_metric="kpt_mAP50_95",
        configs_dir="configs/pose",
    ),
    "obb": TaskSpec(
        name="obb",
        suffix="-obb",
        primary_metric="mAP50_95",
        configs_dir="configs/obb",
    ),
    "cls": TaskSpec(
        name="cls",
        suffix="-cls",
        primary_metric="top1",
        configs_dir="configs/cls",
    ),
}


def get_task(name: str) -> TaskSpec:
    key = name.strip().lower()
    if key not in TASK_REGISTRY:
        raise KeyError(f"Unknown task {name!r}; registered tasks: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[key]
