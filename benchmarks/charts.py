"""Draw every chart in the README from results.json.

    python benchmarks/charts.py

Needs Google Chrome (headless) and opencv-python. Writes assets/readme/chart-*.png.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "assets/readme"
FONTS = ROOT / "assets/source/fonts"
CHROME = os.environ.get("CHROME") or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
SCALE = 3

INK, MUTED, LINE, GRID, ACCENT = "#1e293b", "#64748b", "#e2e8f0", "#eef2f6", "#0891b2"


def uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def css() -> str:
    faces = [("Inter", 400, "Inter-Regular"), ("Inter", 600, "Inter-SemiBold-latin"),
             ("Outfit", "100 900", "Outfit-latin"),
             ("JetBrains Mono", 400, "JetBrainsMono-Regular-latin"), ("JetBrains Mono", 600, "JetBrainsMono-SemiBold-latin")]
    rules = "".join(
        f'@font-face{{font-family:"{f}";font-weight:{w};src:url({uri(FONTS / (n + ".woff2"), "font/woff2")}) format("woff2")}}'
        for f, w, n in faces)
    return rules + '*{box-sizing:border-box;margin:0}body{background:transparent;font-family:"Inter";-webkit-font-smoothing:antialiased}'


def shoot(name: str, body: str, w: int, h: int) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        page = Path(t) / "p.html"
        page.write_text(f'<!doctype html><meta charset="utf-8"><style>{css()}</style>{body}', encoding="utf-8")
        out = Path(t) / "o.png"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={t}/prof",
                        "--default-background-color=00000000", f"--force-device-scale-factor={SCALE}",
                        f"--window-size={max(w, 500)},{h + 120}", "--virtual-time-budget=1500",
                        f"--screenshot={out}", page.as_uri()], check=True, capture_output=True, timeout=60)
        im = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[: h * SCALE, : w * SCALE]
        opts = [cv2.IMWRITE_WEBP_QUALITY, 90] if name.endswith(".webp") else [cv2.IMWRITE_PNG_COMPRESSION, 9]
        cv2.imwrite(str(OUT / name), im, opts)


DATA = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
OURS = "LibreYOLO26"
COLOR = {"YOLO26": "#475569", "YOLO11": "#94a3b8", "YOLOv8": "#c3cedb", "YOLOv9": "#d9a05b", "YOLOv10": "#a394d6",
         "YOLOv12": "#5fb8a5", "YOLOv13": "#dc8fa5", "YOLO-NAS": "#93b48b", OURS: ACCENT}
AXIS = {"t4": "T4 latency (ms)", "params": "Parameters (M)", "flops": "FLOPs (G)"}
ORDER = [OURS, "YOLO26", "YOLOv13", "YOLOv12", "YOLO11", "YOLOv10", "YOLOv9", "YOLOv8", "YOLO-NAS"]


def keys(fams: list) -> str:
    return "".join(
        f'<span style="display:flex;align-items:center;gap:6px;color:{INK if f == OURS else MUTED};font-weight:{600 if f == OURS else 400}">'
        f'<svg width="16" height="10"><path d="M1.5 5h13" stroke="{COLOR[f]}" stroke-width="{3 if f == OURS else 2.2}" stroke-linecap="round"/>'
        f'<circle cx="8" cy="5" r="{4 if f == OURS else 3.4}" fill="{COLOR[f]}"/></svg>{f}</span>' for f in fams)


def plot(task: str, title: str, data: str, metric: str, w: int, h: int, x: tuple, y: tuple, big: bool = False,
         by: str = "t4", legend: bool = True) -> str:
    """One panel of accuracy against latency, parameters or FLOPs, with a legend row. Families are listed as in ORDER, sizes are named on our line only."""
    (xmax, xstep), (lo, hi, ystep) = x, y
    left, right, top, bot = 68, w - 26, 92 if big else 84 if legend else 62, h - 58
    fx = lambda v: left + v / xmax * (right - left)
    fy = lambda v: bot - (v - lo) / (hi - lo) * (bot - top)
    s = [f'<text x="22" y="{32 if big else 30}" font-size="{19 if big else 16}" font-weight="600" fill="{INK}">{title}</text>',
         f'<text x="{w - 22}" y="{32 if big else 30}" font-size="12" text-anchor="end" fill="{MUTED}">{data}</text>',
         f'<text x="{(left + right) / 2}" y="{h - 16}" font-size="12.5" font-weight="500" text-anchor="middle" fill="{INK}">{AXIS[by]}</text>',
         f'<text transform="translate(26 {(top + bot) / 2}) rotate(-90)" font-size="12.5" font-weight="500" text-anchor="middle" fill="{INK}">{metric}</text>']
    fams = [f for f in ORDER if f in DATA[task] and any(m[by] for m in DATA[task][f]["models"])]
    if legend:
        s.append(f'<foreignObject x="21" y="{44 if big else 41}" width="{w - 40}" height="22"><div xmlns="http://www.w3.org/1999/xhtml" '
                 f'style="display:flex;gap:{20 if big else 13}px;font:400 {13 if big else 11.5}px/20px Inter;white-space:nowrap">{keys(fams)}</div></foreignObject>')
    for v in range(-(-lo // ystep) * ystep, hi + 1, ystep):
        s.append(f'<path d="M{left} {fy(v):.1f}H{right}" stroke="{GRID}" shape-rendering="crispEdges"/>'
                 f'<text x="{left - 9}" y="{fy(v) + 4:.1f}" font-size="11.5" text-anchor="end" fill="{MUTED}">{v}</text>')
    s.append(f'<path d="M{left} {bot}H{right}" stroke="#cbd5e1" shape-rendering="crispEdges"/>')
    for i in range(int(xmax / xstep + 1e-6) + 1):
        v = i * xstep
        s.append(f'<text x="{fx(v):.1f}" y="{bot + 19}" font-size="11.5" text-anchor="{"end" if v == xmax else "middle"}" fill="{MUTED}">{v:g}</text>')
    for f in reversed(fams):
        ours, col = f == OURS, COLOR[f]
        M = [m for m in DATA[task][f]["models"] if m[by] is not None]
        P = [(fx(m[by]), fy(m["acc"]), m["size"]) for m in M if m["acc"] is not None]
        for m in M:
            if m["acc"] is None:  # timed, accuracy still to come
                a = fx(m[by])
                s.append(f'<path d="M{a:.1f} {top}V{bot}" stroke="{col}" stroke-width="1.6" stroke-dasharray="3 4"/>'
                         f'<text x="{a + 8:.1f}" y="{bot - 12}" font-size="12" font-weight="600" fill="{INK}">{m["size"]} <tspan font-weight="400" fill="{MUTED}">in training</tspan></text>')
        if P:
            s.append(f'<path d="M{"L".join(f"{a:.1f} {b:.1f}" for a, b, _ in P)}" fill="none" stroke="{col}" stroke-width="{2.8 if ours else 1.8}" stroke-linejoin="round" stroke-linecap="round"/>')
        for a, b, n in P:
            s.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{5 if ours else 3.2}" fill="{col}" stroke="#fff" stroke-width="{2 if ours else 1}"/>')
            if ours:
                s.append(f'<text x="{a - 8:.1f}" y="{b - 9:.1f}" font-size="13" font-weight="600" text-anchor="middle" fill="{INK}">{n}</text>')
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Inter" style="display:block;background:#fff;border:1px solid {LINE};border-radius:16px">'
            f'{"".join(s)}</svg>')


# Title, data, accuracy metric, accuracy axis (min, max, step), then (max, step) of each cost axis.
TASKS = {
    "det": ("Detection", "COCO val2017", "mAP 50:95", (36, 60, 4), {"t4": (27.5, 5), "params": (72, 10), "flops": (270, 50)}),
    "seg": ("Segmentation", "COCO val2017", "mask mAP 50:95", (28, 52, 4), {"t4": (26.5, 5), "params": (76, 10), "flops": (365, 50)}),
    "pose": ("Pose", "COCO val2017", "keypoint mAP 50:95", (48, 76, 4), {"t4": (21, 5), "params": (74, 10), "flops": (275, 50)}),
    "obb": ("Oriented boxes", "DOTA-v1.0 val", "rotated mAP 50:95", (28, 48, 4), {"t4": (42, 10), "params": (73, 10), "flops": (745, 100)}),
    "cls": ("Classification", "ImageNet-1K val", "top-1 accuracy (%)", (68, 86, 3), {"t4": (3.2, 1), "params": (60, 10), "flops": (20, 5)}),
}
GAP = 16


def row(cells: list) -> str:
    return f'<div style="width:1000px;display:flex;gap:{GAP}px;margin-bottom:{GAP}px">{"".join(cells)}</div>'


def overview() -> None:
    """Accuracy against T4 latency for the five tasks: two panels, then three, under one shared legend."""
    def panel(task: str, w: int, h: int) -> str:
        title, data, metric, acc, cost = TASKS[task]
        return plot(task, title, data, metric, w, h, cost["t4"], acc, legend=False)

    head = (f'<div style="width:1000px;height:76px;margin-bottom:{GAP}px;padding:14px 22px;background:#fff;border:1px solid {LINE};border-radius:16px">'
            f'<div style="font:600 16px/20px Inter;color:{INK}">Accuracy against latency on an NVIDIA T4</div>'
            f'<div style="display:flex;gap:20px;margin-top:7px;font:400 13px/20px Inter;white-space:nowrap">{keys(ORDER)}</div></div>')
    shoot("chart-overview.png", head + row([panel("det", 492, 350), panel("seg", 492, 350)])
          + row([panel("pose", 323, 290), panel("obb", 322, 290), panel("cls", 323, 290)]), 1000, 76 + 350 + 290 + 2 * GAP)


def triple(task: str) -> None:
    """One task in detail: latency on top, parameters and FLOPs below."""
    title, data, metric, acc, cost = TASKS[task]
    shoot(f"chart-{task}.png", row([plot(task, title, data, metric, 1000, 480, cost["t4"], acc, big=True)])
          + row([plot(task, title, data, metric, 492, 330, cost[by], acc, by=by, legend=False)
                 for by in ("params", "flops")]), 1000, 480 + GAP + 330)


def finetune() -> None:
    """RF100-VL: the mean score after training on each of 100 datasets."""
    shoot("chart-rf100vl.png", plot("rf100vl", "Fine-tuning on 100 real-world datasets", "RF100-VL test, mean of 100 datasets", "mAP 50:95",
                                    1000, 420, (16, 2), (50, 63, 2), big=True), 1000, 420)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        for j in [ex.submit(overview), ex.submit(finetune)] + [ex.submit(triple, t) for t in TASKS]:
            j.result()
