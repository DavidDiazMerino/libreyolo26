"""Build the README banner, library button and task pictures. The charts come from benchmarks/charts.py.

    python assets/readme/build.py

Needs Google Chrome (headless) and opencv-python. Reads predictions.json (LibreYOLO26-m output on the photos).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMG = ROOT / "assets/source/img"
sys.path.insert(0, str(ROOT / "benchmarks"))
from charts import ACCENT, INK, LINE, MUTED, shoot, uri


# --- banner -------------------------------------------------------------------

def logo_mask() -> str:
    im = cv2.imread(str(IMG / "libreyolo-logo.png"), cv2.IMREAD_UNCHANGED)
    alpha = im[..., 3].astype(np.float32) / 255 * (255 - cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32))
    alpha = np.clip((alpha - 30) * 255 / 190, 0, 255).astype(np.uint8)
    ys, xs = np.where(alpha > 40)
    alpha = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ok, buf = cv2.imencode(".png", np.dstack([np.zeros((*alpha.shape, 3), np.uint8), alpha]))
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def banner() -> None:
    shoot("banner.png", f'''
<div style="position:relative;box-sizing:border-box;width:1000px;height:236px;border-radius:20px;border:1px solid {LINE};background:#fff;color:{INK};overflow:hidden">
<div style="position:absolute;left:40px;right:40px;top:30px;display:flex;align-items:center;gap:13px">
<div style="width:38px;height:38px;background:{INK};-webkit-mask:url({logo_mask()}) center/contain no-repeat"></div>
<div style="font:600 27px/1 Outfit;letter-spacing:-.02em">LibreYOLO<span style="color:{ACCENT}">26</span></div>
<div style="font:500 14px/1 Inter;color:{MUTED};border-left:1px solid #cbd5e1;padding:4px 0 4px 14px;margin-left:2px">Apache 2.0</div><div style="flex:1"></div>
<div style="font:600 16px/1 'JetBrains Mono';background:#f1f5f9;border-radius:8px;padding:11px 16px 12px">pip install libreyolo</div></div>
<div style="position:absolute;left:0;right:0;top:104px;text-align:center;white-space:nowrap;font:700 94px/1 Outfit;letter-spacing:-.045em">The SOTA <span style="color:{ACCENT}">YOLO family</span></div>
</div>''', 1000, 236)


def button() -> None:
    """The button that leads to the library."""
    for name, text in (("library.png", "Use it in the LibreYOLO library"), ("library.zh-CN.png", "在 LibreYOLO 库中使用")):
        shoot(name, f'''
<div style="box-sizing:border-box;width:340px;height:44px;border-radius:8px;background:{INK};color:#fff;display:flex;align-items:center;justify-content:center;gap:10px;
font:500 17px/1 Outfit,'Microsoft YaHei'"><div style="width:19px;height:19px;background:#fff;-webkit-mask:url({logo_mask()}) center/contain no-repeat"></div>{text}
<svg width="15" height="12" viewBox="0 0 15 12" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M1 6h12.5M9 1.5 13.5 6 9 10.5"/></svg></div>''', 340, 44)


def agent() -> None:
    """The button for people who let a coding agent do the setup."""
    icons = "".join(f'<img src="data:image/svg+xml;base64,{base64.b64encode((IMG / f"logos/{n}.svg").read_bytes()).decode()}" style="height:19px">'
                    for n in ("claude", "terminal", "cursor"))
    for name, text, w in (("agent.png", "Onboard your agent", 284), ("agent.zh-CN.png", "让您的智能体上手", 264)):
        shoot(name, f'''
<div style="box-sizing:border-box;width:{w}px;height:44px;border-radius:8px;background:{INK};color:#fff;display:flex;align-items:center;justify-content:center;gap:9px;
font:500 17px/1 Outfit,'Microsoft YaHei';white-space:nowrap"><span style="margin-right:5px">{text}</span>{icons}</div>''', w, 44)


# --- task strip ---------------------------------------------------------------

LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def tasks() -> None:
    p = json.loads((HERE / "predictions.json").read_text())
    X0, Y0, CW, CH = 754, -30, 836, 1068
    det = max(p["det"], key=lambda d: d["score"])
    seg = max(p["seg"], key=lambda d: d["score"])
    kpt = max(p["pose"], key=lambda d: d["score"])["kpts"]
    cy = ACCENT
    x1, y1, x2, y2 = det["box"]
    box = f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" fill="none" stroke="{cy}" stroke-width="9"/>'
    d = " ".join("M" + "L".join(f"{a} {b}" for a, b in q) + "Z" for q in seg["poly"])
    mask = f'<path d="{d}" fill="{cy}" fill-opacity=".72" stroke="{cy}" stroke-width="5" stroke-linejoin="round"/>'
    pose = "".join(f'<path d="M{kpt[a][0]} {kpt[a][1]}L{kpt[b][0]} {kpt[b][1]}" stroke="{cy}" stroke-width="10" stroke-linecap="round"/>'
                   for a, b in LIMBS if kpt[a][2] > .5 and kpt[b][2] > .5)
    pose += "".join(f'<circle cx="{k[0]}" cy="{k[1]}" r="12" fill="#fff" stroke="{cy}" stroke-width="6"/>' for k in kpt if k[2] > .5)
    # No OBB checkpoint yet: this is the minimum-area rectangle around the predicted mask.
    pts = np.array(max(seg["poly"], key=len), np.float32)
    quad = cv2.boxPoints(cv2.minAreaRect(pts))
    obb = f'<polygon points="{" ".join(f"{a},{b}" for a, b in quad)}" fill="none" stroke="{cy}" stroke-width="9" stroke-linejoin="round"/>'
    # Extend the sky a little at the top and right so the boxes have room to breathe.
    photo = cv2.imread(str(IMG / "gug_base.jpg"))
    photo = np.vstack([cv2.resize(photo[:70], (1536, 100), interpolation=cv2.INTER_CUBIC), photo[70:]])
    photo = cv2.copyMakeBorder(photo, 0, 0, 0, 60, cv2.BORDER_REFLECT_101)
    person = np.zeros((1194, 1536), np.uint8)
    cv2.fillPoly(person, [np.array(q, np.int32) for q in seg["poly"]], 255)
    ghost = cv2.dilate(cv2.copyMakeBorder(person, 30, 0, 0, 60, cv2.BORDER_REFLECT_101), np.ones((25, 25), np.uint8))
    ghost[:, :1536] = 0
    photo = cv2.inpaint(photo, ghost, 9, cv2.INPAINT_TELEA)
    jump = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]).decode()
    W, H = 194, 252

    def panel(name: str, label: str, inner: str) -> None:
        shoot(f"task-{name}.webp", f'<div style="padding:0 4px;width:{W + 8}px"><div style="position:relative;width:{W}px;height:{H}px;overflow:hidden;border-radius:10px">{inner}'
                f'<div style="position:absolute;inset:auto 0 0 0;height:110px;background:linear-gradient(transparent,rgba(0,0,0,.62))"></div>'
                f'<div style="position:absolute;left:12px;bottom:10px;color:#fff;font:600 23px/1.15 Inter;letter-spacing:-.02em">{label}</div></div></div>', W + 8, H)

    def shot(overlay: str) -> str:
        return (f'<svg width="100%" height="100%" viewBox="{X0} {Y0} {CW} {CH}" preserveAspectRatio="xMidYMin slice">'
                f'<image href="{jump}" y="-30" width="1596" height="1224"/>{overlay}</svg>')

    # Illustrative label, not a prediction: "parkour" is not an ImageNet class. Keep it without a score.
    cls = shot("") + (f'<div style="position:absolute;left:10px;top:10px;background:{cy};color:#fff;font:600 18px/1 Inter;'
                      f'padding:6px 9px 8px;border-radius:5px">parkour</div>')
    for name, label, inner in [("detect", "Detect", shot(box)), ("segment", "Segment", shot(mask)), ("pose", "Pose", shot(pose)),
                               ("orient", "Orient", shot(obb)), ("classify", "Classify", cls)]:
        panel(name, label, inner)
    # Under each panel, the five sizes as links. GitHub draws lines around a table, so they are pictures in a row.
    for size in ("n", "s", "m", "l", "xl"):
        shoot(f"size-{size}.png", f'<div style="width:56px;height:60px;padding:8px 4px 4px"><div style="height:48px;border-radius:10px;background:#e8edf3;'
              f'color:{INK};font:600 25px/46px Inter;text-align:center">{size}</div></div>', 56, 60)
    # The detectors before COCO: the same photo as an unfinished painting.
    shoot("task-objects365.webp", f'<div style="padding:0 4px;width:{W + 8}px"><div style="position:relative;width:{W}px;height:{H}px;overflow:hidden;border-radius:10px">'
          f'<img src="{uri(IMG / "gug_sketch.jpg", "image/jpeg")}" style="width:100%;height:100%;object-fit:cover;object-position:top">'
          f'<div style="position:absolute;left:8px;bottom:7px;padding:3px 5px;border-radius:4px;background:rgba(240,232,214,.88);color:{INK};font:600 23px/1.15 Inter;letter-spacing:-.02em">Objects365</div></div></div>', W + 8, H)


if __name__ == "__main__":
    banner()
    button()
    agent()
    tasks()
