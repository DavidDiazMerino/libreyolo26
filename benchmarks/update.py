"""Put the measurements in records/ into results.json, and results.json into the README tables.

    python benchmarks/update.py            write
    python benchmarks/update.py --check    only say whether they agree (exit code 1 if not)

The README charts read results.json directly. Redraw them afterwards with `python benchmarks/charts.py`.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OURS = "LibreYOLO26"
SIZES = ["n", "s", "m", "l", "xl"]
SUFFIX = {"det": "", "seg": "-seg", "pose": "-pose", "obb": "-obb", "cls": "-cls"}
COLUMNS = {"det": ["acc", "params", "flops", "t4"], "seg": ["acc", "box", "params", "flops", "t4"],
           "pose": ["acc", "map50", "params", "flops", "t4"], "obb": ["acc", "params", "flops", "t4"],
           "cls": ["acc", "top5", "params", "flops", "t4"]}
DIGITS = {"flops": 1}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_name(family, size, task):
    return {OURS: OURS, "YOLO-NAS": "yolonas"}.get(family, family.lower()) + size + SUFFIX[task]


def merge(results):
    """Measured values replace what results.json had. Published values stay."""
    timed = {}
    for f in sorted((HERE / "records").glob("t4*.json")):  # t4.json, then one file per task timed again, which wins
        timed.update(read(f)["models"])
    counted = read(HERE / "records/cost.json")
    scored = {}
    for f in sorted((HERE / "records").glob("accuracy*.json")):
        scored.update(read(f))
    for task in SUFFIX:
        for family, f in results[task].items():
            for m in f["models"]:
                name = file_name(family, m["size"], task)
                if name in timed:
                    m["t4"] = timed[name]["t4_ms"]
                if name in counted and (family == OURS or m["flops"] is None):
                    m["flops"] = round(counted[name]["flops_g"], 2)
                    m["params"] = round(counted[name]["params_m"], 2)
                if name in scored:
                    r = scored[name]["all"]
                    m["acc"] = round(r["top1" if task == "cls" else "mAP50_95"], 2)
                    if task == "cls":
                        m["top5"] = round(r["top5"], 2)
                    if task == "seg":
                        m["box"] = round(r["box_mAP50_95"], 2)
                    if task == "pose":
                        m["map50"] = round(r["mAP50"], 2)
                        m["acc_people_images"] = round(scored[name]["people"]["mAP50_95"], 2)
    tuned = read(HERE / "records/rf100vl.json")["models"]
    for family, f in results["rf100vl"].items():
        for m, det in zip(f["models"], results["det"][family]["models"]):
            m["t4"] = det["t4"]
            if family == OURS and OURS + m["size"] in tuned:
                m["acc"] = tuned[OURS + m["size"]]["all"]["mAP50_95"]
    return results


def dump(results):
    text = json.dumps(results, indent=1, ensure_ascii=False)
    return re.sub(r"\{\s*(\"size\"[^{}]*?)\s*\}", lambda m: "{" + re.sub(r"\s*\n\s*", " ", m[1]) + "}", text) + "\n"


def readme(text, results):
    ours = {t: {m["size"]: m for m in results[t][OURS]["models"]} for t in SUFFIX}
    show = lambda m, key, digits: "–" if m.get(key) is None else f"{m[key]:.{digits}f}"
    for size in SIZES:
        cells = " | ".join(show(ours[t].get(size, {}), "acc", 1) for t in SUFFIX)
        text = re.sub(rf"^\| \*\*{OURS}{size}\*\* \|.*$", f"| **{OURS}{size}** | {cells} |", text, flags=re.M)
        for t in SUFFIX:
            m = ours[t].get(size, {})
            cells = " | ".join(show(m, c, DIGITS.get(c, 2)) for c in COLUMNS[t])
            text = re.sub(rf"^\| {OURS}{size}{SUFFIX[t]} \|.*$", f"| {OURS}{size}{SUFFIX[t]} | {cells} |", text, flags=re.M)
    for i, size in enumerate(SIZES):  # RF100-VL: ours in bold, then the others, whose largest size is x
        size = {"xl": "xl / x"}.get(size, size)
        cells = [show(f["models"][i], "acc", 1) for f in results["rf100vl"].values()]
        text = re.sub(rf"^\| {size} \| \*\*.*$", f"| {size} | **{cells[0]}** | " + " | ".join(cells[1:]) + " |", text, flags=re.M)
    return text


def main():
    results = merge(read(HERE / "results.json"))
    out = {HERE / "results.json": dump(results)}
    for name in ("README.md", "README.zh-CN.md"):
        out[ROOT / name] = readme((ROOT / name).read_text(encoding="utf-8"), results)
    stale = [p for p, new in out.items() if p.read_text(encoding="utf-8") != new]
    if "--check" in sys.argv:
        print("out of date: " + ", ".join(p.relative_to(ROOT).as_posix() for p in stale) if stale else "everything agrees")
        sys.exit(bool(stale))
    for p in stale:
        p.write_text(out[p], encoding="utf-8", newline="\n")
        print("updated", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
