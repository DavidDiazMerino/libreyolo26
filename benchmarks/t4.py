"""Time ONNX models on an NVIDIA T4 with TensorRT, all in one session.

    pip install modal && modal setup
    modal run benchmarks/t4.py --onnx onnx --out t4.json

`--onnx` is a folder of ONNX files with a fixed input size and batch 1. It must hold yolov8m.onnx, the reference.
Files are uploaded once, turned into engines on several T4s, then all timed one after another on a single T4.
"""
import json
import subprocess
import time
from pathlib import Path

import modal

REFERENCE, REFERENCE_MS = "yolov8m", 6.787  # published latency = measured x 6.787 / yolov8m in the same session
WARM_S, RUNS = 1.0, 300
DIR = Path("/vol/benchmarks")
CACHE = Path("/tmp/timing.cache")

app = modal.App("libreyolo26-benchmarks")
vol = modal.Volume.from_name("libreyolo26-t4-bench", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.6", "onnx==1.17.0", "onnxruntime==1.20.1", "tensorrt-cu12==10.9.0.34")
    .add_local_file(Path(__file__).parent / "onnx_cost.py", "/root/onnx_cost.py")
)


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol}, max_containers=10)
def build(name):
    """ONNX to a TensorRT engine: FP16 inside, FP16 inputs and outputs, optimisation level 3."""
    import tensorrt as trt
    from onnx_cost import cost

    vol.reload()
    if not CACHE.exists() and (DIR / "timing.cache").exists():
        CACHE.write_bytes((DIR / "timing.cache").read_bytes())
    src, dst, info = DIR / f"onnx/{name}.onnx", DIR / f"engines/{name}.engine", DIR / f"engines/{name}.json"
    digest = sha(src)
    if info.exists() and json.loads(info.read_text())["onnx_sha256"] == digest:
        return json.loads(info.read_text())
    row = dict(name=name, onnx_sha256=digest, **{k: round(v, 4) for k, v in cost(src).items()})
    log = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(log)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, log)
    if not parser.parse(src.read_bytes()):
        raise RuntimeError(f"{name}: {parser.get_error(0)}")
    for t in [net.get_input(i) for i in range(net.num_inputs)] + [net.get_output(i) for i in range(net.num_outputs)]:
        if t.dtype == trt.DataType.FLOAT:
            t.dtype = trt.DataType.HALF
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    # Layers TensorRT has already tried on a T4 are not tried again. This makes builds much faster.
    cache = config.create_timing_cache(CACHE.read_bytes() if CACHE.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    engine = builder.build_serialized_network(net, config)
    if engine is None:
        raise RuntimeError(f"{name}: TensorRT could not build an engine")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(bytes(engine))
    CACHE.write_bytes(bytes(cache.serialize()))
    row["input"] = list(net.get_input(0).shape)
    info.write_text(json.dumps(row))
    vol.commit()
    return row


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=5400, volumes={"/vol": vol})
def bench(rows):
    import numpy as np
    import tensorrt as trt
    import torch

    vol.reload()
    runtime, stream = trt.Runtime(trt.Logger(trt.Logger.ERROR)), torch.cuda.Stream()
    dtypes = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32, trt.DataType.INT32: torch.int32,
              trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool}

    def gpu():
        q = ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]
        return [float(v) for v in subprocess.check_output(q, text=True).split(",")]

    def run(name, warm_s=WARM_S, runs=RUNS):
        engine = runtime.deserialize_cuda_engine((DIR / f"engines/{name}.engine").read_bytes())
        ctx, keep = engine.create_execution_context(), []
        for i in range(engine.num_io_tensors):
            t = engine.get_tensor_name(i)
            shape, dtype = tuple(engine.get_tensor_shape(t)), dtypes[engine.get_tensor_dtype(t)]
            is_input = engine.get_tensor_mode(t) == trt.TensorIOMode.INPUT
            keep.append(torch.rand(shape, device="cuda").to(dtype) if is_input else torch.empty([max(1, v) for v in shape], device="cuda", dtype=dtype))
            ctx.set_tensor_address(t, keep[-1].data_ptr())
        go = lambda: ctx.execute_async_v3(int(stream.cuda_stream))
        ms = []
        with torch.cuda.stream(stream):
            start, n = time.perf_counter(), 0
            while n < 80 or time.perf_counter() - start < warm_s:
                go()
                n += 1
                if n % 20 == 0:
                    stream.synchronize()
            stream.synchronize()
            state = gpu()
            for _ in range(20):  # nvidia-smi takes a moment, so get going again
                go()
            stream.synchronize()
            for _ in range(runs):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(stream)
                go()
                b.record(stream)
                stream.synchronize()
                ms.append(a.elapsed_time(b))
        return float(np.median(ms)), state

    torch.manual_seed(7)
    names = [r["name"] for r in rows if r["name"] != REFERENCE]
    run(REFERENCE, warm_s=150)  # bring the card to its working temperature
    reference, seen = [], {n: [] for n in names}
    for order in (names, names[::-1]):  # two passes, the second backwards
        for i, name in enumerate(order):
            if i % 15 == 0:
                reference.append(run(REFERENCE))
            seen[name].append(run(name))
    reference.append(run(REFERENCE))
    ref = float(np.mean([ms for ms, _ in reference]))
    scale = REFERENCE_MS / ref
    drift = (max(ms for ms, _ in reference) - min(ms for ms, _ in reference)) / ref * 100
    models = {}
    for r in rows:
        passes = [ms for ms, _ in seen.get(r["name"], reference)]
        models[r["name"]] = dict(t4_ms=round(float(np.mean(passes)) * scale, 3), raw_ms=[round(p, 4) for p in passes[:2]],
                                 spread_pct=round((max(passes) - min(passes)) / min(passes) * 100, 2),
                                 clock_mhz_temp_c_power_w=seen.get(r["name"], reference)[0][1],
                                 **{k: v for k, v in r.items() if k != "name"})
    return dict(gpu=torch.cuda.get_device_name(), tensorrt=trt.__version__, precision="FP16", batch=1, warm_up_s=WARM_S, timed_runs=RUNS,
                reference=REFERENCE, reference_ms=REFERENCE_MS, reference_measured_ms=[round(ms, 4) for ms, _ in reference],
                drift_pct=round(drift, 2), ok=drift <= 2, models=models)


@app.local_entrypoint()
def main(out: str, onnx: str = "", only: str = ""):
    if onnx:
        with vol.batch_upload(force=True) as up:
            for f in Path(onnx).glob("*.onnx"):
                up.put_file(f, f"/benchmarks/onnx/{f.name}")
    names = sorted(Path(e.path).stem for e in vol.listdir("/benchmarks/onnx"))
    if only:
        names = sorted({*only.split(","), REFERENCE})
    rows, failed = [], []
    for name, r in zip(names, build.map(names, return_exceptions=True)):
        rows.append(r) if isinstance(r, dict) else failed.append(f"{name}: {r}")
    print(f"{len(rows)} engines ready, failed: {failed}")
    result = bench.remote(rows)
    result["date"], result["failed"] = time.strftime("%Y-%m-%d"), failed
    Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, m in result["models"].items():
        print(f"{name:26} {m['t4_ms']:8.3f} ms  passes differ {m['spread_pct']:.1f}%")
    print("reference drift", result["drift_pct"], "% ->", "ok" if result["ok"] else "REJECT, run it again")
