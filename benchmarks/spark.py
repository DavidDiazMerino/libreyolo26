"""Measure the five detection exports locally on a DGX Spark. See README.md.

Follows the FP16 build and timing settings in t4.py, but reports native
milliseconds. LibreYOLO26m checks stability; it never rescales the results.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

NAMES = ["LibreYOLO26" + size for size in ("n", "s", "m", "l", "xl")]
REFERENCE = "LibreYOLO26m"
RUNS = 300
LOG = trt.Logger(trt.Logger.WARNING)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(src, engines):
    """Build FP16, static batch 1. Share tactic timing data within this build."""
    builder = trt.Builder(LOG)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, LOG)
    if not parser.parse(src.read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if (network.num_inputs != 1 or tuple(network.get_input(0).shape) != (1, 3, 640, 640)
            or network.num_outputs != 2):
        raise ValueError(f"{src}: expected the detection export at 640 px")
    io = [network.get_input(0), network.get_output(0), network.get_output(1)]
    if not all(t.dtype == trt.float16 for t in io):
        raise ValueError(f"{src}: use export.py --fp16")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    cache_file = engines / "timing.cache"
    cache = config.create_timing_cache(cache_file.read_bytes() if cache_file.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"Build failed: {src}")
    cache_file.write_bytes(bytes(cache.serialize()))
    dst = engines / (src.stem + ".engine")
    dst.write_bytes(bytes(plan))
    record = dict(onnx_sha256=sha(src), engine_sha256=sha(dst), tensorrt=trt.__version__,
                  gpu=torch.cuda.get_device_name())
    dst.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print("Built", src.stem, flush=True)


def gpu_state():
    fields = ["clocks.sm", "temperature.gpu", "power.draw"]
    cmd = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    values = subprocess.check_output(cmd, text=True).strip().split(",")
    return {k: float(v) for k, v in zip(fields, values, strict=True)}


def bind(runtime, path):
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Cannot load {path}")
    context = engine.create_execution_context()
    buffers = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        if engine.get_tensor_dtype(name) != trt.float16:
            raise ValueError(f"{name}: expected FP16")
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            buf = torch.rand(shape, device="cuda").half()
        else:
            buf = torch.empty(shape, dtype=torch.float16, device="cuda")
        buffers[name] = buf
        if not context.set_tensor_address(name, buf.data_ptr()):
            raise RuntimeError(f"Could not bind {name}")
    return engine, context, buffers


def measure(runtime, stream, path, warm_s=1.0):
    engine, ctx, buffers = bind(runtime, path)

    def run():
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError(f"Inference failed: {path}")

    start, n = time.perf_counter(), 0
    while n < 80 or time.perf_counter() - start < warm_s:
        for _ in range(20):
            run()
        n += 20
        stream.synchronize()
    state = gpu_state()
    for _ in range(20):
        run()
    stream.synchronize()
    ms = []
    for _ in range(RUNS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(stream)
        run()
        b.record(stream)
        stream.synchronize()
        ms.append(a.elapsed_time(b))
    if not all(torch.isfinite(buf).all().item() for buf in buffers.values()):
        raise ValueError(f"Non-finite tensor: {path}")
    if not np.isfinite(ms).all() or min(ms) <= 0:
        raise ValueError("Invalid event timings")
    print(path.stem, round(statistics.median(ms), 4), state, flush=True)
    return dict(median_ms=statistics.median(ms), p95_ms=float(np.percentile(ms, 95)),
                before_timing=state, samples_ms=ms)


def benchmark(onnx, engines):
    models = {}
    for name in NAMES:
        metadata = json.loads((engines / (name + ".json")).read_text())
        if (metadata["onnx_sha256"] != sha(onnx / (name + ".onnx"))
                or metadata["engine_sha256"] != sha(engines / (name + ".engine"))
                or metadata["gpu"] != torch.cuda.get_device_name()
                or metadata["tensorrt"] != trt.__version__):
            raise ValueError(f"Rebuild {name} with the current environment and export")
        models[name] = dict(**metadata, passes=[])
    torch.manual_seed(7)
    runtime, stream = trt.Runtime(LOG), torch.cuda.Stream()
    reference = []
    ref = engines / (REFERENCE + ".engine")
    with torch.cuda.stream(stream):
        measure(runtime, stream, ref, 150)
        for order in [NAMES, NAMES[::-1]]:
            reference.append(measure(runtime, stream, ref))
            for name in order:
                models[name]["passes"].append(measure(runtime, stream, engines / (name + ".engine")))
        reference.append(measure(runtime, stream, ref))
    refs = [row["median_ms"] for row in reference]
    drift = (max(refs) - min(refs)) * 100 / statistics.mean(refs)
    for model in models.values():
        medians = [row["median_ms"] for row in model["passes"]]
        model["mean_median_ms"] = statistics.mean(medians)
        model["spread_pct"] = (max(medians) / min(medians) - 1) * 100
    return dict(gpu=torch.cuda.get_device_name(), tensorrt=trt.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, precision="FP16", batch=1,
                resolution=640, runs_per_pass=RUNS, device_warmup_s=150, reference=REFERENCE,
                reference_runs=reference, drift_pct=drift, ok=drift <= 2, models=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--engines", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", nargs="+", choices=NAMES + ["all"])
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.build:
        args.engines.mkdir(parents=True, exist_ok=True)
        for name in NAMES if "all" in args.build else args.build:
            build(args.onnx / (name + ".onnx"), args.engines)
        return
    if args.out.exists():
        parser.error("Choose a new output file for each session")
    result = benchmark(args.onnx, args.engines)
    with args.out.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)
        f.write("\n")
    if not result["ok"]:
        raise SystemExit("Reference drift exceeded 2%. Discard this session.")


if __name__ == "__main__":
    main()
