"""Count the parameters and FLOPs of any ONNX file.

    python benchmarks/onnx_cost.py model.onnx [more.onnx ...]

Parameters: weights and biases of the convolution and linear layers.
FLOPs: 2 x multiply-adds of those layers, for one image at the size the file was exported with.
Products of two activations, as in attention, are listed on their own.
"""
import sys
from math import prod

import numpy as np
import onnx
import onnxruntime as ort

LAYERS = ("Conv", "ConvTranspose", "Gemm", "MatMul")


def shapes(model, names):
    """Shapes of the named tensors: inferred, and read from a real run where inference leaves gaps."""
    g = onnx.shape_inference.infer_shapes(model).graph
    known = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input, *g.output, *g.value_info]}
    missing = [n for n in names if not known.get(n) or 0 in known[n]]
    if missing:
        del model.graph.output[:]
        model.graph.output.extend(onnx.ValueInfoProto(name=n) for n in missing)
        run = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        x = {i.name: np.zeros(i.shape, np.float32) for i in run.get_inputs()}
        known |= {n: list(v.shape) for n, v in zip(missing, run.run(missing, x))}
    return known


def cost(path):
    model = onnx.load(str(path))
    nodes = list(model.graph.node)
    weight = {i.name: list(i.dims) for i in model.graph.initializer}
    weight |= {n.output[0]: list(n.attribute[0].t.dims) for n in nodes if n.op_type == "Constant" and n.attribute[0].name == "value"}
    for n in nodes:  # a weight that passes through an Identity is still a weight
        if n.op_type == "Identity" and n.input[0] in weight:
            weight[n.output[0]] = weight[n.input[0]]
    layers = [n for n in nodes if n.op_type in LAYERS]
    shape = shapes(model, {t for n in layers for t in (n.input[0], n.input[1], n.output[0]) if t not in weight})
    macs = attention = 0
    used = set()
    for n in layers:
        out = shape[n.output[0]]
        w = next((x for x in n.input[:2] if x in weight), None)
        if w is None:
            attention += prod(out) * shape[n.input[0]][-1]
            continue
        used |= {x for x in n.input if x in weight}
        if n.op_type == "Conv":
            macs += prod(out) * prod(weight[w][1:])
        elif n.op_type == "ConvTranspose":
            macs += prod(shape[n.input[0]]) * prod(weight[w][1:])
        else:
            macs += prod(out) * prod(weight[w]) // out[-1]
    return dict(params_m=sum(prod(weight[x]) for x in used) / 1e6, flops_g=2 * macs / 1e9, attention_flops_g=2 * attention / 1e9)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        c = cost(f)
        print(f"{f}: {c['params_m']:.2f} M parameters, {c['flops_g']:.2f} G FLOPs, plus {c['attention_flops_g']:.2f} G in attention")
