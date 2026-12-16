"""Runs small graphs on every device, with NumPy arrays in and out."""

import numpy as np
from tensorops.tensorops_core import Graph

# How each tested device is asked for in Graph.run.
DEVICE_ARGS = {
    "interp": {"device": "interp"},
    "cpu": {"device": "cpu"},
    "cpu-nofuse": {"device": "cpu", "fuse": False},
}
DEVICES = list(DEVICE_ARGS)

NUMPY_TYPES = {
    "f32": np.float32,
    "i32": np.int32,
    "u32": np.uint32,
    "i64": np.int64,
    "bool": np.bool_,
}
TYPE_NAMES = {np.dtype(v): k for k, v in NUMPY_TYPES.items()}


def run_many(build, *arrays, device):
    """build(g, *nodes) returns a list of nodes. Returns one array per node."""
    g = Graph()
    arrays = [np.asarray(a) for a in arrays]
    nodes = [g.buffer(list(a.shape), TYPE_NAMES[a.dtype]) for a in arrays]
    targets = build(g, *nodes)
    inputs = {n: a.tobytes() for n, a in zip(nodes, arrays)}
    outputs, _ = g.run(targets, inputs, **DEVICE_ARGS[device])
    return [
        np.frombuffer(data, dtype=NUMPY_TYPES[g.dtype(n)]).reshape(g.shape(n))
        for n, data in zip(targets, outputs)
    ]


def run(build, *arrays, device):
    """build(g, *nodes) returns one node. Returns its value."""
    return run_many(lambda g, *n: [build(g, *n)], *arrays, device=device)[0]


def full(g, value, dtype, shape):
    c = g.op("Reshape", [g.const(value, dtype)], [1] * len(shape))
    return g.op("Expand", [c], list(shape))


def matmul(g, a, b):
    (rows, inner), (_, cols) = g.shape(a), g.shape(b)
    a = g.op("Expand", [g.op("Reshape", [a], [rows, 1, inner])], [rows, cols, inner])
    b = g.op("Reshape", [g.op("Permute", [b], [1, 0])], [1, cols, inner])
    b = g.op("Expand", [b], [rows, cols, inner])
    total = g.op("ReduceSum", [g.op("Mul", [a, b])], [2])
    return g.op("Reshape", [total], [rows, cols])


def layer(g, x, w, b):
    """leaky_relu(x @ w + b)"""
    product = matmul(g, x, w)
    shape = g.shape(product)
    b = g.op("Expand", [g.op("Reshape", [b], [1, shape[1]])], shape)
    t = g.op("Add", [product, b])
    positive = g.op("Lt", [full(g, 0.0, "f32", shape), t])
    return g.op("Where", [positive, t, g.op("Mul", [t, full(g, 0.01, "f32", shape)])])
