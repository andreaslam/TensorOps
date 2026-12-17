"""Runs small graphs on every device, with NumPy arrays in and out."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from tensorops.tensorops_core import Graph, devices

# How each tested device is asked for in Graph.run.
DEVICE_ARGS = {
    "interp": {"device": "interp"},
    "cpu": {"device": "cpu"},
    "cpu-nofuse": {"device": "cpu", "fuse": False},
    "metal": {"device": "metal"},
    "metal-nofuse": {"device": "metal", "fuse": False},
}

if "metal" not in devices() and os.environ.get("TENSOROPS_REQUIRE_METAL") == "1":
    raise RuntimeError("TENSOROPS_REQUIRE_METAL is set, but there is no Metal GPU")
needs_metal = pytest.mark.skipif("metal" not in devices(), reason="needs a Metal GPU")


def skip_without_gpu(names):
    return [pytest.param(n, marks=needs_metal) if n.startswith("metal") else n for n in names]


DEVICES = skip_without_gpu(DEVICE_ARGS)
# Those that hold arrays.
ARRAY_DEVICES = skip_without_gpu(["cpu", "metal"])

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


def in_new_process(code, errors=False, **env):
    """Runs Python code on its own, because some settings are read once per process.

    Returns what it prints, or what it prints to stderr.
    """
    folder = str(Path(__file__).parent)
    start = f"import sys; sys.path.insert(0, {folder!r})\nimport numpy as np\nfrom helpers import *\n"
    done = subprocess.run(
        [sys.executable, "-c", start + textwrap.dedent(code)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return done.stderr if errors else done.stdout
