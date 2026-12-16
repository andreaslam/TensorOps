"""One neural network layer, from graph to fused C.

Builds leaky_relu(x @ w + b) out of small primitives, shows the C that the compiler writes for it,
and checks the answer against NumPy. Run it with:

    .venv/bin/python examples/core_demo.py
"""

import time

import numpy as np
from tensorops_core import Graph

BATCH, INPUTS, OUTPUTS = 1024, 784, 256


def full(g, value, shape):
    """One number repeated to fill a shape."""
    ones = g.op("Reshape", [g.const(value, "f32")], [1] * len(shape))
    return g.op("Expand", [ones], shape)


def layer(g, x, w, b):
    # x @ w: line the two up in three dimensions, multiply, then add along the shared one.
    cube = [BATCH, OUTPUTS, INPUTS]
    x = g.op("Expand", [g.op("Reshape", [x], [BATCH, 1, INPUTS])], cube)
    w = g.op("Reshape", [g.op("Permute", [w], [1, 0])], [1, OUTPUTS, INPUTS])
    w = g.op("Expand", [w], cube)
    product = g.op("ReduceSum", [g.op("Mul", [x, w])], [2])

    shape = [BATCH, OUTPUTS]
    product = g.op("Reshape", [product], shape)
    b = g.op("Expand", [g.op("Reshape", [b], [1, OUTPUTS])], shape)
    t = g.op("Add", [product, b])

    # leaky_relu: keep positive values, and shrink negative ones.
    positive = g.op("Lt", [full(g, 0.0, shape), t])
    return g.op("Where", [positive, t, g.op("Mul", [t, full(g, 0.01, shape)])])


def main():
    g = Graph()
    buffers = [g.buffer(s, "f32") for s in ([BATCH, INPUTS], [INPUTS, OUTPUTS], [OUTPUTS])]
    y = layer(g, *buffers)

    rng = np.random.default_rng(0)
    x, w, b = (rng.normal(size=g.shape(n)).astype(np.float32) for n in buffers)
    inputs = {node: array.tobytes() for node, array in zip(buffers, (x, w, b))}
    t = x @ w + b
    expected = np.where(t > 0, t, t * 0.01)

    print(g.source([y]))
    for fuse in (True, False):
        g.run([y], inputs, device="cpu", fuse=fuse)  # Compiles, so that the timing below does not.
        start = time.perf_counter()
        (out,), _ = g.run([y], inputs, device="cpu", fuse=fuse)
        ms = (time.perf_counter() - start) * 1000
        error = np.abs(np.frombuffer(out, np.float32).reshape(expected.shape) - expected).max()
        name = "fused" if fuse else "not fused"
        print(f"{name:>9}: {g.kernel_count([y], fuse=fuse)} kernel(s), {ms:.0f} ms, largest error {error:.1e}")


if __name__ == "__main__":
    main()
