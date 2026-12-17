"""One neural network layer, from graph to one fused loop.

Builds leaky_relu(x @ w + b) out of small primitives, shows the C or Metal code that the compiler writes
for it, and checks the answer against NumPy. Run it with:

    .venv/bin/python examples/core_demo.py --device cpu
"""

import argparse
import time

import numpy as np
from tensorops.tensorops_core import Array, Graph, devices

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=devices(), default="cpu")
    device = parser.parse_args().device
    g = Graph()
    buffers = [g.buffer(s, "f32") for s in ([BATCH, INPUTS], [INPUTS, OUTPUTS], [OUTPUTS])]
    y = layer(g, *buffers)

    rng = np.random.default_rng(0)
    x, w, b = (rng.normal(size=g.shape(n)).astype(np.float32) for n in buffers)
    t = x @ w + b
    expected = np.where(t > 0, t, t * 0.01)

    print(g.source([y], device=device))
    arrays = {node: Array(list(a.shape), "f32", device) for node, a in zip(buffers, (x, w, b))}
    for array, values in zip(arrays.values(), (x, w, b)):
        array.write(values)
    for fuse in (True, False):
        g.run_arrays([y], arrays, fuse=fuse, device=device)  # Compiles, so that the timing below does not.
        times = []
        for _ in range(200):
            start = time.perf_counter()
            (out,) = g.run_arrays([y], arrays, fuse=fuse, device=device)
            times.append((time.perf_counter() - start) * 1000)
        ms = min(times)  # The GPU is slow until it has woken up.
        error = np.abs(np.frombuffer(out.read(), np.float32).reshape(expected.shape) - expected).max()
        name = "fused" if fuse else "not fused"
        kernels = g.kernel_count([y], fuse=fuse, device=device)
        print(f"{name:>9}: {kernels} kernel(s), {ms:.2f} ms, largest error {error:.1e}")


if __name__ == "__main__":
    main()
