"""Times the three kinds of matrix multiply in a training step, beside NumPy's.

.venv/bin/python benchmarks/matmul.py --device cpu
"""

import argparse
import time

import numpy as np
from mnist_step import Ops, on_device
from tensorops.tensorops_core import Graph, devices


def transposed(g, x):
    return g.op("Permute", [x], [1, 0])


# Name, the two input shapes, and whether each input is read transposed.
CASES = [
    ("X @ W", (1024, 784), (784, 256), False, False),
    ("X^T @ D", (1024, 784), (1024, 256), True, False),
    ("D @ W^T", (1024, 256), (256, 256), False, True),
]


def fastest(f, repeats=10):
    """Milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=devices(), default=devices()[-1])
    device = parser.parse_args().device
    rng = np.random.default_rng(0)
    for name, shape_a, shape_b, turn_a, turn_b in CASES:
        g = Graph()
        a, b = g.buffer(list(shape_a), "f32"), g.buffer(list(shape_b), "f32")
        x, y = (rng.uniform(-1, 1, s).astype(np.float32) for s in (shape_a, shape_b))
        product = Ops(g).matmul(transposed(g, a) if turn_a else a, transposed(g, b) if turn_b else b)
        arrays = {a: on_device(x, device), b: on_device(y, device)}
        ours = fastest(lambda: g.run_arrays([product], arrays, device=device))
        left, right = x.T if turn_a else x, y.T if turn_b else y
        numpy = fastest(lambda: left @ right)
        work = 2 * left.shape[0] * left.shape[1] * right.shape[1] / 1e6
        print(f"{name:8} {ours:8.2f} ms {work / ours:7.0f} GFLOP/s   NumPy {numpy:6.2f} ms")


if __name__ == "__main__":
    main()
