"""Times one MNIST training step, built straight from primitives.

The network is 784-256-256-256-10 with leaky ReLU, a batch of 1024, cross-entropy loss and AdamW:
the same as examples/pytorch/mnist.py. The data is random, because only the speed matters here. Run it
with:

    .venv/bin/python benchmarks/mnist_step.py --steps 50
"""

import argparse
import statistics
import time
from dataclasses import dataclass

import numpy as np
from tensorops.tensorops_core import Array, Graph, devices

BATCH = 1024
SIZES = [784, 256, 256, 256, 10]
LEARNING_RATE, WEIGHT_DECAY = 2e-4, 0.01
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8


class Ops:
    """Short names for the primitives this file needs."""

    def __init__(self, g):
        self.g = g

    def full(self, value, shape):
        ones = self.g.op("Reshape", [self.g.const(value, "f32")], [1] * len(shape))
        return self.g.op("Expand", [ones], shape)

    def expand(self, x, through, shape):
        """Reshapes x to `through`, which has 1 wherever it is repeated, then repeats it."""
        return self.g.op("Expand", [self.g.op("Reshape", [x], through)], shape)

    def add(self, a, b):
        return self.g.op("Add", [a, b])

    def mul(self, a, b):
        return self.g.op("Mul", [a, b])

    def scale(self, x, by):
        return self.mul(x, self.full(by, self.g.shape(x)))

    def matmul(self, a, b):
        (rows, inner), (_, columns) = self.g.shape(a), self.g.shape(b)
        cube = [rows, columns, inner]
        a = self.expand(a, [rows, 1, inner], cube)
        b = self.expand(self.g.op("Permute", [b], [1, 0]), [1, columns, inner], cube)
        return self.g.op("Reshape", [self.g.op("ReduceSum", [self.mul(a, b)], [2])], [rows, columns])

    def leaky_relu(self, x):
        positive = self.g.op("Lt", [self.full(0.0, self.g.shape(x)), x])
        return self.g.op("Where", [positive, x, self.scale(x, 0.01)])


@dataclass
class Step:
    """The graph of one training step. Every field but the first two names an input buffer."""

    graph: Graph
    targets: list  # The loss, then the assigns.
    x: int
    y: int  # One-hot.
    learning_rate: int
    correction1: int  # 1 / (1 - BETA1**t), where t counts steps from 1.
    correction2: int
    weights: list  # Weight, bias, weight, bias...
    state: list  # AdamW's two running averages for each weight.


def build_step():
    g = Graph()
    o = Ops(g)
    x, y = g.buffer([BATCH, SIZES[0]], "f32"), g.buffer([BATCH, SIZES[-1]], "f32")
    rate, correction1, correction2 = (g.buffer([], "f32") for _ in range(3))

    weights, h = [], x
    for before, after in zip(SIZES, SIZES[1:]):
        w, b = g.buffer([before, after], "f32"), g.buffer([after], "f32")
        weights += [w, b]
        h = o.leaky_relu(o.add(o.matmul(h, w), o.expand(b, [1, after], [BATCH, after])))

    # Cross-entropy. Taking off the largest value first keeps exp from overflowing.
    shape = g.shape(h)
    largest = g.op("Expand", [g.op("ReduceMax", [h], [1])], shape)
    z = o.add(h, o.scale(largest, -1.0))
    log_sum = g.op("Log", [g.op("ReduceSum", [g.op("Exp", [z])], [1])])
    log_p = o.add(z, o.scale(g.op("Expand", [log_sum], shape), -1.0))
    loss = o.scale(g.op("ReduceSum", [o.mul(log_p, y)], [0, 1]), -1.0 / BATCH)

    targets, state = [loss], []
    for w, grad in zip(weights, g.grad(loss, weights)):
        shape = g.shape(w)
        ones = [1] * len(shape)
        m, v = g.buffer(shape, "f32"), g.buffer(shape, "f32")
        state += [m, v]
        new_m = o.add(o.scale(m, BETA1), o.scale(grad, 1 - BETA1))
        new_v = o.add(o.scale(v, BETA2), o.scale(o.mul(grad, grad), 1 - BETA2))
        root = g.op("Sqrt", [o.mul(new_v, o.expand(correction2, ones, shape))])
        direction = o.mul(
            o.mul(new_m, o.expand(correction1, ones, shape)),
            g.op("Recip", [o.add(root, o.full(EPSILON, shape))]),
        )
        change = o.add(o.scale(w, -WEIGHT_DECAY), o.scale(direction, -1.0))
        new_w = o.add(w, o.mul(o.expand(rate, ones, shape), change))
        targets += [g.op("Assign", pair) for pair in ([m, new_m], [v, new_v], [w, new_w])]
    return Step(g, targets, x, y, rate, correction1, correction2, weights, state)


def starting_data(step, seed=0):
    """A NumPy array for every buffer except the two corrections."""
    rng = np.random.default_rng(seed)
    data = {n: np.zeros(step.graph.shape(n), np.float32) for n in step.state}
    for n in step.weights:
        data[n] = rng.uniform(-1, 1, step.graph.shape(n)).astype(np.float32)
    data[step.x] = rng.random((BATCH, SIZES[0]), np.float32)
    data[step.y] = np.eye(SIZES[-1], dtype=np.float32)[rng.integers(0, SIZES[-1], BATCH)]
    data[step.learning_rate] = np.float32(LEARNING_RATE)
    return data


def corrections(step, t):
    """The two inputs that change every step."""
    return {
        step.correction1: np.float32(1 / (1 - BETA1**t)),
        step.correction2: np.float32(1 / (1 - BETA2**t)),
    }


def on_device(values, device):
    array = Array(list(values.shape), "f32", device)
    array.write(values)
    return array


def train(steps, device="cpu"):
    """Yields the loss and the seconds taken by each step, from loading the batch to reading the loss."""
    step = build_step()
    data = {**starting_data(step), **corrections(step, 1)}
    arrays = {n: on_device(values, device) for n, values in data.items()}
    for t in range(1, steps + 1):
        start = time.perf_counter()
        step = build_step()  # As a Python Tensor library would.
        for n, values in {step.x: data[step.x], step.y: data[step.y], **corrections(step, t)}.items():
            arrays[n].write(values)
        loss, *_ = step.graph.run_arrays(step.targets, arrays, device=device)
        loss = float(np.frombuffer(loss.read(), np.float32)[0])
        yield loss, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", choices=devices(), default=devices()[-1])
    args = parser.parse_args()
    step = build_step()
    print(f"{step.graph.kernel_count(step.targets, device=args.device)} kernels on {args.device}")
    losses, times = zip(*train(args.steps, args.device))
    ms = [1000 * t for t in times]
    print(f"first step {ms[0]:.1f} ms, loss {losses[0]:.4f}")
    later = ms[1:] or ms
    print(f"then median {statistics.median(later):.2f} ms, slowest {max(later):.2f} ms, loss {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
