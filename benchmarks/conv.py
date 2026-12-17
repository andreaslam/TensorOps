"""Times convolutions against PyTorch: single layers, and all of those in a ResNet-50.

    python benchmarks/conv.py [--device cpu]

The network has ResNet-50's shape and no normalisation. Its weights are random, because only the speed
matters here. Both sides get one image at a time.
"""

import argparse
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from tensorops import lazy, windows
from tensorops.device import usable
from tensorops.lazy import apply, const

# image, channels out, window, stride, padding, groups
LAYERS = [
    ((1, 3, 224, 224), 64, 7, 2, 3, 1),
    ((1, 64, 56, 56), 64, 3, 1, 1, 1),
    ((1, 192, 28, 28), 192, 3, 1, 1, 192),
    ((1, 256, 14, 14), 256, 3, 1, 1, 1),
    ((1, 1024, 14, 14), 256, 1, 1, 0, 1),
    ((1, 512, 7, 7), 512, 3, 1, 1, 1),
    ((64, 32, 26, 26), 64, 3, 1, 0, 1),
]
# How many blocks of each size ResNet-50 has, their channels, and the stride of the first.
BLOCKS = [(3, 64, 1), (4, 128, 2), (6, 256, 2), (3, 512, 2)]


def normal(rng, shape):
    """Random weights that keep the numbers at about the same size from layer to layer."""
    return (rng.normal(size=shape) * np.sqrt(2 / np.prod(shape[1:]))).astype(np.float32)


class Ours:
    def __init__(self, device):
        self.device = device.value

    def put(self, values):
        return lazy.data(values, self.device)

    def weights(self, values, groups=1):
        ordered = windows.channels_last(self.put(values), groups)
        lazy.realise([ordered])
        return ordered

    def conv(self, x, w, stride, padding, groups=1):
        return windows.convolve_ordered(x, w, None, (stride,) * 2, ((padding,) * 2,) * 2, (1, 1))

    def relu(self, x):
        return apply("Max", x, const(0.0, x.shape))

    def pool(self, x):
        return windows.max_pool(x, (3, 3), (2, 2), ((1, 1), (1, 1)), (1, 1))

    def add(self, a, b):
        return apply("Add", a, b)

    read = staticmethod(lazy.read)


class Theirs:
    def __init__(self, device):
        self.device = "mps" if device.value == "metal" else "cpu"

    def put(self, values):
        return torch.tensor(values, device=self.device)

    def weights(self, values, groups=1):
        return self.put(values)

    def conv(self, x, w, stride, padding, groups=1):
        return F.conv2d(x, w, None, stride, padding, 1, groups)

    def relu(self, x):
        return F.relu(x)

    def pool(self, x):
        return F.max_pool2d(x, 3, 2, 1)

    def add(self, a, b):
        return a + b

    def read(self, x):
        return x.cpu().numpy()


def resnet50(side, rng):
    def weights(*shape):
        return side.weights(normal(rng, shape))

    first, channels, blocks = weights(64, 3, 7, 7), 64, []
    for count, width, stride in BLOCKS:
        for i in range(count):
            shortcut = weights(4 * width, channels, 1, 1) if i == 0 else None
            main = (
                weights(width, channels, 1, 1),
                weights(width, width, 3, 3),
                weights(4 * width, width, 1, 1),
            )
            blocks.append((*main, shortcut, stride if i == 0 else 1))
            channels = 4 * width

    def run(x):
        x = side.pool(side.relu(side.conv(x, first, 2, 3)))
        for a, b, c, shortcut, stride in blocks:
            y = side.relu(side.conv(x, a, 1, 0))
            y = side.conv(side.relu(side.conv(y, b, stride, 1)), c, 1, 0)
            x = side.relu(side.add(y, x if shortcut is None else side.conv(x, shortcut, stride, 0)))
        return x

    return run


def timed(side, run, image, repeats=20):
    times = []
    for _ in range(repeats + 1):
        x = side.put(image)
        start = time.perf_counter()
        out = side.read(run(x))
        times.append(1000 * (time.perf_counter() - start))
    return out, times[0], statistics.median(times[1:])


def compare(name, device, build, image):
    out, first, ours = timed(Ours(device), build(Ours(device)), image)
    want, _, theirs = timed(Theirs(device), build(Theirs(device)), image)
    far = np.abs(out - want).max() / np.abs(want).max()
    print(f"{name:42} {ours:8.2f} ms, first {first:6.0f}   PyTorch {theirs:6.2f} ms   difference {far:.0e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    device = usable(parser.parse_args().device)
    rng = np.random.default_rng(0)
    for shape, out, k, stride, padding, groups in LAYERS:
        w = normal(rng, (out, shape[1] // groups, k, k))

        def layer(side):
            ready = side.weights(w, groups)
            return lambda x: side.conv(x, ready, stride, padding, groups)

        name = f"{shape} to {out}, {k}x{k}, stride {stride}" + (f", {groups} groups" if groups > 1 else "")
        compare(name, device, layer, normal(rng, shape))
    image = rng.normal(size=(1, 3, 224, 224)).astype(np.float32)
    compare("ResNet-50", device, lambda side: resnet50(side, np.random.default_rng(1)), image)


if __name__ == "__main__":
    main()
