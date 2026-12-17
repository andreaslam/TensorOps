"""Times one MNIST training step through the Tensor API, as examples/tensorops/mnist.py runs it.

The step goes from putting the batch in to reading the loss. The data is random, because only the speed
matters here. `mnist_step.py` times the same step built straight from primitives, so the difference is
what the Tensor API costs. Run it with:

    .venv/bin/python benchmarks/mnist_tensor.py --steps 100 --device metal --torch
"""

import argparse
import importlib.util
import statistics
import time
from pathlib import Path

import numpy as np

from tensorops import lazy
from tensorops.device import usable
from tensorops.loss import CrossEntropyLoss
from tensorops.optim import AdamW

BATCH = 1024


def example():
    path = Path(__file__).parent.parent / "examples" / "tensorops" / "mnist.py"
    spec = importlib.util.spec_from_file_location("mnist_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timed(step, steps):
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        loss = step()
        times.append(1000 * (time.perf_counter() - start))
    later = times[1:] or times
    print(
        f"first step {times[0]:.1f} ms, then median {statistics.median(later):.2f} ms, "
        f"slowest {max(later):.2f} ms, loss {loss:.4f}"
    )


def ours(images, labels, steps, device):
    mnist = example()
    model = mnist.MNISTModel(2, 256, CrossEntropyLoss(), batch_size=BATCH, device=device)
    mnist.init_model_params(model)
    optim = AdamW(model.get_weights(), lr=2e-4, weight_decay=0.01)
    inputs, wanted = model.model_input_layer.layer_input_tensors, mnist.one_hot(labels)

    in_core, real = [], lazy.run_graph

    def timed_core(*args):
        start = time.perf_counter()
        out = real(*args)
        in_core.append(1000 * (time.perf_counter() - start))
        return out

    def step():
        inputs.values = images
        model.targets.values = wanted
        model.context.forward()
        model.backward(device_optim=optim)
        return model.loss.item()

    print(f"TensorOps on {device.value}:")
    lazy.run_graph = timed_core
    timed(step, steps)
    lazy.run_graph = real
    print(f"of that, the core takes a median of {statistics.median(in_core[1:] or in_core):.2f} ms")


def pytorch(images, labels, steps, device):
    import torch

    sizes = [784, 256, 256, 256, 10]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.LeakyReLU()]
    model = torch.nn.Sequential(*layers).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

    def step():
        x, y = torch.tensor(images, device=device), torch.tensor(labels, device=device)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optim.zero_grad()
        loss.backward()
        optim.step()
        if device == "mps":
            torch.mps.synchronize()  # Otherwise the weights may still be changing.
        return loss.item()

    print(f"PyTorch on {device}:")
    timed(step, steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--torch", action="store_true", help="also time PyTorch")
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    args = parser.parse_args()
    device = usable(args.device)
    rng = np.random.default_rng(0)
    images, labels = rng.random((BATCH, 784), np.float32), rng.integers(0, 10, BATCH)
    ours(images, labels, args.steps, device)
    if args.torch:
        pytorch(images, labels, args.steps, {"cpu": "cpu", "metal": "mps"}[device.value])


if __name__ == "__main__":
    main()
