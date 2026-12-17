"""Trains the MNIST example and the same network in PyTorch, and compares their test accuracy.

PyTorch runs on the CPU. Both start from the same weights and see the same batches in the same order.
Run it with:

    .venv/bin/python benchmarks/mnist_accuracy.py --device metal --epochs 100 --seeds 42 43 44
"""

import argparse
import time

import numpy as np
import torch
from mnist_tensor import BATCH, example

from tensorops.device import usable
from tensorops.loss import CrossEntropyLoss
from tensorops.optim import AdamW


def torch_forward(params, x):
    for w, b in zip(params[::2], params[1::2]):
        x = torch.nn.functional.leaky_relu(x @ w + b)
    return x


def train_torch(start, images, labels, epochs, rng):
    params = [torch.tensor(w, requires_grad=True) for w in start]
    optim = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    x, y = torch.tensor(images), torch.tensor(labels)
    for _ in range(epochs):
        order = torch.tensor(rng.permutation(len(images)))
        for i in range(0, len(images) - BATCH + 1, BATCH):
            chosen = order[i : i + BATCH]
            loss = torch.nn.functional.cross_entropy(torch_forward(params, x[chosen]), y[chosen])
            optim.zero_grad()
            loss.backward()
            optim.step()
    return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    args = parser.parse_args()
    device = usable(args.device)
    mnist = example()
    (images, labels), (test_images, test_labels) = mnist.load_mnist()
    results = []
    for seed in args.seeds:
        model = mnist.MNISTModel(2, 256, CrossEntropyLoss(), batch_size=BATCH, device=device)
        mnist.init_model_params(model, seed=seed)
        start = [np.array(w.values) for w in model.weights]

        began = time.perf_counter()
        optim = AdamW(model.get_weights(), lr=2e-4, weight_decay=0.01)
        for _ in mnist.train(model, optim, images, labels, args.epochs, np.random.default_rng(seed)):
            pass
        ours, our_time = mnist.accuracy(model, test_images, test_labels), time.perf_counter() - began

        began = time.perf_counter()
        params = train_torch(start, images, labels, args.epochs, np.random.default_rng(seed))
        with torch.no_grad():
            guess = torch_forward(params, torch.tensor(test_images)).argmax(1).numpy()
        theirs, their_time = float((guess == test_labels).mean()), time.perf_counter() - began

        results.append((ours, theirs))
        print(
            f"seed {seed}: TensorOps {ours:.2%} in {our_time:.0f} s, PyTorch {theirs:.2%} in {their_time:.0f} s",
            flush=True,
        )
    ours, theirs = np.mean(results, axis=0)
    print(f"mean: TensorOps {ours:.2%}, PyTorch {theirs:.2%}, difference {100 * (ours - theirs):+.2f} points")


if __name__ == "__main__":
    main()
