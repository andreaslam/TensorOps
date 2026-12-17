"""Trains PyTorch's own MNIST example: a small convolutional network.

Compare with examples/tensorops/mnist_cnn.py, which starts from the same weights and sees the same batches.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from mnist import load_mnist
from torch import nn

BATCH_SIZE = 64
# The weights of each layer, as (out, in) or (out, in, height, width).
SHAPES = [(32, 1, 3, 3), (64, 32, 3, 3), (128, 9216), (10, 128)]


def starting_weights(seed):
    """Weights and biases for each layer, in the range that PyTorch uses."""
    numbers, arrays = np.random.default_rng(seed), []
    for shape in SHAPES:
        limit = 1 / math.sqrt(math.prod(shape[1:]))
        arrays += [numbers.uniform(-limit, limit, s).astype(np.float32) for s in (shape, shape[:1])]
    return arrays


class CNN(nn.Module):
    def __init__(self, seed=42):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(1, 32, 3), nn.Conv2d(32, 64, 3)
        self.linear1, self.linear2 = nn.Linear(9216, 128), nn.Linear(128, 10)
        with torch.no_grad():
            for weight, values in zip(self.parameters(), starting_weights(seed), strict=True):
                weight.copy_(torch.tensor(values))

    def forward(self, x):
        x = F.relu(self.conv2(F.relu(self.conv1(x))))
        x = F.dropout(F.max_pool2d(x, 2), 0.25, self.training).flatten(1)
        x = F.dropout(F.relu(self.linear1(x)), 0.5, self.training)
        return self.linear2(x)


def prepared(images):
    """Pixels from 0 to 255 as images, with a mean of 0 and a deviation of 1 over all of MNIST."""
    images = np.array(images, np.float32) / 255
    return ((images - 0.1307) / 0.3081).astype(np.float32).reshape(-1, 1, 28, 28)


def train(model, optim, images, labels, batch_size, epochs, rng, device):
    """Trains on full batches in a random order. Yields the epoch, the batch and the loss."""
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(images))
        for batch, start in enumerate(range(0, len(images) - batch_size + 1, batch_size)):
            chosen = order[start : start + batch_size]
            x, y = torch.tensor(images[chosen], device=device), torch.tensor(labels[chosen], device=device)
            loss = F.cross_entropy(model(x), y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            yield epoch, batch, loss


def accuracy(model, images, labels, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), BATCH_SIZE):
            predicted = model(torch.tensor(images[start : start + BATCH_SIZE], device=device)).argmax(1)
            correct += int((predicted.cpu().numpy() == labels[start : start + BATCH_SIZE]).sum())
    return correct / len(images)


def run_smoke_test(seed, device):
    """A few steps on the same random images, without downloading MNIST."""
    numbers = np.random.default_rng(seed)
    images = numbers.normal(size=(16, 1, 28, 28)).astype(np.float32)
    labels = numbers.integers(0, 10, 16)
    model = CNN(seed).to(device)
    optim = torch.optim.Adadelta(model.parameters(), lr=1.0)
    steps = train(model, optim, images, labels, 16, 15, numbers, device)
    print(json.dumps({"losses": [loss.item() for _, _, loss in steps]}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="a few steps, without downloading MNIST")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="cpu or mps; the GPU if there is one")
    args = parser.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if args.smoke:
        run_smoke_test(args.seed, device)
        return

    (train_images, train_labels), (test_images, test_labels) = load_mnist()
    train_images, test_images = prepared(train_images), prepared(test_images)
    train_labels, test_labels = np.array(train_labels), np.array(test_labels)
    model = CNN(args.seed).to(device)
    optim = torch.optim.Adadelta(model.parameters(), lr=1.0)
    schedule = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.7)
    last = len(train_images) // BATCH_SIZE - 1
    numbers = np.random.default_rng(args.seed)
    start = time.perf_counter()
    steps = train(model, optim, train_images, train_labels, BATCH_SIZE, args.epochs, numbers, device)
    for epoch, batch, loss in steps:
        if batch == last:
            schedule.step()
            loss = loss.item()
            seconds = time.perf_counter() - start
            right = accuracy(model, test_images, test_labels, device)
            print(f"Epoch {epoch + 1}: loss {loss:.4f}, test accuracy {right:.4f}, {seconds:.1f} s", flush=True)
            start = time.perf_counter()


if __name__ == "__main__":
    main()
