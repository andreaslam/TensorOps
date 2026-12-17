"""Trains a small convolutional network on MNIST, with the network and the settings of PyTorch's own example.

Compare with examples/pytorch/mnist_cnn.py, which starts from the same weights and sees the same batches.
"""

import argparse
import json
import math
import time

import numpy as np
from mnist import accuracy, load_mnist, save_onnx, train

from tensorops import rng
from tensorops.device import usable
from tensorops.loss import CrossEntropyLoss
from tensorops.optim import Adadelta
from tensorops.tensor import Conv, Dropout, MaxPool, Tensor
from tensorops.utils.models import SequentialModel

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


class CNN(SequentialModel):
    def __init__(self, *, batch_size=BATCH_SIZE, seed=42, device=None):
        super().__init__(CrossEntropyLoss(), seed, batch_size=batch_size, device=device)
        self.targets = self._zeros(10)
        with self.context:
            self.input_tensor = Tensor(np.zeros((batch_size, 1, 28, 28)), requires_grad=False)
            # For x @ weights, the weights of a linear layer have to be (in, out).
            arrays = [a.T if a.ndim == 2 else a for a in starting_weights(seed)]
            self.weights = [Tensor(a, weight=True) for a in arrays]
            w1, b1, w2, b2, w3, b3, w4, b4 = self.weights
            x = Conv(self.input_tensor, w1, b1).relu()
            x = Conv(x, w2, b2).relu()
            x = Dropout(MaxPool(x, 2), 0.25).reshape((batch_size, 9216))
            x = Dropout((x @ w3 + b3).relu(), 0.5)
            self.output_tensor = x @ w4 + b4
            self.loss = self.loss_criterion(self.output_tensor, self.targets)

    @property
    def _input(self):
        return self.input_tensor

    @property
    def _output(self):
        return self.output_tensor


def prepared(images):
    """Rows of pixels as images, with a mean of 0 and a deviation of 1 over all of MNIST."""
    return ((images - 0.1307) / 0.3081).astype(np.float32).reshape(-1, 1, 28, 28)


def run_smoke_test(seed, device, onnx_path):
    """A few steps on the same random images, without downloading MNIST."""
    numbers = np.random.default_rng(seed)
    images = numbers.normal(size=(16, 1, 28, 28)).astype(np.float32)
    labels = numbers.integers(0, 10, 16)
    model = CNN(batch_size=16, seed=seed, device=device)
    optim = Adadelta(model.weights, lr=1.0)
    losses = [loss.item() for _, _, loss in train(model, optim, images, labels, 15, numbers)]
    print(json.dumps({"losses": losses}))
    if onnx_path:
        save_onnx(model, onnx_path, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="a few steps, without downloading MNIST")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    parser.add_argument("--onnx", metavar="FILE", help="save the trained model, and test what was saved")
    args = parser.parse_args()
    device = usable(args.device)
    rng.seed(args.seed)
    if args.smoke:
        run_smoke_test(args.seed, device, args.onnx)
        return

    (train_images, train_labels), (test_images, test_labels) = load_mnist()
    train_images, test_images = prepared(train_images), prepared(test_images)
    model = CNN(seed=args.seed, device=device)
    optim = Adadelta(model.weights, lr=1.0)
    last = len(train_images) // BATCH_SIZE - 1
    start = time.perf_counter()
    steps = train(model, optim, train_images, train_labels, args.epochs, np.random.default_rng(args.seed))
    for epoch, batch, loss in steps:
        if batch == last:
            optim.lr *= 0.7
            loss = loss.item()
            seconds = time.perf_counter() - start
            right = accuracy(model, test_images, test_labels)
            print(f"Epoch {epoch + 1}: loss {loss:.4f}, test accuracy {right:.4f}, {seconds:.1f} s", flush=True)
            model.train()
            start = time.perf_counter()
    if args.onnx:
        loaded = save_onnx(model, args.onnx, device)
        right = accuracy(model, test_images, test_labels, loaded)
        print(f"Test accuracy of the saved model: {right:.4f}")


if __name__ == "__main__":
    main()
