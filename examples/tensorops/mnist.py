# Train a neural network on the MNIST dataset to recognise handwritten digits.
# This code is to be used as comparison with examples/pytorch/mnist.py

import argparse
import gzip
import json
import os
import random
import struct
from urllib.request import urlretrieve

import numpy as np

from tensorops.device import usable
from tensorops.loss import CrossEntropyLoss
from tensorops.optim import AdamW
from tensorops.tensor import LeakyReLU
from tensorops.utils.models import SequentialModel

BATCH_SIZE = 1024
MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}

DATA_DIR = "./mnist_data"


def download_mnist():
    """Download the MNIST dataset from alternative mirrors if not already downloaded."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for filename, url in MNIST_URLS.items():
        filepath = os.path.join(DATA_DIR, os.path.basename(url))
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            urlretrieve(url, filepath)
        else:
            print(f"{filename} already exists.")


def extract_images(filepath):
    """The images in a .gz file, as an array with one row of pixels from 0 to 1 for each."""
    with gzip.open(filepath, "rb") as f:
        magic_number, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic_number == 2051, f"Invalid magic number {magic_number} in image file."
        pixels = np.frombuffer(f.read(), np.uint8).reshape(num_images, rows * cols)
    return pixels.astype(np.float32) / 255


def extract_labels(filepath):
    """The labels in a .gz file, as an array of whole numbers from 0 to 9."""
    with gzip.open(filepath, "rb") as f:
        magic_number, num_labels = struct.unpack(">II", f.read(8))
        assert magic_number == 2049, f"Invalid magic number {magic_number} in label file."
        return np.frombuffer(f.read(num_labels), np.uint8).astype(np.int64)


def load_mnist():
    """Downloads MNIST if needed. Returns (train images, labels), (test images, labels)."""
    download_mnist()
    images, labels = "images-idx3-ubyte.gz", "labels-idx1-ubyte.gz"
    return tuple(
        (
            extract_images(os.path.join(DATA_DIR, f"{part}-{images}")),
            extract_labels(os.path.join(DATA_DIR, f"{part}-{labels}")),
        )
        for part in ("train", "t10k")
    )


def one_hot(labels):
    return np.eye(10, dtype=np.float32)[labels]


def init_layer_params(layer, rng):
    """Match the PyTorch init_network_params helper (uniform -1..1)."""
    weights_out_in = [
        [rng.uniform(-1.0, 1.0) for _ in range(layer.num_input_tensors)]
        for _ in range(layer.num_output_tensors)
    ]
    # TensorOps expects (in, out) weights for x @ W.
    weights_in_out = [list(col) for col in zip(*weights_out_in)]
    layer.output_weights.values = weights_in_out
    layer.output_bias.values = [
        [rng.uniform(-1.0, 1.0) for _ in range(layer.num_output_tensors)]
    ]


def init_model_params(model, seed=42):
    rng = random.Random(seed)
    for layer in model.model_layers:
        init_layer_params(layer, rng)


class MNISTModel(SequentialModel):
    def __init__(
        self,
        num_hidden_layers: int,
        num_hidden_nodes: int,
        loss_criterion,
        activation_function=LeakyReLU,
        *,
        batch_size: int = 1,
        device=None,
        input_features: int = 784,
    ) -> None:
        super().__init__(
            loss_criterion, None, batch_size=batch_size, device=device
        )
        self.activation_function = activation_function
        self.num_hidden_layers = num_hidden_layers
        with self.context:
            self.add_layer(input_features, num_hidden_nodes, self.activation_function)
            for _ in range(self.num_hidden_layers):
                self.add_layer(
                    num_hidden_nodes, num_hidden_nodes, self.activation_function
                )
            # Apply activation on the output layer to match the PyTorch example.
            self.add_layer(num_hidden_nodes, 10, self.activation_function)
            # CrossEntropyLoss expects (logits, target).
            self.loss = self.loss_criterion(
                self.model_output_layer.layer_output, self.targets
            )
        self.input_tensor = self.model_input_layer.layer_input_tensors


def train(model, optim, images, labels, epochs, rng):
    """Trains on full batches in a random order. Yields the epoch, the batch and the loss."""
    inputs, targets = model.input_tensor, model.targets
    wanted = one_hot(labels)
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(images))
        # The graph has a fixed batch size, so the last few images of each epoch are left out.
        for batch, start in enumerate(range(0, len(images) - model.batch_size + 1, model.batch_size)):
            chosen = order[start : start + model.batch_size]
            inputs.values = images[chosen]
            targets.values = wanted[chosen]
            model.context.forward()
            model.backward(device_optim=optim)
            yield epoch, batch, model.loss


def accuracy(model, images, labels, run=None):
    """The share of images that the model gets right. `run` can be another form of the same model."""
    model.eval()
    run = run or model
    correct = 0
    for start in range(0, len(images), model.batch_size):
        batch = images[start : start + model.batch_size]
        full = np.zeros((model.batch_size, *images.shape[1:]), np.float32)
        full[: len(batch)] = batch
        predicted = run(full).argmax(1).values[: len(batch)]
        correct += int((predicted == labels[start : start + len(batch)]).sum())
    return correct / len(images)


def save_onnx(model, path, device):
    """Saves the model, loads it back, and compares it with ONNX Runtime if that is installed."""
    from tensorops.onnx import export_onnx, import_onnx

    model.eval()
    export_onnx(model, path)
    print(f"Saved {path}")
    loaded = import_onnx(path, device=device)
    try:
        import onnxruntime
    except ImportError:
        return loaded
    x = np.random.default_rng(0).random(model.input_tensor.shape, np.float32)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    [theirs] = session.run(None, {session.get_inputs()[0].name: x})
    far = np.abs(loaded(x).values - theirs).max() / np.abs(theirs).max()
    print(f"Largest relative difference from ONNX Runtime: {far:.1e}")
    return loaded


def run_smoke_test(device, onnx_path=None):
    """Run a deterministic two-sample training step without downloading MNIST."""
    random.seed(42)
    x = [
        [(i + 1) / (8.0 * 1000.0) for i in range(8)],
        [(8 - i) / (8.0 * 1000.0) for i in range(8)],
    ]
    y = [[0.0] * 10, [0.0] * 10]
    y[0][2] = 1.0
    y[1][7] = 1.0
    model = MNISTModel(
        1,
        4,
        CrossEntropyLoss(),
        batch_size=2,
        activation_function=LeakyReLU,
        device=device,
        input_features=8,
    )
    init_model_params(model, seed=42)
    model.train()
    optimiser = AdamW(model.get_weights(), lr=2e-4, weight_decay=0.01)
    inputs = model.model_input_layer.layer_input_tensors
    targets = model.targets
    inputs.values = x
    targets.values = y
    model.context.forward(recompute=True)
    loss_before = model.loss.item()
    logits_before = model.model_output_layer.layer_output.flat[:10].tolist()
    parameter_sum_before = sum(
        sum(float(value) for value in parameter.flat) for parameter in model.get_weights()
    )
    model.zero_grad()
    model.backward()
    grad_max = max(
        max(abs(float(value)) for value in parameter.grads.flat)
        for parameter in model.get_weights()
        if parameter.grads is not None
    )
    optimiser.step()
    model.context.forward(recompute=True)
    loss_after = model.loss.item()
    parameter_sum = sum(
        sum(float(value) for value in parameter.flat) for parameter in model.get_weights()
    )
    print(
        json.dumps(
            {
                "loss_before": loss_before,
                "grad_max": grad_max,
                "loss_after": loss_after,
                "parameter_sum": parameter_sum,
                "logits": logits_before,
                "parameter_sum_before": parameter_sum_before,
                "device": device.value,
            },
            sort_keys=True,
        )
    )
    if onnx_path:
        save_onnx(model, onnx_path, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="one tiny step, without downloading MNIST")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="cpu or metal; the GPU if there is one")
    parser.add_argument("--onnx", metavar="FILE", help="save the trained model, and test what was saved")
    args = parser.parse_args()
    device = usable(args.device)
    if args.smoke:
        run_smoke_test(device, args.onnx)
        return

    (train_images, train_labels), (test_images, test_labels) = load_mnist()
    model = MNISTModel(2, 256, CrossEntropyLoss(), batch_size=BATCH_SIZE, device=device)
    init_model_params(model, seed=args.seed)
    optim = AdamW(model.get_weights(), lr=2e-4, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    for epoch, batch, loss in train(model, optim, train_images, train_labels, args.epochs, rng):
        if batch == 0:
            if epoch % 10 == 0:
                print(f"Epoch {epoch + 1}")
            print(f"Loss: {loss.item():.4f}")
    print(f"Test Accuracy: {accuracy(model, test_images, test_labels):.4f}")
    if args.onnx:
        loaded = save_onnx(model, args.onnx, device)
        print(f"Test Accuracy of the saved model: {accuracy(model, test_images, test_labels, loaded):.4f}")


if __name__ == "__main__":
    main()
