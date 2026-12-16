"""Everything that exists only for speed must still give the right answers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
import mnist_step  # noqa: E402


def test_training_step_matches_pytorch():
    torch = pytest.importorskip("torch")
    step = mnist_step.build_step()
    data = mnist_step.starting_data(step)
    weights = [torch.tensor(data[n]).requires_grad_() for n in step.weights]
    x, labels = torch.tensor(data[step.x]), torch.tensor(data[step.y]).argmax(1)
    optimiser = torch.optim.AdamW(
        weights,
        lr=mnist_step.LEARNING_RATE,
        weight_decay=mnist_step.WEIGHT_DECAY,
    )
    for loss, _ in mnist_step.train(3):
        h = x
        for w, b in zip(weights[::2], weights[1::2]):
            h = torch.nn.functional.leaky_relu(h @ w + b, 0.01)
        want = torch.nn.functional.cross_entropy(h, labels)
        optimiser.zero_grad()
        want.backward()
        optimiser.step()
        np.testing.assert_allclose(loss, want.item(), rtol=1e-4)
