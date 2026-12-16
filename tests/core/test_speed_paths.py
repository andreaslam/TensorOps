"""Everything that exists only for speed must still give the right answers."""

import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import DEVICES, layer, run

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


@pytest.mark.parametrize("device", ["cpu", "cpu-nofuse"])
@pytest.mark.parametrize("width", [1, 3, 10, 16, 17, 250])
def test_layers_that_do_not_fill_a_block(width, device):
    """Outputs are computed 4 rows by 16 columns at a time, and these sizes leave some over."""
    rng = np.random.default_rng(width)
    for batch in (1, 3, 4, 5, 17):
        x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((batch, 20), (20, width), (width,)))
        y = x @ w + b
        want = np.where(y > 0, y, 0.01 * y)
        np.testing.assert_allclose(run(layer, x, w, b, device=device), want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name, reference", [("ReduceSum", np.sum), ("ReduceMax", np.max), ("ReduceProd", np.prod)])
def test_reduces_that_do_not_fill_the_lanes(name, reference, device):
    """Neighbours are added up in 4 separate totals, and these sizes leave some over."""
    for size in range(1, 14):
        x = np.random.default_rng(size).uniform(0.5, 1.5, (5, size)).astype(np.float32)
        got = run(lambda g, x: g.op(name, [x], [1]), x, device=device)
        np.testing.assert_allclose(got, reference(x, axis=1, keepdims=True), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_a_sum_of_negative_zeros_keeps_its_sign(device):
    x = np.full((5, 11), -0.0, np.float32)
    got = run(lambda g, x: g.op("ReduceSum", [x], [1]), x, device=device)
    assert np.signbit(got).all()


@pytest.mark.parametrize("device", DEVICES)
def test_nan_wins_a_maximum_from_anywhere(device):
    x = np.tile(np.arange(11, dtype=np.float32), (11, 1))
    np.fill_diagonal(x, np.nan)
    assert np.isnan(run(lambda g, x: g.op("ReduceMax", [x], [1]), x, device=device)).all()
