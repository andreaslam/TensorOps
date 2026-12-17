"""Random numbers, and dropout, which needs them."""

import numpy as np
import pytest
from gpu import needs_metal
from tensorops.tensorops_core import compile_count

from tensorops import lazy, rng
from tensorops.device import default
from tensorops.loss import MSELoss
from tensorops.tensor import Dropout, Tensor, TensorContext
from tensorops.utils.models import SequentialModel


def bits(*shape, device=None):
    return lazy.read(rng.random_bits(shape, device or default().value))


@pytest.mark.parametrize(
    "key, counter, want",
    [  # Published with the generator, in the tests of the Random123 library.
        ((0, 0), (0, 0), (0x6B200159, 0x99BA4EFE)),
        ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), (0x1CB996FC, 0xBB002BE7)),
        ((0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), (0xC4923A9C, 0x483DF7A0)),
    ],
)
def test_threefry(key, counter, want):
    words = [lazy.data(np.array([v], np.uint32)) for v in (*key, *counter)]
    got = rng.threefry(words[:2], words[2:])
    assert tuple(int(lazy.read(v)[0]) for v in got) == want


def test_same_seed_same_numbers():
    rng.seed(7)
    first, second = bits(3, 5), bits(3, 5)
    assert first.dtype == np.uint32 and first.shape == (3, 5)
    assert not np.array_equal(first, second)
    rng.seed(7)
    np.testing.assert_array_equal(bits(3, 5), first)
    rng.seed(8)
    assert not np.array_equal(bits(3, 5), first)


@needs_metal
def test_every_device_gives_the_same_numbers():
    results = []
    for device in ("cpu", "metal"):
        rng.seed(3)
        results.append(bits(1000, device=device))
    np.testing.assert_array_equal(*results)


def test_numbers_are_spread_evenly():
    rng.seed(0)
    values = bits(100_000)
    assert len(np.unique(values)) > 99_990
    for bit in range(32):
        assert abs(((values >> np.uint32(bit)) & 1).mean() - 0.5) < 0.01
    a, b = values[:-1] / 2**32, values[1:] / 2**32
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


@pytest.mark.parametrize("bad", [-1, 2**32, 1.5])
def test_bad_seeds_raise(bad):
    with pytest.raises(ValueError, match="seed"):
        rng.seed(bad)


def test_dropout_keeps_the_mean():
    rng.seed(0)
    out = Dropout(Tensor(np.ones(100_000)), 0.25).values
    assert abs((out != 0).mean() - 0.75) < 0.01
    np.testing.assert_allclose(out[out != 0], 1 / 0.75, rtol=1e-6)


@pytest.mark.parametrize("read_first", [True, False])
def test_dropout_gradient_uses_the_same_mask(read_first):
    x = Tensor(np.full(1000, 2.0), requires_grad=True)
    y = Dropout(x)
    if read_first:
        y.compute()
    y.sum().backward()
    np.testing.assert_array_equal(x.grads.values, y.values / 2)


def test_dropout_changes_every_step():
    with TensorContext() as context:
        x = Tensor(np.ones(1000))
        y = Dropout(x, 0.3)
    seen = [y.values]
    before = compile_count()
    for _ in range(3):
        context.forward()
        seen.append(y.values)
    assert len({v.tobytes() for v in seen}) == 4
    assert compile_count() == before


def test_dropout_rates():
    x = Tensor([1.0, np.inf, -3.0])
    np.testing.assert_array_equal(Dropout(x, 0).values, x.values)
    np.testing.assert_array_equal(Dropout(x, 1).values, [0, 0, 0])
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="Dropout"):
            Dropout(x, bad)


def test_eval_switches_dropout_off():
    model = SequentialModel(MSELoss(), batch_size=2)
    model.add_layer(50, 50, Dropout)
    model.add_layer(50, 3, None)
    x = np.ones((2, 50), np.float32)
    weights = [np.array(w.values) for w in model.weights]
    want = (x @ weights[0] + weights[1]) @ weights[2] + weights[3]
    assert not np.allclose(model(x).values, want, rtol=1e-3)
    model.eval()
    np.testing.assert_allclose(model(x).values, want, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(model(x).values, model(x).values)
    model.train()
    assert not np.array_equal(model(x).values, model(x).values)


def test_gradients_pass_through_dropout_that_is_off():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Dropout(x * 3)
    y.training = False
    y.rebuild()
    (y * y).sum().backward()
    np.testing.assert_allclose(x.grads.values, [18, 36])
