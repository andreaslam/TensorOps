"""Convolution and pooling, compared with PyTorch."""

import numpy as np
import pytest

from tensorops import lazy
from tensorops.device import default
from tensorops.lazy import ShapeError
from tensorops.tensor import AveragePool, Conv, MaxPool, Tensor

torch = pytest.importorskip("torch")
F = torch.nn.functional

# batch, channels in and out, image, size, stride, padding, dilation, groups
CASES = [
    (2, 3, 4, (9, 10), 3, 1, 0, 1, 1),
    (2, 4, 6, (10, 11), 3, 2, 1, 1, 2),
    (1, 4, 4, (12, 13), 3, 1, 2, 2, 4),
    (2, 3, 5, (7, 8), 1, 1, 0, 1, 1),
    (2, 3, 5, (7, 7), 7, 1, 3, 1, 1),
    (1, 2, 3, (5, 5), 3, 1, 3, 3, 1),
    (2, 3, 4, (11,), 3, 2, 1, 1, 1),
    (1, 2, 3, (5, 6, 7), 2, 1, 1, 1, 1),
    (1, 2, 2, (8, 9), (2, 3), (1, 2), (1, 0), (2, 1), 1),
]


def normal(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def compare(ours, theirs, inputs, their_inputs):
    """Outputs, and the gradients of the sum of their squares."""
    np.testing.assert_allclose(ours.values, theirs.detach().numpy(), rtol=1e-5, atol=1e-5)
    (ours * ours).sum().backward()
    (theirs * theirs).sum().backward()
    for x, want in zip(inputs, their_inputs, strict=True):
        want = want.grad.numpy()
        np.testing.assert_allclose(x.grads.values, want, rtol=1e-5, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("case", CASES)
def test_conv_matches_pytorch(case, bias):
    batch, into, out, image, size, stride, padding, dilation, groups = case
    sizes = size if isinstance(size, tuple) else (size,) * len(image)
    arrays = [normal(batch, into, *image), normal(out, into // groups, *sizes, seed=1)]
    if bias:
        arrays.append(normal(out, seed=2))
    ours = [Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(a, requires_grad=True) for a in arrays]
    conv = [F.conv1d, F.conv2d, F.conv3d][len(image) - 1]
    settings = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
    compare(Conv(*ours, **settings), conv(*theirs, **settings), ours, theirs)


@pytest.mark.parametrize("image", [(11,), (9, 10), (5, 6, 7)])
@pytest.mark.parametrize("size, stride, padding", [(2, None, 0), (3, 1, 1), (3, 2, 1), (2, 3, 0), (3, 3, 0)])
@pytest.mark.parametrize("kind", ["max", "average"])
def test_pools_match_pytorch(kind, image, size, stride, padding):
    values = normal(2, 3, *image)
    x, tx = Tensor(values, requires_grad=True), torch.tensor(values, requires_grad=True)
    name = f"{'max' if kind == 'max' else 'avg'}_pool{len(image)}d"
    theirs = getattr(F, name)(tx, size, stride, padding)
    ours = (MaxPool if kind == "max" else AveragePool)(x, size, stride, padding)
    compare(ours, theirs, [x], [tx])


def test_max_pool_with_dilation():
    values = normal(2, 3, 9, 10)
    want = F.max_pool2d(torch.tensor(values), 3, 2, 1, 2).numpy()
    np.testing.assert_array_equal(MaxPool(Tensor(values), 3, 2, 1, 2).values, want)


def test_max_pool_ignores_padding():
    values = -1 - np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    got = MaxPool(Tensor(values), 3, 2, 1).values
    np.testing.assert_array_equal(got, [[[[-1, -2], [-5, -6]]]])


def test_window_larger_than_image_raises():
    image, weights = Tensor(np.zeros((1, 1, 3, 3))), Tensor(np.zeros((1, 1, 5, 5)))
    for make in (lambda: Conv(image, weights), lambda: MaxPool(image, 5), lambda: AveragePool(image, 5)):
        with pytest.raises(ShapeError, match=r"\(5, 5\).*\(3, 3\)"):
            make()


@pytest.mark.parametrize(
    "shapes, settings, problem",
    [
        ([(1, 3, 8, 8), (4, 2, 3, 3)], {}, r"Conv: .*\(1, 3, 8, 8\).*\(4, 2, 3, 3\)"),
        ([(1, 4, 8, 8), (3, 2, 3, 3)], {"groups": 2}, r"Conv: .*\(3, 2, 3, 3\)"),
        ([(1, 3, 8, 8), (4, 3, 3)], {}, r"Conv: .*\(4, 3, 3\)"),
        ([(3, 8), (4, 3)], {}, "Conv: "),
        ([(1, 3, 8, 8), (4, 3, 3, 3), (1, 4)], {}, r"Conv: .*bias.*\(1, 4\)"),
    ],
)
def test_shapes_that_do_not_fit_raise(shapes, settings, problem):
    with pytest.raises(ShapeError, match=problem):
        Conv(*[Tensor(np.zeros(s)) for s in shapes], **settings)


@pytest.mark.parametrize("shape", [(), (8,), (3, 8)])
def test_pools_need_images(shape):
    for pool in (MaxPool, AveragePool):
        with pytest.raises(ShapeError, match=f"{pool.__name__}: "):
            pool(Tensor(np.zeros(shape)), 2)


@pytest.mark.parametrize("settings", [{"stride": 0}, {"padding": -1}, {"dilation": 0}, {"stride": (1, 1, 1)}])
def test_bad_settings_raise(settings):
    [name] = settings
    with pytest.raises(ValueError, match=f"Conv: {name}"):
        Conv(Tensor(np.zeros((1, 1, 8, 8))), Tensor(np.zeros((1, 1, 3, 3))), **settings)


def test_padded_conv_runs_in_blocks(monkeypatch):
    """The innermost loop must not ask which pixels are padding, or the CPU cannot run it in blocks."""
    sources, real = [], lazy.run_graph

    def record(g, targets, arrays, device):
        sources.append(g.source(targets, device="cpu"))
        return real(g, targets, arrays, device)

    monkeypatch.setattr(lazy, "run_graph", record)
    x, w = Tensor(normal(1, 32, 14, 14)), Tensor(normal(64, 32, 3, 3))
    Conv(x, w, padding=1).compute()
    [source] = sources
    sums = [f for f in source.split("static ") if "fmaf(" in f]
    assert sums and not any("if (" in f for f in sums)


def test_runs_on_the_default_device():
    assert Conv(Tensor(normal(1, 1, 4, 4)), Tensor(normal(1, 1, 3, 3))).device == default()


@pytest.mark.parametrize("pool", [MaxPool, AveragePool])
def test_pool_padding_above_half_the_window_raises(pool):
    with pytest.raises(ShapeError, match=f"{pool.__name__}: .*padding"):
        pool(Tensor(normal(1, 1, 8, 8)), 3, 1, 2)
    with pytest.raises(RuntimeError):  # The same rule as in PyTorch.
        F.max_pool2d(torch.zeros(1, 1, 8, 8), 3, 1, 2)


@pytest.mark.parametrize("stride", [1.5, (1.5, 1.5), (1, 1.5), "2"])
def test_settings_must_be_whole_numbers(stride):
    with pytest.raises(ValueError, match="Conv: stride"):
        Conv(Tensor(normal(1, 1, 8, 8)), Tensor(normal(1, 1, 3, 3)), stride=stride)
