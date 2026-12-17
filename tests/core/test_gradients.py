"""Gradients, against PyTorch and against nudging each input up and down."""

import numpy as np
import pytest
import torch
from helpers import DEVICES, full, layer, matmul, run_many
from tensorops.tensorops_core import Graph

pytestmark = pytest.mark.parametrize("device", DEVICES)

STEP = 1e-2


def total(g, x):
    """The sum of every element, with shape []."""
    s = g.op("ReduceSum", [x], list(range(len(g.shape(x)))))
    return g.op("Reshape", [s], [])


def check_grad(build, torch_fn, *arrays, device, numeric=True):
    """Compares the gradient of sum(build(...) * weights) for every f32 input.

    The weights are random but fixed, so a gradient that lands in the wrong place changes the answer.
    """
    arrays = [np.asarray(a) for a in arrays]
    tensors = [torch.tensor(a, requires_grad=a.dtype == np.float32) for a in arrays]
    y = torch_fn(*tensors)
    weights = np.random.default_rng(1).normal(size=tuple(y.shape)).astype(np.float32)
    (y * torch.tensor(weights)).sum().backward()
    wanted = [i for i, a in enumerate(arrays) if a.dtype == np.float32]

    def loss(g, *nodes):
        return total(g, g.op("Mul", [build(g, *nodes[:-1]), nodes[-1]]))

    def with_gradients(g, *nodes):
        out = loss(g, *nodes)
        return [out, *g.grad(out, [nodes[i] for i in wanted])]

    _, *grads = run_many(with_gradients, *arrays, weights, device=device)
    for i, got in zip(wanted, grads):
        assert got.shape == arrays[i].shape
        np.testing.assert_allclose(got, tensors[i].grad.numpy(), rtol=1e-5, atol=1e-6)
        if numeric:
            np.testing.assert_allclose(
                got, central_differences(loss, arrays, i, weights, device), rtol=2e-2, atol=1e-2
            )


def central_differences(loss, arrays, i, weights, device):
    out = np.zeros_like(arrays[i])
    for position in np.ndindex(arrays[i].shape):
        values = []
        for step in (STEP, -STEP):
            nudged = [a.copy() for a in arrays]
            nudged[i][position] += step
            values.append(run_many(lambda g, *n: [loss(g, *n)], *nudged, weights, device=device)[0])
        out[position] = (values[0] - values[1]) / (2 * STEP)
    return out


def f32(*values):
    return np.array(values, np.float32)


def spread(*shape):
    """Distinct values at least 0.1 apart, so that nudging one never changes their order."""
    n = int(np.prod(shape))
    values = (np.random.default_rng(0).permutation(n) - n / 2 + 0.25) / 8
    return values.astype(np.float32).reshape(shape)


A, B = spread(2, 3), spread(2, 3)[::-1].copy()


@pytest.mark.parametrize(
    "name, torch_fn", [("Add", torch.add), ("Mul", torch.mul), ("Max", torch.maximum)]
)
def test_binary(name, torch_fn, device):
    check_grad(lambda g, a, b: g.op(name, [a, b]), torch_fn, A, B, device=device)


def test_division(device):
    check_grad(lambda g, a, b: g.op("Div", [a, b]), torch.div, A, f32(1, -2, 4, 0.5, 3, -1).reshape(2, 3), device=device)


def test_max_shares_ties(device):
    a, b = f32(1, 2, 3), f32(1, 5, 0)
    check_grad(lambda g, a, b: g.op("Max", [a, b]), torch.maximum, a, b, device=device, numeric=False)


@pytest.mark.parametrize(
    "name, torch_fn, x",
    [
        ("Exp", torch.exp, f32(-1.5, 0, 0.7)),
        ("Log", torch.log, f32(0.5, 1, 3)),
        ("Sin", torch.sin, f32(-2, 0, 1.2)),
        ("Sqrt", torch.sqrt, f32(0.5, 1, 9)),
        ("Recip", torch.reciprocal, f32(-2, 0.5, 4)),
        ("Trunc", torch.trunc, f32(-1.5, 0.4, 2.5)),
    ],
)
def test_unary(name, torch_fn, x, device):
    check_grad(lambda g, x: g.op(name, [x]), torch_fn, x, device=device)


def test_where(device):
    cond = np.array([[True, False, True], [False, False, True]])
    check_grad(lambda g, c, a, b: g.op("Where", [c, a, b]), torch.where, cond, A, B, device=device)


X = spread(2, 3, 4)


@pytest.mark.parametrize("axes", [[0], [1], [0, 2], [0, 1, 2]])
def test_reduce_sum(axes, device):
    check_grad(
        lambda g, x: g.op("ReduceSum", [x], axes), lambda x: x.sum(axes, keepdim=True), X, device=device
    )


@pytest.mark.parametrize("axes", [[0], [1], [0, 2]])
def test_reduce_max(axes, device):
    check_grad(
        lambda g, x: g.op("ReduceMax", [x], axes), lambda x: x.amax(axes, keepdim=True), X, device=device
    )


def test_reduce_max_shares_ties(device):
    x = np.array([[3, 1, 3], [2, 2, 2]], np.float32)
    check_grad(
        lambda g, x: g.op("ReduceMax", [x], [1]),
        lambda x: x.amax(1, keepdim=True),
        x,
        device=device,
        numeric=False,
    )


@pytest.mark.parametrize("x", [f32(2, 0, 3), f32(0, 0, 3), f32(1, 2, 3)])
def test_reduce_prod(x, device):
    check_grad(
        lambda g, x: g.op("ReduceProd", [x], [0]), lambda x: x.prod(0, keepdim=True), x, device=device
    )


def test_reduce_prod_over_two_axes(device):
    x = np.array([[[1, 2], [0, 3]], [[2, 0.5], [1, 4]]], np.float32)
    check_grad(
        lambda g, x: g.op("ReduceProd", [x], [0, 2]),
        lambda x: x.prod(2, keepdim=True).prod(0, keepdim=True),
        x,
        device=device,
    )


@pytest.mark.parametrize(
    "name, arg, torch_fn",
    [
        ("Reshape", [4, 6], lambda x: x.reshape(4, 6)),
        ("Permute", [2, 0, 1], lambda x: x.permute(2, 0, 1)),
        ("Pad", [(1, 0), (0, 2), (1, 1)], lambda x: torch.nn.functional.pad(x, (1, 1, 0, 2, 1, 0))),
        ("Shrink", [(0, 2), (1, 2), (1, 4)], lambda x: x[:, 1:2, 1:4]),
        ("Stride", [1, 2, -3], lambda x: x[:, ::2].flip(2)[:, :, ::3]),
    ],
)
def test_movement(name, arg, torch_fn, device):
    check_grad(lambda g, x: g.op(name, [x], arg), torch_fn, X, device=device)


def test_expand(device):
    check_grad(
        lambda g, x: g.op("Expand", [x], [2, 5, 3]), lambda x: x.expand(2, 5, 3), spread(2, 1, 3), device=device
    )


@pytest.mark.parametrize("step", [3, -1, -2, 100, -(2**62)])
def test_stride(step, device):
    def reference(x):
        x = x if step > 0 else x.flip(0)
        return x[:: abs(step)]

    check_grad(lambda g, x: g.op("Stride", [x], [step]), reference, spread(7), device=device)


@pytest.mark.parametrize("index_type", [np.int32, np.int64])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_gather_with_repeated_index(axis, index_type, device):
    index = np.array([[1, 0], [1, 1]], index_type)

    def reference(x, i):
        picked = x.index_select(axis, i.flatten().long())
        return picked.reshape(*x.shape[:axis], 2, 2, *x.shape[axis + 1 :])

    check_grad(lambda g, x, i: g.op("Gather", [x, i], axis), reference, X, index, device=device)


def test_cast(device):
    check_grad(lambda g, x: g.op("Cast", [x], "f32"), lambda x: x * 1, A, device=device)


def test_integers_block_the_gradient(device):
    """x * float(int(x) / 2): only the first x gets a gradient."""

    def build(g, x):
        i = g.op("IDiv", [g.op("Cast", [x], "i32"), full(g, 2, "i32", [3])])
        return g.op("Mul", [x, g.op("Cast", [i], "f32")])

    check_grad(build, lambda x: x * torch.trunc(x.detach().trunc() / 2), f32(2.5, -4.5, 7.5), device=device)


def test_value_used_twice(device):
    check_grad(lambda g, x: g.op("Add", [g.op("Mul", [x, x]), x]), lambda x: x * x + x, A, device=device)


def test_two_layers(device):
    # With this seed no value is near the bend in leaky_relu, where nudging gives a meaningless slope.
    rng = np.random.default_rng(8)
    arrays = [rng.normal(size=s).astype(np.float32) for s in [(4, 3), (3, 5), (5,), (5, 2)]]
    check_grad(
        lambda g, x, w, b, v: matmul(g, layer(g, x, w, b), v),
        lambda x, w, b, v: torch.nn.functional.leaky_relu(x @ w + b, 0.01) @ v,
        *arrays,
        device=device,
    )


def test_max_of_a_recomputed_value(device):
    """The gradient looks for elements equal to the maximum, so every kernel must round x the same way."""

    def build(g, a, c):
        square = g.op("Expand", [g.op("Mul", [a, a])], [2])
        return g.grad(g.op("ReduceMax", [g.op("Add", [square, c])], [0]), [c])

    (got,) = run_many(build, f32(0.3), f32(0.8, 0.3), device=device)
    np.testing.assert_array_equal(got, f32(1, 0))


@pytest.mark.parametrize("x", [f32(0, 3), f32(2, 0, 3), f32(0, 0, 3), f32(1, 2, 3)])
def test_second_derivative_of_product(x, device):
    def build(g, x, row):
        (first,) = g.grad(total(g, g.op("ReduceProd", [x], [0])), [x])
        return g.grad(total(g, g.op("Mul", [first, row])), [x])

    want = torch.autograd.functional.hessian(lambda x: x.prod(), torch.tensor(x)).numpy()
    for i, row in enumerate(np.eye(len(x), dtype=np.float32)):
        np.testing.assert_allclose(run_many(build, x, row, device=device)[0], want[i], rtol=1e-6)


def test_second_derivative(device):
    def build(g, x):
        cube = g.op("Mul", [g.op("Mul", [x, x]), x])
        (first,) = g.grad(total(g, cube), [x])
        return g.grad(total(g, first), [x])

    x = f32(-1, 0, 2.5)
    np.testing.assert_allclose(run_many(build, x, device=device)[0], 6 * x, rtol=1e-6)


def test_unused_input_gets_zeros(device):
    (got,) = run_many(lambda g, x, y: g.grad(total(g, x), [y]), f32(1, 2), A, device=device)
    np.testing.assert_array_equal(got, np.zeros_like(A))


def test_gradient_of_the_loss_itself(device):
    (got,) = run_many(lambda g, x: g.grad(x, [x]), f32(4), device=device)
    np.testing.assert_array_equal(got, f32(1))


def test_bad_requests(device):
    g = Graph()
    x, i = g.buffer([2], "f32"), g.buffer([1], "i32")
    with pytest.raises(ValueError, match="one element"):
        g.grad(x, [x])
    with pytest.raises(ValueError, match="i32"):
        g.grad(i, [x])
    with pytest.raises(ValueError, match="i32"):
        g.grad(total(g, x), [i])
    with pytest.raises(ValueError, match="Assign"):
        g.grad(total(g, g.op("Assign", [x, g.op("Exp", [x])])), [x])
    with pytest.raises(ValueError, match="999"):
        g.grad(total(g, x), [999])


def test_detach_blocks_the_gradient(device):
    """x * detach(x): only the first x gets a gradient."""
    check_grad(
        lambda g, x: g.op("Mul", [x, g.op("Detach", [x])]),
        lambda x: x * x.detach(),
        f32(2, 3),
        device=device,
        numeric=False,
    )


def test_detached_loss_has_zero_gradient(device):
    def build(g, x):
        return g.grad(total(g, g.op("Detach", [x])), [x])

    np.testing.assert_array_equal(run_many(build, f32(2, 3), device=device)[0], [0, 0])


def test_detach_costs_no_kernel(device):
    def kernels(detach):
        g = Graph()
        y = g.op("Exp", [g.buffer([4], "f32")])
        y = g.op("Detach", [y]) if detach else y
        return g.kernel_count([g.op("Add", [y, full(g, 1.0, "f32", [4])])])

    assert kernels(True) == kernels(False) == 1


def test_detach_keeps_any_type(device):
    x = np.array([1, 2], np.int64)
    got = run_many(lambda g, x: [g.op("Detach", [x])], x, device=device)[0]
    assert got.dtype == np.int64 and got.tolist() == [1, 2]
