"""Every Tensor operator, compared with PyTorch: values, gradients and errors."""

import os
import pickle
import re
import subprocess
import sys

import numpy as np
import pytest
import torch
from gpu import needs_metal
from tensorops.tensorops_core import devices

from tensorops import device, lazy
from tensorops.device import TensorOpsDevice
from tensorops.lazy import ShapeError
from tensorops.tensor import Max, Min, StopGrad, Tensor, TensorContext, eye, ones, repeat, zeros


def check(ours, theirs, *arrays, atol=1e-6, grads=True):
    """Compares fn(*tensors), and the gradient of its weighted sum for each input."""
    arrays = [np.asarray(a, np.float32) for a in arrays]
    mine = [Tensor(a) for a in arrays]
    other = [torch.tensor(a, requires_grad=True) for a in arrays]
    got, want = ours(*mine), theirs(*other)
    assert got.shape == tuple(want.shape)
    np.testing.assert_allclose(got.values, want.detach().numpy(), rtol=1e-5, atol=atol)
    if not grads:
        return
    # Weights that differ, so that a gradient that lands in the wrong place is noticed.
    weights = np.random.default_rng(1).uniform(1, 2, want.shape).astype(np.float32)
    (got * weights).sum().backward()
    (want * torch.tensor(weights)).sum().backward()
    for a, b in zip(mine, other):
        np.testing.assert_allclose(a.grads.values, b.grad.numpy(), rtol=1e-5, atol=atol)


def spread(*shape):
    n = int(np.prod(shape))
    return ((np.random.default_rng(0).permutation(n) - n / 2 + 0.25) / 8).astype(np.float32).reshape(shape)


BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}
SHAPES = [((3,), (3,)), ((2, 3), (2, 3)), ((1, 3), (2, 1)), ((2, 3), (3,)), ((2, 3), (1,))]


@pytest.mark.parametrize("shapes", SHAPES)
@pytest.mark.parametrize("name", BINARY)
def test_binary(name, shapes):
    check(BINARY[name], BINARY[name], *(spread(*s) for s in shapes))


@pytest.mark.parametrize("name", BINARY)
def test_binary_with_a_number_on_either_side(name):
    fn = BINARY[name]
    check(lambda x: fn(x, 2), lambda x: fn(x, 2), spread(2, 3))
    check(lambda x: fn(2, x), lambda x: fn(2, x), spread(2, 3))


def test_a_numpy_number_is_a_plain_number():
    assert (Tensor([1.0, 2.0]).sum() * np.float32(2)).shape == ()


def test_binary_with_a_numpy_array_on_the_left():
    out = np.ones((2, 3), np.float32) - Tensor(spread(2, 3))
    assert isinstance(out, Tensor) and out.shape == (2, 3)


UNARY = {
    "exp": lambda x: x.exp(),
    "sin": lambda x: x.sin(),
    "cos": lambda x: x.cos(),
    "tanh": lambda x: x.tanh(),
    "sigmoid": lambda x: x.sigmoid(),
    "relu": lambda x: x.relu(),
    "abs": abs,
    "neg": lambda x: -x,
}


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    check(UNARY[name], UNARY[name], [-3, -0.7, -0.1, -1e-4, 0, 1e-4, 0.15, 0.25, 1.2, 3])


def test_other_activations():
    x = [-3, -0.5, 0, 0.5, 3]
    f = torch.nn.functional
    check(lambda x: x.leaky_relu(), f.leaky_relu, x)
    check(lambda x: x.leaky_relu(0.2), lambda x: f.leaky_relu(x, 0.2), x)
    check(lambda x: x.ramp(), f.relu, x)
    check(lambda x: x.softplus(), f.softplus, x)


def test_logs():
    x = [0.5, 1, 2, 10]
    check(lambda x: x.log(), torch.log, x)
    check(lambda x: x.log(10), torch.log10, x)
    check(lambda x: x.log10(), torch.log10, x)
    check(lambda x: x.log2(), torch.log2, x)
    check(lambda x, b: x.log(b), lambda x, b: torch.log(x) / torch.log(b), x, [3])


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "softplus", "softmax", "relu"])
def test_large_inputs_give_no_nan(name):
    f = torch.nn.functional
    theirs = {"softplus": f.softplus, "softmax": lambda x: x.softmax(-1)}.get(name) or getattr(torch, name)
    check(lambda x: getattr(x, name)(), theirs, [-1000, -100, 0, 100])
    check(lambda x: getattr(x, name)(), theirs, [1000, 100, 0, -1])


def test_nan_is_never_hidden():
    for fn in [*UNARY.values(), lambda x: x.leaky_relu(), lambda x: x.softplus(), lambda x: x**3]:
        assert np.isnan(fn(Tensor([float("nan")])).item())
    assert Tensor([float("-inf"), float("inf")]).relu().tolist() == [0, float("inf")]


BASES = [-2, 0, 2, -1.5]


@pytest.mark.parametrize("power", [3, 2, 0.5, 0, -1, -2, -3, 1, 5, 2.5, -0.5])
def test_pow(power):
    check(lambda x: x**power, lambda x: x**power, BASES)
    check(lambda x: x ** Tensor([power]), lambda x: x ** torch.tensor([float(power)]), BASES)


def test_pow_gradient_for_both_inputs():
    check(lambda x, y: x**y, lambda x, y: x**y, [0.5, 1, 2, 3], [2, -1, 0.5, 3])
    check(lambda y: 2**y, lambda y: 2**y, [-1, 0, 0.5, 3])


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -3])
def test_reductions_along_an_axis(axis):
    x = spread(2, 3, 4)
    check(lambda x: x.sum(axis), lambda x: x.sum(axis), x)
    check(lambda x: Max(x, axis), lambda x: x.amax(axis), x)
    check(lambda x: Min(x, axis), lambda x: x.amin(axis), x)
    check(lambda x: x.max(axis, keepdims=True), lambda x: x.amax(axis, keepdim=True), x)
    check(lambda x: x.softmax(axis), lambda x: x.softmax(axis), x)


def test_reductions_of_everything():
    x = spread(2, 3)
    check(lambda x: x.sum(), lambda x: x.sum(), x)
    t = Tensor(x)
    assert (t.max(), t.min(), t.argmax()) == (x.max(), x.min(), x.argmax())
    assert isinstance(t.max(), float) and isinstance(t.argmax(), int)
    assert t.argmax(1).tolist() == x.argmax(1).tolist()
    assert t.argmax(0, keepdims=True).shape == (1, 3)


def test_max_shares_ties():
    check(lambda x: Max(x, 1), lambda x: x.amax(1), [[1, 1, 0], [2, 2, 2]])
    check(lambda x: Min(x, 1), lambda x: x.amin(1), [[1, 1, 3], [2, 2, 2]])


@pytest.mark.parametrize(
    "a, b", [((2, 3), (3, 4)), ((5, 2, 3), (3, 4)), ((5, 2, 3), (5, 3, 4)), ((1, 2, 3), (5, 3, 4))]
)
def test_matmul(a, b):
    check(lambda a, b: a @ b, lambda a, b: a @ b, spread(*a), spread(*b))


def test_shapes():
    x = spread(2, 3, 4)
    check(lambda x: x.reshape((-1, 6)), lambda x: x.reshape(-1, 6), x)
    check(lambda x: x.reshape(-1), lambda x: x.reshape(-1), x)
    check(lambda x: x.permute((2, 0, 1)), lambda x: x.permute(2, 0, 1), x)
    check(lambda x: x.unsqueeze(-1), lambda x: x.unsqueeze(-1), x)
    check(lambda x: x.unsqueeze(1), lambda x: x.unsqueeze(1), x)
    check(lambda x: x.expand((2, 5, 3)), lambda x: x.expand(2, 5, 3), spread(2, 1, 3))
    check(lambda x: x.squeeze(), lambda x: x.squeeze(0), spread(1, 3, 1))
    with pytest.raises(ShapeError, match="Squeeze"):
        Tensor(x).squeeze()


def test_detach():
    check(lambda x: x * x.detach(), lambda x: x * x.detach(), [2, 3])


def test_gradient_adds_up_until_cleared():
    x = Tensor([1.0, 2.0])
    (x * x).sum().backward()
    (x * 3).sum().backward()
    assert x.grads.tolist() == [5, 7]


def test_backward_needs_one_element_and_something_to_learn():
    with pytest.raises(RuntimeError, match="one element"):
        (Tensor([1.0, 2.0]) * 2).backward()
    with pytest.raises(RuntimeError, match="requires_grad"):
        (Tensor([1.0], requires_grad=False) * 2).backward()


def test_backward_uses_the_values_the_result_was_made_from():
    x = Tensor([3.0])
    y = (x * x).sum()
    x.values = [100.0]
    y.backward()
    assert x.grads.tolist() == [6]
    both = (y + x).sum()
    with pytest.raises(RuntimeError, match="changed"):
        both.backward()


@pytest.mark.parametrize(
    "build, words",
    [
        (lambda: Tensor([1, 2]) + Tensor([1, 2, 3]), ["Add", r"\(2,\)", r"\(3,\)", "lengths must match"]),
        (lambda: Tensor(np.ones((2, 3))) @ Tensor(np.ones((2, 3))), ["MatMul", r"\(2, 3\)"]),
        (lambda: Tensor([1, 2]) @ Tensor([1, 2]), ["MatMul", r"\(2,\)"]),
        (lambda: Tensor(np.ones((2, 3))).reshape((4,)), ["Reshape", r"\(2, 3\)", r"\(4,\)"]),
        (lambda: Tensor(np.ones((2, 3))).reshape((-1, 4)), ["Reshape", r"\(2, 3\)", r"\(-1, 4\)"]),
        (lambda: Tensor(np.ones((2, 3))).expand((4, 3)), ["Expand", r"\(2, 3\)", r"\(4, 3\)"]),
        (lambda: Tensor(np.ones((2, 3))).sum(2), ["Sum", "2", r"\(2, 3\)"]),
        (lambda: Max(Tensor(np.ones((0, 3))), 0), ["Max", r"\(0, 3\)"]),
        (lambda: Tensor(np.ones((2, 3))).permute((0, 0)), ["Permute", r"\(0, 0\)"]),
    ],
)
def test_bad_shapes_name_the_op_and_both_shapes(build, words):
    for word in words:
        with pytest.raises(ShapeError, match=word):
            build()


def test_only_inputs_can_be_given_values():
    with pytest.raises(TypeError, match="Add"):
        (Tensor([1.0]) + 1).values = [2.0]


@pytest.mark.parametrize(
    "values",
    [
        [[1, 2], [3, 4]],
        [(1.0, 2.0), (3.0, 4.0)],
        np.array([[1, 2], [3, 4]], np.uint8),
        np.array([[1, 2], [3, 4]], np.int64),
        np.array([[1, 2], [3, 4]], np.float64),
        np.array([[1, 0, 2, 0], [3, 0, 4, 0]], np.float32)[:, ::2],
    ],
)
def test_accepts_lists_and_arrays(values):
    t = Tensor(values)
    assert t.shape == (2, 2) and t.values.dtype == np.float32
    assert t.tolist() == [[1, 2], [3, 4]]


def test_refuses_what_it_cannot_hold():
    with pytest.raises(ValueError):
        Tensor([[1, 2], [3]])
    with pytest.raises(ValueError, match="exactly"):
        Tensor([2**24 + 1])
    for bad in ("text", None, {"a": 1}, np.array([1j])):
        with pytest.raises(TypeError):
            Tensor(bad)


def test_assigning_values():
    t = Tensor(np.zeros((2, 2)))
    t.values = [1, 2, 3, 4]  # A flat list keeps the shape, as it always has.
    assert t.tolist() == [[1, 2], [3, 4]]
    with pytest.raises(ShapeError, match=r"\(2, 2\).*\(4, 1\)"):
        t.values = [[1], [2], [3], [4]]
    with pytest.raises(ShapeError):
        t.values = [1, 2]
    t.shape = (4,)
    assert t.tolist() == [1, 2, 3, 4]


def test_reading():
    t = Tensor([[1, 2], [3, 4]])
    assert t.flat.tolist() == [1, 2, 3, 4]
    assert t.tolist(shaped=False) == [1, 2, 3, 4]
    assert t.head(3) == [1, 2, 3]
    assert len(t) == 4 and t.capacity == 4
    assert t[1, 0] == 3 and t[1, -1] == 4
    with pytest.raises(IndexError):
        t[2, 0]
    with pytest.raises(IndexError):
        t[0]
    assert np.asarray(t).shape == (2, 2)
    assert [list(row) for row in t] == [[1, 2], [3, 4]]
    assert (t.max_value(), t.min_value()) == (4, 1)
    copy = t.numpy(copy=True)
    copy[0, 0] = 9
    assert t[0, 0] == 1
    with pytest.raises(ValueError):
        t.values[0, 0] = 9
    assert Tensor(5).item() == 5 and Tensor(5).shape == (1,)
    with pytest.raises(ValueError, match="one element"):
        t.item()


def test_printing_does_not_compute(monkeypatch):
    y = Tensor([1.0, 2.0]) + 1

    def fail(*args):
        raise AssertionError("ran a program")

    with monkeypatch.context() as m:
        m.setattr(lazy, "run_graph", fail)
        assert "Add" in repr(y) and "(2,)" in repr(y)
    assert "2." in repr(y.compute())


def test_makers():
    assert zeros((2, 2)).tolist() == [[0, 0], [0, 0]]
    assert ones((2,)).tolist() == [1, 1]
    assert eye((2, 3)).tolist() == [[1, 0, 0], [0, 1, 0]]
    assert eye((2,)).tolist() == [[1, 0], [0, 1]]
    assert repeat(3, (2, 2)).tolist() == [[3, 3], [3, 3]]


def test_pickle(tmp_path):
    x = Tensor([1.0, 2.0], weight=True)
    y = (x * 2 + 1).sum()
    y.backward()
    y.save(tmp_path / "y.pkl")
    again = Tensor.load(tmp_path / "y.pkl")
    assert again.item() == y.item() == 8
    x2 = pickle.loads(pickle.dumps(x))
    assert x2.tolist() == [1, 2] and x2.weight and x2.grads is None


def test_devices():
    assert Tensor([1.0]).device is device.default()
    assert TensorOpsDevice("mps") is TensorOpsDevice.APPLE is TensorOpsDevice.METAL
    assert Tensor([1.0], device="cpu").to("cpu").device is TensorOpsDevice.CPU
    with pytest.raises(ValueError, match="cuda.*cpu.*metal"):
        Tensor([1.0], device="cuda")
    for ask in (lambda: TensorOpsDevice.OPENCL, lambda: TensorOpsDevice("OpenCL")):
        with pytest.raises(ValueError, match="removed"):
            ask()


@needs_metal
@pytest.mark.parametrize("name", ["mps", "metal", TensorOpsDevice.APPLE, TensorOpsDevice.METAL])
def test_metal_gives_the_same_numbers(name):
    def work(device):
        x = Tensor([[1.0, -2.0], [0.5, 4.0]], device=device)
        y = ((x @ x).tanh() * 3 + x.softmax()).sum()
        y.backward()
        assert x.grads.node.device == y.node.device == TensorOpsDevice(device).value
        return [y.item(), *x.grads.flat]

    np.testing.assert_allclose(work(name), work("cpu"), rtol=1e-5)


def test_metal_without_a_gpu(monkeypatch):
    def no_gpu(*_):
        raise RuntimeError("no GPU was found; use CPU")

    monkeypatch.setattr(device, "devices", lambda: ["cpu"])
    monkeypatch.setattr(device, "Array", no_gpu)
    monkeypatch.delenv("TENSOROPS_DEVICE", raising=False)
    assert Tensor([1.0]).device is TensorOpsDevice.CPU
    with pytest.raises(RuntimeError, match="^METAL is not available: no GPU was found; use CPU$"):
        Tensor([1.0], device="metal")


def test_the_environment_sets_the_default():
    code = "from tensorops.tensor import Tensor; print((Tensor([1.0]) + 1).device.name)"

    def run(name):
        env = os.environ | {"TENSOROPS_DEVICE": name}
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    for name in devices():
        assert run(name).stdout == name.upper() + "\n"
    assert run("").stdout == devices()[-1].upper() + "\n"
    wrong = run("gpu")
    assert wrong.returncode and re.search("gpu.*cpu.*metal", wrong.stderr)


@needs_metal
def test_to_copies_the_numbers():
    x = Tensor([1.0, 2.0], device="cpu", weight=True)
    before = x * 2
    assert x.to("metal") is x
    after = x * 2
    assert (before.device, after.device) == (TensorOpsDevice.CPU, TensorOpsDevice.METAL)
    assert (before.node.device, after.node.device) == ("cpu", "metal")
    x.values = [5.0, 6.0]
    assert (x * 2).node.device == "metal"
    x.shape = (2, 1)
    assert x.node.device == "metal" and x.tolist() == [[5], [6]]
    assert before.tolist() == after.tolist() == [2, 4]


def test_to_refuses_a_computed_tensor():
    with pytest.raises(TypeError, match="Add.*moved"):
        (Tensor([1.0]) + 1).to("cpu")


@needs_metal
def test_devices_do_not_mix():
    here, there = Tensor([1.0], device="cpu"), Tensor([1.0], device="metal")
    with pytest.raises(ValueError, match="Add.*CPU.*METAL"):
        here + there
    with pytest.raises(ValueError, match="CPU.*METAL"):
        here.set(there)
    assert here.tolist() == [1]
    assert (here + there.numpy()).tolist() == [2]


def test_a_detached_total_forgets_the_batches():
    import gc
    import weakref

    w = Tensor([2.0])
    total, batches = Tensor(0.0, requires_grad=False), []
    for i in range(6):
        x = Tensor(np.full(1000, float(i)), requires_grad=False)
        loss = (w * x).sum()
        if i % 2:
            loss.item()
        total = total + loss.detach()
        batches.append(weakref.ref(x.node))
    del x, loss
    assert total.item() == 2000 * 15
    gc.collect()
    assert [b() for b in batches] == [None] * 6


@pytest.mark.parametrize("detach_first", [True, False])
def test_a_detached_loss_forgets_its_batch_once_the_loss_is_known(detach_first):
    import weakref

    x = Tensor(np.ones(1000), requires_grad=False)
    batch, loss = weakref.ref(x.node), (Tensor([2.0]) * x).sum()
    if detach_first:
        total = Tensor(1.0) + loss.detach()
    assert loss.item() == 2000
    if not detach_first:
        total = Tensor(1.0) + loss.detach()
    del x, loss
    assert batch() is None and total.item() == 2001


def test_a_detached_value_as_a_new_start():
    x = Tensor([3.0])
    y = (x * x).detach()
    y.requires_grad = True
    loss = (y * y * x).sum()
    assert loss.item() == 243
    loss.backward()
    assert (y.grads.item(), x.grads.item()) == (54, 81)


def test_an_input_behind_a_detach_gets_no_gradient():
    x, y = Tensor([2.0]), Tensor([3.0])
    with TensorContext():
        (x * StopGrad(y * y)).backward()
    assert x.grads.item() == 9 and y.grads is None
