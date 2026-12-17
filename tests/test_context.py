"""TensorContext: build once, put new data in, run again."""

import copy
import pickle

import numpy as np
import pytest
import torch
from gpu import DEVICES, needs_metal
from tensorops.tensorops_core import compile_count, devices

from tensorops.device import TensorOpsDevice, default
from tensorops.lazy import ShapeError
from tensorops.tensor import Tensor, TensorContext, zeros


@pytest.mark.parametrize("read_first", [False, True])
def test_new_values_arrive_with_forward(read_first):
    with TensorContext() as context:
        x, w = Tensor([1.0, 2.0]), Tensor([3.0, 4.0])
        y = x * w
    if read_first:
        assert y.tolist() == [3, 8]
    x.values = [10.0, 20.0]
    assert y.tolist() == [3, 8]
    context.forward(recompute=False)
    assert y.tolist() == [3, 8]
    context.forward()
    assert y.tolist() == [30, 80]


def test_a_second_round_compiles_nothing():
    with TensorContext() as context:
        x = Tensor([0.3, 0.4, 0.5])
        w = Tensor([[1.0, 2.0, 3.0]], weight=True)
        loss = ((w * x).tanh() ** 2).sum()

    def round_(values):
        x.values = values
        context.forward()
        context.backward()
        return loss.item(), w.grads.tolist()

    first = round_([0.1, 0.2, 0.3])
    before = compile_count()
    assert round_([0.4, 0.5, 0.6]) != first
    assert compile_count() == before
    assert round_([0.1, 0.2, 0.3]) == first


def test_backward_replaces_or_adds_up():
    with TensorContext() as context:
        x = Tensor([2.0, 3.0])
        middle = x * x
        middle.sum()
    context.backward()
    context.backward()
    assert x.grads.tolist() == [4, 6] and middle.grads.tolist() == [1, 1]
    context.backward(accumulate=True)
    assert x.grads.tolist() == [8, 12] and middle.grads.tolist() == [2, 2]
    context.zero_grads()
    assert x.grads is None and middle.grads is None


def test_backward_clears_what_no_longer_gets_a_gradient():
    with TensorContext() as context:
        x, y = Tensor([2.0]), Tensor([3.0])
        x * y
    context.backward()
    y.requires_grad = False
    context.backward()
    assert x.grads.tolist() == [3] and y.grads is None


def test_several_outputs_are_added_up():
    with TensorContext() as context:
        x, fixed = Tensor([2.0, 3.0]), Tensor([1.0, 5.0], requires_grad=False)
        x * x
        x * fixed
    context.backward()
    assert x.grads.tolist() == [5, 11]
    assert fixed.grads is None


def test_backward_without_anything_to_learn_does_nothing():
    with TensorContext() as context:
        x = Tensor([2.0], requires_grad=False)
        y = x * 2
    context.backward()
    assert x.grads is None and y.grads is None


def test_gradients_in_the_middle_match_pytorch():
    values = np.array([[0.5, -1.0], [2.0, 0.1]], np.float32)
    with TensorContext() as context:
        a = Tensor(values)
        b = a @ a
        c = b.tanh()
        d = (c * b).sum(1)
        (d * d).sum()
    context.backward()
    ta = torch.tensor(values, requires_grad=True)
    tb = ta @ ta
    tc = tb.tanh()
    td = (tc * tb).sum(1)
    for t in (tb, tc, td):
        t.retain_grad()
    (td * td).sum().backward()
    for ours, theirs in [(d, td), (c, tc), (b, tb), (a, ta)]:
        np.testing.assert_allclose(ours.grads.values, theirs.grad.numpy(), rtol=1e-5)


def test_a_wrong_shape_names_both():
    x = Tensor(np.zeros((2, 3)))
    with pytest.raises(ShapeError, match=r"\(2, 3\).*\(3, 2\)"):
        x.values = np.zeros((3, 2))


def test_weights_and_reset():
    with TensorContext() as context:
        x, w = Tensor([1.0], requires_grad=False), Tensor([2.0], weight=True)
        y = x * w
        y + y
    assert context.weights_enabled() == [w]
    assert len(context) == 2 and list(context)[0] is y
    assert {id(t) for t in context.grads_enabled()} >= {id(w), id(y)}
    assert id(x) not in {id(t) for t in context.grads_enabled()}
    context.reset(keep_weights=True)
    assert len(context) == 0 and context.weights_enabled() == [w]
    context.reset()
    assert context.weights_enabled() == []


def test_contexts_nest():
    outer, inner = TensorContext(), TensorContext()
    with outer:
        a = Tensor([1.0]) * 2
        with inner, outer:
            b = a * 2
        c = a * 3
    assert TensorContext.current_context is None
    assert outer.ops == [a, b, c] and inner.ops == []


def test_pickle_keeps_the_graph_working():
    with TensorContext() as context:
        x = Tensor([1.0, 2.0])
        y = x * 3
    context, x, y = pickle.loads(pickle.dumps((context, x, y)))
    x.values = [5.0, 6.0]
    context.forward()
    assert y.tolist() == [15, 18]


@needs_metal
def test_results_follow_inputs_to_another_device():
    with TensorContext() as context:
        x = Tensor([1.0, 2.0], device="metal")
        w = Tensor([3.0, 4.0], device="metal", weight=True)
        y = x * w
        z = y + 1
    x.to("cpu")
    w.to("cpu")
    context.forward()
    assert y.device is z.device is TensorOpsDevice.CPU
    assert (z + Tensor([1.0, 1.0], device="cpu")).tolist() == [5.0, 10.0]
    with pytest.raises(ValueError, match="is on METAL, but the other is on CPU"):
        Tensor([0.0, 0.0], device="metal").set(z)
    context.backward()
    assert w.grads.device is TensorOpsDevice.CPU


@pytest.mark.parametrize("device", DEVICES)
def test_tensors_go_to_the_device_of_the_context(device):
    other = "cpu" if device == "metal" else devices()[-1]
    with TensorContext(device=device):
        x = Tensor([1.0])
        assert x.device.value == zeros((2,)).device.value == (x + 1).device.value == device
        assert pickle.loads(pickle.dumps(x)).device.value == device
        assert Tensor([1.0], device=other).device.value == other
        with TensorContext(device=other):
            assert Tensor([1.0]).device.value == other
        assert Tensor([1.0]).device.value == device
    assert Tensor([1.0]).device is default()


@pytest.mark.parametrize("device", DEVICES)
def test_copies_stay_on_their_device(device):
    with TensorContext(device=device) as context:
        x = Tensor([1.0, 2.0])
        y = x * 3
    for made in (copy.copy, copy.deepcopy):
        assert made(x).device.value == made(y).device.value == made(context).device.value == device
        assert (x + made(x)).tolist() == [2.0, 4.0]
        assert (y + made(y)).tolist() == [6.0, 12.0]
    context2, x2, y2 = copy.deepcopy((context, x, y))
    x2.values = [5.0, 6.0]
    context2.forward()
    assert y2.tolist() == [15.0, 18.0]
    assert y.tolist() == [3.0, 6.0]


@needs_metal
def test_constants_go_wherever_the_others_are():
    one = Tensor([2.0], device="cpu") ** 0
    y = one + Tensor([3.0], device="metal")
    assert y.device is TensorOpsDevice.METAL
    assert y.tolist() == [4.0]
    assert (one + Tensor([3.0], device="cpu")).tolist() == [4.0]
