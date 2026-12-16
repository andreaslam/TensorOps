"""Losses, compared with PyTorch."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensorops.lazy import ShapeError
from tensorops.loss import BCELoss, CrossEntropyLoss, L1Loss, MSELoss
from tensorops.tensor import Tensor, TensorContext

LOGITS = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]], np.float32)


def check(loss, theirs, actual, target):
    a, t = Tensor(actual), Tensor(target, requires_grad=False)
    got = loss(a, t)
    assert loss.loss_value is got
    ta = torch.tensor(np.asarray(actual, np.float32), requires_grad=True)
    want = theirs(ta, torch.tensor(np.asarray(target, np.float32)))
    assert got.shape == tuple(want.shape)
    np.testing.assert_allclose(got.values, want.detach().numpy(), rtol=1e-5, atol=1e-6)
    got.sum().backward()
    want.sum().backward()
    np.testing.assert_allclose(a.grads.values, ta.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "loss, name",
    [(L1Loss(), "l1_loss"), (MSELoss(), "mse_loss"), (BCELoss(), "binary_cross_entropy")],
)
def test_one_value_per_element(loss, name):
    def theirs(a, t):
        return getattr(F, name)(a, t, reduction="none")

    check(loss, theirs, [[0.1, 0.5], [0.9, 0.25]], [[0.0, 1.0], [0.75, 0.5]])


@pytest.mark.parametrize(
    "loss, name",
    [(L1Loss(), "l1_loss"), (MSELoss(), "mse_loss"), (BCELoss(), "binary_cross_entropy")],
)
def test_a_list_gives_the_mean(loss, name):
    actual, target = [0.1, 0.5, 0.9], [0.0, 1.0, 1.0]
    got = loss([Tensor([a]) for a in actual], [Tensor([t]) for t in target])
    want = getattr(F, name)(torch.tensor(actual), torch.tensor(target))
    assert got.item() == pytest.approx(want.item(), rel=1e-5)
    with pytest.raises(AssertionError, match="length"):
        loss([Tensor([1.0])], [])


def test_bce_at_exactly_0_and_1():
    def theirs(a, t):
        return F.binary_cross_entropy(a, t, reduction="none")

    check(BCELoss(), theirs, [0.0, 1.0], [1.0, 0.0])
    right = BCELoss()(Tensor([0.0, 1.0]), Tensor([0.0, 1.0]))
    assert right.tolist() == [0, 0]


@pytest.mark.parametrize("scale", [1, 1000])
def test_cross_entropy(scale):
    logits = LOGITS * scale
    check(CrossEntropyLoss(), F.cross_entropy, logits, [[0, 1, 0], [1, 0, 0]])
    check(CrossEntropyLoss(), F.cross_entropy, logits, [[0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])

    def by_number(a, t):
        return F.cross_entropy(a, t.long())

    check(CrossEntropyLoss(), by_number, logits, [2, 1])


def test_class_numbers_can_stand_in_a_column():
    got = CrossEntropyLoss()(Tensor(LOGITS), Tensor([[2], [1]]))
    want = F.cross_entropy(torch.tensor(LOGITS), torch.tensor([2, 1]))
    assert got.item() == pytest.approx(want.item(), rel=1e-5)


def test_cross_entropy_per_position():
    """Classes are on the last axis, so (batch, position, class) works too."""
    logits = np.random.default_rng(0).normal(size=(2, 4, 3)).astype(np.float32)
    target = np.array([[0, 1, 2, 0], [2, 2, 1, 0]])
    got = CrossEntropyLoss()(Tensor(logits), Tensor(target))
    want = F.cross_entropy(torch.tensor(logits).reshape(-1, 3), torch.tensor(target).reshape(-1))
    assert got.item() == pytest.approx(want.item(), rel=1e-5)


def test_class_numbers_can_be_filled_in_later():
    with TensorContext() as context:
        logits, target = Tensor(LOGITS), Tensor(np.zeros(2), requires_grad=False)
        loss = CrossEntropyLoss()(logits, target)
    target.values = [2, 1]
    context.forward()
    want = F.cross_entropy(torch.tensor(LOGITS), torch.tensor([2, 1]))
    assert loss.item() == pytest.approx(want.item(), rel=1e-5)


@pytest.mark.parametrize("wrong", [10, -1, 1.5])
def test_a_wrong_class_number_gives_nan(wrong):
    logits = Tensor(np.ones((2, 10)))
    loss = CrossEntropyLoss()(logits, Tensor([3, wrong]))
    loss.backward()
    assert np.isnan(loss.item())
    assert np.isnan(logits.grads.values[1]).all()


@pytest.mark.parametrize(
    "loss, actual, target",
    [
        (MSELoss(), (4, 1), (4,)),  # This would broadcast to (4, 4).
        (L1Loss(), (2,), (3,)),
        (BCELoss(), (2, 3), (3,)),
        (CrossEntropyLoss(), (4, 3), (5,)),
        (CrossEntropyLoss(), (4, 3), (4, 2)),
        (CrossEntropyLoss(), (3,), (3,)),
    ],
)
def test_shapes_must_match(loss, actual, target):
    with pytest.raises(ShapeError, match=type(loss).__name__):
        loss(Tensor(np.full(actual, 0.5)), Tensor(np.zeros(target)))


def test_repr_computes_nothing():
    loss = MSELoss()
    assert "None" in repr(loss)
    loss(Tensor([1.0]), Tensor([2.0]))
    assert "not computed yet" in repr(loss)
