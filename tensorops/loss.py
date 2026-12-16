"""Losses: how far a model's output is from what it should be.

Each is built from ordinary operators, so it is part of the same program as the model and its gradients.
"""

from abc import ABC, abstractmethod

import numpy as np

from .lazy import ShapeError, apply, const
from .tensor import OP, StopGrad, Tensor, UnaryOP


class Loss(ABC):
    """Call it with the model's output and the target. `loss_value` keeps the last result."""

    def __init__(self) -> None:
        self.loss_value: Tensor | None = None

    @abstractmethod
    def loss(self, actual, target) -> Tensor: ...

    def __call__(self, actual, target) -> Tensor:
        return self.loss(actual, target)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(value={self.loss_value})"

    def _shapes_differ(self, actual, target) -> ShapeError:
        return ShapeError(
            f"{type(self).__name__}: an output of shape {actual.shape} does not fit "
            f"a target of shape {target.shape}"
        )


class ElementLoss(Loss):
    """One value per element for a pair of tensors, or the mean over two lists of tensors."""

    def loss(self, actual: Tensor | list[Tensor], target: Tensor | list[Tensor]) -> Tensor:
        if isinstance(actual, list) and isinstance(target, list):
            assert len(actual) == len(target), "Actual and target lists must have the same length."
            total = self._checked(actual[0], target[0])
            for a, t in zip(actual[1:], target[1:]):
                total = total + self._checked(a, t)
            self.loss_value = total / len(actual)
        else:
            self.loss_value = self._checked(actual, target)
        return self.loss_value

    def _checked(self, actual: Tensor, target: Tensor) -> Tensor:
        assert isinstance(actual, Tensor) and isinstance(target, Tensor), (
            f"Values passed into {type(self).__name__}.loss() must be instances of tensorops.Tensor"
        )
        # (4, 1) and (4,) would broadcast to (4, 4), which is never what a loss should compare.
        if actual.shape != target.shape and 1 not in (len(actual), len(target)):
            raise self._shapes_differ(actual, target)
        return self.each(actual, target)

    @abstractmethod
    def each(self, actual: Tensor, target: Tensor) -> Tensor: ...


class L1Loss(ElementLoss):
    """|actual - target|"""

    def each(self, actual, target):
        return abs(actual - target)


class MSELoss(ElementLoss):
    """(actual - target) squared"""

    def each(self, actual, target):
        return (actual - target) ** 2


class BCELoss(ElementLoss):
    """Binary cross entropy. `actual` holds probabilities, and `target` is 0 or 1."""

    def each(self, actual, target):
        return -(target * _SafeLog(actual) + (1 - target) * _SafeLog(1 - actual))


class _SafeLog(UnaryOP):
    """log(p), but at least -100, with a slope of at most 1e12. PyTorch uses the same limits, so that a
    model that is completely sure and wrong still gets a useful gradient."""

    def build(self, p):
        steepest = 1e12
        small = apply("Lt", p, const(1 / steepest, p.shape))
        log = apply("Log", apply("Where", small, const(1.0, p.shape), p))
        # The value is the limited log. `p - p` adds nothing to it, and gives it its slope.
        value = apply("Detach", apply("Max", apply("Log", p), const(-100.0, p.shape)))
        nothing = apply("Add", p, apply("Mul", apply("Detach", p), const(-1.0, p.shape)))
        limited = apply("Add", value, apply("Mul", nothing, const(steepest, p.shape)))
        return apply("Where", small, limited, log)


class CrossEntropyLoss(Loss):
    """The mean of -log(softmax(logits)) at the right class.

    The classes are on the last axis of the logits. The target either has the same shape and holds the
    wanted probabilities, or has no class axis and holds class numbers.
    """

    def loss(self, logits: Tensor, target: Tensor) -> Tensor:
        assert isinstance(logits, Tensor) and isinstance(target, Tensor), (
            f"Values passed into {type(self).__name__}.loss() must be instances of tensorops.Tensor"
        )
        rows = logits.shape[:-1]
        if not rows or target.shape not in (logits.shape, rows, (*rows, 1)):
            raise self._shapes_differ(logits, target)
        classes = logits.shape[-1]
        if target.shape != logits.shape:
            numbers = Tensor(np.arange(classes), requires_grad=False, device=logits.device)
            target = _OneHot(target, numbers)
        # Taking off the largest keeps exp from overflowing. Working with logs all the way keeps very
        # unlikely classes from becoming log(0).
        shifted = logits - StopGrad(logits.max(-1, keepdims=True))
        log_total = shifted.exp().sum(-1).log().unsqueeze(-1)
        each = target * (shifted - log_total)
        self.loss_value = each.sum() / -(len(logits) // max(classes, 1))
        return self.loss_value


class _OneHot(OP):
    """A row per class number, with 1 at that class and 0 elsewhere.

    The numbers are only known when the program runs, so it cannot raise for one that is not a class.
    Such a row is nan instead. That makes the loss nan, and the optimiser refuses to take that step.
    """

    def build(self, target, numbers):
        shape = (*target.shape, *numbers.shape)
        if target.shape[-1:] == (1,) and len(target.shape) > 1:
            shape = (*target.shape[:-1], *numbers.shape)  # The class numbers stand in a column.
        rows = (*shape[:-1], 1)
        target = apply("Expand", apply("Reshape", target, arg=rows), arg=shape)
        numbers = apply("Reshape", numbers, arg=(1,) * (len(shape) - 1) + numbers.shape)
        numbers = apply("Expand", numbers, arg=shape)
        zero, one = const(0.0, shape), const(1.0, shape)
        hot = apply("Where", apply("Ne", target, numbers), zero, one)
        found = apply("Expand", apply("ReduceSum", hot, arg=(len(shape) - 1,)), arg=shape)
        return apply("Where", apply("Ne", found, one), const(float("nan"), shape), hot)
