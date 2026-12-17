"""Optimisers: how gradients change the weights.

A step is a calculation like any other, so it runs in the same program as the model and its gradients.
It makes new arrays for the weights and takes them only if every gradient was finite. So a step happens
completely or not at all, and anything computed from the old weights stays right.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from . import lazy
from .lazy import Node, ShapeError, apply, const
from .tensor import Tensor, _broadcast, _save, _scale, _shift


def _number(value: float, device: str) -> Node:
    """A number that can change between steps. As a constant, each new value would be a new program."""
    return lazy.data(np.float32(value), device)


def _add(a: Node, b: Node) -> Node:
    return apply("Add", a, b)


def _times(x: Node, number: Node) -> Node:
    return apply("Mul", x, _broadcast(number, x.shape))


def _sum(x: Node) -> Node:
    return apply("Reshape", apply("ReduceSum", x, arg=tuple(range(len(x.shape)))), arg=())


class Optim:
    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        maximise: bool = False,
        weight_decay: float = 0.0,
        grad_clip_norm: float | None = None,
        grad_clip_value: float | None = None,
    ) -> None:
        self.parameters = list(parameters)
        for p in self.parameters:
            p._must_be_input("trained")
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError(f"{type(self).__name__}: a weight is listed twice")
        self.lr = lr
        self.maximise = maximise
        self.weight_decay = weight_decay
        self.grad_clip_norm = grad_clip_norm
        self.grad_clip_value = grad_clip_value
        self.t = 0
        # How many steps each weight has taken. A weight without a gradient sits a step out.
        self.steps = {p: 0 for p in self.parameters}

    def state(self) -> list[dict[Tensor, Tensor | None]]:
        """What is remembered for each weight between steps."""
        return []

    def update(self, p: Node, g: Node, state: list[Node], numbers: dict[str, Node]) -> tuple[Node, list]:
        """The new weight and the new state."""
        raise NotImplementedError

    def numbers(self, step: int) -> dict[str, float]:
        """Numbers for a weight's step, counted from 1, that are not the same each time."""
        return {"lr": self.lr}

    def step(self) -> None:
        """Changes each weight that has a gradient. If any gradient is not finite, or no weight has one,
        raises and changes nothing."""
        active = [p for p in self.parameters if p.requires_grad and p.grads is not None]
        if not active:
            if any(p.requires_grad for p in self.parameters):
                raise RuntimeError(
                    f"{type(self).__name__}.step: no weight has a gradient. Call backward() first. An optimiser "
                    "loaded from a file has its own weights, unless you give load() the model's"
                )
            return  # They are all frozen.
        for p in active:
            if p.grads.shape != p.shape:
                raise ShapeError(f"a weight of shape {p.shape} has a gradient of shape {p.grads.shape}")
        grads = [p.grads.node for p in active]
        # Times 0, everything finite is 0, and nan and inf are nan. So one number speaks for them all.
        checks = [_sum(_scale(g, 0.0)) for g in grads]

        numbers, new = {}, []
        for p, g in zip(active, self._clipped(grads)):
            count, device = self.steps[p] + 1, p.device.value
            if (count, device) not in numbers:
                numbers[count, device] = {k: _number(v, device) for k, v in self.numbers(count).items()}
            # Zeros as data, not constants: that way, the first step is the same program as the rest.
            zeros = np.zeros(p.shape, np.float32)
            old = [lazy.data(zeros, device) if s[p] is None else s[p].node for s in self.state()]
            g = _scale(g, -1.0) if self.maximise else g
            weight, state = self.update(p.node, g, old, numbers[count, device])
            new.append([weight, *state])
        lazy.realise(checks + [node for nodes in new for node in nodes])

        for p, check in zip(active, checks):
            if np.isnan(lazy.read(check)):
                raise ValueError(
                    f"the gradient of weight {self.parameters.index(p)} of shape {p.shape} "
                    "is not finite, so no weight was changed"
                )
        self.t += 1
        for p, (weight, *state) in zip(active, new):
            p.node = lazy.stored(weight)
            self.steps[p] += 1
            for remembered, node in zip(self.state(), state):
                remembered[p] = Tensor._of(lazy.stored(node), p.device)

    def _clipped(self, grads: list[Node]) -> list[Node]:
        if self.grad_clip_norm is not None:
            squares = [_sum(apply("Mul", g, g)) for g in grads]
            total = squares[0]
            for s in squares[1:]:
                total = _add(total, s)
            norm = _shift(apply("Sqrt", total), 1e-6)
            share = _scale(apply("Recip", norm), float(self.grad_clip_norm))
            share = _smaller(share, 1.0)
            grads = [_times(g, share) for g in grads]
        if self.grad_clip_value is not None:
            limit = float(self.grad_clip_value)
            grads = [apply("Max", _smaller(g, limit), const(-limit, g.shape)) for g in grads]
        return grads

    def save(self, path: str) -> None:
        """Saves the optimiser and its weights."""
        _save(self, path)

    @staticmethod
    def load(path: str, parameters: list[Tensor] | None = None) -> Any:
        """Only load files you trust: a pickle can run code. To go on training a model that was loaded too,
        give its weights, in the same order as before. Otherwise the optimiser has its own copies."""
        with open(path, "rb") as f:
            optim = pickle.load(f)
        if parameters is not None:
            optim._train_instead(list(parameters))
        return optim

    def _train_instead(self, parameters: list[Tensor]) -> None:
        """Moves everything that is remembered for each weight to other weights."""
        old = self.parameters
        if [p.shape for p in old] != [p.shape for p in parameters]:
            raise ValueError(
                f"load: the optimiser was saved with {len(old)} weights of shapes {[p.shape for p in old]}, "
                f"but got {len(parameters)} of shapes {[p.shape for p in parameters]}"
            )
        self.parameters = parameters
        for remembered in [self.steps, *self.state()]:
            values = [remembered[p] for p in old]
            remembered.clear()
            remembered.update(zip(parameters, values))
        for remembered in self.state():
            for p, value in remembered.items():
                if value is not None:
                    value.to(p.device)


def _smaller(x: Node, limit: float) -> Node:
    return _scale(apply("Max", _scale(x, -1.0), const(-limit, x.shape)), -1.0)


class SGD(Optim):
    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        maximise: bool = False,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        dampening: float = 0,
        momentum: float = 0,
        *,
        grad_clip_norm: float | None = None,
        grad_clip_value: float | None = None,
    ) -> None:
        super().__init__(parameters, lr, maximise, weight_decay, grad_clip_norm, grad_clip_value)
        self.dampening = dampening
        self.nesterov = nesterov
        self.momentum = momentum
        self.b_t: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}

    def state(self):
        return [self.b_t] if self.momentum else []

    def numbers(self, step):
        # The first gradient counts in full, as in PyTorch.
        return {"lr": self.lr, "share": 1.0 if step == 1 else 1.0 - self.dampening}

    def update(self, p, g, state, numbers):
        if self.weight_decay:
            g = _add(g, _scale(p, self.weight_decay))
        if state:
            state = [_add(_scale(state[0], self.momentum), _times(g, numbers["share"]))]
            g = _add(g, _scale(state[0], self.momentum)) if self.nesterov else state[0]
        return _add(p, _scale(_times(g, numbers["lr"]), -1.0)), state


class Adam(Optim):
    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        maximise: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrads: bool = False,
        *,
        grad_clip_norm: float | None = None,
        grad_clip_value: float | None = None,
    ) -> None:
        super().__init__(parameters, lr, maximise, weight_decay, grad_clip_norm, grad_clip_value)
        self.betas = betas
        self.eps = eps
        self.amsgrads = amsgrads
        self.m: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}
        self.v: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}
        self.v_max: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}

    def state(self):
        return [self.m, self.v, self.v_max] if self.amsgrads else [self.m, self.v]

    def numbers(self, step):
        # m and v start at 0, so early on they are too small by these factors.
        first, second = (1 / (1 - beta**step) for beta in self.betas)
        return {"lr": self.lr, "lr_m": self.lr * first, "fix_v": second}

    def decay(self, p, g, numbers):
        """Adds weight decay to the gradient, so that it goes through the averages too."""
        return p, _add(g, _scale(p, self.weight_decay))

    def update(self, p, g, state, numbers):
        if self.weight_decay:
            p, g = self.decay(p, g, numbers)
        b1, b2 = self.betas
        m = _add(_scale(state[0], b1), _scale(g, 1 - b1))
        v = _add(_scale(state[1], b2), _scale(apply("Mul", g, g), 1 - b2))
        new = [m, v]
        if self.amsgrads:
            v = apply("Max", state[2], v)
            new.append(v)
        size = _shift(apply("Sqrt", _times(v, numbers["fix_v"])), self.eps)
        change = apply("Mul", _times(m, numbers["lr_m"]), apply("Recip", size))
        return _add(p, _scale(change, -1.0)), new


class AdamW(Adam):
    def decay(self, p, g, numbers):
        """Shrinks the weight directly and leaves the gradient alone."""
        return _add(p, _scale(_times(p, numbers["lr"]), -self.weight_decay)), g


class Adadelta(Optim):
    """Scales each step by the size of earlier steps, divided by the size of earlier gradients."""

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1.0,
        maximise: bool = False,
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        *,
        grad_clip_norm: float | None = None,
        grad_clip_value: float | None = None,
    ) -> None:
        super().__init__(parameters, lr, maximise, weight_decay, grad_clip_norm, grad_clip_value)
        self.rho = rho
        self.eps = eps
        # Running means of the squares.
        self.gradients: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}
        self.changes: dict[Tensor, Tensor | None] = {p: None for p in self.parameters}

    def state(self):
        return [self.gradients, self.changes]

    def numbers(self, step):
        return {"lr": self.lr}

    def update(self, p, g, state, numbers):
        if self.weight_decay:
            g = _add(g, _scale(p, self.weight_decay))

        def mean(old, new):
            return _add(_scale(old, self.rho), _scale(apply("Mul", new, new), 1 - self.rho))

        gradients = mean(state[0], g)
        sizes = [apply("Sqrt", _shift(x, self.eps)) for x in (state[1], gradients)]
        change = apply("Mul", apply("Div", *sizes), g)
        return _add(p, _scale(_times(change, numbers["lr"]), -1.0)), [gradients, mean(state[1], change)]


# The old backend had a second AdamW that ran on the GPU. Now every optimiser runs on the device.
AdamWDevice = AdamW
