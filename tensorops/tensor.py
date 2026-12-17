"""Tensors, the operators on them, and the context that replays them with new inputs.

A `Tensor` is a handle: it points to a node (see `lazy.py`), which is either data or a calculation that has
not run yet. Each operator is a small class that says which nodes compute it. Gradients need no code here,
because the compiler core works them out from those nodes.
"""

from __future__ import annotations

import copy
import math
import pickle

import numpy as np

from . import lazy, rng, windows
from .device import TensorOpsDevice, usable
from .lazy import Gradients, Node, ShapeError, apply, const, size


def _as_f32(values) -> np.ndarray:
    """Whatever the user gave, as an f32 array of the same shape."""
    if isinstance(values, (bytes, bytearray, memoryview)):
        return np.frombuffer(values, np.float32)
    if not isinstance(values, (np.ndarray, np.generic, list, tuple, int, float)):
        raise TypeError(f"Tensor: cannot hold {type(values).__name__}")
    given = np.asarray(values)  # Raises ValueError if the rows of a list have different lengths.
    if given.dtype.kind not in "fiub":
        raise TypeError(f"Tensor: cannot hold values of type {given.dtype}")
    out = given.astype(np.float32, copy=False)
    if given.dtype.kind in "iu" and given.dtype.itemsize > 2 and not np.array_equal(out, given):
        raise ValueError("Tensor: f32 cannot hold these whole numbers exactly; keep them below 2**24")
    return out


def _place(device) -> TensorOpsDevice:
    """The device asked for, else that of the context we are in, else the default one."""
    context = TensorContext.current_context
    return context.device if device is None and context is not None else usable(device)


class _Saved:
    """Copies stay on their device. Whatever comes out of a file goes where new tensors go, because the
    device it was saved on may not exist here."""

    def __setstate__(self, state: dict) -> None:
        self._restore(state, _place(None))

    def __copy__(self):
        new = type(self).__new__(type(self))
        new._restore(self.__getstate__(), self.device)
        return new

    def __deepcopy__(self, memo: dict):
        new = memo[id(self)] = type(self).__new__(type(self))
        new._restore(copy.deepcopy(self.__getstate__(), memo), self.device)
        return new


def _save(thing, path) -> None:
    """Pickles first and only then opens the file, so a failure does not destroy an older one."""
    data = pickle.dumps(thing)
    with open(path, "wb") as f:
        f.write(data)


class Tensor(_Saved):
    is_op = False
    live: Tensor | None = None  # See `_result_now`.

    def __init__(
        self,
        values,
        enable_fusion: bool = True,
        requires_grad: bool = True,
        is_op: bool = False,
        weight: bool = False,
        grad_tensor: bool = False,
        device=None,
    ) -> None:
        # enable_fusion, is_op and grad_tensor meant something to the old backends. They change nothing.
        self.device = _place(device)
        values = _as_f32(values)
        self.node: Node = lazy.data(values if values.ndim else values.reshape(1), self.device.value)
        self.weight = weight
        self.requires_grad = requires_grad or weight
        self.grads: Tensor | None = None

    @classmethod
    def _of(cls, node: Node, device=None) -> Tensor:
        """A tensor for a node that already exists. It gets no gradient."""
        t = Tensor.__new__(Tensor)
        t.node, t.device = node, usable(device)
        t.weight = t.requires_grad = False
        t.grads = None
        return t

    def _operand(self, other) -> Tensor:
        """The other side of an operator. A plain number becomes part of the program."""
        if isinstance(other, Tensor):
            return other
        if isinstance(other, (int, float, np.number)):
            return Tensor._of(const(float(other)), self.device)
        return Tensor(other, requires_grad=False, device=self.device)

    def _result_now(self) -> Tensor:
        """A tensor that stays at this result when a context runs this one again. Its `live` is the one
        that follows the context."""
        t = type(self).__new__(type(self))
        t.node = self.node  # First, because it may still have to be built.
        t.__dict__.update(self.__dict__)
        t.live = self.live or self
        t.grads = None
        return t

    def _is_now(self, other) -> bool:
        """Whether the other tensor is this one, or the result that this one has now."""
        return other is self or getattr(other, "live", None) is self and other.node is self.node

    # Values

    @property
    def values(self) -> np.ndarray:
        """The values, in this tensor's shape. Computes them if needed. Cannot be written to: assign
        `tensor.values = ...` instead."""
        return lazy.read(self.node)

    @values.setter
    def values(self, new) -> None:
        self._must_be_input("given values")
        new = _as_f32(new)
        flat_is_fine = new.ndim <= 1 and new.size == size(self.shape)
        if new.shape != self.shape and not flat_is_fine:
            raise ShapeError(f"values: the tensor has shape {self.shape}, but the data has {new.shape}")
        self.node = lazy.data(new.reshape(self.shape), self.device.value)

    def set(self, other: Tensor) -> None:
        """Takes the value of another tensor on the same device, without copying it."""
        self._must_be_input("given values")
        if other.device is not self.device:
            here, there = self.device.name, other.device.name
            raise ValueError(f"set: the tensor is on {here}, but the other is on {there}; use to() first")
        if other.shape != self.shape:
            raise ShapeError(f"set: the tensor has shape {self.shape}, but the other has {other.shape}")
        self.node = lazy.moved(other.node, self.device.value)

    def _must_be_input(self, what: str) -> None:
        if self.is_op:
            raise TypeError(f"the result of {type(self).__name__} cannot be {what}; only inputs can")

    @property
    def flat(self) -> np.ndarray:
        return self.values.reshape(-1)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.node.shape

    @shape.setter
    def shape(self, new) -> None:
        self._must_be_input("given a shape")
        self.node = lazy.data(self.values.reshape(_fill_in(self.shape, new)), self.device.value)

    @property
    def capacity(self) -> int:
        return size(self.shape)

    def compute(self) -> Tensor:
        """Computes the values now, instead of when they are first read."""
        lazy.realise([self.node])
        return self

    def item(self) -> float:
        if self.capacity != 1:
            raise ValueError(f"item: needs a tensor with one element, got shape {self.shape}")
        return float(self.flat[0])

    def numpy(self, copy: bool = False) -> np.ndarray:
        return self.values.copy() if copy else self.values

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.values, dtype=dtype, copy=True if copy else None)

    # Makes `numpy_array * tensor` use the operators below.
    __array_ufunc__ = None

    def tolist(self, shaped: bool = True) -> list:
        return (self.values if shaped else self.flat).tolist()

    def head(self, n: int = 10) -> list:
        return self.flat[:n].tolist()

    def max_value(self) -> float:
        return float(self.values.max())

    def min_value(self) -> float:
        return float(self.values.min())

    def __len__(self) -> int:
        """The number of elements, not of rows."""
        return self.capacity

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, index) -> float:
        index = index if isinstance(index, tuple) else (index,)
        if len(index) != len(self.shape):
            raise IndexError(f"{len(index)} indices for shape {self.shape}; give one for each axis")
        return float(self.values[index])

    def __repr__(self) -> str:
        known = f"values={self.values}" if self.node.array is not None else "not computed yet"
        flags = f"requires_grad={self.requires_grad}, weight={self.weight}"
        return f"{type(self).__name__}(shape={self.shape}, {known}, {flags})"

    # Saving and copying

    def __getstate__(self) -> dict:
        state = {k: v for k, v in self.__dict__.items() if k not in ("node", "grads")}
        if self.node.op == "Const":
            state["number"] = self.node.arg
        else:
            state["values"] = self.values
        return state

    def _restore(self, state: dict, device: TensorOpsDevice) -> None:
        number, values = state.pop("number", None), state.pop("values", None)
        self.__dict__.update(state)
        self.device = device
        self.node = lazy.data(values, self.device.value) if number is None else const(number)
        self.grads = None

    def save(self, path) -> None:
        """Saves the tensor and everything it is computed from. Gradients are left out."""
        _save(self, path)

    @staticmethod
    def load(path) -> Tensor:
        """Only load files you trust: a pickle can run code."""
        with open(path, "rb") as f:
            return pickle.load(f)

    # Gradients

    def backward(self) -> None:
        """Adds the gradient of this tensor to the `grads` of everything it was made from."""
        if self.capacity != 1:
            raise RuntimeError(f"backward: needs a tensor with one element, got shape {self.shape}")
        if not _backward([self], accumulate=True):
            raise RuntimeError("backward: nothing this was made from has requires_grad=True")

    def add_grad(self, grad: Tensor | None) -> None:
        if grad is None:
            return
        if self.grads is None:
            self.grads = grad
        else:
            self.grads = Tensor._of(apply("Add", self.grads.node, grad.node), self.device)

    def seed_grad(self, seed: float) -> None:
        self.grads = Tensor._of(const(float(seed), self.shape), self.device)

    def detach(self) -> Tensor:
        """The same value, which gradients do not pass through."""
        if self.is_op and TensorContext.current_context is None:
            # Nothing will run this again, so there is no need to remember the operators behind it.
            return Tensor._of(lazy.detached(self.node), self.device)
        return StopGrad(self)

    def to(self, device) -> Tensor:
        """Moves this tensor itself. What was computed from it before stays where it is."""
        self._must_be_input("moved")
        device = usable(device)
        self.node = lazy.moved(self.node, device.value)
        self.device = device
        return self

    # Arithmetic

    def __add__(self, other):
        return Add(self, self._operand(other))

    def __radd__(self, other):
        return Add(self._operand(other), self)

    def __sub__(self, other):
        return Sub(self, self._operand(other))

    def __rsub__(self, other):
        return Sub(self._operand(other), self)

    def __mul__(self, other):
        return ElementMul(self, self._operand(other))

    def __rmul__(self, other):
        return ElementMul(self._operand(other), self)

    def __truediv__(self, other):
        return Div(self, self._operand(other))

    def __rtruediv__(self, other):
        return Div(self._operand(other), self)

    def __pow__(self, other):
        return Pow(self, self._operand(other))

    def __rpow__(self, other):
        return Pow(self._operand(other), self)

    def __matmul__(self, other):
        return MatMul(self, self._operand(other))

    def __rmatmul__(self, other):
        return MatMul(self._operand(other), self)

    def __neg__(self):
        return self * -1

    def __abs__(self):
        return Abs(self)

    def exp(self):
        return Exp(self)

    def log(self, base: float | Tensor = math.e):
        return GenericLog(self._operand(base), self)

    def log10(self):
        return self.log(10)

    def log2(self):
        return self.log(2)

    def sin(self):
        return Sin(self)

    def cos(self):
        return Cos(self)

    def tanh(self):
        return Tanh(self)

    def sigmoid(self):
        return Sigmoid(self)

    def softplus(self):
        """log(1 + exp(x))"""
        return Softplus(self)

    def relu(self):
        return LeakyReLU(self, 0.0)

    ramp = relu

    def leaky_relu(self, leaky_grad: float | Tensor | list = 0.01):
        return LeakyReLU(self, leaky_grad)

    def softmax(self, axis: int = -1):
        axis = _axis("Softmax", axis, self.shape)
        kept = self.shape[:axis] + (1,) + self.shape[axis + 1 :]
        # Taking off the largest value changes nothing, but keeps exp from overflowing.
        exps = (self - StopGrad(Max(self, axis)).reshape(kept)).exp()
        return exps / exps.sum(axis).reshape(kept)

    # Reductions

    def sum(self, axis: int | None = None):
        return Sum(self.reshape(-1), 0) if axis is None else Sum(self, axis)

    def max(self, axis: int | None = None, keepdims: bool = False):
        """The largest value as a float, or a tensor of the largest along one axis."""
        return self.max_value() if axis is None else self._along(Max, axis, keepdims)

    def min(self, axis: int | None = None, keepdims: bool = False):
        return self.min_value() if axis is None else self._along(Min, axis, keepdims)

    def _along(self, op, axis, keepdims):
        out = op(self, axis)
        return out.unsqueeze(out.axis) if keepdims else out

    def argmax(self, axis: int | None = None, keepdims: bool = False):
        """The position of the largest value as an int, or a tensor of positions along one axis."""
        if axis is None:
            return int(self.values.argmax())
        found = self.values.argmax(axis, keepdims=keepdims)
        return Tensor(found, requires_grad=False, device=self.device)

    # Shapes

    def reshape(self, shape):
        return ShapeOP(self, shape)

    def expand(self, shape):
        return self if tuple(shape) == self.shape else ExpandOP(self, shape)

    def permute(self, dims):
        return PermuteOP(self, dims)

    def flatten(self) -> None:
        """Changes this tensor itself. `reshape(-1)` returns a new one."""
        self.shape = (self.capacity,)

    def squeeze(self, dim: int = 0):
        dim = _axis("Squeeze", dim, self.shape)
        if self.shape[dim] != 1:
            raise ShapeError(f"Squeeze: axis {dim} of shape {self.shape} does not have size 1")
        return self.reshape(self.shape[:dim] + self.shape[dim + 1 :])

    def unsqueeze(self, dim: int = 0):
        dim = _axis("Unsqueeze", dim, self.shape + (1,))
        return self.reshape(self.shape[:dim] + (1,) + self.shape[dim:])


# Making tensors


def zeros(shape, device=None) -> Tensor:
    return Tensor(np.zeros(shape, np.float32), requires_grad=False, device=device)


def ones(shape, device=None) -> Tensor:
    return Tensor(np.ones(shape, np.float32), requires_grad=False, device=device)


def eye(shape, device=None) -> Tensor:
    rows, columns = shape if len(shape) == 2 else (shape[0], shape[0])
    return Tensor(np.eye(rows, columns, dtype=np.float32), requires_grad=False, device=device)


class Repeat(Tensor):
    """One value, or values that broadcast, repeated to fill a shape."""

    def __init__(self, val, shape, device=None) -> None:
        super().__init__(np.broadcast_to(_as_f32(val), shape), device=device)


def repeat(val, shape, device=None) -> Tensor:
    return Repeat(val, shape, device=device)


# Helpers for shapes


def _axis(name: str, axis: int, shape) -> int:
    if not -len(shape) <= axis < len(shape):
        raise ShapeError(f"{name}: axis {axis} is out of range for shape {tuple(shape)}")
    return axis % len(shape)


def _fill_in(old, new) -> tuple[int, ...]:
    """The new shape, with -1 replaced by whatever makes the sizes match."""
    new = (int(new),) if isinstance(new, (int, np.integer)) else tuple(int(d) for d in new)
    known = size(d for d in new if d != -1)
    fits = min(new, default=0) >= -1 and new.count(-1) <= 1
    if fits and -1 in new:
        fits = known != 0 and size(old) % known == 0
        filled = tuple(size(old) // known if d == -1 else d for d in new) if fits else new
    else:
        filled = new
    if not fits or size(filled) != size(old):
        raise ShapeError(f"Reshape: {old} and {new} hold different numbers of elements")
    return filled


def _broadcast(x: Node, shape) -> Node:
    if x.shape == shape:
        return x
    if x.op == "Const":
        return const(x.arg, shape, x.dtype)
    wide = (1,) * (len(shape) - len(x.shape)) + x.shape
    x = x if wide == x.shape else apply("Reshape", x, arg=wide)
    return x if wide == shape else apply("Expand", x, arg=shape)


def _common_shape(a, b):
    """The shape two shapes broadcast to by NumPy's rules, or None."""
    if a == b or not b:
        return a
    if not a:
        return b
    try:
        return np.broadcast_shapes(a, b)
    except ValueError:
        return None


# Helpers that make nodes


def _scale(x: Node, by: float) -> Node:
    return apply("Mul", x, const(by, x.shape))


def _shift(x: Node, by: float) -> Node:
    return apply("Add", x, const(by, x.shape))


def _abs(x: Node) -> Node:
    return apply("Max", x, _scale(x, -1.0))  # The slope at 0 is 0, because the two sides share it.


def _negative(x: Node) -> Node:
    return apply("Lt", x, const(0.0, x.shape))


def _positive(x: Node) -> Node:
    return apply("Lt", const(0.0, x.shape), x)


# Operators


class OP(Tensor):
    """A calculation on other tensors. Subclasses say how in `build`."""

    is_op = True
    passes_gradients = True

    def __init__(self, *parents: Tensor) -> None:
        if TensorContext.current_context is not None:
            # This can run again, and must then follow what its inputs are by that time.
            parents = [p.live if p.live is not None and p.live._is_now(p) else p for p in parents]
        self.parents = list(parents)
        self.weight = False
        self._grads = self._grads_from = None
        self.rebuild()
        if TensorContext.current_context is not None:
            TensorContext.current_context.add_op(self)

    def build(self, *src: Node) -> Node:
        raise NotImplementedError

    def rebuild(self) -> None:
        """Computes this from what its inputs are now, on their device."""
        self.used = tuple(p.node for p in self.parents)
        # A constant goes wherever the others are.
        tied = {p.device for p, node in zip(self.parents, self.used) if node.device}
        if len(tied) > 1:
            raise lazy.mixed(type(self).__name__, tied)
        [self.device] = tied or {self.parents[0].device}
        self.node = self.build(*self.used)

    @property
    def node(self) -> Node:
        if self._node is None:  # Just loaded from a file.
            self.rebuild()
        return self._node

    @node.setter
    def node(self, node: Node) -> None:
        self._node = node

    @property
    def requires_grad(self) -> bool:
        """Whether any input that gradients can reach wants one. Not stored, because that can change."""
        return self in _with_gradients([self])[1]

    @requires_grad.setter
    def requires_grad(self, _) -> None:
        self._must_be_input("given requires_grad")

    @property
    def tensor1(self) -> Tensor:
        return self.parents[0]

    @property
    def tensor2(self) -> Tensor:
        return self.parents[1]

    # Most people never read these, so they are only worked out when asked for.
    @property
    def grads(self) -> Tensor | None:
        if self._grads is None and self._grads_from is not None:
            loss, node = self._grads_from
            self._grads = Tensor._of(Gradients(loss, [node], []).nodes()[0], self.device)
        return self._grads

    @grads.setter
    def grads(self, new: Tensor | None) -> None:
        self._grads, self._grads_from = new, None

    def __getstate__(self) -> dict:
        left_out = {"_node": None, "used": (), "_grads": None, "_grads_from": None}
        return self.__dict__ | left_out

    def _restore(self, state: dict, device: TensorOpsDevice) -> None:
        self.__dict__.update(state)
        self.device = device


class UnaryOP(OP):
    def __init__(self, tensor1: Tensor) -> None:
        super().__init__(tensor1)


class BinaryOP(OP):
    """Works on elements in the same place, after broadcasting."""

    def __init__(self, tensor1: Tensor, tensor2: Tensor) -> None:
        super().__init__(tensor1, tensor2)

    def build(self, a: Node, b: Node) -> Node:
        shape = _common_shape(a.shape, b.shape)
        if shape is None:
            raise ShapeError(
                f"{type(self).__name__}: Tensor lengths must match or broadcast, "
                f"got shapes {a.shape} and {b.shape}"
            )
        return self.combine(_broadcast(a, shape), _broadcast(b, shape))

    def combine(self, a: Node, b: Node) -> Node:
        raise NotImplementedError


class Add(BinaryOP):
    def combine(self, a, b):
        return apply("Add", a, b)


class Sub(BinaryOP):
    def combine(self, a, b):
        return apply("Add", a, _scale(b, -1.0))


class ElementMul(BinaryOP):
    def combine(self, a, b):
        return apply("Mul", a, b)


class Div(BinaryOP):
    def combine(self, a, b):
        return apply("Div", a, b)


class Pow(BinaryOP):
    def combine(self, x, y):
        if y.op == "Const" and abs(y.arg) in (0, 0.5, 1, 2, 3, 4):
            return self.simple(x, y.arg)
        if x.op == "Const" and x.arg > 0:
            return apply("Exp", _scale(y, math.log(x.arg)))
        return self.general(x, y)

    @staticmethod
    def simple(x, power):
        if power == 0:
            return const(1.0, x.shape)
        if power == -0.5:
            return apply("Recip", apply("Sqrt", x))
        if power < 0:  # Recip goes first: after it, the slope at 0 would be inf * 0.
            return Pow.simple(apply("Recip", x), -power)
        if power == 0.5:
            return apply("Sqrt", x)
        out = x
        for _ in range(int(power) - 1):
            out = apply("Mul", out, x)
        return out

    @staticmethod
    def general(x, y):
        """exp(y * log|x|), with the sign and the cases around 0 put right.

        Each piece is computed everywhere and `Where` picks one. A piece must not divide by 0 where it is
        not picked, because its infinite slope times 0 is nan. So it gets a harmless 1 there instead.
        """
        shape = x.shape
        zero, one = const(0.0, shape), const(1.0, shape)

        def where(condition, a, b):
            return apply("Where", condition, a, b)

        nonzero = apply("Ne", x, zero)
        size_ = apply("Exp", apply("Mul", y, apply("Log", _abs(where(nonzero, x, one)))))
        half = _scale(y, 0.5)
        odd = apply("Ne", apply("Trunc", half), half)
        fraction = apply("Ne", apply("Trunc", y), y)
        # A factor, so that the slope is nan where the value is, and only there.
        below = where(fraction, const(math.nan, shape), where(odd, const(-1.0, shape), one))
        away_from_zero = apply("Mul", size_, where(_negative(x), below, one))

        # At x = 0 these have the right value and the right slope.
        y_negative, y_below_one = _negative(y), apply("Lt", y, one)
        y_rooted = apply("And", _positive(y), y_below_one)
        root = apply("Sqrt", where(nonzero, one, where(y_rooted, x, one)))
        inverse = apply("Recip", where(nonzero, one, where(y_negative, x, one)))
        above_one = where(apply("Lt", one, y), zero, x)
        at_zero = where(y_negative, inverse, where(y_below_one, root, above_one))

        out = where(nonzero, away_from_zero, at_zero)
        return where(apply("Ne", y, zero), out, one)


class GenericLog(OP):
    def __init__(self, base: Tensor, x: Tensor) -> None:
        super().__init__(base, x)

    def build(self, base, x):
        log = apply("Log", x)
        if base.op == "Const" and base.arg > 0:
            return log if base.arg == math.e else _scale(log, 1 / math.log(base.arg))
        shape = _common_shape(base.shape, x.shape)
        if shape is None:
            raise ShapeError(f"GenericLog: shapes {base.shape} and {x.shape} do not broadcast")
        inverse = apply("Recip", apply("Log", base))
        return apply("Mul", _broadcast(log, shape), _broadcast(inverse, shape))


class Exp(UnaryOP):
    def build(self, x):
        return apply("Exp", x)


class Abs(UnaryOP):
    def build(self, x):
        return _abs(x)


class Sin(UnaryOP):
    def build(self, x):
        return apply("Sin", x)


class Cos(UnaryOP):
    def build(self, x):
        return apply("Sin", _shift(x, math.pi / 2))


class Tanh(UnaryOP):
    def build(self, x):
        # exp(-2|x|) is at most 1, so nothing here can overflow.
        e = apply("Exp", _scale(_abs(x), -2.0))
        large = apply("Mul", _shift(_scale(e, -1.0), 1.0), apply("Recip", _shift(e, 1.0)))
        large = apply("Where", _negative(x), _scale(large, -1.0), large)
        # Near 0 that loses digits, because 1 - e is tiny. The start of the series is better there:
        # x - x^3/3 + 2x^5/15 - 17x^7/315
        xx = apply("Mul", x, x)
        series = const(-17 / 315, x.shape)
        for term in (2 / 15, -1 / 3, 1.0):
            series = _shift(apply("Mul", series, xx), term)
        near = apply("Lt", _abs(x), const(0.2, x.shape))
        return apply("Where", near, apply("Mul", series, x), large)


class Sigmoid(UnaryOP):
    def build(self, x):
        # 1 / (1 + e) above 0 and e / (1 + e) below, where e = exp(-|x|) cannot overflow.
        e = apply("Exp", _scale(_magnitude(x), -1.0))
        share = apply("Recip", _shift(e, 1.0))
        return apply("Where", _negative(x), apply("Mul", e, share), share)


class Softplus(UnaryOP):
    def build(self, x):
        e = apply("Exp", _scale(_abs(x), -1.0))
        return apply("Add", apply("Max", x, const(0.0, x.shape)), apply("Log", _shift(e, 1.0)))


def _magnitude(x: Node) -> Node:
    """|x| with slope 1 at 0, for ops that treat 0 as positive."""
    return apply("Where", _negative(x), _scale(x, -1.0), x)


class LeakyReLU(OP):
    def __init__(self, tensor1: Tensor, leaky_grad: float | Tensor | list = 0.01) -> None:
        self.leaky_grad = tensor1._operand(leaky_grad)
        if self.leaky_grad.capacity != 1:
            raise ShapeError(f"LeakyReLU: needs one slope, got shape {self.leaky_grad.shape}")
        super().__init__(tensor1, self.leaky_grad)

    def build(self, x, slope):
        if slope.op == "Const" and slope.arg == 0:
            # Not x * 0, which is nan for -inf. But nan itself must stay nan.
            below = apply("Where", apply("Ne", x, x), x, const(0.0, x.shape))
        else:
            slope = slope if slope.shape == () else apply("Reshape", slope, arg=())
            below = apply("Mul", x, _broadcast(slope, x.shape))
        return apply("Where", _positive(x), x, below)


class MatMul(OP):
    def __init__(self, tensor1: Tensor, tensor2: Tensor) -> None:
        super().__init__(tensor1, tensor2)

    def build(self, a, b):
        fits = len(a.shape) >= 2 and len(b.shape) >= 2 and a.shape[-1] == b.shape[-2]
        batch = _common_shape(a.shape[:-2], b.shape[:-2]) if fits else None
        if batch is None:
            raise ShapeError(f"MatMul: shapes {a.shape} and {b.shape} do not fit")
        (rows, inner), columns = a.shape[-2:], b.shape[-1]
        # Multiply every row with every column, then add up.
        cube = (*batch, rows, columns, inner)
        order = (*range(len(b.shape) - 2), len(b.shape) - 1, len(b.shape) - 2)
        b = apply("Permute", b, arg=order)
        a = apply("Reshape", a, arg=(*a.shape[:-2], rows, 1, inner))
        b = apply("Reshape", b, arg=(*b.shape[:-2], 1, columns, inner))
        products = apply("Mul", _broadcast(a, cube), _broadcast(b, cube))
        total = apply("ReduceSum", products, arg=(len(cube) - 1,))
        return apply("Reshape", total, arg=cube[:-1])


class ReduceOP(OP):
    """Combines the values along one axis, which disappears."""

    def __init__(self, tensor1: Tensor, axis: int) -> None:
        self.axis = _axis(type(self).__name__, axis, tensor1.shape)
        super().__init__(tensor1)

    def drop(self, x: Node) -> Node:
        return apply("Reshape", x, arg=x.shape[: self.axis] + x.shape[self.axis + 1 :])

    def largest(self, x: Node) -> Node:
        if x.shape[self.axis] == 0:
            raise ShapeError(f"{type(self).__name__}: axis {self.axis} of shape {x.shape} is empty")
        return self.drop(apply("ReduceMax", x, arg=(self.axis,)))


class Sum(ReduceOP):
    def build(self, x):
        return self.drop(apply("ReduceSum", x, arg=(self.axis,)))


class Max(ReduceOP):
    def build(self, x):
        return self.largest(x)


class Min(ReduceOP):
    def build(self, x):
        return _scale(self.largest(_scale(x, -1.0)), -1.0)


class ShapeOP(OP):
    def __init__(self, tensor1: Tensor, new_shape) -> None:
        self.new_shape = _fill_in(tensor1.shape, new_shape)
        super().__init__(tensor1)

    def build(self, x):
        return apply("Reshape", x, arg=self.new_shape)


class ExpandOP(OP):
    def __init__(self, tensor1: Tensor, new_shape) -> None:
        self.new_shape = tuple(int(d) for d in new_shape)
        super().__init__(tensor1)

    def build(self, x):
        return apply("Expand", x, arg=self.new_shape)


class PermuteOP(OP):
    def __init__(self, tensor1: Tensor, dims) -> None:
        self.dims = tuple(_axis("Permute", d, tensor1.shape) for d in dims)
        super().__init__(tensor1)

    def build(self, x):
        return apply("Permute", x, arg=self.dims)


class WindowOP(OP):
    """Looks at images through a moving window. Images have the shape (batch, channels, *image), with any
    number of image axes. A setting is one number for each of those, or a single one for all of them."""

    def __init__(self, *parents: Tensor, **settings) -> None:
        self.settings = {}
        axes = max(len(parents[0].shape) - 2, 0)
        for name, value in settings.items():
            each = tuple(value) if isinstance(value, (tuple, list)) else (value,) * axes
            least = 0 if name == "padding" else 1
            whole = all(isinstance(v, (int, np.integer)) for v in each)
            if len(each) != axes or not whole or any(v < least for v in each):
                raise ValueError(
                    f"{type(self).__name__}: {name} must be {axes} whole numbers from {least}, not {value!r}"
                )
            self.settings[name] = tuple(int(v) for v in each)
        super().__init__(*parents)

    def build(self, *src):
        try:
            pads = tuple((p, p) for p in self.settings["padding"])
            return self.look(*src, pads=pads, **{k: v for k, v in self.settings.items() if k != "padding"})
        except ShapeError as e:
            raise ShapeError(f"{type(self).__name__}: {e}") from None


class Conv(WindowOP):
    """A convolution with weights of shape (out, in / groups, *window) and a bias of shape (out,)."""

    def __init__(
        self, x: Tensor, weights: Tensor, bias: Tensor | None = None, *, stride=1, padding=0, dilation=1, groups=1
    ) -> None:
        self.groups = groups
        parents = [x, weights] if bias is None else [x, weights, bias]
        super().__init__(*parents, stride=stride, padding=padding, dilation=dilation)

    def look(self, x, weights, bias=None, **settings):
        return windows.convolve(x, weights, bias, groups=self.groups, **settings)


class MaxPool(WindowOP):
    """The largest pixel in each window. The windows lie side by side unless a stride is given."""

    def __init__(self, x: Tensor, size, stride=None, padding=0, dilation=1) -> None:
        stride = size if stride is None else stride
        super().__init__(x, window=size, stride=stride, padding=padding, dilation=dilation)

    def look(self, x, **settings):
        windows.check_pool(settings["window"], settings["dilation"], settings["pads"])
        return windows.max_pool(x, **settings)


class AveragePool(WindowOP):
    """The mean of each window, where padding counts as 0."""

    def __init__(self, x: Tensor, size, stride=None, padding=0) -> None:
        super().__init__(x, window=size, stride=size if stride is None else stride, padding=padding)

    def look(self, x, **settings):
        dilation = (1,) * len(settings["window"])
        windows.check_pool(settings["window"], dilation, settings["pads"])
        return windows.average_pool(x, dilation=dilation, count_padding=True, **settings)


class Dropout(OP):
    """While training, sets each element to 0 with this probability, at random, and scales up the others to
    make up for it. Each run of the context drops others."""

    def __init__(self, x: Tensor, rate: float = 0.5) -> None:
        if not 0 <= rate <= 1:
            raise ValueError(f"Dropout: the rate must be from 0 to 1, not {rate}")
        self.rate = float(rate)
        self.training = True  # `Model.eval` switches this off.
        super().__init__(x)

    def build(self, x):
        if not self.training or self.rate == 0:
            return x
        bits = rng.random_bits(x.shape, self.device.value)
        limit = min(round((1 - self.rate) * 2**32), 2**32 - 1)
        kept = apply("Lt", bits, const(limit, x.shape, "u32"))
        larger = _scale(x, 1 / (1 - self.rate) if self.rate < 1 else 0.0)
        return apply("Where", kept, larger, const(0.0, x.shape))


class StopGrad(OP):
    """The same value, which gradients do not pass through."""

    passes_gradients = False

    def build(self, x):
        return apply("Detach", x)


def relu(x) -> LeakyReLU:
    return LeakyReLU(x, 0.0)


def leaky_relu(x, leaky_grad=0.01) -> LeakyReLU:
    return LeakyReLU(x, leaky_grad)


# Gradients


def _with_gradients(outputs: list[Tensor]) -> tuple[list[Tensor], set[Tensor]]:
    """Everything behind the outputs, inputs first, and which of it gets a gradient."""
    order = lazy._in_order(outputs, lambda t: t.parents if t.is_op else ())
    needs = set()
    for t in order:
        if t.passes_gradients and any(p in needs for p in t.parents) if t.is_op else t.requires_grad:
            needs.add(t)
    return order, needs


def _backward(outputs: list[Tensor], accumulate: bool) -> bool:
    """Gives every tensor behind the outputs the gradient of their sum. Says whether there was any."""
    order, needs = _with_gradients(outputs)
    outputs = [t for t in outputs if t in needs]
    if not outputs:
        return False

    # The node each tensor had when the outputs were computed from it. It may have a newer one by now.
    nodes = {t: t.node for t in outputs}
    for t in reversed(order):
        if not t.is_op or t not in nodes:  # Perhaps only a detached tensor was made from it.
            continue
        if t.node is not nodes[t]:
            raise RuntimeError(
                f"backward: a {type(t).__name__} of shape {t.shape} has run again since this was computed "
                "from it; call backward() before the next run"
            )
        for parent, node in zip(t.parents, t.used):
            if parent in needs and nodes.setdefault(parent, node) is not node:
                raise RuntimeError(
                    f"backward: a {type(parent).__name__} of shape {parent.shape} changed between two "
                    "uses, so it has no single gradient; call forward() first"
                )

    totals = []
    for t in outputs:
        node = nodes[t]
        if size(node.shape) != 1:
            node = apply("ReduceSum", node, arg=tuple(range(len(node.shape))))
        totals.append(node if node.shape == () else apply("Reshape", node, arg=()))
    loss = totals[0]
    for node in totals[1:]:
        loss = apply("Add", loss, node)

    leaves = [t for t in nodes if not t.is_op]
    shared = Gradients(loss, [nodes[t] for t in leaves], [nodes[t] for t in outputs])
    for t, node in zip(leaves, shared.nodes()):
        grad = Tensor._of(node, t.device)
        if accumulate:
            t.add_grad(grad)
        else:
            t.grads = grad
    for t in nodes:
        if not t.is_op:
            continue
        before = t.grads if accumulate else None
        t.grads = None
        t._grads_from = (loss, nodes[t])
        if before is not None:
            now, t.grads = t.grads, before
            t.add_grad(now)
    return True


class TensorContext(_Saved):
    """Remembers the operators used inside it, so that they can run again with new inputs.

    New tensors made inside it go to its device.
    """

    current_context: TensorContext | None = None

    def __init__(self, device=None) -> None:
        self.device = _place(device)
        self.reset()
        self._outer: list[TensorContext | None] = []

    def reset(self, *, keep_weights: bool = False) -> None:
        """Forgets every operator."""
        kept = self.weights_enabled() if keep_weights else []
        self.ops: list[OP] = []
        self.operands: list[Tensor] = kept

    def __enter__(self) -> TensorContext:
        self._outer.append(TensorContext.current_context)
        TensorContext.current_context = self
        return self

    def __exit__(self, *_) -> None:
        TensorContext.current_context = self._outer.pop()

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_outer": []}

    def _restore(self, state: dict, device: TensorOpsDevice) -> None:
        self.__dict__.update(state)
        self.device = device

    def add_op(self, op: OP) -> None:
        self.ops.append(op)
        self.add_operands([p for p in op.parents if not p.is_op])

    def add_operands(self, operands) -> None:
        for t in operands if isinstance(operands, list) else [operands]:
            if not any(t is known for known in self.operands):
                self.operands.append(t)

    def get_flatten(self) -> list[Tensor]:
        return self.operands

    def weights_enabled(self) -> list[Tensor]:
        return [t for t in [*self.operands, *self.ops] if t.weight]

    def grads_enabled(self) -> list[Tensor]:
        return [t for t in [*self.operands, *self.ops] if t.requires_grad]

    def zero_grads(self) -> None:
        for t in [*self.operands, *self.ops]:
            t.grads = None

    def forward(self, recompute: bool = True) -> None:
        """Takes the inputs as they are now. The work itself happens when a value is read."""
        if recompute:
            for op in self.ops:
                op.rebuild()

    def backward(self, *, accumulate: bool = False, device_optim=None) -> None:
        """Finds the gradient of the sum of every result that nothing else here uses. With an optimiser,
        also takes one step."""
        if not accumulate:
            self.zero_grads()
        used = {p for op in self.ops for p in op.parents}
        _backward([op for op in self.ops if op not in used], accumulate)
        if device_optim is not None:
            device_optim.step()

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops)

    def __repr__(self) -> str:
        return f"TensorContext({len(self.ops)} operators, {len(self.operands)} inputs)"
