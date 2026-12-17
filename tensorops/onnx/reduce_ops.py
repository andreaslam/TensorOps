"""Operators that combine many elements into one."""

import math

import numpy as np

from .. import lazy
from ..lazy import Node, apply, const, size
from ..tensor import _axis
from .math_ops import absolute, add, cast, div, either, equal, invert, less, like, mul, negative, sub, where
from .registry import operator
from .shape_ops import given_axes, positions, reshape


def reduced(op, x, axes, keep=True) -> Node:
    out = apply(op, x, arg=tuple(sorted(axes)))
    return out if keep else reshape(out, [d for a, d in enumerate(x.shape) if a not in axes])


def largest(x, axes, keep=True) -> Node:
    if x.dtype == "bool":
        count = total(cast(x, "i64"), axes, keep)
        return apply("Ne", count, zeros(count))
    return reduced("ReduceMax", x, axes, keep)


def zeros(x) -> Node:
    return like(0, x)


def reversed_order(x) -> Node:
    """Numbers of the same type, of which the largest belongs to the smallest."""
    return negative(x) if x.dtype == "f32" else apply("Xor", x, like(-1, x))


def smallest(x, axes, keep=True) -> Node:
    if x.dtype == "bool":
        return invert(largest(invert(x), axes, keep))
    return reversed_order(reduced("ReduceMax", reversed_order(x), axes, keep))


def total(x, axes, keep=True) -> Node:
    return reduced("ReduceSum", x, axes, keep)


def average(x, axes, keep=True) -> Node:
    count = size(x.shape[a] for a in axes)
    out = total(x, axes, keep)
    return mul(out, like(1 / count if count else math.nan, out)) if x.dtype == "f32" else div(out, like(count, out))


def reduction(name, function) -> None:
    @operator(name, since=1)
    def run(call, x, axes=None):
        axes = given_axes(call, x, axes)
        if not axes:
            if call.get("noop_with_empty_axes", 0):
                return x
            axes = range(len(x.shape))
        return function(x, sorted(set(axes)), call.get("keepdims", 1))


reduction("ReduceSum", total)
reduction("ReduceMean", average)
reduction("ReduceMax", largest)
reduction("ReduceMin", smallest)
reduction("ReduceProd", lambda x, axes, keep: reduced("ReduceProd", x, axes, keep))


# Softmax and its relatives


def along_axis(name):
    """For operators that worked on all axes from `axis` on before version 13, and on that one since."""

    def register(function):
        @operator(name, since=1)
        def run(call, x):
            if call.version >= 13:
                return function(call, x, _axis(name, call.get("axis", -1), x.shape))
            axis = call.get("axis", 1)
            axis = axis + len(x.shape) if axis < 0 else axis
            flat = reshape(x, (size(x.shape[:axis]), size(x.shape[axis:])))
            return reshape(function(call, flat, 1), x.shape)

        return function

    return register


@along_axis("Softmax")
def softmax(call, x, axis):
    powers = apply("Exp", sub(x, largest(x, [axis])))  # At most 1, so it cannot overflow.
    return div(powers, total(powers, [axis]))


@along_axis("LogSoftmax")
def log_softmax(call, x, axis):
    x = sub(x, largest(x, [axis]))
    return sub(x, apply("Log", total(apply("Exp", x), [axis])))


@along_axis("Hardmax")
def hardmax(call, x, axis):
    return cast(equal(positions(call, x.shape, axis), first_place(call, x, axis)), x.dtype)


def first_place(call, best_of, axis, last=False) -> Node:
    """Where the largest element along an axis is. With `last`, the last of them if there are several."""
    best = equal(best_of, largest(best_of, [axis]))
    if best_of.dtype == "f32":
        best = either(best, apply("Ne", best_of, best_of))  # nan counts as the largest, and equals nothing.
    place = positions(call, best_of.shape, axis)
    if last:
        return largest(where(best, place, like(-1, place)), [axis])
    return smallest(where(best, place, like(best_of.shape[axis], place)), [axis])


@operator("ArgMax", "ArgMin", since=1)
def best_place(call, x):
    axis = _axis(call.op, call.get("axis", 0), x.shape)
    if x.shape[axis] == 0:
        raise ValueError(f"axis {axis} of {x.shape} is empty")
    if call.op == "ArgMin":
        x = reversed_order(x)
    out = first_place(call, x, axis, call.get("select_last_index", 0))
    return out if call.get("keepdims", 1) else reshape(out, [d for a, d in enumerate(x.shape) if a != axis])


@operator("CumSum", since=11)
def running_sum(call, x, axis):
    """Adds up, for every place, all elements that count for it."""
    axis = _axis(call.op, int(lazy.known(axis).item()), x.shape)
    n = x.shape[axis]
    to, of = (call.data(np.arange(n, dtype=np.int64).reshape(shape)) for shape in ((n, 1), (1, n)))
    counts = less(to, of) if call.get("reverse", 0) else less(of, to)
    if not call.get("exclusive", 0):
        counts = either(counts, equal(to, of))
    # A new axis before the old one says which place the sum is for.
    counts = reshape(counts, [n if a in (axis, axis + 1) else 1 for a in range(len(x.shape) + 1)])
    x = reshape(x, (*x.shape[:axis], 1, *x.shape[axis:]))
    return total(where(counts, x, const(0, (), x.dtype)), [axis + 1], keep=False)


@operator("LpNormalization", since=1)
def normalise(call, x):
    axis, p = _axis(call.op, call.get("axis", -1), x.shape), call.get("p", 2)
    if p not in (1, 2):
        raise call.unsupported(f"p={p}")
    length = total(absolute(x) if p == 1 else mul(x, x), [axis])
    length = length if p == 1 else apply("Sqrt", length)
    return where(equal(length, zeros(length)), zeros(x), div(x, length))


@operator("GlobalAveragePool", "GlobalMaxPool", since=1)
def pool_everything(call, x):
    axes = range(2, len(x.shape))
    return largest(x, axes) if call.op == "GlobalMaxPool" else average(x, axes)
