"""Operators that reshape, join, cut and pick."""

import numpy as np

from .. import lazy
from ..lazy import Node, ShapeError, apply
from ..tensor import _fill_in
from .registry import operator


def integers(x: Node) -> list[int]:
    """The numbers in a node. This is where a shape that the model computes becomes a real shape."""
    return [int(v) for v in lazy.known(x).reshape(-1)]


def reshape(x: Node, shape) -> Node:
    shape = tuple(shape)
    return x if shape == x.shape else apply("Reshape", x, arg=shape)


@operator("Shape", since=1)
def shape_(call, x):
    return call.data(np.array(x.shape[call.get("start", 0) : call.get("end")], np.int64))


@operator("Reshape", since=5)
def reshape_(call, x, shape):
    shape = integers(shape)
    if not call.get("allowzero", 0):  # 0 means: the same size as before.
        if any(d == 0 and i >= len(x.shape) for i, d in enumerate(shape)):
            raise ShapeError(f"Reshape: {shape} copies a size that {x.shape} does not have")
        shape = [x.shape[i] if d == 0 else d for i, d in enumerate(shape)]
    return reshape(x, _fill_in(x.shape, shape))
