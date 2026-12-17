"""Operators that work on each element by itself, types, and matmul."""

from ..lazy import Node, ShapeError, apply, const
from ..tensor import _broadcast, _common_shape
from .registry import operator


def like(value, x: Node) -> Node:
    return const(value, x.shape, x.dtype)


def together(a: Node, b: Node) -> tuple[Node, Node]:
    """Both stretched to the shape they have in common. Nothing changes type by itself in ONNX."""
    shape = _common_shape(a.shape, b.shape)
    if shape is None:
        raise ShapeError(f"shapes {a.shape} and {b.shape} do not broadcast")
    if a.dtype != b.dtype:
        raise TypeError(f"types {a.dtype} and {b.dtype} differ")
    return _broadcast(a, shape), _broadcast(b, shape)


def binary(op, a, b) -> Node:
    return apply(op, *together(a, b))


@operator("Identity", since=1)
def identity(call, x):
    return x


@operator("Add", since=7)
def add_(call, a, b):
    return binary("Add", a, b)
