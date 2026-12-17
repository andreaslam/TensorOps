"""Operators that reshape, join, cut and pick."""

import math

import numpy as np

from .. import lazy
from ..lazy import Node, ShapeError, apply, const, size
from ..tensor import _axis, _broadcast, _fill_in
from .math_ops import add, cast, either, equal, invert, less, like, mul, where
from .registry import operator, type_name


def integers(x: Node) -> list[int]:
    """The numbers in a node. This is where a shape that the model computes becomes a real shape."""
    return [int(v) for v in lazy.known(x).reshape(-1)]


def reshape(x: Node, shape) -> Node:
    shape = tuple(shape)
    return x if shape == x.shape else apply("Reshape", x, arg=shape)


def positions(call, shape, axis) -> Node:
    """For every element of a shape, its place along one axis."""
    line = call.data(np.arange(shape[axis], dtype=np.int64))
    return _broadcast(reshape(line, [d if a == axis else 1 for a, d in enumerate(shape)]), tuple(shape))


def given_axes(call, x, axes, rank=None) -> list[int] | None:
    """The axes an operator works on. Newer versions take them as an input, older ones as a setting."""
    axes = call.get("axes") if axes is None else integers(axes)
    rank = len(x.shape) if rank is None else rank
    return None if axes is None else [_axis(call.op, a, range(rank)) for a in axes]


# Shapes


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


@operator("Size", since=1)
def size_(call, x):
    return const(size(x.shape), (), "i64")


@operator("Flatten", since=9)
def flatten(call, x):
    axis = call.get("axis", 1)
    axis = axis + len(x.shape) if axis < 0 else axis
    return reshape(x, (size(x.shape[:axis]), size(x.shape[axis:])))


@operator("Transpose", since=1)
def transpose(call, x):
    return apply("Permute", x, arg=tuple(call.get("perm", reversed(range(len(x.shape))))))


@operator("Expand", since=8)
def expand(call, x, shape):
    return _broadcast(x, np.broadcast_shapes(x.shape, tuple(integers(shape))))


@operator("Squeeze", since=1)
def squeeze(call, x, axes=None):
    axes = given_axes(call, x, axes)
    axes = [a for a, d in enumerate(x.shape) if d == 1] if axes is None else axes
    if any(x.shape[a] != 1 for a in axes):
        raise ShapeError(f"can only remove axes of size 1, not {axes} of {x.shape}")
    return reshape(x, [d for a, d in enumerate(x.shape) if a not in axes])


@operator("Unsqueeze", since=1)
def unsqueeze(call, x, axes=None):
    count = len(call.get("axes") if axes is None else integers(axes))
    rank = len(x.shape) + count
    axes = given_axes(call, x, axes, rank)
    if len(set(axes)) != count:
        raise ShapeError(f"got an axis twice: {axes}")
    sizes = iter(x.shape)
    return reshape(x, [1 if a in axes else next(sizes) for a in range(rank)])


@operator("SpaceToDepth", since=1)
def space_to_depth(call, x):
    (n, c, h, w), b = x.shape, call.get("blocksize")
    order = (0, 3, 5, 1, 2, 4) if call.get("mode", "DCR") == "DCR" else (0, 1, 3, 5, 2, 4)
    x = apply("Permute", reshape(x, (n, c, h // b, b, w // b, b)), arg=order)
    return reshape(x, (n, c * b * b, h // b, w // b))


@operator("DepthToSpace", since=11)
def depth_to_space(call, x):
    (n, c, h, w), b = x.shape, call.get("blocksize")
    if call.get("mode", "DCR") == "DCR":
        x = apply("Permute", reshape(x, (n, b, b, c // (b * b), h, w)), arg=(0, 3, 4, 1, 5, 2))
    else:
        x = apply("Permute", reshape(x, (n, c // (b * b), b, b, h, w)), arg=(0, 1, 4, 2, 5, 3))
    return reshape(x, (n, c // (b * b), h * b, w * b))


# Joining and cutting


def cut(x, axis, start, end) -> Node:
    return apply("Shrink", x, arg=tuple((start, end) if a == axis else (0, d) for a, d in enumerate(x.shape)))


def joined(call, parts, axis) -> Node:
    others = {p.shape[:axis] + p.shape[axis + 1 :] for p in parts}
    if len(others) > 1:
        raise ShapeError(f"shapes {', '.join(str(p.shape) for p in parts)} do not fit together")
    shape = list(parts[0].shape)
    shape[axis] = sum(p.shape[axis] for p in parts)
    place, start, out = positions(call, shape, axis), 0, None
    for part in parts:
        # Every part gets zeros around it, and then each place picks its own part.
        end = start + part.shape[axis]
        around = [(start, shape[axis] - end) if a == axis else (0, 0) for a in range(len(shape))]
        part = apply("Pad", part, arg=tuple(around))
        out = part if out is None else where(less(place, like(start, place)), out, part)
        start = end
    return out


@operator("Concat", since=4)
def concat(call, *parts):
    axis = _axis(call.op, call.get("axis"), parts[0].shape)
    if len({len(p.shape) for p in parts}) > 1:
        raise ShapeError("the inputs have different numbers of axes")
    if len({p.dtype for p in parts}) > 1:
        raise TypeError("the inputs have different types")
    parts = [p for p in parts if p.shape[axis]] or parts[:1]
    return parts[0] if len(parts) == 1 else joined(call, parts, axis)


@operator("Split", since=2)
def split(call, x, sizes=None):
    axis = _axis(call.op, call.get("axis", 0), x.shape)
    total = x.shape[axis]
    sizes = call.get("split") if sizes is None else integers(sizes)
    if sizes is None:
        count = call.get("num_outputs", call.outputs)
        if total % count and call.version < 18:
            raise ShapeError(f"cannot split {total} into {count} equal parts")
        each = -(-total // count)
        sizes = [each] * (count - 1) + [total - each * (count - 1)]
    if sum(sizes) != total or min(sizes) < 0 or len(sizes) != call.outputs:
        raise ShapeError(f"cannot split {total} into {call.outputs} parts of sizes {sizes}")
    ends = np.cumsum(sizes).tolist()
    return [cut(x, axis, end - d, end) for d, end in zip(sizes, ends)]


@operator("Slice", since=10)
def slice_(call, x, starts, ends, axes=None, steps=None):
    starts, ends = integers(starts), integers(ends)
    axes = range(len(starts)) if axes is None else given_axes(call, x, axes)
    steps = [1] * len(starts) if steps is None else integers(steps)
    ranges, strides = [(0, d) for d in x.shape], [1] * len(x.shape)
    for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
        if step == 0:
            raise ValueError("a step cannot be 0")
        d = x.shape[axis]
        start, end = (v + d if v < 0 else v for v in (start, end))
        first, last = (0, d) if step > 0 else (-1, d - 1)
        taken = range(min(max(start, 0), last), min(max(end, first), last), step) if d else range(0)
        low, high = (min(taken), max(taken) + 1) if taken else (0, 0)
        # Stride counts from the far end if the step is negative, and that is the first element we want.
        ranges[axis], strides[axis] = (low, high), step
    return apply("Stride", apply("Shrink", x, arg=tuple(ranges)), arg=tuple(strides))


@operator("Pad", since=11)
def pad(call, x, amounts, value=None, axes=None):
    axes = list(range(len(x.shape))) if axes is None else given_axes(call, x, axes)
    amounts = integers(amounts)
    if len(amounts) != 2 * len(axes):
        raise ShapeError(f"got {len(amounts)} amounts for {len(axes)} axes")
    around = {a: (amounts[i], amounts[i + len(axes)]) for i, a in enumerate(axes)}
    around = [around.get(a, (0, 0)) for a in range(len(x.shape))]
    mode = call.get("mode", "constant")
    if mode not in ("constant", "reflect", "edge", "wrap"):
        raise call.unsupported(f"mode {mode!r}")
    if mode != "constant":
        for axis, (before, after) in enumerate(around):
            if before or after:
                # Padding the places gives the place that each new element is copied from.
                places = np.pad(np.arange(x.shape[axis]), (max(before, 0), max(after, 0)), mode)
                places = places[max(-before, 0) : len(places) - max(-after, 0)]
                x = apply("Gather", x, lazy.data(places, call.device), arg=axis)
        return x
    kept = tuple((max(-b, 0), d - max(-a, 0)) for d, (b, a) in zip(x.shape, around))
    x = apply("Shrink", x, arg=kept)
    around = tuple((max(b, 0), max(a, 0)) for b, a in around)
    out = apply("Pad", x, arg=around)
    if value is None:
        return out
    inside = apply("Pad", const(True, x.shape, "bool"), arg=around)
    return where(inside, out, reshape(value, ()))


@operator("Tile", since=6)
def tile(call, x, repeats):
    repeats = integers(repeats)
    if len(repeats) != len(x.shape):
        raise ShapeError(f"got {len(repeats)} repeats for shape {x.shape}")
    pairs = list(zip(repeats, x.shape))
    x = reshape(x, [part for _, d in pairs for part in (1, d)])
    x = apply("Expand", x, arg=tuple(part for pair in pairs for part in pair))
    return reshape(x, [n * d for n, d in pairs])


# Picking


def from_start(at, length) -> Node:
    """Indices counted from the start: -1 becomes the last one."""
    at = cast(at, "i64")
    return where(less(at, like(0, at)), add(at, like(length, at)), at)


def pick(x, places, lengths) -> Node:
    """The elements at the places, which hold one index for each of the first axes of x."""
    rest, total = x.shape[len(lengths) :], size(lengths)
    flat = like(0, places[0])
    good = const(True, flat.shape, "bool")
    for at, length in zip(places, lengths, strict=True):
        flat = add(mul(flat, like(length, flat)), at)
        inside = invert(either(less(at, like(0, at)), less(like(length - 1, at), at)))
        good = apply("And", good, inside)
    # An index outside its own axis could still be inside the whole. Send it where Gather raises.
    flat = where(good, flat, like(total, flat))
    return apply("Gather", reshape(x, (total, *rest)), flat, arg=0)


@operator("Gather", since=1)
def gather(call, x, at):
    axis = _axis(call.op, call.get("axis", 0), x.shape)
    return apply("Gather", x, from_start(at, x.shape[axis]), arg=axis)


@operator("GatherElements", since=11)
def gather_elements(call, x, at):
    axis = _axis(call.op, call.get("axis", 0), x.shape)
    if len(at.shape) != len(x.shape):
        raise ShapeError(f"shapes {x.shape} and {at.shape} have different numbers of axes")
    places = [positions(call, at.shape, a) for a in range(len(x.shape))]
    places[axis] = from_start(at, x.shape[axis])
    return pick(x, places, x.shape)


@operator("GatherND", since=11)
def gather_nd(call, x, at):
    batch, count = call.get("batch_dims", 0), at.shape[-1]
    if x.shape[:batch] != at.shape[:batch] or batch + count > len(x.shape):
        raise ShapeError(f"shapes {x.shape} and {at.shape} do not fit")
    shape, last = at.shape[:-1], len(at.shape) - 1
    places = [positions(call, shape, a) for a in range(batch)]
    for i in range(count):
        places.append(from_start(reshape(cut(at, last, i, i + 1), shape), x.shape[batch + i]))
    return pick(x, places, x.shape[: batch + count])


@operator("Trilu", since=14)
def triangle(call, x, k=None):
    k = 0 if k is None else lazy.known(k).item()
    rank = len(x.shape)
    row, column = positions(call, x.shape, rank - 2), positions(call, x.shape, rank - 1)
    diagonal = add(row, like(k, row))
    out = less(column, diagonal) if call.get("upper", 1) else less(diagonal, column)
    return where(out, like(0, x), x)


@operator("OneHot", since=11)
def one_hot(call, at, depth, values):
    depth = int(lazy.known(depth).item())
    axis = _axis(call.op, call.get("axis", -1), range(len(at.shape) + 1))
    shape = [*at.shape[:axis], depth, *at.shape[axis:]]
    at = reshape(from_start(at, depth), [1 if a == axis else d for a, d in enumerate(shape)])
    return where(equal(at, positions(call, shape, axis)), cut(values, 0, 1, 2), cut(values, 0, 0, 1))


# Constants


@operator("Constant", since=1)
def constant(call):
    [(name, value)] = call.attributes.items()
    if name == "value":
        return call.data(call.array(value))
    if name not in ("value_float", "value_floats", "value_int", "value_ints"):
        raise call.unsupported(name)
    return call.data(np.array(value, np.float32 if "float" in name else np.int64))


@operator("ConstantOfShape", since=9)
def constant_of_shape(call, shape):
    value = call.get("value")
    value = call.data(np.zeros(1, np.float32) if value is None else call.array(value))
    return const(value.arg, tuple(integers(shape)), value.dtype)


@operator("Range", since=11)
def range_(call, start, stop, step):
    dtype = lazy.NUMPY_TYPES[start.dtype]
    start, stop, step = (lazy.known(x).item() for x in (start, stop, step))
    count = max(math.ceil((stop - start) / step), 0)
    return call.data((start + np.arange(count) * step).astype(dtype))


@operator("EyeLike", since=9)
def eye_like(call, x):
    dtype = type_name(call.get("dtype")) if call.get("dtype") else x.dtype
    return call.data(np.eye(*x.shape, k=call.get("k", 0), dtype=lazy.NUMPY_TYPES[dtype]))
