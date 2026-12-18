"""Convolution and pooling, built from the core's primitives.

Both look at an image through a small window that moves across it. `windows` copies what each window sees
into axes of its own, at least on paper: nothing is copied if a loop can read it straight from the image.
After that, a convolution is a multiplication and a sum, and pooling is just a maximum or a sum.

Images have the shape (batch, channels, *image), with any number of image axes. The settings have one entry
for each of those. `pads` holds how much to add (before, after) each axis.
"""

import math

from .lazy import Node, ShapeError, apply, const, in_memory, size

LOWEST = {"f32": -math.inf, "i32": -(2**31), "i64": -(2**63), "u32": 0}


def span(window, dilation) -> tuple[int, ...]:
    """How many pixels a window reaches over, with its gaps."""
    return tuple(d * (k - 1) + 1 for k, d in zip(window, dilation))


def windows(x: Node, window, stride, dilation) -> Node:
    """What each window sees, in the shape (batch, channels, *places, *window)."""
    image, reach = x.shape[2:], span(window, dilation)
    if not image or 0 in window:
        raise ShapeError(f"windows of {tuple(window)} need images, not an input of shape {x.shape}")
    if any(r > i for r, i in zip(reach, image)):
        raise ShapeError(f"windows of {reach} do not fit in images of {image}")
    before = x.shape[:2]  # The axes in front of the one being cut.
    for axis, (i, k, s, d) in enumerate(zip(image, window, stride, dilation)):
        after = image[axis + 1 :] + tuple(window[:axis])
        places = (i - d * (k - 1) - 1) // s + 1
        # Repeat the axis, and cut the result into rows that are d longer than it. Then each row starts d
        # pixels further along than the one before, so row j holds pixel j of every window.
        copies = -(-k * (i + d) // i)
        x = apply("Reshape", x, arg=(*before, 1, i, *after))
        x = apply("Expand", x, arg=(*before, copies, i, *after))
        x = apply("Reshape", x, arg=(*before, copies * i, *after))
        x = _first(x, len(before), k * (i + d))
        x = apply("Reshape", x, arg=(*before, k, i + d, *after))
        x = _first(x, len(before) + 1, (places - 1) * s + 1)
        x = apply("Stride", x, arg=tuple(s if a == len(before) + 1 else 1 for a in range(len(x.shape))))
        # The row number goes to the end.
        row = len(before)
        x = apply("Permute", x, arg=(*(a for a in range(len(x.shape)) if a != row), row))
        before += (places,)
    return x


def _first(x: Node, axis: int, count: int) -> Node:
    return apply("Shrink", x, arg=tuple((0, count if a == axis else d) for a, d in enumerate(x.shape)))


def padded(x: Node, pads, value=0) -> Node:
    """The images with this value around them. They are stored: otherwise the loop that reads them would have
    to ask about every pixel whether it is padding, which is up to ten times slower."""
    if not any(map(any, pads)):
        return x
    around = ((0, 0), (0, 0), *pads)
    out = apply("Pad", x, arg=around)
    if value != 0:
        inside = apply("Pad", const(True, x.shape, "bool"), arg=around)
        out = apply("Where", inside, out, const(value, out.shape, x.dtype))
    return in_memory(out)


def channels_last(weights: Node, groups: int) -> Node:
    """Weights of shape (out, in, *window) in the order (groups, in, *window, out of each group).

    Then the weights that belong to neighbouring output channels are neighbours in memory, so a loop can
    compute a block of channels at once. There are nearly always enough of those to fill a block, unlike
    pixels: many networks shrink their images to 7 by 7.
    """
    out, *rest = weights.shape
    n = len(rest)
    x = apply("Reshape", weights, arg=(groups, out // groups, *rest))
    return in_memory(apply("Permute", x, arg=(0, *range(2, n + 2), 1)))


def check_convolution(x, weights, bias, groups) -> None:
    """Whether these shapes fit together."""
    fits = len(x) == len(weights) >= 3 and groups >= 1 and weights[0] % groups == 0
    if not fits or x[1] != weights[1] * groups:
        raise ShapeError(f"images of shape {x} and weights of shape {weights} do not fit, with {groups} groups")
    if bias is not None and bias != weights[:1]:
        raise ShapeError(f"the bias must have shape {weights[:1]}, not {bias}")


def convolve(x: Node, weights: Node, bias: Node | None, stride, pads, dilation, groups: int) -> Node:
    """Weights have the shape (out, in / groups, *window)."""
    check_convolution(x.shape, weights.shape, bias and bias.shape, groups)
    return convolve_ordered(x, channels_last(weights, groups), bias, stride, pads, dilation)


def convolve_ordered(x: Node, weights: Node, bias: Node | None, stride, pads, dilation) -> Node:
    """The same for weights that `channels_last` made."""
    groups, into, *window, out = weights.shape
    n = len(window)
    seen = windows(padded(x, pads), window, stride, dilation)
    batch, _, *rest = seen.shape
    places = tuple(rest[:n])
    # Both get the shape (batch, groups, *places, out, in, *window).
    everything = (batch, groups, *places, out, into, *window)
    if x.device == "metal" and _matrix_pays(into, window, stride):
        # On the GPU, what the windows see is stored as one matrix for each group, with a row for each
        # image and place and a column for each channel and pixel of the window. Then the output and both
        # gradients are plain matrix products, which run on its matrix units. Read through the windows,
        # the rows cannot be walked with one step. On the CPU, the copy made a step 5 times slower.
        seen = apply("Reshape", seen, arg=(batch, groups, into, *places, *window))
        seen = apply("Permute", seen, arg=(1, 0, *range(3, n + 3), 2, *range(n + 3, 2 * n + 3)))
        seen = in_memory(seen)
        seen = apply("Reshape", seen, arg=(groups, batch, *places, 1, into, *window))
        seen = apply("Permute", seen, arg=(1, 0, *range(2, 2 * n + 4)))
    else:
        seen = apply("Reshape", seen, arg=(batch, groups, into, *places, 1, *window))
        seen = apply("Permute", seen, arg=(0, 1, *range(3, n + 4), 2, *range(n + 4, 2 * n + 4)))
    weights = apply("Permute", weights, arg=(0, n + 2, *range(1, n + 2)))
    weights = apply("Reshape", weights, arg=(1, groups, *(1,) * n, out, into, *window))
    products = apply("Mul", *(apply("Expand", v, arg=everything) for v in (seen, weights)))
    total = apply("ReduceSum", products, arg=tuple(range(n + 3, 2 * n + 4)))
    total = apply("Reshape", total, arg=(batch, groups, *places, out))
    total = apply("Permute", total, arg=(0, 1, n + 2, *range(2, n + 2)))
    total = apply("Reshape", total, arg=(batch, groups * out, *places))
    if bias is None:
        return total
    bias = apply("Reshape", bias, arg=(1, groups * out, *(1,) * n))
    return apply("Add", total, apply("Expand", bias, arg=total.shape))


def _matrix_pays(into, window, stride) -> bool:
    """Whether storing the windows as a matrix lets the GPU use its matrix units. The sum must have at
    least 32 numbers, the least that the GPU gives them (`MATMULS` in the core). A window of one pixel,
    side by side, is the image itself, which can already be read as a matrix."""
    return into * math.prod(window) >= 32 and (math.prod(window) > 1 or any(s > 1 for s in stride))


def check_pool(window, dilation, pads) -> None:
    """Padding of more than half a window is refused, as in PyTorch. With much more, some windows would hold
    nothing but padding, and have no largest pixel."""
    if any(2 * max(p) > r for p, r in zip(pads, span(window, dilation))):
        raise ShapeError(f"padding {pads} is more than half of the window {tuple(window)}")


def _pool(op: str, x: Node, window, stride, dilation) -> Node:
    seen = windows(x, window, stride, dilation)
    n = len(window)
    out = apply(op, seen, arg=tuple(range(n + 2, 2 * n + 2)))
    return apply("Reshape", out, arg=seen.shape[: n + 2])


def max_pool(x: Node, window, stride, pads, dilation) -> Node:
    return _pool("ReduceMax", padded(x, pads, LOWEST[x.dtype]), window, stride, dilation)


def average_pool(x: Node, window, stride, pads, dilation, count_padding: bool, extra=None) -> Node:
    """`count_padding` says whether padding counts as pixels of value 0. `extra` is more padding after each
    axis, which never counts."""
    image, extra = x.shape[2:], extra or (0,) * len(window)
    counted = tuple(i + sum(p) for i, p in zip(image, pads)) if count_padding else image
    around = tuple((before, after + e) for (before, after), e in zip(pads, extra))
    total = _pool("ReduceSum", padded(x, around), window, stride, dilation)
    uncounted = tuple((0, e) for e in extra) if count_padding else around
    if not any(map(any, uncounted)):
        return apply("Mul", total, const(1 / size(window), total.shape))
    ones = padded(const(1.0, (1, 1, *counted)), uncounted)
    count = in_memory(_pool("ReduceSum", ones, window, stride, dilation))
    return apply("Div", total, apply("Expand", count, arg=total.shape))
