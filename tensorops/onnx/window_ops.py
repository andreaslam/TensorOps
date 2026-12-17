"""Operators that look at images through a moving window, and batch normalisation, which often follows them."""

from .. import windows
from ..lazy import Node, ShapeError, apply, const, in_memory
from .math_ops import add, div, mul, sub
from .registry import operator
from .shape_ops import reshape


def settings(call, x: Node, window) -> dict:
    """The stride, the dilation and the padding, for every axis of the images. `extra` is the part of the
    padding that never counts as pixels."""
    image, n = x.shape[2:], len(window)

    def each(name, least):
        values = tuple(call.get(name) or (1,) * n)
        if len(values) != n or min(values, default=least) < least:
            raise ShapeError(f"{name} {values} do not fit a window of {tuple(window)}")
        return values

    if len(image) != n or min(window, default=0) < 1:
        raise ShapeError(f"a window of {tuple(window)} does not fit an input of shape {x.shape}")
    stride, dilation = each("strides", 1), each("dilations", 1)
    reach = windows.span(window, dilation)
    kind, pads = call.get("auto_pad", "NOTSET"), [(0, 0)] * n
    if kind in ("SAME_UPPER", "SAME_LOWER"):
        # As many places as the image has strides. An odd pixel goes after the image, or before it.
        totals = [max((-(-i // s) - 1) * s + r - i, 0) for i, s, r in zip(image, stride, reach)]
        pads = [(t // 2, t - t // 2) if kind == "SAME_UPPER" else (t - t // 2, t // 2) for t in totals]
    elif kind == "NOTSET":
        given = tuple(call.get("pads") or (0,) * 2 * n)
        if len(given) != 2 * n or min(given, default=0) < 0:
            raise ShapeError(f"pads {given} do not fit a window of {tuple(window)}")
        pads = list(zip(given[:n], given[n:]))
    elif kind != "VALID":
        raise call.unsupported(f"auto_pad {kind!r}")
    extra = [0] * n
    if call.get("ceil_mode", 0) and kind == "NOTSET":
        for axis, (i, s, r, (before, after)) in enumerate(zip(image, stride, reach, pads)):
            places = -(-(i + before + after - r) // s) + 1
            if (places - 1) * s >= i + before:
                places -= 1  # The last window would start in the padding.
            extra[axis] = max((places - 1) * s + r - (i + before + after), 0)
    return {"stride": stride, "dilation": dilation, "pads": tuple(pads), "extra": tuple(extra)}


def pool_settings(call, x: Node, window) -> dict:
    how = settings(call, x, window)
    if any(max(p) >= r for p, r in zip(how["pads"], windows.span(window, how["dilation"]))):
        # Some windows would hold nothing but padding, and have no largest pixel and no average.
        raise ShapeError(f"padding {how['pads']} is as large as the window {tuple(window)}")
    return how


@operator("Conv", since=11)
def conv(call, x, weights, bias=None):
    window, groups = weights.shape[2:], call.get("group", 1)
    if tuple(call.get("kernel_shape", window)) != window:
        raise ShapeError(f"kernel_shape {call.get('kernel_shape')} does not fit weights of shape {weights.shape}")
    windows.check_convolution(x.shape, weights.shape, bias and bias.shape, groups)
    how = settings(call, x, window)
    ordered = call.once(lambda w: windows.channels_last(w, groups), weights)
    return windows.convolve_ordered(x, ordered, bias, how["stride"], how["pads"], how["dilation"])


@operator("MaxPool", since=8)
def max_pool(call, x):
    if call.outputs > 1:
        raise call.unsupported("positions as a second output")
    window = tuple(call.get("kernel_shape"))
    how = pool_settings(call, x, window)
    pads = tuple((before, after + e) for (before, after), e in zip(how["pads"], how["extra"]))
    return windows.max_pool(x, window, how["stride"], pads, how["dilation"])


@operator("AveragePool", since=7)
def average_pool(call, x):
    window = tuple(call.get("kernel_shape"))
    return windows.average_pool(
        x, window, **pool_settings(call, x, window), count_padding=bool(call.get("count_include_pad", 0))
    )


@operator("BatchNormalization", since=9)
def batch_normalization(call, x, scale, bias, mean, variance):
    if call.get("training_mode", 0) or call.outputs > 1:
        raise call.unsupported("training switched on")
    epsilon = call.get("epsilon", 1e-5)

    def line(scale, bias, mean, variance):
        """The factor and what to add, so that only two steps are left for every pixel."""
        factor = div(scale, apply("Sqrt", add(variance, const(epsilon, variance.shape))))
        return [in_memory(v) for v in (factor, sub(bias, mul(mean, factor)))]

    factor, offset = call.once(line, scale, bias, mean, variance)
    channels = [1, *factor.shape, *(1,) * (len(x.shape) - 2)]
    return add(mul(x, reshape(factor, channels)), reshape(offset, channels))
