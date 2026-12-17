"""Operators that work on each element by itself, types, and matmul."""

import math
from functools import reduce

import numpy as np

from .. import lazy
from ..lazy import Node, ShapeError, apply, const
from ..tensor import LeakyReLU, MatMul, Pow, Sigmoid, Softplus, Tanh, _broadcast, _common_shape
from .registry import operator, type_name

# Helpers that make nodes. The other files use them too.


def like(value, x: Node) -> Node:
    """A constant with the shape and type of a node."""
    if x.dtype == "u32":
        value %= 2**32  # -1 stands for the number that has the same effect.
    if x.dtype == "bool":
        value = bool(value)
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


def add(a, b) -> Node:
    return binary("Add", a, b)


def mul(a, b) -> Node:
    return binary("Mul", a, b)


def negative(x) -> Node:
    return apply("Mul", x, like(-1, x))


def sub(a, b) -> Node:
    return add(a, negative(b))


def div(a, b) -> Node:
    return binary("Div" if a.dtype == "f32" else "IDiv", a, b)


def less(a, b) -> Node:
    return binary("Lt", a, b)


def invert(x) -> Node:
    return apply("Xor", x, like(True, x))


def equal(a, b) -> Node:
    return invert(binary("Ne", a, b))


def either(a, b) -> Node:
    return binary("Or", a, b)


def where(condition, a, b) -> Node:
    a, b = together(a, b)
    shape = _common_shape(condition.shape, a.shape)
    if shape is None:
        raise ShapeError(f"shapes {condition.shape} and {a.shape} do not broadcast")
    return apply("Where", *[_broadcast(x, shape) for x in (condition, a, b)])


def larger(a, b) -> Node:
    return binary("Max", a, b)


def smaller(a, b) -> Node:
    if a.dtype == "f32":
        return negative(larger(negative(a), negative(b)))
    return where(less(b, a), b, a)  # The smallest whole number has no negative.


def floor(x) -> Node:
    cut = apply("Trunc", x)
    return where(less(x, cut), sub(cut, like(1.0, x)), cut)


def cast(x, dtype) -> Node:
    if x.dtype == dtype:
        return x
    if x.op == "Const" and abs(x.arg) < 2**24 and (dtype != "u32" or x.arg >= 0):
        # Stays a constant, which the compiler can see through.
        return const(np.asarray(x.arg).astype(lazy.NUMPY_TYPES[dtype]).item(), x.shape, dtype)
    if dtype == "bool":
        return apply("Ne", x, like(0, x))
    return apply("Cast", x, arg=dtype)


def polynomial(x, *factors) -> Node:
    """factors[0] + factors[1] * x + factors[2] * x^2 + ..."""
    out = like(factors[-1], x)
    for factor in reversed(factors[:-1]):
        out = add(mul(out, x), like(factor, x))
    return out


# One input


def simple(name, since, function) -> None:
    """Registers an operator that has no settings."""
    operator(name, since=since)(lambda call, *inputs: function(*inputs))


def absolute(x):
    return where(less(x, like(0, x)), negative(x), x) if x.dtype != "f32" else larger(x, negative(x))


def sign(x):
    zero = like(0, x)
    out = sub(cast(less(zero, x), x.dtype), cast(less(x, zero), x.dtype))
    return out if x.dtype != "f32" else where(apply("Ne", x, x), x, out)


def round_to_even(x):
    below = floor(x)
    rest = sub(x, below)
    above = add(below, like(1.0, x))
    half = mul(below, like(0.5, x))
    even = where(equal(floor(half), half), below, above)
    half = like(0.5, x)
    return where(less(rest, half), below, where(less(half, rest), above, even))


def sinh(x):
    # Halving inside the exponent, because exp(x) overflows before sinh(x) does.
    up, down = (apply("Exp", add(side, like(-math.log(2), x))) for side in (x, negative(x)))
    xx = mul(x, x)
    near = mul(x, polynomial(xx, 1, 1 / 6, 1 / 120, 1 / 5040, 1 / 362880))
    return where(less(absolute(x), like(1.0, x)), near, sub(up, down))


def cosh(x):
    up, down = (apply("Exp", add(side, like(-math.log(2), x))) for side in (x, negative(x)))
    return add(up, down)


def cos(x):
    # Not sin(x + pi / 2): adding to a large x rounds it.
    half = apply("Sin", mul(x, like(0.5, x)))
    return sub(like(1.0, x), mul(like(2.0, x), mul(half, half)))


def erf(x):
    size, xx = absolute(x), mul(x, x)
    # The start of the series, which is exact enough below 1.
    terms = [2 / math.sqrt(math.pi) * (-1) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(11)]
    near = mul(x, polynomial(xx, *terms))
    # Formula 7.1.26 from Abramowitz and Stegun, off by at most 1.5e-7.
    t = apply("Recip", polynomial(size, 1.0, 0.3275911))
    fit = polynomial(t, 0, 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)
    far = sub(like(1.0, x), mul(fit, apply("Exp", negative(xx))))
    far = where(less(x, like(0.0, x)), negative(far), far)
    return where(less(size, like(1.0, x)), near, far)


def relu(x):
    return LeakyReLU.build(None, x, const(0.0)) if x.dtype == "f32" else larger(x, like(0, x))


simple("Identity", 1, lambda x: x)
simple("Neg", 6, negative)
simple("Abs", 6, absolute)
simple("Sign", 9, sign)
simple("Floor", 6, floor)
simple("Ceil", 6, lambda x: negative(floor(negative(x))))
simple("Round", 11, round_to_even)
simple("Reciprocal", 6, lambda x: apply("Recip", x))
simple("Sqrt", 6, lambda x: apply("Sqrt", x))
simple("Exp", 6, lambda x: apply("Exp", x))
simple("Log", 6, lambda x: apply("Log", x))
simple("Sin", 7, lambda x: apply("Sin", x))
simple("Cos", 7, cos)
simple("Tan", 7, lambda x: div(apply("Sin", x), cos(x)))
simple("Sinh", 9, sinh)
simple("Cosh", 9, cosh)
simple("Tanh", 6, lambda x: Tanh.build(None, x))
simple("Sigmoid", 6, lambda x: Sigmoid.build(None, x))
simple("Softplus", 1, lambda x: Softplus.build(None, x))
simple("Erf", 9, erf)
simple("Relu", 6, relu)
simple("Not", 1, invert)
simple("BitwiseNot", 18, lambda x: apply("Xor", x, like(-1, x)))
simple("IsNaN", 9, lambda x: apply("Ne", x, x))


@operator("LeakyRelu", since=6)
def leaky_relu(call, x):
    return LeakyReLU.build(None, x, const(call.get("alpha", 0.01)))


@operator("IsInf", since=10)
def is_infinite(call, x):
    above = equal(x, like(math.inf, x)) if call.get("detect_positive", 1) else const(False, x.shape, "bool")
    below = equal(x, like(-math.inf, x)) if call.get("detect_negative", 1) else const(False, x.shape, "bool")
    return either(above, below)


# Two inputs

simple("Add", 7, add)
simple("Sub", 7, sub)
simple("Mul", 7, mul)
simple("Div", 7, div)
simple("Less", 9, less)
simple("Greater", 9, lambda a, b: less(b, a))
simple("Equal", 11, equal)
simple("LessOrEqual", 12, lambda a, b: either(less(a, b), equal(a, b)))
simple("GreaterOrEqual", 12, lambda a, b: either(less(b, a), equal(a, b)))
simple("And", 7, lambda a, b: binary("And", a, b))
simple("Or", 7, either)
simple("Xor", 7, lambda a, b: binary("Xor", a, b))
simple("BitwiseAnd", 18, lambda a, b: binary("And", a, b))
simple("BitwiseOr", 18, either)
simple("BitwiseXor", 18, lambda a, b: binary("Xor", a, b))


def rounding_error(a, b, product) -> Node:
    """What has to be added to a * b, rounded as it is, to get the exact product (Dekker's method)."""

    def halves(x):
        # Each has at most 12 of the 24 digits, so multiplying two of them is exact.
        scaled = mul(x, like(4097.0, x))
        high = sub(scaled, sub(scaled, x))
        return high, sub(x, high)

    (a1, a2), (b1, b2) = halves(a), halves(b)
    error = add(add(add(sub(mul(a1, b1), product), mul(a1, b2)), mul(a2, b1)), mul(a2, b2))
    return where(less(absolute(error), like(math.inf, a)), error, like(0.0, a))  # Not for huge numbers.


@operator("Mod", since=10)
def mod(call, a, b):
    like_c = call.get("fmod", 0)  # Rounds the quotient as C does, towards 0.
    a, b = together(a, b)
    if a.dtype == "f32":
        if not like_c and call.version < 28:
            raise call.unsupported("fmod=0 and decimals, which opset 28 introduced")
        # Exact as long as a / b is below 2^24.
        times, zero = apply("Trunc", div(a, b)), like(0.0, a)
        product = mul(times, b)
        rest = sub(sub(a, product), rounding_error(times, b, product))
        # If a / b was rounded up to a whole number, that is one b too many.
        too_many = either(apply("And", less(zero, a), less(rest, zero)), apply("And", less(a, zero), less(zero, rest)))
        back = where(less(a, zero), negative(absolute(b)), absolute(b))
        rest = where(too_many, add(rest, back), rest)
        rest = where(equal(times, zero), a, rest)  # 0 * inf would be nan.
    else:
        rest = apply("Mod", a, b)
    if like_c or a.dtype == "u32":
        return rest
    # So far it has the sign of `a`. It should have that of `b`.
    zero = like(0, rest)
    wrong = apply("And", apply("Ne", rest, zero), apply("Xor", less(rest, zero), less(b, zero)))
    return where(wrong, add(rest, b), rest)


def whole_power(a, b):
    """a to the power b for whole numbers, by squaring."""
    shape = _common_shape(a.shape, b.shape)
    if shape is None:
        raise ShapeError(f"shapes {a.shape} and {b.shape} do not broadcast")
    a, b = _broadcast(a, shape), _broadcast(cast(b, "i64"), shape)
    zero, one, two = like(0, a), like(1, a), like(2, b)
    # From 64 on, everything but 0, 1 and -1 has overflowed, and for those only odd or even matters.
    size = absolute(b)
    left = where(less(size, like(64, b)), size, add(like(64, b), apply("Mod", size, two)))
    out, square = one, a
    for _ in range(7):
        out = where(equal(apply("Mod", left, two), like(1, b)), mul(out, square), out)
        left, square = apply("IDiv", left, two), mul(square, square)
    small = equal(a, one) if a.dtype == "u32" else either(equal(a, one), equal(a, like(-1, a)))
    return where(less(b, like(0, b)), where(small, out, zero), out)


@operator("Pow", since=7)
def power(call, a, b):
    """The result has the type of the first input."""
    if a.dtype != "f32":
        if b.dtype != "f32":
            return whole_power(a, b)
        rounded = cast(power(call, cast(a, "f32"), b), a.dtype)
        return where(equal(apply("Trunc", b), b), whole_power(a, b), rounded)
    return Pow.combine(Pow, *together(a, cast(b, "f32")))


@operator("BitShift", since=11)
def shift(call, a, by):
    a, by = together(a, by)
    dtype, zero = lazy.NUMPY_TYPES[a.dtype], like(0, a)
    bits = 8 * dtype().itemsize
    powers = call.data(np.left_shift(np.ones(bits, dtype), np.arange(bits, dtype=dtype)))
    gone = either(less(by, zero), less(like(bits - 1, by), by))
    powers = apply("Gather", powers, cast(where(gone, zero, by), "i64"), arg=0)
    if call.get("direction") == "LEFT":
        return where(gone, zero, mul(a, powers))
    # The sign moves in from the left. Dividing rounds towards 0, so do it with the bits of a negative
    # number inverted, which makes it positive.
    sign = where(less(a, zero), like(-1, a), zero) if a.dtype != "u32" else zero
    divided = apply("Xor", apply("IDiv", apply("Xor", a, sign), powers), sign)
    return where(gone, sign, divided)


# Any number of inputs

operator("Max", since=8)(lambda call, *xs: reduce(larger, xs))
operator("Min", since=8)(lambda call, *xs: reduce(smaller, xs))
operator("Sum", since=8)(lambda call, *xs: reduce(add, xs))


@operator("Mean", since=8)
def mean(call, *xs):
    total = reduce(add, xs)
    return mul(total, like(1 / len(xs), total))


@operator("Clip", since=11)
def clip(call, x, low=None, high=None):
    x = x if low is None else larger(x, low)
    return x if high is None else smaller(x, high)


simple("Where", 9, where)


@operator("Dropout", since=12)
def dropout(call, x, rate=None, training=None):
    """Only does something in training, which needs random numbers."""
    on = training is not None and lazy.known(training).item()
    if on and (rate is None or lazy.known(rate).item() != 0):
        raise call.unsupported("training switched on")
    return [x, const(True, x.shape, "bool")][: call.outputs]


# Types


@operator("Cast", since=9)
def cast_(call, x):
    return cast(x, type_name(call.get("to")))


@operator("CastLike", since=15)
def cast_like(call, x, other):
    return cast(x, other.dtype)


# Matmul


def matmul(a, b) -> Node:
    if not a.shape or not b.shape:
        raise ShapeError(f"shapes {a.shape} and {b.shape} do not fit")
    if a.dtype != b.dtype:
        raise TypeError(f"types {a.dtype} and {b.dtype} differ")
    # A list is a row on the left and a column on the right, and that axis is not in the result.
    row, column = len(a.shape) == 1, len(b.shape) == 1
    a = apply("Reshape", a, arg=(1, *a.shape)) if row else a
    b = apply("Reshape", b, arg=(*b.shape, 1)) if column else b
    out = MatMul.build(None, a, b)
    if not row and not column:
        return out
    batch, sides = out.shape[:-2], out.shape[-2:]
    return apply("Reshape", out, arg=batch + sides[row : 2 - column])


simple("MatMul", 9, matmul)


@operator("Gemm", since=11)
def gemm(call, a, b, c=None):
    a = apply("Permute", a, arg=(1, 0)) if call.get("transA", 0) else a
    b = apply("Permute", b, arg=(1, 0)) if call.get("transB", 0) else b
    out = scaled(matmul(a, b), call.get("alpha", 1.0))
    return out if c is None else add(out, scaled(c, call.get("beta", 1.0)))


def scaled(x, by):
    if by == 1:
        return x
    if x.dtype != "f32" and by != int(by):
        raise TypeError(f"cannot scale {x.dtype} by {by}")
    return mul(x, like(by if x.dtype == "f32" else int(by), x))
