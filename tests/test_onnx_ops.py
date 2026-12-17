"""Each ONNX operator, compared with ONNX Runtime where that has it."""

import math

import numpy as np
import pytest

pytest.importorskip("onnx")
from onnx import TensorProto
from onnx_checks import check, make, ours, same

from tensorops.onnx import UnsupportedOpError, import_onnx

F = np.array([[-2.5, -1.0, -0.5, 0.0], [0.3, 1.0, 1.5, 3.0]], np.float32)
ROW = np.array([2.0, -1.5, 0.5, 4.0], np.float32)
I = np.array([[-7, -1, 0, 3], [7, 2, 100, -100]], np.int32)
BY = np.array([2, -3, 5, 7], np.int32)
U = np.array([[1, 2, 3, 4], [5, 2**31, 2**32 - 1, 0]], np.uint32)
B = np.array([[True, False, True, False], [True, True, False, False]])
EXTREME = np.array([0, -0.0, 1e-6, -1e-6, 1e-30, 0.1, -0.1, 0.9, 1.1, -3, 6, 30, -30, 100, -100,
                    np.inf, -np.inf, np.nan], np.float32)  # fmt: skip
COLUMN = B[:, :1]


# Element by element


@pytest.mark.parametrize("op", "Abs Neg Sign Floor Ceil Round Relu LeakyRelu Sigmoid Tanh Softplus Exp Sin Cos Tan Sinh "
                         "Cosh Erf Reciprocal Identity Sqrt Log IsNaN IsInf".split())  # fmt: skip
def test_one_input(op):
    x = np.abs(F) + 0.1 if op in ("Sqrt", "Log") else F
    check([(op, "x", "y")], {"x": x}, rtol=2e-6 if op == "Erf" else 1e-5)


@pytest.mark.parametrize("op", "Tanh Sigmoid Softplus Erf Relu LeakyRelu Floor Ceil Round Sign Abs IsNaN IsInf".split())
def test_extreme_inputs(op):
    check([(op, "x", "y")], {"x": EXTREME}, rtol=1e-5, atol=1e-30 if op == "Erf" else 1e-7)


def test_erf():
    x = np.concatenate([np.linspace(-5, 5, 4001), np.geomspace(1e-6, 1, 50)]).astype(np.float32)
    want = np.array([math.erf(float(v)) for v in x], np.float32)
    same(ours([("Erf", "x", "y")], {"x": x}), want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("op", ["Abs", "Neg", "Sign"])
def test_one_whole_number(op):
    check([(op, "x", "y")], {"x": I})
    check([(op, "x", "y")], {"x": I.astype(np.int64)})


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Equal"])
def test_two_inputs(op):
    for a, b in [(F, ROW), (ROW, F), (F, F), (I, BY), (I.astype(np.int64), BY.astype(np.int64)), (F, ROW[:1])]:
        check([(op, "a b", "y")], {"a": a, "b": b})


def test_comparing_with_nan():
    x = np.array([np.nan, 1], np.float32)
    for op in ("Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Equal"):
        check([(op, "a b", "y")], {"a": x, "b": x})


def test_division_rounds_towards_zero():
    out = ours([("Div", "a b", "y")], {"a": np.array([-7, 7], np.int32), "b": np.array([2, -2], np.int32)})
    same(out, np.array([-3, -3], np.int32))


def test_unsigned_numbers_wrap():
    a, b = np.array([1, 5], np.uint32), np.array([2, 3], np.uint32)
    same(ours([("Sub", "a b", "y")], {"a": a, "b": b}), np.array([2**32 - 1, 2], np.uint32))
    same(ours([("Abs", "a", "y")], {"a": U}), U)
    same(ours([("Min", "a b", "y")], {"a": U, "b": U[::-1]}), np.minimum(U, U[::-1]))


def test_equal_for_booleans_and_unsigned():
    check([("Equal", "a b", "y")], {"a": B, "b": B[::-1]})
    same(ours([("Equal", "a b", "y")], {"a": U, "b": U[::-1]}), U == U[::-1])


def test_mod():
    for a, b in [(I, BY), (I.astype(np.int64), BY.astype(np.int64))]:
        same(check([("Mod", "a b", "y")], {"a": a, "b": b}), np.mod(a, b))
        same(check([("Mod", "a b", "y", {"fmod": 1})], {"a": a, "b": b}), np.fmod(a, b))
    check([("Mod", "a b", "y", {"fmod": 1})], {"a": F, "b": ROW})
    same(ours([("Mod", "a b", "y")], {"a": F, "b": ROW}, opset=28), np.mod(F, ROW))
    same(ours([("Mod", "a b", "y")], {"a": U, "b": U[:, :1]}), U % U[:, :1])


def test_division_rounds_once():
    n = np.arange(1, 201, dtype=np.float32)
    whole, by = (m.copy() for m in np.meshgrid(n, n, indexing="ij"))
    nodes = [("Div", "a b", "q"), ("Cast", "q", "y", {"to": TensorProto.INT64})]
    np.testing.assert_array_equal(ours(nodes, {"a": whole * by, "b": by}), whole.astype(np.int64))
    np.testing.assert_array_equal(ours([("Div", "a b", "y")], {"a": whole, "b": by}), whole / by)


def test_mod_of_decimals_is_exact():
    n = np.arange(1, 201, dtype=np.float32)
    whole, by = (m.copy() for m in np.meshgrid(n, n, indexing="ij"))
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 50_000)).astype(np.float32) * np.array([[1000], [1]], np.float32)
    under = np.nextafter(whole * by, np.float32(0))  # Just below a multiple, where the quotient rounds up.
    for a, b in [(whole * by, by), (whole, by), (under, by), (-under, by), (a, b)]:
        got = ours([("Mod", "a b", "y", {"fmod": 1})], {"a": a, "b": b})
        np.testing.assert_array_equal(got, np.fmod(a, b))


def test_mod_of_infinity():
    a = np.array([np.inf, 2, -2, 2, 0, np.nan], np.float32)
    b = np.array([2, np.inf, np.inf, -np.inf, np.inf, 1], np.float32)
    same(ours([("Mod", "a b", "y")], {"a": a, "b": b}, opset=28), np.array([np.nan, 2, np.inf, -np.inf, 0, np.nan], "f"))
    same(ours([("Mod", "a b", "y", {"fmod": 1})], {"a": a, "b": b}), np.array([np.nan, 2, -2, 2, 0, np.nan], "f"))


def test_round_takes_the_even_neighbour():
    x = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 8388609, 0.49999997], np.float32)
    same(check([("Round", "x", "y")], {"x": x}), np.array([0, 2, 2, 0, -2, 8388609, 0], np.float32))


def test_is_infinite_one_way():
    for settings in ({"detect_positive": 0}, {"detect_negative": 0}):
        check([("IsInf", "x", "y", settings)], {"x": EXTREME})


def test_powers():
    check([("Pow", "a b", "y")], {"a": F, "b": np.array([2.0], np.float32)})
    check([("Pow", "a b", "y")], {"a": np.abs(F), "b": ROW[:1]})
    check([("Pow", "a b", "y")], {"a": F}, constants={"b": np.float32(3)})
    check([("Pow", "a b", "y")], {"a": F}, constants={"b": np.int64(2)})
    check([("Pow", "a b", "y")], {"a": I}, constants={"b": np.array([0, 1, 2, 3], np.int32)})


def test_whole_powers_are_exact():
    a = np.array([3, -3, 2, 46340], np.int32)
    b = np.array([19, 3, 30, 2], np.int32)
    same(ours([("Pow", "a b", "y")], {"a": a, "b": b}), np.array([3**19, -27, 2**30, 46340**2], np.int32))


def test_whole_powers_with_decimal_exponents():
    a, b = (m.copy() for m in np.meshgrid(np.arange(-12, 13), np.arange(0, 6), indexing="ij"))
    for dtype in (np.int32, np.int64):
        got = ours([("Pow", "a b", "y")], {"a": a.astype(dtype), "b": b.astype(np.float32)})
        np.testing.assert_array_equal(got, (a**b).astype(dtype))
    big = np.array([16777217], np.int32)
    same(ours([("Pow", "a b", "y")], {"a": big, "b": np.array([1], np.float32)}), big)
    roots = ours([("Pow", "a b", "y")], {"a": np.array([10, 2], np.int32), "b": np.array([0.5, 0.5], np.float32)})
    same(roots, np.array([3, 1], np.int32))


def test_negative_powers_of_unsigned_numbers():
    a, b = np.array([3, 1, 2], np.uint32), np.array([-1, -1, -2], np.int32)
    same(ours([("Pow", "a b", "y")], {"a": a, "b": b}), np.array([0, 1, 0], np.uint32))


def test_waves_of_large_numbers():
    x = np.concatenate([np.linspace(-4096, 4096, 20_001), [1e4, 1e5]]).astype(np.float32)
    got = ours([("Cos", "x", "y")], {"x": x})
    np.testing.assert_allclose(got, np.cos(x.astype(np.float64)), atol=2e-6, rtol=0)


# Several inputs


@pytest.mark.parametrize("op", ["Max", "Min", "Sum", "Mean"])
def test_any_number_of_inputs(op):
    check([(op, "a b c", "y")], {"a": F, "b": ROW, "c": F[:, :1]})
    check([(op, "a", "y")], {"a": F})
    if op in ("Max", "Min"):
        check([(op, "a b", "y")], {"a": I, "b": BY})
        nan = np.array([np.nan, 1], np.float32)
        check([(op, "a b", "y")], {"a": nan, "b": nan[::-1].copy()})


def test_smallest_whole_number():
    x = np.array([-(2**31), 5], np.int32)
    same(ours([("Min", "a b", "y")], {"a": x, "b": np.zeros(2, np.int32)}), np.array([-(2**31), 0], np.int32))


def test_clip():
    low, high = np.float32(-1), np.float32(1)
    check([("Clip", "x low high", "y")], {"x": F}, constants={"low": low, "high": high})
    check([("Clip", "x - high", "y")], {"x": F}, constants={"high": high})
    check([("Clip", "x low", "y")], {"x": F}, constants={"low": low})
    check([("Clip", "x", "y")], {"x": F})
    check([("Clip", "x low high", "y")], {"x": F}, constants={"low": high, "high": low})
    check([("Clip", "x low", "y")], {"x": I}, constants={"low": np.int32(0)})


def test_where():
    check([("Where", "c a b", "y")], {"c": COLUMN, "a": F, "b": ROW})
    check([("Where", "c a b", "y")], {"c": B, "a": I, "b": BY})
    same(ours([("Where", "c a b", "y")], {"c": B, "a": B, "b": COLUMN}), np.where(B, B, COLUMN))


# Bits


@pytest.mark.parametrize("op", ["And", "Or", "Xor"])
def test_logic(op):
    check([(op, "a b", "y")], {"a": B, "b": COLUMN})


def test_not():
    check([("Not", "a", "y")], {"a": B})


@pytest.mark.parametrize("op, want", [("BitwiseAnd", np.bitwise_and), ("BitwiseOr", np.bitwise_or),
                                      ("BitwiseXor", np.bitwise_xor)])  # fmt: skip
def test_bits(op, want):
    for a, b in [(I, BY), (U, U[:, :1])]:
        same(ours([(op, "a b", "y")], {"a": a, "b": b}, opset=18), want(a, b))


def test_bits_inverted():
    for x in (I, U, I.astype(np.int64)):
        same(ours([("BitwiseNot", "x", "y")], {"x": x}, opset=18), ~x)


def test_shifting_signed_bits():
    for dtype, bits in [(np.int32, 32), (np.int64, 64)]:
        x = np.array([5, -5, np.iinfo(dtype).min, np.iinfo(dtype).max], dtype)
        for k in (0, 1, bits - 1):
            by = np.full(4, k, dtype)
            for direction, want in [("LEFT", np.left_shift), ("RIGHT", np.right_shift)]:
                node = ("BitShift", "a b", "y", {"direction": direction})
                same(ours([node], {"a": x, "b": by}, opset=28), want(x, by))
        for k in (-1, bits):  # Every bit has gone, and only the sign is left.
            by = np.full(4, k, dtype)
            left, right = (("BitShift", "a b", "y", {"direction": d}) for d in ("LEFT", "RIGHT"))
            same(ours([left], {"a": x, "b": by}, opset=28), np.zeros(4, dtype))
            same(ours([right], {"a": x, "b": by}, opset=28), np.where(x < 0, -1, 0).astype(dtype))


def test_shifting_bits():
    by = np.array([0, 1, 31, 4], np.uint32)
    for direction, want in [("LEFT", np.left_shift), ("RIGHT", np.right_shift)]:
        same(ours([("BitShift", "a b", "y", {"direction": direction})], {"a": U, "b": by}), want(U, by))


# Types

TYPES = {TensorProto.FLOAT: "f4", TensorProto.INT32: "i4", TensorProto.INT64: "i8", TensorProto.BOOL: "?"}


@pytest.mark.parametrize("to", TYPES)
def test_cast(to):
    for x in (F, I, I.astype(np.int64), B, np.array([0.5, -0.5, 0.0, np.nan], np.float32)[: 3 if to != 9 else 4]):
        check([("Cast", "x", "y", {"to": to})], {"x": x})
    same(ours([("Cast", "x", "y", {"to": to})], {"x": U[:1]}), U[:1].astype(TYPES[to]))
    # A constant goes another way.
    check([("Cast", "c", "a", {"to": to}), ("Identity", "x", "z")], {"x": F}, ("a",), {"c": np.float32(2.7)})


def test_cast_to_a_type_we_do_not_have():
    with pytest.raises(UnsupportedOpError, match="Cast.*float16"):
        ours([("Cast", "x", "y", {"to": TensorProto.FLOAT16})], {"x": F})


def test_cast_like():
    check([("CastLike", "x t", "y")], {"x": F, "t": I})


def test_mixed_types_raise():
    with pytest.raises(TypeError, match="Add.*f32.*i32"):
        ours([("Add", "a b", "y")], {"a": F, "b": I})


# Dropout and matmul


def test_dropout():
    check([("Dropout", "x", "y mask")], {"x": F}, ("y", "mask"))
    off, rate = np.array(False), np.float32(0.5)
    check([("Dropout", "x rate on", "y")], {"x": F}, constants={"rate": rate, "on": off})
    check([("Dropout", "x rate on", "y")], {"x": F}, constants={"rate": np.float32(0), "on": np.array(True)})
    with pytest.raises(UnsupportedOpError, match="Dropout.*training"):
        ours([("Dropout", "x rate on", "y")], {"x": F}, constants={"rate": rate, "on": np.array(True)})


@pytest.mark.parametrize("a, b", [((3,), (3,)), ((3,), (3, 2)), ((2, 3), (3,)), ((2, 3), (3, 4)), ((5, 2, 3), (3, 4)),
                                  ((3,), (5, 3, 2)), ((5, 1, 2, 3), (4, 3, 2)), ((2, 0), (0, 3))])  # fmt: skip
def test_matmul(a, b):
    for dtype in (np.float32, np.int32):
        x, y = (np.arange(math.prod(s), dtype=dtype).reshape(s) - 3 for s in (a, b))
        same(ours([("MatMul", "a b", "y")], {"a": x, "b": y}), np.asarray(np.matmul(x, y)))


def test_gemm():
    a, b, c = F, F[:, ::-1].copy(), np.array([[1.0], [2.0]], np.float32)
    check([("Gemm", "a b c", "y", {"transB": 1, "alpha": 0.5, "beta": 2.0})], {"a": a, "b": b, "c": c})
    check([("Gemm", "a b", "y", {"transA": 1})], {"a": a, "b": b})
    same(ours([("Gemm", "a b", "y", {"transB": 1})], {"a": I, "b": I}), I @ I.T)


def test_matmul_keeps_its_fast_layout():
    """A model's matmul must print the same blocks as `a @ b` does."""
    from tensorops.lazy import build
    from tensorops.tensor import Tensor

    n = 64
    x = np.ones((n, n), np.float32)
    model = import_onnx(make([("MatMul", "a b", "y")], {"a": x, "b": x}), device="cpu")
    values = {"a": Tensor(x, device="cpu").node, "b": Tensor(2 * x, device="cpu").node}
    [(call, function, node)] = model._calls
    sources = []
    for out in (function(call, *values.values()), (Tensor(x, device="cpu") @ Tensor(2 * x, device="cpu")).node):
        g, targets, _ = build([out])
        sources.append(g.source(targets, device="cpu"))
    assert sources[0] == sources[1]


# Shapes

CUBE = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


def test_shape_and_size():
    check([("Shape", "x", "y")], {"x": CUBE})
    check([("Shape", "x", "y", {"start": 1, "end": -1})], {"x": CUBE})
    check([("Shape", "x", "y", {"start": -2})], {"x": CUBE})
    check([("Size", "x", "y")], {"x": CUBE})


@pytest.mark.parametrize("shape", [[4, 6], [0, -1], [2, 0, 4, 1], [-1]])
def test_reshape(shape):
    check([("Reshape", "x s", "y")], {"x": CUBE}, constants={"s": np.array(shape)})


def test_reshape_zero_means_zero():
    x = np.zeros((0, 3), np.float32)
    check([("Reshape", "x s", "y", {"allowzero": 1})], {"x": x}, constants={"s": np.array([3, 0])})


@pytest.mark.parametrize("axis", [0, 1, 2, 3, -1])
def test_flatten(axis):
    check([("Flatten", "x", "y", {"axis": axis})], {"x": CUBE})


def test_transpose_and_expand():
    check([("Transpose", "x", "y")], {"x": CUBE})
    check([("Transpose", "x", "y", {"perm": [1, 2, 0]})], {"x": CUBE})
    check([("Expand", "x s", "y")], {"x": CUBE[:, :1]}, constants={"s": np.array([5, 1, 3, 1])})
    check([("Expand", "x s", "y")], {"x": CUBE}, constants={"s": np.array([3, 1])})


def test_squeeze_and_unsqueeze():
    x = CUBE.reshape(1, 2, 1, 12)
    check([("Squeeze", "x", "y")], {"x": x})
    for axes in ([0], [-2], [0, 2]):
        check([("Squeeze", "x a", "y")], {"x": x}, constants={"a": np.array(axes)})
        check([("Unsqueeze", "x a", "y")], {"x": CUBE}, constants={"a": np.array(axes)})
        check([("Squeeze", "x", "y", {"axes": axes})], {"x": x}, opset=12)
    check([("Unsqueeze", "x", "y", {"axes": [0, 2]})], {"x": CUBE}, opset=12)
    with pytest.raises(ValueError, match="Squeeze"):
        ours([("Squeeze", "x a", "y")], {"x": x}, constants={"a": np.array([1])})


def test_concat():
    parts = {"a": CUBE, "b": CUBE[:, :1] + 100, "c": CUBE[:, :0]}
    check([("Concat", "a b c", "y", {"axis": 1})], parts)
    check([("Concat", "a a", "y", {"axis": -1})], {"a": B})
    check([("Concat", "a", "y", {"axis": 0})], {"a": I})
    with pytest.raises(ValueError, match="Concat"):
        ours([("Concat", "a b", "y", {"axis": 0})], {"a": CUBE, "b": CUBE[:, :1]})


def test_concat_keeps_infinity_and_nan():
    x = np.array([np.inf, np.nan, -0.0], np.float32)
    out = check([("Concat", "a a", "y", {"axis": 0})], {"a": x})
    assert np.signbit(out[2])


def test_split():
    x = np.arange(14, dtype=np.float32).reshape(2, 7)
    check([("Split", "x s", "a b c", {"axis": 1})], {"x": x}, ("a", "b", "c"), {"s": np.array([2, 0, 5])})
    check([("Split", "x", "a b c", {"axis": -1, "num_outputs": 3})], {"x": x}, ("a", "b", "c"), opset=18)
    check([("Split", "x", "a b")], {"x": x}, ("a", "b"))
    check([("Split", "x", "a b", {"axis": 1, "split": [3, 4]})], {"x": x}, ("a", "b"), opset=12)


def slices():
    yield [1], [3], [0], None
    yield [0, 1], [2, 1000], [0, 2], [1, 2]
    yield [-1], [-1000], [2], [-1]
    yield [3], [0], [2], [-2]
    yield [-3], [-1], [-1], None
    yield [2], [1], [1], None
    yield [0, 0, 1], [1, 2, 3], None, None
    yield [1000], [-(2**63)], [1], [-1]
    yield [0], [2**63 - 1], [1], [3]
    yield [-1000], [-1000], [1], [-1]


@pytest.mark.parametrize("starts, ends, axes, steps", slices())
def test_slice(starts, ends, axes, steps):
    given = {"s": starts, "e": ends, "a": axes, "k": steps}
    constants = {k: np.array(v) for k, v in given.items() if v is not None}
    names = " ".join(k if v is not None else "-" for k, v in given.items())
    check([("Slice", f"x {names}", "y")], {"x": CUBE}, constants=constants)


@pytest.mark.parametrize("mode", ["constant", "reflect", "edge", "wrap"])
def test_pad(mode):
    opset = 19 if mode == "wrap" else 17
    for pads in ([0, 1, 2, 0, 2, 1], [0, 0, 3, 0, 1, 0]):
        check([("Pad", "x p", "y", {"mode": mode})], {"x": CUBE}, constants={"p": np.array(pads)}, opset=opset)


def test_pad_settings():
    value = {"p": np.array([0, 1, 0, 1, 0, 0]), "v": np.float32(2.5)}
    check([("Pad", "x p v", "y")], {"x": CUBE}, constants=value)
    check([("Pad", "x p", "y")], {"x": CUBE}, constants={"p": np.array([0, -1, 2, 0, 1, -3])})
    some = {"p": np.array([1, 2]), "a": np.array([-1])}
    check([("Pad", "x p - a", "y")], {"x": CUBE}, constants=some, opset=18)
    check([("Pad", "x p v", "y")], {"x": I}, constants={"p": np.array([1, 0, 0, 1]), "v": np.int32(7)})


def test_tile():
    check([("Tile", "x r", "y")], {"x": CUBE}, constants={"r": np.array([2, 1, 3])})
    check([("Tile", "x r", "y")], {"x": CUBE}, constants={"r": np.array([1, 0, 1])})


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_gather(axis):
    for at in (np.array([[0, 1], [-1, 0]]), np.array(1), np.array([1, 1, 0], np.int32)):
        check([("Gather", "x i", "y", {"axis": axis})], {"x": CUBE, "i": at})


def test_gather_out_of_range_raises():
    for at in ([2], [-3]):
        with pytest.raises(Exception, match="index|range"):
            ours([("Gather", "x i", "y")], {"x": CUBE, "i": np.array(at)})


def test_gather_elements():
    at = np.array([[[0, 2, 1, -1]], [[1, 0, -3, 2]]])
    check([("GatherElements", "x i", "y", {"axis": 1})], {"x": CUBE, "i": at})
    check([("GatherElements", "x i", "y", {"axis": 2})], {"x": CUBE, "i": at[:, :, :2]})


def test_an_index_outside_its_own_axis_raises():
    """Even if it would be a place in the next row."""
    for op, at in [("GatherElements", [[3]]), ("GatherND", [[0, 4]]), ("GatherND", [[0, -5]])]:
        with pytest.raises(Exception, match="index|range"):
            ours([(op, "x i", "y", {"axis": 1} if op == "GatherElements" else {})], {"x": F[:, :3], "i": np.array(at)})


def test_gather_nd():
    check([("GatherND", "x i", "y")], {"x": CUBE, "i": np.array([[0, 1], [1, -1]])})
    check([("GatherND", "x i", "y")], {"x": CUBE, "i": np.array([[[0, 1, 2]], [[1, 2, 3]]])})
    check([("GatherND", "x i", "y", {"batch_dims": 1})], {"x": CUBE, "i": np.array([[1], [2]])})


def test_triangles_and_diagonals():
    for upper in (0, 1):
        for k in (-1, 0, 2):
            check([("Trilu", "x k", "y", {"upper": upper})], {"x": CUBE}, constants={"k": np.array(k)})
        check([("Trilu", "x", "y", {"upper": upper})], {"x": CUBE})
    for k in (-1, 0, 2):
        check([("EyeLike", "x", "y", {"k": k})], {"x": F})
    check([("EyeLike", "x", "y", {"dtype": TensorProto.INT64})], {"x": F})


def test_one_hot():
    values, at = np.array([-1.0, 5.0], np.float32), np.array([[0, 2], [-1, 9]])
    for axis in (-1, 0, 1):
        check([("OneHot", "i d v", "y", {"axis": axis})], {"i": at, "v": values}, constants={"d": np.array([3])})


def test_space_and_depth():
    x = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4)
    check([("SpaceToDepth", "x", "y", {"blocksize": 2})], {"x": x})
    for mode in ("DCR", "CRD"):
        there = ("SpaceToDepth", "x", "z", {"blocksize": 2, "mode": mode})
        back = ("DepthToSpace", "z", "y", {"blocksize": 2, "mode": mode})
        check([("DepthToSpace", "x", "y", {"blocksize": 2, "mode": mode})], {"x": x})
        same(ours([there, back], {"x": x}, opset=28), x)


# Constants


def test_constant_settings():
    for settings in ({"value_float": 1.5}, {"value_floats": [1.0, 2.0]}, {"value_int": 3}, {"value_ints": [3, 4]}):
        check([("Constant", "", "y", settings)], {"x": F})
    with pytest.raises(UnsupportedOpError, match="Constant.*value_string"):
        ours([("Constant", "", "y", {"value_string": "hi"})], {"x": F})


def test_constant_of_shape():
    from onnx import helper

    seven = helper.make_tensor("v", TensorProto.INT64, [1], [7])
    for settings in ({}, {"value": seven}):
        check([("ConstantOfShape", "s", "y", settings)], {"s": np.array([2, 0, 3])})
        check([("ConstantOfShape", "s", "y", settings)], {"s": np.array([2, 3])})
        check([("ConstantOfShape", "s", "y", settings)], {"s": np.array([], np.int64)})


def test_range():
    for start, stop, step in [(1, 10, 3), (10, 1, -4), (0, 0, 1)]:
        for dtype in (np.int64, np.float32):
            names = {"a": dtype(start), "b": dtype(stop), "c": dtype(step)}
            check([("Range", "a b c", "y")], {"x": F}, constants=names)


def test_triangle_of_booleans():
    """How models often make the mask of attention."""
    x = np.ones((4, 4), bool)
    same(check([("Trilu", "x", "y", {"upper": 0})], {"x": x}), np.tri(4, dtype=bool))


# Reductions

REDUCTIONS = ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"]


def reduced(op, x, axes, opset=18, **settings):
    """Older versions take the axes as a setting."""
    if axes is None:
        return check([(op, "x", "y", settings)], {"x": x}, opset=opset)
    if opset < 18 and op != "ReduceSum":
        return check([(op, "x", "y", settings | {"axes": axes})], {"x": x}, opset=opset)
    return check([(op, "x a", "y", settings)], {"x": x}, constants={"a": np.array(axes, np.int64)}, opset=opset)


@pytest.mark.parametrize("op", REDUCTIONS)
def test_reductions(op):
    x = CUBE / 10 + 0.5
    for opset in (13, 18):
        for axes in (None, [1], [-1, 0], [0, 1, 2]):
            for keep in (0, 1):
                reduced(op, x, axes, opset, keepdims=keep)
    reduced(op, I, [1])
    reduced(op, x, [], noop_with_empty_axes=1)
    reduced(op, x, [])


def test_reducing_nothing():
    nothing = np.zeros((2, 0), np.float32)
    for op, want in [("ReduceSum", 0), ("ReduceProd", 1), ("ReduceMax", -np.inf), ("ReduceMin", np.inf)]:
        out = ours([(op, "x a", "y", {"keepdims": 0})], {"x": nothing}, constants={"a": np.array([1])}, opset=20)
        same(out, np.full(2, want, np.float32))
    for op, want in [("ReduceMax", False), ("ReduceMin", True)]:
        none = nothing.astype(bool)
        out = ours([(op, "x a", "y", {"keepdims": 0})], {"x": none}, constants={"a": np.array([1])}, opset=20)
        same(out, np.full(2, want))


def test_reducing_booleans():
    axes = {"a": np.array([1])}
    same(ours([("ReduceMax", "x a", "y")], {"x": B}, constants=axes, opset=20), B.max(1, keepdims=True))
    same(ours([("ReduceMin", "x a", "y")], {"x": B}, constants=axes, opset=20), B.min(1, keepdims=True))


def test_reducing_the_smallest_whole_number():
    x = np.array([[-(2**31), 5]], np.int32)
    same(reduced("ReduceMin", x, [1]), x[:, :1])


def test_mean_of_whole_numbers():
    x = np.array([[-7, 2], [5, 2]], np.int32)
    same(reduced("ReduceMean", x, [1]), np.array([[-2], [3]], np.int32))


@pytest.mark.parametrize("op", ["Softmax", "LogSoftmax", "Hardmax"])
def test_softmax(op):
    x = np.sin(CUBE * 3).astype(np.float32)
    for axis in (0, 1, -1):
        # Before version 13, it ran over all axes from this one on.
        old = check([(op, "x", "y", {"axis": axis})], {"x": x}, opset=12)
        new = check([(op, "x", "y", {"axis": axis})], {"x": x})
        assert np.allclose(old, new) == (axis == -1)
    check([(op, "x", "y")], {"x": x}, opset=12)
    check([(op, "x", "y")], {"x": x})


def test_softmax_of_large_numbers():
    x = np.array([[1000, 1001, -1000]], np.float32)
    for op in ("Softmax", "LogSoftmax"):
        check([(op, "x", "y")], {"x": x})


@pytest.mark.parametrize("op", ["ArgMax", "ArgMin"])
def test_best_place(op):
    x = np.array([[2, 1, 2], [3, 3, 3], [1, 5, 1]], np.float32)
    for last in (0, 1):
        for keep in (0, 1):
            for axis in (0, -1):
                settings = {"axis": axis, "keepdims": keep, "select_last_index": last}
                check([(op, "x", "y", settings)], {"x": x})
                check([(op, "x", "y", settings)], {"x": x.astype(np.int32)})
    check([(op, "x", "y")], {"x": x})


def test_best_place_with_nan():
    """It counts as the best, as in NumPy."""
    x = np.array([[1, np.nan, 3], [np.nan, np.nan, 0], [1, 3, 2]], np.float32)
    for op, want in [("ArgMax", np.argmax(x, 1)), ("ArgMin", np.argmin(x, 1))]:
        same(ours([(op, "x", "y", {"axis": 1, "keepdims": 0})], {"x": x}), want)
    last = {"axis": 1, "keepdims": 0, "select_last_index": 1}
    same(ours([("ArgMax", "x", "y", last)], {"x": x}), np.array([1, 1, 1]))
    same(ours([("Hardmax", "x", "y")], {"x": x}), np.eye(3, dtype=np.float32)[[1, 0, 1]])


def test_best_place_among_the_smallest_whole_numbers():
    x = np.array([-(2**31), 0, 5], np.int32)
    same(check([("ArgMin", "x", "y")], {"x": x}), np.array([0]))


def test_running_sum():
    for settings in ({}, {"reverse": 1}, {"exclusive": 1}, {"reverse": 1, "exclusive": 1}):
        for axis in (0, 1, -1):
            constants = {"a": np.array(axis)}
            check([("CumSum", "x a", "y", settings)], {"x": CUBE}, constants=constants)
    check([("CumSum", "x a", "y")], {"x": I}, constants={"a": np.array(1)})


def test_normalising():
    for p in (1, 2):
        check([("LpNormalization", "x", "y", {"p": p, "axis": 1})], {"x": F})
    zeros = np.zeros((2, 2), np.float32)
    same(ours([("LpNormalization", "x", "y", {"p": 2})], {"x": zeros}), zeros)


def test_global_pooling():
    x = np.sin(np.arange(48, dtype=np.float32)).reshape(1, 2, 4, 6)
    check([("GlobalAveragePool", "x", "y")], {"x": x})
    check([("GlobalMaxPool", "x", "y")], {"x": x})
