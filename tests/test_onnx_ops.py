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
