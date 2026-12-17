"""Every primitive, for every type it accepts, against NumPy."""

import numpy as np
import pytest
from helpers import DEVICE_ARGS, DEVICES, NUMPY_TYPES, full, layer, run
from tensorops.tensorops_core import Graph

pytestmark = pytest.mark.parametrize("device", DEVICES)

FLOATS = np.array([0.0, -0.0, 1.5, -2.7, 0.3, -1.0, np.inf, -np.inf, np.nan, 40.0], np.float32)
NUMBERS = ["f32", "i32", "u32", "i64"]
INTS = ["i32", "u32", "i64"]


def same(got, want):
    want = np.asarray(want)
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    if want.dtype == np.float32:
        np.testing.assert_allclose(got, want, rtol=1e-6)
    else:
        np.testing.assert_array_equal(got, want)


def pair(dtype):
    """Two arrays covering every combination of some interesting values."""
    values = {
        "f32": FLOATS,
        "i32": np.array([-7, -1, 0, 1, 5, 2**31 - 1, -(2**31)], np.int32),
        "u32": np.array([0, 1, 5, 7, 2**32 - 1], np.uint32),
        "i64": np.array([-7, -1, 0, 1, 5, 2**40, 2**63 - 1, -(2**63)], np.int64),
        "bool": np.array([False, True]),
    }[dtype]
    a, b = np.meshgrid(values, values, indexing="ij")
    return a.copy(), b.copy()


@pytest.mark.parametrize(
    "name, reference",
    [
        ("Exp", np.exp),
        ("Log", np.log),
        ("Sin", np.sin),
        ("Sqrt", np.sqrt),
        ("Recip", lambda x: np.float32(1) / x),
        ("Trunc", np.trunc),
    ],
)
def test_unary(name, reference, device):
    with np.errstate(all="ignore"):
        want = reference(FLOATS)
    same(run(lambda g, x: g.op(name, [x]), FLOATS, device=device), want)


BINARY = [
    *[("Add", np.add, d) for d in NUMBERS],
    *[("Mul", np.multiply, d) for d in NUMBERS],
    *[("Max", np.maximum, d) for d in NUMBERS],
    *[("Lt", np.less, d) for d in NUMBERS],
    *[("Ne", np.not_equal, d) for d in [*NUMBERS, "bool"]],
    *[("And", np.bitwise_and, d) for d in [*INTS, "bool"]],
    *[("Or", np.bitwise_or, d) for d in [*INTS, "bool"]],
    *[("Xor", np.bitwise_xor, d) for d in [*INTS, "bool"]],
]


@pytest.mark.parametrize("name, reference, dtype", BINARY)
def test_binary(name, reference, dtype, device):
    a, b = pair(dtype)
    with np.errstate(all="ignore"):
        want = reference(a, b)
    same(run(lambda g, x, y: g.op(name, [x, y]), a, b, device=device), want)


def test_division_rounds_once(device):
    """a * (1 / b) would round twice, and make 41 / 41 a little less than 1."""
    n = np.arange(1, 201, dtype=np.float32)
    whole, by = (m.copy() for m in np.meshgrid(n, n, indexing="ij"))
    random = np.random.default_rng(0).normal(size=(2, 100_000)).astype(np.float32)
    for a, b in [(whole * by, by), (whole, by), tuple(random), tuple(random * np.float32(1e30))]:
        got = run(lambda g, x, y: g.op("Div", [x, y]), a.copy(), b.copy(), device=device)
        np.testing.assert_array_equal(got, a / b)


def test_division_of_extremes(device):
    a, b = pair("f32")
    with np.errstate(all="ignore"):
        want = a / b
    same(run(lambda g, x, y: g.op("Div", [x, y]), a, b, device=device), want)


@pytest.mark.parametrize("dtype", INTS)
def test_integer_division(dtype, device):
    signs = [1] if dtype == "u32" else [1, -1]
    values = np.array([s * v for s in signs for v in (1, 2, 3, 7, 10)], NUMPY_TYPES[dtype])
    a, b = (m.copy() for m in np.meshgrid(values, values, indexing="ij"))
    quotient = np.trunc(a.astype(np.float64) / b).astype(a.dtype)
    same(run(lambda g, x, y: g.op("IDiv", [x, y]), a, b, device=device), quotient)
    same(run(lambda g, x, y: g.op("Mod", [x, y]), a, b, device=device), np.fmod(a, b))


@pytest.mark.parametrize("to", NUMPY_TYPES)
@pytest.mark.parametrize("from_", NUMPY_TYPES)
def test_cast(from_, to, device):
    x = {
        "f32": np.array([0.0, 1.0, 2.9, 100.5], np.float32),
        "i32": np.array([0, 1, 7, 2**31 - 1], np.int32),
        "u32": np.array([0, 1, 7, 2**31 - 1], np.uint32),
        "i64": np.array([0, 1, 7, 2**31 - 1], np.int64),
        "bool": np.array([False, True]),
    }[from_]
    same(run(lambda g, x: g.op("Cast", [x], to), x, device=device), x.astype(NUMPY_TYPES[to]))


def test_cast_keeps_signs(device):
    x = np.array([-2.9, -0.5, 2.9], np.float32)
    same(run(lambda g, x: g.op("Cast", [x], "i32"), x, device=device), np.array([-2, 0, 2], np.int32))


@pytest.mark.parametrize("dtype", NUMPY_TYPES)
def test_where(dtype, device):
    a, b = pair(dtype)
    cond = np.arange(a.size).reshape(a.shape) % 3 == 0
    same(run(lambda g, c, x, y: g.op("Where", [c, x, y]), cond, a, b, device=device), np.where(cond, a, b))


@pytest.mark.parametrize("axes", [(0,), (1,), (0, 2), (0, 1, 2), ()])
@pytest.mark.parametrize("dtype", NUMBERS)
@pytest.mark.parametrize(
    "name, reference", [("ReduceSum", np.sum), ("ReduceMax", np.max), ("ReduceProd", np.prod)]
)
def test_reduce(name, reference, dtype, axes, device):
    x = (np.arange(24).reshape(2, 3, 4) % 5 + 1).astype(NUMPY_TYPES[dtype])
    if dtype != "u32":
        x[0, 1] *= -1
    want = reference(x, axis=axes, keepdims=True).astype(x.dtype)
    same(run(lambda g, x: g.op(name, [x], list(axes)), x, device=device), want)


X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize(
    "name, arg, want",
    [
        ("Reshape", [4, 6], X.reshape(4, 6)),
        ("Permute", [2, 0, 1], X.transpose(2, 0, 1)),
        ("Pad", [(1, 0), (0, 2), (1, 1)], np.pad(X, [(1, 0), (0, 2), (1, 1)])),
        ("Shrink", [(0, 2), (1, 2), (1, 4)], X[:, 1:2, 1:4]),
        ("Stride", [1, 2, 1], X[:, ::2]),
        ("Stride", [-1, 1, -1], X[::-1, :, ::-1]),
        ("Stride", [1, -2, -2], X[:, ::-2, ::-2]),
    ],
)
def test_movement(name, arg, want, device):
    same(run(lambda g, x: g.op(name, [x], arg), X, device=device), want)


def test_expand(device):
    x = X[:, :1]
    want = np.broadcast_to(x, (2, 5, 4))
    same(run(lambda g, x: g.op("Expand", [x], [2, 5, 4]), x, device=device), want)


@pytest.mark.parametrize("index_type", [np.int32, np.int64])
@pytest.mark.parametrize("axis", [0, 1])
def test_gather(axis, index_type, device):
    index = np.array([[1, 0], [1, 1]], index_type)
    got = run(lambda g, x, i: g.op("Gather", [x, i], axis), X, index, device=device)
    same(got, np.take(X, index, axis=axis))


@pytest.mark.parametrize(
    "dtype, value",
    [("f32", 0.1), ("f32", -np.inf), ("i32", -(2**31)), ("u32", 2**32 - 1), ("i64", 2**63 - 1), ("bool", True)],
)
def test_const(dtype, value, device):
    got = run(lambda g: full(g, value, dtype, [2, 3]), device=device)
    same(got, np.full((2, 3), value, NUMPY_TYPES[dtype]))


@pytest.mark.parametrize("dtype", INTS)
def test_range(dtype, device):
    same(run(lambda g: g.range(5, dtype), device=device), np.arange(5, dtype=NUMPY_TYPES[dtype]))


def test_assign(device):
    g = Graph()
    a, b = g.buffer([2], "f32"), g.buffer([2], "f32")
    target = g.op("Assign", [a, g.op("Add", [a, b])])
    inputs = {a: np.float32([1, 2]).tobytes(), b: np.float32([10, 20]).tobytes()}
    outputs, assigned = g.run([target], inputs, **DEVICE_ARGS[device])
    assert outputs == [np.float32([11, 22]).tobytes()]
    assert assigned == {a: outputs[0]}


def test_layer(device):
    rng = np.random.default_rng(0)
    x, w, b = (rng.normal(size=s).astype(np.float32) for s in [(6, 5), (5, 4), (4,)])
    t = x @ w + b
    np.testing.assert_allclose(run(layer, x, w, b, device=device), np.where(t > 0, t, t * 0.01), atol=1e-6)


def test_empty_dimension(device):
    x = np.zeros((0, 3), np.float32)
    same(run(lambda g, x: g.op("ReduceSum", [x], [0]), x, device=device), np.zeros((1, 3), np.float32))
    same(run(lambda g, x: g.op("ReduceProd", [x], [0]), x, device=device), np.ones((1, 3), np.float32))
    same(run(lambda g, x: g.op("Add", [x, full(g, 1.0, "f32", [0, 3])]), x, device=device), x)
    same(run(lambda g, x: g.op("Reshape", [x], [3, 0]), x, device=device), x.reshape(3, 0))
    padded = run(lambda g, x: g.op("Pad", [x], [(1, 1), (0, 0)]), x, device=device)
    same(padded, np.zeros((2, 3), np.float32))


def test_plain_buffer_as_target(device):
    same(run(lambda g, x: x, X, device=device), X)


def test_swapping_two_buffers(device):
    g = Graph()
    a, b = g.buffer([1], "f32"), g.buffer([1], "f32")
    one, two = np.float32([1]).tobytes(), np.float32([2]).tobytes()
    targets = [g.op("Assign", [a, b]), g.op("Assign", [b, a])]
    outputs, assigned = g.run(targets, {a: one, b: two}, **DEVICE_ARGS[device])
    assert outputs == [two, one]
    assert assigned == {a: two, b: one}
