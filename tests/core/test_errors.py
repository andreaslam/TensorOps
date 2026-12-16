"""Mistakes must raise a clear error, never return a wrong answer."""

import numpy as np
import pytest
from helpers import DEVICE_ARGS, DEVICES, full, run
from tensorops.tensorops_core import Graph


def test_shape_mismatch_names_both_shapes():
    g = Graph()
    with pytest.raises(ValueError, match=r"Add.*\[2, 3\].*\[3, 2\]"):
        g.op("Add", [g.buffer([2, 3], "f32"), g.buffer([3, 2], "f32")])


def test_unknown_names():
    g = Graph()
    a = g.buffer([1], "f32")
    with pytest.raises(ValueError, match="opencl"):
        g.run([a], {a: bytes(4)}, device="opencl")
    with pytest.raises(ValueError, match="Softmax"):
        g.op("Softmax", [a])
    with pytest.raises(ValueError, match="f64"):
        g.buffer([1], "f64")


@pytest.mark.parametrize("node", [999, -1])
def test_unknown_node(node):
    g = Graph()
    with pytest.raises(ValueError, match=str(node)):
        g.op("Exp", [node])
    with pytest.raises(ValueError, match=str(node)):
        g.shape(node)


def test_wrong_number_of_inputs_or_bad_argument():
    g = Graph()
    a = g.buffer([2], "f32")
    with pytest.raises(ValueError, match="Add.*2 inputs"):
        g.op("Add", [a])
    with pytest.raises(ValueError, match="Permute"):
        g.op("Permute", [a])
    with pytest.raises(ValueError, match="Permute"):
        g.op("Permute", [a], "nonsense")


def test_constant_that_does_not_fit():
    g = Graph()
    for value, dtype in [(2**31, "i32"), (-1, "u32"), (2**63, "i64")]:
        with pytest.raises(ValueError, match=dtype):
            g.const(value, dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_bad_bindings(device):
    args = DEVICE_ARGS[device]
    g = Graph()
    a = g.buffer([2], "f32")
    total = g.op("Add", [a, a])
    with pytest.raises(ValueError, match="8 bytes"):
        g.run([total], {a: bytes(7)}, **args)
    with pytest.raises(ValueError, match="no data"):
        g.run([total], {}, **args)
    with pytest.raises(ValueError, match="not a buffer"):
        g.run([total], {a: bytes(8), total: bytes(8)}, **args)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("index", [-1, 5])
def test_gather_out_of_range(index, device):
    x, i = np.zeros(5, np.float32), np.array([0, index])
    with pytest.raises(RuntimeError, match="Gather.*out of range"):
        run(lambda g, x, i: g.op("Gather", [x, i], 0), x, i, device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["IDiv", "Mod"])
def test_integer_division_by_zero(name, device):
    with pytest.raises(RuntimeError, match="division by zero"):
        run(lambda g, a, b: g.op(name, [a, b]), np.array([1, 1]), np.array([1, 0]), device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_unused_assign_target_still_needs_data(device):
    g = Graph()
    a, b = g.buffer([1], "f32"), g.buffer([1], "f32")
    with pytest.raises(ValueError, match="no data"):
        g.run([g.op("Assign", [a, b])], {b: bytes(4)}, **DEVICE_ARGS[device])


def test_a_rejected_buffer_does_not_confuse_later_ones():
    g = Graph()
    a = g.buffer([1], "f32")
    with pytest.raises(ValueError, match="too large"):
        g.buffer([2**62, 8], "f32")
    b, c = g.buffer([1], "f32"), g.buffer([1], "f32")
    data = {n: np.float32([v]).tobytes() for n, v in ((a, 1), (b, 2), (c, 3))}
    _, assigned = g.run([g.op("Assign", [b, a]), g.op("Assign", [c, a])], data)
    assert assigned == {b: data[a], c: data[a]}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hide", ["times zero", "never chosen"])
def test_assigns_run_even_if_their_value_does_not_matter(hide, device):
    g = Graph()
    a = g.buffer([1], "i32")
    new = g.op("Assign", [a, g.op("Add", [a, a])])
    if hide == "times zero":
        y = g.op("Mul", [new, full(g, 0, "i32", [1])])
    else:
        y = g.op("Where", [full(g, True, "bool", [1]), a, new])
    (out,), assigned = g.run([y], {a: np.int32([3]).tobytes()}, **DEVICE_ARGS[device])
    assert assigned == {a: np.int32([6]).tobytes()}
    assert out == np.int32([0 if hide == "times zero" else 3]).tobytes()
