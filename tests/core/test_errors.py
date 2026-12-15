"""Mistakes must raise a clear error, never return a wrong answer."""

import pytest
from tensorops_core import Graph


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


def test_bad_bindings():
    g = Graph()
    a = g.buffer([2], "f32")
    total = g.op("Add", [a, a])
    with pytest.raises(ValueError, match="8 bytes"):
        g.run([total], {a: bytes(7)})
    with pytest.raises(ValueError, match="no data"):
        g.run([total], {})
    with pytest.raises(ValueError, match="not a buffer"):
        g.run([total], {a: bytes(8), total: bytes(8)})
