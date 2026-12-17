"""Replacing operators by their definitions in ONNX."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import helper
from onnx_checks import make, same

from tensorops.onnx import UnsupportedOpError, import_onnx
from tensorops.onnx.expand import expand

X = np.arange(-6, 6, dtype=np.float32).reshape(2, 2, 3, 1)


def test_defaults_are_filled_in():
    # ONNX's own tool leaves out the axes here, and then the answer is wrong.
    steps = expand(make([("MeanVarianceNormalization", "x", "y")], {"x": X}))
    [first, *_] = [s.node for s in steps if s.node.op_type == "ReduceMean"]
    axes = [list(a.ints) for a in first.attribute if a.name == "axes"]
    constants = [list(a.t.int64_data) or list(a.ints) for s in steps for a in s.node.attribute]
    assert [0, 2, 3] in axes + constants


def test_optional_inputs_left_out():
    proto = make([("Clip", "x - high", "y")], {"x": X}, constants={"high": np.float32(2)})
    assert "Clip" not in {s.node.op_type for s in expand(proto, known=lambda node, opset: node.op_type == "Min")}


def test_names_do_not_clash():
    only = {"Max", "Min", "Identity", "Less", "Where"}
    nodes = [("Clip", "x low", "a"), ("Clip", "a - high", "y")]
    steps = expand(
        make(nodes, {"x": X, "Clip1/tmp": X}, constants={"low": np.float32(-1), "high": np.float32(2)}),
        known=lambda node, opset: node.op_type in only,
    )
    made = [name for s in steps for name in s.node.output if name]
    assert len(made) == len(set(made)) and not {"x", "Clip1/tmp", "low", "high"} & set(made)
    assert made[-1] == "y"


def test_known_ops_are_left_alone():
    proto = make([("Add", "x x", "y")], {"x": X})
    assert [s.node.op_type for s in expand(proto)] == ["Add"]
    assert len(proto.graph.node) == 1


def test_definitions_in_the_file():
    x = X.reshape(-1)
    twice = helper.make_function(
        "mine", "Twice", ["a"], ["b"], [helper.make_node("Add", ["a", "a"], ["b"])], [helper.make_opsetid("", 17)]
    )
    proto = make([("Twice", "x", "t", {"domain": "mine"}), ("Twice", "t", "y", {"domain": "mine"})], {"x": x})
    proto.functions.append(twice)
    proto.opset_import.append(helper.make_opsetid("mine", 1))
    same(import_onnx(proto)(x).values, 4 * x)


def test_a_definition_that_uses_itself():
    loop = helper.make_function(
        "mine", "Loop", ["a"], ["b"], [helper.make_node("Loop", ["a"], ["b"], domain="mine")],
        [helper.make_opsetid("", 17), helper.make_opsetid("mine", 1)],
    )  # fmt: skip
    proto = make([("Loop", "x", "y", {"domain": "mine"})], {"x": X})
    proto.functions.append(loop)
    proto.opset_import.append(helper.make_opsetid("mine", 1))
    with pytest.raises(UnsupportedOpError, match="Loop"):
        import_onnx(proto)


def test_functions_that_share_a_name():
    """ONNX tells them apart by their overload."""
    model = make([("F", "x", "z"), ("F", "z", "y")], {"x": np.array([1, 2], np.float32)})
    model.opset_import.add(domain="mine", version=1)
    for node, overload, op in zip(model.graph.node, ("sum", "product"), ("Add", "Mul")):
        node.domain, node.overload = "mine", overload
        body = [helper.make_node(op, ["a", "a"], ["b"])]
        f = helper.make_function("mine", "F", ["a"], ["b"], body, model.opset_import[:1], overload=overload)
        model.functions.append(f)
    model.ir_version = 10
    assert import_onnx(model)(np.array([1, 2], np.float32)).tolist() == [4, 16]
