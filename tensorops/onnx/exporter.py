"""Saves models as ONNX files, by walking the operators behind an output.

It works from the operators of the Tensor API and not from the primitives below them, so a matmul is one
`MatMul` in the file. An operator that has no ONNX name here raises an error.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from tensorops import lazy
from tensorops.model import Model
from tensorops.onnx.registry import onnx as onnx_package
from tensorops.tensor import (
    OP,
    Abs,
    Add,
    AveragePool,
    Conv,
    Cos,
    Div,
    Dropout,
    ElementMul,
    Exp,
    ExpandOP,
    GenericLog,
    LeakyReLU,
    MatMul,
    Max,
    MaxPool,
    Min,
    PermuteOP,
    Pow,
    ShapeOP,
    Sigmoid,
    Sin,
    Softplus,
    StopGrad,
    Sub,
    Sum,
    Tanh,
    Tensor,
)

if TYPE_CHECKING:
    import onnx

# Operators that are the same in ONNX, apart from the name.
SAME = {
    Add: "Add",
    Sub: "Sub",
    ElementMul: "Mul",
    Div: "Div",
    Pow: "Pow",
    MatMul: "MatMul",
    Tanh: "Tanh",
    Sigmoid: "Sigmoid",
    Softplus: "Softplus",
    Sin: "Sin",
    Cos: "Cos",
    Abs: "Abs",
    Exp: "Exp",
    StopGrad: "Identity",
}
# Each with the first ONNX version that takes the axes as an input and not as an attribute.
REDUCE = {Sum: ("ReduceSum", 13), Max: ("ReduceMax", 18), Min: ("ReduceMin", 18)}


def _as_list(value: Any) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _model_outputs(model: Model, inputs: Any | None) -> list[Tensor]:
    if model.model_output_layer is not None:
        return [model.model_output_layer.layer_output]
    if getattr(model, "output_tensor", None) is not None:
        return _as_list(model.output_tensor)
    if inputs is not None:
        return _as_list(model(inputs))
    raise ValueError("export_onnx: this model has no output yet; pass `inputs`, or the outputs themselves")


def _graph_inputs(model: Model | None, leaves: list[Tensor]) -> list[Tensor]:
    if model is not None and model.model_input_layer is not None:
        return [model.model_input_layer.layer_input_tensors]
    if getattr(model, "input_tensor", None) is not None:
        return _as_list(model.input_tensor)
    candidates = [t for t in leaves if not t.weight and t.node.op != "Const"]
    if len(candidates) > 1:
        candidates = [t for t in candidates if len(t) > 1]
    if len(candidates) != 1:
        raise ValueError("export_onnx: cannot tell which tensor is the input; pass `inputs`")
    return candidates


def _one_number(t: Tensor, name: str) -> float:
    if len(t) != 1:
        raise NotImplementedError(f"ONNX export does not support {name} with shape {t.shape}")
    return t.item()


class _Exporter:
    def __init__(self, opset: int, reserved: set[str], outputs: list[Tensor]) -> None:
        self.opset = opset
        self.outputs = outputs
        self.reserved = reserved  # Names that the user picked.
        self.names: dict[Tensor, str] = {}
        self.counts: dict[str, int] = {}
        self.nodes: list[onnx.NodeProto] = []
        self.constants: list[onnx.TensorProto] = []

    def new_name(self, prefix: str) -> str:
        while True:
            self.counts[prefix] = self.counts.get(prefix, 0) + 1
            name = f"{prefix}_{self.counts[prefix] - 1}"
            if name not in self.reserved:
                return name

    def constant(self, prefix: str, values) -> str:
        name = self.new_name(prefix)
        self.constants.append(onnx_package().numpy_helper.from_array(np.ascontiguousarray(values), name))
        return name

    def name(self, t: Tensor) -> str:
        if t not in self.names:
            if t.is_op:
                self.names[t] = self.new_name("val")
            else:
                if t.node.op == "Detach":
                    # As a constant, the file would give the same answer for every input.
                    raise NotImplementedError(
                        "ONNX export cannot see what a detached tensor was computed from; "
                        "call detach() inside a TensorContext"
                    )
                prefix = "param" if t.weight else "const"
                # ascontiguousarray gives every array at least one axis, so put the shape back.
                self.names[t] = self.constant(prefix, t.values)
                self.constants[-1].ClearField("dims")
                self.constants[-1].dims.extend(t.shape)
        return self.names[t]

    def add(self, kind: str, inputs: list[str], out: Tensor, **attributes) -> None:
        self.nodes.append(onnx_package().helper.make_node(kind, inputs, [self.name(out)], **attributes))

    def op(self, op: OP) -> None:
        x = op.parents[0]
        if type(op) in SAME:
            self.add(SAME[type(op)], [self.name(p) for p in op.parents], op)
        elif type(op) in REDUCE:
            kind, axes_are_input = REDUCE[type(op)]
            if self.opset >= axes_are_input:
                axes = self.constant("axes", np.array([op.axis], np.int64))
                self.add(kind, [self.name(x), axes], op, keepdims=0)
            else:
                self.add(kind, [self.name(x)], op, axes=[op.axis], keepdims=0)
        elif isinstance(op, (ShapeOP, ExpandOP)):
            shape = self.constant("shape", np.array(op.shape, np.int64))
            self.add("Reshape" if isinstance(op, ShapeOP) else "Expand", [self.name(x), shape], op)
        elif isinstance(op, (Conv, MaxPool, AveragePool)):
            settings = op.settings
            names = {"window": "kernel_shape", "stride": "strides", "dilation": "dilations"}
            attributes = {names[k]: list(v) for k, v in settings.items() if k in names}
            # First what goes before every axis, then what goes after.
            attributes["pads"] = list(settings["padding"]) * 2
            if isinstance(op, Conv):
                attributes["group"] = op.groups
            if isinstance(op, AveragePool):
                attributes["count_include_pad"] = 1
            self.add(type(op).__name__, [self.name(p) for p in op.parents], op, **attributes)
        elif isinstance(op, Dropout):
            # A saved model is for using, and then dropout does nothing.
            if any(op is out for out in self.outputs):
                self.add("Identity", [self.name(x)], op)
            else:
                self.names[op] = self.name(x)
        elif isinstance(op, PermuteOP):
            self.add("Transpose", [self.name(x)], op, perm=list(op.dims))
        elif isinstance(op, LeakyReLU):
            self.add("LeakyRelu", [self.name(x)], op, alpha=_one_number(op.leaky_grad, "a LeakyReLU slope"))
        elif isinstance(op, GenericLog):
            base, x = op.parents
            scale = math.log(_one_number(base, "a logarithm's base"))
            if abs(scale - 1) < 1e-6:
                self.add("Log", [self.name(x)], op)
            else:
                log = self.new_name("log")
                self.nodes.append(onnx_package().helper.make_node("Log", [self.name(x)], [log]))
                self.add("Div", [log, self.constant("log_base", np.array([scale], np.float32))], op)
        else:
            raise NotImplementedError(f"ONNX export does not support {type(op).__name__}")


def export_onnx(
    model_or_outputs: Model | Tensor | Sequence[Tensor],
    file_path: str | None = None,
    *,
    inputs: Tensor | Sequence[Tensor] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    opset_version: int = 17,
    model_name: str = "TensorOpsModel",
) -> onnx.ModelProto:
    """The ONNX form of a model, or of everything behind some tensors. Also saves it if given a path."""
    onnx = onnx_package()
    helper = onnx.helper
    model = model_or_outputs if isinstance(model_or_outputs, Model) else None
    outputs = _model_outputs(model, inputs) if model else _as_list(model_or_outputs)
    order = lazy._in_order(outputs, lambda t: t.parents if t.is_op else ())
    if inputs is not None:
        input_tensors = _as_list(inputs)
    else:
        input_tensors = _graph_inputs(model, [t for t in order if not t.is_op])
    for what, names, tensors in [("input", input_names, input_tensors), ("output", output_names, outputs)]:
        if names is not None and len(names) != len(tensors):
            raise ValueError(f"export_onnx: got {len(names)} {what} names for {len(tensors)} {what}s")

    picked = [*(input_names or ()), *(output_names or ())]
    for name in picked:
        if picked.count(name) > 1:
            raise ValueError(f"export_onnx: the name {name!r} is used twice")

    exporter = _Exporter(int(opset_version), set(picked), outputs)
    if output_names is not None:
        exporter.names.update(zip(outputs, output_names))
    for i, t in enumerate(input_tensors):
        exporter.names[t] = input_names[i] if input_names is not None else exporter.new_name("input")
    for t in order:
        if t.is_op and t not in input_tensors:
            exporter.op(t)

    def describe(tensors):
        kind = onnx.TensorProto.FLOAT
        return [helper.make_tensor_value_info(exporter.name(t), kind, t.shape) for t in tensors]

    graph = helper.make_graph(
        exporter.nodes, model_name, describe(input_tensors), describe(outputs), exporter.constants
    )
    opset = helper.make_opsetid("", exporter.opset)
    proto = helper.make_model(graph, opset_imports=[opset], producer_name="TensorOps")
    # The oldest file format that fits, because other programs may not read the newest one yet.
    proto.ir_version = helper.find_min_ir_version_for([opset])
    if file_path is not None:
        onnx.save(proto, file_path)
    return proto
