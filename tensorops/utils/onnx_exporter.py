"""Saves models as ONNX files, and loads ONNX files.

ONNX is a common file format for neural networks: a list of named operators with their constants. Exporting
walks the operators behind an output, and importing builds our operators from the list. Only a small set of
operators is known so far. Any other raises an error with its name.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from tensorops import lazy
from tensorops.model import Model, _give
from tensorops.tensor import (
    OP,
    Abs,
    Add,
    Cos,
    Div,
    ElementMul,
    Exp,
    ExpandOP,
    GenericLog,
    LeakyReLU,
    MatMul,
    Max,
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
    TensorContext,
    zeros,
)

if TYPE_CHECKING:
    import onnx


def _onnx():
    try:
        import onnx
    except ImportError as e:
        raise ImportError("ONNX import and export need onnx. Install it with `pip install onnx`.") from e
    return onnx


# Exporting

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
    def __init__(self, opset: int) -> None:
        self.opset = opset
        self.names: dict[Tensor, str] = {}
        self.counts: dict[str, int] = {}
        self.nodes: list[onnx.NodeProto] = []
        self.constants: list[onnx.TensorProto] = []

    def new_name(self, prefix: str) -> str:
        self.counts[prefix] = self.counts.get(prefix, 0) + 1
        return f"{prefix}_{self.counts[prefix] - 1}"

    def constant(self, prefix: str, values) -> str:
        name = self.new_name(prefix)
        self.constants.append(_onnx().numpy_helper.from_array(np.ascontiguousarray(values), name))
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
        self.nodes.append(_onnx().helper.make_node(kind, inputs, [self.name(out)], **attributes))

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
                self.nodes.append(_onnx().helper.make_node("Log", [self.name(x)], [log]))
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
    onnx = _onnx()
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

    exporter = _Exporter(int(opset_version))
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


# Importing


class ImportedOnnxModel:
    """Call it with one input, a list of inputs, or a dictionary of them by name."""

    def __init__(
        self,
        context: TensorContext,
        inputs: list[Tensor],
        outputs: list[Tensor],
        input_names: list[str],
        output_names: list[str],
    ) -> None:
        self.context = context
        self.inputs = inputs
        self.outputs = outputs
        self.input_names = input_names
        self.output_names = output_names

    def __call__(self, inputs: Any, *, execute: bool = True) -> Tensor | list[Tensor]:
        if isinstance(inputs, Mapping):
            unknown = set(inputs) - set(self.input_names)
            if unknown:
                raise ValueError(f"unknown inputs {sorted(unknown)}; the model has {self.input_names}")
            given = [(self.inputs[self.input_names.index(name)], x) for name, x in inputs.items()]
        else:
            # A list is one input for a model with one input: the rows of a batch, for example.
            several = isinstance(inputs, (list, tuple)) and len(self.inputs) != 1
            inputs = list(inputs) if several else [inputs]
            if len(inputs) != len(self.inputs):
                raise ValueError(f"got {len(inputs)} inputs; the model has {self.input_names}")
            given = list(zip(self.inputs, inputs))
        for tensor, x in given:
            _give(tensor, x)
        self.context.forward()
        outputs = [t._result_now() for t in self.outputs]
        if execute:
            lazy.realise([t.node for t in outputs])
        return outputs[0] if len(outputs) == 1 else outputs


class _Importer:
    """Builds one ONNX node at a time. There is a method for each operator that is not in `SIMPLE`."""

    SIMPLE = {
        "Add": lambda a, b: a + b,
        "Sub": lambda a, b: a - b,
        "Mul": lambda a, b: a * b,
        "Div": lambda a, b: a / b,
        "Pow": lambda a, b: a**b,
        "MatMul": lambda a, b: a @ b,
        "Relu": Tensor.relu,
        "Tanh": Tensor.tanh,
        "Sigmoid": Tensor.sigmoid,
        "Softplus": Tensor.softplus,
        "Exp": Tensor.exp,
        "Log": Tensor.log,
        "Sin": Tensor.sin,
        "Cos": Tensor.cos,
        "Abs": Tensor.__abs__,
        "Identity": lambda a: a,
    }

    def __init__(self, opset: int, constants: dict[str, np.ndarray], device) -> None:
        self.opset = opset
        self.constants = constants
        self.device = device
        self.tensors: dict[str, Tensor] = {}

    def tensor(self, name: str) -> Tensor:
        if name not in self.tensors:
            values = self.constants[name]
            t = Tensor(values, requires_grad=False, device=self.device)
            t.shape = values.shape  # A single number has no axes in ONNX.
            self.tensors[name] = t
        return self.tensors[name]

    def numbers(self, node, index: int, attribute: str) -> list[int] | None:
        """Whole numbers that newer ONNX versions give as an input, and older ones as an attribute."""
        if attribute in node.attributes:
            return [int(v) for v in node.attributes[attribute]]
        if len(node.input) <= index or not node.input[index]:
            return None
        if node.input[index] not in self.constants:
            raise NotImplementedError(f"ONNX import does not support {node.op_type} with computed {attribute}")
        return [int(v) for v in self.constants[node.input[index]].reshape(-1)]

    def node(self, node) -> None:
        if len(node.output) != 1:
            raise NotImplementedError(f"ONNX import does not support {node.op_type} with several outputs")
        [name] = node.output
        if node.op_type == "Constant":
            if "value" not in node.attributes:
                raise NotImplementedError("ONNX import does not support Constant without a tensor value")
            self.constants[name] = _onnx().numpy_helper.to_array(node.attributes["value"])
        elif node.op_type in self.SIMPLE:
            self.tensors[name] = self.SIMPLE[node.op_type](*[self.tensor(i) for i in node.input])
        elif node.op_type in self.METHODS:
            self.tensors[name] = self.METHODS[node.op_type](self, node, self.tensor(node.input[0]))
        else:
            raise NotImplementedError(f"ONNX import does not support {node.op_type}")

    def gemm(self, node, a):
        b = self.tensor(node.input[1])
        a = a.permute((1, 0)) if node.attributes.get("transA") else a
        b = b.permute((1, 0)) if node.attributes.get("transB") else b
        out = a @ b
        alpha, beta = node.attributes.get("alpha", 1.0), node.attributes.get("beta", 1.0)
        out = out if alpha == 1 else out * alpha
        if len(node.input) > 2 and node.input[2]:
            c = self.tensor(node.input[2])
            out = out + (c if beta == 1 else c * beta)
        return out

    def leaky_relu(self, node, x):
        return x.leaky_relu(node.attributes.get("alpha", 0.01))

    def softmax(self, node, x):
        new = self.opset >= 13
        axis = node.attributes.get("axis", -1 if new else 1)
        if not new and axis % len(x.shape) != len(x.shape) - 1:
            # Before version 13, it ran over all axes from this one on.
            raise NotImplementedError("ONNX import does not support Softmax over several axes")
        return x.softmax(axis)

    def reduce(self, node, x):
        rank = len(x.shape)
        axes = self.numbers(node, 1, "axes")
        if not axes:
            axes = [] if node.attributes.get("noop_with_empty_axes") else range(rank)
        axes = {a % rank for a in axes}
        kept = tuple(1 if a in axes else d for a, d in enumerate(x.shape))
        for axis in sorted(axes, reverse=True):
            x = {"ReduceSum": Sum, "ReduceMax": Max, "ReduceMin": Min}[node.op_type](x, axis)
        return x.reshape(kept) if node.attributes.get("keepdims", 1) else x

    def transpose(self, node, x):
        return x.permute(node.attributes.get("perm", tuple(reversed(range(len(x.shape))))))

    def reshape(self, node, x):
        shape = self.numbers(node, 1, "shape")
        if not node.attributes.get("allowzero"):  # 0 means: the same size as before.
            shape = [x.shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return x.reshape(shape)

    def expand(self, node, x):
        shape = np.broadcast_shapes(x.shape, tuple(self.numbers(node, 1, "shape")))
        return x.reshape((1,) * (len(shape) - len(x.shape)) + x.shape).expand(shape)

    def squeeze(self, node, x):
        axes = self.numbers(node, 1, "axes")
        axes = [a for a, d in enumerate(x.shape) if d == 1] if axes is None else axes
        axes = {a % len(x.shape) for a in axes}
        return x.reshape(tuple(d for a, d in enumerate(x.shape) if a not in axes))

    def unsqueeze(self, node, x):
        axes = self.numbers(node, 1, "axes")
        rank = len(x.shape) + len(axes)
        axes = {a % rank for a in axes}
        sizes = iter(x.shape)
        return x.reshape(tuple(1 if a in axes else next(sizes) for a in range(rank)))

    METHODS = {
        "Gemm": gemm,
        "LeakyRelu": leaky_relu,
        "Softmax": softmax,
        "ReduceSum": reduce,
        "ReduceMax": reduce,
        "ReduceMin": reduce,
        "Transpose": transpose,
        "Reshape": reshape,
        "Expand": expand,
        "Squeeze": squeeze,
        "Unsqueeze": unsqueeze,
    }


class _Node:
    """An ONNX node with its attributes as a dictionary."""

    def __init__(self, proto) -> None:
        self.op_type, self.input, self.output = proto.op_type, list(proto.input), list(proto.output)
        self.attributes = {a.name: _onnx().helper.get_attribute_value(a) for a in proto.attribute}


def import_onnx(
    model_or_path: str | onnx.ModelProto,
    *,
    input_shapes: Mapping[str, Sequence[int]] | None = None,
    device=None,
) -> ImportedOnnxModel:
    """Builds a model from an ONNX file. A size that the file leaves open becomes 1, unless `input_shapes`
    gives a shape for that input."""
    onnx = _onnx()
    model = model_or_path if isinstance(model_or_path, onnx.ModelProto) else onnx.load(model_or_path)
    graph = model.graph
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 1)
    constants = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    importer = _Importer(opset, constants, device)

    with TensorContext(device=device) as context:
        inputs = {}
        for given in graph.input:
            if given.name in constants:
                continue
            shape = (input_shapes or {}).get(given.name)
            if shape is None:
                shape = [d.dim_value or 1 for d in given.type.tensor_type.shape.dim]
            inputs[given.name] = importer.tensors[given.name] = zeros(tuple(shape), device=device)
        for node in graph.node:
            importer.node(_Node(node))
        names = [out.name for out in graph.output]
        outputs = [importer.tensor(name) for name in names]
    return ImportedOnnxModel(context, list(inputs.values()), outputs, list(inputs), names)
