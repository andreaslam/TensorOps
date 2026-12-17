"""Loads an ONNX model and runs it."""

import os
from typing import Any, Mapping

import numpy as np

from .. import lazy
from ..device import usable
from ..lazy import Node, ShapeError
from ..tensor import Tensor
from . import math_ops, reduce_ops, shape_ops, window_ops  # noqa: F401  They register their operators.
from .expand import expand, opset_of
from .registry import NEWEST, OLDEST, STANDARD, Call, UnsupportedOpError, find, onnx, type_name


class OnnxModel:
    """Call it with one input, a list of inputs, or a dictionary of them by name.

    Every call builds the calculation again, so the sizes may differ from the last one. The compiler keeps
    its programs, so only a new set of sizes costs compile time.
    """

    def __init__(self, model, device=None) -> None:
        self.device = usable(device)
        graph = model.graph
        constants = {t.name: t for t in graph.initializer}
        self._inputs = {v.name: v for v in graph.input if v.name not in constants}
        self.input_names = list(self._inputs)
        self.output_names = [v.name for v in graph.output]

        steps = _checked_steps(model, self._inputs.values())
        self._calls = [(Call(*step, self.device.value), find(*step), step.node) for step in steps]
        self._values = {"": None}
        maker = Call(onnx().NodeProto(op_type="Constant"), opset_of(model), self.device.value)
        for name, t in constants.items():
            self._values[name] = maker.data(maker.array(t))
        self._run_constant_part(maker)
        # The last step that uses each value. Outputs are needed to the end.
        self._last_use = {name: i for i, (_, _, node) in enumerate(self._calls) for name in node.input}
        self._last_use |= dict.fromkeys(self.output_names, len(self._calls))

    def _run_constant_part(self, maker) -> None:
        """Runs everything that does not depend on an input, once and for all."""
        later = []
        for call in self._calls:
            fixed = all(name in self._values for name in call[2].input)
            (_run(call, self._values) if fixed else later.append(call))
        self._calls = later
        used = {name for _, _, node in later for name in node.input} | set(self.output_names)
        for name in used & self._values.keys():
            node = self._values[name]
            if node is not None and node.op not in ("Const", "Data"):
                self._values[name] = maker.data(lazy.known(node))

    def __call__(self, inputs: Any) -> Tensor | list[Tensor]:
        values = dict(self._values)
        for name, given in self._by_name(inputs).items():
            values[name] = self._input(name, given)
        for i, call in enumerate(self._calls):
            _run(call, values)
            made = [values[name] for name in call[2].output if values.get(name) is not None]
            if max((node.depth for node in made), default=0) >= lazy.MAX_PENDING // 2:
                # A long model has to run in pieces. Here, between two operators, it is known what the rest
                # needs. `lazy` would cut in the middle of one, and compute some steps again in each piece.
                needed = [node for name, node in values.items() if self._last_use.get(name, -1) > i]
                lazy.realise([node for node in needed if node is not None])
        outputs = [values[name] for name in self.output_names]
        lazy.realise(outputs)
        # Without how they were computed: otherwise each result would keep all images of its call in memory.
        outputs = [Tensor._of(lazy.moved(node, self.device.value), self.device) for node in outputs]
        return outputs[0] if len(outputs) == 1 else outputs

    def _by_name(self, inputs) -> dict:
        names = self.input_names
        if not isinstance(inputs, Mapping):
            # A list is one input for a model with one input: the rows of a batch, for example.
            several = isinstance(inputs, (list, tuple)) and len(names) != 1
            inputs = list(inputs) if several else [inputs]
            if len(inputs) != len(names):
                raise ValueError(f"got {len(inputs)} inputs; the model has {names}")
            return dict(zip(names, inputs))
        if set(inputs) != set(names):
            raise ValueError(f"got inputs {sorted(inputs)}; the model has {names}")
        return dict(inputs)

    def _input(self, name, given) -> Node:
        about = self._inputs[name].type.tensor_type
        dtype = type_name(about.elem_type)
        if isinstance(given, Tensor):
            node = given.node
            if node.device not in (None, self.device.value):
                raise ValueError(f"input {name!r} is on {given.device.name}; the model is on {self.device.name}")
            if node.dtype != dtype:
                raise TypeError(f"input {name!r} must be {dtype}, not {node.dtype}")
        else:
            node = lazy.data(_converted(name, np.asarray(given), lazy.NUMPY_TYPES[dtype]), self.device.value)
        if about.HasField("shape"):
            wanted = [d.dim_value if d.HasField("dim_value") else None for d in about.shape.dim]
            fits = len(wanted) == len(node.shape) and all(w in (None, d) for w, d in zip(wanted, node.shape))
            if not fits:
                sizes = ", ".join("any" if d is None else str(d) for d in wanted)
                raise ShapeError(f"input {name!r} must have shape ({sizes}), not {node.shape}")
        return node


def _converted(name, values, dtype) -> np.ndarray:
    """The values as the type the model wants, if that changes none of them by more than rounding."""
    if values.dtype == dtype:
        return values
    if values.dtype.kind not in "fiub":
        raise TypeError(f"input {name!r} cannot hold values of type {values.dtype}")
    with np.errstate(invalid="ignore", over="ignore"):
        out = values.astype(dtype)
    if values.dtype.kind == out.dtype.kind == "f":
        same = np.array_equal(np.isinf(out), np.isinf(values))
    else:
        # Whole numbers are compared as such: as decimals, 2^63 - 1 would equal 2^63.
        back = out.astype(values.dtype)
        same = np.array_equal(back, values) and (out.dtype.kind == "f" or not (values >= 2.0**63).any())
    if not same:
        raise TypeError(f"input {name!r} must be {np.dtype(dtype)}, which cannot hold these {values.dtype} values")
    return out


def _run(call, values) -> None:
    settings, function, node = call
    try:
        out = function(settings, *[values[name] for name in node.input])
    except UnsupportedOpError as e:
        if settings.op in str(e):
            raise
        raise settings.unsupported(str(e)) from None
    except (TypeError, ValueError) as e:  # ShapeError is a ValueError.
        raise type(e)(f"{settings.op}: {e}") from e
    for name, result in zip(node.output, out if isinstance(out, list) else [out]):
        if name:
            values[name] = result


def _checked_steps(model, inputs):
    """The steps of a model, or one error with everything that stops us from running it."""
    opset = opset_of(model)
    if not OLDEST <= opset <= NEWEST:
        raise UnsupportedOpError(f"ONNX import supports opset {OLDEST} to {NEWEST}; this model has opset {opset}")
    graph, problems = model.graph, []
    for v in inputs:
        if not v.type.HasField("tensor_type"):
            problems.append(f"input {v.name!r}, a {v.type.WhichOneof('value') or 'value without a type'}")
            continue
        _note(problems, f"input {v.name!r} of", v.type.tensor_type.elem_type)
    for t in graph.initializer:
        _note(problems, f"constant {t.name!r} of", t.data_type)
    if graph.sparse_initializer:
        problems.append("sparse constants")

    steps = expand(model)
    for node, _ in steps:
        for a in node.attribute:
            if a.name in ("to", "dtype") and a.i or a.HasField("t"):
                _note(problems, f"{node.op_type} with", a.t.data_type if a.HasField("t") else a.i)
    for domain, name in sorted({(s.node.domain, s.node.op_type) for s in steps if find(*s) is None}):
        problems.append(f"operator {name}" if domain in STANDARD else f"operator {domain}.{name}")
    if problems:
        raise UnsupportedOpError("ONNX import does not support " + ", ".join(problems))
    return steps


def _note(problems, where, elem_type) -> None:
    try:
        type_name(elem_type)
    except UnsupportedOpError as e:
        problems.append(f"{where} {e}")


def import_onnx(model_or_path, *, device=None) -> OnnxModel:
    """A model from an ONNX file, ready to be called. Raises UnsupportedOpError, with a list of everything
    that is missing, if it cannot run. It can be run but not trained."""
    if isinstance(model_or_path, (str, os.PathLike)):
        model_or_path = onnx().load(model_or_path)
    return OnnxModel(model_or_path, device)
