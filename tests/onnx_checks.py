"""Small ONNX models, and a comparison with ONNX Runtime."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import helper, numpy_helper

from tensorops.onnx import import_onnx


def make(nodes, inputs, outputs=("y",), constants=None, opset=17):
    """A model from nodes such as `("Add", "a b", "y")`, with attributes as an optional fourth part. `inputs`
    maps names to arrays, or to a type and a shape."""

    def describe(name, like):
        dtype, shape = (like.dtype, like.shape) if isinstance(like, np.ndarray) else like
        return helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), shape)

    protos = []
    for kind, takes, gives, *attributes in nodes:
        # A dash is an optional input that is left out.
        names = ["" if n == "-" else n for n in takes.split()]
        protos.append(helper.make_node(kind, names, gives.split(), **(attributes[0] if attributes else {})))
    graph = helper.make_graph(
        protos,
        "test",
        [describe(name, like) for name, like in inputs.items()],
        [onnx.ValueInfoProto(name=name) for name in outputs],
        [numpy_helper.from_array(np.asarray(v), name) for name, v in (constants or {}).items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def run_runtime(proto, inputs):
    proto = onnx.shape_inference.infer_shapes(proto)  # The Runtime wants to know the types of the outputs.
    session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, inputs)


def same(got, want, rtol=1e-5, atol=1e-6):
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


def check(nodes, inputs, outputs=("y",), constants=None, opset=17, **limits):
    """Runs a model here and in ONNX Runtime, and compares. Returns our first output."""
    proto = make(nodes, inputs, outputs, constants, opset)
    got = import_onnx(proto)(inputs)
    got = got if isinstance(got, list) else [got]
    for ours, theirs in zip(got, run_runtime(proto, inputs), strict=True):
        same(ours.values, np.asarray(theirs), **limits)
    return got[0].values


def ours(nodes, inputs, outputs=("y",), constants=None, opset=17):
    """What we make of a model, for rules that ONNX Runtime does not follow or does not have."""
    return import_onnx(make(nodes, inputs, outputs, constants, opset))(inputs).values
