"""ONNX export and import, checked with ONNX Runtime, and pictures of graphs."""

import subprocess
import sys

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from tensorops import lazy
from tensorops.loss import MSELoss
from tensorops.tensor import Max, Min, Tensor, leaky_relu
from tensorops.utils.models import SequentialModel
from tensorops.utils.onnx_exporter import export_onnx, import_onnx

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], np.float32)


def run_onnx(proto, *inputs):
    session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, {i.name: x for i, x in zip(session.get_inputs(), inputs)})[0]


def check_round_trip(proto, x, want):
    onnx.checker.check_model(proto)
    np.testing.assert_allclose(run_onnx(proto, x), want, rtol=1e-5, atol=1e-5)
    again = import_onnx(proto)
    assert again(x).shape == want.shape
    np.testing.assert_allclose(again(x).values, want, rtol=1e-5, atol=1e-5)
    # Other values too, so that nothing can have been stored at export.
    other = np.abs(x[::-1]) + 0.1
    np.testing.assert_allclose(again(other).values, run_onnx(proto, other), rtol=1e-5, atol=1e-5)


def test_model(tmp_path):
    model = SequentialModel(MSELoss(), seed=3, batch_size=2)
    model.add_layer(3, 8, leaky_relu)
    model.add_layer(8, 4, None)
    want = model(Tensor(X)).values
    path = str(tmp_path / "model.onnx")
    proto = export_onnx(model, path)
    check_round_trip(proto, X, want)
    np.testing.assert_allclose(import_onnx(path)(X).values, want, rtol=1e-5)
    names = {i.name for i in proto.graph.initializer}
    used = {name for node in proto.graph.node for name in node.input}
    assert names <= used


OPS = {
    "add": lambda x: x + 2,
    "sub": lambda x: 1 - x,
    "mul": lambda x: x * x,
    "div": lambda x: x / 3,
    "pow": lambda x: x**2,
    "matmul": lambda x: x @ Tensor(X.T, requires_grad=False),
    "sum": lambda x: x.sum(1),
    "max": lambda x: Max(x, 0),
    "min": lambda x: Min(x, -1),
    "max keepdims": lambda x: x.max(0, keepdims=True),
    "reshape": lambda x: x.reshape((3, -1)),
    "expand": lambda x: x.unsqueeze(1).expand((2, 4, 3)),
    "permute": lambda x: x.permute((1, 0)),
    "leaky relu": lambda x: x.leaky_relu(0.2),
    "relu": lambda x: x.relu(),
    "tanh": lambda x: x.tanh(),
    "sigmoid": lambda x: x.sigmoid(),
    "softplus": lambda x: x.softplus(),
    "softmax": lambda x: x.softmax(1),
    "sin": lambda x: x.sin(),
    "cos": lambda x: x.cos(),
    "abs": abs,
    "exp": lambda x: x.exp(),
    "log": lambda x: abs(x).log(),
    "log10": lambda x: abs(x).log10(),
    "detach": lambda x: x.detach(),
}


@pytest.mark.parametrize("opset", [17, 18])
@pytest.mark.parametrize("name", OPS)
def test_each_op(name, opset):
    x = Tensor(X)
    out = OPS[name](x)
    check_round_trip(export_onnx(out, inputs=x, opset_version=opset), X, out.values)


def make(nodes, initializers=(), in_shape=(2, 3), out_shape=None, opset=17):
    graph = helper.make_graph(
        nodes,
        "test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)],
        initializer=[numpy_helper.from_array(np.asarray(v), k) for k, v in dict(initializers).items()],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    proto.ir_version = 8
    return proto


B = np.arange(12, dtype=np.float32).reshape(4, 3) / 10
IMPORTS = {
    "gemm": make(
        [helper.make_node("Gemm", ["x", "b", "c"], ["y"], alpha=0.5, beta=2.0, transB=1)],
        {"b": B, "c": np.ones(4, np.float32)},
    ),
    "softmax, negative axis": make([helper.make_node("Softmax", ["x"], ["y"], axis=-2)]),
    "softmax, default axis": make([helper.make_node("Softmax", ["x"], ["y"])], in_shape=(1, 2, 3)),
    "softmax, old opset": make([helper.make_node("Softmax", ["x"], ["y"], axis=1)], opset=11),
    "sum, negative axis": make([helper.make_node("ReduceSum", ["x", "a"], ["y"])], {"a": np.array([-1])}),
    "sum of everything": make([helper.make_node("ReduceSum", ["x"], ["y"], keepdims=0)]),
    "max, two axes": make([helper.make_node("ReduceMax", ["x"], ["y"], axes=[0, -1], keepdims=1)]),
    "reshape, copied size": make([helper.make_node("Reshape", ["x", "s"], ["y"])], {"s": np.array([0, -1, 1])}),
    "expand, kept size": make([helper.make_node("Expand", ["x", "s"], ["y"])], {"s": np.array([4, 1, 1])}),
    "unsqueeze": make([helper.make_node("Unsqueeze", ["x", "a"], ["y"])], {"a": np.array([-1, 0])}),
    "squeeze": make([helper.make_node("Squeeze", ["x", "a"], ["y"])], {"a": np.array([-3])}, in_shape=(1, 2, 3)),
    "transpose": make([helper.make_node("Transpose", ["x"], ["y"])]),
}


@pytest.mark.parametrize("name", IMPORTS)
def test_import(name):
    proto = IMPORTS[name]
    shape = [d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim]
    x = X.reshape(shape)
    want = run_onnx(proto, x)
    got = import_onnx(proto)(x)
    assert got.shape == want.shape
    np.testing.assert_allclose(got.values, want, rtol=1e-5)


def test_unknown_ops_are_named():
    with pytest.raises(NotImplementedError, match="Erf"):
        import_onnx(make([helper.make_node("Erf", ["x"], ["y"])]))
    old = make([helper.make_node("Softmax", ["x"], ["y"], axis=1)], in_shape=(1, 2, 3), opset=11)
    with pytest.raises(NotImplementedError, match="Softmax"):
        import_onnx(old)


def test_picture_of_a_graph(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib").use("Agg")
    from tensorops.utils.tensorutils import visualise_graph

    x = Tensor(X)
    loss = ((x @ x.permute((1, 0))).tanh() ** 2).sum()
    monkeypatch.setattr(lazy, "run_graph", None)
    visualise_graph(loss, img_path=str(tmp_path / "graph.png"))
    assert (tmp_path / "graph.png").stat().st_size > 1000


def test_extras_are_only_needed_where_they_are_used():
    code = """
import sys
for name in ("onnx", "matplotlib", "networkx", "torch"):
    sys.modules[name] = None
from tensorops.tensor import Tensor
import tensorops.optim, tensorops.loss, tensorops.utils.models, tensorops.utils.tensorutils
from tensorops.utils.onnx_exporter import export_onnx
assert (Tensor([1.0]) + 1).item() == 2
try:
    export_onnx(Tensor([1.0]) + 1)
except ImportError as e:
    assert "pip install onnx" in str(e)
else:
    raise SystemExit("no error")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_imported_results_stay_and_are_never_stale():
    model = import_onnx(make([helper.make_node("Exp", ["x"], ["y"])]))
    shape = model.inputs[0].shape
    first = model(np.zeros(shape), execute=False)
    second = model(np.ones(shape), execute=False)
    np.testing.assert_allclose(first.values, np.ones(shape))
    np.testing.assert_allclose(second.values, np.full(shape, np.e), rtol=1e-6)


def test_a_detached_result_is_not_exported_as_a_constant():
    x = Tensor([1.0, 2.0])
    with pytest.raises(NotImplementedError, match="detach"):
        export_onnx((x * 2).detach() + x, inputs=x)
