"""ONNX export, checked with ONNX Runtime and by loading it back, and pictures of graphs."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from tensorops import lazy
from tensorops.loss import MSELoss
from tensorops.onnx import export_onnx, import_onnx
from tensorops.tensor import AveragePool, Conv, Dropout, Max, MaxPool, Min, Tensor, leaky_relu
from tensorops.utils.models import SequentialModel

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
from tensorops.onnx import export_onnx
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


def test_a_detached_result_is_not_exported_as_a_constant():
    x = Tensor([1.0, 2.0])
    with pytest.raises(NotImplementedError, match="detach"):
        export_onnx((x * 2).detach() + x, inputs=x)


def test_names_that_clash():
    """Names we make up must not be the ones the user picked."""
    a, b = Tensor(X), Tensor(X + 1)
    weight = Tensor([2.0, 3.0, 4.0], requires_grad=False)
    out = (a * weight + b).tanh()
    names = ["val_0", "const_0"]
    proto = export_onnx(out, inputs=[a, b], input_names=names, output_names=["val_1"])
    onnx.checker.check_model(proto, full_check=True)
    np.testing.assert_allclose(run_onnx(proto, X, X + 1), out.values, rtol=1e-5)
    np.testing.assert_allclose(import_onnx(proto)([X, X + 1]).values, out.values, rtol=1e-5)


def test_the_same_name_twice_raises():
    a, b = Tensor(X), Tensor(X)
    with pytest.raises(ValueError, match="'x'"):
        export_onnx(a + b, inputs=[a, b], input_names=["x", "x"])
    with pytest.raises(ValueError, match="'x'"):
        export_onnx(a + b, inputs=[a, b], input_names=["x", "z"], output_names=["x"])


def test_matmul_stays_one_operator():
    x = Tensor(X)
    proto = export_onnx(x @ Tensor(X.T, requires_grad=False), inputs=x)
    assert [node.op_type for node in proto.graph.node] == ["MatMul"]


def test_mnist_example_exports(tmp_path):
    path = tmp_path / "mnist.onnx"
    example = Path(__file__).parents[1] / "examples" / "tensorops" / "mnist.py"
    command = [sys.executable, str(example), "--smoke", "--onnx", str(path)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.split("ONNX Runtime: ")[1].split()[0]) < 1e-5
    assert {node.op_type for node in onnx.load(path).graph.node} == {"MatMul", "Add", "LeakyRelu"}


def test_export_cnn():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2, 4, 16, 15)).astype(np.float32)
    x = Tensor(values, requires_grad=False)
    w, b = Tensor(rng.normal(size=(6, 2, 3, 2)), weight=True), Tensor(rng.normal(size=6), weight=True)
    dropouts = []

    def dropout(x):
        dropouts.append(Dropout(x, 0.5))
        dropouts[-1].training = False
        dropouts[-1].rebuild()
        return dropouts[-1]

    y = Conv(x, w, b, stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=2)
    y = dropout(MaxPool(y, 3, 1, 1, (1, 1)))
    y = AveragePool(y, (3, 2), 2, 1)
    y = Conv(y, Tensor(rng.normal(size=(3, 6, 1, 1)), weight=True))
    proto = export_onnx(y, inputs=x)
    assert [node.op_type for node in proto.graph.node] == ["Conv", "MaxPool", "AveragePool", "Conv"]
    check_round_trip(proto, values, y.values)


def test_export_dropout_at_the_ends():
    x = Tensor(X)
    for names in (None, ["y"]):
        proto = export_onnx(Dropout(x), inputs=x, output_names=names)
        check_round_trip(proto, X, X)


def test_cnn_example_exports(tmp_path):
    path = tmp_path / "cnn.onnx"
    example = Path(__file__).parents[1] / "examples" / "tensorops" / "mnist_cnn.py"
    command = [sys.executable, str(example), "--smoke", "--onnx", str(path)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.split("ONNX Runtime: ")[1].split()[0]) < 1e-5
    kinds = {node.op_type for node in onnx.load(path).graph.node}
    assert {"Conv", "MaxPool"} <= kinds and "Dropout" not in kinds
