"""Pretrained models, compared with ONNX Runtime. These tests never download: a missing model is skipped."""

import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from tensorops.onnx import import_onnx

EXAMPLES = Path(__file__).parent.parent / "examples" / "tensorops"
spec = importlib.util.spec_from_file_location("zoo", EXAMPLES / "zoo.py")
zoo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zoo)


def load(name):
    """The model here and in ONNX Runtime."""
    path = zoo.folder() / f"{name}.onnx"
    if not path.exists():
        pytest.skip(f"{path} is not there; examples/tensorops/zoo.py {name} downloads it")
    zoo.check(path)
    return import_onnx(str(path)), ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize(
    "name, batch",
    [("mnist-12", 1), ("mobilenetv2-12", 1), ("mobilenetv2-12", 2), ("resnet50-v1-12", 1), ("resnet50-v1-12", 2)],
)
def test_matches_onnx_runtime(name, batch):
    model, session = load(name)
    [like] = session.get_inputs()
    x = np.random.default_rng(0).normal(size=(batch, *like.shape[1:])).astype(np.float32)
    [want] = session.run(None, {like.name: x})
    got = model(x).values
    assert got.shape == want.shape
    assert np.abs(got - want).max() <= 1e-4 * np.abs(want).max()


def test_same_answers_on_mnist():
    model, session = load("mnist-12")
    path = EXAMPLES / "mnist_data" / "t10k-images-idx3-ubyte.gz"
    if not path.exists():
        pytest.skip("the MNIST images are not there")
    with gzip.open(path) as f:
        images = np.frombuffer(f.read()[16:], np.uint8).reshape(-1, 1, 1, 28, 28).astype(np.float32) / 255
    assert len(images) == 10_000
    name = session.get_inputs()[0].name
    ours = [int(model(x).values.argmax()) for x in images]
    theirs = [int(session.run(None, {name: x})[0].argmax()) for x in images]
    assert ours == theirs


def test_a_changed_file_is_refused(tmp_path):
    path = tmp_path / "mnist-12.onnx"
    path.write_bytes(b"something else")
    with pytest.raises(SystemExit, match="mnist-12.onnx is not the file"):
        zoo.check(path)


def test_pictures_are_cut_and_scaled(tmp_path):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "red.png"
    image.new("RGB", (640, 320), (255, 0, 0)).save(path)
    x = zoo.picture(path, (1, 3, 224, 224))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :, 100, 100], [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], rtol=1e-5)
    x = zoo.picture(path, (1, 1, 28, 28))
    assert x.shape == (1, 1, 28, 28) and 0.29 < x[0, 0, 5, 5] < 0.31
