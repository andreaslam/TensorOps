"""Loading ONNX models and calling them."""

import numpy as np
import pytest

pytest.importorskip("onnx")
from onnx import TensorProto, helper
from onnx_checks import check, make, same

from tensorops.lazy import ShapeError
from tensorops.onnx import UnsupportedOpError, import_onnx
from tensorops.tensor import Tensor

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], np.float32)


def test_integers_stay_integers():
    a, b = np.array([2**40, 1]), np.array([1, 1])
    out = import_onnx(make([("Add", "a b", "y")], {"a": a, "b": b}))([a, b]).values
    same(out, np.array([2**40 + 1, 2]), rtol=0, atol=0)


def test_sizes_left_open_can_change():
    model = import_onnx(make([("Add", "x c", "y")], {"x": ("f4", ("n", 3))}, constants={"c": X[0]}))
    for n in (2, 5, 2):
        x = np.arange(3 * n, dtype=np.float32).reshape(n, 3)
        same(model(x).values, x + X[0])


def test_a_shape_input_can_change():
    model = import_onnx(make([("Reshape", "x s", "y")], {"x": X, "s": ("i8", (2,))}))
    for shape in ([3, 2], [6, 1], [3, 2]):
        same(model({"x": X, "s": np.array(shape)}).values, X.reshape(shape))


def test_a_computed_shape():
    nodes = [("Shape", "a", "s"), ("Reshape", "x s", "y")]
    check(nodes, {"x": X, "a": X.reshape(3, 2)})


def test_wrong_sizes_raise():
    model = import_onnx(make([("Identity", "x", "y")], {"x": X}))
    with pytest.raises(ShapeError, match="'x'.*2, 3.*2, 4"):
        model(np.zeros((2, 4), np.float32))
    with pytest.raises(ShapeError, match="'x'"):
        model(np.zeros(6, np.float32))
    same(model(X).values, X)  # The error has broken nothing.


def test_numpy_default_types():
    floats = import_onnx(make([("Identity", "x", "y")], {"x": X}))
    same(floats(X.astype(np.float64)).values, X)
    same(floats(X.tolist()).values, X)
    small = import_onnx(make([("Identity", "x", "y")], {"x": ("i4", (2,))}))
    same(small(np.array([1, -2])).values, np.array([1, -2], np.int32))
    for bad in (np.array([2**40, 1]), np.array([0.5, 1]), np.array([np.nan, 1])):
        with pytest.raises(TypeError, match="'x'"):
            small(bad)
    with pytest.raises(TypeError, match="'x'"):
        floats(np.array([["a"] * 3] * 2))


def test_tensors_and_several_inputs():
    model = import_onnx(make([("Add", "a b", "y"), ("Identity", "a", "z")], {"a": X, "b": X}, ("y", "z")))
    assert (model.input_names, model.output_names) == (["a", "b"], ["y", "z"])
    for inputs in ([Tensor(X), X], {"b": X, "a": Tensor(X)}):
        y, z = model(inputs)
        same(y.values, X + X)
        same(z.values, X)
    for bad in ([X], {"a": X}, {"a": X, "b": X, "c": X}):
        with pytest.raises(ValueError, match="input"):
            model(bad)


def test_every_unknown_op_is_listed():
    nodes = [("NonZero", "x", "a"), ("Unique", "x", "b"), ("Identity", "x", "y")]
    with pytest.raises(UnsupportedOpError, match="NonZero.*Unique"):
        import_onnx(make(nodes, {"x": X}))


def test_an_op_of_another_domain():
    proto = make([("Add", "x x", "y", {"domain": "com.example"})], {"x": X})
    with pytest.raises(UnsupportedOpError, match="com.example.*Add"):
        import_onnx(proto)


@pytest.mark.parametrize("opset", [11, 29])
def test_opsets_we_do_not_know(opset):
    with pytest.raises(UnsupportedOpError, match=f"opset {opset}"):
        import_onnx(make([("Identity", "x", "y")], {"x": X}, opset=opset))


def test_types_we_do_not_have():
    half = X.astype(np.float16)
    with pytest.raises(UnsupportedOpError, match="'c'.*float16"):
        import_onnx(make([("Identity", "c", "y")], {"x": X}, constants={"c": half}))
    with pytest.raises(UnsupportedOpError, match="'x'.*float16"):
        import_onnx(make([("Identity", "x", "y")], {"x": half}))
    words = helper.make_tensor("c", TensorProto.STRING, (1,), [b"hi"])
    proto = make([("Identity", "c", "y")], {"x": X})
    proto.graph.initializer.append(words)
    with pytest.raises(UnsupportedOpError, match="'c'.*string"):
        import_onnx(proto)


def test_decimals_too_large_for_the_model():
    model = import_onnx(make([("Neg", "x", "y")], {"x": X}))
    with pytest.raises(TypeError, match="'x'"):
        model(np.full(X.shape, 1e300))
    fine = np.full(X.shape, np.inf)
    assert np.isneginf(model(fine).values).all()


def test_whole_numbers_too_large_for_the_model():
    model = import_onnx(make([("Neg", "x", "y")], {"x": np.array([1], np.int64)}))
    with pytest.raises(TypeError, match="'x'"):
        model(np.array([2.0**63]))


def test_a_type_named_in_a_node():
    to = TensorProto.FLOAT16
    with pytest.raises(UnsupportedOpError, match="Cast.*float16.*NonZero"):  # Before anything runs.
        import_onnx(make([("Cast", "x", "z", {"to": to}), ("NonZero", "x", "y")], {"x": X}))


def test_a_failed_call_leaves_the_model_usable():
    model = import_onnx(make([("Reshape", "x s", "y")], {"x": X, "s": ("i8", (2,))}))
    with pytest.raises(ShapeError):
        model([X, np.array([4, 4])])
    same(model([X, np.array([3, 2])]).values, X.reshape(3, 2))


def test_results_do_not_change_later():
    model = import_onnx(make([("Add", "x x", "y")], {"x": X}))
    first, second = model(X), model(X + 1)
    same(first.values, X + X)
    same(second.values, 2 * X + 2)


def test_a_model_of_constants():
    c = np.array([1.0, 2.0], np.float32)
    proto = make([("Add", "c c", "y")], {}, constants={"c": c})
    same(import_onnx(proto)([]).values, c + c)


def test_from_a_file(tmp_path):
    import onnx

    path = tmp_path / "model.onnx"
    onnx.save(make([("Add", "x x", "y")], {"x": X}), path)
    same(import_onnx(path)(X).values, X + X)
    same(import_onnx(str(path))(X).values, X + X)
