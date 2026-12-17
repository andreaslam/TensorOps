"""ONNX's convolution, pooling and batch normalisation, compared with ONNX Runtime."""

import numpy as np
import pytest
from onnx_checks import check, make, ours, run_runtime, same

from tensorops import lazy, windows
from tensorops.lazy import ShapeError
from tensorops.onnx import UnsupportedOpError, import_onnx


def normal(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def same_pads(kind, image, size, stride, dilation=1):
    """What SAME_UPPER or SAME_LOWER stands for, as plain pads."""
    reach = dilation * (size - 1) + 1
    totals = [max((-(-i // stride) - 1) * stride + reach - i, 0) for i in image]
    less, more = [t // 2 for t in totals], [t - t // 2 for t in totals]
    return less + more if kind == "SAME_UPPER" else more + less


def check_with_pads(node, auto_pad, pads, x, **more):
    """For settings with auto_pad that ONNX Runtime refuses: it gets plain pads instead."""
    kind, takes, gives, settings = node
    want = check([(kind, takes, gives, {**settings, "pads": pads})], x, **more)
    got = ours([(kind, takes, gives, {**settings, "auto_pad": auto_pad})], x, **more)
    np.testing.assert_array_equal(got, want)


def test_plain_conv():
    x, w, b = normal(2, 3, 9, 10), normal(4, 3, 3, 3, seed=1), normal(4, seed=2)
    check([("Conv", "x w", "y")], {"x": x}, constants={"w": w})
    check([("Conv", "x w b", "y", {"kernel_shape": [3, 3]})], {"x": x}, constants={"w": w, "b": b})


@pytest.mark.parametrize("image", [(11,), (9, 10), (5, 6, 7)])
@pytest.mark.parametrize("pads", ["none", "uneven", "VALID", "SAME_UPPER", "SAME_LOWER"])
@pytest.mark.parametrize("stride, dilation, group", [(1, 1, 1), (2, 1, 2), (3, 1, 1), (1, 2, 4)])
def test_conv(image, pads, stride, dilation, group):
    n = len(image)
    settings = {"strides": [stride] * n, "dilations": [dilation] * n, "group": group}
    if pads == "uneven":
        settings["pads"] = [1] * n + [2] * n
    elif pads != "none":
        settings["auto_pad"] = pads
    x, w = {"x": normal(2, 4, *image)}, {"w": normal(4, 4 // group, *(2,) * n, seed=1)}
    if pads.startswith("SAME") and dilation > 1:
        del settings["auto_pad"]
        plain = same_pads(pads, image, 2, stride, dilation)
        check_with_pads(("Conv", "x w", "y", settings), pads, plain, x, constants=w)
    else:
        check([("Conv", "x w", "y", settings)], x, constants=w)


POOLS = [("MaxPool", {}), ("AveragePool", {}), ("AveragePool", {"count_include_pad": 1})]


@pytest.mark.parametrize("image", [(11,), (9, 10), (5, 6, 7)])
@pytest.mark.parametrize("pads", ["none", "uneven", "VALID", "SAME_UPPER", "SAME_LOWER"])
@pytest.mark.parametrize("size, stride, ceil", [(2, 1, 0), (3, 2, 0), (3, 2, 1), (2, 3, 1), (3, 3, 1)])
@pytest.mark.parametrize("kind, more", POOLS)
def test_pools(kind, more, image, pads, size, stride, ceil):
    n = len(image)
    x = {"x": normal(2, 3, *image)}
    settings = {"kernel_shape": [size] * n, "strides": [stride] * n, "ceil_mode": ceil, **more}
    if pads == "VALID" and ceil:
        # By ONNX's formula for VALID, rounding up changes nothing. ONNX Runtime adds a place all the same.
        settings["auto_pad"] = pads
        want = check([(kind, "x", "y", {**settings, "ceil_mode": 0})], x, opset=19)
        np.testing.assert_array_equal(ours([(kind, "x", "y", settings)], x, opset=19), want)
        return
    if pads.startswith("SAME") and size < stride:
        plain = {**settings, "ceil_mode": 0}
        check_with_pads((kind, "x", "y", plain), pads, same_pads(pads, image, size, stride), x, opset=19)
        return
    if pads == "uneven":
        settings["pads"] = [0] * n + [1] * n
    elif pads != "none":
        settings["auto_pad"] = pads
    check([(kind, "x", "y", settings)], x, opset=19)


def test_default_stride_of_a_pool_is_1():
    for kind, _ in POOLS:
        assert check([(kind, "x", "y", {"kernel_shape": [2, 2]})], {"x": normal(1, 1, 5, 5)}).shape[2:] == (4, 4)


def test_max_pool_of_negative_numbers_with_padding():
    x = -1 - np.abs(normal(1, 2, 5, 5))
    for pads in ({"pads": [1, 1, 1, 1]}, {"auto_pad": "SAME_LOWER"}):
        y = check([("MaxPool", "x", "y", {"kernel_shape": [3, 3], "strides": [2, 2], **pads})], {"x": x})
        assert y.max() <= -1


@pytest.mark.parametrize("opset", [12, 14, 15])
@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (2, 3, 6), (4, 3)])
def test_batch_normalization(shape, opset):
    numbers = {"s": normal(3), "b": normal(3, seed=1), "m": normal(3, seed=2), "v": np.abs(normal(3, seed=3))}
    node = ("BatchNormalization", "x s b m v", "y", {"epsilon": 1e-3})
    check([node], {"x": normal(*shape, seed=4)}, constants=numbers, opset=opset)


def test_batch_normalization_in_training_raises():
    x = {"x": normal(2, 3, 4)}
    numbers = {"s": normal(3), "b": normal(3), "m": normal(3), "v": np.ones(3, np.float32)}
    on = ("BatchNormalization", "x s b m v", "y", {"training_mode": 1})
    with pytest.raises(UnsupportedOpError, match="BatchNormalization with training"):
        ours([on], x, constants=numbers)
    with pytest.raises(UnsupportedOpError, match="BatchNormalization with training"):
        import_onnx(
            make([("BatchNormalization", "x s b m v", "y m2 v2 m3 v3")], x, constants=numbers, opset=12)
        )(x)


def test_max_pool_positions_raise():
    with pytest.raises(UnsupportedOpError, match="MaxPool with positions"):
        ours([("MaxPool", "x", "y at", {"kernel_shape": [2]})], {"x": normal(1, 1, 4)})


def test_shapes_that_do_not_fit_raise():
    x = {"x": normal(1, 3, 4, 4)}
    with pytest.raises(ShapeError, match=r"Conv: .*\(5, 5\).*\(4, 4\)"):
        ours([("Conv", "x w", "y")], x, constants={"w": normal(2, 3, 5, 5)})
    with pytest.raises(ShapeError, match="Conv: kernel_shape"):
        ours([("Conv", "x w", "y", {"kernel_shape": [2, 2]})], x, constants={"w": normal(2, 3, 3, 3)})
    with pytest.raises(ShapeError, match="MaxPool: pads"):
        ours([("MaxPool", "x", "y", {"kernel_shape": [2, 2], "pads": [1, 1]})], x)


@pytest.fixture
def reordered(monkeypatch):
    """The weights that were put in another order."""
    seen, real = [], windows.channels_last

    def counted(weights, groups):
        seen.append(real(weights, groups))
        return seen[-1]

    monkeypatch.setattr(windows, "channels_last", counted)
    return seen


def test_weights_are_reordered_once(reordered):
    like = (np.float32, ["batch", 3, 8, 8])
    proto = make([("Conv", "x w", "y")], {"x": like}, constants={"w": normal(4, 3, 3, 3)})
    model = import_onnx(proto)
    for batch in (2, 5, 2):
        x = normal(batch, 3, 8, 8, seed=batch)
        same(model(x).values, run_runtime(proto, {"x": x})[0])
    [weights] = reordered
    assert weights.array is not None


def test_computed_weights_are_not_kept(reordered):
    x, shapes = normal(1, 3, 8, 8), {"x": normal(1, 3, 8, 8), "w": normal(4, 3, 3, 3)}
    proto = make([("Conv", "x w", "y")], shapes)
    model = import_onnx(proto)
    for seed in (1, 2):
        inputs = {"x": x, "w": normal(4, 3, 3, 3, seed=seed)}
        same(model(inputs).values, run_runtime(proto, inputs)[0])
    assert len(reordered) == 2


def test_long_models_are_cut_between_operators(monkeypatch):
    """Cut anywhere else, half a convolution would be stored, and shortcuts would be computed again."""
    weights = {f"w{i}": normal(4, 4, 3, 3, seed=i) / 10 for i in range(12)}
    nodes = []
    for i in range(12):
        nodes += [
            ("Conv", f"x{i} w{i}", f"a{i}", {"pads": [1] * 4}),
            ("Relu", f"a{i}", f"b{i}"),
            ("Add", f"b{i} x{i}", f"x{i + 1}"),
        ]
    x = normal(1, 4, 8, 8)
    model = import_onnx(make(nodes, {"x0": x}, ["x12"], weights))
    kernels, real = [], lazy.run_graph

    def counted(g, targets, arrays, device):
        kernels.append(g.kernel_count(targets, device=device))
        return real(g, targets, arrays, device)

    want = model(x).values
    monkeypatch.setattr(lazy, "run_graph", counted)
    np.testing.assert_array_equal(model(x).values, want)
    [whole] = kernels
    kernels.clear()
    monkeypatch.setattr(lazy, "MAX_PENDING", 80)
    same(model(x).values, want)
    assert len(kernels) > 2
    assert sum(kernels) <= whole + 2 * len(kernels)


def test_results_do_not_keep_the_images():
    weights = {"w": normal(4, 3, 3, 3), "c": normal(2)}
    nodes = [("Conv", "x w", "y", {"pads": [1] * 4}), ("Identity", "c", "z"), ("Identity", "x", "same")]
    x = normal(1, 3, 8, 8)
    model = import_onnx(make(nodes, {"x": x}, ["y", "z", "same"], weights))
    for got, want in zip(model(x), (None, weights["c"], x)):
        assert got.node.src == () and got.node.array is not None
        assert got.device is model.device
        if want is not None:
            np.testing.assert_array_equal(got.values, want)


@pytest.mark.parametrize("kind", ["MaxPool", "AveragePool"])
def test_a_pool_window_of_only_padding_raises(kind):
    for pads in ([2, 0, 0, 0], [0, 0, 0, 2]):
        with pytest.raises(ShapeError, match=f"{kind}: .*padding"):
            ours([(kind, "x", "y", {"kernel_shape": [2, 2], "pads": pads})], {"x": normal(1, 1, 4, 4)})
