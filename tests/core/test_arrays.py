"""Arrays that stay on the device between runs."""

import gc
import threading
import time

import numpy as np
import pytest
from helpers import NUMPY_TYPES, full, layer
from tensorops.tensorops_core import Array, Graph


def array(values, dtype="f32"):
    values = np.asarray(values, NUMPY_TYPES[dtype])
    a = Array(list(values.shape), dtype)
    a.write(values)
    return a


def numpy(a):
    return np.frombuffer(a.read(), NUMPY_TYPES[a.dtype]).reshape(a.shape)


@pytest.mark.parametrize("dtype", NUMPY_TYPES)
@pytest.mark.parametrize("shape", [(), (3,), (2, 0, 3), (4, 5)])
def test_write_then_read(shape, dtype):
    values = np.arange(np.prod(shape, dtype=int)).reshape(shape).astype(NUMPY_TYPES[dtype])
    a = Array(list(shape), dtype)
    assert (a.shape, a.dtype) == (list(shape), dtype)
    assert not numpy(a).any()
    for data in (values, values.tobytes(), memoryview(values.tobytes())):
        a.write(np.zeros_like(values))
        a.write(data)
        np.testing.assert_array_equal(numpy(a), values)


def test_bools_are_stored_as_0_or_1():
    a = Array([3], "bool")
    a.write(bytes([0, 1, 200]))
    assert a.read() == bytes([0, 1, 1])


@pytest.mark.parametrize(
    "data, message",
    [
        (bytes(20), "needs 24 bytes, got 20"),
        (np.zeros(5, np.float32), "shape"),
        (np.zeros(6, np.int32), "f32"),
        (np.zeros(3, np.float64), "f32"),
        (np.zeros((6, 2), np.float32)[:, 0], "contiguous"),
        (np.zeros((3, 2), np.float32).T, "contiguous"),
        (np.zeros(6, ">f4"), "f32"),
        ([0.0] * 6, "buffer"),
        (np.zeros((3, 2), np.float32), r"shape \[2, 3\].*\[3, 2\]"),
    ],
)
def test_bad_data_is_rejected(data, message):
    a = array([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match=message):
        a.write(data)
    np.testing.assert_array_equal(numpy(a), [[1, 2, 3], [4, 5, 6]])


def add_one():
    g = Graph()
    a = g.buffer([3], "f32")
    return g, a, g.op("Assign", [a, g.op("Add", [a, full(g, 1.0, "f32", [3])])])


def test_an_assign_updates_its_array():
    g, node, assign = add_one()
    a = array([0, 10, 20])
    for _ in range(100):
        (result,) = g.run_arrays([assign], {node: a})
    np.testing.assert_array_equal(numpy(a), [100, 110, 120])
    # An assign gives back the array that it changed.
    np.testing.assert_array_equal(numpy(result), [100, 110, 120])
    a.write(np.float32([7, 8, 9]))
    np.testing.assert_array_equal(numpy(result), [7, 8, 9])


def test_two_arrays_can_swap():
    g = Graph()
    a, b = g.buffer([2], "f32"), g.buffer([2], "f32")
    targets = [g.op("Assign", [a, b]), g.op("Assign", [b, a])]
    x, y = array([1, 2]), array([3, 4])
    for want_x, want_y in [([3, 4], [1, 2]), ([1, 2], [3, 4])]:
        g.run_arrays(targets, {a: x, b: y})
        np.testing.assert_array_equal(numpy(x), want_x)
        np.testing.assert_array_equal(numpy(y), want_y)


def test_one_value_for_several_assigns_and_targets():
    g = Graph()
    a, b = g.buffer([3], "f32"), g.buffer([3], "f32")
    total = g.op("Add", [a, b])
    targets = [total, g.op("Assign", [a, total]), g.op("Assign", [b, total]), total]
    x, y = array([1, 2, 3]), array([10, 20, 30])
    first, _, _, last = g.run_arrays(targets, {a: x, b: y})
    for result in (x, y, first, last):
        np.testing.assert_array_equal(numpy(result), [11, 22, 33])
    # None of them share memory.
    x.write(np.zeros(3, np.float32))
    first.write(np.ones(3, np.float32))
    np.testing.assert_array_equal(numpy(y), [11, 22, 33])
    np.testing.assert_array_equal(numpy(last), [11, 22, 33])


def test_earlier_results_do_not_change():
    g = Graph()
    a = g.buffer([4], "f32")
    double = g.op("Add", [a, a])
    results = [g.run_arrays([double], {a: array([n] * 4)})[0] for n in range(20)]
    for n, result in enumerate(results):
        np.testing.assert_array_equal(numpy(result), [2 * n] * 4)


def test_a_failed_run_changes_nothing():
    g = Graph()
    a, index = g.buffer([3], "f32"), g.buffer([3], "i32")
    doubled = g.op("Assign", [a, g.op("Add", [a, a])])
    picked = g.op("Gather", [a, index], 0)
    x = array([1, 2, 3])
    with pytest.raises(RuntimeError, match="out of range"):
        g.run_arrays([doubled, picked], {a: x, index: array([0, 1, 3], "i32")})
    np.testing.assert_array_equal(numpy(x), [1, 2, 3])
    g.run_arrays([doubled, picked], {a: x, index: array([0, 1, 2], "i32")})
    np.testing.assert_array_equal(numpy(x), [2, 4, 6])


def test_bad_bindings():
    g, node, assign = add_one()
    for wrong in (array([1, 2]), array([1, 2, 3], "i32")):
        with pytest.raises(ValueError, match=r"buffer 0 is f32 \[3\]"):
            g.run_arrays([assign], {node: wrong})
    with pytest.raises(ValueError, match="buffer 0 .* was given no data"):
        g.run_arrays([assign], {})
    with pytest.raises(ValueError, match="not a buffer"):
        g.run_arrays([assign], {node: array([1, 2, 3]), assign: array([1, 2, 3])})


def test_one_array_for_two_buffers():
    g = Graph()
    a, b = g.buffer([2], "f32"), g.buffer([2], "f32")
    total = g.op("Add", [a, b])
    x = array([1, 2])
    (result,) = g.run_arrays([total], {a: x, b: x})
    np.testing.assert_array_equal(numpy(result), [2, 4])
    with pytest.raises(ValueError, match="same array"):
        g.run_arrays([g.op("Assign", [a, total])], {a: x, b: x})
    np.testing.assert_array_equal(numpy(x), [1, 2])


def test_empty_arrays():
    g = Graph()
    a = g.buffer([0, 3], "f32")
    targets = [g.op("Add", [a, a]), g.op("ReduceSum", [a], [0])]
    empty, total = g.run_arrays(targets, {a: Array([0, 3], "f32")})
    assert empty.read() == b""
    np.testing.assert_array_equal(numpy(total), [[0, 0, 0]])


def test_results_outlive_the_graph_and_the_inputs():
    g = Graph()
    nodes = [g.buffer(s, "f32") for s in ([64, 32], [32, 48], [48])]
    rng = np.random.default_rng(0)
    x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((64, 32), (32, 48), (48,)))
    target = layer(g, *nodes)
    (result,) = g.run_arrays([target], dict(zip(nodes, map(array, (x, w, b)))))
    (unfused,) = g.run_arrays([target], dict(zip(nodes, map(array, (x, w, b)))), fuse=False)
    del g
    gc.collect()
    y = x @ w + b
    for r in (result, unfused):
        np.testing.assert_allclose(numpy(r), np.where(y > 0, y, 0.01 * y), rtol=1e-4, atol=1e-6)


def test_a_write_during_a_run_is_not_lost():
    """Adding zero keeps whatever w holds, so the write must survive whether it comes before or after."""
    g = Graph()
    w, x = g.buffer([1], "f32"), g.buffer([40_000_000], "f32")
    total = g.op("ReduceSum", [g.op("Sin", [x])], [0])
    targets = [g.op("Assign", [w, g.op("Add", [w, total])])]
    weights, zeros = array([0]), Array([40_000_000], "f32")
    g.run_arrays(targets, {w: weights, x: zeros})  # Compiles.
    start = time.perf_counter()
    g.run_arrays(targets, {w: weights, x: zeros})
    once = time.perf_counter() - start
    thread = threading.Thread(target=g.run_arrays, args=(targets, {w: weights, x: zeros}))
    thread.start()
    time.sleep(once / 4)
    weights.write(np.float32([7]))
    thread.join()
    np.testing.assert_array_equal(numpy(weights), [7])
