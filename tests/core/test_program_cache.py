"""Programs are compiled once and found again by their graph."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from helpers import full, needs_metal
from tensorops.tensorops_core import Array, Graph, compile_count


def array(values, dtype=np.float32):
    values = np.asarray(values, dtype)
    a = Array(list(values.shape), {"float32": "f32", "int32": "i32"}[values.dtype.name])
    a.write(values)
    return a


def numpy(a, dtype=np.float32):
    return np.frombuffer(a.read(), dtype).reshape(a.shape)


def compiles(f):
    before = compile_count()
    f()
    return compile_count() - before


def run(build, *arrays, **kwargs):
    g = Graph()
    nodes = [g.buffer(a.shape, a.dtype) for a in arrays]
    targets = build(g, *nodes)
    return g.run_arrays(targets, dict(zip(nodes, arrays)), **kwargs)


def scaled(by):
    """x * by + y. `by` makes the program unlike those of other tests."""
    return lambda g, x, y: [g.op("Add", [g.op("Mul", [x, full(g, by, "f32", g.shape(x))]), y])]


def test_the_same_graph_compiles_once():
    x, y = array([1, 2]), array([10, 20])
    assert compiles(lambda: run(scaled(101.0), x, y)) == 1
    assert compiles(lambda: run(scaled(101.0), x, y)) == 0
    # The numbers in the arrays are not part of the program.
    (result,) = run(scaled(101.0), y, x)
    np.testing.assert_array_equal(numpy(result), [1011, 2022])


@needs_metal
def test_both_devices_are_counted():
    x, y = array([1, 2]), array([10, 20])
    assert compiles(lambda: run(scaled(104.0), x, y)) == 1
    for expected in (1, 0):
        assert compiles(lambda: run(scaled(104.0), x.to("metal"), y.to("metal"), device="metal")) == expected


def test_unrelated_nodes_do_not_matter():
    x, y = array([1, 2]), array([10, 20])
    run(scaled(102.0), x, y)
    g = Graph()
    # Every node and buffer gets another number here.
    g.op("Exp", [g.buffer([7], "f32")])
    b, a = g.buffer([2], "f32"), g.buffer([2], "f32")
    ((target,), arrays) = scaled(102.0)(g, b, a), {b: x, a: y}
    assert compiles(lambda: g.run_arrays([target], arrays)) == 0
    np.testing.assert_array_equal(numpy(g.run_arrays([target], arrays)[0]), [112, 224])
    # A message about a buffer uses this graph's number, not that of the graph compiled first.
    with pytest.raises(ValueError, match="buffer 2 .* was given no data"):
        g.run_arrays([target], {b: x})


def test_anything_different_compiles_again():
    x, y = array([1, 2]), array([10, 20])
    run(scaled(103.0), x, y)

    def once(g, x, y):
        (total,) = scaled(103.0)(g, x, y)
        return [total, g.op("Add", [total, total])]

    run(once, x, y)
    changes = {
        "constant": lambda: run(scaled(103.5), x, y),
        "shape": lambda: run(scaled(103.0), array([1, 2, 3]), array([1, 2, 3])),
        "same input twice": lambda: run(lambda g, x, y: scaled(103.0)(g, x, x), x, y),
        "inputs swapped": lambda: run(lambda g, x, y: [g.op("Add", [y, scaled(103.0)(g, x, y)[0]])], x, y),
        "order of targets": lambda: run(lambda g, x, y: once(g, x, y)[::-1], x, y),
        "no fusion": lambda: run(scaled(103.0), x, y, fuse=False),
    }
    assert {name: compiles(f) for name, f in changes.items()} == dict.fromkeys(changes, 1)


def test_types_are_part_of_the_program():
    double = lambda g, x: [g.op("Add", [g.op("Add", [x, x]), x])]  # noqa: E731
    run(double, array([1, 2, 3, 4, 5]))
    (result,) = run(double, array([1, 2, 3, 4, 5], np.int32))
    np.testing.assert_array_equal(numpy(result, np.int32), [3, 6, 9, 12, 15])


def test_negative_zero_is_another_constant():
    product = lambda zero: lambda g, x: [g.op("Mul", [x, full(g, zero, "f32", [2])])]  # noqa: E731
    x = array([1, 2])
    assert not np.signbit(numpy(run(product(0.0), x)[0])).any()
    assert np.signbit(numpy(run(product(-0.0), x)[0])).all()


def test_more_programs_than_the_cache_holds():
    x, y = array([1, 2]), array([10, 20])
    for n in [*range(200, 270), 200]:
        (result,) = run(scaled(float(n)), x, y)
        np.testing.assert_array_equal(numpy(result), [n + 10, 2 * n + 20])
    assert compiles(lambda: run(scaled(200.0), x, y)) == 0
    assert compiles(lambda: run(scaled(201.0), x, y)) == 1


def test_several_python_threads_share_the_cache():
    """Each thread trains its own array while all of them read a shared one."""
    step = array([1, 2, 3])

    def train(_):
        own = array([0, 0, 0])
        for _ in range(100):
            run(lambda g, a, b: [g.op("Assign", [a, g.op("Add", [a, b])])], own, step)
        return numpy(own)

    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(train, range(8), timeout=60):
            np.testing.assert_array_equal(result, [100, 200, 300])
