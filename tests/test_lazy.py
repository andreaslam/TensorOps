"""Nodes: working out shapes, running only what is needed, and gradients in any reading order."""

import resource
import time

import numpy as np
import pytest
from gpu import DEVICES, needs_metal
from tensorops.tensorops_core import Graph, compile_count

from tensorops import lazy
from tensorops.lazy import Gradients, ShapeError, apply, const, data, read, realise


def f32(*values):
    return np.array(values, np.float32)


def total(x):
    axes = tuple(range(len(x.shape)))
    return apply("Reshape", apply("ReduceSum", x, arg=axes), arg=())


@pytest.fixture
def runs(monkeypatch):
    """Counts programs run."""
    calls = []
    real = lazy.run_graph

    def counted(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(lazy, "run_graph", counted)
    return calls


X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
B = X > 5
I = np.array([[1, 0], [2, 2]], np.int32)


@pytest.mark.parametrize(
    "op, inputs, arg",
    [(op, [X], None) for op in ("Exp", "Log", "Sin", "Sqrt", "Recip", "Trunc", "Detach")]
    + [(op, [X, X], None) for op in ("Add", "Mul", "Max", "Lt", "Ne")]
    + [(op, [I, I], None) for op in ("And", "Or", "Xor")]
    + [(op, [I, I + 1], None) for op in ("IDiv", "Mod")]
    + [(op, [X], (0, 2)) for op in ("ReduceSum", "ReduceMax", "ReduceProd")]
    + [
        ("Where", [B, X, X], None),
        ("Cast", [X], "i64"),
        ("Reshape", [X], (4, 6)),
        ("Expand", [X[:1]], (5, 3, 4)),
        ("Permute", [X], (2, 0, 1)),
        ("Pad", [X], ((1, 0), (0, 2), (1, 1))),
        ("Shrink", [X], ((0, 2), (1, 2), (1, 4))),
        ("Stride", [X], (1, 2, -3)),
        ("Gather", [X, I], 1),
    ],
)
def test_shapes_and_types_agree_with_the_core(op, inputs, arg):
    node = apply(op, *[data(x) for x in inputs], arg=arg)
    g, [target], _ = lazy.build([node])
    assert node.shape == tuple(g.shape(target))
    assert node.dtype == g.dtype(target)
    assert read(node).shape == node.shape


@pytest.mark.parametrize(
    "op, shapes, arg",
    [
        ("Add", [(2,), (3,)], None),
        ("Reshape", [(2, 3)], (4,)),
        ("Expand", [(2, 3)], (4, 3)),
        ("Permute", [(2, 3)], (0, 0)),
        ("ReduceSum", [(2, 3)], (2,)),
    ],
)
def test_bad_shapes_name_the_op(op, shapes, arg):
    with pytest.raises(ShapeError, match=op):
        apply(op, *[data(np.zeros(s, np.float32)) for s in shapes], arg=arg)


@pytest.mark.parametrize("read_loss_first", [False, True])
def test_gradient_in_either_order(read_loss_first):
    x = data(f32(3))
    loss = total(apply("Mul", x, x))
    if read_loss_first:
        assert read(loss) == 9
    [grad] = Gradients(loss, [x], []).nodes()
    assert read(grad).tolist() == [6]
    assert read(loss) == 9


def test_gradient_through_a_stored_value_in_the_middle():
    x = data(f32(3))
    squared = apply("Mul", x, x)
    realise([squared])
    [to_x, to_squared] = Gradients(total(apply("Mul", squared, squared)), [x, squared], []).nodes()
    assert read(to_x).tolist() == [108]
    assert read(to_squared).tolist() == [18]


def test_reading_one_gradient_stores_the_whole_pass(runs):
    x, y, z = data(f32(2)), data(f32(3)), data(f32(4))
    product = apply("Mul", apply("Mul", x, y), z)
    loss = total(product)
    grads = Gradients(loss, [x, y, z], [product]).nodes()
    assert read(grads[1]).tolist() == [8]
    assert [read(g).tolist() for g in grads] == [[12], [8], [6]]
    assert read(loss) == 24 and read(product).tolist() == [24]
    assert len(runs) == 1


def test_gradient_of_something_unused_is_zero():
    x, y = data(f32(2)), data(f32(1, 2))
    assert read(Gradients(total(x), [y], []).nodes()[0]).tolist() == [0, 0]


def test_stored_values_are_not_computed_again(runs):
    x = apply("Exp", data(f32(1)))
    read(x)
    read(x)
    y = apply("Add", x, x)
    g, targets, inputs = lazy.build([y])
    assert list(inputs.values()) == [x.array]
    assert len(runs) == 1


def test_same_expression_compiles_once():
    def run(value):
        x = data(f32(value, 1.75))
        return read(apply("Sin", apply("Add", apply("Exp", x), const(0.12345, (2,)))))

    first = run(1)
    before = compile_count()
    assert run(2)[0] != first[0]
    assert compile_count() == before


def loops(runs):
    return [g.kernel_count(targets, device=device) for g, targets, _, device in runs]


def test_in_memory_gets_its_own_loop(runs):
    x = data(X)
    for change in (lambda n: n, lazy.in_memory):
        around = change(apply("Pad", x, arg=((0, 0), (0, 0), (1, 1))))
        wide = apply("Expand", apply("Reshape", around, arg=(2, 3, 6, 1)), arg=(2, 3, 6, 5))
        assert read(total(wide)) == 5 * X.sum()
    assert loops(runs) == [1, 2]


def test_in_memory_passes_gradients(runs):
    x = data(X)
    kept = lazy.in_memory(apply("Mul", x, x))
    loss = total(kept)
    read(loss)
    [grad] = Gradients(loss, [x], []).nodes()
    np.testing.assert_array_equal(read(grad), 2 * X)
    # It is stored again for the gradient, rather than worked out inside another loop.
    y = apply("Exp", lazy.in_memory(apply("Mul", x, x)))
    loss = total(y)
    read(loss)
    [grad] = Gradients(loss, [x], []).nodes()
    read(grad)
    assert len(runs[-1][1]) == 2


def test_in_memory_follows_new_inputs():
    def run(x):
        return read(apply("Sin", lazy.in_memory(apply("Exp", data(x)))))

    run(X)
    before = compile_count()
    np.testing.assert_allclose(run(-X), np.sin(np.exp(-X)), rtol=1e-5)
    assert compile_count() == before


def test_in_memory_of_data_is_free(runs):
    x, two = data(X), const(2.0, (3,))
    assert lazy.in_memory(x) is x
    assert lazy.in_memory(two) is two
    y = apply("Exp", x)
    kept = lazy.in_memory(y)
    realise([y])
    read(apply("Add", kept, kept))
    assert loops(runs) == [1, 1]


def test_long_running_total():
    start = time.perf_counter()
    x = data(f32(1, 2))
    so_far = const(0.0, (2,))
    for _ in range(10_000):
        so_far = apply("Add", so_far, x)
    assert read(so_far).tolist() == [10_000, 20_000]
    assert time.perf_counter() - start < 10


def test_long_graphs_do_not_recurse():
    x = data(f32(1))
    y = x
    for _ in range(lazy.MAX_PENDING - 1):
        y = apply("Add", y, x)
    assert read(Gradients(total(y), [x], []).nodes()[0]).tolist() == [lazy.MAX_PENDING]


def test_scalars_empty_shapes_and_nan():
    assert read(apply("Add", data(np.float32(2)), const(1.5))) == 3.5
    empty = data(np.zeros((0, 3), np.float32))
    assert read(apply("Exp", empty)).shape == (0, 3)
    assert read(total(empty)) == 0
    assert np.isnan(read(apply("Add", data(f32(1)), const(float("nan"), (1,)))))
    assert read(const(2.0, (2, 2))).tolist() == [[2, 2], [2, 2]]


def test_results_and_inputs_cannot_change_behind_our_back():
    values = f32(1, 2)
    x = data(values)
    values[0] = 100
    out = read(x)
    assert out.tolist() == [1, 2]
    with pytest.raises(ValueError):
        out[0] = 5


def test_data_takes_any_layout():
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert read(data(values.T[::2])).tolist() == values.T[::2].tolist()


def test_memory_does_not_grow():
    one = data(np.ones((1024, 1024), np.float32))
    w = data(np.zeros((1024, 1024), np.float32))

    def steps(w, n):
        for _ in range(n):
            new = apply("Add", w, one)
            realise([new])
            w = lazy.stored(new)
        return w

    w = steps(w, 20)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    w = steps(w, 500)
    # Bytes on macOS, KB on Linux; 100 MB is far more than either should grow by.
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - peak
    assert grown < 100 * 2**20
    assert read(w)[0, 0] == 520


@pytest.mark.parametrize("device", DEVICES)
def test_constants_work_on_any_device(device):
    e = apply("Exp", const(1.0, (2,)))
    assert e.device is None
    x = data(f32(1, 2), device)
    for _ in range(2):  # The second time, its value is known, and may be on another device.
        y = apply("Mul", e, x)
        assert y.device == device
        np.testing.assert_allclose(read(y), np.exp(1) * f32(1, 2), rtol=1e-6)
        assert y.array.device == device
        read(e)


@needs_metal
def test_one_program_for_each_device(runs):
    nodes = [apply("Exp", data(f32(1), d)) for d in ("cpu", "metal", "cpu")]
    realise([*nodes, apply("Exp", const(2.0))])
    assert [n.array.device for n in nodes] == ["cpu", "metal", "cpu"]
    assert len(runs) == 2


@needs_metal
def test_an_op_on_two_devices_is_an_error():
    with pytest.raises(ValueError, match="Mul.*CPU.*METAL"):
        apply("Mul", data(f32(1), "metal"), data(f32(1), "cpu"))


@needs_metal
def test_a_detached_constant_in_a_program_on_another_device():
    kept = lazy.detached(apply("Exp", const(1.0, (2,))))
    for device in ("cpu", "metal"):
        np.testing.assert_allclose(read(apply("Mul", kept, data(f32(1, 2), device))), np.exp(1) * f32(1, 2), rtol=1e-6)


def test_reading_a_constant_keeps_it_a_constant(runs):
    """If it became an input, the next program that uses it would be a different, slower one."""
    two = const(2.0, (2,))
    assert read(two).tolist() == [2, 2] and runs == []
    x = data(f32(1, 2))
    g, targets, inputs = lazy.build([apply("Mul", x, two)])
    assert len(inputs) == 1
    assert read(apply("Add", lazy.stored(two), x)).tolist() == [3, 4]
