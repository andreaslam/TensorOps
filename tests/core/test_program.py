"""Whole programs: how many kernels they become, and the switches that control them."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from helpers import layer, needs_metal, run
from tensorops.tensorops_core import Graph


def layer_graph():
    g = Graph()
    y = layer(g, g.buffer([8, 6], "f32"), g.buffer([6, 5], "f32"), g.buffer([5], "f32"))
    return g, y


def test_a_layer_fuses_into_one_kernel():
    g, y = layer_graph()
    assert g.kernel_count([y]) == 1
    # The reduce, the bias, the comparison, the scaling and the choice between them.
    assert g.kernel_count([y], fuse=False) == 5


def test_source_is_c():
    g, y = layer_graph()
    assert "int32_t k0(" in g.source([y])


@needs_metal
def test_source_is_metal():
    g, y = layer_graph()
    assert "kernel void k0(" in g.source([y], device="metal")
    assert g.kernel_count([y], device="metal") == 1
    assert g.kernel_count([y], fuse=False, device="metal") == 5


SCRIPT = """
import numpy as np
from helpers import layer, run_many
from test_program import layer_graph
g, y = layer_graph()
run_many(lambda g, *n: [layer(g, *n)], *[np.ones(s, np.float32) for s in [(8, 6), (6, 5), (5,)]], device="cpu")
print(g.kernel_count([y]))
"""


def run_script(**env):
    here = os.path.dirname(__file__)
    return subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=here, env={**os.environ, **env}, capture_output=True, text=True, check=True
    )


def test_debug_levels():
    quiet = run_script(TENSOROPS_DEBUG="0")
    assert quiet.stderr == ""
    times = run_script(TENSOROPS_DEBUG="1").stderr
    assert "k0" in times and "[8, 5]" in times and "[6]" in times and " ms" in times
    assert "int32_t" not in times
    assert "int32_t k0(" in run_script(TENSOROPS_DEBUG="3").stderr


def test_fusion_can_be_switched_off_from_outside():
    assert run_script().stdout == "1\n"
    assert run_script(TENSOROPS_FUSE="0").stdout == "5\n"


def test_long_chains_on_a_small_stack():
    """Python threads have small stacks, and running out of stack would kill the whole process."""
    results = []

    def work():
        def build(g, x):
            for _ in range(3000):
                x = g.op("Add", [g.op("Mul", [x, x]), x])
            return x

        results.append(run(build, np.zeros(2, np.float32), device="cpu"))

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    np.testing.assert_array_equal(results[0], np.zeros(2, np.float32))


@pytest.mark.parametrize("fuse", [True, False])
def test_same_program_twice_with_new_data(fuse):
    g = Graph()
    x = g.buffer([2], "f32")
    y = g.op("Add", [x, x])
    for value in (1.0, 2.0):
        data = np.full(2, value, np.float32)
        (out,), _ = g.run([y], {x: data.tobytes()}, device="cpu", fuse=fuse)
        np.testing.assert_array_equal(np.frombuffer(out, np.float32), data * 2)


def shuffle(g, x):
    return g.op("Reshape", [g.op("Permute", [x], [1, 0])], [4, 6])


def blur(g, x):
    left = g.op("Pad", [g.op("Shrink", [x], [(1, 24)])], [(0, 1)])
    right = g.op("Pad", [g.op("Shrink", [x], [(0, 23)])], [(1, 0)])
    return g.op("Add", [left, right])


def grow(g, x):
    return g.op("Add", [g.op("Pad", [g.op("Sin", [x])], [(1, 0)]), g.op("Pad", [g.op("Trunc", [x])], [(0, 1)])])


def grow_one_side(g, x):
    return g.op("Add", [g.op("Pad", [g.op(op, [x])], [(1, 0)]) for op in ("Sin", "Trunc")])


STEPS = [(shuffle, [4, 6]), (blur, [24]), (grow, [2]), (grow_one_side, [2])]


@pytest.mark.parametrize("step, shape", STEPS)
def test_repeated_steps_do_not_blow_up_the_code(step, shape):
    def source_size(steps):
        g = Graph()
        x = g.buffer(shape, "f32")
        for _ in range(steps):
            x = step(g, x)
        return len(g.source([x]))

    # Twice the steps should need about twice the code.
    assert source_size(10) < 60_000
    assert source_size(20) < 3 * source_size(10)


@pytest.mark.parametrize("step, shape", STEPS)
def test_repeated_steps_give_the_right_answer(step, shape):
    def build(g, x):
        for _ in range(9):
            x = step(g, x)
        return x

    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    got = run(build, x, device="cpu")
    np.testing.assert_allclose(got, run(build, x, device="interp"), rtol=1e-5, atol=1e-6)
