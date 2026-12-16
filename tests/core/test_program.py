"""Whole programs: how many kernels they become, and the switches that control them."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from helpers import layer, run
from tensorops_core import Graph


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
