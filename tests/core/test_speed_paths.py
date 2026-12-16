"""Everything that exists only for speed must still give the right answers."""

import os
import re
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from helpers import DEVICES, layer, run

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
import mnist_step  # noqa: E402


def test_training_step_matches_pytorch():
    torch = pytest.importorskip("torch")
    step = mnist_step.build_step()
    data = mnist_step.starting_data(step)
    weights = [torch.tensor(data[n]).requires_grad_() for n in step.weights]
    x, labels = torch.tensor(data[step.x]), torch.tensor(data[step.y]).argmax(1)
    optimiser = torch.optim.AdamW(
        weights,
        lr=mnist_step.LEARNING_RATE,
        weight_decay=mnist_step.WEIGHT_DECAY,
    )
    for loss, _ in mnist_step.train(3):
        h = x
        for w, b in zip(weights[::2], weights[1::2]):
            h = torch.nn.functional.leaky_relu(h @ w + b, 0.01)
        want = torch.nn.functional.cross_entropy(h, labels)
        optimiser.zero_grad()
        want.backward()
        optimiser.step()
        np.testing.assert_allclose(loss, want.item(), rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cpu-nofuse"])
@pytest.mark.parametrize("width", [1, 3, 10, 16, 17, 250])
def test_layers_that_do_not_fill_a_block(width, device):
    """Outputs are computed 4 rows by 16 columns at a time, and these sizes leave some over."""
    rng = np.random.default_rng(width)
    for batch in (1, 3, 4, 5, 17):
        x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((batch, 20), (20, width), (width,)))
        y = x @ w + b
        want = np.where(y > 0, y, 0.01 * y)
        np.testing.assert_allclose(run(layer, x, w, b, device=device), want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name, reference", [("ReduceSum", np.sum), ("ReduceMax", np.max), ("ReduceProd", np.prod)])
def test_reduces_that_do_not_fill_the_lanes(name, reference, device):
    """Neighbours are added up in 4 separate totals, and these sizes leave some over."""
    for size in range(1, 14):
        x = np.random.default_rng(size).uniform(0.5, 1.5, (5, size)).astype(np.float32)
        got = run(lambda g, x: g.op(name, [x], [1]), x, device=device)
        np.testing.assert_allclose(got, reference(x, axis=1, keepdims=True), rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_a_sum_of_negative_zeros_keeps_its_sign(device):
    x = np.full((5, 11), -0.0, np.float32)
    got = run(lambda g, x: g.op("ReduceSum", [x], [1]), x, device=device)
    assert np.signbit(got).all()


@pytest.mark.parametrize("device", DEVICES)
def test_nan_wins_a_maximum_from_anywhere(device):
    x = np.tile(np.arange(11, dtype=np.float32), (11, 1))
    np.fill_diagonal(x, np.nan)
    assert np.isnan(run(lambda g, x: g.op("ReduceMax", [x], [1]), x, device=device)).all()


def in_new_process(code, errors=False, **env):
    """Runs Python code on its own, because some settings are read once per process.

    Returns what it prints, or what it prints to stderr.
    """
    folder = str(Path(__file__).parent)
    start = f"import sys; sys.path.insert(0, {folder!r})\nimport numpy as np\nfrom helpers import *\n"
    done = subprocess.run(
        [sys.executable, "-c", start + textwrap.dedent(code)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return done.stderr if errors else done.stdout


# Large enough to be shared between threads.
BIG_LAYER = """
rng = np.random.default_rng(0)
x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((515, 130), (130, 259), (259,)))
def big_layer():
    return run(layer, x, w, b, device="cpu")
"""


def test_the_number_of_threads_does_not_change_the_answer():
    code = BIG_LAYER + "import hashlib; print(hashlib.sha256(big_layer().tobytes()).hexdigest())"
    results = {in_new_process(code, TENSOROPS_THREADS=n) for n in ("1", "2", "7", "64")}
    assert len(results) == 1


def test_a_bad_index_on_another_thread_is_reported():
    x = np.arange(1000, dtype=np.float32)
    index = np.arange(400_000, dtype=np.int32) % 1000
    build = lambda g, x, i: g.op("Sqrt", [g.op("Gather", [x, i], 0)])  # noqa: E731
    bad = index.copy()
    bad[-1] = 1000
    with pytest.raises(RuntimeError, match="out of range"):
        run(build, x, bad, device="cpu")
    np.testing.assert_array_equal(run(build, x, index, device="cpu"), np.sqrt(x[index]))


def test_several_python_threads_at_once():
    rng = np.random.default_rng(0)
    x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((256, 100), (100, 128), (128,)))
    want = run(layer, x, w, b, device="cpu")
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run, layer, x, w, b, device="cpu") for _ in range(200)]
        for job in jobs:
            np.testing.assert_array_equal(job.result(timeout=60), want)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_can_run_programs():
    """The threads of the parent do not exist in the child, so the child must not wait for them."""
    code = """
    import os, signal
    want = big_layer()
    child = os.fork()
    if child == 0:
        signal.alarm(10)  # Ends the child if it hangs.
        os._exit(0 if (big_layer() == want).all() else 1)
    assert os.waitpid(child, 0)[1] == 0
    """
    in_new_process(BIG_LAYER + textwrap.dedent(code))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_during_a_run_can_run_programs():
    """The other thread does not exist in the child, so nothing it had locked may stay locked."""
    code = """
    import os, signal, threading, time
    from tensorops.tensorops_core import Array
    want = big_layer()
    g = Graph()
    long = g.buffer([40_000_000], "f32")
    total = g.op("ReduceSum", [g.op("Sin", [long])], [0])
    zeros = Array([40_000_000], "f32")
    def slow():
        g.run_arrays([total], {long: zeros})
    slow()  # Compiles.
    start = time.perf_counter()
    slow()
    once = time.perf_counter() - start
    thread = threading.Thread(target=slow)
    thread.start()
    time.sleep(once / 4)
    child = os.fork()
    if child == 0:
        signal.alarm(10)  # Ends the child if it hangs.
        Array([2], "f32")
        os._exit(0 if (big_layer() == want).all() else 1)
    thread.join()
    slow()
    assert os.waitpid(child, 0)[1] == 0
    """
    in_new_process(BIG_LAYER + textwrap.dedent(code))


def test_debug_output_shows_speed_and_blocks():
    code = """
    x = np.ones((1024, 784), np.float32)
    w = np.ones((784, 256), np.float32)
    run(matmul, x, w, device="cpu")
    """
    plain = in_new_process(code, TENSOROPS_DEBUG="1", TENSOROPS_THREADS="3", errors=True)
    # One multiply and one add for each of 1024 x 784 x 256.
    line = re.search(r"k0: .*, ([\d.]+) ms, ([\d.]+) GFLOP/s, ([\d.]+) GB/s", plain)
    ms, flops, _ = map(float, line.groups())
    assert flops == pytest.approx(2 * 1024 * 784 * 256 / 1e6 / ms, rel=0.1)
    assert "block" not in plain
    detailed = in_new_process(code, TENSOROPS_DEBUG="2", TENSOROPS_THREADS="3", errors=True)
    assert "k0: block 4x16, lanes 1, threads 3" in detailed
