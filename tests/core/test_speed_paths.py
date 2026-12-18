"""Everything that exists only for speed must still give the right answers."""

import os
import re
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from helpers import ARRAY_DEVICES, DEVICES, in_new_process, layer, needs_metal, run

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


@pytest.mark.parametrize("device", ARRAY_DEVICES)
def test_several_python_threads_at_once(device):
    rng = np.random.default_rng(0)
    x, w, b = (rng.uniform(-1, 1, s).astype(np.float32) for s in ((256, 100), (100, 128), (128,)))
    want = run(layer, x, w, b, device=device)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run, layer, x, w, b, device=device) for _ in range(200)]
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


@needs_metal
def test_metal_debug_output():
    code = 'run(matmul, np.ones((300, 200), np.float32), np.ones((200, 100), np.float32), device="metal")'
    text = in_new_process(code, TENSOROPS_DEBUG="2", errors=True)
    assert "k0: threads 100x300x1, team 1" in text
    assert re.search(r"k0: .* ms, [\d.]+ GFLOP/s", text)


GATHERED_SUM = """
rng = np.random.default_rng(0)
data = rng.random(1000, dtype=np.float32)
index = rng.integers(0, 1000, 10_000_000).astype(np.int32)
def total(g, d, i):
    return g.op("ReduceSum", [g.op("Gather", [d, i], 0)], [0])
print(run(total, data, index, device="metal")[0], data[index].astype(np.float64).sum())
"""


@needs_metal
def test_a_long_gathered_sum_uses_the_whole_gpu():
    # A sum that reads through Gather cannot use a team, so it used to run on one GPU thread: 10 million
    # values took 1.2 s. Only the kernels are timed, because copying the input in takes longer.
    printed = in_new_process(GATHERED_SUM, errors=True, TENSOROPS_DEBUG="1")
    times = [float(t) for t in re.findall(r", ([0-9.]+) ms,", printed)]
    assert times and max(times) < 20, printed
    got, want = map(float, in_new_process(GATHERED_SUM).split())
    assert got == pytest.approx(want, rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_split_keeps_integers_and_max_exact(device):
    whole = np.arange(1, 2 * 65536 + 1, dtype=np.int32).reshape(2, 65536) % 1000
    got = run(lambda g, x: g.op("ReduceSum", [x], [1]), whole, device=device)
    np.testing.assert_array_equal(got, whole.sum(1, keepdims=True))

    x = np.random.default_rng(1).random((3, 65536), dtype=np.float32)
    x[0, 12345] = np.nan
    x[2] = -np.inf
    got = run(lambda g, x: g.op("ReduceMax", [x], [1]), x, device=device)
    np.testing.assert_array_equal(got, x.max(1, keepdims=True))


SPLIT_CHECK = """
x = np.random.default_rng(2).random((64, 32, 26, 26), dtype=np.float32)
dy = np.random.default_rng(3).random((64, 64, 24, 24), dtype=np.float32)
def weight_gradient(g, x, dy):
    # One window position of a convolution's weight gradient: sum over images and positions.
    x = g.op("Shrink", [x], [(0, 64), (0, 32), (0, 24), (0, 24)])
    x = g.op("Expand", [g.op("Reshape", [x], [64, 1, 32, 24, 24])], [64, 64, 32, 24, 24])
    dy = g.op("Expand", [g.op("Reshape", [dy], [64, 64, 1, 24, 24])], [64, 64, 32, 24, 24])
    return g.op("ReduceSum", [g.op("Mul", [x, dy])], [0, 3, 4])
print(run(weight_gradient, x, dy, device="metal").ravel()[:50].tolist())
"""


@needs_metal
def test_split_matches_unsplit():
    split = np.array(eval(in_new_process(SPLIT_CHECK)))
    whole = np.array(eval(in_new_process(SPLIT_CHECK, TENSOROPS_SPLIT="0")))
    np.testing.assert_allclose(split, whole, rtol=1e-4)
