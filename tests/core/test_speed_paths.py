"""Everything that exists only for speed must still give the right answers."""

import json
import os
import re
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from helpers import (
    ARRAY_DEVICES,
    DEVICES,
    full,
    in_new_process,
    layer,
    matmul,
    needs_metal,
    run,
    run_many,
    skip_without_gpu,
)
from tensorops.tensorops_core import Graph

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
    assert "k0: matmul2d 300x100x200, groups 4x5x1" in text
    assert re.search(r"k0: .* ms, [\d.]+ GFLOP/s", text)
    text = in_new_process(code, TENSOROPS_DEBUG="2", TENSOROPS_TENSOR_OPS="0", errors=True)
    assert "k0: threads 100x300x1, team 1" in text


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


def matmul_any(g, a, b):
    """a @ b for matrices or batches of them, built from primitives."""
    sa, sb = g.shape(a), g.shape(b)
    *batch, rows, inner = sa
    cols = sb[-1]
    n = len(batch)
    a = g.op("Expand", [g.op("Reshape", [a], [*batch, rows, 1, inner])], [*batch, rows, cols, inner])
    b = g.op("Permute", [b], [*range(n), n + 1, n])
    b = g.op("Expand", [g.op("Reshape", [b], [*batch, 1, cols, inner])], [*batch, rows, cols, inner])
    total = g.op("ReduceSum", [g.op("Mul", [a, b])], [n + 2])
    return g.op("Reshape", [total], [*batch, rows, cols])


def spread_array(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


@needs_metal
@pytest.mark.parametrize(
    "left,right",
    [((1, 33), (33, 65)), ((100, 300), (300, 70)), ((3, 5, 40, 48), (3, 5, 48, 64)), ((64, 96), (96, 48))],
)
def test_matmul_shapes(left, right):
    a, b = spread_array(*left), spread_array(*right, seed=1)
    got = run(matmul_any, a, b, device="metal")
    want = np.matmul(a.astype(np.float64), b.astype(np.float64))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@needs_metal
def test_matmul_tail_and_layout():
    x, w, bias = spread_array(100, 64), spread_array(64, 80, seed=1), spread_array(80, seed=2)

    def tail(g, x, w, bias):
        y = matmul_any(g, x, w)
        y = g.op("Add", [y, g.op("Expand", [g.op("Reshape", [bias], [1, 80])], [100, 80])])
        y = g.op("Where", [g.op("Lt", [full(g, 0.0, "f32", [100, 80]), y]), y, full(g, 0.0, "f32", [100, 80])])
        turned = g.op("Permute", [y], [1, 0])
        return [turned, g.op("ReduceSum", [turned], [0])]

    turned, total = run_many(tail, x, w, bias, device="metal")
    want = np.maximum(x.astype(np.float64) @ w + bias, 0).T
    np.testing.assert_allclose(turned, want, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(total, want.sum(0, keepdims=True), rtol=1e-4, atol=1e-3)


MATMUL_SOURCE = """
g = Graph()
a, b = g.buffer([256, 256], "f32"), g.buffer([256, 256], "f32")
print("matmul2d" in g.source([matmul(g, a, b)], device="metal"))
"""


@needs_metal
def test_matmuls_run_on_the_matrix_units():
    assert in_new_process("from tensorops.tensorops_core import Graph\n" + MATMUL_SOURCE).strip() == "True"


@needs_metal
def test_matmul_without_tensor_ops():
    code = "from tensorops.tensorops_core import Graph\n" + MATMUL_SOURCE
    assert in_new_process(code, TENSOROPS_TENSOR_OPS="0").strip() == "False"
    check = """
    rng = np.random.default_rng(0)
    a = rng.standard_normal((100, 300)).astype(np.float32)
    b = rng.standard_normal((300, 70)).astype(np.float32)
    print(run(matmul, a, b, device="metal").ravel().tolist())
    """
    with_units = np.array(eval(in_new_process(check)))
    without = np.array(eval(in_new_process(check, TENSOROPS_TENSOR_OPS="0")))
    np.testing.assert_allclose(with_units, without, rtol=1e-4, atol=1e-4)


@needs_metal
def test_matmul_whose_sum_is_cut_in_pieces():
    """Like a convolution's weight gradient: the sum runs over images and places, which no single step can walk
    in both operands, so the matrix units add up one image at a time."""
    x, dy = spread_array(4, 64, 48), spread_array(4, 40, 64, seed=1)

    def gradient(g, x, dy):
        x = g.op("Expand", [g.op("Reshape", [x], [4, 64, 48, 1])], [4, 64, 48, 40])
        dy = g.op("Permute", [dy], [0, 2, 1])
        dy = g.op("Expand", [g.op("Reshape", [dy], [4, 64, 1, 40])], [4, 64, 48, 40])
        total = g.op("ReduceSum", [g.op("Mul", [x, dy])], [0, 1])
        return g.op("Reshape", [total], [48, 40])

    want = np.einsum("bpc,bop->co", x.astype(np.float64), dy)
    np.testing.assert_allclose(run(gradient, x, dy, device="metal"), want, rtol=1e-4, atol=1e-4)


def eight_layers(g, x, *weights):
    for w in weights:
        y = matmul(g, x, w)
        x = g.op("Where", [g.op("Lt", [full(g, 0.0, "f32", [256, 256]), y]), y, full(g, 0.0, "f32", [256, 256])])
    return x


@pytest.mark.parametrize("device", skip_without_gpu(["cpu", "metal"]))
def test_reuse_needs_less_memory(monkeypatch, device):
    arrays = [spread_array(256, 256, seed=i) * 0.1 for i in range(9)]
    g = Graph()
    nodes = [g.buffer([256, 256], "f32") for _ in arrays]
    y = eight_layers(g, *nodes)
    shared = g.memory_bytes([y], device=device)
    monkeypatch.setenv("TENSOROPS_REUSE", "0")
    alone = g.memory_bytes([y], device=device)
    # 9 inputs and the result each keep their memory. The 7 layers in between take turns in 2.
    assert shared <= alone - 5 * 256 * 256 * 4, (shared, alone)
    without = run(eight_layers, *arrays, device=device)
    monkeypatch.delenv("TENSOROPS_REUSE")
    np.testing.assert_array_equal(run(eight_layers, *arrays, device=device), without)


@pytest.mark.parametrize("device", skip_without_gpu(["cpu", "metal"]))
def test_reuse_keeps_training_identical(device):
    """15 steps of the MNIST network, whose losses must not change in the last bit."""
    example = Path(__file__).parents[2] / "examples" / "tensorops" / "mnist_cnn.py"
    command = [sys.executable, str(example), "--smoke", "--device", device]

    def losses(**env):
        done = subprocess.run(command, env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.strip().splitlines()[-1])["losses"]

    assert losses() == losses(TENSOROPS_REUSE="0")


@needs_metal
@pytest.mark.parametrize("steps", [(-1, 1), (1, -1)], ids=["rows backwards", "columns backwards"])
def test_matmul_of_a_reversed_matrix(steps):
    """A negative step, as an ONNX Slice gives, must not reach the matrix units with a negative stride."""
    x, w = spread_array(64, 96), spread_array(96, 48, seed=1)
    got = run(lambda g, x, w: matmul(g, g.op("Stride", [x], list(steps)), w), x, w, device="metal")
    want = x[:: steps[0], :: steps[1]].astype(np.float64) @ w
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@needs_metal
def test_matmul_over_overlapping_rows():
    """Row i of the left matrix starts one number after row i - 1, so rows overlap in memory."""
    data, w = spread_array(64 + 96), spread_array(96, 48, seed=1)

    def build(g, data, w):
        # Rows of 96 starting at 0, 1, 2...: repeat the data, then cut rows 1 longer than the data.
        copies = g.op("Expand", [g.op("Reshape", [data], [1, 160])], [64, 160])
        flat = g.op("Reshape", [copies], [64 * 160])
        rows = g.op("Reshape", [g.op("Shrink", [flat], [(0, 64 * 161 - 161)])], [63, 161])
        rows = g.op("Shrink", [rows], [(0, 63), (0, 96)])
        return matmul(g, rows, w)

    want = np.stack([data[i : i + 96] for i in range(63)]).astype(np.float64) @ w
    np.testing.assert_allclose(run(build, data, w, device="metal"), want, rtol=1e-4, atol=1e-4)
