"""What each speed-up gives: a Markdown table, with every switch off, then each on alone, then all of them.

Every number comes from a fresh process, because the switches are read once per process. Each result is
checked against the run with everything off, to 1e-4. Run it with:

    .venv/bin/python benchmarks/speedups.py
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "examples" / "tensorops")]

SWITCHES = {"split": "TENSOROPS_SPLIT", "matrix units": "TENSOROPS_TENSOR_OPS", "reuse": "TENSOROPS_REUSE"}
SETTINGS = {
    "all off": [],
    **{f"{name} only": [name] for name in SWITCHES},
    "all on": list(SWITCHES),
}
ROWS = {
    "CNN step, Metal (ms)": ("cnn", "metal"),
    "CNN step, CPU (ms)": ("cnn", "cpu"),
    "MLP step, Metal (ms)": ("mlp", "metal"),
    "ResNet-50, Metal (ms per image)": ("resnet50-v1-12", "metal"),
    "ResNet-50, CPU (ms per image)": ("resnet50-v1-12", "cpu"),
    "MobileNetV2, Metal (ms per image)": ("mobilenetv2-12", "metal"),
    "MobileNetV2, CPU (ms per image)": ("mobilenetv2-12", "cpu"),
    "CNN step, Metal memory (MB)": ("cnn memory", "metal"),
    "ResNet-50, Metal memory (MB)": ("resnet50-v1-12 memory", "metal"),
}


def memory_of_calls():
    """Counts the device memory of every call to the core, into the returned list."""
    from tensorops import lazy

    used, real = [], lazy.run_graph

    def run_graph(g, targets, arrays, device):
        used.append(g.memory_bytes(targets, device=device))
        return real(g, targets, arrays, device)

    lazy.run_graph = run_graph
    return used


def cnn(device, memory=False):
    """The median of 50 training steps after 5 to warm up, and the losses to check."""
    import mnist_cnn
    from tensorops import rng as tensor_rng
    from tensorops.optim import Adadelta

    used = memory_of_calls() if memory else []
    tensor_rng.seed(1)  # The same dropout in every process.
    model = mnist_cnn.CNN(seed=1, device=device)
    optim = Adadelta(model.weights, lr=1.0)
    rng = np.random.default_rng(0)
    images = rng.normal(size=(64 * 56, 1, 28, 28)).astype(np.float32)
    labels = rng.integers(0, 10, 64 * 56)
    times, losses, start = [], [], time.perf_counter()
    for _, _, loss in mnist_cnn.train(model, optim, images, labels, 1, rng):
        losses.append(loss.item())
        times.append(1000 * (time.perf_counter() - start))
        if memory and len(losses) == 6:
            # The memory of one step, once it no longer compiles anything.
            return sum(used) / 1e6, losses
        used.clear()
        start = time.perf_counter()
    return statistics.median(times[5:]), losses[:10]


def mlp(device):
    import mnist_step

    losses, seconds = zip(*mnist_step.train(55, device))
    return 1000 * statistics.median(seconds[5:]), list(losses[:10])


def model(name, device, memory=False):
    import zoo
    from tensorops.onnx import import_onnx

    used = memory_of_calls() if memory else []
    net = import_onnx(str(zoo.fetch(name)), device=device)
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    out, _, typical = zoo.timed(lambda: net(x).values)
    if memory:
        used.clear()
        net(x).values
        return sum(used) / 1e6, out.ravel()[:100].tolist()
    return typical, out.ravel()[:100].tolist()


def measure(what, device):
    """One number, and what it computed, to check against the others."""
    if what == "cnn":
        return cnn(device)
    if what == "cnn memory":
        return cnn(device, memory=True)
    if what == "mlp":
        return mlp(device)
    name, *memory = what.split()
    return model(name, device, memory=bool(memory))


def in_new_process(what, device, on):
    env = {**os.environ, **{var: "1" if name in on else "0" for name, var in SWITCHES.items()}}
    code = f"import speedups, json; print(json.dumps(speedups.measure({what!r}, {device!r})))"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT / "benchmarks", env=env, capture_output=True, text=True
    )
    if done.returncode != 0:
        raise RuntimeError(f"{what} on {device} with {on} failed:\n{done.stderr}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=SETTINGS, action="append", help="measure only these columns")
    settings = {name: on for name, on in SETTINGS.items() if name in (parser.parse_args().only or SETTINGS)}
    print("| | " + " | ".join(settings) + " |")
    print("|---" * (len(settings) + 1) + "|")
    failures = []
    for row, (what, device) in ROWS.items():
        cells = []
        # Every column is checked against everything off, measured even when it is not shown.
        first = None if "all off" in settings else np.array(in_new_process(what, device, [])[1])
        for setting, on in settings.items():
            value, check = in_new_process(what, device, on)
            first = first if first is not None else np.array(check)
            if not np.allclose(check, first, rtol=1e-4, atol=1e-4 * np.abs(first).max()):
                failures.append(f"{row}, {setting}")
            cells.append(f"{value:.1f}" if value >= 10 else f"{value:.2f}")
        print(f"| {row} | " + " | ".join(cells) + " |", flush=True)
    if failures:
        print("\nDiffers from everything off:", *failures, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
