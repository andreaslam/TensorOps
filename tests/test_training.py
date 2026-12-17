"""The MNIST example trains like PyTorch does."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from gpu import DEVICES
from tensorops.tensorops_core import compile_count

from tensorops import lazy
from tensorops.loss import CrossEntropyLoss
from tensorops.optim import AdamW

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "tensorops" / "mnist.py"


def load_example():
    spec = importlib.util.spec_from_file_location("mnist_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("device", DEVICES)
def test_first_ten_losses_match_pytorch(monkeypatch, device):
    mnist = load_example()
    model = mnist.MNISTModel(2, 256, CrossEntropyLoss(), batch_size=1024, device=device)
    mnist.init_model_params(model, seed=42)
    optim = AdamW(model.get_weights(), lr=2e-4, weight_decay=0.01)
    params = [torch.tensor(np.array(w.values), requires_grad=True) for w in model.weights]
    torch_optim = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    assert optim.parameters == model.weights and len(params) == 8

    rng = np.random.default_rng(0)
    images, labels = rng.random((2048, 784), np.float32), rng.integers(0, 10, 2048)
    kernels, real = [], lazy.run_graph

    def counted(g, targets, arrays, where):
        assert where == device
        kernels.append(g.kernel_count(targets, device=device))
        return real(g, targets, arrays, where)

    monkeypatch.setattr(lazy, "run_graph", counted)
    compiled, same_shuffle = [], np.random.default_rng(1)
    training = mnist.train(model, optim, images, labels, 5, np.random.default_rng(1))
    for _, batch, loss in training:
        if batch == 0:
            order = same_shuffle.permutation(2048)
        chosen = order[batch * 1024 :][:1024]
        h = torch.tensor(images[chosen])
        for w, b in zip(params[::2], params[1::2]):
            h = torch.nn.functional.leaky_relu(h @ w + b)
        want = torch.nn.functional.cross_entropy(h, torch.tensor(labels[chosen]))
        torch_optim.zero_grad()
        want.backward()
        torch_optim.step()
        np.testing.assert_allclose(loss.item(), want.item(), rtol=1e-4)
        compiled.append(compile_count())
    assert len(compiled) == 10
    assert compiled[0] == compiled[-1], "a step after the first compiled something"
    assert len(kernels) == 10, "a step is one program"
    assert max(kernels) <= 57


def test_smoke_matches_the_pytorch_example():
    def run(path):
        done = subprocess.run(
            [sys.executable, str(path), "--smoke"],
            capture_output=True,
            text=True,
            env=os.environ | {"PYTHONPATH": str(ROOT)},
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    ours, theirs = run(EXAMPLE), run(ROOT / "examples" / "pytorch" / "mnist.py")
    for name, value in theirs.items():
        np.testing.assert_allclose(ours[name], value, rtol=1e-4, atol=1e-6, err_msg=name)
