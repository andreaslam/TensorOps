"""Optimisers, compared with PyTorch step by step."""

import pickle

import numpy as np
import pytest
import torch
from gpu import needs_metal
from tensorops.tensorops_core import compile_count

from tensorops import lazy
from tensorops.device import TensorOpsDevice, default
from tensorops.optim import SGD, Adadelta, Adam, AdamW, AdamWDevice
from tensorops.tensor import Tensor, TensorContext

START = [
    np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32),
    np.random.default_rng(1).normal(size=(4,)).astype(np.float32),
]
BATCHES = np.random.default_rng(2).normal(size=(6, 5, 3)).astype(np.float32)


def ours(batch, w, b):
    return ((Tensor(batch, requires_grad=False) @ w + b).tanh() ** 2).sum()


def theirs(batch, w, b):
    return ((torch.tensor(batch) @ w + b).tanh() ** 2).sum()


def weights():
    return [Tensor(x, weight=True) for x in START]


def torch_weights():
    return [torch.tensor(x, requires_grad=True) for x in START]


def train(optim, params, batches):
    for batch in batches:
        for p in params:
            p.grads = None
        ours(batch, *params).backward()
        optim.step()


def check(params, torch_params):
    for p, t in zip(params, torch_params):
        np.testing.assert_allclose(p.values, t.detach().numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "ours_class, torch_class, options",
    [(SGD, torch.optim.SGD, o) for o in (
        {},
        {"momentum": 0.9},
        {"momentum": 0.9, "dampening": 0.5},
        {"momentum": 0.9, "nesterov": True},
        {"weight_decay": 0.1},
        {"weight_decay": 0.1, "maximise": True, "momentum": 0.5},
    )]
    + [(a, t, o) for a, t in ((Adam, torch.optim.Adam), (AdamW, torch.optim.AdamW)) for o in (
        {},
        {"weight_decay": 0.1},
        {"amsgrads": True},
        {"maximise": True, "weight_decay": 0.1},
        {"betas": (0.5, 0.6), "eps": 1e-3},
    )]
    + [(Adadelta, torch.optim.Adadelta, o) for o in (
        {},
        {"weight_decay": 0.1, "maximise": True},
        {"rho": 0.5, "eps": 1e-3},
    )],
)
def test_five_steps(ours_class, torch_class, options):
    names = {"maximise": "maximize", "amsgrads": "amsgrad"}
    torch_options = {"weight_decay": 0.0} | {names.get(k, k): v for k, v in options.items()}
    params, torch_params = weights(), torch_weights()
    optim = ours_class(params, lr=0.05, **options)
    torch_optim = torch_class(torch_params, lr=0.05, **torch_options)
    for batch in BATCHES[:5]:
        train(optim, params, [batch])
        torch_optim.zero_grad()
        theirs(batch, *torch_params).backward()
        torch_optim.step()
        check(params, torch_params)
    assert optim.t == 5


@pytest.mark.parametrize("limit", [0.1, 1000])
@pytest.mark.parametrize("how", ["norm", "value"])
def test_clipping(how, limit):
    params, torch_params = weights(), torch_weights()
    optim = SGD(params, lr=0.1, **{f"grad_clip_{how}": limit})
    torch_optim = torch.optim.SGD(torch_params, lr=0.1)
    clip = getattr(torch.nn.utils, f"clip_grad_{how}_")
    train(optim, params, BATCHES[:3])
    for batch in BATCHES[:3]:
        torch_optim.zero_grad()
        theirs(batch, *torch_params).backward()
        clip(torch_params, limit)
        torch_optim.step()
    check(params, torch_params)


@pytest.mark.parametrize("make", [
    lambda p: SGD(p, lr=0.0123, momentum=0.9, dampening=0.3),
    lambda p: AdamW(p, lr=0.0123, weight_decay=0.01),
    lambda p: Adadelta(p, lr=0.0123, weight_decay=0.01),
])
def test_only_the_first_step_compiles(make):
    params = weights()
    optim = make(params)
    train(optim, params, BATCHES[:1])
    before = compile_count()
    train(optim, params, BATCHES[1:3])
    optim.lr = 0.0456
    train(optim, params, BATCHES[3:4])
    assert compile_count() == before


def test_a_new_learning_rate_takes_effect():
    w = Tensor([1.0, 2.0], weight=True)
    optim = SGD([w], lr=0.5)
    w.grads = Tensor([1.0, 1.0])
    optim.step()
    optim.lr = 2
    optim.step()
    assert w.tolist() == [-1.5, -0.5]


def test_reading_after_the_step_gives_the_values_from_before(monkeypatch):
    params, torch_params = weights(), torch_weights()
    with TensorContext() as context:
        x = Tensor(BATCHES[0], requires_grad=False)
        logits = x @ params[0] + params[1]
        hidden = logits.tanh()
        loss = (hidden**2).sum()
    context.backward(device_optim=AdamW(params, lr=0.1))

    torch_logits = torch.tensor(BATCHES[0]) @ torch_params[0] + torch_params[1]
    torch_hidden = torch_logits.tanh()
    torch_hidden.retain_grad()
    torch_loss = (torch_hidden**2).sum()
    torch_loss.backward()

    with monkeypatch.context() as m:
        m.setattr(lazy, "run_graph", None)  # Nothing may run: the step has computed the loss.
        assert loss.item() == pytest.approx(torch_loss.item(), rel=1e-5)
    for p, t in zip(params, torch_params):
        np.testing.assert_allclose(p.grads.values, t.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(logits.values, torch_logits.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(hidden.grads.values, torch_hidden.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_a_step_is_one_program(monkeypatch):
    params, runs, real = weights(), [], lazy.run_graph
    monkeypatch.setattr(lazy, "run_graph", lambda *a: runs.append(a) or real(*a))
    train(AdamW(params, grad_clip_norm=1.0), params, BATCHES[:1])
    assert len(runs) == 1


def test_weights_without_a_gradient_stay():
    used, unused, frozen = (Tensor([1.0, 2.0], weight=True) for _ in range(3))
    optim = AdamW([used, unused, frozen], lr=0.1, weight_decay=0.1)
    (used * frozen).sum().backward()
    frozen.requires_grad = False
    optim.step()
    assert used.tolist() != [1, 2]
    assert unused.tolist() == frozen.tolist() == [1, 2]


def test_a_weight_that_joins_later_starts_fresh():
    """Adam's corrections count the steps of each weight, as in PyTorch."""
    params, torch_params = weights(), torch_weights()
    optim, torch_optim = Adam(params, lr=0.1), torch.optim.Adam(torch_params, lr=0.1)
    for step in range(3):
        for p, t in zip(params, torch_params):
            skip = step == 0 and p is params[1]
            p.grads = None if skip else Tensor(np.full(p.shape, 0.5))
            t.grad = None if skip else torch.full(t.shape, 0.5)
        optim.step()
        torch_optim.step()
    check(params, torch_params)


def test_no_gradients_at_all():
    w = Tensor([1.0], weight=True)
    optim = SGD([w])
    with pytest.raises(RuntimeError, match="backward"):
        optim.step()
    w.requires_grad = False
    optim.step()  # A frozen model has nothing to do, which is fine.
    assert w.item() == 1 and optim.t == 0


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_bad_gradient_changes_nothing(bad):
    params = weights()
    optim = AdamW(params, lr=0.1, grad_clip_norm=1.0, grad_clip_value=0.5)
    train(optim, params, BATCHES[:1])
    before = [x.values.copy() for p in params for x in (p, optim.m[p], optim.v[p])]
    params[0].grads = Tensor(np.ones((3, 4)))
    params[1].grads = Tensor([0.0, bad, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"weight 1 of shape \(4,\)"):
        optim.step()
    after = [x.values for p in params for x in (p, optim.m[p], optim.v[p])]
    assert all((a == b).all() for a, b in zip(before, after))
    assert optim.t == 1
    train(optim, params, BATCHES[1:2])
    assert optim.t == 2


def test_bad_parameters_are_refused():
    w = Tensor([1.0], weight=True)
    with pytest.raises(ValueError, match="twice"):
        SGD([w, w])
    with pytest.raises(TypeError, match="Add"):
        SGD([w + 1])
    w.grads = Tensor([1.0, 2.0])
    with pytest.raises(ValueError, match=r"\(2,\)"):
        SGD([w]).step()


def test_save_and_load(tmp_path):
    params = weights()
    optim = Adam(params, lr=0.1, amsgrads=True)
    train(optim, params, BATCHES[:2])
    optim.save(tmp_path / "optim.pkl")
    again = Adam.load(tmp_path / "optim.pkl")
    train(optim, params, BATCHES[2:4])
    train(again, again.parameters, BATCHES[2:4])
    for a, b in zip(params, again.parameters):
        assert a.tolist() == b.tolist()


def test_pickled_together_they_share_weights():
    params = weights()
    params2, optim = pickle.loads(pickle.dumps((params, SGD(params, lr=0.1))))
    train(optim, params2, BATCHES[:1])
    assert params2[0].tolist() != START[0].tolist()


def other_device():
    return next(d for d in TensorOpsDevice if d is not default())


@needs_metal
@pytest.mark.parametrize("make", [
    lambda p: SGD(p, lr=0.1, momentum=0.9),
    lambda p: Adam(p, lr=0.1, amsgrads=True, grad_clip_norm=1.0),
    lambda p: AdamW(p, lr=0.1, weight_decay=0.1),
])
def test_training_on_the_device_that_is_not_the_default(make):
    trained = []
    for device in (other_device(), default()):
        params = [Tensor(x, weight=True, device=device) for x in START]
        optim = make(params)
        for batch in BATCHES[:3]:
            for p in params:
                p.grads = None
            x = Tensor(batch, requires_grad=False, device=device)
            ((x @ params[0] + params[1]).tanh() ** 2).sum().backward()
            optim.step()
        everything = params + [state[p] for state in optim.state() for p in params]
        assert {t.node.array.device for t in everything} == {device.value}
        trained.append(params)
    for a, b in zip(*trained):
        np.testing.assert_allclose(a.values, b.values, rtol=1e-5, atol=1e-6)


@needs_metal
def test_weights_on_both_devices_train_together():
    params = [Tensor([1.0, 2.0], weight=True, device=d) for d in ("cpu", "metal")]
    optim = Adam(params, lr=0.1)
    for _ in range(2):
        for p in params:
            p.grads = Tensor([1.0, 1.0], device=p.device)
        optim.step()
    assert [p.node.device for p in params] == ["cpu", "metal"]
    np.testing.assert_allclose(params[0].values, params[1].values, rtol=1e-6)


@needs_metal
def test_a_weight_moved_after_a_step_is_an_error():
    w = Tensor([1.0, 2.0], weight=True, device="metal")
    optim = SGD([w], lr=0.5, momentum=0.9)
    w.grads = Tensor([1.0, 1.0], device="metal")
    optim.step()
    before = w.tolist()
    w.to("cpu")
    w.grads = Tensor([1.0, 1.0], device="cpu")
    with pytest.raises(ValueError, match="CPU.*METAL"):
        optim.step()
    assert w.tolist() == before and optim.t == 1


def test_old_name():
    assert AdamWDevice is AdamW
