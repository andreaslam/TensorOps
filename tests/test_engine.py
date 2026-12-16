# test code adapted from https://github.com/karpathy/micrograd/blob/master/test/test_engine.py
"""Small graphs through a context, compared with PyTorch."""

import pytest
import torch

from tensorops.device import TensorOpsDevice
from tensorops.tensor import Tensor, TensorContext


@pytest.fixture(params=[TensorOpsDevice.CPU])  # METAL joins in stage 3.
def device(request):
    return request.param


def test_sanity_check(device):
    with TensorContext(device=device) as context:
        x = Tensor([-4.0], requires_grad=True, weight=True)
        z = 2 * x + 2 + x
        q = z + z * x
        h = z * z
        y = h + q + q * x
        context.forward()
        context.backward()
        x_tensorops, y_tensorops = x, y
    x = torch.Tensor([-4.0]).double()
    x.requires_grad = True
    z = 2 * x + 2 + x
    z.retain_grad()
    q = z + z * x
    q.retain_grad()
    h = z * z
    h.retain_grad()
    y = h + q + q * x
    y.retain_grad()
    y.backward()
    x_pytorch, y_pytorch = x, y
    # forward pass went well
    assert y_tensorops.tolist()[0] == y_pytorch.data.item()
    # backward pass went well
    assert x_tensorops.grads.tolist()[0] == x_pytorch.grad.item()


def test_more_ops(device):
    with TensorContext(device=device) as context:
        a = Tensor([-4.0], requires_grad=True)
        b = Tensor([2.0], requires_grad=True)
        c = a + b
        d = a * b + b**3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d += d * 2 + (b + a)
        d += 3 * d + (b - a)
        e = c - d
        f = e**2
        g = f / 2.0
        g = g + 10.0 / f
        context.forward()
        context.backward()
        a_tensorops, b_tensorops, g_tensorops = a, b, g

    a = torch.Tensor([-4.0]).double()
    b = torch.Tensor([2.0]).double()
    a.requires_grad = True
    b.requires_grad = True
    c = a + b
    d = a * b + b**3
    c = c + c + 1
    c = c + 1 + c + (-a)
    c.retain_grad()
    d = d + d * 2 + (b + a)
    d = d + 3 * d + (b - a)
    d.retain_grad()
    e = c - d
    e.retain_grad()
    f = e**2
    f.retain_grad()
    g = f / 2.0
    g = g + 10.0 / f
    g.retain_grad()
    g.backward()

    a_pytorch, b_pytorch, g_pytorch = a, b, g

    tolerance = 1e-6
    # forward pass went well
    assert abs(g_tensorops.tolist()[0] - g_pytorch.data.item()) < tolerance
    # backward pass went well
    assert abs(a_tensorops.grads.tolist()[0] - a_pytorch.grad.item()) < tolerance
    assert abs(b_tensorops.grads.tolist()[0] - b_pytorch.grad.item()) < tolerance


def test_matmul(device):
    with TensorContext(device=device) as context:
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([[2.0, 0.0], [1.0, 2.0]], requires_grad=True)
        c = a @ b
        context.forward()
        context.backward()
        ac, bc = a.grads.tolist(), b.grads.tolist()
        v = c.tolist()

    a_t = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b_t = torch.tensor([[2.0, 0.0], [1.0, 2.0]], requires_grad=True)
    c_t = a_t @ b_t
    c_t.sum().backward()
    ac_t, bc_t = a_t.grad.tolist(), b_t.grad.tolist()
    v_t = c_t.tolist()

    assert v == v_t, f"{v} != {v_t}"
    assert ac == ac_t, f"{ac} != {ac_t}"
    assert bc == bc_t, f"{bc} != {bc_t}"


def test_log(device):
    with TensorContext(device=device) as context:
        a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = a.log()
        context.forward()
        context.backward()
        g = a.grads.tolist()
        v = b.tolist()

    a_t = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b_t = a_t.log()
    b_t.sum().backward()
    g_t = a_t.grad.tolist()
    v_t = b_t.tolist()

    tol = 1e-5
    for x, y in zip(v, v_t):
        assert abs(x - y) < tol
    for x, y in zip(g, g_t):
        assert abs(x - y) < tol


def test_softmax(device):
    with TensorContext(device=device) as context:
        a = Tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], requires_grad=True)
        b = a.softmax(axis=1)
        context.forward()
        context.backward()
        g = a.grads.tolist()
        v = b.tolist()

    a_t = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], requires_grad=True)
    b_t = torch.softmax(a_t, dim=1)
    b_t.sum().backward()
    g_t = a_t.grad.tolist()
    v_t = b_t.tolist()

    tol = 1e-5
    for row, row_t in zip(v, v_t):
        for x, y in zip(row, row_t):
            assert abs(x - y) < tol
    for row, row_t in zip(g, g_t):
        for x, y in zip(row, row_t):
            assert abs(x - y) < tol
