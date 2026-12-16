"""Models: layers wired once, then fed with new batches."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensorops.lazy import ShapeError
from tensorops.loss import CrossEntropyLoss, MSELoss
from tensorops.model import Layer
from tensorops.optim import SGD
from tensorops.tensor import Tensor, TensorContext, relu
from tensorops.utils.models import FullyConnectedNetwork, SequentialModel, SimpleSequentialModel

X = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
Y = np.eye(2, dtype=np.float32)[[0, 1, 1, 0]]


def two_layers(loss=None, batch_size=4):
    model = SequentialModel(loss or CrossEntropyLoss(), seed=7, batch_size=batch_size)
    model.add_layer(3, 5, relu)
    model.add_layer(5, 2, None)
    return model


def torch_output(model, x=X):
    params = [torch.tensor(np.array(w.values), requires_grad=True) for w in model.weights]
    w1, b1, w2, b2 = params
    return torch.relu(torch.tensor(x) @ w1 + b1) @ w2 + b2, params


def test_output_matches_pytorch():
    model = two_layers()
    for x in (X, X * 2):
        np.testing.assert_allclose(
            model(Tensor(x)).values, torch_output(model, x)[0].detach().numpy(), rtol=1e-5, atol=1e-6
        )


def test_output_follows_a_change_to_the_input_itself():
    model = two_layers()
    inputs = model.model_input_layer.layer_input_tensors
    inputs.values = X
    np.testing.assert_allclose(
        model(inputs).values, torch_output(model)[0].detach().numpy(), rtol=1e-5, atol=1e-6
    )


def test_starting_weights_have_not_changed():
    model = SequentialModel(MSELoss(), seed=7)
    with model.context:
        layer = model.add_layer(3, 2, None)
    # The first six numbers of random.seed(7), between -sqrt(6/3) and sqrt(6/3), as before.
    expected = [[-0.49827619, -0.98754767], [0.42690716, -1.2093328], [0.10148963, -0.37988911]]
    np.testing.assert_allclose(layer.output_weights.values, expected, rtol=1e-6)
    assert layer.output_bias.tolist() == [[0, 0]]
    assert not layer.output_weights.is_op and layer.output_weights.weight
    assert model.get_weights() == model.weights == [layer.output_weights, layer.output_bias]


@pytest.mark.parametrize("target", [Y, Y.argmax(1)])
def test_loss_and_gradients_match_pytorch(target):
    model = two_layers()
    loss = model.calculate_loss(model(Tensor(X)), Tensor(target))
    model.backward()
    out, params = torch_output(model)
    want = F.cross_entropy(out, torch.tensor(target))
    want.backward()
    assert loss is model.loss and loss.item() == pytest.approx(want.item(), rel=1e-5)
    for w, p in zip(model.weights, params):
        np.testing.assert_allclose(w.grads.values, p.grad.numpy(), rtol=1e-4, atol=1e-6)


def test_loss_is_wired_once():
    model = two_layers()
    first = model.calculate_loss(model(Tensor(X)), Tensor(Y))
    ops, value = len(model), first.item()
    second = model.calculate_loss(model(Tensor(X * 3)), Tensor(1 - Y))
    assert second is first and len(model) == ops and second.item() != value


def test_loss_of_some_other_output():
    model = two_layers()
    other = Tensor(np.ones((4, 2)))
    ops = len(model)
    loss = model.calculate_loss(other, Tensor(Y))
    assert loss.item() == pytest.approx(np.log(2)) and len(model) == ops


def test_eval_and_train():
    model = two_layers()
    model.calculate_loss(model(Tensor(X)), Tensor(Y))
    model.backward()
    model.eval()
    model.context.forward()
    model.backward()
    assert all(w.grads is None for w in model.weights)
    model.train()
    model.backward()
    assert all(w.grads is not None for w in model.weights)


def test_zero_grad_clears_weights():
    model = two_layers()
    model.calculate_loss(model(Tensor(X)), Tensor(Y))
    model.backward()
    model.zero_grad()
    assert all(t.grads is None for t in [*model.weights, *model.context.ops])


def test_training_lowers_the_loss():
    model = two_layers()
    optim = SGD(model.get_weights(), lr=0.5)
    losses = []
    for _ in range(50):
        losses.append(model.calculate_loss(model(Tensor(X)), Tensor(Y)).item())
        model.backward(device_optim=optim)
    assert losses[-1] < losses[0] / 3


def test_save_and_load(tmp_path):
    model = two_layers()
    before = model(Tensor(X)).tolist()
    model.calculate_loss(model(Tensor(X)), Tensor(Y))
    model.save(tmp_path / "model.pkl")
    again = SequentialModel.load(tmp_path / "model.pkl")
    assert again(Tensor(X)).tolist() == before
    for m in (model, again):
        optim = SGD(m.get_weights(), lr=0.1)
        for _ in range(3):
            m.calculate_loss(m(Tensor(X)), Tensor(Y))
            m.backward(device_optim=optim)
    assert again(Tensor(X)).tolist() == model(Tensor(X)).tolist() != before


def test_wrong_shapes_name_both():
    model = two_layers()
    with pytest.raises(ShapeError, match=r"\(4, 3\).*\(5, 3\)"):
        model(Tensor(np.zeros((5, 3))))
    model.calculate_loss(model(Tensor(X)), Tensor(Y))
    with pytest.raises(ShapeError, match=r"\(4, 2\).*\(4,\)"):
        model.calculate_loss(model(Tensor(X)), Tensor([0, 1, 1, 0]))
    with pytest.raises(AssertionError, match="Layer shapes invalid"):
        model.add_layer(3, 2, None)


def test_fully_connected_network():
    model = FullyConnectedNetwork(MSELoss(), 3, 1, 8, 2, relu, None, seed=1, batch_size=4)
    assert len(model.model_layers) == 3
    out = model(Tensor(X), execute=True)
    loss = model.calculate_loss(out, Tensor(Y))
    np.testing.assert_allclose(loss.values, (out.values - Y) ** 2, rtol=1e-6)
    model.backward()
    assert all(w.grads is not None for w in model.weights)


def test_simple_sequential_model():
    model = SimpleSequentialModel(MSELoss(), relu)
    assert "no weights" in repr(model)
    assert model(Tensor(-2.0)).item() == 0
    out = model(Tensor(3.0))
    assert out.item() == 3
    assert model.calculate_loss(out, Tensor(5.0)).item() == 4
    assert SimpleSequentialModel(MSELoss())(Tensor(3.0)).item() == 3


def test_simple_sequential_model_with_layers():
    model = SimpleSequentialModel(MSELoss())
    model.add_layer(1, 1, None)
    model.weights[0].values = [2.0]
    model.weights[1].values = [1.0]
    out = model(Tensor([[3.0]]))
    assert out.item() == 7
    assert model.calculate_loss(out, Tensor([[5.0]])).item() == 4


def test_a_layer_on_its_own():
    layer = Layer(TensorContext(), 2, 1, None, output_weights=Tensor([[1.0], [2.0]]), output_bias=Tensor([[0.5]]))
    assert layer(Tensor([[3.0, 4.0]])).item() == 11.5
    assert "num_input_tensors" in repr(layer)
    with pytest.raises(ShapeError, match=r"\(2, 1\).*\(1, 2\)"):
        Layer(TensorContext(), 2, 1, None, output_weights=Tensor([[1.0, 2.0]]))


def test_the_result_of_an_operator_cannot_be_frozen():
    with pytest.raises(TypeError, match="Add"):
        (Tensor([1.0]) + 1).requires_grad = False
