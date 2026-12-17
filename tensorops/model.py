"""Models and their layers.

A model wires its layers together once, around an input that starts as zeros. To run it on a batch, it puts
the batch into that input and replays the same operators, so every batch uses the same compiled program.
"""

from __future__ import annotations

import math
import pickle
import random
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from .lazy import ShapeError
from .loss import Loss
from .tensor import Dropout, Tensor, TensorContext, _backward, _save


def _give(placeholder: Tensor, new) -> None:
    """Puts new values, from a tensor or an array, into a tensor that a graph is built on."""
    if placeholder._is_now(new):
        return
    if isinstance(new, Tensor):
        placeholder.set(new)
    else:
        placeholder.values = new


class Model(ABC):
    """The base class for a neural network.

    Attributes
    ----------
    loss_criterion: The loss function.
    context: The operators of the network, in order.
    model_layers: All layers. `model_input_layer` and `model_output_layer` are the first and the last.
    weights: The weights and biases of all layers.
    targets: The wanted output for the batch.
    loss: The result of the loss function, or None before there is one.
    seed: Makes the random starting weights the same each time.
    """

    def __init__(
        self,
        loss_criterion: Loss,
        seed: int | None = None,
        *,
        batch_size: int = 1,
        device=None,
    ) -> None:
        self.context = TensorContext(device=device)
        self.loss_criterion = loss_criterion
        self.seed = seed
        self.batch_size = int(batch_size)
        self.model_layers: list[Layer] = []
        self.model_input_layer: Layer | None = None
        self.model_output_layer: Layer | None = None
        self.weights: list[Tensor] = []
        self.targets = Tensor([[0.0]], requires_grad=False, device=self.context.device)
        self.loss: Tensor | None = None
        # The last loss, if it was not for this model's own output but for something made from it.
        self._other_loss: Tensor | None = None

    @abstractmethod
    def forward(self, model_inputs: Tensor) -> Tensor:
        """The output of the network for a batch."""

    @abstractmethod
    def calculate_loss(self, output: Tensor, target: Tensor) -> Tensor:
        """The loss between an output of the network and what it should have been."""

    def add_layer(
        self,
        num_input_tensors: int,
        num_output_tensors: int,
        activation_function: Callable | None,
    ) -> Layer:
        """Adds a layer after the last one."""
        last = self.model_output_layer
        if last is not None:
            assert num_input_tensors == last.num_output_tensors, (
                f"Layer shapes invalid! The last layer has {last.num_output_tensors} outputs, "
                f"but the new one takes {num_input_tensors} inputs"
            )
            inputs = last.layer_output
        else:
            inputs = self._zeros(num_input_tensors)
        layer = Layer(
            self.context,
            num_input_tensors,
            num_output_tensors,
            activation_function,
            seed=self.seed,
            layer_input_tensors=inputs,
        )
        self.model_layers.append(layer)
        self.model_input_layer = self.model_layers[0]
        self.model_output_layer = layer
        self.weights += [layer.output_weights, layer.output_bias]
        self.targets = self._zeros(num_output_tensors)
        return layer

    def _zeros(self, width: int) -> Tensor:
        zeros = np.zeros((self.batch_size, width), np.float32)
        return Tensor(zeros, requires_grad=False, device=self.context.device)

    def eval(self) -> None:
        """Stops training: `backward()` gives the weights no gradients, and dropout does nothing from the
        next run on."""
        self._set_training(False)

    def train(self) -> None:
        self._set_training(True)

    def _set_training(self, training: bool) -> None:
        for weight in self.weights:
            weight.requires_grad = training
        for op in self.context:
            if isinstance(op, Dropout):
                op.training = training

    def backward(self, *, accumulate: bool = False, device_optim=None) -> None:
        """Finds the gradients of the last loss. With an optimiser, also takes one step."""
        if self._other_loss is not None:
            if not accumulate:
                self.zero_grad()
            _backward([self._other_loss], accumulate)
            if device_optim is not None:
                device_optim.step()
        elif self.loss is not None:
            self.context.backward(accumulate=accumulate, device_optim=device_optim)
        else:
            raise RuntimeError(
                f"{type(self).__name__}.backward: there is no loss yet; call calculate_loss first, "
                "or backward() on a loss of your own"
            )

    def zero_grad(self) -> None:
        self.context.zero_grads()

    def get_weights(self) -> list[Tensor]:
        return self.context.weights_enabled()

    def get_gradients(self) -> list[Tensor]:
        """Every tensor that gets a gradient."""
        return self.context.grads_enabled()

    def save(self, path: str) -> None:
        """Saves the model with its weights, but without gradients."""
        _save(self, path)

    @staticmethod
    def load(path: str) -> Any:
        """Only load files you trust: a pickle can run code."""
        with open(path, "rb") as f:
            return pickle.load(f)

    def __len__(self) -> int:
        return len(self.context)

    def __call__(self, input_tensor: Tensor, *, execute: bool = False) -> Tensor:
        """Runs the model. With `execute`, computes the output now and not when it is first read. Later
        runs do not change the result."""
        out = self.forward(input_tensor)._result_now()
        return out.compute() if execute else out

    def __repr__(self) -> str:
        if self.model_layers:
            return f"{type(self).__name__}({self.model_layers})"
        return "[Warning]: no weights initialised yet"


class Layer:
    """A fully connected layer: `activation(inputs @ weights + bias)`.

    Attributes
    ----------
    layer_input_tensors: The input, of shape (batch, num_input_tensors).
    output_weights: Shape (num_input_tensors, num_output_tensors).
    output_bias: Shape (1, num_output_tensors).
    layer_output: The result, of shape (batch, num_output_tensors).
    """

    def __init__(
        self,
        context: TensorContext,
        num_input_tensors: int,
        num_output_tensors: int,
        activation_function: Callable | None,
        seed: int | None = None,
        layer_input_tensors: Tensor | None = None,
        output_weights: Tensor | None = None,
        output_bias: Tensor | None = None,
        device=None,
    ) -> None:
        self.context = context
        self.num_input_tensors = num_input_tensors
        self.num_output_tensors = num_output_tensors
        self.activation_function = activation_function
        self.seed = seed
        device = device or context.device
        if layer_input_tensors is None:
            layer_input_tensors = Tensor([[0.0] * num_input_tensors], requires_grad=False, device=device)
        self.layer_input_tensors = layer_input_tensors
        if seed:
            random.seed(seed)
        shape = (num_input_tensors, num_output_tensors)
        if output_weights is None:
            # He's starting range: outputs neither blow up nor fade away from layer to layer.
            limit = math.sqrt(6 / num_input_tensors)
            numbers = [random.uniform(-limit, limit) for _ in range(shape[0] * shape[1])]
            output_weights = Tensor(np.reshape(numbers, shape), device=device)
        if output_bias is None:
            output_bias = Tensor(np.zeros((1, num_output_tensors)), device=device)
        for name, given, wanted in [
            ("output_weights", output_weights, shape),
            ("output_bias", output_bias, (1, num_output_tensors)),
        ]:
            if given.shape != wanted:
                raise ShapeError(f"Layer: {name} must have shape {wanted}, got {given.shape}")
            given.weight = given.requires_grad = True
        self.output_weights = output_weights
        self.output_bias = output_bias
        with context:
            out = layer_input_tensors @ output_weights + output_bias
            self.layer_output = activation_function(out) if activation_function else out

    def forward(self, forward_inputs: Tensor) -> Tensor:
        """The output for a new input. In a model, the input is already the output of the layer before."""
        if not self.layer_input_tensors._is_now(forward_inputs):
            _give(self.layer_input_tensors, forward_inputs)
            self.context.forward()
        return self.layer_output._result_now()

    def __repr__(self) -> str:
        function = getattr(self.activation_function, "__name__", self.activation_function)
        return (
            f"{type(self).__name__}(num_input_tensors={self.num_input_tensors}, "
            f"num_output_tensors={self.num_output_tensors}, weights={self.output_weights}, "
            f"bias={self.output_bias}, activation_function={function})"
        )

    def __call__(self, forward_inputs: Tensor) -> Tensor:
        return self.forward(forward_inputs)
