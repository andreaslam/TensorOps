"""Ready-made models."""

from typing import Callable

from tensorops.loss import Loss
from tensorops.model import Model, _give
from tensorops.tensor import Tensor, TensorContext


class SequentialModel(Model):
    """Runs its layers one after another."""

    @property
    def _input(self) -> Tensor:
        assert self.model_input_layer, f"{type(self).__name__}: add a layer first"
        return self.model_input_layer.layer_input_tensors

    @property
    def _output(self) -> Tensor:
        assert self.model_output_layer, f"{type(self).__name__}: add a layer first"
        return self.model_output_layer.layer_output

    def forward(self, model_inputs: Tensor) -> Tensor:
        _give(self._input, model_inputs)
        self.context.forward()
        return self._output

    def calculate_loss(self, output: Tensor, target: Tensor) -> Tensor:
        """The loss for an output of this model, or for something computed from it. The first call for an
        output adds the loss to the model's operators, and later ones only put in the new target."""
        if not self._output._is_now(output):
            # The model cannot replay what was done to its output, so this loss stands on its own.
            with TensorContext(self.context.device):
                self._other_loss = self.loss_criterion(output, target)
            return self._other_loss
        self._other_loss = None
        if self.loss is None:
            if target.shape != self.targets.shape:  # Class numbers, for example.
                self.targets = Tensor(target.values, requires_grad=False, device=target.device)
            with self.context:
                self.loss = self.loss_criterion(self._output, self.targets)
        _give(self.targets, target)
        # Only the loss depends on the target. The output must stay as it is.
        changed = {self.targets}
        for op in self.context.ops:
            if not changed.isdisjoint(op.parents):
                op.rebuild()
                changed.add(op)
        return self.loss._result_now()


class SimpleSequentialModel(SequentialModel):
    """The smallest model: one number in and, after an optional activation function, one number out. Used
    for demonstrations. If layers are added, it runs those instead."""

    def __init__(self, loss_criterion: Loss, activation_function: Callable | None = None) -> None:
        super().__init__(loss_criterion)
        self.activation_function = activation_function
        self.targets = Tensor(0.0, requires_grad=False)
        self.input_tensor = Tensor(0.0, requires_grad=False)
        with self.context:
            self.output_tensor = (activation_function or _same)(self.input_tensor)

    @property
    def _input(self) -> Tensor:
        return super()._input if self.model_layers else self.input_tensor

    @property
    def _output(self) -> Tensor:
        return super()._output if self.model_layers else self.output_tensor


def _same(x: Tensor) -> Tensor:
    return x * 1


class FullyConnectedNetwork(SequentialModel):
    """An input layer, `num_hidden_layers` hidden layers of the same size, and an output layer."""

    def __init__(
        self,
        loss_criterion: Loss,
        num_inputs: int,
        num_hidden_layers: int,
        num_hidden: int,
        num_outputs: int,
        hidden_layer_activation_function: Callable | None,
        output_layer_activation_function: Callable | None,
        seed=None,
        *,
        batch_size: int = 1,
        device=None,
    ) -> None:
        super().__init__(loss_criterion, seed, batch_size=batch_size, device=device)
        self.add_layer(num_inputs, num_hidden, hidden_layer_activation_function)
        for _ in range(num_hidden_layers):
            self.add_layer(num_hidden, num_hidden, hidden_layer_activation_function)
        self.add_layer(num_hidden, num_outputs, output_layer_activation_function)
