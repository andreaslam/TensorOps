"""The table of ONNX operators we have, and what each of them is given."""

import numpy as np

from .. import lazy
from ..lazy import Node

OLDEST, NEWEST = 12, 28  # The ONNX versions ("opsets") we can read.
STANDARD = ("", "ai.onnx")  # Both are names for ONNX's own operators.


class UnsupportedOpError(NotImplementedError):
    """A model needs something that TensorOps does not have."""


def onnx():
    try:
        import onnx
    except ImportError as e:
        raise ImportError("ONNX import and export need onnx. Install it with `pip install onnx`.") from e
    return onnx


_operators = {}


def operator(*names, since):
    """Registers a function as these operators, in every version from `since` on. ONNX changes an operator
    by giving it a new version, so a function whose rules changed must look at `call.version`."""

    def register(function):
        for name in names:
            _operators[name] = function, since
        return function

    return register


def version(name, opset):
    """The version of an operator that an opset uses, or None if it has no such operator."""
    try:
        return onnx().defs.get_schema(name, opset).since_version
    except onnx().defs.SchemaError:
        return None


def find(node, opset):
    """Our function for a node, or None."""
    function, since = _operators.get(node.op_type, (None, 0))
    if node.domain not in STANDARD or function is None or (version(node.op_type, opset) or 0) < since:
        return None
    return function


def type_name(elem_type):
    """The core's name for an ONNX type. Raises if it has none."""
    helper, types = onnx().helper, onnx().TensorProto
    numpy_type = None if elem_type == types.UNDEFINED else helper.tensor_dtype_to_np_dtype(elem_type)
    name = types.DataType.Name(elem_type).lower()
    # ONNX Runtime and ONNX use NumPy's float32 for some types that NumPy does not have.
    if numpy_type not in lazy.TYPE_NAMES or helper.np_dtype_to_tensor_dtype(numpy_type) != elem_type:
        raise UnsupportedOpError(f"the type {name}")
    return lazy.TYPE_NAMES[numpy_type]


class Call:
    """One node of the model: its settings, and what its function may need to know."""

    def __init__(self, node, opset, device):
        self.op, self.version = node.op_type, version(node.op_type, opset)
        self.outputs = len(node.output)
        self.device = device
        self._kept = ((), None)
        self.attributes = {a.name: onnx().helper.get_attribute_value(a) for a in node.attribute}

    def get(self, name, default=None):
        value = self.attributes.get(name, default)
        return value.decode() if isinstance(value, bytes) else value

    def once(self, make, *nodes):
        """`make(*nodes)`, or what it gave the last time if the nodes are still the same. A node never changes
        its value, and the constants of a model stay the same nodes, so work on those is done only once."""
        before, result = self._kept
        if len(before) != len(nodes) or any(a is not b for a, b in zip(before, nodes)):
            result = make(*nodes)
            self._kept = nodes, result
        return result

    def data(self, values) -> Node:
        """A constant. A single number becomes part of the program."""
        values = np.asarray(values)
        if values.dtype not in lazy.TYPE_NAMES:
            raise UnsupportedOpError(f"the type {values.dtype}")
        if values.size == 1:
            return lazy.const(values.item(), values.shape, lazy.TYPE_NAMES[values.dtype])
        return lazy.data(values, self.device)

    def array(self, tensor) -> np.ndarray:
        """The numbers of a constant in the file."""
        type_name(tensor.data_type)
        return onnx().numpy_helper.to_array(tensor)

    def unsupported(self, what) -> UnsupportedOpError:
        return UnsupportedOpError(f"ONNX import does not support {self.op} with {what}")
