"""The devices that can run a program."""

import enum
import os

from .tensorops_core import Array, devices


class _Names(enum.EnumMeta):
    def __getattr__(cls, name):
        if name == "OPENCL":
            raise ValueError(OPENCL_REMOVED)
        raise AttributeError(name)


OPENCL_REMOVED = "the OpenCL backend was removed; use TensorOpsDevice.CPU"


class TensorOpsDevice(enum.Enum, metaclass=_Names):
    CPU = "cpu"
    METAL = "metal"
    APPLE = "metal"  # The same device under its old name.

    @classmethod
    def _missing_(cls, value):
        name = str(value).lower()
        if name == "opencl":
            raise ValueError(OPENCL_REMOVED)
        known = {"cpu": cls.CPU, "metal": cls.METAL, "mps": cls.METAL, "apple": cls.METAL}
        if name not in known:
            raise ValueError(f"there is no device called {value!r}; use cpu or metal")
        return known[name]


def default() -> TensorOpsDevice:
    """Where tensors go if nobody says: TENSOROPS_DEVICE if that is set, else the GPU if there is one."""
    return TensorOpsDevice(os.environ.get("TENSOROPS_DEVICE") or devices()[-1])


def usable(device) -> TensorOpsDevice:
    """The device asked for, or the default. Raises if it cannot run anything."""
    device = default() if device is None else TensorOpsDevice(device)
    if device.value not in devices():
        try:
            Array([0], "f32", device.value)
        except RuntimeError as e:  # It knows why.
            raise RuntimeError(f"{device.name} is not available: {e}") from None
    return device


class Device:
    def __init__(self, device: TensorOpsDevice) -> None:
        self.device_name = device
