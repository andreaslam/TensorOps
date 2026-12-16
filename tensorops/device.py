"""The devices that can run a program."""

import enum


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
        return {"cpu": cls.CPU, "metal": cls.METAL, "mps": cls.METAL, "apple": cls.METAL}.get(name)


def usable(device):
    """The device asked for, or the default. Raises if it cannot run anything."""
    if device is None:
        return TensorOpsDevice.CPU
    device = TensorOpsDevice(device)
    if device is TensorOpsDevice.METAL:
        raise NotImplementedError("METAL is not available yet, it arrives in stage 3; use CPU")
    return device


class Device:
    def __init__(self, device: TensorOpsDevice) -> None:
        self.device_name = device
