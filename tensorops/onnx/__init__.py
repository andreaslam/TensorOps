"""Saves models as ONNX files, and loads them.

ONNX is a common file format for neural networks: a list of named operators with their constants. Each
operator we know is a small function in `math_ops`, `shape_ops`, `reduce_ops` or `window_ops`, which builds
it from the primitives of the compiler. Many others are defined by ONNX itself in terms of simpler ones, and `expand`
replaces them by that definition. Whatever is left raises an error with its name.
"""

from .registry import UnsupportedOpError

__all__ = ["OnnxModel", "UnsupportedOpError", "export_onnx", "import_onnx"]


def __getattr__(name):
    # Loaded when first used, so that `import tensorops.onnx` works without the onnx package.
    if name == "export_onnx":
        from .exporter import export_onnx

        return export_onnx
    if name in ("OnnxModel", "import_onnx"):
        from . import importer

        return getattr(importer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
