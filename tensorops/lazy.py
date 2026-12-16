"""Remembers calculations as nodes, and runs them only when a value is needed.

A node says "add these two" without holding any numbers. Asking for its value turns every node behind it
into one graph for the compiler core, which fuses the steps and runs them together. That is how a whole
training step, with its gradients and weight updates, becomes one program.

A node never changes, except that its value is filled in once it is known. New data means a new node, so
anything built from the old one still gives the old answer.
"""

import weakref

import numpy as np
from tensorops_core import Array, Graph

# A longer chain of waiting steps is computed as it grows, because compiling time grows with its square.
MAX_PENDING = 1000

NUMPY_TYPES = {
    "f32": np.float32,
    "i32": np.int32,
    "u32": np.uint32,
    "i64": np.int64,
    "bool": np.bool_,
}
TYPE_NAMES = {np.dtype(v): k for k, v in NUMPY_TYPES.items()}

UNARY = {"Exp", "Log", "Sin", "Sqrt", "Recip", "Trunc", "Detach"}
BINARY = {"Add", "Mul", "Max", "IDiv", "Mod", "Lt", "Ne", "And", "Or", "Xor"}
REDUCE = {"ReduceSum", "ReduceMax", "ReduceProd"}


class ShapeError(ValueError, AssertionError):
    """The shapes given to an op do not fit. Also an AssertionError, which this library used to raise."""


class Node:
    """One step. `op` is a primitive of the core, or Data, Const, Grad or Freed."""

    __slots__ = ("op", "src", "arg", "shape", "dtype", "array", "depth", "__weakref__")

    def __init__(self, op, src, arg, shape, dtype, array=None):
        self.op, self.src, self.arg, self.shape, self.dtype = op, src, arg, shape, dtype
        self.array = array
        # How many steps must run one after another before this one.
        self.depth = 1 + max((s.depth for s in src), default=0) if src else 0

    def store(self, array):
        self.array, self.depth = array, 0

    def __repr__(self):
        return f"Node({self.op}, shape={self.shape}, {self.dtype}{', stored' if self.array else ''})"


class Gradients:
    """One backward pass: the gradient of `loss` for each node in `wrt`.

    Reading one of them computes them all, because they share nearly all of their work. The loss and the
    nodes in `keep` are stored at the same time.
    """

    def __init__(self, loss, wrt, keep):
        self.loss, self.wrt, self.keep = loss, tuple(wrt), tuple(keep)
        # Steps that the gradient passes through. They are needed even if their values are known.
        self.through = set()
        useful = set(self.wrt)
        for node in _in_order([loss], lambda n: n.src):
            if node.op == "Freed":
                raise RuntimeError(
                    "this loss was already used by an optimiser step, so its graph is gone; "
                    "call forward() or build the loss again before backward()"
                )
            if not useful.isdisjoint(node.src):
                useful.add(node)
                self.through.add(node)
        # Weak, so that a pass and its nodes do not keep each other alive.
        self._nodes = [lambda: None] * len(self.wrt)

    def nodes(self):
        """The gradients, in the order of `wrt`."""
        nodes = [Node("Grad", (self.loss, w), self, w.shape, w.dtype) for w in self.wrt]
        self._nodes = [weakref.ref(n) for n in nodes]
        return nodes

    def waiting(self):
        return [n for n in (ref() for ref in self._nodes) if n is not None and n.array is None]

    def free(self):
        """Forgets how the loss was computed, keeping its value. Without this, adding up the loss of
        each step would keep every step's batch and weights in memory."""
        for node in (self.loss, *self.keep):
            if node.array is not None and node.src:
                node.op, node.src, node.arg = "Freed", (), None


def _in_order(roots, inputs):
    """Every node that the roots need, inputs first. Uses no recursion, so long graphs are fine."""
    done, order = set(), []
    stack = [(root, False) for root in reversed(roots)]
    while stack:
        node, inputs_done = stack.pop()
        if node in done:
            continue
        if inputs_done:
            done.add(node)
            order.append(node)
        else:
            stack.append((node, True))
            stack.extend((s, False) for s in reversed(inputs(node)) if s not in done)
    return order


# Making nodes


def data(values):
    """A copy of a NumPy array, on the device."""
    values = np.asarray(values)
    if values.dtype not in TYPE_NAMES:
        raise TypeError(f"Data: arrays of {values.dtype} are not supported")
    if values.ndim:  # ascontiguousarray would turn a single number into a list of one.
        values = np.ascontiguousarray(values)
    dtype = TYPE_NAMES[values.dtype]
    array = Array(list(values.shape), dtype)
    array.write(values)
    return Node("Data", (), None, values.shape, dtype, array)


def stored(node):
    """The value of a node that has run, without how it was computed."""
    return Node("Data", (), None, node.shape, node.dtype, node.array)


def const(value, shape=(), dtype="f32"):
    """One number, repeated to fill the shape. It becomes part of the program, so a number that changes
    all the time should be `data` instead."""
    return Node("Const", (), value, tuple(shape), dtype)


def apply(op, *src, arg=None):
    """One primitive. The inputs must have the shapes it needs: nothing is broadcast here."""
    for s in src:
        if s.depth >= MAX_PENDING:
            realise([s])
    if isinstance(arg, list):
        arg = tuple(arg)
    return Node(op, src, arg, *_result(op, src, arg))


def _result(op, src, arg):
    """The shape and type of an op's result."""
    x = src[0]
    shape, dtype = x.shape, x.dtype

    def check(ok, problem):
        if not ok:
            raise ShapeError(f"{op}: {problem}")

    if op in UNARY:
        return shape, dtype
    if op in BINARY:
        check(shape == src[1].shape, f"shapes {shape} and {src[1].shape} differ")
        return shape, "bool" if op in ("Lt", "Ne") else dtype
    if op == "Where":
        check(
            shape == src[1].shape == src[2].shape,
            f"shapes {shape}, {src[1].shape} and {src[2].shape} differ",
        )
        return shape, src[1].dtype
    if op in REDUCE:
        fits = len(set(arg)) == len(arg) and all(0 <= a < len(shape) for a in arg)
        check(fits, f"bad axes {arg} for shape {shape}")
        return tuple(1 if a in arg else d for a, d in enumerate(shape)), dtype
    if op == "Cast":
        return shape, arg
    if op == "Reshape":
        check(size(shape) == size(arg), f"{shape} and {arg} hold different numbers of elements")
        return arg, dtype
    if op == "Expand":
        fits = len(shape) == len(arg) and all(a in (1, b) for a, b in zip(shape, arg))
        check(fits, f"cannot stretch {shape} to {arg}")
        return arg, dtype
    if op == "Permute":
        check(sorted(arg) == list(range(len(shape))), f"bad order {arg} for shape {shape}")
        return tuple(shape[a] for a in arg), dtype
    if op == "Gather":
        check(0 <= arg < len(shape), f"axis {arg} is out of range for shape {shape}")
        return shape[:arg] + src[1].shape + shape[arg + 1 :], dtype
    if op not in ("Pad", "Shrink", "Stride"):
        raise ValueError(f"there is no primitive called {op!r}")
    check(len(arg) == len(shape), f"got {len(arg)} arguments for shape {shape}")
    if op == "Pad":
        return tuple(d + before + after for d, (before, after) in zip(shape, arg)), dtype
    if op == "Shrink":
        fits = all(0 <= start <= end <= d for d, (start, end) in zip(shape, arg))
        check(fits, f"bad ranges {arg} for shape {shape}")
        return tuple(end - start for start, end in arg), dtype
    check(0 not in arg, f"steps {arg} contain 0")
    return tuple(-(-d // abs(k)) for d, k in zip(shape, arg)), dtype


def size(shape):
    n = 1
    for d in shape:
        n *= d
    return n


# Running nodes


def _plan(targets):
    """Every node a program for the targets must mention, inputs first; which of them can be read from
    memory; and the backward passes it uses."""
    # Asking for the gradients can mean that a node whose value is known has to be built after all, which
    # can lead to more passes. So repeat until nothing is added.
    through, passes = set(), []
    while True:

        def inputs(node):
            if node.array is not None and node not in through:
                return ()
            if node.op == "Grad":
                return (node.arg.loss, *node.arg.wrt)
            return node.src

        order = _in_order(targets, inputs)
        new = [n.arg for n in order if n.op == "Grad" and n.array is None and n.arg not in passes]
        if not new:
            return order, {n for n in order if n.array is not None and n not in through}, passes
        for found in new:
            if found not in passes:
                passes.append(found)
                through |= found.through


def build(targets):
    """The core graph for these nodes. Returns it, each target's number, and an array for each input."""
    order, ready, _ = _plan(targets)
    g, ids, arrays = Graph(), {}, {}
    for node in order:
        if node in ready:
            ids[node] = i = g.buffer(node.shape, node.dtype)
            arrays[i] = node.array
        elif node.op == "Const":
            i = g.const(node.arg, node.dtype)
            if node.shape:
                i = g.op("Expand", [g.op("Reshape", [i], [1] * len(node.shape))], node.shape)
            ids[node] = i
        elif node.op == "Grad":
            if node not in ids:
                found = g.grad(ids[node.arg.loss], [ids[w] for w in node.arg.wrt])
                by_input = dict(zip(node.arg.wrt, found))
                for n in order:
                    if n.op == "Grad" and n.arg is node.arg:
                        ids[n] = by_input[n.src[1]]
        else:
            ids[node] = g.op(node.op, [ids[s] for s in node.src], node.arg)
    return g, [ids[t] for t in targets], arrays


def run_graph(g, targets, arrays):
    return g.run_arrays(targets, arrays)


def realise(targets):
    """Computes these nodes in one program and stores their values."""
    wanted = [t for t in targets if t.array is None]
    for t in list(wanted):
        if t.op == "Grad":
            wanted += t.arg.waiting()
    if not wanted:
        return
    for found in _plan(wanted)[2]:
        wanted += [n for n in (found.loss, *found.keep) if n.array is None]
    wanted = list(dict.fromkeys(wanted))
    for node, array in zip(wanted, run_graph(*build(wanted))):
        node.store(array)


def read(node):
    """The value as a NumPy array that cannot be written to."""
    realise([node])
    return np.frombuffer(node.array.read(), NUMPY_TYPES[node.dtype]).reshape(node.shape)
