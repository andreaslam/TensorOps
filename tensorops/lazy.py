"""Remembers calculations as nodes, and runs them only when a value is needed.

A node says "add these two" without holding any numbers. Asking for its value turns every node behind it
into one graph for the compiler core, which fuses the steps and runs them together. That is how a whole
training step, with its gradients and weight updates, becomes one program.

A node never changes, except that its value is filled in once it is known. New data means a new node, so
anything built from the old one still gives the old answer.
"""

import weakref

import numpy as np

from .device import TensorOpsDevice, default
from .tensorops_core import Array, Graph

# A longer chain of waiting steps is computed as it grows, because compiling time grows with its square.
MAX_PENDING = 1000
# How many numbers a calculation may involve for `known` to leave it to the interpreter.
SMALL = 10_000

NUMPY_TYPES = {
    "f32": np.float32,
    "i32": np.int32,
    "u32": np.uint32,
    "i64": np.int64,
    "bool": np.bool_,
}
TYPE_NAMES = {np.dtype(v): k for k, v in NUMPY_TYPES.items()}

UNARY = {"Exp", "Log", "Sin", "Sqrt", "Recip", "Trunc", "Detach", "Stored"}
BINARY = {"Add", "Mul", "Max", "Div", "IDiv", "Mod", "Lt", "Ne", "And", "Or", "Xor"}
REDUCE = {"ReduceSum", "ReduceMax", "ReduceProd"}


class ShapeError(ValueError, AssertionError):
    """The shapes given to an op do not fit. Also an AssertionError, which this library used to raise."""


class Node:
    """One step. `op` is a primitive of the core, or Data, Const, Range, Grad or Stored.

    `device` is where it runs, by its name in the core. None means anywhere, for a constant or something
    made only of constants.
    """

    __slots__ = ("op", "src", "arg", "shape", "dtype", "device", "array", "depth", "copies", "__weakref__")

    def __init__(self, op, src, arg, shape, dtype, device, array=None):
        self.op, self.src, self.arg, self.shape, self.dtype = op, src, arg, shape, dtype
        self.device, self.array = device, array
        self.copies = []  # Weak references to detached nodes, which take this one's value.
        # How many steps must run one after another before this one.
        self.depth = 1 + max((s.depth for s in src), default=0) if src else 0

    def store(self, array):
        self.array, self.depth = array, 0
        if self.op == "Detach":
            self.src = ()  # No gradient ever needs them, so they need not stay in memory.
        for copy in [ref() for ref in self.copies]:
            if copy is not None and copy.array is None:
                copy.store(array)
        self.copies = []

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
            if node.op != "Detach" and not useful.isdisjoint(node.src):
                useful.add(node)
                self.through.add(node)
        # Weak, so that a pass and its nodes do not keep each other alive.
        self._nodes = [lambda: None] * len(self.wrt)

    def nodes(self):
        """The gradients, in the order of `wrt`."""
        nodes = [
            Node("Grad", (self.loss, w), self, w.shape, w.dtype, self.loss.device or w.device)
            for w in self.wrt
        ]
        self._nodes = [weakref.ref(n) for n in nodes]
        return nodes

    def waiting(self):
        return [n for n in (ref() for ref in self._nodes) if n is not None and n.array is None]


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


def data(values, device=None):
    """A copy of a NumPy array, on this device or the default one."""
    values = np.asarray(values)
    if values.dtype not in TYPE_NAMES:
        raise TypeError(f"Data: arrays of {values.dtype} are not supported")
    if values.ndim:  # ascontiguousarray would turn a single number into a list of one.
        values = np.ascontiguousarray(values)
    dtype = TYPE_NAMES[values.dtype]
    array = Array(list(values.shape), dtype, device or default().value)
    array.write(values)
    return Node("Data", (), None, values.shape, dtype, array.device, array)


def stored(node):
    """The value of a node that has run, without how it was computed."""
    return moved(node, node.device or default().value)


def moved(node, device):
    """The value of a node on this device, without how it was computed. Copies it only if it is not there
    yet."""
    if node.op == "Const":
        return data(read(node), device)
    realise([node])
    return Node("Data", (), None, node.shape, node.dtype, device, _array_on(node, device))


def _array_on(node, device):
    return node.array if node.array.device == device else node.array.to(device)


def const(value, shape=(), dtype="f32"):
    """One number, repeated to fill the shape. It becomes part of the program, so a number that changes
    all the time should be `data` instead."""
    return Node("Const", (), value, tuple(shape), dtype, None)


def arange(n, dtype):
    """0, 1, 2 and so on, up to n - 1."""
    return Node("Range", (), n, (n,), dtype, None)


def detached(node):
    """The same value, which gradients do not pass through. It forgets how it was computed as soon as
    the value is known, so a running total does not keep every batch in memory."""
    copy = apply("Detach", node, arg="store")
    if node.array is not None:
        copy.store(node.array)
    else:
        node.copies.append(weakref.ref(copy))
    return copy


def in_memory(node):
    """The same value, computed by a loop of its own and then read from memory. Normally a step joins the
    loop that uses it, which is slower if that loop then reads its inputs in an awkward order."""
    return node if node.array is not None or node.op == "Const" else apply("Stored", node)


def apply(op, *src, arg=None):
    """One primitive. The inputs must have the shapes it needs: nothing is broadcast here."""
    for s in src:
        if s.depth >= MAX_PENDING:
            realise([s])
    if isinstance(arg, list):
        arg = tuple(arg)
    return Node(op, src, arg, *_result(op, src, arg), _only_device(op, src))


def _only_device(op, src):
    """Where an op runs. Nothing moves between devices unless the user asks for it."""
    devices = {s.device for s in src if s.device is not None}
    if len(devices) > 1:
        raise mixed(op, map(TensorOpsDevice, devices))
    return next(iter(devices), None)


def mixed(op, devices):
    names = ", ".join(sorted(d.name for d in devices))
    return ValueError(f"{op} cannot mix devices: {names}")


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
                return (node.arg.loss, *node.arg.wrt, *node.arg.keep)
            return node.src

        order = _in_order(targets, inputs)
        new = [n.arg for n in order if n.op == "Grad" and n.array is None and n.arg not in passes]
        if not new:
            return order, {n for n in order if n.array is not None and n not in through}, passes
        for found in new:
            if found not in passes:
                passes.append(found)
                through |= found.through


def build(targets, device=None, plan=None):
    """The core graph for these nodes. Returns it, each target's number, and an array for each input."""
    device = device or _places(targets)[0]
    order, ready, _ = plan or _plan(targets)
    g, ids, arrays = Graph(), {}, {}
    for node in order:
        if node in ready:
            ids[node] = i = g.buffer(node.shape, node.dtype)
            # Something made only of constants can have its value on another device.
            arrays[i] = _array_on(node, device) if node.device is None else node.array
        elif node.op == "Const":
            i = g.const(node.arg, node.dtype)
            if node.shape:
                i = g.op("Expand", [g.op("Reshape", [i], [1] * len(node.shape))], node.shape)
            ids[node] = i
        elif node.op == "Range":
            ids[node] = g.range(node.arg, node.dtype)
        elif node.op == "Grad":
            if node not in ids:
                found = g.grad(ids[node.arg.loss], [ids[w] for w in node.arg.wrt])
                by_input = dict(zip(node.arg.wrt, found))
                for n in order:
                    if n.op == "Grad" and n.arg is node.arg:
                        ids[n] = by_input[n.src[1]]
        elif node.op == "Stored":
            ids[node] = ids[node.src[0]]
        else:
            arg = None if node.op == "Detach" else node.arg
            ids[node] = g.op(node.op, [ids[s] for s in node.src], arg)
    return g, [ids[t] for t in targets], arrays


def run_graph(g, targets, arrays, device):
    return g.run_arrays(targets, arrays, device=device)


def _places(nodes):
    """The devices these nodes run on. What can run anywhere runs on the first."""
    return list(dict.fromkeys(n.device for n in nodes if n.device)) or [default().value]


def realise(targets):
    """Computes these nodes, in one program for each device, and stores their values."""
    targets = [t for t in targets if t.array is None and t.op != "Const"]
    places = _places(targets)
    for device in places:
        _realise_on(device, [t for t in targets if (t.device or places[0]) == device])


def _realise_on(device, targets):
    wanted = [t for t in targets if t.array is None and t.op != "Const"]
    for t in list(wanted):
        if t.op == "Grad":
            wanted += t.arg.waiting()
    if not wanted:
        return
    plan = _plan(wanted)
    for found in plan[2]:  # The plan already covers these, because the gradients need them.
        wanted += [n for n in (found.loss, *found.keep) if n.array is None]
    wanted += [n for n in plan[0] if n.op == "Detach" and n.arg == "store" and n.array is None]
    # Targets always get a loop of their own. A gradient may compute a stored value again, so this must not
    # leave out those that already have an array.
    ready = plan[1]
    wanted += [n for n in plan[0] if n.op == "Stored" and n not in ready and n.src[0] not in ready]
    wanted = list(dict.fromkeys(wanted))
    for node, array in zip(wanted, run_graph(*build(wanted, device, plan), device)):
        node.store(array)


def known(node):
    """The value, for code that needs the numbers themselves, such as a shape that a model computes. A small
    calculation runs in the interpreter, because compiling takes far longer than adding up a few numbers."""
    if node.array is None and node.op != "Const":
        plan = _plan([node])
        if sum(size(n.shape) for n in plan[0]) <= SMALL:
            g, targets, arrays = build([node], plan=plan)
            inputs = {i: bytes(a.read()) for i, a in arrays.items()}
            [out] = g.run(targets, inputs, device="interp")[0]
            values = np.frombuffer(out, NUMPY_TYPES[node.dtype]).reshape(node.shape)
            node.store(data(values, node.device).array)
    return read(node)


def read(node):
    """The value as a NumPy array that cannot be written to."""
    if node.op == "Const":
        # Storing it would turn it into an input of every later program.
        return np.broadcast_to(np.asarray(node.arg, NUMPY_TYPES[node.dtype]), node.shape)
    realise([node])
    return np.frombuffer(node.array.read(), NUMPY_TYPES[node.dtype]).reshape(node.shape)
