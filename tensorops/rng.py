"""Random numbers, for dropout.

They come from Threefry (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", 2011). It scrambles a
counter with a key, so every number can be worked out by itself, in any order and on any device. It needs
nothing but whole numbers, so every device gives exactly the same ones.
"""

import secrets

import numpy as np

from . import lazy
from .lazy import Node, apply, const, size

ROUNDS = 20
ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)

_seed = secrets.randbits(32)
_calls = 0


def seed(number: int) -> None:
    """Starts again from this seed. The same seed gives the same numbers."""
    global _seed, _calls
    if not isinstance(number, (int, np.integer)) or not 0 <= number < 2**32:
        raise ValueError(f"seed: expected a whole number from 0 to {2**32 - 1}, not {number}")
    _seed, _calls = int(number), 0


def _with(op: str, x: Node, number: int) -> Node:
    return apply(op, x, const(number, x.shape, "u32"))


def threefry(key, counter) -> tuple[Node, Node]:
    """Threefry-2x32. The key and the counter are two `u32` nodes each, all of the same shape."""
    a, b = key
    keys = [a, b, _with("Xor", apply("Xor", a, b), 0x1BD11BDA)]
    x, y = (apply("Add", c, k) for c, k in zip(counter, key, strict=True))
    for i in range(ROUNDS):
        x = apply("Add", x, y)
        r = ROTATIONS[i % 8]
        rotated = apply("Or", _with("Mul", y, 2**r), _with("IDiv", y, 2 ** (32 - r)))
        y = apply("Xor", rotated, x)
        if i % 4 == 3:
            turn = i // 4 + 1
            x = apply("Add", x, keys[turn % 3])
            y = _with("Add", apply("Add", y, keys[(turn + 1) % 3]), turn)
    return x, y


def random_bits(shape, device: str) -> Node:
    """A random `u32` for every element, different at every call."""
    global _calls
    n = size(shape)
    _calls += 1
    # As data, so that new numbers are not a new program.
    key = [lazy.data(np.array([k], np.uint32), device) for k in (_seed, _calls % 2**32)]
    key = [apply("Expand", k, arg=(n,)) for k in key]
    x, _ = threefry(key, (lazy.arange(n, "u32"), const(0, (n,), "u32")))
    return apply("Reshape", x, arg=tuple(shape))
