# An assortment of tensor functionalities demonstrated using tensorops.
# This code is to be used as comparison with examples/pytorch/tensordemo.py

import time

import numpy as np

from tensorops.tensor import Tensor


def main():
    rng = np.random.default_rng(42)
    n = 2000
    a = Tensor(rng.random((n, n)))
    b, x, y = (Tensor(rng.random((n, n)), requires_grad=False) for _ in range(3))

    start = time.perf_counter()
    a_cos = a.cos()
    d = a_cos - x
    e = d * (a_cos + b)
    g = (a_cos / d) @ y
    total = (g.tanh() + e).sum()
    print(f"described {total} in {1000 * (time.perf_counter() - start):.2f} ms")

    total.backward()
    print(f"ran it: {total.item():.1f}, after {time.perf_counter() - start:.2f} s")
    print(f"gradient of a: {a.grads.values[0, :3]}, after {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
