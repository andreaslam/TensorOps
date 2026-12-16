<div align="center">

# TensorOps
#### A small tensor library on a compiler of its own

<img src="https://img.shields.io/badge/Powered%20by-Python-yellow" alt="Powered by Python">
<img src="https://img.shields.io/badge/Powered%20by-Rust-red" alt="Powered by Rust">
<img src="https://badgen.net/github/commits/andreaslam/TensorOps/main" alt="Total commits">

</div>

TensorOps looks like a small PyTorch: tensors, gradients, layers, losses and optimisers. Underneath, it
does not call a library for the maths. It writes down what you asked for, joins the steps that belong
together, writes C for them, compiles it and runs it on every core.

A whole MNIST training step (the network, the loss, the gradients and the AdamW update) becomes one
program of 57 loops, and takes about 4.4 ms.

## Quick start

You need Python 3.11 to 3.13, [Rust](https://rustup.rs) to build it, and `clang`, which TensorOps uses
while it runs (on macOS: `xcode-select --install`). It has only been tested on an Apple silicon Mac.

```bash
git clone https://github.com/andreaslam/TensorOps.git
cd TensorOps
python -m venv .venv
. .venv/bin/activate
pip install .
```

```python
from tensorops.tensor import Tensor, TensorContext

with TensorContext() as ctx:
    x = Tensor([[1.0, 2.0]], requires_grad=False)
    w = Tensor([[0.5], [1.0]], weight=True)
    loss = (x @ w - 1.5) ** 2
ctx.backward()

print(loss.tolist())     # [[1.0]]
print(w.grads.tolist())  # [[2.0], [4.0]]
```

Nothing is calculated until you read a value. Until then, a tensor is only a description:

```python
from tensorops.tensor import Tensor

y = (Tensor([1.0, 2.0, 3.0]) + 1).tanh()
print(y)           # Tanh(shape=(3,), not computed yet, ...)
print(y.tolist())  # compiles and runs one loop
```

## How it works

```mermaid
flowchart TD
    A["Tensor, layers, losses, optimisers<br/><i>tensorops/</i>"] --> B["Lazy nodes: what to compute, not the result<br/><i>tensorops/lazy.py</i>"]
    B --> C["Graph of primitives: Add, Mul, ReduceSum, Reshape...<br/><i>core/src/graph.rs</i>"]
    C --> D["Gradients, as more primitives<br/><i>core/src/autograd.rs</i>"]
    D --> E["Simplify: remove work that changes nothing<br/><i>core/src/simplify.rs</i>"]
    E --> F["Fusion: decide which steps share a loop<br/><i>core/src/schedule.rs</i>"]
    F --> G["Loops, split into blocks that fit the CPU registers<br/><i>core/src/lower.rs, tile.rs</i>"]
    G --> H["C, compiled by clang and kept on disk<br/><i>core/src/codegen/c.rs, device/cpu.rs</i>"]
    H --> I["Run on all cores<br/><i>core/src/threads.rs</i>"]
```

There are only a few dozen primitives. A matmul is not one of them: it is `Reshape`, `Expand`, `Mul` and
`ReduceSum`. Softmax, cross-entropy and AdamW are built the same way, so the compiler has one small set
of things to get right, and a new device only has to run loops.

### Fusion

Take one layer, `leaky_relu(x @ w + b)`. Run one step at a time, it is five loops, each writing a whole
array for the next one to read. TensorOps makes it one:

```c
for (int64_t v3 = start; v3 < end; v3++) {
    for (int64_t v5 = 0; v5 < 16; v5++) {
        float acc[64];
        for (int i = 0; i < 64; i++) acc[i] = -0.0f;
        for (int64_t v2 = 0; v2 < 784; v2++) {
            for (int64_t v4 = 0; v4 < 4; v4++) {
                for (int64_t v6 = 0; v6 < 16; v6++) {
                    const float t0 = in1[v2 + 3136*v3 + 784*v4];
                    const float t1 = in2[256*v2 + 16*v5 + v6];
                    acc[16*v4 + v6] = fmaf(t0, t1, acc[16*v4 + v6]);
                }
            }
        }
        for (int64_t v4 = 0; v4 < 4; v4++) {
            for (int64_t v6 = 0; v6 < 16; v6++) {
                const float t2 = in3[16*v5 + v6];
                const float t3 = acc[16*v4 + v6] + t2;
                const uint8_t t4 = 0.0f < t3;
                const float t5 = t3 * 0.01f;
                const float t6 = t4 ? t3 : t5;
                out[1024*v3 + 256*v4 + 16*v5 + v6] = t6;
            }
        }
    }
}
```

The result is built 4 rows by 16 columns at a time in `acc`. The bias and the activation are applied to
each block before it is stored, so the plain matmul result never goes to memory. To see this for
yourself, run `python examples/core_demo.py`.

## Results

The network from [`examples/tensorops/mnist.py`](examples/tensorops/mnist.py): 784-256-256-256-10, batches
of 1024, AdamW. Measured on an Apple M5 Pro in December 2026, against PyTorch 2.15 on the same CPU.

| | One training step | Test accuracy after 100 epochs |
|---|---|---|
| **TensorOps** | **4.4 ms** | **88.67%** |
| PyTorch, CPU | 2.3 ms | 88.65% |
| TensorOps 1.0, OpenCL | about 510 ms | did not train |
| TensorOps 1.0, MLX | about 650 ms | did not train |

- Step times are medians, from setting the batch to reading the loss.
- Accuracy is the mean of three seeds. Both libraries had the same starting weights and the same batches.
- The first step also builds the program. It takes about 0.5 s the first time ever, and 30 ms once the
  compiled program is on disk.
- PyTorch is still about twice as fast. On a Mac it multiplies matrices with Apple's own Accelerate library.

```bash
python examples/tensorops/mnist.py                 # 100 epochs; downloads MNIST the first time
python examples/tensorops/mnist.py --epochs 2
python benchmarks/mnist_tensor.py --torch          # the step times
python benchmarks/mnist_accuracy.py                # the accuracies; takes a few minutes
```

## What is in it

- **Tensors:** arithmetic, batched matmul, sums, maxima and minima, reshaping, the usual activations,
  softmax and argmax, with gradients for everything that has one.
- **Models:** `Model`, `SequentialModel`, `SimpleSequentialModel`, `FullyConnectedNetwork`.
- **Losses:** L1, MSE, BCE, cross-entropy.
- **Optimisers:** SGD, Adam and AdamW, with weight decay and gradient clipping. A step
  whose gradients are not finite raises an error and changes nothing.
- **ONNX:** `export_onnx` and `import_onnx` in `tensorops/utils/onnx_exporter.py`, for fully connected
  networks and the operators above.

## What does not work yet

- **GPUs.** Metal is next. The compiler core does not depend on the device, but only the CPU has a backend.
- **Convolutions, pooling, indexing and dropout.** So most ONNX models cannot be imported yet. An
  operator that is missing raises an error that names it.
- **Matmuls on padded or gathered inputs** are correct but slow, because they miss the block layout above.
- **Very long chains** of steps compile slowly, so they are cut into pieces of about 1000.
- **Python 3.14,** until the Rust bindings are upgraded.

## Development

```bash
pip install maturin '.[test]'
maturin develop --release              # again after every change in core/
pytest                                 # the Python tests
cargo test --release --manifest-path core/Cargo.toml
```

Every primitive is checked against a slow, simple interpreter, also on random graphs. Gradients, losses and
optimisers are checked against PyTorch, and ONNX files against ONNX Runtime.

| Setting | What it does |
|---|---|
| `TENSOROPS_THREADS` | The number of threads. The default is one for each core. |
| `TENSOROPS_CACHE` | The folder for compiled programs. |
| `TENSOROPS_CC` | The C compiler to use in place of `clang`. |

## Credit

The idea of building everything from a few lazy primitives comes from
[tinygrad](https://github.com/tinygrad/tinygrad). Some of the gradient tests started as ports of those in
[micrograd](https://github.com/karpathy/micrograd).
