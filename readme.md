<div align="center">

# TensorOps
#### A small tensor library on a compiler of its own

<img src="https://img.shields.io/badge/Powered%20by-Python-yellow" alt="Powered by Python">
<img src="https://img.shields.io/badge/Powered%20by-Rust-red" alt="Powered by Rust">
<img src="https://badgen.net/github/commits/andreaslam/TensorOps/main" alt="Total commits">

</div>

TensorOps looks like a small PyTorch: tensors, gradients, layers, losses and optimisers. Underneath, it
does not call a library for the maths. It writes down what you asked for, joins the steps that belong
together, writes C or Metal code for them, compiles it, and runs it on every CPU core or on the GPU.

A whole MNIST training step (the network, the loss, the gradients and the AdamW update) becomes one
program of 57 loops (62 on the GPU, which cuts five long sums in two). It takes about 2.8 ms on the GPU of a Mac and 4.3 ms on its CPU. The same compiler
runs a pretrained ResNet-50 in 20 ms per image on the GPU and 27 ms on the CPU.

## Quick start

You need Python 3.11 to 3.13, [Rust](https://rustup.rs) to build it, and `clang`, which the CPU backend
uses while it runs (on macOS: `xcode-select --install`). It has only been tested on an Apple silicon Mac.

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

Tensors go to the GPU if there is one, and to the CPU otherwise. You can also choose:

```python
from tensorops.tensor import Tensor

x = Tensor([1.0, 2.0], device="cpu")  # or "metal"
print((x * 2).device)                 # TensorOpsDevice.CPU
```

Inside `with TensorContext(device="cpu"):`, new tensors go to the CPU. `x.to("metal")` moves a tensor, and
setting `TENSOROPS_DEVICE=cpu` changes the default. Using tensors from two devices in one calculation is an
error, because a hidden copy would only make it slow.

## How it works

```mermaid
flowchart TD
    A["Tensor, layers, losses, optimisers<br/><i>tensorops/</i>"] --> B["Lazy nodes: what to compute, not the result<br/><i>tensorops/lazy.py</i>"]
    B --> C["Graph of primitives: Add, Mul, ReduceSum, Reshape...<br/><i>core/src/graph.rs</i>"]
    C --> D["Gradients, as more primitives<br/><i>core/src/autograd.rs</i>"]
    D --> E["Simplify: remove work that changes nothing<br/><i>core/src/simplify.rs</i>"]
    E --> S["GPU only: cut long sums with few results in two<br/><i>core/src/split.rs</i>"]
    S --> F["Fusion: decide which steps share a loop<br/><i>core/src/schedule.rs</i>"]
    F --> G["Loops<br/><i>core/src/lower.rs</i>"]
    G --> H["CPU: split into blocks that fit the registers<br/><i>core/src/tile.rs</i>"]
    H --> I["C, compiled by clang, run on all cores<br/><i>core/src/codegen/c.rs, device/cpu.rs</i>"]
    G --> J["GPU: run matrix products on the matrix units, share long sums between threads<br/><i>core/src/matmul.rs, core/src/team.rs</i>"]
    J --> K["Metal, compiled by macOS, one thread per output<br/><i>core/src/codegen/metal.rs, device/metal.rs</i>"]
```

There are only a few dozen primitives. A matmul is not one of them: it is `Reshape`, `Expand`, `Mul` and
`ReduceSum`. Convolution, pooling, softmax, dropout and AdamW are built the same way, so the compiler
has one small set of things to get right, and a new device only has to run loops. The Metal backend knows
nothing about operators. Adding it changed no operator and no gradient, and adding convolutions later changed
nothing in the compiler. It does use the GPU's matrix units, but it finds matrix products by the shape of
their loops, wherever they come from: a layer, a gradient or a convolution.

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
each block before it is stored, so the plain matmul result never goes to memory.

For the GPU, the same loops become this. The two outer loops are gone, because each of the 262,144
outputs gets a thread of its own, and `gid` says which one it is:

```metal
kernel void k0(device float *out [[buffer(0)]], device const float *in1 [[buffer(1)]],
               device const float *in2 [[buffer(2)]], device const float *in3 [[buffer(3)]],
               uint3 gid [[thread_position_in_grid]]) {
    const int v1 = gid.x;
    const int v0 = gid.y;
    float acc = -0.0f;
    for (int v2 = 0; v2 < 784; v2++) {
        const float t0 = in1[784*v0 + v2];
        const float t1 = in2[v1 + 256*v2];
        acc = fma(t0, t1, acc);
    }
    const float t2 = in3[v1];
    const float t3 = acc + t2;
    const uchar t4 = 0.0f < t3;
    const float t5 = t3 * 0.01f;
    const float t6 = t4 ? t3 : t5;
    out[256*v0 + v1] = t6;
}
```

Sometimes joining steps is the wrong choice. With padding inside a convolution's loop, the CPU has to ask
for every pixel whether it is real, and cannot work in blocks any more. So a value can also be marked to be
stored first. Convolutions do that with the padded image and with their weights, which they put in the order
that the blocks need. That makes a whole ResNet-50 6 times faster on the CPU: 26 ms instead of 155.

To see both for yourself, run `python examples/core_demo.py --device cpu`, or `--device metal`.

## ONNX

[ONNX](https://onnx.ai) is the file format that lets frameworks exchange models. Install with
`pip install '.[onnx]'`, and then:

```python
import numpy as np

from tensorops.onnx import export_onnx, import_onnx
from tensorops.tensor import Tensor

x = Tensor(np.ones((2, 3)))
y = (x @ Tensor(np.full((3, 4), 0.5), weight=True)).softmax(1)
export_onnx(y, "model.onnx", inputs=x)

model = import_onnx("model.onnx")
print(model(np.ones((2, 3))).values)  # [[0.25 0.25 0.25 0.25] [0.25 0.25 0.25 0.25]]
```

ONNX comes with tests for each of its operators. The importer passes **1,076 of the 1,884**, with no wrong
answers, on the CPU and on the GPU (`onnx` 1.23.2, December 2026). Of the other 808, 541 need types or
control flow that TensorOps leaves out, 51 use an opset before 12, and 216 need an operator or a setting
that is still missing. A missing operator or type raises an error before anything runs, and one error lists
them all. A setting that is missing raises one when you call the model.

Each operator is a short Python function that builds it from the primitives, so it runs on every device.
Many operators need no code at all, because ONNX defines them with simpler ones:
[`expand.py`](tensorops/onnx/expand.py) replaces one `Attention` by 66 simpler steps, and fusion joins
what belongs together again.

```bash
python benchmarks/onnx_score.py                            # the score, and what is missing most
python examples/tensorops/mnist.py --onnx mnist.onnx       # trains, saves, loads and tests again
```

### Pretrained models

[`examples/tensorops/zoo.py`](examples/tensorops/zoo.py) runs models from the ONNX model zoo. Times are for
one image, after the first, on an Apple M5 Pro. "Difference" is the largest one from ONNX Runtime's output,
relative to the largest value.

| | TensorOps, CPU | TensorOps, GPU | ONNX Runtime, CPU | Difference |
|---|---|---|---|---|
| `mnist-12` (26 KB) | 0.5 ms | 1.1 ms | 0.04 ms | 7e-07 |
| `mobilenetv2-12` (14 MB) | 10.3 ms | 11.6 ms | 1.8 ms | 1e-06 |
| `resnet50-v1-12` (103 MB) | 26.7 ms | 19.9 ms | 9.5 ms | 1e-06 |

On the 10,000 test images of MNIST, `mnist-12` gives the same answers here as in ONNX Runtime. The first
image takes longer, because the programs have to be compiled: 4 to 5 s for ResNet-50 on the CPU, once.

```bash
python examples/tensorops/zoo.py resnet50-v1-12                  # random input; downloads the model once
python examples/tensorops/zoo.py resnet50-v1-12 --image cat.jpg  # the five likeliest classes; needs pillow
```

## Results

### A fully connected network

The network from [`examples/tensorops/mnist.py`](examples/tensorops/mnist.py): 784-256-256-256-10, batches
of 1024, AdamW. Measured on an Apple M5 Pro in December 2026, against PyTorch 2.15 on the same computer.

| | One training step | Test accuracy after 100 epochs |
|---|---|---|
| **TensorOps, GPU** | **2.8 ms** | **88.65%** |
| **TensorOps, CPU** | **4.3 ms** | **88.67%** |
| PyTorch, GPU | 1.6 ms | not measured |
| PyTorch, CPU | 2.0 ms | 88.65% |
| TensorOps 1.0, OpenCL | about 510 ms | did not train |
| TensorOps 1.0, MLX | about 650 ms | did not train |

- Step times are medians, from setting the batch to reading the loss. On the GPU, 1.65 ms of the 2.8 is
  spent in the core, moving the batch in and running the program, and the rest in Python building the
  step.
- Accuracy is the mean of three seeds. Both libraries had the same starting weights and the same batches.
- The first step also builds the program. The first time ever, that takes about 0.6 s on the CPU and 0.14 s
  on the GPU. Once the compiled program is on disk, it takes about 30 ms and 17 ms.
- PyTorch is still faster. It uses Apple's own libraries to multiply matrices. TensorOps uses the GPU's
  matrix units since stage 6, but builds each step again in Python, as a Tensor library does.

```bash
python examples/tensorops/mnist.py                 # 100 epochs; downloads MNIST the first time
python examples/tensorops/mnist.py --epochs 2
python benchmarks/mnist_tensor.py --torch          # the step times
python benchmarks/mnist_accuracy.py                # the accuracies; takes a few minutes
```

All of them take `--device cpu` or `--device metal`.

### A convolutional network

PyTorch's own MNIST example: two convolutions, max-pooling, dropout and two linear layers, in batches of 64
for 14 epochs with Adadelta. Both libraries had the same starting weights and the same batches.

| | One training step | Test accuracy after 14 epochs |
|---|---|---|
| **TensorOps, GPU** | **9.0 ms** | **99.10%** (99.15, 99.11, 99.04) |
| **TensorOps, CPU** | **31 to 34 ms** | **99.23%** (one seed) |
| PyTorch, GPU | 3.2 ms | 99.17% (99.18, 99.16, 99.18) |
| PyTorch, CPU | 19 ms | not measured |

The accuracy is as good, but the step is still 2 to 3 times slower than PyTorch's. The accuracies were
measured before stage 6, which changed how sums are added up but not what they add up to.

```bash
python examples/tensorops/mnist_cnn.py             # about 4 minutes on the GPU
python examples/pytorch/mnist_cnn.py
python benchmarks/conv.py                          # single convolutions, against PyTorch
```

## How it got faster

Stage 6 added five changes. [`benchmarks/speedups.py`](benchmarks/speedups.py) measures each one in a fresh
process, first with everything off, then with one switch on at a time, then with all of them on, and checks
every result against the first to 1e-4. Times are medians on an Apple M5 Pro.

| | All off | Split only | Matrix units only | Reuse only | All on | All on, without the window matrix |
|---|---|---|---|---|---|---|
| CNN step, GPU | 18.3 ms | 18.2 ms | 9.2 ms | 18.5 ms | **9.0 ms** | 10.7 ms |
| CNN step, CPU | 31.9 ms | 34.0 ms | 34.5 ms | 34.2 ms | **34.4 ms** | 31.2 ms |
| MLP step, GPU | 2.13 ms | 2.12 ms | 1.08 ms | 2.12 ms | **1.07 ms** | 1.05 ms |
| ResNet-50, GPU | 31.7 ms | 31.7 ms | 19.8 ms | 30.7 ms | **19.9 ms** | 21.5 ms |
| ResNet-50, CPU | 27.2 ms | 27.7 ms | 27.3 ms | 26.5 ms | **26.7 ms** | 26.3 ms |
| MobileNetV2, GPU | 12.6 ms | 12.6 ms | 12.3 ms | 11.1 ms | **11.6 ms** | 10.9 ms |
| MobileNetV2, CPU | 10.7 ms | 10.7 ms | 10.4 ms | 10.6 ms | **10.3 ms** | 10.2 ms |
| CNN step, GPU memory | 203 MB | 204 MB | 203 MB | 163 MB | **163 MB** | 123 MB |
| ResNet-50, GPU memory | 220 MB | 220 MB | 220 MB | 197 MB | **197 MB** | 138 MB |

- The MLP step here is built straight from primitives, with its arrays kept on the device
  (`benchmarks/mnist_step.py`), so it leaves out the Tensor API's Python. The models are one image at a time.
- On the CPU, only sharing memory applies, and it does not change the speed. So the CPU rows show how much
  times vary from run to run: about 10%, so the 8% between the CPU's first and last columns is noise. The first CNN CPU number read 45 ms in that run, and 31 to 32 ms
  in three more. MobileNetV2's GPU row varies the same way: none of its convolutions get a window matrix.
- The last column is commit `a17a5f9`'s convolution on today's compiler: everything else, without the
  window matrix, and checked against everything off too. The matrix costs memory as well as saving time.
- The goals for this stage were 8 ms for the CNN step and 10 ms for ResNet-50 on the GPU. Neither was met.
  In the CNN step, the slowest kernels are the gradient of conv2's weights (0.9 ms), which the matrix units
  add up in 64 pieces, and copying the window matrix (0.7 ms). ResNet-50 runs about 100 kernels per image
  on small matrices (14 by 14 places), and no single one takes more than 1.3 ms.

**The matrix units (`TENSOROPS_TENSOR_OPS`).** Recent Apple GPUs have hardware for multiplying small
matrices, which Metal 4 reaches through `matmul2d`. After lowering, the compiler looks at each loop nest and
asks whether it is a matrix product: a sum over the product of two inputs, with rows that only the left one
uses and columns that only the right one uses. It still knows nothing about operators. It finds the matmul
inside a layer, a gradient or a convolution by the shape of its loops. If so, the GPU runs it on the matrix
units and then finishes each element with whatever else the loop did, such as adding a bias. On an M5 Pro
that multiplies at about 5,000 GFLOP/s, against about 550 for the ordinary kernels.

**Splitting long sums (`TENSOROPS_SPLIT`).** A sum with few results and many steps gives the GPU only a
few threads to run. The compiler cuts such a sum in two: first many partial sums, then their total. The kernels
of one sum of 10 million numbers went from 1.2 s to 3 ms. Sums with more than 2,048 results are left alone: cutting
those made a layer of the MNIST network ten times slower.

**A matrix for convolutions** (no switch: the "before" is commit `a17a5f9`). A convolution reads its image
through windows. Rows of a window can't be walked with one step, so the matrix units could not take them.
On the GPU, the windows are now copied into one matrix first: a row for each place in the image, a column
for each channel and pixel of the window. Then the output and both gradients are plain matrix products. The
copy costs one pass over memory. On the CPU it made a step 5 times slower, so the CPU reads the windows in
place as before.

**Threads in a line** (no switch). The GPU runs threads in rows of 32. A loop whose last axis is narrower,
such as the 3 pixels across a window, left most of each row idle: copying the window matrix used 9 threads
of every 256. Such loops now number their threads in one line.

**Sharing memory (`TENSOROPS_REUSE`).** Each step used to get memory of its own. Now results that are
never needed at the same time take turns in the same memory, on both devices. That saves a fifth of the
memory of a CNN training step, at the same speed. Inputs and results keep memory of their own, which is
most of ResNet-50's: its weights.

## What is in it

- **Tensors:** arithmetic, batched matmul, sums, maxima and minima, reshaping, the usual activations,
  softmax and argmax, with gradients for everything that has one.
- **Images:** convolution in any number of dimensions, with stride, padding, dilation and groups;
  max-pooling and average pooling; dropout.
- **Models:** `Model`, `SequentialModel`, `SimpleSequentialModel`, `FullyConnectedNetwork`.
- **Losses:** L1, MSE, BCE, cross-entropy.
- **Optimisers:** SGD, Adam, AdamW and Adadelta, with weight decay and gradient clipping. A step
  whose gradients are not finite raises an error and changes nothing.
- **ONNX:** `export_onnx` saves the operators above. `import_onnx` runs models from opset 12 to 28, with
  inputs of any size that the file leaves open, in `f32`, `i32`, `i64`, `u32` and `bool`.

## What does not work yet

- **GPUs that are not Apple's.**
- **Metal after a fork.** macOS does not allow it, so it raises an error. Start other processes with
  `spawn`, or use the CPU in them.
- **Numbers below 1.2e-38** can become 0 on the GPU.
- **Loops over more than 4,294,967,295 elements** do not run on the GPU. They raise an error.
- **Fast convolutions on the CPU.** They are correct, but a CNN step takes 31 to 34 ms against PyTorch's 19.
- **Recurrent layers, transposed convolutions, resizing,** and batch normalisation while training.
- **Training an imported model.** It can only be run.
- **16-bit and 64-bit decimals, and 8-bit and 16-bit integers.** The error names the type.
- **Indexing** in the Tensor API.
- **Matmuls on padded or gathered inputs** are correct but slow, because they miss the block layout above.
- **Very long chains** of steps compile slowly, so they are cut into pieces of about 1000. An imported
  model is cut between operators. The Tensor API can cut inside one, which makes very deep networks slower.
- **Python 3.14,** until the Rust bindings are upgraded.

## Development

```bash
pip install maturin '.[test]'
maturin develop --release              # again after every change in core/
pytest                                 # the Python tests
cargo test --release --manifest-path core/Cargo.toml
cargo test --release --manifest-path core/Cargo.toml -- --include-ignored    # also those that need a GPU
```

Without a GPU, `pytest` skips the Metal tests. With `TENSOROPS_REQUIRE_METAL=1` it fails instead.

Every primitive is checked against a slow, simple interpreter, also on random graphs. Gradients, losses and
optimisers are checked against PyTorch, and ONNX files against ONNX Runtime and ONNX's own tests.

| Setting | What it does |
|---|---|
| `TENSOROPS_DEVICE` | The default device: `cpu` or `metal`. |
| `TENSOROPS_DEBUG` | `1` shows the time of each loop, `2` also how it was split, `3` also its code. |
| `TENSOROPS_THREADS` | The number of threads. The default is one for each core. |
| `TENSOROPS_CACHE` | The folder for programs compiled for the CPU. |
| `TENSOROPS_CC` | The C compiler to use in place of `clang`. |
| `TENSOROPS_SPLIT` | `0` stops the GPU from cutting long sums in two. |
| `TENSOROPS_TENSOR_OPS` | `0` stops the GPU from using its matrix units. |
| `TENSOROPS_REUSE` | `0` gives every temporary memory of its own. |

## Credit

The idea of building everything from a few lazy primitives comes from
[tinygrad](https://github.com/tinygrad/tinygrad). Some of the gradient tests started as ports of those in
[micrograd](https://github.com/karpathy/micrograd).
