[![YES: AI](https://raw.githubusercontent.com/GreenBean657/pro-ai-badge/master/badge.png)](https://github.com/GreenBean657/pro-ai-badge)

# BeanTensor-AppleSilicon

> **Unofficial fork.** This is a fork of [GreenBean657/BeanTensor](https://github.com/GreenBean657/BeanTensor) that adds Apple Silicon CPU support and a Metal GPU backend. It is not maintained by or affiliated with the upstream project. The changes were developed with the help of Claude (Anthropic).

BeanTensor is a from-scratch C++23 tensor and machine-learning framework with CPU (scalar, AVX2, AVX-512, and arm64 on Apple Silicon), CUDA, HIP/ROCm, and Metal backends. It provides tensors, autograd, neural-network modules, and first-order optimizers built directly on the CUDA/ROCm/Metal runtimes and compiler intrinsics, with no external ML libraries.

## Apple Silicon and Metal

This fork builds and trains natively on Apple Silicon Macs, on the CPU and on the GPU through Metal.

**Requirements:** macOS on an Apple-silicon Mac (M1 or later; the Metal backend needs the `MTLGPUFamilyApple7` GPU family and reports no GPU on other Macs), the Xcode command-line tools (Apple clang with C++23), and CMake 4.2 or newer. No offline Metal toolchain is needed: the kernels are embedded in the library and compiled at first use.

**Quick start:**

```bash
./fetch_mnist.sh
cmake -B build -S . -DBEANTENSOR_BACKEND=METAL -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/BeanTensorV5CNN --no-dashboard   # trains the CNN on the CPU, then on the GPU
```

A bare configure (no `-DBEANTENSOR_BACKEND`) gives a CPU-only arm64 build.

**Benchmarks** (Apple M5, macOS 27.2, full MNIST: 60,000 train / 10,000 test, train + eval time):

| Model | Setup | Test accuracy | Time |
|---|---|---|---|
| CNN, 2 epochs, seed 1234 | BeanTensor CPU | 97.77% | 19.7 s |
| | BeanTensor Metal GPU | 97.68% | 5.52 s |
| | PyTorch 2.15 CPU | 98.37% | 10.35 s |
| | PyTorch 2.15 MPS GPU | 98.35% | 7.73 s |
| MLP 784-128-10, 3 epochs | BeanTensor CPU | 96.83% | 2.71 s |
| | BeanTensor Metal GPU | 96.86% | 1.61 s |

CPU timings vary by up to about 1.5x between runs on the same machine; GPU timings are steady. CPU and GPU accuracies differ slightly because the demo builds the GPU model after the CPU pass has advanced the random generator, so the two start from different weights; with matched weights they agree within 0.01-0.03 points.

**What runs on the GPU:** elementwise and scalar ops, matmul, conv2d forward and backward, batch norm, max pool, ReLU, bias add, softmax cross-entropy, sum/mean, Adam/SGD, and index_select, for Float32, Float16, and BFloat16. Other dtypes (Apple GPUs have no float64) and ops without a Metal kernel yet run their CPU implementation directly on the shared GPU memory, with results bit-identical to the CPU backend. Set `BT_METAL_PROFILE=1` to print per-kernel GPU time at exit. From Python, `bt.gpu_backend == "metal"`.

**Numerics:** elementwise ops, activations, and comparisons match the CPU bit for bit, including subnormals and NaN payloads. Transcendentals (exp, log, sigmoid, tanh, pow) can differ from the CPU math library by a few ulp, and sum/mean/matmul guarantee only that a NaN input gives a NaN. Details, and the one known thread-pool limitation, are in [`docs/architecture.md`](docs/architecture.md).

## Build

BeanTensor builds for exactly one GPU backend, or none at all for a CPU-only build. A bare configure builds CPU-only; select a GPU backend with `-DBEANTENSOR_BACKEND`:

```bash
# CPU only
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# CUDA
cmake -B build -S . -DBEANTENSOR_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release

# HIP/ROCm
cmake -B build -S . -DBEANTENSOR_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release

# Metal (macOS, Apple Silicon)
cmake -B build -S . -DBEANTENSOR_BACKEND=METAL -DCMAKE_BUILD_TYPE=Release
```

Add `-DBUILD_TESTING=ON` to build the test suite.

### Windows

You need Visual Studio 2022 (the Build Tools install with the C++ workload is enough) and CMake. Run every command below from an **x64 Native Tools Command Prompt** so the MSVC compiler is on PATH, and use the Ninja generator:

```powershell
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Backend notes:

- **CPU:** the Visual Studio generator also works if you prefer it.
- **CUDA:** install the CUDA 12.9 toolkit, or, on a machine where you have no admin rights, unpack the official NVIDIA redistributable zip components (nvcc, cudart, CCCL headers, cuBLAS) into `build/toolkit/cuda-12.9` and CMake picks them up automatically. Either way, use the Ninja generator: the Visual Studio generator only finds CUDA when it came from the installer.
- **HIP:** not supported on Windows. The HIP backend needs rocBLAS, which AMD only ships for Linux, so HIP builds are Linux-only.

### Python bindings

Add `-DBUILD_PYTHON_BINDINGS=ON` to any configure above. The build needs pybind11 and Python development headers; the least painful setup is one venv used consistently:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "pybind11>=3.0" numpy
cmake -B build -S . -DBUILD_PYTHON_BINDINGS=ON -DPython3_EXECUTABLE=$PWD/.venv/bin/python
```

On Windows, activate the venv before running CMake instead of passing `-DPython3_EXECUTABLE`.

For CPU-only Python use, `pip install beantensor` gets you upstream's prebuilt wheel with none of the above. It is built from the upstream project, so it has no Metal backend; build this fork from source for Metal.

**CUDA backend toolchain (Linux):** requires nvcc 12.9 or newer. The default architecture list is `70 75 86`; CUDA 13 dropped sm_70 (Volta), so on 13.x pass a list without it (e.g. `-DCMAKE_CUDA_ARCHITECTURES="75;86"`) — the configure stops with a clear error if 70 is requested on 13.x. On CUDA 12.9 with glibc ≥ 2.41 (Ubuntu 25.10+, Fedora 42+, current Arch) you must apply a one-time 6-line patch to a CUDA toolkit header; the build verification fails and prints the exact command if it is missing. See [CUDA_GLIBC_PATCH.md](CUDA_GLIBC_PATCH.md) for what the patch does and why it is safe.

**HIP/ROCm backend toolchain (Linux):** requires ROCm with `hip` and `rocblas`.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — user-visible semantics: backends, tensors, autograd, modules, and training utilities.
- [`docs/quickstart.md`](docs/quickstart.md) — copy-paste MNIST training example and CPU-only build command.
- [`docs/python-api.md`](docs/python-api.md) — reference for the `beantensor` Python module.
- [`docs/btui.md`](docs/btui.md) — usage guide for the interactive training UI.
- [`docs/dev/mnist-results.md`](docs/dev/mnist-results.md) — end-to-end MNIST acceptance results and repro commands.
- [`docs/dev/`](docs/dev/) — maintainer material: benchmark history, acceptance evidence, the parity harness, the `.bt` byte-layout spec, and the btui/dashboard/transfer internals.
- API reference: `cmake --build build --target docs` (requires Doxygen).
- GitHub Pages: enable Pages in the repo settings (`Settings → Pages → Source: GitHub Actions`) to publish the Doxygen site from the workflow in `.github/workflows/docs.yml`.

## License

MIT. See [LICENSE](LICENSE).
