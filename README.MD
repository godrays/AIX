# AIX (C++)

<a href="https://github.com/godrays/AIX">AIX</a> is a lean C++ machine learning framework inspired by PyTorch, designed by Arkin Terli for research and AI/ML model development.

### Overview

AIX is designed for high readability while leveraging device acceleration for efficient computations. It supports a wide range of ML and DL tasks, focusing on performance and scalability for both research and production environments.

Key features include:
- No external dependencies
- Auto differentiation
- Dynamic computation graphs
- Multi-dimension tensor support
- Complex tensors with automatic differentiation
- Auto tensor shape alignment (broadcasting)
- Auto data type conversion and promotion
- Kernel fusion for tensor operations
- Plug-and-play hardware acceleration
- Extensible API for custom operations and layers
- Save/Load model parameters

AIX is a research project and a relatively new framework. Its initial release is forthcoming. Please anticipate changes to the framework and be aware that early versions may not perform at the level of PyTorch.

### Quick Start

Below is an example to train a model for the XOR problem with Metal acceleration for Apple Silicon. The binary size with an `all-in static build is around 630 KB, including hardware acceleration.`

```C++
#include <AIX/AIX.hpp>

int main()
{
    constexpr int   kNumSamples    = 4;
    constexpr int   kNumInputs     = 2;
    constexpr int   kNumTargets    = 1;
    constexpr int   kNumEpochs     = 1000;
    constexpr float kLearningRate  = 0.02f;
    constexpr float kLossThreshold = 1e-5f;

    // Create a device that uses Apple Metal for GPU computations.
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);

    // Create a model.
    aix::nn::Sequential  model;
    model.add(aix::nn::Linear(kNumInputs, 8));
    model.add(aix::nn::Tanh());
    model.add(aix::nn::Linear(8, 4));
    model.add(aix::nn::Tanh());
    model.add(aix::nn::Linear(4, kNumTargets));

    model.to(device);       // Move the model to the device.

    // Example inputs and targets for demonstration purposes.
    auto inputs  = aix::tensor({0.0, 0.0,
                                0.0, 1.0,
                                1.0, 0.0,
                                1.0, 1.0}, {kNumSamples, kNumInputs}).to(device);

    auto targets = aix::tensor({0.0,
                                1.0,
                                1.0,
                                0.0}, {kNumSamples, kNumTargets}).to(device);

    // Create an optimizer.
    aix::optim::Adam optimizer(model.parameters(), kLearningRate);

    // Create a loss function.
    auto lossFunc = aix::nn::MSELoss();

    // Training loop.
    for (size_t epoch = 0; epoch < kNumEpochs; ++epoch)
    {
        auto predictions = model.forward(inputs);
        auto loss = lossFunc(predictions, targets);

        optimizer.zeroGrad();       // Zero the gradients before backward pass.
        loss.backward();            // Compute all gradients in the graph.
        optimizer.step();           // Update neural net's learnable parameters.

        device->synchronize();      // Finalize compute batch.

        // Stop training process when loss is lower than the threshold.
        if (loss.value().item<float>() <= kLossThreshold)
            break;
    }

    // Run inference without recording gradients.
    aix::NoGradGuard guard;
    auto predictions = model.forward(inputs);
    device->synchronize();

    std::cout << predictions << std::endl;
    // ...
}
```

# Examples

Example projects that `use AIX as an external (third-party)` library:

| Example                                       | Description                                                                                                     |
|-----------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| [LLM](https://github.com/godrays/llm)         | GPT2 inference implementation utilizing OpenAI weights with parameters of 124M, 355M, 774M, and 1.5B.           |
| [SnakeAI](https://github.com/godrays/snakeai) | A machine learning project that employs genetic algorithms to train an AI model to play the classic Snake game. |

Examples demonstrating AIX usage can be found in the `Targets/AIXExamples` folder.

| Example                                                             | Description                                     |
|---------------------------------------------------------------------|-------------------------------------------------|
| [XORApp](Targets/AIXExamples/XORApp/Main.cpp)                       | Create a custom Module.                         |
| [XORLayerApp](Targets/AIXExamples/XORLayerApp/Main.cpp)             | Use a module within another module.             |
| [XORMetalApp](Targets/AIXExamples/XORMetalApp/Main.cpp)             | Use Metal acceleration on Apple Silicon.        |
| [XORSequentialApp](Targets/AIXExamples/XORSequentialApp/Main.cpp)   | Use the Sequential module.                      |
| [CustomOpApp](Targets/AIXExamples/CustomOpApp/Main.cpp)             | Define an operation with custom Metal kernels.  |

# Beyond the Quick Start

### Multiple Data Types

AIX supports nine floating-point and integer types. Mix types and shapes in one expression
with automatic type promotion and broadcasting.

```C++
auto x    = aix::randn({32, 128}, aix::dtype(aix::DataType::kFloat16));
auto bias = aix::randn({128}, aix::dtype(aix::DataType::kBFloat16));
auto y    = x + bias;  // Float32, shape {32, 128}
```

### Complex Tensors

Include `<AIX/Library/Complex.hpp>` and pair the x and y coordinates as real and imaginary parts.
Multiply by `i` to rotate every point 90° counterclockwise.

```C++
auto x = aix::tensor({1.f, 3.f});
auto y = aix::tensor({2.f, 4.f});
aix::ComplexTensor i{0.f, 1.f};

auto rotated = aix::ComplexTensor{x, y} * i;  // (1, 2) → (-2, 1), (3, 4) → (-4, 3)
```

### Higher-Order Gradients

Include `<AIX/Core/Autograd.hpp>` or `<AIX/AIX.hpp>` to use `aix::grad`.
Given a function, `aix::grad` returns its derivative, which you can evaluate or differentiate again.

```C++
auto f   = [](const aix::Tensor& x) { return x * x * x; };
auto df  = aix::grad(f);    // 3x²
auto d2f = aix::grad(df);   // 6x
auto d3f = aix::grad(d2f);  // 6

auto result = d2f(aix::tensor(3.f));  // 18
```

### Kernel Fusion and Custom Operations

AIX automatically fuses compatible elementwise operations into a single Metal kernel.
For custom operations, supply your own forward and backward functions. The backward function receives
`aix::GradInputs`, defined in `<AIX/Core/AutogradFuncs.hpp>` and available through `<AIX/AIX.hpp>`.
You can reuse a built-in backward rule such as `aix::gradfuncs::mul` for elementwise multiplication
of two inputs with the same shape and dtype.
The [square example](Targets/AIXExamples/CustomOpApp/Main.cpp) uses Metal kernels with a Ref fallback.

```C++
auto f = [](const aix::Tensor& x)
{
    return aix::customOp({x}, squareForward, squareBackward);  // f(x) = x²
};

auto x  = aix::tensor(3.0f, aix::device(device));    // x = 3.0f
auto dx = aix::grad(f)(x);                           // df/dx = 2x = 6
```

# Guidance

`<AIX/AIX.hpp>` includes the tensor API, autograd, `aix::createDevice`, neural network components, optimizers, and version information.
You can also include individual headers such as `<AIX/Core/Core.hpp>` or `<AIX/Devices/Devices.hpp>`.

When building AIX with `add_subdirectory`, link your target to `AIXLib` to inherit the include path and C++20 requirement.
For an installed library, enable C++20, add `<install-prefix>/include` to the compiler's include path and link `AIXLib`.
Both configurations use the uppercase `AIX/` include prefix and the lowercase `aix` namespace.

| Directory | Contents |
|-----------|----------|
| [Core](Targets/AIXLib/Core) | Tensors, device contracts, the default `DeviceRef` implementation, and autograd |
| [Library](Targets/AIXLib/Library) | Neural network components (`NN/`), optimizers (`Optim/`), and optional complex tensors |
| [Devices](Targets/AIXLib/Devices) | Device creation, optional fusion planning, and the Apple Silicon Metal backend with its `<AIX/Devices/Metal/Kernel.hpp>` API |

The following core classes form the foundation of AIX:

- `Tensor:` A multi-dimensional array that supports dynamic computation graphs for all operations.
- `TensorValue:` A non-graph version of Tensor, used for computations on the device.
- `Device:` Interface implemented by the reference and accelerated backends.

All other functionalities in AIX are built upon these three primary classes.

### How to build a custom device for hardware acceleration

Derive a new device from `aix::Device` and implement the operations declared in [Core/Device.hpp](Targets/AIXLib/Core/Device.hpp).

```C++
#include <AIX/AIX.hpp>

class MyDevice : public aix::Device
{
    // Implement your new acceleration device here.
};

int main()
{
    MyDevice device;

    aix::nn::Sequential  model;
    // Add your model layers here

    model.to(device);      // Move the model to the device.
    // ...
}
```

Test each custom device against [DeviceRef](Targets/AIXLib/Core/DeviceRef.cpp). This allows developers to create highly optimized devices without modifying the framework.
In the future, we plan to publish a device leaderboard to showcase performance.

#### Optional kernel fusion

A device can execute operations directly like `DeviceRef`, use its own compiler, or reuse AIX's
[elementwise fusion planner](Targets/AIXLib/Devices/Fusion/Fuse.hpp). To use the planner, include
`<AIX/Devices/Fusion/Fuse.hpp>` explicitly and configure `aix::fuse::FuseEngine` with your device's
buffer binding limit and callbacks.

See how [DeviceMetal configures the planner](Targets/AIXLib/Devices/Metal/DeviceMetal.cpp#L140)
and [generates Metal kernels](Targets/AIXLib/Devices/Metal/KernelGen.cpp#L484).
If the backend cannot handle a group, `emitFused` can return `false` before dispatch so the planner
can replay the original operations through `emitSingle`. The [fallback test](Targets/AIXTests/DeviceTests.cpp#L302)
shows how to accept or decline groups without a GPU.

### How to run tests

Build the project with `AIX_BUILD_TESTS=ON` option. For development, the option is on by default already. If you install AIX to be used as an external library, the option will be OFF by default.

```
$ ./AIXTests
```

### How to run benchmarks

Build the project with `AIX_BUILD_TESTS=ON` option. For development, the option is on by default already.If you install AIX to be used as an external library, the option will be OFF by default.

The benchmark has three modes: Save, Compare and List.

First, run benchmarks to save timings as a base number into a YAML file.
```
$ ./AIXBenchmarks save --file=test.yaml --device=MCS --ic=10000
```

After your source code modifications, run benchmarks to compare with the base numbers.
```
$ ./AIXBenchmarks compare --file=test.yaml --device=MCS --ic=10000
```

You can filter to run specific benchmarks with the --filter parameter 

```
$ ./AIXBenchmarks compare --file=test.yaml --device=MCS --ic=10000 --filter="*matmul*"
```

NOTE: Run the benchmark without any parameters to display all the command-line options.

# Project Build Instructions

`build.py` requires CMake 3.24 or newer on `PATH`. When Ninja is on `PATH`, new builds default to `-DCMAKE_MAKE_PROGRAM=ninja -G Ninja`.

Currently, it has been built on macOS Sonoma and Windows 10 with no issues.

---

From the project's root folder, build all binaries without installing them:

```bash
$ python build.py build release build-rel
```

Add `--install=product-rel` to install the binaries, library and headers in `product-rel` after a successful build.

To use a different compiler or build tool, pass CMake options. Use a separate build directory when changing generators.

```bash
$ python build.py build release build-rel --install=product-rel -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_MAKE_PROGRAM=ninja -G Ninja
```

Note: Run `python build.py` to list commands or `python build.py build --help` to see build options.

### Build Options

Use the following CMake build options to turn ON or OFF in production:

- AIX_BUILD_STATIC
- AIX_BUILD_EXAMPLES
- AIX_BUILD_TESTS

All options are OFF by default. 

Note: If you build AIX using build.py, tests and examples are enabled for development purposes only.

# Versioning

AIX follows semantic versioning (SemVer) with the format MAJOR.MINOR.PATCH:

- MAJOR version for incompatible API changes.
- MINOR version for backward-compatible functionality additions.
- PATCH version for backward-compatible bug fixes.

You can access the version information programmatically:

```C++
#include <AIX/Version.hpp>

// Get version as string.
std::string version = aix::getVersionString();

// Get version components
int major, minor, patch;
aix::getVersion(major, minor, patch);
```

# Citation

If you find the library useful in your research, please consider citing it and use the following BibTex entry:

```
@software{AIX2024,
   title = {{AIX}: A lean C++ machine learning framework},
   author = {Arkin Terli},
   url = {https://github.com/godrays/aix},
   version = {0.1.0},
   year = {2024},
}
```

# License

Copyright © 2024 - Present, Arkin Terli. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the name of Arkin Terli nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
