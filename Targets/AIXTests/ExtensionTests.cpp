//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "Utils.hpp"
#include <aix.hpp>
#if defined(__APPLE__) && defined(__arm64__)
#include <aixDeviceMetal.hpp>
#include <aixDeviceMetalKernel.hpp>
#endif
#include <aixDevices.hpp>
// External includes
#include <doctest/doctest.h>
// System includes
#include <array>
#include <span>
#include <stdexcept>
#include <vector>

using namespace aix;


namespace
{

#if defined(__APPLE__) && defined(__arm64__)
constexpr auto kSquareSource = R"metal(
    #include <metal_stdlib>
    using namespace metal;

    template<typename T>
    kernel void testSquare(device const T* x [[buffer(0)]], device T* y [[buffer(1)]],
                           uint i [[thread_position_in_grid]])
    {
        y[i] = x[i] * x[i];
    }

    template<typename T>
    kernel void testSquareGrad(device const T* x [[buffer(0)]], device const T* dy [[buffer(1)]],
                               device T* dx [[buffer(2)]], uint i [[thread_position_in_grid]])
    {
        dx[i] = (x[i] + x[i]) * dy[i];
    }

    template [[host_name("test_square_f32")]] kernel void testSquare(device const float*, device float*, uint);
    template [[host_name("test_square_f16")]] kernel void testSquare(device const half*, device half*, uint);
    template [[host_name("test_square_grad_f32")]]
    kernel void testSquareGrad(device const float*, device const float*, device float*, uint);
    template [[host_name("test_square_grad_f16")]]
    kernel void testSquareGrad(device const half*, device const half*, device half*, uint);
)metal";

bool canDispatchSquare(const Tensor& x)
{
    return x.device()->type() == DeviceType::kGPU_METAL && x.value().isContiguous() &&
           x.value().size() > 0 && (x.dataType() == DataType::kFloat32 || x.dataType() == DataType::kFloat16);
}

Tensor dispatchSquare(std::span<const Tensor> inputs, const metal::Kernel& f32, const metal::Kernel& f16)
{
    const auto& x = inputs[0];
    const auto& kernel = x.dataType() == DataType::kFloat32 ? f32 : f16;
    Tensor result(x.shape(), device(x.device()).dtype(x.dataType()));
    kernel.dispatch(inputs, {&result, 1}, {x.value().size()}, {1});
    return result;
}
#endif

Tensor square(const Tensor& x)
{
    auto forward = [](std::span<const Tensor> inputs)
    {
        const auto& input = inputs[0];
#if defined(__APPLE__) && defined(__arm64__)
        if (canDispatchSquare(input))
        {
            static const metal::Kernel f32{"test_square_f32", kSquareSource};
            static const metal::Kernel f16{"test_square_f16", kSquareSource};
            return dispatchSquare(inputs, f32, f16);
        }
#endif
        return input * input;
    };
    auto backward = [](std::span<const Tensor> inputs, const Tensor&, const Tensor& seed)
    {
        const auto& input = inputs[0];
        CHECK(seed.dataType() == input.dataType());
#if defined(__APPLE__) && defined(__arm64__)
        if (canDispatchSquare(input) && seed.value().isContiguous() &&
            seed.dataType() == input.dataType() && seed.shape() == input.shape())
        {
            static const metal::Kernel f32{"test_square_grad_f32", kSquareSource};
            static const metal::Kernel f16{"test_square_grad_f16", kSquareSource};
            return std::vector<Tensor>{dispatchSquare(std::array{input, seed}, f32, f16)};
        }
#endif
        return std::vector<Tensor>{((input + input) * seed).to(input.dataType())};
    };
    return customOp({x}, forward, backward);
}

}  // namespace


TEST_CASE("Extension - custom operation rejects undefined inputs and non-fresh outputs")
{
    auto x = ones({2});
    auto backward = [](auto, const Tensor&, const Tensor&) { return std::vector<Tensor>{}; };
    auto alias = [](auto inputs) { return inputs[0].reshape({1, 2}); };
    CHECK_THROWS_WITH_AS(customOp({x, Tensor{}}, alias, backward), doctest::Contains("input 1"), std::invalid_argument);
    CHECK_THROWS_AS(customOp({x}, alias, backward), std::invalid_argument);
    CHECK_THROWS_AS(customOp({x}, [](auto) { return Tensor{}; }, backward), std::invalid_argument);
    CHECK_THROWS_AS(customOp({x}, [](auto) { return ones({2}, requireGrad(true)); }, backward), std::invalid_argument);
}


TEST_CASE("Extension - custom operation square matches built-in multiplication")
{
    auto x = tensor({-2.f, 0.f, 0.5f, 3.f}, requireGrad(true));
    auto y = square(x);
    CheckVectorApproxValues(y, x * x);
    y.backward(tensor({0.5f, 2.f, -1.f, -2.f}));
    CheckVectorApproxValues(x.grad(), tensor({-2.f, 0.f, -1.f, -12.f}).value());
}


TEST_CASE("Extension - custom operation square receives a Float16 gradient from mixed-precision cat")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto backend = createDevice(type);
        if (!backend) continue;
        auto x = tensor({1.f, 2.f, 3.f}, device(backend).dtype(DataType::kFloat16).requireGrad(true));
        auto y = cat({ones({1}, device(backend)), square(x)}, 0);
        REQUIRE(y.dataType() == DataType::kFloat32);
        y.backward(tensor({0.f, 1.f, 2.f, 3.f}, device(backend)));
        CheckVectorApproxValues(x.grad(), tensor({2.f, 8.f, 18.f}, dtype(DataType::kFloat16)).value());
    }
}


TEST_CASE("Extension - custom operation trains with SGD against a built-in CPU reference")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto backend = createDevice(type);
        if (!backend) continue;
        auto weight = tensor(1.f, device(backend).requireGrad(true));
        auto reference = tensor(1.f, requireGrad(true));
        optim::SGD optimizer(std::vector<Tensor>{weight, reference}, 0.02f);
        float previousLoss = 10.f;
        for (int step = 0; step < 6; ++step)
        {
            auto error = square(weight) - 4.f;
            auto loss = error * error;
            auto expectedError = reference * reference - 4.f;
            optimizer.zeroGrad();
            loss.backward();
            (expectedError * expectedError).backward();
            optimizer.step();
            backend->synchronize();
            CHECK(weight.grad().item<float>() == Approx(reference.grad().item<float>()));
            CHECK(weight.value().item<float>() == Approx(reference.value().item<float>()));
            CHECK(weight.value().item<float>() > 1.f);
            CHECK(loss.value().item<float>() < previousLoss);
            previousLoss = loss.value().item<float>();
        }
    }
}


#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("DeviceMetal custom operation specializes square shaders and reuses pipelines")
{
    auto gpu = createDevice(DeviceType::kGPU_METAL);
    if (!gpu) return;
    auto& backend = dynamic_cast<metal::DeviceMetal&>(*gpu);
    CHECK(backend.customPipelineCount() == 0);
    size_t pipelines = 0;
    for (auto type : {DataType::kFloat32, DataType::kFloat16})
    {
        const double tolerance = type == DataType::kFloat16 ? 1e-2 : 1e-5;
        auto opt = device(gpu).dtype(type);
        auto x = tensor({9.f, -3.f, 0.5f, 2.f, 7.f}, opt.requireGrad(true));
        auto view = (x + 1.f).slice(0, 1, 4);
        {
            NoGradGuard guard;
            auto prediction = square(view);
            CHECK_FALSE(prediction.isRequireGrad());
            CheckVectorApproxValues(prediction, tensor({4.f, 2.25f, 9.f}, dtype(type)), tolerance);
        }
        CHECK(backend.customPipelineCount() == pipelines + 1);

        auto seed = tensor({0.f, 3.f, -0.5f, 2.f}, device(gpu).dtype(type)).slice(0, 1, 4);
        for (int i = 0; i < 2; ++i)
        {
            x.zeroGrad();
            auto result = square(view) - 1.f;
            result.backward(seed);
            CHECK(backend.customPipelineCount() == pipelines + 2);
            CheckVectorApproxValues(result, tensor({3.f, 1.25f, 8.f}, dtype(type)), tolerance);
            CheckVectorApproxValues(x.grad(), tensor({0.f, -12.f, -1.5f, 12.f, 0.f}, dtype(type)).value(), tolerance);
        }
        pipelines += 2;
    }
}


TEST_CASE("DeviceMetal custom operation handles strided inputs and broadcast or strided seeds")
{
    auto gpu = createDevice(DeviceType::kGPU_METAL);
    if (!gpu) return;
    auto& backend = dynamic_cast<metal::DeviceMetal&>(*gpu);
    auto x = tensor({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3}, device(gpu).requireGrad(true));
    auto transposed = square(x.transpose(0, 1));
    transposed.backward(onesLike(transposed));
    CHECK(backend.customPipelineCount() == 0);
    CheckVectorApproxValues(transposed, tensor({1.f, 16.f, 4.f, 25.f, 9.f, 36.f}, {3, 2}));
    CheckVectorApproxValues(x.grad(), tensor({2.f, 4.f, 6.f, 8.f, 10.f, 12.f}, {2, 3}).value());

    x.zeroGrad();
    auto y = square(x);
    y.sum().backward();
    CheckVectorApproxValues(x.grad(), tensor({2.f, 4.f, 6.f, 8.f, 10.f, 12.f}, {2, 3}).value());
    x.zeroGrad();
    auto seed = tensor({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {3, 2}, device(gpu)).transpose(0, 1);
    y.backward(seed);
    CheckVectorApproxValues(x.grad(), tensor({2.f, 12.f, 30.f, 16.f, 40.f, 72.f}, {2, 3}).value());
    CHECK(backend.customPipelineCount() == 1);
}
#endif
