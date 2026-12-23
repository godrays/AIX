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
#include <AIX/AIX.hpp>
#if defined(__APPLE__) && defined(__arm64__)
#include "Devices/Metal/DeviceMetal.hpp"
#include <AIX/Devices/Metal/Kernel.hpp>
#endif
// External includes
#include <doctest/doctest.h>
// System includes
#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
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
    return x.device()->type() == DeviceType::kGPU_METAL && x.value().isContiguous() && x.value().size() > 0 &&
           (x.dataType() == DataType::kFloat32 || x.dataType() == DataType::kFloat16);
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
    auto backward = [](const GradInputs& g)
    {
        const auto& input = g.inputs[0];
        const auto& seed = g.gradOutputs[0];
        CHECK(seed.dataType() == input.dataType());
#if defined(__APPLE__) && defined(__arm64__)
        if (!isGradEnabled() && canDispatchSquare(input) && seed.value().isContiguous() &&
            seed.dataType() == input.dataType() && seed.shape() == input.shape())
        {
            static const metal::Kernel f32{"test_square_grad_f32", kSquareSource};
            static const metal::Kernel f16{"test_square_grad_f16", kSquareSource};
            return TensorList{dispatchSquare(std::array{input, seed}, f32, f16)};
        }
#endif
        return TensorList{((input + input) * seed).to(input.dataType())};
    };
    return customOp({x}, forward, backward);
}

struct CustomGradFixture
{
    TensorOptions options;
    double tolerance;

    TensorOptions tracked() const
    {
        auto result = options;
        return result.requireGrad(true);
    }

    static double read(const TensorValue& value, size_t i)
    {
        switch (value.dataType())
        {
            case DataType::kFloat64:
                return value.data<double>()[i];
            case DataType::kFloat32:
                return value.data<float>()[i];
            case DataType::kFloat16:
                return value.data<float16_t>()[i].toFloat32();
            case DataType::kBFloat16:
                return value.data<bfloat16_t>()[i].toFloat32();
            default:
                FAIL("Unexpected custom gradient dtype");
                return 0.;
        }
    }

    void check(const TensorValue& value, const Shape& shape, std::initializer_list<double> expected,
               bool exact = false) const
    {
        REQUIRE(value.device() == options.m_device);
        REQUIRE(value.dataType() == options.m_dtype);
        REQUIRE(value.shape() == shape);
        REQUIRE(value.size() == expected.size());
        const auto dense = value.contiguous();
        value.device()->synchronize();
        size_t i = dense.storageOffset();
        for (double wanted : expected)
        {
            const double actual = read(dense, i++);
            CAPTURE(actual);
            CAPTURE(wanted);
            CHECK(std::abs(actual - wanted) <= (exact ? 0. : tolerance) * std::max(1., std::abs(wanted)));
        }
    }

    void check(const Tensor& value, const Shape& shape, std::initializer_list<double> expected,
               bool exact = false) const
    {
        REQUIRE(value.isDefined());
        check(value.value(), shape, expected, exact);
    }
};

void forCustomGradTypes(auto test)
{
    const auto run = [&](DeviceType type)
    {
        auto backend = createDevice(type);
        REQUIRE(backend);
        REQUIRE(backend->type() == type);
        CAPTURE(backend->name());
        constexpr std::pair<DataType, double> types[]{
            {DataType::kFloat64, 1e-9},
            {DataType::kFloat32, 1e-5},
            {DataType::kFloat16, 1e-2},
            {DataType::kBFloat16, 3e-2},
        };
        for (const auto [dtype, tolerance] : types)
        {
            if (type == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(static_cast<int>(dtype));
            test(CustomGradFixture{device(backend).dtype(dtype), tolerance});
        }
    };
    SUBCASE("Ref")
    {
        run(DeviceType::kRef);
    }
#if defined(__APPLE__) && defined(__arm64__)
    SUBCASE("Metal")
    {
        run(DeviceType::kGPU_METAL);
    }
#endif
}

void checkCustomMode(bool enabled, bool nested)
{
    CHECK(isGradEnabled() == enabled);
    CHECK(detail::currentGradState().recordNested == nested);
}

void checkSavedView(const Tensor& handle, const Tensor& original, bool recorded, bool eligible)
{
    REQUIRE(handle.isDefined());
    CHECK((&handle.value() == &original.value()) == recorded);
    CHECK(handle.isRequireGrad() == (recorded ? original.isRequireGrad() : eligible));
    CHECK(handle.value().storage() == original.value().storage());
    CHECK(handle.value().storageOffset() == original.value().storageOffset());
    CHECK(handle.value().strides() == original.value().strides());
    CHECK(handle.shape() == original.shape());
    CHECK(handle.dataType() == original.dataType());
    CHECK(handle.device() == original.device());
    if (!recorded)
        CHECK(detail::GradAccess::node(handle)->m_inputs.empty());
}

TensorList freshSplit(Tensors a, ssize_t first)
{
    const auto left = a[0].slice(0, 0, first);
    const auto right = a[0].slice(0, first);
    return {left + zerosLike(left), right + zerosLike(right)};
}

struct CallbackError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

} // namespace

TEST_CASE("Extension - custom operation rejects undefined inputs and non-fresh outputs")
{
    auto x = ones({2});
    auto backward = [](const GradInputs&) { return TensorList{}; };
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
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto backend = createDevice(type);
        if (!backend)
            continue;
        auto x = tensor({1.f, 2.f, 3.f}, device(backend).dtype(DataType::kFloat16).requireGrad(true));
        auto y = cat({ones({1}, device(backend)), square(x)}, 0);
        REQUIRE(y.dataType() == DataType::kFloat32);
        y.backward(tensor({0.f, 1.f, 2.f, 3.f}, device(backend)));
        CheckVectorApproxValues(x.grad(), tensor({2.f, 8.f, 18.f}, dtype(DataType::kFloat16)).value());
    }
}

TEST_CASE("Extension - custom operation trains with SGD against a built-in operation on Ref")
{
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto backend = createDevice(type);
        if (!backend)
            continue;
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
    if (!gpu)
        return;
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
    if (!gpu)
        return;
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

TEST_CASE("Autograd custom - square records connected input and seed VJPs")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto tracked = f.tracked();
        const auto x = tensor(3.f, tracked), d = tensor(2.f, tracked), h = tensor(5.f, f.options);
#if defined(__APPLE__) && defined(__arm64__)
        auto* gpu = dynamic_cast<metal::DeviceMetal*>(x.device());
        const size_t before = gpu ? gpu->customPipelineCount() : 0;
        const size_t kernels = canDispatchSquare(x) ? 1 : 0;
#endif
        const auto y = square(x);
        f.check(y, {}, {9});
#if defined(__APPLE__) && defined(__arm64__)
        if (gpu)
            CHECK(gpu->customPipelineCount() == before + kernels);
#endif
        f.check(grad(y, x, d), {}, {12});
#if defined(__APPLE__) && defined(__arm64__)
        if (gpu)
            CHECK(gpu->customPipelineCount() == before + 2 * kernels);
#endif
        const auto g = grad(y, x, d, createGraph(true));
        REQUIRE(g.isRequireGrad());
        f.check(g, {}, {12});
        const auto vjp = grad(g, {x, d}, h);
        REQUIRE(vjp.size() == 2);
        f.check(vjp[0], {}, {20}); // 2*d*h
        f.check(vjp[1], {}, {30}); // 2*x*h
#if defined(__APPLE__) && defined(__arm64__)
        if (gpu)
            CHECK(gpu->customPipelineCount() == before + 2 * kernels);
#endif
    });
}

TEST_CASE("Autograd custom - composed square differentiates through fourth order")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto fourthPower = [](const Tensor& x) { return square(square(x)); };
        const auto first = grad(fourthPower);
        const auto second = grad(first);
        const auto third = grad(second);
        const auto fourth = grad(third);

        const auto x = tensor(2.f, f.tracked());
        f.check(fourthPower(x), {}, {16});
        f.check(first(x), {}, {32});
        f.check(second(x), {}, {48});
        f.check(third(x), {}, {48});
        f.check(fourth(x), {}, {24});
    });
}

TEST_CASE("Autograd custom - callback gets detached views and retained optional inputs")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor({9.f, 2.f, 9.f, 4.f}, f.tracked());
        const auto view = x.slice(0, 1, 4, 2);
        const auto weight = tensor({3.f, 5.f}, f.options);
        const auto ignored = tensor(9.f, f.options);
        const auto seed = tensor({9.f, 3.f, 9.f, 2.f}, f.tracked()).slice(0, 1, 4, 2);
        weight.retainGrad();
        int forwards = 0, backwards = 0;
        Tensor y;
        y = Tensor::customOp({view, weight, ignored},
                             [&](Tensors a)
        {
            ++forwards;
            checkCustomMode(false, false);
            REQUIRE(a.size() == 3);
            CHECK(&a[0].value() == &view.value());
            return a[0] * a[1];
        }, [&](const GradInputs& g) -> TensorList
        {
            ++backwards;
            checkCustomMode(false, false);
            REQUIRE(g.inputs.size() == 3);
            REQUIRE(g.needsGrad.size() == 3);
            CHECK(g.needsGrad[0] == 1);
            CHECK(g.needsGrad[1] == (backwards == 2));
            CHECK(g.needsGrad[2] == 0);
            const auto& incoming = g.gradOutputs[0];
            checkSavedView(g.inputs[0], view, false, true);
            checkSavedView(g.inputs[1], weight, false, true);
            checkSavedView(g.inputs[2], ignored, false, false);
            checkSavedView(g.outputs[0], y, false, false);
            checkSavedView(incoming, seed, false, false);
            return {g.inputs[1] * incoming, g.needsGrad[1] ? g.inputs[0] * incoming : Tensor{}, {}};
        });
        CHECK(forwards == 1);
        CHECK(backwards == 0);
        CHECK_FALSE(weight.isRequireGrad());
        REQUIRE(view.value().strides() == Stride{2});
        REQUIRE(view.value().storageOffset() == 1);
        f.check(grad(y, x, seed), {4}, {0, 9, 0, 10});
        CHECK(backwards == 1);
        f.check(x.grad(), {4}, {0, 0, 0, 0}, true);
        f.check(weight.grad(), {2}, {0, 0}, true);
        y.backward(seed);
        CHECK(backwards == 2);
        f.check(x.grad(), {4}, {0, 9, 0, 10});
        f.check(weight.grad(), {2}, {6, 8});
        f.check(seed, {2}, {3, 2}, true);
        checkCustomMode(true, false);
    });
}

TEST_CASE("Autograd custom - input vectors and subspans can expire before backward")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor(2.f, f.tracked());
        const auto w = tensor(3.f, f.tracked());
        auto multiply = [](Tensors a) { return a[0] * a[1]; };
        const auto y = customOp(TensorList{x, w}, multiply, gradfuncs::mul);
        const auto dx = grad(y, x, createGraph(true));
        f.check(dx, {}, {3});
        f.check(grad(dx, w), {}, {1});

        TensorList outputs;
        {
            const TensorList inputs{Tensor{}, w, x};
            outputs = Tensor::customOp(Tensors{inputs}.subspan(1), [&](Tensors a) { return TensorList{multiply(a)}; },
                                       gradfuncs::mul);
        }
        REQUIRE(outputs.size() == 1);
        outputs[0].backward();
        f.check(x.grad(), {}, {3});
        f.check(w.grad(), {}, {2});
    });
}

TEST_CASE("Autograd custom - single Tensor and singleton list share the same backward callback")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor({3.f}, f.tracked());
        const auto seed = tensor({2.f}, f.tracked());
        int forwards = 0, backwards = 0;
        auto forward = [&](Tensors a)
        {
            ++forwards;
            checkCustomMode(false, false);
            REQUIRE(a.size() == 1);
            CHECK(&a[0].value() == &x.value());
            return a[0] * a[0];
        };
        auto listForward = [&](Tensors a) { return TensorList{forward(a)}; };
        auto backward = [&](const GradInputs& g) -> TensorList
        {
            ++backwards;
            REQUIRE(g.inputs.size() == 1);
            REQUIRE(g.outputs.size() == 1);
            REQUIRE(g.gradOutputs.size() == 1);
            REQUIRE(g.needsGrad.size() == 1);
            CHECK(g.needsGrad[0] == 1);
            checkSavedView(g.inputs[0], x, isGradEnabled(), true);
            return {(g.inputs[0] + g.inputs[0]) * g.gradOutputs[0]};
        };
        static_assert(std::is_same_v<decltype(customOp({x}, forward, backward)), Tensor>);
        static_assert(std::is_same_v<decltype(customOp({x}, listForward, backward)), TensorList>);
        static_assert(std::is_same_v<decltype(Tensor::customOp({x}, listForward, backward)), TensorList>);

        auto list = Tensor::customOp({x}, listForward, backward);
        REQUIRE(list.size() == 1);
        CHECK(forwards == 1);
        CHECK(backwards == 0);
        list[0].backward(seed);
        CHECK(backwards == 1);
        f.check(x.grad(), {1}, {12});

        const auto y = customOp({x}, forward, backward);
        CHECK(forwards == 2);
        CHECK_FALSE(detail::GradAccess::node(y)->m_multiOutput);
        CHECK_FALSE(detail::GradAccess::node(list[0])->m_multiOutput);
        f.check(grad(y, x, seed), {1}, {12});
        CHECK(backwards == 2);
        const auto first = grad(y, x, seed, createGraph(true));
        CHECK(backwards == 3);
        f.check(first, {1}, {12});
        const auto second = grad(first, {x, seed}, onesLike(first));
        REQUIRE(second.size() == 2);
        f.check(second[0], {1}, {4});
        f.check(second[1], {1}, {6});
        CHECK(backwards == 3);
        f.check(x.grad(), {1}, {12}, true);
        checkCustomMode(true, false);
    });
}

TEST_CASE("Autograd custom - unequal split keeps ordered slots and survives dropping sibling zero")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
        const auto d0 = tensor({5.f}, f.options), d1 = tensor({6.f, 7.f, 8.f}, f.options);
        std::array<std::weak_ptr<TensorStorage>, 2> storage;
        int forwards = 0, backwards = 0;
        const auto split = [&](const Tensor& input)
        {
            return customOp({input},
                            [&](Tensors a)
            {
                ++forwards;
                checkCustomMode(false, false);
                auto result = freshSplit(a, 1);
                for (size_t i = 0; i < result.size(); ++i)
                {
                    CHECK(result[i].value().storage() != a[0].value().storage());
                    storage[i] = result[i].value().storage();
                }
                CHECK(result[0].value().storage() != result[1].value().storage());
                return result;
            }, [&](const GradInputs& g) -> TensorList
            {
                ++backwards;
                checkCustomMode(false, false);
                REQUIRE(g.inputs.size() == 1);
                REQUIRE(g.outputs.size() == 2);
                REQUIRE(g.gradOutputs.size() == 2);
                REQUIRE(g.needsGrad.size() == 1);
                CHECK(g.needsGrad[0] == 1);
                CHECK(g.inputs[0].isRequireGrad());
                CHECK(detail::GradAccess::node(g.inputs[0])->m_inputs.empty());
                for (size_t i = 0; i < g.outputs.size(); ++i)
                {
                    CHECK(g.outputs[i].value().storage() == storage[i].lock());
                    CHECK_FALSE(g.outputs[i].isRequireGrad());
                    CHECK_FALSE(g.gradOutputs[i].isRequireGrad());
                }
                if (backwards == 1)
                    f.check(g.gradOutputs[1], {3}, {0, 0, 0}, true);
                if (backwards == 2)
                    f.check(g.gradOutputs[0], {1}, {5}, true);
                if (backwards == 3)
                    f.check(g.gradOutputs[0], {1}, {10}, true);
                if (backwards == 4)
                    f.check(g.gradOutputs[0], {1}, {0}, true);
                return {cat({g.gradOutputs[0], g.gradOutputs[1]}, 0)};
            });
        };

        const auto s = split(x);
        REQUIRE(s.size() == 2);
        CHECK(forwards == 1);
        CHECK(backwards == 0);
        const auto& n0 = detail::GradAccess::node(s[0]);
        const auto& n1 = detail::GradAccess::node(s[1]);
        REQUIRE(n0->m_multiOutput);
        CHECK(n0->m_multiOutput == n1->m_multiOutput);
        CHECK_FALSE(n0.owner_before(n1));
        CHECK_FALSE(n1.owner_before(n0));
        CHECK(n0.get() != n1.get());
        CHECK(n0->m_inputs.size() == 1);
        CHECK(n1->m_inputs.empty());
        CHECK(static_cast<bool>(n0->m_customBackward));
        CHECK_FALSE(static_cast<bool>(n1->m_customBackward));
        f.check(s[0], {1}, {1}, true);
        f.check(s[1], {3}, {2, 3, 4}, true);

        f.check(grad(s[0], x, d0), {4}, {5, 0, 0, 0}, true);
        CHECK(backwards == 1);
        f.check(grad({s[1], s[0]}, {x}, {d1, d0}).at(0), {4}, {5, 6, 7, 8}, true);
        CHECK(backwards == 2);
        const auto targets = grad(s[1], {s[0], s[1], s[1]}, d1);
        REQUIRE(targets.size() == 3);
        f.check(targets[0], {1}, {0}, true);
        f.check(targets[1], {3}, {6, 7, 8}, true);
        CHECK(&targets[1].value() == &targets[2].value());
        CHECK(backwards == 2); // No call for target-only paths.
        const auto combined = grad({s[0], s[1], s[0]}, {s[1], x, s[0]}, {d0, d1, d0});
        REQUIRE(combined.size() == 3);
        f.check(combined[0], {3}, {6, 7, 8}, true);
        f.check(combined[1], {4}, {10, 6, 7, 8}, true);
        f.check(combined[2], {1}, {10}, true);
        CHECK(backwards == 3);
        f.check(x.grad(), {4}, {0, 0, 0, 0}, true);
        f.check(d0, {1}, {5}, true);

        const auto fresh = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
        auto second = split(fresh).at(1);
        CHECK(forwards == 2);
        CHECK_FALSE(storage[0].expired());
        CHECK_FALSE(storage[1].expired());
        second.retainGrad();
        second.backward(d1);
        CHECK(backwards == 4);
        f.check(fresh.grad(), {4}, {0, 6, 7, 8}, true);
        f.check(second.grad(), {3}, {6, 7, 8}, true);
        second = {};
        CHECK(storage[0].expired());
        CHECK(storage[1].expired());
        checkCustomMode(true, false);
    });
}

TEST_CASE("Autograd custom - shared square and split run once in either branch order")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        for (bool customSquare : {false, true})
        {
            for (bool reversed : {false, true})
            {
                CAPTURE(customSquare);
                CAPTURE(reversed);
                const auto x = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
                int squareCalls = 0, splitCalls = 0;
                const auto u = customSquare ? customOp({x, x}, [](Tensors a) { return a[0] * a[1]; },
                                                       [&](const GradInputs& g)
                {
                    ++squareCalls;
                    REQUIRE(g.inputs.size() == 2);
                    REQUIRE(g.needsGrad.size() == 2);
                    CHECK(g.needsGrad[0] == 1);
                    CHECK(g.needsGrad[1] == 1);
                    CHECK(g.inputs[0].value().storage() == g.inputs[1].value().storage());
                    return gradfuncs::mul(g);
                })
                                            : x * x;
                auto s = customOp({u}, [](Tensors a) { return freshSplit(a, 2); }, [&](const GradInputs& g)
                {
                    ++splitCalls;
                    REQUIRE(g.gradOutputs.size() == 2);
                    return TensorList{cat({g.gradOutputs[0], g.gradOutputs[1]}, 0)};
                });
                REQUIRE(s.size() == 2);
                const auto a = u.sum(), b = s[0].sum();
                auto loss = reversed ? b + a : a + b;
                const auto unrelated = tensor(3.f, f.tracked());
                f.check(grad(loss + unrelated, unrelated), {}, {1});
                CHECK(squareCalls == 0);
                CHECK(splitCalls == 0);

                const auto gradients = grad(loss, {u, x});
                REQUIRE(gradients.size() == 2);
                f.check(gradients[0], {4}, {2, 2, 1, 1}, true);
                f.check(gradients[1], {4}, {4, 8, 6, 8}, true);
                CHECK(squareCalls == (customSquare ? 1 : 0));
                CHECK(splitCalls == 1);
                u.retainGrad();
                s[0].retainGrad();
                s[1].retainGrad();
                loss.backward();
                f.check(u.grad(), {4}, {2, 2, 1, 1}, true);
                f.check(x.grad(), {4}, {4, 8, 6, 8}, true);
                f.check(s[0].grad(), {2}, {1, 1}, true);
                f.check(s[1].grad(), {2}, {0, 0}, true);
                CHECK(squareCalls == (customSquare ? 2 : 0));
                CHECK(splitCalls == 2);

                (b + b + s[1].sum()).backward();
                f.check(s[0].grad(), {2}, {3, 3}, true);
                f.check(s[1].grad(), {2}, {1, 1}, true);
                CHECK(s[0].grad().storage() != s[1].grad().storage());
                CHECK(squareCalls == (customSquare ? 3 : 0));
                CHECK(splitCalls == 3);
            }
        }
    });
}

TEST_CASE("Autograd custom - recorded split and unequal cat retain higher derivative paths")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto tracked = f.tracked();
        const auto x = tensor({1.f, 2.f, 3.f, 4.f}, tracked);
        int splitCalls = 0, catCalls = 0;
        const auto s = customOp({x}, [](Tensors a) { return freshSplit(a, 2); }, [&](const GradInputs& g)
        {
            ++splitCalls;
            REQUIRE(g.gradOutputs.size() == 2);
            if (splitCalls == 1)
            {
                checkCustomMode(true, true);
                CHECK(g.gradOutputs[0].isRequireGrad());
                CHECK(g.gradOutputs[1].isRequireGrad());
            }
            return TensorList{cat({g.gradOutputs[0], g.gradOutputs[1]}, 0)};
        });
        REQUIRE(s.size() == 2);
        const auto dx = grad((s[0] * s[0]).sum() + (s[1] * s[1]).sum(), x, createGraph(true));
        CHECK(splitCalls == 1);
        f.check(dx, {4}, {2, 4, 6, 8});
        const auto v = tensor({5.f, 6.f, 7.f, 8.f}, f.options);
        f.check(grad(dx, x, v), {4}, {10, 12, 14, 16}); // 2*v
        CHECK(splitCalls == 2);

        const auto a = tensor({1.f}, tracked), b = tensor({2.f, 3.f}, tracked);
        const auto c = tensor({4.f, 5.f, 6.f}, tracked);
        const auto y = customOp({a, b, c}, [](Tensors in) { return cat(TensorList(in.begin(), in.end()), 0); },
                                [&](const GradInputs& g)
        {
            ++catCalls;
            REQUIRE(g.needsGrad.size() == 3);
            CHECK(g.needsGrad[0] == 1);
            CHECK(g.needsGrad[1] == (catCalls == 1 ? 0 : 1));
            CHECK(g.needsGrad[2] == (catCalls == 1 ? 0 : 1));
            if (catCalls == 1)
            {
                checkSavedView(g.inputs[0], a, true, true);
                checkSavedView(g.inputs[1], b, true, true);
                checkSavedView(g.inputs[2], c, true, true);
            }
            return gradfuncs::cat(g, 0);
        });
        f.check(y, {6}, {1, 2, 3, 4, 5, 6});
        const auto da = grad((y * y).sum(), a, createGraph(true));
        CHECK(catCalls == 1);
        f.check(da, {1}, {2});
        const auto next = grad(da, {a, b, c}, tensor({7.f}, f.options));
        REQUIRE(next.size() == 3);
        f.check(next[0], {1}, {14}); // 2*v
        f.check(next[1], {2}, {0, 0}, true);
        f.check(next[2], {3}, {0, 0, 0}, true);
        CHECK(catCalls == 2);
    });
}

TEST_CASE("Autograd custom - a dropped sibling stays connected without an ownership cycle")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        std::weak_ptr<int> capture;
        std::weak_ptr<TensorStorage> input, seed;
        std::array<std::weak_ptr<TensorStorage>, 2> outputs;
        int calls = 0;
        Tensor dx;
        {
            auto token = std::make_shared<int>(42);
            capture = token;
            const auto x = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
            const auto d = onesLike(x, true);
            input = x.value().storage();
            seed = d.value().storage();
            auto s = customOp({x}, [](Tensors a) { return TensorList{a[0] * a[0], a[0] + zerosLike(a[0])}; },
                              [&, token](const GradInputs& g) -> TensorList
            {
                ++calls;
                CHECK(*token == 42);
                REQUIRE(g.outputs.size() == 2);
                REQUIRE(g.gradOutputs.size() == 2);
                const auto& saved = g.outputs[1];
                CHECK(saved.value().storage() == outputs[1].lock());
                f.check(saved, {4}, {1, 2, 3, 4}, true);
                if (calls == 1)
                {
                    checkCustomMode(true, true);
                    CHECK(saved.isRequireGrad());
                    f.check(g.gradOutputs[1], {4}, {0, 0, 0, 0}, true);
                }
                return {(saved + saved) * g.gradOutputs[0] + g.gradOutputs[1]};
            });
            token.reset();
            REQUIRE(s.size() == 2);
            outputs[0] = s[0].value().storage();
            outputs[1] = s[1].value().storage();
            s.pop_back();
            CHECK_FALSE(outputs[1].expired());
            {
                NoGradGuard outer;
                dx = grad(s[0], x, d, createGraph(true));
                checkCustomMode(false, false);
            }
            CHECK(calls == 1);
            f.check(dx, {4}, {2, 4, 6, 8});
            const auto v = tensor({5.f, 6.f, 7.f, 8.f}, f.options);
            f.check(grad(dx, x, v), {4}, {10, 12, 14, 16});
            CHECK(calls == 2);
        }
        CHECK_FALSE(input.expired());
        CHECK_FALSE(seed.expired());
        CHECK_FALSE(outputs[0].expired());
        CHECK_FALSE(outputs[1].expired());
        CHECK_FALSE(capture.expired());
        dx = {};
        CHECK(input.expired());
        CHECK(seed.expired());
        CHECK(outputs[0].expired());
        CHECK(outputs[1].expired());
        CHECK(capture.expired());
        checkCustomMode(true, false);
    });
}

TEST_CASE("Autograd custom - forward enforces freshness and preserves fresh mixed sibling metadata")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        auto other = createDevice(DeviceType::kRef);
        REQUIRE(other);
        const auto x = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
        const auto plain = tensor({1.f, 2.f, 3.f, 4.f}, f.options);
        const auto ignored = [](const GradInputs&) -> TensorList
        { throw std::logic_error("A graphless result must not run its custom callback"); };
        const auto forward = [](Tensors a) { return freshSplit(a, 1); };
        auto live = customOp({x}, forward, ignored);
        REQUIRE(live.size() == 2);
        live[1].requireGrad(false);

        const auto rejects = [&](auto invalidForward, const char* message)
        {
            CHECK_THROWS_WITH_AS(customOp({x}, invalidForward, ignored), doctest::Contains(message),
                                 std::invalid_argument);
            checkCustomMode(true, false);
        };
        rejects([](Tensors) { return TensorList{}; }, "nonempty");
        rejects([](Tensors a) { return TensorList{a[0] * a[0], {}}; }, "defined, fresh non-trainable");
        rejects([](Tensors a) { return TensorList{a[0] * a[0], onesLike(a[0], true)}; }, "defined, fresh "
                                                                                         "non-trainable");
        rejects([](Tensors a) { return TensorList{a[0] * a[0], a[0].slice(0, 1, 4)}; }, "aliases input 0");
        rejects([](Tensors a)
        {
            const auto value = a[0] * a[0];
            return TensorList{value.slice(0, 0, 1), value.slice(0, 1, 4)};
        }, "aliases output 0");
        rejects([&](Tensors a) { return TensorList{a[0] * a[0], live[1]}; }, "defined, fresh non-trainable");
        rejects([](Tensors) { return Tensor{}; }, "defined, fresh non-trainable");
        rejects([](Tensors a) { return onesLike(a[0], true); }, "defined, fresh non-trainable");
        rejects([&](Tensors) { return live[1]; }, "defined, fresh non-trainable");
        CHECK_FALSE(live[1].isRequireGrad());
        int invalidForwards = 0;
        CHECK_THROWS_WITH_AS(customOp({x, {}},
                                      [&](Tensors)
        {
            ++invalidForwards;
            return Tensor{};
        }, ignored),
                             doctest::Contains("undefined input 1"), std::invalid_argument);
        CHECK(invalidForwards == 0);
        checkCustomMode(true, false);

        const auto altType = x.dataType() == DataType::kFloat32 ? DataType::kFloat16 : DataType::kFloat32;
        const CustomGradFixture mixed{device(other).dtype(altType), f.tolerance};
        std::weak_ptr<TensorStorage> saved;
        const auto distinct = customOp({x},
                                       [&](Tensors a)
        {
            const auto strided = tensor({9.f, 2.f, 9.f, 4.f}, mixed.options).slice(0, 1, 4, 2);
            saved = strided.value().storage();
            return TensorList{a[0] * a[0], strided};
        }, [&](const GradInputs& g) -> TensorList
        {
            REQUIRE(g.outputs.size() == 2);
            REQUIRE(g.gradOutputs.size() == 2);
            CHECK(g.outputs[1].value().storage() == saved.lock());
            CHECK(g.outputs[1].value().storageOffset() == 1);
            CHECK(g.outputs[1].value().strides() == Stride{2});
            mixed.check(g.outputs[1], {2}, {2, 4}, true);
            mixed.check(g.gradOutputs[1], {2}, {0, 0}, true);
            return {(g.inputs[0] + g.inputs[0]) * g.gradOutputs[0]};
        });
        REQUIRE(distinct.size() == 2);
        CHECK(distinct[1].value().storage() == saved.lock());
        CHECK(distinct[1].value().storageOffset() == 1);
        CHECK(distinct[1].value().strides() == Stride{2});
        f.check(grad(distinct[0], x, onesLike(distinct[0])), {4}, {2, 4, 6, 8});

        TensorList suppressed;
        {
            NoGradGuard outer;
            suppressed = customOp({x}, forward, ignored);
            checkCustomMode(false, false);
        }
        auto constants = customOp({plain}, forward, ignored);
        REQUIRE(constants.size() == 2);
        REQUIRE(suppressed.size() == 2);
        for (size_t i = 0; i < constants.size(); ++i)
        {
            CHECK_FALSE(constants[i].isRequireGrad());
            CHECK_FALSE(suppressed[i].isRequireGrad());
            CHECK_FALSE(detail::GradAccess::node(constants[i])->m_multiOutput);
            CHECK_FALSE(detail::GradAccess::node(suppressed[i])->m_multiOutput);
            constants[i].backward(onesLike(constants[i]));
            CHECK_THROWS_WITH_AS(suppressed[i].backward(onesLike(suppressed[i])),
                                 doctest::Contains("no autograd history"), std::runtime_error);
            checkCustomMode(true, false);
        }
    });
}

TEST_CASE("Autograd custom - malformed results validate every slot before propagation")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        auto other = createDevice(DeviceType::kRef);
        REQUIRE(other);
        REQUIRE(other.get() != f.options.m_device);
        auto x = tensor(2.f, f.tracked());
        auto z = tensor(3.f, f.tracked());
        x.grad().fill(8.f);
        z.grad().fill(9.f);
        int upstream = 0;
        const auto u = customOp({x}, [](Tensors a) { return a[0] + a[0]; }, [&](const GradInputs& g)
        {
            ++upstream;
            return TensorList{g.gradOutputs[0] + g.gradOutputs[0]};
        });
        u.retainGrad();
        const auto validation = [&](const TensorList& gradient, const char* message, bool failsMasked)
        {
            int calls = 0;
            auto y = customOp({u, z}, [](Tensors a) { return TensorList{a[0] + a[1], a[0] - a[1]}; },
                              [&](const GradInputs& g)
            {
                ++calls;
                REQUIRE(g.needsGrad.size() == 2);
                CHECK(g.needsGrad[0] == 1);
                CHECK(g.needsGrad[1] == (calls == 3 ? 0 : 1));
                checkCustomMode(calls == 3, calls == 3);
                return gradient;
            });
            REQUIRE(y.size() == 2);
            CHECK_THROWS_WITH_AS(y[1].backward(), doctest::Contains(message), std::invalid_argument);
            checkCustomMode(true, false);
            CHECK(calls == 1);
            CHECK_THROWS_WITH_AS(grad(y[1], {x, z}), doctest::Contains(message), std::invalid_argument);
            checkCustomMode(true, false);
            CHECK(calls == 2);
            if (failsMasked)
            {
                NoGradGuard outer;
                CHECK_THROWS_WITH_AS(grad(y[1], x, createGraph(true)), doctest::Contains(message),
                                     std::invalid_argument);
                checkCustomMode(false, false);
                CHECK(calls == 3);
            }
            CHECK(upstream == 0);
            f.check(u.grad(), {}, {0}, true);
            f.check(x.grad(), {}, {8}, true);
            f.check(z.grad(), {}, {9}, true);
            checkCustomMode(true, false);
        };
        const auto good = tensor(1.f, f.options);
        const auto altType = x.dataType() == DataType::kFloat32 ? DataType::kFloat16 : DataType::kFloat32;
        validation({good}, "one gradient per input", true);
        validation({good, {}}, "missing gradient for input 1", false);
        validation({good, ones({1}, f.options)}, "shape mismatch for input 1", true);
        validation({good, tensor(1.f, device(f.options.m_device).dtype(altType))}, "data type mismatch for input 1",
                   true);
        validation({good, tensor(1.f, device(other).dtype(f.options.m_dtype))}, "device mismatch for input 1", true);
    });
}

TEST_CASE("Autograd custom - malformed backward does not roll back an earlier retained gradient")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor(2.f, f.tracked());
        const auto y = customOp({x}, [](Tensors a) { return a[0] + a[0]; },
                                [](const GradInputs&) { return TensorList{}; });
        const auto retained = y + y;
        retained.retainGrad();
        retained.grad().fill(3.f);

        CHECK_THROWS_WITH_AS((retained + retained).backward(),
                             "customOp() backward must return one gradient per input.", std::invalid_argument);
        f.check(retained.grad(), {}, {5}, true);
        f.check(x.grad(), {}, {0}, true);
    });
}

TEST_CASE("Autograd custom - nested defaults are local to each callback and inner guards win")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor(3.f, f.tracked());
        const auto seed = tensor(2.f, f.tracked());
        const auto prebuilt = x * x;
        const auto unary = grad([&](const Tensor& formal)
        {
            checkCustomMode(true, true);
            REQUIRE(&formal.value() != &x.value());
            CHECK(formal.value().storage() == x.value().storage());
            return formal * x;
        });
        int calls = 0;
        Tensor y;
        y = customOp({x}, [](Tensors a) { return a[0] * a[0]; }, [&](const GradInputs& g) -> TensorList
        {
            ++calls;
            const bool recorded = calls == 2;
            checkCustomMode(recorded, recorded);
            REQUIRE(g.inputs.size() == 1);
            REQUIRE(g.outputs.size() == 1);
            REQUIRE(g.gradOutputs.size() == 1);
            checkSavedView(g.inputs[0], x, recorded, true);
            checkSavedView(g.outputs[0], y, recorded, false);
            checkSavedView(g.gradOutputs[0], seed, recorded, false);
            const auto inherited = grad(prebuilt, x);
            CHECK(inherited.isRequireGrad() == recorded);
            f.check(inherited, {}, {6});
            checkCustomMode(recorded, recorded);
            const auto recordedInner = grad(prebuilt, x, createGraph(true));
            CHECK(recordedInner.isRequireGrad());
            f.check(recordedInner, {}, {6});
            checkCustomMode(recorded, recorded);
            const auto numericalInner = grad(prebuilt, x, createGraph(false));
            CHECK_FALSE(numericalInner.isRequireGrad());
            f.check(numericalInner, {}, {6});
            checkCustomMode(recorded, recorded);
            const auto formalOnly = unary(x);
            CHECK(formalOnly.isRequireGrad() == recorded);
            f.check(formalOnly, {}, {3}); // The capture is not the formal differentiation target.
            if (recorded)
                f.check(grad(formalOnly, x), {}, {1});
            checkCustomMode(recorded, recorded);
            {
                NoGradGuard inner;
                checkCustomMode(false, recorded);
                const auto suppressed = x * x;
                CHECK_FALSE(suppressed.isRequireGrad());
                CHECK_THROWS_WITH_AS(grad(suppressed, x), doctest::Contains("no autograd history"), std::runtime_error);
                checkCustomMode(false, recorded);
            }
            checkCustomMode(recorded, recorded);
            return {inherited * g.gradOutputs[0]};
        });
        {
            NoGradGuard outer;
            f.check(grad(y, x, seed), {}, {12});
            CHECK(calls == 1);
            checkCustomMode(false, false);
            const auto dx = grad(y, x, seed, createGraph(true));
            CHECK(calls == 2);
            REQUIRE(dx.isRequireGrad());
            f.check(dx, {}, {12});
            checkCustomMode(false, false);
            const auto dd = grad(dx, {x, seed});
            REQUIRE(dd.size() == 2);
            f.check(dd[0], {}, {4});
            f.check(dd[1], {}, {6});
            CHECK(calls == 2);
            checkCustomMode(false, false);
        }
        checkCustomMode(true, false);
    });
}

TEST_CASE("Autograd custom - callback exceptions restore both flags and release failed graphs")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        std::weak_ptr<int> capture;
        std::weak_ptr<TensorStorage> input, seed;
        std::array<std::weak_ptr<TensorStorage>, 2> outputs;
        int calls = 0;
        {
            const auto x = tensor({1.f, 2.f, 3.f, 4.f}, f.tracked());
            const auto d = tensor({6.f, 7.f, 8.f}, f.tracked());
            input = x.value().storage();
            seed = d.value().storage();
            auto token = std::make_shared<int>(17);
            capture = token;
            auto y = customOp({x}, [](Tensors a) { return freshSplit(a, 1); },
                              [&, token](const GradInputs&) -> TensorList
            {
                ++calls;
                checkCustomMode(calls == 2, calls == 2);
                CHECK(*token == 17);
                NoGradGuard inner;
                throw CallbackError("backward sentinel 17");
            });
            token.reset();
            REQUIRE(y.size() == 2);
            outputs[0] = y[0].value().storage();
            outputs[1] = y[1].value().storage();
            y[0] = {};
            {
                NoGradGuard outer;
                CHECK_THROWS_WITH_AS(grad(y[1], x, d), "backward sentinel 17", CallbackError);
                checkCustomMode(false, false);
                CHECK_THROWS_WITH_AS(grad(y[1], x, d, createGraph(true)), "backward sentinel 17", CallbackError);
                checkCustomMode(false, false);
                CHECK_THROWS_WITH_AS(customOp({x},
                                              [](Tensors) -> TensorList
                {
                    checkCustomMode(false, false);
                    throw CallbackError("forward sentinel 19");
                }, gradfuncs::mul),
                                     "forward sentinel 19", CallbackError);
                checkCustomMode(false, false);
            }
            checkCustomMode(true, false);
            const auto enclosing = grad([&](const Tensor& t)
            {
                CHECK_THROWS_WITH_AS(y[1].backward(d), "backward sentinel 17", CallbackError);
                checkCustomMode(true, true);
                return grad(t * t, t) * t;
            });
            f.check(enclosing(tensor(3.f, f.options)), {}, {12});
            checkCustomMode(true, false);
            CHECK(calls == 3);
            f.check(x.grad(), {4}, {0, 0, 0, 0}, true);
            f.check(d.grad(), {3}, {0, 0, 0}, true);
            CHECK_FALSE(outputs[0].expired());
            CHECK_FALSE(outputs[1].expired());
            CHECK_FALSE(capture.expired());
        }
        CHECK(input.expired());
        CHECK(seed.expired());
        CHECK(outputs[0].expired());
        CHECK(outputs[1].expired());
        CHECK(capture.expired());
    });
}

TEST_CASE("Autograd custom - callback mode and nested defaults are isolated between threads")
{
    forCustomGradTypes([](const CustomGradFixture& f)
    {
        const auto x = tensor(3.f, f.tracked());
        int calls = 0;
        const auto y = customOp({x}, [](Tensors a) { return a[0] * a[0]; }, [&](const GradInputs& g)
        {
            ++calls;
            checkCustomMode(true, true);
            auto worker = std::async(std::launch::async, [type = x.device()->type(), dtype = x.dataType()]
            {
                auto backend = createDevice(type);
                const auto local = tensor(5.f, device(backend).dtype(dtype).requireGrad(true));
                const auto prebuilt = local * local;
                const bool initialMode = isGradEnabled() && !detail::currentGradState().recordNested;
                bool numerical = false;
                int invocations = 0;
                const auto output = customOp({local}, [](Tensors a) { return a[0] * a[0]; }, [&](const GradInputs&)
                {
                    ++invocations;
                    const auto result = grad(prebuilt, local);
                    numerical = !isGradEnabled() && !detail::currentGradState().recordNested && !result.isRequireGrad();
                    return TensorList{result};
                });
                const auto result = grad(output, local);
                backend->synchronize();
                return std::tuple{initialMode,
                                  numerical,
                                  invocations,
                                  isGradEnabled() && !detail::currentGradState().recordNested,
                                  !result.isRequireGrad(),
                                  CustomGradFixture::read(result.value(), 0)};
            });
            const auto [initial, numerical, invocations, restored, detached, value] = worker.get();
            CHECK(initial);
            CHECK(numerical);
            CHECK(invocations == 1);
            CHECK(restored);
            CHECK(detached);
            CHECK(value == 10.);
            checkCustomMode(true, true);
            return TensorList{(g.inputs[0] + g.inputs[0]) * g.gradOutputs[0]};
        });
        NoGradGuard outer;
        const auto result = grad(y, x, createGraph(true));
        CHECK(calls == 1);
        checkCustomMode(false, false);
        f.check(result, {}, {6});
        f.check(grad(result, x), {}, {2});
    });
}

#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("Autograd custom - Metal Float64 is rejected, not counted as a native kernel row")
{
    auto gpu = createDevice(DeviceType::kGPU_METAL);
    REQUIRE(gpu);
    REQUIRE(gpu->type() == DeviceType::kGPU_METAL);
    CHECK_THROWS_WITH_AS(tensor({3.f}, device(gpu).dtype(DataType::kFloat64)),
                         doctest::Contains("does not support Float64"), std::invalid_argument);
    checkCustomMode(true, false);
}
#endif
