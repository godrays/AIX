//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include <AIX/AIX.hpp>
#include <AIX/Library/Complex.hpp>
// External includes
#include <doctest/doctest.h>
// System includes
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <type_traits>

using namespace aix;

namespace
{

struct ComplexTensorFixture
{
    TensorOptions options;

    TensorOptions tracked() const
    {
        auto result = options;
        return result.requireGrad(true);
    }

    void check(const TensorValue& value, const Shape& shape, std::initializer_list<double> expected) const
    {
        REQUIRE(value.device() == options.m_device);
        REQUIRE(value.dataType() == DataType::kFloat32);
        REQUIRE(value.shape() == shape);
        REQUIRE(value.size() == expected.size());
        const auto dense = value.contiguous();
        value.device()->synchronize();
        size_t i = dense.storageOffset();
        for (double wanted : expected)
        {
            const double actual = dense.data<float>()[i++];
            CAPTURE(actual);
            CAPTURE(wanted);
            CHECK(std::abs(actual - wanted) <= 1e-5 * std::max(1., std::abs(wanted)));
        }
    }

    void check(const Tensor& value, const Shape& shape, std::initializer_list<double> expected) const
    {
        REQUIRE(value.isDefined());
        check(value.value(), shape, expected);
    }
};

void forComplexDevices(auto test)
{
    const auto run = [&](DeviceType type)
    {
        auto backend = createDevice(type);
        REQUIRE(backend);
        REQUIRE(backend->type() == type);
        test(ComplexTensorFixture{device(backend).dtype(DataType::kFloat32)});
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

} // namespace

TEST_CASE("ComplexTensor arithmetic and reductions honor broadcasting and signed axes")
{
    forComplexDevices([](const auto& f)
    {
        const ComplexTensor x{tensor({2.f, -1.f}, {2, 1}, f.options), tensor({3.f, 4.f}, {2, 1}, f.options)};
        const ComplexTensor y{tensor({4.f, 2.f, 1.f}, f.options), tensor({-1.f, 5.f, -2.f}, f.options)};
        const auto added = x + y;
        CHECK(added.shape() == Shape{2, 3});
        CHECK(added.device() == f.options.m_device);
        f.check(added.real(), {2, 3}, {6, 4, 3, 3, 1, 0});
        f.check(added.imag(), {2, 3}, {2, 8, 1, 3, 9, 2});
        const auto subtracted = x - y;
        f.check(subtracted.real(), {2, 3}, {-2, 0, 1, -5, -3, -2});
        f.check(subtracted.imag(), {2, 3}, {4, -2, 5, 5, -1, 6});
        f.check((-x).real(), {2, 1}, {-2, 1});
        f.check((-x).imag(), {2, 1}, {-3, -4});
        f.check(conj(x).real(), {2, 1}, {2, -1});
        f.check(conj(x).imag(), {2, 1}, {-3, -4});
        const auto normSquared = x * conj(x);
        f.check(normSquared.real(), {2, 1}, {13, 17});
        f.check(normSquared.imag(), {2, 1}, {0, 0});

        const auto product = x * y;
        f.check(product.real(), {2, 3}, {11, -11, 8, 0, -22, 7});
        f.check(product.imag(), {2, 3}, {10, 16, -1, 17, 3, 6});
        f.check(sum(product, -1, true).real(), {2, 1}, {8, -15});
        f.check(sum(product, -1, true).imag(), {2, 1}, {25, 26});
        f.check(sum(product, {0, -1}, true).real(), {1, 1}, {-7});
        f.check(sum(product, SIndex{0, -1}).imag(), {}, {51});
        f.check(sum(product).real(), {}, {-7});
        f.check(mean(product, -2).real(), {3}, {5.5, -16.5, 7.5});
        f.check(mean(product, -2).imag(), {3}, {13.5, 9.5, 2.5});
        f.check(mean(x).real(), {}, {0.5});
        f.check(mean(x).imag(), {}, {3.5});
    });
}

TEST_CASE("ComplexTensor scalar construction and rotation")
{
    const ComplexTensor i{0.f, 1.f};
    const auto x = tensor({1.f, 3.f});
    const auto y = tensor({2.f, 4.f});
    CHECK(i.shape().empty());
    ComplexTensorFixture{}.check((ComplexTensor{x, y} * i).toInterleaved(), {2, 2}, {-2, 1, -4, 3});
}

TEST_CASE("ComplexTensor device transfers preserve values and gradients")
{
    forComplexDevices([](const auto& f)
    {
        auto ref = createDevice(DeviceType::kRef);
        std::shared_ptr<Device> shared = createDevice(DeviceType::kRef);
        const auto input = tensor({1.f, 2.f, 3.f, 4.f}, {2, 2}, device(ref).requireGrad(true));
        const auto z = ComplexTensor::fromInterleaved(input).to(f.options.m_device);
        f.check(z.real(), {2}, {1, 3});
        f.check(z.imag(), {2}, {2, 4});

        const auto same = z.to(*z.device());
        CHECK(&same.real().value() == &z.real().value());
        CHECK(&same.imag().value() == &z.imag().value());
        CHECK_THROWS_AS(z.to(nullptr), std::invalid_argument);

        const auto result = (z * z).to(shared);
        ComplexTensorFixture{device(shared)}.check(result.toInterleaved(), {2, 2}, {-3, 4, -7, 24});
        result.to(ref).real().sum().backward();
        ComplexTensorFixture{device(ref)}.check(input.grad(), {2, 2}, {2, -4, 6, -8});
    });
}

TEST_CASE("ComplexTensor mixed arithmetic broadcasts both components and tracks real operands")
{
    forComplexDevices([](const auto& f)
    {
        const ComplexTensor z{tensor(2.f, f.options), tensor(-1.f, f.tracked())};
        const auto x = tensor({2.f, 4.f}, f.tracked());
        f.check((x + z).toInterleaved(), {2, 2}, {4, -1, 6, -1});
        f.check((z - x).toInterleaved(), {2, 2}, {0, -1, -2, -1});
        f.check((x - z).toInterleaved(), {2, 2}, {0, 1, 2, 1});
        f.check((x * z).toInterleaved(), {2, 2}, {4, -2, 8, -4});
        f.check((z / x).toInterleaved(), {2, 2}, {1, -0.5, 0.5, -0.25});
        f.check((x / z).toInterleaved(), {2, 2}, {0.8, 0.4, 1.6, 0.8});
        f.check((z + x.to(DataType::kFloat16)).real(), {2}, {4, 6});

        f.check((z + 2.f).real(), {}, {4});
        f.check((2.f + z).imag(), {}, {-1});
        f.check((z - 2.f).real(), {}, {0});
        f.check((2.f - z).imag(), {}, {1});
        f.check((z * 2.f).real(), {}, {4});
        f.check((2.f * z).imag(), {}, {-2});
        f.check((z / 2.f).imag(), {}, {-0.5});
        f.check((10.f / z).toInterleaved(), {2}, {4, 2});

        const auto y = x * z + x;
        (y.real() + y.imag()).sum().backward();
        f.check(x.grad(), {2}, {2, 2});
        f.check(z.imag().grad(), {}, {6});
    });
}

TEST_CASE("ComplexTensor division scales each divisor and preserves higher derivatives")
{
    forComplexDevices([](const auto& f)
    {
        const auto packed = tensor({3e30f, 4e30f, 3e-30f, 4e-30f, 3.f, 4.f, 3.f, 4.f}, {4, 2}, f.options);
        const auto divisors = tensor({2e30f, -1e30f, 2e-30f, -1e-30f, 0.f, 2.f, -2.f, 0.f}, {4, 2}, f.options);
        const auto result = ComplexTensor::fromInterleaved(packed) / ComplexTensor::fromInterleaved(divisors);
        f.check(result.real(), {4}, {0.4, 0.4, 2, -1.5});
        f.check(result.imag(), {4}, {2.2, 2.2, -1.5, -2});

        const ComplexTensor small{0.75f, 0.75f, f.options};
        f.check((3e38f / small).toInterleaved(), {2}, {2e38, -2e38});

        const ComplexTensor x{3.f, 4.f, f.tracked()};
        const ComplexTensor y{2.f, -1.f, f.tracked()};
        const auto q = x / y;
        const TensorList inputs{x.real(), x.imag(), y.real(), y.imag()};
        const auto first = grad(q.real() + q.imag() * 2.f, inputs, createGraph(true));
        f.check(first[0], {}, {0.8});
        f.check(first[1], {}, {0.6});
        f.check(first[2], {}, {-1.64});
        f.check(first[3], {}, {1.52});
        const auto second = grad(first[0], TensorList{y.real(), y.imag()});
        f.check(second[0], {}, {-0.44});
        f.check(second[1], {}, {-0.08});
    });
}

TEST_CASE("ComplexTensor conjugation produces independent components and honors NoGradGuard")
{
    forComplexDevices([](const auto& f)
    {
        const ComplexTensor z{tensor(2.f, f.tracked()), tensor(-3.f, f.tracked())};
        const auto w = conj(z);
        CHECK(w.real().value().storage() != z.real().value().storage());
        CHECK(w.imag().value().storage() != z.imag().value().storage());
        (w.real() + w.imag()).backward();
        f.check(z.real().grad(), {}, {1});
        f.check(z.imag().grad(), {}, {-1});

        NoGradGuard guard;
        const auto detached = conj(z);
        CHECK_FALSE(detached.real().isRequireGrad());
        CHECK_FALSE(detached.imag().isRequireGrad());
        CHECK_FALSE((z + 1.f).imag().isRequireGrad());
    });
}

TEST_CASE("ComplexTensor matmul propagates both components through packed inputs")
{
    forComplexDevices([](const auto& f)
    {
        const auto a = tensor({1.f, 2.f, 3.f, 4.f}, {1, 2, 2}, f.tracked());
        const auto b = tensor({2.f, -1.f, 1.f, 3.f}, {2, 1, 2}, f.tracked());
        const auto x = ComplexTensor::fromInterleaved(a);
        const auto y = ComplexTensor::fromInterleaved(b);
        const auto product = matmul(x, y);
        f.check(product.toInterleaved(), {1, 1, 2}, {-5, 16});
        (product.real() + product.imag() * 2.f).sum().backward();
        f.check(a.grad(), {1, 2, 2}, {0, 5, 7, -1});
        f.check(b.grad(), {2, 1, 2}, {5, 0, 11, 2});
        f.check(matmul(x, y.real()).toInterleaved(), {1, 1, 2}, {5, 8});
        f.check(matmul(x.real(), y).toInterleaved(), {1, 1, 2}, {5, 8});
    });
}

TEST_CASE("ComplexTensor interleaved strided views preserve storage and gradients")
{
    forComplexDevices([](const auto& f)
    {
        const auto input = tensor({1.f, 2.f, 3.f, -1.f, 2.f, 0.f, 0.f, 1.f}, {2, 2, 2}, f.tracked());
        const auto z = ComplexTensor::fromInterleaved(input.transpose(0, 1));
        CHECK(z.real().value().storage() == input.value().storage());
        CHECK(z.imag().value().storage() == input.value().storage());
        CHECK(z.real().value().strides() == Stride{2, 4});
        CHECK(z.imag().value().strides() == Stride{2, 4});
        CHECK(z.real().value().storageOffset() == 0);
        CHECK(z.imag().value().storageOffset() == 1);
        f.check(z.real(), {2, 2}, {1, 2, 3, 0});
        f.check(z.imag(), {2, 2}, {2, 0, -1, 1});

        const auto packed = z.toInterleaved();
        CHECK(packed.value().storage() != input.value().storage());
        f.check(packed, {2, 2, 2}, {1, 2, 2, 0, 3, -1, 0, 1});
        const auto weights = tensor({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f}, {2, 2, 2}, f.options);
        (packed * weights).sum().backward();
        f.check(input.grad(), {2, 2, 2}, {1, 2, 5, 6, 3, 4, 7, 8});

        const auto w = ComplexTensor::fromInterleaved(tensor({2.f, -1.f, 1.f, 0.f, -1.f, 2.f, 3.f, 1.f}, {2, 2, 2},
                                                             f.options));
        const auto product = matmul(z, w);
        f.check(product.real(), {2, 2}, {2, 7, 3, 2});
        f.check(product.imag(), {2, 2}, {7, 4, -6, 2});
    });
}

TEST_CASE("ComplexTensor scalars retain handles and support higher derivatives and Adam")
{
    forComplexDevices([](const auto& f)
    {
        const auto real = tensor(2.f, f.tracked());
        const auto imag = tensor(3.f, f.tracked());
        const ComplexTensor z{real, imag};
        CHECK(&z.real().value() == &real.value());
        CHECK(&z.imag().value() == &imag.value());
        f.check(z.toInterleaved(), {2}, {2, 3});
        const auto unpacked = ComplexTensor::fromInterleaved(z.toInterleaved());
        f.check(unpacked.real(), {}, {2});
        f.check(unpacked.imag(), {}, {3});
        f.check(sum(z).real(), {}, {2});
        f.check(mean(z, -1, true).imag(), {}, {3});

        const auto squared = z * z;
        auto loss = squared.real();
        f.check(loss, {}, {-5});
        f.check(squared.imag(), {}, {12});

        const TensorList leaves{real, imag};
        const auto first = grad(loss, leaves, createGraph(true));
        f.check(first[0], {}, {4});
        f.check(first[1], {}, {-6});
        const auto vReal = tensor(1.5f, f.options);
        const auto vImag = tensor(-2.5f, f.options);
        const auto hvp = grad(first[0] * vReal + first[1] * vImag, leaves);
        f.check(hvp[0], {}, {3});
        f.check(hvp[1], {}, {5});

        optim::Adam optimizer(leaves, 0.1f);
        optimizer.zeroGrad();
        loss.backward();
        f.check(real.grad(), {}, {4});
        f.check(imag.grad(), {}, {-6});
        optimizer.step();
        f.check(real, {}, {1.9});
        f.check(imag, {}, {3.1});
    });
}

TEST_CASE("ComplexTensor operators compose a real loss that trains both leaves")
{
    forComplexDevices([](const auto& f)
    {
        const auto real = tensor({2.f, -1.f}, f.tracked());
        const auto imag = tensor({3.f, 4.f}, f.tracked());
        const ComplexTensor prediction{real, imag};
        const ComplexTensor target{tensor(1.f, f.options), tensor(2.f, f.options)};
        optim::SGD optimizer(TensorList{real, imag}, 0.1f);

        optimizer.zeroGrad();
        const auto error = prediction - target;
        auto loss = (error * conj(error)).real().mean();
        f.check(loss, {}, {5});
        loss.backward();
        f.check(real.grad(), {2}, {1, -2});
        f.check(imag.grad(), {2}, {1, 2});
        optimizer.step();
        f.check(real, {2}, {1.9, -0.8});
        f.check(imag, {2}, {2.9, 3.8});
    });
}

TEST_CASE("ComplexTensor empty arithmetic and conversions preserve gradients")
{
    forComplexDevices([](const auto& f)
    {
        const auto input = zeros({2, 0, 2}, f.tracked());
        const auto z = ComplexTensor::fromInterleaved(input);
        CHECK(z.real().shape() == Shape{2, 0});
        CHECK(z.imag().shape() == Shape{2, 0});
        CHECK(z.real().value().storage() == input.value().storage());
        CHECK(z.imag().value().storage() == input.value().storage());
        CHECK(z.imag().value().storageOffset() == 1);
        CHECK(z.real().isRequireGrad());
        CHECK(z.imag().isRequireGrad());
        const auto transformed = conj(-((z - z) * z));
        CHECK(transformed.real().shape() == Shape{2, 0});
        const ComplexTensor scalar{tensor(1.f, f.options), tensor(2.f, f.options)};
        CHECK((z + scalar).shape() == Shape{2, 0});
        CHECK((scalar - z).shape() == Shape{2, 0});
        CHECK((scalar * z).shape() == Shape{2, 0});
        CHECK((scalar / z).shape() == Shape{2, 0});
        const auto half = z.imag().to(DataType::kFloat16);
        CHECK((scalar * half).shape() == Shape{2, 0});
        f.check(sum(z, -1).imag(), {2}, {0, 0});
        f.check(sum(z).real(), {}, {0});

        const auto packed = z.toInterleaved();
        CHECK(packed.shape() == Shape{2, 0, 2});
        CHECK(packed.dataType() == DataType::kFloat32);
        CHECK(packed.device() == input.device());
        CHECK(packed.isRequireGrad());
        (packed.sum() + sum(transformed).real() + sum(transformed).imag()).backward();
        CHECK(input.grad().shape() == input.shape());
        CHECK(input.grad().size() == 0);

        const ComplexTensor w{zeros({0, 3}, f.options), zeros({0, 3}, f.options)};
        const auto product = matmul(z, w);
        f.check(product.real(), {2, 3}, {0, 0, 0, 0, 0, 0});
        f.check(product.imag(), {2, 3}, {0, 0, 0, 0, 0, 0});
        const ComplexTensor column{ones({3, 1}, f.options), ones({3, 1}, f.options)};
        CHECK(matmul(w, column).real().shape() == Shape{0, 1});
    });
}

TEST_CASE("ComplexTensor rejects invalid operands and interleaved inputs")
{
    static_assert(!std::is_convertible_v<ComplexTensor, Tensor>);
    auto backend = createDevice(DeviceType::kRef);
    REQUIRE(backend);
    const auto x = ones({2, 2});
    const auto y = ones({2, 2}, device(backend));
    CHECK_THROWS_AS(ComplexTensor(Tensor{}, x), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor(x, Tensor{}), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor(x, x.to(DataType::kFloat64)), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor(x, ones({4})), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor(x, y), std::invalid_argument);
    const ComplexTensor a{x, x};
    const ComplexTensor b{y, y};
    CHECK_THROWS_AS(a + b, std::invalid_argument);
    CHECK_THROWS_AS(a - b, std::invalid_argument);
    CHECK_THROWS_AS(a * b, std::invalid_argument);
    CHECK_THROWS_AS(a / b, std::invalid_argument);
    CHECK_THROWS_AS(a + Tensor{}, std::invalid_argument);
    CHECK_THROWS_AS(a - y, std::invalid_argument);
    CHECK_THROWS_AS(y / a, std::invalid_argument);
    CHECK_THROWS_AS(a * x.to(DataType::kFloat64), std::invalid_argument);
    CHECK_THROWS_AS(mean(a, -3), std::invalid_argument);
    CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);
    const auto vector = ones({3});
    CHECK_THROWS_AS(a + ComplexTensor(vector, vector), std::invalid_argument);
    CHECK_THROWS_AS(matmul(a, ComplexTensor(vector, vector)), std::invalid_argument);
    const auto matrix = ones({3, 2});
    CHECK_THROWS_AS(matmul(a, ComplexTensor(matrix, matrix)), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor::fromInterleaved(Tensor{}), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor::fromInterleaved(tensor(2.f)), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor::fromInterleaved(ones({0, 3})), std::invalid_argument);
    CHECK_THROWS_AS(ComplexTensor::fromInterleaved(x.to(DataType::kFloat16)), std::invalid_argument);
}
