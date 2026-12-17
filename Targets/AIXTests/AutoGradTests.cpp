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
#include <aixDeviceCPU.hpp>
#include <aixDevices.hpp>
// External includes
#include <doctest/doctest.h>
// System includes
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <functional>
#include <future>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace aix;


struct TestModel : public aix::nn::Module
{
    TestModel(const std::initializer_list<float> & xData,
              const std::initializer_list<float> & yData,
              const std::initializer_list<float> & tData,
              const std::initializer_list<float> & uData,
              const Shape & shape)
    {
        m_x = tensor(xData, shape, { .m_requireGrad=true });
        m_y = tensor(yData, shape, { .m_requireGrad=true });
        m_t = tensor(tData, shape, { .m_requireGrad=true });
        m_u = tensor(uData, shape, { .m_requireGrad=true });

        registerParameter("m_x", m_x);
        registerParameter("m_y", m_y);
        registerParameter("m_t", m_t);
        registerParameter("m_u", m_u);
    }

    Tensor forward([[maybe_unused]] Tensor x) const final
    {
        auto z = m_x * (m_x + m_y) / m_t - tanh(m_y * m_y);
        auto m = m_x * z + sin(m_u) * m_u;
        return m;
    }

    Tensor  m_x;
    Tensor  m_y;
    Tensor  m_t;
    Tensor  m_u;
};


TEST_CASE("Auto Grad - Module Test - 1x1 Tensor")
{
    auto shape = std::vector<size_t>{};     // Scalar has no dimensions.

    auto tm = TestModel({2},   // x
                        {3},   // y
                        {4},   // t
                        {5},   // u
                        shape);

    auto m = tm.forward({});

    // Traverse the graph (starting from the end) to calculate all tensor gradients.
    m.backward();

    // Check shapes
    CHECK(tm.m_x.grad().shape()  == shape);
    CHECK(tm.m_y.grad().shape()  == shape);
    CHECK(tm.m_t.grad().shape()  == shape);
    CHECK(tm.m_u.grad().shape()  == shape);
    CHECK(tm.m_x.value().shape() == shape);
    CHECK(tm.m_y.value().shape() == shape);
    CHECK(tm.m_t.value().shape() == shape);
    CHECK(tm.m_u.value().shape() == shape);
    CHECK(m.value().shape()      == shape);

    CHECK(tm.m_x.grad().item<float>() == Approx(5));
    CHECK(tm.m_y.grad().item<float>() == Approx(0.999999));
    CHECK(tm.m_t.grad().item<float>() == Approx(-1.25));
    CHECK(tm.m_u.grad().item<float>() == Approx(0.459387));
    CHECK(m.value().item<float>()     == Approx(-1.79462));
}


TEST_CASE("Auto Grad - Module Test - 1x2 Tensor")
{
    auto shape = std::vector<size_t>{1, 2};

    auto tm = TestModel({1, 2},   // x
                        {3, 4},   // y
                        {5, 6},   // t
                        {7, 8},   // u
                        shape);

    auto m = tm.forward({});

    // Traverse the graph (starting from the end) to calculate all tensor gradients.
    m.backward(onesLike(m));   // ∂m/∂m = [1, 1]  1x2 tensor

    // Check shapes
    CHECK(tm.m_x.grad().shape()  == shape);
    CHECK(tm.m_y.grad().shape()  == shape);
    CHECK(tm.m_t.grad().shape()  == shape);
    CHECK(tm.m_u.grad().shape()  == shape);
    CHECK(tm.m_x.value().shape() == shape);
    CHECK(tm.m_y.value().shape() == shape);
    CHECK(tm.m_t.value().shape() == shape);
    CHECK(tm.m_u.value().shape() == shape);
    CHECK(m.value().shape()      == shape);

    CheckVectorApproxValues(tm.m_x.grad(), tensor({0.8, 3.66667},       shape).value());
    CheckVectorApproxValues(tm.m_y.grad(), tensor({0.199999, 0.666667}, shape).value());
    CheckVectorApproxValues(tm.m_t.grad(), tensor({-0.16, -0.666667},   shape).value());
    CheckVectorApproxValues(tm.m_u.grad(), tensor({5.9343, -0.174642},  shape).value());
    CheckVectorApproxValues(m,             tensor({4.39891, 9.91487},   shape));
}


TEST_CASE("Auto Grad - Module Test - 2x3 Tensor")
{
    auto shape = std::vector<size_t>{2, 3};

    auto tm = TestModel({ 1,  2,  3,  4,  5,  6},   // x
                        { 7,  8,  9, 10, 11, 12},   // y
                        {13, 14, 15, 16, 17, 18},   // t
                        {19, 20, 21, 22, 23, 24},   // u
                        shape);

    auto m = tm.forward({});

    // Traverse the graph (starting from the end) to calculate all tensor gradients.
    m.backward(onesLike(m));   // ∂m/∂m = [1,1,1,1,1,1]  2x3 tensor

    // Check shapes
    CHECK(tm.m_x.grad().shape()  == shape);
    CHECK(tm.m_y.grad().shape()  == shape);
    CHECK(tm.m_t.grad().shape()  == shape);
    CHECK(tm.m_u.grad().shape()  == shape);
    CHECK(tm.m_x.value().shape() == shape);
    CHECK(tm.m_y.value().shape() == shape);
    CHECK(tm.m_t.value().shape() == shape);
    CHECK(tm.m_u.value().shape() == shape);
    CHECK(m.value().shape()      == shape);

    CheckVectorApproxValues(tm.m_x.grad(), tensor({0.307692, 2.14286, 4.4, 7.0, 9.88235, 13.0}, shape).value());
    CheckVectorApproxValues(tm.m_y.grad(), tensor({0.0769231, 0.285714, 0.6, 1.0, 1.47059, 2.0}, shape).value());
    CheckVectorApproxValues(tm.m_t.grad(), tensor({-0.0473373, -0.204082, -0.48, -0.875, -1.38408, -2.0}, shape).value());
    CheckVectorApproxValues(tm.m_u.grad(), tensor({18.9353, 9.07459, -10.6657, -22.008, -13.1014, 9.27472}, shape).value());
    CheckVectorApproxValues(m,             tensor({2.46305, 19.116, 21.7698, 9.80527, -0.933655, 8.26612}, shape));
}


TEST_CASE("Auto Grad with broadcasting")
{
    auto shape1 = Shape{1, 3};
    auto shape2 = Shape{2, 3};

    auto m_x = tensor({ 1.0,  2.0,  3.0},                   shape1, { .m_requireGrad=true });
    auto m_y = tensor({ 7.0,  8.0,  9.0, 10.0, 11.0, 12.0}, shape2, { .m_requireGrad=true });
    auto m_t = tensor({13.0, 14.0, 15.0},                   shape1, { .m_requireGrad=true });
    auto m_u = tensor({19.0, 20.0, 21.0, 22.0, 23.0, 24.0}, shape2, { .m_requireGrad=true });

    auto z = m_x * (m_x + m_y) / m_t - tanh(m_y * m_y);
    auto m = m_x * z + sin(m_u) * m_u;

    // Traverse the graph (starting from the end) to calculate all tensor gradients.
    m.backward(onesLike(m));   // ∂m/∂m = [1,1,1,1,1,1]  2x3 tensor

    // Check shapes
    CHECK(m_x.grad().shape()  == shape1);
    CHECK(m_y.grad().shape()  == shape2);
    CHECK(m_t.grad().shape()  == shape1);
    CHECK(m_u.grad().shape()  == shape2);
    CHECK(m_x.value().shape() == shape1);
    CHECK(m_y.value().shape() == shape2);
    CHECK(m_t.value().shape() == shape1);
    CHECK(m_u.value().shape() == shape2);
    CHECK(m.value().shape()   == shape2);

    CheckVectorApproxValues(m_x.grad(), tensor({1.07692, 5.14286, 10.0}, shape1).value());
    CheckVectorApproxValues(m_y.grad(), tensor({0.0769231, 0.285714, 0.6, 0.0769231, 0.285714, 0.6}, shape2).value());
    CheckVectorApproxValues(m_t.grad(), tensor({-0.112426, -0.469388, -1.08}, shape1).value());
    CheckVectorApproxValues(m_u.grad(), tensor({18.9353, 9.07459, -10.6657, -22.008, -13.1014, 9.27472}, shape2).value());
    CheckVectorApproxValues(m,          tensor({2.46305, 19.116, 21.7698, -0.348575, -17.7488, -15.7339}, shape2));
}


TEST_CASE("Auto Grad - neg propagates nonuniform seeds")
{
    for (auto deviceType : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(deviceType);
        if (!device) continue;

        auto x = tensor({1.0f, -2.0f, 0.0f, 4.0f}, {2, 2},
                        { .m_requireGrad=true, .m_device=device.get() });
        auto y = -x;
        auto seed = tensor({0.5f, -3.0f, 2.0f, 0.0f}, {2, 2}, { .m_device=device.get() });
        y.backward(seed);

        CHECK(y.shape() == x.shape());
        CHECK(x.grad().shape() == x.shape());
        CheckVectorApproxValues(y, tensor({-1.0f, 2.0f, 0.0f, -4.0f}, {2, 2}));
        CheckVectorApproxValues(x.grad(), tensor({-0.5f, 3.0f, -2.0f, 0.0f}, {2, 2}).value());
    }
}


TEST_CASE("Auto Grad - log Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = log(x);
    z.backward(onesLike(z));

    // Check shapes
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({10.0, 5.0, 3.33333, 2.5}, shape).value());
}


TEST_CASE("Auto Grad - exp Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = exp(x);
    z.backward(onesLike(z));

    // Check shapes
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({1.10517, 1.2214, 1.34986, 1.49182}, shape).value());
}


TEST_CASE("Auto Grad - tanh Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = tanh(x);
    z.backward(onesLike(z));

    // ∂tanh/∂x = 1 - tanh^2(x)
    // tanh(0.1)=0.099668, tanh(0.2)=0.197375, tanh(0.3)=0.291313, tanh(0.4)=0.379949
    // grad = 1 - tanh^2(x) = {0.990066, 0.961043, 0.915136, 0.855638}
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({0.990066, 0.961043, 0.915136, 0.855638}, shape).value());
}


TEST_CASE("Auto Grad - tanh Test - Metal parity")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device) return;

    aix::Shape shape{2,2};

    auto cpuX = aix::tensor({0.1f, 0.2f, 0.3f, 0.4f}, shape, { .m_requireGrad=true });
    auto metalX = aix::tensor({0.1f, 0.2f, 0.3f, 0.4f}, shape, { .m_requireGrad=true, .m_device=device.get() });

    auto cpuZ = tanh(cpuX);
    auto metalZ = tanh(metalX);

    cpuZ.backward(onesLike(cpuZ));
    metalZ.backward(onesLike(metalZ));
    device->synchronize();

    CheckVectorApproxValues(metalZ, cpuZ);
    CheckVectorApproxValues(metalX.grad(), cpuX.grad());
}


TEST_CASE("Auto Grad - pow Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape, { .m_requireGrad=true });
    auto exp = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape);
    auto z = pow(x, exp);
    z.backward(onesLike(z));

    // Check shapes
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({1.0, 4.0, 27.0, 256.0}, shape).value());
}


TEST_CASE("Auto Grad - pow propagates exponent gradient")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape, { .m_requireGrad=true });
    auto exp = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape, { .m_requireGrad=true });
    auto loss = pow(x, exp).sum();
    loss.backward();

    CHECK(x.grad().shape() == shape);
    CHECK(exp.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({1.0, 4.0, 27.0, 256.0}, shape).value());
    CheckVectorApproxValues(exp.grad(), tensor({0.0, 2.7725887, 29.6625318, 354.8913564}, shape).value());
}


TEST_CASE("Auto Grad - pow tracks exponent-only gradients")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape);
    auto exp = aix::tensor({1.0, 2.0, 3.0, 4.0}, shape, { .m_requireGrad=true });
    auto z = pow(x, exp);
    auto loss = z.sum();
    loss.backward();

    CHECK(z.isRequireGrad());
    CHECK(exp.grad().shape() == shape);
    CheckVectorApproxValues(exp.grad(), tensor({0.0, 2.7725887, 29.6625318, 354.8913564}, shape).value());
}


TEST_CASE("Auto Grad - sum Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = x.sum();
    z.backward(onesLike(z));

    // Check shapes
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({1.0, 1.0, 1.0, 1.0}, shape).value());
}


TEST_CASE("Auto Grad - sum retainGrad stays scalar")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = x.sum();
    z.retainGrad();
    z.backward();

    CHECK(z.shape() == Shape{});
    CHECK(z.grad().shape() == Shape{});
    CHECK(z.grad().item<float>() == Approx(1.0));
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({1.0, 1.0, 1.0, 1.0}, shape).value());
}


TEST_CASE("Auto Grad - explicit scalar backward seed scales gradients")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = x.sum();
    z.backward(aix::tensor(2.0f));

    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({2.0, 2.0, 2.0, 2.0}, shape).value());
}


TEST_CASE("Auto Grad - implicit backward accepts one-element tensor view")
{
    auto a = aix::tensor({5.0}, Shape{1,1}, { .m_requireGrad=true });
    auto z = a.transpose(0, 1);

    z.backward();

    CHECK(a.grad().shape() == Shape{1,1});
    CheckVectorApproxValues(a.grad(), aix::tensor({1.0}, a.shape()).value());
}


TEST_CASE("Auto Grad - sigmoid Test - 2x2")
{
    aix::Shape shape{2,2};

    auto x = aix::tensor({0.1, 0.2, 0.3, 0.4}, shape, { .m_requireGrad=true });
    auto z = aix::nn::Sigmoid().forward(x);
    z.backward(onesLike(z));

    // Check shapes
    CHECK(x.grad().shape() == shape);
    CheckVectorApproxValues(x.grad(), tensor({0.249376, 0.247517, 0.244458, 0.240261}, shape).value());
}


TEST_CASE("Auto Grad - transpose")
{
    SUBCASE("3x2")
    {
        aix::Shape shape{3,2};

        auto x = aix::tensor({1.0,2.0,3.0,4.0,5.0,6.0}, shape, { .m_requireGrad=true });
        auto z = x.transpose(0, 1);
        z.backward(onesLike(z));

        // Check shapes
        CHECK(x.grad().shape() == shape);
        CheckVectorApproxValues(x.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape).value());
    }

    SUBCASE("back propagation initial gradient shape must be transposed")
    {
        aix::Shape shape{3,2};
        auto x = aix::tensor({1.0,2.0,3.0,4.0,5.0,6.0}, shape, { .m_requireGrad=true });
        auto z = x.transpose(0, 1);
        DOCTEST_CHECK_THROWS_AS(z.backward(), std::invalid_argument);
        DOCTEST_CHECK_THROWS_AS(z.backward(ones({3,2}, { .m_dtype=z.dataType(), .m_device=z.device() })), std::invalid_argument);
    }
}


TEST_CASE("Auto Grad - Broadcast from [1x3] to [2x3]")
{
    auto shape1 = Shape{1, 3};
    auto shape2 = Shape{2, 3};
    auto data1 = std::initializer_list<float>{1.0, 2.0, 3.0};
    auto data2 = std::initializer_list<float>{7.0, 8.0, 9.0, 10.0, 11.0, 12.0};

    SUBCASE("Add - x+y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x + y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({2.0,2.0,2.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Add - y+x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y + x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({2.0,2.0,2.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Sub - x-y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x - y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({2.0,2.0,2.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({-1.0,-1.0,-1.0,-1.0,-1.0,-1.0}, shape2).value());
    }

    SUBCASE("Sub - y-x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y - x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({-2.0,-2.0,-2.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Mul - x*y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x * y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({17.0,19.0,21.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,2.0,3.0,1.0,2.0,3.0}, shape2).value());
    }

    SUBCASE("Mul - y*x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y * x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({17.0,19.0,21.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,2.0,3.0,1.0,2.0,3.0}, shape2).value());
    }

    SUBCASE("Div - x/y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x / y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({0.242857, 0.215909, 0.194444}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({-0.0204082, -0.03125, -0.037037,
                                                  -0.01, -0.0165289, -0.0208333}, shape2).value());
    }

    SUBCASE("Div - y/x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y / x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({-17.0, -4.75, -2.33333}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0, 0.5, 0.333333, 1.0, 0.5, 0.333333}, shape2).value());
    }
}


TEST_CASE("Auto Grad - Broadcast from Scalar to [2x3]")
{
    auto shape1 = Shape{};      // Scalar has no shape/dimension
    auto shape2 = Shape{2, 3};
    auto data1 = std::initializer_list<float>{5};
    auto data2 = std::initializer_list<float>{7.0, 8.0, 9.0, 10.0, 11.0, 12.0};

    SUBCASE("Add - x+y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x + y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({6.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Add - y+x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y + x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({6.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Sub - x-y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x - y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({6.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({-1.0,-1.0,-1.0,-1.0,-1.0,-1.0}, shape2).value());
    }

    SUBCASE("Sub - y-x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y - x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({-6.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, shape2).value());
    }

    SUBCASE("Mul - x*y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x * y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({57.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({5.0,5.0,5.0,5.0,5.0,5.0}, shape2).value());
    }

    SUBCASE("Mul - y*x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y * x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({57.0}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({5.0,5.0,5.0,5.0,5.0,5.0}, shape2).value());
    }

    SUBCASE("Div - x/y")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = x / y;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({0.653211}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({-0.102041, -0.078125, -0.0617284,
                                                  -0.05, -0.0413223, -0.0347222}, shape2).value());
    }

    SUBCASE("Div - y/x")
    {
        auto x = aix::tensor(data1, shape1, { .m_requireGrad=true });
        auto y = aix::tensor(data2, shape2, { .m_requireGrad=true });
        auto z = y / x;
        z.backward(onesLike(z));
        CHECK(x.grad().shape() == shape1);
        CHECK(y.grad().shape() == shape2);
        CheckVectorApproxValues(x.grad(), tensor({-2.28}, shape1).value());
        CheckVectorApproxValues(y.grad(), tensor({0.2,0.2,0.2,0.2,0.2,0.2}, shape2).value());
    }
}


TEST_CASE("Auto Grad - sum with dimension")
{
    auto t  = aix::tensor({1.0, 2.0, 3.0,
                           4.0, 5.0, 6.0,
                           7.0, 8.0, 9.0,
                           10.0, 11.0, 12.0,
                           13.0, 14.0, 15.0,
                           16.0, 17.0, 18.0,
                           19.0, 20.0, 21.0,
                           22.0, 23.0, 24.0}, aix::Shape{3, 4, 2}, { .m_requireGrad=true });

    SUBCASE("Shape{3,4,2} - dim=0 keepDim=false")
    {
        auto sum = t.sum(0, false);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{4, 2});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }

    SUBCASE("Shape{3,4,2} - dim=0 keepDim=true")
    {
        auto sum = t.sum(0, true);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{1, 4, 2});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }

    SUBCASE("Shape{3,4,2} - dim=1 keepDim=false")
    {
        auto sum = t.sum(1, false);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{3, 2});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }

    SUBCASE("Shape{3,4,2} - dim=1 keepDim=true")
    {
        auto sum = t.sum(1, true);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{3, 1, 2});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }

    SUBCASE("Shape{3,4,2} - dim=2 keepDim=false")
    {
        auto sum = t.sum(2, false);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{3, 4});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }

    SUBCASE("Shape{3,4,2} - dim=2 keepDim=true")
    {
        auto sum = t.sum(2, true);
        sum.retainGrad();
        sum.backward(onesLike(sum));
        CHECK(t.grad().shape() == t.shape());
        CHECK(sum.grad().shape() == Shape{3, 4, 1});
        CheckVectorApproxValues(t.grad(), aix::onesLike(t).value());
        CheckVectorApproxValues(sum.grad(), aix::onesLike(sum).value());
    }
}


TEST_CASE("Auto Grad - sum with dimension - complex")
{
    auto a  = aix::tensor({ 1.0,  2.0,  3.0,
                            4.0,  5.0,  6.0,
                            7.0,  8.0,  9.0,
                           10.0, 11.0, 12.0,
                           13.0, 14.0, 15.0,
                           16.0, 17.0, 18.0,
                           19.0, 20.0, 21.0,
                           22.0, 23.0, 24.0}, aix::Shape{3, 4, 2}, { .m_requireGrad=true });

    SUBCASE("Complex 1")
    {
        auto b = aix::tensor({1.0,2.0,3.0}, aix::Shape{3}, { .m_requireGrad=true });
        auto z = a.sum(1, false).sum(1, true);
        z.retainGrad();
        auto sum = z * b;
        sum.backward(onesLike(sum));

        CHECK(z.shape() == Shape{3,1});
        CHECK(z.grad().shape() == Shape{3,1});
        CHECK(a.grad().shape() == Shape{3,4,2});

        CheckVectorApproxValues(z, aix::tensor({36.0, 100.0, 164.0}, z.shape()));
        CheckVectorApproxValues(z.grad(), aix::Tensor(6.0, z.shape()).value());
        CheckVectorApproxValues(a.grad(), aix::Tensor(6.0, a.shape()).value());
    }

    SUBCASE("Complex 2")
    {
        auto a2 = aix::Tensor(5.0, aix::Shape{3, 4, 2}, { .m_requireGrad=true });
        auto b = aix::Tensor(5.0, aix::Shape{3, 2}, { .m_requireGrad=true });
        auto b2 = aix::tensor({1.0,2.0,3.0}, aix::Shape{3}, { .m_requireGrad=true });

        auto sum = ((a * a2).sum(1, false) / b).sum(1, true);
        sum.retainGrad();
        sum.backward(onesLike(sum));

        CHECK(a.grad().shape() == Shape{3,4,2});
        CHECK(a2.grad().shape() == Shape{3,4,2});
        CHECK(sum.grad().shape() == Shape{3,1});
        CHECK(sum.shape() == Shape{3,1});

        CheckVectorApproxValues(a.grad(), aix::onesLike(a).value());
        CheckVectorApproxValues(a2.grad(), aix::tensor({0.2, 0.4,
                                                        0.6, 0.8,
                                                        1.0, 1.2,
                                                        1.4, 1.6,
                                                        1.8, 2.0,
                                                        2.2, 2.4,
                                                        2.6, 2.8,
                                                        3.0, 3.2,
                                                        3.4, 3.6,
                                                        3.8, 4.0,
                                                        4.2, 4.4,
                                                        4.6, 4.8}, aix::Shape{3,4,2}).value());
        CheckVectorApproxValues(sum.grad(), aix::tensor({1.0,1.0,1.0}, aix::Shape{3,1}).value());
        CheckVectorApproxValues(sum.value(), aix::tensor({36.0,100.0,164.0}, aix::Shape{3,1}).value());
    }

    SUBCASE("Complex 3")
    {
        auto a2 = aix::Tensor(5.0, aix::Shape{3, 4, 2}, { .m_requireGrad=true });
        auto b = aix::Tensor(5.0, aix::Shape{3, 2}, { .m_requireGrad=true });
        auto b2 = aix::tensor({1.0,2.0,3.0}, aix::Shape{3}, { .m_requireGrad=true });

        auto sum = b2 * ((a * a2).sum(1, false) / b).sum(1, true);
        sum.retainGrad();
        sum.backward(onesLike(sum));

        CHECK(a.grad().shape() == Shape{3,4,2});
        CHECK(a2.grad().shape() == Shape{3,4,2});
        CHECK(sum.grad().shape() == Shape{3,3});
        CHECK(sum.shape() == Shape{3,3});

        CheckVectorApproxValues(a.grad(), aix::Tensor(6.0, a.shape()).value());
        CheckVectorApproxValues(a2.grad(), aix::tensor({   1.2,  2.4,
                                                           3.6,  4.8,
                                                           6.0,  7.2,
                                                           8.4,  9.6,
                                                           10.8, 12.0,
                                                           13.2, 14.4,
                                                           15.6, 16.8,
                                                           18.0, 19.2,
                                                           20.4, 21.6,
                                                           22.8, 24.0,
                                                           25.2, 26.4,
                                                           27.6, 28.8}, aix::Shape{3,4,2}).value());
        CheckVectorApproxValues(sum.grad(), aix::Tensor(1.0, aix::Shape{3,3}).value());
        CheckVectorApproxValues(sum.value(), aix::tensor({ 36.0,   72.0, 108.0,
                                                           100.0,  200.0, 300.0,
                                                           164.0,  328.0, 492.0}, aix::Shape{3,3}).value());
    }

    SUBCASE("Complex 4")
    {
        auto a2 = aix::tensor({4.0f, 5.0f, 6.0f}, aix::Shape{3, 1}, { .m_requireGrad=true });
        auto b = aix::tensor({1.0f, 2.0f, 3.0f}, aix::Shape{3, 1}, { .m_requireGrad=true });

        auto z = a2 * b;
        z.retainGrad();
        auto sum = z;
        sum.backward(onesLike(sum));

        CHECK(z.shape() == Shape{3,1});
        CHECK(z.grad().shape() == Shape{3,1});
        CHECK(a2.grad().shape() == Shape{3,1});

        CheckVectorApproxValues(z, aix::tensor({4.0, 10.0, 18.0}, z.shape()));
        CheckVectorApproxValues(z.grad(), aix::Tensor(1.0, z.shape()).value());
        CheckVectorApproxValues(a2.grad(), aix::tensor({1.0,2.0,3.0}, a2.shape()).value());
    }

    SUBCASE("Complex 5")
    {
        auto a2 = aix::tensor({4.0f, 5.0f, 6.0f}, aix::Shape{3, 1}, { .m_requireGrad=true });
        auto b = aix::tensor({1.0f, 2.0f, 3.0f}, aix::Shape{3}, { .m_requireGrad=true });

        auto z = a2 * b;
        z.retainGrad();
        auto sum = z;
        sum.backward(onesLike(sum));

        CHECK(z.shape() == Shape{3,3});
        CHECK(z.grad().shape() == Shape{3,3});
        CHECK(a2.grad().shape() == Shape{3,1});

        CheckVectorApproxValues(z, aix::tensor({4.0, 8.0, 12.0,
                                                5.0, 10.0, 15.0,
                                                6.0, 12.0, 18.0}, z.shape()));
        CheckVectorApproxValues(z.grad(), aix::Tensor(1.0, z.shape()).value());
        CheckVectorApproxValues(a2.grad(), aix::Tensor(6.0, a2.shape()).value());
    }
}


TEST_CASE("Auto Grad - Squeeze")
{
    std::initializer_list<float> data = { 1.0, 2.0, 3.0, 4.0 };
    Shape shape{2,1,2};

    SUBCASE("dim 1")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto s = a.squeeze(1);
        s.backward(onesLike(s));
        CheckVectorApproxValues(a.grad(), aix::tensor({1.0, 1.0, 1.0, 1.0}, a.shape()).value());
    }
}


TEST_CASE("Auto Grad - Unsqueeze")
{
    std::initializer_list<float> data = { 1.0, 2.0, 3.0, 4.0 };
    Shape shape{2,2};

    SUBCASE("dim 1")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto s = a.unsqueeze(1);
        s.backward(onesLike(s));
        CheckVectorApproxValues(a.grad(), aix::tensor({1.0, 1.0, 1.0, 1.0}, a.shape()).value());
    }
}


TEST_CASE("Auto Grad - variance")
{
    std::initializer_list<float> data = { 1.0, 2.0,
                                          3.0, 4.0 };
    Shape shape{2,2};

    SUBCASE("default")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var();
        var.backward(onesLike(var));
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0000, -0.3333,
                                                        0.3333,  1.0000}, a.shape()).value());
    }

    SUBCASE("unbiased = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var  = a.var(true);
        var.backward(onesLike(var));
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0000, -0.3333,
                                                        0.3333,  1.0000}, a.shape()).value());
    }

    SUBCASE("unbiased = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var  = a.var(false);
        var.backward(onesLike(var));
        CheckVectorApproxValues(a.grad(), aix::tensor({-0.7500, -0.2500,
                                                        0.2500,  0.7500}, a.shape()).value());
    }

    SUBCASE("dim = 0 unbiased = default, keepdim = default")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(ssize_t(0));
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-2.0, -2.0,
                                                        2.0,  2.0}, shape).value());
    }

    SUBCASE("dim = 0 unbiased = true, keepdim = default")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(ssize_t(0), true);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-2.0, -2.0,
                                                        2.0,  2.0}, shape).value());
    }

    // ---

    SUBCASE("dim = 0 unbiased = true, keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(0, true, false);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-2.0, -2.0,
                                                        2.0,  2.0}, shape).value());
    }

    SUBCASE("dim = 0 unbiased = true, keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(0, true, true);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-2.0, -2.0,
                                                        2.0,  2.0}, shape).value());
    }

    SUBCASE("dim = 0 unbiased = false, keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(0, false, false);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0, -1.0,
                                                        1.0,  1.0}, shape).value());
    }

    SUBCASE("dim = 0 unbiased = false, keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(0, false, true);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{1, 2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0, -1.0,
                                                        1.0,  1.0}, shape).value());
    }

    // ---

    SUBCASE("dim = 1 unbiased = true, keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(1, true, false);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0, 1.0,
                                                       -1.0, 1.0}, shape).value());
    }

    SUBCASE("dim = 1 unbiased = true, keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(1, true, true);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), aix::tensor({-1.0, 1.0,
                                                       -1.0, 1.0}, shape).value());
    }

    SUBCASE("dim = 1 unbiased = false, keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(1, false, false);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2});
        CheckVectorApproxValues(a.grad(), aix::tensor({-0.5, 0.5,
                                                       -0.5, 0.5}, shape).value());
    }

    SUBCASE("dim = 1 unbiased = false, keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto var = a.var(1, false, true);
        var.backward(onesLike(var));
        CHECK(var.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), aix::tensor({-0.5, 0.5,
                                                       -0.5, 0.5}, shape).value());
    }
}


TEST_CASE("Auto Grad - Metal view chain permute slice mul backward parity")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device) return;

    auto cpuInput = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f,
                                 5.0f, 6.0f, 7.0f, 8.0f,
                                 9.0f, 10.0f, 11.0f, 12.0f,
                                 13.0f, 14.0f, 15.0f, 16.0f,
                                 17.0f, 18.0f, 19.0f, 20.0f,
                                 21.0f, 22.0f, 23.0f, 24.0f}, aix::Shape{2, 3, 4}, { .m_requireGrad=true });
    auto metalInput = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f,
                                   5.0f, 6.0f, 7.0f, 8.0f,
                                   9.0f, 10.0f, 11.0f, 12.0f,
                                   13.0f, 14.0f, 15.0f, 16.0f,
                                   17.0f, 18.0f, 19.0f, 20.0f,
                                   21.0f, 22.0f, 23.0f, 24.0f}, aix::Shape{2, 3, 4},
                                  { .m_requireGrad=true, .m_device=device.get() });

    auto cpuView = cpuInput.permute({1, 2, 0}).slice(1, 1, 4, 2);
    auto metalView = metalInput.permute({1, 2, 0}).slice(1, 1, 4, 2);

    CHECK_FALSE(cpuView.value().isContiguous());
    CHECK_FALSE(metalView.value().isContiguous());

    auto cpuLoss = (cpuView * cpuView).sum();
    auto metalLoss = (metalView * metalView).sum();

    cpuLoss.backward();
    metalLoss.backward();
    device->synchronize();

    CheckVectorApproxValues(metalLoss, cpuLoss);
    CheckVectorApproxValues(metalInput.grad(), cpuInput.grad());
}


TEST_CASE("Auto Grad - Metal Broadcast view sum backward parity")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device) return;

    auto cpuInput = aix::tensor({1.0f, 2.0f, 3.0f}, aix::Shape{1, 3}, { .m_requireGrad=true });
    auto cpuOther = aix::tensor({4.0f, 5.0f, 6.0f,
                                 7.0f, 8.0f, 9.0f}, aix::Shape{2, 3}, { .m_requireGrad=true });
    auto metalInput = aix::tensor({1.0f, 2.0f, 3.0f}, aix::Shape{1, 3},
                                  { .m_requireGrad=true, .m_device=device.get() });
    auto metalOther = aix::tensor({4.0f, 5.0f, 6.0f,
                                   7.0f, 8.0f, 9.0f}, aix::Shape{2, 3},
                                  { .m_requireGrad=true, .m_device=device.get() });

    auto cpuView = cpuInput.broadcastTo({2, 3});
    auto metalView = metalInput.broadcastTo({2, 3});

    CHECK_FALSE(cpuView.value().isContiguous());
    CHECK_FALSE(metalView.value().isContiguous());

    auto cpuLoss = (cpuView * cpuOther).sum();
    auto metalLoss = (metalView * metalOther).sum();

    cpuLoss.backward();
    metalLoss.backward();
    device->synchronize();

    CheckVectorApproxValues(metalLoss, cpuLoss);
    CheckVectorApproxValues(metalInput.grad(), cpuInput.grad());
    CheckVectorApproxValues(metalOther.grad(), cpuOther.grad());
}


TEST_CASE("Auto Grad - retainGrad stores dense gradients for sliced and broadcast views")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device) continue;
        CAPTURE(static_cast<size_t>(type));

        auto input = ones({6}, { .m_requireGrad=true, .m_device=device.get() });
        auto sliced = input.slice(0, 1, 6, 2);
        auto expanded = sliced.broadcastTo({2, 3});
        sliced.retainGrad();
        expanded.retainGrad();

        auto seed = tensor({1.f, -2.f, 3.f, 4.f, 5.f, -6.f}, {2, 3}, { .m_device=device.get() });
        expanded.backward(seed);

        CHECK(expanded.grad().shape() == expanded.shape());
        CHECK(expanded.grad().isContiguous());
        CheckVectorApproxValues(expanded.grad(), seed.value());
        CHECK(sliced.grad().shape() == sliced.shape());
        CHECK(sliced.grad().isContiguous());
        CheckVectorApproxValues(sliced.grad(), tensor({5.f, 3.f, -3.f}).value());
        CheckVectorApproxValues(input.grad(), tensor({0.f, 5.f, 0.f, 3.f, 0.f, -3.f}).value());
    }
}


TEST_CASE("Auto Grad - multi-axis broadcast backward literal gradients")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device) continue;
        CAPTURE(static_cast<size_t>(type));
        for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            CAPTURE(static_cast<size_t>(dtype));
            const TensorOptions options{.m_requireGrad=true, .m_dtype=dtype, .m_device=device.get()};
            auto seed = tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {2, 2, 3},
                               {.m_dtype=dtype, .m_device=device.get()});
            auto check = [&](const Shape& shape, std::initializer_list<float> expected)
            {
                auto input = Tensor(1, shape, options);
                auto output = input.broadcastTo(seed.shape());
                output.backward(seed);
                output.backward(seed);
                device->synchronize();
                CHECK(input.grad().shape() == shape);
                CHECK(input.grad().dataType() == dtype);
                CHECK(input.grad().device() == device.get());
                auto actual = input.grad().to(&defaultDevice).to(DataType::kFloat32);
                REQUIRE(actual.size() == expected.size());
                size_t i = 0;
                for (auto value : expected) CHECK(actual.data<float>()[i++] == 2 * value);
            };
            check({3}, {22, 26, 30});
            check({2, 1}, {30, 48});
            check({1, 2, 1}, {30, 48});
            check({}, {78});
            check({1, 2, 3}, {8, 10, 12, 14, 16, 18});

            auto singleton = Tensor(1, {2, 3}, options);
            auto leading = singleton.broadcastTo({1, 2, 3});
            auto leadingSeed = tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {1, 2, 3},
                                      {.m_dtype=dtype, .m_device=device.get()});
            leading.backward(leadingSeed);
            device->synchronize();
            CheckVectorApproxValues(singleton.grad().to(&defaultDevice).to(DataType::kFloat32),
                                    TensorValue({1, 2, 3, 4, 5, 6}, {2, 3}, &defaultDevice));

            auto input = Tensor(1, {1, 3}, options);
            auto empty = input.broadcastTo({0, 3});
            auto emptySeed = Tensor(Shape{0, 3}, {.m_dtype=dtype, .m_device=device.get()});
            empty.backward(emptySeed);
            device->synchronize();
            CheckVectorApproxValues(input.grad().to(&defaultDevice).to(DataType::kFloat32),
                                    TensorValue(0, {1, 3}, &defaultDevice));
        }
    }
}


TEST_CASE("Auto Grad - multi-axis sum broadcasts weighted gradients")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device) continue;
        CAPTURE(static_cast<size_t>(type));
        for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            CAPTURE(static_cast<size_t>(dtype));
            const TensorOptions options{.m_requireGrad=true, .m_dtype=dtype, .m_device=device.get()};
            for (const SIndex& axes : {SIndex{2, 0}, SIndex{0, 1, 2}, SIndex{1}, SIndex{}, SIndex{-1, -3}, SIndex{0, -1}})
            {
                for (bool keepDim : {false, true})
                {
                    auto input = Tensor(1, {2, 3, 2}, options);
                    auto result = input.sum(axes, keepDim);
                    std::vector<float> weights(result.value().size());
                    std::iota(weights.begin(), weights.end(), 1.0f);
                    auto seed = Tensor(weights.data(), weights.size(), DataType::kFloat32, result.shape(),
                                       {.m_dtype=dtype, .m_device=device.get()});
                    result.backward(seed);
                    result.backward(seed);
                    device->synchronize();
                    auto actual = input.grad().to(&defaultDevice).to(DataType::kFloat32);
                    CHECK(actual.shape() == input.shape());
                    CHECK(input.grad().dataType() == dtype);
                    CHECK(input.grad().device() == device.get());
                    for (size_t i = 0; i < actual.size(); ++i)
                    {
                        const size_t output = axes.empty() || axes.size() == 3 ? 0 :
                                              axes.size() == 2 ? (i / 2) % 3 : (i / 6) * 2 + i % 2;
                        CHECK(actual.data<float>()[i] == 2 * weights[output]);
                    }
                }
            }

            auto scalar = Tensor(3, {}, options);
            scalar.sum({}).backward();
            scalar.sum(0).backward();
            scalar.sum({-1}).backward();
            auto singleton = Tensor(2, {2, 1, 3}, options);
            singleton.sum({1}).sum().backward();
            auto empty = Tensor(Shape{2, 0, 3}, options);
            empty.sum({1}).sum().backward();
            auto emptyResult = empty.sum({0});
            emptyResult.retainGrad();
            emptyResult.sum().backward();
            device->synchronize();
            CHECK(scalar.grad().to(&defaultDevice).to(DataType::kFloat32).item<float>() == 3);
            CheckVectorApproxValues(singleton.grad().to(&defaultDevice).to(DataType::kFloat32),
                                    TensorValue(1, {2, 1, 3}, &defaultDevice));
            CHECK(empty.grad().shape() == Shape{2, 0, 3});
            CHECK(empty.grad().size() == 0);
            CHECK(emptyResult.grad().shape() == Shape{0, 3});
            CHECK(emptyResult.grad().size() == 0);
            empty.zeroGrad();
            emptyResult.zeroGrad();

            auto input = Tensor(1, {2, 3, 2}, options);
            auto stridedSeed = tensor({99.0f, 1.0f, 99.0f, 2.0f, 99.0f, 3.0f}, {6},
                                       {.m_dtype=dtype, .m_device=device.get()}).slice(0, 1, 6, 2);
            input.sum({2, 0}).backward(stridedSeed);
            device->synchronize();
            CheckVectorApproxValues(input.grad().to(&defaultDevice).to(DataType::kFloat32),
                                    TensorValue({1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3}, {2, 3, 2}, &defaultDevice));
        }
    }
}

TEST_CASE("Auto Grad - transpose matmul backward parity")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device) return;

    auto cpuLhsBase = aix::tensor({1.0f, 2.0f,
                                   3.0f, 4.0f,
                                   5.0f, 6.0f}, aix::Shape{3, 2}, { .m_requireGrad=true });
    auto cpuLhs = cpuLhsBase.transpose(0, 1);
    auto cpuRhs = aix::tensor({7.0f, 8.0f, 9.0f, 10.0f,
                               11.0f, 12.0f, 13.0f, 14.0f,
                               15.0f, 16.0f, 17.0f, 18.0f}, aix::Shape{3, 4}, { .m_requireGrad=true });
    auto metalLhsBase = aix::tensor({1.0f, 2.0f,
                                     3.0f, 4.0f,
                                     5.0f, 6.0f}, aix::Shape{3, 2},
                                    { .m_requireGrad=true, .m_device=device.get() });
    auto metalLhs = metalLhsBase.transpose(0, 1);
    auto metalRhs = aix::tensor({7.0f, 8.0f, 9.0f, 10.0f,
                                 11.0f, 12.0f, 13.0f, 14.0f,
                                 15.0f, 16.0f, 17.0f, 18.0f}, aix::Shape{3, 4},
                                { .m_requireGrad=true, .m_device=device.get() });

    CHECK_FALSE(cpuLhs.value().isContiguous());
    CHECK_FALSE(metalLhs.value().isContiguous());

    auto cpuLoss = cpuLhs.matmul(cpuRhs).sum();
    auto metalLoss = metalLhs.matmul(metalRhs).sum();

    cpuLoss.backward();
    metalLoss.backward();
    device->synchronize();

    CheckVectorApproxValues(metalLoss, cpuLoss);
    CheckVectorApproxValues(metalLhsBase.grad(), cpuLhsBase.grad());
    CheckVectorApproxValues(metalRhs.grad(), cpuRhs.grad());
}


TEST_CASE("Auto Grad - self matmul backward")
{
    SUBCASE("2x2")
    {
        auto a = aix::tensor({1.0f, 2.0f,
                              3.0f, 4.0f}, aix::Shape{2, 2}, { .m_requireGrad=true });

        auto loss = a.matmul(a).sum();
        loss.backward();

        // x.matmul(x) -> grad = (seed @ x^T + x^T @ seed), seed is all ones
        // x = [[1,2],[3,4]], x^T = [[1,3],[2,4]]
        // seed @ x^T = [[1,1],[1,1]] @ [[1,3],[2,4]] = [[3,7],[3,7]]
        // x^T @ seed = [[1,3],[2,4]] @ [[1,1],[1,1]] = [[4,4],[6,6]]
        // grad = [[7,11],[9,13]]
        CHECK(a.grad().shape() == a.shape());
        auto grad = a.grad().data<float>();
        CHECK(grad[0] == Approx(7.0f));
        CHECK(grad[1] == Approx(11.0f));
        CHECK(grad[2] == Approx(9.0f));
        CHECK(grad[3] == Approx(13.0f));
    }

    SUBCASE("3x3 Metal parity")
    {
        auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
        if (!device) return;

        auto cpuA = aix::tensor({1.0f, 2.0f, 3.0f,
                                 4.0f, 5.0f, 6.0f,
                                 7.0f, 8.0f, 9.0f}, aix::Shape{3, 3}, { .m_requireGrad=true });
        auto metalA = aix::tensor({1.0f, 2.0f, 3.0f,
                                   4.0f, 5.0f, 6.0f,
                                   7.0f, 8.0f, 9.0f}, aix::Shape{3, 3},
                                  { .m_requireGrad=true, .m_device=device.get() });

        auto cpuLoss = cpuA.matmul(cpuA).sum();
        auto metalLoss = metalA.matmul(metalA).sum();

        cpuLoss.backward();
        metalLoss.backward();
        device->synchronize();

        CheckVectorApproxValues(metalLoss, cpuLoss);
        CheckVectorApproxValues(metalA.grad(), cpuA.grad());
    }
}


TEST_CASE("Auto Grad - self sub backward")
{
    SUBCASE("scalar")
    {
        auto a = aix::tensor(5.0, {}).requireGrad(true);
        auto loss = (a - a).sum();
        loss.backward();

        CHECK(a.grad().item<float>() == Approx(0.0f));
    }

    SUBCASE("2x2 Metal parity")
    {
        auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
        if (!device) return;

        auto cpuA = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, aix::Shape{2, 2}, { .m_requireGrad=true });
        auto metalA = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, aix::Shape{2, 2},
                                  { .m_requireGrad=true, .m_device=device.get() });

        auto cpuLoss = (cpuA - cpuA).sum();
        auto metalLoss = (metalA - metalA).sum();

        cpuLoss.backward();
        metalLoss.backward();
        device->synchronize();

        CheckVectorApproxValues(metalA.grad(), cpuA.grad());

        auto grad = cpuA.grad().data<float>();
        for (size_t i = 0; i < cpuA.grad().size(); ++i)
        {
            CHECK(grad[i] == Approx(0.0f));
        }
    }
}


TEST_CASE("Auto Grad - reduction integration nonuniform seeds and mean composition")
{
    for (auto deviceType : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(deviceType);
        if (!device) continue;
        CAPTURE(static_cast<size_t>(deviceType));
        TensorOptions options{.m_requireGrad=true, .m_device=device.get()};
        for (bool keepDim : {false, true})
        {
            auto input = tensor({1.0f, 5.0f, 5.0f, 4.0f, 4.0f, 3.0f}, {2, 3}, options);
            auto sum = input.sum(-1, keepDim);
            auto seed = tensor({2.0f, 7.0f}, sum.shape(), {.m_device=device.get()});
            sum.backward(seed);
            CheckVectorApproxValues(input.grad(), tensor({2.0f, 2.0f, 2.0f, 7.0f, 7.0f, 7.0f}, {2, 3}).value());
        }
        auto input = tensor({1.0f, 5.0f, 5.0f, 4.0f, 4.0f, 3.0f}, {2, 3}, options);
        auto max = input.max(-1, true);
        max.backward(tensor({2.0f, 7.0f}, {2, 1}, {.m_device=device.get()}));
        CheckVectorApproxValues(input.grad(), tensor({0.0f, 2.0f, 0.0f, 7.0f, 0.0f, 0.0f}, {2, 3}).value());

        auto globalInput = tensor({1.0f, 5.0f, 5.0f, 4.0f, 4.0f, 3.0f}, {2, 3}, options);
        auto globalMax = globalInput.max();
        globalMax.backward(Tensor(3.0f, {}, {.m_device=device.get()}));
        CheckVectorApproxValues(globalInput.grad(), tensor({0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 3}).value());

        auto meanInput = tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, options);
        auto mean = meanInput.mean(-1, true);
        CheckVectorApproxValues(mean, tensor({2.0f, 5.0f}, {2, 1}));
        mean.backward(tensor({3.0f, 6.0f}, {2, 1}, {.m_device=device.get()}));
        CheckVectorApproxValues(meanInput.grad(), tensor({1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f}, {2, 3}).value());
    }
}


TEST_CASE("Auto Grad - max")
{
    SUBCASE("scalar")
    {
        auto a = aix::tensor(5.0, {}).requireGrad(true);
        auto max = a.max();
        max.backward();
        CHECK(max.shape() == Shape{});
        CHECK(max.value().item<float>() == 5.0);
        CHECK(a.grad().shape() == Shape{});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("1x1 tensor")
    {
        auto a = aix::tensor({5.0}, {1, 1}).requireGrad(true);
        auto max = a.max();
        max.backward();
        CHECK(max.shape() == Shape{});
        CHECK(max.value().item<float>() == 5.0);
        CHECK(a.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("2x2 tensor - first is max")
    {
        auto a = aix::tensor({10.0, 9.0, 8.0, -10.0 }, {2,2}).requireGrad(true);
        auto max = a.max();
        max.backward();
        CHECK(max.shape() == Shape{});
        CHECK(max.value().item<float>() == 10.0);
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0, 0.0, 0.0, 0.0 }, a.shape()).value());
    }

    SUBCASE("2x2 tensor - last is max")
    {
        auto a = aix::tensor({-10.0, 9.0, 8.0, 10.0 }, {2,2}).requireGrad(true);
        auto max = a.max();
        max.backward();
        CHECK(max.shape() == Shape{});
        CHECK(max.value().item<float>() == 10.0);
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 0.0, 1.0 }, a.shape()).value());
    }

    SUBCASE("2x2 tensor - first found max")
    {
        auto a = aix::tensor({7.0, 8.0, 9.0, 9.0 }, {2,2}).requireGrad(true);
        auto max = a.max();
        max.backward();
        CHECK(max.shape() == Shape{});
        CHECK(max.value().item<float>() == 9.0);
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 1.0, 0.0 }, a.shape()).value());
    }

    SUBCASE("2x2 tensor - complex")
    {
        auto a = aix::tensor({1.0, 4.0, 3.0, 2.0}, {2,2}).requireGrad(true);
        auto max = a.max() * a;
        max.backward(onesLike(max));
        CHECK(max.shape() == Shape{2,2});
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 4.0, 14.0, 4.0, 4.0 }, a.shape()).value());
    }
}


TEST_CASE("Auto Grad - argmax")
{
    SUBCASE("scalar")
    {
        auto a = aix::tensor(5.0, {}).requireGrad(true);
        auto amax = a.argmax();
        amax.backward(onesLike(amax));
        CHECK(amax.shape() == Shape{});
        CHECK(amax.value().item<int32_t>() == 0);
        CHECK(a.grad().shape() == Shape{});
        CheckVectorApproxValues(a.grad(), aix::Tensor(0.0, a.shape()).value());
    }

    SUBCASE("1 tensor")
    {
        auto a = aix::Tensor(5.0, Shape{1}).requireGrad(true);
        auto amax = a.argmax();
        amax.backward(onesLike(amax));
        CHECK(amax.shape() == Shape{});
        CHECK(amax.value().item<int32_t>() == 0);
        CHECK(a.grad().shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), aix::Tensor(0.0, a.shape()).value());
    }

    SUBCASE("1x1 tensor")
    {
        auto a = aix::Tensor(5.0, Shape{1,1}).requireGrad(true);
        auto amax = a.argmax();
        amax.backward(onesLike(amax));
        CHECK(amax.shape() == Shape{});
        CHECK(amax.value().item<int32_t>() == 0);
        CHECK(a.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), aix::Tensor(0.0, a.shape()).value());
    }

    SUBCASE("2x2 tensor")
    {
        auto a = aix::tensor({1.0,2.0,3.0,4.0}, Shape{2,2}).requireGrad(true);
        auto amax = a.argmax();
        amax.backward(onesLike(amax));
        CHECK(amax.shape() == Shape{});
        CHECK(amax.value().item<int32_t>() == 3);
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::Tensor(0.0, a.shape()).value());
    }

    SUBCASE("2x2 tensor - complex")
    {
        auto a = aix::tensor({1.0,4.0,3.0,2.0}, Shape{2,2}).requireGrad(true);
        auto amax = a.argmax() * a;
        amax.backward(onesLike(amax));
        CHECK(amax.shape() == Shape{2,2});
        CHECK(a.grad().shape() == Shape{2,2});
        CheckVectorApproxValues(a.grad(), aix::Tensor(1.0, a.shape()).value());
    }
}


TEST_CASE("Auto Grad - max with dimension")
{
    std::initializer_list<float> data = { 1.0, 2.0, 3.0,
                                          4.0, 6.0, 5.0,
                                          9.0, 8.0, 7.0 };
    Shape shape{3,3};

    SUBCASE("{} dim = 0 keepdim = false")
    {
        auto a = aix::Tensor(5, {}).requireGrad(true);
        auto max = a.max(0, false);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("{} dim = 0 keepdim = true")
    {
        auto a = aix::Tensor(5, {}).requireGrad(true);
        auto max = a.max(0, true);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("{1} dim = 0 keepdim = false")
    {
        auto a = aix::Tensor(5, {1}).requireGrad(true);
        auto max = a.max(0, false);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("{1} dim = 0 keepdim = true")
    {
        auto a = aix::Tensor(5, {1}).requireGrad(true);
        auto max = a.max(0, true);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("{1,1} dim = 0 keepdim = false")
    {
        auto a = aix::Tensor(5, {1,1}).requireGrad(true);
        auto max = a.max(0, false);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }

    SUBCASE("{1,1} dim = 0 keepdim = true")
    {
        auto a = aix::Tensor(5, {1,1}).requireGrad(true);
        auto max = a.max(0, true);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 1.0 }, a.shape()).value());
    }


    SUBCASE("{3,3} dim = 0 keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto max = a.max(0, false);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{3,3});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                        0.0, 0.0, 0.0,
                                                        1.0, 1.0, 1.0 }, a.shape()).value());
    }

    SUBCASE("{3,3} dim = 0 keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto max = a.max(0, true);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{3,3});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                        0.0, 0.0, 0.0,
                                                        1.0, 1.0, 1.0 }, a.shape()).value());
    }

    // ---

    SUBCASE("{3,3} dim = 1 keepdim = false")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto max = a.max(1, false);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{3,3});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 1.0,
                                                        0.0, 1.0, 0.0,
                                                        1.0, 0.0, 0.0 }, a.shape()).value());
    }

    SUBCASE("{3,3} dim = 1 keepdim = true")
    {
        auto a = aix::tensor(data, shape).requireGrad(true);
        auto max = a.max(1, true);
        max.backward(onesLike(max));
        CHECK(a.shape() == Shape{3,3});
        CheckVectorApproxValues(a.grad(), aix::tensor({ 0.0, 0.0, 1.0,
                                                        0.0, 1.0, 0.0,
                                                        1.0, 0.0, 0.0 }, a.shape()).value());
    }
}


TEST_CASE("Auto Grad - slice")
{
    auto t33  = aix::tensor({1.0, 2.0, 3.0,
                             4.0, 5.0, 6.0,
                             7.0, 8.0, 9.0}, aix::Shape{3,3}).requireGrad(true);

    auto t222  = aix::tensor({1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0}, aix::Shape{2,2,2}).requireGrad(true);

    // Default parameters

    SUBCASE("Shape{1} - default parameters")
    {
        auto t3  = aix::tensor({5.0}, aix::Shape{1}).requireGrad(true);
        auto t = t3.slice();
        t.backward(onesLike(t));
        CHECK(t3.grad().shape() == Shape{1});
        CheckVectorApproxValues(t3.grad(), aix::Tensor(1.0, t3.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - default parameters")
    {
        auto t3  = aix::tensor({5.0}, aix::Shape{1,1}).requireGrad(true);
        auto t = t3.slice();
        t.backward(onesLike(t));
        CHECK(t3.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t3.grad(), aix::Tensor(1.0, t3.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - default parameters")
    {
        auto t = t33.slice();
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::Tensor(1.0, t33.grad().shape()).value());
    }

    // Dim 0

    SUBCASE("Shape{1,1} - dim=0 start=0 end=1 step=1")
    {
        auto t11  = aix::tensor({5.0}, aix::Shape{1,1}).requireGrad(true);
        auto t = t11.slice(0,0,1,1);
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(1.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=3 step=1")
    {
        auto t = t33.slice(0,0,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::Tensor(1.0, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=2 step=1")
    {
        auto t = t33.slice(0,0,2,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=-2 start=-3 end=-1 step=1")
    {
        auto t = t33.slice(-2,-3,-1,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=1 step=1")
    {
        auto t = t33.slice(0,0,1,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=1 end=3 step=1")
    {
        auto t = t33.slice(0,1,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0,
                                                          1.0, 1.0, 1.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=2 end=3 step=1")
    {
        auto t = t33.slice(0,2,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=3 step=2")
    {
        auto t = t33.slice(0,0,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=3 step=3")
    {
        auto t = t33.slice(0,0,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=0 end=3 step=4")
    {
        auto t = t33.slice(0,0,3,4);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=1 end=3 step=2")
    {
        auto t = t33.slice(0,1,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=1 end=3 step=3")
    {
        auto t = t33.slice(0,1,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=2 end=3 step=2")
    {
        auto t = t33.slice(0,2,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 start=2 end=3 step=3")
    {
        auto t = t33.slice(0,2,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0, 0.0, 0.0,
                                                          0.0, 0.0, 0.0,
                                                          1.0, 1.0, 1.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 start=0 end=2 step=1")
    {
        auto t = t33.slice(0,0,2,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 1.0, 1.0, 1.0,
                                                          1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0, }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 start=0 end=1 step=1")
    {
        auto t = t222.slice(0,0,1,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 1.0, 1.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           0.0, 0.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 start=1 end=2 step=1")
    {
        auto t = t222.slice(0,1,2,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 0.0, 0.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 start=1 end=2 step=2")
    {
        auto t = t222.slice(0,1,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 0.0, 0.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-3 start=-2 end=2 step=2")
    {
        auto t = t222.slice(-3,-2,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 1.0, 1.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           0.0, 0.0, }, t222.grad().shape()).value());
    }

    // Dim 1

    SUBCASE("Shape{1,1} - dim=1 start=0 end=1 step=1")
    {
        auto t3  = aix::tensor({5.0}, aix::Shape{1,1}).requireGrad(true);
        auto t = t3.slice(1,0,1,1);
        t.backward(onesLike(t));
        CHECK(t3.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t3.grad(), aix::Tensor(1.0, t3.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=3 step=1")
    {
        auto t = t33.slice(1,0,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::Tensor(1.0, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=2 step=1")
    {
        auto t = t33.slice(1,0,2,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          1.0, 1.0, 0.0,
                                                          1.0, 1.0, 0.0,
                                                          1.0, 1.0, 0.0,
                                                         }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=1 step=1")
    {
        auto t = t33.slice(1,0,1,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=1 end=3 step=1")
    {
        auto t = t33.slice(1,1,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 1.0, 1.0,
                                                          0.0, 1.0, 1.0,
                                                          0.0, 1.0, 1.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=2 end=3 step=1")
    {
        auto t = t33.slice(1,2,3,1);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=3 step=2")
    {
        auto t = t33.slice(1,0,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          1.0, 0.0, 1.0,
                                                          1.0, 0.0, 1.0,
                                                          1.0, 0.0, 1.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=3 step=3")
    {
        auto t = t33.slice(1,0,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=0 end=3 step=4")
    {
        auto t = t33.slice(1,0,3,4);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                          1.0, 0.0, 0.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=1 end=3 step=2")
    {
        auto t = t33.slice(1,1,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 1.0, 0.0,
                                                          0.0, 1.0, 0.0,
                                                          0.0, 1.0, 0.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=1 end=3 step=3")
    {
        auto t = t33.slice(1,1,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 1.0, 0.0,
                                                          0.0, 1.0, 0.0,
                                                          0.0, 1.0, 0.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=2 end=3 step=2")
    {
        auto t = t33.slice(1,2,3,2);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 start=2 end=3 step=3")
    {
        auto t = t33.slice(1,2,3,3);
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                          0.0, 0.0, 1.0,
                                                        }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 start=0 end=2 step=1")
    {
        auto t = t222.slice(1,0,2,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 start=0 end=1 step=1")
    {
        auto t = t222.slice(1,0,1,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 start=1 end=2 step=1")
    {
        auto t = t222.slice(1,1,2,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 start=1 end=2 step=2")
    {
        auto t = t222.slice(1,1,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-2 start=1 end=2 step=2")
    {
        auto t = t222.slice(-2,1,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                           0.0, 0.0,
                                                           1.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    // Dim 2

    SUBCASE("Shape{2,2,2} - dim=2 start=0 end=2 step=1")
    {
        auto t = t222.slice(2,0,2,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                           1.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 start=0 end=1 step=1")
    {
        auto t = t222.slice(2,0,1,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           1.0, 0.0,
                                                           1.0, 0.0,
                                                           1.0, 0.0,
                                                           1.0, 0.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 start=1 end=2 step=1")
    {
        auto t = t222.slice(2,1,2,1);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 start=1 end=2 step=2")
    {
        auto t = t222.slice(2,1,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-1 start=1 end=2 step=2")
    {
        auto t = t222.slice(-1,1,2,2);
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                           0.0, 1.0,
                                                         }, t222.grad().shape()).value());
    }

    SUBCASE("invalid parameters")
    {
        CHECK_THROWS_AS({ aix::Tensor(5.0, aix::Shape{}).slice(); }, std::invalid_argument);
        CHECK_THROWS_AS({ t33.slice(0, 0, 1, 0); }, std::invalid_argument);
        CHECK_THROWS_AS({ t33.slice(0, 0, 0, 1); }, std::invalid_argument);
    }
}


TEST_CASE("Auto Grad - tril")
{
    auto ts  = aix::tensor(5.0).requireGrad(true);
    auto t1  = aix::tensor({5.0}, aix::Shape{1}).requireGrad(true);
    auto t11  = aix::tensor({5.0}, aix::Shape{1,1}).requireGrad(true);
    auto t33  = aix::tensor({1.0, 2.0, 3.0,
                             4.0, 5.0, 6.0,
                             7.0, 8.0, 9.0}, aix::Shape{3,3}).requireGrad(true);
    auto t222  = aix::tensor({1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0}, aix::Shape{2,2,2}).requireGrad(true);

    // Default parameters

    SUBCASE("Shape{1,1} - diagonal=default")
    {
        auto t = t11.tril() * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(10.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=default")
    {
        auto t = t33.tril() * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                           2.0,  0.0,  0.0,
                                                           8.0, 10.0,  0.0,
                                                          14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - diagonal=1")
    {
        auto t = t11.tril(1) * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(10.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - diagonal=-1")
    {
        auto t = t11.tril(-1) * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(0.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=0")
    {
        auto t = t33.tril(0) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  2.0,  0.0,  0.0,
                                                           8.0, 10.0,  0.0,
                                                          14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=1")
    {
        auto t = t33.tril(1) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  2.0,  4.0,  0.0,
                                                           8.0, 10.0, 12.0,
                                                          14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=2")
    {
        auto t = t33.tril(2) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  2.0,  4.0,  6.0,
                                                           8.0, 10.0, 12.0,
                                                          14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-1")
    {
        auto t = t33.tril(-1) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  0.0,  0.0, 0.0,
                                                           8.0,  0.0, 0.0,
                                                          14.0, 16.0, 0.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-2")
    {
        auto t = t33.tril(-2) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  0.0, 0.0, 0.0,
                                                           0.0, 0.0, 0.0,
                                                          14.0, 0.0, 0.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-3")
    {
        auto t = t33.tril(-3) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  0.0, 0.0, 0.0,
                                                           0.0, 0.0, 0.0,
                                                           0.0, 0.0, 0.0 }, t33.grad().shape()).value());
    }

    // ---

    SUBCASE("Shape{2,2,2} - diagonal=0")
    {
        auto t = t222.tril(0) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  2.0,  0.0,
                                                            6.0,  8.0,
                                                           10.0,  0.0,
                                                           14.0, 16.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=1")
    {
        auto t = t222.tril(1) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  2.0,  4.0,
                                                            6.0,  8.0,
                                                           10.0, 12.0,
                                                           14.0, 16.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=-1")
    {
        auto t = t222.tril(-1) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  0.0, 0.0,
                                                            6.0, 0.0,
                                                            0.0, 0.0,
                                                           14.0, 0.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=-2")
    {
        auto t = t222.tril(-2) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  0.0, 0.0,
                                                            0.0, 0.0,
                                                            0.0, 0.0,
                                                            0.0, 0.0, }, t222.grad().shape()).value());
    }

}


TEST_CASE("Auto Grad - triu")
{
    auto ts  = aix::tensor(5.0).requireGrad(true);
    auto t1  = aix::tensor({5.0}, aix::Shape{1}).requireGrad(true);
    auto t11  = aix::tensor({5.0}, aix::Shape{1,1}).requireGrad(true);
    auto t33  = aix::tensor({1.0, 2.0, 3.0,
                             4.0, 5.0, 6.0,
                             7.0, 8.0, 9.0}, aix::Shape{3,3}).requireGrad(true);
    auto t222  = aix::tensor({1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0}, aix::Shape{2,2,2}).requireGrad(true);

    // Default parameters

    SUBCASE("Shape{1,1} - diagonal=default")
    {
        auto t = t11.triu() * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(10.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=default")
    {
        auto t = t33.triu() * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({
                                                           2.0,  4.0,  6.0,
                                                           0.0, 10.0, 12.0,
                                                           0.0,  0.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - diagonal=1")
    {
        auto t = t11.triu(1) * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(0.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - diagonal=-1")
    {
        auto t = t11.triu(-1) * t11;
        t.backward(onesLike(t));
        CHECK(t11.grad().shape() == Shape{1,1});
        CheckVectorApproxValues(t11.grad(), aix::Tensor(10.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=0")
    {
        auto t = t33.triu(0) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({  2.0,  4.0,  6.0,
                                                           0.0, 10.0, 12.0,
                                                           0.0,  0.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=1")
    {
        auto t = t33.triu(1) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0,  4.0,  6.0,
                                                          0.0,  0.0, 12.0,
                                                          0.0,  0.0,  0.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=2")
    {
        auto t = t33.triu(2) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 0.0,  0.0,  6.0,
                                                          0.0,  0.0,  0.0,
                                                          0.0,  0.0,  0.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-1")
    {
        auto t = t33.triu(-1) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 2.0,  4.0,  6.0,
                                                          8.0, 10.0, 12.0,
                                                          0.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-2")
    {
        auto t = t33.triu(-2) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 2.0,  4.0,  6.0,
                                                          8.0, 10.0, 12.0,
                                                         14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - diagonal=-3")
    {
        auto t = t33.triu(-3) * t33;
        t.backward(onesLike(t));
        CHECK(t33.grad().shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({ 2.0,  4.0,  6.0,
                                                          8.0, 10.0, 12.0,
                                                         14.0, 16.0, 18.0 }, t33.grad().shape()).value());
    }

    // ---

    SUBCASE("Shape{2,2,2} - diagonal=0")
    {
        auto t = t222.triu(0) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  2.0,  4.0,
                                                            0.0,  8.0,
                                                           10.0, 12.0,
                                                            0.0, 16.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=1")
    {
        auto t = t222.triu(1) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  0.0,  4.0,
                                                            0.0,  0.0,
                                                            0.0, 12.0,
                                                            0.0,  0.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=-1")
    {
        auto t = t222.triu(-1) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  2.0,  4.0,
                                                            6.0,  8.0,
                                                           10.0, 12.0,
                                                           14.0, 16.0, }, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - diagonal=-2")
    {
        auto t = t222.triu(-2) * t222;
        t.backward(onesLike(t));
        CHECK(t222.grad().shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({  2.0,  4.0,
                                                            6.0,  8.0,
                                                           10.0, 12.0,
                                                           14.0, 16.0, }, t222.grad().shape()).value());
    }

}


TEST_CASE("Auto Grad - Cat")
{
    auto ts  = aix::tensor(5.0).requireGrad(true);
    auto t1  = aix::tensor({5.0}, Shape{1}).requireGrad(true);
    auto t11 = aix::tensor({5.0}, Shape{1,1}).requireGrad(true);
    auto t33 = aix::tensor({ 1.0, 2.0, 3.0,
                             4.0, 5.0, 6.0,
                             7.0, 8.0, 9.0 }, Shape{3,3}).requireGrad(true);
    auto t222 = aix::tensor({ 1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0 }, Shape{2,2,2}).requireGrad(true);

    SUBCASE("Shape{1} - dim=0")
    {
        auto t = aix::cat({t1}, 0);
        t.backward(onesLike(t));
        CHECK(t.grad().shape() == Shape{1});
        CheckVectorApproxValues(t.grad(), aix::tensor({1.0}, t.grad().shape()).value());
    }

    SUBCASE("Shape{1} - dim=0 - 2x")
    {
        auto t = aix::cat({t1,t1}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t1.grad(), aix::Tensor(2.0, t1.grad().shape()).value());
    }

    SUBCASE("Shape{1} - dim=-1 - 2x")
    {
        auto t = aix::cat({t1,t1}, -1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t1.grad(), aix::Tensor(2.0, t1.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=0")
    {
        auto t = aix::cat({t11}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(1.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=0 - 2x")
    {
        auto t = aix::cat({t11,t11}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(2.0, t11.shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=-2 - 2x")
    {
        auto t = aix::cat({t11,t11}, -2);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(2.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=1 - 2x")
    {
        auto t = aix::cat({t11, t11}, 1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(2.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=-1 - 2x")
    {
        auto t = aix::cat({t11, t11}, -1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(2.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{1,1} - dim=-1 - 2x")
    {
        auto t = aix::cat({t11, t11}, -1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(2.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0")
    {
        auto t = aix::cat({t33}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t33.grad(), aix::Tensor(1.0, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - 2x")
    {
        auto t = aix::cat({t33, t33}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t33.grad(), aix::Tensor(2.0, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - 2x")
    {
        auto t = aix::cat({t33, t33}, 1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t33.grad(), aix::Tensor(2.0, t33.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 - 2x")
    {
        auto t = aix::cat({t222,t222}, 0);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::Tensor(2.0, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-3 - 3x")
    {
        auto t = aix::cat({t222,t222,t222}, -3);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::Tensor(3.0, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 - 2x")
    {
        auto t = aix::cat({t222,t222}, 1);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::Tensor(2.0, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 - 2x")
    {
        auto t = aix::cat({t222,t222}, 2);
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::Tensor(2.0, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-1 - 2x - complex")
    {
        auto t224 = aix::tensor({1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,
                                 9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0}, {2,2,4}).requireGrad(true);
        auto t = aix::cat({t222,t222}, -1) * t224;
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::tensor({  4.0,  6.0,
                                                           12.0, 14.0,
                                                           20.0, 22.0,
                                                           28.0, 30.0, }, t222.grad().shape()).value());
        CheckVectorApproxValues(t224.grad(), aix::tensor({ 1.0, 2.0, 1.0, 2.0,
                                                           3.0, 4.0, 3.0, 4.0,
                                                           5.0, 6.0, 5.0, 6.0,
                                                           7.0, 8.0, 7.0, 8.0, }, t224.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-2 - 2x - complex")
    {
        auto t242 = aix::tensor({1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,
                                 9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0}, {2,4,2}).requireGrad(true);
        auto t = aix::cat({t222,t222}, -2) * t242;
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 6.0,  8.0,
                                                          10.0, 12.0,
                                                          22.0, 24.0,
                                                          26.0, 28.0 }, t222.grad().shape()).value());
        CheckVectorApproxValues(t242.grad(), aix::tensor({ 1.0, 2.0,
                                                           3.0, 4.0,
                                                           1.0, 2.0,
                                                           3.0, 4.0,
                                                           5.0, 6.0,
                                                           7.0, 8.0,
                                                           5.0, 6.0,
                                                           7.0, 8.0 }, t242.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=-3 - 2x - complex")
    {
        auto t422 = aix::tensor({1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,
                                 9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0}, {4,2,2}).requireGrad(true);
        auto t = aix::cat({t222,t222}, -3) * t422;
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::tensor({ 10.0, 12.0,
                                                           14.0, 16.0,
                                                           18.0, 20.0,
                                                           22.0, 24.0 }, t222.grad().shape()).value());
        CheckVectorApproxValues(t422.grad(), aix::tensor({ 1.0, 2.0,
                                                           3.0, 4.0,
                                                           5.0, 6.0,
                                                           7.0, 8.0,
                                                           1.0, 2.0,
                                                           3.0, 4.0,
                                                           5.0, 6.0,
                                                           7.0, 8.0 }, t422.grad().shape()).value());
    }

    SUBCASE("Shape{1,2} + Shape{2,2} - dim=0 - variable sizes")
    {
        auto t12 = aix::tensor({1.0, 2.0}, Shape{1,2}).requireGrad(true);
        auto t22 = aix::tensor({3.0, 4.0,
                                5.0, 6.0}, Shape{2,2}).requireGrad(true);
        auto t32 = aix::tensor({10.0, 20.0,
                                30.0, 40.0,
                                50.0, 60.0}, Shape{3,2}).requireGrad(true);

        auto t = aix::cat({t12, t22}, 0) * t32;
        t.backward(onesLike(t));

        CheckVectorApproxValues(t12.grad(), aix::tensor({10.0, 20.0}, t12.grad().shape()).value());
        CheckVectorApproxValues(t22.grad(), aix::tensor({30.0, 40.0,
                                                         50.0, 60.0}, t22.grad().shape()).value());
        CheckVectorApproxValues(t32.grad(), aix::tensor({1.0, 2.0,
                                                         3.0, 4.0,
                                                         5.0, 6.0}, t32.grad().shape()).value());
    }

}


TEST_CASE("Auto Grad - cat restores input dtypes before broadcast reduction")
{
    for (auto type : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto backend = createDevice(type);
        if (!backend) continue;
        CAPTURE(static_cast<size_t>(type));

        for (auto lowType : {DataType::kFloat16, DataType::kBFloat16})
        {
            CAPTURE(static_cast<size_t>(lowType));
            auto left = ones({2, 1}, device(backend).requireGrad(true));
            auto right = ones({1, 2}, device(backend).dtype(lowType).requireGrad(true));
            auto result = cat({left, right.broadcastTo({2, 2})}, -1);
            REQUIRE(result.dataType() == DataType::kFloat32);

            // In both lower precisions 1.0004 rounds to 1 before the two rows are added.
            auto seed = tensor({0.25f, 1.0004f, -0.5f,
                               -0.75f, -1.f,     2.f}, {2, 3}, device(backend));
            result.backward(seed);

            CheckVectorApproxValues(left.grad(), tensor({0.25f, -0.75f}, {2, 1}).value());
            CheckVectorApproxValues(right.grad(), tensor({0.f, 1.5f}, {1, 2}, dtype(lowType)).value());
        }
    }
}


TEST_CASE("Auto Grad - Reshape")
{
    auto ts  = aix::tensor(5.0).requireGrad(true);
    auto t1  = aix::tensor({5.0}, Shape{1}).requireGrad(true);
    auto t11 = aix::tensor({5.0}, Shape{1,1}).requireGrad(true);
    auto t222 = aix::tensor({ 1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0 }, Shape{2,2,2}).requireGrad(true);
    auto t412n = aix::tensor({ -1.0, -2.0,
                               -3.0, -4.0,
                               -5.0, -6.0,
                               -7.0, -8.0 }, Shape{4,1,2}).requireGrad(true);

    SUBCASE("Shape{}")
    {
        auto t = ts.reshape({});
        t.backward(onesLike(t));
        CheckVectorApproxValues(ts.grad(), aix::tensor({1.0}, ts.grad().shape()).value());
    }

    SUBCASE("Shape{1}")
    {
        auto t = t1.reshape({1});
        t.backward(onesLike(t));
        CheckVectorApproxValues(t1.grad(), aix::Tensor(1.0, t1.grad().shape()).value());
    }

    SUBCASE("Shape{1,1}")
    {
        auto t = t11.reshape({1,1});
        t.backward(onesLike(t));
        CheckVectorApproxValues(t11.grad(), aix::Tensor(1.0, t11.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} -> Shape{4,1,2}")
    {
        auto t = t222.reshape({4,1,2});
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::Tensor(1.0, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} -> Shape{4,1,2} complex")
    {
        auto t = t222.reshape({4,1,2}) * t412n;
        t.backward(onesLike(t));
        CheckVectorApproxValues(t222.grad(), aix::tensor({-1.0, -2.0,
                                                          -3.0, -4.0,
                                                          -5.0, -6.0,
                                                          -7.0, -8.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Non-contiguous zero-copy reshape backward")
    {
        auto base = aix::arange(1.0, 13.0, 1.0).reshape({3, 4}).requireGrad(true);
        auto reshaped = base.slice(1, 0, 4, 2).reshape({6});
        auto weights = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, Shape{6});

        auto out = reshaped * weights;
        out.backward(onesLike(out));

        CheckVectorApproxValues(base.grad(), aix::tensor({1.0f, 0.0f, 2.0f, 0.0f,
                                                          3.0f, 0.0f, 4.0f, 0.0f,
                                                          5.0f, 0.0f, 6.0f, 0.0f}, {3, 4}).value());
    }

    SUBCASE("Non-contiguous copy-required reshape backward")
    {
        auto base = aix::arange(1.0, 7.0, 1.0).reshape({2, 3}).requireGrad(true);
        auto reshaped = base.transpose(0, 1).reshape({2, 3});
        auto weights = aix::tensor({1.0f, 2.0f, 3.0f,
                                    4.0f, 5.0f, 6.0f}, {2, 3});

        auto out = reshaped * weights;
        out.backward(onesLike(out));

        CheckVectorApproxValues(base.grad(), aix::tensor({1.0f, 3.0f, 5.0f,
                                                          2.0f, 4.0f, 6.0f}, {2, 3}).value());
    }

    SUBCASE("Metal non-contiguous zero-copy reshape backward parity")
    {
        auto metalDevice = aix::createDevice(aix::DeviceType::kGPU_METAL);
        if (!metalDevice)
        {
            return;
        }

        auto base = aix::arange(1.0, 13.0, 1.0, { .m_device=metalDevice.get() }).reshape({3, 4}).requireGrad(true);
        auto reshaped = base.slice(1, 0, 4, 2).reshape({6});
        auto weights = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, Shape{6}, { .m_device=metalDevice.get() });

        CHECK(reshaped.value().storage() == base.slice(1, 0, 4, 2).value().storage());
        CHECK(reshaped.value().strides() == Stride{2});

        auto out = reshaped * weights;
        out.backward(onesLike(out));

        CheckVectorApproxValues(base.grad(), aix::tensor({1.0f, 0.0f, 2.0f, 0.0f,
                                                          3.0f, 0.0f, 4.0f, 0.0f,
                                                          5.0f, 0.0f, 6.0f, 0.0f}, {3, 4},
                                                        { .m_device=metalDevice.get() }).value());
    }

}


TEST_CASE("Auto Grad - Arange")
{
    auto t1  = aix::tensor({5.0}, Shape{1}).requireGrad(true);
    auto t4  = aix::tensor({ 1.0, 2.0, 3.0, 4.0 }).requireGrad(true);

    SUBCASE("Shape{1}")
    {
        auto t = aix::arange(5, 6, 1, { .m_requireGrad=true });
        t.backward(onesLike(t));
        CHECK(t.grad().shape() == Shape{1});
        CheckVectorApproxValues(t.grad(), aix::tensor({1.0}, t.grad().shape()).value());
    }

    SUBCASE("Shape{4}")
    {
        auto t = aix::arange(1, 5, 1, { .m_requireGrad=true });
        t.backward(onesLike(t));
        CHECK(t.grad().shape() == Shape{4});
        CheckVectorApproxValues(t.grad(), aix::Tensor(1.0, t.grad().shape()).value());
    }

    SUBCASE("Shape{1} - complex")
    {
        auto t = t1 * aix::arange(5, 6, 1, { .m_requireGrad=true });
        t.backward(onesLike(t));
        CHECK(t1.grad().shape() == Shape{1});
        CheckVectorApproxValues(t1.grad(), aix::tensor({5.0}, t1.grad().shape()).value());
    }

    SUBCASE("Shape{4} - complex")
    {
        auto t = t4 * aix::arange(1, 5, 1, { .m_requireGrad=true });
        t.backward(onesLike(t));
        CHECK(t4.grad().shape() == Shape{4});
        CheckVectorApproxValues(t4.grad(), aix::tensor({1.0, 2.0, 3.0, 4.0}, t4.grad().shape()).value());
    }
}


TEST_CASE("Auto Grad - indexSelect uses the same offset indices in forward and backward")
{
    for (auto deviceType : {DeviceType::kCPU, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(deviceType);
        if (!device) continue;
        CAPTURE(device->name());
        auto x = tensor({10.0f, 20.0f, 30.0f, 40.0f}, {4}, { .m_requireGrad=true, .m_device=device.get() });
        auto indices = tensor({2.0f, 1.0f, 0.0f}, {3}, { .m_dtype=DataType::kInt32, .m_device=device.get() });
        auto view = indices.slice(0, 1, 3);
        REQUIRE(view.value().storageOffset() == 1);

        auto y = x.indexSelect(0, view);
        y.backward(tensor({4.0f, 5.0f}, {2}, { .m_device=device.get() }));
        CheckVectorApproxValues(y, tensor({20.0f, 10.0f}, Shape{2}));
        CheckVectorApproxValues(x.grad(), tensor({5.0f, 4.0f, 0.0f, 0.0f}, Shape{4}).value());
    }
}


TEST_CASE("Auto Grad - indexSelect")
{
    auto ts  = aix::tensor(5.0).requireGrad(true);
    auto t1  = aix::tensor({5.0}, Shape{1}).requireGrad(true);
    auto t33 = aix::tensor({ 1.0, 2.0, 3.0,
                             4.0, 5.0, 6.0,
                             7.0, 8.0, 9.0 }, Shape{3,3}).requireGrad(true);
    auto t222 = aix::tensor({ 1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0 }, Shape{2,2,2}).requireGrad(true);

    auto is  = aix::tensor(0.0, aix::dtype(aix::DataType::kInt32));
    auto i1  = aix::tensor({0.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));

    SUBCASE("Shape{} - dim=0 - index{}")
    {
        auto t = ts.indexSelect(0, is);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{});
        CheckVectorApproxValues(ts.grad(), aix::Tensor(1.0, ts.grad().shape()).value());
    }

    SUBCASE("Shape{1} - dim=0 - index{}")
    {
        auto t = t1.indexSelect(0, is);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(t1.grad(), aix::Tensor(1.0, t1.grad().shape()).value());
    }

    SUBCASE("Shape{} - dim=0 - index{1}")
    {
        auto t = ts.indexSelect(0, i1);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{});
        CheckVectorApproxValues(ts.grad(), aix::Tensor(1.0, ts.grad().shape()).value());
    }

    SUBCASE("Shape{1} - dim=0 - index{1}")
    {
        auto t = t1.indexSelect(0, i1);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(t1.grad(), aix::Tensor(1.0, t1.grad().shape()).value());
    }

    // dim 0

    SUBCASE("Shape{3,3} - dim=0 - index = {0}")
    {
        auto indices  = aix::tensor({0.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         0.0, 0.0, 0.0,
                                                         0.0, 0.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {1}")
    {
        auto indices  = aix::tensor({1.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 0.0, 0.0,
                                                         1.0, 1.0, 1.0,
                                                         0.0, 0.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {2}")
    {
        auto indices  = aix::tensor({2.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 0.0, 0.0,
                                                         0.0, 0.0, 0.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {0,1}")
    {
        auto indices  = aix::tensor({0.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,
                                                         0.0, 0.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {1,2}")
    {
        auto indices  = aix::tensor({1.0, 2.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 0.0, 0.0,
                                                         1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {0,2}")
    {
        auto indices  = aix::tensor({0.0, 2.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         0.0, 0.0, 0.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {2,0}")
    {
        auto indices  = aix::tensor({2.0, 0.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         0.0, 0.0, 0.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {1,1}")
    {
        auto indices  = aix::tensor({1.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 0.0, 0.0,
                                                         2.0, 2.0, 2.0,
                                                         0.0, 0.0, 0.0,}, t33.grad().shape()).value());
    }


    SUBCASE("Shape{3,3} - dim=0 - index = {0,1,2}")
    {
        auto indices  = aix::tensor({0.0, 1.0, 2.0}, Shape{3}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {2,1,0}")
    {
        auto indices  = aix::tensor({2.0, 1.0, 0.0}, Shape{3}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    // dim 1

    SUBCASE("Shape{3,3} - dim=1 - index = {0}")
    {
        auto indices  = aix::tensor({0.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,1});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 0.0, 0.0,
                                                         1.0, 0.0, 0.0,
                                                         1.0, 0.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {1}")
    {
        auto indices  = aix::tensor({1.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,1});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 1.0, 0.0,
                                                         0.0, 1.0, 0.0,
                                                         0.0, 1.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {2}")
    {
        auto indices  = aix::tensor({2.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,1});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 0.0, 1.0,
                                                         0.0, 0.0, 1.0,
                                                         0.0, 0.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {0,1}")
    {
        auto indices  = aix::tensor({0.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 0.0,
                                                         1.0, 1.0, 0.0,
                                                         1.0, 1.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {1,2}")
    {
        auto indices  = aix::tensor({1.0, 2.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 1.0, 1.0,
                                                         0.0, 1.0, 1.0,
                                                         0.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {0,2}")
    {
        auto indices  = aix::tensor({0.0, 2.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 0.0, 1.0,
                                                         1.0, 0.0, 1.0,
                                                         1.0, 0.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {2,0}")
    {
        auto indices  = aix::tensor({2.0, 0.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 0.0, 1.0,
                                                         1.0, 0.0, 1.0,
                                                         1.0, 0.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {1,1}")
    {
        auto indices  = aix::tensor({1.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(t33.grad(), aix::tensor({0.0, 2.0, 0.0,
                                                         0.0, 2.0, 0.0,
                                                         0.0, 2.0, 0.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {0,1,2}")
    {
        auto indices  = aix::tensor({0.0, 1.0, 2.0}, Shape{3}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {2,1,0}")
    {
        auto indices  = aix::tensor({2.0, 1.0, 0.0}, Shape{3}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,
                                                         1.0, 1.0, 1.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=0 - index = {2,1,0,2,0}")
    {
        auto indices  = aix::tensor({2.0, 1.0, 0.0, 2.0, 0.0}, Shape{5}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{5,3});
        CheckVectorApproxValues(t33.grad(), aix::tensor({2.0, 2.0, 2.0,
                                                         1.0, 1.0, 1.0,
                                                         2.0, 2.0, 2.0,}, t33.grad().shape()).value());
    }

    SUBCASE("Shape{3,3} - dim=1 - index = {2,1,0,2,0}")
    {
        auto indices  = aix::tensor({2.0, 1.0, 0.0, 2.0, 0.0}, Shape{5}, aix::dtype(aix::DataType::kInt32));
        auto t = t33.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,5});
        CheckVectorApproxValues(t33.grad(), aix::tensor({2.0, 1.0, 2.0,
                                                         2.0, 1.0, 2.0,
                                                         2.0, 1.0, 2.0,}, t33.grad().shape()).value());
    }

    //

    SUBCASE("Shape{2,2,2} - dim=0 - index = {1}")
    {
        auto indices  = aix::tensor({1.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 0.0,
                                                          0.0, 0.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 - index = {1}")
    {
        auto indices  = aix::tensor({1.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 0.0,
                                                          1.0, 1.0,
                                                          0.0, 0.0,
                                                          1.0, 1.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 - index = {1}")
    {
        auto indices  = aix::tensor({1.0}, Shape{1}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(2, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,1});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 1.0,
                                                          0.0, 1.0,
                                                          0.0, 1.0,
                                                          0.0, 1.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=0 - index = {1,0}")
    {
        auto indices  = aix::tensor({1.0, 0.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 - index = {1,0}")
    {
        auto indices  = aix::tensor({1.0, 0.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 - index = {1,0}")
    {
        auto indices  = aix::tensor({1.0, 0.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(2, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,
                                                          1.0, 1.0,}, t222.grad().shape()).value());
    }

    //

    SUBCASE("Shape{2,2,2} - dim=0 - index = {1,1}")
    {
        auto indices  = aix::tensor({1.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 0.0,
                                                          0.0, 0.0,
                                                          2.0, 2.0,
                                                          2.0, 2.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 - index = {1,1}")
    {
        auto indices  = aix::tensor({1.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 0.0,
                                                          2.0, 2.0,
                                                          0.0, 0.0,
                                                          2.0, 2.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 - index = {1,1}")
    {
        auto indices  = aix::tensor({1.0, 1.0}, Shape{2}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(2, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({0.0, 2.0,
                                                          0.0, 2.0,
                                                          0.0, 2.0,
                                                          0.0, 2.0,}, t222.grad().shape()).value());
    }

    //

    SUBCASE("Shape{2,2,2} - dim=0 - index = {0,1,1,0,1}")
    {
        auto indices  = aix::tensor({0.0, 1.0, 1.0, 0.0, 1.0}, Shape{5}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(0, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{5,2,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({2.0, 2.0,
                                                          2.0, 2.0,
                                                          3.0, 3.0,
                                                          3.0, 3.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=1 - index = {0,1,1,0,1}")
    {
        auto indices  = aix::tensor({0.0, 1.0, 1.0, 0.0, 1.0}, Shape{5}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(1, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,5,2});
        CheckVectorApproxValues(t222.grad(), aix::tensor({2.0, 2.0,
                                                          3.0, 3.0,
                                                          2.0, 2.0,
                                                          3.0, 3.0,}, t222.grad().shape()).value());
    }

    SUBCASE("Shape{2,2,2} - dim=2 - index = {0,1,1,0,1}")
    {
        auto indices  = aix::tensor({0.0, 1.0, 1.0, 0.0, 1.0}, Shape{5}, aix::dtype(aix::DataType::kInt32));
        auto t = t222.indexSelect(2, indices);
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,2,5});
        CheckVectorApproxValues(t222.grad(), aix::tensor({2.0, 3.0,
                                                          2.0, 3.0,
                                                          2.0, 3.0,
                                                          2.0, 3.0,}, t222.grad().shape()).value());
    }

}


TEST_CASE("Auto Grad - permute()")
{
    auto t12 = tensor({1.0,2.0}, Shape{1,2}, requireGrad(true));
    auto t32 = tensor({1.0,2.0,3.0,4.0,5.0,6.0}, {3,2}, requireGrad(true));
    auto t324 = arange(1.0, 25.0, 1.0).reshape({3,2,4}).requireGrad(true);
    auto a2  = arange(1.0, 3.0);
    auto a6  = arange(1.0, 7.0, 1.0);
    auto a24 = arange(1.0, 25.0, 1.0);

    SUBCASE("s{} p{}")
    {
        auto a = tensor({5.0}, Shape{}, requireGrad(true));
        auto t = a.permute({});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1} p{0}")
    {
        auto a = tensor({5.0}, Shape{1}, requireGrad(true));
        auto t = a.permute({0});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1} p{-1}")
    {
        auto a = tensor({5.0}, Shape{1}, requireGrad(true));
        auto t = a.permute({-1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{0,1}")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({0,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{-2,-1}")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({-2,-1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{-1,-2}")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({-1,-2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{0,1}")
    {
        auto a = t12;
        auto t = a.permute({0,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{-2,-1}")
    {
        auto a = t12;
        auto t = a.permute({-2,-1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{-1,-2}")
    {
        auto a = t12;
        auto t = a.permute({-1,-2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{2,1} p{0,1}")
    {
        auto a = t12.reshape({2,1}).requireGrad(true);
        auto t = a.permute({0,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        DOCTEST_CHECK_THROWS_AS(a.grad(), std::runtime_error);
        CheckVectorApproxValues(t12.grad(), tensor({1.0,1.0}, t12.shape()).value());
    }

    SUBCASE("s{2,1} p{-2,-1}")
    {
        auto a = t12.reshape({2,1}).requireGrad(true);
        auto t = a.permute({-2,-1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        DOCTEST_CHECK_THROWS_AS(a.grad(), std::runtime_error);
        CheckVectorApproxValues(t12.grad(), tensor({1.0,1.0}, t12.shape()).value());
    }

    SUBCASE("s{2,1} p{-1,-2}")
    {
        auto a = t12.reshape({2,1}).requireGrad(true);
        auto t = a.permute({-1,-2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        DOCTEST_CHECK_THROWS_AS(a.grad(), std::runtime_error);
        CheckVectorApproxValues(t12.grad(), tensor({1.0,1.0}, t12.shape()).value());
    }

    SUBCASE("s{3,2} p{0,1}")
    {
        auto a = t32;
        auto t = a.permute({0,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{1,0}")
    {
        auto a = t32;
        auto t = a.permute({1,0});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{-2,-1}")
    {
        auto a = t32;
        auto t = a.permute({-2,-1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{-1,-2}")
    {
        auto a = t32;
        auto t = a.permute({-1,-2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{0,1,2}")
    {
        auto a = t324;
        auto t = a.permute({0,1,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2,4});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{0,2,1}")
    {
        auto a = t324;
        auto t = a.permute({0,2,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,4,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{1,0,2}")
    {
        auto a = t324;
        auto t = a.permute({1,0,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3,4});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{1,2,0}")
    {
        auto a = t324;
        auto t = a.permute({1,2,0});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,4,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{2,0,1}")
    {
        auto a = t324;
        auto t = a.permute({2,0,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{2,1,0}")
    {
        auto a = t324;
        auto t = a.permute({2,1,0});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{-1,-2,-3}")
    {
        auto a = t324;
        auto t = a.permute({-1,-2,-3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0,
                                                  1.0,1.0,1.0,1.0,1.0,1.0}, a.shape()).value());
    }

    // ------------------------------
    // Complex
    // ------------------------------

    SUBCASE("s{} p{} complex")
    {
        auto a = tensor({5.0}, Shape{}, requireGrad(true));
        auto t = a.permute({}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1} p{0} complex")
    {
        auto a = tensor({5.0}, Shape{1}, requireGrad(true));
        auto t = a.permute({0}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1} p{-1} complex")
    {
        auto a = tensor({5.0}, Shape{1}, requireGrad(true));
        auto t = a.permute({-1}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{0,1} complex")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({0,1}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{-2,-1} complex")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({-2,-1}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1,1} p{-1,-2} complex")
    {
        auto a = tensor({5.0}, Shape{1,1}, requireGrad(true));
        auto t = a.permute({-1,-2}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,1});
        CheckVectorApproxValues(a.grad(), tensor({10.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{0,1} complex")
    {
        auto a = a2.reshape({1,2}).requireGrad(true);
        auto t = a.permute({0,1}) * a;
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), tensor({2.0,4.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{-2,-1} complex")
    {
        auto a = a2.reshape({1,2}).requireGrad(true);
        auto t = a.permute({-2,-1}) * a2.reshape({1,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0}, a.shape()).value());
    }

    SUBCASE("s{1,2} p{-1,-2} complex")
    {
        auto a = a2.reshape({1,2}).requireGrad(true);
        auto t = a.permute({-1,-2}) * a2.reshape({2,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0}, a.shape()).value());
    }

    SUBCASE("s{2,1} p{0,1} complex")
    {
        auto a = a2.reshape({2,1}).requireGrad(true);
        auto t = a.permute({0,1}) * a2.reshape({2,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0}, a.shape()).value());
    }

    SUBCASE("s{2,1} p{-2,-1} complex")
    {
        auto a = a2.reshape({2,1}).requireGrad(true);
        auto t = a.permute({-2,-1}) * a2.reshape({2,1});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,1});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0}, a.shape()).value());
    }

    SUBCASE("s{2,1} p{-1,-2} complex")
    {
        auto a = a2.reshape({2,1}).requireGrad(true);
        auto t = a.permute({-1,-2}) * a2.reshape({1,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{1,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{0,1} complex")
    {
        auto a = a6.reshape({3,2}).requireGrad(true);
        auto t = a.permute({0,1}) * a6.reshape({3,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0,3.0,4.0,5.0,6.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{1,0} complex")
    {
        auto a = a6.reshape({3,2}).requireGrad(true);
        auto t = a.permute({1,0}) * a6.reshape({2,3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,4.0,2.0,5.0,3.0,6.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{-2,-1} complex")
    {
        auto a = a6.reshape({3,2}).requireGrad(true);
        auto t = a.permute({-2,-1}) * a6.reshape({3,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,2.0,3.0,4.0,5.0,6.0}, a.shape()).value());
    }

    SUBCASE("s{3,2} p{-1,-2} complex")
    {
        auto a = a6.reshape({3,2}).requireGrad(true);
        auto t = a.permute({-1,-2}) * a6.reshape({2,3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,4.0,2.0,5.0,3.0,6.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{0,1,2} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({0,1,2}) * a24.reshape({3,2,4});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,2,4});
        CheckVectorApproxValues(a.grad(), tensor({ 1.0,  2.0,  3.0,  4.0,
                                                   5.0,  6.0,  7.0,  8.0,
                                                   9.0, 10.0, 11.0, 12.0,
                                                  13.0, 14.0, 15.0, 16.0,
                                                  17.0, 18.0, 19.0, 20.0,
                                                  21.0, 22.0, 23.0, 24.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{0,2,1} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({0,2,1}) * a24.reshape({3,4,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{3,4,2});
        CheckVectorApproxValues(a.grad(), tensor({ 1.0,  3.0,  5.0,  7.0,
                                                   2.0,  4.0,  6.0,  8.0,
                                                   9.0, 11.0, 13.0, 15.0,
                                                  10.0, 12.0, 14.0, 16.0,
                                                  17.0, 19.0, 21.0, 23.0,
                                                  18.0, 20.0, 22.0, 24.0 }, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{1,0,2} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({1,0,2}) * a24.reshape({2,3,4});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,3,4});
        CheckVectorApproxValues(a.grad(), tensor({ 1.0,  2.0,  3.0,  4.0,
                                                  13.0, 14.0, 15.0, 16.0,
                                                   5.0,  6.0,  7.0,  8.0,
                                                  17.0, 18.0, 19.0, 20.0,
                                                   9.0, 10.0, 11.0, 12.0,
                                                  21.0, 22.0, 23.0, 24.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{1,2,0} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({1,2,0}) * a24.reshape({2,4,3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{2,4,3});
        CheckVectorApproxValues(a.grad(), tensor({ 1.0,  4.0,  7.0, 10.0,
                                                  13.0, 16.0, 19.0, 22.0,
                                                   2.0,  5.0,  8.0, 11.0,
                                                  14.0, 17.0, 20.0, 23.0,
                                                   3.0,  6.0,  9.0, 12.0,
                                                  15.0, 18.0, 21.0, 24.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{2,0,1} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({2,0,1}) * a24.reshape({4,3,2});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,3,2});
        CheckVectorApproxValues(a.grad(), tensor({1.0,  7.0, 13.0, 19.0,
                                                  2.0,  8.0, 14.0, 20.0,
                                                  3.0,  9.0, 15.0, 21.0,
                                                  4.0, 10.0, 16.0, 22.0,
                                                  5.0, 11.0, 17.0, 23.0,
                                                  6.0, 12.0, 18.0, 24.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{2,1,0} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({2,1,0}) * a24.reshape({4,2,3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,  7.0, 13.0, 19.0,
                                                  4.0, 10.0, 16.0, 22.0,
                                                  2.0,  8.0, 14.0, 20.0,
                                                  5.0, 11.0, 17.0, 23.0,
                                                  3.0,  9.0, 15.0, 21.0,
                                                  6.0, 12.0, 18.0, 24.0}, a.shape()).value());
    }

    SUBCASE("s{3,2,4} p{-1,-2,-3} complex")
    {
        auto a = a24.reshape({3,2,4}).requireGrad(true);
        auto t = a.permute({-1,-2,-3}) * a24.reshape({4,2,3});
        t.backward(onesLike(t));
        CHECK(t.shape() == Shape{4,2,3});
        CheckVectorApproxValues(a.grad(), tensor({1.0,  7.0, 13.0, 19.0,
                                                  4.0, 10.0, 16.0, 22.0,
                                                  2.0,  8.0, 14.0, 20.0,
                                                  5.0, 11.0, 17.0, 23.0,
                                                  3.0,  9.0, 15.0, 21.0,
                                                  6.0, 12.0, 18.0, 24.0}, a.shape()).value());
    }
}


// The scale and bias are scalars shared by all elements of x.
static Tensor affineTanh(const Tensor& x, const Tensor& scale, const Tensor& bias)
{
    return customOp({x, scale, bias},
        [](std::span<const Tensor> inputs)
        {
            return tanh(inputs[0] * inputs[1] + inputs[2]);
        },
        [](const GradInputs& g)
        {
            const auto& output = g.outputs[0];
            auto grad = g.gradOutputs[0] * (1.f - output * output);
            return TensorList{grad * g.inputs[1], (grad * g.inputs[0]).sum(), grad.sum()};
        });
}


TEST_CASE("Auto Grad - custom operation composes, retains and accumulates nonuniform gradients")
{
    auto x = tensor({-1.f, 0.5f, 1.5f}, requireGrad(true));
    auto scale = tensor(0.75f, requireGrad(true));
    auto bias = tensor(-0.25f, requireGrad(true));
    auto y = affineTanh(x, scale, bias);
    CHECK_THROWS_AS(y.grad(), std::runtime_error);
    y.retainGrad();
    auto z = affineTanh(y, scale, bias) + y * 2.f;

    auto refX = tensor({-1.f, 0.5f, 1.5f}, requireGrad(true));
    auto refScale = tensor(0.75f, requireGrad(true));
    auto refBias = tensor(-0.25f, requireGrad(true));
    auto refY = tanh(refX * refScale + refBias);
    refY.retainGrad();
    auto refZ = tanh(refY * refScale + refBias) + refY * 2.f;
    CheckVectorApproxValues(z, refZ);

    auto seed = tensor({0.5f, -2.f, 1.f});
    CHECK_THROWS_AS(z.backward(), std::invalid_argument);
    CHECK_THROWS_AS(z.backward(ones({1, 3})), std::invalid_argument);
    refZ.backward(seed);
    for (int pass = 1; pass <= 2; ++pass)
    {
        z.backward(seed);
        CheckVectorApproxValues(y.grad(), refY.grad() * pass);
        CheckVectorApproxValues(x.grad(), refX.grad() * pass);
        CHECK(scale.grad().item<float>() == Approx(refScale.grad().item<float>() * pass));
        CHECK(bias.grad().item<float>() == Approx(refBias.grad().item<float>() * pass));
    }
    x.zeroGrad();
    y.zeroGrad();
    CheckVectorApproxValues(x.grad(), zerosLike(x).value());
    CheckVectorApproxValues(y.grad(), zerosLike(y).value());
}


TEST_CASE("Auto Grad - custom operation affine tanh matches finite differences for all inputs")
{
    constexpr double h = 1e-5;
    constexpr double s = 0.75, b = -0.25;
    auto evaluate = [](double x, double scale, double bias) { return std::tanh(x * scale + bias); };
    for (float v : {-1.75f, 0.f, 0.5f})
    {
        auto x = tensor(v, requireGrad(true));
        auto scale = tensor(s, requireGrad(true));
        auto bias = tensor(b, requireGrad(true));
        affineTanh(x, scale, bias).backward();
        CHECK(x.grad().item<float>() == Approx((evaluate(v + h, s, b) - evaluate(v - h, s, b)) / (2 * h)));
        CHECK(scale.grad().item<float>() == Approx((evaluate(v, s + h, b) - evaluate(v, s - h, b)) / (2 * h)));
        CHECK(bias.grad().item<float>() == Approx((evaluate(v, s, b + h) - evaluate(v, s, b - h)) / (2 * h)));
    }
}


TEST_CASE("Auto Grad - custom operation handles multiple, repeated and optional inputs")
{
    auto multiply = [](const Tensor& x, const Tensor& weight)
    {
        return customOp({x, weight},
            [](auto inputs) { return inputs[0] * inputs[1]; },
            [](const GradInputs& g)
            {
                const auto& seed = g.gradOutputs[0];
                return TensorList{seed * g.inputs[1], g.needsGrad[1] ? seed * g.inputs[0] : Tensor{}};
            });
    };
    auto x = tensor({2.f, 3.f}, requireGrad(true));
    auto weight = tensor(4.f, requireGrad(true));
    auto seed = tensor({1.f, -2.f});
    multiply(x, weight.broadcastTo(x.shape())).backward(seed);
    CheckVectorApproxValues(x.grad(), tensor({4.f, -8.f}).value());
    CHECK(weight.grad().item<float>() == Approx(-4.f));

    x.zeroGrad();
    multiply(x, x).backward(seed);
    CheckVectorApproxValues(x.grad(), tensor({4.f, -12.f}).value());

    x.zeroGrad();
    auto fixed = tensor({-1.f, 2.f});
    auto y = multiply(x, fixed);
    y.sum().backward();
    CheckVectorApproxValues(x.grad(), fixed.value());
    CHECK_THROWS_AS(fixed.grad(), std::runtime_error);
    fixed.retainGrad();
    y.sum().backward();
    CheckVectorApproxValues(fixed.grad(), x.value());
}


TEST_CASE("Auto Grad - custom operation shares saved views and releases history")
{
    auto x = tensor({1.f, 0.f, 2.f, 1.f}, requireGrad(true));
    auto seed = tensor({0.f, 3.f, 0.f, -2.f}).slice(0, 1, 4, 2);
    std::weak_ptr<TensorStorage> inputStorage, outputStorage;
    {
        auto y = customOp({(x + 1.f).slice(0, 1, 4, 2)},
            [&](std::span<const Tensor> inputs)
            {
                CHECK_FALSE(isGradEnabled());
                inputStorage = inputs[0].value().storage();
                auto output = inputs[0].exp();
                outputStorage = output.value().storage();
                return output;
            },
            [&](const GradInputs& g)
            {
                const auto& input = g.inputs[0];
                const auto& output = g.outputs[0];
                const auto& gradOutput = g.gradOutputs[0];
                CHECK_FALSE(isGradEnabled());
                CHECK(input.value().storage() == inputStorage.lock());
                CHECK(input.value().storageOffset() == 1);
                CHECK(input.value().strides() == Stride{2});
                CHECK(output.value().storage() == outputStorage.lock());
                CHECK(gradOutput.value().storage() == seed.value().storage());
                CHECK(gradOutput.value().storageOffset() == 1);
                CHECK(gradOutput.value().strides() == Stride{2});
                return TensorList{output * gradOutput};
            });
        CHECK(isGradEnabled());
        CHECK(y.value().storage() == outputStorage.lock());
        y.backward(seed);
        CHECK(isGradEnabled());
        CheckVectorApproxValues(x.grad(), tensor({0.f, 3.f * std::exp(1.f), 0.f, -2.f * std::exp(2.f)}).value());
        CHECK_FALSE(inputStorage.expired());
    }
    CHECK(inputStorage.expired());
    CHECK(outputStorage.expired());
}


TEST_CASE("Auto Grad - custom operation respects grad mode and restores it on exceptions")
{
    auto x = tensor(2.f, requireGrad(true));
    auto fail = [](const GradInputs&) -> TensorList
    {
        CHECK_FALSE(isGradEnabled());
        throw std::runtime_error("backward failed");
    };
    auto forward = [](auto inputs) { return inputs[0].tanh(); };
    auto y = customOp({x}, forward, fail);
    CHECK_THROWS_WITH(y.backward(), "backward failed");
    CHECK(isGradEnabled());
    auto throwForward = [](auto) -> Tensor
    {
        CHECK_FALSE(isGradEnabled());
        throw std::runtime_error("forward failed");
    };
    CHECK_THROWS_WITH(customOp({x}, throwForward, fail), "forward failed");
    CHECK(isGradEnabled());

    auto constant = customOp({tensor(3.f)}, forward, fail);
    CHECK_FALSE(constant.isRequireGrad());
    CHECK_NOTHROW(constant.backward());
    Tensor suppressed;
    std::weak_ptr<TensorStorage> temporary;
    {
        NoGradGuard guard;
        auto input = tensor(1.f, requireGrad(true));
        temporary = input.value().storage();
        suppressed = customOp({input}, forward, fail);
        CHECK_FALSE(suppressed.isRequireGrad());
        CHECK_FALSE(customOp({constant}, forward, fail).isRequireGrad());
        CHECK_THROWS_WITH(y.backward(), "backward failed");
        CHECK_FALSE(isGradEnabled());
    }
    CHECK(temporary.expired());
    CHECK(isGradEnabled());
    CHECK_THROWS_AS(suppressed.backward(), std::runtime_error);
    CHECK_THROWS_WITH_AS(customOp({suppressed}, forward, fail).backward(),
                         doctest::Contains("no autograd history"), std::runtime_error);
}


TEST_CASE("Auto Grad - custom operation validates all gradients before propagation")
{
    auto other = createDevice(DeviceType::kCPU);
    auto x = tensor(2.f, requireGrad(true));
    auto y = tensor(3.f, requireGrad(true));
    auto checkInvalid = [&](std::vector<Tensor> gradients, const char* message)
    {
        auto result = customOp({x, y}, [](auto inputs) { return inputs[0] + inputs[1]; },
            [&](const GradInputs&) { return gradients; });
        CHECK_THROWS_WITH_AS(result.backward(), message, std::invalid_argument);
        CHECK(x.grad().item<float>() == 0.f);
        CHECK(isGradEnabled());
    };
    auto valid = tensor(1.f);
    checkInvalid({valid}, "customOp() backward must return one gradient per input.");
    checkInvalid({valid, {}}, "customOp() missing gradient for input 1");
    checkInvalid({valid, ones({1})}, "customOp() gradient shape mismatch for input 1");
    checkInvalid({valid, valid.to(DataType::kFloat16)}, "customOp() gradient data type mismatch for input 1");
    checkInvalid({valid, valid.to(other)}, "customOp() gradient device mismatch for input 1");
    checkInvalid({Tensor{}}, "customOp() backward must return one gradient per input.");
    const auto wrong = device(other).dtype(DataType::kFloat16);
    checkInvalid({ones({1}, wrong), {}}, "customOp() gradient shape mismatch for input 0");
    checkInvalid({tensor(1.f, wrong), {}}, "customOp() gradient data type mismatch for input 0");
    y.requireGrad(false);
    checkInvalid({valid, ones({1})}, "customOp() gradient shape mismatch for input 1");
}


TEST_CASE("Auto Grad - NoGradGuard - state restoration")
{
    SUBCASE("default-enabled state")
    {
        CHECK(aix::isGradEnabled() == true);
    }

    SUBCASE("single-scope disablement")
    {
        CHECK(aix::isGradEnabled() == true);

        {
            aix::NoGradGuard guard;
            CHECK(aix::isGradEnabled() == false);
        }

        CHECK(aix::isGradEnabled() == true);
    }

    SUBCASE("nested guard restoration")
    {
        CHECK(aix::isGradEnabled() == true);

        {
            aix::NoGradGuard outerGuard;
            CHECK(aix::isGradEnabled() == false);

            {
                aix::NoGradGuard innerGuard;
                CHECK(aix::isGradEnabled() == false);
            }

            CHECK(aix::isGradEnabled() == false);
        }

        CHECK(aix::isGradEnabled() == true);
    }

    SUBCASE("exception-safety restoration")
    {
        CHECK(aix::isGradEnabled() == true);

        try
        {
            aix::NoGradGuard guard;
            CHECK(aix::isGradEnabled() == false);
            throw std::runtime_error("test exception");
        }
        catch (const std::runtime_error&)
        {
        }

        CHECK(aix::isGradEnabled() == true);
    }
}


TEST_CASE("Auto Grad - NoGradGuard - common ops suppress graph")
{
    SUBCASE("reshape uses common makeResult path")
    {
        auto x = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, aix::Shape{2, 2}, { .m_requireGrad=true });

        auto tracked = x.reshape({4, 1});
        CHECK(tracked.isRequireGrad() == true);

        {
            aix::NoGradGuard guard;
            auto suppressed = x.reshape({4, 1});
            CHECK(suppressed.isRequireGrad() == false);
        }

        auto restored = x.reshape({4, 1});
        CHECK(restored.isRequireGrad() == true);
    }

    SUBCASE("scalar helper arithmetic uses common makeResult path")
    {
        auto x = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });

        auto tracked = 2.0f * x;
        CHECK(tracked.isRequireGrad() == true);

        {
            aix::NoGradGuard guard;
            auto suppressed = 2.0f * x;
            CHECK(suppressed.isRequireGrad() == false);
        }

        auto restored = 2.0f * x;
        CHECK(restored.isRequireGrad() == true);
    }
}


TEST_CASE("Auto Grad - NoGradGuard - backward requires autograd history")
{
    SUBCASE("broadcasting a tracked input preserves suppressed history")
    {
        const auto x = aix::tensor(2.f, aix::requireGrad(true));
        const auto weights = aix::tensor({1.f, 3.f});
        aix::Tensor result;
        {
            aix::NoGradGuard guard;
            result = x * weights;
        }
        CHECK_FALSE(result.isRequireGrad());
        CHECK_THROWS_WITH_AS(result.backward(onesLike(result)), doctest::Contains("no autograd history"), std::runtime_error);
        CHECK(grad((x * weights).sum(), x).value().item<float>() == doctest::Approx(4.f));
    }

    SUBCASE("scalar derived result under NoGradGuard is rejected by backward()")
    {
        auto x = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });

        aix::Tensor result;
        {
            aix::NoGradGuard guard;
            result = x.sum();
        }

        CHECK(result.isRequireGrad() == false);

        try
        {
            result.backward();
            FAIL("Expected backward() to throw for graphless derived tensor");
        }
        catch (const std::runtime_error& e)
        {
            CHECK(std::string(e.what()).find("no autograd history") != std::string::npos);
        }
    }

    SUBCASE("non-scalar derived result under NoGradGuard is rejected by backward(onesLike(result))")
    {
        auto x = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, aix::Shape{2, 2}, { .m_requireGrad=true });

        aix::Tensor result;
        {
            aix::NoGradGuard guard;
            result = x.reshape({4, 1});
        }

        CHECK(result.isRequireGrad() == false);

        try
        {
            result.backward(onesLike(result));
            FAIL("Expected backward(const Tensor&) to throw for graphless derived tensor");
        }
        catch (const std::runtime_error& e)
        {
            CHECK(std::string(e.what()).find("no autograd history") != std::string::npos);
        }
    }

    SUBCASE("explicit requireGrad leaf still supports backward and populates its own grad")
    {
        auto leaf = aix::tensor(3.0f, { .m_requireGrad=true });

        leaf.backward();

        CHECK(leaf.grad().item<float>() == doctest::Approx(1.0f));
    }
}


TEST_CASE("Auto Grad - NoGradGuard - explicit leaf semantics")
{
    SUBCASE("leaf creation keeps explicit requireGrad under NoGradGuard")
    {
        aix::NoGradGuard guard;

        auto leaf = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });

        CHECK(leaf.isRequireGrad() == true);
    }

    SUBCASE("derived result from explicit leaf is still suppressed under NoGradGuard")
    {
        aix::NoGradGuard guard;

        auto leaf = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });
        auto derived = leaf + 2.0f;

        CHECK(leaf.isRequireGrad() == true);
        CHECK(derived.isRequireGrad() == false);
    }

    SUBCASE("retainGrad remains active after requireGrad(false) on recorded non-leaf")
    {
        auto leaf = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });
        auto recorded = leaf + 2.0f;

        recorded.retainGrad();
        recorded.requireGrad(false);
        recorded.backward(onesLike(recorded));

        CHECK(recorded.isRequireGrad() == false);
        CHECK(recorded.grad().shape() == aix::Shape{2});
        CheckVectorApproxValues(recorded.grad(), aix::tensor({1.0f, 1.0f}, aix::Shape{2}).value());
    }
}


TEST_CASE("Auto Grad - NoGradGuard - cat path obeys grad mode")
{
    SUBCASE("cat outside guard still propagates gradients")
    {
        auto left = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });
        auto right = aix::tensor({3.0f, 4.0f}, aix::Shape{2}, { .m_requireGrad=true });

        auto result = aix::cat({left, right}, 0);
        CHECK(result.isRequireGrad() == true);

        result.sum().backward();

        CheckVectorApproxValues(left.grad(), aix::tensor({1.0f, 1.0f}, left.grad().shape()).value());
        CheckVectorApproxValues(right.grad(), aix::tensor({1.0f, 1.0f}, right.grad().shape()).value());
    }

    SUBCASE("cat inside guard suppresses autograd history")
    {
        auto left = aix::tensor({1.0f, 2.0f}, aix::Shape{2}, { .m_requireGrad=true });
        auto right = aix::tensor({3.0f, 4.0f}, aix::Shape{2}, { .m_requireGrad=true });

        aix::Tensor result;
        {
            aix::NoGradGuard guard;
            result = aix::cat({left, right}, 0);
        }

        CHECK(result.isRequireGrad() == false);

        try
        {
            result.sum().backward();
            FAIL("Expected backward() to throw for graphless cat result");
        }
        catch (const std::runtime_error& e)
        {
            CHECK(std::string(e.what()).find("no autograd history") != std::string::npos);
        }
    }
}


TEST_CASE("Auto Grad - NoGradGuard - thread isolation")
{
    CHECK(aix::isGradEnabled() == true);

    std::promise<void> threadAEnteredGuard;
    std::shared_future<void> threadAEnteredGuardSignal = threadAEnteredGuard.get_future().share();
    std::promise<void> allowThreadAExit;
    std::shared_future<void> allowThreadAExitSignal = allowThreadAExit.get_future().share();
    std::promise<void> threadBObserved;
    std::future<void> threadBObservedSignal = threadBObserved.get_future();
    std::promise<bool> threadAObservation;
    std::future<bool> threadAObservationResult = threadAObservation.get_future();
    std::promise<bool> threadBObservation;
    std::future<bool> threadBObservationResult = threadBObservation.get_future();

    std::thread threadA([&]() {
        aix::NoGradGuard guard;
        threadAObservation.set_value(aix::isGradEnabled());
        threadAEnteredGuard.set_value();
        allowThreadAExitSignal.wait();
    });

    std::thread threadB([&]() {
        threadAEnteredGuardSignal.wait();
        threadBObservation.set_value(aix::isGradEnabled());
        threadBObserved.set_value();
    });

    threadBObservedSignal.wait();
    allowThreadAExit.set_value();

    threadA.join();
    threadB.join();

    CHECK(threadAObservationResult.get() == false);
    CHECK(threadBObservationResult.get() == true);
    CHECK(aix::isGradEnabled() == true);
}


TEST_CASE("Auto Grad - non-trainable leaves do not build graphs")
{
    SUBCASE("forward correctness without requires_grad")
    {
        aix::Shape shape{2, 2};
        auto a = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, shape);
        auto b = aix::tensor({5.0f, 6.0f, 7.0f, 8.0f}, shape);

        auto c = a + b;
        auto d = c * a;
        auto e = d.sum();
        auto f = e / aix::tensor(4.0f);

        CHECK(f.value().item<float>() == doctest::Approx(25.0f));
    }

    SUBCASE("backward on non-trainable leaf is safe no-op")
    {
        auto leaf = aix::tensor(36.0f);

        leaf.backward();

        CHECK(leaf.value().item<float>() == doctest::Approx(36.0f));
    }

    SUBCASE("non-trainable result has no backward graph")
    {
        aix::Shape shape{2, 2};
        auto a = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, shape);
        auto b = aix::tensor({5.0f, 6.0f, 7.0f, 8.0f}, shape);

        auto c = a.matmul(b);
        CHECK(c.isRequireGrad() == false);
    }
}


namespace
{

struct FunctionalGradFixture
{
    TensorOptions tracked;
    TensorOptions constant;
    double tolerance;

    static double read(const TensorValue& value, size_t i)
    {
        switch (value.dataType())
        {
            case DataType::kFloat64: return value.data<double>()[i];
            case DataType::kFloat32: return value.data<float>()[i];
            case DataType::kFloat16: return value.data<float16_t>()[i].toFloat32();
            case DataType::kBFloat16: return value.data<bfloat16_t>()[i].toFloat32();
            default: FAIL("Unexpected functional gradient dtype"); return 0.;
        }
    }

    void check(const TensorValue& value, const Shape& shape, std::initializer_list<double> expected) const
    {
        REQUIRE(value.device() == tracked.m_device);
        REQUIRE(value.dataType() == tracked.m_dtype);
        REQUIRE(value.shape() == shape);
        REQUIRE(value.size() == expected.size());
        const auto dense = value.contiguous();
        value.device()->synchronize();
        size_t i = dense.storageOffset();
        for (double wanted : expected)
        {
            const double actual = read(dense, i);
            CAPTURE(i);
            CAPTURE(actual);
            CAPTURE(wanted);
            CHECK(std::abs(actual - wanted) <= tolerance * std::max(1., std::abs(wanted)));
            ++i;
        }
    }

    void check(const Tensor& result, const Shape& shape, std::initializer_list<double> expected) const
    {
        REQUIRE(result.isDefined());
        check(result.value(), shape, expected);
    }

    void check(const Tensor& result, double expected) const
    {
        check(result, {}, {expected});
    }
};

void forFunctionalGradTypes(auto test)
{
    constexpr std::pair<DataType, double> types[]{
        {DataType::kFloat64, 1e-9}, {DataType::kFloat32, 1e-5},
        {DataType::kFloat16, 1e-2}, {DataType::kBFloat16, 3e-2},
    };
    const auto run = [&](Device* device)
    {
        CAPTURE(device->name());
        for (auto [dtype, tolerance] : types)
        {
            // Metal does not support Float64 arithmetic.
            if (device->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64) continue;
            CAPTURE(static_cast<int>(dtype));
            test(FunctionalGradFixture{{true, dtype, device}, {false, dtype, device}, tolerance});
        }
    };
    SUBCASE("CPU")
    {
        DeviceCPU cpu;
        run(&cpu);
    }
#if defined(__APPLE__) && defined(__arm64__)
    SUBCASE("Metal")
    {
        auto metal = createDevice(DeviceType::kGPU_METAL);
        REQUIRE(metal);
        run(metal.get());
    }
#endif
}

std::vector<std::byte> functionalBufferBytes(const TensorValue& value)
{
    value.device()->synchronize();
    const auto* data = static_cast<const std::byte*>(value.data());
    return {data, data + value.storage()->size()};
}

class FunctionalAllocationCPU : public DeviceCPU
{
public:
    void* allocate(size_t size) override
    {
        ++m_allocations;
        return DeviceCPU::allocate(size);
    }

    size_t m_allocations{0};
};

}


TEST_CASE("Autograd functional - pilot derivatives and shared producer")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        Tensor x{2.f, {}, f.tracked};
        const Tensor one{1.f, {}, f.constant};
        x.grad().fill(13.f);
        f.check(x.grad(), {}, {13.});
        const auto buffer = x.grad().storage();
        const auto before = functionalBufferBytes(x.grad());
        const auto seedBefore = functionalBufferBytes(one.value());

        const auto polynomial = (x*x + x).sum();
        const auto first = grad(polynomial, x, one, createGraph(true));
        f.check(first, 5.);
        f.check(grad(first, x), 2.);
        f.check(grad(polynomial, x, one), 5.);

        const auto u = x*x;
        const auto shared = u+u;
        f.check(shared, 8.);
        f.check(grad(shared, x, one, createGraph(false)), 8.);
        f.check(grad(shared, x, one, createGraph(true)), 8.);
        CHECK(x.grad().storage() == buffer);
        CHECK(functionalBufferBytes(x.grad()) == before);
        CHECK(functionalBufferBytes(one.value()) == seedBefore);

        // At zero the tanh expression and both derivatives are representable in reduced precision.
        const bool reduced = x.dataType() == DataType::kFloat16 || x.dataType() == DataType::kBFloat16;
        const float point = reduced ? 0.f : 0.25f;
        const Tensor t{point, {}, f.tracked};
        const double p = point;
        const double q = std::tanh(p*p + p);
        const double slope = 2*p + 1;
        const double d = (1-q*q)*slope;
        const double dd = (1-q*q)*(2 - 2*q*slope*slope);
        const auto tanh = (t*t + t).tanh();
        const auto dTanh = grad(tanh, t, one, createGraph(true));
        const auto numerical = grad(tanh, t);
        f.check(dTanh, d);
        f.check(grad(dTanh, t), dd);
        f.check(numerical, d);

        const Tensor independent{point, {}, f.tracked};
        auto training = (independent*independent + independent).tanh();
        training.backward(one);
        f.check(independent.grad(), {}, {d});
        const double recursive = f.read(independent.grad(), 0);
        f.check(dTanh, recursive);
        f.check(numerical, recursive);

        const auto layout = x.reshape(Shape{1}).unsqueeze(0).squeeze(1).reshape(Shape{});
        f.check(grad(-layout, x), -1.);
        f.check(grad(x-x, x), 0.);
        const auto broadcast = x.broadcastTo({2,3});
        f.check(grad(broadcast, x, Tensor{2.f, {2,3}, f.constant}), 12.);
    });
}


TEST_CASE("Autograd functional - overloads, repeated targets and ancestor roots")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked}, w{5.f, {}, f.tracked};
        const auto u = x*x;
        const auto y = u*x;
        const Tensor one{1.f, {}, f.constant}, two{2.f, {}, f.constant}, three{3.f, {}, f.constant};
        const std::initializer_list<Tensor> roots{y,u,y}, targets{x,u,x,w}, seeds{one,two,three};
        const TensorList ov(roots), iv(targets), sv(seeds);
        const Tensors os{ov}, is{iv}, ss{sv};
        static_assert(std::is_same_v<decltype(grad(y, x)), Tensor>);
        static_assert(std::is_same_v<decltype(grad(y, {x})), TensorList>);
        static_assert(std::is_same_v<decltype(grad(y, {x}, one)), TensorList>);
        static_assert(std::is_same_v<decltype(grad({y}, {x}, {one})), TensorList>);
        CHECK_FALSE(GradOptions{}.m_createGraph.has_value());

        for (bool record : {false, true})
        {
            const auto options = createGraph(record);
            CHECK(options.m_createGraph == record);
            const auto check = [&](const TensorList& list)
            {
                REQUIRE(list.size() == 4);
                f.check(list[0], 56.);
                f.check(list[1], 10.);
                f.check(list[2], 56.);
                f.check(list[3], 0.);
                CHECK(&list[0].value() == &list[2].value());
                for (const auto& result : list) CHECK(result.isRequireGrad() == record);
            };
            check(grad(os, is, ss, options));      check(grad(os, is, sv, options));      check(grad(os, is, seeds, options));
            check(grad(os, iv, ss, options));      check(grad(os, iv, sv, options));      check(grad(os, iv, seeds, options));
            check(grad(os, targets, ss, options)); check(grad(os, targets, sv, options)); check(grad(os, targets, seeds, options));
            check(grad(ov, is, ss, options));      check(grad(ov, is, sv, options));      check(grad(ov, is, seeds, options));
            check(grad(ov, iv, ss, options));      check(grad(ov, iv, sv, options));      check(grad(ov, iv, seeds, options));
            check(grad(ov, targets, ss, options)); check(grad(ov, targets, sv, options)); check(grad(ov, targets, seeds, options));
            check(grad(roots, is, ss, options));      check(grad(roots, is, sv, options));      check(grad(roots, is, seeds, options));
            check(grad(roots, iv, ss, options));      check(grad(roots, iv, sv, options));      check(grad(roots, iv, seeds, options));
            check(grad(roots, targets, ss, options)); check(grad(roots, targets, sv, options)); check(grad(roots, targets, seeds, options));
            check(grad({y,u,y}, iv, ss, options));
            check(grad({u,y,y}, iv, {two,one,three}, options));
            check(grad(os, {x,u,x,w}, sv, options));
            check(grad(ov, is, {one,two,three}, options));

            const auto single = [&](const TensorList& list, double expected)
            {
                REQUIRE(list.size() == 1);
                f.check(list.front(), expected);
                CHECK(list.front().isRequireGrad() == record);
            };
            const TensorList input{x};
            single(grad(y, input, options), 12.);
            single(grad(y, Tensors{input}, options), 12.);
            single(grad(y, {x}, options), 12.);
            single(grad(y, input, two, options), 24.);
            single(grad(y, Tensors{input}, two, options), 24.);
            single(grad(y, {x}, two, options), 24.);
        }
        f.check(grad(y, x), 12.);
        f.check(grad(y, x, two), 24.);
        const auto disconnected = grad(y, w, createGraph(true));
        f.check(disconnected, 0.);
        CHECK(disconnected.isRequireGrad());
        f.check(grad(disconnected, w), 0.);
    });
}


TEST_CASE("Autograd functional - mixed partials, aliased seed and Hessian vector product")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked}, w{3.f, {}, f.tracked};
        const auto y = x*x*w;
        const auto both = grad(y, {x,w});
        REQUIRE(both.size() == 2);
        f.check(both[0], 12.);
        f.check(both[1], 4.);
        const auto onlyX = grad(y, x, createGraph(true));
        f.check(onlyX, 12.);
        f.check(grad(onlyX, w), 4.);

        const auto seeded = grad(w*w, w, w, createGraph(true));
        f.check(seeded, 18.);
        f.check(grad(seeded, w), 12.);
        CHECK(w.isRequireGrad());
        f.check(w, 3.);

        const auto vector = tensor({1.f, 2.f, -1.f}, Shape{3}, f.tracked);
        const auto v = tensor({2.f, -1.f, 3.f}, Shape{3}, f.constant);
        const auto g = grad((vector*vector*vector).sum(), vector, createGraph(true));
        f.check(g, {3}, {3.,12.,3.});
        const auto product = grad(g, vector, v);
        f.check(product, {3}, {12.,-12.,-18.});
        f.check(v, {3}, {2.,-1.,3.});
    });
}


TEST_CASE("Autograd functional - node identity, constant results and retained roots")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked};
        const auto a = x.reshape(Shape{1});
        const auto b = x.reshape(Shape{1});
        CHECK(&a.value() != &b.value());
        CHECK(a.value().storage() == x.value().storage());
        CHECK(b.value().storage() == x.value().storage());
        const auto out = a + 2.f*b;
        const auto partials = grad(out, {a,b,x});
        REQUIRE(partials.size() == 3);
        f.check(partials[0], {1}, {1.});
        f.check(partials[1], {1}, {2.});
        f.check(partials[2], 3.);

        const Tensor seed{2.f, {}, f.constant};
        const auto constant = grad(x, x, seed, createGraph(true));
        f.check(constant, 2.);
        CHECK(constant.isRequireGrad());
        CHECK_FALSE(seed.isRequireGrad());
        CHECK(&constant.value() != &seed.value());
        CHECK(constant.value().storage() == seed.value().storage());
        f.check(grad(constant, x), 0.);

        const auto trackedSeed = x*x;
        const auto connected = grad(x, x, trackedSeed, createGraph(true));
        REQUIRE(connected.isDefined());
        CHECK(&connected.value() == &trackedSeed.value());
        f.check(grad(connected, x), 4.);
        const auto terminal = grad(x, x, trackedSeed);
        f.check(terminal, 4.);
        CHECK_FALSE(terminal.isRequireGrad());
        CHECK(trackedSeed.isRequireGrad());
        CHECK(&terminal.value() != &trackedSeed.value());
        CHECK(terminal.value().storage() == trackedSeed.value().storage());
        CHECK_THROWS_WITH_AS(grad(terminal, x), doctest::Contains("no autograd history"), std::runtime_error);
        f.check(grad(terminal*x, x), 4.);
        const auto notReattached = grad(x, x, terminal, createGraph(true));
        CHECK_THROWS_WITH_AS(grad(notReattached, x), doctest::Contains("no autograd history"), std::runtime_error);

        const auto seedView = seed.broadcastTo({2});
        const auto targetView = x.broadcastTo({2});
        const auto viewIdentity = grad(targetView, targetView, seedView);
        f.check(viewIdentity, {2}, {2.,2.});
        CHECK(viewIdentity.value().storage() == seedView.value().storage());
        CHECK(viewIdentity.value().strides() == Stride{0});
        CHECK(viewIdentity.value().storageOffset() == seedView.value().storageOffset());

        auto disabled = x*x;
        disabled.requireGrad(false);
        f.check(grad(disabled, x), 0.);
        disabled.retainGrad();
        disabled.grad().fill(7.f);
        f.check(disabled.grad(), {}, {7.});
        const auto buffer = disabled.grad().storage();
        const auto before = functionalBufferBytes(disabled.grad());
        f.check(grad(disabled, x), 4.);
        CHECK_FALSE(disabled.isRequireGrad());
        CHECK(disabled.grad().storage() == buffer);
        CHECK(functionalBufferBytes(disabled.grad()) == before);
    });
}


TEST_CASE("Autograd functional - fresh leaf keeps its persistent gradient lazy")
{
    FunctionalAllocationCPU cpu;
    const FunctionalGradFixture f{{true, DataType::kFloat32, &cpu}, {false, DataType::kFloat32, &cpu}, 1e-5};
    const Tensor x{2.f, {2,3}, f.tracked}, seed{1.f, {2,3}, f.constant};
    const auto start = cpu.m_allocations;
    for (bool record : {false, true})
    {
        const auto identity = grad(x, x, seed, createGraph(record));
        REQUIRE(identity.isDefined());
        CHECK(identity.value().storage() == seed.value().storage());
        CHECK(cpu.m_allocations == start);
    }
    // This is the first persistent access; it must allocate its own dense buffer now.
    const auto& buffer = x.grad();
    CHECK(cpu.m_allocations == start + 1);
    CHECK(buffer.storage() != x.value().storage());
    CHECK(buffer.storage() != seed.value().storage());
    CHECK(buffer.strides() == Stride{3,1});
    CHECK(buffer.storageOffset() == 0);
    CHECK(buffer.storage()->size() == 6*sizeof(float));
    f.check(buffer, {2,3}, {0.,0.,0.,0.,0.,0.});
}


TEST_CASE("Autograd functional - validation and missing history")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        DeviceCPU other;
        const Tensor x{2.f, {}, f.tracked}, one{1.f, {}, f.constant}, undefined;
        const Tensor vector{2.f, {2}, f.tracked}, rankTwo{2.f, {1,1}, f.tracked};
        const Tensor wrongRank{1.f, {1}, f.constant};
        const auto dtype = x.dataType() == DataType::kFloat32 ? DataType::kFloat16 : DataType::kFloat32;
        const Tensor wrongDtype{1.f, {}, {.m_dtype=dtype, .m_device=x.device()}};
        const Tensor wrongDevice{1.f, {}, {.m_dtype=x.dataType(), .m_device=&other}};
        const Tensor integer{1.f, {}, {.m_requireGrad=true, .m_dtype=DataType::kInt32, .m_device=x.device()}};
        const auto y = x*x;
        auto disabled = x*x;
        disabled.requireGrad(false);
        const auto checkInvalid = [](auto action, const char* diagnostic)
        {
            CHECK_THROWS_WITH_AS(action(), doctest::Contains(diagnostic), std::invalid_argument);
        };
        checkInvalid([&] { grad({}, {x}, {}); }, "nonempty");
        checkInvalid([&] { grad({y}, {}, {one}); }, "nonempty");
        checkInvalid([&] { grad({y,y}, {x}, {one}); }, "one seed per output");
        checkInvalid([&] { grad({y}, {x}, {}); }, "one seed per output");
        checkInvalid([&] { grad({y,undefined}, {x}, {one,one}); }, "output slot 1 is undefined");
        checkInvalid([&] { grad(y, {x,undefined}, one); }, "input slot 1 is undefined");
        checkInvalid([&] { grad({y,y}, {x}, {one,undefined}); }, "seed slot 1 is undefined");
        checkInvalid([&] { grad(y, one); }, "must require gradients");
        checkInvalid([&] { grad(integer, x); }, "output slot 0 must have a floating data type");
        checkInvalid([&] { grad(y, integer); }, "input slot 0 must have a floating data type");
        checkInvalid([&] { grad(disabled, x, wrongRank); }, "seed shape mismatch at slot 0");
        checkInvalid([&] { grad(disabled, x, wrongDtype); }, "seed data type mismatch at slot 0");
        checkInvalid([&] { grad({y,disabled}, {x}, {one,wrongDevice}); }, "seed device mismatch at slot 1");
        checkInvalid([&] { grad(vector*vector, vector); }, "scalar or one-element");
        f.check(grad(rankTwo*rankTwo, rankTwo), {1,1}, {4.});

        Tensor suppressed;
        {
            NoGradGuard guard;
            suppressed = x*x;
        }
        checkInvalid([&] { grad(suppressed, x, wrongRank); }, "seed shape mismatch at slot 0");
        CHECK_THROWS_WITH_AS(grad(suppressed, x), doctest::Contains("no autograd history"), std::runtime_error);
        suppressed.requireGrad(true);
        CHECK_THROWS_WITH_AS(grad(suppressed, x), doctest::Contains("no autograd history"), std::runtime_error);
    });
}


TEST_CASE("Autograd functional - owning unary transform and formal argument identity")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked}, plain{2.f, {}, f.constant};
        int evaluations = 0;
        std::function<Tensor(const Tensor&)> quartic = [&](const Tensor& t)
        {
            ++evaluations;
            return t*t*t*t;
        };
        for (double expected : {32.,48.,48.,24.,0.,0.})
        {
            const auto before = evaluations;
            quartic = grad(std::move(quartic));
            f.check(quartic(plain), expected);
            CHECK(evaluations == before + 1);
        }

        const auto affine = grad([](const Tensor& t) { return 3.f*t + 4.f; });
        f.check(affine(plain), 3.);
        f.check(grad(affine)(plain), 0.);
        CHECK_FALSE(plain.isRequireGrad());

        x.name("caller");
        const auto capture = grad([x](const Tensor& t)
        {
            CHECK(t.isRequireGrad());
            CHECK(&t.value() != &x.value());
            CHECK(t.value().storage() == x.value().storage());
            t.name("formal");
            return t*x;
        });
        f.check(capture(x), 2.);
        CHECK(x.name() == "caller");
        CHECK(x.isRequireGrad());

        const auto square = grad([](const Tensor& t) { return t*t; });
        // The recorded formal must connect back to a caller that already has history.
        f.check(grad([square](const Tensor& t) { return square(t*t); })(x), 8.);
    });
}


TEST_CASE("Autograd functional - nested defaults, guards and exception restoration")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked}, plain{2.f, {}, f.constant}, three{3.f, {}, f.tracked};
        const auto prebuilt = x*x;
        const GradOptions automatic;
        for (bool explicitFalse : {false, true})
        {
            const auto nested = grad([&](const Tensor& t)
            {
                const auto y = t*t;
                const auto inner = grad(y, t, explicitFalse ? createGraph(false) : automatic);
                CHECK(inner.isRequireGrad() == !explicitFalse);
                CHECK(isGradEnabled());
                return inner*t;
            });
            f.check(nested(three), explicitFalse ? 6. : 12.);
        }

        const auto square = grad([](const Tensor& t)
        {
            CHECK(isGradEnabled());
            return t*t;
        });
        const auto guarded = grad([](const Tensor& t)
        {
            NoGradGuard inner;
            CHECK_FALSE(isGradEnabled());
            return t*t;
        });
        struct EvaluationError {};
        const auto throwing = grad([](const Tensor&) -> Tensor
        {
            CHECK(isGradEnabled());
            NoGradGuard inner;
            throw EvaluationError{};
        });
        {
            NoGradGuard outer;
            for (const Tensor* argument : {&x, &plain})
            {
                const auto result = square(*argument);
                f.check(result, 4.);
                CHECK_FALSE(result.isRequireGrad());
                CHECK_FALSE(isGradEnabled());
            }
            const auto recorded = grad(prebuilt, x, createGraph(true));
            f.check(recorded, 4.);
            CHECK(recorded.isRequireGrad());
            CHECK_FALSE(isGradEnabled());
            f.check(grad(recorded, x, automatic), 2.);
            CHECK_FALSE(isGradEnabled());

            CHECK_THROWS_WITH_AS(guarded(x), doctest::Contains("no autograd history"), std::runtime_error);
            CHECK_FALSE(isGradEnabled());
            CHECK_THROWS_AS(throwing(x), EvaluationError);
            CHECK_FALSE(isGradEnabled());
            CHECK_FALSE(grad(prebuilt, x, automatic).isRequireGrad());
        }
        CHECK(isGradEnabled());
        CHECK_THROWS_AS(throwing(x), EvaluationError);
        CHECK(isGradEnabled());
        CHECK_FALSE(grad(prebuilt, x, automatic).isRequireGrad());
        const auto afterNestedThrow = grad([&](const Tensor& t)
        {
            CHECK_THROWS_AS(throwing(t), EvaluationError);
            CHECK(isGradEnabled());
            return grad(t*t, t, automatic)*t;
        });
        f.check(afterNestedThrow(three), 12.);

        int calls = 0;
        const auto identity = grad([&](const Tensor& t) { ++calls; return t; });
        const Tensor integer{1.f, {}, {.m_dtype=DataType::kInt32, .m_device=x.device()}};
        CHECK_THROWS_WITH_AS(identity({}), doctest::Contains("argument slot 0 is undefined"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(identity(integer), doctest::Contains("argument slot 0 must have a floating data type"),
                             std::invalid_argument);
        CHECK(calls == 0);
        CHECK_THROWS_WITH_AS(grad([](const Tensor&) { return Tensor{}; })(x),
                             doctest::Contains("output slot 0 is undefined"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(grad([integer](const Tensor&) { return integer; })(x),
                             doctest::Contains("output slot 0 must have a floating data type"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(grad([](const Tensor& t) { return t.broadcastTo({2}); })(x),
                             doctest::Contains("scalar or one-element"), std::invalid_argument);
        CHECK(isGradEnabled());
        CHECK_FALSE(grad(prebuilt, x, automatic).isRequireGrad());
    });
}


TEST_CASE("Autograd functional - thread-local passes use independent inputs")
{
    std::barrier observe{2};
    const auto worker = [&](float input, bool guarded)
    {
        std::optional<NoGradGuard> guard;
        if (guarded) guard.emplace();
        observe.arrive_and_wait();
        const bool modeBefore = isGradEnabled();
        observe.arrive_and_wait();

        DeviceCPU cpu;
        const Tensor x{input, {}, {.m_requireGrad=true, .m_device=&cpu}};
        const auto result = grad([](const Tensor& t) { return t*t*t; })(x);
        cpu.synchronize();
        return std::tuple{modeBefore, isGradEnabled(), result.isRequireGrad(), result.value().item<float>()};
    };
    auto first = std::async(std::launch::async, worker, 2.f, true);
    auto second = std::async(std::launch::async, worker, 3.f, false);
    const auto [firstBefore, firstAfter, firstRecorded, firstValue] = first.get();
    const auto [secondBefore, secondAfter, secondRecorded, secondValue] = second.get();
    CHECK_FALSE(firstBefore);
    CHECK_FALSE(firstAfter);
    CHECK_FALSE(firstRecorded);
    CHECK(firstValue == 12.f);
    CHECK(secondBefore);
    CHECK(secondAfter);
    CHECK_FALSE(secondRecorded);
    CHECK(secondValue == 27.f);
    CHECK(isGradEnabled());
}


namespace
{

Tensor checkPrimitiveVjp(const FunctionalGradFixture& f, Tensor output, Tensor input,
                         const Tensor& seed, std::initializer_list<double> expected)
{
    const auto numerical = grad(output, input, seed, createGraph(false));
    const auto recorded = grad(output, input, seed, createGraph(true));
    f.check(numerical, input.shape(), expected);
    f.check(recorded, input.shape(), expected);
    CHECK_FALSE(numerical.isRequireGrad());
    CHECK(recorded.isRequireGrad());
    output.backward(seed);
    f.check(input.grad(), input.shape(), expected);
    input.zeroGrad();
    return recorded;
}

class PrimitiveTransferCPU : public DeviceCPU
{
public:
    void synchronize() override
    {
        ++m_synchronizations;
        DeviceCPU::synchronize();
    }

    size_t m_synchronizations{0};
};

}


TEST_CASE("Autograd primitive - formal argument identity")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{2.f, {}, f.tracked}, seed{3.f, {}, f.tracked};
        Tensor argument, formal;
        const auto inner = grad([&](const Tensor& t)
        {
            formal = t;
            return t*t;
        });
        const auto outer = grad([&](const Tensor& t)
        {
            argument = t;
            return inner(t);
        });
        f.check(outer(x), 2.);
        CHECK(&formal.value() != &argument.value());
        CHECK(formal.value().storage() == argument.value().storage());
        const auto first = checkPrimitiveVjp(f, formal, argument, seed, {3.});
        CHECK(&first.value() == &seed.value());
        f.check(grad(first, seed), 1.);
        f.check(grad(first, argument), 0.);
    });
}


TEST_CASE("Autograd primitive - arithmetic and shared producers")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        Tensor a{2.f, {}, f.tracked}, b{3.f, {}, f.tracked};
        const Tensor four{4.f, {}, f.tracked}, one{1.f, {}, f.tracked};
        const auto binary = [&](Tensor y, const Tensor& seed, double da, double db)
        {
            const auto numerical = grad(y, {a,b}, seed, createGraph(false));
            const auto recorded = grad(y, {a,b}, seed, createGraph(true));
            REQUIRE(numerical.size() == 2);
            REQUIRE(recorded.size() == 2);
            f.check(numerical[0], da);
            f.check(numerical[1], db);
            f.check(recorded[0], da);
            f.check(recorded[1], db);
            y.backward(seed);
            f.check(a.grad(), {}, {da});
            f.check(b.grad(), {}, {db});
            a.zeroGrad();
            b.zeroGrad();
            return recorded;
        };
        const auto add = binary(a+b, four, 4., 4.);
        f.check(grad(add[0], four), 1.);
        f.check(grad(add[1], four), 1.);
        f.check(grad(add[0], a), 0.);
        const auto sub = binary(a-b, four, 4., -4.);
        f.check(grad(sub[0], four), 1.);
        f.check(grad(sub[1], four), -1.);
        const auto mul = binary(a*b, four, 12., 8.);
        f.check(grad(mul[0], four), 3.);
        f.check(grad(mul[1], four), 2.);
        f.check(grad(mul[0], b), 4.);
        f.check(grad(mul[1], a), 4.);
        const auto div = binary(a/b, one, 1./3, -2./9);
        f.check(grad(div[0], one), 1./3);
        f.check(grad(div[1], one), -2./9);
        f.check(grad(div[0], b), -1./9);
        f.check(grad(div[1], a), -1./9);
        f.check(grad(div[1], b), 4./27);

        const auto neg = checkPrimitiveVjp(f, -a, a, four, {-4.});
        f.check(grad(neg, four), -1.);
        const auto square = a*a;
        const auto shared = checkPrimitiveVjp(f, square+square, a, one, {8.});
        f.check(grad(shared, one), 8.);
        f.check(grad(shared, a), 4.);
        const auto polynomial = checkPrimitiveVjp(f, (square+a).sum(), a, one, {5.});
        f.check(grad(polynomial, one), 5.);
        f.check(grad(polynomial, a), 2.);
    });
}


TEST_CASE("Autograd primitive - scalar and tensor power")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        Tensor base{2.f, {}, f.tracked}, exponent{3.f, {}, f.tracked};
        const Tensor one{1.f, {}, f.tracked};
        const double ln2 = std::log(2.);
        auto power = base.pow(exponent);
        const auto numerical = grad(power, {base,exponent}, one, createGraph(false));
        const auto recorded = grad(power, {base,exponent}, one, createGraph(true));
        REQUIRE(numerical.size() == 2);
        REQUIRE(recorded.size() == 2);
        f.check(numerical[0], 12.);
        f.check(numerical[1], 8*ln2);
        f.check(recorded[0], 12.);
        f.check(recorded[1], 8*ln2);
        power.backward(one);
        f.check(base.grad(), {}, {12.});
        f.check(exponent.grad(), {}, {8*ln2});
        f.check(grad(recorded[0], base), 12.);
        f.check(grad(recorded[0], exponent), 4 + 12*ln2);
        f.check(grad(recorded[1], base), 4 + 12*ln2);
        f.check(grad(recorded[1], exponent), 8*ln2*ln2);
        f.check(grad(recorded[0], one), 12.);
        f.check(grad(recorded[1], one), 8*ln2);
        base.zeroGrad();
        exponent.zeroGrad();

        const auto scalar = checkPrimitiveVjp(f, base.pow(3.f), base, one, {12.});
        f.check(grad(scalar, base), 12.);
        f.check(grad(scalar, one), 12.);
        const Tensor constant{2.f, {}, f.constant};
        const auto exponentOnly = checkPrimitiveVjp(f, constant.pow(exponent), exponent, one, {8*ln2});
        f.check(grad(exponentOnly, exponent), 8*ln2*ln2);
        f.check(grad(exponentOnly, one), 8*ln2);

        // Functional masking must work even with a tracked exponent. Persistent
        // differentiation uses eligibility instead, so disable that edge for training.
        const Tensor negative{-2.f, {}, f.tracked};
        power = negative.pow(exponent);
        f.check(grad(power, negative, one, createGraph(false)), 12.);
        const auto masked = grad(power, negative, one, createGraph(true));
        f.check(masked, 12.);
        f.check(grad(masked, negative), -12.);
        f.check(grad(masked, one), 12.);
        exponent.requireGrad(false);
        power.backward(one);
        f.check(negative.grad(), {}, {12.});
    });
}


TEST_CASE("Autograd primitive - smooth unary functions")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        struct Unary
        {
            const char* name;
            Tensor (Tensor::*forward)() const;
            float point;
            float weight;
            double first;
            double second;
        };
        const Unary cases[]{
            {"sqrt", &Tensor::sqrt, 4.f, 1.f, .25, -1./32},
            {"sin", &Tensor::sin, 0.f, 1.f, 1., 0.},
            {"cos", &Tensor::cos, 0.f, 1.f, 0., -1.},
            {"tanh", &Tensor::tanh, 0.f, 3.f, 3., 0.},
            {"log", &Tensor::log, 1.f, 1.f, 1., -1.},
            {"exp", &Tensor::exp, 0.f, 1.f, 1., 1.},
        };
        for (const auto& u : cases)
        {
            CAPTURE(u.name);
            const Tensor x{u.point, {}, f.tracked}, seed{u.weight, {}, f.tracked};
            auto first = checkPrimitiveVjp(f, (x.*u.forward)(), x, seed, {u.first});
            f.check(grad(first, x), u.second);
            f.check(grad(first, seed), u.first/u.weight);
            first.backward();
            f.check(x.grad(), {}, {u.second});
            f.check(seed.grad(), {}, {u.first/u.weight});
        }

        const Tensor x{.25f, {}, f.tracked}, one{1.f, {}, f.tracked};
        const double q = std::tanh(.3125);
        const double slope = (1-q*q)*1.5;
        const auto first = checkPrimitiveVjp(f, (x*x+x).tanh(), x, one, {slope});
        f.check(grad(first, x), (1-q*q)*(2 - 4.5*q));
        f.check(grad(first, one), slope);
    });
}


TEST_CASE("Autograd primitive - sum overloads and broadcast")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{1.f, {2,3}, f.tracked}, three{3.f, {}, f.tracked};
        for (const auto& sum : {x.sum(), x.sum(SIndex{}), x.sum({}), x.sum({-1,0})})
        {
            const auto first = checkPrimitiveVjp(f, sum, x, three, {3.,3.,3.,3.,3.,3.});
            f.check(grad(first, three, onesLike(x)), 6.);
        }
        for (bool keep : {false, true})
        {
            CAPTURE(keep);
            const Shape rows = keep ? Shape{2,1} : Shape{2};
            const auto seed = tensor({2.f,4.f}, rows, f.tracked);
            const auto weights = tensor({1.f,2.f,3.f,4.f,5.f,6.f}, {2,3}, f.constant);
            const auto first = checkPrimitiveVjp(f, x.sum(-1, keep), x, seed, {2.,2.,2.,4.,4.,4.});
            f.check(grad(first, seed, weights), rows, {6.,15.});

            const Tensor cube{1.f, {2,3,2}, f.tracked};
            const Shape columns = keep ? Shape{1,3,1} : Shape{3};
            const auto columnSeed = tensor({1.f,2.f,3.f}, columns, f.tracked);
            const auto multi = checkPrimitiveVjp(f, cube.sum(SIndex{-1,-3}, keep), cube, columnSeed,
                                                 {1.,1.,2.,2.,3.,3.,1.,1.,2.,2.,3.,3.});
            f.check(grad(multi, columnSeed, onesLike(cube)), columns, {4.,4.,4.});
        }
        const Tensor empty{Shape{2,0,3}, f.tracked};
        const auto emptySum = checkPrimitiveVjp(f, empty.sum(), empty, three, {});
        f.check(grad(emptySum, three, onesLike(empty)), 0.);

        const Tensor row{2.f, {1,3}, f.tracked}, uniform{3.f, {2,3}, f.tracked};
        const auto expanded = checkPrimitiveVjp(f, row.broadcastTo({2,3}), row, uniform, {6.,6.,6.});
        const auto weights = tensor({1.f,2.f,3.f}, {1,3}, f.constant);
        f.check(grad(expanded, uniform, weights), {2,3}, {1.,2.,3.,1.,2.,3.});
        const Tensor leading{1.f, {2,2,3}, f.tracked};
        const auto both = checkPrimitiveVjp(f, row.broadcastTo({2,2,3}), row, leading, {4.,4.,4.});
        f.check(grad(both, leading, weights), {2,2,3}, {1.,2.,3.,1.,2.,3.,1.,2.,3.,1.,2.,3.});
        CHECK(&row.broadcastTo({1,3}).value() == &row.value());
    });
}


TEST_CASE("Autograd primitive - reshape, squeeze and unsqueeze")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor matrix{1.f, {2,3}, f.tracked};
        const auto seed = tensor({1.f,2.f,3.f,4.f,5.f,6.f}, {6}, f.tracked);
        const auto weights = tensor({6.f,5.f,4.f,3.f,2.f,1.f}, {2,3}, f.constant);
        const auto reshape = checkPrimitiveVjp(f, matrix.reshape({-1}), matrix, seed, {1.,2.,3.,4.,5.,6.});
        f.check(grad(reshape, seed, weights), {6}, {6.,5.,4.,3.,2.,1.});
        CHECK(reshape.value().storage() == seed.value().storage());

        const Tensor row{1.f, {1,3}, f.tracked};
        const auto rowSeed = tensor({1.f,2.f,3.f}, {3}, f.tracked);
        const auto rowWeights = tensor({3.f,2.f,1.f}, {1,3}, f.constant);
        const auto squeeze = checkPrimitiveVjp(f, row.squeeze(0), row, rowSeed, {1.,2.,3.});
        f.check(grad(squeeze, rowSeed, rowWeights), {3}, {3.,2.,1.});
        const auto noOp = checkPrimitiveVjp(f, row.squeeze(-1), row, rowSeed.reshape({1,3}), {1.,2.,3.});
        CHECK(noOp.value().storage() == rowSeed.value().storage());

        const Tensor vector{1.f, {2}, f.tracked};
        const auto vectorSeed = tensor({2.f,4.f}, {1,2}, f.tracked);
        const auto unsqueeze = checkPrimitiveVjp(f, vector.unsqueeze(-1), vector, vectorSeed, {2.,4.});
        f.check(grad(unsqueeze, vectorSeed, onesLike(vector)), {1,2}, {1.,1.});
    });
}


TEST_CASE("Autograd primitive - transpose, inverse permutation and strided chain")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const Tensor x{1.f, {2,3,4}, f.tracked};
        const std::initializer_list<float> entries{1,2,3,4,5,6,7,8,9,10,11,12,
                                                   13,14,15,16,17,18,19,20,21,22,23,24};
        const auto weights = tensor(entries, {2,3,4}, f.tracked);
        const auto pSeed = tensor(entries, {4,2,3}, f.tracked);
        const auto p = x.permute({-1,0,1});
        const auto permutation = checkPrimitiveVjp(f, p, x, pSeed,
                                                   {1,7,13,19, 2,8,14,20, 3,9,15,21,
                                                    4,10,16,22, 5,11,17,23, 6,12,18,24});
        CHECK(permutation.value().strides() == Stride{3,1,6});
        CHECK(permutation.value().storage() == pSeed.value().storage());
        f.check(grad(permutation, pSeed, weights), {4,2,3},
                {1,5,9,13,17,21, 2,6,10,14,18,22, 3,7,11,15,19,23, 4,8,12,16,20,24});

        const auto t = x.transpose(-1,-3);
        const auto transpose = checkPrimitiveVjp(f, t, x, tensor(entries, {4,3,2}, f.tracked),
                                                 {1,7,13,19, 3,9,15,21, 5,11,17,23,
                                                  2,8,14,20, 4,10,16,22, 6,12,18,24});
        CHECK(transpose.value().strides() == Stride{1,2,6});
        const auto roundTrip = checkPrimitiveVjp(f, t.transpose(-3,-1), x, weights,
                                                 {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24});
        CHECK(roundTrip.value().storage() == weights.value().storage());
        f.check(grad(roundTrip, weights, onesLike(x)), {2,3,4},
                {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1});

        const auto chain = p.transpose(-1,-2).slice(-3, 1, 4, 2);
        CHECK_FALSE(chain.value().isContiguous());
        CHECK(chain.value().storage() == x.value().storage());
        CHECK(chain.value().storageOffset() == 1);
        CHECK(chain.value().strides() == Stride{2,4,12});
        const auto seed = tensor({1.f,2.f,3.f,4.f,5.f,6.f,7.f,8.f,9.f,10.f,11.f,12.f}, {2,3,2}, f.tracked);
        const auto first = checkPrimitiveVjp(f, chain, x, seed,
                                             {0,1,0,7, 0,3,0,9, 0,5,0,11, 0,2,0,8, 0,4,0,10, 0,6,0,12});
        f.check(grad(first, seed, weights), {2,3,2}, {2,14,6,18,10,22,4,16,8,20,12,24});
    });
}


TEST_CASE("Autograd primitive - self and shared-storage matmul")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        auto x = tensor({1.f,2.f,3.f,4.f}, {2,2}, f.tracked);
        const Tensor one{1.f, {}, f.tracked};
        const auto selfProduct = x.matmul(x);
        auto self = checkPrimitiveVjp(f, selfProduct.sum(), x, one, {7.,11.,9.,13.});
        const auto incoming = onesLike(x);
        f.check(grad(self, x, incoming), {2,2}, {4.,4.,4.,4.});
        f.check(grad(self, one, incoming), 40.);
        self.backward(incoming);
        f.check(x.grad(), {2,2}, {4.,4.,4.,4.});
        x.zeroGrad();
        const auto shared = checkPrimitiveVjp(f, (selfProduct+selfProduct).sum(), x, one, {14.,22.,18.,26.});
        f.check(grad(shared, x, incoming), {2,2}, {8.,8.,8.,8.});

        const auto left = x.transpose(-1,-2);
        const auto right = x.transpose(-1,-2);
        REQUIRE(&left.value() != &right.value());
        REQUIRE(left.value().storage() == right.value().storage());
        left.retainGrad();
        right.retainGrad();
        auto product = left.matmul(right);
        const auto seed = tensor({1.f,0.f,2.f,3.f}, {2,2}, f.tracked);
        const auto check = [&](const auto& l, const auto& r, const auto& source)
        {
            f.check(l, {2,2}, {1.,2.,11.,16.});
            f.check(r, {2,2}, {5.,6.,11.,12.});
            f.check(source, {2,2}, {6.,22.,8.,28.});
        };
        for (bool record : {false, true})
        {
            const auto partials = grad(product, {left,right,x}, seed, createGraph(record));
            REQUIRE(partials.size() == 3);
            check(partials[0], partials[1], partials[2]);
            if (record)
            {
                f.check(grad(partials[0], right, incoming), {2,2}, {3.,3.,3.,3.});
                f.check(grad(partials[0], seed, incoming), {2,2}, {3.,7.,3.,7.});
            }
        }
        product.backward(seed);
        check(left.grad(), right.grad(), x.grad());
    });
}


TEST_CASE("Autograd primitive - signed triangular masks")
{
    forFunctionalGradTypes([](FunctionalGradFixture f)
    {
        f.tolerance = 0.;   // Both masks and their integer-weighted VJPs are exact.
        const Tensor x{1.f, {3,3}, f.tracked}, seed{1.f, {3,3}, f.tracked};
        const auto lower = checkPrimitiveVjp(f, x.tril(-1), x, seed, {0,0,0,1,0,0,1,1,0});
        const auto upper = checkPrimitiveVjp(f, x.triu(1), x, seed, {0,1,1,0,0,1,0,0,0});
        const auto weights = tensor({1.f,2.f,3.f,4.f,5.f,6.f,7.f,8.f,9.f}, {3,3}, f.constant).transpose(0,1);
        f.check(grad(lower, seed, weights), {3,3}, {0,0,0,2,0,0,3,6,0});
        f.check(grad(upper, seed, weights), {3,3}, {0,4,7,0,0,8,0,0,0});
    });
}


TEST_CASE("Autograd primitive - stepped slice and reciprocal scatter")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const auto x = tensor({10.f,20.f,30.f,40.f,50.f}, {5}, f.tracked);
        const auto seed = tensor({3.f,5.f}, {2}, f.tracked);
        const auto weights = tensor({1.f,2.f,3.f,4.f,5.f}, {5}, f.tracked);
        const auto gather = x.slice(0, 1, 5, 2);
        f.check(gather, {2}, {20.,40.});
        const auto scatter = checkPrimitiveVjp(f, gather, x, seed, {0.,3.,0.,5.,0.});
        CHECK(scatter.value().storage() != x.value().storage());
        CHECK(scatter.value().storage() != seed.value().storage());
        const auto reciprocal = checkPrimitiveVjp(f, scatter, seed, weights, {2.,4.});
        CHECK(reciprocal.value().storage() == weights.value().storage());
        CHECK(reciprocal.value().storageOffset() == 1);
        CHECK(reciprocal.value().strides() == Stride{2});
        f.check(grad(reciprocal, weights, seed), {5}, {0.,3.,0.,5.,0.});
        f.check(x, {5}, {10.,20.,30.,40.,50.});
        f.check(seed, {2}, {3.,5.});
    });
}


TEST_CASE("Autograd primitive - repeated offset indices and reciprocal scatter")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const TensorOptions integer{false, DataType::kInt32, f.tracked.m_device};
        for (bool strided : {false, true})
        {
            CAPTURE(strided);
            const auto backing = strided ? tensor({0.f,10.f,0.f,20.f,0.f,30.f}, {6}, f.tracked)
                                         : tensor({10.f,20.f,30.f}, {3}, f.tracked);
            const auto x = strided ? backing.slice(-1, 1, {}, 2) : backing;
            if (strided) x.retainGrad();
            const auto indexBacking = strided ? tensor({1.f,2.f,1.f,0.f,1.f,2.f,1.f}, {7}, integer)
                                              : tensor({2.f,0.f,2.f}, {3}, integer);
            const auto indices = strided ? indexBacking.slice(0, 1, 7, 2) : indexBacking;
            CHECK(indices.value().storageOffset() == (strided ? 1 : 0));
            CHECK(indices.value().strides() == Stride{strided ? 2u : 1u});
            const auto gather = x.indexSelect(-1, indices);
            f.check(gather, {3}, {30.,10.,30.});
            indexBacking.value().fill(1.f);     // Reverse must use saved values, not the mutated view.

            const auto seed = tensor({1.f,2.f,4.f}, {3}, f.tracked);
            const auto weights = tensor({1.f,2.f,3.f}, {3}, f.tracked);
            const auto scatter = checkPrimitiveVjp(f, gather, x, seed, {2.,0.,5.});
            CHECK(scatter.value().storage() != x.value().storage());
            CHECK(scatter.value().storage() != seed.value().storage());
            const auto reciprocal = checkPrimitiveVjp(f, scatter, seed, weights, {3.,1.,3.});
            f.check(grad(reciprocal, weights, seed), {3}, {2.,0.,5.});
            f.check(x, {3}, {10.,20.,30.});
            f.check(seed, {3}, {1.,2.,4.});
        }
    });
}


TEST_CASE("Autograd primitive - global and axis max choose the first logical winner")
{
    forFunctionalGradTypes([](FunctionalGradFixture f)
    {
        f.tolerance = 0.;   // Winner routing and the weights in this fixture are exact.
        const auto x = tensor({5.f,5.f,1.f,2.f,4.f,4.f}, {2,3}, f.tracked);
        const Tensor three{3.f, {}, f.tracked};
        const auto weights = onesLike(x);
        const auto global = checkPrimitiveVjp(f, x.max(), x, three, {3.,0.,0.,0.,0.,0.});
        f.check(grad(global, three, weights), 1.);
        f.check(grad(global, x, weights), {2,3}, {0.,0.,0.,0.,0.,0.});
        for (bool keep : {false, true})
        {
            CAPTURE(keep);
            const Shape shape = keep ? Shape{2,1} : Shape{2};
            const auto seed = tensor({3.f,7.f}, shape, f.tracked);
            const auto axis = checkPrimitiveVjp(f, x.max(-1, keep), x, seed, {3.,0.,0.,0.,7.,0.});
            f.check(grad(axis, seed, weights), shape, {1.,1.});
            f.check(grad(axis, x, weights), {2,3}, {0.,0.,0.,0.,0.,0.});
        }
        // In storage order the other 9 is first.
        const auto view = tensor({1.f,9.f,9.f,2.f,0.f,3.f}, {3,2}, f.tracked).transpose(0,1);
        REQUIRE_FALSE(view.value().isContiguous());
        view.retainGrad();
        const auto logical = checkPrimitiveVjp(f, view.max(), view, three, {0.,3.,0.,0.,0.,0.});
        f.check(grad(logical, three, weights), 1.);
    });
}


TEST_CASE("Autograd primitive - mean and variance composites")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const auto x = tensor({-1.f,1.f,1.f,3.f}, {2,2}, f.tracked);
        const auto weights = tensor({1.f,2.f,3.f,4.f}, {2,2}, f.constant);
        const Tensor two{2.f, {}, f.tracked};
        const auto mean = checkPrimitiveVjp(f, x.mean(), x, two, {.5,.5,.5,.5});
        f.check(grad(mean, two, weights), 2.5);
        const auto var = checkPrimitiveVjp(f, x.var(false), x, two, {-2.,0.,0.,2.});
        f.check(grad(var, x, weights), {2,2}, {-1.5,-.5,.5,1.5});
        f.check(grad(var, two, weights), 3.);

        for (bool keep : {false, true})
        {
            const Shape shape = keep ? Shape{2,1} : Shape{2};
            const auto seed = tensor({2.f,4.f}, shape, f.tracked);
            const auto axisMean = checkPrimitiveVjp(f, x.mean(-1, keep), x, seed, {1.,1.,2.,2.});
            f.check(grad(axisMean, seed, weights), shape, {1.5,3.5});
            const auto axisVar = checkPrimitiveVjp(f, x.var(-1, true, keep), x, seed, {-4.,4.,-8.,8.});
            f.check(grad(axisVar, x, weights), {2,2}, {-2.,2.,-4.,4.});
            f.check(grad(axisVar, seed, weights), shape, {2.,2.});
        }
    });
}


TEST_CASE("Autograd primitive - select and built-in split composites")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const auto matrix = tensor({1.f,2.f,3.f,4.f,5.f,6.f}, {2,3}, f.tracked);
        const auto a = tensor({6.f,7.f}, {2}, f.tracked);
        const auto selected = matrix.select(-1, -2);
        f.check(selected, {2}, {2.,5.});
        const auto selectedVjp = checkPrimitiveVjp(f, selected, matrix, a, {0.,6.,0.,0.,7.,0.});
        f.check(grad(selectedVjp, a, matrix), {2}, {2.,5.});
        const auto rowSeed = tensor({3.f,4.f,5.f}, {3}, f.tracked);
        const auto bracket = checkPrimitiveVjp(f, matrix[1], matrix, rowSeed, {0.,0.,0.,3.,4.,5.});
        f.check(grad(bracket, rowSeed, matrix), {3}, {4.,5.,6.});

        const auto x = tensor({10.f,20.f,30.f,40.f,50.f}, {5}, f.tracked);
        const auto b = tensor({9.f}, {1}, f.tracked);
        auto parts = x.split(2, -1);
        REQUIRE(parts.size() == 3);
        f.check(parts[0], {2}, {10.,20.});
        f.check(parts[1], {2}, {30.,40.});
        f.check(parts[2], {1}, {50.});
        const auto numerical = grad({parts[2],parts[0]}, {x}, {b,a}, createGraph(false));
        const auto recorded = grad({parts[2],parts[0]}, {x}, {b,a}, createGraph(true));
        REQUIRE(numerical.size() == 1);
        REQUIRE(recorded.size() == 1);
        f.check(numerical[0], {5}, {6.,7.,0.,0.,9.});
        f.check(recorded[0], {5}, {6.,7.,0.,0.,9.});
        parts[2].backward(b);
        parts[0].backward(a);
        f.check(x.grad(), {5}, {6.,7.,0.,0.,9.});
        const auto weights = tensor({1.f,2.f,3.f,4.f,5.f}, {5}, f.constant);
        const auto second = grad(recorded[0], {a,b}, weights);
        REQUIRE(second.size() == 2);
        f.check(second[0], {2}, {1.,2.});
        f.check(second[1], {1}, {5.});
    });
}


TEST_CASE("Autograd primitive - cat restores dtype before upstream reduction")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const auto low = f.tracked.m_dtype;
        const bool mixed = low == DataType::kFloat16 || low == DataType::kBFloat16;
        auto high = f;
        if (mixed)
        {
            high.tracked.m_dtype = high.constant.m_dtype = DataType::kFloat32;
            high.tolerance = 1e-5;
        }
        const auto inactive = tensor({9.f}, {1}, high.constant);
        Tensor scalar{2.f, {}, f.tracked};
        const auto last = tensor({3.f,4.f,5.f}, {3}, high.tracked);
        auto output = cat({inactive,scalar.broadcastTo({2}),last}, -1);
        const auto seed = tensor({1.f,2.f,3.f,4.f,5.f,6.f}, {6}, high.tracked);
        high.check(output, {6}, {9.,2.,2.,3.,4.,5.});
        CHECK(&cat({last}, -1).value() == &last.value());

        for (bool record : {false, true})
        {
            const auto first = grad(output, {scalar,last}, seed, createGraph(record));
            REQUIRE(first.size() == 2);
            f.check(first[0], 5.);
            high.check(first[1], {3}, {4.,5.,6.});
            CHECK(first[1].value().storage() == seed.value().storage());
            CHECK(first[1].value().storageOffset() == 3);
            if (record)
            {
                high.check(grad(first[0], seed), {6}, {0.,1.,1.,0.,0.,0.});
                high.check(grad(first[1], seed, onesLike(last)), {6}, {0.,0.,0.,1.,1.,1.});
            }
        }
        output.backward(seed);
        f.check(scalar.grad(), {}, {5.});
        high.check(last.grad(), {3}, {4.,5.,6.});

        if (mixed)
        {
            scalar.zeroGrad();
            // 1.0004 rounds to 1 in the input dtype; reducing in Float32 first would give nonzero.
            const auto rounded = tensor({0.f,1.0004f,-1.f,0.f,0.f,0.f}, {6}, high.tracked);
            auto exact = f;
            exact.tolerance = 0.;
            const auto first = checkPrimitiveVjp(exact, output, scalar, rounded, {0.});
            high.check(grad(first, rounded), {6}, {0.,1.,1.,0.,0.,0.});
        }
    });
}


TEST_CASE("Autograd primitive - dtype conversion and unchanged dtype identity")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        const auto dtype = f.tracked.m_dtype;
        const auto other = dtype == DataType::kFloat32 ? DataType::kFloat16 : DataType::kFloat32;
        const FunctionalGradFixture converted{{true, other, f.tracked.m_device},
                                              {false, other, f.tracked.m_device},
                                              other == DataType::kFloat16 ? 1e-2 : 1e-5};
        const Tensor x{2.f, {}, f.tracked}, seed{3.f, {}, converted.tracked};
        const auto cast = x.to(other);
        converted.check(cast, 2.);
        CHECK(&cast.to(other).value() == &cast.value());
        const auto first = checkPrimitiveVjp(f, cast, x, seed, {3.});
        converted.check(grad(first, seed), 1.);
        CHECK(first.value().storage() != seed.value().storage());

        const auto integerPath = x.to(DataType::kInt32).to(dtype);
        for (bool record : {false, true})
        {
            CHECK_THROWS_WITH_AS(grad(integerPath, x, createGraph(record)), doctest::Contains("integer conversion"),
                                 std::runtime_error);
        }
    });
}


TEST_CASE("Autograd primitive - device round trips and same-device identity")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        PrimitiveTransferCPU cpu;
        auto host = f;
        auto peer = f;
        if (f.tracked.m_device->type() == DeviceType::kGPU_METAL)
            host.tracked.m_device = host.constant.m_device = &cpu;
        else
            peer.tracked.m_device = peer.constant.m_device = &cpu;
        REQUIRE(host.tracked.m_device->type() == DeviceType::kCPU);
        REQUIRE(host.tracked.m_device != peer.tracked.m_device);
        CHECK(peer.tracked.m_device->type() == f.tracked.m_device->type());
        auto x = tensor({1.f,2.f,3.f}, {3}, host.tracked);
        const auto moved = x.to(peer.tracked.m_device);
        peer.check(moved, {3}, {1.,2.,3.});
        CHECK(moved.value().storage() != x.value().storage());
        const auto synchronizations = cpu.m_synchronizations;
        CHECK(&moved.to(peer.tracked.m_device).value() == &moved.value());
        CHECK(&x.to(host.tracked.m_device).value() == &x.value());
        CHECK(cpu.m_synchronizations == synchronizations);

        const auto scaled = moved * 3.f;
        const auto returned = scaled.to(host.tracked.m_device);
        host.check(returned, {3}, {3.,6.,9.});
        const auto seed = tensor({2.f,4.f,8.f}, {3}, host.tracked);
        const auto first = checkPrimitiveVjp(host, returned, x, seed, {6.,12.,24.});
        host.check(grad(first, seed, onesLike(x)), {3}, {3.,3.,3.});
        scaled.retainGrad();
        const auto restored = checkPrimitiveVjp(peer, returned, scaled, seed, {2.,4.,8.});
        host.check(grad(restored, seed, onesLike(scaled)), {3}, {1.,1.,1.});
        x.zeroGrad();

        const auto peerSeed = tensor({1.f,2.f,3.f,4.f,5.f,6.f}, {6}, peer.tracked);
        const auto strided = (peerSeed*2.f).slice(0, 1, 6, 2);
        const auto stridedReverse = checkPrimitiveVjp(host, moved, x, strided, {4.,8.,12.});
        peer.check(grad(stridedReverse, peerSeed, onesLike(x)), {6}, {0.,2.,0.,2.,0.,2.});
    });
}


TEST_CASE("Autograd primitive - retained roots and dense independent view gradients")
{
    forFunctionalGradTypes([](const FunctionalGradFixture& f)
    {
        Tensor x{2.f, {}, f.tracked};
        const Tensor one{1.f, {}, f.tracked};
        auto square = x*x;
        square.requireGrad(false);
        f.check(grad(square, x, one), 0.);
        f.check(grad(square, x, one, createGraph(true)), 0.);
        square.backward(one);
        f.check(x.grad(), {}, {0.});
        square.retainGrad();
        for (int repetition = 0; repetition < 2; ++repetition)
        {
            f.check(grad(square, x, one), 4.);
            const auto recorded = grad(square, x, one, createGraph(true));
            f.check(recorded, 4.);
            f.check(grad(recorded, one), 4.);
            f.check(square.grad(), {}, {0.});
            square.backward(one);
            square.backward(one);
            f.check(x.grad(), {}, {8.});
            f.check(square.grad(), {}, {2.});
            x.zeroGrad();
            square.retainGrad();
            f.check(x.grad(), {}, {0.});
            f.check(square.grad(), {}, {0.});
        }

        const Tensor input{2.f, {6}, f.tracked};
        auto sliced = input.slice(0, 1, 6, 2);
        auto expanded = sliced.broadcastTo({2,3});
        sliced.retainGrad();
        expanded.retainGrad();
        const auto seed = tensor({1.f,-2.f,3.f,4.f,5.f,-6.f}, {2,3}, f.tracked);
        const auto check = [&](const auto& a, const auto& b, const auto& c)
        {
            f.check(a, {2,3}, {1.,-2.,3.,4.,5.,-6.});
            f.check(b, {3}, {5.,3.,-3.});
            f.check(c, {6}, {0.,5.,0.,3.,0.,-3.});
        };
        for (bool record : {false, true})
        {
            const auto first = grad(expanded, {expanded,sliced,input}, seed, createGraph(record));
            REQUIRE(first.size() == 3);
            check(first[0], first[1], first[2]);
        }
        expanded.backward(seed);
        check(expanded.grad(), sliced.grad(), input.grad());
        CHECK(expanded.grad().strides() == Stride{3,1});
        CHECK(sliced.grad().strides() == Stride{1});
        CHECK(expanded.grad().storageOffset() == 0);
        CHECK(sliced.grad().storageOffset() == 0);
        CHECK(expanded.value().storage() == input.value().storage());
        CHECK(sliced.value().storage() == input.value().storage());
        CHECK(expanded.grad().storage() != sliced.grad().storage());
        for (const auto* buffer : {&expanded.grad(), &sliced.grad()})
        {
            CHECK(buffer->storage()->size() == buffer->size() * Device::dataTypeSize(input.dataType()));
            CHECK(buffer->storage() != seed.value().storage());
            CHECK(buffer->storage() != input.value().storage());
            CHECK(buffer->storage() != input.grad().storage());
        }
        expanded.zeroGrad();
        f.check(expanded.grad(), {2,3}, {0.,0.,0.,0.,0.,0.});
        f.check(sliced.grad(), {3}, {5.,3.,-3.});
        f.check(input, {6}, {2.,2.,2.,2.,2.,2.});
        f.check(seed, {2,3}, {1.,-2.,3.,4.,5.,-6.});
    });
}
