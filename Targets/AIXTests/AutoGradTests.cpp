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
#include <aixDevices.hpp>
// External includes
#include <doctest/doctest.h>
// System includes
#include <cmath>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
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
        [](std::span<const Tensor> inputs, const Tensor& output, const Tensor& seed)
        {
            auto grad = seed * (1.f - output * output);
            return std::vector<Tensor>{grad * inputs[1], (grad * inputs[0]).sum(), grad.sum()};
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
            [](auto inputs, const Tensor&, const Tensor& seed)
            {
                return std::vector<Tensor>{seed * inputs[1], inputs[1].isRequireGrad() ? seed * inputs[0] : Tensor{}};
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
            [&](std::span<const Tensor> inputs, const Tensor& output, const Tensor& gradOutput)
            {
                CHECK_FALSE(isGradEnabled());
                CHECK(inputs[0].value().storage() == inputStorage.lock());
                CHECK(inputs[0].value().storageOffset() == 1);
                CHECK(inputs[0].value().strides() == Stride{2});
                CHECK(output.value().storage() == outputStorage.lock());
                CHECK(gradOutput.value().storage() == seed.value().storage());
                CHECK(gradOutput.value().storageOffset() == 1);
                CHECK(gradOutput.value().strides() == Stride{2});
                return std::vector<Tensor>{output * gradOutput};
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
    auto fail = [](auto, const Tensor&, const Tensor&) -> std::vector<Tensor>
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
            [&](auto, const Tensor&, const Tensor&) { return gradients; });
        CHECK_THROWS_WITH_AS(result.backward(), doctest::Contains(message), std::invalid_argument);
        CHECK(x.grad().item<float>() == 0.f);
        CHECK(isGradEnabled());
    };
    auto valid = tensor(1.f);
    checkInvalid({valid}, "one gradient per input");
    checkInvalid({valid, {}}, "missing gradient for input 1");
    checkInvalid({valid, ones({1})}, "shape mismatch for input 1");
    checkInvalid({valid, valid.to(DataType::kFloat16)}, "data type mismatch for input 1");
    checkInvalid({valid, valid.to(other)}, "device mismatch for input 1");
    y.requireGrad(false);
    checkInvalid({valid, ones({1})}, "shape mismatch for input 1");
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
