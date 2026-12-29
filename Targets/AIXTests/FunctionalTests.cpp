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
// External includes
#include <doctest/doctest.h>
// System includes
#include <cstdint>
#include <fstream>

using namespace aix;

TEST_CASE("Model Forward Test - XOR")
{
    class XORModel : public aix::nn::Module
    {
    public:
        // Constructor
        XORModel(size_t numInputs, size_t numOutputs, size_t numSamples)
        {
            m_w1 = tensor({0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
                           0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20},
                          {numInputs, 10}, {.m_requireGrad = true});
            m_b1 = tensor({0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14,
                           0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08,
                           0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20},
                          {numSamples, 10}, {.m_requireGrad = true});

            m_w2 = tensor({0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10}, {10, 1},
                          {.m_requireGrad = true});
            m_b2 = tensor({0.01, 0.02, 0.03, 0.04}, {numSamples, numOutputs}, {.m_requireGrad = true});

            registerParameter("m_w1", m_w1);
            registerParameter("m_b1", m_b1);
            registerParameter("m_w2", m_w2);
            registerParameter("m_b2", m_b2);
        }

        // Forward
        Tensor forward(Tensor x) const final
        {
            x = tanh(matmul(x, m_w1) + m_b1);
            x = tanh(matmul(x, m_w2) + m_b2);
            return x;
        }

        Tensor m_w1, m_b1;
        Tensor m_w2, m_b2;
    };

    // For this test, the following values should not change since the data setup in the test model is static.
    constexpr int kNumSamples = 4;
    constexpr int kNumInputs = 2;
    constexpr int kNumTargets = 1;
    constexpr int kNumHLNodes = 10;

    // Create a model. Single hidden layer.
    XORModel tm(kNumInputs, kNumTargets, kNumSamples);

    // Example inputs and targets for demonstration purposes.
    auto inputs = tensor({0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0}, {kNumSamples, kNumInputs});

    auto targets = tensor({0.0, 1.0, 1.0, 0.0}, {kNumSamples, kNumTargets});

    auto predictions = tm.forward(inputs);

    predictions.backward(onesLike(predictions)); // ∂m/∂m = [1,1,1,1]  4x1 tensor

    // Check shapes
    CHECK(predictions.value().shape() == std::vector<size_t>{kNumSamples, kNumTargets});
    CHECK(tm.m_w1.grad().shape() == std::vector<size_t>{kNumInputs, kNumHLNodes});
    CHECK(tm.m_b1.grad().shape() == std::vector<size_t>{kNumSamples, kNumHLNodes});
    CHECK(tm.m_w2.grad().shape() == std::vector<size_t>{kNumHLNodes, kNumTargets});
    CHECK(tm.m_b2.grad().shape() == std::vector<size_t>{kNumSamples, kNumTargets});

    // Check values
    CheckVectorApproxValues(predictions, tensor({0.048378, 0.148142, 0.157907, 0.247461}, predictions.value().shape()));
    CheckVectorApproxValues(tm.m_w1.grad(),
                            tensor({0.0185491, 0.0367438, 0.0545242, 0.0718349, 0.0886248, 0.104848,  0.120463,
                                    0.135436,  0.149734,  0.163334,  0.0185196, 0.0366852, 0.0544368, 0.0717191,
                                    0.0884812, 0.104677,  0.120266,  0.135212,  0.149485,  0.163061},
                                   tm.m_w1.grad().shape())
                                .value());
    CheckVectorApproxValues(tm.m_b1.grad(),
                            tensor({0.0099756, 0.0199452, 0.0299029,  0.0398426,  0.0497585, 0.0596446, 0.0694951,
                                    0.0793041, 0.089066,  0.0987749,  0.00964104, 0.0191826, 0.0286031, 0.0378815,
                                    0.0469976, 0.0559322, 0.0646669,  0.0731846,  0.081469,  0.0895053, 0.00961158,
                                    0.019124,  0.0285157, 0.0377657,  0.046854,   0.0557612, 0.0644693, 0.0729609,
                                    0.0812201, 0.0892318, 0.00890803, 0.0175611,  0.0259211, 0.0339534, 0.0416272,
                                    0.0489158, 0.0557965, 0.0622511,  0.0682653,  0.0738288},
                                   tm.m_b1.grad().shape())
                                .value());
    CheckVectorApproxValues(tm.m_w2.grad(), tensor({0.455419, 0.530338, 0.604638, 0.678252, 0.751116, 0.82317, 0.894358,
                                                    0.964627, 1.03393, 1.10222},
                                                   tm.m_w2.grad().shape())
                                                .value());
    CheckVectorApproxValues(tm.m_b2.grad(),
                            tensor({0.99766, 0.978054, 0.975065, 0.938763}, tm.m_b2.grad().shape()).value());
    // Note: Results are consistent with those from PyTorch.
}

TEST_CASE("Model - NoGradGuard keeps trainable parameters trainable")
{
    class TinyLinearModel : public aix::nn::Module
    {
    public:
        TinyLinearModel()
        {
            m_w = aix::tensor({1.0f, 2.0f}, aix::Shape{2, 1}, {.m_requireGrad = true});
            m_b = aix::tensor({0.5f}, aix::Shape{1, 1}, {.m_requireGrad = true});

            registerParameter("m_w", m_w);
            registerParameter("m_b", m_b);
        }

        Tensor forward(Tensor x) const final
        {
            return aix::matmul(x, m_w) + m_b;
        }

        Tensor m_w;
        Tensor m_b;
    };

    TinyLinearModel model;
    auto input = aix::tensor({2.0f, 3.0f}, aix::Shape{1, 2});

    const size_t learnableParametersBefore = model.learnableParameters();
    CHECK(learnableParametersBefore == 3);

    model.m_w.zeroGrad();
    model.m_b.zeroGrad();

    aix::Tensor noGradOutput;
    {
        aix::NoGradGuard guard;
        noGradOutput = model.forward(input);

        CHECK(noGradOutput.value().shape() == aix::Shape{1, 1});
        CHECK(noGradOutput.isRequireGrad() == false);
        CheckVectorApproxValues(noGradOutput, aix::tensor({8.5f}, noGradOutput.value().shape()));

        CHECK(model.learnableParameters() == learnableParametersBefore);
        CheckVectorApproxValues(model.m_w.grad(), aix::tensor({0.0f, 0.0f}, model.m_w.grad().shape()).value());
        CheckVectorApproxValues(model.m_b.grad(), aix::tensor({0.0f}, model.m_b.grad().shape()).value());
    }

    auto trainOutput = model.forward(input);
    CHECK(trainOutput.isRequireGrad() == true);

    trainOutput.backward(aix::onesLike(trainOutput));

    CHECK(model.learnableParameters() == learnableParametersBefore);
    CHECK(model.m_w.isRequireGrad() == true);
    CHECK(model.m_b.isRequireGrad() == true);
    CheckVectorApproxValues(model.m_w.grad(), aix::tensor({2.0f, 3.0f}, model.m_w.grad().shape()).value());
    CheckVectorApproxValues(model.m_b.grad(), aix::tensor({1.0f}, model.m_b.grad().shape()).value());
}

TEST_CASE("Model - to(device) supports frozen parameters")
{
    class FrozenParameterModel : public aix::nn::Module
    {
    public:
        FrozenParameterModel()
        {
            m_trainable = aix::tensor({1.0f, 2.0f}, aix::Shape{2, 1}, {.m_requireGrad = true});
            m_frozen = aix::tensor({3.0f, 4.0f}, aix::Shape{2, 1}, {.m_requireGrad = false});

            registerParameter("m_trainable", m_trainable);
            registerParameter("m_frozen", m_frozen);
        }

        Tensor forward(Tensor x) const final
        {
            return aix::matmul(x, m_trainable + m_frozen);
        }

        Tensor m_trainable;
        Tensor m_frozen;
    };

    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    FrozenParameterModel model;

    CHECK(model.m_trainable.isRequireGrad() == true);
    CHECK(model.m_frozen.isRequireGrad() == false);

    model.to(device);
    device->synchronize();

    auto input = aix::tensor({1.0f, 1.0f}, aix::Shape{1, 2}, {.m_device = device.get()});
    auto output = model.forward(input);
    device->synchronize();

    CHECK(model.m_trainable.isRequireGrad() == true);
    CHECK(model.m_frozen.isRequireGrad() == false);
    CHECK(output.value().shape() == aix::Shape{1, 1});
    CheckVectorApproxValues(output, aix::tensor({10.0f}, output.value().shape(), {.m_device = device.get()}));
}

TEST_CASE("Model - to(dtype) supports frozen parameters")
{
    class FrozenParameterModel : public aix::nn::Module
    {
    public:
        FrozenParameterModel()
        {
            m_trainable = aix::tensor({1.0f, 2.0f}, aix::Shape{2, 1}, {.m_requireGrad = true});
            m_frozen = aix::tensor({3.0f, 4.0f}, aix::Shape{2, 1}, {.m_requireGrad = false});

            registerParameter("m_trainable", m_trainable);
            registerParameter("m_frozen", m_frozen);
        }

        Tensor forward(Tensor x) const final
        {
            return aix::matmul(x, m_trainable + m_frozen);
        }

        Tensor m_trainable;
        Tensor m_frozen;
    };

    FrozenParameterModel model;

    CHECK(model.m_trainable.isRequireGrad() == true);
    CHECK(model.m_frozen.isRequireGrad() == false);

    model.to(aix::DataType::kFloat64);

    CHECK(model.m_trainable.isRequireGrad() == true);
    CHECK(model.m_frozen.isRequireGrad() == false);
    CHECK(model.m_trainable.value().dataType() == aix::DataType::kFloat64);
    CHECK(model.m_frozen.value().dataType() == aix::DataType::kFloat64);
}

TEST_CASE("Model - learnableParameters ignores grad mode")
{
    class FrozenParameterModel : public aix::nn::Module
    {
    public:
        FrozenParameterModel()
        {
            m_trainable = aix::tensor({1.0f, 2.0f}, aix::Shape{2, 1}, {.m_requireGrad = true});
            m_bias = aix::tensor({0.5f}, aix::Shape{1, 1}, {.m_requireGrad = true});
            m_frozen = aix::tensor({3.0f, 4.0f}, aix::Shape{2, 1}, {.m_requireGrad = false});

            registerParameter("m_trainable", m_trainable);
            registerParameter("m_bias", m_bias);
            registerParameter("m_frozen", m_frozen);
        }

        Tensor forward(Tensor x) const final
        {
            return aix::matmul(x, m_trainable + m_frozen) + m_bias;
        }

        Tensor m_trainable;
        Tensor m_bias;
        Tensor m_frozen;
    };

    FrozenParameterModel model;
    const size_t learnableParametersBefore = model.learnableParameters();

    CHECK(learnableParametersBefore == 3);

    {
        aix::NoGradGuard guard;
        CHECK(model.learnableParameters() == learnableParametersBefore);
    }

    CHECK(model.learnableParameters() == learnableParametersBefore);
}

TEST_CASE("Model - NoGradGuard teacher student flow")
{
    class TeacherModel : public aix::nn::Module
    {
    public:
        TeacherModel()
        {
            m_w = aix::tensor(2.0f, {.m_requireGrad = true});
            registerParameter("m_w", m_w);
        }

        Tensor forward(Tensor x) const final
        {
            return x * m_w;
        }

        Tensor m_w;
    };

    class StudentModel : public aix::nn::Module
    {
    public:
        StudentModel()
        {
            m_w = aix::tensor(1.0f, {.m_requireGrad = true});
            registerParameter("m_w", m_w);
        }

        Tensor forward(Tensor x) const final
        {
            return x * m_w;
        }

        Tensor m_w;
    };

    TeacherModel teacher;
    StudentModel student;
    auto input = aix::tensor(3.0f);

    teacher.m_w.zeroGrad();
    student.m_w.zeroGrad();

    aix::Tensor teacherOutput;
    {
        aix::NoGradGuard guard;
        teacherOutput = teacher.forward(input);
    }

    auto studentOutput = student.forward(input);
    auto loss = (studentOutput - teacherOutput) * (studentOutput - teacherOutput);

    CHECK(teacherOutput.isRequireGrad() == false);

    loss.backward();

    CHECK(teacher.m_w.grad().item<float>() == doctest::Approx(0.0f));
    CHECK(student.m_w.grad().item<float>() != doctest::Approx(0.0f));
    CHECK(student.m_w.grad().item<float>() == doctest::Approx(-18.0f));
}

TEST_CASE("Model - Save/Load Test")
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);

        constexpr int kNumSamples = 4;
        constexpr int kNumInputs = 2;
        constexpr int kNumTargets = 1;
        std::string testModelFile = "model_save_load_test.pth" + std::to_string(i);

        aix::nn::Sequential model1;
        model1.add(aix::nn::Linear(kNumInputs, 1000));
        model1.add(aix::nn::Tanh());
        model1.add(aix::nn::Linear(1000, 500));
        model1.add(aix::nn::Tanh());
        model1.add(aix::nn::Linear(500, kNumTargets));
        model1.to(dtype);

        // Example inputs and targets for demonstration purposes.
        auto inputs = aix::tensor({0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0}, {kNumSamples, kNumInputs}).to(dtype);

        // Save test model1 parameters
        aix::nn::save(model1, testModelFile);

        // Verify that every serialized element count uses a fixed 64-bit field.
        {
            std::ifstream ifs(testModelFile, std::ios::binary);
            REQUIRE(ifs.is_open());
            const auto elementSize = static_cast<std::streamoff>(Device::dataTypeSize(dtype));
            for (const auto& [paramName, param] : model1.parameters())
            {
                uint64_t size = 0;
                ifs.read(reinterpret_cast<char*>(&size), sizeof(size));
                REQUIRE(ifs.good());
                CHECK(size == param.value().size());
                ifs.seekg(static_cast<std::streamoff>(param.value().size()) * elementSize, std::ios::cur);
                REQUIRE(ifs.good());
            }
            CHECK(ifs.peek() == std::char_traits<char>::eof());
        }

        aix::nn::Sequential model2;
        model2.add(new aix::nn::Linear(kNumInputs, 1000));
        model2.add(new aix::nn::Tanh());
        model2.add(new aix::nn::Linear(1000, 500));
        model2.add(new aix::nn::Tanh());
        model2.add(new aix::nn::Linear(500, kNumTargets));
        model2.to(dtype);

        // Load test model1 parameters into model2
        aix::nn::load(model2, testModelFile);

        auto predictions1 = model1.forward(inputs);
        auto predictions2 = model2.forward(inputs);

        CheckVectorApproxValues(predictions1, predictions2);

        // The test file will be deleted only if there is no error during CHECKs.
        std::filesystem::remove(testModelFile);
    }
}
