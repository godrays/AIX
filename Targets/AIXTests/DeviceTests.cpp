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
#include <AIX/Devices/Fusion/Fuse.hpp>
#if defined(__APPLE__) && defined(__arm64__)
#include "Devices/Metal/DeviceMetal.hpp"
#include "Devices/Metal/Encoder.hpp"
#include "Devices/Metal/Cache.hpp"
#include <AIX/Devices/Metal/Kernel.hpp>
#endif
// External includes
#include <doctest/doctest.h>
// System includes
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <locale>
#include <random>

using namespace aix;

#define EPSILON 1e-5
#define EPSILON_F16 1e-2
#define EPSILON_MATMUL_F32_METAL 2e-4
//#define DEBUG_LOG

constexpr auto testSizes = std::to_array<size_t>({1,   2,   3,   4,   5,   6,   7,    8,    9,    10,   11,   12,  13,
                                                  14,  15,  16,  17,  31,  32,  33,   63,   64,   65,   127,  128, 129,
                                                  255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049});

constexpr std::array testDeviceTypes{aix::DeviceType::kGPU_METAL};

bool isIntegralDataType(aix::DataType dtype)
{
    return dtype == aix::DataType::kInt64 || dtype == aix::DataType::kInt32 || dtype == aix::DataType::kInt16 ||
           dtype == aix::DataType::kInt8 || dtype == aix::DataType::kUInt8;
}

bool verifyResults(const aix::TensorValue& tv1, const aix::TensorValue& tv2, float epsilon = EPSILON)
{
    if (tv1.dataType() != tv2.dataType())
    {
        throw std::invalid_argument("Tensor data types do no match for test result comparison.");
    }

    if (static_cast<size_t>(tv1.dataType()) >= aix::DataTypeCount)
    {
        throw std::invalid_argument("CheckVectorApproxValues does not support the new data type.");
    }

    if (tv1.size() != tv2.size())
    {
        std::cout << "Matrix element sizes does not match!" << std::endl;
    }

    if (tv1.dataType() == aix::DataType::kFloat64)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (std::abs(tv1.data<double>()[i] - tv2.data<double>()[i]) > epsilon)
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kFloat32)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (std::abs(tv1.data<float>()[i] - tv2.data<float>()[i]) > epsilon)
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kFloat16)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (std::abs(tv1.data<float16_t>()[i] - tv2.data<float16_t>()[i]) > epsilon)
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kBFloat16)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (std::abs(tv1.data<bfloat16_t>()[i] - tv2.data<bfloat16_t>()[i]) > epsilon)
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kInt64)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (tv1.data<int64_t>()[i] != tv2.data<int64_t>()[i])
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kInt32)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (tv1.data<int32_t>()[i] != tv2.data<int32_t>()[i])
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kInt16)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (tv1.data<int16_t>()[i] != tv2.data<int16_t>()[i])
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kInt8)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (tv1.data<int8_t>()[i] != tv2.data<int8_t>()[i])
            {
                return false;
            }
        }
    }
    else if (tv1.dataType() == aix::DataType::kUInt8)
    {
        for (size_t i = 0; i < tv1.size(); ++i)
        {
            if (tv1.data<uint8_t>()[i] != tv2.data<uint8_t>()[i])
            {
                return false;
            }
        }
    }

    return true;
}

static ssize_t randomInt(ssize_t min, ssize_t max)
{
    return std::uniform_int_distribution<ssize_t>{min, max}(randGen());
}

static bool randomBool()
{
    return std::bernoulli_distribution{}(randGen());
}

aix::Shape createRandomShape(ssize_t min, ssize_t max)
{
    std::uniform_int_distribution<size_t> distr_int(min, max);

    Shape shape;
    auto n = distr_int(randGen());
    for (size_t i = 0; i < n; i++)
    {
        shape.emplace_back(distr_int(randGen()));
    }

    return shape;
}

bool testAllocate(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto refBuf = refDevice.allocate(n, dtype);
        auto deviceBuf = testDevice->allocate(n, dtype);

        // DeviceRef should be able to allocate memory, and it should be accessible by CPU to read and write.
        for (size_t index = 0; index < n * Device::dataTypeSize(dtype); ++index)
        {
            static_cast<uint8_t*>(refBuf)[index] = 5;
            static_cast<uint8_t*>(deviceBuf)[index] = 5;
        }

        refDevice.deallocate(refBuf);
        testDevice->deallocate(deviceBuf);
    }

    return true;
}

bool testAdd(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = aix::randn({1, n}).to(dtype);
        auto array2 = aix::randn({1, n}).to(dtype);
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.add(array1.value().deviceParams(), array2.value().deviceParams(), refResult.deviceParams());
        testDevice->add(array1.value().deviceParams(), array2.value().deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1.value() << std::endl;
            std::cout << "Array2" << std::endl << array2.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

TEST_CASE("FuseEngine requires maxBufferSlots in config")
{
    aix::fuse::FuseCallbacks callbacks;
    callbacks.emitFused = [](const aix::fuse::FusedSubgraphDescriptor&) { return true; };
    callbacks.emitSingle = [](const aix::fuse::OpRecord&) {};
    callbacks.finishFlush = [] {};

    aix::fuse::FuseConfig invalidConfig;
    DOCTEST_CHECK_THROWS_AS(aix::fuse::FuseEngine(invalidConfig, callbacks), std::invalid_argument);

    aix::fuse::FuseConfig validConfig;
    validConfig.maxBufferSlots = 31;
    DOCTEST_CHECK_NOTHROW(aix::fuse::FuseEngine(validConfig, callbacks));
}

TEST_CASE("FuseEngine rejects records exceeding the operand capacity before planning")
{
    using namespace aix::fuse;
    FuseCallbacks callbacks;
    callbacks.emitFused = [](const FusedSubgraphDescriptor&) { return false; };
    callbacks.emitSingle = [](const OpRecord&) { FAIL("Invalid record reached fallback"); };
    callbacks.finishFlush = [] {};
    FuseEngine engine(FuseConfig{.maxBufferSlots = 31}, callbacks);
    OpRecord op(OpType::Where, DeviceTensorParams{});
    op.inputCount = 4;
    CHECK_THROWS_AS(engine.record(std::move(op)), std::invalid_argument);
    engine.flush();
}

TEST_CASE("FuseEngine emits non-contiguous fallback ops once when strided fusion is disabled")
{
    std::vector<aix::fuse::OpType> emittedOps;

    aix::fuse::FuseCallbacks callbacks;
    callbacks.emitFused = [](const aix::fuse::FusedSubgraphDescriptor&) { return true; };
    callbacks.emitSingle = [&](const aix::fuse::OpRecord& op) { emittedOps.push_back(op.type); };
    callbacks.finishFlush = [] {};

    aix::fuse::FuseConfig config;
    config.maxBufferSlots = 31;
    config.supportsStridedFusion = false;

    aix::fuse::FuseEngine engine(config, callbacks);

    std::array<float, 4> inputStorage{1.0f, 2.0f, 3.0f, 4.0f};
    std::array<float, 4> outputStorage{};

    DeviceTensorParams input;
    input.data = inputStorage.data();
    input.dtype = aix::DataType::kFloat32;
    input.isContiguous = false;
    input.shape = {2, 2};
    input.size = 4;
    input.strides = {1, 2};

    DeviceTensorParams output;
    output.data = outputStorage.data();
    output.dtype = aix::DataType::kFloat32;
    output.isContiguous = true;
    output.shape = {2, 2};
    output.size = 4;
    output.strides = {2, 1};

    engine.record(aix::fuse::OpType::Mul, input, input, output);
    engine.flush();

    CHECK(emittedOps == std::vector<aix::fuse::OpType>{aix::fuse::OpType::Mul});
}

TEST_CASE("FuseEngine replays a declined group with its fill before a transposed consumer")
{
    using namespace aix::fuse;
    DeviceRef device;
    const Shape shape{2, 2};
    TensorValue input({1.f, 2.f, 3.f, 4.f}, shape, &device);
    TensorValue scale(shape, &device), product(shape, &device), output(shape, &device);
    TensorValue stage(shape, &device), other(shape, &device);

    std::vector<size_t> attemptedGroups;
    std::vector<OpType> singles;
    FuseCallbacks callbacks;
    // This emitter accepts buffer-only kernels. The scale factor requires a scalar binding.
    callbacks.emitFused = [&](const FusedSubgraphDescriptor& desc)
    {
        attemptedGroups.push_back(desc.ops.size());
        return desc.scalarData.empty();
    };
    callbacks.emitSingle = [&](const OpRecord& op) { singles.push_back(op.type); };
    callbacks.finishFlush = [] {};
    FuseConfig config;
    config.maxBufferSlots = 31;
    config.diagnostics = true;
    FuseEngine engine(config, callbacks);

    const float factor = 2.f;
    engine.recordFill(&factor, DataType::kFloat32, scale.deviceParams());
    engine.record(OpType::Mul, input.deviceParams(), scale.deviceParams(), product.deviceParams());
    engine.record(OpType::Negate, product.transpose(0, 1).deviceParams(), output.deviceParams());
    // The independent group can still be emitted as one dispatch.
    engine.record(OpType::Tanh, input.deviceParams(), stage.deviceParams());
    engine.record(OpType::Exp, stage.deviceParams(), other.deviceParams());
    engine.flush();

    CHECK(attemptedGroups == std::vector<size_t>{1, 2});
    CHECK(singles == std::vector<OpType>{OpType::Fill, OpType::Mul, OpType::Negate});
    const auto& stats = engine.lastFlushDiagnostics();
    CHECK(stats.opsRecorded == 5);
    CHECK(stats.fusibleSubgraphs == 1);
    CHECK(stats.fusedOps == 2);
    CHECK(stats.fillsAbsorbed == 0);
    CHECK(stats.fallbackOps == 3);
    CHECK(stats.dispatchesSaved == 1);
}

TEST_CASE("FuseEngine resolves a third scalar once and restores it for a later single read")
{
    using namespace aix::fuse;
    DeviceRef device;
    const Shape shape{4};
    const TensorValue src(shape, &device), dst(shape, &device), scalar(Shape{}, &device);
    const TensorValue mask(shape, &device, DataType::kUInt8);
    std::vector<OpType> singles;
    std::vector<float> restored;
    std::vector<FusedSubgraphDescriptor> groups;
    FuseCallbacks callbacks;
    callbacks.emitFused = [&](const FusedSubgraphDescriptor& desc)
    {
        groups.push_back(desc);
        return true;
    };
    callbacks.emitSingle = [&](const OpRecord& op)
    {
        singles.push_back(op.type);
        if (op.type == OpType::Fill)
        {
            REQUIRE(op.scalarData.size() == sizeof(float));
            std::memcpy(&restored.emplace_back(), op.scalarData.data(), sizeof(float));
        }
    };
    callbacks.finishFlush = [] {};
    FuseConfig config;
    config.maxBufferSlots = 3; // One external input, one output, one scalar block.
    FuseEngine engine(config, callbacks);
    const float value = 4.f;
    const auto broadcast = scalar.broadcastTo(shape).deviceParams();
    engine.recordFill(&value, DataType::kFloat32, scalar.deviceParams());
    engine.record({CompareOp::kLess, src.deviceParams(), src.deviceParams(), mask.deviceParams()});
    engine.record({OpType::Where, mask.deviceParams(), src.deviceParams(), broadcast, dst.deviceParams()});
    engine.flush();
    REQUIRE(groups.size() == 1);
    REQUIRE(groups[0].ops.size() == 2);
    CHECK(groups[0].ops[1].inputs[0].index == 1);
    CHECK(groups[0].ops[1].inputs[2].scalarOffset == 0);
    CHECK(groups[0].scalarData.size() == sizeof(float));
    CHECK(singles.empty());

    engine.record({OpType::Where, mask.deviceParams(), src.deviceParams(), broadcast, dst.deviceParams()});
    engine.flush();
    engine.record({OpType::Where, mask.deviceParams(), src.deviceParams(), broadcast, dst.deviceParams()});
    engine.flush();
    CHECK(singles == std::vector<OpType>{OpType::Fill, OpType::Where, OpType::Where});
    engine.record(OpType::Negate, src.deviceParams(), dst.deviceParams());
    engine.record(OpType::Negate, dst.deviceParams(), src.deviceParams());
    engine.flush();
    CHECK(groups.size() == 1);
    CHECK(singles.size() == 5);

    // A new fill to the same allocation supersedes the previously restored scalar.
    const float replacement = -3.f;
    engine.recordFill(&replacement, DataType::kFloat32, scalar.deviceParams());
    engine.record({CompareOp::kLess, src.deviceParams(), src.deviceParams(), mask.deviceParams()});
    engine.record({OpType::Where, mask.deviceParams(), src.deviceParams(), broadcast, dst.deviceParams()});
    engine.flush();
    REQUIRE(groups.size() == 2);
    CHECK(singles.size() == 5);
    engine.record({OpType::Where, mask.deviceParams(), src.deviceParams(), broadcast, dst.deviceParams()});
    engine.flush();
    REQUIRE(singles.size() == 7);
    CHECK(singles[5] == OpType::Fill);
    CHECK(singles[6] == OpType::Where);
    CHECK(restored == std::vector<float>{value, replacement});
}

bool testSub(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && (dtype == DataType::kFloat64))
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = aix::randn({1, n}).to(dtype);
        auto array2 = aix::randn({1, n}).to(dtype);
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.add(array1.value().deviceParams(), array2.value().deviceParams(), refResult.deviceParams());
        testDevice->add(array1.value().deviceParams(), array2.value().deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1.value() << std::endl;
            std::cout << "Array2" << std::endl << array2.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testNeg(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = aix::randn({1, n}).to(dtype).value();
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.neg(array1.deviceParams(), refResult.deviceParams());
        testDevice->neg(array1.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1 << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testSqrt(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = [&]
        {
            if (isIntegralDataType(dtype))
            {
                auto noise = aix::randn({1, n});
                return (25.0f * (noise * noise)).to(dtype).value();
            }
            return (50 * aix::randn({1, n})).to(dtype).value();
        }();
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.sqrt(array1.deviceParams(), refResult.deviceParams());
        testDevice->sqrt(array1.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1 << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testSin(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = (50 * aix::randn({1, n})).to(dtype).value();
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.sin(array1.deviceParams(), refResult.deviceParams());
        testDevice->sin(array1.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1 << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testCos(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = (50 * aix::randn({1, n})).to(dtype).value();
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.cos(array1.deviceParams(), refResult.deviceParams());
        testDevice->cos(array1.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1 << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testTanh(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array = (50 * aix::randn({1, n})).to(dtype);
        auto refResult = array.tanh().value();
        auto deviceResult = array.to(*testDevice).tanh().value();
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testLog(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array = (11 + 10 * aix::randn({1, n})).to(dtype);
        auto refResult = array.log().value();
        auto deviceResult = array.to(*testDevice).log().value();
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testExp(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array = (1 + aix::randn({1, n})).to(dtype);
        auto refResult = array.exp().value();
        auto deviceResult = array.to(*testDevice).exp().value();
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testMax(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array = (1 + aix::randn({1, n})).to(dtype);
        auto refResult = array.max().value();
        auto deviceResult = array.to(*testDevice).max().value();
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult))
        {
            CAPTURE(testDevice->name());
            CAPTURE(n);
            CAPTURE(i);
            CAPTURE(refResult);
            CAPTURE(deviceResult);
            CHECK(verifyResults(refResult, deviceResult));
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testArgmax(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        auto array = (1 + aix::randn({1, n})).to(dtype);
        auto refResult = array.argmax().value();
        auto deviceResult = array.to(*testDevice).argmax().value();
        testDevice->synchronize();

        if (!verifyResults(refResult, deviceResult))
        {
            CAPTURE(n);
            CAPTURE(i);
            CHECK(refResult.item<int32_t>() == deviceResult.item<int32_t>());
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testArgmaxIndices(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        auto array = (1 + aix::randn({1, n})).to(dtype);
        auto refResult = array.value().argmaxIndices();
        auto deviceResult = array.to(testDevice).value().argmaxIndices();
        testDevice->synchronize();

        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testArgmaxWithDim(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        auto shape = createRandomShape(1, 6); // max element size 6^6 = 46,656
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const bool keepdim = randomBool();

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = array.argmax(dim, keepdim).value();
        auto deviceResult = array.to(*testDevice).argmax(dim, keepdim).value();
        testDevice->synchronize();

        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Dim: " << dim << ", keepdim: " << keepdim << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testArgmaxIndicesWithDim(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        auto shape = createRandomShape(1, 6); // max element size 6^6 = 46,656
        const auto dim = randomInt(0, std::ssize(shape) - 1);

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = array.value().argmaxIndices(dim);
        auto deviceResult = array.to(testDevice).value().argmaxIndices(dim);
        testDevice->synchronize();

        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Dim: " << dim << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

TEST_CASE("DeviceMetal Tests - Argmax keeps first max index across dtypes")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        if (dtype == DataType::kFloat64)
            continue;

        auto array = aix::tensor({1.0, 5.0, 2.0, 5.0, 4.0}, {1, 5}).to(dtype);
        auto expected = array.argmax().value();
        auto result = array.to(*device).argmax().value();
        device->synchronize();

        CHECK(result.dataType() == DataType::kInt32);
        CHECK(result.item<int32_t>() == expected.item<int32_t>());
        CHECK(result.item<int32_t>() == 1);
    }
}

TEST_CASE("DeviceMetal Tests - ArgmaxIndices keeps first max index across dtypes")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        if (dtype == DataType::kFloat64)
            continue;

        auto array = aix::tensor({1.0, 5.0, 2.0, 5.0, 4.0}, {1, 5}).to(dtype);
        auto expected = array.value().argmaxIndices();
        auto result = array.to(device.get()).value().argmaxIndices();
        device->synchronize();

        CHECK(result.dataType() == DataType::kInt32);
        CHECK(verifyResults(expected, result));
        CHECK(result.data<int32_t>()[1] == 1);
    }
}

TEST_CASE("DeviceMetal Tests - Argmax with dim keeps first max index across dtypes")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        if (dtype == DataType::kFloat64)
            continue;

        auto array = aix::tensor({1.0, 5.0, 5.0, 4.0, 4.0, 3.0}, {2, 3}).to(dtype);
        auto expected = array.argmax(1, false).value();
        auto result = array.to(*device).argmax(1, false).value();
        device->synchronize();

        CHECK(result.dataType() == DataType::kInt32);
        CHECK(verifyResults(expected, result));
        CHECK(result.data<int32_t>()[0] == 1);
        CHECK(result.data<int32_t>()[1] == 0);
    }
}

TEST_CASE("DeviceMetal Tests - ArgmaxIndices with dim keeps first max index across dtypes")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        if (dtype == DataType::kFloat64)
            continue;

        auto array = aix::tensor({1.0, 5.0, 5.0, 4.0, 4.0, 3.0}, {2, 3}).to(dtype);
        auto expected = array.value().argmaxIndices(1);
        auto result = array.to(device.get()).value().argmaxIndices(1);
        device->synchronize();

        CHECK(result.dataType() == DataType::kInt32);
        CHECK(verifyResults(expected, result));
        CHECK(result.data<int32_t>()[1] == 1);
        CHECK(result.data<int32_t>()[3] == 1);
        CHECK(result.data<int32_t>()[2] == 0);
        CHECK(result.data<int32_t>()[4] == 0);
    }
}

bool testMaxWithDim(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(1, 6); // max element size 6^6 = 46,656
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const bool keepdim = randomBool();

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = array.max(dim, keepdim).value();
        auto deviceResult = array.to(*testDevice).max(dim, keepdim).value();
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testSlice(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(2, 6);
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const auto dimSize = static_cast<ssize_t>(shape[dim]);
        const auto start = randomInt(0, dimSize - 1);
        const auto end = randomInt(start + 1, dimSize);
        const auto step = randomInt(1, dimSize);

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = array.slice(dim, start, end, step).value();
        auto deviceResult = array.to(*testDevice).slice(dim, start, end, step).value();
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testSliceSet(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(2, 6);
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const auto dimSize = static_cast<ssize_t>(shape[dim]);
        const auto start = randomInt(0, dimSize - 1);
        const auto end = randomInt(start + 1, dimSize);
        const auto step = randomInt(1, dimSize);

        Shape newShape = shape;
        newShape[dim] = (end - start + step - 1) / step; // This computes the size along the slicing dimension.

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto tensor = (1 + aix::randn(newShape)).to(dtype);
        auto refResult = array.value().sliceSet(tensor.value(), dim, start, end, step);
        auto deviceResult = array.to(*testDevice).value().sliceSet(tensor.value(), dim, start, end, step);
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testTril(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(2, 6);
        const auto rank = std::ssize(shape);
        const auto diagonal = randomInt(-rank, rank - 1);

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = aix::tril(array.value(), diagonal);
        auto deviceResult = aix::tril(array.to(*testDevice).value(), diagonal);
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testTriu(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(2, 6);
        const auto rank = std::ssize(shape);
        const auto diagonal = randomInt(-rank, rank - 1);

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = aix::triu(array.value(), diagonal);
        auto deviceResult = aix::triu(array.to(*testDevice).value(), diagonal);
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testIndexSelect(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(1, 6);
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const auto shapeDimSize = static_cast<float>(shape[dim]);
        const auto indicesCount = randomInt(1, 10);
        auto indices = (((1.0 + aix::randn({static_cast<size_t>(indicesCount)})) * shapeDimSize / 2.0)
                            .to(aix::DataType::kInt32));

        auto array = (1 + aix::randn(shape)).to(dtype);
        auto refResult = array.value().indexSelect(dim, indices.value());
        auto deviceResult = array.value().to(testDevice).indexSelect(dim, indices.value().to(testDevice));
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array.value() << std::endl;
            std::cout << "Indices" << std::endl << indices.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testIndexAdd(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto shape = createRandomShape(1, 6);
        const auto dim = randomInt(0, std::ssize(shape) - 1);
        const auto shapeDimSize = static_cast<float>(shape[dim]);
        const auto indicesCount = randomInt(1, 10);
        auto indices = (((1.0 + aix::randn({static_cast<size_t>(indicesCount)})) * shapeDimSize / 2.0)
                            .to(aix::DataType::kInt32));
        auto newShape = shape;
        if (!newShape.empty())
        {
            newShape[dim] = !indices.shape().empty() ? indices.shape()[0] : 1;
        }
        auto sources = aix::Tensor(1.0, newShape, {.m_dtype = dtype}).value();
        auto array = (1 + aix::randn(shape)).to(dtype).value();
        auto refResult = array.indexAdd(dim, indices.value(), sources);
        auto deviceResult = array.to(testDevice).indexAdd(dim, indices.value().to(testDevice), sources.to(testDevice));
        testDevice->synchronize();

        // Compare results with the true/reference results.
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array" << std::endl << array << std::endl;
            std::cout << "Indices" << std::endl << indices.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testPow(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = [&]
        {
            if (isIntegralDataType(dtype))
            {
                auto noise = aix::randn({1, n});
                return (1.0f + 0.02f * (noise * noise)).to(dtype).value();
            }
            return (2 + 1 * aix::randn({1, n})).to(dtype).value();
        }();
        auto exp = [&]
        {
            if (isIntegralDataType(dtype))
            {
                auto noise = aix::randn({1, n});
                return (1.0f + 0.02f * (noise * noise)).to(dtype).value();
            }
            return (3 + 2 * aix::randn({1, n})).to(dtype).value(); // Random numbers in [1,5]
        }();
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.pow(array1.deviceParams(), exp.deviceParams(), refResult.deviceParams());
        testDevice->pow(array1.deviceParams(), exp.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult,
                           !(dtype == DataType::kFloat16 || dtype == DataType::kBFloat16) ? EPSILON * 10
                                                                                          : EPSILON_F16 * 100))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1 << std::endl;
            std::cout << "Exponents" << std::endl << exp << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testMul(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = aix::randn({1, n}).to(dtype);
        auto array2 = aix::randn({1, n}).to(dtype);
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.mul(array1.value().deviceParams(), array2.value().deviceParams(), refResult.deviceParams());
        testDevice->mul(array1.value().deviceParams(), array2.value().deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1.value() << std::endl;
            std::cout << "Array2" << std::endl << array2.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testDiv(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto array1 = (21 + 20 * aix::randn({1, n})).to(dtype);
        auto array2 = (21 + 20 * aix::randn({1, n})).to(dtype);
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        refDevice.div(array1.value().deviceParams(), array2.value().deviceParams(), refResult.deviceParams());
        testDevice->div(array1.value().deviceParams(), array2.value().deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult, dtype != DataType::kFloat16 ? EPSILON : EPSILON_F16 * 10))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Array1" << std::endl << array1.value() << std::endl;
            std::cout << "Array2" << std::endl << array2.value() << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

static double matmulFloat32ErrorBound(size_t count, double sumAbs)
{
    // gamma_K * sum(abs(a_k * b_k)) bounds full-precision Float32 dot products,
    // including separately rounded products/additions or fused multiply-adds.
    // Products of Float32 inputs are exact in FP64; account for reference summation too.
    const auto k = static_cast<double>(count);
    const double nu32 = k * (std::numeric_limits<float>::epsilon() / 2.0);
    const double nu64 = k * (std::numeric_limits<double>::epsilon() / 2.0);
    const double gamma32 = nu32 / (1.0 - nu32);
    const double gamma64 = nu64 / (1.0 - nu64);
    return (gamma32 + gamma64) * sumAbs / (1.0 - gamma64);
}

static bool matmulFloat32WithinBound(float actual, double expected, double bound)
{
    return std::isfinite(actual) && std::isfinite(expected) && std::isfinite(bound) && bound >= 0 &&
           std::abs(static_cast<double>(actual) - expected) <= bound;
}

static bool verifyMatMulFloat32(const TensorValue& a, const TensorValue& b, const TensorValue& refResult,
                                const TensorValue& deviceResult)
{
    // These test inputs/results are dense Ref tensors. Use the actual quantized inputs,
    // not Ref Float32 output, as the independent reference for both implementations.
    const size_t rows = a.shape()[0];
    const size_t inner = a.shape()[1];
    const size_t columns = b.shape()[1];
    for (size_t row = 0; row < rows; ++row)
    {
        for (size_t column = 0; column < columns; ++column)
        {
            double expected = 0;
            double sumAbs = 0;
            for (size_t k = 0; k < inner; ++k)
            {
                const double product = static_cast<double>(a.data<float>()[row * inner + k]) *
                                       static_cast<double>(b.data<float>()[k * columns + column]);
                expected += product;
                sumAbs += std::abs(product);
            }
            const double bound = matmulFloat32ErrorBound(inner, sumAbs);
            const size_t index = row * columns + column;
            const float refValue = refResult.data<float>()[index];
            const float deviceValue = deviceResult.data<float>()[index];
            if (!matmulFloat32WithinBound(refValue, expected, bound) ||
                !matmulFloat32WithinBound(deviceValue, expected, bound))
            {
                MESSAGE("MatMul Float32 error: row="
                        << row << ", column=" << column << ", FP64=" << expected << ", Ref=" << refValue
                        << ", target=" << deviceValue << ", Ref error=" << std::abs(refValue - expected)
                        << ", target error=" << std::abs(deviceValue - expected) << ", bound=" << bound);
                return false;
            }
        }
    }
    return true;
}

bool testMatMul(Device* testDevice, size_t n, size_t inner, size_t m)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL &&
            (dtype == DataType::kFloat64 || dtype == DataType::kFloat16 || dtype == DataType::kBFloat16))
            continue;

        aix::DeviceRef refDevice; // Reference device.

        auto matA = (11 + 10 * aix::randn({n, inner})).to(dtype).value();
        auto matB = (11 + 10 * aix::randn({inner, m})).to(dtype).value();
        auto refResult = aix::TensorValue({n, m}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({n, m}, testDevice).to(dtype);
        auto deviceA = matA.to(testDevice);
        auto deviceB = matB.to(testDevice);

        refDevice.matmul(matA.deviceParams(), matB.deviceParams(), refResult.deviceParams());
        testDevice->matmul(deviceA.deviceParams(), deviceB.deviceParams(), deviceResult.deviceParams());
        testDevice->synchronize();
        auto hostResult = deviceResult.to(&refDevice);

        const bool matches = dtype == DataType::kFloat32 ? verifyMatMulFloat32(matA, matB, refResult, hostResult)
                                                         : verifyResults(refResult, hostResult);
        if (!matches)
        {
            MESSAGE("MatMul mismatch: M=" << n << ", K=" << inner << ", N=" << m
                                          << ", data type=" << static_cast<size_t>(dtype));
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "MatA" << std::endl << matA << std::endl;
            std::cout << "MatB" << std::endl << matB << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

TEST_CASE("DeviceRef Tests - Copy clamps negative BFloat16 to UInt8")
{
    std::array<bfloat16_t, 4> source = {bfloat16_t{-1.0f}, bfloat16_t{0.0f}, bfloat16_t{42.0f}, bfloat16_t{300.0f}};
    std::array<uint8_t, 4> expected = {0, 0, 42, 255};

    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        aix::DeviceRef refDevice;
        auto refResult = aix::TensorValue({1, source.size()}, &refDevice).to(DataType::kUInt8);
        auto deviceResult = aix::TensorValue({1, source.size()}, device.get()).to(DataType::kUInt8);

        refDevice.copy(source.data(), DataType::kBFloat16, refResult.data(), DataType::kUInt8, source.size());
        device->copy(source.data(), DataType::kBFloat16, deviceResult.data(), DataType::kUInt8, source.size());
        device->synchronize();

        for (size_t i = 0; i < expected.size(); ++i)
        {
            CHECK(refResult.data<uint8_t>()[i] == expected[i]);
            CHECK(deviceResult.data<uint8_t>()[i] == expected[i]);
        }
    }
}

TEST_CASE("DeviceRef Tests - Fill clamps negative BFloat16 to UInt8")
{
    bfloat16_t scalar = -1.0f;

    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        aix::DeviceRef refDevice;
        auto refResult = aix::TensorValue({1, 4}, &refDevice).to(DataType::kUInt8);
        auto deviceResult = aix::TensorValue({1, 4}, device.get()).to(DataType::kUInt8);

        refDevice.fill(&scalar, DataType::kBFloat16, refResult.deviceParams());
        device->fill(&scalar, DataType::kBFloat16, deviceResult.deviceParams());
        device->synchronize();

        for (size_t i = 0; i < refResult.size(); ++i)
        {
            CHECK(refResult.data<uint8_t>()[i] == 0);
            CHECK(deviceResult.data<uint8_t>()[i] == 0);
        }
    }
}

bool testTranspose2D(Device* testDevice, size_t n, size_t m)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.

        size_t dim0 = 0;
        size_t dim1 = 1;
        auto tensor = aix::randn({n, m}).to(dtype).value();

        Shape newShape = tensor.shape();
        std::swap(newShape[dim0], newShape[dim1]);
        auto refResult = aix::TensorValue(newShape, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue(newShape, testDevice).to(dtype);

        refDevice.transpose(tensor.deviceParams(), refResult.deviceParams(), dim0, dim1);
        testDevice->transpose(tensor.deviceParams(), deviceResult.deviceParams(), dim0, dim1);
        testDevice->synchronize();

        // Compare true/ref result with gpu result
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Dim (" << dim0 << "," << dim1 << ")" << std::endl;
            std::cout << "Tensor" << std::endl << tensor << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testTranspose(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.
        ssize_t maxDim = 5;
        auto tensor = aix::randn(createRandomShape(1, maxDim)).to(dtype).value();

        std::uniform_int_distribution<size_t> distr_int(0, 1000);
        size_t dim0 = distr_int(randGen()) % tensor.shape().size();
        size_t dim1 = distr_int(randGen()) % tensor.shape().size();

        Shape newShape = tensor.shape();
        std::swap(newShape[dim0], newShape[dim1]);

        auto refResult = aix::TensorValue(newShape, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue(newShape, testDevice).to(dtype);

        refDevice.transpose(tensor.deviceParams(), refResult.deviceParams(), dim0, dim1);
        testDevice->transpose(tensor.deviceParams(), deviceResult.deviceParams(), dim0, dim1);
        testDevice->synchronize();

        // Compare true/ref result with gpu result
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Dim (" << dim0 << "," << dim1 << ")" << std::endl;
            std::cout << "Tensor" << std::endl << tensor << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testPermute(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.
        ssize_t maxDim = 6;
        auto tensor = aix::randn(createRandomShape(1, maxDim)).to(dtype);
        SIndex dims(tensor.shape().size());
        std::iota(dims.begin(), dims.end(), 0); // Initialize to [0, 1, 2, ...]

        for (size_t j = 0; j < dims.size(); ++j)
        {
            std::uniform_int_distribution<size_t> distr_int(0, 1000);
            size_t dim0 = distr_int(randGen()) % tensor.shape().size();
            size_t dim1 = distr_int(randGen()) % tensor.shape().size();
            std::swap(dims[dim0], dims[dim1]);
        }

        auto refResult = tensor.to(refDevice).permute(dims);
        auto deviceResult = tensor.to(testDevice).permute(dims);
        testDevice->synchronize();

        // Compare true/ref result with gpu result.
        if (!verifyResults(refResult.value(), deviceResult.value()))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Dims: ";
            for (auto val : dims)
                std::cout << val << ",";
            std::cout << "\n";
            std::cout << "Shape: ";
            for (auto val : deviceResult.shape())
                std::cout << val << ",";
            std::cout << "\n";
            std::cout << "Tensor" << std::endl << tensor << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

bool testCopy(Device* testDevice, size_t n)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        for (size_t j = 0; j < aix::DataTypeCount; ++j)
        {
            auto srcDType = static_cast<DataType>(i);
            auto dstDType = static_cast<DataType>(j);
            auto hasFloat64 = srcDType == DataType::kFloat64 || dstDType == DataType::kFloat64;
            auto hasFloat16 = srcDType == DataType::kFloat16 || dstDType == DataType::kFloat16;

            // Apple Metal Framework does not support kFloat64 data type.
            if (testDevice->type() == DeviceType::kGPU_METAL && hasFloat64)
                continue;

            aix::DeviceRef refDevice; // Reference device.
            auto src = aix::randn({1, n}).to(srcDType);
            auto refResult = aix::TensorValue({1, n}, &refDevice).to(dstDType);
            auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dstDType);

            refDevice.copy(src.value().data(), srcDType, refResult.data(), dstDType, n);
            testDevice->copy(src.value().data(), srcDType, deviceResult.data(), dstDType, n);
            testDevice->synchronize();

            // Compare results with the true/reference results
            if (!verifyResults(refResult, deviceResult, hasFloat16 ? EPSILON_F16 : EPSILON))
            {
#ifdef DEBUG_LOG
                std::cout << "----------------------" << std::endl;
                std::cout << "Source" << std::endl << src.value() << std::endl;
                std::cout << "Expected Result" << std::endl << refResult << std::endl;
                std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
                return false;
            }
        }
    }
    return true;
}

bool testFill(Device* testDevice, size_t n)
{
    std::uniform_real_distribution<float> distr(-1, 1);
    unsigned char unifiedScalarValue[sizeof(double)];

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        for (size_t j = 0; j < aix::DataTypeCount; ++j)
        {
            auto scalarDType = static_cast<DataType>(i);
            auto dstDType = static_cast<DataType>(j);
            auto hasFloat64 = scalarDType == DataType::kFloat64 || dstDType == DataType::kFloat64;

            // Apple Metal Framework does not support kFloat64 data type.
            if (testDevice->type() == DeviceType::kGPU_METAL && hasFloat64)
                continue;

            // Convert the scalar value to unifiedScalarValue. We need a float data without a fraction to eliminate
            // F16 and BF16 conversion issues.
            auto scalar = static_cast<float>(static_cast<int>(5 + 5 * distr(randGen())));
            memset(unifiedScalarValue, 0, sizeof(unifiedScalarValue));
            switch (scalarDType)
            {
                case DataType::kFloat64:
                    *reinterpret_cast<double*>(unifiedScalarValue) = static_cast<double>(scalar);
                    break;
                case DataType::kFloat32:
                    *reinterpret_cast<float*>(unifiedScalarValue) = scalar;
                    break;
                case DataType::kFloat16:
                    *reinterpret_cast<float16_t*>(unifiedScalarValue) = static_cast<float16_t>(scalar);
                    break;
                case DataType::kBFloat16:
                    *reinterpret_cast<bfloat16_t*>(unifiedScalarValue) = static_cast<bfloat16_t>(scalar);
                    break;
                case DataType::kInt64:
                    *reinterpret_cast<int64_t*>(unifiedScalarValue) = static_cast<int64_t>(scalar);
                    break;
                case DataType::kInt32:
                    *reinterpret_cast<int32_t*>(unifiedScalarValue) = static_cast<int32_t>(scalar);
                    break;
                case DataType::kInt16:
                    *reinterpret_cast<int16_t*>(unifiedScalarValue) = static_cast<int16_t>(scalar);
                    break;
                case DataType::kInt8:
                    *reinterpret_cast<int8_t*>(unifiedScalarValue) = static_cast<int8_t>(scalar);
                    break;
                case DataType::kUInt8:
                    *reinterpret_cast<uint8_t*>(unifiedScalarValue) = static_cast<uint8_t>(scalar);
                    break;
                default:
                    throw std::runtime_error("Data type is not supported in the fill test.");
                    break;
            }

            aix::DeviceRef refDevice; // Reference device.
            auto refResult = aix::TensorValue({1, n}, &refDevice).to(dstDType);
            auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dstDType);

            // We used unifiedScalarValue to pass a pointer to data to the fill method with its data type.
            refDevice.fill(&unifiedScalarValue, scalarDType, refResult.deviceParams());
            testDevice->fill(&unifiedScalarValue, scalarDType, deviceResult.deviceParams());
            testDevice->synchronize();

            // Compare results with the true/reference results
            if (!verifyResults(refResult, deviceResult))
            {
#ifdef DEBUG_LOG
                std::cout << "----------------------" << std::endl;
                std::cout << "Scalar: " << scalar << std::endl;
                std::cout << "Expected Result" << std::endl << refResult << std::endl;
                std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
                return false;
            }
        }
    }

    return true;
}

bool testFillMin(Device* testDevice, size_t n)
{
    for (size_t j = 0; j < aix::DataTypeCount; ++j)
    {
        auto dtype = static_cast<DataType>(j);

        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        aix::DeviceRef refDevice; // Reference device.
        auto refResult = aix::TensorValue({1, n}, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue({1, n}, testDevice).to(dtype);

        // We used unifiedScalarValue to pass a pointer to data to the fill method with its data type.
        refDevice.fillMin(refResult.deviceParams());
        testDevice->fillMin(deviceResult.deviceParams());
        testDevice->synchronize();

        // Compare results with the true/reference results
        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

static double reduceToErrorBound(DataType dtype, size_t count, double sumAbs, double expected)
{
    if (isIntegralDataType(dtype))
        return 0.0;

    // These accelerated-device tests allow Float32 accumulation for Float16/BFloat16,
    // not bitwise parity with another backend. gamma_n * sum(abs(x)) bounds
    // sequential or tree summation of these bounded binary-fraction inputs,
    // including cancellation and the initial destination. Their FP64 sums are exact.
    const double u = (dtype == DataType::kFloat64 ? std::numeric_limits<double>::epsilon()
                                                  : std::numeric_limits<float>::epsilon()) /
                     2.0;
    const double nu = static_cast<double>(count) * u;
    const double accumulationError = nu / (1.0 - nu) * sumAbs;
    if (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16)
    {
        const double outputU = dtype == DataType::kFloat16 ? 0x1p-11 : 0x1p-8;
        const double underflowError = dtype == DataType::kFloat16 ? 0x1p-25 : 0x1p-134;
        return accumulationError + outputU * (std::abs(expected) + accumulationError) + underflowError;
    }
    return accumulationError;
}

static void checkReduceTo(Device* testDevice, const TensorValue& src, const Shape& shape, float initialValue = 0.0f)
{
    REQUIRE(TensorValue::checkBroadcastTo(shape, src.shape()));
    Index axes;
    const size_t leading = src.shape().size() - shape.size();
    for (size_t i = 0; i < src.shape().size(); ++i)
    {
        if (i < leading || shape[i - leading] != src.shape()[i])
            axes.push_back(i);
    }
    aix::DeviceRef refDevice;
    const auto dtype = src.dataType();

    // Widen the already quantized inputs, not the original Float32 values.
    // A same-dtype Ref sum rounds on every addition and is not an accuracy
    // oracle for a backend using Float32 accumulation for Float16/BFloat16.
    auto referenceSrc = src.to(&refDevice).to(DataType::kFloat64);
    auto reference = TensorValue(initialValue, shape, &refDevice, DataType::kFloat64);
    auto magnitudes = referenceSrc;
    for (size_t i = 0; i < magnitudes.size(); ++i)
    {
        magnitudes.data<double>()[i] = std::abs(magnitudes.data<double>()[i]);
    }
    auto sumAbs = TensorValue(std::abs(initialValue), shape, &refDevice, DataType::kFloat64);
    reduceAxes(refDevice, referenceSrc.deviceParams(), reference.deviceParams(), axes, ReduceOp::kSum);
    reduceAxes(refDevice, magnitudes.deviceParams(), sumAbs.deviceParams(), axes, ReduceOp::kSum);

    auto actual = TensorValue(initialValue, shape, testDevice, dtype);
    auto deviceSrc = src.to(testDevice);
    reduceAxes(*testDevice, deviceSrc.deviceParams(), actual.deviceParams(), axes, ReduceOp::kSum);
    testDevice->synchronize();
    auto actual64 = actual.to(&refDevice).to(DataType::kFloat64);
    REQUIRE(actual64.shape() == reference.shape());

    const size_t count = src.size() / reference.size();
    CAPTURE(static_cast<size_t>(testDevice->type()));
    CAPTURE(static_cast<size_t>(dtype));
    CAPTURE(count);
    INFO("Source: " << src);
    for (size_t i = 0; i < reference.size(); ++i)
    {
        const double expected = reference.data<double>()[i];
        const double observed = actual64.data<double>()[i];
        const double tolerance = reduceToErrorBound(dtype, count, sumAbs.data<double>()[i], expected);
        CAPTURE(i);
        CAPTURE(expected);
        CAPTURE(observed);
        CAPTURE(tolerance);
        CHECK(std::isfinite(tolerance));
        CHECK(std::isfinite(observed));
        CHECK(std::abs(observed - expected) <= tolerance);
    }
}

void testReduceTo(Device* testDevice, uint32_t seed)
{
    // Local state makes each trial reproducible and independent of test order.
    aix::DeviceRef refDevice;
    std::mt19937 generator(seed);
    CAPTURE(seed);
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        Shape newShape(1 + generator() % 5);
        for (auto& dim : newShape)
            dim = 1 + generator() % 5;
        Shape shape = newShape;
        for (auto& dim : shape)
        {
            if (generator() % 2)
                dim = 1;
        }
        // Removing leading axes also produces a valid reduction, never a skipped trial.
        const auto leading = static_cast<Shape::difference_type>(generator() % shape.size());
        shape.erase(shape.begin(), shape.begin() + leading);

        const size_t size = std::accumulate(newShape.begin(), newShape.end(), size_t{1}, std::multiplies<>());
        std::vector<float> values(size);
        for (size_t j = 0; j < size; ++j)
        {
            // Use meaningful integer inputs without overflowing even Int8 sums.
            if (isIntegralDataType(dtype))
            {
                const size_t spacing = (size + 31) / 32;
                values[j] = j % spacing == 0 ? static_cast<float>(generator() % 4) : 0.0f;
            }
            else
            {
                values[j] = static_cast<float>(static_cast<int>(generator() >> 8u) - 8388608) / 8388608.0f;
            }
        }
        auto srcTensor = TensorValue(values.data(), size, DataType::kFloat32, newShape, &refDevice, dtype);
        checkReduceTo(testDevice, srcTensor, shape);
    }
}

bool testMaxTo(Device* testDevice)
{
    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        auto dtype = static_cast<DataType>(i);
        // Apple Metal Framework does not support kFloat64 data type.
        if (testDevice->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            continue;

        auto shape = createRandomShape(1, 5);
        auto newShape = createRandomShape(1, 5);
        if (!TensorValue::checkBroadcastTo(shape, newShape))
            return true;

        aix::DeviceRef refDevice;

        auto srcTensor = aix::randn(newShape).to(dtype).value();
        auto refResult = aix::TensorValue(shape, &refDevice).to(dtype);
        auto deviceResult = aix::TensorValue(shape, testDevice).to(dtype);

        refDevice.fillMin(refResult.deviceParams());
        testDevice->fillMin(deviceResult.deviceParams());
        Index axes;
        const size_t leading = newShape.size() - shape.size();
        for (size_t axis = 0; axis < newShape.size(); ++axis)
        {
            if (axis < leading || shape[axis - leading] != newShape[axis])
                axes.push_back(axis);
        }
        reduceAxes(refDevice, srcTensor.deviceParams(), refResult.deviceParams(), axes, ReduceOp::kMax);
        reduceAxes(*testDevice, srcTensor.deviceParams(), deviceResult.deviceParams(), axes, ReduceOp::kMax);
        testDevice->synchronize();

        if (!verifyResults(refResult, deviceResult))
        {
#ifdef DEBUG_LOG
            std::cout << "----------------------" << std::endl;
            std::cout << "Source" << std::endl << srcTensor << std::endl;
            std::cout << "Expected Result" << std::endl << refResult << std::endl;
            std::cout << "DeviceRef Result" << std::endl << deviceResult << std::endl;
#endif
            return false;
        }
    }

    return true;
}

TEST_CASE("Device matmul Float32 accepts valid rounding without accepting corrupt results")
{
    // Captured with manualSeed(0), trial 152, column 1 of a 1x7 * 7x7 product.
    const std::array<float, 7> a = {0x1.1e42d6p+4f, 0x1.1cf31ap+4f, 0x1.416becp+3f, 0x1.13d56cp+4f,
                                    0x1.cad76cp+3f, 0x1.ca9fd8p+3f, 0x1.128ab8p+4f};
    const std::array<float, 7> column = {0x1.ef62e8p+3f, 0x1.412d24p+4f, 0x1.470804p+4f, 0x1.4b0ee2p+4f,
                                         0x1.826088p+3f, 0x1.c55d7cp+2f, 0x1.f13798p+2f};
    double expected = 0;
    double sumAbs = 0;
    for (size_t k = 0; k < a.size(); ++k)
    {
        const double product = static_cast<double>(a[k]) * static_cast<double>(column[k]);
        expected += product;
        sumAbs += std::abs(product);
    }
    const double bound = matmulFloat32ErrorBound(a.size(), sumAbs);
    const float fused = 1604.44189453125f;
    const float separate = 1604.442138671875f;
    CHECK(std::abs(fused - separate) > EPSILON_MATMUL_F32_METAL);
    CHECK(matmulFloat32WithinBound(fused, expected, bound));
    CHECK(matmulFloat32WithinBound(separate, expected, bound));
    CHECK_FALSE(matmulFloat32WithinBound(static_cast<float>(expected + 0.01), expected, bound));
    CHECK_FALSE(matmulFloat32WithinBound(static_cast<float>(expected - a[0] * column[0]), expected, bound));
    CHECK_FALSE(matmulFloat32WithinBound(std::numeric_limits<float>::quiet_NaN(), expected, bound));
    CHECK_FALSE(matmulFloat32WithinBound(std::numeric_limits<float>::infinity(), expected, bound));
    CHECK(matmulFloat32WithinBound(0, 0, matmulFloat32ErrorBound(7, 8)));
    CHECK_FALSE(matmulFloat32WithinBound(1, 0, matmulFloat32ErrorBound(7, 8)));

    aix::DeviceRef refDevice;
    const std::array<float, 7> scales = {1, -1, 2, -2, 0.5f, -0.5f, 0};
    std::array<float, 49> b;
    for (size_t k = 0; k < a.size(); ++k)
    {
        for (size_t j = 0; j < scales.size(); ++j)
            b[k * scales.size() + j] = column[k] * scales[j];
    }
    TensorValue refA(a.data(), a.size(), DataType::kFloat32, {1, 7}, &refDevice);
    TensorValue refB(b.data(), b.size(), DataType::kFloat32, {7, 7}, &refDevice);
    auto refResult = refA.matmul(refB);
    CHECK(verifyMatMulFloat32(refA, refB, refResult, refResult));
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;
        auto deviceA = refA.to(device.get());
        auto deviceB = refB.to(device.get());
        auto actual = deviceA.matmul(deviceB);
        device->synchronize();
        auto hostResult = actual.to(&refDevice);
        CHECK(verifyMatMulFloat32(refA, refB, refResult, hostResult));
    }
}

TEST_CASE("DeviceMetal single-row matmul preserves short reduction accuracy")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    // Exact inputs captured from the randomized MatMul failure. SIMD reassociation
    // changed this seven-term dot product by two float32 ULPs (above the absolute tolerance).
    const std::array<float, 7> a = {0x1.32f94p+4f,  0x1.08d0ap+0f,  0x1.0e0d3p+4f, 0x1.3eea96p+4f,
                                    0x1.e99304p+3f, 0x1.8826cap+3f, 0x1.048a8cp+2f};
    const std::array<float, 7> column = {0x1.79e4a2p+3f, 0x1.0b7d5ap+3f, 0x1.ffab52p+3f, 0x1.349754p+3f,
                                         0x1.0d287p+3f,  0x1.21d56cp+4f, 0x1.845fbp+3f};
    for (size_t k : {1, 3, 7, 15, 31, 32})
    {
        CAPTURE(k);
        std::vector<float> input(k);
        for (size_t i = 0; i < k; ++i)
        {
            input[i] = a[i % a.size()];
        }
        for (size_t n : {1, 4, 7, 8})
        {
            CAPTURE(n);
            std::vector<float> b(k * n);
            for (size_t i = 0; i < k; ++i)
            {
                std::fill_n(b.data() + i * n, n, column[i % column.size()]);
            }
            TensorValue refA(input.data(), input.size(), DataType::kFloat32, {1, k}, &refDevice);
            TensorValue refB(b.data(), b.size(), DataType::kFloat32, {k, n}, &refDevice);
            auto metalA = refA.to(device.get());
            auto metalB = refB.to(device.get());
            auto expected = refA.matmul(refB);
            auto actual = metalA.matmul(metalB);
            device->synchronize();
            for (size_t j = 0; j < n; ++j)
            {
                CHECK(std::abs(actual.data<float>()[j] - expected.data<float>()[j]) <= EPSILON_MATMUL_F32_METAL);
            }
        }
    }
}

TEST_CASE("DeviceMetal single-row matmul float32 layout and reduction boundaries")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    const std::pair<size_t, size_t> dimensions[] = {{1, 1},     {3, 3},     {7, 4},     {31, 5},    {32, 15},
                                                    {33, 16},   {63, 17},   {64, 31},   {65, 32},   {127, 33},
                                                    {128, 128}, {129, 129}, {768, 768}, {3072, 768}};
    for (const auto& [k, n] : dimensions)
    {
        for (size_t layout = 0; layout < 5; ++layout)
        {
            CAPTURE(k);
            CAPTURE(n);
            CAPTURE(layout);
            const size_t columns = layout == 0
                                       ? n
                                       : (layout == 1 ? k : (layout == 2 ? n + 4 : (layout == 3 ? n + 1 : 2 * n + 2)));
            const size_t rows = layout == 1 ? n : k;
            std::vector<float> a(2 * k + 1);
            std::vector<float> b(rows * columns);
            for (size_t i = 0; i < a.size(); ++i)
            {
                a[i] = static_cast<float>(static_cast<int>((i * 7) % 29) - 14) / 17.0f;
            }
            for (size_t i = 0; i < b.size(); ++i)
            {
                b[i] = static_cast<float>(static_cast<int>((i * 13) % 47) - 23) / 31.0f;
            }

            auto makeInputs = [&](aix::Device* target)
            {
                TensorValue input(a.data(), a.size(), DataType::kFloat32, {1, a.size()}, target);
                TensorValue weights(b.data(), b.size(), DataType::kFloat32, {rows, columns}, target);
                auto inputView = layout < 2 ? input.slice(1, 0, k) : input.slice(1, 1, 2 * k + 1, 2);
                auto weightView = [&]
                {
                    if (layout == 1)
                        return weights.transpose(0, 1);
                    if (layout == 2)
                        return weights.slice(1, 4, n + 4);
                    if (layout == 3)
                        return weights.slice(1, 1, n + 1);
                    if (layout == 4)
                        return weights.slice(1, 1, 2 * n + 1, 2);
                    return weights.slice(1, 0, n);
                }();
                return std::pair{std::move(inputView), std::move(weightView)};
            };

            auto [refInput, refWeights] = makeInputs(&refDevice);
            auto [metalInput, metalWeights] = makeInputs(device.get());
            auto expected = refInput.matmul(refWeights);
            auto actual = metalInput.matmul(metalWeights);
            device->synchronize();
            for (size_t i = 0; i < n; ++i)
            {
                CHECK(actual.data<float>()[i] ==
                      doctest::Approx(expected.data<float>()[i]).epsilon(EPSILON_MATMUL_F32_METAL).scale(1.0));
            }
        }
    }
}

TEST_CASE("DeviceMetal single-row matmul projection and attention dispatch boundaries")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    const std::pair<size_t, size_t> dimensions[] = {{31, 64},    {32, 64},    {33, 32},    {36, 5},     {36, 33},
                                                    {63, 64},    {64, 3},     {64, 4},     {64, 7},     {64, 31},
                                                    {64, 33},    {64, 107},   {64, 108},   {65, 64},    {68, 511},
                                                    {68, 512},   {96, 64},    {108, 64},   {127, 64},   {128, 64},
                                                    {129, 64},   {63, 512},   {64, 512},   {768, 511},  {768, 512},
                                                    {768, 513},  {768, 768},  {768, 2048}, {768, 2112}, {768, 2304},
                                                    {768, 3072}, {3072, 768}, {768, 50257}};
    for (const auto& [k, n] : dimensions)
    {
        for (size_t layout = 0; layout < 4; ++layout)
        {
            // Offset unit-stride vectors exercise the fast paths; stepped vectors
            // and doubly strided matrices must remain on the general M1 kernel.
            const bool transposed = layout == 1;
            const ssize_t step = layout == 2 ? 2 : 1;
            const size_t rows = transposed ? n : k;
            const size_t columns = (transposed ? k : (layout == 3 ? 2 * n : n)) + 3;
            CAPTURE(k);
            CAPTURE(n);
            CAPTURE(layout);
            std::vector<float> a(k * step + 1);
            std::vector<float> b(rows * columns);
            for (size_t i = 0; i < a.size(); ++i)
            {
                a[i] = static_cast<float>(static_cast<int>((i * 17) % 67) - 33) / 131.0f;
            }
            for (size_t i = 0; i < b.size(); ++i)
            {
                b[i] = static_cast<float>(static_cast<int>((i * 29) % 97) - 48) / 193.0f;
            }
            auto makeInputs = [&](aix::Device* target)
            {
                TensorValue input(a.data(), a.size(), DataType::kFloat32, {1, a.size()}, target);
                TensorValue weights(b.data(), b.size(), DataType::kFloat32, {rows, columns}, target);
                auto inputView = input.slice(1, 1, k * step + 1, step);
                auto weightView = transposed ? weights.slice(1, 1, k + 1).transpose(0, 1)
                                             : weights.slice(1, 1, (layout == 3 ? 2 * n : n) + 1, layout == 3 ? 2 : 1);
                return std::pair{std::move(inputView), std::move(weightView)};
            };
            auto [refInput, refWeights] = makeInputs(&refDevice);
            auto [metalInput, metalWeights] = makeInputs(device.get());
            auto expected = refInput.matmul(refWeights);
            auto actual = metalInput.matmul(metalWeights);
            device->synchronize();
            for (size_t i = 0; i < n; ++i)
            {
                CHECK(std::abs(actual.data<float>()[i] - expected.data<float>()[i]) <= EPSILON_MATMUL_F32_METAL);
            }
        }
    }
}

TEST_CASE("DeviceMetal wide single-row matmul preserves the reduction order across projection widths")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    // The same columns use the wide kernel at 2048 and the regular kernel at 2112.
    constexpr size_t k = 96;
    constexpr size_t n = 2048;
    constexpr size_t stride = n + 64;
    std::vector<float> a(k);
    std::vector<float> b(k * stride);
    for (size_t i = 0; i < a.size(); ++i)
    {
        a[i] = static_cast<float>(static_cast<int>((i * 17) % 67) - 33) / 131.0f;
    }
    for (size_t i = 0; i < b.size(); ++i)
    {
        b[i] = static_cast<float>(static_cast<int>((i * 29) % 97) - 48) / 193.0f;
    }

    TensorValue input(a.data(), a.size(), DataType::kFloat32, {1, k}, device.get());
    TensorValue weights(b.data(), b.size(), DataType::kFloat32, {k, stride}, device.get());
    auto regular = input.matmul(weights);
    auto wide = input.matmul(weights.slice(1, 1, n + 1));
    device->synchronize();
    for (size_t i = 0; i < n; ++i)
    {
        CHECK(std::bit_cast<uint32_t>(wide.data<float>()[i]) == std::bit_cast<uint32_t>(regular.data<float>()[i + 1]));
    }
}

TEST_CASE("DeviceMetal queued matmul dependencies survive batch boundaries and temporary retirement")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    std::vector<float> identity(size_t{64} * 64, 0.0f);
    for (size_t i = 0; i < 64; ++i)
    {
        identity[i * 64 + i] = 1.0f;
    }
    TensorValue weights(identity.data(), identity.size(), DataType::kFloat32, {64, 64}, device.get());
    TensorValue value(1.0f, {1, 64}, device.get());
    TensorValue increment(0.25f, {1, 64}, device.get());
    std::vector<TensorValue> saved;
    std::vector<float> expected;
    for (size_t i = 0; i < 256; ++i)
    {
        value = value.matmul(weights) + increment;
        if (i % 17 == 0)
        {
            saved.push_back(value.matmul(weights));
            expected.push_back(1.0f + static_cast<float>(i + 1) * 0.25f);
        }
    }
    device->synchronize();
    // Repeat across an explicit completion boundary using the same device/fence.
    value = value.matmul(weights) + increment;
    device->synchronize();
    for (size_t i = 0; i < 64; ++i)
    {
        CHECK(value.data<float>()[i] == 65.25f);
        for (size_t j = 0; j < saved.size(); ++j)
        {
            CHECK(saved[j].data<float>()[i] == expected[j]);
        }
    }
}

#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("DeviceMetal custom kernel preserves view offsets, constants and queued dependencies")
{
    auto gpu = createDevice(DeviceType::kGPU_METAL);
    if (!gpu)
        return;
    const metal::Kernel kernel{"combine", R"metal(
        #include <metal_stdlib>
        using namespace metal;
        struct Params { uint stride; float bias; };
        kernel void combine(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                            device float* sum [[buffer(2)]], device float* diff [[buffer(3)]],
                            constant Params& p [[buffer(4)]], uint i [[thread_position_in_grid]])
        {
            uint j = i * p.stride;
            sum[i] = a[j] + b[j] + p.bias;
            diff[i] = a[j] - b[j];
        }
    )metal"};
    struct Params
    {
        uint32_t stride;
        float bias;
    };
    auto opt = device(gpu);
    auto x = tensor({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3}, opt);
    std::array outputs{zeros({2}, opt), zeros({2}, opt)};
    const std::array views{x.slice(1, 1, 2), x.slice(1, 2, 3)};
    CHECK_THROWS_AS(kernel.dispatch(views, outputs, 3u, {2}, {1}), std::invalid_argument);
    std::array aliases{outputs[0], outputs[0]};
    CHECK_THROWS_AS(kernel.dispatch(views, aliases, Params{3, 0}, {2}, {1}), std::invalid_argument);
    std::vector<Tensor> results;
    for (int i = 0; i < 128; ++i)
    {
        auto packed = (x + 1.f) * 2.f + 1.f;
        std::array inputs{packed.slice(1, 1, 2), packed.slice(1, 2, 3)};
        kernel.dispatch(inputs, outputs, Params{3, static_cast<float>(i)}, {2}, {1});
        results.push_back(outputs[0] + outputs[1] * 2.f);
    }
    gpu->synchronize();
    for (size_t i = 0; i < results.size(); ++i)
    {
        CHECK(results[i].value().data<float>()[0] == 12.f + i);
        CHECK(results[i].value().data<float>()[1] == 24.f + i);
    }
}

TEST_CASE("DeviceMetal custom kernel validates bindings and recovers from compilation errors")
{
    auto gpu = createDevice(DeviceType::kGPU_METAL);
    if (!gpu)
        return;
    const std::string source = R"metal(
        #include <metal_stdlib>
        using namespace metal;
        kernel void transform(device const float* x [[buffer(0)]], device float* y [[buffer(1)]])
        {
            y[0] = x[0] + 1;
        }
    )metal";
    const metal::Kernel kernel{"transform", source};
    CHECK_THROWS_AS(metal::capabilities(defaultDevice), std::invalid_argument);
    CHECK_THROWS_AS(kernel.capabilities(defaultDevice), std::invalid_argument);
    auto& backend = dynamic_cast<metal::DeviceMetal&>(*gpu);
    CHECK(backend.customPipelineCount() == 0);
    const KernelCapabilities limits = kernel.capabilities(*gpu);
    CHECK(limits.executionWidth > 0);
    CHECK(limits.maxThreadsPerGroup >= limits.executionWidth);
    CHECK(metal::capabilities(*gpu).maxThreadsPerThreadgroup.x > 0);
    CHECK(backend.customPipelineCount() == 1);
    auto x = ones({1}, device(gpu));
    auto y = zeros({1}, device(gpu));
    auto run = [&](const metal::Kernel& op, const Tensor& in, Tensor& out)
    { op.dispatch({&in, 1}, {&out, 1}, {1}, {1}); };
    CHECK_THROWS_AS(run(metal::Kernel("transform", "bad shader"), x, y), std::runtime_error);
    CHECK_THROWS_AS(run(metal::Kernel("missing", source), x, y), std::runtime_error);
    CHECK_THROWS_AS(run(kernel, {}, y), std::invalid_argument);
    CHECK_THROWS_AS(run(kernel, x, x), std::invalid_argument);
    auto partial = zeros({2}, device(gpu)).slice(0, 0, 1);
    CHECK_THROWS_AS(run(kernel, x, partial), std::invalid_argument);
    CHECK_THROWS_AS(run(kernel, ones({1}), y), std::invalid_argument);
    CHECK_THROWS_AS(kernel.dispatch({}, {&y, 1}, {1}, {1}), std::invalid_argument);
    std::array wrongAccess{x, y};
    CHECK_THROWS_AS(kernel.dispatch({}, wrongAccess, {1}, {1}), std::invalid_argument);
    CHECK_THROWS_AS(kernel.dispatch({&x, 1}, {&y, 1}, {1}, {0}), std::invalid_argument);
    CHECK_THROWS_AS(kernel.dispatch({&x, 1}, {&y, 1}, 1.f, {1}, {1}), std::invalid_argument);
    x.requireGrad(true);
    CHECK_THROWS_AS(run(kernel, x, y), std::invalid_argument);
    NoGradGuard guard;
    CHECK_THROWS_AS(run(kernel, y, x), std::invalid_argument);
    run(kernel, x, y);
    CHECK(backend.customPipelineCount() == 1);
    auto z = zeros({1}, device(gpu));
    auto variant = source;
    variant.replace(variant.find("+ 1"), 3, "+ 2");
    run(metal::Kernel("transform", variant), y, z);
    CHECK(backend.customPipelineCount() == 2);
    gpu->synchronize();
    CHECK(z.value().data<float>()[0] == 4.f);

    auto second = createDevice(DeviceType::kGPU_METAL);
    auto a = ones({1}, device(second));
    auto b = zeros({1}, device(second));
    CHECK_THROWS_AS(run(kernel, a, y), std::invalid_argument);
    run(kernel, a, b);
    second->synchronize();
    CHECK(b.value().data<float>()[0] == 2.f);
}

TEST_CASE("DeviceMetal concurrent encoder tracks RAW WAR WAW and distinct overlapping heap buffers")
{
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    auto queue = NS::TransferPtr(device->newCommandQueue());
    auto fence = NS::TransferPtr(device->newFence());
    auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setFastMathEnabled(false);
    NS::Error* error = nullptr;
    const char* source = R"(
        #include <metal_stdlib>
        using namespace metal;
        kernel void fillTest(device float* dst [[buffer(0)]], constant float& value [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) { dst[i] = value; }
        kernel void copyTest(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) { dst[i] = src[i]; }
        kernel void addTest(device float* dst [[buffer(0)]], constant float& value [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) { dst[i] += value; }
    )";
    auto library = NS::TransferPtr(device->newLibrary(NS::String::string(source, NS::UTF8StringEncoding), options.get(),
                                                      &error));
    REQUIRE(library);
    auto fillFunction = NS::TransferPtr(library->newFunction(NS::String::string("fillTest", NS::UTF8StringEncoding)));
    auto copyFunction = NS::TransferPtr(library->newFunction(NS::String::string("copyTest", NS::UTF8StringEncoding)));
    auto addFunction = NS::TransferPtr(library->newFunction(NS::String::string("addTest", NS::UTF8StringEncoding)));
    aix::metal::MetalComputeEncoder encoder;
    auto fill = NS::TransferPtr(encoder.createPipeline(device.get(), fillFunction.get(), &error));
    auto copy = NS::TransferPtr(encoder.createPipeline(device.get(), copyFunction.get(), &error));
    auto add = NS::TransferPtr(encoder.createPipeline(device.get(), addFunction.get(), &error));
    // A PSO without registered reflection exercises the serialized fallback.
    auto unknown = NS::TransferPtr(device->newComputePipelineState(copyFunction.get(), &error));
    REQUIRE(fill);
    REQUIRE(copy);
    REQUIRE(add);
    REQUIRE(unknown);

    auto desc = NS::TransferPtr(MTL::HeapDescriptor::alloc()->init());
    desc->setType(MTL::HeapTypePlacement);
    desc->setStorageMode(MTL::StorageModeShared);
    desc->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    desc->setSize(65536);
    auto heap = NS::TransferPtr(device->newHeap(desc.get()));
    REQUIRE(heap);
    auto a = NS::TransferPtr(heap->newBuffer(16384, MTL::ResourceStorageModeShared, 0));
    auto alias = NS::TransferPtr(heap->newBuffer(16384, MTL::ResourceStorageModeShared, 0));
    auto disjoint = NS::TransferPtr(heap->newBuffer(16384, MTL::ResourceStorageModeShared, 16384));
    auto saved = NS::TransferPtr(device->newBuffer(size_t{3} * 16384, MTL::ResourceStorageModeShared));
    auto privateBuffer = NS::TransferPtr(device->newBuffer(16384, MTL::ResourceStorageModePrivate));
    REQUIRE(a);
    REQUIRE(alias);
    REQUIRE(disjoint);
    REQUIRE(saved);
    REQUIRE(privateBuffer);
    REQUIRE(a.get() != alias.get());

    auto encodeFill = [&](MTL::Buffer* buffer, float value)
    {
        encoder.setComputePipelineState(fill.get());
        encoder.setBuffer(buffer, 0, 0);
        encoder.setBytes(&value, sizeof(value), 1);
        encoder.dispatchThreads({4096, 1, 1}, {128, 1, 1});
    };
    auto encodeCopy = [&](MTL::Buffer* src, MTL::Buffer* dst, size_t offset, bool fallback = false)
    {
        encoder.setComputePipelineState(fallback ? unknown.get() : copy.get());
        encoder.setBuffer(src, 0, 0);
        encoder.setBuffer(dst, offset, 1);
        encoder.dispatchThreads({4096, 1, 1}, {128, 1, 1});
    };
    for (size_t round = 0; round < 8; ++round)
    {
        // Repeated command boundaries retain the same fence and backing heap.
        auto command = queue->commandBuffer();
        encoder.reset(command->computeCommandEncoder(MTL::DispatchTypeConcurrent));
        if (round)
            encoder.waitForFence(fence.get());
        for (size_t i = 0; i < 64; ++i)
        {
            encodeFill(a.get(), 1.0f);
            encodeFill(disjoint.get(), 2.0f);        // Independent heap allocation.
            encodeCopy(alias.get(), saved.get(), 0); // RAW through a distinct alias.
            encodeFill(alias.get(), 7.0f);           // WAR: preserve the old read.
            encodeCopy(a.get(), saved.get(), 16384);
            encodeFill(a.get(), 9.0f); // WAW and WAR.
            encoder.setComputePipelineState(add.get());
            encoder.setBuffer(alias.get(), 0, 0);
            const float increment = 1.0f;
            encoder.setBytes(&increment, sizeof(increment), 1);
            encoder.dispatchThreads({4096, 1, 1}, {128, 1, 1});
            encodeCopy(a.get(), privateBuffer.get(), 0); // Unsupported memory fallback.
            encodeCopy(privateBuffer.get(), saved.get(), 32768, true);
        }
        encoder.updateFence(fence.get());
        encoder.endEncoding();
        command->commit();
        command->waitUntilCompleted();
        REQUIRE(command->status() == MTL::CommandBufferStatusCompleted);
        auto values = static_cast<float*>(saved->contents());
        for (size_t i = 0; i < 4096; ++i)
        {
            CHECK(values[i] == 1.0f);
            CHECK(values[4096 + i] == 7.0f);
            CHECK(values[8192 + i] == 10.0f);
            CHECK(static_cast<float*>(disjoint->contents())[i] == 2.0f);
        }
    }
}
#endif

TEST_CASE("DeviceMetal concurrent fused views reductions copies and pending destruction")
{
    for (size_t pass = 0; pass < 4; ++pass)
    {
        auto device = createDevice(DeviceType::kGPU_METAL);
        if (!device)
            return;
        TensorValue storage(1.0f, {16, 64}, device.get());
        TensorValue increment(0.25f, {16, 64}, device.get());
        std::vector<TensorValue> branches;
        for (size_t i = 0; i < 96; ++i)
        {
            auto left = storage.slice(1, 0, 32);
            auto right = storage.slice(1, 32, 64);
            auto sum = (left + right).sum();
            branches.push_back(sum);
            // An in-place write follows reads from both aliases and a reduction.
            storage += increment;
            auto copied = storage.contiguous();
            auto row = copied.slice(0, 0, 1);
            storage.sliceSet(row, 0, 15, 16, 1, true);
            if (i % 23 == 0)
                device->synchronize();
        }
        device->synchronize();
        for (size_t i = 0; i < branches.size(); ++i)
        {
            CHECK(branches[i].item<float>() == 1024.0f * (1.0f + i * 0.25f));
        }
        // Destruction must finish pending fused work and submitted work, including
        // temporary buffers retired while later batches reuse the allocator.
        branches.clear();
        for (size_t i = 0; i < 96; ++i)
        {
            storage = storage + increment;
        }
        std::array<float, size_t{64} * 64> identity{};
        for (size_t i = 0; i < 64; ++i)
            identity[i * 64 + i] = 1.0f;
        TensorValue weights(identity.data(), identity.size(), DataType::kFloat32, {64, 64}, device.get());
        storage = storage.matmul(weights); // Leave an actual dispatch pending at destruction.
    }
}

TEST_CASE("DeviceMetal concurrent slice ranges preserve disjoint and overlapping view writes")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    for (size_t round = 0; round < 16; ++round)
    {
        TensorValue storage(-1.0f, {1, 80}, device.get());
        auto view = storage.slice(1, 8, 72);
        for (size_t head = 0; head < 4; ++head)
        {
            TensorValue values(static_cast<float>(head + 1), {1, 16}, device.get());
            view.sliceSet(values, 1, head * 16, (head + 1) * 16, 1, true);
        }
        auto before = view.sum();
        TensorValue replacement(9.0f, {1, 16}, device.get());
        view.sliceSet(replacement, 1, 12, 28, 1, true);
        auto after = view.sum();
        device->synchronize();
        CHECK(before.item<float>() == 160.0f);
        CHECK(after.item<float>() == 276.0f);
        for (size_t i = 0; i < 80; ++i)
        {
            float expected = -1.0f;
            if (i >= 8 && i < 72)
            {
                const size_t head = (i - 8) / 16;
                expected = static_cast<float>(head + 1);
            }
            if (i >= 20 && i < 36)
                expected = 9.0f;
            CHECK(storage.data<float>()[i] == expected);
        }
        auto stepped = storage.slice(1, 0, 80, 2);
        TensorValue sevens(7.0f, {1, 20}, device.get());
        stepped.sliceSet(sevens, 1, 0, 20, 1, true);
        device->synchronize();
        for (size_t i = 0; i < 40; i += 2)
            CHECK(storage.data<float>()[i] == 7.0f);
    }
}

static void forSelectionDevices(auto test)
{
    SUBCASE("Ref")
    {
        DeviceRef ref;
        test(&ref);
    }
#if defined(__APPLE__) && defined(__arm64__)
    SUBCASE("Metal")
    {
        metal::DeviceMetal gpu;
        test(&gpu);
    }
#endif
}

TEST_CASE("Device - comparison masks for every dtype, broadcasts, layouts and partial writes")
{
    forSelectionDevices([](Device* d)
    {
        for (size_t t = 0; t < DataTypeCount; ++t)
        {
            CAPTURE(t);
            const auto dtype = static_cast<DataType>(t);
            if (d->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            {
                const TensorValue unsupported(Shape{2}, d, dtype);
                CHECK_THROWS_AS(static_cast<void>(unsupported == unsupported), std::invalid_argument);
                continue;
            }
            const TensorValue base({9.f, 1.f, 2.f, 9.f, 3.f, 0.f, 9.f, 2.f, 4.f}, {3, 3}, d, dtype);
            const auto x = base.slice(1, 1, 3).transpose(0, 1);
            const TensorValue y({2.f, 3.f}, {2, 1}, d, dtype);
            const std::array masks{x == y, x != y, x<y, x <= y, x> y, x >= y};
            TensorValue guards(73.f, {2, 7}, d, DataType::kUInt8);
            const auto dst = guards.slice(1, 1, 7, 2);
            d->compare(x.deviceParams(), y.broadcastTo(x.shape()).deviceParams(), dst.deviceParams(), CompareOp::kLess);
            d->synchronize();
            constexpr int inputs[]{1, 3, 2, 2, 0, 4};
            for (const auto& mask : masks)
            {
                REQUIRE(mask.shape() == Shape{2, 3});
                REQUIRE(mask.dataType() == DataType::kUInt8);
                CHECK(mask.device() == d);
                CHECK(mask.storage() != base.storage());
            }
            for (size_t i = 0; i < 6; ++i)
            {
                const int a = inputs[i], b = i < 3 ? 2 : 3;
                const bool expected[]{a == b, a != b, a<b, a <= b, a> b, a >= b};
                for (size_t op = 0; op < masks.size(); ++op)
                {
                    CAPTURE(op);
                    CHECK(masks[op].data<uint8_t>()[i] == static_cast<uint8_t>(expected[op]));
                }
                CHECK(guards.data<uint8_t>()[i / 3 * 7 + 2 * (i % 3) + 1] == static_cast<uint8_t>(a < b));
            }
            for (size_t i = 0; i < guards.size(); ++i)
                if ((i % 7) % 2 == 0)
                    CHECK(guards.data<uint8_t>()[i] == 73);
        }
    });
}

TEST_CASE("Device - typed fill preserves Int64 values in constructors and strided views")
{
    forSelectionDevices([](Device* d)
    {
        constexpr int64_t n = (uint64_t{1} << 54u) + 1;
        const auto options = device(d).dtype(DataType::kInt64);
        const auto scalar = tensor(n, options);
        const Tensor values(n, {5}, options);
        values.value().slice(0, 1, 5, 2).fill(-n);
        const TensorValue existing(Shape{}, d, DataType::kInt64);
        existing.fill(n);
        d->synchronize();

        CHECK(scalar.value().item<int64_t>() == n);
        CHECK(existing.item<int64_t>() == n);
        for (size_t i = 0; i < 5; ++i)
            CHECK(values.value().data<int64_t>()[i] == (i % 2 ? -n : n));
    });
}

TEST_CASE("Device - rank-zero tensors preserve integer precision and broadcast with singletons")
{
    forSelectionDevices([](Device* d)
    {
        const TensorValue scalar(int64_t{16777217}, d, DataType::kInt32);
        const TensorValue singleton({1}, d, DataType::kInt32);
        singleton.fill(0);
        const auto mask = scalar == 16777217;
        const auto selected = where(mask, scalar, singleton);
        const auto empty = where(mask, scalar, TensorValue({0}, d, DataType::kInt32));
        const auto mixed = where(mask, uint8_t{255}, int8_t{-1});
        d->synchronize();

        CHECK(scalar.shape().empty());
        CHECK(scalar.size() == 1);
        CHECK(scalar.item<int32_t>() == 16777217);
        CHECK(mask.item<uint8_t>() == 1);
        REQUIRE(selected.shape() == Shape{1});
        CHECK(selected.data<int32_t>()[0] == 16777217);
        CHECK(empty.shape() == Shape{0});
        CHECK(empty.size() == 0);
        REQUIRE(mixed.dataType() == DataType::kInt16);
        CHECK(mixed.item<int16_t>() == 255);
    });
}

TEST_CASE("Device - comparison scalar precision, IEEE predicates and invalid descriptors")
{
    forSelectionDevices([](Device* d)
    {
        constexpr int64_t n = (uint64_t{1} << 54u) + 1;
        const int64_t values[]{n - 1, n, n + 1, INT64_MIN, INT64_MAX};
        const Tensor x(values, 5, DataType::kInt64, {5}, device(d).dtype(DataType::kInt64).requireGrad(true));
        const std::array masks{x == n, x != n, x<n, x <= n, x> n, x >= n, n == x, n != x, n<x, n <= x, n> x, n >= x};
        const auto lo = x == INT64_MIN;
        const auto hi = INT64_MAX == x;
        d->synchronize();
        for (size_t i = 0; i < 5; ++i)
        {
            const auto a = values[i];
            const bool expected[]{a == n, a != n, a<n, a <= n, a> n, a >= n, n == a, n != a, n<a, n <= a, n> a, n >= a};
            for (size_t op = 0; op < masks.size(); ++op)
            {
                CAPTURE(op);
                REQUIRE(masks[op].dataType() == DataType::kUInt8);
                CHECK_FALSE(masks[op].isRequireGrad());
                CHECK(detail::GradAccess::node(masks[op])->m_inputs.empty());
                CHECK(masks[op].value().data<uint8_t>()[i] == static_cast<uint8_t>(expected[op]));
            }
            CHECK(lo.value().data<uint8_t>()[i] == (i == 3));
            CHECK(hi.value().data<uint8_t>()[i] == (i == 4));
        }

        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        for (auto dtype : {DataType::kFloat64, DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            if (d->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(static_cast<int>(dtype));
            const float data[]{nan, -inf, -0.f, 0.f, inf};
            const TensorValue a(data, 5, DataType::kFloat32, {5}, d, dtype);
            const std::array tests{a == a, a != a, a < 0, a <= 0, 0 < a, 0 <= a};
            d->synchronize();
            for (size_t i = 0; i < 5; ++i)
            {
                const auto v = data[i];
                const bool expected[]{!std::isnan(v), std::isnan(v), v < 0, v <= 0, 0 < v, 0 <= v};
                for (size_t op = 0; op < tests.size(); ++op)
                    CHECK(tests[op].data<uint8_t>()[i] == static_cast<uint8_t>(expected[op]));
            }
        }
        const auto input = x.value().deviceParams();
        const auto output = hi.value().deviceParams();
        CHECK_THROWS_AS(d->compare(input, input, input, CompareOp::kLess), std::invalid_argument);
        CHECK_THROWS_AS(d->compare(input, output, output, CompareOp::kLess), std::invalid_argument);
        CHECK_THROWS_AS(d->compare(input, input, output, static_cast<CompareOp>(99)), std::invalid_argument);
        const auto a = tensor({-2.f, 2.f}, {2, 1}, device(d).dtype(DataType::kInt16));
        const auto b = tensor({1.f, 2.f, 3.f}, {1, 3}, device(d).dtype(DataType::kUInt8));
        const auto promoted = a < b;
        REQUIRE(promoted.shape() == Shape{2, 3});
        d->synchronize();
        constexpr uint8_t expected[]{1, 1, 1, 0, 0, 1};
        for (size_t i = 0; i < 6; ++i)
            CHECK(promoted.value().data<uint8_t>()[i] == expected[i]);
        const auto empty = a == Tensor(Shape{0, 2, 1}, device(d));
        CHECK(empty.shape() == Shape{0, 2, 1});
        DeviceRef other;
        CHECK_THROWS_AS(static_cast<void>(a == ones({2}, device(&other))), std::invalid_argument);
        CHECK_THROWS_AS(static_cast<void>(a > ones({3, 1}, device(d))), std::invalid_argument);
    });
}

TEST_CASE("Device - where honors the layout of every operand for all dtypes")
{
    forSelectionDevices([](Device* d)
    {
        const TensorValue flags({7.f, 0.f, 2.f, 255.f, 7.f, 2.f, 0.f, 0.f, 7.f, 0.f, 255.f, 2.f}, {3, 4}, d,
                                DataType::kUInt8);
        const auto condition = flags.slice(1, 1, 4).transpose(0, 1);
        for (size_t t = 0; t < DataTypeCount; ++t)
        {
            CAPTURE(t);
            const auto dtype = static_cast<DataType>(t);
            if (d->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            {
                const TensorValue unsupported(Shape{3, 3}, d, dtype);
                CHECK_THROWS_AS(where(condition, unsupported, unsupported), std::invalid_argument);
                continue;
            }
            const TensorValue base({10.f, 1.f, 2.f, 3.f, 10.f, 4.f, 5.f, 6.f, 10.f, 7.f, 8.f, 9.f}, {3, 4}, d, dtype);
            const auto x = base.slice(1, 1, 4);
            const auto y = x.transpose(0, 1);
            const auto result = where(condition, x, y);
            CHECK(result.storage() != x.storage());
            CHECK(result.storage() != condition.storage());
            CHECK(result.dataType() == dtype);
            CHECK(result.device() == d);
            REQUIRE(result.shape() == Shape{3, 3});
            TensorValue guards(73.f, {3, 7}, d, dtype);
            const auto dst = guards.slice(1, 1, 7, 2);
            d->where(condition.deviceParams(), x.deviceParams(), y.deviceParams(), dst.deviceParams());
            const auto values = result.to(DataType::kFloat32);
            const auto written = guards.to(DataType::kFloat32);
            d->synchronize();
            constexpr float expected[]{1.f, 2.f, 7.f, 4.f, 5.f, 6.f, 7.f, 6.f, 9.f};
            for (size_t i = 0; i < 9; ++i)
                CHECK(values.data<float>()[i] == expected[i]);
            for (size_t i = 0; i < guards.size(); ++i)
            {
                const size_t col = i % 7;
                const float wanted = col % 2 ? expected[i / 7 * 3 + col / 2] : 73.f;
                CHECK(written.data<float>()[i] == wanted);
            }
        }
    });
}

TEST_CASE("Device - where selects exact scalars and nonfinite values and rejects invalid operands")
{
    forSelectionDevices([](Device* d)
    {
        const TensorValue condition({0.f, 2.f, 0.f, 255.f, 1.f, 0.f, 1.f}, {7}, d, DataType::kUInt8);
        const auto exact = where(condition, INT64_MIN, INT64_MAX);
        REQUIRE(exact.dataType() == DataType::kInt64);
        d->synchronize();
        for (size_t i = 0; i < 7; ++i)
            CHECK(exact.data<int64_t>()[i] == (condition.data<uint8_t>()[i] ? INT64_MIN : INT64_MAX));
        for (auto dtype : {DataType::kFloat64, DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            if (d->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            const float nan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();
            const TensorValue a({nan, 4.f, inf, -0.f, -inf, 1.f, nan}, {7}, d, dtype);
            const TensorValue b({3.f, inf, -0.f, nan, 2.f, inf, 2.f}, {7}, d, dtype);
            const auto selected = where(condition, a, b).to(DataType::kFloat32);
            d->synchronize();
            const auto* v = selected.data<float>();
            CHECK(v[0] == 3.f);
            CHECK(v[1] == 4.f);
            CHECK(v[2] == 0.f);
            CHECK(std::signbit(v[2]));
            CHECK(v[3] == 0.f);
            CHECK(std::signbit(v[3]));
            CHECK(v[4] == -inf);
            CHECK(v[5] == inf);
            CHECK(std::isnan(v[6]));
        }
        const TensorValue x(1.f, {7}, d);
        const auto p = x.deviceParams();
        const auto m = condition.deviceParams();
        CHECK_THROWS_AS(d->where(p, p, p, p), std::invalid_argument);
        CHECK_THROWS_AS(d->where(m, p, m, p), std::invalid_argument);
        CHECK_THROWS_AS(where(x, condition, 1), std::invalid_argument);
        CHECK_THROWS_AS(where(condition, x, TensorValue(Shape{3}, d)), std::invalid_argument);
        DeviceRef other;
        CHECK_THROWS_AS(where(condition, x, TensorValue(Shape{7}, &other)), std::invalid_argument);
        const auto empty = where(condition, TensorValue(Shape{2, 0, 7}, d), x);
        CHECK(empty.shape() == Shape{2, 0, 7});
        CHECK(empty.size() == 0);
    });
}

TEST_CASE("Device - triangular operations preserve all dtypes, special values and logical indices")
{
    forSelectionDevices([](Device* d)
    {
        constexpr ssize_t diagonals[]{std::numeric_limits<ssize_t>::lowest(), -4, -1, 0, 1, 2, 4,
                                      std::numeric_limits<ssize_t>::max()};
        for (size_t t = 0; t < DataTypeCount; ++t)
        {
            CAPTURE(t);
            const auto dtype = static_cast<DataType>(t);
            if (d->type() == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
            {
                const TensorValue x(Shape{2, 3}, d, dtype);
                CHECK_THROWS_AS(aix::triu(x), std::invalid_argument);
                CHECK_THROWS_AS(aix::tril(x), std::invalid_argument);
                d->synchronize();
                continue;
            }
            const float inf = std::numeric_limits<float>::infinity();
            const bool fp = !isIntegralDataType(dtype);
            const TensorValue base({9.f, fp ? -0.f : 1.f, 9.f, fp ? inf : 2.f, 9.f, fp ? -inf : 3.f, 9.f,
                                    fp ? std::numeric_limits<float>::quiet_NaN() : 4.f, 9.f, 5.f, 9.f, 6.f},
                                   {3, 4}, d, dtype);
            const auto view = base.slice(1, 1, 4, 2).transpose(0, 1).broadcastTo({2, 2, 2, 3});
            const size_t bytes = Device::dataTypeSize(dtype);
            const uint8_t zero[sizeof(double)]{};
            for (const auto k : diagonals)
            {
                CAPTURE(k);
                for (bool upper : {false, true})
                {
                    CAPTURE(upper);
                    const auto out = upper ? aix::triu(view, k) : aix::tril(view, k);
                    REQUIRE(out.shape() == view.shape());
                    REQUIRE(out.dataType() == dtype);
                    CHECK(out.device() == d);
                    CHECK(out.storage() != base.storage());
                    d->synchronize();
                    for (ssize_t i = 0; i < std::ssize(out); ++i)
                    {
                        const ssize_t column = i % 3, row = i / 3 % 2;
                        const bool keep = upper ? column - row >= k : column - row <= k;
                        const auto* source = base.data<uint8_t>() + (4 * column + 2 * row + 1) * bytes;
                        CHECK(std::memcmp(out.data<uint8_t>() + i * bytes, keep ? source : zero, bytes) == 0);
                    }
                }
            }
        }
    });
}

TEST_CASE("Device - triangular selection preserves exact Int64 values and leaves the input unchanged")
{
    forSelectionDevices([](Device* d)
    {
        constexpr int64_t n = (uint64_t{1} << 54u) + 1;
        constexpr int64_t data[]{INT64_MIN, n, INT64_MAX, -n, n + 1, -1};
        const TensorValue x(data, 6, DataType::kInt64, {2, 3}, d, DataType::kInt64);
        const auto upper = aix::triu(x, 1);
        const auto lower = aix::tril(x);
        d->synchronize();
        constexpr int64_t above[]{0, n, INT64_MAX, 0, 0, -1};
        constexpr int64_t below[]{INT64_MIN, 0, 0, -n, n + 1, 0};
        CHECK(std::memcmp(upper.data(), above, sizeof(above)) == 0);
        CHECK(std::memcmp(lower.data(), below, sizeof(below)) == 0);
        CHECK(std::memcmp(x.data(), data, sizeof(data)) == 0);
    });
}

TEST_CASE("Device - iota is exact at both limits and respects destination strides")
{
    forSelectionDevices([](Device* d)
    {
        const auto empty = detail::iota(0, INT64_MAX, d);
        CHECK(empty.shape() == Shape{0});
        CHECK(empty.storage());
        d->iota(empty.deviceParams(), INT64_MAX);
        const auto last = detail::iota(1, INT64_MAX, d);
        const auto first = detail::iota(3, INT64_MIN, d);
        const auto near = detail::iota(3, INT64_MAX - 2, d);
        const auto middle = detail::iota(5, -2, d);
        CHECK(middle.device() == d);
        REQUIRE(middle.dataType() == DataType::kInt64);
        REQUIRE(middle.shape() == Shape{5});
        TensorValue base(99.f, {2, 7}, d, DataType::kInt64);
        const auto dst = base.slice(1, 1, 7, 2).transpose(0, 1);
        d->iota(dst.deviceParams(), -3);
        d->synchronize();
        REQUIRE(last.shape() == Shape{1});
        CHECK(last.data<int64_t>()[0] == INT64_MAX);
        for (int64_t i = 0; i < 3; ++i)
        {
            CHECK(first.data<int64_t>()[i] == INT64_MIN + i);
            CHECK(near.data<int64_t>()[i] == INT64_MAX - 2 + i);
        }
        for (int64_t i = 0; i < 5; ++i)
            CHECK(middle.data<int64_t>()[i] == i - 2);
        constexpr int64_t expected[]{99, -3, 99, -1, 99, 1, 99, 99, -2, 99, 0, 99, 2, 99};
        for (size_t i = 0; i < base.size(); ++i)
            CHECK(base.data<int64_t>()[i] == expected[i]);

        CHECK_THROWS_AS(detail::iota(2, INT64_MAX, d), std::overflow_error);
        CHECK_THROWS_AS(detail::iota(SIZE_MAX, INT64_MIN, d), std::overflow_error);
        CHECK_THROWS_AS(d->iota(near.deviceParams(), INT64_MAX - 1), std::overflow_error);
        CHECK_THROWS_AS(d->iota(TensorValue(Shape{2}, d).deviceParams(), 0), std::invalid_argument);
    });
}

TEST_CASE("Device - binary and fill writes respect destination offsets and strides")
{
    DeviceRef reference;
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        CAPTURE(device->name());
        TensorValue a({6.0f, 8.0f}, {2}, device.get());
        TensorValue b({2.0f, 2.0f}, {2}, device.get());
        TensorValue base({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, {5}, device.get());
        auto dst = base.slice(0, 1, 5, 2).deviceParams();

        device->add(a.deviceParams(), b.deviceParams(), dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 8.0f, 3.0f, 10.0f, 5.0f}, {5}, &reference));
        device->sub(dst, b.deviceParams(), dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 6.0f, 3.0f, 8.0f, 5.0f}, {5}, &reference));
        device->mul(dst, b.deviceParams(), dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 12.0f, 3.0f, 16.0f, 5.0f}, {5}, &reference));
        device->div(dst, b.deviceParams(), dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 6.0f, 3.0f, 8.0f, 5.0f}, {5}, &reference));
        device->pow(dst, b.deviceParams(), dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 36.0f, 3.0f, 64.0f, 5.0f}, {5}, &reference));

        const int32_t value = 7;
        device->fill(&value, DataType::kInt32, dst);
        CheckVectorApproxValues(base, TensorValue({1.0f, 7.0f, 3.0f, 7.0f, 5.0f}, {5}, &reference));
        device->fillMin(dst);
        const float lowest = std::numeric_limits<float>::lowest();
        CheckVectorApproxValues(base, TensorValue({1.0f, lowest, 3.0f, lowest, 5.0f}, {5}, &reference));
    }
}

TEST_CASE("Device - zero-offset prefix writes preserve adjacent elements across queued operations")
{
    DeviceRef reference;
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        CAPTURE(device->name());
        TensorValue base({1.0f, 2.0f, 3.0f, 4.0f}, {4}, device.get());
        auto prefix = base.slice(0, 0, 2).deviceParams();
        device->add(prefix, prefix, prefix);
        CheckVectorApproxValues(base, TensorValue({2.0f, 4.0f, 3.0f, 4.0f}, {4}, &reference));

        const float value = 5.0f;
        device->fill(&value, DataType::kFloat32, prefix);
        device->mul(prefix, prefix, prefix);
        device->add(prefix, prefix, prefix);
        auto result = base + base;
        CheckVectorApproxValues(result, TensorValue({100.0f, 100.0f, 6.0f, 8.0f}, {4}, &reference));

        // Raw contiguous device descriptors can omit shape, strides and storage extent.
        DeviceTensorParams flat{.data = base.data(), .offset = 1, .size = 2};
        device->fill(&value, DataType::kFloat32, flat);
        device->add(flat, flat, flat);
        CheckVectorApproxValues(base, TensorValue({50.0f, 10.0f, 10.0f, 4.0f}, {4}, &reference));
    }
}

TEST_CASE("DeviceMetal binary indexing mixes an offset scalar with row broadcasts and a gapped destination")
{
    DeviceRef reference;
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;

    TensorValue values({1.0f, 2.0f}, {2, 1}, device.get());
    TensorValue scalars({9.0f, 10.0f}, {2}, device.get());
    TensorValue base({-1.0f, 0.0f, 0.0f, 0.0f, -2.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, device.get());
    auto dst = base.slice(1, 1, 4);
    auto rows = values.broadcastTo(dst.shape());
    auto scalar = scalars.select(0, 1).broadcastTo(dst.shape());

    device->add(rows.deviceParams(), scalar.deviceParams(), dst.deviceParams());
    CheckVectorApproxValues(base,
                            TensorValue({-1.0f, 11.0f, 11.0f, 11.0f, -2.0f, 12.0f, 12.0f, 12.0f}, {2, 4}, &reference));
}

TEST_CASE("DeviceMetal strided indexing preserves leading zero coordinates and broadcast offsets")
{
    aix::DeviceRef reference;
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    for (size_t layout = 0; layout < 3; ++layout)
    {
        const Shape shape = layout == 0 ? Shape{257} : (layout == 1 ? Shape{1, 257} : Shape{2, 3, 5, 7});
        const size_t count = layout < 2 ? 257 : 210;
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i)
            values[i] = static_cast<float>(static_cast<int>(i % 97) - 48) / 4.0f;
        auto evaluate = [&](Device* target)
        {
            TensorValue storage(values.data(), values.size(), DataType::kFloat32, shape, target);
            auto view = layout == 0
                            ? storage.slice(0, 1, 256, 3)
                            : (layout == 1 ? storage.slice(1, 1, 256, 3) : storage.slice(2, 1, 5, 2).transpose(1, 3));
            TensorValue scalar(2.0f, Shape{}, target);
            auto broadcast = scalar.broadcastTo(view.shape());
            auto divided = view / broadcast;
            target->synchronize(); // Exercise the ordinary strided kernel separately.
            auto fused = (divided + view) * broadcast - view;
            target->synchronize(); // Also exercise generated strided address calculation.
            return std::pair{std::move(divided), std::move(fused)};
        };
        auto expected = evaluate(&reference);
        auto actual = evaluate(device.get());
        for (size_t i = 0; i < actual.first.size(); ++i)
        {
            CHECK(actual.first.data<float>()[i] == expected.first.data<float>()[i]);
            CHECK(actual.second.data<float>()[i] == expected.second.data<float>()[i]);
        }
    }
}

#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("DeviceMetal concurrent no-work synchronization drains retired allocations")
{
    class InspectableDevice : public aix::metal::DeviceMetal
    {
    public:
        size_t pendingRetirements() const
        {
            return m_tempBuffers.size();
        }
        size_t mappedAllocations() const
        {
            return m_allocMap.size();
        }
        size_t cachedBytes() const
        {
            return m_bufferCache->size();
        }
    };

    auto device = std::make_unique<InspectableDevice>();
    for (size_t i = 0; i < 8; ++i)
    {
        {
            TensorValue value(2.0f, {4096}, device.get());
            device->synchronize();
            CHECK(value.data<float>()[0] == 2.0f);
        }
        // The tensor is retired after synchronize, with no new GPU dispatch.
        CHECK(device->pendingRetirements() > 0);
        device->synchronize();
        CHECK(device->pendingRetirements() == 0);
        CHECK(device->mappedAllocations() == 0);
        device->emptyCache();
        CHECK(device->cachedBytes() == 0);
    }
    // Also cover allocations that have never been bound to a command encoder.
    auto memory = device->allocate(4096);
    device->deallocate(memory);
    device->synchronize();
    CHECK(device->pendingRetirements() == 0);
    CHECK(device->mappedAllocations() == 0);
    device->emptyCache();
    CHECK(device->cachedBytes() == 0);
    // Driver/shader-validation caches are not owned allocations and can remain
    // in currentAllocatedSize after device teardown. Check our exact owners above.
    device.reset();
}
#endif

TEST_CASE("DeviceMetal small buffers reuse allocator-sized cache entries after completion")
{
    for (size_t size : {1, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097})
    {
        CAPTURE(size);
        auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
        if (!device)
            return;
        void* retired = nullptr;
        auto result = [&]
        {
            TensorValue input(4.0f, {size}, device.get());
            retired = input.data();
            return input.sqrt();
        }();

        // Pending work must retain its storage until command-buffer completion.
        TensorValue other(9.0f, {size}, device.get());
        CHECK(other.data() != retired);
        device->synchronize();

        // The completed input is the only freed buffer in this device's cache.
        TensorValue reused(16.0f, {size}, device.get());
        CHECK(reused.data() == retired);
        auto reusedResult = reused.sqrt();
        device->synchronize();
        for (size_t i = 0; i < size; ++i)
        {
            CHECK(result.data<float>()[i] == doctest::Approx(2.0f));
            CHECK(other.data<float>()[i] == doctest::Approx(9.0f));
            CHECK(reusedResult.data<float>()[i] == doctest::Approx(4.0f));
        }
    }
}

TEST_CASE("DeviceMetal stride add parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto refOther = TensorValue({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f}, {3, 2}, &refDevice);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);
    auto metalOther = TensorValue({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f}, {3, 2}, device.get());

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc + refOther;
    auto actual = metalSrc + metalOther;
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride sqrt parity with sliced source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                              &refDevice)
                      .slice(1, 0, 4, 2);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                                device.get())
                        .slice(1, 0, 4, 2);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.sqrt();
    auto actual = metalSrc.sqrt();
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride reduceTo parity with broadcast source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f}, {1, 3}, &refDevice).broadcastTo({2, 3});
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f}, {1, 3}, device.get()).broadcastTo({2, 3});

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.sum({0}, true);
    auto actual = metalSrc.sum({0}, true);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride maxTo parity with broadcast source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 4.0f, 2.0f}, {1, 3}, &refDevice).broadcastTo({2, 3});
    auto metalSrc = TensorValue({1.0f, 4.0f, 2.0f}, {1, 3}, device.get()).broadcastTo({2, 3});

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.max(0, true);
    auto actual = metalSrc.max(0, true);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("DeviceMetal fusion flushes valid work after a rejected Float64 fill")
{
    metal::DeviceMetal device;
    TensorValue value(1.f, &device);
    device.synchronize();

    const double scalar = 2.0;
    TensorValue unsupported(Shape{}, &device, DataType::kFloat64);
    CHECK_THROWS_AS(TensorValue(scalar, &device), std::invalid_argument);
    CHECK_THROWS_AS(value.fill(scalar), std::invalid_argument);
    CHECK_THROWS_AS(TensorValue(2.f, &device, DataType::kFloat64), std::invalid_argument);
    CHECK_THROWS_AS(device.fill(&scalar, DataType::kFloat64, value.deviceParams()), std::invalid_argument);
    CHECK_THROWS_AS(device.fillMin(unsupported.deviceParams()), std::invalid_argument);

    value.fill(3.f);
    device.synchronize();
    CHECK(value.item<float>() == 3.f);
}

TEST_CASE("DeviceMetal fusion recovers from a partial flush without repeating an in-place update")
{
    metal::DeviceMetal device;
    TensorValue value(1.f, &device);
    TensorValue increment(2.f, &device);
    TensorValue unsupported(Shape{}, &device, DataType::kFloat64);
    device.synchronize();
    unsupported.data<double>()[0] = 2.0;

    // With two pending operations the add is encoded before Metal validates the negation.
    value += increment;
    const auto negated = -unsupported;
    CHECK_THROWS_AS(device.synchronize(), std::invalid_argument);

    value += increment;
    device.synchronize();
    CHECK(value.item<float>() == 5.f);
}

TEST_CASE("DeviceMetal destruction waits for submitted work when the final flush fails")
{
    struct TestDevice : metal::DeviceMetal
    {
        using DeviceMetal::commit;
        using DeviceMetal::m_committedCmdBuffer;
    };

    NS::SharedPtr<MTL::CommandBuffer> submitted;
    {
        TestDevice device;
        TensorValue value(1.f, {16, 16}, &device);
        const auto product = value.matmul(value);
        device.commit();
        submitted = NS::RetainPtr(device.m_committedCmdBuffer);
        REQUIRE(submitted);

        // The second negation fails after the first has been recorded for the next batch.
        TensorValue unsupported(Shape{}, &device, DataType::kFloat64);
        const auto pending = -product;
        const auto rejected = -unsupported;
    }
    CHECK(submitted->status() == MTL::CommandBufferStatusCompleted);
}

namespace
{

struct FusionTrace
{
    std::vector<fuse::FusedSubgraphDescriptor> groups;
    std::vector<fuse::OpType> singles;
    bool decline{false};
    bool failAfterEncoding{false};
};

class FusionTestDevice : public metal::DeviceMetal
{
public:
    explicit FusionTestDevice(FusionTrace* trace = nullptr, bool enabled = true, size_t maxSlots = 31)
    {
        auto config = m_fuseEngine->config();
        config.diagnostics = true;
        config.elementwiseFusion = enabled;
        config.maxBufferSlots = maxSlots;
        fuse::FuseCallbacks callbacks;
        callbacks.emitFused = [this, trace](const fuse::FusedSubgraphDescriptor& desc)
        {
            if (trace)
            {
                trace->groups.push_back(desc);
                if (trace->decline)
                    return false;
            }
            const bool encoded = emitFused(desc);
            if (encoded && trace && trace->failAfterEncoding)
                throw std::runtime_error("Test failure after encoding");
            return encoded;
        };
        callbacks.emitSingle = [this, trace](const fuse::OpRecord& op)
        {
            if (trace)
                trace->singles.push_back(op.type);
            emitSingle(op);
        };
        callbacks.finishFlush = std::bind_front(&FusionTestDevice::finishFlush, this);
        callbacks.getKernelCacheStats = std::bind_front(&FusionTestDevice::getKernelCacheStats, this);
        m_fuseEngine = std::make_unique<fuse::FuseEngine>(config, std::move(callbacks));
    }

    using DeviceMetal::flushPendingFusedWork;
    size_t pendingDispatches() const
    {
        return m_currentBatchSize;
    }
    void submitOnNextAllocation()
    {
        m_maxWorkingSetSize = 2 * (m_currentWorkingSetSize + 1);
    }
    const auto& diagnostics() const
    {
        return m_fuseEngine->lastFlushDiagnostics();
    }
};

} // anonymous namespace

TEST_CASE("DeviceMetal fusion comparison and where dispatches, live masks and scalar cache")
{
    using fuse::OpType;
    FusionTrace trace;
    FusionTestDevice d(&trace);
    const auto x = tensor({-3.f, 0.f, 2.f, 4.f}, device(&d));
    const auto y = tensor({4.f, -1.f, 2.f, 3.f}, device(&d));
    const auto a = tensor({1.f, 2.f, 3.f, 4.f}, device(&d));
    const auto b = tensor({5.f, 6.f, 7.f, 8.f}, device(&d));
    d.synchronize();
    trace = {};
    const auto mask = x > y;
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == 1);
    CHECK(trace.singles == std::vector<OpType>{OpType::Compare});
    d.synchronize();
    const auto plain = where(mask, a, b);
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == 1);
    CHECK(trace.singles == std::vector<OpType>{OpType::Compare, OpType::Where});
    CheckVectorApproxValues(plain, tensor({5.f, 2.f, 7.f, 4.f}));

    auto check = [&](const Tensor& output, const Tensor& expected, size_t outputs)
    {
        d.flushPendingFusedWork();
        CHECK(d.pendingDispatches() == 1);
        CHECK(d.diagnostics().fallbackOps == 0);
        REQUIRE(trace.groups.size() == 1);
        const auto& group = trace.groups.front();
        REQUIRE(group.ops.size() == 2);
        CHECK(group.ops[0].type == OpType::Compare);
        CHECK(group.ops[0].dtype == DataType::kUInt8);
        CHECK(group.ops[1].type == OpType::Where);
        CHECK(group.ops[1].inputCount == 3);
        REQUIRE(group.outputBuffers.size() == outputs);
        CHECK(group.outputBuffers.back().data == output.value().data());
        CheckVectorApproxValues(output, expected);
        trace = {};
    };
    const auto expected = tensor({5.f, 2.f, 7.f, 4.f});
    const auto pair = where(x > y, a, b);
    check(pair, expected, 1);
    const auto live = x > y;
    const auto selected = where(live, a, b);
    check(selected, expected, 2);
    constexpr uint8_t wanted[]{0, 1, 0, 1};
    for (size_t i = 0; i < 4; ++i)
        CHECK(live.value().data<uint8_t>()[i] == wanted[i]);
    const auto tracked = tensor({1.f, 2.f, 3.f, 4.f}, device(&d).requireGrad(true));
    d.synchronize();
    const auto saved = where(x > y, tracked, b);
    check(saved, expected, 2);
    CheckVectorApproxValues(grad(saved, tracked, a), tensor({0.f, 2.f, 0.f, 4.f}));
    trace = {};

    const auto relu = where(x > 0, x, 0);
    check(relu, tensor({0.f, 0.f, 2.f, 4.f}), 1);
    const auto [hits, misses] = d.fuseKernelCacheStats();
    const auto second = where(x > 2, x, -1);
    check(second, tensor({-1.f, -1.f, -1.f, 4.f}), 1);
    CHECK(d.fuseKernelCacheStats() == std::pair{hits + 1, misses});
    const auto changed = where(x >= 2, x, -1);
    check(changed, tensor({-1.f, -1.f, 2.f, 4.f}), 1);
    CHECK(d.fuseKernelCacheStats().second == misses + 1);
}

TEST_CASE("DeviceMetal fusion converts scalar fills like standalone fills")
{
    FusionTestDevice d;
    const TensorValue x({0.f, 1.f}, {2}, &d);
    auto check = [&]<typename T>(auto source, T expected)
    {
        const TensorValue standalone(source, &d, getDataType<T>());
        d.synchronize();
        const auto result = where(x > 0, TensorValue(source, &d, getDataType<T>()), T{});
        d.flushPendingFusedWork();
        REQUIRE(d.pendingDispatches() == 1);
        d.synchronize();
        CHECK(standalone.item<T>() == expected);
        CHECK(result.template data<T>()[1] == expected);
    };
    check(300, int8_t{44});
    check(-1, uint8_t{255});
    check(int8_t{-128}, int64_t{-128});
    check(uint8_t{255}, int8_t{-1});
    check(300.f, int8_t{127});
}

TEST_CASE("DeviceMetal fusion keeps Int64 predicates exact with every selected dtype")
{
    FusionTrace trace;
    FusionTestDevice d(&trace);
    constexpr int64_t n = (uint64_t{1} << 54u) + 1;
    constexpr int64_t data[]{n, n - 1, n + 1, INT64_MIN};
    const TensorValue x(data, 4, DataType::kInt64, {4}, &d, DataType::kInt64);
    const TensorValue flags({0.f, 1.f, 2.f, 255.f}, {4}, &d, DataType::kUInt8);
    for (size_t t = 1; t < DataTypeCount; ++t)
    {
        CAPTURE(t);
        const auto dtype = static_cast<DataType>(t);
        const TensorValue a({1.f, 2.f, 3.f, 4.f}, {4}, &d, dtype);
        const TensorValue b({5.f, 6.f, 7.f, 8.f}, {4}, &d, dtype);
        d.synchronize();
        trace = {};
        const auto out = where(x >= n, a, b);
        d.flushPendingFusedWork();
        REQUIRE(d.pendingDispatches() == 1);
        REQUIRE(trace.groups.size() == 1);
        const auto& group = trace.groups.front();
        REQUIRE(group.ops.size() == 2);
        CHECK(group.ops[0].inputs[1].dtype == DataType::kInt64);
        CHECK(group.ops[0].inputs[1].scalarOffset == 0);
        CHECK(group.ops[1].dtype == dtype);
        CHECK(group.outputBuffers.size() == 1);
        const auto values = out.to(DataType::kFloat32);
        d.synchronize();
        constexpr float expected[]{1, 6, 3, 8};
        for (size_t i = 0; i < 4; ++i)
            CHECK(values.data<float>()[i] == expected[i]);

        // The predicate is a normal UInt8 value when used as a branch.
        const auto bytes = where(flags, a < b, a == b);
        d.flushPendingFusedWork();
        REQUIRE(d.pendingDispatches() == 1);
        d.synchronize();
        for (size_t i = 0; i < 4; ++i)
            CHECK(bytes.data<uint8_t>()[i] == (i != 0));
    }
    const auto exact = where(x > n, INT64_MIN, INT64_MAX);
    d.flushPendingFusedWork();
    REQUIRE(d.pendingDispatches() == 1);
    d.synchronize();
    for (size_t i = 0; i < 4; ++i)
        CHECK(exact.data<int64_t>()[i] == (i == 2 ? INT64_MIN : INT64_MAX));
    trace = {};
    const auto mixed = where(flags > uint8_t{1}, n, INT64_MIN);
    d.flushPendingFusedWork();
    REQUIRE(d.pendingDispatches() == 1);
    REQUIRE(trace.groups.size() == 1);
    const auto& op = trace.groups.front().ops.back();
    CHECK(op.inputs[1].scalarOffset == 8);
    CHECK(op.inputs[2].scalarOffset == 16);
    d.synchronize();
    for (size_t i = 0; i < 4; ++i)
        CHECK(mixed.data<int64_t>()[i] == (i >= 2 ? n : INT64_MIN));
}

TEST_CASE("DeviceMetal fusion predicates preserve IEEE comparisons, nonfinite selection and signed zero")
{
    FusionTestDevice d;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float inputs[]{nan, -inf, -0.f, 0.f, inf, -1.f, 1.f, 2.f};
    const float a[]{-0.f, inf, 2.f, 3.f, 4.f, nan, 8.f, 9.f};
    const float b[]{1.f, nan, inf, -inf, -0.f, 0.f, 3.f, nan};
    for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
    {
        CAPTURE(static_cast<int>(dtype));
        const TensorValue x(inputs, 8, DataType::kFloat32, {8}, &d, dtype);
        const TensorValue zero(0.f, {8}, &d, dtype);
        const TensorValue lhs(a, 8, DataType::kFloat32, {8}, &d, dtype);
        const TensorValue rhs(b, 8, DataType::kFloat32, {8}, &d, dtype);
        d.synchronize();
        const auto misses = d.fuseKernelCacheStats().second;
        for (size_t op = 0; op < 6; ++op)
        {
            CAPTURE(op);
            const auto mask = x.compare(zero, static_cast<CompareOp>(op));
            const auto result = where(mask, lhs, rhs);
            d.flushPendingFusedWork();
            REQUIRE(d.pendingDispatches() == 1);
            CHECK(d.fuseKernelCacheStats().second == misses + op + 1);
            const auto values = result.to(DataType::kFloat32);
            d.synchronize();
            for (size_t i = 0; i < 8; ++i)
            {
                const float v = inputs[i];
                const bool keep[]{v == 0, v != 0, v < 0, v <= 0, v > 0, v >= 0};
                CHECK(mask.data<uint8_t>()[i] == static_cast<uint8_t>(keep[op]));
                const float expected = keep[op] ? a[i] : b[i];
                const float actual = values.data<float>()[i];
                if (std::isnan(expected))
                    CHECK(std::isnan(actual));
                else
                    CHECK(std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected));
            }
        }
    }
}

TEST_CASE("DeviceMetal fusion where aliases, exact binding budget and ordered fallback")
{
    using fuse::OpType;
    FusionTrace trace;
    bool enabled = true;
    size_t slots = 8;
    SUBCASE("exact four buffer and four layout slots") {}
    SUBCASE("short by one layout slot")
    {
        slots = 7;
    }
    SUBCASE("disabled")
    {
        enabled = false;
    }
    SUBCASE("declined before encoding")
    {
        trace.decline = true;
    }
    FusionTestDevice d(&trace, enabled, slots);
    const TensorValue x({1.f, 2.f, 3.f, 4.f}, {2, 2}, &d);
    const TensorValue y({0.f, 3.f, 4.f, 2.f}, {2, 2}, &d);
    d.synchronize();
    const auto output = where(x > y, x, x.transpose(0, 1));
    d.flushPendingFusedWork();
    const bool attempted = enabled && slots == 8;
    const bool fused = attempted && !trace.decline;
    REQUIRE(trace.groups.size() == (attempted ? 1 : 0));
    if (attempted)
    {
        const auto& group = trace.groups[0];
        REQUIRE(group.inputBuffers.size() == 3);
        REQUIRE(group.outputBuffers.size() == 1);
        CHECK(group.inputBuffers[0].data == group.inputBuffers[2].data);
        CHECK(group.inputBuffers[0].strides != group.inputBuffers[2].strides);
        CHECK(group.ops.back().inputs[2].index == 2);
    }
    CHECK(d.pendingDispatches() == (fused ? 1 : 2));
    if (fused)
        CHECK(trace.singles.empty());
    else
        CHECK(trace.singles == std::vector<OpType>{OpType::Compare, OpType::Where});
    d.synchronize();
    constexpr float values[]{1, 3, 2, 4};
    for (size_t i = 0; i < 4; ++i)
        CHECK(output.data<float>()[i] == values[i]);
}

TEST_CASE("DeviceMetal fusion where handles high-rank strided layouts")
{
    bool enabled = true;
    SUBCASE("fused") {}
    SUBCASE("fallback")
    {
        enabled = false;
    }
    FusionTestDevice d(nullptr, enabled);
    // Two non-singleton axes separated by enough singleton axes to exceed 4 KiB
    // if every shape and stride is sent to Metal as an inline constant.
    Shape shape(256, 1);
    shape.front() = 2;
    shape.back() = 3;
    const TensorValue src({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, shape, &d);
    const auto x = src.transpose(0, 255);
    REQUIRE_FALSE(x.isContiguous());
    d.synchronize();
    const auto result = where(x > 2, x, 0);
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == (enabled ? 1 : 4));
    d.synchronize();
    constexpr float expected[]{0, 4, 0, 5, 3, 6};
    for (size_t i = 0; i < 6; ++i)
        CHECK(result.data<float>()[i] == expected[i]);

    TensorValue coordinates(shape, &d, DataType::kInt64);
    d.iota(coordinates.transpose(0, 255).deviceParams(), -2);
    const auto upper = aix::triu(x, 1);
    const auto mixed = where(x > 2, x.to(DataType::kInt32), -x);
    d.synchronize();
    constexpr int64_t indices[]{-2, 0, 2, -1, 1, 3};
    constexpr float triangle[]{0, 4, 0, 5, 0, 6};
    constexpr float values[]{-1, 4, -2, 5, 3, 6};
    for (size_t i = 0; i < 6; ++i)
    {
        CHECK(coordinates.data<int64_t>()[i] == indices[i]);
        CHECK(upper.data<float>()[i] == triangle[i]);
        CHECK(mixed.data<float>()[i] == values[i]);
    }
}

TEST_CASE("DeviceMetal fusion where honors flat descriptors with an offset")
{
    FusionTrace trace;
    FusionTestDevice d(&trace);
    TensorValue x({99.f, 1.f, 4.f, 2.f, 3.f}, {5}, &d);
    TensorValue y({2.f, 3.f, 4.f, 1.f}, {4}, &d);
    TensorValue mask(Shape{4}, &d, DataType::kUInt8);
    TensorValue output(Shape{4}, &d);
    d.synchronize();
    trace = {};

    // Contiguous descriptors may specify only the logical count and offset.
    const DeviceTensorParams a{.data = x.data(), .offset = 1, .size = 4};
    const DeviceTensorParams b{.data = y.data(), .size = 4};
    const DeviceTensorParams flags{.data = mask.data(), .dtype = DataType::kUInt8, .size = 4, .storageBytes = 4};
    const DeviceTensorParams dst{.data = output.data(), .size = 4, .storageBytes = 4 * sizeof(float)};
    d.compare(a, b, flags, CompareOp::kGreater);
    d.where(flags, a, b, dst);
    d.flushPendingFusedWork();
    REQUIRE(d.pendingDispatches() == 1);
    REQUIRE(trace.groups.size() == 1);
    CHECK_FALSE(trace.groups.front().allContiguous);
    d.synchronize();
    constexpr uint8_t expectedMask[]{0, 1, 0, 1};
    constexpr float expected[]{2, 4, 4, 3};
    for (size_t i = 0; i < 4; ++i)
    {
        CHECK(mask.data<uint8_t>()[i] == expectedMask[i]);
        CHECK(output.data<float>()[i] == expected[i]);
    }
}

TEST_CASE("DeviceMetal fusion where preserves third-input producer and reader hazards")
{
    using fuse::OpType;
    FusionTrace trace;
    FusionTestDevice d(&trace);
    const TensorValue x({1.f, 2.f, 3.f, 4.f}, {2, 2}, &d);
    TensorValue y({5.f, 6.f, 7.f, 8.f}, {2, 2}, &d);
    const TensorValue mask({0.f, 2.f, 0.f, 255.f}, {2, 2}, &d, DataType::kUInt8);
    d.synchronize();
    const auto selected = where(mask, x, (x + y).transpose(0, 1));
    const auto negated = -selected;
    d.flushPendingFusedWork();
    REQUIRE(trace.groups.size() == 1);
    REQUIRE(trace.groups[0].outputBuffers.size() == 1);
    CHECK(trace.singles == std::vector<OpType>{OpType::Where, OpType::Negate});
    d.synchronize();
    constexpr float first[]{-6, -2, -8, -4};
    for (size_t i = 0; i < 4; ++i)
        CHECK(negated.data<float>()[i] == first[i]);
    trace = {};
    const auto result = -where(mask, x, y.transpose(0, 1));
    y += x;
    d.flushPendingFusedWork();
    CHECK(trace.singles == std::vector<OpType>{OpType::Add});
    CHECK(d.pendingDispatches() == 2);
    d.synchronize();
    constexpr float second[]{-5, -2, -6, -4};
    for (size_t i = 0; i < 4; ++i)
    {
        CHECK(result.data<float>()[i] == second[i]);
        CHECK(y.data<float>()[i] == 6 + 2 * i);
    }
}

TEST_CASE("DeviceMetal fusion where replay and recovery do not repeat an in-place update")
{
    using fuse::OpType;
    FusionTrace trace;
    bool enabled = true;
    SUBCASE("disabled")
    {
        enabled = false;
    }
    SUBCASE("declined")
    {
        trace.decline = true;
    }
    SUBCASE("throw after encoding")
    {
        trace.failAfterEncoding = true;
    }
    FusionTestDevice d(&trace, enabled);
    TensorValue x({-2.f, 0.f, 3.f, 4.f}, {4}, &d);
    d.synchronize();
    x += where(x > 0, x, 7);
    if (trace.failAfterEncoding)
    {
        CHECK_THROWS_AS(d.flushPendingFusedWork(), std::runtime_error);
        CHECK(trace.singles.empty());
        CHECK(d.pendingDispatches() == 1);
        trace.failAfterEncoding = false;
    }
    else
    {
        d.flushPendingFusedWork();
        CHECK(d.pendingDispatches() == 5);
        CHECK(trace.singles ==
              std::vector<OpType>{OpType::Fill, OpType::Compare, OpType::Fill, OpType::Where, OpType::Add});
    }
    const auto result = -x;
    d.synchronize();
    constexpr float expected[]{-5, -7, -6, -8};
    for (size_t i = 0; i < 4; ++i)
        CHECK(result.data<float>()[i] == expected[i]);
}

TEST_CASE("DeviceMetal fusion triangular dispatches and runtime parameters")
{
    using fuse::OpType;
    FusionTrace trace;
    FusionTestDevice d(&trace);
    const auto opt = device(&d);
    // A four-lane group crosses both rows and matrices in this shape.
    const Shape shape{4, 3, 5};
    const auto x = ones(shape, opt);
    const auto residual = Tensor(3.f, shape, opt);
    d.synchronize();
    trace = {};
    auto check = [&](const Tensor& output, ssize_t diagonal, bool upper, float scale, float bias, size_t inputs)
    {
        d.flushPendingFusedWork();
        REQUIRE(d.pendingDispatches() == 1);
        REQUIRE(trace.groups.size() == 1);
        REQUIRE(trace.singles.empty());
        const auto& group = trace.groups.front();
        REQUIRE(group.coordinates.size() == 2);
        CHECK(group.inputBuffers.size() == inputs);
        REQUIRE(group.outputBuffers.size() == 1);
        CHECK(group.outputBuffers.front().data == output.value().data());
        CHECK(group.allContiguous);
        REQUIRE(group.ops.size() >= 4);
        CHECK(group.ops[0].type == OpType::Iota);
        CHECK(group.ops[1].type == OpType::Iota);
        CHECK(group.ops[2].type == OpType::Compare);
        CHECK(group.ops[3].type == OpType::Where);
        for (size_t i = 0; i + 1 < group.ops.size(); ++i)
            CHECK(group.ops[i].outputIndex == SIZE_MAX);
        CHECK(group.ops.back().outputIndex == 0);
        const auto rows = output.shape()[output.shape().size() - 2], cols = output.shape().back();
        CHECK(group.coordinates[0].start == std::min<int64_t>(diagonal, 0));
        CHECK(group.coordinates[0].extent == rows);
        CHECK(group.coordinates[0].divisor == (rows == 1 ? 1 : cols));
        CHECK(group.coordinates[1].start == -std::max<int64_t>(diagonal, 0));
        CHECK(group.coordinates[1].extent == cols);
        CHECK(group.coordinates[1].divisor == 1);
        d.synchronize();
        for (size_t i = 0; i < output.value().size(); ++i)
        {
            const auto delta = static_cast<ssize_t>(i % cols) - static_cast<ssize_t>(i / cols % rows);
            const bool keep = upper ? delta >= diagonal : delta <= diagonal;
            const float expected = ((keep ? 1.f : 0.f) + bias) * scale;
            CHECK(std::bit_cast<uint32_t>(output.value().data<float>()[i]) == std::bit_cast<uint32_t>(expected));
        }
        trace = {};
    };

    const auto upper = aix::triu(x);
    check(upper, 0, true, 1.f, 0.f, 1);
    const auto [hits, misses] = d.fuseKernelCacheStats();
    constexpr ssize_t offsets[]{-1, 2, std::numeric_limits<ssize_t>::lowest(), std::numeric_limits<ssize_t>::max()};
    for (auto k : offsets)
    {
        const auto shifted = aix::triu(x, k);
        check(shifted, k, true, 1.f, 0.f, 1);
    }
    CHECK(d.fuseKernelCacheStats() == std::pair{hits + 4, misses});
    const auto lower = aix::tril(x, -1);
    check(lower, -1, false, 1.f, 0.f, 1);
    CHECK(d.fuseKernelCacheStats().second == misses + 1);
    const auto chain = aix::triu(x, 1) + residual;
    check(chain, 1, true, 1.f, 3.f, 2);
    const auto mask = aix::triu(ones({5, 5}, opt), 1) * -1e10f;
    check(mask, 1, true, -1e10f, 0.f, 0);
    const auto larger = ones({5, 4}, opt);
    d.synchronize();
    trace = {};
    const auto before = d.fuseKernelCacheStats();
    const auto resized = aix::triu(larger, -2);
    check(resized, -2, true, 1.f, 0.f, 1);
    CHECK(d.fuseKernelCacheStats() == std::pair{before.first + 1, before.second});
    for (const Shape& dims : {Shape{1, 1}, Shape{2, 1, 5}, Shape{2, 3, 1}, Shape{3, 1, 1}, Shape{3, 3}})
    {
        const auto input = ones(dims, opt);
        d.synchronize();
        trace = {};
        const auto out = aix::tril(input, -1);
        check(out, -1, false, 1.f, 0.f, 1);
    }

    // Each check synchronizes, so backward must fuse independently of the forward pass.
    const auto tracked = ones(shape, device(&d).requireGrad(true));
    d.synchronize();
    trace = {};
    const auto selected = aix::tril(tracked, -1);
    check(selected, -1, false, 1.f, 0.f, 1);
    check(grad(selected, tracked, residual), -1, false, 3.f, 0.f, 1);
}

TEST_CASE("DeviceMetal fusion triangular fallback replays coordinates and writes once")
{
    using fuse::OpType;
    FusionTrace trace;
    bool enabled = true;
    size_t slots = 4;
    SUBCASE("exact input, output, scalar and coordinate slots") {}
    SUBCASE("short by the coordinate slot")
    {
        slots = 3;
    }
    SUBCASE("disabled")
    {
        enabled = false;
    }
    SUBCASE("declined before encoding")
    {
        trace.decline = true;
    }
    FusionTestDevice d(&trace, enabled, slots);
    TensorValue x({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3}, &d);
    d.synchronize();
    x += aix::tril(x, -1);
    d.flushPendingFusedWork();
    const bool attempted = enabled && slots == 4;
    const bool fused = attempted && !trace.decline;
    CHECK(trace.groups.size() == (attempted ? 1 : 0));
    CHECK(d.pendingDispatches() == (fused ? 1 : 6));
    if (fused)
        CHECK(trace.singles.empty());
    else
        CHECK(trace.singles == std::vector<OpType>{OpType::Iota, OpType::Iota, OpType::Compare, OpType::Fill,
                                                   OpType::Where, OpType::Add});
    d.synchronize();
    constexpr float expected[]{1, 2, 3, 8, 5, 6};
    for (size_t i = 0; i < 6; ++i)
        CHECK(x.data<float>()[i] == expected[i]);
}

TEST_CASE("DeviceMetal fusion triangular fallback keeps temporaries across a batch boundary")
{
    FusionTrace trace;
    SUBCASE("disabled") {}
    SUBCASE("declined")
    {
        trace.decline = true;
    }
    FusionTestDevice d(&trace, trace.decline);
    TensorValue x(1.f, {2, 2}, &d);
    const TensorValue increment(1.f, {2, 2}, &d);
    d.synchronize();
    trace.singles.clear();

    // The first coordinate reaches the submission threshold. The other records
    // still need the storage of all four temporaries after triu returns.
    for (size_t i = 1; i < MAX_CMD_BATCH_SIZE; ++i)
        x += increment;
    const auto result = aix::triu(x, 1);
    REQUIRE_NOTHROW(d.synchronize());
    CHECK(trace.singles.size() == MAX_CMD_BATCH_SIZE + 4);
    for (size_t i = 0; i < 4; ++i)
    {
        CHECK(x.data<float>()[i] == MAX_CMD_BATCH_SIZE);
        CHECK(result.data<float>()[i] == (i == 1 ? MAX_CMD_BATCH_SIZE : 0));
    }
}

TEST_CASE("DeviceMetal fusion triangular fallback keeps temporaries under allocation pressure")
{
    FusionTrace trace;
    FusionTestDevice d(&trace, false);
    TensorValue x(1.f, {2, 2}, &d);
    d.synchronize();
    trace.singles.clear();

    x += x;
    x.fill(3.f);
    const auto result = aix::tril(x, -1);
    // Uploading the fill scalar reaches the working-set limit after the add.
    d.submitOnNextAllocation();
    REQUIRE_NOTHROW(d.flushPendingFusedWork());
    CHECK(d.pendingDispatches() == 0);
    CHECK(trace.singles.size() == 7);
    d.synchronize();
    for (size_t i = 0; i < 4; ++i)
        CHECK(result.data<float>()[i] == (i == 2 ? 3.f : 0.f));
}

TEST_CASE("DeviceMetal fusion coordinate views retain observable and reindexed intermediates")
{
    using fuse::OpType;
    FusionTrace trace;
    FusionTestDevice d(&trace);
    const TensorValue x(7.f, {2, 2, 3}, &d);
    const TensorValue y(2.f, {2, 2, 3}, &d);
    d.synchronize();
    trace = {};
    const auto predicate = [&]
    {
        const auto row = detail::iota(2, INT64_MAX - 2, &d).reshape({2, 1});
        const auto col = detail::iota(3, INT64_MAX - 2, &d).reshape({1, 3});
        return row < col;
    };
    const auto live = predicate();
    const auto result = where(live, x, y);
    d.flushPendingFusedWork();
    REQUIRE(d.pendingDispatches() == 1);
    REQUIRE(trace.groups.size() == 1);
    REQUIRE(trace.groups.front().outputBuffers.size() == 2);
    CHECK(trace.groups.front().outputBuffers.front().data == live.data());
    d.synchronize();
    constexpr uint8_t expected[]{0, 1, 1, 0, 0, 1};
    for (size_t i = 0; i < 6; ++i)
        CHECK(live.data<uint8_t>()[i] == expected[i]);
    for (size_t i = 0; i < 12; ++i)
        CHECK(result.data<float>()[i] == (expected[i % 6] ? 7.f : 2.f));

    trace = {};
    const auto transposed = where(predicate().transpose(0, 1), x.transpose(1, 2), y.transpose(1, 2));
    d.flushPendingFusedWork();
    REQUIRE(d.pendingDispatches() == 2);
    REQUIRE(trace.groups.size() == 1);
    REQUIRE(trace.groups.front().outputBuffers.size() == 1);
    CHECK(trace.groups.front().outputBuffers.front().dtype == DataType::kUInt8);
    CHECK(trace.singles == std::vector<OpType>{OpType::Where});
    d.synchronize();
    for (size_t i = 0; i < 12; ++i)
        CHECK(transposed.data<float>()[i] == (expected[i % 2 * 3 + i / 2 % 3] ? 7.f : 2.f));

    trace = {};
    const auto coords = detail::iota(3, -1, &d);
    const auto shared = where(coords.reshape({3, 1}) < coords, 1, 0);
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() > 1);
    d.synchronize();
    for (int i = 0; i < 3; ++i)
        CHECK(coords.data<int64_t>()[i] == i - 1);
    for (size_t i = 0; i < 9; ++i)
        CHECK(shared.data<int32_t>()[i] == (i / 3 < i % 3));
}

TEST_CASE("DeviceMetal - triangular empty and invalid inputs do not dispatch")
{
    FusionTestDevice d;
    for (const Shape& shape : {Shape{0, 4}, Shape{3, 0}, Shape{0, 2, 3}, Shape{4, 0, 3, 3}})
    {
        const Tensor input(shape, device(&d).dtype(DataType::kBFloat16));
        for (const auto& out : {aix::tril(input), aix::triu(input)})
        {
            CHECK(out.shape() == shape);
            CHECK(out.value().storage() != input.value().storage());
            CHECK(out.dataType() == input.dataType());
            CHECK(out.device() == &d);
        }
    }
    for (const Shape& shape : {Shape{}, Shape{0}, Shape{2}})
    {
        const Tensor input(shape, device(&d));
        CHECK_THROWS_AS(aix::triu(input), std::invalid_argument);
        CHECK_THROWS_AS(aix::tril(input), std::invalid_argument);
    }
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == 0);
}

TEST_CASE("DeviceMetal - iota rejects overflow before dispatch and skips empty work")
{
    FusionTestDevice d;
    const auto empty = detail::iota(0, INT64_MAX, &d);
    d.iota(empty.deviceParams(), INT64_MIN);
    const TensorValue pair(Shape{2}, &d, DataType::kInt64);
    CHECK_THROWS_AS(d.iota(pair.deviceParams(), INT64_MAX), std::overflow_error);
    CHECK_THROWS_AS(detail::iota(2, INT64_MAX, &d), std::overflow_error);
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == 0);
    const auto last = detail::iota(1, INT64_MAX, &d);
    d.flushPendingFusedWork();
    CHECK(d.pendingDispatches() == 1);
    d.synchronize();
    CHECK(last.data<int64_t>()[0] == INT64_MAX);
}

TEST_CASE("DeviceMetal fusion applies a temporary fillMin mask to scores")
{
    DeviceRef reference;
    FusionTestDevice device;
    auto maskedScores = [](Device& backend, bool keepMinimumLive)
    {
        TensorValue scores({1.f, 2.f, 3.f, 4.f}, {4}, &backend);
        TensorValue mask({0.f, 1.f, 1.f, 0.f}, {4}, &backend);
        {
            TensorValue minimum(scores.shape(), &backend);
            backend.fillMin(minimum.deviceParams());
            scores += mask * minimum;
            if (keepMinimumLive)
                backend.synchronize();
        }
        if (!keepMinimumLive)
            backend.synchronize();
        return scores;
    };

    const auto expected = maskedScores(reference, false);
    for (bool keepMinimumLive : {true, false})
    {
        CAPTURE(keepMinimumLive);
        const auto actual = maskedScores(device, keepMinimumLive);
        const auto& stats = device.diagnostics();
        CHECK(stats.fusibleSubgraphs == 1);
        CHECK(stats.fusedOps == 3);
        CHECK(stats.fillsAbsorbed == 0);
        CHECK(stats.fallbackOps == 0);
        CheckVectorApproxValues(actual, expected);
    }
}

TEST_CASE("DeviceMetal fused kernels reuse runtime scalar bindings")
{
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto* metal = dynamic_cast<aix::metal::DeviceMetal*>(device.get());
    REQUIRE(metal != nullptr);

    auto runExpression = [&](float mulScalar, float addScalar)
    {
        auto input = aix::tensor({1.0f, 2.0f, 3.0f, 4.0f}, aix::Shape{2, 2}, {.m_device = device.get()});
        auto output = input * mulScalar + addScalar;
        device->synchronize();
        return output;
    };

    auto [hits0, misses0] = metal->fuseKernelCacheStats();

    auto first = runExpression(2.0f, 1.0f);
    auto [hits1, misses1] = metal->fuseKernelCacheStats();

    auto second = runExpression(3.0f, 5.0f);
    auto [hits2, misses2] = metal->fuseKernelCacheStats();

    CheckVectorApproxValues(first, aix::tensor({3.0f, 5.0f, 7.0f, 9.0f}, aix::Shape{2, 2}));
    CheckVectorApproxValues(second, aix::tensor({8.0f, 11.0f, 14.0f, 17.0f}, aix::Shape{2, 2}));

    CHECK(misses1 > misses0);
    CHECK(misses2 == misses1);
    CHECK(hits2 > hits1);
    CHECK(hits1 >= hits0);
}

TEST_CASE("DeviceMetal fusion preserves results and dispatch counts with locale digit grouping")
{
    DeviceRef reference;
    FusionTestDevice device;
    TensorValue offset(1.f, {4}, &device);
    TensorValue scale(2.f, {4}, &device);
    auto runExpression = [&](const std::locale& locale)
    {
        CAPTURE(locale.name());
        TensorValue values({1.f, 2.f, 3.f, 4.f}, {4}, &device);
        device.synchronize();
        {
            // Formatting a kernel identifier must be independent of the application's locale.
            struct RestoreLocale
            {
                std::locale previous;
                ~RestoreLocale()
                {
                    std::locale::global(previous);
                }
            } restore{std::locale::global(locale)};

            values += offset;
            values *= scale;
            values -= offset;
            device.flushPendingFusedWork();
        }

        // Read the counts before synchronization commits the batch and resets diagnostics.
        const auto& stats = device.diagnostics();
        CHECK(stats.opsRecorded == 3);
        CHECK(device.pendingDispatches() == 1);
        CHECK(stats.fusedOps == 3);
        CHECK(stats.fallbackOps == 0);
        CHECK(stats.dispatchesSaved == 2);
        CheckVectorApproxValues(values, TensorValue({3.f, 5.f, 7.f, 9.f}, {4}, &reference));
        return device.fuseKernelCacheStats();
    };

    // Compile under digit grouping, then look up the same kernel under the classic locale.
    const auto [hits1, misses1] = runExpression(std::locale("en_US.UTF-8"));
    const auto [hits2, misses2] = runExpression(std::locale::classic());
    CHECK(hits2 == hits1 + 1);
    CHECK(misses2 == misses1);
}
#endif

TEST_CASE("Device fusion preserves pending producer view indexing")
{
    DeviceRef reference;
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(type));
        for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            CAPTURE(static_cast<size_t>(dtype));
            for (bool transpose : {false, true})
            {
                CAPTURE(transpose);
                for (bool synchronizeProducer : {false, true})
                {
                    CAPTURE(synchronizeProducer);
                    for (bool viewFirst : {false, true})
                    {
                        CAPTURE(viewFirst);
                        auto input = TensorValue({0.0f, 2.0f, 7.0f, 0.0f, 0.0f, 11.0f}, {3, 2}, device.get(), dtype);
                        auto pending = input * TensorValue(1.0f, {}, device.get(), dtype);
                        if (synchronizeProducer)
                            device->synchronize();
                        auto view = transpose ? pending.transpose(0, 1) : pending.reshape({2, 3});
                        CHECK(view.shape() == Shape{2, 3});
                        CHECK(view.strides() == (transpose ? Stride{1, 2} : Stride{3, 1}));
                        CHECK(view.storage() == pending.storage());
                        auto result = viewFirst ? view + TensorValue(0.0f, {2, 3}, device.get(), dtype)
                                                : TensorValue(0.0f, {2, 3}, device.get(), dtype) + view;
                        // Do not observe or materialize the pending producer before recording its consumer.
                        device->synchronize();
                        CHECK(result.shape() == Shape{2, 3});
                        CHECK(result.dataType() == dtype);
                        auto expected = transpose ? TensorValue({0.0f, 7.0f, 0.0f, 2.0f, 0.0f, 11.0f}, {2, 3},
                                                                &reference, dtype)
                                                  : TensorValue({0.0f, 2.0f, 7.0f, 0.0f, 0.0f, 11.0f}, {2, 3},
                                                                &reference, dtype);
                        CheckVectorApproxValues(result, expected);
                        CheckVectorApproxValues(pending, input);
                    }
                }
            }
        }
    }
}

TEST_CASE("Device fusion orders reindexed temporary chains")
{
    DeviceRef reference;
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(type));
        for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            CAPTURE(static_cast<size_t>(dtype));
            for (bool square : {false, true})
            {
                CAPTURE(square);
                auto input = square ? TensorValue({0.0f, 2.0f, 7.0f, 11.0f}, {2, 2}, device.get(), dtype)
                                    : TensorValue({0.0f, 2.0f, 7.0f, 0.0f, 0.0f, 11.0f}, {3, 2}, device.get(), dtype);
                // Both the producer and the reindexed result are temporary: neither is retained for observation.
                auto result = -(TensorValue(0.0f, square ? Shape{2, 2} : Shape{2, 3}, device.get(), dtype) +
                                (input * TensorValue(1.0f, {}, device.get(), dtype)).transpose(0, 1));
                device->synchronize();
                auto expected = square
                                    ? TensorValue({0.0f, -7.0f, -2.0f, -11.0f}, {2, 2}, &reference, dtype)
                                    : TensorValue({0.0f, -7.0f, 0.0f, -2.0f, 0.0f, -11.0f}, {2, 3}, &reference, dtype);
                CheckVectorApproxValues(result, expected);
            }
        }
    }
}

TEST_CASE("FuseEngine selects the layout after resolving broadcast scalar fills")
{
    using namespace aix::fuse;
    DeviceRef device;
    auto scalar = TensorValue(2.f, {}, &device);
    auto input = TensorValue(Shape{2, 3}, &device);
    auto seed = TensorValue(Shape{2, 3}, &device);
    auto product = TensorValue(Shape{2, 3}, &device);
    auto result = TensorValue(Shape{2, 3}, &device);
    auto offset = TensorValue(Shape{3, 3}, &device).slice(0, 1);
    auto src = input.deviceParams();
    auto dst = result.deviceParams();
    auto broadcast = scalar.broadcastTo({2, 3}).deviceParams();
    FuseConfig config;
    config.maxBufferSlots = 31;
    bool shared = false;
    bool retainScalar = false;
    bool dense = false;

    SUBCASE("absorbed fill needs only input, output and scalar slots")
    {
        dense = true;
        config.maxBufferSlots = 3;
    }
    SUBCASE("forward and backward share an internal fill")
    {
        dense = true;
        shared = true;
    }
    SUBCASE("dense-only backend accepts an absorbed fill")
    {
        dense = true;
        config.supportsStridedFusion = false;
    }
    SUBCASE("live scalar output has fewer elements than the grid")
    {
        retainScalar = true;
    }
    SUBCASE("external broadcast")
    {
        src = input.slice(0, 0, 1).broadcastTo({2, 3}).deviceParams();
    }
    SUBCASE("transposed input")
    {
        src = input.reshape({3, 2}).transpose(0, 1).deviceParams();
    }
    SUBCASE("offset input")
    {
        src = offset.deviceParams();
    }
    SUBCASE("offset output")
    {
        dst = offset.deviceParams();
    }
    SUBCASE("transposed output")
    {
        dst = result.reshape({3, 2}).transpose(0, 1).deviceParams();
    }

    std::vector<FusedSubgraphDescriptor> fused;
    FuseCallbacks callbacks;
    callbacks.emitFused = [&](const FusedSubgraphDescriptor& desc)
    {
        fused.push_back(desc);
        return true;
    };
    callbacks.emitSingle = [](const OpRecord&) { FAIL_CHECK("Unexpected fusion fallback"); };
    callbacks.finishFlush = [] {};
    FuseEngine engine(config, callbacks);
    if (retainScalar)
        engine.retainBuffer(broadcast.data);
    const float factor = 2.f;
    engine.recordFill(&factor, DataType::kFloat32, scalar.deviceParams());
    engine.record(OpType::Mul, src, broadcast, product.deviceParams());
    if (shared)
        engine.record(OpType::Mul, broadcast, seed.deviceParams(), dst);
    else
        engine.record(OpType::Negate, product.deviceParams(), dst);
    engine.flush();

    REQUIRE(fused.size() == 1);
    CHECK(fused[0].allContiguous == dense);
    CHECK(fused[0].ops.size() == (shared || retainScalar ? 3 : 2));
    CHECK(fused[0].scalarData.size() == sizeof(float));
    CHECK(fused[0].outputBuffers.size() == (shared || retainScalar ? 2 : 1));
}

TEST_CASE("Device fusion evaluates broadcast scalar fills in forward and backward")
{
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto dev = createDevice(type);
        if (!dev)
            continue;
        const auto input = tensor({1.f, -2.f, 3.f, 4.f, -5.f}, device(dev).requireGrad(true));
        const auto seed = tensor({2.f, 3.f, 4.f, 5.f, 6.f}, device(dev));
        dev->synchronize();
        {
            NoGradGuard guard;
            const auto output = -(input * 2.f);
            dev->synchronize();
            CheckVectorApproxValues(output, tensor({-2.f, 4.f, -6.f, -8.f, 10.f}));
        }
        // Release the temporary graph before flushing so the shared fill stays internal.
        const auto derivative = grad(-(input * 2.f), input, seed);
        dev->synchronize();
        CheckVectorApproxValues(derivative, tensor({-4.f, -6.f, -8.f, -10.f, -12.f}));
    }
}

TEST_CASE("FuseEngine materializes changed mappings and preserves same-lane fusion")
{
    for (bool multiOutput : {false, true})
    {
        CAPTURE(multiOutput);
        for (bool viewFirst : {false, true})
        {
            CAPTURE(viewFirst);
            for (size_t layout = 0; layout < 4; ++layout)
            {
                CAPTURE(layout);
                std::vector<aix::fuse::FusedSubgraphDescriptor> fused;
                std::vector<aix::fuse::OpType> singles;
                std::vector<std::string> emitted;
                aix::fuse::FuseCallbacks callbacks;
                callbacks.emitFused = [&](const aix::fuse::FusedSubgraphDescriptor& desc)
                {
                    fused.push_back(desc);
                    emitted.push_back("fused");
                    return true;
                };
                callbacks.emitSingle = [&](const aix::fuse::OpRecord& op)
                {
                    singles.push_back(op.type);
                    emitted.push_back("single");
                };
                callbacks.finishFlush = [] {};
                aix::fuse::FuseConfig config;
                config.maxBufferSlots = 31;
                config.multiOutputKernels = multiOutput;
                aix::fuse::FuseEngine engine(config, callbacks);

                DeviceRef device;
                auto input = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, &device);
                auto stage = TensorValue(Shape{2, 2}, &device);
                auto pending = TensorValue(Shape{2, 2}, &device);
                auto other = TensorValue(Shape{2, 2}, &device);
                auto consumed = TensorValue(Shape{2, 2}, &device);
                auto output = TensorValue(Shape{2, 2}, &device);
                auto producer = pending.deviceParams();
                auto view = producer;
                if (layout == 0)
                {
                    // A contiguous reshape changes rank/shape but not the lane mapping.
                    view.shape = {4};
                    view.strides = {1};
                }
                else if (layout == 1)
                {
                    // A square transpose changes only strides, not shape or element count.
                    view.strides = {1, 2};
                    view.isContiguous = false;
                }
                else if (layout == 2)
                {
                    // Strided producer/consumer mappings that agree remain fusible.
                    producer.strides = view.strides = {1, 2};
                    producer.isContiguous = view.isContiguous = false;
                }
                else
                {
                    view.strides = {0, 1};
                    view.isContiguous = false;
                }
                engine.record(aix::fuse::OpType::Negate, input.deviceParams(), stage.deviceParams());
                engine.record(aix::fuse::OpType::Negate, stage.deviceParams(), producer);
                engine.record(aix::fuse::OpType::Add, viewFirst ? view : other.deviceParams(),
                              viewFirst ? other.deviceParams() : view, consumed.deviceParams());
                engine.record(aix::fuse::OpType::Negate, consumed.deviceParams(), output.deviceParams());
                engine.flush();

                REQUIRE(fused.size() == 1);
                const bool reindexed = layout == 1 || layout == 3;
                CHECK(fused[0].ops.size() == (reindexed ? 2 : 4));
                if (reindexed)
                {
                    CHECK(singles == std::vector<aix::fuse::OpType>{aix::fuse::OpType::Add, aix::fuse::OpType::Negate});
                    CHECK(emitted == std::vector<std::string>{"fused", "single", "single"});
                    // The producer escapes to fallback even when no live-buffer retention requests a store.
                    REQUIRE(fused[0].outputBuffers.size() == 1);
                    CHECK(fused[0].outputBuffers[0].data == producer.data);
                    CHECK(fused[0].outputBuffers[0].strides == producer.strides);
                }
                else
                {
                    CHECK(singles.empty());
                    CHECK(emitted == std::vector<std::string>{"fused"});
                    CHECK(fused[0].allContiguous == (layout == 0));
                }
            }
        }
    }
}

TEST_CASE("FuseEngine does not fuse ops that depend on rejected fallback producers")
{
    std::vector<std::string> emitted;

    aix::fuse::FuseCallbacks callbacks;
    callbacks.emitFused = [&](const aix::fuse::FusedSubgraphDescriptor& subgraph)
    {
        emitted.push_back("fused:" + std::to_string(subgraph.ops.size()));
        return true;
    };
    callbacks.emitSingle = [&](const aix::fuse::OpRecord& op)
    {
        switch (op.type)
        {
            case aix::fuse::OpType::Add:
                emitted.push_back("Add");
                break;
            case aix::fuse::OpType::Exp:
                emitted.push_back("Exp");
                break;
            case aix::fuse::OpType::Tanh:
                emitted.push_back("Tanh");
                break;
            default:
                emitted.push_back("Other");
                break;
        }
    };
    callbacks.finishFlush = [] {};

    aix::fuse::FuseConfig config;
    config.maxBufferSlots = 31;
    config.supportsStridedFusion = false;

    aix::fuse::FuseEngine engine(config, callbacks);

    std::array<float, 4> storageA{1.0f, 2.0f, 3.0f, 4.0f};
    std::array<float, 4> storageB{5.0f, 6.0f, 7.0f, 8.0f};
    std::array<float, 4> storageC{};
    std::array<float, 4> storageD{};
    std::array<float, 4> storageE{};

    DeviceTensorParams input0;
    input0.data = storageA.data();
    input0.dtype = aix::DataType::kFloat32;
    input0.isContiguous = true;
    input0.shape = {2, 2};
    input0.size = 4;
    input0.strides = {2, 1};

    DeviceTensorParams input1;
    input1.data = storageB.data();
    input1.dtype = aix::DataType::kFloat32;
    input1.isContiguous = false;
    input1.shape = {2, 2};
    input1.size = 4;
    input1.strides = {0, 1};

    DeviceTensorParams intermediate0;
    intermediate0.data = storageC.data();
    intermediate0.dtype = aix::DataType::kFloat32;
    intermediate0.isContiguous = true;
    intermediate0.shape = {2, 2};
    intermediate0.size = 4;
    intermediate0.strides = {2, 1};

    DeviceTensorParams intermediate1 = intermediate0;
    intermediate1.data = storageD.data();

    DeviceTensorParams output = intermediate0;
    output.data = storageE.data();

    engine.record(aix::fuse::OpType::Add, input0, input1, intermediate0);
    engine.record(aix::fuse::OpType::Exp, intermediate0, intermediate1);
    engine.record(aix::fuse::OpType::Tanh, intermediate1, output);
    engine.flush();

    CHECK(emitted == std::vector<std::string>{"Add", "Exp", "Tanh"});
}

TEST_CASE("DeviceMetal in place fusion respects prior writer order")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refMoment = TensorValue({1.0f, -2.0f, 3.0f, -4.0f}, {2, 2}, &refDevice);
    auto refGrad = TensorValue({0.5f, 1.0f, -1.5f, 2.0f}, {2, 2}, &refDevice);
    refMoment *= 0.9f;
    refMoment += 0.1f * refGrad;
    auto refOutput = refMoment / 0.5f;

    auto metalMoment = TensorValue({1.0f, -2.0f, 3.0f, -4.0f}, {2, 2}, device.get());
    auto metalGrad = TensorValue({0.5f, 1.0f, -1.5f, 2.0f}, {2, 2}, device.get());

    device->synchronize();

    metalMoment *= 0.9f;
    metalMoment += 0.1f * metalGrad;
    auto metalOutput = metalMoment / 0.5f;
    device->synchronize();

    CheckVectorApproxValues(metalMoment, refMoment);
    CheckVectorApproxValues(metalOutput, refOutput);
}

TEST_CASE("DeviceMetal stride argmaxTo parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.argmax(1, true);
    auto actual = metalSrc.argmax(1, true);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride sum parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.sum();
    auto actual = metalSrc.sum();
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride max parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.max();
    auto actual = metalSrc.max();
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride argmax parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.argmax();
    auto actual = metalSrc.argmax();
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride transpose parity with sliced source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                              &refDevice)
                      .slice(1, 0, 4, 2);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                                device.get())
                        .slice(1, 0, 4, 2);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.transpose(0, 1).contiguous();
    auto actual = metalSrc.transpose(0, 1).contiguous();
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride sliceSet parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refDst = TensorValue(0.0f, {3, 4}, &refDevice);
    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalDst = TensorValue(0.0f, {3, 4}, device.get());
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refDst.sliceSet(refSrc, 1, 1, 3, 1);
    auto actual = metalDst.sliceSet(metalSrc, 1, 1, 3, 1);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride sliceSet parity with destination view")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto metalBase = TensorValue(0.0f, {2, 3}, device.get());
    auto metalDst = metalBase.transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f}, {3, 1}, device.get());

    CHECK_FALSE(metalDst.isContiguous());

    metalDst.sliceSet(metalSrc, 1, 1, 2, 1, true);
    device->synchronize();

    auto expectedBase = TensorValue({0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f}, {2, 3}, &refDevice);
    auto expectedDst = expectedBase.transpose(0, 1);

    CheckVectorApproxValues(metalBase, expectedBase);
    CheckVectorApproxValues(metalDst, expectedDst);
}

TEST_CASE("DeviceMetal stride indexSelect parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
                               13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
                              {2, 3, 4}, &refDevice)
                      .transpose(0, 1);
    auto refIndices = TensorValue({1, 0}, {2}, &refDevice, DataType::kInt32);
    auto metalSrc = TensorValue({1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
                                 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
                                {2, 3, 4}, device.get())
                        .transpose(0, 1);
    auto metalIndices = TensorValue({1, 0}, {2}, device.get(), DataType::kInt32);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refSrc.indexSelect(1, refIndices);
    auto actual = metalSrc.indexSelect(1, metalIndices);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride indexSelect parity with strided indices")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                              &refDevice);
    auto refIndices = TensorValue({1, 9, 0, 7}, {4}, &refDevice, DataType::kInt32).slice(0, 0, 4, 2);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                                device.get());
    auto metalIndices = TensorValue({1, 9, 0, 7}, {4}, device.get(), DataType::kInt32).slice(0, 0, 4, 2);

    CHECK_FALSE(refIndices.isContiguous());
    CHECK_FALSE(metalIndices.isContiguous());

    auto expected = TensorValue({5.0f, 6.0f, 7.0f, 8.0f, 1.0f, 2.0f, 3.0f, 4.0f}, {2, 4}, &refDevice);
    auto actual = metalSrc.indexSelect(0, metalIndices);
    device->synchronize();

    CheckVectorApproxValues(refIndices.contiguous(), TensorValue({1, 0}, {2}, &refDevice, DataType::kInt32));
    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride indexAdd parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refDst = TensorValue(0.0f, {3, 4}, &refDevice);
    auto refIndices = TensorValue({2, 0}, {2}, &refDevice, DataType::kInt32);
    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {4, 2}, &refDevice).transpose(0, 1);
    auto metalDst = TensorValue(0.0f, {3, 4}, device.get());
    auto metalIndices = TensorValue({2, 0}, {2}, device.get(), DataType::kInt32);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {4, 2}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = refDst.indexAdd(0, refIndices, refSrc);
    auto actual = metalDst.indexAdd(0, metalIndices, metalSrc);
    device->synchronize();

    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride indexAdd parity with strided indices")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refDst = TensorValue(0.0f, {3, 2}, &refDevice);
    auto refIndices = TensorValue({2, 9, 0, 7}, {4}, &refDevice, DataType::kInt32).slice(0, 0, 4, 2);
    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, &refDevice);
    auto metalDst = TensorValue(0.0f, {3, 2}, device.get());
    auto metalIndices = TensorValue({2, 9, 0, 7}, {4}, device.get(), DataType::kInt32).slice(0, 0, 4, 2);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, device.get());

    CHECK_FALSE(refIndices.isContiguous());
    CHECK_FALSE(metalIndices.isContiguous());

    auto expected = TensorValue({3.0f, 4.0f, 0.0f, 0.0f, 1.0f, 2.0f}, {3, 2}, &refDevice);
    auto actual = metalDst.indexAdd(0, metalIndices, metalSrc);
    device->synchronize();

    CheckVectorApproxValues(refIndices.contiguous(), TensorValue({2, 0}, {2}, &refDevice, DataType::kInt32));
    CheckVectorApproxValues(actual, expected);
}

TEST_CASE("DeviceMetal stride tril parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = aix::tril(refSrc, -1);
    auto expectedSource = refSrc.contiguous();
    auto actual = aix::tril(metalSrc, -1);
    device->synchronize();

    CHECK(actual.storage() != metalSrc.storage());
    CheckVectorApproxValues(actual, expected);
    CheckVectorApproxValues(metalSrc, expectedSource);
}

TEST_CASE("DeviceMetal stride triu parity with transposed source")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice).transpose(0, 1);
    auto metalSrc = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);

    CHECK_FALSE(refSrc.isContiguous());
    CHECK_FALSE(metalSrc.isContiguous());

    auto expected = aix::triu(refSrc, 1);
    auto expectedSource = refSrc.contiguous();
    auto actual = aix::triu(metalSrc, 1);
    device->synchronize();

    CHECK(actual.storage() != metalSrc.storage());
    CheckVectorApproxValues(actual, expected);
    CheckVectorApproxValues(metalSrc, expectedSource);
}

TEST_CASE("DeviceMetal stride matmul parity with transposed lhs operand")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {3, 2}, &refDevice).transpose(0, 1);
    auto refRhs = TensorValue({7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 2}, &refDevice);
    auto metalLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {3, 2}, device.get()).transpose(0, 1);
    auto metalRhs = TensorValue({7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 2}, device.get());

    CHECK_FALSE(refLhs.isContiguous());
    CHECK_FALSE(metalLhs.isContiguous());

    auto expected = refLhs.matmul(refRhs);
    auto actual = metalLhs.matmul(metalRhs);
    device->synchronize();

    CHECK(verifyResults(expected, actual, EPSILON_MATMUL_F32_METAL));
}

TEST_CASE("DeviceMetal stride matmul parity with transposed rhs operand")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &refDevice);
    auto refRhs = TensorValue({7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f}, {4, 3},
                              &refDevice)
                      .transpose(0, 1);
    auto metalLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get());
    auto metalRhs = TensorValue({7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f},
                                {4, 3}, device.get())
                        .transpose(0, 1);

    CHECK_FALSE(refRhs.isContiguous());
    CHECK_FALSE(metalRhs.isContiguous());

    auto expected = refLhs.matmul(refRhs);
    auto actual = metalLhs.matmul(metalRhs);
    device->synchronize();

    CHECK(verifyResults(expected, actual, EPSILON_MATMUL_F32_METAL));
}

TEST_CASE("DeviceMetal stride matmul parity with M=1 transposed rhs operand")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {1, 4}, &refDevice);
    auto refRhs = TensorValue({1.0f, 5.0f, 9.0f, 2.0f, 6.0f, 10.0f, 3.0f, 7.0f, 11.0f, 4.0f, 8.0f, 12.0f}, {3, 4},
                              &refDevice)
                      .transpose(0, 1);
    auto metalLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {1, 4}, device.get());
    auto metalRhs = TensorValue({1.0f, 5.0f, 9.0f, 2.0f, 6.0f, 10.0f, 3.0f, 7.0f, 11.0f, 4.0f, 8.0f, 12.0f}, {3, 4},
                                device.get())
                        .transpose(0, 1);

    CHECK_FALSE(refRhs.isContiguous());
    CHECK_FALSE(metalRhs.isContiguous());

    auto expected = refLhs.matmul(refRhs);
    auto actual = metalLhs.matmul(metalRhs);
    device->synchronize();

    CHECK(verifyResults(expected, actual, EPSILON_MATMUL_F32_METAL));
}

TEST_CASE("DeviceMetal stride matmul parity with transposed lhs and rhs operands")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
    if (!device)
        return;

    auto refLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {4, 2}, &refDevice).transpose(0, 1);
    auto refRhs = TensorValue({9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f},
                              {3, 4}, &refDevice)
                      .transpose(0, 1);
    auto metalLhs = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {4, 2}, device.get()).transpose(0, 1);
    auto metalRhs = TensorValue({9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f},
                                {3, 4}, device.get())
                        .transpose(0, 1);

    CHECK_FALSE(refLhs.isContiguous());
    CHECK_FALSE(refRhs.isContiguous());
    CHECK_FALSE(metalLhs.isContiguous());
    CHECK_FALSE(metalRhs.isContiguous());

    auto expected = refLhs.matmul(refRhs);
    auto actual = metalLhs.matmul(metalRhs);
    device->synchronize();

    CHECK(verifyResults(expected, actual, EPSILON_MATMUL_F32_METAL));
}

TEST_CASE("DeviceRef Tests - createDevice")
{
    std::vector<aix::DeviceType> deviceTypes{aix::DeviceType::kRef, aix::DeviceType::kGPU_METAL};

    for (const auto type : deviceTypes)
    {
        auto device = aix::createDevice(type);
        if (!device)
            continue;
        CHECK(device->type() == type);
    }
}

TEST_CASE("DeviceRef Tests - Allocate")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testAllocate(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Add")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testAdd(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Sub")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testSub(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Neg")
{
    // For each available device, test negation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testNeg(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Sqrt")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testSqrt(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Sin")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testSin(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Cos")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testCos(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Tanh")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testTanh(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Log")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testLog(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Exp")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testExp(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Max")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testMax(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Argmax")
{
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testArgmax(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - ArgmaxIndices")
{
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testArgmaxIndices(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Argmax with dim")
{
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testArgmaxWithDim(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - ArgmaxIndices with dim")
{
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testArgmaxIndicesWithDim(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Max with dim")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testMaxWithDim(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Slice")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testSlice(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - SliceSet")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testSliceSet(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Tril")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testTril(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Triu")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testTriu(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Pow")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testPow(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Mul")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testMul(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Div")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testDiv(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - MatMul")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        for (size_t n = 1; n < 8; n += 2)
        {
            for (size_t i = 1; i < 8; i += 2)
            {
                for (size_t m = 1; m < 8; m += 2)
                {
                    auto device2 = aix::createDevice(deviceType);
                    CHECK(testMatMul(&*device2, n, i, m));
                }
            }
        }

        for (size_t m = 1; m <= 1024; m *= 2)
        {
            CHECK(testMatMul(&*device, m, m, m));
        }

        for (size_t m = 0; m < 100; ++m)
        {
            CHECK(testMatMul(&*device, 32 * randomInt(1, 5), 32 * randomInt(1, 5), 32 * randomInt(1, 5)));
        }

        CHECK(testMatMul(&*device, 257, 129, 513));
        CHECK(testMatMul(&*device, 258, 130, 514));
        CHECK(testMatMul(&*device, 256, 128, 512));
        CHECK(testMatMul(&*device, 255, 127, 511));
        CHECK(testMatMul(&*device, 254, 126, 510));

        CHECK(testMatMul(&*device, 129, 257, 513));
        CHECK(testMatMul(&*device, 130, 258, 514));
        CHECK(testMatMul(&*device, 128, 256, 512));
        CHECK(testMatMul(&*device, 127, 255, 511));
        CHECK(testMatMul(&*device, 126, 254, 510));

        CHECK(testMatMul(&*device, 257, 513, 129));
        CHECK(testMatMul(&*device, 258, 514, 130));
        CHECK(testMatMul(&*device, 256, 512, 128));
        CHECK(testMatMul(&*device, 255, 511, 127));
        CHECK(testMatMul(&*device, 254, 510, 126));

        CHECK(testMatMul(&*device, 129, 513, 257));
        CHECK(testMatMul(&*device, 130, 514, 258));
        CHECK(testMatMul(&*device, 128, 512, 256));
        CHECK(testMatMul(&*device, 127, 511, 255));
        CHECK(testMatMul(&*device, 126, 510, 254));

        CHECK(testMatMul(&*device, 513, 257, 129));
        CHECK(testMatMul(&*device, 514, 258, 130));
        CHECK(testMatMul(&*device, 512, 256, 128));
        CHECK(testMatMul(&*device, 511, 255, 127));
        CHECK(testMatMul(&*device, 510, 254, 126));

        CHECK(testMatMul(&*device, 513, 129, 257));
        CHECK(testMatMul(&*device, 514, 130, 258));
        CHECK(testMatMul(&*device, 512, 128, 256));
        CHECK(testMatMul(&*device, 511, 127, 255));
        CHECK(testMatMul(&*device, 510, 126, 254));
    }
}

TEST_CASE("DeviceRef Tests - Transpose2D")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        for (size_t n = 1; n < 8; n += 2)
        {
            for (size_t m = 1; m < 8; m += 2)
            {
                auto device2 = aix::createDevice(deviceType);
                CHECK(testTranspose2D(&*device2, n, m));
            }
        }

        CHECK(testTranspose2D(&*device, 129, 513));
        CHECK(testTranspose2D(&*device, 130, 514));
        CHECK(testTranspose2D(&*device, 128, 512));
        CHECK(testTranspose2D(&*device, 127, 511));
        CHECK(testTranspose2D(&*device, 126, 510));
    }
}

TEST_CASE("DeviceRef Tests - Transpose")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        for (size_t n = 0; n < 100; ++n)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testTranspose(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Permute")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        for (size_t n = 0; n < 100; ++n)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testPermute(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - Copy")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testCopy(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - Fill")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testFill(&*device2, size));
        }
    }
}

TEST_CASE("DeviceRef Tests - FillMin")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (auto size : testSizes)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testFillMin(&*device2, size));
        }
    }
}

TEST_CASE("Device Tests - reduceTo")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < 100; ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            testReduceTo(&*device2, static_cast<uint32_t>(i));
        }
    }
}

TEST_CASE("Device reduction API rejects unsupported operations modes and dtypes before mutation")
{
    DeviceRef ref;
    auto metal = createDevice(DeviceType::kGPU_METAL);
    for (Device* device : {static_cast<Device*>(&ref), metal.get()})
    {
        if (!device)
            continue;
        auto input = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device);
        auto output = TensorValue(99.0f, {2, 3}, device);
        device->synchronize();
        auto src = input.deviceParams();
        auto dst = output.deviceParams();
        dst.shape = {1, 3};
        dst.size = 3;
        const size_t axis[] = {0};
        auto rejected = [&](const DeviceTensorParams& source, const DeviceTensorParams& destination, ReduceOp op)
        {
            CHECK_THROWS_AS(device->reduce(source, destination, op, axis), std::invalid_argument);
            for (size_t i = 0; i < output.size(); ++i)
                CHECK(output.data<float>()[i] == 99);
        };

        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- Verify unknown operations are rejected.
        rejected(src, dst, static_cast<ReduceOp>(99));
        const size_t multiple[] = {0, 1};
        auto allDst = dst;
        allDst.shape = {1, 1};
        allDst.strides = {1, 1};
        allDst.size = 1;
        CHECK_THROWS_AS(device->argmax(src, allDst, multiple), std::invalid_argument);

        auto bad = src;
        bad.dtype = static_cast<DataType>(DataTypeCount);
        rejected(bad, dst, ReduceOp::kSum);
        bad = dst;
        bad.dtype = DataType::kInt32;
        rejected(src, bad, ReduceOp::kSum);
        rejected(src, bad, ReduceOp::kMax);
        CHECK_THROWS_AS(device->argmax(src, dst, axis), std::invalid_argument);

        uint8_t values[] = {1, 3, 3, 2};
        int32_t winner = -1;
        DeviceTensorParams valid{.data = values, .dtype = DataType::kUInt8, .shape = {4}, .size = 4, .strides = {1}};
        DeviceTensorParams indexDst{
            .data = &winner, .dtype = DataType::kInt32, .shape = {1}, .size = 1, .strides = {1}};
        device->argmax(valid, indexDst);
        CHECK(winner == 1);
    }
}

TEST_CASE("Device reduction maps offset multi-axis transpose and broadcast coordinates")
{
    DeviceRef device;
    float input[64];
    for (size_t i = 0; i < 64; ++i)
        input[i] = static_cast<float>(i);
    float output[24]{};
    DeviceTensorParams src{.data = input, .offset = 5, .shape = {2, 3, 4}, .size = 24, .strides = {12, 4, 1}};
    DeviceTensorParams dst{.data = output, .shape = {2, 1, 4}, .size = 8, .strides = {4, 4, 1}};
    size_t axis[] = {1};
    device.reduce(src, dst, ReduceOp::kSum, axis);
    for (size_t i = 0; i < 8; ++i)
        CHECK(output[i] == 27 + 36 * (i / 4) + 3 * (i % 4));

    const size_t axes[] = {2, 0};
    DeviceTensorParams destination{.data = output, .shape = {1, 3, 1}, .size = 3, .strides = {3, 1, 1}};
    std::fill_n(output, 3, 100);
    device.reduce(src, destination, ReduceOp::kSum, axes, true);
    for (size_t i = 0; i < 3; ++i)
        CHECK(output[i] == 200 + 32 * i);

    src = {.data = input, .isContiguous = false, .shape = {3, 2}, .size = 6, .strides = {1, 3}};
    dst = {.data = output, .shape = {3, 1}, .size = 3, .strides = {1, 1}};
    axis[0] = 1;
    device.reduce(src, dst, ReduceOp::kSum, axis);
    for (size_t i = 0; i < 3; ++i)
        CHECK(output[i] == 3 + 2 * i);
    src = {.data = input, .isContiguous = false, .shape = {2, 3}, .size = 6, .strides = {0, 1}};
    dst = {.data = output, .shape = {1, 3}, .size = 3, .strides = {3, 1}};
    axis[0] = 0;
    device.reduce(src, dst, ReduceOp::kSum, axis);
    for (size_t i = 0; i < 3; ++i)
        CHECK(output[i] == 2 * i);

    src = {.data = input, .shape = {2, 3}, .size = 6, .strides = {3, 1}};
    device.reduce(src, dst, ReduceOp::kSum, axis);
    for (size_t i = 0; i < 3; ++i)
        CHECK(output[i] == 3 + 2 * i);
    dst = {.data = output, .shape = {2, 1}, .size = 2, .strides = {1, 1}};
    axis[0] = 1;
    device.reduce(src, dst, ReduceOp::kSum, axis);
    CHECK(output[0] == 3);
    CHECK(output[1] == 12);
}

TEST_CASE("Device reduction handles no axes singleton scalar and high rank")
{
    DeviceRef device;
    float input[] = {1, 2, 3, 4};
    float output[4]{};
    DeviceTensorParams src{.data = input, .shape = {2, 1, 2}, .size = 4, .strides = {2, 2, 1}};
    DeviceTensorParams dst{.data = output, .shape = {2, 1, 2}, .size = 4, .strides = {2, 2, 1}};
    device.contiguous(src, dst);
    for (size_t i = 0; i < 4; ++i)
        CHECK(output[i] == input[i]);
    const size_t singleton[] = {1};
    std::fill_n(output, 4, 99);
    device.reduce(src, dst, ReduceOp::kSum, singleton);
    for (size_t i = 0; i < 4; ++i)
        CHECK(output[i] == input[i]);

    src = {.data = input, .size = 1};
    dst = {.data = output, .size = 1};
    output[0] = 99;
    device.reduce(src, dst, ReduceOp::kSum);
    CHECK(output[0] == 1);
    output[0] = 99;
    device.contiguous(src, dst);
    CHECK(output[0] == 1);

    src.shape.assign(17, 1);
    src.strides.assign(17, 1);
    dst.shape = src.shape;
    dst.strides = src.strides;
    output[0] = 99;
    device.reduce(src, dst, ReduceOp::kSum);
    CHECK(output[0] == 1);
}

TEST_CASE("DeviceMetal native reduction explicit route and dtype matrix")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    struct Fixture
    {
        Shape shape;
        Shape output;
        Index axes;
        std::vector<float> values;
        std::vector<float> sums;
        std::vector<float> maxima;
    };
    std::vector<Fixture> fixtures = {
        {{3, 8},
         {3, 1},
         {1},
         {1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 6, 3, 4, 5, 6},
         {20, 28, 36},
         {4, 5, 6}},
        {{3, 7}, {3, 1}, {1}, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}, {13, 14, 15}, {3, 3, 3}},
        {{5, 3}, {1, 3}, {0}, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}, {5, 10, 15}, {1, 2, 3}},
        {{2, 2}, {1, 2}, {0}, {1, 2, 3, 4}, {4, 6}, {3, 4}},
        {{2, 2}, {2, 1}, {1}, {1, 2, 3, 4}, {3, 7}, {2, 4}},
        {{2, 2, 2}, {1, 2, 1}, {2, 0}, {1, 2, 3, 4, 5, 6, 7, 8}, {14, 22}, {6, 8}},
        {{3, 4, 5}, {3, 1, 5}, {1}, {}, std::vector<float>(15, 10), std::vector<float>(15, 4)}};
    for (size_t i = 0; i < 60; ++i)
        fixtures.back().values.push_back(static_cast<float>((i / 5) % 4 + 1));
    for (size_t dtypeIndex = 1; dtypeIndex < DataTypeCount; ++dtypeIndex)
    {
        const auto dtype = static_cast<DataType>(dtypeIndex);
        for (const auto& fixture : fixtures)
        {
            CAPTURE(dtypeIndex);
            CAPTURE(fixture.shape);
            CAPTURE(fixture.axes);
            auto src = TensorValue(fixture.values.data(), fixture.values.size(), DataType::kFloat32, fixture.shape,
                                   device.get(), dtype);
            auto dst = TensorValue(99.0f, fixture.output, device.get(), dtype);
            for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
            {
                const auto& values = op == ReduceOp::kSum ? fixture.sums : fixture.maxima;
                dst.fill(isIntegralDataType(dtype) ? 99.0f : std::numeric_limits<float>::quiet_NaN());
                device->reduce(src.deviceParams(), dst.deviceParams(), op, fixture.axes);
                device->synchronize();
                auto overwritten = dst.to(&reference).to(DataType::kFloat32);
                for (size_t i = 0; i < values.size(); ++i)
                    CHECK(overwritten.data<float>()[i] == values[i]);
                std::vector<float> seeds(values.size());
                for (size_t i = 0; i < seeds.size(); ++i)
                    seeds[i] = static_cast<float>(i + 1);
                dst = TensorValue(seeds.data(), seeds.size(), DataType::kFloat32, fixture.output, device.get(), dtype);
                for (size_t call = 1; call <= 2; ++call)
                {
                    device->reduce(src.deviceParams(), dst.deviceParams(), op, fixture.axes, true);
                    device->synchronize();
                    auto actual = dst.to(&reference).to(DataType::kFloat32);
                    for (size_t i = 0; i < values.size(); ++i)
                    {
                        CHECK(actual.data<float>()[i] ==
                              (op == ReduceOp::kSum ? seeds[i] + call * values[i] : std::max(seeds[i], values[i])));
                    }
                }
            }
        }
    }
}

TEST_CASE("DeviceMetal native reduction max preserves integer minimum identities")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    struct LimitCase
    {
        DataType dtype;
        int64_t minimum;
    };
    const LimitCase cases[] = {{DataType::kInt64, std::numeric_limits<int64_t>::lowest()},
                               {DataType::kInt32, std::numeric_limits<int32_t>::lowest()},
                               {DataType::kInt16, std::numeric_limits<int16_t>::lowest()},
                               {DataType::kInt8, std::numeric_limits<int8_t>::lowest()},
                               {DataType::kUInt8, 0}};
    for (const auto& [dtype, minimum] : cases)
    {
        CAPTURE(static_cast<size_t>(dtype));
        auto broadcast = TensorValue(&minimum, 1, DataType::kInt64, {}, device.get(), dtype).broadcastTo({3, 4});
        auto dense = broadcast.contiguous();
        auto scalarInner = dense.reshape({4, 3});
        for (const auto* src : {&broadcast, &dense, &scalarInner})
        {
            for (size_t axis : {size_t{0}, size_t{1}})
            {
                auto output = src->shape();
                output[axis] = 1;
                auto dst = TensorValue(99, output, device.get(), dtype);
                const size_t axes[] = {axis};
                device->reduce(src->deviceParams(), dst.deviceParams(), ReduceOp::kMax, axes);
                device->synchronize();
                auto actual = dst.to(&reference).to(DataType::kInt64);
                for (size_t i = 0; i < actual.size(); ++i)
                    CHECK(actual.data<int64_t>()[i] == minimum);
            }
        }
    }
}

TEST_CASE("DeviceMetal native reduction global noaxis singleton and layout routes")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    for (size_t dtypeIndex = 1; dtypeIndex < DataTypeCount; ++dtypeIndex)
    {
        const auto dtype = static_cast<DataType>(dtypeIndex);
        CAPTURE(dtypeIndex);
        auto base = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                                device.get(), dtype);
        const size_t axis[] = {1};
        for (const auto& src : {base.slice(0, 1, 3), base.slice(0, 1, 3).slice(1, 0, 4, 2), base.transpose(0, 1)})
        {
            Shape output = src.shape();
            output[1] = 1;
            auto dst = TensorValue(99.0f, output, device.get(), dtype);
            device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis);
            device->synchronize();
            const std::vector<float> values = src.shape()[0] == 4 ? std::vector<float>{15, 18, 21, 24}
                                                                  : (src.shape()[1] == 2 ? std::vector<float>{12, 20}
                                                                                         : std::vector<float>{26, 42});
            CheckVectorApproxValues(dst, TensorValue(values.data(), values.size(), DataType::kFloat32, output,
                                                     &reference, dtype));
            for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
            {
                auto copied = TensorValue(99.0f, src.shape(), device.get(), dtype);
                device->contiguous(src.deviceParams(), copied.deviceParams());
                device->synchronize();
                auto hostSource = src.contiguous();
                device->synchronize();
                CheckVectorApproxValues(copied, hostSource);
                if (op == ReduceOp::kSum)
                    device->add(src.deviceParams(), copied.deviceParams(), copied.deviceParams());
                device->synchronize();
                auto expected = hostSource.to(&reference);
                if (op == ReduceOp::kSum)
                    expected += expected;
                CheckVectorApproxValues(copied, expected);
            }
        }
        auto global = TensorValue(99.0f, {1, 1}, device.get(), dtype);
        for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
        {
            device->reduce(base.deviceParams(), global.deviceParams(), op);
            device->synchronize();
            CHECK(global.to(&reference).to(DataType::kFloat32).data<float>()[0] == (op == ReduceOp::kSum ? 78 : 12));
            global = TensorValue(1.0f, {1, 1}, device.get(), dtype);
            device->reduce(base.deviceParams(), global.deviceParams(), op, {}, true);
            device->synchronize();
            CHECK(global.to(&reference).to(DataType::kFloat32).data<float>()[0] == (op == ReduceOp::kSum ? 79 : 12));
        }
        auto singleton = TensorValue({2.0f, 5.0f}, {2, 1}, device.get(), dtype);
        auto dst = TensorValue(99.0f, {2, 1}, device.get(), dtype);
        device->reduce(singleton.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis);
        device->synchronize();
        CheckVectorApproxValues(dst, singleton);
    }
}

TEST_CASE("DeviceMetal native reduction global stages use separate input and output buffers")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;

    // More than 1024 squared elements forces a multi-threadgroup intermediate sum/max stage.
    // Debug builds reject overlapping stage bindings even when GPU scheduling hides corruption.
    std::vector<int32_t> values(size_t{2} * 1024 * 1024, 0);
    values[1] = 7;
    auto src = TensorValue(values.data(), values.size(), DataType::kInt32, {values.size()}, device.get(),
                           DataType::kInt32);
    auto dst = TensorValue(99, {1}, device.get(), DataType::kInt32);

    SUBCASE("sum")
    {
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum);
        device->synchronize();
        CHECK(dst.data<int32_t>()[0] == 7);
    }
    SUBCASE("max")
    {
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax);
        device->synchronize();
        CHECK(dst.data<int32_t>()[0] == 7);
    }
    SUBCASE("argmax")
    {
        device->argmax(src.deviceParams(), dst.deviceParams());
        device->synchronize();
        CHECK(dst.data<int32_t>()[0] == 1);
    }
}

TEST_CASE("DeviceMetal native reduction global stage buffers preserve singleton and staged results across dtypes")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    for (size_t dtypeIndex = 1; dtypeIndex < DataTypeCount; ++dtypeIndex)
    {
        const auto dtype = static_cast<DataType>(dtypeIndex);
        for (size_t count : {size_t{1}, size_t{1024}, size_t{2048}})
        {
            CAPTURE(dtypeIndex);
            CAPTURE(count);
            std::vector<float> values(count, 0.0f);
            values[count / 2] = 7.0f;
            auto src = TensorValue(values.data(), values.size(), DataType::kFloat32, {count}, device.get(), dtype);
            auto sum = TensorValue(99.0f, {1}, device.get(), dtype);
            auto max = TensorValue(99.0f, {1}, device.get(), dtype);
            auto index = TensorValue(99, {1}, device.get(), DataType::kInt32);
            device->reduce(src.deviceParams(), sum.deviceParams(), ReduceOp::kSum);
            device->reduce(src.deviceParams(), max.deviceParams(), ReduceOp::kMax);
            device->argmax(src.deviceParams(), index.deviceParams());
            device->synchronize();
            CHECK(sum.to(&reference).to(DataType::kFloat32).data<float>()[0] == 7.0f);
            CHECK(max.to(&reference).to(DataType::kFloat32).data<float>()[0] == 7.0f);
            CHECK(index.data<int32_t>()[0] == static_cast<int32_t>(count / 2));
        }
    }
}

TEST_CASE("DeviceMetal native reduction global stages include partial threadgroup tails")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    for (size_t dtypeIndex = 1; dtypeIndex < DataTypeCount; ++dtypeIndex)
    {
        const auto dtype = static_cast<DataType>(dtypeIndex);
        // The largest input also produces a partial intermediate stage at a 1024-thread dispatch width.
        for (size_t count : {size_t{1025}, size_t{1031}, size_t{2049}, size_t{2051}, size_t{1024} * 1025})
        {
            CAPTURE(dtypeIndex);
            CAPTURE(count);
            std::vector<float> values(count, 0.0f);
            values.back() = 7.0f;
            auto src = TensorValue(values.data(), values.size(), DataType::kFloat32, {count}, device.get(), dtype);
            auto sum = TensorValue(99.0f, {1}, device.get(), dtype);
            auto max = TensorValue(99.0f, {1}, device.get(), dtype);
            auto index = TensorValue(99, {1}, device.get(), DataType::kInt32);
            device->reduce(src.deviceParams(), sum.deviceParams(), ReduceOp::kSum);
            device->reduce(src.deviceParams(), max.deviceParams(), ReduceOp::kMax);
            device->argmax(src.deviceParams(), index.deviceParams());
            device->synchronize();
            CHECK(sum.to(&reference).to(DataType::kFloat32).data<float>()[0] == 7.0f);
            CHECK(max.to(&reference).to(DataType::kFloat32).data<float>()[0] == 7.0f);
            CHECK(index.data<int32_t>()[0] == static_cast<int32_t>(count - 1));
        }
    }
}

TEST_CASE("DeviceMetal native reduction partial tails honor source offsets and strides")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    constexpr size_t count = 2051;
    for (ssize_t step : {1, 2})
    {
        CAPTURE(step);
        std::vector<int32_t> values(count * step + 2, 99);
        for (size_t i = 0; i < count; ++i)
            values[1 + i * step] = 0;
        values[1 + (count - 1) * step] = 7;
        auto src = TensorValue(values.data(), values.size(), DataType::kInt32, {values.size()}, device.get(),
                               DataType::kInt32)
                       .slice(0, 1, 1 + count * step, step);
        auto sum = TensorValue(99, {1}, device.get(), DataType::kInt32);
        auto max = TensorValue(99, {1}, device.get(), DataType::kInt32);
        auto index = TensorValue(99, {1}, device.get(), DataType::kInt32);
        auto mask = TensorValue(99, {count}, device.get(), DataType::kInt32);
        device->reduce(src.deviceParams(), sum.deviceParams(), ReduceOp::kSum);
        device->reduce(src.deviceParams(), max.deviceParams(), ReduceOp::kMax);
        device->argmax(src.deviceParams(), index.deviceParams());
        device->argmaxMask(src.deviceParams(), mask.deviceParams());
        device->synchronize();
        CHECK(sum.data<int32_t>()[0] == 7);
        CHECK(max.data<int32_t>()[0] == 7);
        CHECK(index.data<int32_t>()[0] == static_cast<int32_t>(count - 1));
        for (size_t i = 0; i < count; ++i)
            CHECK(mask.data<int32_t>()[i] == (i == count - 1 ? 1 : 0));
    }
}

TEST_CASE("DeviceMetal native reduction global stage buffers survive queued consumers and temporary retirement")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    constexpr size_t count = 2048;
    std::vector<float> values(count, 0.0f);
    values[17] = 3.0f;
    values.back() = 2.0f;
    auto left = TensorValue(values.data(), values.size(), DataType::kFloat32, {count}, device.get());
    values[17] = 2.0f;
    values.back() = 3.0f;
    auto right = TensorValue(values.data(), values.size(), DataType::kFloat32, {count}, device.get());
    auto sum = TensorValue(99.0f, {1}, device.get());
    auto max = TensorValue(99.0f, {1}, device.get());
    auto index = TensorValue(99, {1}, device.get(), DataType::kInt32);
    std::vector<TensorValue> sums;
    std::vector<TensorValue> maxima;
    std::vector<TensorValue> indices;
    for (size_t i = 0; i < 96; ++i)
    {
        auto produced = (i % 2 == 0 ? left : right) + TensorValue(static_cast<float>(i), {}, device.get());
        device->reduce(produced.deviceParams(), sum.deviceParams(), ReduceOp::kSum);
        sums.push_back(sum + sum);
        device->reduce(produced.deviceParams(), max.deviceParams(), ReduceOp::kMax);
        maxima.push_back(max + max);
        device->argmax(produced.deviceParams(), index.deviceParams());
        indices.push_back(index + index);
    }
    device->synchronize();
    for (size_t i = 0; i < sums.size(); ++i)
    {
        CAPTURE(i);
        CHECK(sums[i].data<float>()[0] == 2 * (5 + count * i));
        CHECK(maxima[i].data<float>()[0] == 2 * (3 + i));
        CHECK(indices[i].data<int32_t>()[0] == 2 * (i % 2 == 0 ? 17 : count - 1));
    }
}

TEST_CASE("DeviceMetal native reduction logical argmax coordinates")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    const size_t axis[] = {1};
    for (size_t dtypeIndex = 1; dtypeIndex < DataTypeCount; ++dtypeIndex)
    {
        CAPTURE(dtypeIndex);
        const auto dtype = static_cast<DataType>(dtypeIndex);
        auto src = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get(), dtype).transpose(0, 1);
        auto dst = TensorValue(99, {3, 1}, device.get(), DataType::kInt32);
        device->argmax(src.deviceParams(), dst.deviceParams(), axis);
        device->synchronize();
        CHECK(dst.data<int32_t>()[0] == 1);
        CHECK(dst.data<int32_t>()[1] == 0);
        CHECK(dst.data<int32_t>()[2] == 1);
        argmaxAxis(*device, src.deviceParams(), dst.deviceParams(), 1);
        device->synchronize();
        CHECK(dst.data<int32_t>()[0] == 1);
        CHECK(dst.data<int32_t>()[1] == 0);
        CHECK(dst.data<int32_t>()[2] == 1);
        auto global = TensorValue(99, {1, 1}, device.get(), DataType::kInt32);
        device->argmax(src.deviceParams(), global.deviceParams());
        device->synchronize();
        CHECK(global.data<int32_t>()[0] == 2);
        auto broadcast = TensorValue({1.0f, 8.0f, 3.0f}, {3, 1}, device.get(), dtype).broadcastTo({3, 2});
        device->argmax(broadcast.deviceParams(), dst.deviceParams(), axis);
        device->synchronize();
        for (size_t i = 0; i < 3; ++i)
            CHECK(dst.data<int32_t>()[i] == 0);
        auto sums = TensorValue(99.0f, {3, 1}, device.get(), dtype);
        device->reduce(broadcast.deviceParams(), sums.deviceParams(), ReduceOp::kSum, axis);
        device->synchronize();
        CHECK(sums.dataType() == dtype);
        DeviceRef reference;
        CheckVectorApproxValues(sums, TensorValue({2.0f, 16.0f, 6.0f}, {3, 1}, &reference, dtype));
    }
}

#if defined(__APPLE__) && defined(__arm64__)
TEST_CASE("DeviceMetal native reduction stays deferred and falls back with explicit metadata")
{
    class InspectableDevice : public aix::metal::DeviceMetal
    {
    public:
        void synchronize() override
        {
            ++synchronizations;
            DeviceMetal::synchronize();
        }
        size_t synchronizations{0};
    } device;
    DeviceRef reference;
    const size_t axis[] = {1};
    auto src = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &device).transpose(0, 1);
    auto dst = TensorValue(99, {3, 1}, &device, DataType::kInt32);
    device.argmax(src.deviceParams(), dst.deviceParams(), axis);
    auto broadcast = TensorValue(5.0f, {3, 1}, &device).broadcastTo({3, 2});
    device.argmax(broadcast.deviceParams(), dst.deviceParams(), axis);
    const size_t multiple[] = {0, 1};
    auto allDst = dst.deviceParams();
    allDst.shape = {1, 1};
    allDst.strides = {1, 1};
    allDst.size = 1;
    CHECK_THROWS_AS(device.argmax(src.deviceParams(), allDst, multiple), std::invalid_argument);
    CHECK(device.synchronizations == 0);
    device.synchronize();
    for (size_t i = 0; i < 3; ++i)
        CHECK(dst.data<int32_t>()[i] == 0);

    // Non-device destinations must complete pending GPU producers before native Ref fallback.
    auto hostIndices = TensorValue(99, {3, 1}, &reference, DataType::kInt32);
    auto produced = src + TensorValue(1.0f, {}, &device);
    device.argmax(produced.deviceParams(), hostIndices.deviceParams(), axis);
    CHECK(device.synchronizations == 2);
    CHECK(hostIndices.data<int32_t>()[0] == 1);
    CHECK(hostIndices.data<int32_t>()[1] == 0);
    CHECK(hostIndices.data<int32_t>()[2] == 1);

    const double values[] = {1, 8, 3, 4, 5, 6};
    auto doubles = TensorValue(values, 6, DataType::kFloat64, {2, 3}, &reference).transpose(0, 1);
    device.argmax(doubles.deviceParams(), hostIndices.deviceParams(), axis);
    CHECK(device.synchronizations == 3);
    CHECK(hostIndices.data<int32_t>()[0] == 1);
    CHECK(hostIndices.data<int32_t>()[1] == 0);
    CHECK(hostIndices.data<int32_t>()[2] == 1);

    Shape shape(17, 1);
    shape.front() = shape.back() = 2;
    auto highRank = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, shape, &device);
    shape.front() = shape.back() = 1;
    auto total = TensorValue(99.0f, shape, &device);
    const size_t mixed[] = {16, 0};
    device.reduce(highRank.deviceParams(), total.deviceParams(), ReduceOp::kSum, mixed);
    CHECK(device.synchronizations == 4);
    CHECK(total.data<float>()[0] == 10);
    // Axis argmax has no fixed-rank coordinate array and need not take the shape-kernel fallback.
    shape.front() = 2;
    auto highIndices = TensorValue(99, shape, &device, DataType::kInt32);
    auto transposed = highRank.transpose(0, 16);
    const size_t last[] = {16};
    device.argmax(transposed.deviceParams(), highIndices.deviceParams(), last);
    CHECK(device.synchronizations == 4);
    device.synchronize();
    CHECK(highIndices.data<int32_t>()[0] == 1);
    CHECK(highIndices.data<int32_t>()[1] == 1);
}

TEST_CASE("DeviceMetal Tensor shape lowering uses canonical native accumulation")
{
    class InspectableDevice : public aix::metal::DeviceMetal
    {
    public:
        void synchronize() override
        {
            ++synchronizations;
            DeviceMetal::synchronize();
        }
        size_t synchronizations{0};
    } device;
    auto input = TensorValue({2048.0f, 2048.0f, 2048.0f, 2048.0f, 1.0f, 1.0f, 1.0f, 1.0f, -2048.0f, -2048.0f, -2048.0f,
                              -2048.0f},
                             {3, 4}, &device, DataType::kFloat16);
    auto produced = input + TensorValue(0.0f, {}, &device, DataType::kFloat16);
    auto lowerRank = produced.sum({0}, true).reshape({4});
    auto canonical = TensorValue(0.0f, {1, 4}, &device, DataType::kFloat16);
    const size_t axis[] = {0};
    device.reduce(produced.deviceParams(), canonical.deviceParams(), ReduceOp::kSum, axis, true);
    CHECK(device.synchronizations == 0);
    device.synchronize();
    for (size_t i = 0; i < canonical.size(); ++i)
    {
        CHECK(static_cast<float>(lowerRank.data<float16_t>()[i]) == 1.0f);
        CHECK(lowerRank.data<float16_t>()[i] == canonical.data<float16_t>()[i]);
    }

    auto highRankSource = input.reshape(Shape{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4});
    SIndex axes(16);
    std::iota(axes.begin(), axes.end(), 0);
    auto highRankResult = highRankSource.sum(axes, true).reshape({4});
    CHECK(device.synchronizations == 2);
    for (size_t i = 0; i < highRankResult.size(); ++i)
        CHECK(static_cast<float>(highRankResult.data<float16_t>()[i]) == 0.0f);
}
#endif

TEST_CASE("DeviceMetal native reduction queued combine consumers and temporary retirement")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    auto dst = TensorValue(3.0f, {2, 1}, device.get());
    std::vector<TensorValue> consumers;
    const size_t axis[] = {1};
    for (size_t i = 0; i < 96; ++i)
    {
        auto src = TensorValue(1.0f, {2, 8}, device.get());
        auto produced = (src + src) * src;
        device->reduce(produced.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis, true);
        consumers.push_back(dst + dst);
        dst += TensorValue(1.0f, {2, 1}, device.get());
    }
    device->synchronize();
    for (size_t i = 0; i < consumers.size(); ++i)
    {
        for (size_t j = 0; j < 2; ++j)
            CHECK(consumers[i].data<float>()[j] == 2 * (19 + 17 * i));
    }
    for (size_t i = 0; i < 2; ++i)
        CHECK(dst.data<float>()[i] == 1635);
}

TEST_CASE("DeviceMetal native reduction queues overwrite and accumulation with pending consumers")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    const size_t axis[] = {1};
    for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
    {
        CAPTURE(static_cast<size_t>(op));
        auto dst = TensorValue(3.0f, {2, 1}, device.get());
        std::vector<TensorValue> before;
        std::vector<TensorValue> after;
        for (size_t i = 0; i < 96; ++i)
        {
            auto src = TensorValue(1.0f, {2, 8}, device.get());
            auto produced = (src + src) * src;
            before.push_back(dst + dst);
            device->reduce(produced.deviceParams(), dst.deviceParams(), op, axis);
            after.push_back(dst + dst);
            device->reduce(produced.deviceParams(), dst.deviceParams(), op, axis, true);
            dst += TensorValue(1.0f, {2, 1}, device.get());
        }
        device->synchronize();
        const float finalValue = op == ReduceOp::kSum ? 33 : 3;
        for (size_t i = 0; i < before.size(); ++i)
        {
            for (size_t j = 0; j < dst.size(); ++j)
            {
                CHECK(before[i].data<float>()[j] == (i == 0 ? 6 : 2 * finalValue));
                CHECK(after[i].data<float>()[j] == (op == ReduceOp::kSum ? 32 : 4));
            }
        }
        for (size_t i = 0; i < dst.size(); ++i)
            CHECK(dst.data<float>()[i] == finalValue);
    }
}

TEST_CASE("DeviceMetal native reduction preserves accumulator and destination combination order")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    DeviceRef reference;
    const size_t axis[] = {1};
    for (auto dtype : {DataType::kFloat16, DataType::kBFloat16})
    {
        const float large = dtype == DataType::kFloat16 ? 2048.0f : 256.0f;
        auto src = TensorValue({large, -large, 1.0f, 1.0f}, {1, 4}, device.get(), dtype);
        auto global = TensorValue(99.0f, {1, 1}, device.get(), dtype);
        auto shaped = TensorValue(99.0f, {1, 1}, device.get(), dtype);
        device->reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kSum);
        device->reduce(src.deviceParams(), shaped.deviceParams(), ReduceOp::kSum, axis);
        device->synchronize();
        CHECK(global.to(&reference).to(DataType::kFloat32).data<float>()[0] == 1);
        CHECK(shaped.to(&reference).to(DataType::kFloat32).data<float>()[0] == 2);
    }

    const float large = 0x1p24f;
    auto inner = TensorValue({large, 1.0f, -large}, {1, 3}, device.get());
    auto outer = TensorValue({large, 1.0f, -large}, {3, 1}, device.get());
    auto strided = outer.broadcastTo({3, 2});
    auto vector = TensorValue({large, 1.0f, -large, 1.0f}, {1, 4}, device.get());
    auto innerDst = TensorValue(1.0f, {1, 1}, device.get());
    auto outerDst = TensorValue(1.0f, {1, 1}, device.get());
    auto stridedDst = TensorValue(1.0f, {1, 2}, device.get());
    auto vectorDst = TensorValue(1.0f, {1, 1}, device.get());
    const size_t first[] = {0};
    device->reduce(inner.deviceParams(), innerDst.deviceParams(), ReduceOp::kSum, axis, true);
    device->reduce(outer.deviceParams(), outerDst.deviceParams(), ReduceOp::kSum, first, true);
    device->reduce(strided.deviceParams(), stridedDst.deviceParams(), ReduceOp::kSum, first, true);
    device->reduce(vector.deviceParams(), vectorDst.deviceParams(), ReduceOp::kSum, axis, true);
    device->synchronize();
    CHECK(innerDst.data<float>()[0] == 2);
    CHECK(outerDst.data<float>()[0] == 0);
    CHECK(stridedDst.data<float>()[0] == 0);
    CHECK(stridedDst.data<float>()[1] == 0);
    CHECK(vectorDst.data<float>()[0] == 2);

    std::vector<float> values(25, 99.0f);
    for (size_t i = 1; i < values.size(); ++i)
        values[i] = static_cast<float>((i - 1) % 4 + 1);
    auto storage = TensorValue(values.data(), values.size(), DataType::kFloat32, {25}, device.get());
    auto offset = storage.deviceParams();
    offset.offset = 1;
    offset.shape = {3, 8};
    offset.strides = {8, 1};
    offset.size = 24;
    auto offsetDst = TensorValue(99.0f, {3, 1}, device.get());
    for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
    {
        device->reduce(offset, offsetDst.deviceParams(), op, axis);
        device->synchronize();
        for (size_t i = 0; i < 3; ++i)
            CHECK(offsetDst.data<float>()[i] == (op == ReduceOp::kSum ? 20 : 4));
    }
}

TEST_CASE("DeviceMetal native reduction propagates max special values and retains argmax staged ties")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    const size_t axis[] = {1};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    auto src = TensorValue({nan, 3.0f, 2.0f, -0.0f, 0.0f, -0.0f}, {2, 3}, device.get());
    auto dst = TensorValue(-10.0f, {2, 1}, device.get());
    device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, axis, true);
    auto infinities = TensorValue({-infinity, -infinity}, {1, 2}, device.get());
    auto global = TensorValue(99.0f, {1, 1}, device.get());
    auto shaped = TensorValue(99.0f, {1, 1}, device.get());
    device->reduce(infinities.deviceParams(), global.deviceParams(), ReduceOp::kMax);
    device->reduce(infinities.deviceParams(), shaped.deviceParams(), ReduceOp::kMax, axis);
    device->synchronize();
    CHECK(std::isnan(dst.data<float>()[0]));
    CHECK(dst.data<float>()[1] == 0);
    CHECK_FALSE(std::signbit(dst.data<float>()[1]));
    CHECK(global.data<float>()[0] == -infinity);
    CHECK(shaped.data<float>()[0] == -infinity);

    {
        auto copied = TensorValue(99.0f, src.shape(), device.get());
        device->contiguous(src.deviceParams(), copied.deviceParams());
        device->synchronize();
        for (size_t i = 0; i < src.size(); ++i)
        {
            CHECK(std::bit_cast<uint32_t>(copied.data<float>()[i]) == std::bit_cast<uint32_t>(src.data<float>()[i]));
        }
    }

    std::vector<float> values(2051, 1.0f);
    values[1023] = values[2049] = 8.0f;
    auto tied = TensorValue(values.data(), values.size(), DataType::kFloat32, {1, values.size()}, device.get());
    auto index = TensorValue(99, {1, 1}, device.get(), DataType::kInt32);
    device->argmax(tied.deviceParams(), index.deviceParams());
    device->synchronize();
    CHECK(index.data<int32_t>()[0] == 1023);
    device->argmax(tied.deviceParams(), index.deviceParams(), axis);
    device->synchronize();
    CHECK(index.data<int32_t>()[0] == 1023);
}

TEST_CASE("DeviceRef native reduction explicit mixed equal and singleton axes")
{
    DeviceRef device;
    auto src = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {2, 2, 2}, &device);
    const size_t mixed[] = {2, 0};
    auto dst = TensorValue(100.0f, {1, 2, 1}, &device);
    device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, mixed);
    CheckVectorApproxValues(dst, TensorValue({14.0f, 22.0f}, {1, 2, 1}, &device));
    device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, mixed, true);
    CheckVectorApproxValues(dst, TensorValue({28.0f, 44.0f}, {1, 2, 1}, &device));
    device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, mixed);
    CheckVectorApproxValues(dst, TensorValue({6.0f, 8.0f}, {1, 2, 1}, &device));

    const size_t first[] = {0};
    const size_t middle[] = {1};
    auto outer = TensorValue(100.0f, {1, 2, 2}, &device);
    auto inner = TensorValue(100.0f, {2, 1, 2}, &device);
    device.reduce(src.deviceParams(), outer.deviceParams(), ReduceOp::kSum, first);
    device.reduce(src.deviceParams(), inner.deviceParams(), ReduceOp::kSum, middle);
    CheckVectorApproxValues(outer, TensorValue({6.0f, 8.0f, 10.0f, 12.0f}, {1, 2, 2}, &device));
    CheckVectorApproxValues(inner, TensorValue({4.0f, 6.0f, 12.0f, 14.0f}, {2, 1, 2}, &device));

    auto singleton = TensorValue({1.0f, 2.0f, 3.0f, 4.0f}, {2, 1, 2}, &device);
    for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
    {
        device.reduce(singleton.deviceParams(), inner.deviceParams(), op, middle);
        CheckVectorApproxValues(inner, singleton);
    }
}

TEST_CASE("DeviceRef native reduction all dtypes overwrite combine and no axes")
{
    DeviceRef device;
    const size_t axis[] = {1};
    for (size_t i = 0; i < DataTypeCount; ++i)
    {
        CAPTURE(i);
        const auto dtype = static_cast<DataType>(i);
        auto src = TensorValue({1.0f, 7.0f, 7.0f, 4.0f, 7.0f, 2.0f}, {2, 3}, &device, dtype);
        auto dst = TensorValue(99.0f, {2, 1}, &device, dtype);
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis);
        CheckVectorApproxValues(dst, TensorValue({15.0f, 13.0f}, {2, 1}, &device, dtype));
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis, true);
        CheckVectorApproxValues(dst, TensorValue({30.0f, 26.0f}, {2, 1}, &device, dtype));

        dst = TensorValue({3.0f, 9.0f}, {2, 1}, &device, dtype);
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, axis, true);
        CheckVectorApproxValues(dst, TensorValue({7.0f, 9.0f}, {2, 1}, &device, dtype));
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, axis);
        CheckVectorApproxValues(dst, TensorValue({7.0f, 7.0f}, {2, 1}, &device, dtype));

        auto global = TensorValue(99.0f, {1, 1}, &device, dtype);
        device.reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kSum);
        CHECK(global.to(DataType::kFloat64).data<double>()[0] == 28);
        device.reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kSum, {}, true);
        CHECK(global.to(DataType::kFloat64).data<double>()[0] == 56);
        device.reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kMax);
        CHECK(global.to(DataType::kFloat64).data<double>()[0] == 7);
        device.reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kMax, {}, true);
        CHECK(global.to(DataType::kFloat64).data<double>()[0] == 7);

        auto indices = TensorValue(99, {2, 1}, &device, DataType::kInt32);
        device.argmax(src.deviceParams(), indices.deviceParams(), axis);
        CHECK(indices.data<int32_t>()[0] == 1);
        CHECK(indices.data<int32_t>()[1] == 1);
        auto index = TensorValue(99, {1, 1}, &device, DataType::kInt32);
        device.argmax(src.deviceParams(), index.deviceParams());
        CHECK(index.data<int32_t>()[0] == 1);

        auto copied = TensorValue(99.0f, src.shape(), &device, dtype);
        for (auto op : {ReduceOp::kSum, ReduceOp::kMax})
        {
            device.contiguous(src.deviceParams(), copied.deviceParams());
            CheckVectorApproxValues(copied, src);
            if (op == ReduceOp::kSum)
                device.add(src.deviceParams(), copied.deviceParams(), copied.deviceParams());
            CheckVectorApproxValues(copied, op == ReduceOp::kSum ? TensorValue({2.0f, 14.0f, 14.0f, 8.0f, 14.0f, 4.0f},
                                                                               src.shape(), &device, dtype)
                                                                 : src);
        }
    }
}

TEST_CASE("DeviceRef native reduction retains input precision and destination first order")
{
    DeviceRef device;
    const size_t axis[] = {0};
    const std::pair<DataType, double> cases[] = {{DataType::kFloat16, 0x1p11},
                                                 {DataType::kBFloat16, 0x1p8},
                                                 {DataType::kFloat32, 0x1p24},
                                                 {DataType::kFloat64, 0x1p53}};
    for (const auto& [dtype, large] : cases)
    {
        CAPTURE(static_cast<size_t>(dtype));
        const double values[] = {large, large, 1, 1, -large, -large};
        auto src = TensorValue(values, 6, DataType::kFloat64, {3, 2}, &device, dtype);
        for (bool mode : {false, true})
        {
            auto dst = TensorValue(1.0f, {1, 2}, &device, dtype);
            device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis, mode);
            auto actual = dst.to(DataType::kFloat64);
            CHECK(actual.data<double>()[0] == 0);
            CHECK(actual.data<double>()[1] == 0);
            auto global = TensorValue(1.0f, {1, 1}, &device, dtype);
            device.reduce(src.deviceParams(), global.deviceParams(), ReduceOp::kSum, {}, mode);
            CHECK(global.to(DataType::kFloat64).data<double>()[0] == 0);
        }
    }
}

TEST_CASE("DeviceRef native reduction layout and logical argmax coordinates")
{
    DeviceRef device;
    const size_t axis[] = {1};
    auto src = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, &device).transpose(0, 1);
    auto indices = TensorValue(99, {3, 1}, &device, DataType::kInt32);
    device.argmax(src.deviceParams(), indices.deviceParams(), axis);
    CHECK(indices.data<int32_t>()[0] == 1);
    CHECK(indices.data<int32_t>()[1] == 0);
    CHECK(indices.data<int32_t>()[2] == 1);
    argmaxAxis(device, src.deviceParams(), indices.deviceParams(), 1);
    CHECK(indices.data<int32_t>()[0] == 1);
    CHECK(indices.data<int32_t>()[1] == 0);
    CHECK(indices.data<int32_t>()[2] == 1);
    auto global = TensorValue(99, {1, 1}, &device, DataType::kInt32);
    device.argmax(src.deviceParams(), global.deviceParams());
    CHECK(global.data<int32_t>()[0] == 2);

    int32_t sentinel = 99;
    const DeviceTensorParams empty{.shape = {2, 0}, .size = 0, .strides = {0, 1}};
    const DeviceTensorParams mask{
        .data = &sentinel, .dtype = DataType::kInt32, .shape = {2, 0}, .size = 0, .strides = {0, 1}};
    device.argmaxMask(empty, mask, axis);
    CHECK(sentinel == 99);
    CHECK_THROWS_AS(device.argmaxMask(src.deviceParams(), indices.deviceParams(), axis), std::invalid_argument);

    // These broadcasts use one stored value, but their logical counts wrap to zero and four.
    for (size_t rows : {SIZE_MAX / 4 + 1, SIZE_MAX / 4 + 2})
    {
        const auto oversized = TensorValue(1.f, {1}, &device).broadcastTo({rows, 4});
        CHECK_THROWS_AS(oversized.argmaxIndices(0), std::overflow_error);
    }

    const auto cube = TensorValue({1.f, 4.f, 3.f, 4.f, 5.f, 2.f, 7.f, 3.f}, {2, 2, 2}, &device);
    auto winners = TensorValue(99, {2, 2, 2}, &device, DataType::kInt32).transpose(0, 1);
    device.argmaxMask(cube.deviceParams(), winners.deviceParams(), axis);
    CheckVectorApproxValues(winners, TensorValue({0, 1, 1, 0, 0, 0, 1, 1}, {2, 2, 2}, &device, DataType::kInt32));

    auto broadcast = TensorValue({1.0f, 8.0f, 3.0f}, {3, 1}, &device).broadcastTo({3, 2});
    device.argmax(broadcast.deviceParams(), indices.deviceParams(), axis);
    for (size_t i = 0; i < 3; ++i)
        CHECK(indices.data<int32_t>()[i] == 0);
    device.argmax(broadcast.deviceParams(), global.deviceParams());
    CHECK(global.data<int32_t>()[0] == 2);
    auto sums = TensorValue(99.0f, {3, 1}, &device);
    device.reduce(broadcast.deviceParams(), sums.deviceParams(), ReduceOp::kSum, axis);
    CheckVectorApproxValues(sums, TensorValue({2.0f, 16.0f, 6.0f}, {3, 1}, &device));

    auto base = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 4},
                            &device);
    for (const auto& view : {base.slice(0, 1, 3), base.slice(0, 1, 3).slice(1, 0, 4, 2)})
    {
        auto dst = TensorValue(99.0f, {2, 1}, &device);
        device.reduce(view.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis);
        const bool stepped = view.shape()[1] == 2;
        CheckVectorApproxValues(dst, stepped ? TensorValue({12.0f, 20.0f}, {2, 1}, &device)
                                             : TensorValue({26.0f, 42.0f}, {2, 1}, &device));
        auto copied = TensorValue(99.0f, view.shape(), &device);
        device.contiguous(view.deviceParams(), copied.deviceParams());
        CheckVectorApproxValues(copied, view.contiguous());
    }
}

TEST_CASE("DeviceRef native reduction global axis and noaxis special value seeds")
{
    DeviceRef device;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    const size_t axis[] = {0};
    for (auto values : {std::array{nan, 3.0f}, std::array{-infinity, -infinity}, std::array{-0.0f, -0.0f}})
    {
        auto src = TensorValue(values.data(), values.size(), DataType::kFloat32, {2}, &device);
        auto dst = TensorValue(99.0f, {1}, &device);
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax);
        CHECK(std::bit_cast<uint32_t>(dst.data<float>()[0]) == std::bit_cast<uint32_t>(values[0]));
        device.reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, axis);
        const float axisExpected = values[0];
        CHECK(std::bit_cast<uint32_t>(dst.data<float>()[0]) == std::bit_cast<uint32_t>(axisExpected));
        auto index = TensorValue(99, {1}, &device, DataType::kInt32);
        for (bool global : {true, false})
        {
            device.argmax(src.deviceParams(), index.deviceParams(), global ? std::span<const size_t>{} : axis);
            CHECK(index.data<int32_t>()[0] == 0);
        }
        const auto mask = src.argmaxIndices(0);
        CHECK(mask.data<int32_t>()[0] == 1);
        CHECK(mask.data<int32_t>()[1] == 0);
        {
            auto copied = TensorValue(99.0f, src.shape(), &device);
            device.contiguous(src.deviceParams(), copied.deviceParams());
            for (size_t i = 0; i < src.size(); ++i)
            {
                CHECK(std::bit_cast<uint32_t>(copied.data<float>()[i]) == std::bit_cast<uint32_t>(values[i]));
            }
        }
    }
}

TEST_CASE("Device reduction max special values agree across backends and routes")
{
    DeviceRef reference;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    struct MaxCase
    {
        std::array<float, 3> values;
        float expected;
    };
    const MaxCase cases[] = {{{nan, 3, 2}, nan},
                             {{3, nan, 2}, nan},
                             {{3, 2, nan}, nan},
                             {{nan, nan, nan}, nan},
                             {{-infinity, -infinity, -infinity}, -infinity},
                             {{-infinity, infinity, 3}, infinity},
                             {{-0.0f, -0.0f, -0.0f}, -0.0f},
                             {{-0.0f, 0.0f, -0.0f}, 0.0f},
                             {{0.0f, -0.0f, -0.0f}, 0.0f}};
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(type));
        for (auto dtype : {DataType::kFloat64, DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            if (type == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(static_cast<size_t>(dtype));
            auto check = [&](const TensorValue& result, float expected)
            {
                device->synchronize();
                auto actual = result.to(&reference).to(DataType::kFloat64);
                for (size_t i = 0; i < actual.size(); ++i)
                {
                    const double value = actual.data<double>()[i];
                    if (std::isnan(expected))
                        CHECK(std::isnan(value));
                    else
                    {
                        CHECK(value == expected);
                        if (expected == 0)
                            CHECK(std::signbit(value) == std::signbit(expected));
                    }
                }
            };
            for (const auto& [values, expected] : cases)
            {
                for (size_t count : {size_t{3}, size_t{8}, size_t{2051}})
                {
                    CAPTURE(count);
                    std::vector<float> repeated(count);
                    for (size_t i = 0; i < count; ++i)
                        repeated[i] = values[i % values.size()];
                    auto input = TensorValue(repeated.data(), repeated.size(), DataType::kFloat32, {1, count},
                                             device.get())
                                     .to(dtype);
                    check(input.max(), expected);        // Global, including multiple stages.
                    check(input.max(1, true), expected); // Scalar/vector inner routes.
                    auto transposed = input.transpose(0, 1).broadcastTo({count, 2});
                    check(transposed.max(0, true), expected); // Strided/broadcast route.
                    auto outer = transposed.contiguous();
                    check(outer.max(0, true), expected); // Outer route.
                    auto dst = TensorValue(99, {1, 1}, device.get(), dtype);
                    const Index axes{1, 0};
                    device->reduce(input.deviceParams(), dst.deviceParams(), ReduceOp::kMax, axes);
                    check(dst, expected); // Explicit multi-axis overwrite.
                    for (bool global : {true, false})
                    {
                        for (float seed : {-infinity, infinity, nan, -0.0f, 0.0f})
                        {
                            dst.fill(seed);
                            device->reduce(input.deviceParams(), dst.deviceParams(), ReduceOp::kMax,
                                           global ? std::span<const size_t>{} : std::span<const size_t>{axes}, true);
                            float combined = expected;
                            if (std::isnan(seed) || std::isnan(expected))
                                combined = nan;
                            else if (seed > expected || (seed == 0 && expected == 0 && !std::signbit(seed)))
                                combined = seed;
                            check(dst, combined);
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("Device reduction API executes backend layout and scalar routes")
{
    DeviceRef reference;
    for (auto type : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(type);
        if (!device)
            continue;
        auto src = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);
        auto dst = TensorValue(100.0f, {3, 1}, device.get());
        const size_t axis[] = {1};
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis);
        device->synchronize();
        CheckVectorApproxValues(dst, TensorValue({5.0f, 7.0f, 9.0f}, {3, 1}, &reference));
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, axis, true);
        device->synchronize();
        CheckVectorApproxValues(dst, TensorValue({10.0f, 14.0f, 18.0f}, {3, 1}, &reference));

        auto scalar = TensorValue(-0.0f, {}, device.get());
        auto scalarDst = TensorValue(100.0f, {}, device.get());
        device->reduce(scalar.deviceParams(), scalarDst.deviceParams(), ReduceOp::kMax);
        device->synchronize();
        CHECK(std::signbit(scalarDst.to(&reference).item<float>()));
        auto index = TensorValue(99, {}, device.get(), DataType::kInt32);
        device->argmax(scalar.deviceParams(), index.deviceParams());
        device->synchronize();
        CHECK(index.to(&reference).item<int32_t>() == 0);
    }
}

TEST_CASE("Device reductions overwrite scalars and combine destinations")
{
    aix::DeviceRef refDevice;
    for (auto deviceType : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(deviceType));

        for (size_t i = 0; i < aix::DataTypeCount; ++i)
        {
            const auto dtype = static_cast<DataType>(i);
            if (deviceType == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(i);
            auto src = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get(), dtype);
            auto sum = TensorValue(100.0f, {}, device.get(), dtype);
            auto max = TensorValue(100.0f, {}, device.get(), dtype);
            auto added = TensorValue({10.0f, 20.0f, 30.0f}, {3}, device.get(), dtype);
            auto maxima = TensorValue({10.0f, 0.0f, 5.0f}, {3}, device.get(), dtype);

            for (size_t call = 1; call <= 2; ++call)
            {
                CAPTURE(call);
                reduceAll(*device, src.deviceParams(), sum.deviceParams(), ReduceOp::kSum);
                reduceAll(*device, src.deviceParams(), max.deviceParams(), ReduceOp::kMax);
                reduceAxes(*device, src.deviceParams(), added.deviceParams(), {0}, ReduceOp::kSum);
                reduceAxes(*device, src.deviceParams(), maxima.deviceParams(), {0}, ReduceOp::kMax);
                device->synchronize();

                CHECK(sum.to(&refDevice).to(DataType::kFloat64).item<double>() == 21.0);
                CHECK(max.to(&refDevice).to(DataType::kFloat64).item<double>() == 6.0);
                auto actualAdded = added.to(&refDevice).to(DataType::kFloat64);
                auto actualMaxima = maxima.to(&refDevice).to(DataType::kFloat64);
                const double contributions[] = {5.0, 7.0, 9.0};
                const double expectedMaxima[] = {10.0, 5.0, 6.0};
                for (size_t j = 0; j < 3; ++j)
                {
                    CHECK(actualAdded.data<double>()[j] == 10.0 * (j + 1) + call * contributions[j]);
                    CHECK(actualMaxima.data<double>()[j] == expectedMaxima[j]);
                }
            }
        }
    }
}

TEST_CASE("Device reduction shape lowering preserves source layouts")
{
    for (auto deviceType : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(deviceType));
        auto check = [&](const TensorValue& src, const Index& axes, std::initializer_list<float> sums,
                         std::initializer_list<float> maxima)
        {
            auto shape = src.shape();
            for (auto axis : axes)
                shape[axis] = 1;
            auto added = TensorValue(1.0f, shape, device.get());
            auto max = TensorValue(0.0f, shape, device.get());
            reduceAxes(*device, src.deviceParams(), added.deviceParams(), axes, ReduceOp::kSum);
            reduceAxes(*device, src.deviceParams(), max.deviceParams(), axes, ReduceOp::kMax);
            device->synchronize();
            REQUIRE(added.size() == sums.size());
            REQUIRE(max.size() == maxima.size());
            for (size_t i = 0; i < added.size(); ++i)
            {
                CHECK(added.data<float>()[i] == sums.begin()[i] + 1.0f);
                CHECK(max.data<float>()[i] == maxima.begin()[i]);
            }
        };

        auto rows = TensorValue({1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f, 12.0f,
                                 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
                                {3, 8}, device.get());
        check(rows, {1}, {36, 100, 164}, {8, 16, 24}); // Vector inner.
        auto offsetRows = rows.slice(0, 1, 3);
        CHECK(offsetRows.isContiguous());
        CHECK(offsetRows.storageOffset() == 8);
        check(offsetRows, {1}, {100, 164}, {16, 24});
        auto unaligned = rows.reshape({24}).slice(0, 1, 8);
        CHECK(unaligned.isContiguous());
        CHECK(unaligned.storageOffset() == 1);
        check(unaligned, {0}, {35}, {8});
        auto columns = rows.slice(1, 1, 8);
        CHECK_FALSE(columns.isContiguous());
        CHECK(columns.storageOffset() == 1);
        check(columns, {1}, {35, 91, 147}, {8, 16, 24});
        check(rows.slice(1, 0, 8, 2), {1}, {16, 48, 80}, {7, 15, 23});
        check(rows.reshape({2, 3, 4}), {1}, {15, 18, 21, 24, 51, 54, 57, 60}, {9, 10, 11, 12, 21, 22, 23, 24});

        auto small = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get());
        check(small, {0}, {5, 7, 9}, {4, 5, 6}); // Outer.
        check(small, {}, {1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6});
        check(small.transpose(0, 1), {1}, {5, 7, 9}, {4, 5, 6});
        auto broadcast = small.slice(0, 0, 1).broadcastTo({2, 3});
        CHECK(broadcast.strides()[0] == 0);
        check(broadcast, {0}, {2, 4, 6}, {1, 2, 3});

        // Leave the producer pending until the reductions consume it.
        auto produced = small + 1.0f;
        check(produced, {1}, {9, 18}, {4, 7}); // Scalar inner, odd extent.
    }
}

TEST_CASE("DeviceMetal empty storage retains zero logical size with valid allocation lifetime")
{
    auto device = createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    for (size_t i = 1; i < DataTypeCount; ++i)
    {
        const auto dtype = static_cast<DataType>(i);
        CAPTURE(i);
        auto empty = TensorValue(Shape{0, 3}, device.get(), dtype);
        CHECK(empty.size() == 0);
        CHECK(empty.shape() == Shape{0, 3});
        CHECK(empty.storage()->size() == 0);
        CHECK(empty.data() != nullptr);
        auto other = TensorValue(Shape{2, 0}, device.get(), dtype);
        CHECK(other.storage()->size() == 0);
        CHECK(other.data() != empty.data());
        auto sum = empty.sum();
        auto actual = sum.to(DataType::kFloat32);
        device->synchronize();
        CHECK(actual.item<float>() == 0);
    }
    auto bytes = device->allocate(0);
    REQUIRE(bytes != nullptr);
    device->deallocate(bytes);
    device->synchronize();
    device->emptyCache();
}

TEST_CASE("Device reduction empty axes are global and accumulation is opt in")
{
    for (auto deviceType : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = createDevice(deviceType);
        if (!device)
            continue;
        auto src = TensorValue({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get());
        auto dst = TensorValue(100.0f, {1, 1}, device.get());
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum);
        device->synchronize();
        CHECK(dst.data<float>()[0] == 21);
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, {}, true);
        device->synchronize();
        CHECK(dst.data<float>()[0] == 42);
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kSum, {});
        device->synchronize();
        CHECK(dst.data<float>()[0] == 21);
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax, {}, true);
        device->synchronize();
        CHECK(dst.data<float>()[0] == 21);
        device->reduce(src.deviceParams(), dst.deviceParams(), ReduceOp::kMax);
        device->synchronize();
        CHECK(dst.data<float>()[0] == 6);
        auto index = TensorValue(99, {1, 1}, device.get(), DataType::kInt32);
        device->argmax(src.deviceParams(), index.deviceParams(), {});
        device->synchronize();
        CHECK(index.data<int32_t>()[0] == 5);
    }
}

TEST_CASE("Device argmax and argmaxMask overwrite indices and complete masks")
{
    for (auto deviceType : {DeviceType::kRef, DeviceType::kGPU_METAL})
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(deviceType));
        for (size_t i = 0; i < aix::DataTypeCount; ++i)
        {
            const auto dtype = static_cast<DataType>(i);
            if (deviceType == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(i);
            auto src = TensorValue({1.0f, 5.0f, 5.0f, 4.0f, 4.0f, 3.0f}, {2, 3}, device.get(), dtype);
            auto index = TensorValue(100.0f, {}, device.get(), DataType::kInt32);
            auto coordinates = TensorValue(100.0f, {2, 1}, device.get(), DataType::kInt32);
            auto mask = TensorValue(7.0f, {2, 3}, device.get(), DataType::kInt32);
            auto axisMask = TensorValue(7.0f, {2, 3}, device.get(), DataType::kInt32);
            for (size_t call = 0; call < 2; ++call)
            {
                argmaxAll(*device, src.deviceParams(), index.deviceParams());
                argmaxAxis(*device, src.deviceParams(), coordinates.deviceParams(), 1);
                device->argmaxMask(src.deviceParams(), mask.deviceParams());
                device->argmaxMask(src.deviceParams(), axisMask.deviceParams(), std::array<size_t, 1>{1});
                device->synchronize();
                CHECK(index.dataType() == DataType::kInt32);
                CHECK(index.item<int32_t>() == 1);
                CHECK(coordinates.data<int32_t>()[0] == 1);
                CHECK(coordinates.data<int32_t>()[1] == 0);
                for (size_t j = 0; j < src.size(); ++j)
                {
                    CHECK(mask.data<int32_t>()[j] == (j == 1 ? 1 : 0));
                    CHECK(axisMask.data<int32_t>()[j] == (j == 1 || j == 3 ? 1 : 0));
                }
            }
        }

        // Reusing masks with different winners must clear the previous winners too.
        auto first = TensorValue({9.0f, 1.0f, 2.0f, 8.0f, 3.0f, 4.0f}, {2, 3}, device.get());
        auto second = TensorValue({1.0f, 2.0f, 9.0f, 3.0f, 4.0f, 8.0f}, {2, 3}, device.get());
        auto reused = TensorValue(7, {2, 3}, device.get(), DataType::kInt32);
        const size_t axis[] = {1};
        device->argmaxMask(first.deviceParams(), reused.deviceParams(), axis);
        device->argmaxMask(second.deviceParams(), reused.deviceParams(), axis);
        device->synchronize();
        for (size_t i = 0; i < reused.size(); ++i)
            CHECK(reused.data<int32_t>()[i] == (i == 2 || i == 5 ? 1 : 0));
        device->argmaxMask(first.deviceParams(), reused.deviceParams());
        device->argmaxMask(second.deviceParams(), reused.deviceParams());
        device->synchronize();
        for (size_t i = 0; i < reused.size(); ++i)
            CHECK(reused.data<int32_t>()[i] == (i == 2 ? 1 : 0));
        const size_t multiple[] = {0, 1};
        CHECK_THROWS_AS(device->argmaxMask(second.deviceParams(), reused.deviceParams(), multiple),
                        std::invalid_argument);

        // Global indices and masks use logical order, not physical storage order.
        auto transposed = TensorValue({1.0f, 8.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, device.get()).transpose(0, 1);
        auto invalidResult = TensorValue(0.0f, {3, 2}, device.get());
        CHECK_THROWS_AS(argmaxAll(*device, transposed.deviceParams(), invalidResult.deviceParams()),
                        std::invalid_argument);
        CHECK_THROWS_AS(argmaxAxis(*device, transposed.deviceParams(), invalidResult.deviceParams(), 1),
                        std::invalid_argument);
        CHECK_THROWS_AS(device->argmaxMask(transposed.deviceParams(), invalidResult.deviceParams()),
                        std::invalid_argument);
        CHECK_THROWS_AS(device->argmaxMask(transposed.deviceParams(), invalidResult.deviceParams(),
                                           std::array<size_t, 1>{1}),
                        std::invalid_argument);
        auto index = transposed.argmax();
        auto mask = transposed.argmaxIndices();
        device->synchronize();
        CHECK(index.item<int32_t>() == 2);
        for (size_t i = 0; i < mask.size(); ++i)
        {
            CHECK(mask.data<int32_t>()[i] == (i == 2 ? 1 : 0));
        }

        // Equal maxima straddle the maximum 1024-thread Metal threadgroup extent.
        std::vector<float> values(1025, 1.0f);
        values[31] = values[1024] = 5.0f;
        auto tied = TensorValue(values.data(), values.size(), DataType::kFloat32, {1025}, device.get());
        auto winner = tied.argmax();
        auto winners = tied.argmaxIndices();
        device->synchronize();
        CHECK(winner.item<int32_t>() == 31);
        for (size_t i = 0; i < winners.size(); ++i)
        {
            CHECK(winners.data<int32_t>()[i] == (i == 31 ? 1 : 0));
        }
    }
}

TEST_CASE("Device Float64 shape reductions and argmax use Ref fallback")
{
    aix::DeviceRef refDevice;
    auto device = aix::createDevice(DeviceType::kGPU_METAL);
    if (!device)
        return;
    auto src = TensorValue({1.0, 5.0, 5.0, 4.0, 4.0, 3.0}, {2, 3}, &refDevice, DataType::kFloat64);
    auto sum = TensorValue(1.0f, {2, 1}, &refDevice, DataType::kFloat64);
    auto max = TensorValue(2.0f, {2, 1}, &refDevice, DataType::kFloat64);
    auto index = TensorValue(100.0f, {}, &refDevice, DataType::kInt32);
    auto coordinates = TensorValue(100.0f, {2, 1}, &refDevice, DataType::kInt32);
    auto mask = TensorValue(7.0f, {2, 3}, &refDevice, DataType::kInt32);
    auto axisMask = TensorValue(7.0f, {2, 3}, &refDevice, DataType::kInt32);
    reduceAxes(*device, src.deviceParams(), sum.deviceParams(), {1}, ReduceOp::kSum);
    reduceAxes(*device, src.deviceParams(), max.deviceParams(), {1}, ReduceOp::kMax);
    argmaxAll(*device, src.deviceParams(), index.deviceParams());
    argmaxAxis(*device, src.deviceParams(), coordinates.deviceParams(), 1);
    device->argmaxMask(src.deviceParams(), mask.deviceParams());
    device->argmaxMask(src.deviceParams(), axisMask.deviceParams(), std::array<size_t, 1>{1});
    device->synchronize();
    CHECK(sum.data<double>()[0] == 12.0);
    CHECK(sum.data<double>()[1] == 12.0);
    CHECK(max.data<double>()[0] == 5.0);
    CHECK(max.data<double>()[1] == 4.0);
    CHECK(index.item<int32_t>() == 1);
    CHECK(coordinates.data<int32_t>()[0] == 1);
    CHECK(coordinates.data<int32_t>()[1] == 0);
    for (size_t i = 0; i < mask.size(); ++i)
    {
        CHECK(mask.data<int32_t>()[i] == (i == 1 ? 1 : 0));
        CHECK(axisMask.data<int32_t>()[i] == (i == 1 || i == 3 ? 1 : 0));
    }
}

TEST_CASE("Device reduceTo exact sums across backends")
{
    aix::DeviceRef refDevice;
    std::vector deviceTypes(testDeviceTypes.begin(), testDeviceTypes.end());
    deviceTypes.insert(deviceTypes.begin(), DeviceType::kRef);
    const std::array<float, 6> values = {1, 2, 3, 4, 5, 6};
    // Include the initial destination value of one in each independently known sum.
    const std::pair<Shape, std::vector<float>> cases[] = {{{3}, {6, 8, 10}}, {{2, 1}, {7, 16}}, {{1}, {22}}};
    for (auto deviceType : deviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;
        CAPTURE(static_cast<size_t>(deviceType));

        for (size_t i = 0; i < aix::DataTypeCount; ++i)
        {
            const auto dtype = static_cast<DataType>(i);
            if (deviceType == DeviceType::kGPU_METAL && dtype == DataType::kFloat64)
                continue;
            CAPTURE(i);
            auto src = TensorValue(values.data(), values.size(), DataType::kFloat32, {2, 3}, &refDevice, dtype);
            auto deviceSrc = src.to(device.get());
            for (const auto& [shape, expected] : cases)
            {
                auto actual = TensorValue(1.0f, shape, device.get(), dtype);
                const Index axes = shape == Shape{3} ? Index{0} : shape == Shape{2, 1} ? Index{1} : Index{0, 1};
                reduceAxes(*device, deviceSrc.deviceParams(), actual.deviceParams(), axes, ReduceOp::kSum);
                device->synchronize();
                auto hostResult = actual.to(&refDevice).to(DataType::kFloat64);
                REQUIRE(hostResult.size() == expected.size());
                for (size_t j = 0; j < expected.size(); ++j)
                {
                    CAPTURE(j);
                    // Small integer sums are exact even in Float16/BFloat16,
                    // regardless of accumulation precision or reduction order.
                    CHECK(hostResult.data<double>()[j] == expected[j]);
                }
            }
        }
    }
}

TEST_CASE("Device reduceTo low-precision accumulation regression")
{
    aix::DeviceRef refDevice;

    // Minimized from seed 0, trial 92 of the old randomized test. For column 0,
    // sequential Float16 accumulation gave -0.66015625; Metal gave -0.65966796875.
    // The latter is the correctly rounded sum, but their difference exceeds 1e-5.
    const std::array<float, 18> values = {-0x1.bb4p-3f, 0x1.b9cp-1f, -0x1.08p-1f,  0x1.64p-2f,  -0x1.ff4p-2f,
                                          -0x1.1a4p-1f, -0x1.1p-5f,  -0x1.e6cp-1f, -0x1.d7p-1f, -0x1.f84p-1f,
                                          0x1.1ep-2f,   0x1.b5cp-1f, -0x1.778p-3f, 0x1.8b8p-2f, -0x1.f64p-3f,
                                          0x1.a44p-2f,  0x1.3ccp-1f, 0x1.898p-3f};
    for (auto deviceType : testDeviceTypes)
    {
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue;

        for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
        {
            auto src = TensorValue(values.data(), values.size(), DataType::kFloat32, {6, 3}, &refDevice, dtype);
            for (float initialValue : {0.0f, 0.5f})
            {
                CAPTURE(initialValue);
                checkReduceTo(device.get(), src, {3}, initialValue);
                checkReduceTo(device.get(), src, {1}, initialValue);
            }
        }
    }
}

TEST_CASE("Device reduceTo error bound remains sensitive to incorrect sums")
{
    // A near-zero result still needs a cancellation-aware accumulation allowance.
    const double cancellationBound = reduceToErrorBound(DataType::kFloat32, 128, 64.0, 0.0);
    CHECK(cancellationBound > 1e-5);
    CHECK(cancellationBound < 0.001);
    for (auto dtype : {DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16})
    {
        const double bound = reduceToErrorBound(dtype, 6, 2.0, -0.65966796875);
        CHECK(bound > 0.0);
        // A 1% error in this short reduction must not be accepted.
        CHECK(bound < 0.01 * 0.65966796875);
        CHECK_FALSE(std::abs(std::numeric_limits<double>::quiet_NaN()) <= bound);
        CHECK_FALSE(std::abs(std::numeric_limits<double>::infinity()) <= bound);
    }
    CHECK(reduceToErrorBound(DataType::kInt8, 32, 96.0, 96.0) == 0.0);
    CHECK(reduceToErrorBound(DataType::kFloat64, 128, 64.0, 0.0) < 1e-10);
}

TEST_CASE("DeviceRef Tests - maxTo")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < 100; ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testMaxTo(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - indexSelect")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testIndexSelect(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - indexAdd")
{
    // For each available devices, tests add operation.
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        // Create a new device per test.
        for (size_t i = 0; i < testSizes.size(); ++i)
        {
            auto device2 = aix::createDevice(deviceType);
            CHECK(testIndexAdd(&*device2));
        }
    }
}

TEST_CASE("DeviceRef Tests - batch compute")
{
    // If a device uses an advanced command queuing method, subsequent commands should be executed properly once the
    // synchronize method is called.

    Shape shape{2, 3};
    std::initializer_list<float> data1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::initializer_list<float> data2{7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    size_t queueSize = 200;

    SUBCASE("Add")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x + y;
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x + y;
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({1608.0, 2010.0, 2412.0, 2814.0, 3216.0, 3618.0}, shape));
            CheckVectorApproxValues(x.grad(), aix::tensor({201.0, 201.0, 201.0, 201.0, 201.0, 201.0}, shape).value());
            CheckVectorApproxValues(y.grad(), aix::tensor({201.0, 201.0, 201.0, 201.0, 201.0, 201.0}, shape).value());
        }
    }

    SUBCASE("Sub")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x - y;
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z - x - y;
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({-1606.0, -2006.0, -2406.0, -2806.0, -3206.0, -3606.0}, shape));
            CheckVectorApproxValues(x.grad(),
                                    aix::tensor({-199.0, -199.0, -199.0, -199.0, -199.0, -199.0}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({-201.0, -201.0, -201.0, -201.0, -201.0, -201.0}, shape).value());
        }
    }

    SUBCASE("Mul")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x * y;
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x * y;
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({1407.0, 3216.0, 5427.0, 8040.0, 11055.0, 14472.0}, shape));
            CheckVectorApproxValues(x.grad(),
                                    aix::tensor({1407.0, 1608.0, 1809.0, 2010.0, 2211.0, 2412.0}, shape).value());
            CheckVectorApproxValues(y.grad(), aix::tensor({201.0, 402.0, 603.0, 804.0, 1005.0, 1206.0}, shape).value());
        }
    }

    SUBCASE("Div")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x / y;
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x / y;
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({28.7143, 50.25, 66.9999, 80.4002, 91.3635, 100.5}, shape));
            CheckVectorApproxValues(x.grad(),
                                    aix::tensor({28.7143, 25.125, 22.3333, 20.1, 18.2727, 16.75}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({-4.1020, -6.2812, -7.4444, -8.0400, -8.3058, -8.3750}, shape).value());
        }
    }

    SUBCASE("Sum")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.sum() + y.sum();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.sum() + y.sum();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor(15678));
            CheckVectorApproxValues(x.grad(), aix::tensor({201.0, 201.0, 201.0, 201.0, 201.0, 201.0}, shape).value());
            CheckVectorApproxValues(y.grad(), aix::tensor({201.0, 201.0, 201.0, 201.0, 201.0, 201.0}, shape).value());
        }
    }

    SUBCASE("Mean")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.mean() + y.mean();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.mean() + y.mean();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor(2613));
            CheckVectorApproxValues(x.grad(), aix::tensor({33.5, 33.5, 33.5, 33.5, 33.5, 33.5}, shape).value());
            CheckVectorApproxValues(y.grad(), aix::tensor({33.5, 33.5, 33.5, 33.5, 33.5, 33.5}, shape).value());
        }
    }

    SUBCASE("sqrt")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.sqrt() + y.sqrt();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.sqrt() + y.sqrt();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({732.7961, 852.7692, 951.1430, 1037.6198, 1116.0948, 1188.6305},
                                                   shape));
            CheckVectorApproxValues(
                x.grad(), aix::tensor({100.5000, 71.0643, 58.0236, 50.2500, 44.9449, 41.0290}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({37.9855, 35.5321, 33.5000, 31.7808, 30.3018, 29.0118}, shape).value());
        }
    }

    SUBCASE("sin")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.sin() + y.sin();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.sin() + y.sin();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({301.1897, 381.6301, 111.2009, -261.4660, -393.7420, -164.0143},
                                                   shape));
            CheckVectorApproxValues(
                x.grad(), aix::tensor({108.6004, -83.6453, -198.9882, -131.3821, 57.0160, 192.9943}, shape).value());
            CheckVectorApproxValues(
                y.grad(), aix::tensor({151.5342, -29.2455, -183.1375, -168.6533, 0.889566, 169.6149}, shape).value());
        }
    }

    SUBCASE("cos")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.cos() + y.cos();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.cos() + y.cos();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z,
                                    aix::tensor({260.1352, -112.8908, -382.1257, -300.0356, 57.9055, 362.6089}, shape));
            CheckVectorApproxValues(
                x.grad(), aix::tensor({-169.1358, -182.7688, -28.3652, 152.1176, 192.7436, 56.1625}, shape).value());
            CheckVectorApproxValues(
                y.grad(), aix::tensor({-132.0546, -198.8614, -82.8357, 109.3483, 200.9977, 107.8513}, shape).value());
        }
    }

    SUBCASE("log")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.log() + y.log();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.log() + y.log();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z,
                                    aix::tensor({391.1286, 557.2905, 662.4633, 741.4656, 805.4725, 859.6092}, shape));
            CheckVectorApproxValues(
                x.grad(), aix::tensor({201.0000, 100.5000, 66.9999, 50.2500, 40.2001, 33.5000}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({28.7143, 25.1250, 22.3333, 20.1000, 18.2727, 16.7500}, shape).value());
        }
    }

    SUBCASE("exp")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.exp() + y.exp();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.exp() + y.exp();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(
                z, aix::tensor({220970.0, 600657.0, 1.63276e+06, 4.43829e+06, 1.20645e+07, 3.27948e+07}, shape));
            CheckVectorApproxValues(x.grad(),
                                    aix::tensor({546.375, 1485.2, 4037.19, 10974.3, 29831.1, 81089.3}, shape).value());
            CheckVectorApproxValues(
                y.grad(),
                aix::tensor({220424.0, 599173.0, 1.62872e+06, 4.42732e+06, 1.20347e+07, 3.27137e+07}, shape).value());
        }
    }

    SUBCASE("pow")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});
            auto exp = aix::tensor(2.0);

            auto z = x.pow(exp) + y.pow(exp);
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.pow(exp) + y.pow(exp);
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({10050.0, 13668.0, 18090.0, 23316.0, 29346.0, 36180.0}, shape));
            CheckVectorApproxValues(x.grad(),
                                    aix::tensor({402.0, 804.0, 1206.0, 1608.0, 2010.0, 2412.0}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({2814.0, 3216.0, 3618.0, 4020.0, 4422.0, 4824.0}, shape).value());
        }
    }

    SUBCASE("tanh")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x.tanh() + y.tanh();
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.tanh() + y.tanh();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z,
                                    aix::tensor({354.0808, 394.7695, 401.0063, 401.8651, 401.9816, 401.9982}, shape));
            CheckVectorApproxValues(
                x.grad(), aix::tensor({84.4149, 14.2008, 1.98307, 0.269514, 0.0365, 0.00493598}, shape).value());
            CheckVectorApproxValues(y.grad(),
                                    aix::tensor({0.00067091, 9.58443e-05, 2.39611e-05, 0.0, 0.0, 0.0}, shape).value());
        }
    }

    SUBCASE("matmul")
    {
        Shape matShape{2, 2};
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor({1.0, 2.0, 3.0, 4.0}, matShape, {.m_requireGrad = true});
            auto y = aix::tensor({5.0, 6.0, 7.0, 8.0}, matShape, {.m_requireGrad = true});

            auto z = x.matmul(y) + y.matmul(x);
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x.matmul(y) + y.matmul(x);
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({8442.0, 11256.0, 14874.0, 19296.0}, matShape));
            CheckVectorApproxValues(x.grad(), aix::tensor({4623.0, 5427.0, 5025.0, 5829.0}, matShape).value());
            CheckVectorApproxValues(y.grad(), aix::tensor({1407.0, 2211.0, 1809.0, 2613.0}, matShape).value());
        }
    }

    SUBCASE("complex equation")
    {
        // For each available devices, tests add operation.
        for (auto deviceType : testDeviceTypes)
        {
            // Check if the devices is available.
            auto device = aix::createDevice(deviceType);
            if (!device)
                continue; // Skip if the device is not available.

            auto x = aix::tensor(data1, shape, {.m_requireGrad = true});
            auto y = aix::tensor(data2, shape, {.m_requireGrad = true});

            auto z = x + y - (x * y).log() + y / x.exp() + (x - y) * x * x.sin() / y;
            for (size_t i = 0; i < queueSize; ++i)
            {
                z = z + x + y * y / x.sum() - (x * y).sin() - y / y.exp() + (x - y) * x * x.sin() / y.tanh() +
                    (y * y) / (x * x).mean();
            }
            z.backward(aix::onesLike(z));
            device->synchronize();

            CheckVectorApproxValues(z, aix::tensor({178.2879, -264.8438, 1748.9033, 6566.8809, 9716.0850, 6445.9224},
                                                   shape));
            CheckVectorApproxValues(
                x.grad(),
                aix::tensor({-2764.4619, 1425.6165, 3467.7439, 4074.8318, -2422.4048, -5619.4829}, shape).value());
            CheckVectorApproxValues(
                y.grad(), aix::tensor({1.1793, 384.1357, 500.5189, 1594.3270, 1437.5804, 2042.0659}, shape).value());
        }
    }
}

TEST_CASE("DeviceRef Tests - long command batch queue")
{
    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        const auto size = ssize_t{1024} * 1024;
        std::vector<float> data(size, 1);
        auto x = aix::tensor(data, {.m_dtype = aix::DataType::kFloat32, .m_device = device.get()}).reshape({1, size});
        auto y = aix::tensor(data, {.m_dtype = aix::DataType::kFloat32, .m_device = device.get()}).reshape({1, size});
        auto z = x + y;

        for (size_t i = 1; i < 1024; ++i)
        {
            z = z + x + y;
        }
        device->synchronize();

        CHECK(z.value().data<float>()[0] == 2048);
    }
}

TEST_CASE("DeviceRef Tests - loop without sync")
{
    constexpr int kNumSamples = 4;
    constexpr int kNumInputs = 2;
    constexpr int kNumTargets = 1;
    constexpr int kNumEpochs = 1000;
    constexpr float kLearningRate = 0.01f;
    constexpr float kLossThreshold = 1e-3f;

    for (auto deviceType : testDeviceTypes)
    {
        // Check if the devices is available.
        auto device = aix::createDevice(deviceType);
        if (!device)
            continue; // Skip if the device is not available.

        aix::nn::Sequential model;
        model.add(new aix::nn::Linear(kNumInputs, 10));
        model.add(new aix::nn::Tanh());
        model.add(new aix::nn::Linear(10, kNumTargets));
        model.to(device);

        // Example inputs and targets for demonstration purposes.
        auto inputs = aix::tensor({0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0}, {kNumSamples, kNumInputs}).to(device);

        auto targets = aix::tensor({0.0, 1.0, 1.0, 0.0}, {kNumSamples, kNumTargets}).to(device);

        aix::optim::Adam optimizer(model.parameters(), kLearningRate);
        auto lossFunc = aix::nn::MSELoss();

        for (size_t epoch = 0; epoch < kNumEpochs; ++epoch)
        {
            auto predictions = model.forward(inputs);
            auto loss = lossFunc(predictions, targets);
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
            // IMPORTANT NOTE: We keep optimizing without synchronizing.
        }
        auto loss = lossFunc(model.forward(inputs), targets);
        device->synchronize();

        CHECK(loss.value().item<float>() <= kLossThreshold);
    }
}
