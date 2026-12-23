//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

// Project includes
#include "DeviceMetal.hpp"
#include "Cache.hpp"
#include "Encoder.hpp"
#include "Shaders.hpp"
// External includes
#include <Metal/Metal.hpp>
// System includes
#include <algorithm>
#include <functional>
#include <utility>

namespace aix::metal
{

DeviceMetal::DeviceMetal(size_t deviceIndex)
{
    // Create autorelease pool.
    m_pool = NS::AutoreleasePool::alloc()->init();
    m_mtlDevice = createMTLDevice(deviceIndex);
    const auto limit = m_mtlDevice->maxThreadsPerThreadgroup();
    m_capabilities = {.maxThreadsPerThreadgroup = {.x = limit.width, .y = limit.height, .z = limit.depth},
                      .maxThreadgroupMemoryLength = m_mtlDevice->maxThreadgroupMemoryLength()};
    m_maxThreadsPerThreadgroup = limit.width;
    m_maxWorkingSetSize = static_cast<size_t>(static_cast<double>(m_mtlDevice->recommendedMaxWorkingSetSize()) * 0.7);
    m_allocator = std::make_unique<MetalAllocator>(m_mtlDevice, ALLOCATOR_ALIGNMENT_SIZE);
    m_bufferCache = std::make_unique<MTLBufferCache>();
    m_compEncoder = std::make_unique<MetalComputeEncoder>();
    auto defaultLibrary = createLibrary(shaders::aixDeviceMetalShaders);

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        constexpr auto nullKernelName = "nullKernel";
        const auto iDType = static_cast<DataType>(i);
        for (size_t j = 0; j < aix::DataTypeCount; ++j)
        {
            auto jDType = static_cast<DataType>(j);
            // Metal Framework does not support kFloat64 format.
            bool isNull = iDType == DataType::kFloat64 || jDType == DataType::kFloat64;
            std::string kernelName = "copy_" + toString(i) + "_" + toString(j);
            m_compFuncPSOCopyAA[i][j] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : kernelName);
            kernelName = "fill_" + toString(i) + "_" + toString(j);
            m_compFuncPSOFill[i][j] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : kernelName);
            kernelName = "fill_strided_" + toString(i) + "_" + toString(j);
            m_compFuncPSOFillStrided[i][j] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : kernelName);
        }

        // Metal Framework does not support kFloat64 format.
        bool isNull = iDType == DataType::kFloat64;
        std::string dtypeStr = toString(i);
        m_compFuncPSOAdd[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "add_" + dtypeStr);
        m_compFuncPSOAddStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "add_strided_" + dtypeStr);
        m_compFuncPSOSub[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "sub_" + dtypeStr);
        m_compFuncPSOSubStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "sub_strided_" + dtypeStr);
        m_compFuncPSOMul[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "mul_" + dtypeStr);
        m_compFuncPSOMulStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "mul_strided_" + dtypeStr);
        m_compFuncPSODiv[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "div_" + dtypeStr);
        m_compFuncPSODivStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "div_strided_" + dtypeStr);
        m_compFuncPSOUnary[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "unary_" + dtypeStr);
        m_compFuncPSOUnaryStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                            isNull ? nullKernelName : "unary_strided_" + dtypeStr);
        m_compFuncPSOCompare[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "compare_" + dtypeStr);
        m_compFuncPSOWhere[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "where_" + dtypeStr);
        m_compFuncPSOFillMin[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "fillMin_" + dtypeStr);
        m_compFuncPSOFillMinStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                              isNull ? nullKernelName : "fillMin_strided_" + dtypeStr);
        m_compFuncPSOSqrt[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "sqrt_" + dtypeStr);
        m_compFuncPSOSqrtStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                           isNull ? nullKernelName : "sqrt_strided_" + dtypeStr);
        m_compFuncPSOSin[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "sin_" + dtypeStr);
        m_compFuncPSOSinStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "sin_strided_" + dtypeStr);
        m_compFuncPSOCos[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "cos_" + dtypeStr);
        m_compFuncPSOCosStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "cos_strided_" + dtypeStr);
        m_compFuncPSOTanh[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "tanh_" + dtypeStr);
        m_compFuncPSOTanhStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                           isNull ? nullKernelName : "tanh_strided_" + dtypeStr);
        m_compFuncPSOLog[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "log_" + dtypeStr);
        m_compFuncPSOLogStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "log_strided_" + dtypeStr);
        m_compFuncPSOExp[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "exp_" + dtypeStr);
        m_compFuncPSOExpStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "exp_strided_" + dtypeStr);
        m_compFuncPSOPow[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "pow_" + dtypeStr);
        m_compFuncPSOPowStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "pow_strided_" + dtypeStr);
        m_compFuncPSOSum[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "sum_" + dtypeStr);
        m_compFuncPSOMax[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "max_" + dtypeStr);
        m_compFuncPSOArgmaxInit[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "argmaxInit_" + dtypeStr);
        m_compFuncPSOArgmaxReduce[i] = createComputeFuncPSO(defaultLibrary,
                                                            isNull ? nullKernelName : "argmaxReduce_" + dtypeStr);
        m_compFuncPSOArgmaxToLogical[i] = createComputeFuncPSO(defaultLibrary,
                                                               isNull ? nullKernelName : "argmaxToLogical_" + dtypeStr);
        m_compFuncPSOMatMulStrided[i] = createComputeFuncPSO(defaultLibrary,
                                                             isNull ? nullKernelName : "matrixMulStrided_" + dtypeStr);
        m_compFuncPSOMatMulStridedM1[i] = createComputeFuncPSO(defaultLibrary, isNull
                                                                                   ? nullKernelName
                                                                                   : "matrixMulStridedM1_" + dtypeStr);
        m_compFuncPSOMatMulStridedTiled1616[i] = createComputeFuncPSO(
            defaultLibrary, isNull ? nullKernelName : "matrixMulStridedTiled_16_16_" + dtypeStr);
        m_compFuncPSOMatMulTiledBC6464888[i] = createComputeFuncPSO(
            defaultLibrary, isNull ? nullKernelName : "matrixMulTiledBC_64_64_8_8_8_" + dtypeStr);
        m_compFuncPSOMatMulTiled32x32[i] = createComputeFuncPSO(defaultLibrary,
                                                                isNull ? nullKernelName
                                                                       : "matrixMulTiled_32_32_" + dtypeStr);
        m_compFuncPSOMatMulTiled32x64[i] = createComputeFuncPSO(defaultLibrary,
                                                                isNull ? nullKernelName
                                                                       : "matrixMulTiled_32_64_" + dtypeStr);
        m_compFuncPSOMatMulTiled32x128[i] = createComputeFuncPSO(defaultLibrary,
                                                                 isNull ? nullKernelName
                                                                        : "matrixMulTiled_32_128_" + dtypeStr);
        m_compFuncPSOTranspose2D[i] = createComputeFuncPSO(defaultLibrary,
                                                           isNull ? nullKernelName : "transpose2D_" + dtypeStr);
        m_compFuncPSOTranspose2DTiled16x16x8[i] = createComputeFuncPSO(defaultLibrary,
                                                                       isNull ? nullKernelName
                                                                              : "transpose2DTiled_16_16_8_" + dtypeStr);
        m_compFuncPSOTranspose2DTiled32x32x8[i] = createComputeFuncPSO(defaultLibrary,
                                                                       isNull ? nullKernelName
                                                                              : "transpose2DTiled_32_32_8_" + dtypeStr);
        m_compFuncPSOTranspose[i] = createComputeFuncPSO(defaultLibrary,
                                                         isNull ? nullKernelName : "transpose_" + dtypeStr);
        m_compFuncPSOContiguous[i] = createComputeFuncPSO(defaultLibrary,
                                                          isNull ? nullKernelName : "contiguous_" + dtypeStr);
        m_compFuncPSOReduceTo[i] = createComputeFuncPSO(defaultLibrary,
                                                        isNull ? nullKernelName : "reduceTo_" + dtypeStr);
        m_compFuncPSOReduceToContiguousInner[i] = createComputeFuncPSO(defaultLibrary,
                                                                       isNull ? nullKernelName
                                                                              : "reduceToContiguousInner_" + dtypeStr);
        m_compFuncPSOReduceToContiguousInnerVec[i] = createComputeFuncPSO(
            defaultLibrary, isNull ? nullKernelName : "reduceToContiguousInnerVec_" + dtypeStr);
        m_compFuncPSOReduceToContiguousOuter[i] = createComputeFuncPSO(defaultLibrary,
                                                                       isNull ? nullKernelName
                                                                              : "reduceToContiguousOuter_" + dtypeStr);
        m_compFuncPSOMaxTo[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "maxTo_" + dtypeStr);
        m_compFuncPSOMaxToContiguousInner[i] = createComputeFuncPSO(defaultLibrary,
                                                                    isNull ? nullKernelName
                                                                           : "maxToContiguousInner_" + dtypeStr);
        m_compFuncPSOMaxToContiguousInnerVec[i] = createComputeFuncPSO(defaultLibrary,
                                                                       isNull ? nullKernelName
                                                                              : "maxToContiguousInnerVec_" + dtypeStr);
        m_compFuncPSOMaxToContiguousOuter[i] = createComputeFuncPSO(defaultLibrary,
                                                                    isNull ? nullKernelName
                                                                           : "maxToContiguousOuter_" + dtypeStr);
        m_compFuncPSOSliceSet[i] = createComputeFuncPSO(defaultLibrary,
                                                        isNull ? nullKernelName : "sliceSet_" + dtypeStr);
        m_compFuncPSOTril[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "tril_" + dtypeStr);
        m_compFuncPSOTriu[i] = createComputeFuncPSO(defaultLibrary, isNull ? nullKernelName : "triu_" + dtypeStr);
        m_compFuncPSOIndexSelect[i] = createComputeFuncPSO(defaultLibrary,
                                                           isNull ? nullKernelName : "indexSelect_" + dtypeStr);
        m_compFuncPSOIndexAdd[i] = createComputeFuncPSO(defaultLibrary,
                                                        isNull ? nullKernelName : "indexAdd_" + dtypeStr);
    }

    m_compFuncPSOIota = createComputeFuncPSO(defaultLibrary, "iota");
    m_compFuncPSOArgmaxIndicesSet = createComputeFuncPSO(defaultLibrary, "argmaxIndicesSet");
    m_compFuncPSOMatMulRowM1[0] = createComputeFuncPSO(defaultLibrary, "matrixMulRowM1_4");
    m_compFuncPSOMatMulRowM1[1] = createComputeFuncPSO(defaultLibrary, "matrixMulRowM1Wide");
    m_compFuncPSOMatMulRowM1[2] = createComputeFuncPSO(defaultLibrary, "matrixMulRowM1_small");
    m_compFuncPSOMatMulColumnM1[0] = createComputeFuncPSO(defaultLibrary, "matrixMulColumnM1_small");
    m_compFuncPSOMatMulColumnM1[1] = createComputeFuncPSO(defaultLibrary, "matrixMulColumnM1_large");
    m_compFuncPSOArgmaxIndicesToSet = createComputeFuncPSO(defaultLibrary, "argmaxIndicesToSet");
    defaultLibrary->release();

    m_cmdQueue = createCommandQueue();
    m_cmdBuffer = m_cmdQueue->commandBufferWithUnretainedReferences();
    m_compEncoder->reset(m_cmdBuffer->computeCommandEncoder(MTL::DispatchTypeConcurrent));
    m_fence = m_mtlDevice->newFence();

    // Setup fusion configuration.
    aix::fuse::FuseConfig config;
    config.elementwiseFusion = true;
    config.multiOutputKernels = true;
    config.absorbFills = true;
    config.flushThreshold = 200; // Pending ops before fusion planning runs.
    config.maxBufferSlots = 31;  // There is no method to query the limit in the Metal API.
    config.supportsStridedFusion = true;

    // Setup Fusion callbacks.
    aix::fuse::FuseCallbacks callbacks;
    callbacks.emitFused = std::bind(&DeviceMetal::emitFused, this, std::placeholders::_1);
    callbacks.emitSingle = std::bind(&DeviceMetal::emitSingle, this, std::placeholders::_1);
    callbacks.finishFlush = std::bind(&DeviceMetal::finishFlush, this);
    callbacks.getKernelCacheStats = std::bind(&DeviceMetal::getKernelCacheStats, this);
    m_fuseEngine = std::make_unique<aix::fuse::FuseEngine>(config, std::move(callbacks));
    m_kernelGen = std::make_unique<aixDeviceMetalKernelGen>(m_mtlDevice, *m_compEncoder);
}

// Destructor
DeviceMetal::~DeviceMetal()
{
    // Flush lazy work and finish every submitted batch before releasing kernels or buffers.
    DeviceMetal::synchronize();

    m_fuseEngine.reset();
    m_kernelGen.reset();

    m_bufferCache->clear();

    // Note: No need to release MTL Buffer objects in m_allocMap.
    m_compEncoder->endEncoding();

    for (const auto& [key, pipeline] : m_customPipelines)
    {
        pipeline.state->release();
    }

    for (size_t i = 0; i < aix::DataTypeCount; ++i)
    {
        for (size_t j = 0; j < aix::DataTypeCount; ++j)
        {
            m_compFuncPSOCopyAA[i][j]->release();
            m_compFuncPSOFill[i][j]->release();
            m_compFuncPSOFillStrided[i][j]->release();
        }
        m_compFuncPSOAdd[i]->release();
        m_compFuncPSOAddStrided[i]->release();
        m_compFuncPSOSub[i]->release();
        m_compFuncPSOSubStrided[i]->release();
        m_compFuncPSOMul[i]->release();
        m_compFuncPSOMulStrided[i]->release();
        m_compFuncPSODiv[i]->release();
        m_compFuncPSODivStrided[i]->release();
        m_compFuncPSOUnary[i]->release();
        m_compFuncPSOUnaryStrided[i]->release();
        m_compFuncPSOCompare[i]->release();
        m_compFuncPSOWhere[i]->release();
        m_compFuncPSOFillMin[i]->release();
        m_compFuncPSOFillMinStrided[i]->release();
        m_compFuncPSOSqrt[i]->release();
        m_compFuncPSOSqrtStrided[i]->release();
        m_compFuncPSOSin[i]->release();
        m_compFuncPSOSinStrided[i]->release();
        m_compFuncPSOCos[i]->release();
        m_compFuncPSOCosStrided[i]->release();
        m_compFuncPSOTanh[i]->release();
        m_compFuncPSOTanhStrided[i]->release();
        m_compFuncPSOLog[i]->release();
        m_compFuncPSOLogStrided[i]->release();
        m_compFuncPSOExp[i]->release();
        m_compFuncPSOExpStrided[i]->release();
        m_compFuncPSOPow[i]->release();
        m_compFuncPSOPowStrided[i]->release();
        m_compFuncPSOSum[i]->release();
        m_compFuncPSOMax[i]->release();
        m_compFuncPSOArgmaxInit[i]->release();
        m_compFuncPSOArgmaxReduce[i]->release();
        m_compFuncPSOArgmaxToLogical[i]->release();
        m_compFuncPSOMatMulStrided[i]->release();
        m_compFuncPSOMatMulStridedM1[i]->release();
        m_compFuncPSOMatMulStridedTiled1616[i]->release();
        m_compFuncPSOMatMulTiledBC6464888[i]->release();
        m_compFuncPSOMatMulTiled32x32[i]->release();
        m_compFuncPSOMatMulTiled32x64[i]->release();
        m_compFuncPSOMatMulTiled32x128[i]->release();
        m_compFuncPSOTranspose2D[i]->release();
        m_compFuncPSOTranspose2DTiled16x16x8[i]->release();
        m_compFuncPSOTranspose2DTiled32x32x8[i]->release();
        m_compFuncPSOTranspose[i]->release();
        m_compFuncPSOContiguous[i]->release();
        m_compFuncPSOReduceTo[i]->release();
        m_compFuncPSOReduceToContiguousInner[i]->release();
        m_compFuncPSOReduceToContiguousInnerVec[i]->release();
        m_compFuncPSOReduceToContiguousOuter[i]->release();
        m_compFuncPSOMaxTo[i]->release();
        m_compFuncPSOMaxToContiguousInner[i]->release();
        m_compFuncPSOMaxToContiguousInnerVec[i]->release();
        m_compFuncPSOMaxToContiguousOuter[i]->release();
        m_compFuncPSOSliceSet[i]->release();
        m_compFuncPSOTril[i]->release();
        m_compFuncPSOTriu[i]->release();
        m_compFuncPSOIndexSelect[i]->release();
        m_compFuncPSOIndexAdd[i]->release();
    }
    m_compFuncPSOIota->release();
    m_compFuncPSOArgmaxIndicesSet->release();
    m_compFuncPSOArgmaxIndicesToSet->release();
    for (auto pso : m_compFuncPSOMatMulRowM1)
    {
        pso->release();
    }
    for (auto pso : m_compFuncPSOMatMulColumnM1)
    {
        pso->release();
    }

    m_fence->release();
    m_cmdQueue->release();
    m_mtlDevice->release();
    m_pool->release();
}

// Allocate GPU memory and return MTL Buffer contents and keeps MTL Buffer pointers in a hashmap.
void* DeviceMetal::allocate(size_t size)
{
    // Empty tensors still need an owned buffer; Metal's internal allocator requires positive sizes.
    auto mtlBuf = newBuffer(std::max<size_t>(size, 1));
    auto contentPtr = mtlBuf->contents();
    m_allocMap[contentPtr] = mtlBuf;
    m_fuseEngine->retainBuffer(contentPtr);
    m_fuseEngine->invalidateBuffer(contentPtr);
    return contentPtr;
}

void* DeviceMetal::allocate(size_t size, DataType dtype)
{
    return allocate(align(size, TOTAL_COMPONENT_COUNT) * dataTypeSize(dtype));
}

// Deallocate GPU memory if it's allocated by current device.
void DeviceMetal::deallocate(void* memory)
{
    if (!isDeviceBuffer(memory))
        throw std::invalid_argument("DeviceMetal::deallocate() - Found different type of memory to free.");
    auto mtlBuf = m_allocMap[memory];
    m_fuseEngine->releaseBuffer(memory);
    // IMPORTANT: Delay all deallocations of device buffers until all commands in the batch queue are executed.
    m_tempBuffers.emplace_back(mtlBuf, mtlBuf->contents());
}

// Packed stores may round up into padding only when no other tensor elements follow the output.
static bool coversStorage(const DeviceTensorParams& result)
{
    return result.isContiguous && result.offset == 0 &&
           result.size * Device::dataTypeSize(result.dtype) == result.storageBytes;
}

static std::vector<size_t> packTensorLayout(const DeviceTensorParams& params)
{
    // A flat device descriptor may specify only its contiguous element count.
    if (params.isContiguous && params.strides.empty() && params.size > 1)
    {
        return {params.offset, 1, params.size, 1};
    }
    assert(params.shape.size() == params.strides.size());

    const size_t rank = params.shape.size();
    std::vector<size_t> layout(2 + 2 * rank);
    layout[0] = params.offset;
    layout[1] = rank;
    for (size_t i = 0; i < rank; ++i)
    {
        layout[2 + i] = params.shape[i];
        layout[2 + rank + i] = params.strides[i];
    }
    return layout;
}

void DeviceMetal::bindTensorLayout(const DeviceTensorParams& params, uint32_t bufferIndex)
{
    const auto layout = packTensorLayout(params);
    m_compEncoder->setBytes(layout.data(), layout.size() * sizeof(size_t), bufferIndex);
}

void DeviceMetal::recordBinary(aix::fuse::OpType type, const DeviceTensorParams& a1, const DeviceTensorParams& a2,
                               const DeviceTensorParams& result)
{
    if (result.size == 0)
        return;
    if (coversStorage(result))
    {
        m_fuseEngine->record(type, a1, a2, result);
        return;
    }

    // Fusion tracks producers by base and offset, which cannot order overlapping views.
    flushPendingFusedWork();
    emitSingle({type, a1, a2, result});
}

void DeviceMetal::add(const DeviceTensorParams& a1, const DeviceTensorParams& a2, const DeviceTensorParams& result)
{
    recordBinary(aix::fuse::OpType::Add, a1, a2, result);
}

void DeviceMetal::sub(const DeviceTensorParams& a1, const DeviceTensorParams& a2, const DeviceTensorParams& result)
{
    recordBinary(aix::fuse::OpType::Sub, a1, a2, result);
}

void DeviceMetal::mul(const DeviceTensorParams& a1, const DeviceTensorParams& a2, const DeviceTensorParams& result)
{
    recordBinary(aix::fuse::OpType::Mul, a1, a2, result);
}

void DeviceMetal::div(const DeviceTensorParams& a1, const DeviceTensorParams& a2, const DeviceTensorParams& result)
{
    recordBinary(aix::fuse::OpType::Div, a1, a2, result);
}

void DeviceMetal::neg(const DeviceTensorParams& a1, const DeviceTensorParams& result)
{
    if (result.size == 0)
        return;
    m_fuseEngine->record(aix::fuse::OpType::Negate, a1, result);
}

void DeviceMetal::recordOrExecute(aix::fuse::OpRecord&& op)
{
    if (coversStorage(op.output))
    {
        m_fuseEngine->record(std::move(op));
        return;
    }

    // Partial writes must preserve every other element in the allocation.
    flushPendingFusedWork();
    emitSingle(op);
}

void DeviceMetal::compare(const DeviceTensorParams& lhs, const DeviceTensorParams& rhs,
                          const DeviceTensorParams& result, CompareOp op)
{
    detail::validateComparison(lhs, rhs, result, op);
    validateDataType(lhs.dtype);
    if (result.size == 0)
        return;
    if (!isDeviceBuffer(lhs.data) || !isDeviceBuffer(rhs.data) || !isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::compare() requires buffers on this device.");

    recordOrExecute({op, lhs, rhs, result});
}

void DeviceMetal::where(const DeviceTensorParams& condition, const DeviceTensorParams& lhs,
                        const DeviceTensorParams& rhs, const DeviceTensorParams& result)
{
    detail::validateWhere(condition, lhs, rhs, result);
    validateDataType(result.dtype);
    if (result.size == 0)
        return;
    if (!isDeviceBuffer(condition.data) || !isDeviceBuffer(lhs.data) || !isDeviceBuffer(rhs.data) ||
        !isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::where() requires buffers on this device.");

    recordOrExecute({aix::fuse::OpType::Where, condition, lhs, rhs, result});
}

void DeviceMetal::iota(const DeviceTensorParams& result, int64_t start)
{
    if (result.dtype != DataType::kInt64)
        throw std::invalid_argument("iota() requires an Int64 destination.");
    detail::validateIota(result.size, start);
    if (result.size == 0)
        return;
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::iota() requires a buffer on this device.");

    recordOrExecute({start, result});
}

void DeviceMetal::fill(const void* scalar, DataType scalarDType, const DeviceTensorParams& result)
{
    if (result.size == 0)
        return;
    validateDataType(scalarDType);
    validateDataType(result.dtype);
    if (coversStorage(result))
    {
        m_fuseEngine->recordFill(scalar, scalarDType, result);
        return;
    }
    auto pso = m_compFuncPSOFillStrided[static_cast<size_t>(scalarDType)][static_cast<size_t>(result.dtype)];
    executeStridedFill(result, pso, scalar, dataTypeSize(scalarDType));
}

void DeviceMetal::fillMin(const DeviceTensorParams& result)
{
    if (result.size == 0)
        return;
    validateDataType(result.dtype);
    if (coversStorage(result))
    {
        m_fuseEngine->recordFillMin(result);
        return;
    }
    executeStridedFill(result, m_compFuncPSOFillMinStrided[static_cast<size_t>(result.dtype)]);
}

void DeviceMetal::executeStridedFill(const DeviceTensorParams& result, const MTL::ComputePipelineState* pso,
                                     const void* scalar, size_t scalarBytes)
{
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::fill() result must have GPU memory.");

    // A partial fill cannot be folded into a uniform value for the whole buffer.
    flushPendingFusedWork();
    m_compEncoder->setComputePipelineState(pso);
    m_compEncoder->setBuffer(m_allocMap[result.data], 0, 0);
    bindElementwiseLayout(*m_compEncoder, result, 1);
    if (scalar)
        m_compEncoder->setBytes(scalar, scalarBytes, 2);
    NS::UInteger w = std::min(result.size, pso->maxTotalThreadsPerThreadgroup());
    m_compEncoder->dispatchThreads({result.size, 1, 1}, {w, 1, 1});
    commitBatchQueue();
}

void DeviceMetal::executeGlobalReduction(const DeviceTensorParams& a, const DeviceTensorParams& result, ReduceOp op)
{
    flushPendingFusedWork();
    assert(result.isContiguous == true);
    auto iDType = static_cast<size_t>(result.dtype);
    const bool isSum = op == ReduceOp::kSum;
    auto compFuncPSO = isSum ? m_compFuncPSOSum[iDType] : m_compFuncPSOMax[iDType];

    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal global reduction result must have GPU memory.");

    size_t maxThreadsPerTG = std::min<size_t>(m_maxThreadsPerThreadgroup, compFuncPSO->maxTotalThreadsPerThreadgroup());

    auto bufSrc = getReadOnlyMTLBuffer(a.data, a.size, dataTypeSize(a.dtype));
    auto bufResult = m_allocMap[result.data];
    MTL::Buffer* bufTemp = nullptr;
    MTL::Buffer* bufAlternate = nullptr;
    // Pack once and rebind at each stage because a batch commit resets the encoder.
    const auto layout = packTensorLayout(a);

    auto encodeReduction =
        [&](const MTL::Buffer* srcBuffer, MTL::Buffer* dstBuffer, size_t elementCount, size_t useLayout)
    {
        // Threadgroup barriers cannot protect input reads in other threadgroups.
        assert(srcBuffer != dstBuffer && "Global reduction stages require separate input and output buffers.");
        m_compEncoder->setComputePipelineState(compFuncPSO);
        m_compEncoder->setBuffer(srcBuffer, 0, 0);
        m_compEncoder->setBuffer(dstBuffer, 0, 1);
        m_compEncoder->setBytes(&elementCount, sizeof(elementCount), 2);
        m_compEncoder->setBytes(&useLayout, sizeof(useLayout), 3);
        m_compEncoder->setBytes(layout.data(), layout.size() * sizeof(size_t), 4);

        NS::UInteger w = std::min(elementCount, maxThreadsPerTG);
        m_compEncoder->dispatchThreads({elementCount, 1, 1}, {w, 1, 1});
        commitBatchQueue();
    };

    size_t elementCount = a.size;
    size_t useLayout = (a.isContiguous && a.offset == 0) ? 0 : 1;
    if (isSum)
    {
        const MTL::Buffer* reductionSrc = bufSrc;
        while (true)
        {
            size_t reducedCount = (elementCount + maxThreadsPerTG - 1) / maxThreadsPerTG;
            if (reducedCount == 1)
            {
                encodeReduction(reductionSrc, bufResult, elementCount, useLayout);
                break;
            }

            if (!bufTemp)
            {
                bufTemp = m_allocMap[allocate(reducedCount, a.dtype)];
            }

            encodeReduction(reductionSrc, bufTemp, elementCount, useLayout);
            reductionSrc = bufTemp;
            std::swap(bufTemp, bufAlternate);
            elementCount = reducedCount;
            useLayout = 0;
        }
    }
    else
    {
        size_t reducedCount = (elementCount + maxThreadsPerTG - 1) / maxThreadsPerTG;
        bufTemp = m_allocMap[allocate(reducedCount, a.dtype)];
        encodeReduction(bufSrc, bufTemp, elementCount, useLayout);
        while (elementCount > 1)
        {
            elementCount = (elementCount + maxThreadsPerTG - 1) / maxThreadsPerTG;
            if (elementCount == 1)
                break;
            if (!bufAlternate)
            {
                reducedCount = (elementCount + maxThreadsPerTG - 1) / maxThreadsPerTG;
                bufAlternate = m_allocMap[allocate(reducedCount, a.dtype)];
            }
            encodeReduction(bufTemp, bufAlternate, elementCount, 0);
            std::swap(bufTemp, bufAlternate);
        }
        copy(bufTemp->contents(), a.dtype, result.data, result.dtype, 1);
    }

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    if (bufTemp)
    {
        deallocate(bufTemp->contents());
    }
    if (bufAlternate)
    {
        deallocate(bufAlternate->contents());
    }
}

void DeviceMetal::sqrt(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Sqrt, a, result);
}

void DeviceMetal::sin(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Sin, a, result);
}

void DeviceMetal::cos(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Cos, a, result);
}

void DeviceMetal::tanh(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Tanh, a, result);
}

void DeviceMetal::log(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Log, a, result);
}

void DeviceMetal::exp(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    m_fuseEngine->record(aix::fuse::OpType::Exp, a, result);
}

void DeviceMetal::pow(const DeviceTensorParams& a, const DeviceTensorParams& exp, const DeviceTensorParams& result)
{
    recordBinary(aix::fuse::OpType::Pow, a, exp, result);
}

void DeviceMetal::executeGlobalArgmax(const DeviceTensorParams& a, const DeviceTensorParams& result)
{
    flushPendingFusedWork();
    assert(result.isContiguous == true);
    if (result.dtype != DataType::kInt32)
    {
        throw std::invalid_argument("DeviceMetal global argmax requires an int32 result.");
    }

    assert(a.size > 0);
    auto iDType = static_cast<size_t>(a.dtype);
    auto argmaxInitPSO = m_compFuncPSOArgmaxInit[iDType];
    auto argmaxReducePSO = m_compFuncPSOArgmaxReduce[iDType];
    size_t maxThreadsPerTG = std::min<size_t>(m_maxThreadsPerThreadgroup,
                                              argmaxReducePSO->maxTotalThreadsPerThreadgroup());

    auto bufSrc = getReadOnlyMTLBuffer(a.data, a.size, dataTypeSize(a.dtype));
    auto bufTempValues = m_allocMap[allocate(a.size, a.dtype)];
    auto bufTempIndices = m_allocMap[allocate(a.size, DataType::kInt32)];
    MTL::Buffer* bufAlternateValues = nullptr;
    MTL::Buffer* bufAlternateIndices = nullptr;

    auto encodeArgmaxInit = [&]()
    {
        size_t useLayout = (a.isContiguous && a.offset == 0) ? 0 : 1;
        m_compEncoder->setComputePipelineState(argmaxInitPSO);
        m_compEncoder->setBuffer(bufSrc, 0, 0);
        m_compEncoder->setBuffer(bufTempValues, 0, 1);
        m_compEncoder->setBuffer(bufTempIndices, 0, 2);
        m_compEncoder->setBytes(&useLayout, sizeof(useLayout), 3);
        bindTensorLayout(a, 4);

        NS::UInteger w = std::min(a.size, static_cast<size_t>(argmaxInitPSO->maxTotalThreadsPerThreadgroup()));
        m_compEncoder->dispatchThreads({a.size, 1, 1}, {w, 1, 1});
        commitBatchQueue();
    };

    auto encodeArgmaxReduce = [&](const MTL::Buffer* inValues, const MTL::Buffer* inIndices, MTL::Buffer* outValues,
                                  MTL::Buffer* outIndices, size_t elementCount)
    {
        // Threadgroup barriers cannot protect input reads in other threadgroups.
        assert(inValues != outValues && inIndices != outIndices &&
               "Global argmax stages require separate input and output buffers.");
        m_compEncoder->setComputePipelineState(argmaxReducePSO);
        m_compEncoder->setBuffer(inValues, 0, 0);
        m_compEncoder->setBuffer(inIndices, 0, 1);
        m_compEncoder->setBuffer(outValues, 0, 2);
        m_compEncoder->setBuffer(outIndices, 0, 3);

        NS::UInteger w = std::min(elementCount, maxThreadsPerTG);
        m_compEncoder->dispatchThreads({elementCount, 1, 1}, {w, 1, 1});
        commitBatchQueue();
    };

    encodeArgmaxInit();

    size_t elementCount = a.size;
    while (elementCount > 1)
    {
        size_t reducedCount = (elementCount + maxThreadsPerTG - 1) / maxThreadsPerTG;
        if (!bufAlternateValues)
        {
            bufAlternateValues = m_allocMap[allocate(reducedCount, a.dtype)];
            bufAlternateIndices = m_allocMap[allocate(reducedCount, DataType::kInt32)];
        }
        encodeArgmaxReduce(bufTempValues, bufTempIndices, bufAlternateValues, bufAlternateIndices, elementCount);
        std::swap(bufTempValues, bufAlternateValues);
        std::swap(bufTempIndices, bufAlternateIndices);
        elementCount = reducedCount;
    }

    copy(bufTempIndices->contents(), DataType::kInt32, result.data, result.dtype, 1);

    freeTemporaryBuffer(bufSrc);
    deallocate(bufTempValues->contents());
    deallocate(bufTempIndices->contents());
    if (bufAlternateValues)
    {
        deallocate(bufAlternateValues->contents());
        deallocate(bufAlternateIndices->contents());
    }
}

void DeviceMetal::matmul(const DeviceTensorParams& a, const DeviceTensorParams& b, const DeviceTensorParams& result)
{
    if (result.size == 0)
        return;
    if (a.shape[1] == 0)
    {
        const float zero = 0;
        fill(&zero, DataType::kFloat32, result);
        return;
    }

    flushPendingFusedWork();
    assert(result.isContiguous == true);
    validateDataType(result.dtype);
    auto iDType = static_cast<size_t>(result.dtype);

    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::matmul() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto buf1 = getReadOnlyMTLBuffer(a.data, a.size, dataTypeSize(a.dtype));
    auto buf2 = getReadOnlyMTLBuffer(b.data, b.size, dataTypeSize(b.dtype));
    auto bufResult = m_allocMap[result.data];
    auto buf1Size = MatrixSize{a.shape[0], a.shape[1]};
    auto buf2Size = MatrixSize{b.shape[0], b.shape[1]};

    size_t M = buf1Size.rows;
    size_t K = buf1Size.cols;
    size_t N = buf2Size.cols;

    // HEURISTIC FOR KERNEL SELECTION
    // The tiled kernel is insanely fast for large matrices but carries minor overhead
    // for very small matrices. If dimensions are tiny, the Level 1 kernel is preferred.
    const bool useStridedM1 = M == 1;
    const bool useTiled = !useStridedM1 && M >= 16 && N >= 16 && K >= 16;

    if (useStridedM1)
    {
        // The specialized paths use 32-bit relative indices; offsets stay in the
        // Metal buffer bindings. Also leave room for the column kernel's K step.
        if (result.dtype == DataType::kFloat32 && a.strides[1] == 1 && b.strides[0] == 1 && K > 32 && K % 4 == 0 &&
            N >= 4 && (K <= 64 || N >= 512) && K <= UINT32_MAX - 127 && N <= UINT32_MAX &&
            b.strides[1] <= UINT32_MAX / N && K <= UINT32_MAX - N * b.strides[1])
        {
            const bool large = K > 64;
            const uint32_t params[] = {static_cast<uint32_t>(K), static_cast<uint32_t>(N),
                                       static_cast<uint32_t>(b.strides[1])};
            auto pso = m_compFuncPSOMatMulColumnM1[large];
            m_compEncoder->setComputePipelineState(pso);
            m_compEncoder->setBuffer(buf1, a.offset * sizeof(float), 0);
            m_compEncoder->setBuffer(buf2, b.offset * sizeof(float), 1);
            m_compEncoder->setBuffer(bufResult, 0, 2);
            m_compEncoder->setBytes(params, sizeof(params), 3);
            const size_t groups = large ? 8 : 1;
            assert(32 * groups <= pso->maxTotalThreadsPerThreadgroup());
            m_compEncoder->dispatchThreadgroups({(N + 31) / 32, 1, 1}, {32, groups, 1});
            freeTemporaryBuffer(buf1);
            freeTemporaryBuffer(buf2);
            commitBatchQueue();
            return;
        }
        if (result.dtype == DataType::kFloat32 && a.strides[1] == 1 && b.strides[1] == 1 && K > 32 &&
            ((K % 32 == 0 && N >= 512 && N % 64 == 0) || (K <= 128 && N >= 32 && N < 512 && N % 32 == 0)) &&
            K <= UINT32_MAX && N <= UINT32_MAX && b.strides[0] <= UINT32_MAX / K && N <= UINT32_MAX - K * b.strides[0])
        {
            const bool small = K <= 128 && N < 512;
            const bool wide = N >= 2048 && N % 256 == 0;
            const size_t groups = small ? 2 : (wide ? 8 : 4);
            const size_t columnsPerThreadgroup = small ? 32 : 64;
            const uint32_t params[] = {static_cast<uint32_t>(K), static_cast<uint32_t>(N),
                                       static_cast<uint32_t>(b.strides[0])};
            auto pso = m_compFuncPSOMatMulRowM1[small ? 2 : (wide ? 1 : 0)];
            m_compEncoder->setComputePipelineState(pso);
            m_compEncoder->setBuffer(buf1, a.offset * sizeof(float), 0);
            m_compEncoder->setBuffer(buf2, b.offset * sizeof(float), 1);
            m_compEncoder->setBuffer(bufResult, 0, 2);
            m_compEncoder->setBytes(params, sizeof(params), 3);
            assert(32 * groups <= pso->maxTotalThreadsPerThreadgroup());
            m_compEncoder->dispatchThreadgroups({N / columnsPerThreadgroup, 1, 1}, {32, groups, 1});
            freeTemporaryBuffer(buf1);
            freeTemporaryBuffer(buf2);
            commitBatchQueue();
            return;
        }
        // A single row only needs its reduction/output extents and element strides.
        const size_t groups = result.dtype == DataType::kFloat32 && K <= 128 && N <= 128 ? 1 : 4;
        const size_t params[] = {K, N, a.offset, b.offset, a.strides[1], b.strides[0], b.strides[1], groups};
        auto pso = m_compFuncPSOMatMulStridedM1[iDType];
        m_compEncoder->setComputePipelineState(pso);
        m_compEncoder->setBuffer(buf1, 0, 0);
        m_compEncoder->setBuffer(buf2, 0, 1);
        m_compEncoder->setBuffer(bufResult, 0, 2);
        m_compEncoder->setBytes(params, sizeof(params), 3);
        assert(128 <= pso->maxTotalThreadsPerThreadgroup());
        const size_t columns = 4 * groups;
        m_compEncoder->dispatchThreadgroups({(N + columns - 1) / columns, 1, 1}, {32, groups, 1});
        freeTemporaryBuffer(buf1);
        freeTemporaryBuffer(buf2);
        commitBatchQueue();
        return;
    }

    // Select the appropriate Pipeline State Object, compute kernel.
    auto compFuncPSO = useTiled ? m_compFuncPSOMatMulStridedTiled1616[iDType] : m_compFuncPSOMatMulStrided[iDType];

    m_compEncoder->setComputePipelineState(compFuncPSO);

    // Bindings remain exactly the same for both kernels!
    m_compEncoder->setBuffer(buf1, 0, 0);
    m_compEncoder->setBuffer(buf2, 0, 1);
    m_compEncoder->setBuffer(bufResult, 0, 2);
    m_compEncoder->setBytes(&buf1Size, sizeof(MatrixSize), 3);
    m_compEncoder->setBytes(&buf2Size, sizeof(MatrixSize), 4);

    bindTensorLayout(a, 5);
    bindTensorLayout(b, 6);

    if (useTiled)
    {
        // Tiled threadgroup dispatch.
        constexpr NS::UInteger TILE_SIZE = 16;
        assert(TILE_SIZE * TILE_SIZE <= compFuncPSO->maxTotalThreadsPerThreadgroup());

        // Calculate the number of threadgroups (ceiling division to pad edges)
        NS::UInteger tgX = (N + TILE_SIZE - 1) / TILE_SIZE;
        NS::UInteger tgY = (M + TILE_SIZE - 1) / TILE_SIZE;

        // Note: dispatchThreadgroups MUST be used here, NOT dispatchThreads
        m_compEncoder->dispatchThreadgroups({tgX, tgY, 1}, {TILE_SIZE, TILE_SIZE, 1});
    }
    else
    {
        // Simple threadgroup dispatch.
        constexpr NS::UInteger tileWidth = 8;
        constexpr NS::UInteger tileHeight = 8;
        assert(tileWidth * tileHeight <= compFuncPSO->maxTotalThreadsPerThreadgroup());

        // dispatchThreads safely handles edge bounds automatically via non-uniform grids
        m_compEncoder->dispatchThreads({N, M, 1}, {tileWidth, tileHeight, 1});
    }

    freeTemporaryBuffer(buf1);
    freeTemporaryBuffer(buf2);
    commitBatchQueue();
}

void DeviceMetal::transpose(const DeviceTensorParams& a, const DeviceTensorParams& result, size_t dim0, size_t dim1)
{
    flushPendingFusedWork();
    assert(result.isContiguous == true);
    auto iDType = static_cast<size_t>(result.dtype);
    // Use fast and simplified version of the general transpose for matrix transpose operations.
    if (a.isContiguous && a.offset == 0 && a.shape.size() == 2 && dim0 == 0 && dim1 == 1)
    {
        transpose2D(a, result);
        return;
    }

    if (a.strides.size() > 16)
        throw std::invalid_argument("Metal device does not support tensors with more than 16 dimensions for "
                                    "acceleration.");

    validateDataType(result.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::transpose() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto bufData = getReadOnlyMTLBuffer(a.data, a.size, dataTypeSize(a.dtype));
    auto bufResult = m_allocMap[result.data];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(m_compFuncPSOTranspose[iDType]);
    m_compEncoder->setBuffer(bufData, 0, 0);
    m_compEncoder->setBuffer(bufResult, 0, 1);
    m_compEncoder->setBytes(&dim0, sizeof(dim0), 2);
    m_compEncoder->setBytes(&dim1, sizeof(dim1), 3);
    bindTensorLayout(a, 4);
    m_compEncoder->setBytes(&a.size, sizeof(a.size), 5);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(a.size, m_compFuncPSOTranspose[iDType]->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({a.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufData);
    commitBatchQueue();
}

void DeviceMetal::copy(const void* src, DataType srcDType, void* dst, DataType dstDType, size_t size)
{
    if (size == 0)
        return;
    flushPendingFusedWork();
    validateDataType(srcDType);
    validateDataType(dstDType);
    auto iSrcDType = static_cast<size_t>(srcDType);
    auto iDstDType = static_cast<size_t>(dstDType);

    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst))
        throw std::invalid_argument("DeviceMetal::copy() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto buf1 = getReadOnlyMTLBuffer(src, size, dataTypeSize(srcDType));
    auto bufResult = m_allocMap[dst];
    auto compFuncPSO = m_compFuncPSOCopyAA[iSrcDType][iDstDType];

    // Calculate maximum thread group dimensions
    auto asize = align(size, TOTAL_COMPONENT_COUNT) / TOTAL_COMPONENT_COUNT;
    NS::UInteger w = std::min(asize, compFuncPSO->maxTotalThreadsPerThreadgroup());

    encodeComputeCommandDoubleBuffer(buf1, bufResult, compFuncPSO, {asize, 1, 1}, {w, 1, 1});
    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(buf1);
    commitBatchQueue();
}

void DeviceMetal::copyImmediate(const void* src, DataType srcDType, void* dst, DataType dstDType, size_t size)
{
    copy(src, srcDType, dst, dstDType, size);
    synchronize();
}

void DeviceMetal::contiguous(const DeviceTensorParams& src, const DeviceTensorParams& dst)
{
    if (src.size == 0)
        return;
    flushPendingFusedWork();
    // Contiguous source strides can still require a copy to normalize a storage offset.
    assert(dst.isContiguous == true);
    validateDataType(src.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::contiguous() result must have GPU memory.");

    auto iDType = static_cast<size_t>(src.dtype);
    assert(src.shape.size() == src.strides.size());

    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];
    auto computePSO = m_compFuncPSOContiguous[iDType];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(computePSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    bindElementwiseLayout(*m_compEncoder, src, 2);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(dst.size, computePSO->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::reduce(const DeviceTensorParams& src, const DeviceTensorParams& dst, ReduceOp op,
                         std::span<const size_t> axes, bool accumulate)
{
    assert(src.size > 0 && dst.size > 0);
    assert(src.shape.size() == src.strides.size() && dst.shape.size() == src.shape.size());
    assert(dst.isContiguous && dst.offset == 0);
    if (static_cast<size_t>(src.dtype) >= DataTypeCount)
    {
        throw std::invalid_argument("Unsupported reduction dtype or mode.");
    }
    switch (op)
    {
        case ReduceOp::kSum:
        case ReduceOp::kMax:
            if (src.dtype != dst.dtype)
                throw std::invalid_argument("Sum/max reduction dtypes must match.");
            break;
        default:
            throw std::invalid_argument("Unsupported reduction operation.");
    }
    const bool globalOverwrite = axes.empty() && !accumulate;
    if (src.dtype == DataType::kFloat64 || !isDeviceBuffer(dst.data) || (src.shape.size() > 16 && !globalOverwrite))
    {
        synchronize();
        defaultDevice.reduce(src, dst, op, axes, accumulate);
        return;
    }

    // Preserve the specialized global schedules.
    if (globalOverwrite)
    {
        executeGlobalReduction(src, dst, op);
        return;
    }
    auto route = buildReductionRoute(src, dst, axes);
    flushPendingFusedWork();
    executeShapeReduction(src, dst, route, op, accumulate);
}

void DeviceMetal::argmax(const DeviceTensorParams& src, const DeviceTensorParams& dst, std::span<const size_t> axes)
{
    assert(src.size > 0 && dst.size > 0);
    assert(src.shape.size() == src.strides.size() && dst.shape.size() == src.shape.size());
    assert(dst.isContiguous && dst.offset == 0);
    if (static_cast<size_t>(src.dtype) >= DataTypeCount || dst.dtype != DataType::kInt32 || axes.size() > 1 ||
        (!axes.empty() && axes[0] >= src.shape.size()))
    {
        throw std::invalid_argument("Argmax requires Int32 output with all axes or one normalized axis.");
    }
    if ((axes.empty() ? src.size : src.shape[axes[0]]) - 1 > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    {
        throw std::invalid_argument("Argmax indices must be representable in Int32.");
    }
    if (src.dtype == DataType::kFloat64 || !isDeviceBuffer(dst.data))
    {
        synchronize();
        defaultDevice.argmax(src, dst, axes);
        return;
    }
    if (axes.empty())
        executeGlobalArgmax(src, dst);
    else
    {
        flushPendingFusedWork();
        encodeArgmaxTo(src, dst, axes[0], m_compFuncPSOArgmaxToLogical[static_cast<size_t>(src.dtype)]);
    }
}

void DeviceMetal::argmaxMask(const DeviceTensorParams& a, const DeviceTensorParams& result,
                             std::span<const size_t> axes)
{
    if (axes.size() > 1 || (!axes.empty() && axes[0] >= a.shape.size()))
        throw std::invalid_argument("Argmax mask requires all axes or one normalized axis.");
    if (!axes.empty())
    {
        const size_t dim = axes[0];
        flushPendingFusedWork();
        assert(result.isContiguous == true);
        if (result.dtype != DataType::kInt32)
        {
            throw std::invalid_argument("DeviceMetal::argmaxMask supports only int32 data type for its result.");
        }

        if (a.dtype == DataType::kFloat64 || !isDeviceBuffer(result.data))
        {
            synchronize();
            defaultDevice.argmaxMask(a, result, axes);
            return;
        }

        assert(dim < a.shape.size());
        assert(a.shape.size() == a.strides.size());
        assert(a.shape.size() == result.strides.size());
        assert(result.size > 0);

        auto reducedShape = a.shape;
        reducedShape[dim] = 1;

        Stride reducedStrides(reducedShape.size());
        size_t reducedSize = 1;
        for (int64_t i = static_cast<int64_t>(reducedShape.size()) - 1; i >= 0; --i)
        {
            reducedStrides[i] = reducedSize;
            reducedSize *= reducedShape[i];
        }

        auto winningCoords = DeviceTensorParams{.data = allocate(reducedSize, DataType::kInt32),
                                                .dtype = DataType::kInt32,
                                                .isContiguous = true,
                                                .offset = 0,
                                                .shape = reducedShape,
                                                .size = reducedSize,
                                                .strides = reducedStrides};

        argmax(a, winningCoords, axes);

        int32_t zero = 0;
        fill(&zero, DataType::kInt32, result);
        flushPendingFusedWork();

        auto shapeSize = a.shape.size();
        auto bufWinningCoords = m_allocMap[winningCoords.data];
        auto bufDst = m_allocMap[result.data];
        auto bufShape = getReadOnlyMTLBuffer(a.shape.data(), shapeSize, sizeof(size_t));
        auto bufStrides = getReadOnlyMTLBuffer(result.strides.data(), shapeSize, sizeof(size_t));

        m_compEncoder->setComputePipelineState(m_compFuncPSOArgmaxIndicesToSet);
        m_compEncoder->setBuffer(bufWinningCoords, 0, 0);
        m_compEncoder->setBuffer(bufDst, 0, 1);
        m_compEncoder->setBuffer(bufShape, 0, 2);
        m_compEncoder->setBuffer(bufStrides, 0, 3);
        m_compEncoder->setBytes(&shapeSize, sizeof(shapeSize), 4);
        m_compEncoder->setBytes(&dim, sizeof(dim), 5);

        NS::UInteger w = std::min(
            reducedSize, static_cast<size_t>(m_compFuncPSOArgmaxIndicesToSet->maxTotalThreadsPerThreadgroup()));
        m_compEncoder->dispatchThreads({reducedSize, 1, 1}, {w, 1, 1});

        freeTemporaryBuffer(bufShape);
        freeTemporaryBuffer(bufStrides);
        commitBatchQueue();
        deallocate(winningCoords.data);
        return;
    }
    flushPendingFusedWork();
    assert(result.isContiguous == true);
    if (result.dtype != DataType::kInt32)
    {
        throw std::invalid_argument("DeviceMetal::argmaxMask supports only int32 data type for its result.");
    }

    if (a.dtype == DataType::kFloat64 || !isDeviceBuffer(result.data))
    {
        synchronize();
        defaultDevice.argmaxMask(a, result);
        return;
    }

    auto winningIndex = DeviceTensorParams{.data = allocate(1, DataType::kInt32),
                                           .dtype = DataType::kInt32,
                                           .isContiguous = true,
                                           .offset = 0,
                                           .shape = Shape(a.shape.size(), 1),
                                           .size = 1,
                                           .strides = Stride(a.shape.size(), 1)};

    argmax(a, winningIndex);

    int32_t zero = 0;
    fill(&zero, DataType::kInt32, result);
    flushPendingFusedWork();

    auto bufWinningIndex = m_allocMap[winningIndex.data];
    auto bufResult = m_allocMap[result.data];

    m_compEncoder->setComputePipelineState(m_compFuncPSOArgmaxIndicesSet);
    m_compEncoder->setBuffer(bufWinningIndex, 0, 0);
    m_compEncoder->setBuffer(bufResult, 0, 1);
    m_compEncoder->setBytes(&result.size, sizeof(result.size), 2);
    m_compEncoder->dispatchThreads({1, 1, 1}, {1, 1, 1});
    commitBatchQueue();

    deallocate(winningIndex.data);
}

void DeviceMetal::executeShapeReduction(const DeviceTensorParams& src, const DeviceTensorParams& dst,
                                        const ReductionRoute& route, ReduceOp op, bool accumulate)
{
    const bool isSum = op == ReduceOp::kSum;
    auto iDType = static_cast<size_t>(src.dtype);
    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];

    if (route.useInnerVectorized)
    {
        auto pso = isSum ? m_compFuncPSOReduceToContiguousInnerVec[iDType]
                         : m_compFuncPSOMaxToContiguousInnerVec[iDType];
        size_t vecCountPerOutput = route.reduceExtent / VECTOR_TYPE_COMPONENT_COUNT;
        size_t srcVecOffset = src.offset / VECTOR_TYPE_COMPONENT_COUNT;
        auto threads = selectReductionThreads(pso, vecCountPerOutput);

        m_compEncoder->setComputePipelineState(pso);
        m_compEncoder->setBuffer(bufSrc, 0, 0);
        m_compEncoder->setBuffer(bufDst, 0, 1);
        m_compEncoder->setBytes(&vecCountPerOutput, sizeof(vecCountPerOutput), 2);
        m_compEncoder->setBytes(&dst.size, sizeof(dst.size), 3);
        m_compEncoder->setBytes(&srcVecOffset, sizeof(srcVecOffset), 4);
        m_compEncoder->setBytes(&accumulate, sizeof(accumulate), 5);
        m_compEncoder->dispatchThreadgroups({dst.size, 1, 1}, {threads, 1, 1});

        freeTemporaryBuffer(bufSrc);
        commitBatchQueue();
        return;
    }

    if (route.useInnerContiguous)
    {
        auto pso = isSum ? m_compFuncPSOReduceToContiguousInner[iDType] : m_compFuncPSOMaxToContiguousInner[iDType];
        auto threads = selectReductionThreads(pso, route.reduceExtent);

        m_compEncoder->setComputePipelineState(pso);
        m_compEncoder->setBuffer(bufSrc, 0, 0);
        m_compEncoder->setBuffer(bufDst, 0, 1);
        m_compEncoder->setBytes(&route.reduceExtent, sizeof(route.reduceExtent), 2);
        m_compEncoder->setBytes(&dst.size, sizeof(dst.size), 3);
        m_compEncoder->setBytes(&src.offset, sizeof(src.offset), 4);
        m_compEncoder->setBytes(&accumulate, sizeof(accumulate), 5);
        m_compEncoder->dispatchThreadgroups({dst.size, 1, 1}, {threads, 1, 1});

        freeTemporaryBuffer(bufSrc);
        commitBatchQueue();
        return;
    }

    if (route.useOuterContiguous)
    {
        auto pso = isSum ? m_compFuncPSOReduceToContiguousOuter[iDType] : m_compFuncPSOMaxToContiguousOuter[iDType];
        auto innerExtent = dst.size;

        m_compEncoder->setComputePipelineState(pso);
        m_compEncoder->setBuffer(bufSrc, 0, 0);
        m_compEncoder->setBuffer(bufDst, 0, 1);
        m_compEncoder->setBytes(&route.outerExtent, sizeof(route.outerExtent), 2);
        m_compEncoder->setBytes(&innerExtent, sizeof(innerExtent), 3);
        m_compEncoder->setBytes(&src.offset, sizeof(src.offset), 4);
        m_compEncoder->setBytes(&accumulate, sizeof(accumulate), 5);

        NS::UInteger w = std::min(innerExtent, static_cast<size_t>(pso->maxTotalThreadsPerThreadgroup()));
        m_compEncoder->dispatchThreads({innerExtent, 1, 1}, {w, 1, 1});

        freeTemporaryBuffer(bufSrc);
        commitBatchQueue();
        return;
    }

    auto pso = isSum ? m_compFuncPSOReduceTo[iDType] : m_compFuncPSOMaxTo[iDType];
    m_compEncoder->setComputePipelineState(pso);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    m_compEncoder->setBytes(route.plan.data(), route.plan.size() * sizeof(size_t), 2);
    m_compEncoder->setBytes(&accumulate, sizeof(accumulate), 3);

    NS::UInteger w = std::min(dst.size, static_cast<size_t>(pso->maxTotalThreadsPerThreadgroup()));
    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::encodeArgmaxTo(const DeviceTensorParams& src, const DeviceTensorParams& dst, size_t dim,
                                 const MTL::ComputePipelineState* compFuncPSO)
{
    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];

    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    bindTensorLayout(src, 2);
    m_compEncoder->setBytes(&dim, sizeof(dim), 3);

    NS::UInteger w = std::min(dst.size, static_cast<size_t>(compFuncPSO->maxTotalThreadsPerThreadgroup()));
    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::sliceSet(const DeviceTensorParams& src, const DeviceTensorParams& dst, size_t dim, size_t start,
                           size_t end, size_t step)
{
    if (src.size == 0)
        return;
    flushPendingFusedWork();
    validateDataType(src.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::sliceSet() result must have GPU memory.");

    auto newShape = dst.shape;
    newShape[dim] = (end - start + step - 1) / step; // This computes the size along the slicing dimension.

    // For a special case, two scalar tensors, use just a copy operation.
    if (dst.shape.empty() && newShape.empty())
    {
        copy(src.data, src.dtype, dst.data, dst.dtype, src.size);
        return;
    }

    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];
    auto compFuncPSO = m_compFuncPSOSliceSet[static_cast<size_t>(src.dtype)];

    // A dense source and a unit-step slice with a singleton outer extent
    // describe one contiguous interval. The packed copy must have no tail.
    if (step == 1 && src.isContiguous && dst.isContiguous && src.dtype == dst.dtype &&
        src.size % TOTAL_COMPONENT_COUNT == 0 &&
        std::all_of(dst.shape.begin(), dst.shape.begin() + dim, [](size_t n) { return n == 1; }))
    {
        const auto dstOffset = dst.offset + start * dst.strides[dim];
        if (src.offset % TOTAL_COMPONENT_COUNT == 0 && dstOffset % TOTAL_COMPONENT_COUNT == 0)
        {
            const size_t size = dataTypeSize(src.dtype);
            auto type = static_cast<size_t>(src.dtype);
            auto pso = m_compFuncPSOCopyAA[type][type];
            const size_t count = src.size / TOTAL_COMPONENT_COUNT;
            m_compEncoder->setComputePipelineState(pso);
            m_compEncoder->setBufferRange(bufSrc, src.offset * size, src.size * size, 0);
            m_compEncoder->setBufferRange(bufDst, dstOffset * size, src.size * size, 1);
            m_compEncoder->dispatchThreads({count, 1, 1},
                                           {std::min(count, pso->maxTotalThreadsPerThreadgroup()), 1, 1});
            freeTemporaryBuffer(bufSrc);
            commitBatchQueue();
            return;
        }
    }

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    bindTensorLayout(src, 2);
    bindTensorLayout(dst, 3);
    m_compEncoder->setBytes(&dim, sizeof(dim), 4);
    m_compEncoder->setBytes(&start, sizeof(start), 5);
    m_compEncoder->setBytes(&step, sizeof(step), 6);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(src.size, compFuncPSO->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({src.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::tril(const DeviceTensorParams& src, const DeviceTensorParams& dst, ssize_t diagonal)
{
    flushPendingFusedWork();
    validateDataType(src.dtype);
    validateDataType(dst.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::tril() result must have GPU memory.");
    if (src.dtype != dst.dtype)
        throw std::invalid_argument("DeviceMetal::tril() source and result data types must match.");

    assert(src.size == dst.size);
    assert(src.shape == dst.shape);
    assert(src.size > 0);

    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];
    auto compFuncPSO = m_compFuncPSOTril[static_cast<size_t>(src.dtype)];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    bindTensorLayout(src, 2);
    bindTensorLayout(dst, 3);
    m_compEncoder->setBytes(&diagonal, sizeof(diagonal), 4);
    m_compEncoder->setBytes(&dst.size, sizeof(dst.size), 5);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(dst.size, compFuncPSO->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::triu(const DeviceTensorParams& src, const DeviceTensorParams& dst, ssize_t diagonal)
{
    flushPendingFusedWork();
    validateDataType(src.dtype);
    validateDataType(dst.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::triu() result must have GPU memory.");
    if (src.dtype != dst.dtype)
        throw std::invalid_argument("DeviceMetal::triu() source and result data types must match.");

    assert(src.size == dst.size);
    assert(src.shape == dst.shape);
    assert(src.size > 0);

    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufDst = m_allocMap[dst.data];
    auto compFuncPSO = m_compFuncPSOTriu[static_cast<size_t>(src.dtype)];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    bindTensorLayout(src, 2);
    bindTensorLayout(dst, 3);
    m_compEncoder->setBytes(&diagonal, sizeof(diagonal), 4);
    m_compEncoder->setBytes(&dst.size, sizeof(dst.size), 5);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(dst.size, compFuncPSO->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    commitBatchQueue();
}

void DeviceMetal::indexSelect(const DeviceTensorParams& src, const DeviceTensorParams& dst,
                              const DeviceTensorParams& indices, size_t dim)
{
    flushPendingFusedWork();
    assert(dst.isContiguous == true);
    validateDataType(src.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::indexSelect() result must have GPU memory.");

    // Calculate the number of elements in one slice after the specified dimension.
    size_t sliceSize = 1;
    for (size_t i = dim + 1; i < src.shape.size(); ++i)
    {
        sliceSize *= src.shape[i];
    }
    size_t dimSize = !src.shape.empty() ? src.shape[dim] * sliceSize : 0; // Size of one entire slice for the dimension.

    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufIndices = getReadOnlyMTLBuffer(indices.data, indices.size, dataTypeSize(aix::DataType::kInt32));
    auto bufDst = m_allocMap[dst.data];
    auto compFuncPSO = m_compFuncPSOIndexSelect[static_cast<size_t>(src.dtype)];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    m_compEncoder->setBuffer(bufIndices, 0, 2);
    m_compEncoder->setBytes(&indices.size, sizeof(size_t), 3);
    m_compEncoder->setBytes(&dimSize, sizeof(size_t), 4);
    m_compEncoder->setBytes(&sliceSize, sizeof(size_t), 5);
    bindTensorLayout(src, 6);
    bindTensorLayout(indices, 7);

    NS::UInteger w = std::min(dst.size, compFuncPSO->maxTotalThreadsPerThreadgroup());

    m_compEncoder->dispatchThreads({dst.size, 1, 1}, {w, 1, 1});

    freeTemporaryBuffer(bufSrc);
    freeTemporaryBuffer(bufIndices);
    commitBatchQueue();
}

void DeviceMetal::indexAdd(const DeviceTensorParams& src, const DeviceTensorParams& dst,
                           const DeviceTensorParams& indices, size_t dim)
{
    flushPendingFusedWork();
    validateDataType(src.dtype);
    // NOTE: Only certain data types are supported due to limitation of Metal Framework atomics.
    if (!(src.dtype == DataType::kFloat32 || src.dtype == DataType::kInt32))
    {
        synchronize();
        defaultDevice.indexAdd(src, dst, indices, dim);
        return;
    }

    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::indexAdd() result must have GPU memory.");

    // Calculate the number of elements in one slice after the specified dimension.
    size_t sliceSize = 1;
    for (size_t i = dim + 1; i < dst.shape.size(); ++i)
    {
        sliceSize *= dst.shape[i];
    }
    size_t dimSize = !dst.shape.empty() ? dst.shape[dim] * sliceSize : 0; // Size of one entire slice for the dimension.
    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufIndices = getReadOnlyMTLBuffer(indices.data, indices.size, dataTypeSize(aix::DataType::kInt32));
    auto bufDst = m_allocMap[dst.data];
    auto compFuncPSO = m_compFuncPSOIndexAdd[static_cast<size_t>(src.dtype)];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    m_compEncoder->setBuffer(bufIndices, 0, 2);
    m_compEncoder->setBytes(&indices.size, sizeof(size_t), 3);
    m_compEncoder->setBytes(&dimSize, sizeof(size_t), 4);
    m_compEncoder->setBytes(&sliceSize, sizeof(size_t), 5);
    bindTensorLayout(src, 6);
    bindTensorLayout(dst, 7);
    bindTensorLayout(indices, 8);

    NS::UInteger w = std::min(src.size, compFuncPSO->maxTotalThreadsPerThreadgroup());

    m_compEncoder->dispatchThreads({src.size, 1, 1}, {w, 1, 1});

    freeTemporaryBuffer(bufSrc);
    freeTemporaryBuffer(bufIndices);
    commitBatchQueue();
}

void DeviceMetal::emptyCache()
{
    m_bufferCache->clear();
    m_allocator->clearEmptyHeaps();
}

void DeviceMetal::commit()
{
    if (m_currentBatchSize == 0)
        return;

    // All batches use one queue. Chain their compute passes while preserving
    // visibility of writes to the allocator's untracked heap buffers.
    m_compEncoder->updateFence(m_fence);
    m_compEncoder->endEncoding();

    m_cmdBuffer->addCompletedHandler([&, tempBuffers = m_tempBuffers](MTL::CommandBuffer* commandBuffer)
    {
        CheckCommandBufferStatus(commandBuffer);
        // We must recycle the buffers only after the current command buffer execution is completed since the buffers
        // could be in use.
        for (const auto& [buf, bufPtr] : tempBuffers)
        {
            m_bufferCache->recycle(buf);
        }
    });
    m_cmdBuffer->commit(); // Execute the command

    // No need to track the allocations anymore for the buffer used in the last commit.
    for (const auto& [buf, bufPtr] : m_tempBuffers)
    {
        // A fill can be absorbed after its last tensor handle was released.
        m_fuseEngine->invalidateBuffer(bufPtr);
        m_allocMap.erase(bufPtr);
    }

    // Reduce the size of the MTL buffer cache if the cache size is bigger than the max allowed working set size.
    if (m_bufferCache->size() > m_maxWorkingSetSize)
    {
        m_bufferCache->reduceSize(m_bufferCache->size() - m_maxWorkingSetSize);
    }

    m_tempBuffers.clear();
    m_tempBuffers.reserve(MAX_CMD_BATCH_SIZE);

    m_committedCmdBuffer = m_cmdBuffer;
    // Create a new command buffer for the next batch.
    m_cmdBuffer = m_cmdQueue->commandBufferWithUnretainedReferences();
    m_compEncoder->reset(m_cmdBuffer->computeCommandEncoder(MTL::DispatchTypeConcurrent));
    m_compEncoder->waitForFence(m_fence);

    // Update batch size metrics.
    m_maxBatchSize = std::max(m_currentBatchSize, m_maxBatchSize);
    m_currentBatchSize = 0;
    m_submitThreshold = std::min<size_t>(DISPATCH_BATCH_COMMIT_THRESHOLD, m_submitThreshold * 2);
    m_currentWorkingSetSize = 0;
}

void DeviceMetal::synchronize()
{
    m_fuseEngine->flush();
    if (m_currentBatchSize > 0)
    {
        commit();
    }
    if (m_committedCmdBuffer)
    {
        m_committedCmdBuffer->waitUntilCompleted();
    }
    // Retirement can follow the last dispatch (or occur without any dispatch).
    // All fused work and GPU work are now complete, so these buffers need no
    // additional empty command buffer merely to reach the cache safely.
    for (const auto& [buffer, pointer] : m_tempBuffers)
    {
        m_fuseEngine->invalidateBuffer(pointer);
        m_allocMap.erase(pointer);
        m_bufferCache->recycle(buffer);
    }
    m_tempBuffers.clear();
    m_submitThreshold = 32;
}

void DeviceMetal::flushPendingFusedWork()
{
    m_fuseEngine->flush();
    if (m_currentBatchSize >= m_submitThreshold)
    {
        commit();
    }
}

void DeviceMetal::commitBatchQueue()
{
    if (++m_currentBatchSize >= MAX_CMD_BATCH_SIZE)
    {
        // A nested flush returns immediately. The outer finishFlush submits the batch
        // after every record that can still reference a retired allocation is encoded.
        m_fuseEngine->flush();
    }
}

MTL::Buffer* DeviceMetal::newBuffer(size_t size)
{
    assert(size > 0);
    size_t asize = size < vm_page_size ? align(size, ALLOCATOR_ALIGNMENT_SIZE) : align(size, vm_page_size);

    m_currentWorkingSetSize += asize;
    // Reduce memory footprint if the current working set size exceeds the limit.
    if (m_currentWorkingSetSize * 2 >= m_maxWorkingSetSize)
    {
        // A scalar upload can reach this limit during replay. Submit in finishFlush.
        m_fuseEngine->flush();
    }

    // Try to reuse a buffer from the MTL buffer cache if possible.
    auto buffer = m_bufferCache->reuse(asize);
    if (buffer)
    {
        return buffer;
    }

    // Allocate MTL buffer.
    buffer = m_allocator->alloc(asize);
    if (!buffer)
    {
        m_bufferCache->clear();
        std::cout << "Buffer's cache was cleared to create memory. "
                     "Consider increasing memory size to improve performance."
                  << std::endl;
        buffer = m_allocator->alloc(asize);
        if (!buffer)
        {
            // Release empty heaps to satisfy the allocation request if possible.
            m_allocator->clearEmptyHeaps();
            std::cout << "Allocator's cache was cleared to create memory. "
                         "Consider increasing memory size to improve performance."
                      << std::endl;
            if (!buffer)
            {
                throw std::runtime_error("GPU memory allocation has failed for size: " + std::to_string(size) +
                                         " bytes.");
            }
        }
    }
    assert(buffer);
    return buffer;
}

MTL::Buffer* DeviceMetal::getReadOnlyMTLBuffer(const void* address, size_t size, size_t sizeofType, size_t alignSize)
{
    // Memory could be from other devices. Create a temporary buffer for read only case.
    if (!isDeviceBuffer(address))
    {
        auto asize = align(size, alignSize);
        auto buff = newBuffer(asize * sizeofType);
        std::memcpy(buff->contents(), address, size * sizeofType);
        return buff;
    }

    return m_allocMap[address]; // Return MTL Buffer if the memory is from the current device.
}

void DeviceMetal::freeTemporaryBuffer(MTL::Buffer* buffer)
{
    // Release only temporary buffer.
    if (buffer && !isDeviceBuffer(buffer->contents()))
    {
        // Add the buffer to the list to be released when commit() is executed.
        // Until then, the buffer could be in use, especially when a batch command is used.
        m_tempBuffers.emplace_back(buffer, buffer->contents());
    }
}

void DeviceMetal::clearContiguousTemps()
{
    for (void* ptr : m_contiguousTempAllocations)
    {
        deallocate(ptr);
    }
    m_contiguousTempAllocations.clear();
}

MTL::Device* DeviceMetal::createMTLDevice(size_t deviceIndex) const
{
    auto devices = NS::TransferPtr(MTL::CopyAllDevices());
    if (!devices || deviceIndex >= devices->count())
    {
        throw std::invalid_argument("Device index is not supported.");
    }

    auto device = devices->object<MTL::Device>(deviceIndex);
    device->retain(); // Keep the selected device alive after releasing the array.
    return device;
}

MTL::Library* DeviceMetal::createLibrary(const char* shaders)
{
    // Create a compile options.
    MTL::CompileOptions* compileOptions = MTL::CompileOptions::alloc()->init();
    compileOptions->setOptimizationLevel(MTL::LibraryOptimizationLevelDefault);
    compileOptions->setFastMathEnabled(false);

    NS::Error* error = nullptr;
    MTL::Library* defaultLibrary = m_mtlDevice->newLibrary(NS::String::string(shaders, NS::UTF8StringEncoding),
                                                           compileOptions, &error);
    compileOptions->release();

    if (!defaultLibrary)
    {
        std::cerr << "Failed to load default library. Details: " << error->localizedDescription()->utf8String() << "\n";
        exit(-1);
    }

    return defaultLibrary;
}

MTL::CommandQueue* DeviceMetal::createCommandQueue()
{
    auto cmdQueue = m_mtlDevice->newCommandQueue();
    if (!cmdQueue)
    {
        std::cerr << "Failed to create command queue.\n";
        exit(-1);
    }

    return cmdQueue;
}

MTL::ComputePipelineState* DeviceMetal::createComputeFuncPSO(MTL::Library* library, const std::string& kernelName)
{
    auto funcName = NS::String::string(kernelName.c_str(), NS::ASCIIStringEncoding);
    auto compFunc = NS::TransferPtr(library->newFunction(funcName));
    if (!compFunc)
    {
        std::cerr << "Failed to find the compute function.\n";
        // No need to halt the application here.
    }

    NS::Error* error = nullptr;
    auto compFuncPSO = m_compEncoder->createPipeline(m_mtlDevice, compFunc.get(), &error);
    if (!compFuncPSO)
    {
        std::cerr << "Failed to create the pipeline state object.\n";
        exit(-1);
    }

    return compFuncPSO;
}

void DeviceMetal::encodeComputeCommandDoubleBuffer(const MTL::Buffer* buf, MTL::Buffer* bufResult,
                                                   const MTL::ComputePipelineState* compFuncPSO,
                                                   const MTL::Size& gridSize, const MTL::Size& threadsPerTG) const
{
    // Encode the pipeline state object and its parameters.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(buf, 0, 0);
    m_compEncoder->setBuffer(bufResult, 0, 1);
    m_compEncoder->dispatchThreads(gridSize, threadsPerTG);
}

void DeviceMetal::encodeComputeCommandTripleBuffer(const MTL::Buffer* buf1, const MTL::Buffer* buf2,
                                                   MTL::Buffer* bufResult, const MTL::ComputePipelineState* compFuncPSO,
                                                   const MTL::Size& gridSize, const MTL::Size& threadsPerTG) const
{
    // Encode the pipeline state object and its parameters.
    m_compEncoder->setComputePipelineState(compFuncPSO);
    m_compEncoder->setBuffer(buf1, 0, 0);
    m_compEncoder->setBuffer(buf2, 0, 1);
    m_compEncoder->setBuffer(bufResult, 0, 2);
    m_compEncoder->dispatchThreads(gridSize, threadsPerTG);
}

void DeviceMetal::executeDoubleArrayCmd(const DeviceTensorParams& a, const DeviceTensorParams& result,
                                        const MTL::ComputePipelineState* contiguousPSO,
                                        const MTL::ComputePipelineState* stridedPSO, const std::string& cmdName)
{
    assert(result.isContiguous == true);
    validateDataType(result.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::" + cmdName + "() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto buf = getReadOnlyMTLBuffer(a.data, a.size, dataTypeSize(a.dtype));
    auto bufResult = m_allocMap[result.data];

    if (a.isContiguous && a.offset == 0)
    {
        auto asize = align(a.size, TOTAL_COMPONENT_COUNT) / TOTAL_COMPONENT_COUNT;
        NS::UInteger w = std::min(asize, contiguousPSO->maxTotalThreadsPerThreadgroup());
        encodeComputeCommandDoubleBuffer(buf, bufResult, contiguousPSO, {asize, 1, 1}, {w, 1, 1});
    }
    else
    {
        m_compEncoder->setComputePipelineState(stridedPSO);
        m_compEncoder->setBuffer(buf, 0, 0);
        m_compEncoder->setBuffer(bufResult, 0, 1);
        bindElementwiseLayout(*m_compEncoder, a, 2);
        NS::UInteger w = std::min(result.size, stridedPSO->maxTotalThreadsPerThreadgroup());
        m_compEncoder->dispatchThreads({result.size, 1, 1}, {w, 1, 1});
    }

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(buf);
    commitBatchQueue();
}

void DeviceMetal::executeTripleArrayCmd(const DeviceTensorParams& a1, const DeviceTensorParams& a2,
                                        const DeviceTensorParams& result,
                                        const MTL::ComputePipelineState* contiguousPSO,
                                        const MTL::ComputePipelineState* stridedPSO, const std::string& cmdName)
{
    validateDataType(result.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::" + cmdName + "() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto buf1 = getReadOnlyMTLBuffer(a1.data, a1.size, dataTypeSize(a1.dtype));
    auto buf2 = getReadOnlyMTLBuffer(a2.data, a2.size, dataTypeSize(a2.dtype));
    auto bufResult = m_allocMap[result.data];

    if (a1.isContiguous && a1.offset == 0 && a2.isContiguous && a2.offset == 0 && coversStorage(result))
    {
        auto asize = align(a1.size, TOTAL_COMPONENT_COUNT) / TOTAL_COMPONENT_COUNT;
        NS::UInteger w = std::min(asize, contiguousPSO->maxTotalThreadsPerThreadgroup());
        encodeComputeCommandTripleBuffer(buf1, buf2, bufResult, contiguousPSO, {asize, 1, 1}, {w, 1, 1});
    }
    else
    {
        m_compEncoder->setComputePipelineState(stridedPSO);
        m_compEncoder->setBuffer(buf1, 0, 0);
        m_compEncoder->setBuffer(buf2, 0, 1);
        m_compEncoder->setBuffer(bufResult, 0, 2);
        bindElementwiseLayout(*m_compEncoder, a1, 3);
        bindElementwiseLayout(*m_compEncoder, a2, 4);
        bindElementwiseLayout(*m_compEncoder, result, 5);
        NS::UInteger w = std::min(result.size, stridedPSO->maxTotalThreadsPerThreadgroup());
        m_compEncoder->dispatchThreads({result.size, 1, 1}, {w, 1, 1});
    }

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(buf1);
    freeTemporaryBuffer(buf2);
    commitBatchQueue();
}

void DeviceMetal::translation(const DeviceTensorParams& src, const DeviceTensorParams& dst,
                              const MTL::ComputePipelineState* computePSO, const std::string& name)
{
    validateDataType(src.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(dst.data))
        throw std::invalid_argument("DeviceMetal::" + name + "() result must have GPU memory.");

    // For a special case, two scalar tensors, use just a copy operation.
    if (src.shape.empty() && dst.shape.empty())
    {
        copy(src.data, src.dtype, dst.data, dst.dtype, src.size);
        return;
    }

    size_t newShapeSize = dst.shape.size();
    assert(src.size > 0);

    // NOTE: For a scalar tensor shape size could be zero.
    auto bufSrc = getReadOnlyMTLBuffer(src.data, src.size, dataTypeSize(src.dtype));
    auto bufShape = newShapeSize != 0 ? getReadOnlyMTLBuffer(dst.shape.data(), newShapeSize, sizeof(size_t)) : nullptr;
    auto bufDst = m_allocMap[dst.data];

    // Serialize resources and states to be used by the GPU.
    m_compEncoder->setComputePipelineState(computePSO);
    m_compEncoder->setBuffer(bufSrc, 0, 0);
    m_compEncoder->setBuffer(bufDst, 0, 1);
    m_compEncoder->setBuffer(bufShape, 0, 2);
    m_compEncoder->setBytes(&newShapeSize, sizeof(newShapeSize), 3);
    bindTensorLayout(src, 4);

    // Calculate maximum thread group dimensions
    NS::UInteger w = std::min(src.size, computePSO->maxTotalThreadsPerThreadgroup());

    // Use dispatch threads which is the most efficient but requires non-uniform grid size feature support in HW.
    m_compEncoder->dispatchThreads({src.size, 1, 1}, {w, 1, 1});

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(bufSrc);
    freeTemporaryBuffer(bufShape);
    commitBatchQueue();
}

void DeviceMetal::transpose2D(const DeviceTensorParams& mat, const DeviceTensorParams& result)
{
    assert(mat.isContiguous == result.isContiguous == true);
    validateDataType(result.dtype);
    auto iDType = static_cast<size_t>(result.dtype);
    // Result buffer has to be allocated in advance and has to be a GPU memory.
    if (!isDeviceBuffer(result.data))
        throw std::invalid_argument("DeviceMetal::transpose2D() result must have GPU memory.");

    // Memory could be a GPU allocated memory or system memory.
    auto buf1 = getReadOnlyMTLBuffer(mat.data, mat.shape[0] * mat.shape[1], dataTypeSize(mat.dtype));
    auto bufResult = m_allocMap[result.data];
    auto buf1Size = MatrixSize{mat.shape[0], mat.shape[1]};
    auto compFuncPSO = m_compFuncPSOTranspose2D[iDType];

    size_t M = buf1Size.rows;
    size_t N = buf1Size.cols;

    auto encodeParams = [&](const MTL::ComputePipelineState* compFuncPSO)
    {
        m_compEncoder->setComputePipelineState(compFuncPSO);
        m_compEncoder->setBuffer(buf1, 0, 0);
        m_compEncoder->setBuffer(bufResult, 0, 1);
        m_compEncoder->setBytes(&buf1Size, sizeof(MatrixSize), 2);
    };

    auto dispatchTiled =
        [&](const MTL::ComputePipelineState* compFuncPSO, const size_t tileSize, const size_t batchSize)
    {
        // Encode the pipeline state object and its parameters.
        uint numThreadgroupsX = (N + tileSize - 1) / tileSize;
        uint numThreadgroupsY = (M + tileSize - 1) / tileSize;
        assert(tileSize * batchSize <= compFuncPSO->maxTotalThreadsPerThreadgroup());
        encodeParams(compFuncPSO);
        m_compEncoder->dispatchThreadgroups({numThreadgroupsX, numThreadgroupsY, 1}, {tileSize, batchSize, 1});
    };

    if (M % 32 == 0 && N % 32 == 0)
    {
        dispatchTiled(m_compFuncPSOTranspose2DTiled32x32x8[iDType], 32, 8);
    }
    else if (M % 16 == 0 && N % 16 == 0)
    {
        dispatchTiled(m_compFuncPSOTranspose2DTiled16x16x8[iDType], 16, 8);
    }
    else
    {
        NS::UInteger w = compFuncPSO->threadExecutionWidth();
        NS::UInteger h = compFuncPSO->maxTotalThreadsPerThreadgroup() / w;
        encodeParams(compFuncPSO);
        m_compEncoder->dispatchThreads({mat.shape[0], mat.shape[1], 1}, {w, h, 1});
    }

    // Free operation is delayed until the commit is done.
    freeTemporaryBuffer(buf1);
    commitBatchQueue();
}

const std::string& DeviceMetal::toString(size_t dtypeIndex)
{
    assert(dtypeIndex < aix::DataTypeCount);
    static std::string formatStrTable[aix::DataTypeCount] = {
        "f64", "f32", "f16", "bf16", "i64", "i32", "i16", "i8", "ui8",
    };
    return formatStrTable[dtypeIndex];
}

const std::string& DeviceMetal::toString(DataType dtype)
{
    return toString(static_cast<size_t>(dtype));
}

void DeviceMetal::validateDataType(DataType dtype)
{
    if (dtype == aix::DataType::kFloat64)
    {
        throw std::invalid_argument("Apple Metal Framework does not support Float64 data type.");
    }
}

void DeviceMetal::CheckCommandBufferStatus(const MTL::CommandBuffer* commandBuffer)
{
    if (commandBuffer->status() == MTL::CommandBufferStatusError)
    {
        auto error = commandBuffer->error();
        if (error)
        {
            std::string errorMsg = "Command buffer execution failed due to ";
            switch (error->code())
            {
                case MTL::CommandBufferError::CommandBufferErrorOutOfMemory:
                    errorMsg += "insufficient memory.";
                    break;
                case MTL::CommandBufferError::CommandBufferErrorTimeout:
                    errorMsg += "timeout.";
                    break;
                case MTL::CommandBufferError::CommandBufferErrorStackOverflow:
                    errorMsg += "stack overflow.";
                    break;
                case MTL::CommandBufferError::CommandBufferErrorInvalidResource:
                    errorMsg += "invalid resource.";
                    break;
                case MTL::CommandBufferError::CommandBufferErrorPageFault:
                    errorMsg += "page fault.";
                    break;
                default:
                    errorMsg = "Command buffer execution failed with error code: " + std::to_string(error->code());
                    break;
            }
            std::cerr << errorMsg << std::endl;
        }
    }
}

bool DeviceMetal::emitFused(const aix::fuse::FusedSubgraphDescriptor& subgraph)
{
    if (subgraph.outputBuffers.empty() && subgraph.ops.size() > 1)
    {
        return false;
    }

    auto* pso = m_kernelGen->getOrCreatePSO(subgraph);
    if (!pso)
    {
        return false;
    }

    struct UploadTemp
    {
        MTL::Buffer* buffer;
        const void* ptr;
        bool keepOnDevice;
    };

    std::vector<UploadTemp> uploadTemps;

    auto ensureDeviceBuffer = [&](const void* ptr, size_t size, size_t dtypeSize, bool keepOnDevice) -> MTL::Buffer*
    {
        auto it = m_allocMap.find(ptr);
        if (it != m_allocMap.end())
        {
            return it->second;
        }

        auto buf = getReadOnlyMTLBuffer(ptr, size, dtypeSize);
        m_allocMap[buf->contents()] = buf;
        m_allocMap[ptr] = buf;
        uploadTemps.push_back({buf, ptr, keepOnDevice});
        return buf;
    };

    for (const auto& buf : subgraph.inputBuffers)
    {
        ensureDeviceBuffer(buf.data, buf.size, aix::Device::dataTypeSize(buf.dtype), false);
    }
    for (const auto& buf : subgraph.outputBuffers)
    {
        ensureDeviceBuffer(buf.data, buf.size, aix::Device::dataTypeSize(buf.dtype), true);
    }

    m_kernelGen->encodeFusedDispatch(m_compEncoder.get(), pso, subgraph, m_allocMap);

    for (const auto& buf : subgraph.outputBuffers)
    {
        auto it = m_allocMap.find(buf.data);
        if (it != m_allocMap.end())
        {
            m_allocMap[buf.data] = it->second;
        }
    }

    for (const auto& uploadTemp : uploadTemps)
    {
        if (!uploadTemp.keepOnDevice)
        {
            auto it = m_allocMap.find(uploadTemp.ptr);
            if (it != m_allocMap.end() && it->second == uploadTemp.buffer)
            {
                m_allocMap.erase(it);
            }

            freeTemporaryBuffer(uploadTemp.buffer);
        }
    }

    commitBatchQueue();
    return true;
}

void DeviceMetal::emitSingle(const aix::fuse::OpRecord& op)
{
    auto iDType = static_cast<size_t>(op.output.dtype);
    const auto& inputs = op.inputs;

    switch (op.type)
    {
        case aix::fuse::OpType::Compare:
        case aix::fuse::OpType::Where:
        case aix::fuse::OpType::Iota:
        {
            const auto* pso = m_compFuncPSOWhere[iDType];
            if (op.type == aix::fuse::OpType::Compare)
                pso = m_compFuncPSOCompare[static_cast<size_t>(inputs[0].dtype)];
            else if (op.type == aix::fuse::OpType::Iota)
                pso = m_compFuncPSOIota;
            m_compEncoder->setComputePipelineState(pso);
            const auto count = static_cast<uint32_t>(op.inputCount + 1);
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto& p = i < op.inputCount ? inputs[i] : op.output;
                m_compEncoder->setBuffer(m_allocMap.at(p.data), 0, i);
                bindElementwiseLayout(*m_compEncoder, p, count + i);
            }
            if (op.type == aix::fuse::OpType::Compare)
                m_compEncoder->setBytes(&op.comparison, sizeof(op.comparison), 2 * count);
            else if (op.type == aix::fuse::OpType::Iota)
                m_compEncoder->setBytes(&op.start, sizeof(op.start), 2 * count);
            const auto w = std::min(op.output.size, pso->maxTotalThreadsPerThreadgroup());
            m_compEncoder->dispatchThreads({op.output.size, 1, 1}, {w, 1, 1});
            commitBatchQueue();
            break;
        }
        case aix::fuse::OpType::Add:
            executeTripleArrayCmd(inputs[0], inputs[1], op.output, m_compFuncPSOAdd[iDType],
                                  m_compFuncPSOAddStrided[iDType], "add");
            break;
        case aix::fuse::OpType::Sub:
            executeTripleArrayCmd(inputs[0], inputs[1], op.output, m_compFuncPSOSub[iDType],
                                  m_compFuncPSOSubStrided[iDType], "sub");
            break;
        case aix::fuse::OpType::Mul:
            executeTripleArrayCmd(inputs[0], inputs[1], op.output, m_compFuncPSOMul[iDType],
                                  m_compFuncPSOMulStrided[iDType], "mul");
            break;
        case aix::fuse::OpType::Div:
            executeTripleArrayCmd(inputs[0], inputs[1], op.output, m_compFuncPSODiv[iDType],
                                  m_compFuncPSODivStrided[iDType], "div");
            break;
        case aix::fuse::OpType::Pow:
            executeTripleArrayCmd(inputs[0], inputs[1], op.output, m_compFuncPSOPow[iDType],
                                  m_compFuncPSOPowStrided[iDType], "pow");
            break;
        case aix::fuse::OpType::Negate:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOUnary[iDType], m_compFuncPSOUnaryStrided[iDType],
                                  "unary");
            break;
        case aix::fuse::OpType::Sqrt:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOSqrt[iDType], m_compFuncPSOSqrtStrided[iDType],
                                  "sqrt");
            break;
        case aix::fuse::OpType::Sin:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOSin[iDType], m_compFuncPSOSinStrided[iDType],
                                  "sin");
            break;
        case aix::fuse::OpType::Cos:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOCos[iDType], m_compFuncPSOCosStrided[iDType],
                                  "cos");
            break;
        case aix::fuse::OpType::Tanh:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOTanh[iDType], m_compFuncPSOTanhStrided[iDType],
                                  "tanh");
            break;
        case aix::fuse::OpType::Log:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOLog[iDType], m_compFuncPSOLogStrided[iDType],
                                  "log");
            break;
        case aix::fuse::OpType::Exp:
            executeDoubleArrayCmd(inputs[0], op.output, m_compFuncPSOExp[iDType], m_compFuncPSOExpStrided[iDType],
                                  "exp");
            break;
        case aix::fuse::OpType::Fill:
        {
            assert(op.output.isContiguous);
            validateDataType(op.scalarDType);
            validateDataType(op.output.dtype);

            if (!isDeviceBuffer(op.output.data))
                throw std::invalid_argument("DeviceMetal::fill() result must have GPU memory.");

            auto scalarBuf = getReadOnlyMTLBuffer(op.scalarData.data(), 1, aix::Device::dataTypeSize(op.scalarDType),
                                                  1);
            auto resultBuf = m_allocMap[op.output.data];
            auto iSrcDType = static_cast<size_t>(op.scalarDType);
            auto compFuncPSO = m_compFuncPSOFill[iSrcDType][iDType];
            auto asize = align(op.output.size, TOTAL_COMPONENT_COUNT) / TOTAL_COMPONENT_COUNT;
            auto w = std::min(asize, static_cast<size_t>(compFuncPSO->maxTotalThreadsPerThreadgroup()));
            encodeComputeCommandDoubleBuffer(scalarBuf, resultBuf, compFuncPSO, {asize, 1, 1}, {w, 1, 1});
            freeTemporaryBuffer(scalarBuf);
            commitBatchQueue();
            break;
        }
        case aix::fuse::OpType::FillMin:
        {
            assert(op.output.isContiguous);
            validateDataType(op.output.dtype);

            if (!isDeviceBuffer(op.output.data))
                throw std::invalid_argument("DeviceMetal::fillMin() result must have GPU memory.");

            auto compFuncPSO = m_compFuncPSOFillMin[iDType];
            auto resultBuf = m_allocMap[op.output.data];
            auto asize = align(op.output.size, TOTAL_COMPONENT_COUNT) / TOTAL_COMPONENT_COUNT;
            auto w = std::min(asize, static_cast<size_t>(compFuncPSO->maxTotalThreadsPerThreadgroup()));
            m_compEncoder->setComputePipelineState(compFuncPSO);
            m_compEncoder->setBuffer(resultBuf, 0, 0);
            m_compEncoder->dispatchThreads({asize, 1, 1}, {w, 1, 1});
            commitBatchQueue();
            break;
        }
        default:
            break;
    }
}

void DeviceMetal::finishFlush()
{
    if (m_currentBatchSize >= MAX_CMD_BATCH_SIZE || m_currentWorkingSetSize * 2 >= m_maxWorkingSetSize)
        commit();
}

std::pair<size_t, size_t> DeviceMetal::getKernelCacheStats() const
{
    return fuseKernelCacheStats();
}

std::pair<size_t, size_t> DeviceMetal::fuseKernelCacheStats() const
{
    if (m_kernelGen)
        return {m_kernelGen->cacheHits(), m_kernelGen->cacheMisses()};
    return {0, 0};
}

DeviceMetal::ReductionRoute DeviceMetal::buildReductionRoute(const DeviceTensorParams& src,
                                                             const DeviceTensorParams& dst,
                                                             std::span<const size_t> reductionAxes) const
{
    ReductionRoute route;
    route.reduceExtent = src.size / dst.size;
    const size_t rank = src.shape.size();
    Index axes;
    for (size_t axis = 0; axis < rank; ++axis)
    {
        if (reductionAxes.empty() || std::find(reductionAxes.begin(), reductionAxes.end(), axis) != reductionAxes.end())
            axes.push_back(axis);
    }
    bool innerContiguous = src.isContiguous;
    bool outerContiguous = src.isContiguous;
    for (size_t i = 0; i < axes.size(); ++i)
    {
        innerContiguous &= axes[i] == rank - axes.size() + i;
        outerContiguous &= axes[i] == i;
    }
    if (innerContiguous)
    {
        route.useInnerContiguous = true;
        route.useInnerVectorized = src.offset % VECTOR_TYPE_COMPONENT_COUNT == 0 &&
                                   route.reduceExtent % VECTOR_TYPE_COMPONENT_COUNT == 0;
        return route;
    }
    if (outerContiguous)
    {
        route.useOuterContiguous = true;
        route.outerExtent = route.reduceExtent;
        return route;
    }

    route.plan.reserve(4 + 2 * rank + 2 * axes.size());
    route.plan = {rank, axes.size(), route.reduceExtent, src.offset};
    route.plan.insert(route.plan.end(), dst.shape.begin(), dst.shape.end());
    for (size_t axis = 0; axis < rank; ++axis)
    {
        route.plan.push_back(std::find(axes.begin(), axes.end(), axis) != axes.end() ? 0 : src.strides[axis]);
    }
    for (auto axis : axes)
        route.plan.push_back(src.shape[axis]);
    for (auto axis : axes)
        route.plan.push_back(src.strides[axis]);
    return route;
}

size_t DeviceMetal::selectReductionThreads(const MTL::ComputePipelineState* pso, size_t reductionExtent) const
{
    size_t hwLimit = std::min<size_t>(m_maxThreadsPerThreadgroup, pso->maxTotalThreadsPerThreadgroup());
    if (reductionExtent == 0)
        reductionExtent = 1;
    size_t desired = std::min(reductionExtent, hwLimit);
    size_t simdWidth = std::max<size_t>(1, pso->threadExecutionWidth());

    if (desired <= simdWidth)
    {
        return desired;
    }

    size_t threads = simdWidth;
    while ((threads << 1) <= desired)
    {
        threads <<= 1;
    }

    return std::min(threads, hwLimit);
}

} // namespace aix::metal
