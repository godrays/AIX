//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "aixDeviceMetalKernel.hpp"
#include "aixDeviceMetal.hpp"
#include "aixDeviceMetalEncoder.hpp"
// External includes
#include <Metal/Metal.hpp>
// System includes
#include <array>
#include <functional>
#include <stdexcept>


namespace aix::metal
{

DeviceCapabilities capabilities(const Device& device)
{
    auto metal = dynamic_cast<const DeviceMetal*>(&device);
    if (!metal) throw std::invalid_argument("Metal capabilities require a Metal device.");
    return metal->capabilities();
}

KernelCapabilities Kernel::capabilities(Device& device) const
{
    auto metal = dynamic_cast<DeviceMetal*>(&device);
    if (!metal) throw std::invalid_argument("Metal kernels require a Metal device.");
    const auto state = metal->customPipeline(m_fingerprint, m_entryPoint, m_source);
    return {.executionWidth = state->threadExecutionWidth(), .maxThreadsPerGroup = state->maxTotalThreadsPerThreadgroup()};
}

Kernel::Kernel(std::string_view entryPoint, std::string_view source) :
    m_entryPoint(entryPoint), m_source(source), m_fingerprint(std::hash<std::string_view>{}(source))
{
    if (entryPoint.empty() || source.empty() || entryPoint.find('\0') != std::string_view::npos ||
        source.find('\0') != std::string_view::npos)
        throw std::invalid_argument("A Metal kernel requires an entry point and source without embedded nulls.");
}

MTL::ComputePipelineState* DeviceMetal::customPipeline(size_t fingerprint, const std::string& entryPoint,
                                                       const std::string& source)
{
    auto [first, last] = m_customPipelines.equal_range(fingerprint);
    for (auto it = first; it != last; ++it)
    {
        const auto& pipeline = it->second;
        if (pipeline.entryPoint == entryPoint && pipeline.source == source) return pipeline.state;
    }

    NS::Error* error = nullptr;
    auto failure = [&]()
    {
        return std::runtime_error("Metal kernel '" + entryPoint + "': " +
                                  (error ? error->localizedDescription()->utf8String() : "compilation failed"));
    };
    const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setFastMathEnabled(false);
    const auto code = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    const auto name = NS::String::string(entryPoint.c_str(), NS::UTF8StringEncoding);
    if (!code || !name) throw std::invalid_argument("Metal kernel source and entry point must be UTF-8.");
    const auto library = NS::TransferPtr(m_mtlDevice->newLibrary(code, options.get(), &error));
    if (!library) throw failure();
    const auto function = NS::TransferPtr(library->newFunction(name));
    if (!function || function->functionType() != MTL::FunctionTypeKernel)
        throw std::runtime_error("Metal kernel entry point '" + entryPoint + "' not found.");

    auto state = NS::TransferPtr(m_compEncoder->createPipeline(m_mtlDevice, function.get(), &error, true));
    if (!state) throw failure();
    const auto it = m_customPipelines.emplace(fingerprint, CustomPipeline{.entryPoint = entryPoint, .source = source,
                                                                          .state = state.get()});
    state.detach();
    return it->second.state;
}

void Kernel::dispatchImpl(std::span<const Tensor> inputs, std::span<Tensor> outputs,
                          std::span<const std::byte> constants, KernelSize groups,
                          const KernelSize& threadsPerGroup) const
{
    if (outputs.empty() || !outputs.front().isDefined())
        throw std::invalid_argument("Custom kernels require a destination tensor.");
    const auto device = dynamic_cast<DeviceMetal*>(outputs.front().device());
    if (!device) throw std::invalid_argument("Custom kernels require a Metal device.");

    std::array<MTL::Buffer*, MetalComputeEncoder::kMaxBuffers> buffers{};
    std::array<size_t, MetalComputeEncoder::kMaxBuffers> offsets{};
    const size_t slots = inputs.size() + outputs.size() + (constants.empty() ? 0 : 1);
    if (slots > buffers.size() || constants.size() > 4096)
        throw std::invalid_argument("Custom kernel exceeds Metal buffer or inline constant limits.");

    size_t index = 0;
    auto bind = [&](const Tensor& tensor, bool output)
    {
        if (!tensor.isDefined() || tensor.device() != device || tensor.value().storage()->device() != device)
            throw std::invalid_argument("Custom kernel tensors must belong to the same Metal device.");
        if (tensor.isRequireGrad() && (output || isGradEnabled()))
            throw std::invalid_argument("Custom kernels are forward-only and require non-trainable outputs.");

        const auto& value = tensor.value();
        const auto it = device->m_allocMap.find(value.data());
        if (it == device->m_allocMap.end()) throw std::invalid_argument("Invalid custom kernel allocation.");
        device->validateDataType(value.dataType());
        const auto width = Device::dataTypeSize(value.dataType());
        const auto bytes = value.storage()->size();
        const auto capacity = bytes / width;
        if (bytes > it->second->length() || value.storageOffset() >= capacity ||
            value.shape().size() != value.strides().size())
            throw std::invalid_argument("Invalid custom kernel tensor layout.");

        // Check the last reachable element without overflowing a stride product.
        size_t remaining = capacity - value.storageOffset() - 1;
        for (size_t i = 0; i < value.shape().size(); ++i)
        {
            const auto extent = value.shape()[i];
            const auto stride = value.strides()[i];
            if (!extent || (stride && extent - 1 > remaining / stride))
                throw std::invalid_argument("Custom kernel tensor is empty or exceeds its storage.");
            remaining -= (extent - 1) * stride;
        }
        if (output)
        {
            if (!value.isContiguous() || value.storageOffset() || value.size() * width != bytes)
                throw std::invalid_argument("Custom kernel outputs must cover their entire storage contiguously.");
            for (size_t i = 0; i < index; ++i)
            {
                if (buffers[i] == it->second) throw std::invalid_argument("Custom kernel outputs cannot alias.");
            }
        }
        buffers[index] = it->second;
        offsets[index++] = value.storageOffset() * width;
    };
    for (const auto& input : inputs) bind(input, false);
    for (const auto& output : outputs) bind(output, true);

    const auto limit = device->capabilities().maxThreadsPerThreadgroup;
    const auto t = threadsPerGroup;
    if (!groups.x || !groups.y || !groups.z || !t.x || !t.y || !t.z ||
        t.x > limit.x || t.y > limit.y || t.z > limit.z ||
        groups.x > UINT32_MAX / t.x || groups.y > UINT32_MAX / t.y || groups.z > UINT32_MAX / t.z)
        throw std::invalid_argument("Invalid custom kernel dispatch dimensions.");
    const auto pso = device->customPipeline(m_fingerprint, m_entryPoint, m_source);
    if (t.x * t.y * t.z > pso->maxTotalThreadsPerThreadgroup())
        throw std::invalid_argument("Custom kernel threadgroup exceeds the pipeline limit.");
    auto& encoder = *device->m_compEncoder;
    encoder.validateCustomBindings(pso, inputs.size(), outputs.size(), constants.size(), offsets);

    for (const auto& input : inputs) device->recordExternalRead(input.value().data());
    device->flushPendingFusedWork();
    for (auto& output : outputs) device->m_fuseEngine->invalidateBuffer(output.value().data());
    encoder.setComputePipelineState(pso);
    for (size_t i = 0; i < index; ++i) encoder.setBuffer(buffers[i], offsets[i], i);
    if (!constants.empty()) encoder.setBytes(constants.data(), constants.size(), index);
    encoder.dispatchThreadgroups({groups.x, groups.y, groups.z}, {t.x, t.y, t.z});
    device->commitBatchQueue();
}

}  // namespace aix::metal
