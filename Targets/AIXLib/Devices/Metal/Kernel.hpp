//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

#pragma once

// Project includes
#include <aix/Core/Core.hpp>
#include <aix/Core/Kernel.hpp>
// External includes
// System includes
#include <cstddef>
#include <span>
#include <string>
#include <string_view>


namespace aix::metal
{

struct DeviceCapabilities
{
    KernelSize maxThreadsPerThreadgroup;
    size_t maxThreadgroupMemoryLength;
};

DeviceCapabilities capabilities(const Device& device);

// A reusable Metal source definition. Compilation is lazy and local to each device.
class Kernel
{
public:
    Kernel(std::string_view entryPoint, std::string_view source);

    // Resolve the cached pipeline without binding tensors or submitting GPU work.
    KernelCapabilities capabilities(Device& device) const;

    // Bind read-only inputs, then full, non-aliasing destinations, then optional constants.
    // Views start at their logical origin; pass element strides explicitly when needed.
    // Dispatch is forward-only and asynchronous. The shader must write every output element.
    void dispatch(const std::span<const Tensor> inputs, const std::span<Tensor> outputs,
                  const KernelSize& groups, const KernelSize& threadsPerGroup) const
    {
        dispatchImpl(inputs, outputs, {}, groups, threadsPerGroup);
    }

    // Params must match the Metal constant block's layout and contain no host pointers.
    template<typename Params>
    void dispatch(const std::span<const Tensor> inputs, const std::span<Tensor> outputs,
                  const Params& params, const KernelSize groups, const KernelSize threadsPerGroup) const
    {
        dispatchImpl(inputs, outputs, detail::kernelParamBytes(params), groups, threadsPerGroup);
    }

private:
    friend class DeviceMetal;

    void dispatchImpl(std::span<const Tensor> inputs, std::span<Tensor> outputs,
                      std::span<const std::byte> constants, KernelSize groups, const KernelSize& threadsPerGroup) const;

    std::string m_entryPoint;
    std::string m_source;
    size_t m_fingerprint;
};

}  // namespace aix::metal
