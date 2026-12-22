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
// External includes
// System includes
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>


namespace aix
{

// Dimensions for either the number of groups or the threads in each group.
struct KernelSize
{
    std::size_t x{1};
    std::size_t y{1};
    std::size_t z{1};
};

struct KernelCapabilities
{
    std::size_t executionWidth;
    std::size_t maxThreadsPerGroup;
};

namespace detail
{

// The returned view borrows the caller's parameter block for the duration of dispatch.
template<typename Params>
std::span<const std::byte> kernelParamBytes(const Params& params)
{
    static_assert(std::is_standard_layout_v<Params> && std::is_trivially_copyable_v<Params> &&
                  !std::is_pointer_v<Params>);
    return std::as_bytes(std::span{std::addressof(params), 1});
}

}  // namespace detail

}  // namespace aix
