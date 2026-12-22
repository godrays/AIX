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
#include <aix/Devices/Metal/Kernel.hpp>
// External includes
// System includes
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>


namespace myops::metal
{

inline constexpr auto kSquareSource = R"metal(
    #include <metal_stdlib>
    using namespace metal;

    template<typename T>
    kernel void square_forward(device const T* x    [[buffer(0)]],
                               device T* y          [[buffer(1)]],
                               constant uint& count [[buffer(2)]],
                               uint i [[thread_position_in_grid]])
    {
        if (i < count) y[i] = x[i] * x[i];
    }

    template<typename T>
    kernel void square_backward(device const T* x    [[buffer(0)]],
                                device const T* dy   [[buffer(1)]],
                                device T* dx         [[buffer(2)]],
                                constant uint& count [[buffer(3)]],
                                uint i [[thread_position_in_grid]])
    {
        if (i < count) dx[i] = T(2) * (x[i] * dy[i]);
    }

    template [[host_name("square_forward_f32")]]
    kernel void square_forward(device const float*, device float*, constant uint&, uint);
    template [[host_name("square_forward_f16")]]
    kernel void square_forward(device const half*, device half*, constant uint&, uint);

    template [[host_name("square_backward_f32")]]
    kernel void square_backward(device const float*, device const float*, device float*, constant uint&, uint);
    template [[host_name("square_backward_f16")]]
    kernel void square_backward(device const half*, device const half*, device half*, constant uint&, uint);
)metal";

constexpr size_t kSquareThreads = 256;

inline bool canDispatch(const aix::Tensor& x)
{
    // The grid rounds up to a full threadgroup and must fit the shader's uint index.
    const auto count = x.value().size();
    return x.device()->type() == aix::DeviceType::kGPU_METAL &&
           (x.dataType() == aix::DataType::kFloat32 || x.dataType() == aix::DataType::kFloat16) &&
           x.value().isContiguous() && count > 0 && count <= UINT32_MAX - (kSquareThreads - 1);
}

inline bool canDispatch(const aix::Tensor& x, const aix::Tensor& gradOutput)
{
    // sum() can broadcast the gradient, and cat() can promote its dtype.
    return canDispatch(x) && gradOutput.value().isContiguous() &&
           gradOutput.dataType() == x.dataType() && gradOutput.shape() == x.shape();
}

inline aix::Tensor dispatch(std::span<const aix::Tensor> inputs,
                            const aix::metal::Kernel& f32, const aix::metal::Kernel& f16)
{
    const auto& x = inputs[0];
    const auto& kernel = x.dataType() == aix::DataType::kFloat32 ? f32 : f16;
    const auto count = static_cast<uint32_t>(x.value().size());
    const auto groups = (count + kSquareThreads - 1) / kSquareThreads;

    aix::Tensor result(x.shape(), aix::device(x.device()).dtype(x.dataType()));
    kernel.dispatch(inputs, {&result, 1}, count, {groups}, {kSquareThreads});
    return result;
}

inline aix::Tensor squareForward(const aix::Tensor& x)
{
    static const aix::metal::Kernel f32{"square_forward_f32", kSquareSource};
    static const aix::metal::Kernel f16{"square_forward_f16", kSquareSource};
    return dispatch({&x, 1}, f32, f16);
}

inline aix::Tensor squareBackward(const aix::Tensor& x, const aix::Tensor& gradOutput)
{
    static const aix::metal::Kernel f32{"square_backward_f32", kSquareSource};
    static const aix::metal::Kernel f16{"square_backward_f16", kSquareSource};
    return dispatch(std::array{x, gradOutput}, f32, f16);
}

}  // namespace myops::metal
