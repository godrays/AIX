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
#include "Core.hpp"
// External includes
// System includes
#include <cstdint>
#include <optional>
#include <span>

namespace aix
{

struct GradInputs
{
    Tensors inputs;
    Tensors outputs;
    Tensors gradOutputs;
    std::span<const std::uint8_t> needsGrad;
};

namespace detail
{

inline Tensor sliceScatter(const Tensor& source, const Shape& shape, ssize_t dim, std::optional<ssize_t> start,
                           std::optional<ssize_t> end, ssize_t step)
{
    const TensorValue zeros(0.f, shape, source.device(), source.dataType());
    auto result = GradAccess::makeUnaryResult(source, zeros.sliceSet(source.value(), dim, start, end, step, true),
                                              GradOp::kSliceScatter);
    if (!result.isRequireGrad())
        return result;
    const auto& node = GradAccess::node(result);
    node->m_dim0 = dim < 0 ? static_cast<ssize_t>(shape.size()) + dim : dim;
    node->m_dim1 = step;
    node->m_start = start;
    node->m_end = end;
    return result;
}

inline Tensor indexScatter(const Tensor& source, const Shape& shape, ssize_t dim, const TensorValue& indices)
{
    const TensorValue zeros(0.f, shape, source.device(), source.dataType());
    auto result = GradAccess::makeUnaryResult(source, zeros.indexAdd(dim, indices, source.value(), true),
                                              GradOp::kIndexScatter);
    if (!result.isRequireGrad())
        return result;
    const auto& node = GradAccess::node(result);
    node->m_dim0 = dim < 0 ? static_cast<ssize_t>(shape.size()) + dim : dim;
    node->m_savedValue = indices;
    return result;
}

} // namespace detail

namespace gradfuncs
{

inline TensorList identity(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.gradOutputs[0] : Tensor{}};
}

inline TensorList add(const GradInputs& g)
{
    const auto& d = g.gradOutputs[0];
    return {g.needsGrad[0] ? d : Tensor{}, g.needsGrad[1] ? d : Tensor{}};
}

inline TensorList sub(const GradInputs& g)
{
    const auto& d = g.gradOutputs[0];
    return {g.needsGrad[0] ? d : Tensor{}, g.needsGrad[1] ? -d : Tensor{}};
}

inline TensorList mul(const GradInputs& g)
{
    const auto& a = g.inputs[0];
    const auto& b = g.inputs[1];
    const auto& d = g.gradOutputs[0];
    if (g.needsGrad[0] && g.needsGrad[1] && detail::GradAccess::node(a) == detail::GradAccess::node(b))
    {
        const auto product = a * d;
        return {product, product};
    }
    return {g.needsGrad[0] ? b * d : Tensor{}, g.needsGrad[1] ? a * d : Tensor{}};
}

inline TensorList div(const GradInputs& g)
{
    const auto& a = g.inputs[0];
    const auto& b = g.inputs[1];
    const auto& d = g.gradOutputs[0];
    return {g.needsGrad[0] ? d / b : Tensor{}, g.needsGrad[1] ? -a * d / (b * b) : Tensor{}};
}

inline TensorList neg(const GradInputs& g)
{
    return {g.needsGrad[0] ? -g.gradOutputs[0] : Tensor{}};
}

inline TensorList pow(const GradInputs& g)
{
    const auto& a = g.inputs[0];
    const auto& b = g.inputs[1];
    const auto& d = g.gradOutputs[0];
    return {g.needsGrad[0] ? d * b * a.pow(b - 1.f) : Tensor{}, g.needsGrad[1] ? d * g.outputs[0] * a.log() : Tensor{}};
}

inline TensorList sqrt(const GradInputs& g)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    const auto& y = g.outputs[0];
    return {g.gradOutputs[0] / (y + y)};
}

inline TensorList sin(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.inputs[0].cos() * g.gradOutputs[0] : Tensor{}};
}

inline TensorList cos(const GradInputs& g)
{
    return {g.needsGrad[0] ? -g.inputs[0].sin() * g.gradOutputs[0] : Tensor{}};
}

inline TensorList tanh(const GradInputs& g)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    const auto& y = g.outputs[0];
    return {(onesLike(y) - y * y) * g.gradOutputs[0]};
}

inline TensorList log(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.gradOutputs[0] / g.inputs[0] : Tensor{}};
}

inline TensorList exp(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.gradOutputs[0] * g.outputs[0] : Tensor{}};
}

inline TensorList sum(const GradInputs& g, const SIndex& axes, bool keepDim)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    auto d = g.gradOutputs[0];
    if (!keepDim && !d.shape().empty())
    {
        for (auto axis : axes)
            d = d.unsqueeze(axis);
    }
    return {d.broadcastTo(g.inputs[0].shape())};
}

inline TensorList broadcast(const GradInputs& g)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    const auto& d = g.gradOutputs[0];
    const auto& inputShape = g.inputs[0].shape();
    if (d.shape() == inputShape)
        return {d};

    SIndex axes;
    const size_t leading = d.shape().size() - inputShape.size();
    for (size_t i = 0; i < d.shape().size(); ++i)
    {
        if (i < leading || inputShape[i - leading] != d.shape()[i])
            axes.push_back(i);
    }
    return {d.sum(axes, true).reshape(inputShape)};
}

inline TensorList reshape(const GradInputs& g)
{
    return {g.needsGrad[0] ? detail::GradAccess::reshapeGradient(g.gradOutputs[0], g.inputs[0].shape()) : Tensor{}};
}

inline TensorList squeeze(const GradInputs& g)
{
    return reshape(g);
}

inline TensorList unsqueeze(const GradInputs& g)
{
    return reshape(g);
}

inline TensorList transpose(const GradInputs& g, ssize_t dim0, ssize_t dim1)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].transpose(dim0, dim1) : Tensor{}};
}

inline TensorList permute(const GradInputs& g, const SIndex& dims)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    SIndex inverse(dims.size());
    for (size_t i = 0; i < dims.size(); ++i)
    {
        inverse[dims[i]] = i;
    }
    return {g.gradOutputs[0].permute(inverse)};
}

inline TensorList matmul(const GradInputs& g)
{
    const auto& a = g.inputs[0];
    const auto& b = g.inputs[1];
    const auto& d = g.gradOutputs[0];
    return {g.needsGrad[0] ? d.matmul(b.transpose(0, 1)) : Tensor{},
            g.needsGrad[1] ? a.transpose(0, 1).matmul(d) : Tensor{}};
}

inline TensorList where(const GradInputs& g, const TensorValue& condition)
{
    const auto mask = detail::GradAccess::wrap(condition.shallowCopy(), false, detail::GradOp::kLeaf);
    const auto& d = g.gradOutputs[0];
    const Tensor zero(0.f, {}, device(d.device()).dtype(d.dataType()));
    return {g.needsGrad[0] ? aix::where(mask, d, zero) : Tensor{},
            g.needsGrad[1] ? aix::where(mask, zero, d) : Tensor{}};
}

inline TensorList tril(const GradInputs& g, ssize_t diagonal)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].tril(diagonal) : Tensor{}};
}

inline TensorList triu(const GradInputs& g, ssize_t diagonal)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].triu(diagonal) : Tensor{}};
}

inline TensorList slice(const GradInputs& g, ssize_t dim, std::optional<ssize_t> start, std::optional<ssize_t> end,
                        ssize_t step)
{
    return {g.needsGrad[0] ? detail::sliceScatter(g.gradOutputs[0], g.inputs[0].shape(), dim, start, end, step)
                           : Tensor{}};
}

inline TensorList sliceScatter(const GradInputs& g, ssize_t dim, std::optional<ssize_t> start,
                               std::optional<ssize_t> end, ssize_t step)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].slice(dim, start, end, step) : Tensor{}};
}

inline TensorList indexSelect(const GradInputs& g, ssize_t dim, const TensorValue& indices)
{
    return {g.needsGrad[0] ? detail::indexScatter(g.gradOutputs[0], g.inputs[0].shape(), dim, indices) : Tensor{}};
}

inline TensorList indexScatter(const GradInputs& g, ssize_t dim, const TensorValue& indices)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    auto indicesHandle = detail::GradAccess::wrap(indices.shallowCopy(), false, detail::GradOp::kLeaf);
    return {g.gradOutputs[0].indexSelect(dim, indicesHandle)};
}

inline TensorList cat(const GradInputs& g, ssize_t dim)
{
    const auto& d = g.gradOutputs[0];
    dim = dim < 0 ? static_cast<ssize_t>(d.shape().size()) + dim : dim;
    TensorList gradients(g.inputs.size());
    ssize_t offset = 0;
    for (size_t i = 0; i < g.inputs.size(); ++i)
    {
        const auto& input = g.inputs[i];
        const auto end = offset + static_cast<ssize_t>(input.shape()[dim]);
        if (g.needsGrad[i])
            gradients[i] = d.slice(dim, offset, end).to(input.dataType());
        offset = end;
    }
    return gradients;
}

inline TensorList max(const GradInputs& g, const SIndex& axes, bool keepDim)
{
    if (!g.needsGrad[0])
        return {Tensor{}};
    const auto& a = g.inputs[0];
    auto d = g.gradOutputs[0];
    if (a.value().size() == 0)
        return {d.reshape(a.shape())};
    if (!axes.empty() && !keepDim && !a.shape().empty())
        d = d.unsqueeze(axes[0]);

    auto mask = axes.empty() ? a.value().argmaxIndices() : a.value().argmaxIndices(axes[0]);
    return {d * detail::GradAccess::wrap(mask.to(d.dataType()), false, detail::GradOp::kLeaf)};
}

inline TensorList toDataType(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].to(g.inputs[0].dataType()) : Tensor{}};
}

inline TensorList toDevice(const GradInputs& g)
{
    return {g.needsGrad[0] ? g.gradOutputs[0].to(g.inputs[0].device()) : Tensor{}};
}

} // namespace gradfuncs

} // namespace aix
