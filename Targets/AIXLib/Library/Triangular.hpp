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
#include <AIX/Core/AutogradFuncs.hpp>
// External includes
// System includes
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace aix
{

namespace detail
{

inline TensorValue triangular(const TensorValue& x, ssize_t diagonal, CompareOp op)
{
    const auto& shape = x.shape();
    if (shape.size() < 2)
        throw std::invalid_argument("Triangular operations require at least two dimensions.");
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
        return TensorValue(shape, x.device(), x.dataType());

    // Shift only toward negative coordinates to avoid negating the minimum signed diagonal.
    const size_t rows = shape[shape.size() - 2];
    const size_t cols = shape.back();
    const auto rowStart = std::min<int64_t>(diagonal, 0);
    const auto colStart = -std::max<int64_t>(diagonal, 0);
    validateIota(rows, rowStart);
    validateIota(cols, colStart);
    const auto row = iota(rows, rowStart, x.device()).reshape({rows, 1});
    const auto col = iota(cols, colStart, x.device()).reshape({1, cols});
    const auto mask = col.compare(row, op);
    return where(mask, x, TensorValue(0.f, x.device(), x.dataType()));
}

inline Tensor triangular(const Tensor& x, ssize_t diagonal, CompareOp op)
{
    // Rebuild the predicate on the seed so higher derivatives stay connected without saving a mask.
    const auto backward = [diagonal, op](const GradInputs& g)
    { return TensorList{g.needsGrad[0] ? triangular(g.gradOutputs[0], diagonal, op) : Tensor{}}; };
    return GradAccess::makeCompositeResult(x, triangular(operandValue(x), diagonal, op), backward);
}

} // namespace detail

inline TensorValue tril(const TensorValue& x, ssize_t diagonal = 0)
{
    return detail::triangular(x, diagonal, CompareOp::kLessEqual);
}

inline TensorValue triu(const TensorValue& x, ssize_t diagonal = 0)
{
    return detail::triangular(x, diagonal, CompareOp::kGreaterEqual);
}

inline Tensor tril(const Tensor& x, ssize_t diagonal = 0)
{
    return detail::triangular(x, diagonal, CompareOp::kLessEqual);
}

inline Tensor triu(const Tensor& x, ssize_t diagonal = 0)
{
    return detail::triangular(x, diagonal, CompareOp::kGreaterEqual);
}

} // namespace aix
