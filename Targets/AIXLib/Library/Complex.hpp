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
#include <AIX/Core/Core.hpp>
// External includes
// System includes
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>

namespace aix
{

class ComplexTensor
{
public:
    ComplexTensor(float real, float imag, const TensorOptions& opt = {})
        : ComplexTensor(tensor(real, opt), tensor(imag, opt))
    {
    }

    ComplexTensor(Tensor real, Tensor imag) : m_real(std::move(real)), m_imag(std::move(imag))
    {
        if (!m_real.isDefined() || !m_imag.isDefined() || m_real.dataType() != DataType::kFloat32 ||
            m_imag.dataType() != DataType::kFloat32)
        {
            throw std::invalid_argument("ComplexTensor requires two defined Float32 tensors.");
        }
        if (m_real.shape() != m_imag.shape() || m_real.device() != m_imag.device())
        {
            throw std::invalid_argument("ComplexTensor components must have the same shape and device.");
        }
    }

    Tensor real() const
    {
        return m_real;
    }
    Tensor imag() const
    {
        return m_imag;
    }
    const Shape& shape() const
    {
        return m_real.shape();
    }
    Device* device() const
    {
        return m_real.device();
    }

    ComplexTensor to(std::unique_ptr<Device>& device) const
    {
        return to(device.get());
    }
    ComplexTensor to(std::shared_ptr<Device>& device) const
    {
        return to(device.get());
    }
    ComplexTensor to(Device* device) const
    {
        if (!device)
            throw std::invalid_argument("ComplexTensor::to() requires a device.");
        return to(*device);
    }

    ComplexTensor to(Device& device) const
    {
        return {m_real.to(device), m_imag.to(device)};
    }

    static ComplexTensor fromInterleaved(const Tensor& packed)
    {
        if (!packed.isDefined() || packed.dataType() != DataType::kFloat32 || packed.shape().empty() ||
            packed.shape().back() != 2)
        {
            throw std::invalid_argument("fromInterleaved() requires a defined Float32 tensor of shape [..., 2].");
        }
        return {packed.select(-1, 0), packed.select(-1, 1)};
    }

    Tensor toInterleaved() const
    {
        const auto lane = static_cast<ssize_t>(shape().size());
        return cat({m_real.unsqueeze(lane), m_imag.unsqueeze(lane)}, lane);
    }

private:
    Tensor m_real;
    Tensor m_imag;
};

namespace detail
{

inline void checkComplexDevices(const ComplexTensor& a, const ComplexTensor& b)
{
    if (a.device() != b.device())
    {
        throw std::invalid_argument("ComplexTensor operands must be on the same device.");
    }
}

inline Tensor realOperand(const ComplexTensor& z, const Tensor& x)
{
    if (!x.isDefined() || x.device() != z.device() || x.dataType() == DataType::kFloat64)
    {
        throw std::invalid_argument("Expected a real tensor that promotes to Float32 on the same device.");
    }
    return x.to(DataType::kFloat32);
}

} // namespace detail

inline ComplexTensor operator+(const ComplexTensor& a, const ComplexTensor& b)
{
    detail::checkComplexDevices(a, b);
    return {a.real() + b.real(), a.imag() + b.imag()};
}

inline ComplexTensor operator-(const ComplexTensor& a, const ComplexTensor& b)
{
    detail::checkComplexDevices(a, b);
    return {a.real() - b.real(), a.imag() - b.imag()};
}

inline ComplexTensor operator-(const ComplexTensor& z)
{
    return {-z.real(), -z.imag()};
}

inline ComplexTensor operator*(const ComplexTensor& lhs, const ComplexTensor& rhs)
{
    detail::checkComplexDevices(lhs, rhs);
    const auto a = lhs.real();
    const auto b = lhs.imag();
    const auto c = rhs.real();
    const auto d = rhs.imag();
    return {a * c - b * d, a * d + b * c};
}

inline ComplexTensor conj(const ComplexTensor& z)
{
    // Materialize both components so neither aliases the input or bypasses NoGradGuard.
    return {z.real() * 1.f, -z.imag()};
}

inline ComplexTensor operator+(const ComplexTensor& z, const Tensor& x)
{
    auto real = z.real() + detail::realOperand(z, x);
    return {real, (z.imag() * 1.f).broadcastTo(real.shape())};
}

inline ComplexTensor operator-(const ComplexTensor& z, const Tensor& x)
{
    auto real = z.real() - detail::realOperand(z, x);
    return {real, (z.imag() * 1.f).broadcastTo(real.shape())};
}

inline ComplexTensor operator-(const Tensor& x, const ComplexTensor& z)
{
    auto real = detail::realOperand(z, x) - z.real();
    return {real, (-z.imag()).broadcastTo(real.shape())};
}

inline ComplexTensor operator*(const ComplexTensor& z, const Tensor& x)
{
    const auto factor = detail::realOperand(z, x);
    return {z.real() * factor, z.imag() * factor};
}

inline ComplexTensor operator/(const ComplexTensor& z, const Tensor& x)
{
    const auto divisor = detail::realOperand(z, x);
    return {z.real() / divisor, z.imag() / divisor};
}

inline ComplexTensor operator+(const Tensor& x, const ComplexTensor& z)
{
    return z + x;
}
inline ComplexTensor operator*(const Tensor& x, const ComplexTensor& z)
{
    return z * x;
}

namespace detail
{

template <typename Numerator> inline ComplexTensor divideComplex(const Numerator& lhs, const ComplexTensor& rhs)
{
    // Scale both operands by max(|c|, |d|) before squaring. The quotient is
    // independent of this common scale, so its derivative need not be recorded.
    Tensor scale;
    {
        NoGradGuard guard;
        const auto c = rhs.real().unsqueeze(0);
        const auto d = rhs.imag().unsqueeze(0);
        scale = cat({c, -c, d, -d}, 0).max(0);
    }
    const auto c = rhs.real() / scale;
    const auto d = rhs.imag() / scale;
    // Divide by the normalized squared magnitude (in [1, 2]) first to
    // leave headroom when a small scale would overflow the numerator.
    const auto norm = c * c + d * d;
    return (lhs / norm / scale) * ComplexTensor{c, -d};
}

} // namespace detail

inline ComplexTensor operator/(const ComplexTensor& lhs, const ComplexTensor& rhs)
{
    detail::checkComplexDevices(lhs, rhs);
    return detail::divideComplex(lhs, rhs);
}

inline ComplexTensor operator/(const Tensor& x, const ComplexTensor& z)
{
    return detail::divideComplex(detail::realOperand(z, x), z);
}

inline ComplexTensor operator+(const ComplexTensor& z, float x)
{
    return z + tensor(x, device(z.device()));
}

inline ComplexTensor operator-(const ComplexTensor& z, float x)
{
    return z - tensor(x, device(z.device()));
}

inline ComplexTensor operator*(const ComplexTensor& z, float x)
{
    return z * tensor(x, device(z.device()));
}

inline ComplexTensor operator/(const ComplexTensor& z, float x)
{
    return z / tensor(x, device(z.device()));
}

inline ComplexTensor operator+(float x, const ComplexTensor& z)
{
    return z + x;
}

inline ComplexTensor operator-(float x, const ComplexTensor& z)
{
    return tensor(x, device(z.device())) - z;
}

inline ComplexTensor operator*(float x, const ComplexTensor& z)
{
    return z * x;
}

inline ComplexTensor operator/(float x, const ComplexTensor& z)
{
    return tensor(x, device(z.device())) / z;
}

inline ComplexTensor sum(const ComplexTensor& z)
{
    return {z.real().sum(), z.imag().sum()};
}

inline ComplexTensor sum(const ComplexTensor& z, ssize_t dim, bool keepDim = false)
{
    return {z.real().sum(dim, keepDim), z.imag().sum(dim, keepDim)};
}

inline ComplexTensor sum(const ComplexTensor& z, const SIndex& axes, bool keepDim = false)
{
    return {z.real().sum(axes, keepDim), z.imag().sum(axes, keepDim)};
}

inline ComplexTensor sum(const ComplexTensor& z, std::initializer_list<ssize_t> axes, bool keepDim = false)
{
    return sum(z, SIndex(axes), keepDim);
}

inline ComplexTensor mean(const ComplexTensor& z)
{
    return {z.real().mean(), z.imag().mean()};
}

inline ComplexTensor mean(const ComplexTensor& z, ssize_t dim, bool keepDim = false)
{
    return {z.real().mean(dim, keepDim), z.imag().mean(dim, keepDim)};
}

inline ComplexTensor matmul(const ComplexTensor& lhs, const ComplexTensor& rhs)
{
    detail::checkComplexDevices(lhs, rhs);
    const auto a = lhs.real();
    const auto b = lhs.imag();
    const auto c = rhs.real();
    const auto d = rhs.imag();
    return {a.matmul(c) - b.matmul(d), a.matmul(d) + b.matmul(c)};
}

inline ComplexTensor matmul(const ComplexTensor& z, const Tensor& x)
{
    const auto rhs = detail::realOperand(z, x);
    return {z.real().matmul(rhs), z.imag().matmul(rhs)};
}

inline ComplexTensor matmul(const Tensor& x, const ComplexTensor& z)
{
    const auto lhs = detail::realOperand(z, x);
    return {lhs.matmul(z.real()), lhs.matmul(z.imag())};
}

} // namespace aix
