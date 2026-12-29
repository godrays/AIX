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
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace aix::nn
{

class Module
{
public:
    Module() = default;
    Module(const Module&) = default;
    Module& operator=(const Module&) = default;
    Module(Module&&) noexcept = default;
    Module& operator=(Module&&) noexcept = default;
    virtual ~Module() = default;

    virtual Tensor forward(Tensor x) const = 0;

    void registerParameter(const std::string& paramName, Tensor& tensor)
    {
        m_parameters.emplace_back(paramName, tensor);
    }

    void registerModule(const Module& module)
    {
        for (const auto& [paramName, param] : module.parameters())
        {
            m_parameters.emplace_back(paramName, param);
        }
    }

    std::vector<std::pair<std::string, Tensor>> parameters() const
    {
        return m_parameters;
    }

    // Returns the total number of elements (learnable parameters) in each Tensor.
    size_t learnableParameters() const
    {
        size_t totalParams = 0;
        for (const auto& [paramName, param] : m_parameters)
        {
            if (param.isRequireGrad())
            {
                totalParams += param.value().size();
            }
        }
        return totalParams;
    }

    void to(std::unique_ptr<Device>& device) const
    {
        to(*device);
    }
    void to(Device* device) const
    {
        to(*device);
    }
    void to(Device& device) const
    {
        for (auto& [paramName, param] : parameters())
        {
            param.value() = param.value().to(&device);
            if (param.isRequireGrad())
            {
                param.grad() = param.grad().to(&device);
            }
        }
    }

    void to(DataType newDtype) const
    {
        for (auto& [paramName, param] : parameters())
        {
            param.value() = param.value().to(newDtype);
            if (param.isRequireGrad())
            {
                param.grad() = param.grad().to(newDtype);
            }
        }
    }

private:
    std::vector<std::pair<std::string, Tensor>> m_parameters;
};

} // namespace aix::nn
