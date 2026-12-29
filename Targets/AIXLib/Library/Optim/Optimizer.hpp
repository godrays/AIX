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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aix::optim
{

class Optimizer
{
public:
    // Constructor
    Optimizer() = default;

    // Constructor
    explicit Optimizer(const std::vector<std::pair<std::string, Tensor>>& parameters) : m_parameters(parameters) {}

    // Constructor
    explicit Optimizer(const std::vector<Tensor>& parameters)
    {
        for (auto& param : parameters)
        {
            m_parameters.emplace_back("", param);
        }
    }

    Optimizer(const Optimizer&) = default;
    Optimizer& operator=(const Optimizer&) = default;
    Optimizer(Optimizer&&) noexcept = default;
    Optimizer& operator=(Optimizer&&) noexcept = default;
    virtual ~Optimizer() = default;

    virtual void step() = 0;

    virtual void zeroGrad()
    {
        for (auto& [name, param] : m_parameters)
        {
            param.zeroGrad();
        }
    }

    void setDataType(DataType dtype)
    {
        if (dtype != DataType::kFloat64 && dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
            dtype != DataType::kBFloat16)
        {
            throw std::invalid_argument("Optimization has to perform in Float data type to be effective.");
        }
        m_calculationDType = dtype;
    }

protected:
    std::vector<std::pair<std::string, Tensor>> m_parameters;
    DataType m_calculationDType{DataType::kFloat32};
};

} // namespace aix::optim
