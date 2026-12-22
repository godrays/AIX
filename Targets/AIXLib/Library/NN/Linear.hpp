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
#include "Module.hpp"
// External includes
// System includes
#include <cstddef>


namespace aix::nn
{

class Linear : public Module
{
public:
    // Constructor
    Linear() = default;

    // Constructor
    Linear(size_t numInputs, size_t numOutputs)
    {
        m_w = randn({numInputs, numOutputs}, { .m_requireGrad=true });
        m_b = randn({1, numOutputs}, { .m_requireGrad=true });

        // Register learnable parameters.
        registerParameter("w", m_w);
        registerParameter("b", m_b);
    }

    // Forward
    Tensor forward(Tensor x) const override
    {
        return matmul(x, m_w) + m_b;
    }

    Tensor m_w;
    Tensor m_b;
};

}   // aix::nn namespace
