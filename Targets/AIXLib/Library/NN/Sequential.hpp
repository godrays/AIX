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
#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace aix::nn
{

class Sequential : public Module
{
public:
    // Override the forward function.
    Tensor forward(Tensor x) const override
    {
        for (const auto& module : m_modules)
        {
            x = module->forward(x);
        }
        return x;
    }

    void add(std::unique_ptr<Module> module)
    {
        registerModule(*module);
        m_modules.emplace_back(std::move(module));
    }

    template <typename T>
        requires std::derived_from<std::decay_t<T>, Module>
    void add(T&& module)
    {
        add(std::make_unique<std::decay_t<T>>(std::forward<T>(module)));
    }

    // Function to add modules dynamically if needed.
    void add(Module* module)
    {
        add(std::unique_ptr<Module>(module));
    }

protected:
    // Use std::unique_ptr for polymorphic containment.
    std::vector<std::unique_ptr<Module>> m_modules;
};

} // namespace aix::nn
