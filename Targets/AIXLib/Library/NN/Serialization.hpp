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
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace aix::nn
{

namespace detail
{

inline std::streamsize parameterBytes(uint64_t count, DataType dtype)
{
    const auto elementSize = Device::dataTypeSize(dtype);
    if (count > std::numeric_limits<std::streamsize>::max() / elementSize)
        throw std::overflow_error("Parameter byte count exceeds the stream size limit.");
    return static_cast<std::streamsize>(count * elementSize);
}

} // namespace detail

inline void save(const nn::Module& module, const std::string& filename)
{
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs)
    {
        throw std::ios_base::failure("Failed to open file for writing.");
    }

    const auto params = module.parameters();
    for (const auto& [paramName, param] : params)
    {
        const auto& value = param.value();
        uint64_t size = value.size();
        ofs.write(reinterpret_cast<const char*>(&size), sizeof(size)); // Save parameter size
        ofs.write(reinterpret_cast<const char*>(value.data()), detail::parameterBytes(size, param.dataType()));
    }

    ofs.close();
}

inline void load(nn::Module& module, const std::string& filename)
{
    std::ifstream ifs(filename, std::ios::binary);
    if (!ifs)
    {
        throw std::ios_base::failure("Failed to open model parameter file for reading.");
    }

    auto params = module.parameters(); // Get model parameters.
    for (auto& [paramName, param] : params)
    {
        uint64_t size;
        ifs.read(reinterpret_cast<char*>(&size), sizeof(size)); // Read size of parameter
        if (size != param.value().size())
        {
            throw std::runtime_error("Invalid parameter size found when loading the model.");
        }
        ifs.read(reinterpret_cast<char*>(param.value().data()), detail::parameterBytes(size, param.dataType()));
    }

    ifs.close();
}

} // namespace aix::nn
