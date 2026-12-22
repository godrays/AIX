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
#include <AIX/Core/Device.hpp>
// External includes
// System includes
#include <cstddef>
#include <memory>


namespace aix
{

std::unique_ptr<aix::Device> createDevice(aix::DeviceType type, size_t deviceIndex = 0);

}   // aix namespace
