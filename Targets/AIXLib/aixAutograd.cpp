//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "aixAutograd.hpp"
// External includes
// System includes

namespace aix
{

void Tensor::backward()
{
    validateImplicitBackwardSeed();
    validateBackwardHistory();
    const auto seed = onesLike(*this);
    detail::reverse({this, 1}, {}, {&seed, 1}, detail::GradDestination::kPersistent, false);
}

void Tensor::backward(const Tensor & grad)
{
    validateExplicitBackwardSeed(grad);
    validateBackwardHistory();
    detail::reverse({this, 1}, {}, {&grad, 1}, detail::GradDestination::kPersistent, false);
}

} // namespace aix
