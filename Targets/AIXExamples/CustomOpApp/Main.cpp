//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "SquareMetal.hpp"
#include <AIX/AIX.hpp>
// External includes
// System includes
#include <cstddef>
#include <exception>
#include <iostream>
#include <span>
#include <vector>

// aix::customOp lets you add a custom tensor operation as an extension without modifying
// the framework. It's especially useful when you want to write your own device kernels
// as this example does with Metal.

// clang-format off
// Forward: y = x².
aix::Tensor squareForward(const std::span<const aix::Tensor> inputs)
{
    const auto& x = inputs[0];
    if (myops::metal::canDispatch(x))
    {
        // The custom Metal kernel writes the squared values into a new tensor, leaving x intact.
        return myops::metal::squareForward(x);
    }

    // Fallback.
    return x * x;
}

// Backward: the gradient passed to x is 2 * x * gradOutput.
std::vector<aix::Tensor> squareBackward(const aix::GradInputs& g)
{
    const auto& x = g.inputs[0];
    const auto& gradOutput = g.gradOutputs[0];
    if (!aix::isGradEnabled() && myops::metal::canDispatch(x, gradOutput))
    {
        // AIX expects one gradient per input, so return the custom Metal kernel result for x in a one-element vector.
        return {myops::metal::squareBackward(x, gradOutput)};
    }

    // Use Tensor operations to record the dependence on both x and gradOutput.
    return {((x + x) * gradOutput).to(x.dataType())};
}

// Wrap the custom operation as an activation for aix::nn::Sequential.
class Square : public aix::nn::Module
{
public:
    aix::Tensor forward(aix::Tensor x) const override
    {
        // Run squareForward now and let autograd call squareBackward during backpropagation.
        return aix::customOp({x}, squareForward, squareBackward);
    }
};

int main()
{
    try
    {
        constexpr int kHiddenSize     = 8;
        constexpr int kNumEpochs      = 400;
        constexpr float kLearningRate = 0.03f;

        auto device = aix::createDevice(aix::DeviceType::kGPU_METAL);
        if (!device)
        {
            std::cerr << "CustomOpApp requires a Metal device.\n";
            return 1;
        }

        std::cout << "Training XOR on Metal with a custom Square activation\n";

        const auto inputs = aix::tensor({0.f, 0.f,
                                         0.f, 1.f,
                                         1.f, 0.f,
                                         1.f, 1.f}, {4, 2}, aix::device(device));

        const auto targets = aix::tensor({0.f,
                                          1.f,
                                          1.f,
                                          0.f}, {4, 1}, aix::device(device));

        // For binary inputs, XOR(a, b) = (a - b)². Let the network learn the weights.
        aix::nn::Sequential model;
        model.add(aix::nn::Linear(2, kHiddenSize));
        model.add(Square());                        // Use the custom Square operation as the hidden layer's activation.
        model.add(aix::nn::Linear(kHiddenSize, 1));

        model.to(device);

        aix::nn::MSELoss lossFunc;
        aix::optim::Adam optimizer(model.parameters(), kLearningRate);

        for (int epoch = 1; epoch <= kNumEpochs; ++epoch)
        {
            optimizer.zeroGrad();
            const auto predictions = model.forward(inputs);
            auto loss = lossFunc(predictions, targets);
            loss.backward();
            optimizer.step();

            device->synchronize();

            if (epoch == 1 || epoch % 100 == 0 || epoch == kNumEpochs)
            {
                std::cout << "Epoch: " << epoch << "  Loss: " << loss.value().item<float>() << '\n';
            }
        }

        // NoGradGuard avoids constructing an unnecessary autograd graph and demonstrates good inference practices.
        aix::NoGradGuard guard;
        const auto finalPredictions = model.forward(inputs);
        device->synchronize();

        std::cout << "Final Predictions: " << std::endl;
        std::cout << finalPredictions << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr << "CustomOpApp: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
// clang-format on