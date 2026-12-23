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
#include "AutogradFuncs.hpp"
// External includes
// System includes
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aix
{

struct GradOptions
{
    std::optional<bool> m_createGraph{};
};

inline GradOptions createGraph(bool state)
{
    return {state};
}

namespace detail
{

enum class GradDestination : std::uint8_t
{
    kFunctional,
    kPersistent
};

class NestedGradGuard
{
public:
    explicit NestedGradGuard(bool record) noexcept : m_previousRecord(currentGradState().recordNested)
    {
        currentGradState().recordNested = record;
    }

    ~NestedGradGuard() noexcept
    {
        currentGradState().recordNested = m_previousRecord;
    }

    NestedGradGuard(const NestedGradGuard&) = delete;
    NestedGradGuard& operator=(const NestedGradGuard&) = delete;

private:
    bool m_previousRecord;
};

inline Tensor detachedCustomValue(const TensorValue& value, bool requireGrad = false)
{
    return GradAccess::wrap(value.shallowCopy(), requireGrad, GradOp::kLeaf);
}

inline TensorList dispatch(const TensorNode& node, const GradInputs& g)
{
    switch (node.m_gradOp)
    {
        case GradOp::kIdentity:
            return gradfuncs::identity(g);
        case GradOp::kCustom:
            return node.m_customBackward(g);
        case GradOp::kAdd:
            return gradfuncs::add(g);
        case GradOp::kSub:
            return gradfuncs::sub(g);
        case GradOp::kMul:
            return gradfuncs::mul(g);
        case GradOp::kDiv:
            return gradfuncs::div(g);
        case GradOp::kNeg:
            return gradfuncs::neg(g);
        case GradOp::kPow:
            return gradfuncs::pow(g);
        case GradOp::kSqrt:
            return gradfuncs::sqrt(g);
        case GradOp::kSin:
            return gradfuncs::sin(g);
        case GradOp::kCos:
            return gradfuncs::cos(g);
        case GradOp::kTanh:
            return gradfuncs::tanh(g);
        case GradOp::kLog:
            return gradfuncs::log(g);
        case GradOp::kExp:
            return gradfuncs::exp(g);
        case GradOp::kSum:
            return gradfuncs::sum(g, node.m_dims, node.m_keepDim);
        case GradOp::kBroadcast:
            return gradfuncs::broadcast(g);
        case GradOp::kReshape:
            return gradfuncs::reshape(g);
        case GradOp::kSqueeze:
            return gradfuncs::squeeze(g);
        case GradOp::kUnsqueeze:
            return gradfuncs::unsqueeze(g);
        case GradOp::kTranspose:
            return gradfuncs::transpose(g, node.m_dim0, node.m_dim1);
        case GradOp::kPermute:
            return gradfuncs::permute(g, node.m_dims);
        case GradOp::kMatmul:
            return gradfuncs::matmul(g);
        case GradOp::kWhere:
            return gradfuncs::where(g, node.m_savedValue);
        case GradOp::kTril:
            return gradfuncs::tril(g, node.m_dim0);
        case GradOp::kTriu:
            return gradfuncs::triu(g, node.m_dim0);
        case GradOp::kSlice:
            return gradfuncs::slice(g, node.m_dim0, node.m_start, node.m_end, node.m_dim1);
        case GradOp::kSliceScatter:
            return gradfuncs::sliceScatter(g, node.m_dim0, node.m_start, node.m_end, node.m_dim1);
        case GradOp::kIndexSelect:
            return gradfuncs::indexSelect(g, node.m_dim0, node.m_savedValue);
        case GradOp::kIndexScatter:
            return gradfuncs::indexScatter(g, node.m_dim0, node.m_savedValue);
        case GradOp::kCat:
            return gradfuncs::cat(g, node.m_dim0);
        case GradOp::kMax:
            return gradfuncs::max(g, node.m_dims, node.m_keepDim);
        case GradOp::kToDataType:
            return gradfuncs::toDataType(g);
        case GradOp::kToDevice:
            return gradfuncs::toDevice(g);
        case GradOp::kLeaf:
        case GradOp::kSuppressed:
            throw std::runtime_error("reverse() failed: tensor has no autograd history.");
        case GradOp::kUnsupported:
            break;
    }
    throw std::runtime_error("reverse() failed: unsupported autograd rule.");
}

inline void validateReverseArgument(const Tensor& tensor, const char* kind, size_t i)
{
    const auto prefix = [=] { return std::string("reverse() ") + kind + " slot " + std::to_string(i); };
    if (!tensor.isDefined())
        throw std::invalid_argument(prefix() + " is undefined.");
    const auto dtype = tensor.dataType();
    if (dtype != DataType::kFloat64 && dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
        dtype != DataType::kBFloat16)
        throw std::invalid_argument(prefix() + " must have a floating data type.");
}

inline const char* gradientMismatch(const Tensor& gradient, const TensorValue& reference)
{
    if (gradient.shape() != reference.shape())
        return "shape";
    if (gradient.dataType() != reference.dataType())
        return "data type";
    if (gradient.device() != reference.device())
        return "device";
    return nullptr;
}

inline TensorList reverse(Tensors outputs, Tensors inputs, Tensors seeds, GradDestination destination, bool record)
{
    // backward() validates its own seed and history before entering the engine.
    const bool persistent = destination == GradDestination::kPersistent;
    if (!persistent)
    {
        if (outputs.empty() || inputs.empty())
            throw std::invalid_argument("reverse() requires nonempty output and input lists.");
        if (seeds.size() != outputs.size())
            throw std::invalid_argument("reverse() requires one seed per output.");

        for (size_t i = 0; i < inputs.size(); ++i)
        {
            validateReverseArgument(inputs[i], "input", i);
            if (!inputs[i].isRequireGrad())
                throw std::invalid_argument("reverse() input slot " + std::to_string(i) + " must require gradients.");
        }
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            validateReverseArgument(outputs[i], "output", i);
            if (!seeds[i].isDefined())
                throw std::invalid_argument("reverse() seed slot " + std::to_string(i) + " is undefined.");
            if (const auto* mismatch = gradientMismatch(seeds[i], outputs[i].value()))
                throw std::invalid_argument(std::string("reverse() seed ") + mismatch + " mismatch at slot " +
                                            std::to_string(i) + ".");
            if (canonicalProducer(*GradAccess::node(outputs[i])).m_gradOp == GradOp::kSuppressed)
                throw std::runtime_error("reverse() output slot " + std::to_string(i) + " has no autograd history.");
        }
    }

    NestedGradGuard nested(record);
    GradModeGuard mode(record);

    // A requested input can itself be a producer, so targeting and scheduling are independent.
    struct Slot
    {
        Tensor m_gradient;
        bool m_target{false};
        bool m_reachesTarget{false};
        bool m_scheduled{false};

        void accumulate(const Tensor& contribution)
        {
            m_gradient = m_gradient.isDefined() ? m_gradient + contribution : contribution;
        }
    };
    struct Frame
    {
        std::shared_ptr<TensorNode> m_node;
        size_t m_nextInput{0};
    };
    std::unordered_map<const TensorNode*, Slot> slots;
    std::vector<std::shared_ptr<TensorNode>> postorder;
    std::vector<Frame> stack;
    for (const auto& input : inputs)
    {
        auto& slot = slots[GradAccess::node(input).get()];
        slot.m_target = slot.m_reachesTarget = true;
    }

    auto reachesTarget = [&](const auto& input) { return slots.at(input.get()).m_reachesTarget; };
    auto pushProducer = [&](const std::shared_ptr<TensorNode>& output)
    {
        auto& producer = canonicalProducer(*output);
        auto& slot = slots[&producer];
        if (slot.m_scheduled)
            return;
        slot.m_scheduled = true;
        stack.push_back({std::shared_ptr<TensorNode>(output, &producer)});
    };

    for (size_t i = 0; i < outputs.size(); ++i)
    {
        const auto& root = GradAccess::node(outputs[i]);
        if (!root->needsGradient())
            continue;
        pushProducer(root);
        while (!stack.empty())
        {
            auto& [node, nextInput] = stack.back();
            if (nextInput < node->m_inputs.size())
            {
                const auto& input = node->m_inputs[nextInput++];
                if (!persistent || input->needsGradient())
                    pushProducer(input);
                continue;
            }

            // All inputs are complete. A path through an input applies to every sibling output.
            const bool inputReachesTarget = !persistent && std::ranges::any_of(node->m_inputs, reachesTarget);
            if (node->m_multiOutput)
            {
                for (const auto& sibling : node->m_multiOutput->outputs)
                    slots[&sibling].m_reachesTarget |= inputReachesTarget;
            }
            else if (inputReachesTarget)
                slots.at(node.get()).m_reachesTarget = true;

            postorder.push_back(std::move(node));
            stack.pop_back();
        }

        // Seed each occurrence, even when a previous root already scheduled this producer.
        auto& slot = slots.at(root.get());
        if (persistent || slot.m_reachesTarget)
            slot.accumulate(seeds[i]);
    }

    auto functionalResult = [record](const Tensor& gradient)
    {
        if (!record)
            return GradAccess::wrap(gradient.value().shallowCopy(), false, GradOp::kSuppressed);
        if (!gradient.isRequireGrad() && GradAccess::node(gradient)->m_gradOp == GradOp::kLeaf)
            return GradAccess::wrap(gradient.value().shallowCopy(), true, GradOp::kLeaf);
        return gradient;
    };

    // Move the incoming handle out of the slot, preserving only requested results.
    auto takeIncoming = [&](TensorNode& output)
    {
        auto& slot = slots.at(&output);
        auto incoming = std::move(slot.m_gradient);
        if (!incoming.isDefined())
            return incoming;
        if (persistent)
        {
            if ((output.m_retainGrad || (output.m_isLeaf && output.m_requireGrad)) && incoming.value().size() != 0)
                output.grad() += incoming.value();
        }
        else if (slot.m_target)
            slot.m_gradient = functionalResult(incoming);
        return incoming;
    };

    // Reverse postorder makes each incoming gradient complete. Retain it even for leaves.
    for (auto it = postorder.rbegin(); it != postorder.rend(); ++it)
    {
        const auto& node = *it;
        Tensor incoming;
        TensorList siblingSeeds;
        if (node->m_multiOutput)
        {
            bool active = false;
            siblingSeeds.reserve(node->m_multiOutput->outputs.size());
            for (auto& sibling : node->m_multiOutput->outputs)
            {
                siblingSeeds.push_back(takeIncoming(sibling));
                active |= siblingSeeds.back().isDefined();
            }
            if (!active)
                continue;
        }
        else
        {
            incoming = takeIncoming(*node);
            if (!incoming.isDefined())
                continue;
        }
        if (node->m_inputs.empty())
            continue;

        std::vector<std::uint8_t> mask;
        mask.reserve(node->m_inputs.size());
        bool anyNeeded = false;
        for (const auto& input : node->m_inputs)
        {
            const bool needed = persistent ? input->needsGradient() : reachesTarget(input);
            mask.push_back(needed);
            anyNeeded |= needed;
        }
        if (!anyNeeded)
            continue;

        if (!persistent && node->m_gradOp == GradOp::kToDataType)
        {
            const auto from = node->m_inputs[0]->m_value.dataType();
            const auto to = node->m_value.dataType();
            if (promoteDataTypeToFloat(from) != from || promoteDataTypeToFloat(to) != to)
                throw std::runtime_error("reverse() failed: unsupported autograd rule for an integer conversion.");
        }

        const bool custom = node->m_gradOp == GradOp::kCustom;
        const bool detach = custom && !record;
        TensorList saved;
        saved.reserve(node->m_inputs.size());
        for (const auto& input : node->m_inputs)
        {
            saved.push_back(detach ? detachedCustomValue(input->m_value, input->needsGradient())
                                   : GradAccess::handle(input));
        }

        // GradInputs borrows the output handles only for the duration of dispatch.
        const auto inputGradients = [&]
        {
            if (node->m_multiOutput)
            {
                // Only active callbacks need output handles and zeros for unused siblings.
                TensorList siblingOutputs;
                auto& siblings = node->m_multiOutput->outputs;
                siblingOutputs.reserve(siblings.size());
                for (size_t i = 0; i < siblings.size(); ++i)
                {
                    auto& sibling = siblings[i];
                    siblingOutputs.push_back(detach ? detachedCustomValue(sibling.m_value)
                                                    : GradAccess::handle(std::shared_ptr<TensorNode>(node, &sibling)));
                    auto& seed = siblingSeeds[i];
                    if (!seed.isDefined())
                        seed = zerosLike(siblingOutputs.back());
                    else if (detach)
                        seed = detachedCustomValue(seed.value());
                }
                return dispatch(*node, {saved, siblingOutputs, siblingSeeds, mask});
            }

            const auto output = detach ? detachedCustomValue(node->m_value) : GradAccess::handle(node);
            const auto detachedSeed = detach ? detachedCustomValue(incoming.value()) : Tensor{};
            const auto& seed = detach ? detachedSeed : incoming;
            return dispatch(*node, {saved, {&output, 1}, {&seed, 1}, mask});
        }();

        // Validate all slots before accumulating, including when inputs repeat.
        if (inputGradients.size() != node->m_inputs.size())
            throw std::invalid_argument(custom ? "customOp() backward must return one gradient per input."
                                               : "reverse() backward must return one gradient per input.");
        for (size_t i = 0; i < inputGradients.size(); ++i)
        {
            const auto& gradient = inputGradients[i];
            if (!gradient.isDefined())
            {
                if (!mask[i])
                    continue;
                throw std::invalid_argument(custom ? "customOp() missing gradient for input " + std::to_string(i)
                                                   : "reverse() missing gradient for input slot " + std::to_string(i) +
                                                         ".");
            }
            if (const auto* mismatch = gradientMismatch(gradient, node->m_inputs[i]->m_value))
                throw std::invalid_argument(custom ? std::string("customOp() gradient ") + mismatch +
                                                         " mismatch for input " + std::to_string(i)
                                                   : std::string("reverse() gradient ") + mismatch +
                                                         " mismatch at slot " + std::to_string(i) + ".");
        }
        for (size_t i = 0; i < inputGradients.size(); ++i)
        {
            if (mask[i])
                slots.at(node->m_inputs[i].get()).accumulate(inputGradients[i]);
        }
    }

    if (persistent)
        return {};

    // Fill disconnected slots once so repeated requests share the same result.
    TensorList results;
    results.reserve(inputs.size());
    for (const auto& input : inputs)
    {
        auto& gradient = slots.at(GradAccess::node(input).get()).m_gradient;
        if (!gradient.isDefined())
            gradient = record ? zerosLike(input, true) : functionalResult(zerosLike(input));
        results.push_back(gradient);
    }
    return results;
}

} // namespace detail

// Default each collection independently so braced lists can mix with spans and vectors.
template <std::convertible_to<Tensors> Outputs = std::initializer_list<Tensor>,
          std::convertible_to<Tensors> Inputs = std::initializer_list<Tensor>,
          std::convertible_to<Tensors> Seeds = std::initializer_list<Tensor>>
inline TensorList grad(const Outputs& outputs, const Inputs& inputs, const Seeds& seeds, GradOptions options = {})
{
    const bool record = options.m_createGraph.value_or(detail::currentGradState().recordNested);
    return detail::reverse(outputs, inputs, seeds, detail::GradDestination::kFunctional, record);
}

template <std::convertible_to<Tensors> Inputs = std::initializer_list<Tensor>>
inline TensorList grad(const Tensor& output, const Inputs& inputs, const Tensor& seed, GradOptions options = {})
{
    return grad(Tensors{&output, 1}, inputs, Tensors{&seed, 1}, options);
}

template <std::convertible_to<Tensors> Inputs = std::initializer_list<Tensor>>
inline TensorList grad(const Tensor& output, const Inputs& inputs, GradOptions options = {})
{
    detail::validateReverseArgument(output, "output", 0);
    if (output.value().size() != 1)
        throw std::invalid_argument("grad() requires a scalar or one-element tensor when no seed is supplied.");
    return grad(output, inputs, onesLike(output), options);
}

// Deduce the scalar input so {x} always selects the list overload, even for a const tensor.
inline Tensor grad(const Tensor& output, const std::same_as<Tensor> auto& input, const Tensor& seed,
                   GradOptions options = {})
{
    return grad(output, Tensors{&input, 1}, seed, options).front();
}

inline Tensor grad(const Tensor& output, const std::same_as<Tensor> auto& input, GradOptions options = {})
{
    return grad(output, Tensors{&input, 1}, options).front();
}

inline std::function<Tensor(const Tensor&)> grad(std::function<Tensor(const Tensor&)> function)
{
    return [function = std::move(function)](const Tensor& argument)
    {
        detail::validateReverseArgument(argument, "argument", 0);
        const bool record = detail::currentGradState().recordNested;
        const auto formal = detail::GradAccess::wrap(argument.value().shallowCopy(), true, detail::GradOp::kLeaf);
        if (record && argument.isRequireGrad())
            detail::GradAccess::node(formal)->setBackward({detail::GradAccess::node(argument)},
                                                          detail::GradOp::kIdentity);

        Tensor output;
        {
            detail::GradModeGuard enabled(true);
            detail::NestedGradGuard nested(true);
            output = function(formal);
        }
        return grad(output, formal, createGraph(record));
    };
}

} // namespace aix
