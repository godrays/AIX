//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "Fuse.hpp"
// External includes
// System includes
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace aix::fuse
{

namespace
{

size_t requiredFusedBufferSlots(size_t materializedBufferCount, bool allContiguous, bool hasRuntimeScalars)
{
    size_t requiredBufferSlots = materializedBufferCount;
    if (!allContiguous)
        requiredBufferSlots += materializedBufferCount;
    if (hasRuntimeScalars)
        requiredBufferSlots += 1;
    return requiredBufferSlots;
}

struct BufferBindingKey
{
    const void* data{nullptr};
    aix::DataType dtype{aix::DataType::kFloat32};
    size_t offset{0};

    bool operator==(const BufferBindingKey& other) const
    {
        return data == other.data && dtype == other.dtype && offset == other.offset;
    }
};

struct BufferBindingKeyHash
{
    size_t operator()(const BufferBindingKey& key) const
    {
        size_t hash = std::hash<const void*>{}(key.data);
        auto combine = [&](size_t value) { hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2); };

        combine(static_cast<size_t>(key.dtype));
        combine(key.offset);
        return hash;
    }
};

BufferBindingKey makeBufferBindingKey(const DeviceTensorParams& params)
{
    return {
        .data = params.data,
        .dtype = params.dtype,
        .offset = params.offset,
    };
}

bool sameLaneMapping(const DeviceTensorParams& a, const DeviceTensorParams& b)
{
    return a.dtype == b.dtype && a.size == b.size && a.offset == b.offset &&
           ((a.isContiguous && b.isContiguous) || (a.shape == b.shape && a.strides == b.strides));
}

bool canFuseInput(const OpRecord& producer, const DeviceTensorParams& input)
{
    // Uniform fills are independent of the consumer's indexing, including broadcasts.
    if (producer.type == OpType::Fill || producer.type == OpType::FillMin)
        return true;

    // Registers carry the producer's value at the same logical lane, not an arbitrary view of it.
    return sameLaneMapping(producer.output, input);
}

struct DagNode
{
    size_t input0Producer{SIZE_MAX};
    size_t input1Producer{SIZE_MAX};
    bool requiresMaterialization{false};
    bool encoded{false};
    std::vector<size_t> deps;
    std::vector<size_t> consumers;
};

struct Dag
{
    std::vector<DagNode> nodes;
};

Dag buildDag(const std::vector<OpRecord>& ops)
{
    Dag dag;
    dag.nodes.resize(ops.size());
    struct StorageAccess
    {
        size_t writer{SIZE_MAX};
        std::vector<std::pair<size_t, const DeviceTensorParams*>> readers;
    };
    std::unordered_map<const void*, StorageAccess> storageAccess;

    for (size_t i = 0; i < ops.size(); ++i)
    {
        const auto& op = ops[i];
        auto& node = dag.nodes[i];

        auto addDependency = [&](size_t dep)
        {
            if (dep == SIZE_MAX)
                return;
            if (std::find(node.deps.begin(), node.deps.end(), dep) != node.deps.end())
                return;
            node.deps.push_back(dep);
            dag.nodes[dep].consumers.push_back(i);
        };

        auto addInput = [&](const DeviceTensorParams& input, size_t& producer)
        {
            if (!input.data)
                return;
            auto& access = storageAccess[input.data];
            if (access.writer != SIZE_MAX)
            {
                addDependency(access.writer);
                const auto& output = ops[access.writer].output;
                if (makeBufferBindingKey(output) == makeBufferBindingKey(input))
                    producer = access.writer;
                else
                    node.requiresMaterialization = true;
            }
            if (input.data != op.output.data)
                access.readers.emplace_back(i, &input);
        };
        addInput(op.input0, node.input0Producer);
        if (op.hasInput1)
            addInput(op.input1, node.input1Producer);

        if (op.output.data != nullptr)
        {
            // Order writes against the prior writer and intervening readers of the allocation.
            // Different lane mappings need separate dispatches, not just an order within a kernel.
            auto& access = storageAccess[op.output.data];
            if (access.writer != SIZE_MAX)
            {
                addDependency(access.writer);
                if (!sameLaneMapping(ops[access.writer].output, op.output))
                    node.requiresMaterialization = true;
            }
            for (const auto& [reader, input] : access.readers)
            {
                addDependency(reader);
                if (!sameLaneMapping(*input, op.output))
                    node.requiresMaterialization = true;
            }
            access.writer = i;
            access.readers.clear();
        }
    }

    return dag;
}

struct PlannedSubgraph
{
    FusedSubgraphDescriptor descriptor;
    std::vector<size_t> opIndices;
    std::vector<size_t> deferredFillIndices;
};

enum class ScalarKind
{
    kFloat,
    kSigned,
    kUnsigned,
};

struct DecodedScalar
{
    ScalarKind kind{ScalarKind::kFloat};
    long double floatValue{0.0L};
    int64_t signedValue{0};
    uint64_t unsignedValue{0};
};

DecodedScalar decodeScalar(const std::vector<uint8_t>& scalarData, aix::DataType dtype)
{
    DecodedScalar decoded;
    if (scalarData.empty())
        return decoded;

    switch (dtype)
    {
        case aix::DataType::kFloat64:
        {
            double value = 0.0;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(double), scalarData.size()));
            decoded.floatValue = value;
            decoded.kind = ScalarKind::kFloat;
            break;
        }
        case aix::DataType::kFloat32:
        {
            float value = 0.0f;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(float), scalarData.size()));
            decoded.floatValue = value;
            decoded.kind = ScalarKind::kFloat;
            break;
        }
        case aix::DataType::kFloat16:
        {
            aix::float16_t value = 0.0f;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(aix::float16_t), scalarData.size()));
            decoded.floatValue = static_cast<float>(value);
            decoded.kind = ScalarKind::kFloat;
            break;
        }
        case aix::DataType::kBFloat16:
        {
            aix::bfloat16_t value = 0.0f;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(aix::bfloat16_t), scalarData.size()));
            decoded.floatValue = static_cast<float>(value);
            decoded.kind = ScalarKind::kFloat;
            break;
        }
        case aix::DataType::kInt64:
            std::memcpy(&decoded.signedValue, scalarData.data(), std::min(sizeof(int64_t), scalarData.size()));
            decoded.kind = ScalarKind::kSigned;
            break;
        case aix::DataType::kInt32:
        {
            int32_t value = 0;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(int32_t), scalarData.size()));
            decoded.signedValue = value;
            decoded.kind = ScalarKind::kSigned;
            break;
        }
        case aix::DataType::kInt16:
        {
            int16_t value = 0;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(int16_t), scalarData.size()));
            decoded.signedValue = value;
            decoded.kind = ScalarKind::kSigned;
            break;
        }
        case aix::DataType::kInt8:
        {
            int8_t value = 0;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(int8_t), scalarData.size()));
            decoded.signedValue = value;
            decoded.kind = ScalarKind::kSigned;
            break;
        }
        case aix::DataType::kUInt8:
        {
            uint8_t value = 0;
            std::memcpy(&value, scalarData.data(), std::min(sizeof(uint8_t), scalarData.size()));
            decoded.unsignedValue = value;
            decoded.kind = ScalarKind::kUnsigned;
            break;
        }
        default:
            break;
    }

    return decoded;
}

template <typename T> static T clampFloatToIntegral(long double value)
{
    if (std::isnan(value))
        return 0;

    value = std::clamp(value, static_cast<long double>(std::numeric_limits<T>::lowest()),
                       static_cast<long double>(std::numeric_limits<T>::max()));
    return static_cast<T>(value);
}

template <typename DstType> DstType convertDecodedScalar(const DecodedScalar& decoded)
{
    constexpr bool isFloatLikeDst = std::is_floating_point_v<DstType> || std::is_same_v<DstType, aix::float16_t> ||
                                    std::is_same_v<DstType, aix::bfloat16_t>;

    if constexpr (isFloatLikeDst)
    {
        switch (decoded.kind)
        {
            case ScalarKind::kFloat:
                return static_cast<DstType>(decoded.floatValue);
            case ScalarKind::kSigned:
                return static_cast<DstType>(decoded.signedValue);
            case ScalarKind::kUnsigned:
                return static_cast<DstType>(decoded.unsignedValue);
        }
    }
    else if constexpr (std::is_signed_v<DstType>)
    {
        switch (decoded.kind)
        {
            case ScalarKind::kFloat:
                return clampFloatToIntegral<DstType>(decoded.floatValue);
            case ScalarKind::kSigned:
                return static_cast<DstType>(std::clamp(decoded.signedValue,
                                                       static_cast<int64_t>(std::numeric_limits<DstType>::lowest()),
                                                       static_cast<int64_t>(std::numeric_limits<DstType>::max())));
            case ScalarKind::kUnsigned:
                return decoded.unsignedValue > static_cast<uint64_t>(std::numeric_limits<DstType>::max())
                           ? std::numeric_limits<DstType>::max()
                           : static_cast<DstType>(decoded.unsignedValue);
        }
    }
    else
    {
        switch (decoded.kind)
        {
            case ScalarKind::kFloat:
                return clampFloatToIntegral<DstType>(decoded.floatValue);
            case ScalarKind::kSigned:
                return decoded.signedValue < 0
                           ? 0
                           : static_cast<DstType>(std::min<uint64_t>(static_cast<uint64_t>(decoded.signedValue),
                                                                     std::numeric_limits<DstType>::max()));
            case ScalarKind::kUnsigned:
                return static_cast<DstType>(std::min<uint64_t>(decoded.unsignedValue,
                                                               std::numeric_limits<DstType>::max()));
        }
    }

    return DstType{};
}

std::vector<uint8_t> convertScalarData(const std::vector<uint8_t>& scalarData, aix::DataType scalarDType,
                                       aix::DataType targetDType)
{
    if (scalarData.empty())
        return {};

    const auto decoded = decodeScalar(scalarData, scalarDType);
    std::vector<uint8_t> converted(aix::Device::dataTypeSize(targetDType));

    auto store = [&](const auto& value) { std::memcpy(converted.data(), &value, sizeof(value)); };

    switch (targetDType)
    {
        case aix::DataType::kFloat64:
            store(convertDecodedScalar<double>(decoded));
            break;
        case aix::DataType::kFloat32:
            store(convertDecodedScalar<float>(decoded));
            break;
        case aix::DataType::kFloat16:
            store(convertDecodedScalar<aix::float16_t>(decoded));
            break;
        case aix::DataType::kBFloat16:
            store(convertDecodedScalar<aix::bfloat16_t>(decoded));
            break;
        case aix::DataType::kInt64:
            store(convertDecodedScalar<int64_t>(decoded));
            break;
        case aix::DataType::kInt32:
            store(convertDecodedScalar<int32_t>(decoded));
            break;
        case aix::DataType::kInt16:
            store(convertDecodedScalar<int16_t>(decoded));
            break;
        case aix::DataType::kInt8:
            store(convertDecodedScalar<int8_t>(decoded));
            break;
        case aix::DataType::kUInt8:
            store(convertDecodedScalar<uint8_t>(decoded));
            break;
        default:
            break;
    }

    return converted;
}

std::vector<PlannedSubgraph> analyzeFusion(const std::vector<OpRecord>& ops, const Dag& dag, const FuseConfig& config,
                                           const std::unordered_set<void*>& liveBuffers)
{
    std::vector<PlannedSubgraph> subgraphs;
    std::vector<bool> visited(ops.size(), false);

    for (size_t i = 0; i < ops.size(); ++i)
    {
        if (visited[i])
            continue;
        if (!isElementwiseOp(ops[i].type))
        {
            visited[i] = true;
            continue;
        }

        std::vector<size_t> subgraphOps;
        std::queue<size_t> worklist;
        worklist.push(i);
        bool valid = true;
        size_t elementCount = ops[i].output.size;
        DataType subgraphDtype = ops[i].output.dtype;

        while (!worklist.empty() && valid)
        {
            size_t opIdx = worklist.front();
            worklist.pop();

            if (visited[opIdx])
                continue;

            const auto& op = ops[opIdx];

            const auto& node = dag.nodes[opIdx];
            if (node.requiresMaterialization ||
                (node.input0Producer != SIZE_MAX && !canFuseInput(ops[node.input0Producer], op.input0)) ||
                (node.input1Producer != SIZE_MAX && !canFuseInput(ops[node.input1Producer], op.input1)))
            {
                // Keep the storage dependency, but materialize the producer before a reindexed consumer.
                // Leave a rejected consumer unvisited so it and its dependents use ordered fallback.
                if (opIdx == i)
                {
                    valid = false;
                    break;
                }
                continue;
            }

            if (!isElementwiseOp(op.type))
            {
                valid = false;
                break;
            }
            if (op.output.size != elementCount && op.type != OpType::Fill && op.type != OpType::FillMin)
            {
                if (elementCount == 1)
                    elementCount = op.output.size;
                else
                {
                    valid = false;
                    break;
                }
            }

            if (op.type != OpType::Cast && op.output.dtype != subgraphDtype)
            {
                valid = false;
                break;
            }

            subgraphOps.push_back(opIdx);
            visited[opIdx] = true;

            for (size_t dep : dag.nodes[opIdx].deps)
            {
                if (!visited[dep])
                    worklist.push(dep);
            }

            if (config.multiOutputKernels)
            {
                for (size_t consumer : dag.nodes[opIdx].consumers)
                {
                    if (!visited[consumer])
                        worklist.push(consumer);
                }
            }
            else
            {
                if (dag.nodes[opIdx].consumers.size() == 1)
                {
                    size_t consumer = dag.nodes[opIdx].consumers[0];
                    if (!visited[consumer])
                        worklist.push(consumer);
                }
            }
        }

        if (!valid || subgraphOps.empty())
            continue;

        std::vector<size_t> sortedOps;
        std::set<size_t> subgraphSet(subgraphOps.begin(), subgraphOps.end());
        {
            std::queue<size_t> q;
            std::unordered_map<size_t, int> inDegree;
            for (size_t idx : subgraphOps)
            {
                inDegree[idx] = 0;
                for (size_t dep : dag.nodes[idx].deps)
                {
                    if (subgraphSet.contains(dep))
                        inDegree[idx]++;
                }
                if (inDegree[idx] == 0)
                    q.push(idx);
            }
            while (!q.empty())
            {
                size_t idx = q.front();
                q.pop();
                sortedOps.push_back(idx);
                for (size_t consumer : dag.nodes[idx].consumers)
                {
                    if (subgraphSet.contains(consumer))
                    {
                        inDegree[consumer]--;
                        if (inDegree[consumer] == 0)
                            q.push(consumer);
                    }
                }
            }
        }

        if (sortedOps.size() != subgraphOps.size())
            continue;

        bool dependsOnOutsidePendingOp = false;
        for (size_t idx : sortedOps)
        {
            for (size_t dep : dag.nodes[idx].deps)
            {
                if (!subgraphSet.contains(dep))
                {
                    dependsOnOutsidePendingOp = true;
                    break;
                }
            }
            if (dependsOnOutsidePendingOp)
                break;
        }

        if (dependsOnOutsidePendingOp)
            continue;

        FusedSubgraphDescriptor desc;
        desc.elementCount = elementCount;
        desc.dtype = subgraphDtype;

        std::unordered_map<BufferBindingKey, size_t, BufferBindingKeyHash> inputBufferIndex;
        std::unordered_map<BufferBindingKey, size_t, BufferBindingKeyHash> outputBufferIndex;
        std::unordered_map<size_t, size_t> opToDescriptorIndex;

        auto appendScalar = [&](const std::vector<uint8_t>& scalarData, DataType scalarDType) -> size_t
        {
            assert(!scalarData.empty());
            auto converted = convertScalarData(scalarData, scalarDType, desc.dtype);
            auto scalarSize = aix::Device::dataTypeSize(desc.dtype);
            assert(converted.size() == scalarSize);
            size_t scalarIndex = desc.scalarData.size() / scalarSize;
            desc.scalarData.insert(desc.scalarData.end(), converted.begin(), converted.end());
            return scalarIndex;
        };

        auto getOrCreateInputBuffer = [&](const DeviceTensorParams& params) -> size_t
        {
            if (params.data == nullptr)
                return SIZE_MAX;
            auto key = makeBufferBindingKey(params);
            auto it = inputBufferIndex.find(key);
            if (it != inputBufferIndex.end())
                return it->second;
            size_t idx = desc.inputBuffers.size();
            desc.inputBuffers.push_back(params);
            inputBufferIndex[key] = idx;
            return idx;
        };

        auto getOrCreateOutputBuffer = [&](const DeviceTensorParams& params) -> size_t
        {
            auto key = makeBufferBindingKey(params);
            auto it = outputBufferIndex.find(key);
            if (it != outputBufferIndex.end())
                return it->second;
            size_t idx = desc.outputBuffers.size();
            desc.outputBuffers.push_back(params);
            outputBufferIndex[key] = idx;
            return idx;
        };

        auto needsExternalInput = [&](size_t consumerIdx, bool useInput1) -> bool
        {
            const auto& input = useInput1 ? ops[consumerIdx].input1 : ops[consumerIdx].input0;
            if (input.data == nullptr)
                return false;
            size_t producerIdx = useInput1 ? dag.nodes[consumerIdx].input1Producer
                                           : dag.nodes[consumerIdx].input0Producer;
            return producerIdx == SIZE_MAX || !subgraphSet.contains(producerIdx);
        };

        auto getExistingInputBuffer = [&](const DeviceTensorParams& params) -> size_t
        {
            assert(params.data != nullptr);
            auto key = makeBufferBindingKey(params);
            auto it = inputBufferIndex.find(key);
            assert(it != inputBufferIndex.end());
            return it->second;
        };

        auto outputEscapesSubgraph = [&](size_t opIdx) -> bool
        {
            if (ops[opIdx].output.data && liveBuffers.contains(ops[opIdx].output.data))
                return true;

            const auto& consumers = dag.nodes[opIdx].consumers;
            if (consumers.empty())
                return true;

            for (size_t consumerIdx : consumers)
            {
                if (!subgraphSet.contains(consumerIdx))
                    return true;
            }

            return false;
        };

        std::unordered_set<size_t> absorbedFills;
        std::unordered_map<size_t, size_t> fillConsumer;
        if (config.absorbFills)
        {
            for (size_t idx : sortedOps)
            {
                // FillMin has no scalar payload. The backend emits the dtype-specific minimum.
                if (ops[idx].type == OpType::Fill)
                {
                    bool outputStillLive = ops[idx].output.data && liveBuffers.contains(ops[idx].output.data);
                    if (!outputStillLive && dag.nodes[idx].consumers.size() == 1)
                    {
                        size_t consumer = dag.nodes[idx].consumers[0];
                        if (subgraphSet.contains(consumer) &&
                            (dag.nodes[consumer].input0Producer == idx || dag.nodes[consumer].input1Producer == idx))
                        {
                            absorbedFills.insert(idx);
                            fillConsumer[idx] = consumer;
                        }
                    }
                }
            }
        }

        std::unordered_set<BufferBindingKey, BufferBindingKeyHash> estimatedInputBuffers;
        std::unordered_set<BufferBindingKey, BufferBindingKeyHash> estimatedOutputBuffers;
        // Internal inputs use same-lane registers or uniform fills, even when a fill
        // is broadcast to multiple consumers. Only external inputs need indexing.
        const auto isDense = [elementCount](const DeviceTensorParams& params)
        { return params.isContiguous && params.offset == 0 && params.size == elementCount; };
        desc.allContiguous = true;
        bool hasRuntimeScalars = false;
        for (size_t idx : sortedOps)
        {
            const auto& op = ops[idx];
            if (needsExternalInput(idx, false))
            {
                if (!isDense(op.input0))
                    desc.allContiguous = false;
                estimatedInputBuffers.insert(makeBufferBindingKey(op.input0));
            }
            if (op.hasInput1 && needsExternalInput(idx, true))
            {
                if (!isDense(op.input1))
                    desc.allContiguous = false;
                estimatedInputBuffers.insert(makeBufferBindingKey(op.input1));
            }
            const bool materialized = !absorbedFills.contains(idx) && op.output.data && outputEscapesSubgraph(idx);
            const bool internalFill = !materialized && (op.type == OpType::Fill || op.type == OpType::FillMin);
            if (!internalFill && !isDense(op.output))
                desc.allContiguous = false;
            if (materialized)
            {
                estimatedOutputBuffers.insert(makeBufferBindingKey(op.output));
            }
            if (op.type == OpType::Fill)
            {
                hasRuntimeScalars = true;
            }
        }

        size_t estimatedMaterializedBufferCount = estimatedInputBuffers.size() + estimatedOutputBuffers.size();
        size_t estimatedRequiredBufferSlots = requiredFusedBufferSlots(estimatedMaterializedBufferCount,
                                                                       desc.allContiguous, hasRuntimeScalars);
        if ((!config.supportsStridedFusion && !desc.allContiguous) ||
            estimatedRequiredBufferSlots > config.maxBufferSlots)
        {
            continue;
        }

        for (size_t idx : sortedOps)
        {
            const auto& op = ops[idx];
            if (needsExternalInput(idx, false))
            {
                getOrCreateInputBuffer(op.input0);
            }
            if (op.hasInput1 && needsExternalInput(idx, true))
            {
                getOrCreateInputBuffer(op.input1);
            }
        }

        size_t inputBufCount = desc.inputBuffers.size();

        for (size_t idx : sortedOps)
        {
            FusedSubgraphDescriptor::Op descOp;
            descOp.type = ops[idx].type;
            opToDescriptorIndex[idx] = desc.ops.size();

            const auto& op = ops[idx];

            if (op.type == OpType::Fill || op.type == OpType::FillMin)
            {
                descOp.inputIndex0 = SIZE_MAX;
                if (op.type == OpType::Fill)
                {
                    descOp.scalarIndex0 = appendScalar(op.scalarData, op.scalarDType);
                }
            }
            else
            {
                size_t producerIdx = dag.nodes[idx].input0Producer;
                if (producerIdx != SIZE_MAX && subgraphSet.contains(producerIdx))
                {
                    descOp.inputIndex0 = inputBufCount + opToDescriptorIndex[producerIdx];
                }
                else if (op.input0.data)
                {
                    descOp.inputIndex0 = getExistingInputBuffer(op.input0);
                }
                else
                {
                    descOp.inputIndex0 = SIZE_MAX;
                }
            }

            if (op.hasInput1 && op.input1.data)
            {
                size_t producerIdx = dag.nodes[idx].input1Producer;
                if (producerIdx != SIZE_MAX && subgraphSet.contains(producerIdx))
                {
                    descOp.inputIndex1 = inputBufCount + opToDescriptorIndex[producerIdx];
                }
                else
                {
                    descOp.inputIndex1 = getExistingInputBuffer(op.input1);
                }
            }
            else if (op.hasInput1)
            {
                descOp.inputIndex1 = SIZE_MAX;
            }

            if (absorbedFills.contains(idx))
            {
                descOp.outputIndex = SIZE_MAX;
            }
            else if (outputEscapesSubgraph(idx))
            {
                descOp.outputIndex = getOrCreateOutputBuffer(op.output);
            }
            else
            {
                descOp.outputIndex = SIZE_MAX;
            }

            desc.ops.push_back(descOp);
        }

        for (auto& [fillIdx, consumerIdx] : fillConsumer)
        {
            auto descIdx = opToDescriptorIndex[consumerIdx];
            auto& consumerOp = desc.ops[descIdx];
            const auto& fillOp = ops[fillIdx];
            auto fillKey = makeBufferBindingKey(fillOp.output);

            if (consumerOp.inputIndex0 != SIZE_MAX && makeBufferBindingKey(ops[consumerIdx].input0) == fillKey)
            {
                consumerOp.inputIndex0 = SIZE_MAX;
                consumerOp.scalarIndex0 = appendScalar(fillOp.scalarData, fillOp.scalarDType);
            }
            if (consumerOp.inputIndex1 != SIZE_MAX && makeBufferBindingKey(ops[consumerIdx].input1) == fillKey)
            {
                consumerOp.inputIndex1 = SIZE_MAX;
                consumerOp.scalarIndex1 = appendScalar(fillOp.scalarData, fillOp.scalarDType);
            }
        }

        if (!absorbedFills.empty())
        {
            std::vector<FusedSubgraphDescriptor::Op> finalOps;
            std::unordered_map<size_t, size_t> oldToNew;
            size_t newIdx = 0;
            for (size_t j = 0; j < sortedOps.size(); ++j)
            {
                if (!absorbedFills.contains(sortedOps[j]))
                {
                    oldToNew[j] = newIdx++;
                    finalOps.push_back(desc.ops[j]);
                }
            }

            size_t inputBufCount = desc.inputBuffers.size();
            for (auto& op : finalOps)
            {
                if (op.inputIndex0 != SIZE_MAX && op.inputIndex0 >= inputBufCount)
                {
                    size_t oldOpPos = op.inputIndex0 - inputBufCount;
                    auto remapIt = oldToNew.find(oldOpPos);
                    if (remapIt != oldToNew.end())
                    {
                        op.inputIndex0 = inputBufCount + remapIt->second;
                    }
                    else
                    {
                        op.inputIndex0 = SIZE_MAX;
                    }
                }
                if (op.inputIndex1 != SIZE_MAX && op.inputIndex1 >= inputBufCount)
                {
                    size_t oldOpPos = op.inputIndex1 - inputBufCount;
                    auto remapIt = oldToNew.find(oldOpPos);
                    if (remapIt != oldToNew.end())
                    {
                        op.inputIndex1 = inputBufCount + remapIt->second;
                    }
                    else
                    {
                        op.inputIndex1 = SIZE_MAX;
                    }
                }
            }

            desc.ops = std::move(finalOps);
        }

        if (!desc.scalarData.empty())
        {
            auto scalarSize = aix::Device::dataTypeSize(desc.dtype);
            std::vector<uint8_t> compactScalarData;
            std::unordered_map<size_t, size_t> scalarRemap;

            auto remapScalarIndex = [&](size_t& scalarIndex)
            {
                if (scalarIndex == SIZE_MAX)
                    return;

                auto remapIt = scalarRemap.find(scalarIndex);
                if (remapIt != scalarRemap.end())
                {
                    scalarIndex = remapIt->second;
                    return;
                }

                size_t byteOffset = scalarIndex * scalarSize;
                assert(byteOffset + scalarSize <= desc.scalarData.size());
                size_t newIndex = compactScalarData.size() / scalarSize;
                compactScalarData.insert(compactScalarData.end(),
                                         desc.scalarData.begin() + static_cast<std::ptrdiff_t>(byteOffset),
                                         desc.scalarData.begin() +
                                             static_cast<std::ptrdiff_t>(byteOffset + scalarSize));
                scalarRemap[scalarIndex] = newIndex;
                scalarIndex = newIndex;
            };

            for (auto& op : desc.ops)
            {
                remapScalarIndex(op.scalarIndex0);
                remapScalarIndex(op.scalarIndex1);
            }

            desc.scalarData = std::move(compactScalarData);
        }

        if (!desc.ops.empty())
        {
            size_t totalBufferCount = desc.inputBuffers.size() + desc.outputBuffers.size();
            size_t requiredBufferSlots = requiredFusedBufferSlots(totalBufferCount, desc.allContiguous,
                                                                  !desc.scalarData.empty());
            if (requiredBufferSlots > config.maxBufferSlots)
                continue;

            // A successful dispatch covers every original operation, including absorbed fills.
            PlannedSubgraph group{std::move(desc), std::move(sortedOps), {}};
            for (const auto& [fillIdx, consumerIdx] : fillConsumer)
            {
                if (ops[fillIdx].output.data != ops[consumerIdx].output.data)
                    group.deferredFillIndices.push_back(fillIdx);
            }
            subgraphs.push_back(std::move(group));
        }
    }

    return subgraphs;
}

} // anonymous namespace

void FuseEngine::record(OpType type, const DeviceTensorParams& input0, const DeviceTensorParams& output)
{
    m_pendingOps.emplace_back(type, input0, output);
    if (m_pendingOps.size() >= m_config.flushThreshold)
    {
        flush();
    }
}

void FuseEngine::record(OpType type, const DeviceTensorParams& input0, const DeviceTensorParams& input1,
                        const DeviceTensorParams& output)
{
    m_pendingOps.emplace_back(type, input0, input1, output);
    if (m_pendingOps.size() >= m_config.flushThreshold)
    {
        flush();
    }
}

void FuseEngine::recordFill(const void* scalar, DataType scalarDType, const DeviceTensorParams& output)
{
    auto scalarSize = aix::Device::dataTypeSize(scalarDType);
    std::vector<uint8_t> scalarBytes(scalarSize);
    std::memcpy(scalarBytes.data(), scalar, scalarSize);

    DeviceTensorParams dummyInput;
    m_pendingOps.emplace_back(OpType::Fill, dummyInput, output);
    m_pendingOps.back().scalarData = std::move(scalarBytes);
    m_pendingOps.back().scalarDType = scalarDType;
    if (m_pendingOps.size() >= m_config.flushThreshold)
    {
        flush();
    }
}

void FuseEngine::recordFillMin(const DeviceTensorParams& output)
{
    DeviceTensorParams dummyInput;
    m_pendingOps.emplace_back(OpType::FillMin, dummyInput, output);
    if (m_pendingOps.size() >= m_config.flushThreshold)
    {
        flush();
    }
}

void FuseEngine::flush()
{
    if (m_flushing)
        return;

    // A callback can throw after encoding part of the batch. Never replay that batch.
    struct FlushGuard
    {
        FuseEngine& engine;

        ~FlushGuard()
        {
            engine.m_pendingOps.clear();
            engine.m_flushing = false;
        }
    } guard{*this};
    m_flushing = true;

    if (m_config.diagnostics)
    {
        m_diagnostics.emplace();
        m_diagnostics->opsRecorded = m_pendingOps.size();
    }

    auto emitSingle = [this](const OpRecord& op)
    {
        m_callbacks.emitSingle(op);
        if (m_diagnostics)
            ++m_diagnostics->fallbackOps;
    };

    if (m_config.elementwiseFusion && m_pendingOps.size() >= 3)
    {
        if (!m_deferredFills.empty())
        {
            auto emitDeferredFill = [&](void* buffer)
            {
                if (!buffer)
                    return;
                auto fill = m_deferredFills.extract(buffer);
                if (fill)
                {
                    emitSingle(fill.mapped());
                    m_emittedFillBuffers.insert(buffer);
                }
            };
            for (const auto& op : m_pendingOps)
            {
                emitDeferredFill(op.input0.data);
                if (op.hasInput1)
                    emitDeferredFill(op.input1.data);
            }
        }

        auto liveDag = buildDag(m_pendingOps);
        const auto groups = analyzeFusion(m_pendingOps, liveDag, m_config, m_liveBuffers);
        for (const auto& group : groups)
        {
            if (!m_callbacks.emitFused(group.descriptor))
                continue;
            for (size_t idx : group.opIndices)
                liveDag.nodes[idx].encoded = true;

            for (size_t idx : group.deferredFillIndices)
            {
                const auto& fill = m_pendingOps[idx];
                if (fill.output.data && !m_emittedFillBuffers.contains(fill.output.data))
                {
                    m_deferredFills[fill.output.data] = fill;
                }
            }

            if (m_diagnostics)
            {
                auto& stats = *m_diagnostics;
                const size_t count = group.descriptor.ops.size();
                if (stats.fusibleSubgraphs > 0)
                    stats.subgraphSummary += ", ";
                stats.subgraphSummary += std::to_string(count) + " ops";
                ++stats.fusibleSubgraphs;
                stats.fusedOps += count;
                stats.fillsAbsorbed += group.opIndices.size() - count;
            }
        }

        // Replay every record not covered by a successful dispatch, in recording order.
        for (size_t i = 0; i < m_pendingOps.size(); ++i)
        {
            if (!liveDag.nodes[i].encoded)
                emitSingle(m_pendingOps[i]);
        }
    }
    else
    {
        for (const auto& op : m_pendingOps)
        {
            emitSingle(op);
        }
    }

    m_callbacks.finishFlush();

    if (m_diagnostics)
    {
        auto& stats = *m_diagnostics;
        const size_t dispatches = stats.fusibleSubgraphs + stats.fallbackOps;
        stats.dispatchesSaved = stats.opsRecorded > dispatches ? stats.opsRecorded - dispatches : 0;
        if (stats.fusibleSubgraphs > 0)
        {
            stats.subgraphSummary = std::to_string(stats.fusibleSubgraphs) + " subgraphs (" + stats.subgraphSummary +
                                    ")";
        }
        else
        {
            stats.subgraphSummary = m_config.elementwiseFusion ? "0 subgraphs" : "0 subgraphs (fusion disabled)";
        }
        stats.fallbackSummary = std::to_string(stats.fallbackOps) + " individual ops";
        auto [hits, misses] = m_callbacks.getKernelCacheStats();
        stats.kernelCacheHits = hits;
        stats.kernelCacheMisses = misses;
    }
}

void FuseEngine::retainBuffer(void* buffer)
{
    if (buffer)
        m_liveBuffers.insert(buffer);
}

void FuseEngine::releaseBuffer(void* buffer)
{
    if (!buffer)
        return;
    m_liveBuffers.erase(buffer);
    invalidateBuffer(buffer);
}

void FuseEngine::invalidateBuffer(void* buffer)
{
    m_deferredFills.erase(buffer);
    m_emittedFillBuffers.erase(buffer);
}

} // namespace aix::fuse
