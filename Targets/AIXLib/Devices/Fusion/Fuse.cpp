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
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace aix::fuse
{

namespace
{

size_t requiredFusedBufferSlots(const FusedSubgraphDescriptor& desc)
{
    const size_t count = desc.inputBuffers.size() + desc.outputBuffers.size();
    return count * (desc.allContiguous ? 1 : 2) + !desc.scalarData.empty() + !desc.coordinates.empty();
}

bool sameLaneMapping(const DeviceTensorParams& a, const DeviceTensorParams& b)
{
    return a.dtype == b.dtype && a.size == b.size && a.offset == b.offset &&
           ((a.isContiguous && b.isContiguous) || (a.shape == b.shape && a.strides == b.strides));
}

// Hazards are allocation-wide, but each distinct view needs its own shader indexing.
size_t bindBuffer(std::vector<DeviceTensorParams>& buffers, const DeviceTensorParams& params)
{
    for (size_t i = 0; i < buffers.size(); ++i)
    {
        if (buffers[i].data == params.data && sameLaneMapping(buffers[i], params))
            return i;
    }
    buffers.push_back(params);
    return buffers.size() - 1;
}

bool uniform(const OpRecord& op)
{
    return op.type == OpType::Fill || op.type == OpType::FillMin;
}

struct DagNode
{
    std::array<size_t, 3> producers{SIZE_MAX, SIZE_MAX, SIZE_MAX};
    size_t coordinateDivisor{0};
    bool repeatingPredicate{false};
    bool requiresMaterialization{false};
    bool encoded{false};
    std::vector<size_t> deps;
    std::vector<size_t> consumers;
};

struct Dag
{
    std::vector<DagNode> nodes;
};

// Accept a dense source with broadcast axes on either side. Its physical index is then
// (lane / trailingBroadcastSize) % source.size. Reject slices, permutations and gaps.
size_t projectionDivisor(const DeviceTensorParams& source, const DeviceTensorParams& view)
{
    if (!source.isContiguous || source.offset || view.offset || !source.size || !view.size || view.size > UINT32_MAX ||
        view.shape.size() != view.strides.size())
        return 0;

    size_t divisor = 1;
    size_t dense = 1;
    for (size_t i = view.shape.size(); i-- > 0;)
    {
        const size_t extent = view.shape[i];
        if (extent == 1)
            continue;
        if (view.strides[i] == 0)
        {
            if (dense == 1)
                divisor *= extent;
            else if (dense != source.size)
                return 0;
        }
        else if (view.strides[i] == dense)
            dense *= extent;
        else
            return 0;
    }
    if (dense != source.size)
        return 0;
    return dense == 1 ? 1 : divisor;
}

bool canFuseInput(const OpRecord& producer, const DagNode& node, const DeviceTensorParams& input)
{
    if (uniform(producer) || node.coordinateDivisor)
        return true;

    // A predicate computed entirely from coordinates repeats over leading broadcast axes.
    if (node.repeatingPredicate && projectionDivisor(producer.output, input) == 1)
        return true;

    // Other registers only carry the producer's value at the same logical lane.
    return sameLaneMapping(producer.output, input);
}

Dag buildDag(const std::vector<OpRecord>& ops, const std::unordered_set<void*>& liveBuffers)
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
                if (output.dtype == input.dtype && output.offset == input.offset)
                    producer = access.writer;
                else
                    node.requiresMaterialization = true;
            }
            if (input.data != op.output.data)
                access.readers.emplace_back(i, &input);
        };
        for (size_t j = 0; j < op.inputCount; ++j)
            addInput(op.inputs[j], node.producers[j]);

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

    // A temporary coordinate can use its consumer's indexing if every use agrees on it.
    // Retained or shared coordinates use ordinary producer and materialization checks.
    for (size_t i = 0; i < ops.size(); ++i)
    {
        auto& node = dag.nodes[i];
        const auto& op = ops[i];
        if (op.type == OpType::Iota && node.consumers.size() == 1 && node.deps.empty() &&
            !liveBuffers.contains(op.output.data))
        {
            const size_t consumer = node.consumers.front();
            for (size_t j = 0; j < ops[consumer].inputCount; ++j)
            {
                if (dag.nodes[consumer].producers[j] != i)
                    continue;
                const size_t divisor = projectionDivisor(op.output, ops[consumer].inputs[j]);
                if (!divisor || (node.coordinateDivisor && divisor != node.coordinateDivisor))
                {
                    node.coordinateDivisor = 0;
                    break;
                }
                node.coordinateDivisor = divisor;
            }
        }
        if (op.type == OpType::Compare)
        {
            const size_t lhs = node.producers[0], rhs = node.producers[1];
            node.repeatingPredicate = lhs != SIZE_MAX && rhs != SIZE_MAX && dag.nodes[lhs].coordinateDivisor &&
                                      dag.nodes[rhs].coordinateDivisor;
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
    if (scalarData.empty() || scalarDType == targetDType)
        return scalarData;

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

bool compatibleTypes(const OpRecord& op)
{
    if (op.type == OpType::Iota)
        return op.inputCount == 0 && op.output.dtype == DataType::kInt64 && op.output.size <= UINT32_MAX;
    if (op.type == OpType::Compare)
        return op.inputCount == 2 && op.inputs[0].dtype == op.inputs[1].dtype && op.output.dtype == DataType::kUInt8 &&
               op.comparison <= CompareOp::kGreaterEqual;
    if (op.type == OpType::Where)
        return op.inputCount == 3 && op.inputs[0].dtype == DataType::kUInt8 && op.inputs[1].dtype == op.output.dtype &&
               op.inputs[2].dtype == op.output.dtype;
    for (const auto& input : op.operands())
    {
        if (input.dtype != op.output.dtype)
            return false;
    }
    return true;
}

FusedSubgraphDescriptor::Input appendScalar(FusedSubgraphDescriptor& desc, const OpRecord& fill)
{
    const auto dtype = fill.output.dtype;
    const auto bytes = convertScalarData(fill.scalarData, fill.scalarDType, dtype);
    const size_t size = Device::dataTypeSize(dtype);
    assert(bytes.size() == size);
    const size_t offset = (desc.scalarData.size() + size - 1) / size * size;
    desc.scalarData.resize(offset);
    desc.scalarData.insert(desc.scalarData.end(), bytes.begin(), bytes.end());
    return {.dtype = dtype, .scalarOffset = offset};
}

std::vector<PlannedSubgraph> analyzeFusion(const std::vector<OpRecord>& ops, const Dag& dag, const FuseConfig& config,
                                           const std::unordered_set<void*>& liveBuffers)
{
    std::vector<PlannedSubgraph> subgraphs;
    std::vector<bool> visited(ops.size(), false);
    std::vector<size_t> membership(ops.size(), SIZE_MAX);
    std::vector<FusedSubgraphDescriptor::Input> sources(ops.size());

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
        size_t elementCount = 0;
        size_t period = 0;

        while (!worklist.empty() && valid)
        {
            size_t opIdx = worklist.front();
            worklist.pop();

            if (visited[opIdx])
                continue;

            const auto& op = ops[opIdx];

            const auto& node = dag.nodes[opIdx];
            bool materialize = node.requiresMaterialization;
            for (size_t j = 0; j < op.inputCount; ++j)
            {
                const size_t producer = node.producers[j];
                if (producer != SIZE_MAX && !canFuseInput(ops[producer], dag.nodes[producer], op.inputs[j]))
                    materialize = true;
            }
            if (materialize)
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

            if (!isElementwiseOp(op.type) || !compatibleTypes(op))
            {
                valid = false;
                break;
            }
            if (node.repeatingPredicate)
                period = std::max(period, op.output.size);
            else if (!uniform(op) && !node.coordinateDivisor)
            {
                if (elementCount != 0 && elementCount != op.output.size)
                {
                    valid = false;
                    break;
                }
                elementCount = op.output.size;
            }

            subgraphOps.push_back(opIdx);
            membership[opIdx] = i;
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

        // Every dependency points to an earlier record, so recording order is topological.
        std::sort(subgraphOps.begin(), subgraphOps.end());
        const auto outside = [&](size_t idx) { return membership[idx] != i; };
        PlannedSubgraph group;
        auto& desc = group.descriptor;
        if (!elementCount)
            elementCount = period ? period : ops[i].output.size;
        desc.elementCount = elementCount;
        const auto isDense = [elementCount = desc.elementCount](const DeviceTensorParams& params)
        { return params.isContiguous && params.offset == 0 && params.size == elementCount; };
        // Resolve external inputs first. A group depending on pending fallback work cannot run early.
        for (size_t idx : subgraphOps)
        {
            const auto& op = ops[idx];
            const auto& node = dag.nodes[idx];
            if (std::any_of(node.deps.begin(), node.deps.end(), outside))
            {
                valid = false;
                break;
            }
            if ((node.repeatingPredicate && desc.elementCount % op.output.size != 0) ||
                (node.coordinateDivisor && outside(node.consumers.front())))
            {
                valid = false;
                break;
            }
            for (size_t j = 0; j < op.inputCount; ++j)
            {
                if (node.producers[j] == SIZE_MAX)
                {
                    const auto& input = op.inputs[j];
                    desc.allContiguous &= isDense(input);
                    bindBuffer(desc.inputBuffers, input);
                }
            }
        }
        if (!valid || desc.inputBuffers.size() > config.maxBufferSlots)
            continue;

        // Assign final register and scalar indices once, omitting absorbed fills from the outset.
        desc.ops.reserve(subgraphOps.size());
        for (size_t idx : subgraphOps)
        {
            const auto& op = ops[idx];
            const auto& node = dag.nodes[idx];
            const bool materialized = liveBuffers.contains(op.output.data) || node.consumers.empty() ||
                                      std::any_of(node.consumers.begin(), node.consumers.end(), outside);
            if (config.absorbFills && op.type == OpType::Fill && !materialized && node.consumers.size() == 1)
            {
                const size_t consumer = node.consumers.front();
                const auto& producers = dag.nodes[consumer].producers;
                if (std::find(producers.begin(), producers.end(), idx) != producers.end())
                {
                    sources[idx] = appendScalar(desc, op);
                    if (op.output.data != ops[consumer].output.data)
                        group.deferredFillIndices.push_back(idx);
                    continue;
                }
            }

            FusedSubgraphDescriptor::Op result{.type = op.type, .dtype = op.output.dtype, .comparison = op.comparison};
            for (size_t j = 0; j < op.inputCount; ++j)
            {
                const size_t producer = node.producers[j];
                if (producer != SIZE_MAX)
                    result.inputs[j] = sources[producer];
                else
                    result.inputs[j] = {.dtype = op.inputs[j].dtype,
                                        .index = bindBuffer(desc.inputBuffers, op.inputs[j])};
            }
            result.inputCount = op.inputCount;
            if (op.type == OpType::Fill)
            {
                result.inputCount = 1;
                result.inputs[0] = appendScalar(desc, op);
            }
            if (op.type == OpType::Iota)
            {
                const auto divisor = node.coordinateDivisor ? node.coordinateDivisor : 1;
                result.coordinateIndex = desc.coordinates.size();
                desc.coordinates.push_back({op.start, static_cast<uint32_t>(divisor),
                                            static_cast<uint32_t>(op.output.size)});
            }
            if (materialized)
            {
                if (op.output.size > desc.elementCount)
                {
                    valid = false;
                    break;
                }
                result.outputIndex = bindBuffer(desc.outputBuffers, op.output);
            }
            if (materialized || !(uniform(op) || node.coordinateDivisor || node.repeatingPredicate))
                desc.allContiguous &= isDense(op.output);
            sources[idx] = {.dtype = result.dtype, .index = desc.inputBuffers.size() + desc.ops.size()};
            desc.ops.push_back(result);
        }

        if (!valid || desc.ops.empty() || (!config.supportsStridedFusion && !desc.allContiguous) ||
            requiredFusedBufferSlots(desc) > config.maxBufferSlots)
            continue;

        // A successful dispatch covers every original operation, including absorbed fills.
        group.opIndices = std::move(subgraphOps);
        subgraphs.push_back(std::move(group));
    }

    return subgraphs;
}

} // anonymous namespace

void FuseEngine::record(OpRecord&& op)
{
    if (op.inputCount > op.inputs.size())
        throw std::invalid_argument("FuseEngine supports at most three operands per operation.");
    m_pendingOps.push_back(std::move(op));
    if (m_pendingOps.size() >= m_config.flushThreshold)
        flush();
}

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

    record({OpType::Fill, std::move(scalarBytes), scalarDType, output});
}

void FuseEngine::recordFillMin(const DeviceTensorParams& output)
{
    record({OpType::FillMin, output});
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

    // A later read can require a previously absorbed fill even in a one-record flush.
    if (!m_deferredFills.empty())
    {
        for (const auto& op : m_pendingOps)
        {
            for (const auto& input : op.operands())
            {
                auto fill = m_deferredFills.extract(input.data);
                if (fill)
                    emitSingle(fill.mapped());
            }
            m_deferredFills.erase(op.output.data);
        }
    }

    const bool comparisonPair = m_pendingOps.size() == 2 && m_pendingOps[0].type == OpType::Compare &&
                                m_pendingOps[1].type == OpType::Where &&
                                m_pendingOps[0].output.data == m_pendingOps[1].inputs[0].data;
    if (m_config.elementwiseFusion && (m_pendingOps.size() >= 3 || comparisonPair))
    {
        auto liveDag = buildDag(m_pendingOps, m_liveBuffers);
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
                if (fill.output.data)
                    m_deferredFills[fill.output.data] = fill;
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
}

} // namespace aix::fuse
