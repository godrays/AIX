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
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace aix::fuse
{

enum class OpType
{
    Add,
    Sub,
    Mul,
    Div,
    Negate,
    Sqrt,
    Sin,
    Cos,
    Tanh,
    Log,
    Exp,
    Pow,
    Fill,
    FillMin,
    Cast,
    Sum,
    Max,
    Argmax,
    ArgmaxIndices,
    Matmul,
    Transpose,
    Copy,
    Contiguous,
    ReduceTo,
    MaxTo,
    ArgmaxTo,
    ArgmaxIndicesTo,
    SliceSet,
    Tril,
    Triu,
    IndexSelect,
    IndexAdd,
    Compare,
    Where,
    Iota,
};

inline bool isElementwiseOp(OpType t)
{
    switch (t)
    {
        case OpType::Add:
        case OpType::Sub:
        case OpType::Mul:
        case OpType::Div:
        case OpType::Negate:
        case OpType::Sqrt:
        case OpType::Sin:
        case OpType::Cos:
        case OpType::Tanh:
        case OpType::Log:
        case OpType::Exp:
        case OpType::Pow:
        case OpType::Fill:
        case OpType::FillMin:
        case OpType::Cast:
        case OpType::Compare:
        case OpType::Where:
        case OpType::Iota:
            return true;
        default:
            return false;
    }
}

struct FuseConfig
{
    bool elementwiseFusion = true;
    bool multiOutputKernels = true;
    bool absorbFills = true;
    bool diagnostics = false;
    size_t flushThreshold = 200; // Pending ops before fusion planning runs.
    size_t maxBufferSlots = 0;   // The backend must supply a positive binding limit.
    bool supportsStridedFusion = true;
};

struct OpRecord
{
    OpType type;
    std::array<DeviceTensorParams, 3> inputs{};
    size_t inputCount{0};
    DeviceTensorParams output;
    std::vector<uint8_t> scalarData;
    DataType scalarDType = DataType::kFloat32;
    CompareOp comparison{CompareOp::kEqual};
    int64_t start{0};

    std::span<const DeviceTensorParams> operands() const
    {
        return {inputs.data(), inputCount};
    }

    OpRecord() = default;

    OpRecord(OpType t, const DeviceTensorParams& out) : type(t), output(out) {}

    OpRecord(int64_t first, const DeviceTensorParams& out) : type(OpType::Iota), output(out), start(first) {}

    OpRecord(OpType t, const DeviceTensorParams& in0, const DeviceTensorParams& out)
        : type(t), inputs{in0}, inputCount(1), output(out)
    {
    }

    OpRecord(OpType t, const DeviceTensorParams& in0, const DeviceTensorParams& in1, const DeviceTensorParams& out)
        : type(t), inputs{in0, in1}, inputCount(2), output(out)
    {
    }

    OpRecord(CompareOp op, const DeviceTensorParams& lhs, const DeviceTensorParams& rhs, const DeviceTensorParams& out)
        : type(OpType::Compare), inputs{lhs, rhs}, inputCount(2), output(out), comparison(op)
    {
    }

    OpRecord(OpType t, const DeviceTensorParams& in0, const DeviceTensorParams& in1, const DeviceTensorParams& in2,
             const DeviceTensorParams& out)
        : type(t), inputs{in0, in1, in2}, inputCount(3), output(out)
    {
    }

    OpRecord(OpType t, std::vector<uint8_t> scalar, DataType sDType, const DeviceTensorParams& out)
        : type(t), output(out), scalarData(std::move(scalar)), scalarDType(sDType)
    {
    }
};

struct FusedSubgraphDescriptor
{
    // Logical lane i maps to start + (i / divisor) % extent, independently of buffer strides.
    struct Coordinate
    {
        int64_t start;
        uint32_t divisor;
        uint32_t extent;
    };

    // Each operand references an input buffer, an earlier result (numbered after inputBuffers),
    // or a naturally aligned byte offset in scalarData. SIZE_MAX denotes an absent binding.
    struct Input
    {
        DataType dtype{};
        size_t index{SIZE_MAX};
        size_t scalarOffset{SIZE_MAX};
    };

    struct Op
    {
        OpType type;
        DataType dtype;
        CompareOp comparison{CompareOp::kEqual};
        std::array<Input, 3> inputs{};
        size_t inputCount{0};
        size_t outputIndex{SIZE_MAX};
        size_t coordinateIndex{SIZE_MAX};

        std::span<const Input> operands() const
        {
            return {inputs.data(), inputCount};
        }
    };

    std::vector<Op> ops;
    std::vector<DeviceTensorParams> inputBuffers;
    std::vector<DeviceTensorParams> outputBuffers;
    std::vector<uint8_t> scalarData;
    std::vector<Coordinate> coordinates;
    bool allContiguous{true};
    size_t elementCount{0};
};

struct FlushDiagnostics
{
    size_t opsRecorded = 0;
    size_t fusibleSubgraphs = 0;
    size_t fusedOps = 0;
    size_t fallbackOps = 0;
    size_t dispatchesSaved = 0;
    size_t fillsAbsorbed = 0;
    size_t kernelCacheHits = 0;
    size_t kernelCacheMisses = 0;
    std::string subgraphSummary;
    std::string fallbackSummary;
};

// Backends supply emitFused, emitSingle and finishFlush. Callback arguments are borrowed for the call.
struct FuseCallbacks
{
    // False guarantees that no dispatch was encoded and the original operations can be replayed.
    std::function<bool(const FusedSubgraphDescriptor&)> emitFused;
    std::function<void(const OpRecord&)> emitSingle;
    std::function<void()> finishFlush;
    std::function<std::pair<size_t, size_t>()> getKernelCacheStats = [] { return std::pair<size_t, size_t>{0, 0}; };
};

// Optional planner for device implementations. The backend owns the buffers and generates kernels.
class FuseEngine
{
public:
    FuseEngine(const FuseConfig& config, FuseCallbacks callbacks) : m_config(config), m_callbacks(std::move(callbacks))
    {
        if (m_config.maxBufferSlots == 0)
        {
            throw std::invalid_argument("FuseEngine requires FuseConfig::maxBufferSlots > 0.");
        }

        assert(m_callbacks.emitFused);
        assert(m_callbacks.emitSingle);
        assert(m_callbacks.finishFlush);
        if (!m_callbacks.getKernelCacheStats)
        {
            m_callbacks.getKernelCacheStats = [] { return std::pair<size_t, size_t>{0, 0}; };
        }
    }

    void record(OpRecord&& op);
    void record(OpType type, const DeviceTensorParams& input0, const DeviceTensorParams& output);
    void record(OpType type, const DeviceTensorParams& input0, const DeviceTensorParams& input1,
                const DeviceTensorParams& output);
    void recordFill(const void* scalar, DataType scalarDType, const DeviceTensorParams& output);
    void recordFillMin(const DeviceTensorParams& output);

    // Recording also flushes at flushThreshold. A failed flush discards the pending batch.
    void flush();

    const FuseConfig& config() const
    {
        return m_config;
    }

    const FlushDiagnostics& lastFlushDiagnostics() const
    {
        static const FlushDiagnostics empty{};
        if (m_diagnostics.has_value())
            return *m_diagnostics;
        return empty;
    }

    // Track live allocations for output materialization. These calls do not manage storage lifetime.
    void retainBuffer(void* buffer);
    void releaseBuffer(void* buffer);
    // Forget deferred fills when a buffer is reused or written outside the planner.
    void invalidateBuffer(void* buffer);

private:
    FuseConfig m_config;
    FuseCallbacks m_callbacks;
    bool m_flushing{false};
    std::vector<OpRecord> m_pendingOps;
    std::unordered_set<void*> m_liveBuffers;
    std::unordered_map<void*, OpRecord> m_deferredFills;
    std::optional<FlushDiagnostics> m_diagnostics;
};

} // namespace aix::fuse
