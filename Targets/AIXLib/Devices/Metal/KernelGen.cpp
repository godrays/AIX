//
//  Copyright © 2024-Present, Arkin Terli. All rights reserved.
//
//  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
//  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
//  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
//  trade secret or copyright law. Dissemination of this information or reproduction of this
//  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

// Project includes
#include "KernelGen.hpp"
#include "Encoder.hpp"
// External includes
#include <Metal/Metal.hpp>
// System includes
#include <algorithm>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace aix::metal
{

static const char* opTypeName(aix::fuse::OpType type)
{
    switch (type)
    {
        case aix::fuse::OpType::Add:
            return "Add";
        case aix::fuse::OpType::Sub:
            return "Sub";
        case aix::fuse::OpType::Mul:
            return "Mul";
        case aix::fuse::OpType::Div:
            return "Div";
        case aix::fuse::OpType::Negate:
            return "Negate";
        case aix::fuse::OpType::Sqrt:
            return "Sqrt";
        case aix::fuse::OpType::Sin:
            return "Sin";
        case aix::fuse::OpType::Cos:
            return "Cos";
        case aix::fuse::OpType::Tanh:
            return "Tanh";
        case aix::fuse::OpType::Log:
            return "Log";
        case aix::fuse::OpType::Exp:
            return "Exp";
        case aix::fuse::OpType::Pow:
            return "Pow";
        case aix::fuse::OpType::Fill:
            return "Fill";
        case aix::fuse::OpType::FillMin:
            return "FillMin";
        case aix::fuse::OpType::Cast:
            return "Cast";
        case aix::fuse::OpType::Compare:
            return "Compare";
        case aix::fuse::OpType::Where:
            return "Where";
        case aix::fuse::OpType::Iota:
            return "Iota";
        default:
            return "Unknown";
    }
}

static const char* metalScalarTypeName(aix::DataType dtype)
{
    switch (dtype)
    {
        case aix::DataType::kFloat32:
            return "float";
        case aix::DataType::kFloat16:
            return "half";
        case aix::DataType::kBFloat16:
            return "bfloat";
        case aix::DataType::kInt64:
            return "long";
        case aix::DataType::kInt32:
            return "int";
        case aix::DataType::kInt16:
            return "short";
        case aix::DataType::kInt8:
            return "char";
        case aix::DataType::kUInt8:
            return "uchar";
        default:
            return "float";
    }
}

static const char* metalVectorTypeName(aix::DataType dtype)
{
    switch (dtype)
    {
        case aix::DataType::kFloat32:
            return "float4";
        case aix::DataType::kFloat16:
            return "half4";
        case aix::DataType::kBFloat16:
            return "bfloat4";
        case aix::DataType::kInt64:
            return "long4";
        case aix::DataType::kInt32:
            return "int4";
        case aix::DataType::kInt16:
            return "short4";
        case aix::DataType::kInt8:
            return "char4";
        case aix::DataType::kUInt8:
            return "uchar4";
        default:
            return "float4";
    }
}

static std::string dtypeSuffix(aix::DataType dtype)
{
    switch (dtype)
    {
        case aix::DataType::kFloat64:
            return "f64";
        case aix::DataType::kFloat32:
            return "f32";
        case aix::DataType::kFloat16:
            return "f16";
        case aix::DataType::kBFloat16:
            return "bf16";
        case aix::DataType::kInt64:
            return "i64";
        case aix::DataType::kInt32:
            return "i32";
        case aix::DataType::kInt16:
            return "i16";
        case aix::DataType::kInt8:
            return "i8";
        case aix::DataType::kUInt8:
            return "u8";
        default:
            return "f32";
    }
}

static std::string physicalIndexHelpers()
{
    return R"(
METAL_FUNC size_t layoutOffset(const constant size_t* layout) { return layout[0]; }
METAL_FUNC size_t layoutRank(const constant size_t* layout) { return layout[1]; }
METAL_FUNC const constant size_t* layoutShape(const constant size_t* layout) { return layout + 2; }
METAL_FUNC const constant size_t* layoutStrides(const constant size_t* layout) { return layout + 2 + layoutRank(layout); }
METAL_FUNC size_t physicalIndex(size_t flatIndex, const constant size_t* layout) {
    size_t idx = flatIndex;
    size_t ofs = layoutOffset(layout);
    const constant size_t* shape = layoutShape(layout);
    const constant size_t* strides = layoutStrides(layout);
    size_t rank = layoutRank(layout);
    for (int64_t dim = static_cast<int64_t>(rank) - 1; dim >= 0; --dim) {
        if (idx < shape[dim]) return ofs + idx * strides[dim];
        size_t dimIndex = idx % shape[dim];
        idx /= shape[dim];
        ofs += dimIndex * strides[dim];
    }
    return ofs;
}
)";
}

static bool isTranscendentalOp(aix::fuse::OpType type)
{
    switch (type)
    {
        case aix::fuse::OpType::Sqrt:
        case aix::fuse::OpType::Sin:
        case aix::fuse::OpType::Cos:
        case aix::fuse::OpType::Tanh:
        case aix::fuse::OpType::Log:
        case aix::fuse::OpType::Exp:
        case aix::fuse::OpType::Pow:
            return true;
        default:
            return false;
    }
}

static std::string wrapScalarForDtype(const std::string& scalarLit, aix::DataType dtype, bool isVector)
{
    std::string scalarType = metalScalarTypeName(dtype);
    std::string vectorType = metalVectorTypeName(dtype);
    std::string typeName = isVector ? vectorType : scalarType;

    if (dtype == aix::DataType::kBFloat16 && isVector)
    {
        return vectorType + "(" + scalarType + "(" + scalarLit + "))";
    }
    return typeName + "(" + scalarLit + ")";
}

static std::string fillMinLiteral(aix::DataType dtype)
{
    switch (dtype)
    {
        case aix::DataType::kFloat64:
            return "-1.7976931348623157e+308";
        case aix::DataType::kFloat32:
            return "-3.402823466e+38f";
        case aix::DataType::kFloat16:
            return "-65504.0f";
        case aix::DataType::kBFloat16:
            return "-3.389531389251535e+38f";
        case aix::DataType::kInt64:
            return "(-9223372036854775807LL - 1)";
        case aix::DataType::kInt32:
            return "(-2147483647 - 1)";
        case aix::DataType::kInt16:
            return "-32768";
        case aix::DataType::kInt8:
            return "-128";
        case aix::DataType::kUInt8:
            return "0";
        default:
            return "-3.402823466e+38f";
    }
}

static void hashCombine(uint64_t& hash, uint64_t value)
{
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6u) + (hash >> 2u);
}

// A packed dispatch must never touch a partial vector at the end of a view.
static bool useVectors(const fuse::FusedSubgraphDescriptor& subgraph)
{
    return subgraph.allContiguous && subgraph.elementCount % 4 == 0;
}

static std::string subgraphSignatureHash(const aix::fuse::FusedSubgraphDescriptor& subgraph)
{
    uint64_t hash = 1469598103934665603ULL;
    hashCombine(hash, useVectors(subgraph));
    hashCombine(hash, subgraph.allContiguous ? 1ULL : 0ULL);
    hashCombine(hash, subgraph.inputBuffers.size());
    hashCombine(hash, subgraph.outputBuffers.size());
    hashCombine(hash, subgraph.scalarData.size());
    hashCombine(hash, subgraph.coordinates.size());
    for (const auto& input : subgraph.inputBuffers)
        hashCombine(hash, static_cast<uint64_t>(input.dtype));
    for (const auto& output : subgraph.outputBuffers)
    {
        hashCombine(hash, static_cast<uint64_t>(output.dtype));
        hashCombine(hash, output.size != subgraph.elementCount);
    }

    for (const auto& op : subgraph.ops)
    {
        hashCombine(hash, static_cast<uint64_t>(op.type));
        hashCombine(hash, static_cast<uint64_t>(op.dtype));
        hashCombine(hash, static_cast<uint64_t>(op.comparison));
        hashCombine(hash, op.outputIndex);
        hashCombine(hash, op.coordinateIndex);
        hashCombine(hash, op.inputCount);
        for (const auto& input : op.operands())
        {
            hashCombine(hash, static_cast<uint64_t>(input.dtype));
            hashCombine(hash, input.index);
            hashCombine(hash, input.scalarOffset);
        }
    }

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::hex << hash;
    return oss.str();
}

aixDeviceMetalKernelGen::aixDeviceMetalKernelGen(MTL::Device* device, MetalComputeEncoder& encoder)
    : m_device(device), m_encoder(encoder)
{
}

aixDeviceMetalKernelGen::~aixDeviceMetalKernelGen()
{
    for (auto& [sig, pso] : m_kernelCache)
    {
        if (pso)
            pso->release();
    }
    m_kernelCache.clear();
}

std::string aixDeviceMetalKernelGen::computeSignature(const aix::fuse::FusedSubgraphDescriptor& subgraph)
{
    std::string sig;
    for (size_t i = 0; i < subgraph.ops.size(); ++i)
    {
        if (i > 0)
            sig += "_";
        sig += opTypeName(subgraph.ops[i].type);
    }
    sig += "_" + dtypeSuffix(subgraph.ops.back().dtype);
    sig += subgraph.allContiguous ? "_contig" : "_strided";
    sig += "_i" + std::to_string(subgraph.inputBuffers.size());
    sig += "_o" + std::to_string(subgraph.outputBuffers.size());
    sig += "_h" + subgraphSignatureHash(subgraph);
    return sig;
}

static bool validBindings(const fuse::FusedSubgraphDescriptor& subgraph)
{
    const size_t buffers = subgraph.inputBuffers.size();
    size_t regCount = 0;
    using Coordinate = fuse::FusedSubgraphDescriptor::Coordinate;
    static_assert(sizeof(Coordinate) == 16);
    if (subgraph.ops.empty() || !subgraph.elementCount || subgraph.scalarData.size() > 4096 ||
        subgraph.coordinates.size() > 4096 / sizeof(Coordinate) ||
        (!subgraph.coordinates.empty() && subgraph.elementCount > UINT32_MAX))
        return false;
    for (const auto& op : subgraph.ops)
    {
        if (op.inputCount > op.inputs.size() || op.dtype == DataType::kFloat64)
            return false;
        if (op.type == fuse::OpType::Iota)
        {
            if (op.inputCount || op.dtype != DataType::kInt64 || op.coordinateIndex >= subgraph.coordinates.size())
                return false;
            const auto& coord = subgraph.coordinates[op.coordinateIndex];
            if (!coord.divisor || !coord.extent || coord.start > INT64_MAX - (coord.extent - 1))
                return false;
        }
        for (const auto& input : op.operands())
        {
            if (input.dtype == DataType::kFloat64 || static_cast<size_t>(input.dtype) >= DataTypeCount)
                return false;
            if (input.scalarOffset != SIZE_MAX)
            {
                const size_t size = Device::dataTypeSize(input.dtype);
                if (input.index != SIZE_MAX || input.scalarOffset % size ||
                    input.scalarOffset > subgraph.scalarData.size() ||
                    size > subgraph.scalarData.size() - input.scalarOffset)
                    return false;
            }
            else if (input.index >= buffers + regCount)
                return false;
            else if (input.dtype != (input.index < buffers ? subgraph.inputBuffers[input.index].dtype
                                                           : subgraph.ops[input.index - buffers].dtype))
                return false;
        }
        if (op.outputIndex != SIZE_MAX && (op.outputIndex >= subgraph.outputBuffers.size() ||
                                           subgraph.outputBuffers[op.outputIndex].dtype != op.dtype))
            return false;
        ++regCount;
    }
    return true;
}

static const char* comparisonOperator(CompareOp op)
{
    switch (op)
    {
        case CompareOp::kEqual:
            return "==";
        case CompareOp::kNotEqual:
            return "!=";
        case CompareOp::kLess:
            return "<";
        case CompareOp::kLessEqual:
            return "<=";
        case CompareOp::kGreater:
            return ">";
        case CompareOp::kGreaterEqual:
            return ">=";
    }
    throw std::invalid_argument("Invalid comparison operator.");
}

std::string aixDeviceMetalKernelGen::generateShaderSource(const aix::fuse::FusedSubgraphDescriptor& subgraph)
{
    const bool isContiguous = subgraph.allContiguous;
    const bool vector = useVectors(subgraph);
    const auto typeName = vector ? metalVectorTypeName : metalScalarTypeName;
    const char* floatType = typeName(DataType::kFloat32);
    const size_t totalBufferCount = subgraph.inputBuffers.size() + subgraph.outputBuffers.size();
    const bool hasRuntimeScalars = !subgraph.scalarData.empty();
    const size_t scalarBufferSlot = totalBufferCount + (isContiguous ? 0 : totalBufferCount);

    auto inputSlot = [](size_t inputIndex) -> size_t { return inputIndex; };
    auto outputSlot = [&](size_t outputIndex) -> size_t { return subgraph.inputBuffers.size() + outputIndex; };

    auto maskValue = [vector](const std::string& predicate)
    { return vector ? "select(uchar4(0), uchar4(1), " + predicate + ")" : "uchar(" + predicate + ")"; };
    auto resolveInput = [&](const fuse::FusedSubgraphDescriptor::Input& input, bool condition = false) -> std::string
    {
        std::string value;
        if (input.scalarOffset != SIZE_MAX)
        {
            std::string scalarRef = "reinterpret_cast<constant " + std::string(metalScalarTypeName(input.dtype)) +
                                    "*>(scalars + " + std::to_string(input.scalarOffset) + ")[0]";
            value = wrapScalarForDtype(scalarRef, input.dtype, vector);
        }
        else if (input.index < subgraph.inputBuffers.size())
        {
            const auto slot = std::to_string(inputSlot(input.index));
            value = "buf" + slot + (isContiguous ? "[gid]" : "[physicalIndex(gid, layout" + slot + ")]");
        }
        else
        {
            const size_t reg = input.index - subgraph.inputBuffers.size();
            value = "v" + std::to_string(reg);
            if (subgraph.ops[reg].type == fuse::OpType::Compare)
                return condition ? value : maskValue(value);
        }
        return condition ? "(" + value + " != " + typeName(DataType::kUInt8) + "(0))" : value;
    };

    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << "#include <metal_stdlib>\nusing namespace metal;\n\n";

    if (!isContiguous)
    {
        ss << physicalIndexHelpers() << "\n";
    }
    if (!subgraph.coordinates.empty())
        ss << "struct Coordinate { long start; uint divisor; uint extent; };\n";

    std::string sig = computeSignature(subgraph);
    ss << "kernel void fused_" << sig << "(\n";

    for (size_t i = 0; i < subgraph.inputBuffers.size(); ++i)
    {
        auto slot = inputSlot(i);
        ss << "    const device " << typeName(subgraph.inputBuffers[i].dtype) << "* buf" << slot << " [[buffer(" << slot
           << ")]],\n";
    }
    for (size_t i = 0; i < subgraph.outputBuffers.size(); ++i)
    {
        auto slot = outputSlot(i);
        ss << "    device " << typeName(subgraph.outputBuffers[i].dtype) << "* buf" << slot << " [[buffer(" << slot
           << ")]],\n";
    }

    if (!isContiguous)
    {
        for (size_t i = 0; i < totalBufferCount; ++i)
        {
            ss << "    const constant size_t* layout" << i << " [[buffer(" << (i + totalBufferCount) << ")]],\n";
        }
    }

    if (hasRuntimeScalars)
    {
        ss << "    constant uchar* scalars [[buffer(" << scalarBufferSlot << ")]],\n";
    }
    if (!subgraph.coordinates.empty())
        ss << "    constant Coordinate* coords [[buffer(" << scalarBufferSlot + hasRuntimeScalars << ")]],\n";

    ss << "    uint gid [[thread_position_in_grid]]) {\n";
    if (!subgraph.coordinates.empty())
        ss << (vector ? "    uint4 lane = gid * 4u + uint4(0, 1, 2, 3);\n" : "    uint lane = gid;\n");

    int regCount = 0;
    for (const auto& op : subgraph.ops)
    {
        const auto resultVar = "v" + std::to_string(regCount);
        const bool compare = op.type == fuse::OpType::Compare;
        const auto type = compare ? (vector ? "bool4" : "bool") : typeName(op.dtype);
        const bool promote = op.dtype != DataType::kFloat32 && isTranscendentalOp(op.type);
        std::array<std::string, 3> args;
        for (size_t i = 0; i < op.inputCount; ++i)
        {
            args[i] = resolveInput(op.inputs[i], i == 0 && op.type == fuse::OpType::Where);
            if (promote)
                args[i] = std::string(floatType) + "(" + args[i] + ")";
        }

        ss << "    " << type << " " << resultVar << " = ";
        if (promote)
            ss << type << "(";
        switch (op.type)
        {
            case fuse::OpType::Iota:
            {
                const auto coord = "coords[" + std::to_string(op.coordinateIndex) + "]";
                ss << coord << ".start + " << type << "((lane / " << coord << ".divisor) % " << coord << ".extent)";
                break;
            }
            case fuse::OpType::Compare:
                ss << args[0] << " " << comparisonOperator(op.comparison) << " " << args[1];
                break;
            case fuse::OpType::Where:
                if (vector)
                    ss << "select(" << args[2] << ", " << args[1] << ", " << args[0] << ")";
                else
                    ss << args[0] << " ? " << args[1] << " : " << args[2];
                break;
            case fuse::OpType::Fill:
            case fuse::OpType::Cast:
                ss << args[0];
                break;
            case fuse::OpType::FillMin:
                ss << wrapScalarForDtype(fillMinLiteral(op.dtype), op.dtype, vector);
                break;
            case fuse::OpType::Negate:
                ss << "-" << args[0];
                break;
            case fuse::OpType::Sqrt:
                ss << "metal::sqrt(" << args[0] << ")";
                break;
            case fuse::OpType::Sin:
                ss << "metal::sin(" << args[0] << ")";
                break;
            case fuse::OpType::Cos:
                ss << "metal::cos(" << args[0] << ")";
                break;
            case fuse::OpType::Tanh:
                ss << "metal::tanh(" << args[0] << ")";
                break;
            case fuse::OpType::Log:
                ss << "metal::log(" << args[0] << ")";
                break;
            case fuse::OpType::Exp:
                ss << "metal::exp(" << args[0] << ")";
                break;
            case fuse::OpType::Add:
                ss << args[0] << " + " << args[1];
                break;
            case fuse::OpType::Sub:
                ss << args[0] << " - " << args[1];
                break;
            case fuse::OpType::Mul:
                ss << args[0] << " * " << args[1];
                break;
            case fuse::OpType::Div:
                ss << args[0] << " / " << args[1];
                break;
            case fuse::OpType::Pow:
                ss << "metal::pow(" << args[0] << ", " << args[1] << ")";
                break;
            default:
                return {};
        }
        ss << (promote ? ");\n" : ";\n");

        if (op.outputIndex != SIZE_MAX)
        {
            const auto slot = std::to_string(outputSlot(op.outputIndex));
            // Write a live broadcast fill or repeating predicate once per source element.
            if (subgraph.outputBuffers[op.outputIndex].size != subgraph.elementCount)
                ss << "    if (gid < layout" << slot << "[2 + 2 * layoutRank(layout" << slot << ")])\n    ";
            ss << "    buf" << slot << (isContiguous ? "[gid]" : "[physicalIndex(gid, layout" + slot + ")]") << " = "
               << (compare ? maskValue(resultVar) : resultVar) << ";\n";
        }

        ++regCount;
    }

    ss << "}\n";
    return ss.str();
}

MTL::ComputePipelineState* aixDeviceMetalKernelGen::getOrCreatePSO(const aix::fuse::FusedSubgraphDescriptor& subgraph)
{
    if (!validBindings(subgraph))
        return nullptr;
    std::string sig = computeSignature(subgraph);

    auto it = m_kernelCache.find(sig);
    if (it != m_kernelCache.end())
    {
        ++m_cacheHits;
        return it->second;
    }

    ++m_cacheMisses;

    std::string source = generateShaderSource(subgraph);
    if (source.empty())
        return nullptr;

    auto compileOptions = MTL::CompileOptions::alloc()->init();
    compileOptions->setOptimizationLevel(MTL::LibraryOptimizationLevelDefault);
    compileOptions->setFastMathEnabled(false);

    NS::Error* error = nullptr;
    auto nsSource = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    auto library = m_device->newLibrary(nsSource, compileOptions, &error);
    compileOptions->release();

    if (!library)
    {
        std::cerr << "DeviceMetalKernelGen: failed to compile fused kernel. ";
        if (error)
            std::cerr << error->localizedDescription()->utf8String();
        std::cerr << "\n";
        return nullptr;
    }

    std::string kernelName = "fused_" + sig;
    auto funcName = NS::String::string(kernelName.c_str(), NS::ASCIIStringEncoding);
    auto function = library->newFunction(funcName);
    library->release();

    if (!function)
    {
        std::cerr << "DeviceMetalKernelGen: failed to find kernel function '" << kernelName << "'\n";
        return nullptr;
    }

    error = nullptr;
    auto pso = m_encoder.createPipeline(m_device, function, &error);
    function->release();

    if (!pso)
    {
        std::cerr << "DeviceMetalKernelGen: failed to create PSO for '" << kernelName << "'. ";
        if (error)
            std::cerr << error->localizedDescription()->utf8String();
        std::cerr << "\n";
        return nullptr;
    }

    m_kernelCache[sig] = pso;
    return pso;
}

void bindElementwiseLayout(MetalComputeEncoder& encoder, const DeviceTensorParams& params, size_t slot)
{
    // Both kernel paths index by flat lane. Generated stores also use the trailing logical count.
    if (!params.isContiguous && params.shape.size() != params.strides.size())
        throw std::invalid_argument("Elementwise shape and strides must have the same rank.");
    const bool singleAxis = !params.shape.empty() && params.shape.back() == params.size;
    if (params.isContiguous || singleAxis ||
        std::all_of(params.strides.begin(), params.strides.end(), [](size_t stride) { return stride == 0; }))
    {
        const size_t stride = params.isContiguous ? 1 : (singleAxis ? params.strides.back() : 0);
        const size_t flat[]{params.offset, 1, params.size, stride, params.size};
        encoder.setBytes(flat, sizeof(flat), slot);
        return;
    }

    // Singleton axes contribute no offset. Removing them keeps every nonempty, representable
    // tensor within Metal's 4 KiB inline limit, even when the original rank exceeds 255.
    const auto& shape = params.shape;
    const size_t rank = shape.size() - std::count(shape.begin(), shape.end(), 1);
    if (rank > (4096 / sizeof(size_t) - 3) / 2)
        throw std::invalid_argument("Elementwise layout exceeds Metal's inline constant limit.");
    std::vector<size_t> layout(3 + 2 * rank);
    layout[0] = params.offset;
    layout[1] = rank;
    size_t axis = 0;
    for (size_t i = 0; i < shape.size(); ++i)
    {
        if (shape[i] == 1)
            continue;
        layout[2 + axis] = shape[i];
        layout[2 + rank + axis] = params.strides[i];
        ++axis;
    }
    layout.back() = params.size;
    encoder.setBytes(layout.data(), layout.size() * sizeof(size_t), slot);
}

void aixDeviceMetalKernelGen::encodeFusedDispatch(MetalComputeEncoder* encoder, MTL::ComputePipelineState* pso,
                                                  const aix::fuse::FusedSubgraphDescriptor& subgraph,
                                                  const std::unordered_map<const void*, MTL::Buffer*>& allocMap)
{
    encoder->setComputePipelineState(pso);

    const size_t totalBufferCount = subgraph.inputBuffers.size() + subgraph.outputBuffers.size();

    for (size_t i = 0; i < subgraph.inputBuffers.size(); ++i)
    {
        auto allocIt = allocMap.find(subgraph.inputBuffers[i].data);
        if (allocIt != allocMap.end())
        {
            encoder->setBuffer(allocIt->second, 0, i);
        }
    }
    for (size_t i = 0; i < subgraph.outputBuffers.size(); ++i)
    {
        auto allocIt = allocMap.find(subgraph.outputBuffers[i].data);
        if (allocIt != allocMap.end())
        {
            encoder->setBuffer(allocIt->second, 0, subgraph.inputBuffers.size() + i);
        }
    }

    if (!subgraph.allContiguous)
    {
        size_t slot = totalBufferCount;
        for (size_t i = 0; i < subgraph.inputBuffers.size(); ++i)
            bindElementwiseLayout(*encoder, subgraph.inputBuffers[i], slot++);
        for (size_t i = 0; i < subgraph.outputBuffers.size(); ++i)
            bindElementwiseLayout(*encoder, subgraph.outputBuffers[i], slot++);
    }

    if (!subgraph.scalarData.empty())
    {
        encoder->setBytes(subgraph.scalarData.data(), static_cast<NS::UInteger>(subgraph.scalarData.size()),
                          totalBufferCount + (subgraph.allContiguous ? 0 : totalBufferCount));
    }
    if (!subgraph.coordinates.empty())
    {
        const auto slot = totalBufferCount * (subgraph.allContiguous ? 1 : 2) + !subgraph.scalarData.empty();
        encoder->setBytes(subgraph.coordinates.data(), subgraph.coordinates.size() * sizeof(subgraph.coordinates[0]),
                          slot);
    }

    NS::UInteger gridSize = useVectors(subgraph) ? subgraph.elementCount / 4 : subgraph.elementCount;
    NS::UInteger tgSize = std::min(gridSize, pso->maxTotalThreadsPerThreadgroup());

    encoder->dispatchThreads({gridSize, 1, 1}, {tgSize, 1, 1});
}

} // namespace aix::metal
