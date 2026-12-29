#include "pipeline/pipeline_key.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace phosphor::pipe {

// Canonical format (STABLE: changing it invalidates every harvested key):
//   <kind>|<function0>|<function1>|<constants>|<outputs>[|icb][|linked=<n>:<name>...][|ib<N>]
//   kind       "R" (render), "C" (compute) or "T" (tile); a mesh pipeline adds its third function and its limits:
//   M|<object>|<mesh>|<fragment>|<constants>|<outputs>|mesh=<ot>,<mt>,<payload>,<groups>[|icb][|linked=<n>:<name>...][|ib<N>]
//   constants  comma separated "c<index>:<t>=<value>" in declaration order,
//              t = b (bool, 0/1) | u (uint, decimal) | i (int, signed decimal)
//                | f (float, "0x" + 8 hex digits of the bit pattern)
//   outputs    comma separated, only used attachments:
//              "o<i>=unspecialized" or "o<i>=<rg::formatName>/<none|over|tmap>/<mask hex>"
//   linked     per linked function, in order: the length of its name and the name
//   ib         the explicit imageblock sample length
// A bracketed suffix is written only when its field is set: the keys of the pipelines without it, and the committed harvest, do not depend on it.
std::string canonicalString(const PipelineDesc& desc) {
    std::string s;
    s.reserve(96);
    const bool mesh = desc.kind == PipelineKind::Mesh;
    s += desc.kind == PipelineKind::Compute ? 'C' : (mesh ? 'M' : desc.kind == PipelineKind::Tile ? 'T' : 'R');
    s += '|';
    s += desc.functions[0];
    s += '|';
    s += desc.functions[1];
    s += '|';
    if (mesh) {
        s += desc.functions[2];
        s += '|';
    }

    char buf[32];
    for (u32 i = 0; i < desc.constantCount; ++i) {
        const FunctionConstant& c = desc.constants[i];
        if (i) s += ',';
        s += 'c';
        s += std::to_string(c.index);
        s += ':';
        switch (c.type) {
            case ConstantType::Bool:
                s += "b=";
                s += c.bits ? '1' : '0';
                break;
            case ConstantType::UInt:
                s += "u=";
                s += std::to_string(c.bits);
                break;
            case ConstantType::Int:
                s += "i=";
                s += std::to_string(static_cast<int32_t>(c.bits));
                break;
            case ConstantType::Float:
                std::snprintf(buf, sizeof(buf), "f=0x%08x", static_cast<unsigned>(c.bits));
                s += buf;
                break;
        }
    }
    s += '|';

    bool first = true;
    for (u32 i = 0; i < desc.colorCount && i < MAX_COLOR_ATTACHMENTS; ++i) {
        const ColorOutput& o = desc.color[i];
        if (!o.used()) continue;
        if (!first) s += ',';
        first = false;
        s += 'o';
        s += std::to_string(i);
        s += '=';
        if (o.unspecialized) {
            s += "unspecialized";
        } else {
            s += rg::formatName(o.format);
            s += '/';
            s += o.blend == ColorOutput::Blend::AlphaOver ? "over" : o.blend == ColorOutput::Blend::TransmittanceMap ? "tmap" : "none";
            s += '/';
            std::snprintf(buf, sizeof(buf), "%X", static_cast<unsigned>(o.writeMask & 0xF));
            s += buf;
        }
    }
    if (mesh) {
        std::snprintf(buf, sizeof(buf), "|mesh=%u,%u,%u,%u", desc.mesh.objectThreads, desc.mesh.meshThreads,
                      desc.mesh.payloadBytes, desc.mesh.meshGroups);
        s += buf;
    }
    if (desc.indirectCommandBuffers) s += "|icb";
    if (!desc.linkedFunctions.empty()) {
        s += "|linked=";
        for (const auto& name : desc.linkedFunctions)
            s += std::to_string(name.size()) + ":" + name;
    }
    if (desc.imageblockSampleLength != 0) s += "|ib" + std::to_string(desc.imageblockSampleLength);
    return s;
}

u64 hashBytes(const void* data, size_t size) {
    // FNV-1a 64, then a splitmix64 finalizer.
    u64 h = 0xcbf29ce484222325ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

PipelineKey pipelineKey(const PipelineDesc& desc) {
    const std::string s = canonicalString(desc);
    return hashBytes(s.data(), s.size());
}

} // namespace phosphor::pipe
