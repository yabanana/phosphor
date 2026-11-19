#include "f16_common.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <unistd.h>

namespace f16 {

namespace {

std::filesystem::path shaderBase() {
    const char* env = std::getenv("SOC_SHADER_DIR");
    return env ? env : SOC_SHADER_DIR;
}

void expand(const std::filesystem::path& file, std::set<std::string>& seen, std::string& out) {
    std::ifstream in(file);
    if (!in) throw soc::BenchError("cannot read " + file.string());
    std::string line;
    while (std::getline(in, line)) {
        const size_t i = line.find_first_not_of(" \t");
        if (i != std::string::npos && line.compare(i, 8, "#include") == 0) {
            const size_t q0 = line.find('"', i);
            if (q0 != std::string::npos) {
                const size_t q1 = line.find('"', q0 + 1);
                const std::string rel = line.substr(q0 + 1, q1 - q0 - 1);
                std::filesystem::path p = std::filesystem::path(F16_SHADER_DIR) / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(SOC_SOURCE_DIR) / "src" / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(SOC_SOURCE_DIR) / "shaders" / rel;
                if (!std::filesystem::exists(p)) p = std::filesystem::path(F16_GENERATED_DIR) / rel;
                if (seen.insert(p.string()).second) {
                    out += "// ---- begin " + rel + "\n";
                    expand(p, seen, out);
                    out += "// ---- end " + rel + "\n";
                }
                continue;
            }
        }
        if (i != std::string::npos && line.compare(i, 12, "#pragma once") == 0) continue;
        out += line;
        out += '\n';
    }
}

} // namespace

std::string errorText(NS::Error* e) {
    return e && e->localizedDescription() ? e->localizedDescription()->utf8String() : "unknown error";
}

MTL::Library* f16Library(soc::Context& ctx, const std::string& file, bool fastMath, const std::string& prelude) {
    std::set<std::string> seen;
    std::string src = prelude;
    expand(std::filesystem::path(F16_SHADER_DIR) / file, seen, src);
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / ("f16_" + std::to_string(getpid()) + "_" +
                                                    std::to_string(std::hash<std::string>{}(prelude)) + "_" + file);
    {
        std::ofstream o(tmp);
        o << src;
    }
    return ctx.library(std::filesystem::relative(tmp, shaderBase()).string(), fastMath);
}

MTL::Library* f16LibraryTry(soc::Context& ctx, const std::string& file, std::string* error, bool fastMath,
                            const std::string& prelude) {
    try {
        error->clear();
        return f16Library(ctx, file, fastMath, prelude);
    } catch (const soc::BenchError& e) {
        *error = e.what();
        return nullptr;
    }
}

void readbackTexture(soc::Context& ctx, MTL::Texture* tex, MTL::Buffer* dst, u32 width, u32 height, u32 bytesPerPixel) {
    MTL4::CommandBuffer* cmd = ctx.beginCommands();
    MTL4::ComputeCommandEncoder* ce = cmd->computeCommandEncoder();
    ce->barrierAfterQueueStages(MTL::StageFragment, MTL::StageBlit, MTL4::VisibilityOptionDevice);
    ce->copyFromTexture(tex, 0, 0, MTL::Origin::Make(0, 0, 0), MTL::Size::Make(width, height, 1), dst, 0,
                        size_t(width) * bytesPerPixel, size_t(width) * height * bytesPerPixel);
    ce->endEncoding();
    ctx.submit();
}

float halfToFloat(uint16_t h) {
    const u32 s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    u32 bits;
    if (e == 0) {
        if (m == 0) {
            bits = s << 31;
        } else { // subnormal
            u32 ee = 127 - 15 + 1;
            u32 mm = m;
            while (!(mm & 1024u)) {
                mm <<= 1;
                --ee;
            }
            mm &= 1023u;
            bits = (s << 31) | (ee << 23) | (mm << 13);
        }
    } else if (e == 31) {
        bits = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        bits = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Derived from F16-S1 (bench/f16_spike/s1_capacity.cpp, M5 Max, macOS 27.2):
//   * the per-sample storage the driver reserves (MTLRenderPipelineState.imageblockSampleLength, the same value the
//     pass descriptor must carry) is  explicitBytes + roundUp(sum of the colour attachments' bytes per pixel, 8);
//     the depth attachment does not count (D = C in every case) and neither does the tile size;
//   * a pass runs only if that sample length is <= 64 B AND tileWidth * tileHeight * sampleLength <= 32768 (the 32 KB
//     tile memory, MTLDevice.maxThreadgroupMemoryLength).  At 32x16 both limits coincide (512 * 64 = 32768); at 32x32
//     the memory limit binds (sample <= 32), at 16x16 the per-sample limit binds (sample <= 64);
//   * otherwise nothing of the pass executes (kernel, fragment and resolve are all dropped) and no error is reported.
bool imageblockFits(u32 tileWidth, u32 tileHeight, u32 explicitBytes, const u32* colourBytes, u32 colourCount,
                    bool /*hasDepth: measured to cost nothing*/) {
    u32 colourSum = 0;
    for (u32 i = 0; i < colourCount; ++i) colourSum += colourBytes[i];
    const u32 sample = explicitBytes + ((colourSum + 7u) & ~7u);
    return sample <= 64u && tileWidth * tileHeight * sample <= 32768u;
}

} // namespace f16
