#pragma once

// F16-S2 / F16-S3 shared host helpers (header-only; a MEASUREMENT TOOL, not engine code).
// Same rules as bench/soc/harness.h: GPU objects only through soc::Context, output only through ctx.log().

#include "harness.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace f16s23 {

using soc::u16;
using soc::u32;
using soc::u64;
using soc::u8;

// Layout shared with shaders/s23_mlab.h (PlaneParams): 80 bytes, one slot per 256 bytes.
struct PlaneParams {
    float a, b, d, alpha;
    float cr, cg, cb, pad0;
    u32 iters, flags, plane, pad1;
    float x0, y0, x1, y1;
    float vw, vh, pad2, pad3;
};
static_assert(sizeof(PlaneParams) == 80);
constexpr size_t kSlot = 256;

// ---- layer formats ---------------------------------------------------------------------------------------------
struct FmtCfg {
    std::string name;   // "F1K4"
    std::string define; // "MLAB_F1"
    std::string sfx;    // "k4" (function name suffix)
    int family = 1;     // 1 h4f, 2 packed, 3 h4h
    int K = 0;
    u32 tw = 16, th = 16; // tile size used by the pass
    int bytesPerLayer = 0;
};

// ---- shader source: includes expanded from bench/f16_spike/shaders, plus #define prefix lines --------------------
inline std::filesystem::path shaderBase() {
    const char* env = std::getenv("SOC_SHADER_DIR");
    return env ? env : SOC_SHADER_DIR;
}

inline void expandInto(const std::filesystem::path& file, std::set<std::string>& seen, std::string& out) {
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
                const std::filesystem::path p = std::filesystem::path(F16_SHADER_DIR) / rel;
                if (seen.insert(p.string()).second) expandInto(p, seen, out);
                continue;
            }
        }
        if (i != std::string::npos && line.compare(i, 12, "#pragma once") == 0) continue;
        out += line;
        out += '\n';
    }
}

/// Library of bench/f16_spike/shaders/<file> with `defines` ("MLAB_F1", "MLAB_NO_ROG") prepended.  Throws BenchError
/// with the compiler text on a compile error.
inline MTL::Library* loadLib(soc::Context& ctx, const std::string& file, const std::vector<std::string>& defines,
                             bool fastMath) {
    std::string src, tag;
    for (const std::string& d : defines) {
        src += "#define " + d + " 1\n";
        tag += "_" + d;
    }
    std::set<std::string> seen;
    expandInto(std::filesystem::path(F16_SHADER_DIR) / file, seen, src);
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / ("f16s23_" + std::to_string(getpid()) + tag + "_" + file);
    {
        std::ofstream o(tmp);
        o << src;
    }
    return ctx.library(std::filesystem::relative(tmp, shaderBase()).string(), fastMath);
}

// ---- pipelines ----------------------------------------------------------------------------------------------------
inline std::string errText(NS::Error* e) {
    return e && e->localizedDescription() ? e->localizedDescription()->utf8String() : "unknown error";
}

struct Pso {
    MTL::RenderPipelineState* p = nullptr;
    std::string err;
    [[nodiscard]] u32 sampleLength() const { return p ? u32(p->imageblockSampleLength()) : 0; }
};

struct DrawPsoDesc {
    std::string vs, fs;
    MTL::PixelFormat color = MTL::PixelFormatRGBA16Float;
    bool colorWrite = true;
    bool blend = false; // premultiplied alpha, One / OneMinusSrcAlpha
};

inline Pso makeDraw(soc::Context& ctx, MTL::Library* lib, const DrawPsoDesc& dd) {
    Pso r;
    MTL4::RenderPipelineDescriptor* d = MTL4::RenderPipelineDescriptor::alloc()->init();
    d->setVertexFunctionDescriptor(ctx.function(lib, dd.vs));
    d->setFragmentFunctionDescriptor(ctx.function(lib, dd.fs));
    auto* ca = d->colorAttachments()->object(0);
    ca->setPixelFormat(dd.color);
    if (!dd.colorWrite) ca->setWriteMask(MTL::ColorWriteMaskNone);
    if (dd.blend) {
        ca->setBlendingState(MTL4::BlendStateEnabled);
        ca->setSourceRGBBlendFactor(MTL::BlendFactorOne);
        ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
        ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
    }
    NS::Error* err = nullptr;
    r.p = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
    d->release();
    if (r.p)
        ctx.keep(r.p);
    else
        r.err = errText(err);
    return r;
}

inline Pso makeTile(soc::Context& ctx, MTL::Library* lib, const std::string& fn, MTL::PixelFormat color) {
    Pso r;
    MTL4::TileRenderPipelineDescriptor* d = MTL4::TileRenderPipelineDescriptor::alloc()->init();
    d->setTileFunctionDescriptor(ctx.function(lib, fn));
    d->colorAttachments()->object(0)->setPixelFormat(color);
    d->setThreadgroupSizeMatchesTileSize(true);
    NS::Error* err = nullptr;
    r.p = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
    d->release();
    if (r.p)
        ctx.keep(r.p);
    else
        r.err = errText(err);
    return r;
}

inline MTL::DepthStencilState* makeDepthState(soc::Context& ctx, MTL::CompareFunction cmp, bool write) {
    MTL::DepthStencilDescriptor* dd = MTL::DepthStencilDescriptor::alloc()->init();
    dd->setDepthCompareFunction(cmp);
    dd->setDepthWriteEnabled(write);
    MTL::DepthStencilState* s = ctx.device()->newDepthStencilState(dd);
    dd->release();
    ctx.keep(s);
    return s;
}

// ---- numbers ----------------------------------------------------------------------------------------------------------
inline double h2d(u16 bits) { return double(std::bit_cast<_Float16>(bits)); }
inline u16 f2h(float v) { return std::bit_cast<u16>(_Float16(v)); }

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {
        for (int i = 0; i < 4; ++i) soc::xorshift64(s);
    }
    double u() { return double(soc::xorshift64(s) >> 11) * (1.0 / 9007199254740992.0); } // [0, 1)
    double range(double lo, double hi) { return lo + (hi - lo) * u(); }
    u32 below(u32 n) { return u32(u() * n) % n; }
};

} // namespace f16s23
