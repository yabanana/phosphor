// F16-S1: explicit imageblock capacity next to the real attachments, used from FRAGMENT functions.
// Serves decision ticket .scratch/f16/decisions/01 (tile layer budget) and the a-priori check
// imageblockFits() in f16_common.h.
//
// B-15 measured the explicit imageblock of a tile KERNEL with one RGBA8 attachment (24 B/pixel at
// 32x32, 56 B/pixel at 32x16 and 16x16; above the limit the pipeline is created, the pass completes
// without error, and the kernel does not run).  F16 uses the explicit imageblock from FRAGMENT
// functions in a pass with the real attachments.  For every tile size {32x32, 32x16, 16x16} and
// attachment set (A RGBA16F; B RGBA32F; C RGBA32F + R8; D = C + Depth32F, GreaterEqual, no write;
// E RGBA16F + RGBA32F; EA = E with the explicit imageblock aliased onto colour(1)) and explicit size
// 8..64 B in steps of 4 the sequence of shaders/s1_capacity.metal runs in ONE render pass:
//   tile kernel (init) -> fragment (check + update) -> fragment (resolve into the attachments).
// Every stage leaves a device-memory mark per pixel (so a stage that did not run is visible), the
// resolve exports a checksum to the attachments, the CPU verifies every pixel.  Sizes are run in
// increasing order up to 64 B; "max" = the largest size that runs correctly with every smaller one
// also correct (monotonicity is checked).
//
// imageblockFits (f16_common.cpp) is the derived predicate; it is evaluated on every executed case and
// the mismatches are counted (must be 0).  Negative control: the first refused size of every (set, tile)
// must show the failure on the GPU (sentinel marks still 0xCD...) and be refused by the predicate.
// Under MTL_DEBUG_LAYER oversize passes (tile memory above the device limit or sample above 64 B) are
// skipped exactly as in B-15 (the layer aborts the process).

#include "f16_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

namespace soc {
namespace {

using f16::errorText;

constexpr u32 kDim = 2048;
constexpr u32 kMinWords = 2, kMaxWords = 16; // 8 .. 64 bytes

struct Tile {
    u32 w, h;
};
const Tile kTiles[] = {{32, 32}, {32, 16}, {16, 16}};

struct SetDef {
    const char* name;
    const char* what;
    std::vector<MTL::PixelFormat> colour;
    bool depth;
    bool alias;
    bool unorm = false; // resolve exports the checksum bytes as unorm (8-bit attachments)
};

u32 formatBytes(MTL::PixelFormat f) {
    switch (f) {
    case MTL::PixelFormatRGBA16Float: return 8;
    case MTL::PixelFormatRGBA32Float: return 16;
    case MTL::PixelFormatR8Unorm: return 1;
    case MTL::PixelFormatRGBA8Unorm: return 4;
    default: return 0;
    }
}

struct Params {
    u32 width, zero, pad0, pad1;
};

enum class Result { Runs, SilentFail, CreateError, GpuError, Skipped };

struct Case {
    Result result = Result::CreateError;
    std::string detail;
    u64 sampleLength[3] = {0, 0, 0}; // kernel, update, resolve pipelines
    u64 memLength[3]    = {0, 0, 0};
    u64 maxThreads      = 0;
    u64 passValue       = 0;
    // stage statistics (out of checked)
    u64 total = 0, kernelRan = 0, fragRan = 0, fragMatched = 0, resolveRan = 0, colour0Ok = 0, colour1Ok = 0;
    u64 colourChecked = 0;
};

struct Pipes {
    MTL::RenderPipelineState* init = nullptr;
    MTL::RenderPipelineState* upd  = nullptr;
    MTL::RenderPipelineState* res  = nullptr;
    std::string error;
};

struct Rig {
    MTL::Buffer* marks = nullptr; // 3 planes of kDim*kDim u32
    MTL::Buffer* params = nullptr;
    std::map<int, MTL::Texture*> colourTex; // by format
    std::map<int, MTL::Buffer*> readback;   // by attachment index
    MTL::Texture* depthTex = nullptr;
    MTL::DepthStencilState* depthState = nullptr;
};

MTL::Texture* colourTexture(Context& ctx, Rig& r, MTL::PixelFormat f, u32 slot) {
    const int key = int(f) + int(slot) * 100000; // one texture per attachment slot (the layer rejects aliased attachments)
    auto it = r.colourTex.find(key);
    if (it != r.colourTex.end()) return it->second;
    MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(f, kDim, kDim, false);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    return r.colourTex[key] = ctx.texture(td);
}

MTL::Buffer* readbackBuffer(Context& ctx, Rig& r, int key, u32 bpp) {
    auto it = r.readback.find(key);
    if (it != r.readback.end()) return it->second;
    return r.readback[key] = ctx.buffer(size_t(kDim) * kDim * bpp);
}

Pipes makePipes(Context& ctx, MTL::Library* lib, const SetDef& set, const std::string& k) {
    Pipes p;
    const std::string resName =
        std::string(set.unorm ? (set.colour.size() >= 2 ? "s1_resU2_" : "s1_resU1_") : (set.colour.size() >= 2 && !set.alias ? "s1_res2_" : "s1_res1_")) + k;
    NS::Error* err = nullptr;
    {
        MTL4::TileRenderPipelineDescriptor* d = MTL4::TileRenderPipelineDescriptor::alloc()->init();
        d->setTileFunctionDescriptor(ctx.function(lib, "s1_init_" + k));
        for (u32 i = 0; i < set.colour.size(); ++i) d->colorAttachments()->object(i)->setPixelFormat(set.colour[i]);
        d->setThreadgroupSizeMatchesTileSize(true);
        p.init = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
        d->release();
        if (!p.init) {
            p.error = "tile kernel s1_init_" + k + ": " + errorText(err);
            return p;
        }
        ctx.keep(p.init);
    }
    for (int which = 0; which < 2; ++which) {
        MTL4::RenderPipelineDescriptor* d = MTL4::RenderPipelineDescriptor::alloc()->init();
        d->setVertexFunctionDescriptor(ctx.function(lib, "s1_vs"));
        d->setFragmentFunctionDescriptor(ctx.function(lib, which == 0 ? "s1_upd_" + k : resName));
        for (u32 i = 0; i < set.colour.size(); ++i) {
            auto* c = d->colorAttachments()->object(i);
            c->setPixelFormat(set.colour[i]);
            // the update function writes no colour: keep the attachments untouched
            c->setWriteMask(which == 0 ? MTL::ColorWriteMaskNone : MTL::ColorWriteMaskAll);
        }
        err = nullptr;
        MTL::RenderPipelineState* pso = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
        d->release();
        if (!pso) {
            p.error = std::string(which == 0 ? "fragment s1_upd_" + k : "fragment " + resName) + ": " + errorText(err);
            return p;
        }
        ctx.keep(pso);
        (which == 0 ? p.upd : p.res) = pso;
    }
    return p;
}

void encodePass(Context& ctx, Rig& r, MTL4::CommandBuffer* cmd, const Pipes& p, const SetDef& set, const Tile& tile,
                u64 passValue) {
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    for (u32 i = 0; i < set.colour.size(); ++i) {
        auto* c = pd->colorAttachments()->object(i);
        c->setTexture(colourTexture(ctx, r, set.colour[i], i));
        c->setLoadAction(MTL::LoadActionClear);
        c->setStoreAction(MTL::StoreActionStore);
        c->setClearColor(MTL::ClearColor::Make(-1, -1, -1, -1));
    }
    if (set.depth) {
        auto* d = MTL::RenderPassDepthAttachmentDescriptor::alloc()->init();
        d->setTexture(r.depthTex);
        d->setLoadAction(MTL::LoadActionClear);
        d->setStoreAction(MTL::StoreActionDontCare);
        d->setClearDepth(0.0);
        pd->setDepthAttachment(d);
        d->release();
    }
    pd->setTileWidth(tile.w);
    pd->setTileHeight(tile.h);
    pd->setImageblockSampleLength(passValue);
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    ctx.table()->setAddress(r.marks->gpuAddress(), 0);
    ctx.table()->setAddress(r.params->gpuAddress(), 1);
    re->setArgumentTable(ctx.table(), MTL::RenderStageTile | MTL::RenderStageVertex | MTL::RenderStageFragment);
    // 1. tile kernel
    re->setRenderPipelineState(p.init);
    re->dispatchThreadsPerTile(MTL::Size::Make(tile.w, tile.h, 1));
    if (set.depth) re->setDepthStencilState(r.depthState);
    // 2. check + update, 3. resolve (full-screen triangle each)
    re->setRenderPipelineState(p.upd);
    re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    re->setRenderPipelineState(p.res);
    re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    re->endEncoding();
}

// Expected checksum of pixel (px, py) for an imageblock of `words` words.
u32 expectedChecksum(u32 px, u32 py, u32 words) {
    u32 c = 0;
    for (u32 j = 0; j < words; ++j) c = c * 31u + (f16::hash32(px, py, j) * 3u + j + 1u);
    return c;
}

std::string pct(u64 n, u64 total) {
    char b[64];
    std::snprintf(b, sizeof b, "%llu/%llu", static_cast<unsigned long long>(n), static_cast<unsigned long long>(total));
    return b;
}

Case runCase(Context& ctx, Rig& r, const Pipes& pipes, const SetDef& set, const Tile& tile, u32 words) {
    Case c;
    MTL::RenderPipelineState* ps[3] = {pipes.init, pipes.upd, pipes.res};
    const MTL::Size tsz = MTL::Size::Make(tile.w, tile.h, 1);
    u64 passValue = 0, maxMem = 0;
    for (int i = 0; i < 3; ++i) {
        c.sampleLength[i] = ps[i]->imageblockSampleLength();
        c.memLength[i]    = ps[i]->imageblockMemoryLength(tsz);
        passValue         = std::max(passValue, c.sampleLength[i]);
        maxMem            = std::max(maxMem, c.memLength[i]);
    }
    c.passValue  = passValue;
    c.maxThreads = pipes.init->maxTotalThreadsPerThreadgroup();
    // Same guard as B-15: the validation layer ABORTS on passes above the tile-memory limits.
    if (std::getenv("MTL_DEBUG_LAYER") && (maxMem > ctx.device()->maxThreadgroupMemoryLength() || passValue > 64)) {
        c.result = Result::Skipped;
        c.detail = "not executed under the validation layer (tile memory " + std::to_string(maxMem) + " B / sample " +
                   std::to_string(passValue) + " B above its limits: the layer aborts)";
        return c;
    }
    const Params prm{kDim, 0, 0, 0};
    std::memcpy(r.params->contents(), &prm, sizeof prm);
    std::memset(r.marks->contents(), 0xCD, r.marks->length());
    const u32 nColour = static_cast<u32>(set.colour.size());
    try {
        ctx.keepWarm(5);
        MTL4::CommandBuffer* cmd = ctx.beginCommands();
        encodePass(ctx, r, cmd, pipes, set, tile, passValue);
        ctx.submit();
    } catch (const BenchError& e) {
        c.result = Result::GpuError;
        c.detail = e.what();
        return c;
    }
    // read the attachments back (one buffer per attachment index: they may have the same bytes per pixel)
    MTL::Buffer* rbuf0 = readbackBuffer(ctx, r, int(formatBytes(set.colour[0])), formatBytes(set.colour[0]));
    f16::readbackTexture(ctx, colourTexture(ctx, r, set.colour[0], 0), rbuf0, kDim, kDim, formatBytes(set.colour[0]));
    const u8* b0 = static_cast<const u8*>(rbuf0->contents());
    const u8* b1 = nullptr;
    if (nColour >= 2 && !set.alias) { // the aliased attachment holds explicit data: not checked
        MTL::Buffer* rbuf1 = readbackBuffer(ctx, r, 1000 + int(formatBytes(set.colour[1])), formatBytes(set.colour[1]));
        f16::readbackTexture(ctx, colourTexture(ctx, r, set.colour[1], 1), rbuf1, kDim, kDim, formatBytes(set.colour[1]));
        b1 = static_cast<const u8*>(rbuf1->contents());
    }
    const u32* marks = static_cast<const u32*>(r.marks->contents());
    const size_t plane = size_t(kDim) * kDim;
    c.total = plane;
    for (size_t i = 0; i < plane; ++i) {
        c.kernelRan += marks[i] == 0xA0A0A0A0u;
        const u32 m1 = marks[plane + i];
        c.fragRan += (m1 & 0xFFFFFFFEu) == 0xB0B00000u;
        c.fragMatched += m1 == 0xB0B00001u;
        c.resolveRan += marks[2 * plane + i] == 0xC0C0C0C0u;
    }
    const bool stagesOk = c.kernelRan == plane && c.fragRan == plane && c.fragMatched == plane && c.resolveRan == plane;
    // colour check: every pixel when the stages are fine, every 8th row otherwise
    const u32 rowStep = stagesOk ? 1 : 8;
    u32 dbgShown = 0;
    for (u32 y = 0; y < kDim; y += rowStep)
        for (u32 x = 0; x < kDim; ++x) {
            const u32 ck = expectedChecksum(x, y, words);
            const size_t i = size_t(y) * kDim + x;
            ++c.colourChecked;
            bool ok0 = false;
            if (set.colour[0] == MTL::PixelFormatRGBA16Float) {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(b0) + i * 4;
                ok0 = f16::halfToFloat(h[0]) == float(ck & 2047u) && f16::halfToFloat(h[1]) == float((ck >> 11) & 2047u) &&
                      f16::halfToFloat(h[2]) == float(ck >> 22) && f16::halfToFloat(h[3]) == 1.0f;
            } else if (set.colour[0] == MTL::PixelFormatRGBA32Float) {
                const float* f = reinterpret_cast<const float*>(b0) + i * 4;
                ok0 = f[0] == float(ck & 2047u) && f[1] == float((ck >> 11) & 2047u) && f[2] == float(ck >> 22) && f[3] == 1.0f;
            } else if (set.colour[0] == MTL::PixelFormatRGBA8Unorm) {
                const u8* q = b0 + i * 4;
                ok0 = q[0] == (ck & 255u) && q[1] == ((ck >> 8) & 255u) && q[2] == ((ck >> 16) & 255u) && q[3] == (ck >> 24);
            } else { // R8Unorm
                ok0 = b0[i] == (ck & 255u);
            }
            c.colour0Ok += ok0;
            if (!ok0 && std::getenv("F16_S1_DEBUG") && dbgShown < 8) {
                ++dbgShown;
                const uint16_t* h = reinterpret_cast<const uint16_t*>(b0) + i * 4;
                const float* f = reinterpret_cast<const float*>(b0) + i * 4;
                ctx.log("DEBUG px %u,%u expect %u,%u,%u got half %g %g %g %g / float %g %g %g %g", x, y, ck & 2047u, (ck >> 11) & 2047u, ck >> 22,
                        f16::halfToFloat(h[0]), f16::halfToFloat(h[1]), f16::halfToFloat(h[2]), f16::halfToFloat(h[3]), f[0], f[1], f[2], f[3]);
            }
            if (b1) {
                bool ok1;
                if (set.colour[1] == MTL::PixelFormatR8Unorm) ok1 = b1[i] == (set.unorm ? (ck & 255u) : (ck & 255u));
                else ok1 = std::lround(reinterpret_cast<const float*>(b1)[i * 4] * 255.0f) == long(ck & 255u);
                c.colour1Ok += ok1;
            }
        }
    const bool colourOk = c.colour0Ok == c.colourChecked && (!b1 || c.colour1Ok == c.colourChecked);
    if (stagesOk && colourOk) {
        c.result = Result::Runs;
    } else {
        c.result = Result::SilentFail;
        c.detail = "pass completed without GPU error; kernel ran " + pct(c.kernelRan, plane) + ", update fragment ran " +
                   pct(c.fragRan, plane) + " (saw its pattern " + pct(c.fragMatched, plane) + "), resolve fragment ran " +
                   pct(c.resolveRan, plane) + ", colour0 exact " + pct(c.colour0Ok, c.colourChecked) +
                   (b1 ? ", colour1 exact " + pct(c.colour1Ok, c.colourChecked) : std::string());
    }
    return c;
}

const char* resultName(Result r) {
    switch (r) {
    case Result::Runs: return "RUNS";
    case Result::SilentFail: return "SILENT_FAIL";
    case Result::CreateError: return "CREATE_ERROR";
    case Result::GpuError: return "GPU_ERROR";
    case Result::Skipped: return "SKIPPED";
    }
    return "?";
}

void benchCapacity(Context& ctx, Report& rep) {
    std::string compileError;
    MTL::Library* lib = f16::f16Library(ctx, "s1_capacity.metal");
    Rig r;
    r.marks  = ctx.buffer(size_t(kDim) * kDim * 4 * 3);
    r.params = ctx.buffer(256);
    {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatDepth32Float, kDim, kDim, false);
        td->setUsage(MTL::TextureUsageRenderTarget);
        td->setStorageMode(MTL::StorageModePrivate);
        r.depthTex = ctx.texture(td);
        MTL::DepthStencilDescriptor* dd = MTL::DepthStencilDescriptor::alloc()->init();
        dd->setDepthCompareFunction(MTL::CompareFunctionGreaterEqual);
        dd->setDepthWriteEnabled(false);
        r.depthState = ctx.device()->newDepthStencilState(dd);
        dd->release();
        ctx.keep(r.depthState);
    }
    const std::vector<SetDef> sets = {
        {"A", "RGBA16Float", {MTL::PixelFormatRGBA16Float}, false, false},
        {"B", "RGBA32Float", {MTL::PixelFormatRGBA32Float}, false, false},
        {"C", "RGBA32Float+R8Unorm", {MTL::PixelFormatRGBA32Float, MTL::PixelFormatR8Unorm}, false, false},
        {"D", "RGBA32Float+R8Unorm+Depth32Float(GreaterEqual,no write)", {MTL::PixelFormatRGBA32Float, MTL::PixelFormatR8Unorm}, true, false},
        {"E", "RGBA16Float+RGBA32Float", {MTL::PixelFormatRGBA16Float, MTL::PixelFormatRGBA32Float}, false, false},
        // hold-out sets, added after the predicate was derived from A-E (they test it on new attachment mixes)
        {"F", "RGBA8Unorm (the B-15 attachment)", {MTL::PixelFormatRGBA8Unorm}, false, false, true},
        {"G", "R8Unorm+R8Unorm", {MTL::PixelFormatR8Unorm, MTL::PixelFormatR8Unorm}, false, false, true},
    };
    // --- the aliased variant: separate library (a compile error is a valid result) -------------------
    std::string aliasError;
    MTL::Library* aliasLib = f16::f16LibraryTry(ctx, "s1_capacity.metal", &aliasError, true, "#define S1_ALIAS 1\n");
    rep.note(aliasLib ? "alias_implicit_imageblock_color(1): the library COMPILES"
                      : "alias_implicit_imageblock_color(1): library compile error: " + aliasError.substr(0, 600));
    ctx.log("F16-S1 alias library: %s", aliasLib ? "compiled" : aliasError.substr(0, 400).c_str());

    // --- ordering control: the same sequence (8 B, set A) with the words in a NESTED struct that carries the
    // raster order group.  Scalar members (the main sweep) order the update draw against the resolve draw;
    // the nested member is expected NOT to (a resolve that reads the pre-update value).  Informational: the
    // result is recorded, never asserted.
    {
        const Pipes pn = makePipes(ctx, lib, sets[0], "N");
        if (pn.init && pn.upd && pn.res) {
            for (const Tile& tile : kTiles) {
                u64 wrongSum = 0, checkedSum = 0;
                std::string perRep;
                for (int rep = 0; rep < 3; ++rep) {
                    const Case c = runCase(ctx, r, pn, sets[0], tile, 2);
                    if (c.result == Result::Skipped || c.result == Result::GpuError) continue;
                    wrongSum += c.colourChecked - c.colour0Ok;
                    checkedSum += c.colourChecked;
                    perRep += std::to_string(c.colourChecked - c.colour0Ok) + "/" + std::to_string(c.colourChecked) + " ";
                }
                const std::string tname = "tile_" + std::to_string(tile.w) + "x" + std::to_string(tile.h);
                ctx.log("F16-S1 ordering control (nested-struct group, 8 B, set A) %s: resolve colour wrong in %s", tname.c_str(), perRep.c_str());
                char frac[64];
                std::snprintf(frac, sizeof frac, "%.3f", checkedSum ? double(wrongSum) / double(checkedSum) : -1.0);
                rep.note("ordering control (nested-struct raster order group, 8 B, set A) " + tname + ": " + frac +
                         " of the resolve colours read the pre-update value (varies run to run; the scalar-member main sweep: 0)");
            }
        } else {
            ctx.log("F16-S1 ordering control: pipeline error %s", pn.error.c_str());
            rep.note("ordering control (nested group struct) pipeline error: " + pn.error.substr(0, 300));
        }
    }

    const bool layer = std::getenv("MTL_DEBUG_LAYER") != nullptr;
    u32 executed = 0, mismatches = 0, skipped = 0, aliasEvaluated = 0, aliasMismatches = 0;
    u32 refusalsProven = 0, refusalsExpected = 0;
    bool nonMonotonic = false;
    std::string monoText, mismatchText;
    std::string summary;
    const u32 wordStep = ctx.quick() ? 2 : 1; // quick: every 8 bytes

    struct AliasRun {
        const SetDef* set;
        MTL::Library* lib;
    };
    std::vector<AliasRun> runs;
    for (const SetDef& s : sets) runs.push_back({&s, lib});
    SetDef aliasSet{"EA", "RGBA16Float+RGBA32Float, explicit aliased onto colour(1)", {MTL::PixelFormatRGBA16Float, MTL::PixelFormatRGBA32Float}, false, true};
    if (aliasLib) runs.push_back({&aliasSet, aliasLib});

    for (const AliasRun& run : runs) {
        const SetDef& set = *run.set;
        std::vector<u32> colourBytes;
        for (MTL::PixelFormat f : set.colour) colourBytes.push_back(formatBytes(f));
        // pipelines once per (set, words), reused for the three tile sizes
        std::map<u32, Pipes> pipes;
        for (const Tile& tile : kTiles) {
            const std::string tname = "tile_" + std::to_string(tile.w) + "x" + std::to_string(tile.h);
            const std::string key   = std::string(set.name) + "." + tname;
            int maxOk = 0, firstBad = 0;
            std::string firstBadText;
            Case firstBadCase, maxCase;
            for (u32 words = kMinWords; words <= kMaxWords; words += wordStep) {
                const u32 bytes = words * 4;
                if (!pipes.count(words)) pipes[words] = makePipes(ctx, run.lib, set, std::to_string(words));
                const Pipes& pp = pipes[words];
                Case c;
                if (!pp.init || !pp.upd || !pp.res) {
                    c.result = Result::CreateError;
                    c.detail = pp.error;
                } else {
                    c = runCase(ctx, r, pp, set, tile, words);
                }
                const bool predicted = f16::imageblockFits(tile.w, tile.h, bytes, colourBytes, set.depth);
                const bool measuredOk = c.result == Result::Runs;
                const bool evaluated = c.result != Result::Skipped && !set.alias;
                if (evaluated) {
                    ++executed;
                    if (predicted != measuredOk) {
                        ++mismatches;
                        mismatchText += key + ".b" + std::to_string(bytes) + "(pred " + (predicted ? "fit" : "no") + ", measured " + resultName(c.result) + ") ";
                    }
                }
                if (set.alias && c.result != Result::Skipped) {
                    // aliased layout seen in the reported lengths: colour(0) stays outside, the explicit data overlap colour(1)
                    // (RGBA32F, 16 B): sample = 8 + max(explicit, 16)
                    const u32 sample = 8u + std::max(bytes, 16u);
                    const bool predAlias = sample <= 64u && tile.w * tile.h * sample <= 32768u;
                    ++aliasEvaluated;
                    if (predAlias != measuredOk) ++aliasMismatches;
                }
                if (c.result == Result::Skipped) ++skipped;
                ctx.log("F16-S1 set %-2s %s %2u B: %-12s predicted %-3s | sampleLength k/u/r %llu/%llu/%llu memLength %llu/%llu/%llu pass %llu | %s",
                        set.name, tname.c_str(), bytes, resultName(c.result), predicted ? "fit" : "no",
                        static_cast<unsigned long long>(c.sampleLength[0]), static_cast<unsigned long long>(c.sampleLength[1]),
                        static_cast<unsigned long long>(c.sampleLength[2]), static_cast<unsigned long long>(c.memLength[0]),
                        static_cast<unsigned long long>(c.memLength[1]), static_cast<unsigned long long>(c.memLength[2]),
                        static_cast<unsigned long long>(c.passValue), c.detail.substr(0, 400).c_str());
                const int code = c.result == Result::Runs ? 1 : c.result == Result::SilentFail ? 0 : c.result == Result::Skipped ? 2 : c.result == Result::CreateError ? -1 : -2;
                rep.value("case." + key + ".b" + std::to_string(bytes), "code", double(code),
                          {{"bytes", double(bytes)}, {"sample_length_kernel", double(c.sampleLength[0])}, {"sample_length_update", double(c.sampleLength[1])},
                           {"sample_length_resolve", double(c.sampleLength[2])}, {"tile_memory_max", double(std::max({c.memLength[0], c.memLength[1], c.memLength[2]}))},
                           {"pass_value", double(c.passValue)}},
                          false);
                if (measuredOk) {
                    if (firstBad) {
                        nonMonotonic = true;
                        monoText += key + ".b" + std::to_string(bytes) + " ran after " + std::to_string(firstBad) + " B failed ";
                    } else {
                        maxOk = int(bytes);
                        maxCase = c;
                    }
                } else if (c.result != Result::Skipped && !firstBad) {
                    firstBad     = int(bytes);
                    firstBadCase = c;
                    firstBadText = std::string(resultName(c.result)) + ": " + (c.detail.empty() ? std::string("-") : c.detail);
                }
            }
            rep.value("max_explicit_bytes." + key, "bytes", double(maxOk), {{"tile_w", double(tile.w)}, {"tile_h", double(tile.h)}});
            rep.value("max_pass_value." + key, "bytes", double(maxCase.passValue), {});
            rep.value("max_tile_memory." + key, "bytes", double(std::max({maxCase.memLength[0], maxCase.memLength[1], maxCase.memLength[2]})), {});
            if (firstBad) {
                rep.value("first_refused_bytes." + key, "bytes", double(firstBad), {}, false);
                rep.note(key + ": max " + std::to_string(maxOk) + " B, first refusal " + std::to_string(firstBad) + " B -> " + firstBadText.substr(0, 400) +
                         " | reported sampleLength k/u/r " + std::to_string(firstBadCase.sampleLength[0]) + "/" +
                         std::to_string(firstBadCase.sampleLength[1]) + "/" + std::to_string(firstBadCase.sampleLength[2]) +
                         ", memLength " + std::to_string(std::max({firstBadCase.memLength[0], firstBadCase.memLength[1], firstBadCase.memLength[2]})) +
                         ", pass value " + std::to_string(firstBadCase.passValue));
                if (!set.alias) {
                    ++refusalsExpected;
                    const bool predictedNo = !f16::imageblockFits(tile.w, tile.h, u32(firstBad), colourBytes, set.depth);
                    const bool gpuFail = firstBadCase.result == Result::SilentFail || firstBadCase.result == Result::CreateError ||
                                         firstBadCase.result == Result::GpuError;
                    if (predictedNo && gpuFail) ++refusalsProven;
                }
            } else {
                rep.note(key + ": no failure up to 64 B (max " + std::to_string(maxOk) + " B is a lower bound)");
            }
            summary += key + "=" + std::to_string(maxOk) + " ";
        }
    }
    ctx.log("F16-S1 summary (max explicit bytes): %s", summary.c_str());
    ctx.log("F16-S1 predicate: %u cases evaluated, %u mismatches, %u skipped%s%s", executed, mismatches, skipped, mismatches ? ": " : "",
            mismatchText.c_str());
    ctx.log("F16-S1 alias layout formula (8 + max(explicit, 16) vs the 8/16 B attachments): %u cases, %u mismatches", aliasEvaluated, aliasMismatches);
    rep.value("alias.formula_cases", "cases", double(aliasEvaluated));
    rep.value("alias.formula_mismatches", "cases", double(aliasMismatches), {}, false);
    rep.value("predicate.cases", "cases", double(executed));
    rep.value("predicate.mismatches", "cases", double(mismatches), {}, false);
    rep.value("cases.skipped", "cases", double(skipped), {}, false);
    if (layer)
        rep.negative(true, "validation-layer run: oversize passes are not executed (the layer aborts), the refusal proof is skipped: " + std::to_string(refusalsProven) + "/" + std::to_string(refusalsExpected) + " refusals seen");
    else
        rep.negative(refusalsProven == refusalsExpected && refusalsExpected > 0,
                     "first refused size per (set, tile): GPU failure and predicate refusal in " + std::to_string(refusalsProven) + "/" +
                         std::to_string(refusalsExpected) + " combinations");
    rep.negative(mismatches == 0 && !nonMonotonic, std::string("predicate mismatches ") + std::to_string(mismatches) + (nonMonotonic ? "; NOT monotonic: " + monoText : "; monotonic"));
    if (mismatches) rep.status(Status::Failed, "imageblockFits disagrees with the measurements: " + mismatchText.substr(0, 300));
    if (nonMonotonic) rep.status(Status::Failed, "a size above a refused one ran: " + monoText.substr(0, 300));
    if (refusalsProven != refusalsExpected && !layer) rep.status(Status::Partial, "not every (set, tile) has a proven refusal up to 64 B");
    rep.note("sizes 8..64 B step 4 (quick: step 8); 2048x2048; pass sample length = max imageblockSampleLength() of the init/update/resolve pipelines; "
             "set EA is excluded from the predicate (it aliases storage)");
}

} // namespace

SOC_BENCH("F16-S1", "capacity", "Explicit imageblock capacity next to the real attachments, in fragment functions", benchCapacity);

} // namespace soc
