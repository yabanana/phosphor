// F16-S4: partial render in the middle of a pass that keeps data in the EXPLICIT imageblock.
// Serves decision ticket .scratch/f16/decisions/03 (what happens to the transparent pass' imageblock when the
// tiler's parameter buffer fills up).
//
// B-12 measured that a pass with ~23.7 M triangles carrying 16 float4 varyings fills the parameter buffer: the
// GPU flushes the tiles mid-pass (partial render).  Apple does not document what happens to explicit imageblock
// contents at such a flush.  ONE render pass, 2048x2048, RGBA16Float colour (Clear to a known background 7.0,
// Store), tile 16x16, explicit imageblock of 48 bytes (12 floats, shaders/s4_partial_render.metal):
//   1. tile kernel: every entry = 32.0
//   2. full-screen draw: entry[j] = V1(x,y,j)                              (integers 0..63)
//   3. BURST: one draw of N small triangles (B-12 geometry, 16 float4 varyings), colour write mask none, the
//      fragment function neither reads nor writes the imageblock
//   4. full-screen draw: entry[j] = entry[j] * 0.5 + V2(x,y,j)             (order matters)
//   5. resolve: colour = sums of three entries per channel
// Phase A (the task's geometry, 16 float4 varyings): N = 0, 4 M ... 40 M (decimal millions).  N = 44 M and 48 M are NOT run: in
// this pass configuration they fail deterministically with "GPU error: MTL4CommandQueueErrorDomain error 1" (measured for the
// main variant and for the colour-only variant, also from a fresh process, also with a warm GPU: a hard limit, not a slow pass).  Phase B (28 float4 varyings, ~3x the vertex
// data per triangle): N = 0 ... 26 M (28 M fails like 44 M does in phase A: all three final runs aborted with the same GPU error at the first 28 M pass; 26 M x 28 and 40 M x 16 are the last passing sizes, 44 M x 16 and 28 M x 28 fail: a hard capacity of about 0.7 G varying-vertex float4s).  A variant stops after its first pass above 700 ms.  The CPU computes the expected image exactly (all values are exactly representable in RGBA16Float);
// every repetition is verified: differing pixels, maximum difference, and a classification of the wrong pixels
// (what do they hold: the cleared 32.0, zero, the store-only value, the background, non-finite, other?) plus the
// per-tile pattern (whole tiles lost vs. partly).
// Variants:
//   main        : 1,2,3,4,5 as above
//   burst_first : 1,3,2,4,5 (the burst before the data go in: must be identical for every N)
//   colour      : the same data held in the COLOUR attachment with programmable blending ([[color(0)]]):
//                 store V1 (draw), burst, read-modify-write prev*0.5+V2 (draw): does colour survive a flush?
//   skip_store  : negative control (N = 0): step 2 skipped, must differ from the expected image.
// Timing: CommandTimer span of the pass minus the empty span, median of >= 15 repetitions (--quick 5); ns per
// triangle = (span(N) - span(0)) / N.  B-12's knee rule is applied to the marginal ns/triangle: baseline = N = 4 M;
// a flush is inferred when ns/triangle exceeds 1.3 x baseline.  The steady-state (median) curve did NOT reproduce B-12's knee
// in this pass configuration; the FIRST execution at a new largest N is slower from ~20 M (28 varyings) and the cost follows the
// execution order, not the variant (hypothesis: parameter-buffer overflow, then buffer growth), so the first run of every
// (variant, N) is recorded and analysed separately (first_run_* metrics) and the variant that runs first at each N rotates.
// Timing is provisional on a shared machine.

#include "f16_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>

namespace soc {
namespace {

using f16::errorText;

constexpr u32 kDim  = 2048;
constexpr u32 kTile = 16;

struct Params {
    u32 count, zero, pad0, pad1;
};

enum class Variant { Main, BurstFirst, Colour, SkipStore };

const char* variantName(Variant v) {
    switch (v) {
    case Variant::Main: return "main";
    case Variant::BurstFirst: return "burst_first";
    case Variant::Colour: return "colour";
    case Variant::SkipStore: return "skip_store";
    }
    return "?";
}

struct Rig {
    MTL::RenderPipelineState* clear   = nullptr; // tile kernel
    MTL::RenderPipelineState* store   = nullptr;
    MTL::RenderPipelineState* combine = nullptr;
    MTL::RenderPipelineState* resolve = nullptr;
    MTL::RenderPipelineState* burst   = nullptr;
    MTL::RenderPipelineState* colStore   = nullptr;
    MTL::RenderPipelineState* colCombine = nullptr;
    MTL::Texture* target = nullptr;
    MTL::Buffer* params  = nullptr;
    MTL::Buffer* sink    = nullptr;
    MTL::Buffer* readback = nullptr;
    u64 passValueImageblock = 0, passValueColour = 0;
    u64 sampleLength[7] = {};
};

float v1(u32 x, u32 y, u32 j) { return float((x * 7u + y * 13u + j * 5u) & 63u); }
float v2(u32 x, u32 y, u32 j) { return float((x * 3u + y * 11u + j * 17u) & 63u); }

using ImageFn = std::function<void(u32, u32, float*)>;

// ib entry value `start` at step 4 (entry = start * 0.5 + V2), summed per channel
ImageFn imageWithStart(float start, bool v1AtStart) {
    return [=](u32 x, u32 y, float* o) {
        for (u32 k = 0; k < 4; ++k) {
            float sum = 0;
            for (u32 j = 3 * k; j < 3 * k + 3; ++j) sum += (v1AtStart ? v1(x, y, j) : start) * 0.5f + v2(x, y, j);
            o[k] = sum;
        }
    };
}
ImageFn imageMain() {
    return [](u32 x, u32 y, float* o) {
        for (u32 k = 0; k < 4; ++k) {
            float sum = 0;
            for (u32 j = 3 * k; j < 3 * k + 3; ++j) sum += v1(x, y, j) * 0.5f + v2(x, y, j);
            o[k] = sum;
        }
    };
}
ImageFn imageStoreOnly() { // step 4 lost: the entry still holds V1
    return [](u32 x, u32 y, float* o) {
        for (u32 k = 0; k < 4; ++k) {
            float sum = 0;
            for (u32 j = 3 * k; j < 3 * k + 3; ++j) sum += v1(x, y, j);
            o[k] = sum;
        }
    };
}
ImageFn imageConstant(float c) {
    return [=](u32, u32, float* o) { o[0] = o[1] = o[2] = o[3] = c; };
}
ImageFn imageColourMain() {
    return [](u32 x, u32 y, float* o) {
        for (u32 c = 0; c < 4; ++c) o[c] = v1(x, y, c) * 0.5f + v2(x, y, c);
    };
}
ImageFn imageColourStart(float start) { // programmable blending read a colour of `start` at step 4
    return [=](u32 x, u32 y, float* o) {
        for (u32 c = 0; c < 4; ++c) o[c] = start * 0.5f + v2(x, y, c);
    };
}
ImageFn imageColourV1() {
    return [](u32 x, u32 y, float* o) {
        for (u32 c = 0; c < 4; ++c) o[c] = v1(x, y, c);
    };
}

struct Hypothesis {
    std::string name;
    ImageFn image;
};

struct Diff {
    u64 differing = 0;
    double maxDiff = 0; // over finite values
    u64 nonFinite = 0;
    std::map<std::string, u64> classes; // how the differing pixels classify
    u64 tilesGood = 0, tilesPartial = 0, tilesAllBad = 0;
};

const std::vector<float>& halfTable() {
    static std::vector<float> t;
    if (t.empty()) {
        t.resize(65536);
        for (u32 i = 0; i < 65536; ++i) t[i] = f16::halfToFloat(static_cast<uint16_t>(i));
    }
    return t;
}

std::vector<float> renderImage(const ImageFn& fn) {
    std::vector<float> v(size_t(kDim) * kDim * 4);
    for (u32 y = 0; y < kDim; ++y)
        for (u32 x = 0; x < kDim; ++x) fn(x, y, &v[(size_t(y) * kDim + x) * 4]);
    return v;
}

Diff compare(const u8* data, const std::vector<float>& expected, const std::vector<Hypothesis>& hyps) {
    Diff d;
    const std::vector<float>& lut = halfTable();
    const uint16_t* h = reinterpret_cast<const uint16_t*>(data);
    std::vector<u32> tileBad((kDim / kTile) * (kDim / kTile), 0);
    for (u32 y = 0; y < kDim; ++y)
        for (u32 x = 0; x < kDim; ++x) {
            const size_t i = (size_t(y) * kDim + x) * 4;
            const float* e = &expected[i];
            float g[4] = {lut[h[i]], lut[h[i + 1]], lut[h[i + 2]], lut[h[i + 3]]};
            bool same = true;
            for (int c = 0; c < 4; ++c) same &= g[c] == e[c];
            if (same) continue;
            ++d.differing;
            ++tileBad[(y / kTile) * (kDim / kTile) + x / kTile];
            bool finite = true;
            for (int c = 0; c < 4; ++c) {
                if (!std::isfinite(g[c])) {
                    finite = false;
                } else {
                    d.maxDiff = std::max(d.maxDiff, double(std::fabs(g[c] - e[c])));
                }
            }
            if (!finite) {
                ++d.nonFinite;
                ++d.classes["non-finite"];
                continue;
            }
            bool matched = false;
            for (const Hypothesis& hy : hyps) {
                float t[4];
                hy.image(x, y, t);
                bool eq = true;
                for (int c = 0; c < 4; ++c) eq &= g[c] == t[c];
                if (eq) {
                    ++d.classes[hy.name];
                    matched = true;
                    break;
                }
            }
            if (!matched) ++d.classes["other"];
        }
    for (u32 t : tileBad) {
        if (t == 0) ++d.tilesGood;
        else if (t == kTile * kTile) ++d.tilesAllBad;
        else ++d.tilesPartial;
    }
    return d;
}

std::string classText(const Diff& d) {
    std::string s;
    for (const auto& [k, v] : d.classes) s += k + "=" + std::to_string(v) + " ";
    return s.empty() ? "-" : s;
}

MTL::RenderPipelineState* makeRender(Context& ctx, MTL::Library* lib, const char* vs, const char* fs, bool colourWrite) {
    MTL4::RenderPipelineDescriptor* d = MTL4::RenderPipelineDescriptor::alloc()->init();
    d->setVertexFunctionDescriptor(ctx.function(lib, vs));
    d->setFragmentFunctionDescriptor(ctx.function(lib, fs));
    auto* c = d->colorAttachments()->object(0);
    c->setPixelFormat(MTL::PixelFormatRGBA16Float);
    c->setWriteMask(colourWrite ? MTL::ColorWriteMaskAll : MTL::ColorWriteMaskNone);
    MTL::RenderPipelineState* p = ctx.render(d);
    d->release();
    return p;
}

void encode(Context& ctx, const Rig& r, MTL4::CommandBuffer* cmd, Variant v, u32 n) {
    MTL4::RenderPassDescriptor* pd = MTL4::RenderPassDescriptor::alloc()->init();
    auto* c = pd->colorAttachments()->object(0);
    c->setTexture(r.target);
    c->setLoadAction(MTL::LoadActionClear);
    c->setStoreAction(MTL::StoreActionStore);
    c->setClearColor(MTL::ClearColor::Make(7, 7, 7, 7));
    if (!std::getenv("F16_S4_TILE")) {
        pd->setTileWidth(kTile);
        pd->setTileHeight(kTile);
    } else if (const u32 t = u32(std::atoi(std::getenv("F16_S4_TILE"))); t) {
        pd->setTileWidth(t);
        pd->setTileHeight(t);
    }
    pd->setImageblockSampleLength(v == Variant::Colour ? r.passValueColour : r.passValueImageblock);
    MTL4::RenderCommandEncoder* re = cmd->renderCommandEncoder(pd);
    pd->release();
    ctx.table()->setAddress(r.params->gpuAddress(), 0);
    ctx.table()->setAddress(r.sink->gpuAddress(), 1);
    re->setArgumentTable(ctx.table(), MTL::RenderStageTile | MTL::RenderStageVertex | MTL::RenderStageFragment);
    auto full = [&](MTL::RenderPipelineState* p) {
        re->setRenderPipelineState(p);
        re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
    };
    auto burst = [&] {
        if (n == 0) return;
        re->setRenderPipelineState(r.burst);
        re->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3) * n);
    };
    auto clear = [&] {
        re->setRenderPipelineState(r.clear);
        re->dispatchThreadsPerTile(MTL::Size::Make(kTile, kTile, 1));
    };
    switch (v) {
    case Variant::Main:
        clear();
        full(r.store);
        burst();
        full(r.combine);
        full(r.resolve);
        break;
    case Variant::BurstFirst:
        clear();
        burst();
        full(r.store);
        full(r.combine);
        full(r.resolve);
        break;
    case Variant::SkipStore:
        clear();
        burst();
        full(r.combine);
        full(r.resolve);
        break;
    case Variant::Colour:
        full(r.colStore);
        burst();
        full(r.colCombine);
        break;
    }
    re->endEncoding();
}

struct Agg {
    Stats time;
    u32 reps = 0, repsWithDiff = 0;
    u64 minDiffering = ~0ull, maxDiffering = 0;
    double maxDiff = 0;
    u64 nonFinite = 0;
    std::string classes; // of the worst repetition
    u64 tilesGood = 0, tilesPartial = 0, tilesAllBad = 0;
    bool measured = false;
    // the first (unmeasured-in-the-median) execution at this N, run right after 200 ms of GPU load
    double firstMs = 0;
    u64 firstDiffering = 0;
    double firstMaxDiff = 0;
    std::string firstClasses;
    u64 firstTilesAllBad = 0, firstTilesPartial = 0;
};

Agg runOne(Context& ctx, Rig& r, Variant v, u32 n, u32 reps, const std::vector<float>& expected, const std::vector<Hypothesis>& hyps) {
    Agg a;
    Diff lastDiff;
    auto once = [&]() -> double {
        ctx.keepWarm(15);
        CommandTimer t(ctx);
        encode(ctx, r, t.begin(), v, n);
        const double ms = t.finish() - ctx.emptySpanMs();
        f16::readbackTexture(ctx, r.target, r.readback, kDim, kDim, 8);
        const Diff d = compare(static_cast<const u8*>(r.readback->contents()), expected, hyps);
        lastDiff = d;
        ++a.reps;
        if (d.differing) ++a.repsWithDiff;
        a.minDiffering = std::min(a.minDiffering, d.differing);
        if (d.differing >= a.maxDiffering) {
            a.classes      = classText(d);
            a.tilesGood    = d.tilesGood;
            a.tilesPartial = d.tilesPartial;
            a.tilesAllBad  = d.tilesAllBad;
        }
        a.maxDiffering = std::max(a.maxDiffering, d.differing);
        a.maxDiff      = std::max(a.maxDiff, d.maxDiff);
        a.nonFinite    = std::max(a.nonFinite, d.nonFinite);
        return ms;
    };
    ctx.keepWarm(200); // a cold first execution runs at low GPU clocks (x4.8 slower) and can exceed the command-buffer timeout
    const double first = once();
    a.firstMs          = first;
    a.firstDiffering   = lastDiff.differing;
    a.firstMaxDiff     = lastDiff.maxDiff;
    a.firstClasses     = classText(lastDiff);
    a.firstTilesAllBad = lastDiff.tilesAllBad;
    a.firstTilesPartial = lastDiff.tilesPartial;
    a.reps = 0; // the warm-up repetition is verified too but counted in the first line only
    const bool firstBad = a.repsWithDiff > 0;
    const u64 firstDiff = a.maxDiffering;
    a.repsWithDiff = 0;
    a.minDiffering = ~0ull;
    a.maxDiffering = 0;
    if (first > 700.0) { // too slow to repeat: report the single execution
        a.time.median = a.time.min = a.time.max = a.time.mean = a.time.p10 = a.time.p90 = first;
        a.measured = true;
        a.reps = 1;
        a.repsWithDiff = firstBad ? 1 : 0;
        a.minDiffering = a.maxDiffering = firstDiff;
        return a;
    }
    a.time     = ctx.measure(once, reps);
    a.measured = true;
    if (firstBad) { // keep the warm-up repetition's finding visible
        ++a.reps;
        ++a.repsWithDiff;
        a.maxDiffering = std::max(a.maxDiffering, firstDiff);
        a.minDiffering = std::min(a.minDiffering, firstDiff);
    }
    return a;
}


// Pipelines for a burst of `nv` float4 varyings per vertex (the library is compiled per nv).
void buildPipes(Context& ctx, Rig& r, u32 nv) {
    MTL::Library* lib = f16::f16Library(ctx, "s4_partial_render.metal", true, "#define S4_NV " + std::to_string(nv) + "\n");
    {
        NS::Error* err = nullptr;
        MTL4::TileRenderPipelineDescriptor* d = MTL4::TileRenderPipelineDescriptor::alloc()->init();
        d->setTileFunctionDescriptor(ctx.function(lib, "s4_clear"));
        d->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        d->setThreadgroupSizeMatchesTileSize(true);
        r.clear = ctx.compiler()->newRenderPipelineState(d, nullptr, &err);
        d->release();
        if (!r.clear) throw BenchError("tile kernel s4_clear: " + errorText(err));
        ctx.keep(r.clear);
    }
    r.store      = makeRender(ctx, lib, "s4_vs_full", "s4_store", false);
    r.combine    = makeRender(ctx, lib, "s4_vs_full", "s4_combine", false);
    r.resolve    = makeRender(ctx, lib, "s4_vs_full", "s4_resolve", true);
    r.burst      = std::getenv("F16_S4_BURST") ? makeRender(ctx, lib, "s4_vs_burst", "s4_fs_burst_pb", true)
                                               : makeRender(ctx, lib, "s4_vs_burst", "s4_fs_burst", false);
    r.colStore   = makeRender(ctx, lib, "s4_vs_full", "s4_col_store", true);
    r.colCombine = makeRender(ctx, lib, "s4_vs_full", "s4_col_combine", true);
    MTL::RenderPipelineState* all[7] = {r.clear, r.store, r.combine, r.resolve, r.burst, r.colStore, r.colCombine};
    for (int i = 0; i < 7; ++i) r.sampleLength[i] = all[i]->imageblockSampleLength();
    r.passValueImageblock = r.passValueColour = 0;
    for (int i : {0, 1, 2, 3, 4}) r.passValueImageblock = std::max(r.passValueImageblock, r.sampleLength[i]);
    for (int i : {4, 5, 6}) r.passValueColour = std::max(r.passValueColour, r.sampleLength[i]);
}

struct Phase {
    u32 nv;
    std::vector<u32> ns;
};

std::vector<u32> millions(std::initializer_list<u32> m) {
    std::vector<u32> v;
    for (u32 x : m) v.push_back(x * 1000000u);
    return v;
}

void benchPartialRender(Context& ctx, Report& rep) {
    Rig r;
    MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, kDim, kDim, false);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    r.target   = ctx.texture(td);
    r.params   = ctx.buffer(256);
    r.sink     = ctx.buffer(256);
    r.readback = ctx.buffer(size_t(kDim) * kDim * 8);
    const Params prm{0, 0, 0, 0};
    std::memcpy(r.params->contents(), &prm, sizeof prm);
    std::memset(r.sink->contents(), 0, 256);

    const std::vector<float> expectedMain   = renderImage(imageMain());
    const std::vector<float> expectedColour = renderImage(imageColourMain());
    const std::vector<Hypothesis> hypsIb = {
        {"entry-was-32(cleared)", imageWithStart(32.0f, false)},
        {"entry-was-0", imageWithStart(0.0f, false)},
        {"entry-kept-V1(step4-lost)", imageStoreOnly()},
        {"background(resolve-lost)", imageConstant(7.0f)},
    };
    const std::vector<Hypothesis> hypsCol = {
        {"colour-read-as-background(7)", imageColourStart(7.0f)},
        {"colour-read-as-0", imageColourStart(0.0f)},
        {"colour-kept-V1(step4-lost)", imageColourV1()},
        {"background", imageConstant(7.0f)},
    };

    // Phases.  A = the task's geometry (16 float4 varyings).  B = 28 float4 varyings: ~3x the vertex data per triangle, so the
    // parameter buffer fills at a smaller N (a development run showed no knee up to 40 M triangles with 16 varyings, and a knee
    // between 20 M and 24 M with 28).  Millions are decimal (B-12: knee 23.7 M = 2^24 x sqrt(2)).  A pass at 48 M with COLD GPU
    // clocks (x4.8 slower) hit the command-buffer timeout in a development run (MTL4CommandQueueErrorDomain error 1): every
    // first execution is preceded by 200 ms of GPU load, and a variant stops after its first pass above 700 ms.
    const bool layer = std::getenv("MTL_DEBUG_LAYER") != nullptr;
    std::vector<Phase> phases;
    if (layer) {
        phases = {{16, millions({0, 4, 16})}};
    } else if (ctx.quick()) {
        phases = {{16, millions({0, 4, 32})}, {28, millions({0, 4, 24})}};
    } else {
        phases = {{16, millions({0, 4, 16, 24, 32, 36, 40})},
                  {28, millions({0, 4, 8, 12, 16, 20, 22, 24, 26})}};
    }
    if (const char* env = std::getenv("F16_S4_NV")) { // development probing: one phase, N from F16_S4_N
        phases = {{u32(std::atoi(env)), {}}};
        for (const char* q = std::getenv("F16_S4_N") ? std::getenv("F16_S4_N") : "0"; *q;) {
            phases[0].ns.push_back(static_cast<u32>(std::strtoull(q, nullptr, 10)));
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
        }
    }

    const u32 reps = ctx.quick() ? 5 : 15;
    const Variant order[3] = {Variant::Main, Variant::BurstFirst, Variant::Colour};
    bool burstFirstClean = true, zeroExact = true;
    u64 burstFirstWorst = 0;
    std::string summary;
    bool anyFlush = false, anyLoss = false;
    for (const Phase& ph : phases) {
        buildPipes(ctx, r, ph.nv);
        ctx.log("F16-S4 phase nv=%u: imageblockSampleLength clear/store/combine/resolve/burst/colStore/colCombine = %llu/%llu/%llu/%llu/%llu/%llu/%llu, pass values %llu (imageblock) %llu (colour)",
                ph.nv, static_cast<unsigned long long>(r.sampleLength[0]), static_cast<unsigned long long>(r.sampleLength[1]),
                static_cast<unsigned long long>(r.sampleLength[2]), static_cast<unsigned long long>(r.sampleLength[3]),
                static_cast<unsigned long long>(r.sampleLength[4]), static_cast<unsigned long long>(r.sampleLength[5]),
                static_cast<unsigned long long>(r.sampleLength[6]), static_cast<unsigned long long>(r.passValueImageblock),
                static_cast<unsigned long long>(r.passValueColour));
        const std::string pfx = "nv" + std::to_string(ph.nv) + ".";
        rep.value(pfx + "pass_sample_length.imageblock", "bytes", double(r.passValueImageblock));
        rep.value(pfx + "pass_sample_length.colour", "bytes", double(r.passValueColour));
        if (ph.nv == phases[0].nv) {
            const bool fits = f16::imageblockFits(kTile, kTile, 48, std::vector<u32>{8}, false);
            rep.value("predicate_fits_48B_rgba16f_16x16", "bool", fits ? 1.0 : 0.0);
            if (!fits) rep.note("imageblockFits says 48 B + RGBA16F does not fit 16x16: the pass would not run");
        }
        std::map<std::pair<int, u32>, Agg> res;
        bool active[3] = {true, true, true};
        u32 nIndex = 0;
        for (u32 n : ph.ns) {
            // The variant that runs FIRST at a new largest N pays a first-run cost (see the notes): rotate who goes first.
            for (int q = 0; q < 3; ++q) {
                const int vi = (q + int(nIndex % 3)) % 3;
                const Variant v = order[vi];
                if (!active[vi]) continue;
                if (const char* only = std::getenv("F16_S4_VARIANTS"); only && !std::strstr(only, variantName(v))) continue; // development probing
                const bool colour = v == Variant::Colour;
                const Agg a = runOne(ctx, r, v, n, reps, colour ? expectedColour : expectedMain, colour ? hypsCol : hypsIb);
                res[{int(v), n}] = a;
                const std::string tag = pfx + variantName(v) + ".n_" + std::to_string(n);
                rep.metric("pass_ms." + tag, "ms", a.time, {{"n", double(n)}, {"varyings", double(ph.nv)}}, false);
                rep.value("differing_pixels." + tag, "pixels", double(a.maxDiffering),
                          {{"n", double(n)}, {"min_over_reps", double(a.minDiffering == ~0ull ? 0 : a.minDiffering)}}, false);
                rep.value("max_difference." + tag, "value", a.maxDiff, {{"n", double(n)}, {"non_finite_pixels", double(a.nonFinite)}}, false);
                rep.value("reps_with_difference." + tag, "reps", double(a.repsWithDiff), {{"reps", double(a.reps)}}, false);
                if (n >= 4000000) rep.value("first_run_ms." + tag, "ms", a.firstMs, {{"n", double(n)}, {"first_variant_at_n", q == 0 ? 1.0 : 0.0}}, false);
                rep.value("first_run_differing_pixels." + tag, "pixels", double(a.firstDiffering),
                          {{"n", double(n)}, {"max_difference", a.firstMaxDiff}, {"tiles_all_bad", double(a.firstTilesAllBad)}, {"tiles_partial", double(a.firstTilesPartial)}}, false);
                ctx.log("F16-S4 nv=%-2u %-11s N=%9u first run%s: %.3f ms, differing pixels %llu (max diff %.3f; tiles all-bad/partial %llu/%llu; hold: %s)", ph.nv,
                        variantName(v), n, q == 0 ? " (first variant at this N)" : "", a.firstMs, static_cast<unsigned long long>(a.firstDiffering), a.firstMaxDiff,
                        static_cast<unsigned long long>(a.firstTilesAllBad), static_cast<unsigned long long>(a.firstTilesPartial), a.firstClasses.c_str());
                ctx.log("F16-S4 nv=%-2u %-11s N=%9u (%5.1f M): pass %.3f ms | differing pixels max %llu min %llu in %u/%u reps, max diff %.3f, non-finite %llu | wrong pixels hold: %s | tiles good/partial/all-bad %llu/%llu/%llu",
                        ph.nv, variantName(v), n, double(n) / 1e6, a.time.median, static_cast<unsigned long long>(a.maxDiffering),
                        static_cast<unsigned long long>(a.minDiffering == ~0ull ? 0 : a.minDiffering), a.repsWithDiff, a.reps, a.maxDiff,
                        static_cast<unsigned long long>(a.nonFinite), a.classes.c_str(), static_cast<unsigned long long>(a.tilesGood),
                        static_cast<unsigned long long>(a.tilesPartial), static_cast<unsigned long long>(a.tilesAllBad));
                if (n == 0 && a.maxDiffering != 0) zeroExact = false;
                if (v == Variant::BurstFirst) {
                    burstFirstWorst = std::max(burstFirstWorst, a.maxDiffering);
                    burstFirstClean &= a.maxDiffering == 0;
                }
                if (a.time.median > 700.0) {
                    active[vi] = false; // do not go above: command buffers must stay well below 1 s
                    rep.note(pfx + variantName(v) + ": stopped after N = " + std::to_string(n) + " (the pass takes " +
                             std::to_string(a.time.median) + " ms, > 700 ms; executed once)");
                }
            }
            ++nIndex;
        }
        // flush detection by time: B-12's knee rule on the marginal ns/triangle (baseline = the first N > 0, flush when > 1.3 x)
        for (Variant v : order) {
            const auto t0 = res.find({int(v), 0u});
            if (t0 == res.end()) continue;
            std::string line;
            double base = 0;
            u32 firstFlush = 0, firstFirstRunFlush = 0;
            for (u32 n : ph.ns) {
                if (n == 0 || !res.count({int(v), n})) continue;
                const Agg& a = res[{int(v), n}];
                const double nsPerTri = (a.time.median - t0->second.time.median) * 1e6 / double(n);
                if (base == 0) base = nsPerTri;
                const bool flush = nsPerTri > 1.3 * base;
                // the first execution at this N (after 200 ms of GPU load) against the same baseline
                const double firstNs = (a.firstMs - t0->second.time.median) * 1e6 / double(n);
                const bool firstFlushed = firstNs > 1.3 * base;
                rep.value(pfx + "first_run_ns_per_triangle." + variantName(v) + ".n_" + std::to_string(n), "ns", firstNs,
                          {{"n", double(n)}, {"flush_inferred", firstFlushed ? 1.0 : 0.0}}, false);
                if (firstFlushed) {
                    anyFlush = true;
                    if (a.firstDiffering) anyLoss = true;
                    if (!firstFirstRunFlush) firstFirstRunFlush = n;
                }
                if (flush && !firstFlush) firstFlush = n;
                rep.value(pfx + "ns_per_triangle." + variantName(v) + ".n_" + std::to_string(n), "ns", nsPerTri,
                          {{"n", double(n)}, {"flush_inferred", flush ? 1.0 : 0.0}}, false);
                char b[96];
                std::snprintf(b, sizeof b, "%.0fM:%.2f%s[first %.2f%s] ", double(n) / 1e6, nsPerTri, flush ? "(FLUSH)" : "", firstNs,
                              firstFlushed ? "(FLUSH)" : "");
                line += b;
                if (flush) {
                    anyFlush = true;
                    if (a.maxDiffering) anyLoss = true;
                }
            }
            ctx.log("F16-S4 nv=%u %s ns/triangle (baseline = first N > 0, flush when > 1.3 x): %s -> steady flush N = %u, first-run flush N = %u", ph.nv,
                    variantName(v), line.c_str(), firstFlush, firstFirstRunFlush);
            summary += pfx + variantName(v) + " steady flush " +
                       (firstFlush ? std::to_string(firstFlush / 1000000) + " M" : std::string("not reached")) + ", first-run flush " +
                       (firstFirstRunFlush ? std::to_string(firstFirstRunFlush / 1000000) + " M" : std::string("not reached")) + "; ";
        }
    }

    // --- negative controls ----------------------------------------------------------------------------------------------
    // skip_store: step 2 skipped must differ from the expected image (N = 0, the first phase's pipelines)
    {
        buildPipes(ctx, r, phases[0].nv);
        const Agg a = runOne(ctx, r, Variant::SkipStore, 0, 3, expectedMain, hypsIb);
        const bool differs = a.maxDiffering > u64(kDim) * kDim * 9 / 10;
        ctx.log("F16-S4 skip_store (negative control, N=0): differing pixels %llu of %u, wrong pixels hold: %s",
                static_cast<unsigned long long>(a.maxDiffering), kDim * kDim, a.classes.c_str());
        rep.value("differing_pixels.skip_store.n_0", "pixels", double(a.maxDiffering), {}, true);
        rep.negative(differs, "step 2 (store V1) skipped: " + std::to_string(a.maxDiffering) + " of " + std::to_string(kDim * kDim) +
                                  " pixels differ from the expected image (must differ), they hold: " + a.classes);
    }
    rep.negative(burstFirstClean, burstFirstClean ? "burst-first control: zero differing pixels for every N and every repetition, in every phase"
                                                  : "burst-first control NOT identical: up to " + std::to_string(burstFirstWorst) + " differing pixels");
    if (!burstFirstClean) rep.status(Status::Failed, "burst-first control differs from the expected image");
    rep.negative(zeroExact, zeroExact ? "N = 0: every variant reproduces the expected image exactly" : "N = 0 does NOT reproduce the expected image");
    if (!zeroExact) rep.status(Status::Failed, "N = 0 differs from the expected image");
    if (!anyFlush) rep.status(Status::Partial, "no partial render inferred (no ns/triangle knee) in any phase: " + summary);
    rep.note(summary);
    rep.note("first-run rule: the variant that runs FIRST at a new largest N pays a first-run cost (measured: it follows the execution order, not the "
             "variant; later executions at the same N are faster); a first-run ns/triangle above 1.3 x the baseline is reported as an inferred flush "
             "(a parameter-buffer overflow followed by buffer growth is the hypothesis, NOT proven: Apple exposes no counter)");
    rep.note(std::string("explicit contents ") +
             (anyFlush ? (anyLoss ? "DID NOT survive a flush (see differing_pixels at the flagged N)" : "survived every flush inferred by the timing knee")
                       : "not tested: no flush reached"));
    rep.note("explicit imageblock members are 12 scalar floats with one raster_order_group(0) each (S1: arrays do not compile, nested-struct groups "
             "do not order draws); burst fragment functions write nothing to colour (write mask none)");
}

} // namespace

SOC_BENCH("F16-S4", "partial_render", "Partial render in the middle of a pass: explicit imageblock and colour contents after the flush", benchPartialRender);

} // namespace soc
