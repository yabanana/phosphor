#include "graph_hazard_oracle.h"

#include <doctest/doctest.h>

#include <array>
#include <optional>
#include <string>

using namespace phosphor;
using namespace phosphor::rg;
using namespace phosphor::rg::test;

namespace {

struct Sizer : ResourceSizer {
    SizeAlign textureSize(u32, const TextureDesc& d) const override { return {d.estimatedBytes(), 256}; }
    SizeAlign bufferSize(u32, const BufferDesc& d) const override { return {d.size, 256}; }
};

constexpr TextureDesc kTexture{Format::RGBA8Unorm, 64, 64};

CompiledGraph compileForOracle(const RenderGraph& g) {
    static const Sizer sizer;
    CompileOptions     options;
    options.sizer = &sizer;
    return compile(g, options);
}

std::array<FrameGraph, 3> threeFrames(const RenderGraph& g, const CompiledGraph& c) {
    return {{{&g, &c}, {&g, &c}, {&g, &c}}};
}

// --- Complete enumeration of a small domain ----------------------------------

enum class Use { None, ReadVertex, ReadFragment, ReadDispatch, Write, ReadWrite };

// What one pass does; `next` stays None without a swapped pair.
struct Shape {
    PassType type;
    Use      texture, next;
};

std::vector<Shape> passShapes(bool swappedPair) {
    std::vector<Shape> shapes;
    for (const PassType type : {PassType::Compute, PassType::Raster}) {
        const std::vector<Use> uses =
            type == PassType::Compute
                ? std::vector{Use::None, Use::ReadDispatch, Use::Write, Use::ReadWrite}
                : std::vector{Use::None, Use::ReadVertex, Use::ReadFragment, Use::Write, Use::ReadWrite};
        for (const Use use : uses) {
            if (!swappedPair) {
                shapes.push_back({type, use, Use::None});
            } else if (use != Use::Write && use != Use::ReadWrite) { // the previous side is read-only
                for (const Use next : uses) shapes.push_back({type, use, next});
            }
        }
    }
    return shapes;
}

void declareUse(PassBuilder& b, PassType type, TextureRef& t, Use use, u32& slot) {
    if (use == Use::None) return;
    if (!t.valid()) t = b.createTexture("T", kTexture);
    if (use == Use::ReadVertex) {
        b.read(t, Usage::ShaderRead, StageVertex);
    } else if (use == Use::ReadFragment) {
        b.read(t, Usage::ShaderRead, StageFragment);
    } else if (use == Use::ReadDispatch) {
        b.read(t, Usage::ShaderRead, StageDispatch);
    } else if (type == PassType::Raster) {
        t = b.writeColor(t, slot++, use == Use::ReadWrite ? LoadIntent::Preserve : LoadIntent::Clear);
    } else {
        if (use == Use::ReadWrite) b.read(t, Usage::ShaderRead, StageDispatch);
        t = b.write(t, Usage::ShaderWrite, StageDispatch);
    }
}

std::string describe(u32 importFlags, bool transient, const std::vector<Shape>& passes) {
    static constexpr const char* kUses[] = {"-", "read@vertex", "read@fragment", "read@dispatch", "write", "readwrite"};
    std::string s = transient ? "transient" : (importFlags & ImportPerFrame) ? "per-frame" : "persistent";
    for (const Shape& p : passes) {
        s += p.type == PassType::Raster ? " | raster " : " | compute ";
        s += kUses[static_cast<int>(p.texture)];
        s += std::string(" ") + kUses[static_cast<int>(p.next)];
    }
    return s;
}

struct Counts {
    u32         compiled = 0, violating = 0;
    std::string first; // the first violating graph
};

// Every graph of `passCount` passes over one texture, or over a previous/next pair exchanged every frame.
// `erased` removes the barriers of one scope from the compiled result (negative control).
Counts enumerate(u32 passCount, bool swappedPair, std::optional<BarrierScope> erased = {}) {
    constexpr u32 kImport = ImportContentsDefined | ImportOutput;
    // nullopt: transient; otherwise the import flags.
    const std::vector<std::optional<u32>> kinds =
        swappedPair ? std::vector<std::optional<u32>>{kImport}
                    : std::vector<std::optional<u32>>{std::nullopt, kImport, kImport | ImportPerFrame};
    const std::vector<Shape> shapes = passShapes(swappedPair);
    size_t combinations = 1;
    for (u32 p = 0; p < passCount; ++p) combinations *= shapes.size();

    Counts counts;
    for (const std::optional<u32>& kind : kinds) {
        for (size_t n = 0; n < combinations; ++n) {
            std::vector<Shape> passes;
            for (size_t rest = n; passes.size() < passCount; rest /= shapes.size())
                passes.push_back(shapes[rest % shapes.size()]);

            RenderGraph              g;
            TextureRef               texture, next;
            std::vector<SwappedPair> swaps;
            if (kind) texture = g.importTexture("T", kTexture, *kind);
            if (swappedPair) {
                next = g.importTexture("next", kTexture, *kind);
                swaps.push_back({texture.resource, next.resource});
            }
            for (const Shape& shape : passes) {
                g.addPass("pass", shape.type, [&](PassBuilder& b) {
                    u32 slot = 0;
                    b.setSideEffect();
                    declareUse(b, shape.type, texture, shape.texture, slot);
                    declareUse(b, shape.type, next, shape.next, slot);
                    // A raster pass needs an attachment.
                    if (shape.type == PassType::Raster && slot == 0)
                        b.writeColor(b.createTexture("dummy", kTexture), 0, LoadIntent::Clear);
                }, {});
            }

            CompiledGraph c = compileForOracle(g);
            if (!c.ok) continue;
            ++counts.compiled;
            if (erased) {
                for (PassBarriers& at : c.barriers)
                    std::erase_if(at.barriers, [&](const Barrier& b) { return b.scope == *erased; });
            }
            if (findHazards(threeFrames(g, c), swaps).empty()) continue;
            if (counts.violating++ == 0) counts.first = describe(kind.value_or(0), !kind, passes);
        }
    }
    return counts;
}

} // namespace

TEST_CASE("rf.05.oracle_controls") {
    const Counts today = enumerate(3, false);
    INFO(today.first);
    CHECK(today.compiled == 1672);
    CHECK(today.violating == 20);
    CHECK(enumerate(3, false, BarrierScope::Queue).violating == 1273);
    CHECK(enumerate(3, false, BarrierScope::Encoder).violating == 320);
}
