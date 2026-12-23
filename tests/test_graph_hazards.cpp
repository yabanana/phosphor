#include "graph_hazard_oracle.h"
#include "rendergraph/barrier_plan.h"

#include <doctest/doctest.h>

#include <algorithm>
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

CompiledGraph compileForOracle(const RenderGraph& g, CompileOptions options = {}) {
    static const Sizer sizer;
    options.sizer = &sizer;
    return compile(g, options);
}

std::array<FrameGraph, 3> threeFrames(const RenderGraph& g, const CompiledGraph& c) {
    return {{{&g, &c}, {&g, &c}, {&g, &c}}};
}

// Every pass of these graphs has a side effect: nothing is culled.
void addPass(RenderGraph& g, const char* name, PassType type, const RenderGraph::SetupFn& setup) {
    g.addPass(name, type, [&](PassBuilder& b) {
        b.setSideEffect();
        setup(b);
    }, {});
}

// A raster pass needs an attachment.
void clearDummy(PassBuilder& b) { b.writeColor(b.createTexture("dummy", kTexture), 0, LoadIntent::Clear); }

constexpr u32 kPersistent = ImportContentsDefined | ImportOutput;
constexpr u32 kPerFrame   = ImportPerFrame | ImportOutput;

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

std::string describe(std::optional<u32> kind, const std::vector<Shape>& passes) {
    static constexpr const char* kUses[] = {"-", "read@vertex", "read@fragment", "read@dispatch", "write", "readwrite"};
    std::string s = !kind ? "transient" : (*kind & ImportPerFrame) ? "per-frame" : "persistent";
    for (const Shape& p : passes) {
        s += p.type == PassType::Raster ? " | raster " : " | compute ";
        s += kUses[static_cast<int>(p.texture)];
        if (p.next != Use::None) s += std::string(", next ") + kUses[static_cast<int>(p.next)];
    }
    return s;
}

struct Counts {
    u32         compiled = 0, violating = 0;
    std::string first; // the first violating graph
};

// Every graph of `passCount` passes over one texture, or over a previous/next pair exchanged every frame.
// `erased` removes the barriers of one scope from the compiled result (negative control).
Counts enumerate(u32 passCount, bool swappedPair, std::optional<BarrierScope> erased = {},
                 const CompileOptions& options = {}) {
    // nullopt: transient; otherwise the import flags.
    const std::vector<std::optional<u32>> kinds =
        swappedPair ? std::vector<std::optional<u32>>{kPersistent}
                    : std::vector<std::optional<u32>>{std::nullopt, kPersistent, kPersistent | ImportPerFrame};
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
                    if (shape.type == PassType::Raster && slot == 0) clearDummy(b);
                }, {});
            }

            CompiledGraph c = compileForOracle(g, options);
            if (!c.ok) continue;
            ++counts.compiled;
            if (erased) {
                for (PassBarriers& at : c.barriers)
                    std::erase_if(at.barriers, [&](const Barrier& b) { return b.scope == *erased; });
            }
            if (conflictsOrdered(threeFrames(g, c), swaps)) continue;
            if (counts.violating++ == 0) counts.first = describe(kind, passes);
        }
    }
    return counts;
}

} // namespace

TEST_CASE("rf.05.oracle_controls") {
    const Counts all = enumerate(3, false);
    INFO(all.first);
    CHECK(all.compiled == 1672);
    CHECK(all.violating == 0);
    CHECK(enumerate(3, false, BarrierScope::Queue).violating == 1113);
    CHECK(enumerate(3, false, BarrierScope::Encoder).violating == 304);
}

TEST_CASE("rf.05.exhaustive") {
    const Counts oneTexture = enumerate(4, false);
    INFO(oneTexture.first);
    CHECK(oneTexture.compiled == 15008);
    CHECK(oneTexture.violating == 0);

    const Counts swappedPair = enumerate(3, true);
    INFO(swappedPair.first);
    CHECK(swappedPair.compiled == 12167);
    CHECK(swappedPair.violating == 0);

    const CompileOptions minimal{.aliasPolicy = AliasPolicy::Coloring, .barrierPolicy = BarrierPolicy::Minimal};
    CHECK(enumerate(3, false, {}, minimal).violating == 0);
}

// Graphs whose conflicting accesses the planned barriers of their own resource do not all order.
TEST_CASE("rf.05.witnesses") {
    SUBCASE("W1 persistent texture read at a second stage") {
        RenderGraph g;
        TextureRef  h = g.importTexture("H", kTexture, kPersistent);
        addPass(g, "read", PassType::Compute,
                [&](PassBuilder& b) { b.read(h, Usage::ShaderRead, StageDispatch); });
        addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
            b.read(h, Usage::ShaderRead, StageVertex);
            clearDummy(b);
        });
        addPass(g, "write", PassType::Compute, [&](PassBuilder& b) { b.write(h, Usage::ShaderWrite, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("W2 swapped pair with a side that is only read") {
        RenderGraph g;
        TextureRef  previous = g.importTexture("previous", kTexture, kPersistent);
        TextureRef  next     = g.importTexture("next", kTexture, kPersistent);
        addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
            b.read(previous, Usage::ShaderRead, StageVertex);
            clearDummy(b);
        });
        addPass(g, "write", PassType::Compute,
                [&](PassBuilder& b) { b.write(next, Usage::ShaderWrite, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        const SwappedPair swaps[] = {{previous.resource, next.resource}};
        CHECK(conflictsOrdered(threeFrames(g, c), swaps));
    }

    SUBCASE("W3 two transients used inside one render group do not share bytes") {
        RenderGraph g;
        TextureRef  a, k, other;
        addPass(g, "clearA", PassType::Raster, [&](PassBuilder& b) {
            a = b.writeColor(b.createTexture("A", kTexture), 0, LoadIntent::Clear);
        });
        addPass(g, "sampleA", PassType::Raster, [&](PassBuilder& b) {
            b.read(a, Usage::ShaderRead, StageFragment);
            k = b.writeColor(b.createTexture("K", kTexture), 0, LoadIntent::Clear);
        });
        addPass(g, "clearB", PassType::Raster, [&](PassBuilder& b) {
            other = b.writeColor(b.createTexture("B", kTexture), 1, LoadIntent::Clear);
        });
        addPass(g, "use", PassType::Compute, [&](PassBuilder& b) {
            b.read(other, Usage::ShaderRead, StageDispatch);
            b.read(k, Usage::ShaderRead, StageDispatch);
        });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        REQUIRE(c.groupOfPosition[1] == c.groupOfPosition[2]);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("W4 two shader writes of one buffer do not fuse into one render group") {
        RenderGraph g;
        BufferRef   s = g.importBuffer("S", {256}, kPerFrame);
        for (const u32 slot : {0u, 1u}) {
            addPass(g, slot == 0 ? "first" : "second", PassType::Raster, [&](PassBuilder& b) {
                b.writeColor(b.createTexture(slot == 0 ? "c0" : "c1", kTexture), slot, LoadIntent::Clear);
                s = b.write(s, Usage::ShaderWrite, StageFragment);
            });
        }
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(c.groupOfPosition[0] != c.groupOfPosition[1]);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("a shader write does not join a group that has the resource attached") {
        RenderGraph g;
        TextureRef  a = g.importTexture("A", kTexture, kPerFrame | ImportContentsDefined), k;
        addPass(g, "read", PassType::Raster, [&](PassBuilder& b) {
            k = b.writeColor(b.createTexture("K", kTexture), 0, LoadIntent::Clear);
            b.readColor(a, 1);
        });
        addPass(g, "write", PassType::Raster, [&](PassBuilder& b) {
            k = b.writeColor(k, 0, LoadIntent::Preserve);
            a = b.write(a, Usage::ShaderWrite, StageFragment);
        });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(c.groupOfPosition[0] != c.groupOfPosition[1]);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("a pass reads a buffer at a later stage than it writes it, then another pass rewrites it") {
        RenderGraph g;
        BufferRef   x = g.importBuffer("X", {256}, kPersistent);
        addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
            b.read(x, Usage::ShaderRead, StageMesh);
            x = b.write(x, Usage::ShaderWrite, StageObject);
            clearDummy(b);
        });
        addPass(g, "rewrite", PassType::Compute,
                [&](PassBuilder& b) { b.write(x, Usage::ShaderWrite, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("W5 the heap outlives a graph change") {
        RenderGraph x;
        TextureRef  t;
        addPass(x, "write", PassType::Compute, [&](PassBuilder& b) {
            t = b.write(b.createTexture("T", kTexture), Usage::ShaderWrite, StageDispatch);
        });
        addPass(x, "read", PassType::Compute, [&](PassBuilder& b) { b.read(t, Usage::ShaderRead, StageDispatch); });
        RenderGraph y;
        TextureRef  u;
        addPass(y, "clear", PassType::Raster, [&](PassBuilder& b) {
            u = b.writeColor(b.createTexture("U", kTexture), 0, LoadIntent::Clear);
        });
        addPass(y, "sample", PassType::Raster, [&](PassBuilder& b) {
            b.read(u, Usage::ShaderRead, StageFragment);
            clearDummy(b);
        });
        const CompiledGraph cx = compileForOracle(x), cy = compileForOracle(y);
        REQUIRE(cx.ok);
        REQUIRE(cy.ok);
        const FrameGraph frames[] = {{&x, &cx}, {&y, &cy}, {&y, &cy}};
        CHECK(conflictsOrdered(frames));
    }

    SUBCASE("W6 persistent texture read at Blit and Object") {
        RenderGraph g;
        TextureRef  h = g.importTexture("H", kTexture, kPersistent);
        addPass(g, "copy", PassType::Blit, [&](PassBuilder& b) { b.read(h, Usage::CopySrc, StageBlit); });
        addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
            b.read(h, Usage::ShaderRead, StageObject);
            clearDummy(b);
        });
        addPass(g, "write", PassType::Compute, [&](PassBuilder& b) { b.write(h, Usage::ShaderWrite, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("W7 swapped pair read before the pass that writes it") {
        RenderGraph g;
        TextureRef  previous = g.importTexture("previous", kTexture, kPersistent);
        TextureRef  next     = g.importTexture("next", kTexture, kPersistent);
        BufferRef   r        = g.importBuffer("R", {256}, kPerFrame);
        addPass(g, "first", PassType::Compute, [&](PassBuilder& b) {
            b.read(previous, Usage::ShaderRead, StageDispatch);
            r = b.write(r, Usage::ShaderWrite, StageDispatch);
        });
        addPass(g, "second", PassType::Compute, [&](PassBuilder& b) {
            b.read(r, Usage::ShaderRead, StageDispatch);
            b.read(previous, Usage::ShaderRead, StageDispatch);
            b.write(next, Usage::ShaderWrite, StageDispatch);
        });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        const SwappedPair swaps[] = {{previous.resource, next.resource}};
        CHECK(conflictsOrdered(threeFrames(g, c), swaps));
    }

    SUBCASE("a transient written in one encoder and read in the next") {
        RenderGraph g;
        TextureRef  a;
        addPass(g, "clear", PassType::Raster, [&](PassBuilder& b) {
            a = b.writeColor(b.createTexture("A", kTexture), 0, LoadIntent::Clear);
        });
        addPass(g, "read", PassType::Compute, [&](PassBuilder& b) { b.read(a, Usage::ShaderRead, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }
}

// Tile memory orders attachments only: two stages that read one texture in a render group are both waited for.
TEST_CASE("rf.40.minimal_group") {
    RenderGraph g;
    TextureRef  t, k;
    addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
        t = b.write(b.createTexture("T", kTexture), Usage::ShaderWrite, StageDispatch);
    });
    for (const Stage stage : {StageFragment, StageVertex}) {
        addPass(g, stage == StageFragment ? "fragment" : "vertex", PassType::Raster, [&](PassBuilder& b) {
            b.read(t, Usage::ShaderRead, stage);
            if (!k.valid()) k = b.createTexture("K", kTexture);
            k = b.writeColor(k, 0, stage == StageFragment ? LoadIntent::Clear : LoadIntent::Preserve);
        });
    }
    addPass(g, "reuse", PassType::Compute, [&](PassBuilder& b) {
        b.write(b.createTexture("U", kTexture), Usage::ShaderWrite, StageDispatch);
    });
    const CompiledGraph c = compileForOracle(g, {.barrierPolicy = BarrierPolicy::Minimal});
    REQUIRE(c.ok);
    REQUIRE(c.groupOfPosition[1] == c.groupOfPosition[2]);
    REQUIRE(std::ranges::count(c.aliasing.placements, u64{0}, &Placement::offset) >= 2); // U reuses the bytes of T
    CHECK(conflictsOrdered(threeFrames(g, c)));
}

// The lighting history pairs (DI swaps reservoirs and surfaces, GI reservoirs only): the passes write `next` and read
// `previous`, which no planned barrier names.  The frame barrier orders the pair at every reading stage.
TEST_CASE("rf.95.swapped_lighting_history") {
    for (const bool di : {false, true}) {
        for (const bool drawReadsPrevious : {false, true}) {
            CAPTURE(di);
            CAPTURE(drawReadsPrevious);
            RenderGraph g;
            BufferRef   previous = g.importBuffer("previous reservoirs", {256}, kPersistent);
            BufferRef   next     = g.importBuffer("next reservoirs", {256}, ImportOutput);
            BufferRef   fresh    = g.importBuffer("candidates", {256}, kPerFrame);
            BufferRef   spatial  = g.importBuffer("spatial", {256}, kPerFrame);
            BufferRef   oldSurfaces, surfaces;
            std::vector<SwappedPair> swaps{{previous.resource, next.resource}};
            if (di) {
                oldSurfaces = g.importBuffer("previous surfaces", {256}, kPersistent);
                surfaces    = g.importBuffer("next surfaces", {256}, ImportNone);
                swaps.push_back({oldSurfaces.resource, surfaces.resource});
            }
            addPass(g, "guides", PassType::Compute, [&](PassBuilder& b) {
                fresh = b.write(fresh, Usage::ShaderWrite, StageDispatch);
                if (di) surfaces = b.write(surfaces, Usage::ShaderWrite, StageDispatch);
            });
            addPass(g, "temporal", PassType::Compute, [&](PassBuilder& b) {
                b.read(fresh, Usage::ShaderRead, StageDispatch);
                b.read(previous, Usage::ShaderRead, StageDispatch);
                if (di) {
                    b.read(oldSurfaces, Usage::ShaderRead, StageDispatch);
                    b.read(surfaces, Usage::ShaderRead, StageDispatch);
                }
                next = b.write(next, Usage::ShaderWrite, StageDispatch);
            });
            addPass(g, "spatial", PassType::Compute, [&](PassBuilder& b) {
                b.read(next, Usage::ShaderRead, StageDispatch);
                if (di) b.read(surfaces, Usage::ShaderRead, StageDispatch);
                spatial = b.write(spatial, Usage::ShaderWrite, StageDispatch);
            });
            if (di) {
                addPass(g, "capture", PassType::Blit,
                        [&](PassBuilder& b) { b.read(surfaces, Usage::CopySrc, StageBlit); });
            }
            if (drawReadsPrevious) {
                addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
                    b.read(previous, Usage::ShaderRead, StageVertex);
                    clearDummy(b);
                });
            }
            const CompiledGraph c = compileForOracle(g);
            REQUIRE(c.ok);
            CHECK(conflictsOrdered(threeFrames(g, c), swaps));
        }
    }
}

TEST_CASE("rf.95.surfaces_alone_do_not_keep_the_guides") {
    for (const bool temporal : {false, true}) {
        CAPTURE(temporal);
        RenderGraph g;
        BufferRef   surfaces = g.importBuffer("next surfaces", {256}, ImportNone);
        BufferRef   next     = g.importBuffer("next reservoirs", {256}, ImportOutput);
        g.addPass("guides", PassType::Compute,
                  [&](PassBuilder& b) { surfaces = b.write(surfaces, Usage::ShaderWrite, StageDispatch); }, {});
        if (temporal) {
            g.addPass("temporal", PassType::Compute, [&](PassBuilder& b) {
                b.read(surfaces, Usage::ShaderRead, StageDispatch);
                next = b.write(next, Usage::ShaderWrite, StageDispatch);
            }, {});
        }
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(c.order.size() == (temporal ? 2 : 0));
    }
}