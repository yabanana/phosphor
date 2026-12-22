#include "graph_hazard_oracle.h"
#include "rendergraph/barrier_plan.h"
#include "renderer/lighting_buffers.h"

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

CompiledGraph compileForOracle(const RenderGraph& g) {
    static const Sizer sizer;
    CompileOptions     options;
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

// "0:write H@dispatch -> 1:draw H@vertex": frame, pass, resource and stage of both accesses, then
// ", same group" and ", aliased" when they hold.
std::vector<std::string> hazardLines(std::span<const FrameGraph> frames, std::span<const SwappedPair> swaps = {}) {
    const auto text = [&](const HazardAccess& a) {
        const RenderGraph& g = *frames[a.frame].graph;
        return std::to_string(a.frame) + ":" + g.passes()[a.pass].name + " " + g.resources()[a.resource].name + "@" +
               stagesName(a.stage);
    };
    std::vector<std::string> lines;
    for (const Hazard& h : findHazards(frames, swaps)) {
        lines.push_back(text(h.first) + " -> " + text(h.second) + (h.sameGroup ? ", same group" : "") +
                        (h.aliased ? ", aliased" : ""));
    }
    return lines;
}

bool contains(const std::vector<std::string>& lines, const std::string& line) {
    return std::ranges::find(lines, line) != lines.end();
}

constexpr u32 kPersistent = ImportContentsDefined | ImportOutput;
constexpr u32 kPerFrame   = ImportPerFrame | ImportOutput;

// W6.  `covered` adds a per-frame buffer whose barrier also holds the Object read of H.
void buildObjectReader(RenderGraph& g, bool covered) {
    TextureRef h = g.importTexture("H", kTexture, kPersistent);
    BufferRef  p = g.importBuffer("P", {256}, kPerFrame);
    if (covered) {
        addPass(g, "prepare", PassType::Compute,
                [&](PassBuilder& b) { p = b.write(p, Usage::ShaderWrite, StageDispatch); });
    }
    addPass(g, "copy", PassType::Blit, [&](PassBuilder& b) { b.read(h, Usage::CopySrc, StageBlit); });
    addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
        b.read(h, Usage::ShaderRead, StageObject);
        if (covered) b.read(p, Usage::ShaderRead, StageObject | StageMesh);
        clearDummy(b);
    });
    addPass(g, "write", PassType::Compute, [&](PassBuilder& b) { b.write(h, Usage::ShaderWrite, StageDispatch); });
}

// W7.  `covered` adds a persistent buffer read by the first pass and rewritten before the second.
std::vector<SwappedPair> buildSwappedReader(RenderGraph& g, bool covered) {
    TextureRef previous = g.importTexture("previous", kTexture, kPersistent);
    TextureRef next     = g.importTexture("next", kTexture, kPersistent);
    BufferRef  r        = g.importBuffer("R", {256}, kPerFrame);
    BufferRef  k        = g.importBuffer("K", {256}, kPersistent);
    addPass(g, "first", PassType::Compute, [&](PassBuilder& b) {
        b.read(previous, Usage::ShaderRead, StageDispatch);
        if (covered) b.read(k, Usage::ShaderRead, StageDispatch);
        r = b.write(r, Usage::ShaderWrite, StageDispatch);
    });
    if (covered) {
        addPass(g, "rewrite", PassType::Compute,
                [&](PassBuilder& b) { b.write(k, Usage::ShaderWrite, StageDispatch); });
    }
    addPass(g, "second", PassType::Compute, [&](PassBuilder& b) {
        b.read(r, Usage::ShaderRead, StageDispatch);
        b.read(previous, Usage::ShaderRead, StageDispatch);
        b.write(next, Usage::ShaderWrite, StageDispatch);
    });
    return {{previous.resource, next.resource}};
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
                    if (shape.type == PassType::Raster && slot == 0) clearDummy(b);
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
            if (counts.violating++ == 0) counts.first = describe(kind, passes);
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

// The violations of today's planner: ticket 40 sets them to zero.
TEST_CASE("rf.05.exhaustive") {
    const Counts oneTexture = enumerate(4, false);
    INFO(oneTexture.first);
    CHECK(oneTexture.compiled == 15008);
    CHECK(oneTexture.violating == 364);

    const Counts swappedPair = enumerate(3, true);
    INFO(swappedPair.first);
    CHECK(swappedPair.compiled == 12167);
    CHECK(swappedPair.violating == 4850);
}

// Hazards of today's planner: ticket 40 removes them.
TEST_CASE("rf.05.witnesses") {
    SUBCASE("W1 persistent texture: only the stages of its first access wait for the previous frame") {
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
        CHECK(contains(hazardLines(threeFrames(g, c)), "0:write H@dispatch -> 1:draw H@vertex"));
    }

    SUBCASE("W2 swapped pair: the read-only side gets no barrier between frames") {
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
        const auto        lines   = hazardLines(threeFrames(g, c), swaps);
        CHECK(contains(lines, "0:write next@dispatch -> 1:draw previous@vertex"));
        CHECK(contains(lines, "0:draw previous@vertex -> 1:write next@dispatch"));
    }

    SUBCASE("no hazard: W3 two transients used inside one render group do not share bytes") {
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
        CHECK(hazardLines(threeFrames(g, c)).empty());
    }

    SUBCASE("no hazard: W4 two shader writes of one buffer do not fuse into one render group") {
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
        CHECK(hazardLines(threeFrames(g, c)).empty());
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
        const auto       lines    = hazardLines(frames);
        CHECK(contains(lines, "0:write T@dispatch -> 1:clear U@fragment, aliased"));
        CHECK(contains(lines, "0:read T@dispatch -> 1:clear U@fragment, aliased"));
    }

    SUBCASE("W6 persistent texture read at Blit and Object: the Object read does not wait") {
        RenderGraph g;
        buildObjectReader(g, false);
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(contains(hazardLines(threeFrames(g, c)), "0:write H@dispatch -> 1:draw H@object"));
    }

    SUBCASE("W7 swapped pair read before the pass that writes it") {
        RenderGraph         g;
        const auto          swaps = buildSwappedReader(g, false);
        const CompiledGraph c     = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(contains(hazardLines(threeFrames(g, c), swaps), "0:second next@dispatch -> 1:first previous@dispatch"));
    }

    SUBCASE("no hazard: a transient written in one encoder and read in the next") {
        RenderGraph g;
        TextureRef  a;
        addPass(g, "clear", PassType::Raster, [&](PassBuilder& b) {
            a = b.writeColor(b.createTexture("A", kTexture), 0, LoadIntent::Clear);
        });
        addPass(g, "read", PassType::Compute, [&](PassBuilder& b) { b.read(a, Usage::ShaderRead, StageDispatch); });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(hazardLines(threeFrames(g, c)).empty());
    }

    SUBCASE("no hazard: W6 covered by the barrier of another resource") {
        RenderGraph g;
        buildObjectReader(g, true);
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(hazardLines(threeFrames(g, c)).empty());
    }

    SUBCASE("no hazard: W7 covered by the barrier of another resource") {
        RenderGraph         g;
        const auto          swaps = buildSwappedReader(g, true);
        const CompiledGraph c     = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(hazardLines(threeFrames(g, c), swaps).empty());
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
    static const Sizer sizer;
    const CompiledGraph c = compile(g, {.sizer = &sizer, .barrierPolicy = BarrierPolicy::Minimal});
    REQUIRE(c.ok);
    REQUIRE(c.groupOfPosition[1] == c.groupOfPosition[2]);
    REQUIRE(std::ranges::count(c.aliasing.placements, u64{0}, &Placement::offset) >= 2); // U reuses the bytes of T
    CHECK(hazardLines(threeFrames(g, c)).empty());
}

// The lighting history pairs (DI swaps reservoirs and surfaces, GI reservoirs only): the passes write `next` and read
// `previous`, which the barrier planner leaves unsynchronised.  The queue barrier of the Dispatch writes covers it
// because every access is Dispatch (or a copy of this frame's side); the control reads `previous` at another stage.
TEST_CASE("rf.95.swapped_lighting_history") {
    for (const bool di : {false, true}) {
        for (const bool drawReadsPrevious : {false, true}) {
            CAPTURE(di);
            CAPTURE(drawReadsPrevious);
            const auto  plan = lightingBufferPlan(DirectLightingMode::ReSTIR, GiMode::Off);
            RenderGraph g;
            BufferRef   previous = g.importBuffer("previous reservoirs", {256}, kPersistent);
            BufferRef   next     = g.importBuffer("next reservoirs", {256}, ImportOutput);
            BufferRef   fresh    = g.importBuffer("candidates", {256}, kPerFrame);
            BufferRef   spatial  = g.importBuffer("spatial", {256}, kPerFrame);
            BufferRef   oldSurfaces, surfaces;
            std::vector<SwappedPair> swaps{{previous.resource, next.resource}};
            if (di) {
                oldSurfaces = g.importBuffer("previous surfaces", {256}, kPersistent);
                surfaces    = g.importBuffer("next surfaces", {256}, diSurfaceImport(plan));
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
            CHECK(hazardLines(threeFrames(g, c), swaps).empty() == !drawReadsPrevious);
        }
    }
}

TEST_CASE("rf.95.surfaces_alone_do_not_keep_the_guides") {
    const auto plan = lightingBufferPlan(DirectLightingMode::ReSTIR, GiMode::Off);
    for (const bool temporal : {false, true}) {
        CAPTURE(temporal);
        RenderGraph g;
        BufferRef   surfaces = g.importBuffer("next surfaces", {256}, diSurfaceImport(plan));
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
