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

std::string describe(bool imported, const std::vector<Shape>& passes) {
    static constexpr const char* kUses[] = {"-", "read@vertex", "read@fragment", "read@dispatch", "write", "readwrite"};
    std::string s = imported ? "persistent" : "transient";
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

// Every graph of `passCount` passes over one texture, transient or persistent, or over a persistent previous/next pair
// exchanged every frame.
// `erased` removes the barriers of one scope from the compiled result (negative control).
Counts enumerate(u32 passCount, bool swappedPair, std::optional<BarrierScope> erased = {},
                 const CompileOptions& options = {}) {
    const std::vector<Shape> shapes = passShapes(swappedPair);
    size_t combinations = 1;
    for (u32 p = 0; p < passCount; ++p) combinations *= shapes.size();

    Counts counts;
    for (const bool imported : {false, true}) {
        if (swappedPair && !imported) continue;
        for (size_t n = 0; n < combinations; ++n) {
            std::vector<Shape> passes;
            for (size_t rest = n; passes.size() < passCount; rest /= shapes.size())
                passes.push_back(shapes[rest % shapes.size()]);

            RenderGraph              g;
            TextureRef               texture, next;
            std::vector<SwappedPair> swaps;
            if (imported) texture = g.importTexture("T", kTexture, kPersistent);
            if (swappedPair) {
                next = g.importTexture("next", kTexture, kPersistent);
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
            if (counts.violating++ == 0) counts.first = describe(imported, passes);
        }
    }
    return counts;
}

} // namespace

TEST_CASE("rf.05.oracle_controls") {
    const Counts all = enumerate(3, false);
    INFO(all.first);
    CHECK(all.compiled == 943);
    CHECK(all.violating == 0);
    CHECK(enumerate(3, false, BarrierScope::Queue).violating == 633);
    CHECK(enumerate(3, false, BarrierScope::Encoder).violating == 174);
}

TEST_CASE("rf.05.exhaustive") {
    const Counts oneTexture = enumerate(4, false);
    INFO(oneTexture.first);
    CHECK(oneTexture.compiled == 8447);
    CHECK(oneTexture.violating == 0);

    const Counts swappedPair = enumerate(3, true);
    INFO(swappedPair.first);
    CHECK(swappedPair.compiled == 12167);
    CHECK(swappedPair.violating == 0);

    const CompileOptions minimal{.aliasPolicy = AliasPolicy::Coloring, .barrierPolicy = BarrierPolicy::Minimal};
    CHECK(enumerate(3, false, {}, minimal).violating == 0);
}

TEST_CASE("the hazard oracle reports a lost wait") {
    SUBCASE("at Fragment, behind a pass that waits at Object and Mesh") {
        RenderGraph g;
        TextureRef  h;
        BufferRef   p;
        addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
            h = b.write(b.createTexture("H", kTexture), Usage::ShaderWrite, StageDispatch);
            p = b.write(b.createBuffer("P", {256}), Usage::ShaderWrite, StageDispatch);
        });
        addPass(g, "mesh", PassType::Raster, [&](PassBuilder& b) {
            b.read(p, Usage::ShaderRead, StageObject | StageMesh);
            clearDummy(b);
        });
        addPass(g, "fullscreen", PassType::Raster, [&](PassBuilder& b) {
            b.read(h, Usage::ShaderRead, StageFragment);
            clearDummy(b);
        });
        CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
        REQUIRE(std::erase_if(c.barriers, [](const PassBarriers& at) { return at.position == 2; }) == 1);
        CHECK_FALSE(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("for an acceleration structure build") {
        RenderGraph g;
        BufferRef   tlas = g.importBuffer("TLAS", {256}, kPersistent);
        addPass(g, "build", PassType::Compute,
                [&](PassBuilder& b) { tlas = b.write(tlas, Usage::ShaderWrite, StageAccelerationStructure); });
        addPass(g, "trace", PassType::Compute, [&](PassBuilder& b) { b.read(tlas, Usage::ShaderRead, StageDispatch); });
        CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        CHECK(conflictsOrdered(threeFrames(g, c)));
        c.barriers.clear();
        CHECK_FALSE(conflictsOrdered(threeFrames(g, c)));
    }
}

// Graphs that the enumeration does not contain: render groups over several slots, two resources in one heap, Blit,
// Object and Mesh stages, a change of graph.
TEST_CASE("rf.05.witnesses") {
    SUBCASE("two transients used inside one render group do not share bytes") {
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

    SUBCASE("a pass that uses a buffer written in a render group does not join the group") {
        for (const bool rewrite : {false, true}) {
            CAPTURE(rewrite);
            RenderGraph g;
            BufferRef   s = g.importBuffer("S", {256}, kPersistent);
            TextureRef  k;
            addPass(g, "write", PassType::Raster, [&](PassBuilder& b) {
                k = b.writeColor(b.createTexture("K", kTexture), 0, LoadIntent::Clear);
                s = b.write(s, Usage::ShaderWrite, StageFragment);
            });
            addPass(g, "between", PassType::Raster,
                    [&](PassBuilder& b) { k = b.writeColor(k, 0, LoadIntent::Preserve); });
            addPass(g, "use", PassType::Raster, [&](PassBuilder& b) {
                b.writeColor(k, 0, LoadIntent::Preserve);
                if (rewrite) {
                    b.write(s, Usage::ShaderWrite, StageFragment);
                } else {
                    b.read(s, Usage::ShaderRead, StageFragment);
                }
            });
            const CompiledGraph c = compileForOracle(g);
            REQUIRE(c.ok);
            REQUIRE(c.groupOfPosition[0] == c.groupOfPosition[1]);
            CHECK(c.groupOfPosition[2] != c.groupOfPosition[0]);
            CHECK(conflictsOrdered(threeFrames(g, c)));
        }
    }

    SUBCASE("a shader write does not join a group that has the resource attached") {
        RenderGraph g;
        TextureRef  a = g.importTexture("A", kTexture, kPersistent), k;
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

    SUBCASE("a pass between two writers of a buffer reads it at one stage and writes it at another") {
        RenderGraph g;
        BufferRef   x = g.importBuffer("X", {256}, kPersistent);
        addPass(g, "write", PassType::Compute,
                [&](PassBuilder& b) { x = b.write(x, Usage::ShaderWrite, StageDispatch); });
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

    SUBCASE("the heap outlives a graph change") {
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

    SUBCASE("a persistent texture is read at Blit and at Object, then written") {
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

    SUBCASE("two buffers reuse the two halves of a larger one") {
        RenderGraph g;
        addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
            b.write(b.createBuffer("T", {512}), Usage::ShaderWrite, StageDispatch);
        });
        addPass(g, "reuse", PassType::Compute, [&](PassBuilder& b) {
            b.write(b.createBuffer("U", {256}), Usage::ShaderWrite, StageDispatch);
            b.write(b.createBuffer("V", {256}), Usage::CopyDst, StageBlit);
        });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        REQUIRE(c.aliasing.heapSize == 512);
        CHECK(conflictsOrdered(threeFrames(g, c)));
    }

    SUBCASE("the first use of a transient waits where its render encoder opens") {
        RenderGraph g;
        TextureRef  k = g.importTexture("K", kTexture, kPersistent);
        addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
            b.write(b.createTexture("T", kTexture), Usage::ShaderWrite, StageDispatch);
        });
        addPass(g, "open", PassType::Raster, [&](PassBuilder& b) { k = b.writeColor(k, 0, LoadIntent::Clear); });
        addPass(g, "join", PassType::Raster, [&](PassBuilder& b) {
            b.writeColor(k, 0, LoadIntent::Preserve);
            b.write(b.createTexture("U", kTexture), Usage::ShaderWrite, StageFragment);
        });
        const CompiledGraph c = compileForOracle(g);
        REQUIRE(c.ok);
        REQUIRE(c.groupOfPosition[1] == c.groupOfPosition[2]);
        REQUIRE(std::ranges::count(c.aliasing.placements, u64{0}, &Placement::offset) == 2); // U reuses the bytes of T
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

// "draw" waits for the dispatch of "write" only in its Fragment work, for X.  Its Vertex work can run beside the dispatch:
// U, over the bytes of A, B and C, waits for both.
TEST_CASE("barriers minimal: a wait at another stage of the pass is no evidence of order") {
    RenderGraph g;
    BufferRef   x = g.importBuffer("X", {256}, kPersistent);
    addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
        b.write(b.createBuffer("A", {256}), Usage::CopyDst, StageBlit);
        b.write(b.createBuffer("B", {256}), Usage::ShaderWrite, StageDispatch);
        x = b.write(x, Usage::ShaderWrite, StageDispatch);
    });
    addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageFragment);
        b.write(b.createBuffer("C", {256}), Usage::ShaderWrite, StageVertex);
        clearDummy(b);
    });
    addPass(g, "reuse", PassType::Compute, [&](PassBuilder& b) {
        b.write(b.createBuffer("U", {512}), Usage::ShaderWrite, StageDispatch);
    });
    const CompiledGraph c = compileForOracle(g, {.barrierPolicy = BarrierPolicy::Minimal});
    REQUIRE(c.ok);
    REQUIRE(c.aliasing.heapSize == 512);
    CHECK(conflictsOrdered(threeFrames(g, c)));
}

// "read" waits for "draw" only at Vertex, which writes Q.  The Fragment work of "draw" can still read Q then: U, over the
// bytes of Q, waits for it too.
TEST_CASE("barriers minimal: a wait for one stage of a use is no evidence of order for its other stage") {
    RenderGraph g;
    BufferRef   q;
    addPass(g, "write", PassType::Compute, [&](PassBuilder& b) {
        q = b.write(b.createBuffer("Q", {256}), Usage::ShaderWrite, StageDispatch);
    });
    addPass(g, "draw", PassType::Raster, [&](PassBuilder& b) {
        b.read(q, Usage::ShaderRead, StageFragment);
        q = b.write(q, Usage::ShaderWrite, StageVertex);
        clearDummy(b);
    });
    addPass(g, "read", PassType::Compute, [&](PassBuilder& b) { b.read(q, Usage::ShaderRead, StageDispatch); });
    addPass(g, "reuse", PassType::Compute, [&](PassBuilder& b) {
        b.write(b.createBuffer("U", {256}), Usage::ShaderWrite, StageDispatch);
    });
    const CompiledGraph c = compileForOracle(g, {.barrierPolicy = BarrierPolicy::Minimal});
    REQUIRE(c.ok);
    REQUIRE(c.aliasing.heapSize == 256);
    CHECK(conflictsOrdered(threeFrames(g, c)));
}
