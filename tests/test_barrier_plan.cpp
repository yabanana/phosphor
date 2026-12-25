#include "rendergraph/aliasing.h"
#include "rendergraph/barrier_plan.h"
#include "rendergraph/optimizer/optimizer.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/scenario.h"
#include "rendergraph/timing_plan.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

constexpr Stages kGeometry = StageVertex | StageObject | StageMesh;

struct EncSpec {
    PassType type;
    u32      first;
    u32      last;
};

// Compiles `graph`, whose encoders the caller states: they decide the scope of the barriers.
CompiledGraph plan(const RenderGraph& graph, const std::vector<EncSpec>& encoders, const ResourceSizer* sizer = nullptr,
                   const CompileOptions& options = {}) {
    CompiledGraph c = compile(graph, options, sizer);
    REQUIRE(c.ok);
    REQUIRE(c.encoders.size() == encoders.size());
    for (size_t i = 0; i < encoders.size(); ++i) {
        CHECK(c.encoders[i].type == encoders[i].type);
        CHECK(c.encoders[i].firstPosition == encoders[i].first);
        CHECK(c.encoders[i].lastPosition == encoders[i].last);
    }
    return c;
}

TextureDesc colorDesc() { return {Format::RGBA8Unorm, 64, 64, 1, 1, 1}; }
TextureDesc depthDesc() { return {Format::Depth32Float, 64, 64, 1, 1, 1}; }
BufferDesc  bufDesc()   { return {1024}; }

} // namespace

TEST_CASE("barriers: stagesName") {
    CHECK(stagesName(StageNone) == "none");
    CHECK(stagesName(StageVertex) == "vertex");
    CHECK(stagesName(StageVertex | StageFragment) == "vertex|fragment");
    CHECK(stagesName(StageMachineLearning | StageAccelerationStructure | StageBlit | StageDispatch | StageMesh |
                     StageObject | StageTile | StageFragment | StageVertex) ==
          "vertex|fragment|tile|object|mesh|dispatch|blit|accel|ml");
    CHECK(stagesName(StageGeometry) == "vertex|object|mesh");
}

TEST_CASE("barriers: compute to compute in one encoder is an encoder-scope barrier") {
    RenderGraph g;
    BufferRef buf;
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        buf = b.write(b.createBuffer("buf", bufDesc()), Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, {});
    g.addPass("b", PassType::Compute, [&](PassBuilder& b) {
        b.read(buf, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 1}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    REQUIRE(c.barriers[0].barriers.size() == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Encoder);
    CHECK(b.afterStages == StageDispatch);
    CHECK(b.beforeStages == StageDispatch);
    CHECK_FALSE(b.aliasing);
    CHECK(b.resources == std::vector<u32>{0});
}

TEST_CASE("barriers: compute to raster fragment read waits in fragment at group start") {
    RenderGraph g;
    TextureRef tex;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("gen", PassType::Compute, [&](PassBuilder& b) {
        tex = b.write(b.createTexture("tex", colorDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("draw", PassType::Raster, [&](PassBuilder& b) {
        b.read(tex, Usage::ShaderRead, StageFragment);
        b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Raster, 1, 1}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageDispatch);
    CHECK(b.beforeStages == StageFragment);
}

TEST_CASE("barriers: raster to compute waits after fragment") {
    RenderGraph g;
    TextureRef tex;
    g.addPass("draw", PassType::Raster, [&](PassBuilder& b) {
        tex = b.writeColor(b.createTexture("tex", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("post", PassType::Compute, [&](PassBuilder& b) {
        b.read(tex, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Raster, 0, 0}, {PassType::Compute, 1, 1}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageFragment);
    CHECK(b.beforeStages == StageDispatch);
}

TEST_CASE("barriers: render to render shadow map sampled in fragment") {
    RenderGraph g;
    TextureRef shadow;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("shadow", PassType::Raster, [&](PassBuilder& b) {
        shadow = b.writeDepth(b.createTexture("shadow", depthDesc()), LoadIntent::Clear);
    }, {});
    g.addPass("lit", PassType::Raster, [&](PassBuilder& b) {
        b.read(shadow, Usage::ShaderRead, StageFragment);
        b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Raster, 0, 0}, {PassType::Raster, 1, 1}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageFragment);
    CHECK(b.beforeStages == StageFragment);
    CHECK(c.ok);
}

TEST_CASE("barriers: blit upload then fragment sampling") {
    RenderGraph g;
    TextureRef tex;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("upload", PassType::Blit, [&](PassBuilder& b) {
        tex = b.write(b.createTexture("tex", colorDesc()), Usage::CopyDst, StageBlit);
    }, {});
    g.addPass("draw", PassType::Raster, [&](PassBuilder& b) {
        b.read(tex, Usage::ShaderRead, StageFragment);
        b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Raster, 1, 1}});
    REQUIRE(c.barriers.size() == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageBlit);
    CHECK(b.beforeStages == StageFragment);
}

TEST_CASE("barriers: WAR uses the reader's stages on the after side") {
    RenderGraph g;
    BufferRef buf = g.importBuffer("buf", bufDesc(), ImportContentsDefined | ImportPerFrame);
    g.addPass("reader", PassType::Raster, [&](PassBuilder& b) {
        b.read(buf, Usage::ShaderRead, StageVertex);
        b.writeColor(b.createTexture("scratch", colorDesc()), 0, LoadIntent::Clear);
        b.setSideEffect();
    }, {});
    g.addPass("writer", PassType::Compute, [&](PassBuilder& b) {
        b.write(buf, Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Raster, 0, 0}, {PassType::Compute, 1, 1}});
    REQUIRE(c.dependencies.size() == 1);
    CHECK(c.dependencies[0].kind == DepKind::WAR);
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageVertex);
    CHECK(b.beforeStages == StageDispatch);
}

TEST_CASE("barriers: WAW uses the writer's stages") {
    RenderGraph g;
    BufferRef buf;
    g.addPass("w1", PassType::Compute, [&](PassBuilder& b) {
        buf = b.write(b.createBuffer("buf", bufDesc()), Usage::ShaderWrite, StageDispatch);
        b.setSideEffect(); // keep w1 live: nothing reads its version
    }, {});
    g.addPass("w2", PassType::Compute, [&](PassBuilder& b) {
        b.write(buf, Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 1}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].barriers[0].scope == BarrierScope::Encoder);
    CHECK(c.barriers[0].barriers[0].afterStages == StageDispatch);
}

TEST_CASE("barriers: passes fused in one render group need no barrier") {
    RenderGraph g;
    TextureRef tex;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("gbuf", PassType::Raster, [&](PassBuilder& b) {
        tex = b.writeColor(b.createTexture("tex", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("light", PassType::Raster, [&](PassBuilder& b) {
        b.readColor(tex, 0);
        b.writeColor(target, 1, LoadIntent::Clear);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Raster, 0, 1}});
    CHECK(c.dependencies.size() == 1);
    CHECK(c.barriers.empty());
    CHECK(c.ok);
}

TEST_CASE("barriers: dependencies at one position merge into one barrier") {
    RenderGraph g;
    BufferRef x, y;
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
        y = b.write(b.createBuffer("y", bufDesc()), Usage::ShaderWrite, StageBlit);
    }, {});
    g.addPass("b", PassType::Raster, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageFragment);
        b.read(x, Usage::ShaderRead, StageFragment);
        b.writeColor(b.createTexture("scratch", colorDesc()), 0, LoadIntent::Clear);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Raster, 1, 1}});
    REQUIRE(c.barriers.size() == 1);
    REQUIRE(c.barriers[0].barriers.size() == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == (StageDispatch | StageBlit));
    CHECK(b.beforeStages == StageFragment);
    CHECK(b.resources == std::vector<u32>{0, 1});
}

TEST_CASE("barriers: consumers inside a group are hoisted to its start and merged") {
    RenderGraph g;
    BufferRef x, y;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
        y = b.write(b.createBuffer("y", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("r1", PassType::Raster, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageVertex);
        target = b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    g.addPass("r2", PassType::Raster, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageFragment);
        b.writeColor(target, 0, LoadIntent::Preserve);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Raster, 1, 2}});
    REQUIRE(c.barriers.size() == 1);
    CHECK(c.barriers[0].position == 1);
    REQUIRE(c.barriers[0].barriers.size() == 1);
    CHECK(c.barriers[0].barriers[0].beforeStages == (StageVertex | StageFragment));
    CHECK(c.barriers[0].barriers[0].resources == std::vector<u32>{1, 2}); // target = 0
}

TEST_CASE("barriers: aliased first use gets an aliasing barrier with the union of stages") {
    RenderGraph g;
    BufferRef t1;
    TextureRef t2;
    BufferRef out = g.importBuffer("out", bufDesc(), ImportOutput | ImportPerFrame);
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        t1 = b.write(b.createBuffer("t1", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("b", PassType::Compute, [&](PassBuilder& b) {
        b.read(t1, Usage::ShaderRead, StageDispatch);
        b.write(out, Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("c", PassType::Raster, [&](PassBuilder& b) {
        t2 = b.writeColor(b.createTexture("t2", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("d", PassType::Compute, [&](PassBuilder& b) {
        b.read(t2, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const EstimatedSizer sizer;
    const CompiledGraph  c = plan(g, {{PassType::Compute, 0, 1}, {PassType::Raster, 2, 2}, {PassType::Compute, 3, 3}},
                                  &sizer);
    // resource ids: out = 0, t1 = 1, t2 = 2
    REQUIRE(c.aliasing.placements.size() == 2);
    REQUIRE(rangesIntersect(c.aliasing.placements[0], c.aliasing.placements[1]));

    // Position 2: aliasing barrier before the render encoder.
    REQUIRE(c.barriersAt(2).size() == 1);
    const Barrier& b = c.barriersAt(2)[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.aliasing);
    CHECK(b.afterStages == StageDispatch);
    CHECK(b.beforeStages == StageFragment);
    CHECK(b.resources == std::vector<u32>{2});

    // Nothing held t1's bytes before it in the frame.
    CHECK(c.barriersAt(0).empty());
}

TEST_CASE("barriers: aliasing inside a compute encoder needs no queue barrier") {
    RenderGraph g;
    BufferRef t1, t3;
    BufferRef out = g.importBuffer("out", bufDesc(), ImportOutput | ImportPerFrame);
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        t1 = b.write(b.createBuffer("t1", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("b", PassType::Compute, [&](PassBuilder& b) {
        b.read(t1, Usage::ShaderRead, StageDispatch);
        b.write(out, Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("c", PassType::Compute, [&](PassBuilder& b) {
        t3 = b.write(b.createBuffer("t3", bufDesc()), Usage::ShaderWrite, StageBlit);
        b.setSideEffect();
    }, {});
    const EstimatedSizer sizer;
    const CompiledGraph  c = plan(g, {{PassType::Compute, 0, 2}}, &sizer);
    REQUIRE(c.aliasing.heapSize == 1024); // t3 reuses the bytes of t1
    REQUIRE(c.barriersAt(2).size() == 1); // a queue barrier does not wait for its own encoder
    const Barrier& b = c.barriersAt(2)[0];
    CHECK(b.scope == BarrierScope::Encoder);
    CHECK(b.aliasing);
    CHECK(b.afterStages == StageDispatch);
    CHECK(b.beforeStages == StageBlit);
}

TEST_CASE("barriers: cross-queue dependencies become queue syncs and no barriers") {
    RenderGraph g;
    BufferRef x, y;
    g.addPass("g0", PassType::Compute, Queue::Graphics, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("async", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageDispatch);
        y = b.write(b.createBuffer("y", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("g2", PassType::Compute, Queue::Graphics, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Compute, 1, 1}, {PassType::Compute, 2, 2}});
    CHECK(c.barriers.empty());
    REQUIRE(c.queueSyncs.size() == 2);
    CHECK(c.queueSyncs[0].signalAfterPosition == 0);
    CHECK(c.queueSyncs[0].waitBeforePosition == 1);
    CHECK(c.queueSyncs[0].value == 1);
    CHECK(c.queueSyncs[1].signalAfterPosition == 1);
    CHECK(c.queueSyncs[1].waitBeforePosition == 2);
    CHECK(c.queueSyncs[1].value == 2);
}

TEST_CASE("barriers: a consumer waits only for the highest value of the other queue") {
    RenderGraph g;
    BufferRef x, y, z;
    g.addPass("g0", PassType::Compute, Queue::Graphics, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("a1", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageDispatch);
        y = b.write(b.createBuffer("y", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("a2", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageDispatch);
        z = b.write(b.createBuffer("z", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("g3", PassType::Compute, Queue::Graphics, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageDispatch);
        b.read(z, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Compute, 1, 1}, {PassType::Compute, 2, 2},
                                     {PassType::Compute, 3, 3}});
    REQUIRE(c.queueSyncs.size() == 3);
    CHECK(c.queueSyncs[0].waitBeforePosition == 1);
    CHECK(c.queueSyncs[0].value == 1);
    CHECK(c.queueSyncs[1].waitBeforePosition == 2);
    CHECK(c.queueSyncs[1].value == 1);
    CHECK(c.queueSyncs[2].signalAfterPosition == 2);
    CHECK(c.queueSyncs[2].waitBeforePosition == 3);
    CHECK(c.queueSyncs[2].value == 3);
}

TEST_CASE("barriers: a render group waits before its first pass and signals after its last") {
    RenderGraph g;
    BufferRef   x, y;
    TextureRef  target = g.importTexture("target", colorDesc(), ImportOutput);
    g.addPass("produce", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("open", PassType::Raster, [&](PassBuilder& b) {
        y      = b.write(b.createBuffer("y", bufDesc()), Usage::ShaderWrite, StageFragment);
        target = b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    g.addPass("join", PassType::Raster, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageFragment);
        b.writeColor(target, 0, LoadIntent::Preserve);
    }, {});
    g.addPass("consume", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 1);
    REQUIRE(c.queueSyncs.size() == 2);
    CHECK(c.queueSyncs[0].waitBeforePosition == 1);
    CHECK(c.queueSyncs[1].signalAfterPosition == 2);
}

TEST_CASE("barriers: same-queue dependencies produce no queue sync") {
    RenderGraph g;
    BufferRef x;
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        x = b.write(b.createBuffer("x", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("b", PassType::Compute, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 1}});
    CHECK(c.queueSyncs.empty());
}

TEST_CASE("barriers: tile stages are promoted (accepted by Metal but ineffective)") {
    RenderGraph g;
    TextureRef tex;
    TextureRef target = g.importTexture("target", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("gen", PassType::Raster, [&](PassBuilder& b) {
        tex = b.createTexture("tex", colorDesc());
        tex = b.write(tex, Usage::ShaderWrite, StageTile); // e.g. a tile shader store
        b.writeColor(b.createTexture("scratch", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("use", PassType::Raster, [&](PassBuilder& b) {
        b.read(tex, Usage::ShaderRead, StageTile);
        b.writeColor(target, 0, LoadIntent::Clear);
    }, {});
    const CompiledGraph c = plan(g, {{PassType::Raster, 0, 0}, {PassType::Raster, 1, 1}});
    REQUIRE(c.ok);
    REQUIRE(c.barriers.size() == 1);
    const Barrier& b = c.barriers[0].barriers[0];
    CHECK(b.scope == BarrierScope::Queue);
    CHECK(b.afterStages == StageFragment);  // Tile -> Fragment
    CHECK(b.beforeStages == kGeometry);     // Tile -> Vertex|Object|Mesh
}

TEST_CASE("barriers: raster stages in a compute pass are refused at declaration") {
    RenderGraph g;
    BufferRef buf;
    g.addPass("a", PassType::Compute, [&](PassBuilder& b) {
        buf = b.write(b.createBuffer("buf", {1024}), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("b", PassType::Compute, [&](PassBuilder& b) {
        b.read(buf, Usage::ShaderRead, StageFragment); // nonsensical for a compute pass
        b.setSideEffect();
    }, {});
    const CompiledGraph c = compileOrder(g);
    CHECK_FALSE(c.ok);
    REQUIRE_FALSE(c.errors.empty());
    CHECK(c.errors.back().find("fragment") != std::string::npos);
}

TEST_CASE("barriers: compute encoders are split at queue sync points (full compile)") {
    // Graphics: seed (0) and an independent pass (1) share a compute run;
    // async reduce (2) needs seed; graphics consume (3) needs reduce.
    RenderGraph g;
    BufferRef seed, reduced;
    g.addPass("seed", PassType::Compute, [&](PassBuilder& b) {
        seed = b.write(b.createBuffer("S", {4096}), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("independent", PassType::Compute, [&](PassBuilder& b) {
        b.write(b.createBuffer("X", {4096}), Usage::ShaderWrite, StageDispatch);
        b.setSideEffect();
    }, {});
    g.addPass("reduce", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(seed, Usage::ShaderRead, StageDispatch);
        reduced = b.write(b.createBuffer("R", {256}), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("consume", PassType::Compute, [&](PassBuilder& b) {
        b.read(reduced, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    CHECK(c.order == std::vector<u32>{0, 1, 2, 3});
    REQUIRE(c.queueSyncs.size() == 2);
    CHECK(c.queueSyncs[0].signalAfterPosition == 0);
    CHECK(c.queueSyncs[0].waitBeforePosition == 2);
    CHECK(c.queueSyncs[1].signalAfterPosition == 2);
    CHECK(c.queueSyncs[1].waitBeforePosition == 3);
    // seed signals after itself: the graphics run [seed, independent] is cut.
    REQUIRE(c.encoders.size() == 4);
    for (u32 i = 0; i < 4; ++i) {
        CHECK(c.encoders[i].firstPosition == i);
        CHECK(c.encoders[i].lastPosition == i);
        CHECK(c.encoderOfPosition[i] == i);
    }
    CHECK(c.encoders[2].queue == Queue::AsyncCompute);
    // Cross-queue dependencies are events, not barriers.
    CHECK(c.barriers.empty());
}

TEST_CASE("rf.40.first_on_queue") {
    RenderGraph g;
    BufferRef x = g.importBuffer("x", bufDesc(), ImportOutput | ImportPerFrame);
    BufferRef y = g.importBuffer("y", bufDesc(), ImportOutput | ImportPerFrame);
    g.addPass("produce", PassType::Compute,
              [&](PassBuilder& b) { x = b.write(x, Usage::ShaderWrite, StageDispatch); }, {});
    g.addPass("async", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(x, Usage::ShaderRead, StageDispatch);
        y = b.write(y, Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("consume", PassType::Compute, [&](PassBuilder& b) {
        b.read(y, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.order.size() == 3);
    CHECK(firstOnQueue(c, 0));
    CHECK(firstOnQueue(c, 1));
    CHECK_FALSE(firstOnQueue(c, 2));
}

TEST_CASE("barriers: a compute run ends before a wait and after a signal, and nowhere else") {
    RenderGraph g;
    BufferRef   first, last;
    const auto  compute = [&](const char* name, Queue queue, const RenderGraph::SetupFn& setup) {
        g.addPass(name, PassType::Compute, queue, [&](PassBuilder& b) {
            setup(b);
            b.setSideEffect();
        }, {});
    };
    const auto nothing = [](PassBuilder&) {};
    const auto write   = [](PassBuilder& b) {
        return b.write(b.createBuffer("buffer", bufDesc()), Usage::ShaderWrite, StageDispatch);
    };
    compute("async before", Queue::AsyncCompute, [&](PassBuilder& b) { first = write(b); });
    compute("1", Queue::Graphics, nothing);
    compute("2 signals", Queue::Graphics, [&](PassBuilder& b) { last = write(b); });
    compute("3", Queue::Graphics, nothing);
    compute("4", Queue::Graphics, nothing);
    compute("5 waits", Queue::Graphics, [&](PassBuilder& b) { b.read(first, Usage::ShaderRead, StageDispatch); });
    compute("6", Queue::Graphics, nothing);
    compute("async after", Queue::AsyncCompute,
            [&](PassBuilder& b) { b.read(last, Usage::ShaderRead, StageDispatch); });
    const CompiledGraph c = plan(g, {{PassType::Compute, 0, 0}, {PassType::Compute, 1, 2}, {PassType::Compute, 3, 4},
                                     {PassType::Compute, 5, 6}, {PassType::Compute, 7, 7}});
    CHECK(c.encoderOfPosition == std::vector<u32>{0, 1, 1, 2, 2, 3, 3, 4});
}

// ---------------------------------------------------------------------------
// OPT-1.4: BarrierPolicy::Minimal
// ---------------------------------------------------------------------------

namespace {

const Barrier* findBarrier(const CompiledGraph& c, u32 position, BarrierScope scope, bool aliasing) {
    for (const Barrier& b : c.barriersAt(position)) if (b.scope == scope && b.aliasing == aliasing) return &b;
    return nullptr;
}

// Minimal plans no barrier that Conservative does not, and none that waits for more.
// Returns the number of barriers it narrows or leaves out.
u32 compareBarriers(const CompiledGraph& cons, const CompiledGraph& mini, std::vector<std::string>* changes = nullptr,
                    const RenderGraph* g = nullptr) {
    u32 changed = 0, common = 0, planned = 0;
    for (const PassBarriers& pb : mini.barriers) planned += static_cast<u32>(pb.barriers.size());
    for (const PassBarriers& pb : cons.barriers) {
        for (const Barrier& x : pb.barriers) {
            const Barrier* y = findBarrier(mini, pb.position, x.scope, x.aliasing);
            if (y) {
                ++common;
                CHECK((y->afterStages & ~x.afterStages) == 0);
                CHECK((y->beforeStages & ~x.beforeStages) == 0);
                CHECK(std::ranges::includes(x.resources, y->resources));
                if (y->afterStages == x.afterStages) continue;
            }
            ++changed;
            if (changes) {
                changes->push_back("pos " + std::to_string(pb.position) + " (" +
                                   g->passes()[cons.order[pb.position]].name + ")" +
                                   (x.scope == BarrierScope::Queue ? " queue " : " encoder ") +
                                   (x.aliasing ? "alias " : "") + stagesName(x.afterStages) + " -> " +
                                   stagesName(y ? y->afterStages : StageNone));
            }
        }
    }
    CHECK(common == planned);
    return changed;
}

} // namespace

TEST_CASE("barriers minimal: compute to raster alias waits only for the ordered-last raster read") {
    // A (compute) writes t1; B (raster) reads t1 in fragment; C (raster) first
    // uses t2 placed over t1.  A is ordered before B by B's RAW barrier, so C
    // needs no dispatch stage.
    RenderGraph g;
    BufferRef t1;
    TextureRef t2;
    TextureRef out = g.importTexture("out", colorDesc(), ImportOutput | ImportPerFrame);
    g.addPass("A", PassType::Compute, [&](PassBuilder& b) {
        t1 = b.write(b.createBuffer("t1", bufDesc()), Usage::ShaderWrite, StageDispatch);
    }, {});
    g.addPass("B", PassType::Raster, [&](PassBuilder& b) {
        b.read(t1, Usage::ShaderRead, StageFragment);
        b.writeColor(out, 0, LoadIntent::Clear);
    }, {});
    g.addPass("C", PassType::Raster, [&](PassBuilder& b) {
        t2 = b.writeColor(b.createTexture("t2", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("D", PassType::Compute, [&](PassBuilder& b) {
        b.read(t2, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const std::vector<EncSpec> encoders = {
        {PassType::Compute, 0, 0}, {PassType::Raster, 1, 1}, {PassType::Raster, 2, 2}, {PassType::Compute, 3, 3}};
    const EstimatedSizer sizer;
    const CompiledGraph  conservative = plan(g, encoders, &sizer);
    const CompiledGraph  minimal      = plan(g, encoders, &sizer, {.barrierPolicy = BarrierPolicy::Minimal});
    const Barrier* c = findBarrier(conservative, 2, BarrierScope::Queue, true);
    const Barrier* m = findBarrier(minimal, 2, BarrierScope::Queue, true);
    REQUIRE(c);
    REQUIRE(m);
    CHECK(c->afterStages == (StageDispatch | StageFragment));
    CHECK(m->afterStages == StageFragment);
    CHECK(m->beforeStages == c->beforeStages);
    CHECK(m->resources == c->resources);
    CHECK_FALSE(findBarrier(minimal, 0, BarrierScope::Queue, false));
    CHECK(compareBarriers(conservative, minimal) == 1);
}

TEST_CASE("barriers minimal: first uses are planned in the order of the frame, not of the resources") {
    RenderGraph g;
    for (const Stage stage : {StageDispatch, StageDispatch, StageBlit}) {
        g.addPass("write", stage == StageBlit ? PassType::Blit : PassType::Compute, [&](PassBuilder& b) {
            b.write(b.createBuffer("t", bufDesc()), stage == StageBlit ? Usage::CopyDst : Usage::ShaderWrite, stage);
            b.setSideEffect();
        }, {});
    }
    const EstimatedSizer sizer;
    const CompiledGraph  c = compile(g, {.order = {0, 2, 1}, .barrierPolicy = BarrierPolicy::Minimal}, &sizer);
    REQUIRE(c.ok);
    // The copy already waits for the first dispatch: the last pass needs to wait for the copy alone.
    const Barrier* last = findBarrier(c, 2, BarrierScope::Encoder, true);
    REQUIRE(last);
    CHECK(last->afterStages == StageBlit);
}

namespace {

struct Lcg {
    u64 state;
    u32 next() { state = state * 6364136223846793005ull + 1442695040888963407ull; return static_cast<u32>(state >> 33); }
    u32 below(u32 n) { return next() % n; }
};

// Deterministic random graphs: raster / compute / blit passes creating
// transients and reading or rewriting earlier ones.
void buildRandomGraph(RenderGraph& g, u64 seed, u32 passCount) {
    Lcg rng{seed};
    std::vector<BufferRef> bufs;
    std::vector<TextureRef> texs;
    BufferRef persistent = g.importBuffer("persistent", bufDesc(), ImportContentsDefined | ImportOutput);
    for (u32 i = 0; i < passCount; ++i) {
        const u32 kind = rng.below(3);
        const PassType type = kind == 0 ? PassType::Raster : kind == 1 ? PassType::Compute : PassType::Blit;
        const Stages readStage = type == PassType::Raster ? (rng.below(2) ? StageFragment : StageVertex)
                                 : type == PassType::Compute ? StageDispatch : StageBlit;
        const u32 reads = rng.below(3);
        const u32 pickB = bufs.empty() ? 0 : rng.below(static_cast<u32>(bufs.size()));
        const u32 pickT = texs.empty() ? 0 : rng.below(static_cast<u32>(texs.size()));
        const bool rewrite = !bufs.empty() && type != PassType::Raster && rng.below(4) == 0;
        const bool usePersistent = rng.below(5) == 0;
        const bool big = rng.below(3) == 0;
        g.addPass("p" + std::to_string(i), type, [&](PassBuilder& b) {
            for (u32 k = 0; k < reads; ++k) {
                if (k == 0 && !bufs.empty() && !(rewrite)) b.read(bufs[pickB], Usage::ShaderRead, readStage);
                else if (k == 1 && !texs.empty() && type != PassType::Blit) {
                    b.read(texs[pickT], Usage::ShaderRead, type == PassType::Compute ? StageDispatch : StageFragment);
                }
            }
            if (usePersistent && type == PassType::Compute) {
                persistent = b.write(persistent, Usage::ShaderWrite, StageDispatch);
            } else if (usePersistent) {
                b.read(persistent, Usage::ShaderRead, readStage);
            }
            if (rewrite) {
                bufs[pickB] = b.write(bufs[pickB], Usage::ShaderWrite, type == PassType::Compute ? StageDispatch : StageBlit);
            }
            if (type == PassType::Raster) {
                TextureDesc d = colorDesc();
                if (big) d.width = 256;
                texs.push_back(b.writeColor(b.createTexture("t" + std::to_string(i), d), 0, LoadIntent::Clear));
            } else {
                BufferDesc d = bufDesc();
                if (big) d.size = 8192;
                bufs.push_back(b.write(b.createBuffer("b" + std::to_string(i), d), Usage::ShaderWrite,
                                       type == PassType::Compute ? StageDispatch : StageBlit));
            }
            b.setSideEffect();
        }, {});
    }
}

} // namespace

namespace {

// What every reader of a compiled graph relies on without checking it.
void checkComplete(const RenderGraph& g, const CompiledGraph& c) {
    const auto& passes = g.passes();
    REQUIRE(c.ok);
    REQUIRE(c.positionOfPass.size() == passes.size());
    REQUIRE(c.lifetimes.size() == g.resources().size());
    REQUIRE(c.memoryless.size() == g.resources().size());
    REQUIRE(c.groupOfPosition.size() == c.order.size());
    REQUIRE(c.encoderOfPosition.size() == c.order.size());
    const TimingPlan timing = buildTimingPlan(g, c, 1);
    REQUIRE(timing.unitOfPosition.size() == c.order.size());
    for (u32 pos = 0; pos < c.order.size(); ++pos) {
        const PassNode& pass = passes[c.order[pos]];
        CHECK(c.position(c.order[pos]) == pos);
        REQUIRE(c.encoderOfPosition[pos] < c.encoders.size());
        const EncoderPlan& encoder = c.encoders[c.encoderOfPosition[pos]];
        CHECK((encoder.firstPosition <= pos && pos <= encoder.lastPosition));
        CHECK(encoder.queue == pass.queue);
        CHECK(encoder.type == (pass.type == PassType::Blit ? PassType::Compute : pass.type));
        if (pass.type == PassType::External) CHECK(encoder.firstPosition == encoder.lastPosition);
        REQUIRE(timing.unitOfPosition[pos] < timing.units.size());
        const TimedUnit& unit = timing.units[timing.unitOfPosition[pos]];
        CHECK((unit.firstPosition <= pos && pos <= unit.lastPosition));
        CHECK((c.groupOfPosition[pos] != ~0u) == (pass.type == PassType::Raster));
        if (pass.type == PassType::Raster) REQUIRE(c.groupOfPosition[pos] < c.renderGroups.size());
        for (const Access& a : pass.accesses()) {
            CHECK((c.lifetimes[a.resource].first <= pos && pos <= c.lifetimes[a.resource].last));
            if (!isAttachment(a.usage)) continue;
            const RenderGroup& group = c.renderGroups[c.groupOfPosition[pos]];
            CHECK((group.firstPosition == encoder.firstPosition && group.lastPosition == encoder.lastPosition));
            CHECK(std::ranges::count(group.attachments, a.resource, &AttachmentPlan::resource) == 1);
        }
    }
    CHECK(std::ranges::is_sorted(c.barriers, std::ranges::less_equal{}, &PassBarriers::position));
    for (const PassBarriers& at : c.barriers) CHECK((at.position < c.order.size() && !at.barriers.empty()));
}

} // namespace

TEST_CASE("a graph that compiles is complete") {
    const EstimatedSizer sizer;
    for (u64 seed = 1; seed <= 300; ++seed) {
        RenderGraph g;
        buildRandomGraph(g, seed * 104729, 1 + static_cast<u32>(seed % 17));
        checkComplete(g, compile(g, {.fuseRasterPasses = seed % 2 == 0}, &sizer));
    }
    for (u32 index = 0; index < scenarioCount(); ++index) {
        RenderGraph g;
        const TextureRef drawable =
            g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
        Scenario s;
        std::string error;
        REQUIRE_MESSAGE(buildScenario(index, {}, g, drawable, s, {}, &error), error);
        checkComplete(g, compile(g, {}, &sizer));
    }
    RenderGraph g;
    TextureRef  image;
    g.addPass("culled", PassType::Raster, [&](PassBuilder& b) {
        b.writeColor(b.createTexture("unused", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    g.addPass("draw", PassType::Raster, [&](PassBuilder& b) {
        image = b.writeColor(b.createTexture("image", colorDesc()), 0, LoadIntent::Clear);
    }, {});
    for (const char* name : {"framework", "framework again"}) {
        g.addPass(name, PassType::External, [&](PassBuilder& b) {
            b.read(image, Usage::ShaderRead, StageExternal);
            b.setSideEffect();
        }, {});
    }
    g.addPass("other queue", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(image, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, {});
    const CompiledGraph c = compile(g, {}, &sizer);
    REQUIRE(c.culled(0));
    checkComplete(g, c);
    checkComplete(RenderGraph{}, compile(RenderGraph{}, {}, &sizer));
}

TEST_CASE("barriers minimal: random graphs, stages are a subset of conservative") {
    EstimatedSizer sizer;
    u32 graphs = 0, changed = 0, total = 0;
    for (u64 seed = 1; seed <= 300; ++seed) {
        RenderGraph g;
        buildRandomGraph(g, seed * 7919, 4 + static_cast<u32>(seed % 14));
        const CompiledGraph ca = compile(g, {}, &sizer);
        const CompiledGraph cm = compile(g, {.barrierPolicy = BarrierPolicy::Minimal}, &sizer);
        if (!ca.ok) continue;
        REQUIRE(cm.ok);
        ++graphs;
        for (const PassBarriers& pb : ca.barriers) total += static_cast<u32>(pb.barriers.size());
        changed += compareBarriers(ca, cm);
    }
    CHECK(graphs > 150);
    std::printf("  random graphs: %u graphs, %u barriers, %u narrowed\n", graphs, total, changed);
    CHECK(changed > 0);
}

TEST_CASE("barriers minimal: OPT-1 scenarios, 1 to 3 views") {
    EstimatedSizer sizer;
    for (u32 index = 0; index < scenarioCount(); ++index) {
        for (u32 views = 1; views <= 3; ++views) {
            RenderGraph g;
            const TextureRef drawable = g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
            Scenario s;
            ScenarioParams params;
            params.views = views;
            std::string error;
            REQUIRE_MESSAGE(buildScenario(index, params, g, drawable, s, {}, &error), error);
            const CompiledGraph ca = compile(g, {}, &sizer);
            const CompiledGraph cm = compile(g, {.barrierPolicy = BarrierPolicy::Minimal}, &sizer);
            REQUIRE(ca.ok);
            REQUIRE(cm.ok);
            std::vector<std::string> changes;
            u32 total = 0;
            for (const PassBarriers& pb : ca.barriers) total += static_cast<u32>(pb.barriers.size());
            const u32 changed = compareBarriers(ca, cm, &changes, &g);
            std::printf("  scenario %u (%s) views %u: %u of %u barriers narrowed\n", index, scenarioName(index), views,
                        changed, total);
            if (views == 1) for (const std::string& c : changes) std::printf("      %s\n", c.c_str());
        }
    }
}

TEST_CASE("F9: AS imports order descriptor write, build and traversal with exact stages") {
    RenderGraph g;
    auto descriptors = g.importBuffer("RT descriptors", {7200}, ImportPerFrame);
    auto blas = g.importAccelerationStructure("RT BLAS", 4096, ImportContentsDefined);
    auto tlas = g.importAccelerationStructure("RT TLAS", 8192, ImportPerFrame);
    g.addPass("instances", PassType::Compute, [&](PassBuilder& b) {
        descriptors = b.write(descriptors, Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    g.addPass("build", PassType::Compute, [&](PassBuilder& b) {
        b.read(descriptors, Usage::ShaderRead, StageAccelerationStructure);
        b.read(blas, Usage::ShaderRead, StageAccelerationStructure);
        tlas = b.write(tlas, Usage::ShaderWrite, StageAccelerationStructure);
    }, nullptr);
    g.addPass("trace", PassType::Compute, [&](PassBuilder& b) {
        b.read(tlas, Usage::ShaderRead, StageDispatch);
        b.read(blas, Usage::ShaderRead, StageDispatch);
        b.setSideEffect();
    }, nullptr);
    const auto c = plan(g, {{PassType::Compute, 0, 2}});
    bool descriptorsReady = false, traversalReady = false;
    for (const auto& point : c.barriers) for (const auto& barrier : point.barriers) {
        descriptorsReady |= (barrier.afterStages & StageDispatch) && (barrier.beforeStages & StageAccelerationStructure);
        traversalReady |= (barrier.afterStages & StageAccelerationStructure) && (barrier.beforeStages & StageDispatch);
    }
    CHECK(descriptorsReady);
    CHECK(traversalReady);
    CHECK(g.resources()[tlas.resource].kind == ResourceKind::AccelerationStructure);
    CHECK(g.resources()[tlas.resource].imported);
}

TEST_CASE("F9: AS writes cannot silently use dispatch instead of the AS stage") {
    RenderGraph g;
    auto tlas = g.importAccelerationStructure("TLAS", 1024, ImportOutput);
    g.addPass("invalid build", PassType::Compute, [&](PassBuilder& b) {
        tlas = b.write(tlas, Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    CHECK_FALSE(compileOrder(g).ok);
}
