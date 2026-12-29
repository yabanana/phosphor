#include "rendergraph/barrier_plan.h"
#include "rendergraph/graph_budget.h"
#include "rendergraph/graph_dump.h"
#include "rendergraph/render_graph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <string>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

constexpr u32 kW = 1280;
constexpr u32 kH = 720;
constexpr u64 kFrameBytes = u64(kW) * kH * 4;

// The engine frame: forward clears drawable + depth, ImGui preserves the
// drawable.  Resource 0 = drawable, 1 = depth.
struct EngineFrame {
    RenderGraph graph;
    TextureRef  drawable;
    TextureRef  depth;
    u32         forward = 0;
    u32         imgui   = 0;

    EngineFrame() {
        drawable = graph.importTexture("drawable", {Format::BGRA8Unorm, kW, kH}, ImportOutput);
        TextureRef d = drawable;
        forward = graph.addPass("forward", PassType::Raster,
                                [&](PassBuilder& b) {
                                    depth = b.createTexture("depth", {Format::Depth32Float, kW, kH});
                                    d = b.writeColor(d, 0, LoadIntent::Clear);
                                    depth = b.writeDepth(depth, LoadIntent::Clear);
                                },
                                nullptr);
        imgui = graph.addPass("imgui", PassType::Raster,
                              [&](PassBuilder& b) {
                                  d = b.writeColor(d, 0, LoadIntent::Preserve);
                                  b.setSideEffect();
                              },
                              nullptr);
    }
};

size_t count(const std::string& s, char ch) { return size_t(std::count(s.begin(), s.end(), ch)); }

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

} // namespace

TEST_CASE("bandwidth: a fused frame stores the drawable once, a memoryless depth is free") {
    EngineFrame f;
    const BandwidthEstimate b = estimateBandwidth(f.graph, compile(f.graph));
    CHECK(b.total.readBytes == 0);
    CHECK(b.total.writeBytes == kFrameBytes);
    CHECK(b.resources[f.drawable.resource].writeBytes == kFrameBytes);
    CHECK(b.resources[f.depth.resource].total() == 0);
    // The last pass that uses the drawable pays for its store.
    CHECK(b.passes[f.forward].total() == 0);
    CHECK(b.passes[f.imgui].writeBytes == kFrameBytes);
}

TEST_CASE("bandwidth: without fusion the drawable is stored twice and loaded once") {
    EngineFrame f;
    const BandwidthEstimate b = estimateBandwidth(f.graph, compile(f.graph, {.fuseRasterPasses = false}));
    CHECK(b.passes[f.forward].writeBytes == kFrameBytes);
    CHECK(b.passes[f.imgui].readBytes == kFrameBytes);
    CHECK(b.passes[f.imgui].writeBytes == kFrameBytes);
    CHECK(b.total.total() == 3 * kFrameBytes);
    CHECK(b.resources[f.depth.resource].total() == 0);
}

TEST_CASE("bandwidth: a group loads for its first user, once, and every sample of an attachment moves") {
    RenderGraph g;
    TextureRef  colour =
        g.importTexture("colour", {Format::RGBA16Float, 64, 32, 1, 1, 4}, ImportContentsDefined | ImportOutput);
    TextureRef  other  = g.importTexture("other", {Format::R8Unorm, 64, 32, 1, 1, 4}, ImportOutput);
    const auto  draw   = [&](const char* name, bool usesColour) {
        g.addPass(name, PassType::Raster, [&](PassBuilder& b) {
            if (usesColour) colour = b.writeColor(colour, 0, LoadIntent::Preserve);
            other = b.writeColor(other, 1, other.version ? LoadIntent::Preserve : LoadIntent::Clear);
        }, nullptr);
    };
    draw("other only", false);
    draw("first", true);
    draw("second", true);
    draw("other again", false);
    const CompiledGraph c = compile(g);
    REQUIRE(c.renderGroups.size() == 1);
    const BandwidthEstimate b      = estimateBandwidth(g, c);
    constexpr u64           kColour = 64 * 32 * 8 * 4, kOther = 64 * 32 * 4;
    CHECK(b.passes[0].total() == 0);
    CHECK(b.passes[1].readBytes == kColour);
    CHECK(b.passes[1].writeBytes == 0);
    CHECK(b.passes[2].readBytes == 0);
    CHECK(b.passes[2].writeBytes == kColour);
    CHECK(b.passes[3].writeBytes == kOther);
    CHECK(b.total.total() == 2 * kColour + kOther);
}

TEST_CASE("bandwidth: a shader access moves the whole buffer, a culled pass nothing") {
    constexpr u64 kMiB = 1024 * 1024;
    RenderGraph g;
    BufferRef buf = g.importBuffer("data", {kMiB}, ImportContentsDefined);
    BufferRef out;
    g.addPass("compute", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(buf, Usage::ShaderRead, StageDispatch);
                  out = b.write(b.createBuffer("out", {3 * kMiB}), Usage::ShaderWrite, StageDispatch);
                  b.setSideEffect();
              },
              nullptr);
    g.addPass("dead", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(buf, Usage::ShaderRead, StageDispatch);
                  b.write(b.createBuffer("unused", {kMiB}), Usage::ShaderWrite, StageDispatch);
              },
              nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.order == std::vector<u32>{0});
    const BandwidthEstimate b = estimateBandwidth(g, c);
    CHECK(b.passes[0].readBytes == kMiB);
    CHECK(b.passes[0].writeBytes == 3 * kMiB);
    CHECK(b.passes[1].total() == 0);
    CHECK(b.total.readBytes == kMiB);
    CHECK(b.resources[buf.resource].readBytes == kMiB);
    CHECK(b.resources[out.resource].writeBytes == 3 * kMiB);
}

TEST_CASE("dump: a stage has the name of the error messages") {
    RenderGraph g;
    BufferRef weights;
    g.addPass("write", PassType::Compute, [&](PassBuilder& b) {
        weights = b.write(b.createBuffer("weights", {64}), Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    g.addPass("network", PassType::External, [&](PassBuilder& b) {
        b.read(weights, Usage::ShaderRead, StageExternal);
        b.setSideEffect();
    }, nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    const std::string waits = stagesName(StageDispatch) + "->" + stagesName(StageExternal);
    CHECK(waits.find("ml") != std::string::npos);
    CHECK(dumpGraphviz(g, c).find("barrier queue " + waits) != std::string::npos);
}

TEST_CASE("dump: graphviz of the engine frame has clusters, flags and totals") {
    EngineFrame f;
    CompiledGraph c = compile(f.graph);
    Barrier barrier;
    barrier.scope        = BarrierScope::Queue;
    barrier.afterStages  = StageFragment;
    barrier.beforeStages = StageVertex;
    barrier.aliasing     = true;
    c.barriers           = {PassBarriers{0, {barrier}}};
    Placement pl;
    pl.resource = f.depth.resource;
    pl.offset   = 4096;
    pl.size     = 1024;
    pl.aliased  = true;
    c.aliasing.placements    = {pl};
    c.aliasing.heapSize      = 1024 * 1024;
    c.aliasing.unaliasedSize = 2 * 1024 * 1024;

    const std::string dot = dumpGraphviz(f.graph, c);
    CHECK(dot.rfind("digraph RenderGraph {", 0) == 0);
    CHECK(contains(dot, "rankdir=LR"));
    CHECK(contains(dot, "forward"));
    CHECK(contains(dot, "imgui"));
    CHECK(contains(dot, "cluster_group0"));
    CHECK(contains(dot, "render pass 0 1280x720"));
    CHECK_FALSE(contains(dot, "cluster_group1"));
    CHECK(contains(dot, "[memoryless]"));
    CHECK(contains(dot, "[imported]"));
    CHECK(contains(dot, "[aliased @4096]"));
    CHECK(contains(dot, "BGRA8Unorm"));
    CHECK(contains(dot, "load=Clear store=Store"));
    CHECK(contains(dot, "barrier queue fragment->vertex alias"));
    CHECK(contains(dot, "3.516 MiB write"));   // 1280*720*4 bytes
    CHECK(contains(dot, "1.000 MiB aliased"));
    CHECK(contains(dot, "2.000 MiB unaliased"));
    CHECK(contains(dot, "T2 M5 Max 569.0 GB/s [measured]"));      // OPT-1.5 tier lines
    CHECK(contains(dot, "M3 base 100.0 GB/s [NOT measured, external]"));
    CHECK(contains(dot, "lint: no findings"));
    CHECK(contains(dot, "DRAM R 0.000 / W 3.516 MiB"));          // bytes on the pass box
    CHECK(count(dot, '{') == count(dot, '}'));
    CHECK(dot == dumpGraphviz(f.graph, c)); // deterministic
}

TEST_CASE("dump: names are escaped and culled passes are dashed") {
    RenderGraph g;
    BufferRef out;
    g.addPass("say \"hi\" \\ there", PassType::Compute,
              [&](PassBuilder& b) {
                  out = b.createBuffer("buf\"x", {64});
                  out = b.write(out, Usage::ShaderWrite, StageDispatch);
                  b.setSideEffect();
              },
              nullptr);
    g.addPass("orphan", PassType::Compute,
              [&](PassBuilder& b) {
                  BufferRef t = b.createBuffer("t", {64});
                  b.write(t, Usage::ShaderWrite, StageDispatch);
              },
              nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    const std::string dot = dumpGraphviz(g, c);
    CHECK(contains(dot, "say \\\"hi\\\" \\\\ there"));
    CHECK(contains(dot, "buf\\\"x@1"));
    CHECK_FALSE(contains(dot, "say \"hi\""));
    CHECK(contains(dot, "style=dashed"));
    CHECK(contains(dot, "culled"));
    CHECK(count(dot, '{') == count(dot, '}'));
}

TEST_CASE("dump: an attachment shows the load and store of its render pass, in a culled pass the load alone") {
    RenderGraph      g;
    const TextureDesc desc{Format::RGBA8Unorm, 8, 8};
    const TextureRef out = g.importTexture("out", desc, ImportContentsDefined | ImportOutput);
    g.addPass("live", PassType::Raster, [&](PassBuilder& b) {
        b.writeColor(out, 0, LoadIntent::Preserve);
        b.writeColor(b.createTexture("discarded", desc), 1, LoadIntent::Discard);
        b.writeColor(b.createTexture("cleared", desc), 2, LoadIntent::Clear);
    }, nullptr);
    const TextureRef unused = g.importTexture("unused", desc, ImportContentsDefined);
    g.addPass("culled", PassType::Raster,
              [&](PassBuilder& b) { b.writeColor(unused, 0, LoadIntent::Preserve); }, nullptr);
    const std::string dot = dumpGraphviz(g, compile(g));
    CHECK(contains(dot, "p0 -> r0_v1 [label=\"ColorAttachment load=Load store=Store\"];"));
    CHECK(contains(dot, "p0 -> r1_v1 [label=\"ColorAttachment load=DontCare store=DontCare\"];"));
    CHECK(contains(dot, "p0 -> r2_v1 [label=\"ColorAttachment load=Clear store=DontCare\"];"));
    CHECK(contains(dot, "p1 -> r3_v1 [label=\"ColorAttachment load=Load\", style=dashed"));
}

TEST_CASE("dump: cross-queue syncs are drawn as event edges") {
    RenderGraph g;
    BufferRef s, r;
    const BufferRef out = g.importBuffer("out", {256}, ImportOutput | ImportPerFrame);
    g.addPass("seed", PassType::Compute, [&](PassBuilder& b) {
        s = b.write(b.createBuffer("S", {4096}), Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    g.addPass("reduce", PassType::Compute, Queue::AsyncCompute, [&](PassBuilder& b) {
        b.read(s, Usage::ShaderRead, StageDispatch);
        r = b.write(b.createBuffer("R", {256}), Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    g.addPass("consume", PassType::Compute, [&](PassBuilder& b) {
        b.read(r, Usage::ShaderRead, StageDispatch);
        b.write(out, Usage::ShaderWrite, StageDispatch);
    }, nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.queueSyncs.size() == 2);
    const std::string dot = dumpGraphviz(g, c);
    CHECK(dot.find("p0 -> p1 [label=\"event 1\"") != std::string::npos);
    CHECK(dot.find("p1 -> p2 [label=\"event 2\"") != std::string::npos);
    CHECK(dot.find("async") != std::string::npos);
    CHECK(dot.find("[imported, per-frame]") != std::string::npos);
}
