#include "rendergraph/graph_budget.h"
#include "rendergraph/graph_dump.h"
#include "rendergraph/graph_lint.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/scenario.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

constexpr u32 kW = 640;
constexpr u32 kH = 360;

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

bool isError(const std::string& finding) { return finding.starts_with("error: "); }

bool anyFinding(const std::vector<std::string>& f, bool error, const std::string& what) {
    return std::ranges::any_of(f, [&](const std::string& x) { return isError(x) == error && contains(x, what); });
}

size_t errorCount(const std::vector<std::string>& f) { return size_t(std::ranges::count_if(f, isError)); }

// gbuffer (albedo + depth) -> light (drawable, reads albedo per pixel), one
// render group: albedo and depth are memoryless.  With `sampleAlbedo` a
// compute pass samples albedo afterwards: it must be stored.
struct Deferred {
    RenderGraph graph;
    TextureRef  drawable, albedo, depth;
    explicit Deferred(bool sampleAlbedo) {
        drawable = graph.importTexture("drawable", {Format::BGRA8Unorm, kW, kH}, ImportOutput);
        graph.addPass("gbuffer", PassType::Raster,
                      [&](PassBuilder& b) {
                          albedo = b.createTexture("albedo", {Format::RGBA8Unorm, kW, kH});
                          depth  = b.createTexture("depth", {Format::Depth32Float, kW, kH});
                          albedo = b.writeColor(albedo, 0, LoadIntent::Clear);
                          depth  = b.writeDepth(depth, LoadIntent::Clear);
                      },
                      nullptr);
        graph.addPass("light", PassType::Raster,
                      [&](PassBuilder& b) {
                          b.readColor(albedo, 0);
                          drawable = b.writeColor(drawable, 1, LoadIntent::Clear);
                      },
                      nullptr);
        if (sampleAlbedo) {
            graph.addPass("blur", PassType::Compute,
                          [&](PassBuilder& b) {
                              b.read(albedo, Usage::ShaderRead, StageDispatch);
                              b.setSideEffect();
                          },
                          nullptr);
        }
    }
};

// prepass (depth) -> hist (samples depth) -> forward (drawable, read-only
// depth) [-> post (samples depth again)].
struct SplitFrame {
    RenderGraph graph;
    TextureRef  drawable, depth;
    explicit SplitFrame(bool post) {
        drawable = graph.importTexture("drawable", {Format::BGRA8Unorm, kW, kH}, ImportOutput);
        graph.addPass("prepass", PassType::Raster,
                      [&](PassBuilder& b) {
                          depth = b.createTexture("depth", {Format::Depth32Float, kW, kH});
                          depth = b.writeDepth(depth, LoadIntent::Clear);
                      },
                      nullptr);
        graph.addPass("hist", PassType::Compute,
                      [&](PassBuilder& b) {
                          b.read(depth, Usage::ShaderRead, StageDispatch);
                          b.setSideEffect();
                      },
                      nullptr);
        graph.addPass("forward", PassType::Raster,
                      [&](PassBuilder& b) {
                          drawable = b.writeColor(drawable, 0, LoadIntent::Clear);
                          b.readDepth(depth);
                      },
                      nullptr);
        if (post) {
            graph.addPass("post", PassType::Compute,
                          [&](PassBuilder& b) {
                              b.read(depth, Usage::ShaderRead, StageDispatch);
                              b.setSideEffect();
                          },
                          nullptr);
        }
    }
};

} // namespace

TEST_CASE("lint: fused deferred frame is clean, memoryless attachments give no finding") {
    Deferred d(false);
    const CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 1);
    CHECK(c.memoryless[d.albedo.resource]);
    CHECK(c.memoryless[d.depth.resource]);
    CHECK(lintGraph(d.graph, c).empty());
}

TEST_CASE("lint: a stored transient explains why it is not memoryless") {
    Deferred d(true);
    const CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    const auto findings = lintGraph(d.graph, c);
    CHECK(errorCount(findings) == 0);
    REQUIRE(anyFinding(findings, false, "transient 'albedo'"));
    CHECK(anyFinding(findings, false, "read later as ShaderRead by pass 'blur'"));
    CHECK_FALSE(anyFinding(findings, false, "transient 'depth'"));
}

TEST_CASE("lint: a compute pass between two raster passes splits the group and is named") {
    SplitFrame f(false);
    const CompiledGraph c = compile(f.graph);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 2);
    const auto findings = lintGraph(f.graph, c);
    CHECK(errorCount(findings) == 0);
    REQUIRE(anyFinding(findings, false, "transient 'depth'"));
    CHECK(anyFinding(findings, false, "spans render groups 0/1 because pass 'hist' sits between them"));
    CHECK(anyFinding(findings, false, "loaded in group 1 (read-only attachment use)"));
    CHECK(anyFinding(findings, false, "stored by group 0 because read later as ShaderRead by pass 'hist'"));
}

TEST_CASE("lint: a read-only attachment stored again is a conservative note, not an error") {
    SplitFrame f(true);
    const CompiledGraph c = compile(f.graph);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 2);
    const AttachmentPlan* a = nullptr;
    for (const AttachmentPlan& p : c.renderGroups[1].attachments) {
        if (p.resource == f.depth.resource) a = &p;
    }
    REQUIRE(a);
    CHECK(a->readOnly);
    CHECK(a->store == StoreAction::Store);
    const auto findings = lintGraph(f.graph, c);
    CHECK(errorCount(findings) == 0);
    CHECK(anyFinding(findings, false, "stores read-only attachment 'depth'"));
    CHECK(anyFinding(findings, false, "pass 'post' reads it later"));
}

TEST_CASE("lint: an unjustified Store is an error (hand-built wrong plan)") {
    Deferred d(false);
    CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    REQUIRE(lintGraph(d.graph, c).empty());
    // Wrongly store the albedo at the end of the group: nothing reads it.
    c.memoryless[d.albedo.resource] = false;
    bool patched = false;
    for (AttachmentPlan& a : c.renderGroups[0].attachments) {
        if (a.resource == d.albedo.resource) {
            a.store = StoreAction::Store;
            patched = true;
        }
    }
    REQUIRE(patched);
    const auto findings = lintGraph(d.graph, c);
    CHECK(anyFinding(findings, true, "stores 'albedo'"));
    CHECK(anyFinding(findings, true, "no later pass reads that version"));
    CHECK(errorCount(lintGraph(d.graph, compile(d.graph))) == 0); // the planned stores never trigger it
}

TEST_CASE("lint: a missing Store and a memoryless attachment that loads are errors") {
    Deferred d(true);
    CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    for (AttachmentPlan& a : c.renderGroups[0].attachments) {
        if (a.resource == d.albedo.resource) a.store = StoreAction::DontCare;
    }
    CHECK(anyFinding(lintGraph(d.graph, c), true, "drops 'albedo'"));

    Deferred e(false);
    CompiledGraph c2 = compile(e.graph);
    REQUIRE(c2.ok);
    for (AttachmentPlan& a : c2.renderGroups[0].attachments) {
        if (a.resource == e.depth.resource) a.load = LoadIntent::Preserve;
    }
    CHECK(anyFinding(lintGraph(e.graph, c2), true, "'depth' is memoryless but"));
}

TEST_CASE("lint: the four scenarios have no error and every note names its reason") {
    for (u32 s = 0; s < scenarioCount(); ++s) {
        CAPTURE(s);
        RenderGraph g;
        Scenario sc;
        const TextureRef drawable =
            g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
        std::string error;
        REQUIRE_MESSAGE(buildScenario(s, {}, g, drawable, sc, {}, &error), error);
        const CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        const auto findings = lintGraph(g, c);
        CHECK(errorCount(findings) == 0);
        for (const std::string& f : findings) {
            CAPTURE(f);
            CHECK_FALSE(f.empty());
            if (contains(f, "is not memoryless")) {
                CHECK((contains(f, "loaded") || contains(f, "stored") ||
                       contains(f, "spans") || contains(f, "also used")));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// OPT-1.5 budget
// ---------------------------------------------------------------------------

TEST_CASE("budget: a frame is set against what each memory moves at 60 fps, and only one memory was measured") {
    GraphBudget frame;
    // 120 GB/s: too much for the M3 base alone.
    frame.traffic.total = {.readBytes = 1'500'000'000, .writeBytes = 500'000'000};
    const std::vector<std::string> lines = budgetSummaryLines(RenderGraph{}, frame);
    REQUIRE(lines.size() == 5);
    CHECK(contains(lines[0], "1430.51 MiB read + 476.84 MiB write = 1907.35 MiB"));
    const std::string external = " GB/s [NOT measured, external]: budget ";
    const std::string rest     = " MiB/frame at 60 fps, frame 1907.35 MiB = ";
    CHECK(lines[1] == "T0 M5 base 153.6" + external + "2441.41" + rest + "78.12%");
    CHECK(lines[2] == "T1 M5 Pro 307.0" + external + "4879.63" + rest + "39.09%");
    CHECK(lines[3] == "T2 M5 Max 569.0 GB/s [measured]: budget 9044.01" + rest + "21.09%");
    CHECK(lines[4] == "M3 base 100.0" + external + "1589.46" + rest + "120.00% OVER BUDGET");
}

TEST_CASE("budget: per-pass and per-resource bytes add up to the graph estimate") {
    Deferred d(true);
    const CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    const GraphBudget b = analyzeBudget(d.graph, c);
    u64 passes = 0, resources = 0;
    for (const Traffic& t : b.traffic.passes) passes += t.total();
    for (const Traffic& t : b.traffic.resources) resources += t.total();
    CHECK(passes == b.traffic.total.total());
    CHECK(resources == b.traffic.total.total());
    // drawable written once; albedo stored by the group and read by blur.
    const u64 drawable = u64(kW) * kH * 4;
    const u64 albedo   = u64(kW) * kH * 4;
    CHECK(b.traffic.total.writeBytes == drawable + albedo);
    CHECK(b.traffic.total.readBytes == albedo);
}

// ---------------------------------------------------------------------------
// OPT-1.7 SLC working set
// ---------------------------------------------------------------------------

TEST_CASE("slc: working sets above the estimate and adjacent reuse candidates") {
    constexpr u64 kMiB = 1024 * 1024;
    RenderGraph g;
    BufferRef src = g.importBuffer("src", {64 * kMiB}, ImportContentsDefined);
    BufferRef mid, big;
    g.addPass("reduce", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(src, Usage::ShaderRead, StageDispatch);
                  mid = b.createBuffer("mid", {1 * kMiB});
                  mid = b.write(mid, Usage::ShaderWrite, StageDispatch);
              },
              nullptr);
    g.addPass("shade", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(mid, Usage::ShaderRead, StageDispatch);
                  big = b.createBuffer("big", {80 * kMiB});
                  big = b.write(big, Usage::ShaderWrite, StageDispatch);
              },
              nullptr);
    g.addPass("sink", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(big, Usage::ShaderRead, StageDispatch);
                  b.setSideEffect();
              },
              nullptr);
    // A render pass works tile by tile: what it moves is not its working set.
    const TextureRef target = g.importTexture("target", {Format::RGBA8Unorm, 8192, 4096}, ImportOutput);
    g.addPass("draw", PassType::Raster, [&](PassBuilder& b) { b.writeColor(target, 0, LoadIntent::Clear); }, nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    const GraphBudget b = analyzeBudget(g, c);
    CHECK(b.traffic.passes[0].total() == 65 * kMiB);
    CHECK(b.traffic.passes[1].total() == 81 * kMiB);
    CHECK(b.traffic.passes[2].total() == 80 * kMiB);
    CHECK(b.traffic.passes[3].total() == 128 * kMiB);
    CHECK(b.aboveSlc == std::vector<u32>{1, 2});
    // reduce -> shade through the 1 MiB buffer fits; shade -> sink through 80 MiB does not.
    CHECK(b.reuse.size() == 1);
    if (b.reuse.empty()) return;
    CHECK(g.passes()[b.reuse[0].producer].name == "reduce");
    CHECK(g.passes()[b.reuse[0].consumer].name == "shade");
    CHECK(g.resources()[b.reuse[0].resource].name == "mid");
    CHECK(contains(budgetSummaryLines(g, b).back(), "consumer working set does NOT fit")); // shade moves 81 MiB
    // The printed lines say the SLC size is an estimate.
    bool saw = false;
    for (const std::string& l : budgetSummaryLines(g, b)) saw = saw || (contains(l, "SLC") && contains(l, "ESTIMATE"));
    CHECK(saw);
}

TEST_CASE("slc: a producer and a consumer on two queues are not a reuse candidate") {
    for (const Queue consumer : {Queue::Graphics, Queue::AsyncCompute}) {
        CAPTURE(int(consumer));
        RenderGraph g;
        BufferRef mid;
        g.addPass("produce", PassType::Compute,
                  [&](PassBuilder& b) {
                      mid = b.createBuffer("mid", {1024});
                      mid = b.write(mid, Usage::ShaderWrite, StageDispatch);
                  },
                  nullptr);
        g.addPass("consume", PassType::Compute, consumer,
                  [&](PassBuilder& b) {
                      b.read(mid, Usage::ShaderRead, StageDispatch);
                      b.setSideEffect();
                  },
                  nullptr);
        const CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        CHECK(analyzeBudget(g, c).reuse.size() == (consumer == Queue::Graphics ? 1u : 0u));
    }
}

TEST_CASE("slc: only the writer of the version that is read is a reuse candidate") {
    RenderGraph g;
    TextureRef target;
    g.addPass("base", PassType::Raster,
              [&](PassBuilder& b) {
                  target = b.createTexture("target", {Format::RGBA8Unorm, kW, kH});
                  target = b.writeColor(target, 0, LoadIntent::Clear);
              },
              nullptr);
    g.addPass("over", PassType::Raster,
              [&](PassBuilder& b) { target = b.writeColor(target, 0, LoadIntent::Preserve); }, nullptr);
    g.addPass("sample", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(target, Usage::ShaderRead, StageDispatch);
                  b.setSideEffect();
              },
              nullptr);
    const CompiledGraph c = compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 1); // both writers end at the same position
    const GraphBudget b = analyzeBudget(g, c);
    CHECK(b.reuse.size() == 1);
    for (const ReuseCandidate& r : b.reuse) CHECK(g.passes()[r.producer].name == "over");
}

TEST_CASE("slc: render passes fused in one group are not reuse candidates") {
    Deferred d(true);
    const CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    const GraphBudget b = analyzeBudget(d.graph, c);
    // gbuffer+light are one group: no pair inside it, but albedo (stored at the
    // group's end) is adjacent to its sampled read by blur.
    REQUIRE(b.reuse.size() == 1);
    CHECK(d.graph.passes()[b.reuse[0].producer].name == "gbuffer");
    CHECK(d.graph.passes()[b.reuse[0].consumer].name == "blur");
    CHECK(d.graph.resources()[b.reuse[0].resource].name == "albedo");
    CHECK(contains(budgetSummaryLines(d.graph, b).back(), "consumer working set fits")); // blur moves the albedo alone
}

TEST_CASE("dump: lint findings, bytes per pass and budget lines reach the graph") {
    Deferred d(true);
    const CompiledGraph c = compile(d.graph);
    REQUIRE(c.ok);
    const std::string dot = dumpGraphviz(d.graph, c);
    CHECK(contains(dot, "lint: 1 finding(s)"));
    CHECK(contains(dot, "transient 'albedo'"));
    CHECK(contains(dot, "SLC reuse candidate: 'gbuffer' -> 'blur' via 'albedo'"));
    CHECK(contains(dot, "[NOT measured, external]"));
    CHECK(contains(dot, "DRAM R 0.000 / W 1.758 MiB")); // light: drawable + albedo stores (640x360x4 each)
}

TEST_CASE("budget: the four scenarios at 1 view, 60 fps") {
    for (u32 s = 0; s < scenarioCount(); ++s) {
        CAPTURE(s);
        RenderGraph g;
        Scenario sc;
        const TextureRef drawable =
            g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
        std::string error;
        REQUIRE_MESSAGE(buildScenario(s, {}, g, drawable, sc, {}, &error), error);
        const CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        const GraphBudget b = analyzeBudget(g, c);
        CHECK(b.traffic.total.total() > 0);
        for (const std::string& line : budgetSummaryLines(g, b)) CHECK_FALSE(contains(line, "OVER BUDGET"));
    }
}
