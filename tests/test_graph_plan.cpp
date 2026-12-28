#include "rendergraph/optimizer/cost_model.h"
#include "rendergraph/optimizer/optimizer.h"
#include "rendergraph/optimizer/plan.h"
#include "rendergraph/scenario.h"
#include "rendergraph/timing_plan.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

void buildScenarioGraph(RenderGraph& g, u32 index, const ScenarioParams& params = {}) {
    Scenario s;
    const TextureRef drawable = g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
    std::string error;
    REQUIRE_MESSAGE(buildScenario(index, params, g, drawable, s, {}, &error), error);
}

std::vector<std::string> names(const RenderGraph& g, const std::vector<u32>& order) {
    std::vector<std::string> out;
    for (const u32 p : order) out.push_back(g.passes()[p].name);
    return out;
}

} // namespace

TEST_CASE("graph plan: key is stable and follows the structure") {
    RenderGraph a, b, c;
    buildScenarioGraph(a, 0);
    buildScenarioGraph(b, 0);
    CHECK(graphKey(a) == graphKey(b));

    ScenarioParams wide;
    wide.wideHdr = true;
    buildScenarioGraph(c, 0, wide);
    CHECK(graphKey(a) != graphKey(c)); // formats are part of the key

    RenderGraph d;
    ScenarioParams remat;
    remat.remat = {"Velocity"};
    buildScenarioGraph(d, 0, remat);
    CHECK(graphKey(a) != graphKey(d)); // build choices change the key
}

TEST_CASE("graph plan: a key depends on names and values, not on the order of an enum") {
    const auto build = [](RenderGraph& g, Format format) {
        const BufferRef in = g.importBuffer("in", {64}, ImportContentsDefined);
        g.addPass("P", PassType::Raster, [&](PassBuilder& b) {
            b.read(in, Usage::ShaderRead, StageVertex);
            b.writeColor(b.createTexture("T", {format, 8, 4}), 0, LoadIntent::Clear);
        }, {});
    };
    RenderGraph rgba, bgra;
    build(rgba, Format::RGBA8Unorm);
    build(bgra, Format::BGRA8Unorm);
    // FNV-1a 64 of the bytes that hashAccess and hashResource describe, computed outside the engine.
    CHECK(graphKey(rgba) == 0x81974e6d6bc37ba0ull);
    CHECK(graphKey(bgra) == 0xfa44ce8da0010220ull); // same bytes per pixel

    std::set<std::string> formats, usages;
    constexpr u32 formatCount = static_cast<u32>(Format::Depth32FloatStencil8) + 1;
    constexpr u32 usageCount  = static_cast<u32>(Usage::IndirectArgs) + 1;
    for (u32 i = 0; i < formatCount; ++i) formats.insert(formatName(static_cast<Format>(i)));
    for (u32 i = 0; i < usageCount; ++i) usages.insert(usageName(static_cast<Usage>(i)));
    CHECK(formats.size() == formatCount);
    CHECK(usages.size() == usageCount);
}

TEST_CASE("graph plan: JSON round trip") {
    GraphPlan p;
    p.family = "scenario:test";
    p.key    = 0x0123456789abcdefull;
    p.order  = {"A", "B", "C"};
    p.remat  = {"Velocity"};
    p.async  = {"GI probe update"};
    p.aliasPolicy   = AliasPolicy::Coloring;
    p.barrierPolicy = BarrierPolicy::Minimal;
    p.method = "dp";
    p.predicted = {100.0, 200.0, 150.0, 1.5};
    p.baseline  = {120.0, 260.0, 250.0, 1.7};
    std::vector<GraphPlan> back;
    std::string error;
    REQUIRE_MESSAGE(fromJson(toJson({p}), back, &error), error);
    REQUIRE(back.size() == 1);
    CHECK(back[0].family == p.family);
    CHECK(back[0].key == p.key);
    CHECK(back[0].order == p.order);
    CHECK(back[0].remat == p.remat);
    CHECK(back[0].async == p.async);
    CHECK(back[0].aliasPolicy == AliasPolicy::Coloring);
    CHECK(back[0].barrierPolicy == BarrierPolicy::Minimal);
    CHECK(back[0].predicted.heapBytes == doctest::Approx(200.0));
    CHECK(back[0].baseline.timeMs == doctest::Approx(1.7));
    CHECK(findPlan(back, "scenario:test") != nullptr);
    CHECK(findPlan(back, "other") == nullptr);

    // Negative: malformed or unknown content is rejected.
    CHECK_FALSE(fromJson("{\"schema\": 99, \"plans\": []}", back, &error));
    CHECK_FALSE(fromJson("{\"schema\": 1, \"plans\": [{\"family\": \"x\", \"key\": \"zz\", \"order\": []}]}", back, &error));
    CHECK_FALSE(fromJson("{\"schema\": 1, \"plans\": [{\"family\": \"x\", \"key\": \"01\", \"order\": [], \"alias\": \"best\"}]}", back, &error));
    CHECK_FALSE(fromJson("not json", back, &error));
}

TEST_CASE("graph plan: order applies only to the graph it was made for") {
    RenderGraph g;
    buildScenarioGraph(g, 3);
    const CompiledGraph greedy = compileOrder(g);
    REQUIRE(greedy.ok);

    // A plan over every scenario pass except Present (unplanned -> appended).
    GraphPlan plan;
    plan.family = "t";
    for (const std::string& n : names(g, greedy.order)) {
        if (n != "Present") plan.order.push_back(n);
    }
    // Move the two compute passes first (the order the spikes found).
    std::stable_partition(plan.order.begin(), plan.order.end(),
                          [](const std::string& n) { return n == "GI probe update" || n == "Particle simulation"; });
    plan.key = graphKey(g, plan.order);
    std::string error;
    const auto order = planOrder(g, plan, &error);
    REQUIRE_MESSAGE(order, error);
    const CompiledGraph c = compile(g, {.order = *order});
    REQUIRE(c.ok);
    CHECK(g.passes()[c.order.front()].name == "GI probe update");
    CHECK(g.passes()[c.order.back()].name == "Present");
    u32 memoryless = 0;
    for (const bool m : c.memoryless) memoryless += m ? 1 : 0;
    CHECK(memoryless == 3); // G-buffer + Lighting fused: albedo, normal, material

    // Negative controls: wrong key, unknown pass, duplicate pass.
    GraphPlan wrongKey = plan;
    wrongKey.key ^= 1;
    CHECK_FALSE(planOrder(g, wrongKey, &error));
    CHECK(error.find("key") != std::string::npos);
    GraphPlan unknown = plan;
    unknown.order.push_back("No such pass");
    unknown.key = 0;
    CHECK_FALSE(planOrder(g, unknown, &error));
    GraphPlan dup = plan;
    dup.order.push_back(dup.order.front());
    dup.key = graphKey(g, dup.order); // the pass alone is wrong
    CHECK_FALSE(planOrder(g, dup, &error));
    CHECK(error.find("listed twice") != std::string::npos);

    // An order that violates a dependency is rejected by the compiler.
    std::vector<u32> bad = *order;
    std::reverse(bad.begin(), bad.end());
    CHECK_FALSE(compile(g, {.order = bad}).ok);
}

TEST_CASE("graph cost model: bytes, fixed costs and the frame") {
    RenderGraph g;
    buildScenarioGraph(g, 0);
    const Evaluation e = evaluateOrder(g, {}, AliasPolicy::Greedy, BarrierPolicy::Conservative, {});
    REQUIRE(e.compiled.ok);
    CHECK(e.cost.units.size() > 10);
    CHECK(e.cost.dramBytes > 0);
    CHECK(e.cost.heapBytes >= e.cost.maxLiveBytes);
    CHECK(e.cost.maxLiveBytes > 0);
    const GraphCostParams params;
    const TimingPlan      plan = buildTimingPlan(g, e.compiled, 1);
    REQUIRE(plan.units.size() == e.cost.units.size());
    double sum = 0;
    for (size_t i = 0; i < plan.units.size(); ++i) {
        const TimedUnit& u       = plan.units[i];
        const double     memMs   = static_cast<double>(u.dramBytes) / (params.dramGBs * 1e6);
        const double     fixedUs = u.kind == TimestampKind::RenderEnd ? params.renderPassUs : params.computePassUs;
        CHECK(e.cost.units[i].ms >= memMs + fixedUs * 1e-3 - 1e-9); // never below the bandwidth bound
        sum += e.cost.units[i].ms;
    }
    CHECK(e.cost.frameMs <= sum + 1e-9); // one queue: overlap only removes time

    // Twice the bandwidth: the memory part halves, the frame cannot grow.
    GraphCostParams fast;
    fast.dramGBs *= 2;
    const Evaluation f = evaluateOrder(g, {}, AliasPolicy::Greedy, BarrierPolicy::Conservative, fast);
    CHECK(f.cost.frameMs <= e.cost.frameMs);
}

TEST_CASE("graph cost model: ranks the async scenario as the device did") {
    // The frame with its compute passes on the async or the graphics queue and the passes of `first` moved to the front.
    const auto frameMs = [](bool async, const std::vector<std::string>& first) {
        ScenarioParams params;
        params.async = async ? scenarioAsyncCandidates(3) : std::vector<std::string>{};
        RenderGraph g;
        buildScenarioGraph(g, 3, params);
        std::vector<u32> order = compileOrder(g).order;
        std::ranges::stable_partition(
            order, [&](u32 p) { return std::ranges::find(first, g.passes()[p].name) != first.end(); });
        const Evaluation e = evaluateOrder(g, order, AliasPolicy::Greedy, BarrierPolicy::Conservative, {});
        REQUIRE(e.compiled.ok);
        return e.cost.frameMs;
    };
    const std::vector<std::string> compute = {"GI probe update", "Particle simulation"};
    const std::vector<std::string> shadowsAndCompute = {"Shadow cascade 0", "Shadow cascade 1", "Shadow cascade 2",
                                                        "Shadow cascade 3", "GI probe update",  "Particle simulation"};
    // docs/opt-log.md, spike 5, fastest first: 3.428, 3.431, 3.659, 3.660, 3.860 and 3.927 ms.
    const double ranked[] = {frameMs(false, compute), frameMs(true, {}),
                             frameMs(true, shadowsAndCompute), frameMs(true, compute),
                             frameMs(false, shadowsAndCompute), frameMs(false, {})};
    for (size_t i = 1; i < std::size(ranked); ++i) {
        CAPTURE(i);
        CHECK(ranked[i - 1] <= ranked[i] + 1e-9);
    }
}

TEST_CASE("graph cost model: a barrier waits for the stages that it names, on its own queue") {
    // "long" and "last" compute for 10 ms each; "last" reads what "short" wrote at `stage`.
    const auto frameMs = [](Queue longQueue, Stages stage) {
        const PassCost work{.intOps = 10e-3 * GraphCostParams{}.imadTops * 1e12};
        RenderGraph g;
        BufferRef   out;
        g.addPass("long", PassType::Compute, longQueue, [&](PassBuilder& b) {
            b.setSideEffect();
            b.setCost(work);
            b.write(b.createBuffer("other", {16}), Usage::ShaderWrite, StageDispatch);
        }, {});
        g.addPass("short", PassType::Compute, [&](PassBuilder& b) {
            out = b.write(b.createBuffer("out", {16}), stage == StageBlit ? Usage::CopyDst : Usage::ShaderWrite, stage);
        }, {});
        g.addPass("last", PassType::Compute, [&](PassBuilder& b) {
            b.setSideEffect();
            b.setCost(work);
            b.read(out, Usage::ShaderRead, StageDispatch);
        }, {});
        const CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        return evaluateGraph(g, c).frameMs;
    };
    // "last" waits for all the dispatches of its queue, so for "long" too: 10 + 10.  Beside "long", work of the same
    // bound costs 1 - overlapSame of the time that they share: 10 + 8.4.
    CHECK(frameMs(Queue::Graphics, StageDispatch) == doctest::Approx(20.0).epsilon(0.005));
    CHECK(frameMs(Queue::Graphics, StageBlit) == doctest::Approx(18.4).epsilon(0.005));
    CHECK(frameMs(Queue::AsyncCompute, StageDispatch) == doctest::Approx(18.4).epsilon(0.005));
}

// Only the latency of the cross-queue events comes on top of the units.
TEST_CASE("graph cost model: a frame never takes longer than its units one after another") {
    std::mt19937 rng(1);
    const auto   pick = [&](u32 n) { return static_cast<u32>(rng() % n); };
    for (u32 graph = 0; graph < 2000; ++graph) {
        RenderGraph g;
        const u32   passCount = 2 + pick(8);
        const u32   queues    = 1 + pick(2);
        std::vector<BufferRef> written;
        for (u32 p = 0; p < passCount; ++p) {
            const bool     blit = pick(2) != 0;
            const BufferRef out = g.importBuffer("out" + std::to_string(p), {256}, ImportOutput | ImportPerFrame);
            const Queue queue = pick(queues) != 0 ? Queue::AsyncCompute : Queue::Graphics;
            g.addPass("pass" + std::to_string(p), blit ? PassType::Blit : PassType::Compute, queue, [&](PassBuilder& b) {
                for (const BufferRef earlier : written) {
                    if (pick(4) == 0) b.read(earlier, blit ? Usage::CopySrc : Usage::ShaderRead, blit ? StageBlit : StageDispatch);
                }
                written.push_back(b.write(out, blit ? Usage::CopyDst : Usage::ShaderWrite, blit ? StageBlit : StageDispatch));
                // Arithmetic, geometry or neither: the sharing penalty depends on whether the bounds differ.
                const u32    bound = pick(3);
                const double work  = 1e6 * (1 + pick(1000));
                if (bound == 0) b.setCost({.intOps = work * 1e3});
                if (bound == 1) b.setCost({.triangles = work});
            }, {});
        }
        CompiledGraph c = compile(g);
        REQUIRE(c.ok);
        // Any waits: the model must hold for every barrier plan.
        c.barriers.clear();
        for (u32 pos = 1; pos < passCount; ++pos) {
            const Stages after = pick(2) != 0 ? StageDispatch : StageBlit;
            if (pick(3) == 0) c.barriers.push_back({pos, {Barrier{.afterStages = after}}});
        }
        const GraphCost cost = evaluateGraph(g, c);
        INFO("graph " << graph);
        double inTurn = GraphCostParams{}.eventLatencyMs * static_cast<double>(c.queueSyncs.size());
        for (const UnitCost& u : cost.units) inTurn += u.ms;
        CHECK(cost.frameMs <= inTurn + 1e-9);
    }
}

TEST_CASE("graph optimiser: result is never worse than the baseline") {
    const OptimizeResult r = optimize(
        "scenario:async", [](const BuildChoices& ch, RenderGraph& g, std::string* error) {
            ScenarioParams p;
            p.remat = ch.remat;
            p.async = ch.async;
            Scenario s;
            const TextureRef d = g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
            return buildScenario(3, p, g, d, s, {}, error);
        },
        [] {
            OptimizeOptions o;
            o.baselineChoices.async = scenarioAsyncCandidates(3);
            o.asyncCandidates       = scenarioAsyncCandidates(3);
            return o;
        }());
    REQUIRE_MESSAGE(r.ok, r.error);
    const double planJ = r.plan.predicted.timeMs + GraphCostParams{}.gammaMsPerGiB * r.plan.predicted.heapBytes / (1024.0 * 1024 * 1024);
    CHECK(planJ <= r.baseline.J + 1e-9);
    CHECK_FALSE(r.plan.order.empty());
}

TEST_CASE("graph optimiser: matches exhaustive search on a small graph") {
    // Scenario 3 with a fixed build (both compute passes on the graphics
    // queue): every topological order evaluated by the real compiler + model.
    const auto build = [](const BuildChoices& ch, RenderGraph& g, std::string* error) {
        ScenarioParams p;
        p.remat = ch.remat;
        p.async = ch.async;
        Scenario s;
        const TextureRef d = g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
        return buildScenario(3, p, g, d, s, {}, error);
    };
    RenderGraph g;
    REQUIRE(build({{}, {}}, g, nullptr));
    const CompiledGraph c = compileOrder(g);
    REQUIRE(c.ok);
    const u32 n = static_cast<u32>(c.order.size());
    std::vector<std::vector<u32>> preds(g.passes().size());
    for (const Dependency& dep : c.dependencies) preds[dep.to].push_back(dep.from);

    double best = 1e300;
    u64 orders = 0;
    std::vector<u32> order;
    std::vector<bool> used(g.passes().size(), false);
    std::function<void()> rec = [&] {
        if (order.size() == n) {
            ++orders;
            const Evaluation e = evaluateOrder(g, order, AliasPolicy::Greedy, BarrierPolicy::Conservative, {});
            if (e.compiled.ok) best = std::min(best, e.cost.J);
            return;
        }
        for (const u32 p : c.order) {
            if (used[p]) continue;
            bool ready = true;
            for (const u32 q : preds[p]) ready = ready && used[q];
            if (!ready) continue;
            used[p] = true;
            order.push_back(p);
            rec();
            order.pop_back();
            used[p] = false;
        }
    };
    rec();
    CHECK(orders > 100);

    OptimizeOptions o;
    o.tryPolicies = false; // same policies as the exhaustive search
    const OptimizeResult r = optimize("t", build, o);
    REQUIRE_MESSAGE(r.ok, r.error);
    const double planJ = r.plan.predicted.timeMs + o.cost.gammaMsPerGiB * r.plan.predicted.heapBytes / (1024.0 * 1024 * 1024);
    MESSAGE("topological orders: ", orders, ", exhaustive best J ", best, ", optimiser ", planJ, " (", r.plan.method, ")");
    CHECK(planJ <= best + 1e-9);
}

TEST_CASE("graph optimiser: the search weighs the bytes of a render group against the fixed cost of a render pass") {
    // The two passes on the big target can be neighbours, or the passes of both small pairs can: the second pass of
    // either side needs a flag from the first one of the other.  The small pairs save one render pass more, 11.3 us.
    const auto bigTogether = [](u32 height, bool contentsKept) {
        const auto build = [&](const BuildChoices&, RenderGraph& g, std::string*) {
            TextureRef             big;
            BufferRef              bigFlag;
            std::vector<BufferRef> smallFlags;
            const auto pass = [&](const std::string& name, const RenderGraph::SetupFn& setup) {
                g.addPass(name, PassType::Raster, [&](PassBuilder& b) {
                    b.setSideEffect();
                    setup(b);
                }, {});
            };
            const auto flag = [](PassBuilder& b) {
                return b.write(b.createBuffer("flag", {16}), Usage::ShaderWrite, StageFragment);
            };
            pass("big 1", [&](PassBuilder& b) {
                big = b.writeColor(b.createTexture("big", {Format::RGBA8Unorm, 1024, height}), 0, LoadIntent::Clear);
                if (!contentsKept) b.readColor(big, 0);
                bigFlag = flag(b);
            });
            const auto small = [](PassBuilder& b, u32 size, u32 slot) {
                b.writeColor(b.createTexture("small", {Format::RGBA8Unorm, size, size}), slot, LoadIntent::Clear);
            };
            for (const u32 size : {32u, 64u}) {
                pass("small 1 " + std::to_string(size), [&](PassBuilder& b) {
                    small(b, size, 0);
                    smallFlags.push_back(flag(b));
                });
            }
            for (const u32 size : {32u, 64u}) {
                pass("small 2 " + std::to_string(size), [&](PassBuilder& b) {
                    small(b, size, 1);
                    b.read(bigFlag, Usage::ShaderRead, StageVertex);
                });
            }
            pass("big 2", [&](PassBuilder& b) {
                if (contentsKept) b.readColor(big, 0);
                else b.writeColor(big, 0, LoadIntent::Discard);
                for (const BufferRef f : smallFlags) b.read(f, Usage::ShaderRead, StageVertex);
            });
            return true;
        };
        OptimizeOptions o;
        o.tryPolicies      = false;
        o.annealIterations = 0; // the exact search alone
        RenderGraph declared;
        build({}, declared, nullptr);
        CHECK(compile(declared).renderGroups.size() == 6); // neither side: the answer comes from the search
        const OptimizeResult r = optimize("t", build, o);
        REQUIRE_MESSAGE(r.ok, r.error);
        REQUIRE(r.plan.order.size() == 6);
        const auto first = std::ranges::find(r.plan.order, "big 1");
        REQUIRE(first < r.plan.order.end() - 1);
        return *(first + 1) == "big 2";
    };
    // A store and a load of 4 MiB, 7.4 us each: neither decides alone.
    CHECK(bigTogether(1024, true));
    // 14.8 us each, but the second pass replaces the contents and only the first one reads them: nothing to save.
    CHECK_FALSE(bigTogether(2048, false));
}

TEST_CASE("graph plan: the live passes without a place in the order follow in declaration order") {
    // Post chain with the CoC rematerialised: "DoF CoC" has no output left and is culled.
    RenderGraph g;
    ScenarioParams p;
    p.remat = {"CoC"};
    buildScenarioGraph(g, 2, p);
    const CompiledGraph c = compileOrder(g);
    REQUIRE(c.ok);
    REQUIRE(c.order.size() < g.passes().size());
    for (size_t named = 1; named <= c.order.size(); ++named) {
        const std::vector<u32> order(c.order.begin(), c.order.begin() + static_cast<std::ptrdiff_t>(named));
        std::vector<u32> expected = order;
        for (u32 q = 0; q < g.passes().size(); ++q) {
            if (!c.culled(q) && std::ranges::find(order, q) == order.end()) expected.push_back(q);
        }
        const CompiledGraph planned = compile(g, {.order = order});
        REQUIRE(planned.ok);
        CHECK(planned.order == expected);
    }
    const u32  passes  = static_cast<u32>(g.passes().size());
    const u32  live    = c.order.front();
    const u32  culled  = static_cast<u32>(std::ranges::find(c.positionOfPass, ~0u) - c.positionOfPass.begin());
    const auto refusal = [&](std::vector<u32> order) { return compile(g, {.order = std::move(order)}).errors; };
    using Errors       = std::vector<std::string>;
    CHECK(refusal({culled}) == Errors{"forced order: '" + g.passes()[culled].name + "' is culled"});
    CHECK(refusal({live, live}) == Errors{"forced order: '" + g.passes()[live].name + "' listed twice"});
    CHECK(refusal({passes}) == Errors{"forced order: pass index out of range"});
}

TEST_CASE("scenarios: a depth read only to rematerialise is not part of the value") {
    // Post chain, both signals rematerialised: consumers that did not read
    // the depth get it as a remat source (not hashed, shaders/scenario.metal),
    // consumers that read it anyway keep their own hashed input.
    RenderGraph g;
    Scenario s;
    ScenarioParams p;
    p.remat = {"Velocity", "CoC"};
    const TextureRef d = g.importTexture("Drawable", {Format::BGRA8Srgb, 1920, 1080}, ImportOutput | ImportPerFrame);
    std::string error;
    REQUIRE_MESSAGE(buildScenario(2, p, g, d, s, {}, &error), error);
    u32 sources = 0, remats = 0;
    for (u32 i = 0; i < s.synth.size(); ++i) {
        for (const SynthInput& in : s.synth[i].inputs) {
            remats += in.remat ? 1 : 0;
            if (!in.rematSource) continue;
            ++sources;
            CHECK(in.depth);
            bool usedByRemat = false;
            for (const SynthInput& r : s.synth[i].inputs) {
                usedByRemat = usedByRemat || (r.remat && s.synth[i].inputs[r.rematDepth].texture == in.texture);
            }
            CHECK(usedByRemat);
        }
    }
    CHECK(remats >= 4);  // DoF downsample, DoF composite, MB tile max, Motion blur
    CHECK(sources >= 4); // none of them reads the depth otherwise
}
