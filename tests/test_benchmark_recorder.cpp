#include "diagnostics/benchmark_recorder.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/timing_plan.h"

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <string>
#include <vector>

using namespace phosphor;

// Allocation counter of test_worker_pool.cpp.
extern std::atomic<bool> g_countAllocs;
extern std::atomic<u64>  g_allocs;

namespace {

u64 allocsAtHeapRead = 0;

HeapUse fakeHeap() {
    allocsAtHeapRead = g_allocs.load();
    return {7, 900};
}

/// Every per-frame sample vector of the recorder.
std::array<std::vector<float>*, 27> sampleVectors(BenchmarkRecorder& r) {
    auto& s = r.scene;
    auto& m = r.meshlets;
    return {&s.sim,         &s.sceneSync,       &s.prepare,       &s.ui,          &s.graph,           &s.submit,
            &s.uploadBytes, &s.deltaRecords,    &s.cpuCommands,   &s.visible,     &s.culledFrustum,   &s.culledDistance,
            &s.culledSize,  &s.drawCommands,    &m.candidates,    &m.drawnA,      &m.frustum,         &m.cone,
            &m.historyRejected, &m.drawnB,      &m.occludedB,     &m.primitives,  &m.emitted,         &m.sizeCulled,
            &r.rt.tlasMs,   &r.rt.probeMs,      &r.rt.probeNsPerRay};
}

void begin(BenchmarkRecorder& r, u64 first, u32 frames) { r.begin(first, frames, 3, {}, fakeHeap); }

/// A recorder whose graph times one pass in each of its `units`.
void configure(BenchmarkRecorder& r, u32 units = 1) {
    rg::TimingPlan plan;
    rg::TimedUnit  unit;
    unit.name   = "Forward";
    unit.passes = {0};
    plan.units.assign(units, unit);
    plan.unitOfPosition = {0};
    std::vector<rg::PassNode> passes(1);
    passes[0].name = "Forward";
    r.configurePasses(plan, passes);
}

void passTimes(BenchmarkRecorder& r, u64 frame) {
    const std::array<float, 3> ms{1.0f, 1.0f, 1.0f};
    const std::array<bool, 3>  valid{true, true, true};
    r.addPassTimes(frame, ms.data(), valid.data(), 2.0f);
}

} // namespace

TEST_CASE("RF 71: recording the requested frames does not allocate") {
    BenchmarkRecorder r;
    configure(r);
    g_allocs.store(0);
    g_countAllocs.store(true);
    begin(r, 100, 10);
    const u64 afterBegin = g_allocs.load();
    CHECK(allocsAtHeapRead == afterBegin); // the heap base is read after the reservations
    const auto vectors = sampleVectors(r);
    for (u32 i = 0; i < 10; ++i) {
        r.addFrame({}, i < 3 ? std::optional(SwitchRecord{}) : std::nullopt);
        for (std::vector<float>* v : vectors) v->push_back(1.0f);
        r.scene.fullUploadFrames.push_back({i, 1u});
        passTimes(r, 100 + i);
    }
    g_countAllocs.store(false);
    CHECK(g_allocs.load() == afterBegin);
    CHECK(r.heapAtStart().blocks == 7);
    CHECK(r.heapAtStart().bytes == 900);
}

TEST_CASE("RF 71: the start keeps the module counters") {
    BenchmarkRecorder r;
    MeasurementStart start;
    start.gpuAllocations              = 11;
    start.commandBufferRebuilds       = 12;
    start.pipelines.requests          = 13;
    r.begin(0, 2, 2, start, fakeHeap);
    CHECK(r.start().gpuAllocations == 11);
    CHECK(r.start().commandBufferRebuilds == 12);
    CHECK(r.start().pipelines.requests == 13);
}

TEST_CASE("RF 71: the window holds exactly the requested frames") {
    BenchmarkRecorder r;
    CHECK_FALSE(r.started());
    CHECK_FALSE(r.measured(0));
    begin(r, 7, 10);
    CHECK_FALSE(r.measured(6));
    CHECK(r.measured(7));
    u32 measured = 0;
    for (u64 frame = 0; frame < 30; ++frame) measured += r.measured(frame) ? 1u : 0u;
    CHECK(measured == 10);
}

TEST_CASE("RF 71: a restart of the per-pass statistics is returned as partial") {
    BenchmarkRecorder r;
    configure(r);
    begin(r, 3, 10);
    BenchReport report;
    report.gpuTiming = true;
    for (u32 i = 0; i < 10; ++i) r.addFrame({}, std::nullopt);

    SUBCASE("no restart: every measured frame") {
        for (u64 frame = 0; frame < 16; ++frame) passTimes(r, frame);
        CHECK_FALSE(r.close(report, {}).has_value());
        REQUIRE(report.passes.size() == 1);
        CHECK(report.passes[0].frames == 10);
    }
    SUBCASE("the graph compiled again after four of them") {
        for (u64 frame = 0; frame < 7; ++frame) passTimes(r, frame);
        configure(r);
        for (u64 frame = 7; frame < 16; ++frame) passTimes(r, frame);
        CHECK(r.close(report, {}) == PartialPasses{6, 10});
        CHECK(report.passes[0].frames == 6);
    }
    SUBCASE("a new graph with more units does not allocate in the frames that follow") {
        configure(r, 3);
        g_allocs.store(0);
        g_countAllocs.store(true);
        for (u64 frame = 3; frame < 13; ++frame) passTimes(r, frame);
        g_countAllocs.store(false);
        CHECK(g_allocs.load() == 0);
    }
    SUBCASE("no GPU timing: nothing to miss") {
        report.gpuTiming = false;
        CHECK_FALSE(r.close(report, {}).has_value());
    }
}

TEST_CASE("a switch belongs to the first recorded frame after it") {
    BenchmarkRecorder r;
    begin(r, 0, 60);
    FrameRecord light;
    light.cpuMs = 1.0f;
    for (u32 i = 0; i < 30; ++i) r.addFrame(light, std::nullopt);
    // The iteration that switched got no drawable: the next one starts with no flag and records its slow frame.
    r.frameFlags = 0;
    FrameRecord loading = light;
    loading.cpuMs = 50.0f;
    r.addFrame(loading, SwitchRecord{});
    for (u32 i = 31; i < 60; ++i) r.addFrame(light, std::nullopt);

    CHECK((r.trace().frames()[30].flags & FrameBenchSwitch) != 0u);
    CHECK(r.trace().switches()[0].frame == 30);
    const HitchReport report = analyzeHitches(r.trace());
    CHECK(report.steadyFrames == 60 - 11); // the switch frame and its window of ten
    CHECK(report.steadyCpuP99 == 1.0f);
}

TEST_CASE("RF 71: closing summarises the samples and attaches the GPU frame times") {
    BenchmarkRecorder r;
    begin(r, 0, 2);
    FrameRecord record;
    record.frameMs = 10.0f;
    record.cpuMs   = 3.0f;
    record.waitMs  = 1.0f;
    r.frameFlags   = FrameResize;
    r.addFrame(record, std::nullopt);
    r.addFrame(record, std::nullopt);
    CHECK(r.trace().frames()[1].flags == FrameResize);
    float next = 0.0f;
    for (std::vector<float>* v : sampleVectors(r)) *v = {++next}; // a distinct value each
    r.scene.structureChanges  = 101;
    r.scene.queueOverflow     = 102;
    r.scene.unacquiredFrames  = 103;
    r.scene.forcedFullUploads = 104;
    r.scene.fullUploadFrames.push_back({1u, 2u});
    r.meshlets.overflowFrames = 105;
    r.meshlets.historyResets  = 106;
    r.rt.probeRays            = 107;
    r.rt.alphaTests           = 108;
    r.rt.opaqueAlphaTests     = 109;
    r.memory.sample(MemoryCategory{}, 110, 111);
    BenchReport report;
    CHECK_FALSE(r.close(report, {5.0f, 7.0f}).has_value());
    CHECK(report.frames == 2);
    CHECK(report.frameMs.mean == doctest::Approx(10.0f));
    CHECK(report.cpuMs.mean == doctest::Approx(3.0f));
    CHECK(report.waitMs.mean == doctest::Approx(1.0f));
    CHECK(report.gpuMs.mean == doctest::Approx(6.0f));
    CHECK(r.trace().frames()[1].gpuMs == doctest::Approx(7.0f));

    const CpuPhasesReport& cp = report.cpuPhases;
    const SceneReport&     s  = report.scene;
    const MeshletReport&   m  = report.meshlets;
    const RtReport&        rt = report.rt;
    // In the order of sampleVectors().
    const std::array<const TimingSummary*, 27> summaries = {
        &cp.sim,          &cp.sceneSync,     &cp.prepare,      &cp.ui,         &cp.graph,        &cp.submit,
        &s.uploadBytes,   &s.deltaRecords,   &s.cpuCommands,   &s.visible,     &s.culledFrustum, &s.culledDistance,
        &s.culledSize,    &s.drawCommands,   &m.candidates,    &m.drawnA,      &m.frustum,       &m.cone,
        &m.historyRejected, &m.drawnB,       &m.occludedB,     &m.primitives,  &m.emitted,       &m.sizeCulled,
        &rt.tlasUpdateMs, &rt.probeMs,       &rt.probeNsPerRay};
    for (size_t i = 0; i < summaries.size(); ++i) {
        CAPTURE(i);
        CHECK(summaries[i]->mean == static_cast<float>(i + 1));
    }
    CHECK(s.structureChanges == 101);
    CHECK(s.queueOverflow == 102);
    CHECK(s.unacquiredFrames == 103);
    CHECK(s.forcedFullUploads == 104);
    REQUIRE(s.fullUploadFrames.size() == 1);
    CHECK(s.fullUploadFrames[0].reasons == 2);
    CHECK(m.overflowFrames == 105);
    CHECK(m.historyResets == 106);
    CHECK(rt.probeRays == 107);
    CHECK(rt.alphaTests == 108);
    CHECK(rt.opaqueAlphaTests == 109);
    CHECK(report.memory.categories[0].bytesLast == 110);
    CHECK(report.memory.categories[0].countLast == 111);
}

// The expected text is what the printf calls of the engine wrote for these values before they became functions.
TEST_CASE("RF 71: the report lines of the end of a run") {
    BenchReport report;
    RtReport&   rt      = report.rt;
    rt.blasCount        = 1;
    rt.blasBytes        = 2;
    rt.compactedCount   = 3;
    rt.instances        = 4;
    rt.capacity         = 5;
    rt.tlasBuilds       = 6;
    rt.tlasRefits       = 7;
    rt.tlasUpdateMs.mean = 0.5f;
    rt.probe            = "primary";
    rt.probeRays        = 8;
    rt.probeNsPerRay.mean = 1.25f;
    rt.proxyMode        = "full";
    rt.proxyTriangles   = 9;
    rt.fullTriangles    = 10;
    CHECK(formatRtLine(rt) == "RT 1 BLAS (2 bytes, 3 compacted) | 4 instances/5 slots | TLAS 6 builds 7 refits | "
                              "update 0.5000 ms | probe primary 8 rays 1.2500 ns/ray | proxy full 9/10 triangles");

    SceneReport& s        = report.scene;
    s.mode                = "on";
    s.instances           = 1;
    s.slots               = 2;
    s.buckets             = 3;
    s.materials           = 4;
    s.commands            = 5;
    s.uploadBytes.mean    = 2048.0f;
    s.uploadBytes.p99     = 4096.0f;
    s.deltaRecords.mean   = 6.0f;
    s.visible.mean        = 7.0f;
    s.culledFrustum.mean  = 8.0f;
    s.culledDistance.mean = 9.0f;
    s.culledSize.mean     = 10.0f;
    s.drawCommands.mean   = 11.0f;
    s.cpuCommands.mean    = 12.0f;
    s.cpuCommands.min     = 13.0f;
    s.cpuCommands.max     = 14.0f;
    s.structureChanges    = 15;
    s.queueOverflow       = 16;
    CHECK(formatSceneLine(s) ==
          "SCENE gpu-driven on | instances 1 slots 2 buckets 3 materials 4 commands 5 | upload 2.0 KiB/frame (p99 4.0) | "
          "records 6 | visible 7 | culled frustum 8 distance 9 size 10 | draws 11 | cpu commands 12 (min 13 max 14) | "
          "structure changes 15 | queue overflow 16");

    MeshletReport& m          = report.meshlets;
    m.path                    = "mesh";
    m.cull                    = "two-phase";
    m.hizEffective            = "compute";
    m.cook                    = "64/124";
    m.meshlets                = 1;
    m.candidateCapacity       = 2;
    m.candidates.mean         = 3.0f;
    m.drawnA.mean             = 4.0f;
    m.frustum.mean            = 5.0f;
    m.cone.mean               = 6.0f;
    m.sizeCulled.mean         = 7.0f;
    m.historyRejected.mean    = 8.0f;
    m.drawnB.mean             = 9.0f;
    m.occludedB.mean          = 10.0f;
    m.primitives.mean         = 11.0f;
    m.emitted.mean            = 12.0f;
    m.overflowFrames          = 13;
    m.historyResets           = 14;
    report.hardware.physicalDevice        = "Apple M5 Max";
    report.hardware.physicalFamily        = "apple10";
    report.hardware.effectiveCapabilities = "apple9";
    CHECK(formatMeshletLine(report) ==
          "MESHLET path mesh cull two-phase hiz compute cook 64/124 | meshlets 1 capacity 2 | candidates 3 | A drawn 4 "
          "frustum 5 cone 6 size 7 history 8 | B drawn 9 occluded 10 | primitives 11 emitted 12 | overflow frames 13 | "
          "history resets 14 | device Apple M5 Max (apple10) effective apple9");
}
