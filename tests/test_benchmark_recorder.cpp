#include "diagnostics/benchmark_recorder.h"
#include "rendergraph/timing_plan.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace phosphor;

namespace {

const BenchmarkRecorder* probed      = nullptr;
size_t                   seenAtProbe = 0; // reserved full-upload entries when the heap base was read

HeapUse fakeHeap() {
    if (probed) seenAtProbe = probed->scene.fullUploadFrames.capacity();
    return {7, 900};
}

void begin(BenchmarkRecorder& r, u64 first, u32 frames) { r.begin(first, frames, 3, {}, fakeHeap); }

/// A recorder whose graph has one timed pass.
void configure(BenchmarkRecorder& r) {
    rg::TimingPlan plan;
    rg::TimedUnit  unit;
    unit.name   = "Forward";
    unit.passes = {0};
    plan.units          = {unit};
    plan.unitOfPosition = {0};
    r.configurePasses(plan, {"Forward"}, {"fwd"});
}

void passTimes(BenchmarkRecorder& r, u64 frame) {
    const float ms    = 1.0f;
    const bool  valid = true;
    r.addPassTimes(frame, &ms, &valid, 2.0f);
}

} // namespace

TEST_CASE("RF 71: recording the requested frames never moves a sample vector") {
    BenchmarkRecorder r;
    probed      = &r;
    seenAtProbe = 0;
    begin(r, 100, 10);
    probed = nullptr;
    CHECK(seenAtProbe >= 10); // the heap base is read after the reservations
    CHECK(r.heapAtStart().blocks == 7);
    CHECK(r.heapAtStart().bytes == 900);

    const auto data = [&r] {
        return std::vector<const void*>{r.samples().data(),           r.trace().frames().data(),    r.trace().switches().data(),
                                        r.scene.sim.data(),           r.scene.drawCommands.data(),  r.meshlets.sizeCulled.data(),
                                        r.rt.tlasMs.data(),           r.scene.fullUploadFrames.data()};
    };
    const std::vector<const void*> before = data();
    for (const void* p : before) CHECK(p != nullptr);
    for (u32 i = 0; i < 10; ++i) {
        r.addFrame({});
        r.scene.sim.push_back(1.0f);
        r.scene.drawCommands.push_back(1.0f);
        r.meshlets.sizeCulled.push_back(1.0f);
        r.rt.tlasMs.push_back(1.0f);
        r.scene.fullUploadFrames.push_back({i, 1u});
    }
    for (u32 i = 0; i < 3; ++i) r.addSwitch({});
    CHECK(data() == before);
}

TEST_CASE("RF 71: the start keeps the module counters and drops what was counted before it") {
    BenchmarkRecorder r;
    r.meshlets.historyResets = 1; // the denoiser fixture's first frame
    r.scene.structureChanges = 1;
    MeasurementStart start;
    start.gpuAllocations              = 11;
    start.commandBufferRebuilds       = 12;
    start.pipelines.requests          = 13;
    start.overflowSkip[2].holds       = 14;
    r.begin(0, 2, 2, start, fakeHeap);
    CHECK(r.start().gpuAllocations == 11);
    CHECK(r.start().commandBufferRebuilds == 12);
    CHECK(r.start().pipelines.requests == 13);
    CHECK(r.start().overflowSkip[2].holds == 14);
    CHECK(r.meshlets.historyResets == 0);
    CHECK(r.scene.structureChanges == 0);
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
    for (u32 i = 0; i < 10; ++i) r.addFrame({});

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
    SUBCASE("no GPU timing: nothing to miss") {
        report.gpuTiming = false;
        CHECK_FALSE(r.close(report, {}).has_value());
    }
}

TEST_CASE("RF 71: closing summarises the samples and attaches the GPU frame times") {
    BenchmarkRecorder r;
    begin(r, 0, 2);
    FrameRecord record;
    record.frameMs = 10.0f;
    record.cpuMs   = 3.0f;
    record.waitMs  = 1.0f;
    r.frameFlags   = FrameResize;
    r.addFrame(record);
    r.addFrame(record);
    CHECK(r.trace().frames()[1].index == 1);
    CHECK(r.trace().frames()[1].flags == FrameResize);
    r.scene.visible          = {4.0f, 8.0f};
    r.scene.sim              = {2.0f};
    r.scene.unacquiredFrames = 5;
    r.scene.fullUploadFrames.push_back({1u, 2u});
    r.meshlets.drawnA         = {6.0f};
    r.meshlets.overflowFrames = 7;
    r.rt.probeRays            = 9;
    BenchReport report;
    CHECK_FALSE(r.close(report, {5.0f, 7.0f}).has_value());
    CHECK(report.frames == 2);
    CHECK(report.frameMs.mean == doctest::Approx(10.0f));
    CHECK(report.cpuMs.mean == doctest::Approx(3.0f));
    CHECK(report.waitMs.mean == doctest::Approx(1.0f));
    CHECK(report.gpuMs.mean == doctest::Approx(6.0f));
    CHECK(r.trace().frames()[1].gpuMs == doctest::Approx(7.0f));
    CHECK(report.scene.visible.mean == doctest::Approx(6.0f));
    CHECK(report.cpuPhases.sim.mean == doctest::Approx(2.0f));
    CHECK(report.scene.unacquiredFrames == 5);
    REQUIRE(report.scene.fullUploadFrames.size() == 1);
    CHECK(report.scene.fullUploadFrames[0].reasons == 2);
    CHECK(report.meshlets.drawnA.mean == doctest::Approx(6.0f));
    CHECK(report.meshlets.overflowFrames == 7);
    CHECK(report.rt.probeRays == 9);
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
