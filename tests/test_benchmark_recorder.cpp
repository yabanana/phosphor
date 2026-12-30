#include "diagnostics/benchmark_recorder.h"
#include "renderer/scene_store.h"
#include "renderer/scene_upload_route.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "scene/scene_builder.h"
#include "scene/procedural.h"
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

void configureRt(BenchmarkRecorder& recorder) {
    rg::TimingPlan plan;
    for (const char* name : {"RT instances", "Forward", "RT TLAS", "RT probe primary", "RT probe indirect"}) {
        rg::TimedUnit unit;
        unit.name = name;
        plan.units.push_back(unit);
    }
    recorder.configurePasses(plan, {});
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
    configureRt(r);
    const SceneStore store;
    const float ms[]{1, 2, 3, 4, 5};
    const bool valid[]{true, true, true, true, true};
    g_allocs.store(0);
    g_countAllocs.store(true);
    begin(r, 100, 10);
    const u64 afterBegin = g_allocs.load();
    CHECK(allocsAtHeapRead == afterBegin); // the heap base is read after the reservations
    for (u32 i = 0; i < 10; ++i) {
        r.beginIteration({}, 0);
        if (i < 3) r.activated(i);
        r.submitted({}, {.wholeUpload = WholeUploadForced});
        r.sampleScene(store, {}, GpuDrivenMode::On);
        r.sampleMeshlets({}, true);
        r.sampleRt({.rays = 5});
        r.addFrame({}, {}, 0);
        r.addPassTimes(100 + i, ms, valid, 15, 5);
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
    for (u32 i = 0; i < 10; ++i) r.addFrame({}, {}, 0);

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
    for (u32 i = 0; i < 30; ++i) r.addFrame(light, {}, 0);
    // The iteration that switched got no drawable: the next one starts with no flag and records its slow frame.
    r.frameFlags = 0;
    FrameRecord loading = light;
    loading.cpuMs = 50.0f;
    r.switched({});
    r.addFrame(loading, {}, 0);
    for (u32 i = 31; i < 60; ++i) r.addFrame(light, {}, 0);

    CHECK((r.trace().frames()[30].flags & FrameBenchSwitch) != 0u);
    CHECK(r.trace().switches()[0].frame == 30);
    const HitchReport report = analyzeHitches(r.trace());
    CHECK(report.steadyFrames == 60 - 11); // the switch frame and its window of ten
    CHECK(report.steadyCpuP99 == 1.0f);
}

TEST_CASE("RF 71: closing summarises the samples and attaches the GPU frame times") {
    BenchmarkRecorder r;
    configureRt(r);
    begin(r, 0, 2);
    FrameRecord record;
    record.frameMs = 10.0f;
    record.cpuMs   = 3.0f;
    record.waitMs  = 1.0f;
    r.frameFlags   = FrameResize;
    r.addFrame(record, {}, 0);
    r.addFrame(record, {}, 0);
    CHECK(r.trace().frames()[1].flags == FrameResize);
    // Give each path a different observable value through its production entry point.
    SceneSyncStats sync{};
    sync.nodeRecords = 8;
    const SceneStore store;
    r.submitted(sync, {1, 2, 3, 4, 5, 6, 7, 9, 2});
    r.sampleScene(store, {.visible = 10, .culledFrustum = 11, .culledDistance = 12,
                          .culledSize = 13, .drawCommands = 14, .queueOverflow = 102}, GpuDrivenMode::On);
    r.sampleMeshlets({.candidates = 15, .overflow = 1, .drawnA = 16, .frustum = 17, .cone = 18, .historyRejected = 19,
                      .drawnB = 20, .occludedB = 21, .primitivesA = 12, .primitivesB = 10, .emitted = 23, .sizeCulled = 24}, true);
    const float ms[]{11, 77, 14, 12, 14};
    const bool valid[]{true, true, true, true, true};
    r.addPassTimes(0, ms, valid, 128, 1000);
    r.sampleRt({.rays = 107, .alphaTests = 108, .opaqueAlphaTests = 109});
    r.structureChanged();
    r.historyReset();
    r.historyReset();
    r.unacquired({});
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
    // The sample order above follows the report fields below.
    const std::array<const TimingSummary*, 26> summaries = {
        &cp.sim,          &cp.sceneSync,     &cp.prepare,      &cp.ui,         &cp.graph,        &cp.submit,
        &s.uploadBytes,   &s.deltaRecords,   &s.cpuCommands,   &s.visible,     &s.culledFrustum, &s.culledDistance,
        &s.culledSize,    &s.drawCommands,   &m.candidates,    &m.drawnA,      &m.frustum,       &m.cone,
        &m.historyRejected, &m.drawnB,       &m.occludedB,     &m.primitives,  &m.emitted,       &m.sizeCulled,
        &rt.tlasUpdateMs, &rt.probeMs};
    for (size_t i = 0; i < summaries.size(); ++i) {
        CAPTURE(i);
        CHECK(summaries[i]->mean == static_cast<float>(i + 1));
    }
    CHECK(rt.probeNsPerRay.mean == 26000);
    CHECK(s.structureChanges == 1);
    CHECK(s.queueOverflow == 102);
    CHECK(s.unacquiredFrames == 1);
    CHECK(s.forcedFullUploads == 0);
    REQUIRE(s.fullUploadFrames.size() == 1);
    CHECK(s.fullUploadFrames[0].reasons == 2);
    CHECK(m.overflowFrames == 1);
    CHECK(m.historyResets == 2);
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

TEST_CASE("recorder: submitted samples distinguish forced uploads and actual structure changes") {
    BenchmarkRecorder r;
    begin(r, 10, 2);
    SceneSyncStats sync{};
    sync.structure = sync.forcedFull = true;
    sync.extensionRecords = 9;
    sync.instanceRecords = 2;
    sync.motionRecords = 1;
    r.submitted(sync, {.sim = 1, .sync = 2, .prepare = 3, .ui = 4, .graph = 5, .submit = 6,
                       .bytes = 77, .commands = 11, .wholeUpload = WholeUploadForced});
    r.addFrame({}, {}, 0);
    sync.ownStructure = true;
    sync.forcedFull = false;
    r.submitted(sync, {.wholeUpload = WholeUploadRealloc});
    r.addFrame({}, {}, 0);
    BenchReport report;
    CHECK_FALSE(r.close(report, {}).has_value());
    CHECK(report.scene.structureChanges == 1);
    CHECK(report.scene.forcedFullUploads == 1);
    CHECK(report.scene.deltaRecords.mean == 3);
    CHECK(report.scene.uploadBytes.mean == 38.5f);
    CHECK(report.scene.cpuCommands.mean == 5.5f);
    REQUIRE(report.scene.fullUploadFrames.size() == 2);
    CHECK(report.scene.fullUploadFrames[0].frame == 0);
    CHECK(report.scene.fullUploadFrames[0].reasons == WholeUploadForced);
    CHECK(report.scene.fullUploadFrames[1].frame == 1);
    CHECK(report.scene.fullUploadFrames[1].reasons == WholeUploadRealloc);
    // A trace without spare upload slots still records its first two submissions only.
    BenchmarkRecorder full;
    begin(full, 0, 2);
    full.submitted(sync, {.wholeUpload = WholeUploadForced});
    full.submitted(sync, {.wholeUpload = WholeUploadRealloc});
    full.submitted(sync, {.wholeUpload = WholeUploadForced});
    BenchReport output;
    CHECK_FALSE(full.close(output, {}).has_value());
    CHECK(output.scene.fullUploadFrames.size() == 2);
}

TEST_CASE("recorder: GPU completion selects the right draw counts, face culling and overflow") {
    BenchmarkRecorder r;
    begin(r, 0, 1);
    const SceneStore store;
    GPUSceneCounters scene{};
    scene.visible = 13;
    scene.drawCommands = 7;
    scene.queueOverflow = 2;
    GPUMeshletCounters mesh{};
    mesh.primitivesA = 41;
    mesh.primitivesB = 7;
    mesh.emitted = 17;
    mesh.overflow = 1;
    bool gpu = false;
    SUBCASE("indirect") { gpu = true; }
    SUBCASE("CPU") {}
    r.sampleScene(store, scene, gpu ? GpuDrivenMode::On : GpuDrivenMode::Off);
    CHECK(r.sampleMeshlets(mesh, gpu));
    BenchReport report;
    CHECK_FALSE(r.close(report, {}).has_value());
    CHECK(report.scene.visible.mean == (gpu ? 13 : 0));
    CHECK(report.scene.drawCommands.mean == (gpu ? 7 : 0));
    CHECK(report.scene.queueOverflow == 2);
    CHECK(report.meshlets.primitives.mean == 48);
    CHECK(report.meshlets.emitted.mean == (gpu ? 17 : 48));
    CHECK(report.meshlets.overflowFrames == 1);
}

TEST_CASE("recorder: RT times require the measured slot, valid update pair and nonzero ray count") {
    BenchmarkRecorder r;
    configureRt(r);
    begin(r, 7, 3);
    const float ms[]{2, 100, 4, 5, 6};
    bool valid[]{true, true, true, true, true};
    r.addPassTimes(6, ms, valid, 117, 1); // warmup
    r.addPassTimes(7, ms, valid, 117, 500);
    valid[0] = valid[3] = false;
    r.addPassTimes(8, ms, valid, 117, 0);
    r.addPassTimes(9, ms, valid, 117, 300);
    r.sampleRt({.rays = 800, .alphaTests = 3, .opaqueAlphaTests = 2});
    BenchReport report;
    CHECK_FALSE(r.close(report, {}).has_value());
    CHECK(report.rt.tlasUpdateMs.mean == 6);
    CHECK(report.rt.probeMs.mean == 8.5f);
    CHECK(report.rt.probeNsPerRay.mean == 21000);
    CHECK(report.rt.probeRays == 800);
    CHECK(report.rt.alphaTests == 3);
    CHECK(report.rt.opaqueAlphaTests == 2);
    CHECK(r.passTimings().rolling(1).samples == 4);
}

TEST_CASE("recorder: a switch survives drops and wins over an activation") {
    BenchmarkRecorder r;
    r.activated(1);
    r.unacquired({.ownStructure = true});
    begin(r, 8, 3);
    pipe::PipelineStats stats{};
    stats.requests = 10;
    stats.renderThreadCompileMs = 3;
    r.beginIteration(stats, 10.25);
    r.switched({.fromBench = 3, .toBench = 4});
    r.activated(4);
    r.unacquired({.structure = true, .ownStructure = false});
    CHECK(r.structureChanges() == 0);
    stats.requests += 5;
    ++stats.renderThreadCompileMs;
    r.beginIteration(stats, 15.5);
    r.activated(4);
    r.unacquired({.ownStructure = true});
    r.beginIteration(stats, 17);
    r.addFrame({}, stats, 18);
    r.beginIteration(stats, 18);
    r.addFrame({}, stats, 19);
    r.beginIteration(stats, 19);
    r.activated(4);
    r.addFrame({}, stats, 19);
    const auto& switches = r.trace().switches();
    REQUIRE(switches.size() == 2);
    CHECK(switches[0].fromBench == 3);
    CHECK(switches[0].toBench == 4);
    CHECK(switches[0].pipelinesRequested == 5);
    CHECK(switches[0].pipelineRequestMs == 7.75f);
    CHECK(switches[0].renderThreadCompileMs == 1.0f);
    CHECK(switches[1].frame == 2);
    CHECK(switches[1].fromBench == switches[1].toBench);
    CHECK(r.trace().frames()[1].flags == 0u);
    BenchReport report;
    CHECK_FALSE(r.close(report, {}).has_value());
    CHECK(report.scene.unacquiredFrames == 2);
    CHECK(report.scene.structureChanges == 1);
}

TEST_CASE("recorder: indexed and CPU forward work count the actual instances of each bucket") {
    ECS ecs;
    GpuScene scene;
    SceneStore store;
    const auto cube = scene.uploadMesh(ProceduralMeshes::generateCube(1));
    const auto vertices = scene.vertices().size();
    const auto indices = scene.indices().size();
    const auto sphere = scene.uploadMesh(ProceduralMeshes::generateSphere(1, 8, 6));
    spawn(ecs, scene, {.mesh = cube});
    spawn(ecs, scene, {.mesh = cube});
    spawn(ecs, scene, {.mesh = sphere});
    store.sync(ecs, scene);
    const auto cpu = forwardWork(scene, store, nullptr, 200, 3);
    CHECK(cpu.pass == "Forward");
    CHECK(cpu.draws == 2);
    CHECK(cpu.instances == 3);
    CHECK(cpu.vertices == vertices + scene.vertices().size());
    CHECK(cpu.indices == indices + scene.indices().size());
    std::vector<u32> args(2 * store.commandCount());
    for (const auto& bucket : store.buckets())
        if (bucket.mesh == 0) args.at(2 * bucket.command) = 1;
    const auto gpu = forwardWork(scene, store, args.data(), 200, 3);
    CHECK(gpu.draws == 1);
    CHECK(gpu.instances == 1);
    CHECK(gpu.vertices == vertices);
    CHECK(gpu.indices == indices);
    CHECK(gpu.pixels == 200);
    CHECK(gpu.lights == 3);
}

TEST_CASE("recorder: a second timing plan forgets RT classifications and warmup rays") {
    BenchmarkRecorder r;
    configureRt(r);
    begin(r, 1, 2);
    const float ms[]{1, 2, 3, 4, 5};
    const bool valid[]{true, true, true, true, true};
    r.addPassTimes(0, ms, valid, 15, 5);
    configure(r, 5);
    r.addPassTimes(1, ms, valid, 15, 5);
    r.addPassTimes(2, ms, valid, 15, 5);
    BenchReport report;
    CHECK_FALSE(r.close(report, {}).has_value());
    CHECK(report.rt.tlasUpdateMs.mean == 0);
    CHECK(report.rt.probeMs.mean == 0);
    CHECK(report.rt.probeNsPerRay.mean == 0);
    CHECK(r.passTimings().rolling(0).samples == 2);
}

TEST_CASE("recorder: activations outside measurement are ignored and a pending one survives a dropped frame") {
    BenchmarkRecorder r;
    r.activated(1);
    begin(r, 0, 2);
    r.addFrame({}, {}, 0);
    REQUIRE(r.trace().switches().empty());
    r.beginIteration({}, 4);
    r.activated(3);
    r.unacquired({});
    r.beginIteration({}, 9);
    r.activated(4);
    r.addFrame({}, {}, 12);
    REQUIRE(r.trace().switches().size() == 1);
    const auto& sw = r.trace().switches().front();
    CHECK(sw.fromBench == 3);
    CHECK(sw.toBench == 3);
    CHECK(sw.frame == 1);
    CHECK(sw.pipelineRequestMs == 8);
}
