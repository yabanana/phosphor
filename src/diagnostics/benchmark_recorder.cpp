#include "diagnostics/benchmark_recorder.h"

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include <algorithm>
#include <cstdio>

namespace phosphor {

void BenchmarkRecorder::begin(u64 firstFrame, u32 frames, u32 switches, const MeasurementStart& start, HeapUse (*heapUse)()) {
    firstFrame_ = firstFrame;
    lastFrame_  = firstFrame + frames - 1;
    trace_.reserve(frames, switches);
    for (std::vector<float>* v :
         {&scene.sim, &scene.sceneSync, &scene.prepare, &scene.ui, &scene.graph, &scene.submit, &scene.uploadBytes,
          &scene.deltaRecords, &scene.cpuCommands, &scene.visible, &scene.culledFrustum, &scene.culledDistance,
          &scene.culledSize, &scene.drawCommands, &meshlets.candidates, &meshlets.drawnA, &meshlets.frustum, &meshlets.cone,
          &meshlets.historyRejected, &meshlets.drawnB, &meshlets.occludedB, &meshlets.primitives, &meshlets.emitted,
          &meshlets.sizeCulled, &rt.tlasMs, &rt.probeMs, &rt.probeNsPerRay}) {
        v->reserve(frames);
    }
    scene.fullUploadFrames.reserve(frames); // at most one per measured frame
    passTimings_.reserveMeasure(frames);
    start_       = start;
    heapAtStart_ = heapUse();
}

void BenchmarkRecorder::beginIteration(const pipe::PipelineStats& stats, double requestMs) {
    frameFlags = 0;
    if (pendingSwitch_) return;
    requests_ = stats.requests;
    requestMs_ = requestMs;
    compileMs_ = stats.renderThreadCompileMs;
}

void BenchmarkRecorder::activated(u32 bench) {
    if (started() && !pendingSwitch_) pendingSwitch_ = SwitchRecord{.fromBench = bench, .toBench = bench};
}

void BenchmarkRecorder::addFrame(FrameRecord record, const pipe::PipelineStats& stats, double requestMs) {
    record.flags = frameFlags;
    if (pendingSwitch_) {
        auto& sw = *pendingSwitch_;
        sw.pipelinesRequested = stats.requests - requests_;
        sw.pipelineRequestMs = static_cast<float>(requestMs - requestMs_);
        sw.renderThreadCompileMs = static_cast<float>(stats.renderThreadCompileMs - compileMs_);
        sw.frame = frameCount();
        trace_.addSwitch(sw);
        pendingSwitch_.reset();
        record.flags |= FrameBenchSwitch;
    }
    trace_.addFrame(record);
}

void BenchmarkRecorder::configurePasses(const rg::TimingPlan& plan, std::span<const rg::PassNode> passes) {
    passTimings_.configure(plan, passes);
    if (started()) passTimings_.reserveMeasure(static_cast<u32>(lastFrame_ - firstFrame_ + 1));
}

void BenchmarkRecorder::unacquired(const SceneSyncStats& sync) {
    if (!started()) return;
    ++scene.unacquiredFrames;
    if (sync.ownStructure) ++scene.structureChanges;
}

void BenchmarkRecorder::submitted(const SceneSyncStats& sync, const Submission& s) {
    scene.sim.push_back(s.sim);
    scene.sceneSync.push_back(s.sync);
    scene.prepare.push_back(s.prepare);
    scene.ui.push_back(s.ui);
    scene.graph.push_back(s.graph);
    scene.submit.push_back(s.submit);
    scene.uploadBytes.push_back(static_cast<float>(s.bytes));
    scene.deltaRecords.push_back(static_cast<float>(sync.deltaRecords()));
    scene.cpuCommands.push_back(static_cast<float>(s.commands));
    if (sync.ownStructure) ++scene.structureChanges;
    if (sync.forcedFull) ++scene.forcedFullUploads;
    if (s.wholeUpload && scene.fullUploadFrames.size() < scene.fullUploadFrames.capacity())
        scene.fullUploadFrames.push_back({frameCount(), s.wholeUpload});
}

void BenchmarkRecorder::sampleScene(const SceneStore& store, const GPUSceneCounters& c, GpuDrivenMode mode) {
    const bool gpu = mode == GpuDrivenMode::On;
    scene.visible.push_back(static_cast<float>(gpu ? c.visible : store.instanceCount()));
    scene.culledFrustum.push_back(static_cast<float>(c.culledFrustum));
    scene.culledDistance.push_back(static_cast<float>(c.culledDistance));
    scene.culledSize.push_back(static_cast<float>(c.culledSize));
    // The CPU path issues one draw per nonempty bucket. The GPU already counted its own commands.
    const auto draws = gpu ? c.drawCommands : std::ranges::count_if(store.buckets(), [](const auto& b) { return b.count > 0; });
    scene.drawCommands.push_back(static_cast<float>(draws));
    scene.queueOverflow = std::max(scene.queueOverflow, c.queueOverflow);
}

bool BenchmarkRecorder::sampleMeshlets(const GPUMeshletCounters& c, bool triangleCull) {
    meshlets.candidates.push_back(static_cast<float>(c.candidates));
    meshlets.drawnA.push_back(static_cast<float>(c.drawnA));
    meshlets.frustum.push_back(static_cast<float>(c.frustum));
    meshlets.cone.push_back(static_cast<float>(c.cone));
    meshlets.historyRejected.push_back(static_cast<float>(c.historyRejected));
    meshlets.drawnB.push_back(static_cast<float>(c.drawnB));
    meshlets.occludedB.push_back(static_cast<float>(c.occludedB));
    const auto primitives = c.primitivesA + c.primitivesB;
    meshlets.primitives.push_back(static_cast<float>(primitives));
    meshlets.emitted.push_back(static_cast<float>(triangleCull ? c.emitted : primitives));
    meshlets.sizeCulled.push_back(static_cast<float>(c.sizeCulled));
    if (c.overflow) ++meshlets.overflowFrames;
    return c.overflow != 0;
}

void BenchmarkRecorder::sampleRt(const GPURtCounters& c) {
    rt.probeRays += c.rays;
    rt.alphaTests += c.alphaTests;
    rt.opaqueAlphaTests += c.opaqueAlphaTests;
}

void BenchmarkRecorder::addPassTimes(u64 frame, const float* ms, const bool* valid, float spanMs, std::optional<u32> rays) {
    const auto sample = passTimings_.addFrame(ms, valid, spanMs, measured(frame));
    if (!rays) return;
    if (sample.updateParts == 2) rt.tlasMs.push_back(sample.update);
    if (sample.probeValid && *rays) {
        rt.probeMs.push_back(sample.probe);
        rt.probeNsPerRay.push_back(sample.probe * 1000000.0f / static_cast<float>(*rays));
    }
}

std::optional<PartialPasses> BenchmarkRecorder::close(BenchReport& report, const std::vector<float>& gpuMs) {
    trace_.setGpuTimes(gpuMs);
    summarizeSamples(trace_.frames(), report);
    memory.fill(report.memory);

    SceneReport& sr      = report.scene;
    sr.structureChanges  = scene.structureChanges;
    sr.queueOverflow     = scene.queueOverflow;
    sr.unacquiredFrames  = scene.unacquiredFrames;
    sr.forcedFullUploads = scene.forcedFullUploads;
    sr.fullUploadFrames  = scene.fullUploadFrames;
    sr.uploadBytes       = summarize(scene.uploadBytes);
    sr.deltaRecords      = summarize(scene.deltaRecords);
    sr.visible           = summarize(scene.visible);
    sr.culledFrustum     = summarize(scene.culledFrustum);
    sr.culledDistance    = summarize(scene.culledDistance);
    sr.culledSize        = summarize(scene.culledSize);
    sr.drawCommands      = summarize(scene.drawCommands);
    sr.cpuCommands       = summarize(scene.cpuCommands);

    CpuPhasesReport& cp = report.cpuPhases;
    cp.sim              = summarize(scene.sim);
    cp.sceneSync        = summarize(scene.sceneSync);
    cp.prepare          = summarize(scene.prepare);
    cp.ui               = summarize(scene.ui);
    cp.graph            = summarize(scene.graph);
    cp.submit           = summarize(scene.submit);

    MeshletReport& m  = report.meshlets;
    m.overflowFrames  = meshlets.overflowFrames;
    m.historyResets   = meshlets.historyResets;
    m.candidates      = summarize(meshlets.candidates);
    m.drawnA          = summarize(meshlets.drawnA);
    m.frustum         = summarize(meshlets.frustum);
    m.cone            = summarize(meshlets.cone);
    m.historyRejected = summarize(meshlets.historyRejected);
    m.drawnB          = summarize(meshlets.drawnB);
    m.occludedB       = summarize(meshlets.occludedB);
    m.primitives      = summarize(meshlets.primitives);
    m.emitted         = summarize(meshlets.emitted);
    m.sizeCulled      = summarize(meshlets.sizeCulled);

    report.rt.tlasUpdateMs     = summarize(rt.tlasMs);
    report.rt.probeMs          = summarize(rt.probeMs);
    report.rt.probeNsPerRay    = summarize(rt.probeNsPerRay);
    report.rt.probeRays        = rt.probeRays;
    report.rt.alphaTests       = rt.alphaTests;
    report.rt.opaqueAlphaTests = rt.opaqueAlphaTests;

    if (!report.gpuTiming) return std::nullopt;
    passTimings_.summarize(report.passes, report.gpuPassSumMs, report.gpuFrameSpanMs);
    const u32 passFrames = passTimings_.measuredFrames();
    if (passFrames >= frameCount()) return std::nullopt;
    return PartialPasses{passFrames, frameCount()};
}

PassWork forwardWork(const GpuScene& scene, const SceneStore& store, const u32* args, u64 pixels, u32 lights) {
    PassWork w{.pass = "Forward", .pixels = pixels, .lights = lights};
    const auto& infos = scene.meshInfos();
    const u64 totalVertices = scene.vertices().size();
    const auto buckets = store.buckets();
    for (const auto& b : buckets) {
        if (b.mesh >= infos.size() || infos[b.mesh].indexCount == 0) continue;
        const u64 instances = args ? args[2 * b.command] : b.count;
        if (instances == 0) continue;
        const GPUMeshInfo& info = infos[b.mesh];
        const u64 end = b.mesh + 1 < infos.size() ? infos[b.mesh + 1].vertexOffset : totalVertices;
        const u64 meshVertices = end > info.vertexOffset ? end - info.vertexOffset : 0;
        ++w.draws;
        w.instances += instances;
        w.indices += u64(info.indexCount) * instances;
        w.vertices += meshVertices * instances;
    }
    return w;
}

std::string formatRtLine(const RtReport& r) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "RT %u BLAS (%llu bytes, %u compacted) | %u instances/%u slots | TLAS %llu builds %llu refits | "
                  "update %.4f ms | probe %s %llu rays %.4f ns/ray | proxy %s %llu/%llu triangles",
                  r.blasCount, static_cast<unsigned long long>(r.blasBytes), r.compactedCount, r.instances, r.capacity,
                  static_cast<unsigned long long>(r.tlasBuilds), static_cast<unsigned long long>(r.tlasRefits),
                  static_cast<double>(r.tlasUpdateMs.mean), r.probe.c_str(), static_cast<unsigned long long>(r.probeRays),
                  static_cast<double>(r.probeNsPerRay.mean), r.proxyMode.c_str(),
                  static_cast<unsigned long long>(r.proxyTriangles), static_cast<unsigned long long>(r.fullTriangles));
    return buf;
}

std::string formatSceneLine(const SceneReport& s) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "SCENE gpu-driven %s | instances %u slots %u buckets %u materials %u commands %u | upload %.1f KiB/frame "
                  "(p99 %.1f) | records %.0f | visible %.0f | culled frustum %.0f distance %.0f size %.0f | draws %.0f | "
                  "cpu commands %.0f (min %.0f max %.0f) | structure changes %u | queue overflow %u",
                  s.mode.c_str(), s.instances, s.slots, s.buckets, s.materials, s.commands,
                  static_cast<double>(s.uploadBytes.mean) / 1024.0, static_cast<double>(s.uploadBytes.p99) / 1024.0,
                  static_cast<double>(s.deltaRecords.mean), static_cast<double>(s.visible.mean),
                  static_cast<double>(s.culledFrustum.mean), static_cast<double>(s.culledDistance.mean),
                  static_cast<double>(s.culledSize.mean), static_cast<double>(s.drawCommands.mean),
                  static_cast<double>(s.cpuCommands.mean), static_cast<double>(s.cpuCommands.min),
                  static_cast<double>(s.cpuCommands.max), s.structureChanges, s.queueOverflow);
    return buf;
}

std::string formatMeshletLine(const BenchReport& report) {
    const MeshletReport& m = report.meshlets;
    const DeviceReport&  h = report.hardware;
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "MESHLET path %s cull %s hiz %s cook %s | meshlets %u capacity %llu | candidates %.0f | A drawn %.0f "
                  "frustum %.0f cone %.0f size %.0f history %.0f | B drawn %.0f occluded %.0f | primitives %.0f emitted %.0f "
                  "| overflow frames %u | history resets %u | device %s (%s) effective %s",
                  m.path.c_str(), m.cull.c_str(), m.hizEffective.c_str(), m.cook.c_str(), m.meshlets,
                  static_cast<unsigned long long>(m.candidateCapacity), static_cast<double>(m.candidates.mean),
                  static_cast<double>(m.drawnA.mean), static_cast<double>(m.frustum.mean), static_cast<double>(m.cone.mean),
                  static_cast<double>(m.sizeCulled.mean), static_cast<double>(m.historyRejected.mean),
                  static_cast<double>(m.drawnB.mean), static_cast<double>(m.occludedB.mean),
                  static_cast<double>(m.primitives.mean), static_cast<double>(m.emitted.mean), m.overflowFrames,
                  m.historyResets, h.physicalDevice.c_str(), h.physicalFamily.c_str(), h.effectiveCapabilities.c_str());
    return buf;
}

} // namespace phosphor
