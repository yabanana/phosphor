#include "diagnostics/benchmark_recorder.h"

namespace phosphor {

void BenchmarkRecorder::begin(u64 firstFrame, u32 frames, u32 switches, const MeasurementStart& start, HeapUse (*heapUse)()) {
    firstFrame_ = firstFrame;
    lastFrame_  = firstFrame + frames - 1;
    // The denoiser fixture starts inside its first frame, which may already have counted a history reset.
    scene    = {};
    meshlets = {};
    samples_.reserve(frames);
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
    start_       = start;
    heapAtStart_ = heapUse();
}

void BenchmarkRecorder::addFrame(FrameRecord record) {
    record.index = frameCount();
    record.flags = frameFlags;
    trace_.addFrame(record);
    samples_.push_back({record.frameMs, record.cpuMs, 0.0f, record.waitMs});
}

void BenchmarkRecorder::configurePasses(const rg::TimingPlan& plan, const std::vector<std::string>& passNames,
                                        const std::vector<std::string>& passShaders) {
    passTimings_.configure(plan, passNames, passShaders);
    passMeasureStarted_ = false;
}

void BenchmarkRecorder::addPassTimes(u64 frame, const float* ms, const bool* valid, float spanMs) {
    if (measured(frame) && !passMeasureStarted_) {
        passTimings_.beginMeasure(static_cast<u32>(lastFrame_ - firstFrame_ + 1));
        passMeasureStarted_ = true;
    }
    passTimings_.addFrame(frame, ms, valid, spanMs);
    if (passMeasureStarted_ && frame == lastFrame_) passTimings_.endMeasure();
}

std::optional<PartialPasses> BenchmarkRecorder::close(BenchReport& report, const std::vector<float>& gpuMs) {
    const u32 passFrames = passTimings_.endMeasure();
    for (size_t i = 0; i < samples_.size() && i < gpuMs.size(); ++i) samples_[i].gpuMs = gpuMs[i];
    trace_.setGpuTimes(gpuMs);
    summarizeSamples(samples_, report);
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
    if (passFrames >= frameCount()) return std::nullopt;
    return PartialPasses{passFrames, frameCount()};
}

} // namespace phosphor
