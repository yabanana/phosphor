#pragma once

#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "diagnostics/frame_trace.h"
#include "diagnostics/pass_timings.h"
#include "pipeline/pipeline_registry.h"

#include <optional>
#include <string>
#include <vector>

namespace phosphor {

/// Live blocks and bytes of the CPU heap.
struct HeapUse {
    u64 blocks = 0;
    u64 bytes  = 0;
};

/// The counters of the engine's modules when the measured frames start: the report gives what was added since.
struct MeasurementStart {
    u64                                 gpuAllocations        = 0;
    u64                                 commandBufferRebuilds = 0;
    pipe::PipelineStats                 pipelines{};
};

/// The measured frames whose GPU times the per-pass statistics hold, out of all of them.
struct PartialPasses {
    u32 passFrames     = 0;
    u32 measuredFrames = 0;
    bool operator==(const PartialPasses&) const = default;
};

/// The measured frames of a run: their window, their samples and the module counters at their start.  The per-pass
/// statistics also serve the interactive panel, so the recorder exists without a benchmark.
class BenchmarkRecorder {
public:
    struct SceneSamples {
        std::vector<float> sim, sceneSync, prepare, ui, graph, submit;            // CPU ms
        std::vector<float> uploadBytes, deltaRecords, cpuCommands;                 // per encoded frame
        std::vector<float> visible, culledFrustum, culledDistance, culledSize, drawCommands; // GPU counters
        u32 structureChanges  = 0;
        u32 queueOverflow     = 0;
        u32 unacquiredFrames  = 0; // iterations without a drawable
        u32 forcedFullUploads = 0;
        std::vector<SceneReport::FullUploadFrame> fullUploadFrames;
    };
    struct MeshletSamples {
        std::vector<float> candidates, drawnA, frustum, cone, historyRejected, drawnB, occludedB, primitives, emitted, sizeCulled;
        u32 overflowFrames = 0;
        u32 historyResets  = 0;
    };
    struct RtSamples {
        std::vector<float> tlasMs, probeMs, probeNsPerRay;
        u64 probeRays = 0, alphaTests = 0, opaqueAlphaTests = 0;
    };

    SceneSamples     scene;
    MeshletSamples   meshlets;
    RtSamples        rt;
    F16MemorySamples memory;
    u32              frameFlags = 0; // FrameFlags of the frame being produced

    /// Start measuring `frames` frames from GPU frame `firstFrame`.  Every sample vector is reserved, so recording does
    /// not allocate, and `heapUse` is read after that.  The per-pass vectors are sized for the graph of this moment: with
    /// none yet (no warm-up), or one compiled later with more timed units, they grow inside the measured frames.
    void begin(u64 firstFrame, u32 frames, u32 switches, const MeasurementStart& start, HeapUse (*heapUse)());
    [[nodiscard]] bool started() const { return firstFrame_ != ~0ull; }
    [[nodiscard]] bool measured(u64 frame) const { return started() && frame >= firstFrame_ && frame <= lastFrame_; }
    [[nodiscard]] const MeasurementStart& start() const { return start_; }
    [[nodiscard]] HeapUse heapAtStart() const { return heapAtStart_; }

    /// One measured CPU frame, its flags taken here.  `shown` is the switch it is the first to show: the iteration that
    /// performed one may have had no drawable, so the record and its flag are tied to a frame only here.
    void addFrame(FrameRecord record, const std::optional<SwitchRecord>& shown = {});
    [[nodiscard]] u32 frameCount() const { return static_cast<u32>(trace_.frames().size()); }
    [[nodiscard]] const FrameTrace& trace() const { return trace_; }

    /// The frame graph was compiled: the per-pass statistics restart.
    void configurePasses(const rg::TimingPlan& plan, const std::vector<std::string>& passNames,
                         const std::vector<std::string>& passShaders);
    /// The GPU times of one completed frame, measured or not.
    void addPassTimes(u64 frame, const float* ms, const bool* valid, float spanMs);
    [[nodiscard]] const PassTimings& passTimings() const { return passTimings_; }

    /// Attach the GPU frame times and summarise every sample into `report` (its gpuTiming already set).  Returns the two
    /// frame counts when the per-pass statistics miss measured frames.
    [[nodiscard]] std::optional<PartialPasses> close(BenchReport& report, const std::vector<float>& gpuMs);

private:
    FrameTrace       trace_;
    PassTimings      passTimings_;
    u64              firstFrame_         = ~0ull;
    u64              lastFrame_          = ~0ull;
    bool             passMeasureStarted_ = false;
    MeasurementStart start_;
    HeapUse          heapAtStart_;
};

/// The stdout lines of the end of a run that come from the report alone (scripts collect them).
[[nodiscard]] std::string formatRtLine(const RtReport& r);
[[nodiscard]] std::string formatSceneLine(const SceneReport& s);
[[nodiscard]] std::string formatMeshletLine(const BenchReport& report);

} // namespace phosphor
