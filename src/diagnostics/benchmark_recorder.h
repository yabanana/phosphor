#pragma once

#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "diagnostics/frame_trace.h"
#include "diagnostics/frame_stats.h"
#include "diagnostics/pass_timings.h"
#include "pipeline/pipeline_registry.h"

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace phosphor {

class SceneStore;
class GpuScene;
struct SceneSyncStats;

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
    // Submissions, completed slots and meshlet results need not have the same count.
    struct CpuSample {
        float sim, sync, prepare, ui, graph, submit, uploadBytes, deltaRecords, commands;
    };
    struct SceneSample {
        u32 visible, culledFrustum, culledDistance, culledSize, drawCommands;
    };
    struct MeshSample {
        u32 candidates, drawnA, frustum, cone, historyRejected, drawnB, occludedB, primitives, emitted, sizeCulled;
    };
    std::vector<CpuSample> cpu_;
    std::vector<SceneSample> scene_;
    std::vector<MeshSample> mesh_;
    std::vector<SceneReport::FullUploadFrame> fullUploads_;
    u32 structureChanges_ = 0, queueOverflow_ = 0, unacquired_ = 0, forcedUploads_ = 0;
    u32 overflowFrames_ = 0, historyResets_ = 0;
    std::vector<float> tlasMs_, probeMs_, probeNsPerRay_;
    u64 probeRays_ = 0, alphaTests_ = 0, opaqueAlphaTests_ = 0;
    std::optional<SwitchRecord> pendingSwitch_;
    u32 requests_ = 0;
    double requestMs_ = 0, compileMs_ = 0;

public:
    FrameStats display;
    F16MemorySamples memory;
    u32              frameFlags = 0; // FrameFlags of the frame being produced

    struct Submission {
        float sim, sync, prepare, ui, graph, submit;
        u64 bytes;
        u32 commands, wholeUpload;
    };
    void submitted(const SceneSyncStats&, const Submission&);
    void unacquired(const SceneSyncStats&);
    void structureChanged() { if (started()) ++structureChanges_; }
    void historyReset() { if (started()) ++historyResets_; }
    [[nodiscard]] u32 structureChanges() const { return structureChanges_; }
    void sampleScene(const SceneStore&, const GPUSceneCounters&, GpuDrivenMode);
    bool sampleMeshlets(const GPUMeshletCounters&, bool triangleCull);
    void sampleRt(const GPURtCounters&);

    /// Start measuring `frames` frames from GPU frame `firstFrame`.  Every sample vector is reserved, so recording does
    /// not allocate, and `heapUse` is read after that.  The per-pass vectors are sized for the graph of this moment: with
    /// none yet (no warm-up), or one compiled later with more timed units, they grow inside the measured frames.
    void begin(u64 firstFrame, u32 frames, u32 switches, const MeasurementStart& start, HeapUse (*heapUse)());
    [[nodiscard]] bool started() const { return firstFrame_ != ~0ull; }
    [[nodiscard]] bool measured(u64 frame) const { return started() && frame >= firstFrame_ && frame <= lastFrame_; }
    [[nodiscard]] const MeasurementStart& start() const { return start_; }
    [[nodiscard]] HeapUse heapAtStart() const { return heapAtStart_; }

    // A real switch takes precedence over a toggle. Both survive unacquired iterations.
    void beginIteration(const pipe::PipelineStats& stats, double requestMs);
    void switched(const SwitchRecord& record) { pendingSwitch_ = record; }
    void activated(u32 bench);
    void addFrame(FrameRecord record, const pipe::PipelineStats& stats, double requestMs);
    [[nodiscard]] u32 frameCount() const { return static_cast<u32>(trace_.frames().size()); }
    [[nodiscard]] const FrameTrace& trace() const { return trace_; }

    /// The frame graph was compiled: the per-pass statistics restart.
    void configurePasses(const rg::TimingPlan& plan, std::span<const rg::PassNode> passes);
    /// The GPU times of one completed frame, measured or not.
    void addPassTimes(u64 frame, const float* ms, const bool* valid, float spanMs, std::optional<u32> rays = std::nullopt);
    [[nodiscard]] const PassTimings& passTimings() const { return passTimings_; }

    /// Attach the GPU frame times and summarise every sample into `report` (its gpuTiming already set).  Returns the two
    /// frame counts when the per-pass statistics miss measured frames.
    [[nodiscard]] std::optional<PartialPasses> close(BenchReport& report, const std::vector<float>& gpuMs);

private:
    FrameTrace       trace_;
    PassTimings      passTimings_;
    u64              firstFrame_ = ~0ull;
    u64              lastFrame_  = ~0ull;
    MeasurementStart start_;
    HeapUse          heapAtStart_;
};

/// The final scene uses the GPU's instance counts when indirect arguments are supplied.
PassWork forwardWork(const GpuScene&, const SceneStore&, const u32* drawArgs, u64 pixels, u32 lights);

/// The stdout lines of the end of a run that come from the report alone (scripts collect them).
[[nodiscard]] std::string formatRtLine(const RtReport& r);
[[nodiscard]] std::string formatSceneLine(const SceneReport& s);
[[nodiscard]] std::string formatMeshletLine(const BenchReport& report);

} // namespace phosphor
