#pragma once

#include "core/types.h"
#include "renderer/gi_lighting_epoch.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"


#include <memory>
#include <span>

namespace phosphor {

class AccelerationStructures;
class Camera;
class DirectLightingPasses;
class FrameCapture;
class GpuCapture;
class GpuScene;
class LinearCapture;
class MetalContext;
class MetalGraphExecutor;
class MetalTextureManager;
class PipelineCache;
class ReferenceSnapshot;
class ReflectionPasses;
class SceneRenderer;
class SceneStore;
class TestBench;
struct LaunchOptions;

struct RenderView;

/// What the captured signals and their metadata read from the frame being recorded.
struct CaptureScene {
    const Camera&             camera;
    double                    time;
    u64                       signalEpoch;
    const TestBench&          bench;
    const SceneStore&         store;
    std::span<const GPULight> lights;
    GiEnvironment             environment; // of the exported reference
};

/// The files a run writes from the GPU: the PNG and its sequence, the linear signal, the reference snapshot and the .gputrace.
/// Every write that waits for the GPU does so here.
class CaptureSet {
public:
    CaptureSet(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options, SceneRenderer& renderer,
               AccelerationStructures* rt, ReflectionPasses* reflections, DirectLightingPasses* directLighting);
    ~CaptureSet();
    CaptureSet(const CaptureSet&) = delete;
    CaptureSet& operator=(const CaptureSet&) = delete;

    void loadScene(const GpuScene& scene, const SceneStore& store, const MetalTextureManager& textures);
    /// Sizes the linear readback before the first measured frame.
    void reserveLinear(u32 width, u32 height);

    // Select the PNG and export the first nonempty material-class manifest, before visibility preparation.
    [[nodiscard]] bool schedule(u32 presented, const TestBench&, const SceneStore&);
    [[nodiscard]] bool pngDue() const { return pngDue_; }
    /// The linear signal must not be drawn by a fallback pipeline.
    [[nodiscard]] bool linearNeedsFinalPipelines() const;
    void prepareFrame(const RenderView& frame, const CaptureScene& scene);

    [[nodiscard]] u64 referenceVersion() const;
    [[nodiscard]] u64 linearVersion() const;
    [[nodiscard]] bool writesPng() const { return png_ != nullptr; }
    [[nodiscard]] bool writesLinear() const { return linear_ != nullptr; }
    /// This frame records the linear signal (known after prepareFrame).
    [[nodiscard]] bool linearActive() const;
    void addReferenceToGraph(rg::RenderGraph& graph);
    void addLinearToGraph(rg::RenderGraph& graph, rg::TextureRef source);
    void addPngToGraph(rg::RenderGraph& graph, rg::TextureRef color, u32 width, u32 height);
    void bind(MetalGraphExecutor& executor);

    /// After the submit; false when a sequence file could not be written.
    [[nodiscard]] bool submitted(const RenderView& frame);
    /// Call once the slot's frame has completed, before the slot is reused or the scene is reloaded.
    void slotCompleted(u32 slot);

    /// False without --gpu-capture.
    bool requestGpuCapture(const char* reason);
    /// Before the frame is encoded.
    void beginGpuFrame(u32 presented, u64 index);
    /// --gpu-capture-over-ms.
    void gpuFrameTime(u64 frame, float ms);

    /// After GPU idle, finish all requested outputs and the hot reload check.
    [[nodiscard]] bool finish();

private:
    [[nodiscard]] bool checkHotReload(u32 reloads) const;
    [[nodiscard]] bool writeSequenceFrame(const RenderView& frame, u64 captureFrame);

    MetalContext&         context_;
    PipelineCache&        pipelines_;
    const LaunchOptions&  options_;
    DirectLightingPasses* directLighting_;
    std::unique_ptr<ReferenceSnapshot> reference_;
    std::unique_ptr<LinearCapture>     linear_;
    std::unique_ptr<FrameCapture>      png_;
    std::unique_ptr<GpuCapture>        trace_;
    rg::BufferRef  pngReadbackRef_;
    rg::TextureRef pngSourceRef_;
    bool pngDue_ = false;
    bool pngTaken_ = false;
    bool manifestPending_;
};

} // namespace phosphor
