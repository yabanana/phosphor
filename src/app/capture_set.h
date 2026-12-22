#pragma once

#include "core/types.h"
#include "renderer/gi_lighting_epoch.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"

#include <glm/glm.hpp>

#include <array>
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

/// The frame being recorded or just submitted.
struct FrameObservation {
    u32  slot = 0;
    u64  index = 0;
    u32  presented = 0; // frames presented before this one
    u32  view = 0;
    bool cameraCut = false;
    bool historyValid = false;
    std::array<float, 2> jitter{};
    u32  width = 0, height = 0; // input (render) extent
};

/// What the captured signals and their metadata read from the frame being recorded.
struct CaptureScene {
    const FrameConstants&     constants;
    const Camera&             camera;
    glm::vec3                 eye; // the rendered camera position
    const glm::mat4&          unjitteredViewProjection;
    double                    time;
    u64                       sceneEpoch, signalEpoch;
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

    /// The linear signal asked for has no producer: the run must end before its first frame.
    [[nodiscard]] bool refused() const { return refused_; }

    void loadScene(const GpuScene& scene, const SceneStore& store, const MetalTextureManager& textures);
    /// Sizes the linear readback before the first measured frame.
    void reserveLinear(u32 width, u32 height);

    /// Before the graph key: decides whether this frame is the PNG.
    void schedule(u32 presented);
    [[nodiscard]] bool pngDue() const { return pngDue_; }
    /// The linear signal must not be drawn by a fallback pipeline.
    [[nodiscard]] bool linearNeedsFinalPipelines() const;
    void prepareFrame(const FrameObservation& frame, const CaptureScene& scene);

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
    [[nodiscard]] bool submitted(const FrameObservation& frame);
    /// Call once the slot's frame has completed, before the slot is reused or the scene is reloaded.
    void slotCompleted(u32 slot);

    /// False without --gpu-capture.
    bool requestGpuCapture(const char* reason);
    /// Before the frame is encoded.
    void beginGpuFrame(u32 presented, u64 index);
    /// --gpu-capture-over-ms.
    void gpuFrameTime(u64 frame, float ms);

    /// End of the run, GPU idle: writes the PNG; false when it is missing or cannot be written.
    [[nodiscard]] bool finish();
    /// --debug-hot-reload: exact check of the captured frame; true on PASS.
    [[nodiscard]] bool checkHotReload(u32 reloads) const;

private:
    [[nodiscard]] bool writeSequenceFrame(const FrameObservation& frame, u64 captureFrame);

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
    bool refused_ = false;
};

} // namespace phosphor
