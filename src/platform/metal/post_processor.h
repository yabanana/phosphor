#pragma once
#include "platform/metal/metal_context.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/history_registry.h"
#include "renderer/exposure.h"
#include "renderer/post_layout.h"
#include "renderer/temporal_layout.h"
#include "rendergraph/render_graph.h"
#include <MetalFX/MetalFX.hpp>
#include <array>
#include <future>
#include <memory>

namespace phosphor {
struct LaunchOptions;
struct RenderingReport;
class PipelineCache;
class VisibilityRenderer;
class TemporalWorker;
class PostProcessor {
  public:
    // Engine owns the immutable options for the renderer lifetime.
    PostProcessor(MetalContext &, PipelineCache &, const LaunchOptions &);
    ~PostProcessor();
    void prewarm(u32 width, u32 height);
    GPUTemporalParams prepareFrame(u32 slot, u64 frame, u32 view, HistoryRegistry::Extent extent,
                                   const float *matrix, u64 scene, bool cut, bool forceReset, float dt,
                                   float exposure, float headroom = 1);
    void finishFrame(const float *matrix);
    rg::TextureRef addToGraph(rg::RenderGraph &, VisibilityRenderer &, rg::TextureRef drawable,
                              rg::Format outputFormat = rg::Format::BGRA8Srgb);
    rg::TextureRef addSDRCapture(rg::RenderGraph &, rg::TextureRef display);
    // Borrowed exact graph version consumed by Luminance histogram.
    [[nodiscard]] rg::TextureRef exposureInput()const{return input_;}
    void bindFrame(class MetalGraphExecutor &);
    [[nodiscard]] const char* resetReason() const { return histories_.get(view_).resetReason; }
    void fillReport(RenderingReport& report) const;
    bool checkExposure(const std::array<u32, ExposureBins> &referenceHistogram,
                       const std::array<u32, ExposureBins> &low, const std::array<u32, ExposureBins> &high) const;
    bool checkCurves() const;

  private:
    [[nodiscard]] bool temporalReady() const;
    void configure(u32 width, u32 height);
    void requestScaler(u32 view);
    void scheduleScaler(u32 view);
    void retireAfterFrames(std::shared_ptr<MTL4FX::TemporalScaler> scaler);
    [[nodiscard]] u32 settleFrames() const;
    void collectScalers(bool wait);
    void releaseTargets();
    void bind(rg::PassContext &, MTL4::ArgumentTable *);
    void encodeUpscale(rg::PassContext &);
    void finishWorkerCopy(rg::PassContext &);
    bool usesWorker() const;
    MetalContext &context_;
    PipelineCache &pipelines_;
    const LaunchOptions& options_;
    const bool physicalFloat32_;
    HistoryRegistry histories_;
    struct View {
        std::shared_ptr<TemporalWorker> worker;
        std::future<std::shared_ptr<TemporalWorker>> pendingWorker;
        MTL::Buffer *workerBuffer = nullptr;
        std::shared_ptr<MTL4FX::TemporalScaler> scaler;
        std::future<std::shared_ptr<MTL4FX::TemporalScaler>> pending;
        u32 requestedWidth = 0, requestedHeight = 0;
        MTL::Buffer *exposureState = nullptr;
        MTL::Texture *exposure = nullptr;
        bool failed = false, exposureValid = false, requestDeferred = false;
        u64 exposureScene = ~u64{0};
    };
    std::array<View, HistoryRegistry::MaxViews> views_{};
    std::vector<std::shared_ptr<TemporalWorker>> retiredWorkers_;
    struct Slot {
        MTL::Texture *output = nullptr;
        MTL::Buffer *histogram = nullptr;
    };
    std::array<Slot, METAL_FRAMES_IN_FLIGHT> slots_{};
    std::array<MTL4::ArgumentTable *, 7> tables_{};
    MTL::Buffer *curveReadback_ = nullptr;
    pipe::PipelineHandle curveProbe_;
    pipe::PipelineHandle clear_, histogram_, reduce_, native_, presentSDR_, presentEDR_, capture_;
    u32 width_ = 0, height_ = 0, slot_ = 0, view_ = 0, stableFrames_ = 0;
    u64 frame_ = 0, temporalFrames_ = 0, fallbackFrames_ = 0, resets_ = 0;
    bool supported_ = false, reset_ = true;
    std::array<float, 2> scalerJitter_{};
    float mipBias_ = 0;
    GPUPostParams params_{};
    MTL::GPUAddress paramsAddress_ = 0;
    rg::TextureRef input_, depth_, motion_, reactive_, output_, exposure_;
    rg::BufferRef histogramRef_, stateRef_, workerBridge_;
};
} // namespace phosphor
