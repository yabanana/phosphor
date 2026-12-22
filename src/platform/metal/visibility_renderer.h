#pragma once
#include "platform/metal/feature_pipelines.h"
#include "platform/metal/metal_context.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/union_owner_readiness.h"
#include "renderer/visibility_layout.h"
#include "renderer/material_class_table.h"
#include "renderer/temporal_layout.h"
#include "renderer/overflow_skip.h"
#include "renderer/exposure.h"
#include "rendergraph/render_graph.h"
#include <algorithm>
#include <array>
#include <memory>
#include <unordered_map>

namespace phosphor {
class PipelineCache;
class SceneRenderer;
class MeshRenderer;
class SceneStore;
class GpuScene;
class AccelerationStructures;
class RtConsumer;
class MetalGraphExecutor;
namespace rg {
class PassContext;
}

// F7: material-class tile lists, linear resolve, denoiser guides and an
// indexed overflow fallback. Resources and dependencies belong to the graph.
class VisibilityRenderer {
  public:
    VisibilityRenderer(MetalContext &context, PipelineCache &pipelines, SceneRenderer &scene, MeshRenderer &mesh,
                       bool binning, bool checks = false, bool tileResolve = false, bool adaptive = false, bool lighting = false);
    ~VisibilityRenderer();
    void prepareFrame(u32 slot, u32 width, u32 height, u32 outputWidth, u32 outputHeight, const SceneStore &store,
                      std::array<u32, 3> defaultTextures, float exposure, u32 debugMode,
                      const GPUTemporalParams &temporal, const FrameConstants &constants);
    rg::TextureRef addResolve(rg::RenderGraph &graph, rg::TextureRef visibility, rg::TextureRef depth);
    // exposureInput names the SAME graph version used by Post histogram.
    // Raw resolve/guide checks keep their independent original attachments.
    void addChecks(rg::RenderGraph &graph,rg::TextureRef exposureInput);
    bool check(const GpuScene &geometry);
    [[nodiscard]] bool needsPoseReset(u32 view, u64 bytes) const {
        return view >= previousInstances_.size() || !previousInstances_[view] || bytes > poseCapacity_;
    }
    /// F15.2 (ticket 21): --resolve-features all (the resolve of a scene with features uses the all-lobes pipeline, no feature bins:
    /// the exact-equivalence reference) and --debug-class-drop-lobes (every class bin pipeline compiled without those lobes).
    /// `classBudget` (--debug-class-budget) shrinks the class table so that the overflow bin is exercised on small fixtures.
    void setFeatureDebug(bool forceAllLobes, u32 dropLobes, u32 classBudget = VISIBILITY_FEATURE_CLASSES) {
        forceAllLobes_ = forceAllLobes; dropLobes_ = dropLobes; classBudget_ = classBudget;
    }
    /// Frames resolved through per-class feature bins, and the table of the latest of them.
    [[nodiscard]] u64 featureBinnedFrames() const { return featureBinnedFrames_; }
    [[nodiscard]] const MaterialClassTable& classTable() const { return classTable_; }
    [[nodiscard]] u64 binnedFrames() const { return binnedFrames_; }
    [[nodiscard]] u64 genericFrames() const { return genericFrames_; }
    [[nodiscard]] u32 checkCount() const { return checksCount_; }
    [[nodiscard]] u32 checkFailures() const { return checkFailures_; }
    [[nodiscard]] std::array<u32, 2> adaptiveStats() const;
    [[nodiscard]] const std::array<u32, ExposureBins> &checkedHistogram() const { return checkedHistogram_; }
    [[nodiscard]] const std::array<u32, ExposureBins> &checkedHistogramLow() const { return checkedHistogramLow_; }
    [[nodiscard]] const std::array<u32, ExposureBins> &checkedHistogramHigh() const { return checkedHistogramHigh_; }
    void addPoseSnapshot(rg::RenderGraph &graph);
    void resetGraphRefs() { poses_ = {}; composedColor_ = {}; composedReactive_ = {}; }
    // environment: the scene's declared isotropic radiance, used by the F13
    // path (flag 16) for ambient fallbacks. Background: pixels without geometry.
    void prepareLighting(u32 flags, u32 sunIndex, std::array<float, 3> environment = {}, float sunAngularRadius = 0);
    /// F16 ticket 14a: the lighting record of the last prepareLighting (value-initialised before the first): the words the
    /// transparent fragments copy (bit 16, the environment, the sun's angular radius).
    [[nodiscard]] const GPUResolveLightingParams& lightingParams() const { return lightingRecord_; }
    void setBackground(std::array<float, 3> radiance) { background_ = radiance; }
    /// F15.1 (ticket 17): called before prepareFrame.  allowed = the resolve owns the diffuse term (no external diffuse composite); the camera
    /// is the unjittered reverse-Z infinite projection (tan of the half field of view per axis).  The screen-space diffusion of volumetric
    /// subsurface is active when allowed, the scene has a volumetric material and the compute resolve runs (not the on-tile experiment).
    void setSubsurface(bool allowed, float nearPlane, float tanHalfFovX, float tanHalfFovY) {
        subsurfaceAllowed_ = allowed; sssNear_ = nearPlane; sssTanX_ = tanHalfFovX; sssTanY_ = tanHalfFovY;
    }
    [[nodiscard]] bool subsurfaceActive() const { return subsurface_; }
    /// F15.1 (ticket 17/18): the OPTIONAL RT tier of the volumetric subsurface (--subsurface-mode rt-walk).  `rt` = the acceleration structures
    /// (null = the tier is not available: the screen-space diffusion serves, the reason is the caller's to log); `samples` walks per pixel and frame,
    /// `maxSteps` the hard bound of one walk; `flags` = SSS_WALK_* (gpu_types.h).  Call once after construction (it requests the kernel).
    void setSubsurfaceWalk(AccelerationStructures* rt, u32 samples, u32 maxSteps, u32 flags);
    /// F16 ticket 18a: --transparency on (this renderer exists on the visibility path only); called once at init.  The RT walk then also
    /// serves the glass walk to a scene whose instances request MATERIAL_FLAG_BLEND (transmittedShadowCasters).
    void setTransparencyEffective(bool effective) { transparencyEffective_ = effective; }
    /// After AccelerationStructures::prepareFrame: binds the walk's intersection function table for this frame slot.
    void prepareSubsurfaceWalk(u32 slot);
    [[nodiscard]] bool subsurfaceWalkActive() const { return walk_; }
    /// Temporal accumulation + spatial prefilter of the walk signal (default on): `window` = prefilter radius, `maxCount` = history length bound (<= 255).
    void setSubsurfaceAccumulation(bool enabled, u32 window, u32 maxCount, bool noReject = false, u32 seed = 0) { accumulate_ = enabled; accumWindow_ = window; accumMaxCount_ = std::min(maxCount, 255u); accumNoReject_ = noReject; walkSeed_ = seed; }
    /// A signature of everything the accumulated walk depends on besides the camera (the lights): a change starts a new history.
    void setSubsurfaceLightsSignature(u64 signature) { if (signature != lightsSignature_) { lightsSignature_ = signature; histResetRequested_ = true; ++lightsResets_; } }
    [[nodiscard]] u32 subsurfaceHistoryResets() const { return lightsResets_; }
    /// Binds the ping-pong history textures of the accumulation (after the graph is built).
    void bindFrame(MetalGraphExecutor &executor);
    /// The walk's gain target (rgb = weight x exiting radiance per unit uniform dome radiance, a = weight): the reflection composite multiplies its
    /// ambient / GI diffuse term by it for walk pixels.  Valid after addResolve in a graph with the walk pass.
    [[nodiscard]] rg::TextureRef subsurfaceGain() const { return walk_ ? sssGain_ : rg::TextureRef{}; }
    /// Graph-key value of the subsurface path: 0 none, 1 screen-space diffusion, 2 RT walk.
    [[nodiscard]] u32 subsurfaceKey() const { return subsurface_ ? (walk_ ? 2u : 1u) : 0u; }
    void setLightingTextures(rg::TextureRef sun, rg::TextureRef direct, rg::TextureRef gi, rg::TextureRef giBack = {});
    /// F16 ticket 38b2: requests (never serves) every DECALS twin of the resolve the frame can be served by (renderer/decal_sites.h
    /// decalResolveTwins) and, per generic twin, the DECALS twin of the overflow fallback at slot 112 + so (ticket 38c), and returns true
    /// when every one is final.  std::logic_error on the tile and adaptive resolves.
    [[nodiscard]] bool requestDecalResolve(const SceneStore& store);
    /// Before prepareFrame: DecalPasses::present() of the frame (the generic resolve is then served with DECALS).
    void setDecalsApplied(bool applied) { decalsApplied_ = applied; }
    /// While the graph is built: the written tile masks of "Decal tile mask", invalid when decals are absent ("Material resolve" reads them).
    void setDecalMasks(rg::BufferRef masks) { decalMasks_ = masks; }
    /// While the graph is built: "Decal rows (resolved)", invalid without the pass (ticket 41).
    void setDecalRows(rg::BufferRef rows) { decalRows_ = rows; }
    /// TEST ONLY, the negative control of the binning comparison: the legacy classes are served without DECALS on a decorated frame; their
    /// twins are still requested and awaited.
    void setDecalClassNoMarker(bool on) { decalClassNoMarker_ = on; }
    /// TEST ONLY (--debug-decals-corrupt no-overflow, ticket 38c): the overflow fallback is served without DECALS on a decorated frame; its
    /// DECALS twin is still requested and awaited.
    void setDecalOverflowNoMarker(bool on) { decalOverflowNoMarker_ = on; }
    rg::BufferRef importPoseHistory(rg::RenderGraph& graph);
    [[nodiscard]] MTL::GPUAddress paramsAddress() const { return paramsAddress_; }
    [[nodiscard]] MTL::GPUAddress temporalAddress() const { return temporalAddress_; }
    [[nodiscard]] MTL::GPUAddress previousPoseAddress() const { return previousInstances_[view_]->gpuAddress(); }
    rg::TextureRef addPresent(rg::RenderGraph &graph, rg::TextureRef drawable);
    // Post-lighting selection must never retarget the already-declared resolve
    // writes. Encode callbacks bind outputs_ after the whole graph is built.
    void replaceColor(rg::TextureRef value) { composedColor_=value; }
    void replaceReactive(rg::TextureRef value) { composedReactive_ = value; } // F16 ticket 20a: the Transparency composite's "Reactive mask with transparents"
    [[nodiscard]] rg::TextureRef color() const { return composedColor_.valid() ? composedColor_ : outputs_[0]; }
    [[nodiscard]] rg::TextureRef visibility() const { return visibility_; }
    [[nodiscard]] rg::TextureRef normalRoughness() const { return outputs_[1]; }
    [[nodiscard]] rg::TextureRef diffuseAlbedo() const { return outputs_[2]; }
    [[nodiscard]] rg::TextureRef specularAlbedo() const { return outputs_[3]; }
    [[nodiscard]] rg::TextureRef reactiveMask() const { return composedReactive_.valid() ? composedReactive_ : outputs_[5]; } // F16 ticket 20a
    [[nodiscard]] rg::TextureRef depth() const { return depth_; }
    [[nodiscard]] rg::TextureRef motion() const { return outputs_[4]; }
    // F16 ticket 13a: the skip twin of the "Visibility overflow fallback" pipeline (transparent instances are not rasterised by this pass).
    /// Arms the twin request of whatever this pass serves; `loading` also requests and waits for the twin of the base fallback pipeline (scene load).
    /// `listBits`: the frame's transparentListBits (ticket 24).
    void requestTransparentOverflow(bool loading, u32 listBits);
    /// False until the twin of the last served pipeline is final (true under the overflow-opaque control).
    [[nodiscard]] bool transparentOverflowReady() const;
    /// Before prepareFrame: the skip runs this frame, the control is active, the scene still declares or holds a blended material (false disarms).
    /// `listBits`: the frame's transparentListBits (ticket 24).
    void setTransparentOverflowSkip(bool skip, bool control, bool wanted, u32 listBits);
    /// The last prepareFrame chose the twin.
    [[nodiscard]] bool transparentOverflowServed() const;
    /// F16 ticket 22: requests (never serves) the skip twin of the last served pipeline with `listBits` (the gate bits of a held edit).
    void prewarmTransparentOverflow(u32 listBits);
    /// F16 ticket 22: the skip twin of the last served pipeline with `listBits` is final (true under the overflow-opaque control).
    [[nodiscard]] bool transparentOverflowReadyFor(u32 listBits) const;
    /// F16 R7 (closing review, item 3; second closing review, item 1): a scene load, before its prewarm: whether TRANSPARENCY_BLEND is
    /// reachable without a held edit, and no later base yet (OverflowSkipPipelines::beginLoad).
    void beginTransparentOverflowLoad(bool blendReachable) { overflowSkip_.beginLoad(blendReachable); }
    /// F16 R7 (closing review, item 1): after requestTransparentOverflow(true, ...): every frame of a featured scene serves the
    /// full-union fallback (slot 112 + SSS offset, the R7 full union), not the union-0 base the load prewarm used.  Requests and waits
    /// for that base (each SSS offset the frames can take) and for its skip twins with every reachable gate value, so neither the first
    /// frames nor an un-routing edit serve a hold (a union-0 twin, no extension lobes).  Nothing for union 0 (the load's base serves).
    void prewarmTransparentOverflowFull(const SceneStore &store);
    /// F16.46 (WP UNION): requests (never serves) the union-keyed pipelines prepareFrame serves for the pipeline union `target` (a held
    /// delta's, Engine::f16UnionOwnersReady) and answers whether each is ready (renderer/feature_serve.h unionPipelineReady).  The overflow
    /// fallback's target bases join the skip owner's later bases (their twins: the gate's overflow terms).
    bool unionPipelinesReady(const SceneStore &store, u32 target, u32 *transmissionWaiting = nullptr); // review round 2 (D2): the mask
    /// F16 R7 (closing review, item 1): the owner's misses and holds (OVERFLOW-SKIP line).
    [[nodiscard]] OverflowSkipCounters transparentOverflowCounters() const {
        return {overflowSkip_.misses(), overflowSkip_.holds(), overflowSkip_.fallbacks(), 0u, overflowSkip_.abandoned()};
    }
    /// F16 R7 (second closing review, item 4): whether this frame's serve held (OverflowSkipPipelines::takeHeld).
    bool takeTransparentOverflowHeld() { return overflowSkip_.takeHeld(); }

  private:
    [[nodiscard]] union_owners::VisibilityMaskRules maskRules() const;
    void bind(rg::PassContext &ctx, MTL4::ArgumentTable *table, bool withSss = false);
    [[nodiscard]] pipe::PipelineDesc fallbackDesc(u32 sss = 0) const;
    MetalContext &context_;
    PipelineCache &pipelines_;
    SceneRenderer &scene_;
    MeshRenderer &mesh_;
    // F15.1: the pipelines the frame encodes with (the scene's feature union applied by prepareFrame).
    FeaturePipelines features_;
    bool vertexColor_ = false;      // F15 closure (COLOR_0): the scene has a vertex colour stream (resolve kernels read it)
    bool textureTransform_ = false; // F15.1 (ticket 22): the scene has per-slot texture transforms (bin pipelines compile them)
    std::array<pipe::PipelineHandle, VISIBILITY_CLASSES> servedResolve_{};
    pipe::PipelineHandle servedGeneric_ = pipe::INVALID_PIPELINE, servedTile_ = pipe::INVALID_PIPELINE,
                         servedFallback_ = pipe::INVALID_PIPELINE;
    OverflowSkipPipelines overflowSkip_{OVERFLOW_PASS_FALLBACK}; // F16 ticket 13a
    bool binning_;
    // F15.2: per-class feature bins of a scene with material features (binning == 2 in the params).
    pipe::PipelineHandle binPipeline(u32 mask, bool overflow, bool decals = false);
    bool forceAllLobes_ = false, featureBins_ = false;
    u32 dropLobes_ = 0, classBudget_ = VISIBILITY_FEATURE_CLASSES;
    MaterialClassTable classTable_;
    std::array<pipe::PipelineHandle, VISIBILITY_FEATURE_CLASSES> servedBins_{};
    pipe::PipelineHandle servedOverflow_ = pipe::INVALID_PIPELINE;
    std::unordered_map<u64, pipe::PipelineHandle> binHandles_;
    u64 featureBinnedFrames_ = 0;
    u32 loggedOverflowClasses_ = 0;
    bool lighting_ = false;
    MTL::DepthStencilState* lightingFallbackDepth_ = nullptr;
    MTL::GPUAddress lightingAddress_ = 0;
    GPUResolveLightingParams lightingRecord_{}; // F16 ticket 14a: lightingParams()
    rg::TextureRef sun_, direct_, indirect_, indirectBack_;
    bool tileResolve_ = false;
    bool adaptive_ = false;
    std::array<MTL::Buffer *, 4> shadingHistory_{};
    std::array<u64, 4> shadingHistorySize_{};
    std::array<bool, 4> shadingHistoryValid_{};
    rg::BufferRef shadingHistoryRef_;
    bool checks_ = false;
    u32 checksCount_ = 0, checkFailures_ = 0;
    FrameConstants constants_{};
    std::array<u32, 3> defaultTextures_{}; // white, normal, metallic-roughness
    std::vector<GPUMaterial> checkMaterials_;
    std::array<u32, ExposureBins> checkedHistogram_{};
    std::array<u32, ExposureBins> checkedHistogramLow_{}, checkedHistogramHigh_{};
    GPUTemporalParams temporal_{};
    std::array<std::vector<GPUInstance>, 4> checkedPreviousPoses_{};
    std::array<MTL::Buffer *, 9> readbacks_{};
    std::array<u64, 9> pitches_{};
    MTL::Buffer *currentReadback_ = nullptr;
    MTL::Buffer *previousReadback_ = nullptr;
    u32 readWidth_ = 0, readHeight_ = 0;
    bool readColorFloat32_ = false,readExposureFloat32_ = false;
    u64 readPoseCapacity_ = 0;
    bool useBinning_ = false;
    u64 binnedFrames_ = 0, genericFrames_ = 0;
    std::array<float, 3> background_{0.02f, 0.025f, 0.035f}; // legacy clear colour
    GPUVisibilityParams params_{};
    u32 slot_ = 0;
    u32 view_ = 0;
    u64 poseCapacity_ = 0;
    std::array<MTL::Buffer *, 4> previousInstances_{};
    MTL::GPUAddress temporalAddress_ = 0;
    rg::BufferRef poses_;
    u64 tileCapacity_ = 0;
    MTL::GPUAddress paramsAddress_ = 0;
    struct Buffers {
        MTL::Buffer *tiles = nullptr;
        MTL::Buffer *args = nullptr;
    };
    std::array<Buffers, METAL_FRAMES_IN_FLIGHT> frames_{};
    // Separate tables: mutation after encoding must not change earlier work.
    std::array<MTL4::ArgumentTable *, 8> tables_{}; // 7: the walk accumulation pass
    // F15.1 (ticket 17): diffuse-irradiance target, clear and diffusion passes (tables_ 5 and 6).
    bool subsurfaceAllowed_ = false, subsurface_ = false;
    float sssNear_ = 0.1f, sssTanX_ = 1.0f, sssTanY_ = 1.0f;
    pipe::PipelineHandle sssClear_, sssDiffuse_, fallbackSss_;
    rg::TextureRef sss_, sssResult_, sssGain_;
    // Ticket 17/18 (RT tier): the walk's raw outputs and the accumulation history (ping-pong: previous / current imports bound each frame).
    rg::TextureRef walkRaw_, walkTerm_, walkGain_, histTermPrev_, histTermCur_, histGainPrev_, histGainCur_;
    pipe::PipelineHandle sssAccumulate_ = pipe::INVALID_PIPELINE;
    bool accumulate_ = true, accumNoReject_ = false;
    u32 walkSeed_ = 0;
    u32 accumWindow_ = 4, accumMaxCount_ = 64;
    std::array<MTL::Texture *, 2> histTerm_{}, histGain_{};
    u32 histWidth_ = 0, histHeight_ = 0, histCur_ = 0;
    bool histFresh_ = true, histResetRequested_ = false;
    u64 lightsSignature_ = 0;
    u32 lightsResets_ = 0;
    MTL::GPUAddress accumParamsAddress_ = 0;
    // Ticket 17/18: the RT walk tier (SSS_OUTPUT == 2): the kernel replaces the diffusion pass.
    AccelerationStructures* walkRt_ = nullptr;
    std::unique_ptr<RtConsumer> walkConsumer_;
    // F15.1 (ticket 14, round 3): sssWalk_ is the SERVED walk kernel: sssWalkLite_ (RtPayloadLite) or, while the scene feature union has
    // transmission, sssWalkGlass_ (full RtPayload, transmittance-aware exit shadow rays).
    pipe::PipelineHandle sssWalk_ = pipe::INVALID_PIPELINE, sssWalkLite_ = pipe::INVALID_PIPELINE, sssWalkGlass_ = pipe::INVALID_PIPELINE;
    bool walkWanted_ = false, walk_ = false;
    u32 walkSamples_ = 4, walkSteps_ = 512, walkFlags_ = 0;
    MTL::GPUAddress walkParamsAddress_ = 0, walkTableAddress_ = 0;
    [[nodiscard]] u32 sssOutput() const { return subsurface_ ? (walk_ ? 2u : 1u) : 0u; }
    MTL::GPUAddress sssParamsAddress_ = 0;
    pipe::PipelineHandle clear_, classify_, generic_, present_, fallback_, tile_;
    pipe::PipelineHandle adaptivePipeline_, saveHistory_;
    std::array<pipe::PipelineHandle, VISIBILITY_CLASSES> resolve_{};
    rg::TextureRef visibility_, depth_;
    rg::TextureRef composedColor_;
    rg::TextureRef composedReactive_; // F16 ticket 20a
    std::array<rg::TextureRef, 6> outputs_{};
    rg::BufferRef bins_;
    bool decalsApplied_ = false; // F16 ticket 38b1
    rg::BufferRef decalMasks_;
    rg::BufferRef decalRows_; // F16 ticket 41
    bool decalClassNoMarker_ = false; // F16 ticket 38b2 (test only)
    bool decalOverflowNoMarker_ = false; // F16 ticket 38c (test only)
    bool transparencyEffective_ = false; // F16 ticket 18a
};
} // namespace phosphor
