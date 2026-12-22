#pragma once
#include "options/launch_options.h"
#include "platform/metal/rt_consumer.h"
#include "renderer/history_registry.h"
#include "renderer/overflow_skip.h"
#include "renderer/shadow_settings.h"
#include "rendergraph/render_graph.h"
#include <memory>
namespace phosphor {
class SceneRenderer; class MeshRenderer; class VisibilityRenderer; class SceneStore; class GpuScene;
class MetalGraphExecutor;
class ShadowPasses {
public:
    struct Frame {
        u32 slot=0, view=0, width=0, height=0, backingWidth=0, backingHeight=0;
        u64 index=0, scene=0;
        bool cut=false, reset=false;
        // F14.3: a declared cut (scripted camera jump/teleport) as opposed to
        // `cut`, which also fires on the 4 m / 25 degree motion heuristic.
        bool explicitCut=false;
        FrameConstants constants{};
        float unjitteredVP[16]{};
        std::array<float,2> jitterPixels{}; // the raster jitter of constants.viewProjection
        float nearPlane=0.1f;
        std::array<float,SCENE_MOTION_CLASSES*2> motionSinCos{};
        bool motionSinCosValid=false;
    };
    struct ReadResources {
        std::array<rg::TextureRef,4> maps{};
        MTL::GPUAddress params=0;
        GPUShadowParams parameters{};
    };
    [[nodiscard]] ReadResources readResources() const;
    struct CacheState {
        bool enabled=false;
        u32 readyTiles=0, currentTiles=0, updates=0, updateBudget=0;
        u32 staticCasters=0, dynamicCasters=0;
    }; // CPU admission state, not a GPU time or completion measurement
    ShadowPasses(MetalContext&, PipelineCache&, SceneRenderer&, MeshRenderer&, VisibilityRenderer&,
                 AccelerationStructures*, const LaunchOptions&);
    ~ShadowPasses();
    void loadScene(const GpuScene&, const SceneStore&);
    void prepareFrame(const SceneStore&, std::span<const GPULight>, const Frame&);
    void addToGraph(rg::RenderGraph&, rg::TextureRef visibility, rg::TextureRef depth);
    void bindFrame(MetalGraphExecutor&);
    [[nodiscard]] rg::BufferRef surfaces() const;
    [[nodiscard]] rg::TextureRef worldPosition() const;
    [[nodiscard]] rg::TextureRef geometricNormal() const;
    [[nodiscard]] rg::TextureRef receiverKeys() const;
    [[nodiscard]] rg::TextureRef mask() const;
    [[nodiscard]] rg::TextureRef depth() const; // last receiver-prepass depth version
    [[nodiscard]] rg::TextureRef zeroLighting() const;
    [[nodiscard]] u32 sunIndex() const;
    [[nodiscard]] u64 version() const;
    [[nodiscard]] bool check(u32 slot) const;
    [[nodiscard]] GPUShadowCounters counters(u32 slot) const;
    [[nodiscard]] CacheState cacheState(u32 view) const;
    // F16 ticket 13a: the skip twin of the "Indexed overflow receiver prepass" pipeline (transparent instances are not rasterised by this pass).
    /// Arms the twin request of whatever this pass serves; `loading` also requests and waits for the twin of the base receiver pipeline (scene load).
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
    /// F16.46 (WP UNION): requests (never serves, never waits for) the union-keyed pipelines prepare serves for the pipeline union `target`
    /// (a held delta's, Engine::f16UnionOwnersReady): the receiver variant of its markers (it joins the skip owner's later bases) and the
    /// full-payload temporal and sun kernels of a transmissive target; whether each is ready (renderer/feature_serve.h unionPipelineReady).
    bool unionPipelinesReady(const SceneStore& store, u32 target, u32* transmissionWaiting = nullptr); // review round 2 (D2): the mask
    /// F16 ticket 22: the skip twin of the last served pipeline with `listBits` is final (true under the overflow-opaque control).
    [[nodiscard]] bool transparentOverflowReadyFor(u32 listBits) const;
    /// F16 R7 (closing review, item 3; second closing review, item 1): a scene load, before its prewarm: whether TRANSPARENCY_BLEND is
    /// reachable without a held edit, and no later base yet (OverflowSkipPipelines::beginLoad).
    void beginTransparentOverflowLoad(bool blendReachable);
    /// F16 R7 (closing review, item 1): the owner's misses and holds (OVERFLOW-SKIP line).
    [[nodiscard]] OverflowSkipCounters transparentOverflowCounters() const;
    /// F16 R7 (second closing review, item 4): whether this frame's serve held (OverflowSkipPipelines::takeHeld).
    bool takeTransparentOverflowHeld();
    /// F16 ticket 18a (R7 hook of ticket 22's readiness set): no RT sun kernel exists (no --shadows rt), or the last prepareFrame requested no
    /// blended caster or served the full-payload sun kernel (false before the first prepareFrame).
    [[nodiscard]] bool coverageSunReady() const;
    /// F16 ticket 18b (ticket 22's readiness set): not the cascaded path (no --shadows csm), or the last prepareFrame requested no blended
    /// caster or found both transmittance-map pipelines final (directive R20: a fallback is not ready), so the map can draw a blended caster's
    /// coverage (false before the first prepareFrame on the cascaded path).
    [[nodiscard]] bool coverageMapReady() const;
    /// F16 ticket 22: requests, once, the full-payload RT sun kernel that prepareFrame serves to blended casters (ticket 18a: the
    /// handle TransmissionPipelines::serve finds, the cache dedupes by key); `loading` also waits for it (scene load).  Nothing
    /// without an RT sun kernel (no --shadows rt).  Called by the lane while the scene declares or holds a blended material.
    void prewarmCoverageSun(bool loading);
    /// F16 ticket 22: no RT sun kernel exists, or the prewarmed full-payload sun kernel is final (the BLEND gate's coverage readiness:
    /// the first frame of an applied blended caster then serves it and coverageSunReady() holds on that frame).
    [[nodiscard]] bool coverageSunPrewarmed() const;
    /// F16 ticket 22: on the cascaded path (--shadows csm), requests ticket 18b's two transmittance-map pipelines (the idempotent request
    /// prepareFrame makes for a blended caster); `loading` requests them as loading requests and waits for both (scene load).  Nothing
    /// off the cascaded path.  Called by the lane while the scene declares or holds a blended material.
    void prewarmCoverageMap(bool loading);
    /// F16 ticket 22: not the cascaded path, or both transmittance-map pipelines are requested and final (the BLEND gate's coverage-map
    /// readiness with coverageMapReady(): the first frame of an applied blended caster then draws its coverage into the map).
    [[nodiscard]] bool coverageMapPrewarmed() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace phosphor
