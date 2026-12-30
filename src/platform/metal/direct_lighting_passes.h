#pragma once
#include "options/launch_options.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/shadow_passes.h"
#include "renderer/gpu_types.h"
#include "renderer/forward_frame_inputs.h"
#include "rendergraph/render_graph.h"
#include <memory>
namespace phosphor {
class DirectLightingPasses {
public:
    DirectLightingPasses(MetalContext&, PipelineCache&, const SceneRenderer&, const MeshRenderer&, VisibilityRenderer&,
                         AccelerationStructures*, ShadowPasses&, const LaunchOptions&);
    ~DirectLightingPasses();
    void loadScene(const GpuScene&,const SceneStore&);
    void prepareFrame(const GpuScene&,const SceneStore&,std::span<const GPULight>,const ShadowPasses::Frame&);
    void addToGraph(rg::RenderGraph&,rg::TextureRef visibility,rg::TextureRef depth);
    // Diagnostic only, enabled by PHOSPHOR_DIAGNOSTIC_MOTION_READBACK=1.
    // Stage0 after compute,1 after indexed MRT,2 immediately before F13 input.
    void addMotionReadback(rg::RenderGraph&,u32 stage);
    void bindFrame(MetalGraphExecutor&);
    [[nodiscard]] rg::TextureRef direct() const;
    [[nodiscard]] rg::TextureRef motion() const;
    [[nodiscard]] rg::BufferRef surfaceRef() const;
    [[nodiscard]] rg::BufferRef lightsRef() const;
    [[nodiscard]] rg::BufferRef emittersRef() const;
    [[nodiscard]] MTL::Buffer* lightsBuffer() const;
    [[nodiscard]] MTL::Buffer* emittersBuffer() const;
    [[nodiscard]] u32 lightCount() const;
    [[nodiscard]] bool emptyLocalLighting() const;
    [[nodiscard]] u32 lightRevision() const;
    [[nodiscard]] u64 version() const;
    [[nodiscard]] bool check(u32 slot) const;
    /// F15.1 (ticket 06): the per-pixel lobe guide (invalid ref when the scene union is 0: nothing is allocated).  The
    /// ref is the final version of the frame (after the guide kernel, the indexed receivers and the pack pass).
    [[nodiscard]] rg::BufferRef lobeGuideRef() const;
    [[nodiscard]] ForwardFrameInputs::Guide receiverGuide() const;
    /// True when this frame's guide was written by the producers specialised for the scene's feature union (not by a
    /// base-pipeline fallback while they compile): mirrored by GPUDIParams::flags DI_LOBE_GUIDE_VALID.
    [[nodiscard]] bool lobeGuideValid() const;
    /// F16 R7: the union of the lobe guide this frame (SceneStore::lobeFeatureUnion through the scene's LobeGuideLatch; 0 = no guide in use),
    /// set by prepareFrame; ReflectionPasses reads it (one decision for the guide and every consumer).
    [[nodiscard]] u32 guideFeatureUnion() const;
    /// F16 R7 (third review): the union guideFeatureUnion() takes when the lobe guide of `store` appears at run time (its featured materials
    /// are all routed at the load), else 0; read at the load to prewarm the consumers that frame serves.
    [[nodiscard]] u32 activationFeatureUnion(const SceneStore& store) const;
    /// F16 R7 (review finding 2; second review, finding 3): run-time activations of the lobe guide (its first allocation after the first
    /// frame of the scene load: the latch's union going 0 -> non-zero) and the last one's bytes (allocatedSize of every frame slot's
    /// 'Lobe guide').  The engine lists each one (LOBE-GUIDE-ALLOCATION, tools/f16_guide_allocations.py) and counts it as a structure
    /// change.  A growth of an existing guide (a resize) is not an activation.
    [[nodiscard]] u64 guideActivations() const;
    [[nodiscard]] u64 lastGuideActivationBytes() const;
    /// F15.1 (ticket 17, RT tier): before prepareFrame, whether the volumetric-subsurface walk is effective (DI then leaves the diffuse of the weight share of
    /// volumetric pixels, for the delta lights, to the walk: GPUDIParams::flags DI_SSS_WALK).
    void setSubsurfaceWalk(bool active);
    /// F16.46 (WP UNION): requests (never serves, never waits for) the union-keyed pipelines prepare serves for the pipeline union `target`
    /// (a held delta's, Engine::f16UnionOwnersReady): the guide producers (both guide forms the target may take), the ReSTIR or cluster lobe
    /// kernels and the target receiver.  Whether each is ready (PipelineCache::gateReady).
    bool unionPipelinesReady(const SceneStore& store, u32 target);
    /// --debug-lobe-guide: reads back the slot's guide and DI surfaces (frame complete) and compares them with the CPU
    /// reconstruction; prints the LOBE-GUIDE line; false = FAIL.
    /// With --debug-lobe-guide-dump FILE also FILE.surfaces: the frame's DI surfaces (F16 ticket 38a).
    [[nodiscard]] bool checkLobeGuide(u32 slot, const SceneStore& store) const;
    /// Check frames that reached a verdict; a skipped one does not count.
    [[nodiscard]] u64 lobeGuideChecks() const;
    /// F16 ticket 38a: the "Guide capture signal" texture (RGBA32Float, render extent) of --capture-linear-signal guide-* (ids 16-19);
    /// invalid when no guide capture is configured.
    [[nodiscard]] rg::TextureRef guideCapture() const;
    /// F16 tickets 38b1 / 38b2: requests (never serves) the guides kernel with DECALS for `store`'s markers and lobes and returns its handle;
    /// the lane asks isFinal on it.
    [[nodiscard]] pipe::PipelineHandle requestDecalGuides(const SceneStore& store);
    /// F16 ticket 38c: requests (never serves) the DI receiver pipeline with DECALS (slot 201) for store's markers and lobes and returns its
    /// handle; the lane asks isFinal on it.
    [[nodiscard]] pipe::PipelineHandle requestDecalReceiver(const SceneStore& store);
    /// F16 R7 (second review, finding 4): at the load of a scene with decals (the decal lane, after loadScene), waits for the DECALS guides
    /// kernel and DI receiver with the full union when the lobe guide does not exist at the load, the pipelines a
    /// run-time activation serves.
    void prewarmDecalActivation(const SceneStore& store);
    /// Before prepareFrame: the guides kernel takes DECALS (the lane passes DecalPasses::present() of the frame, false for the after-guides control).
    void setDecalsApplied(bool applied);
    /// While the graph is built: the written tile masks of "Decal tile mask", invalid when decals are absent.
    void setDecalMasks(rg::BufferRef masks);
    /// While the graph is built: "Decal rows (resolved)", invalid without the pass (ticket 41).
    void setDecalRows(rg::BufferRef rows);
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
} // namespace phosphor
