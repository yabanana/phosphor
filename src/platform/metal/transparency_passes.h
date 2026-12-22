#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "platform/metal/rt_consumer.h"
#include "renderer/transparency_bindings.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <memory>
#include <vector>

namespace phosphor {

class PipelineCache;
class MeshRenderer;
class ParticlePasses; // F16 ticket 33b
class MetalGraphExecutor;
class SceneRenderer;
class AccelerationStructures;
class GiPasses; // F16 ticket 16
class OpaquePyramid; // F16 ticket 26
class AtmospherePasses; // F16 ticket 17
class OpaqueDepthCopy; // F16 ticket 27b

// ---------------------------------------------------------------------------
// TransparencyPasses -- the Transparency pass core of the F16 transparency module (ticket 09a).
//
// Two passes: "Transparency" (standalone raster pass, tile 32 x 16, explicit OitBlendingArray imageblock: a tile kernel clears the four
// rows, [ticket 09b: the transparent draws], a full-screen resolve folds them into the RGBA16Float "Transparent accumulation") and
// "Transparency composite" (compute: the next version of the HDR, written only where a row was written).  shaders/transparency.metal.
//
// Construction creates and requests nothing.  The first requestAll() creates the two argument tables and requests the pipelines;
// its GpuMemory objects are ticket 10's counter buffers and, from requestLit, ticket 14a's dummy bindings (the parameters are
// a per-frame upload, the accumulation a
// graph transient).  Directive R20: the
// passes are in the graph only while present() (the content rule AND final pipelines), see TransparencyPassState.
// ---------------------------------------------------------------------------

class TransparencyPasses : public TransparencyPassState {
public:
    /// Creates and requests nothing.
    TransparencyPasses(MetalContext& context, PipelineCache& pipelines);
    ~TransparencyPasses();

    TransparencyPasses(const TransparencyPasses&) = delete;
    TransparencyPasses& operator=(const TransparencyPasses&) = delete;

    /// The first call creates the argument tables and requests the module's request list; later calls request nothing.  With `loading`
    /// every call waits for the handles (a compute request never waits by itself; a failed compile returns and passReady stays false).
    void requestAll(bool loading);

    /// F16 ticket 24: the frame's list bits (transparentListBits), set by the lane before every requestAll.  F16 ticket 14a: it only
    /// stores the value, which selects the drawn lit pair (union, bits); requestLit, called right after at both lane sites, requests
    /// that pair with the caller's `loading` (the load waits for it, decision 11 R7) and drawReady and the encoders read it (a
    /// non-final pair skips the draw, counted, R20).  0 is ignored (the module draws nothing that frame).
    void setListBits(u32 bits);
    [[nodiscard]] u32 listBits() const { return listBits_; }
    /// F16 R7 (third review, finding 1): at a load, right after requestLit(true, featureUnion): the lit pair (and burst pipeline) of
    /// (featureUnion, `listBits`) as requestLit's loading requests, waited for, then the drawn pair selected again (already final).  A routed
    /// load's TRANSPARENCY_BLEND pair: un-routing the last routed instance is an edit the BLEND gate never holds.  Nothing for 0 or the drawn bits.
    void prewarmLitLoading(u32 featureUnion, u32 listBits);

    /// The three base pipelines are final and have objects, and both tables exist.
    [[nodiscard]] bool passReady() const;
    /// F16.46 (WP UNION) review round 3 (LIT): the BLEND gate's pass term -- every base pipeline final, failed or usable under fallbackOnly
    /// (PipelineCache::gateReady): a failed compile never holds the gate; the frame keeps passReady (final only, directive R20).
    [[nodiscard]] bool passGateReady() const;

    /// Once per frame, before the graph key: updates the presence and uploads the parameters while present.
    void prepareFrame(TransparencyFrameFacts facts, const TransparencyFrameParams& params);

    /// Declares the two passes on `hdr` and `depth`; returns the HDR to use from here on (the incoming one while not present).
    /// F16 ticket 09b: draw = the transparent draw's reads (TransparencyDrawRefs).
    rg::TextureRef addToGraph(rg::RenderGraph& graph, rg::TextureRef hdr, rg::TextureRef depth, const TransparencyDrawRefs& draw = {});
    /// F16 ticket 20a: the composite raises the reactive mask this frame: present() and the frame's rule (TransparencyFrameParams::reactive,
    /// stored by prepareFrame) is not Off.  The graph key needs no member: the rule is a launch constant or follows
    /// MetalfxDenoise::version(), and presence is version().
    [[nodiscard]] bool reactiveWritten() const { return present() && reactive_ != TransparencyReactive::Off; }
    /// F16 ticket 20a: "Reactive mask with transparents" of the current graph (invalid when the composite does not write it); the lane
    /// hands it to VisibilityRenderer::replaceReactive.
    [[nodiscard]] rg::TextureRef reactiveOut() const { return reactiveOut_; }

    void fillReport(TransparencyReport& report) const {
        fill(report);
        report.lagResetFrames = lagResetFrames_; // F16 closure (20b): the first LagResetListMax frames whose composite read the identity or a fresh target
        report.lagResetCount  = lagResetCount_;  //   and their total
    }
    /// F16 ticket 09b: the MeshRenderer whose transparent list the pass draws (not owned; set once after construction).
    void setDrawSource(const MeshRenderer* mesh) { mesh_ = mesh; }
    /// F16 ticket 10: every frame after prepareFrame, before the graph executes.  While present: zeroes the frame slot's
    /// counter buffer (its previous frame has completed, MetalContext::beginFrame), binds it to the graph import and marks
    /// the slot counted; otherwise marks the slot not counted.
    void bindFrame(MetalGraphExecutor& executor, u32 slot);
    /// F16 ticket 10: the slot's frame has completed (Engine::onSceneCounters): its covered / overflow pixel counts become
    /// the report's last values (0 and 0 for a frame without the pass).
    void consume(u32 slot);
    /// F16 ticket 13b: the SceneRenderer whose F5 ICB the indexed transparent draw executes (not owned; set once after
    /// construction, as setDrawSource).
    void setIndexedSource(const SceneRenderer* scene) { scene_ = scene; }
    /// F16 ticket 13b (directive S7): draw the transparent instances through the every-frame transparent ICB instead of the
    /// meshlet draw (--debug-transparency-indexed, or a fallback that takes it); run-constant.
    void setIndexedEveryFrame(bool on) { indexedEveryFrame_ = on; }
    /// F16 ticket 13b (R16): this frame's transparencyIndexedOverflowAllowed(...), set by the lane before the frame is
    /// encoded; false skips the indexed overflow draw (never under directive S7, where it is the only transparent draw).
    void setIndexedOverflowAllowed(bool allowed) { indexedOverflowAllowed_ = allowed; }
    /// F16 ticket 14a: called right after every requestAll.  The first call creates the lit fragment's dummy bindings (a
    /// TRANSPARENCY_LIT_ZERO_BYTES zero buffer for TF_SHADOW .. TF_FOG_CELLS, a 1x1 RGBA16Float texture for TF_TEX_IRRADIANCE /
    /// TF_TEX_MOMENTS, a 1x1 Depth32Float texture for TF_TEX_CASCADE0..3); every call makes `transparencyLitMask(featureUnion)` (14b)
    /// the drawn union and requests the lit mesh and indexed pipelines of (that union, listBits()) once per pair.  With `loading`
    /// both are requested as loading requests and waited for.
    void requestLit(bool loading, u32 featureUnion);
    /// F16 ticket 14a: the drawn pair's lit mesh AND indexed pipelines are final with objects and the dummies exist (final-only,
    /// R20; ticket 22 composes its readiness with it).
    [[nodiscard]] bool litReady() const;
    /// F16 ticket 12 (--debug-oit-burst, run-constant, set once after construction): requestLit also requests the burst pipeline
    /// (transparencyBurstMeshDesc of the frame's list bits), litMeshHandle() returns it and litReady() requires it final: the
    /// transparent stream is drawn with the 16-float4-varying burst stages (decision 03's fixture).
    void setBurst(bool on) { burst_ = on; }
    /// F16 ticket 22: requests (never selects) the lit pair of (`transparencyLitMask(featureUnion)` (14b),`listBits`), the gate bits of
    /// a held BLEND edit, once per pair (it joins lit_: requestLit finds it once the bits are applied), and under ticket 12's
    /// --debug-oit-burst the burst pipeline of `listBits`.  Nothing before the first requestLit (the dummies are its) or for 0.
    void prewarmLit(u32 featureUnion, u32 listBits);
    /// F16 ticket 22: the lit pair of (`transparencyLitMask(featureUnion)` (14b), `listBits`) is final with objects, the dummies exist
    /// and, under --debug-oit-burst, the burst pipeline of `listBits` is final with an object (the gate's readiness; litReady() is
    /// the drawn pair's).
    [[nodiscard]] bool litReadyFor(u32 featureUnion, u32 listBits) const;
    /// F16 ticket 33b: the particle module whose pool the particle draw reads (not owned; set once by the particle lane, initF16Particles,
    /// which runs after initF16Oit).
    void setParticleSource(const ParticlePasses* particles) { particleSource_ = particles; }
    /// F16 ticket 33b: called by the lanes while the particle module is active: requestAll(loading) (09a's three: an emitter-only scene has
    /// no other request site), then once the particle draw pipeline (particleDrawMeshDesc) and the drawn counters (one shared buffer of
    /// PARTICLE_DRAWN_WORDS words per frame slot); with `loading` the call waits for the particle draw pipeline.
    void requestParticles(bool loading);
    /// F16 ticket 33b: particles.drawn_last -- word 0 of the drawn counter of the last completed frame (0 for a frame without the draw).
    [[nodiscard]] u64 particleDrawnLast() const { return particleDrawnLast_; }
    /// F16 ticket 35b: the opaque depth copy (ticket 23b) is in this frame's graph (OpaqueDepthCopy::present()), set by the glass lane after
    /// the copy's prepareFrame and before prepareFrame here: while the particle source has a soft emitter the particle draw needs it (R20:
    /// else skipped and counted in transparency.deferred_draws).
    void setParticleDepthCopy(bool present) { particleDepthPresent_ = present; }
    /// F16 ticket 15a: the acceleration structures the lit pair traces the sun ray against (not owned; set once after construction,
    /// run-constant): non-null exactly when RT is on and --shadows is not off.  requestLit and prewarmLit then request the RT pair
    /// (transparencyLitRtMeshDesc / transparencyLitRtIndexedDesc: transparency_lit_rt_fs, rt_alpha_lite linked) in place of the
    /// lit pair, both draws bind TF_TLAS, TF_IFT and TF_SHADOW, and the "Transparency" pass declares the trace reads at Fragment.
    void setSunRaySource(AccelerationStructures* rt) { rt_ = rt; }
    /// F16 ticket 15a: the lit pair is the RT pair (TransparencyFrameParams::sunRay).
    [[nodiscard]] bool sunRay() const { return rt_ != nullptr; }
    /// F16 ticket 15b: the hard CSM cascade lookup on the lit fragment (set once after construction, run-constant): on exactly when
    /// --shadows csm runs without RT (the lane sets it after 15a's setSunRaySource(nullptr) of such a run; sunCsm() is false while
    /// sunRay() holds).  requestLit and prewarmLit then request the CSM pair (transparencyLitCsmMeshDesc /
    /// transparencyLitCsmIndexedDesc: transparency_lit_csm_fs) in place of the lit pair, both draws bind TF_SHADOW and
    /// TF_TEX_CASCADE0..3, and the "Transparency" pass reads the four cascade maps at Fragment.
    void setSunCsm(bool on) { sunCsm_ = on; }
    /// F16 ticket 15b: the lit pair is the CSM pair (TransparencyFrameParams::sunCsm).
    [[nodiscard]] bool sunCsm() const { return sun() == TransparencySun::Csm; }
    /// F16 ticket 16: the GI module whose probe atlas the lit fragments read (not owned; set once after construction, run-constant):
    /// non-null exactly when a GI mode is on.  The parameter word then carries TRANSPARENCY_PARAM_GI (TransparencyFrameParams::gi),
    /// both draws bind TF_PROBE_GRID, TF_PROBE_STATES, TF_TEX_IRRADIANCE and TF_TEX_MOMENTS to this frame's grid parameters, probe
    /// states and current atlases, and the "Transparency" pass reads the three graph resources at Fragment.  No pipeline is added:
    /// the lookup is a runtime branch of every lit fragment (the lit, RT and CSM pairs).
    void setGiSource(const GiPasses* gi) { gi_ = gi; }
    /// F16 ticket 16: the lit fragments look up the DDGI irradiance (TransparencyFrameParams::gi).
    [[nodiscard]] bool giLookup() const { return gi_ != nullptr; }
    /// F16 ticket 26: the opaque colour pyramid a lit pair samples while its list bits carry TRANSPARENCY_RASTER_TRANSPORT (not owned; set
    /// once by the glass lane, initF16Glass, which runs after initF16Oit).  litReady() then requires the pyramid in this frame (the
    /// serving rule, directive R20), litReadyFor() its two pipelines final (the BLEND gate's term), the "Transparency" pass reads it at
    /// the Fragment stage and both draws bind it at TF_TEX_PYRAMID.
    void setPyramidSource(const OpaquePyramid* pyramid) { pyramid_ = pyramid; }
    /// F16 ticket 27b: the opaque depth copy (ticket 23b) the volume fragments of a raster-transport pair read for the foreground test (not
    /// owned; set once by the glass lane, initF16Glass).  While its RasterVolume consumer bit is set, litReady() requires the copy in this
    /// frame (the serving rule, directive R20); while it is present with the pyramid the "Transparency" pass reads it at the Fragment stage
    /// (once, shared with the particle draw's read of ticket 35b) and both surface draws bind it at TF_TEX_OPAQUE_DEPTH (14a's dummy colour
    /// otherwise).
    void setDepthCopySource(const OpaqueDepthCopy* copy) { depthCopy_ = copy; }
    /// F16 ticket 17: the atmosphere module whose froxel fog the lit fragments read (not owned; set once after construction, run-
    /// constant): non-null exactly when --fog on.  The parameter word then carries TRANSPARENCY_PARAM_FOG (TransparencyFrameParams::fog),
    /// both draws bind TF_FOG_PARAMS, TF_FOG_INTEGRATED and TF_FOG_CELLS to this frame's parameters and froxel buffers and the
    /// "Transparency" pass reads the two buffers at Fragment.  `opaqueDepthControl` (--debug-transparency-corrupt fog-opaque-depth,
    /// FOG-1's control): the bit stays clear and the composite fogs the transparent colour at the opaque depth.  No pipeline is added.
    void setFogSource(const AtmospherePasses* fog, bool opaqueDepthControl) {
        fog_        = fog;
        fogControl_ = fog != nullptr && opaqueDepthControl;
    }
    /// F16 ticket 17: the lit fragments fog their rows (TransparencyFrameParams::fog).
    [[nodiscard]] bool fogRows() const { return fog_ != nullptr; }

private:
    [[nodiscard]] TransparencySun sun() const { return transparencySun(sunRay(), sunCsm_); }
    void encodeRaster(rg::PassContext& ctx) const;
    void encodeComposite(rg::PassContext& ctx) const;
    [[nodiscard]] bool drawReady() const;
    void encodeTransparentDraws(MTL4::RenderCommandEncoder* enc) const;
    [[nodiscard]] bool indexedReady() const;
    void encodeIndexedDraw(MTL4::RenderCommandEncoder* enc) const;
    // F16 ticket 33b (transparency_passes_particles.cpp): the particle draw.
    [[nodiscard]] bool particleDrawReady() const;
    void encodeParticleDraw(MTL4::RenderCommandEncoder* enc) const;
    void bindParticleFrame(MetalGraphExecutor& executor, u32 slot);
    void consumeParticle(u32 slot);
    void releaseParticles();
    // F16 ticket 14a (transparency_passes_lit.cpp): the lit pipelines of one (feature union, list bits).
    struct LitPipelines {
        u32                  mask    = 0;
        u32                  bits    = 0;
        pipe::PipelineHandle mesh    = pipe::INVALID_PIPELINE;
        pipe::PipelineHandle indexed = pipe::INVALID_PIPELINE;
    };
    /// Null before the pair is requested.
    [[nodiscard]] const LitPipelines* findPair(u32 mask, u32 bits) const;
    /// Requests the pair once; a loading request waits for both pipelines.  Valid until the next request.
    const LitPipelines& requestPair(u32 mask, u32 bits, bool loading);
    /// F16.46 (WP UNION): the pair the frame draws -- the pair of (litMask_, listBits_) once final, else a final cached pair of
    /// the same list bits whose union covers litMask_ (a union that shrank at run time), else the pair of (litMask_, listBits_).
    [[nodiscard]] const LitPipelines* servedLitPipelines() const;
    [[nodiscard]] pipe::PipelineHandle litMeshHandle() const;
    [[nodiscard]] pipe::PipelineHandle litIndexedHandle() const;
    /// While present: selects the transparent light list, uploads it and its FrameConstants copy when it differs from the
    /// engine's (else binds the scene renderer's), and returns the parameter word with the lit fields.
    [[nodiscard]] GPUTransparencyParams prepareLights(const TransparencyFrameParams& params);
    /// Binds MR_FRAME, MR_LIGHTS and the dummies into `table` (the meshlet draw's rasterTable_ and 13b's indexedTable_).
    void bindLitSlots(MTL4::ArgumentTable* table) const;
    // F16 battery fix F3: the surface fragments read textures 1..8 through the TF_TEXTURES handle table, not the argument table
    // (an ICB-capable render pipeline refuses a fragment that reads an argument-table texture: renderer/transparency_bindings.h).
    /// Records `texture` at TF_TEX_* `slot` of `table`'s handle copy (rasterTable_ or indexedTable_; anything else throws).
    void bindSurfaceTexture(MTL4::ArgumentTable* table, MTL::Texture* texture, u32 slot) const;
    /// Right before a surface draw: writes `table`'s handle copy into a frame-upload slice and binds it at TF_TEXTURES (throws
    /// while one of textures 1..8 was never bound, directive R20).
    void uploadSurfaceTextures(MTL4::ArgumentTable* table) const;
    void releaseLit();
    // F16 ticket 15a (transparency_passes_rt.cpp): the RT pair's per-slot intersection function tables, bindings and graph reads.
    /// Once both pipelines of the RT pair `pair` are final, creates every frame slot's table of each (nothing when current; a
    /// pair change or a shader reload remakes them).
    void createSunRayTables(const LitPipelines* pair);
    /// From bindFrame while the RT pair is drawn: refills the frame slot's tables of its mesh and indexed pipelines.
    void prepareSunRay(u32 slot);
    /// Right after bindLitSlots: TF_SHADOW = the shadow module's parameters, TF_TLAS and TF_IFT (the mesh or the indexed
    /// pipeline's table).  Nothing for the lit pair.
    void bindSunRaySlots(MTL4::ArgumentTable* table, bool indexed) const;
    /// From addToGraph: while present with an active RT backend, the RT pair's trace reads (TransparencyDrawRefs::traceReads).
    void declareSunRayReads(TransparencyDrawRefs& reads) const;
    // F16 ticket 15b (transparency_passes_csm.cpp): the CSM pair's cascade maps, their bindings and graph reads.
    /// From addToGraph: while present with the CSM pair, the four cascade maps the lane handed over (TransparencyDrawRefs::
    /// cascadeMaps), kept for bindFrame; otherwise none are read.
    void declareSunCsmReads(TransparencyDrawRefs& reads);
    /// From bindFrame while the CSM pair is drawn: the four maps' textures of the compiled graph (MetalGraphExecutor::texture).
    void prepareSunCsm(const MetalGraphExecutor& executor);
    /// Right after bindSunRaySlots: TF_SHADOW = the shadow module's parameters and TF_TEX_CASCADE0..3 = the four maps.  Nothing for
    /// the lit and RT pairs.
    void bindSunCsmSlots(MTL4::ArgumentTable* table) const;
    // F16 ticket 20b (--debug-transparency-corrupt lag): the persistent lag target, its import and the copy.
    /// From addToGraph while present with the switch: allocates the target at the accumulation's size (`depth`'s descriptor), cleared to the
    /// identity composite, only when there is none or the size really changed, and declares its import and the copy in `reads`; otherwise
    /// clears lagRef_.  The reset of a same-size target is not made here (no allocation in a graph build) but per frame by prepareFrame.
    void declareLag(rg::RenderGraph& graph, rg::TextureRef depth, TransparencyDrawRefs& reads);
    /// From prepareFrame, every frame: the lag switch's reset rule (transparencyLagAction) of this frame, the report's reset frames and the
    /// history of the frame that writes the target next.  Sets lagReset_ (TRANSPARENCY_PARAM_LAG_RESET of this frame's parameter word).
    void updateLag(const TransparencyFrameParams& params);
    void encodeLagCopy(rg::PassContext& ctx) const;
    // F16 ticket 16 (transparency_passes_gi.cpp): the lit fragments' DDGI lookup.
    /// From addToGraph: while present with a GI module, the probe states and current atlases of this graph (else empty).
    [[nodiscard]] TransparencyGiRefs giReads() const;
    /// From bindFrame while the surface draw is encoded with a GI module: this frame's grid parameters and probe states, and the
    /// physical atlases GiPasses::bindFrame bound to giRefs_ (it runs first).
    void prepareGi(MetalGraphExecutor& executor);
    /// After every sun-visibility binding (bindSunRaySlots, bindSunCsmSlots): TF_PROBE_GRID, TF_PROBE_STATES, TF_TEX_IRRADIANCE and
    /// TF_TEX_MOMENTS over 14a's dummies.  Nothing without a GI module.
    void bindGiSlots(MTL4::ArgumentTable* table) const;
    // F16 ticket 26 (transparency_passes_raster.cpp): the raster transport's pyramid.
    /// The drawn pair can be served: its list bits need no pyramid, or the pyramid is in this frame.
    [[nodiscard]] bool rasterTransportServable() const;
    /// The BLEND gate's term of `listBits`: they need no pyramid, or both pyramid pipelines are final.
    [[nodiscard]] bool rasterTransportReadyFor(u32 listBits) const;
    /// From addToGraph: while present, the pyramid of this graph (TransparencyDrawRefs::pyramid), kept for the binding.
    void declareRasterTransportRead(TransparencyDrawRefs& reads);
    /// From encodeRaster, before the surface draws: TF_TEX_PYRAMID of both argument tables.
    void bindRasterTransport(rg::PassContext& ctx) const;
    // F16 ticket 27b (transparency_passes_raster.cpp): the opaque depth copy of the volume fragments' foreground test.
    /// A routed volume instance asks for the copy this frame (its RasterVolume consumer bit is set).
    [[nodiscard]] bool rasterVolumeRequested() const;
    /// The drawn pair can be served: its list bits or the frame need no copy, or the copy is in this frame.
    [[nodiscard]] bool rasterVolumeServable() const;
    /// From addToGraph, after declareRasterTransportRead: while the copy and the pyramid are present, the copy of this graph.
    void declareDepthCopyRead(TransparencyDrawRefs& reads);
    /// From encodeRaster, before bindRasterTransport: TF_TEX_OPAQUE_DEPTH of both surface draws' argument tables.
    void bindDepthCopy(rg::PassContext& ctx) const;
    // F16 ticket 17 (transparency_passes_fog.cpp): the froxel fog of the lit fragments and the composite's fog-opaque-depth control.
    /// From addToGraph: while present with a fog source, this graph's froxel buffers (and, under the control, the scene `depth`).
    void declareFogReads(TransparencyDrawRefs& reads, rg::TextureRef depth);
    /// From bindFrame while present: this frame's GPUFogParams address and the frame slot's two froxel buffers (fog on), or a zeroed
    /// GPUFogParams in this frame's upload ring standing in at all three (fog off: the composite's slots, never read).
    void prepareFog();
    /// After the other bindings of both draws: TF_FOG_PARAMS, TF_FOG_INTEGRATED, TF_FOG_CELLS over 14a's zero buffer.  Nothing
    /// without a fog source.
    void bindFogSlots(MTL4::ArgumentTable* table) const;
    /// From encodeComposite: TF_FOG_* of the composite table (prepareFog's three addresses) and TF_COMPOSITE_DEPTH (the scene depth
    /// under the fog-opaque-depth control, else `standIn`).
    void bindCompositeFog(rg::PassContext& ctx, MTL::Texture* standIn) const;

    MetalContext&                      context_;
    PipelineCache&                     pipelines_;
    std::vector<pipe::PipelineHandle>  handles_;
    MTL4::ArgumentTable*               rasterTable_    = nullptr;
    MTL4::ArgumentTable*               compositeTable_ = nullptr;
    MTL::GPUAddress                    paramsAddress_  = 0;
    u32                                regionWidth_ = 0, regionHeight_ = 0;
    rg::TextureRef                     hdrIn_, accumulation_;
    rg::TextureRef                     reactiveIn_, reactiveOut_; // F16 ticket 20a: the composite's reactive mask in / out (current graph)
    TransparencyReactive               reactive_ = TransparencyReactive::Off; // F16 ticket 20a: the frame's rule (prepareFrame)
    const MeshRenderer*                mesh_ = nullptr; // F16 ticket 09b
    MTL::DepthStencilState*            depthTest_ = nullptr; // F16 ticket 09b: GreaterEqual, no write; created by the first requestAll
    bool                               skipWarned_ = false; // F16 ticket 09b: the skipped-draw warning, once per episode
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT> counters_{}; // F16 ticket 10: one shared buffer per frame slot
    std::array<bool, METAL_FRAMES_IN_FLIGHT>         counted_{};  // F16 ticket 10: the slot's frame recorded the pass
    rg::BufferRef                      countersRef_;              // F16 ticket 10: the import of the current graph
    u32                                frameSlot_ = 0;            // F16 ticket 10: the slot of the frame being recorded
    const SceneRenderer*               scene_ = nullptr;           // F16 ticket 13b: the F5 ICB of the indexed draw
    MTL4::ArgumentTable*               indexedTable_ = nullptr;    // F16 ticket 13b: "Transparency indexed arguments"
    bool                               indexedEveryFrame_ = false; // F16 ticket 13b (directive S7)
    bool                               indexedOverflowAllowed_ = true; // F16 ticket 13b (R16): set every frame by the lane
    u32                                listBits_ = TRANSPARENCY_BLEND; // F16 ticket 24
    std::vector<LitPipelines>          lit_;                      // F16 ticket 14a: one pair per requested (union, bits)
    u32                                litMask_ = 0;              // F16 ticket 14a: the union of the last requestLit (drawn)
    MTL::Buffer*                       litZeros_  = nullptr;      // F16 ticket 14a: TF_SHADOW .. TF_FOG_CELLS
    MTL::Texture*                      litColour_ = nullptr;      // F16 ticket 14a: TF_TEX_IRRADIANCE, TF_TEX_MOMENTS
    MTL::Texture*                      litDepth_  = nullptr;      // F16 ticket 14a: TF_TEX_CASCADE0..3
    MTL::GPUAddress                    litFrameAddress_  = 0;     // F16 ticket 14a: MR_FRAME of this frame's transparent draws
    MTL::GPUAddress                    litLightsAddress_ = 0;     // F16 ticket 14a: MR_LIGHTS of this frame's transparent draws
    std::vector<GPULight>              litLights_;                // F16 ticket 14a: the selected list (capacity kept)
    bool                               burst_ = false;            // F16 ticket 12: --debug-oit-burst
    pipe::PipelineHandle               burstMesh_ = pipe::INVALID_PIPELINE; // F16 ticket 12: the burst pipeline
    u32                                burstBits_ = 0;            // F16 ticket 12: the list bits it was requested with
    pipe::PipelineHandle               burstPrewarm_ = pipe::INVALID_PIPELINE; // F16 ticket 22: the burst pipeline of burstPrewarmBits_
    u32                                burstPrewarmBits_ = 0;    // F16 ticket 22: 0 = none prewarmed
    const ParticlePasses*              particleSource_ = nullptr; // F16 ticket 33b: the pool the particle draw reads (not owned)
    pipe::PipelineHandle               particleMesh_ = pipe::INVALID_PIPELINE; // F16 ticket 33b: particle_mesh / particle_fs
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT> particleDrawn_{};   // F16 ticket 33b: TF_PARTICLE_DRAWN, one shared buffer per frame slot
    std::array<bool, METAL_FRAMES_IN_FLIGHT>         particleCounted_{}; // F16 ticket 33b: the slot's frame encoded the particle draw
    rg::BufferRef                      particleDrawnRef_;         // F16 ticket 33b: the import of the current graph
    u64                                particleDrawnLast_ = 0;    // F16 ticket 33b: particles.drawn_last
    bool                               particleDepthPresent_ = false;   // F16 ticket 35b: the opaque depth copy is in this frame's graph
    MTL::Texture*                      particleDepth_ = nullptr;        // F16 ticket 35b: its texture while this graph's particle draw fades
    MTL::Texture*                      particleDepthStandIn_ = nullptr; // F16 ticket 35b: 1 x 1 R32Float at TF_TEX_OPAQUE_DEPTH otherwise
    AccelerationStructures*            rt_ = nullptr;             // F16 ticket 15a: the sun ray's source (null: the lit pair)
    MTL::GPUAddress                    shadowParams_ = 0;         // F16 ticket 15a: TF_SHADOW of this frame (ShadowPasses parameters)
    std::unique_ptr<RtRenderConsumer>  rtMesh_;                   // F16 ticket 15a: the RT mesh pipeline's per-slot tables
    std::unique_ptr<RtRenderConsumer>  rtIndexed_;                // F16 ticket 15a: the RT indexed pipeline's per-slot tables
    bool                               sunCsm_ = false;           // F16 ticket 15b: --shadows csm without RT (the CSM pair)
    std::array<rg::TextureRef, 4>      csmRefs_{};                // F16 ticket 15b: the cascade maps of the current graph
    std::array<MTL::Texture*, 4>       csmMaps_{};                // F16 ticket 15b: their textures, set by bindFrame
    bool                               lagWanted_ = false;        // F16 ticket 20b: --debug-transparency-corrupt lag / lag-no-reset (prepareFrame)
    bool                               lagResetDisabled_ = false; // F16 closure (20b): --debug-transparency-corrupt lag-no-reset, the reset step's negative control
    bool                               lagReset_ = false;         // F16 closure (20b): this frame's composite reads the identity (TRANSPARENCY_PARAM_LAG_RESET)
    TransparencyLagLast                lagLast_;                  // F16 closure (20b): the frame that wrote the target last (region, scene epoch, no gap)
    static constexpr size_t            LagResetListMax = 64;      // F16 closure (20b): the report lists the first 64 reset frames only (a debug run cannot grow it without bound)
    std::vector<u64>                   lagResetFrames_;           // F16 closure (20b): the first frame indices whose composite did not read the carried target
    u64                                lagResetCount_ = 0;        // F16 closure (20b): how many frames did not read it (the report's lag_reset_count)
    MTL::Texture*                      lag_ = nullptr;            // F16 ticket 20b: the lag target (Shared RGBA16Float, accumulation size)
    rg::TextureRef                     lagRef_;                   // F16 ticket 20b: its import in the current graph
    const GiPasses*                    gi_ = nullptr;             // F16 ticket 16: the DDGI lookup's source (null: GI off)
    TransparencyGiRefs                 giRefs_;                   // F16 ticket 16: the DDGI reads of the current graph
    MTL::GPUAddress                    giParams_ = 0;             // F16 ticket 16: TF_PROBE_GRID of this frame
    MTL::GPUAddress                    giStates_ = 0;             // F16 ticket 16: TF_PROBE_STATES
    MTL::Texture*                      giIrradiance_ = nullptr;   // F16 ticket 16: TF_TEX_IRRADIANCE, this frame's current atlas
    MTL::Texture*                      giMoments_ = nullptr;      // F16 ticket 16: TF_TEX_MOMENTS, this frame's current atlas
    const OpaquePyramid*               pyramid_ = nullptr;        // F16 ticket 26: the raster transport's pyramid (not owned)
    rg::TextureRef                     pyramidRef_;               // F16 ticket 26: the pyramid this graph's "Transparency" pass reads
    const AtmospherePasses*            fog_ = nullptr;            // F16 ticket 17: the froxel fog's source (null: fog off)
    bool                               fogControl_ = false;       // F16 ticket 17: --debug-transparency-corrupt fog-opaque-depth
    TransparencyFogRefs                fogRefs_;                  // F16 ticket 17: the froxel reads of the current graph
    MTL::GPUAddress                    fogParams_ = 0;            // F16 ticket 17: TF_FOG_PARAMS of this frame (fog off: the stand-in)
    MTL::GPUAddress                    fogIntegrated_ = 0;        // F16 ticket 17: TF_FOG_INTEGRATED (the frame slot's buffer; or the stand-in)
    MTL::GPUAddress                    fogCells_ = 0;             // F16 ticket 17: TF_FOG_CELLS (the frame slot's buffer; or the stand-in)
    const OpaqueDepthCopy*             depthCopy_ = nullptr;      // F16 ticket 27b: the foreground test's depth copy (not owned)
    rg::TextureRef                     depthCopyRef_;             // F16 ticket 27b: the copy this graph's surface draws bind
    mutable MTL::Texture*              surfaceDepthTexture_ = nullptr; // F16 ticket 27c: what bindDepthCopy bound at TF_TEX_OPAQUE_DEPTH last
    using SurfaceTextureHandles = std::array<MTL::ResourceID, TF_TEXTURE_BIND_COUNT>;
    mutable SurfaceTextureHandles      rasterSurfaceTextures_{};  // F16 battery fix F3: rasterTable_'s TF_TEXTURES handles
    mutable SurfaceTextureHandles      indexedSurfaceTextures_{}; // F16 battery fix F3: indexedTable_'s TF_TEXTURES handles
};

} // namespace phosphor
