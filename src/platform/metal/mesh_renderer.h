#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/feature_pipelines.h"
#include "platform/metal/hiz_builder.h"
#include "platform/metal/metal_context.h"
#include "renderer/gpu_types.h"
#include "renderer/render_modes.h"
#include "renderer/transparent_kernel_sets.h"
#include "renderer/transparent_list.h" // F16 closure (OIT5): TransparentOrderBound
#include "rendergraph/render_graph.h"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace phosphor {

class GpuScene;
class PipelineCache;
class SceneRenderer;
class SceneStore;

// ---------------------------------------------------------------------------
// MeshRenderer -- the F6 mesh path (--geometry-path mesh): object + mesh
// shaders over meshlets, conservative meshlet culling and two-phase Hi-Z
// occlusion.  Contract and pass order: renderer/meshlet_layout.h; culling
// maths: renderer/meshlet_cull_math.h; CPU references:
// renderer/meshlet_cull_reference.h.
//
// Builds on the F5 GPU scene (SceneRenderer: persistent instances, Instance
// cull, ICB draw build) and keeps its contracts: same instances / materials /
// textures / lights, same forward fragment shader and variants, same cull
// classes and states (the mesh draws of class c run with class c's state).
// The F5 ICB stays in the frame as the OVERFLOW fallback: Draw build writes
// draws only when the meshlet candidates exceeded the capacity (gate word),
// so a frame is never truncated.
//
// Resources: meshlet geometry (private, rebuilt on a geometry change), per
// frame slot the candidate / phase-B lists, flags, ranges, indirect
// arguments, counters and gate (shared: the self-check reads them after the
// frame), and the Hi-Z pyramids (HiZBuilder).  The candidate capacity is
// meshletCandidateCapacity(buckets) (an upper bound of any frame's
// candidates), recomputed at structure changes; lists only grow (x1.5).
//
// History (F6.5): per view (one view) the history pyramid, the view it was
// rendered with and a generation (engine); invalid after creation, resize,
// bench switch, camera cut or --history-reset-every.  The history
// only orders work between phase A and phase B: every candidate it rejects
// is retested in phase B against the CURRENT frame's depth.
// ---------------------------------------------------------------------------

class MeshRenderer {
public:
    struct Options {
        MeshletCull        cull      = MeshletCull::TwoPhase;
        HiZBuilder::Backend hiz      = HiZBuilder::Backend::Compute;
        MeshletDebugView   debugView = MeshletDebugView::None;
        u32                debugHiZLevel = 3; // --debug-view hiz: pyramid level shown
        /// --debug-meshlets: the graph carries the read-back passes (only
        /// then: an empty blit encoder is dropped by Metal and would leave
        /// the next timed unit without a valid timestamp, F4.1).
        bool               checks = false;
        bool visibility = false; // F7: R32Uint opaque + masked raster
        bool lightingReceivers = false; // F10+: alpha footprint matches indexed lighting receivers
        /// F6.2 APPROXIMATE size cull: meshlets whose projected bound covers
        /// less than minPixels^2 pixels (0 = off, the exact preset).
        float              minPixels = 0.0f;
        /// F6.3 option: per-triangle facing cull + compaction in the mesh
        /// shader (meshlet_mesh_tricull).  Off by default: slower on M5 Max.
        bool               triangleCull = false;
        /// Spike S2: mesh-only pipeline (no object stage, no culling).
        bool               objectStage = true;
        /// --debug-meshlets-corrupt: applied on the self-check frames only.  A control that empties a list capacity keeps the
        /// overflow passes declared in every frame, so the graph does not change on those frames.
        MeshletCorruption  corrupt = MeshletCorruption::None;
        u32                salt      = 0;
        bool               genericOnly = false;
        std::optional<u32> forceVariant;
    };

    struct FrameParams {
        u32                  slot   = 0;
        u32 viewIndex = 0;
        u32                  width  = 0;
        u32                  height = 0;
        u32 allocationWidth = 0, allocationHeight = 0; // F8 backing extent, 0 = logical
        GPUMeshletCullParams cull{}; // viewProj, planes, camera, near filled by the engine
        float                prevViewProj[16]{}; // view of the history (when valid)
        bool                 historyValid = false;
        bool transparentList = false; // F16 ticket 08: the enable rule of the engine (transparentListWanted); the list runs only when transparentKernelsReady() too (directive R20)
        bool transparentUnsorted = false; // F16 ticket 11: --debug-transparency-corrupt unsorted (OIT-5's control): the list keeps slot order on the frames that run it
        u64 frameIndex = 0; // F16 closure (OIT5, second review): the produced frame index (transparency.order_shortfall_first_frame)
    };

    MeshRenderer(MetalContext& context, PipelineCache& pipelines, SceneRenderer& scene, const Options& options);
    ~MeshRenderer();
    MeshRenderer(const MeshRenderer&) = delete;
    MeshRenderer& operator=(const MeshRenderer&) = delete;

    /// Upload the meshlet geometry if the scene geometry changed (blocking).
    void syncGeometry(const GpuScene& scene);
    /// Bench switch (after SceneRenderer::loadScene, before the switch's
    /// collectGarbage): the lists are re-sized to the new scene right away,
    /// so the old ones are freed by that collection and no allocation or
    /// deferred release lands in the frames after the switch (hitch check).
    void loadScene(const SceneStore& store, const GpuScene& scene);
    /// F16.43 (G43b review item 4): the visibility alpha pipeline the frames of `store` serve (the texture-transform and vertex-colour
    /// twins of visibilityRasterDesc(2)), requested as loading requests and waited for (PipelineCache::waitReady: no flexible fallback
    /// is specialised for a loading request, so it returns on the final object or a failed compile), so the plain alpha pipeline never
    /// serves a frame of a scene with such materials (the transparency helper always applies the transform and the vertex-colour
    /// alpha).  Called by loadScene; returns the number of pipelines it waited for (0, 1).
    u32 prewarmAlphaVariants(bool vertexColor, bool textureTransform);
    /// F16.46 (WP UNION): requests (never serves, never waits for) the visibility alpha pipeline prepareFrame selects for the markers of
    /// the pipeline union `target` (a held delta's, Engine::f16UnionOwnersReady) and answers whether it is ready (PipelineCache::gateReady).
    bool unionPipelinesReady(u32 target);
    /// Frame: capacities, parameters into the frame ring, bindings, variant.
    /// After SceneRenderer::prepareFrame (uses its constants/lights addresses).
    void prepareFrame(const SceneStore& store, const GpuScene& scene, const FrameParams& params);
    void requestAllVariants();
    void setTemporalInputs(MTL::GPUAddress params) {
        for (auto *table : drawTables_)
            table->setAddress(params, 16);
    }

    // --- Render graph -------------------------------------------------------------
    /// The candidate pass (SceneRenderer::addPassesToGraph's afterCull hook);
    /// returns the buffer holding the draw gate.
    rg::BufferRef addCandidatePass(rg::RenderGraph& graph);
    /// Phase A ("Forward"), and with two-phase culling Hi-Z A, Meshlet B,
    /// Forward B and Hi-Z final.  `color` is updated to the last version.
    /// Returns the depth texture's last version.
    rg::TextureRef addRasterPasses(rg::RenderGraph& graph, rg::TextureRef& color, u32 width, u32 height);
    /// Import the per-frame resources of the graph for this frame (call
    /// every frame after the graph is compiled, before execute).
    void bindFrame(class MetalGraphExecutor& executor, u32 slot) const;

    // --- Diagnostics ----------------------------------------------------------------
    struct FrameSet {
        MTL::Buffer* candidates = nullptr; // GPUMeshletCandidate[capacity]
        MTL::Buffer* bFlags     = nullptr; // u32[capacity]
        MTL::Buffer* bList      = nullptr; // GPUMeshletCandidate[capacity]
        MTL::Buffer* groupSums  = nullptr; // u32[groups * 3]
        MTL::Buffer* bSums      = nullptr; // u32[candidateGroups * 3]
        MTL::Buffer* ranges     = nullptr; // GPUMeshletDrawRange[6]
        MTL::Buffer* args       = nullptr; // u32[6 * 3]
        MTL::Buffer* counters   = nullptr; // GPUMeshletCounters
        MTL::Buffer* gate       = nullptr; // u32 (overflow)
        MTL::Buffer* cullParams = nullptr; // GPUMeshletCullParams of the frame (copy, self-check)
        MTL::Buffer* decisions  = nullptr; // u32[2 * capacity] with Options::checks, written on self-check frames
    };
    [[nodiscard]] const FrameSet& frame(u32 slot) const { return frames_[slot]; }
    [[nodiscard]] GPUMeshletCounters counters(u32 slot) const;
    [[nodiscard]] u64 capacity() const { return capacity_; }
    [[nodiscard]] u64 version() const { return version_; }
    /// False: no frame can overflow the lists, so the passes that draw the indexed fallback are not declared.
    [[nodiscard]] bool overflowPossible() const { return overflowPossible_; }
    [[nodiscard]] const HiZBuilder *hiz() const { return hiz_; }
    [[nodiscard]] bool twoPhase() const { return options_.cull == MeshletCull::TwoPhase; }
    [[nodiscard]] rg::BufferRef frameListsRef() const { return graphFrame_; }
    [[nodiscard]] MTL::Buffer *meshletBuffer() const { return meshlets_; }
    [[nodiscard]] MTL::Buffer *meshletVertexBuffer() const { return meshletVertices_; }
    [[nodiscard]] MTL::Buffer *meshletTriangleBuffer() const { return meshletTriangles_; }
    [[nodiscard]] const Options& options() const { return options_; }
    [[nodiscard]] u32 meshletCount() const { return meshletCount_; }
    [[nodiscard]] bool ready() const;
    [[nodiscard]] bool usingFallbackPipeline() const { return usingFallback_; }
    /// Self-check: this frame copies the history pyramid phase A tests
    /// against (at frame start), and at the end the final depth, the current
    /// pyramid (phase B's) and the new history (Hi-Z final's).
    void requestCheckReadback(bool on) { readback_ = on; }
    struct CheckReadback {
        MTL::Buffer* history = nullptr; // pyramid used by phase A
        MTL::Buffer* current = nullptr; // pyramid of phase A's depth (phase B)
        MTL::Buffer* next    = nullptr; // pyramid of the final depth (next frame's history)
        MTL::Buffer* depth   = nullptr; // final depth, width x height floats
    };
    [[nodiscard]] const CheckReadback& checkReadback() const { return check_; }
    [[nodiscard]] u32 depthWidth() const { return width_; }
    [[nodiscard]] u32 depthHeight() const { return height_; }
    [[nodiscard]] const MTL::Buffer* meshletBoundsBuffer() const { return bounds_; }

    // --- F16 ticket 08: the transparent candidate list (shaders/meshlet_transparent.metal) ----------------------------
    /// The buffers of one frame slot's transparent list, allocated by requestTransparentKernels (Scene category).
    struct TransparentFrameSet {
        MTL::Buffer* candidates = nullptr; // cap x 8 B, MB_T_CANDIDATES
        MTL::Buffer* range = nullptr;      // 16 B, MB_T_RANGE
        MTL::Buffer* args = nullptr;       // 6 x 4 B, MB_T_ARGS
        MTL::Buffer* counters = nullptr;   // 32 B, MB_T_COUNTERS
        MTL::Buffer* groupSums = nullptr;  // groups x 5 x 4 B, MB_GROUP_SUMS of the new kernels
        MTL::Buffer* order = nullptr;      // F16 ticket 11: slot cap x 8 B, MB_T_ORDER ((key, slot) pairs); groupSums + 4 B (the slot total)
        MTL::Buffer* prefix = nullptr;     // F16 ticket 11: slot cap x 4 B, MB_T_PREFIX
        MTL::Buffer* admitted = nullptr;   // F16 ticket 12: slot cap x 4 B, MB_T_ADMITTED (1 = drawn, 0 = skipped by the cap)
        // F16 closure (OIT-5 on the indexed overflow path): tOrderIcbCap_ draw-indexed commands (review R1: sized on the
        // transparent instances, transparentOrderBound), rewritten every frame by transparent_order_write, and its argument
        // buffer (MB_T_ORDER_ICB: the ICB's resource ID).
        MTL::IndirectCommandBuffer* orderIcb = nullptr;
        MTL::Buffer* orderIcbContainer = nullptr;
    };
    /// Requests the three kernels (constant 28) and allocates the lists; nothing unless the visibility path.  With `loading` the
    /// call waits for the final pipelines (the scene load); idempotent, also called at run time for a late blended material.
    void requestTransparentKernels(bool loading);
    /// F16 ticket 24: re-requests the six list kernels (08's three, 11's three) with the frame's list bits after
    /// requestTransparentKernels; a no-op before the first request, for 0 and for the value already requested (requests are cached
    /// per descriptor: a value seen before costs six lookups).  With `loading` it waits for them (the scene load).
    void retargetTransparentKernels(u32 listBits, bool loading);
    /// F16 ticket 24: the list bits the frame slot's kernels ran with (the self-check reference).
    [[nodiscard]] u32 transparentSlotBits(u32 slot) const { return tSlotBits_[slot]; }
    /// The three kernels are final, runnable with 1024 threads, and their table exists.
    [[nodiscard]] bool transparentKernelsReady() const;
    /// F16 ticket 22: requests (never swaps in) the six list kernels with `listBits` (the gate bits of a held BLEND edit that becomes
    /// routed), so the retarget that follows the applied edit finds them final.  A no-op before the first request, for 0 and for the
    /// bits already requested or prewarmed.
    void prewarmTransparentKernels(u32 listBits);
    /// F16 ticket 22: the six kernels of `listBits` are final, runnable with their thread counts, and the table exists: the current
    /// handles when `listBits` is the bits they were requested with (transparentKernelsReady), otherwise the set this run requested with
    /// `listBits` (ticket 22c: a prewarm, or a set a retarget replaced; TransparentKernelSets).
    [[nodiscard]] bool transparentKernelsReadyFor(u32 listBits) const;
    /// F16.46 (WP UNION) review round 4 (R4-4): the six list kernels in TransparentKernelSets order, the one list both readiness rules,
    /// the retarget's remembered set and the threads warning read; transparentKernelThreads(i) is kernel i's threads per threadgroup.
    [[nodiscard]] TransparentKernelSets::Set transparentKernelSet() const;
    [[nodiscard]] static u32 transparentKernelThreads(size_t i);
    /// The list bits this frame's transparent kernels run with; 0 when they do not run (FrameParams::transparentList and
    /// transparentKernelsReady()).
    [[nodiscard]] u32 transparentFrameBits() const { return frame_.transparentList ? tKernelBits_ : 0u; }
    /// The frame slot ran the transparent kernels (for the self-check readback).
    [[nodiscard]] bool transparentSlotEnabled(u32 slot) const { return tSlotEnabled_[slot]; }
    /// The lists of a frame slot.
    [[nodiscard]] const TransparentFrameSet& transparentFrame(u32 slot) const { return tFrames_[slot]; }
    /// Copy of the slot's transparent counters (value-initialised when not allocated).
    [[nodiscard]] GPUTransparentCounters transparentCounters(u32 slot) const;
    /// Bumped when the lists are allocated or released and whenever the list starts or stops running (GraphKey::transparentList).
    [[nodiscard]] u64 transparentListVersion() const { return transparentListVersion_; }
    /// Allocation episodes of the lists (structure changes: the lane counts them outside measured frames).
    [[nodiscard]] u64 transparentAllocations() const { return transparentAllocations_; }
    /// Frames on which the list was wanted but the kernels were not final (blended instances stayed in the opaque list).
    [[nodiscard]] u64 transparentDeferredFrames() const { return transparentDeferredFrames_; }

    // --- F16 ticket 09b (part B): the transparent draw (TransparencyPasses encodes it) -----------------------------------
    /// This frame's transparent list, range and arguments were written by the transparent kernels: the list runs
    /// (frame_.transparentList, 08's rule AND its kernels final) and encodeCandidates' own condition holds (ready() and the
    /// scene kernels), so the draw never reads stale arguments of an earlier frame of this slot; the meshlet vertex buffer
    /// and the Hi-Z history exist (bindTransparentDraw never throws when this holds).
    [[nodiscard]] bool transparentDrawReady() const;
    /// Sets the slots the transparent stream reads on `table` for this frame: MR_FRAME, MR_VERTICES, MR_INSTANCES,
    /// MR_MATERIALS, MR_TEXTURES, MR_MESHLETS, MR_MESHLET_VERTICES, MR_MESHLET_TRIANGLES, MR_BOUNDS, MR_PARAMS, MR_RANGE /
    /// MR_LIST = this frame's transparent range and candidates, texture MR_TEX_HIZ = the Hi-Z history.  std::logic_error
    /// unless transparentDrawReady() (directive R20).
    void bindTransparentDraw(MTL4::ArgumentTable* table) const;
    /// GPU address of this frame's transparent draw arguments (the object grid, TRANSPARENT_ARGS_WORDS u32); 0 unless
    /// transparentDrawReady().
    [[nodiscard]] MTL::GPUAddress transparentArgsAddress() const;
    /// F16 ticket 12: sets TF_INDEXED_ADMITTED on `table` (13b's indexed table) to this frame's admission words (MB_T_ADMITTED, by
    /// scene-store slot), which transparent_order_prefix wrote in "Meshlet candidates".  std::logic_error unless
    /// transparentDrawReady() and the words exist (directive R20).
    void bindTransparentAdmission(MTL4::ArgumentTable* table) const;
    /// The Hi-Z history after "Hi-Z final" (the pyramid of this frame's final opaque depth) with two-phase culling; invalid
    /// otherwise.
    [[nodiscard]] rg::TextureRef hizFinalRef() const { return twoPhase() ? hizHistoryRef_ : rg::TextureRef{}; }

    // --- F16 ticket 11: back-to-front order of the transparent list (shaders/meshlet_transparent_order.metal) -----------
    /// The slot's frame has completed (Engine::onSceneCounters): when that frame ran the transparent kernels, a
    /// GPUTransparentCounters::unsortedRegions of 1 (more than TRANSPARENT_SORT_MAX slots, slot order) counts one frame.
    void consumeTransparentOrder(u32 slot);
    /// Frames whose transparent list exceeded the sort limit (transparency.unsorted_frames_total).
    [[nodiscard]] u64 transparentUnsortedFrames() const { return transparentUnsortedFrames_; }

    // --- F16 closure: OIT-5 on the indexed overflow path (the transparent order ICB) -------------------------------------
    /// The transparent order ICBs support ray tracing (13b's RT indexed pipeline runs inside them, ticket 15a2's rule); set
    /// before the first scene load, read when the lists are allocated.
    void setTransparentOrderIcbRayTracing(bool on) { tOrderIcbRayTracing_ = on; }
    /// F16 closure (OIT5, review R1; second review item 1(a)): the frame's bound of the ordered pairs and the order ICBs' allocation
    /// need (the engine sets it every frame from SceneStore, transparentOrderBound, before requestTransparentKernels).  The order ICBs
    /// are (re)allocated ONLY inside requestTransparentKernels -- the scene load or the engine's run-time request in the lane's
    /// activation accounting (Engine::prepareF16TransparentList, noteF16ActivationAllocations: the frame is listed) -- never by
    /// prepareFrame; a frame whose commands exceed them throws (std::logic_error), it never allocates unlisted.
    void setTransparentOrderBound(const TransparentOrderBound& bound) { tOrderBound_ = bound; }
    /// F16 closure (OIT5, review R1): the commands this frame's transparent_order_write writes and the indexed draw executes
    /// (transparentOrderFrameCommands; 0 on a frame without the list).
    [[nodiscard]] u32 transparentOrderCommands() const { return tOrderCommands_; }
    /// F16 closure (OIT5, review R1): commands of the allocated order ICBs (0 when none is).
    [[nodiscard]] u32 transparentOrderIcbCapacity() const { return tOrderIcbCap_; }
    /// F16 closure (OIT5, review R1; second review: guard = detection, bound proven): completed frames whose ordered pairs exceeded the
    /// order ICB's commands (GPUTransparentCounters::orderShortfall; transparency.order_shortfall_frames; no command drew on them, a WARN
    /// on the first of each episode).  0 outside the ocount control: the bound is proven >= the pairs.
    [[nodiscard]] u64 transparentOrderShortFrames() const { return transparentOrderShortFrames_; }
    /// F16 closure (OIT5, second review): the produced frame index of the first such frame (~0 when none;
    /// transparency.order_shortfall_first_frame).
    [[nodiscard]] u64 transparentOrderShortFirstFrame() const { return tOrderShortFirstFrame_; }
    /// F16 closure (OIT5, second review): the order shortfall of the slot's frame when it ran the list and has not been consumed yet
    /// (GPUTransparentCounters::orderShortfall, read after the frame completed; 0 otherwise) -- the --debug-gpu-scene check fails on it.
    [[nodiscard]] u32 transparentOrderShortfall(u32 slot) const;
    /// This frame's transparent order ICB was rewritten by transparent_order_write (transparentDrawReady()) and holds the frame's
    /// transparentOrderCommands() commands.
    [[nodiscard]] bool transparentOrderIcbReady() const;
    /// The indexed overflow draw of the Transparency pass in the transparent list's order: binds the scene's identity list as
    /// `table`'s visible list (FORWARD_BIND_VISIBLE: each command's base instance is its scene-store slot), sets `pipeline`,
    /// `depth` (when non-null) and `viewport` through the tracked helpers, binds `table` for Vertex | Fragment and executes the
    /// frame's commands [0, transparentOrderCommands()) in one direct range (never an indirect range).  No winding and no cull mode (directive
    /// R10: the caller's state, as SceneRenderer::encodeIcb).  std::logic_error unless transparentOrderIcbReady().
    void encodeTransparentOrderIcb(MTL4::RenderCommandEncoder* encoder, MTL::RenderPipelineState* pipeline,
                                   MTL::DepthStencilState* depth, MTL4::ArgumentTable* table, MTL::Viewport viewport) const;

    // --- F16 ticket 12: the counted 4 M triangle cap of the Transparency pass (decision 03) ---------------------------------
    /// The structure-time particle pool capacity whose 2 triangles per particle are reserved out of the cap (ticket 33b calls it at
    /// pool allocation; default 0).  The budget written on the frames that run the list is transparentTriangleBudget(capacity).
    void setParticleCapacity(u32 capacity) { particleCapacity_ = capacity; }
    [[nodiscard]] u32 particleCapacity() const { return particleCapacity_; }
    /// The cap counters of one completed frame (GPUTransparentCounters::trianglesDrawn, trianglesCapped, instancesCapped).
    struct TransparentCap {
        u32 trianglesDrawn = 0, trianglesCapped = 0, instancesCapped = 0;
    };
    /// The slot's frame has completed (Engine::onSceneCounters, right after consumeTransparentOrder): when that frame ran the
    /// transparent kernels, its cap counters become transparentCapLast() and a frame with a skipped instance counts once.
    void consumeTransparentCap(u32 slot);
    /// The counters of the last completed frame that ran the list (transparency.triangles_last, capped_triangles, capped_instances).
    [[nodiscard]] TransparentCap transparentCapLast() const { return tCapLast_; }
    /// Completed frames with at least one instance skipped by the cap (transparency.capped_frames_total).
    [[nodiscard]] u64 transparentCappedFrames() const { return transparentCappedFrames_; }

private:
    void ensureCapacity(u64 capacity, u32 slotCount);
    void updateMaskedMaterials(const SceneStore& store);
    /// The control this frame applies: Options::corrupt on a self-check frame.
    [[nodiscard]] MeshletCorruption frameCorruption() const { return readback_ ? options_.corrupt : MeshletCorruption::None; }
    void releaseFrames();
    void releaseGeometry();
    MTL::Buffer* privateBuffer(const void* data, size_t size, const char* label);
    MTL::Buffer* sharedBuffer(u64 size, const char* label);
    void encodeCandidates(MTL4::ComputeCommandEncoder* enc) const;
    void encodePhaseB(MTL4::ComputeCommandEncoder* enc) const;
    void encodeRaster(MTL4::RenderCommandEncoder *enc, u32 phase, bool alpha = false) const;
    MTL::ComputePipelineState* kernel(pipe::PipelineHandle h) const;

    MetalContext&  context_;
    PipelineCache& pipelines_;
    SceneRenderer& scene_;
    Options        options_;
    std::array<std::unique_ptr<HiZBuilder>, 4> hizViews_{};
    HiZBuilder *hiz_ = nullptr;

    // Pipelines.
    pipe::PipelineHandle generic_ = pipe::INVALID_PIPELINE, debug_ = pipe::INVALID_PIPELINE;
    std::vector<pipe::PipelineHandle> variants_;
    FeaturePipelines featurePipelines_; // F15.1
    MTL::RenderPipelineState* pipeline_ = nullptr;
    bool usingFallback_ = false;
    pipe::PipelineHandle visibilityOpaque_ = pipe::INVALID_PIPELINE, visibilityAlpha_ = pipe::INVALID_PIPELINE;
    // F15.1 (ticket 22): the alpha raster pipeline that compiles per-slot texture transforms (scenes that have them), and the one drawn.
    pipe::PipelineHandle visibilityAlphaTT_ = pipe::INVALID_PIPELINE, alphaServed_ = pipe::INVALID_PIPELINE;
    std::array<pipe::PipelineHandle, 2> visibilityAlphaVC_{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE}; // F15 closure (COLOR_0): [tt]
    [[nodiscard]] pipe::PipelineDesc visibilityRasterDesc(u32 pass, bool textureTransform = false) const;
    pipe::PipelineHandle kCandCount_ = pipe::INVALID_PIPELINE, kCandScan_ = pipe::INVALID_PIPELINE,
                         kCandWrite_ = pipe::INVALID_PIPELINE, kBCount_ = pipe::INVALID_PIPELINE,
                         kBScan_ = pipe::INVALID_PIPELINE, kBWrite_ = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle hizView_ = pipe::INVALID_PIPELINE; // --debug-view hiz
    MTL4::ArgumentTable* hizViewTable_ = nullptr;
    MTL::Buffer* hizViewParams_ = nullptr;
    MTL4::ArgumentTable* candTable_ = nullptr;
    MTL4::ArgumentTable* bTable_    = nullptr;
    std::array<MTL4::ArgumentTable*, 2> drawTables_{}; // phase A / B

    // Geometry.
    MTL::Buffer* meshlets_ = nullptr;
    MTL::Buffer* meshletVertices_ = nullptr;
    MTL::Buffer* meshletTriangles_ = nullptr;
    MTL::Buffer* bounds_ = nullptr;
    u64 geometryVersion_ = ~u64{0};
    u32 meshletCount_ = 0;

    // Per frame slot lists.
    std::array<FrameSet, METAL_FRAMES_IN_FLIGHT> frames_{};
    u64 capacity_ = 0;
    u32 slotCap_  = 0;
    u64 version_  = 0;
    bool overflowPossible_ = false;
    bool maskedMaterials_  = false; // the alpha passes are declared
    u64 structureVersion_ = ~u64{0};
    CheckReadback check_;
    bool readback_ = false;

    // Graph.
    rg::BufferRef  graphFrame_;          // the slot's FrameSet (one graph resource)
    rg::TextureRef hizHistoryRef_, hizCurrentRef_;
    rg::BufferRef  readbackRef_;
    rg::TextureRef depthRef_;

    // Frame state.
    FrameParams frame_{};
    u32 width_ = 0, height_ = 0;
    u32 slotCount_ = 0, groups_ = 0, candidateGroups_ = 0;
    MTL::GPUAddress params_ = 0; // GPUMeshletCullParams in the frame ring
    bool corruptDepth_ = false;

    // F16 ticket 08: the transparent candidate list.
    void prepareTransparentList(const FrameParams& params);
    void ensureTransparentFrames();
    // F16 closure (OIT5, review R1; second review items 1(a)/1(c)/4): (re)allocates the order ICBs when tOrderBound_ (clamped to the
    // slot capacity) exceeds their commands; true when it allocated.  Called only by requestTransparentKernels (`loading`: the scene
    // load, else the engine's request inside the activation accounting).  All or nothing: every frame slot's new ICB and container
    // exist before the old ones are released (a throw leaves the previous state intact).
    bool ensureTransparentOrderIcbs(bool loading);
    void releaseTransparentFrames();
    void encodeTransparentCandidates(MTL4::ComputeCommandEncoder* enc) const;
    pipe::PipelineHandle kTCandCount_ = pipe::INVALID_PIPELINE, kTCandScan_ = pipe::INVALID_PIPELINE,
                         kTCandWrite_ = pipe::INVALID_PIPELINE;
    MTL4::ArgumentTable* tCandTable_ = nullptr;
    std::array<TransparentFrameSet, METAL_FRAMES_IN_FLIGHT> tFrames_{};
    std::array<bool, METAL_FRAMES_IN_FLIGHT> tSlotEnabled_{};
    u32 tKernelBits_ = TRANSPARENCY_BLEND; // F16 ticket 24: the bits of kTCand*_ / kTOrder*_
    std::array<u32, METAL_FRAMES_IN_FLIGHT> tSlotBits_{}; // F16 ticket 24
    std::array<pipe::PipelineHandle, 6> tPrewarm_{}; // F16 ticket 22: the six kernels of tPrewarmBits_ (read only while tPrewarmBits_ != 0)
    u32 tPrewarmBits_ = 0; // F16 ticket 22: 0 = nothing prewarmed
    TransparentKernelSets tKnown_; // F16 ticket 22c: the six kernels of every list-bits value this run requested (transparentKernelsReadyFor)
    u64 tCapacity_ = 0;
    u32 tSlotCap_ = 0;
    u64 transparentListVersion_ = 0, transparentAllocations_ = 0, transparentDeferredFrames_ = 0;
    bool lastTransparentList_ = false, deferredWarned_ = false, tcountWarned_ = false;
    // F16 ticket 11: the order kernels, the slots whose recorded frame ran the transparent kernels (counters to read) and the
    // count of frames over the sort limit.
    pipe::PipelineHandle kTOrderSort_ = pipe::INVALID_PIPELINE, kTOrderPrefix_ = pipe::INVALID_PIPELINE,
                         kTOrderWrite_ = pipe::INVALID_PIPELINE;
    std::array<bool, METAL_FRAMES_IN_FLIGHT> tOrderPending_{};
    u64 transparentUnsortedFrames_ = 0;
    bool tOrderThreadsWarned_ = false; // F16 ticket 11: the one-time warning of an order kernel below 1024 threads
    bool tOrderIcbRayTracing_ = false; // F16 closure: supportRayTracing on the transparent order ICBs (run-constant)
    u32 tOrderIcbCap_ = 0;             // F16 closure: commands of the allocated transparent order ICBs (transparentOrderIcbCommands)
    TransparentOrderBound tOrderBound_{}; // F16 closure (OIT5, review R1): set by the engine every frame
    u32 tOrderCommands_ = 0;              // F16 closure (OIT5, review R1): this frame's commands (GPUMeshletCullParams::transparentOrderCommands)
    u64 transparentOrderShortFrames_ = 0; // F16 closure (OIT5, review R1)
    u64 tOrderShortFirstFrame_ = ~0ull;   // F16 closure (OIT5, second review): the first short frame (produced index)
    std::array<u64, METAL_FRAMES_IN_FLIGHT> tOrderFrame_{}; // F16 closure (OIT5, second review): the produced index of each slot's frame
    bool tOrderShortWarned_ = false;      // F16 closure (OIT5, review R1): the episode's one warning
    // F16 ticket 12: the particle reservation, the slots whose recorded frame ran the list (cap counters to read), the last counters.
    u32 particleCapacity_ = 0;
    std::array<bool, METAL_FRAMES_IN_FLIGHT> tCapPending_{};
    TransparentCap tCapLast_{};
    u64 transparentCappedFrames_ = 0;
};

} // namespace phosphor
