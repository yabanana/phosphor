#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_probe.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <span>
#include <vector>

namespace phosphor {

class ECS;
class MetalGraphExecutor;
class PipelineCache;
class SceneRenderer;
class SceneStore;

// ---------------------------------------------------------------------------
// DecalPasses -- the decal table and its "Decal tile mask" pass (F16 ticket 37).
//
// While the scene holds at least one decal row, `--decals on`, neither `--tile-resolve` nor `--adaptive-shading` (the module exists
// only then) and both kernels of the pass are final, the compute pass writes one 64-bit mask per 16 x 16 tile of the render area
// (shaders/decals.metal, contract renderer/decal_layout.h, portable side renderer/decal_mask.h).  Nothing is allocated, requested or
// added to the graph until the table has a row: the activation (at scene load or at the first frame with a row) is a counted
// structure change that creates the argument tables and the per-slot buffers through GpuMemory and requests the two kernels.  A scene
// that creates its decals after setup (TestBench::createsDecalsLate) reserves the buffers at scene load instead (F16 closure, rule O7:
// no GPU allocation inside the measured frames); its activation is still counted, without an allocation.  Directive
// R20: a frame with a row and a kernel that is not final has no pass, frameAddress() is 0 (no consumer applies decals) and the frame
// is counted as deferred.
//
// With `--debug-decals N` the pass "Decal mask snapshot" copies the masks, the rectangles and the counter into a shared buffer; the
// engine reads it after the frame completes and evaluates the three tests of renderer/decal_mask.h.
//
// F16 ticket 41: the compute pass "Decal rows" (kernel decal_rows_resolve) is present while the frame's uploaded rows have an attached
// row and the module is present: it composes every attached row with the world matrix of its instance (read after "Scene transforms")
// into the per-slot buffer "Decal rows (resolved)", which the frame block's `decals` then points at.  Its pipeline is requested at the
// first attached row (scene load or the first frame with one), joins the readiness list, and the per-slot "Decal rows (resolved)" buffers
// are allocated then, a counted structure change (allocationEvents).  With `--debug-decals N` the resolved rows are also copied into a
// shared buffer and compared with the CPU twin (checkRows).
// ---------------------------------------------------------------------------

class DecalPasses {
public:
    struct Config {
        u32  debugDecals = 0;      // --debug-decals N (0 = no snapshot)
        bool corruptMask = false;  // --debug-decals-corrupt mask
        bool stale = false;        // F16 ticket 42: --debug-decals-corrupt stale (frame n uploads the table of frame n-1)
        bool historyKey = false;   // F16 ticket 42: PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 (GPUDecalFrame::flags bit 1)
        bool creationOrder = false; // F16 ticket 41: --debug-decals-corrupt order
        bool noSlotTest = false;    // F16 ticket 41: --debug-decals-corrupt attach (DECAL_FRAME_FLAG_SLOT_TEST never set)
    };
    struct Totals {
        u64 countLast = 0, droppedLast = 0, rejectedLast = 0, tilesTouchedLast = 0, deferredFramesTotal = 0, checks = 0, checkFailures = 0;
        u64 unappliedOverflowFramesTotal = 0; // F16 ticket 38b1 (R28)
    };

    /// Creates and requests nothing.
    DecalPasses(MetalContext& context, PipelineCache& pipelines, SceneRenderer& scene, const Config& config);
    ~DecalPasses();

    DecalPasses(const DecalPasses&) = delete;
    DecalPasses& operator=(const DecalPasses&) = delete;

    /// Scene load (GPU idle): the presence restarts, the table is rebuilt, the module activates when it has a row.  The allocation size
    /// is the largest render area the frames can take.
    void loadScene(const ECS& ecs, const SceneStore& store, u32 allocationWidth, u32 allocationHeight);
    /// F16 closure (rule O7): a scene that creates its decals after setup (an appearance or a toggle script) takes the per-slot buffers of the
    /// module at scene load, before the first frame, instead of at the update that creates the first row.  Only buffers: no pipeline is
    /// requested, no argument table is created and the module stays inactive (absent from the graph) until the first row, so the readiness
    /// and deferral rules are the ones of an unreserved scene.  version() moves once here (the mask capacity goes from 0 to the allocation
    /// size, before the first graph key) and allocationEvents() does not: the activation still counts.  Scene load, GPU idle; a second
    /// call (or the activation) finds the buffers.
    void reserve(u32 allocationWidth, u32 allocationHeight);
    /// Every frame after the store sync: the table; activates at the first row (a counted structure change).
    void sync(const ECS& ecs, const SceneStore& store, u32 allocationWidth, u32 allocationHeight);
    /// Every frame after context.beginFrame(): presence, the capacity check, the rows and the frame block of the slot.
    void prepareFrame(u32 slot, const FrameConstants& constants, float nearPlane, u32 renderWidth, u32 renderHeight, u32 backingWidth,
                      u32 backingHeight, float mipBias);
    /// Only while present(): the pass (and the snapshot with --debug-decals).
    void addToGraph(rg::RenderGraph& graph);
    /// Only while present(): the physical buffers of this frame (a per-frame bind: compile resets the executor's bindings).
    void bindFrame(MetalGraphExecutor& executor);
    /// The counter of `slot`'s previous frame (the frame completed): tiles_touched_last.  F16 ticket 38b1 (R28): a slot whose frame had the pass
    /// and whose MEASURED frame set the meshlet overflow word (`meshletOverflow`) adds 1 to `unapplied_overflow_frames_total`.  Since ticket
    /// 38c the argument is true only for a measured overflow frame served under `--debug-decals-corrupt no-overflow` (the overflow fallback and
    /// the DI receivers are then undecorated); without the control a decorated frame is decorated on every path and the counter stays 0.
    void consume(u32 slot, bool meshletOverflow = false);

    /// Every pipeline of the readiness list is final (a null compute pipeline must never be bound).
    [[nodiscard]] bool ready() const;
    /// F16 ticket 38b1, before prepareFrame: the DECALS site handles of the frame are final (`ready`), presence = rows, ready() and this.
    /// `unsupported` (non-null) names why the frame's scene cannot be decorated; it is logged once per run.
    void setSitesReady(bool ready, const char* unsupported);
    /// The frame's decal table has a row.
    [[nodiscard]] bool hasRows() const { return !table_.rows.empty(); }
    [[nodiscard]] bool present() const { return state_.present(); }
    /// GPU address of this frame's GPUDecalFrame, 0 when the pass is absent.
    [[nodiscard]] u64 frameAddress() const { return frameAddress_; }
    /// The graph key member.
    [[nodiscard]] u64 version() const { return state_.version(); }
    /// Structure events of the module (the activation, a growth of the mask capacity, the first attached row): the engine counts a moved
    /// value as a structure change.  The activation counts even when a scene-load reservation already holds its buffers.
    [[nodiscard]] u64 allocationEvents() const { return allocationEvents_; }
    [[nodiscard]] Totals totals() const;

    /// For ticket 38b1: the written versions of "Decal tile masks" and "Decal counters" of the graph under construction.
    [[nodiscard]] rg::BufferRef masksRef() const { return masksRef_; }
    [[nodiscard]] rg::BufferRef countersRef() const { return countersRef_; }
    [[nodiscard]] rg::BufferRef rowsRef() const { return resolvedRef_; } // F16 ticket 41: the written resolved rows, invalid without the pass

    /// Whether `slot`'s last frame encoded the snapshot.
    [[nodiscard]] bool snapshotEncoded(u32 slot) const;
    /// After waitIdle(), on the slot of the last prepareFrame that encoded the snapshot (std::logic_error otherwise): the three tests on
    /// the readback; counts the check and its failure.
    [[nodiscard]] DecalCheckResult check(u32 slot);
    /// F16 ticket 41: whether `slot`'s last frame encoded the rows snapshot.
    [[nodiscard]] bool rowsSnapshotEncoded(u32 slot) const;
    /// F16 ticket 41: after check, on the same slot: the resolved rows against the CPU twin built from the frame's store and motion table
    /// (std::logic_error unless `slot` is the last prepared slot and it has a rows snapshot); counts one check.
    [[nodiscard]] DecalRowsCheck checkRows(u32 slot, const SceneStore& store, const float* motionSinCos);

private:
    // What the check needs of the frame that filled a slot.
    struct SlotRecord {
        bool                  prepared = false, encoded = false, snapshot = false;
        bool                  rows = false, rowsSnapshot = false; // F16 ticket 41
        u32                   width = 0, height = 0;
        std::array<float, 16> viewProjection{};
        std::array<float, 3>  eye{};
        float                 nearPlane = 0.0f;
    };

    void activate(u32 allocationWidth, u32 allocationHeight);
    void allocateBuffers(u32 allocationWidth, u32 allocationHeight); // rects, counters, masks (and the debug readback): the buffers a reservation or the activation creates
    void allocateMasks(u32 words);
    void release();
    [[nodiscard]] MTL::Buffer* newBuffer(u64 bytes, MTL::ResourceOptions options, const char* label);
    [[nodiscard]] MTL::ComputePipelineState* kernelState(pipe::PipelineHandle handle, u32 group, const char* name) const;
    void encodeMask(rg::PassContext& ctx);
    void encodeSnapshot(rg::PassContext& ctx);
    void activateRows();                      // F16 ticket 41
    void encodeRows(rg::PassContext& ctx);    // F16 ticket 41
    /// F16 ticket 42: the previous frame's rows with stale, else the table's.
    [[nodiscard]] std::span<const GPUDecal> uploadedRows() const;

    MetalContext&  context_;
    PipelineCache& pipelines_;
    SceneRenderer& scene_;
    Config         config_;

    DecalTable     table_;
    DecalStaleRows stale_; // F16 ticket 42
    DecalPassState state_;
    bool           active_ = false;
    bool           buffersAllocated_ = false; // F16 closure: rects_, counters_ and masks_ exist (a reservation at scene load, or the activation)
    bool           sitesReady_ = false, unsupportedWarned_ = false; // F16 ticket 38b1

    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> tables_{};
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT>         rects_{}, counters_{}, masks_{}, readback_{};
    pipe::PipelineHandle                                     rectsPipeline_ = pipe::INVALID_PIPELINE, maskPipeline_ = pipe::INVALID_PIPELINE;
    std::vector<pipe::PipelineHandle>                        readiness_; // 41 appends to it (38b1's site handles are per frame: setSitesReady)

    std::array<SlotRecord, METAL_FRAMES_IN_FLIGHT> records_{};
    u32                                            frameSlot_ = 0;
    u64                                            frameAddress_ = 0;
    u64                                            allocationEvents_ = 0;
    u64                                            tilesTouchedLast_ = 0, checks_ = 0, checkFailures_ = 0;
    u64                                            countLast_ = 0, droppedLast_ = 0, rejectedLast_ = 0;
    u64                                            unappliedOverflowFrames_ = 0; // F16 ticket 38b1

    rg::BufferRef masksRef_, rectsRef_, countersRef_, readbackRef_;

    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> rowTables_{};                  // F16 ticket 41
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT>         resolved_{}, rowsReadback_{};  // F16 ticket 41
    pipe::PipelineHandle                                     rowsPipeline_ = pipe::INVALID_PIPELINE; // F16 ticket 41
    bool                                                     rowsActive_ = false;           // F16 ticket 41
    u64                                                      rowsUploadAddress_ = 0;        // F16 ticket 41
    rg::BufferRef                                            resolvedRef_, rowsReadbackRef_; // F16 ticket 41
};

} // namespace phosphor
