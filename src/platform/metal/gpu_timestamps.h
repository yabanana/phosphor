#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "rendergraph/timing_plan.h"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace phosphor {

// ---------------------------------------------------------------------------
// GpuTimestamps -- MTL4 counter-heap timestamps of the render graph's
// timed units (rg::TimingPlan).
//
// Measured rules (docs/opt-log.md, "F4 — Spike di osservabilità"): only END
// timestamps are reliable; a render encoder gets one timestamp after the
// Fragment stage (Relaxed), a compute encoder one after each timed pass
// (Precise when it holds several passes, Relaxed otherwise), and every
// commit (the frame's first command buffer and every command buffer that
// opens a new submission after a cross-queue wait) starts with a
// timestamp in a compute encoder with a 1-thread anchor dispatch (not
// writeTimestampIntoHeap, whose driver bookkeeping grows forever on reused
// command buffers; an encoder without a dispatch is dropped: both measured).  A unit lasts from the latest end
// on its queue chain (previous units back to the commit start; computeUnitTimes) to its own end: the GPU
// overlaps independent passes, so the previous unit alone can end too early (post chain: the histogram
// clear ran beside the material resolve and the histogram re-counted the resolve).
// Acceleration-structure units join AccelerationStructure -> Dispatch and run the same one-thread
// anchor before a Precise end timestamp. Bare timestamps on M5/27.2 reported
// 100K-instance refits as 0.3 us; the explicit join attributes their completion
// to the AS unit. External framework passes already have their own fence/anchor.
//
// One heap holds METAL_FRAMES_IN_FLIGHT ranges of `stride_` queries; a slot's
// range is read on the CPU (resolveCounterRange) when the slot is reused,
// i.e. after its frame has completed.  Ranges are NOT invalidated per frame:
// measured, invalidateCounterRange on one slot while other slots are in
// flight also wipes some of the NEXT frame's writes into that slot (1 frame
// in 3 read back 0).  An entry the GPU did not write keeps a value from an
// older frame instead, so a unit is valid only if its end is not older than
// the frame's first commit start on its queue (always written).  The heap is created at
// graph compile time (bigger plan: a new heap, the old one released after
// the frames in flight); nothing is allocated per frame except the
// autoreleased NSData of resolveCounterRange (drained by the frame's pool).
// Timestamps are mach_absolute_time ticks (24 MHz on Apple silicon).
//
// Semantics: a unit's time is its EXCLUSIVE contribution to its queue's
// timeline (end minus the previous end), so the units of a frame add up to
// the queue's timeline span. Passes the GPU overlaps (no dependency between
// them, or consecutive frames) are charged to whichever ends later; a unit
// that ends before its predecessor is invalid for that frame.
// ---------------------------------------------------------------------------

class PipelineCache;

class GpuTimestamps {
public:
    GpuTimestamps(MetalContext& context, PipelineCache& pipelines);
    ~GpuTimestamps();

    GpuTimestamps(const GpuTimestamps&) = delete;
    GpuTimestamps& operator=(const GpuTimestamps&) = delete;

    /// A new graph was compiled: adopt its plan.  Frames still in flight
    /// were recorded with the previous plan and are discarded.
    void configure(const rg::TimingPlan& plan);

    /// Times of one completed frame, valid until the next beginFrame/resolve.
    struct Resolved {
        bool        valid = false;
        u64         frame = 0;
        u32         units = 0;
        const u64*  startTicks = nullptr; // per unit (0 = unknown)
        const u64*  endTicks   = nullptr; // per unit (0 = not written)
        const float* ms        = nullptr; // per unit
        const bool* unitValid  = nullptr; // per unit
        float       sumMs  = 0.0f;        // valid units
        float       spanMs = -1.0f;       // graphics queue: first commit start -> last unit end
    };

    /// Before encoding frame `frameIndex` into `slot` (the slot's previous
    /// frame has completed): returns that previous frame's times, then
    /// prepares the slot's range for the new frame, which must be encoded
    /// whole before the next call.
    Resolved beginFrame(u32 slot, u64 frameIndex);
    /// The times of the frame recorded in `slot`, which has completed, if
    /// nobody resolved it yet.  Call for the slots in frame order.
    Resolved resolve(u32 slot);

    // --- Encoding (MetalGraphExecutor, render thread) -------------------------
    /// First command in `cmd`, which starts a commit on `queue`.
    void commitStart(MTL4::CommandBuffer* cmd, rg::Queue queue);
    /// End of the timed unit whose last pass is at `position` in the graph's order: the last command of the render encoder,
    /// or the last command of the unit in the compute encoder.
    void endUnit(MTL4::RenderCommandEncoder* encoder, u32 position);
    void endUnit(MTL4::ComputeCommandEncoder* encoder, u32 position);

    [[nodiscard]] bool   enabled() const { return heap_ != nullptr && !plan_.units.empty(); }
    [[nodiscard]] double tickNs()  const { return tickNs_; }
    [[nodiscard]] const rg::TimingPlan& plan() const { return plan_; }

private:
    [[nodiscard]] u32 unitCount() const { return static_cast<u32>(plan_.units.size()); }
    /// The heap entry of `unit`'s end.  The unit starts at the latest query on
    /// its queue, and the next one on the queue at this one.
    u32 closeUnit(u32 unit);

    MetalContext&        context_;
    PipelineCache&       pipelines_;
    pipe::PipelineHandle anchor_ = pipe::INVALID_PIPELINE; // shaders/timestamp.metal
    MTL4::CounterHeap*   heap_ = nullptr;
    NS::String*          commitLabel_ = nullptr; // label of the commit-start encoder
    u32                  stride_ = 0;       // queries per slot range
    double               tickNs_ = 41.666666;
    std::array<std::optional<u64>, METAL_FRAMES_IN_FLIGHT> frames_; // recorded in each slot and not resolved

    // The queries of a frame, relative to its slot.  Every frame of a plan
    // records the same units and commits in the same order, hence the same
    // values: one copy serves the slots in flight.
    rg::TimingPlan         plan_;           // unit u ends at query u
    std::vector<u32>       startQuery_;     // per unit
    std::vector<rg::Queue> commitQueue_;    // per commit; commit c starts at query unitCount() + c

    // Recording state of the frame being encoded.
    u32 base_ = 0;                          // first query of its slot
    std::array<u32, 2> lastQuery_{};        // per queue, the latest end or commit start
    // Latest unit end per queue of the last resolved frame: a commit may
    // start while the previous frame still runs on the GPU (frames overlap
    // without vsync), so a commit start is clamped to it (no double count).
    std::array<u64, 2> lastEndTick_{};

    // Resolution scratch (sized at configure).
    std::vector<u64>   ticks_;
    std::vector<u64>   startTicks_;
    std::vector<float> ms_;
    std::unique_ptr<bool[]> valid_;
};

} // namespace phosphor
