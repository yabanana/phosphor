#pragma once

#include "core/types.h"

#include <string>

namespace phosphor {

// ---------------------------------------------------------------------------
// F16 closure (OIT5, sixth review item 5): why a frame's scene upload took the
// whole-mirror staging route -- GpuSceneBuffers::stageFrame waits for the GPU
// and calls loadAll (every buffer through the staging ring, blocking) instead
// of staging the sync's records and full copies in the frame upload ring.
// Such a frame is flagged FrameFullUpload (excluded from the hitch statistics
// like a switch frame) and listed in the report's scene.full_upload_frames.
// Portable (no Metal): the report and the tests name the reasons.
// ---------------------------------------------------------------------------

enum WholeUploadReason : u32 {
    WholeUploadNone    = 0,
    WholeUploadForced  = 1u << 0, // a forced full: the previous iteration's sync never reached the GPU (SceneSyncStats::forcedFull)
    WholeUploadRealloc = 1u << 1, // a persistent scene buffer was (re)allocated: every buffer is re-sent
    // Sixth review item 1, seventh review rule: a sync whose frame-ring bytes (records, full copies, motion parent queue,
    // structure buffers: SceneSyncStats::uploadBytes) plus what the frame already staged exceed wholeUploadThresholdBytes(),
    // whatever the cause (structure change, relocation, slack growth, dirty-fraction promotion, rebuild), with no other such
    // sync and no staging-route load in the previous kWholeUploadWindowSyncs syncs (WholeUploadGate).
    WholeUploadThreshold = 1u << 2,
};

/// The frame-ring budget of one frame's scene staging: a quarter of the ring.  The ring sizes itself for four frames' worth of
/// bytes (UploadRing::allocate grows to max(2 x capacity, 4 x the overflowing frame's bytes)) with three frames in flight
/// (METAL_FRAMES_IN_FLIGHT): a frame staging more than a quarter can find no room while the other in-flight frames hold theirs,
/// and then takes a one-off "Upload overflow" buffer (an allocation in a measured frame, O7), a permanent ring growth and a hitch.
/// 32 MiB of the default 128 MiB ring.  Measured with bench 8's defaults (SceneStore build sync, every buffer whole): 20K
/// instances 6.2 MB (25K slots) -- far below; 100K 31.0 MB = 29.6 MiB (125K slots: the three slot-sized buffers alone, 240 B per
/// slot, are 28.6 MiB), only 2.4 MiB (7.5 %) under the threshold, so a 100K sync copying every buffer whole while the frame has
/// staged a few MiB already is a candidate; 1M 310 MB (1.25M slots): one full instance-sized copy (80 B x 1.25M = 100 MB) is a
/// candidate alone, the structure buffers alone (~8 MB) are not.
inline constexpr u64 wholeUploadThresholdBytes(u64 ringCapacity) { return ringCapacity / 4; }

/// Seventh review: the window of the threshold rule, in stageFrame syncs (about a second at 60 Hz; an unacquired iteration runs
/// no stageFrame, so lost iterations do not advance it).  At most one threshold staging per window, structurally: heavy traffic
/// that recurs within it (steady dirty-fraction promotion, a structure change every frame, a burst followed by more) stays in the
/// frame ring.
inline constexpr u64 kWholeUploadWindowSyncs = 60;

/// The route of every GpuSceneBuffers::stageFrame (WholeUploadReason bits, 0 = the frame ring), one rate-based rule:
///  * a forced full or a reallocation always takes the whole-mirror staging route (one-off by nature; capacity grows
///    geometrically);
///  * any other sync whose frame-ring bytes plus the frame's already-allocated ring bytes exceed a quarter of the ring is a
///    threshold candidate, whatever its cause; it takes the staging route only when no other candidate and no staging-route load
///    occurred in the previous kWholeUploadWindowSyncs stageFrame syncs (lost iterations do not advance the window), else it stays
///    in the frame ring -- steady heavy traffic, for which the ring grows a bounded number of times (UploadRing sizes the new ring
///    from the overflowing frame's in-ring bytes, which exclude its same-frame overflow and the wasted end of a lap: about two
///    growth events at 1M with --dynamic-cpu 100, each logged and counted as an O7 allocation; never a waitIdle per frame);
///  * every candidate (staged or not) and every staging-route load -- a bench switch's loadScene, a forced full, a reallocation --
///    restarts the window (noteLoad), so the first promotion right after a switch does not block on a second whole upload; such a
///    frame may grow the ring right after the load frame (load frames are excluded from measurement, D5).
/// The window is keyed on candidates, never on small per-buffer promotions below the threshold.  Portable: unit-tested.
class WholeUploadGate {
public:
    /// The route of stageFrame sync number `sync` (strictly increasing, from 1).
    u32 route(u64 sync, bool forced, bool reallocated, u64 stageBytes, u64 ringFrameBytes, u64 ringCapacity) {
        const u32 reasons = (forced ? u32(WholeUploadForced) : 0u) | (reallocated ? u32(WholeUploadRealloc) : 0u);
        if (reasons != 0) {
            noteLoad(sync);
            return reasons;
        }
        if (stageBytes + ringFrameBytes <= wholeUploadThresholdBytes(ringCapacity)) return WholeUploadNone;
        const bool quiet = !seen_ || sync - last_ > kWholeUploadWindowSyncs;
        noteLoad(sync);
        if (!quiet) ++frameRingCandidates_;
        return quiet ? u32(WholeUploadThreshold) : u32(WholeUploadNone);
    }
    /// A staging-route load at sync `sync` (loadAll: a bench switch's loadScene; route() notes forced / realloc / threshold).
    void noteLoad(u64 sync) {
        seen_ = true;
        last_ = sync;
    }
    /// Candidates that stayed in the frame ring (another candidate or load within the window), since the last reset (log pacing).
    [[nodiscard]] u32 frameRingCandidates() const { return frameRingCandidates_; }
    /// Eighth review: a bench switch restarts the count (the window is untouched), so the new bench's first such frame is logged.
    void resetFrameRingCandidates() { frameRingCandidates_ = 0; }

private:
    bool seen_ = false;
    u64  last_ = 0;
    u32  frameRingCandidates_ = 0;
};

/// "forced", "realloc", "forced+realloc", "threshold" ("none" for 0): the reason of a scene.full_upload_frames entry.
inline std::string wholeUploadReasonName(u32 reasons) {
    static const struct { u32 bit; const char* name; } kNames[] = {
        {WholeUploadForced, "forced"}, {WholeUploadRealloc, "realloc"}, {WholeUploadThreshold, "threshold"}};
    std::string name;
    for (const auto& n : kNames) {
        if (!(reasons & n.bit)) continue;
        if (!name.empty()) name += '+';
        name += n.name;
    }
    return name.empty() ? std::string("none") : name;
}

} // namespace phosphor
