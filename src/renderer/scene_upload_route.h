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
    // Sixth review item 1: a sync with a ONE-OFF whole copy (SceneSyncStats::oneOffFull: a build, a structure change such as a
    // bucket relocation, a capacity change inside the GPU's 1.5x slot slack, the first dirty-fraction promotion after a quiet
    // spell) whose frame-ring bytes (records, full copies, motion parent queue, structure buffers: SceneSyncStats::uploadBytes)
    // plus what the frame already staged exceed wholeUploadThresholdBytes(); at 1M instances ~90 MB per full buffer.  Steady
    // promotion (more than 1/8 dirty on consecutive syncs) stays in the frame ring: it grows once, in the warm-up.
    WholeUploadThreshold = 1u << 2,
};

/// The frame-ring budget of one frame's scene staging: a quarter of the ring.  The ring sizes itself for four frames' worth of
/// bytes (UploadRing::allocate grows to max(2 x capacity, 4 x the overflowing frame's bytes)) with three frames in flight
/// (METAL_FRAMES_IN_FLIGHT): a frame staging more than a quarter can find no room while the other in-flight frames hold theirs,
/// and then takes a one-off "Upload overflow" buffer (an allocation in a measured frame, O7), a permanent ring growth and a hitch.
/// 32 MiB of the default 128 MiB ring: Sponza and the 20K / 100K benches stay far below; at 1M only full instance-sized copies
/// (~80 B x 1.1M slots each) cross it, the structure buffers alone (~8 MB) do not.
inline constexpr u64 wholeUploadThresholdBytes(u64 ringCapacity) { return ringCapacity / 4; }

/// Sixth review refinement: a dirty-fraction promotion (a buffer copied whole because more than 1/8 of it is dirty) is steady
/// traffic when another promotion happened within this many syncs, else a one-off spike (SceneSyncStats::oneOffFull).  A
/// --dynamic-cpu P workload above the promotion fraction promotes on most syncs (measured at 1M: P = 25 on 3 syncs in 4, P = 100
/// on every sync): the frame ring grows for it once, in the warm-up, and no frame waits for the GPU.  60 syncs (about a second at
/// 60 Hz) leave a wide margin over such periods; a spike after a quiet second (a spawn burst) goes through the staging ring once.
inline constexpr u32 kSteadyPromotionSyncs = 60;

/// The route of one GpuSceneBuffers::stageFrame (WholeUploadReason bits, 0 = the frame ring): a forced full and a reallocation
/// always take the whole-mirror route; otherwise a sync with a one-off whole copy takes it when its frame-ring bytes plus the
/// bytes the frame already allocated in the ring exceed the threshold.  Steady traffic (oneOffFull false) always stays in the
/// frame ring, however large: a one-off dirty spike that recurs within kSteadyPromotionSyncs grows the ring (O7 shows it).
inline constexpr u32 wholeUploadReason(bool forced, bool reallocated, bool oneOffFull, u64 stageBytes, u64 ringFrameBytes,
                                       u64 ringCapacity) {
    const u32 reasons = (forced ? u32(WholeUploadForced) : 0u) | (reallocated ? u32(WholeUploadRealloc) : 0u);
    if (reasons != 0) return reasons;
    return oneOffFull && stageBytes + ringFrameBytes > wholeUploadThresholdBytes(ringCapacity) ? u32(WholeUploadThreshold) : 0u;
}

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
