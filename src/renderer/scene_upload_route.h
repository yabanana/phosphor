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
    // Sixth review item 1: the sync's frame-ring bytes (records, full copies, motion parent queue, structure buffers:
    // SceneSyncStats::uploadBytes) plus what the frame already staged exceed wholeUploadThresholdBytes() -- e.g. a bucket relocation
    // inside the GPU's 1.5x slot slack (full instance / node / motion copies without a reallocation) or more than 1/8 of the slots
    // dirty, at 1M instances ~90 MB per full buffer.
    WholeUploadThreshold = 1u << 2,
};

/// The frame-ring budget of one frame's scene staging: a quarter of the ring.  The ring sizes itself for four frames' worth of
/// bytes (UploadRing::allocate grows to max(2 x capacity, 4 x the overflowing frame's bytes)) with three frames in flight
/// (METAL_FRAMES_IN_FLIGHT): a frame staging more than a quarter can find no room while the other in-flight frames hold theirs,
/// and then takes a one-off "Upload overflow" buffer (an allocation in a measured frame, O7), a permanent ring growth and a hitch.
/// 32 MiB of the default 128 MiB ring: Sponza and the 20K / 100K benches stay far below; at 1M only full instance-sized copies
/// (~80 B x 1.1M slots each) cross it, the structure buffers alone (~8 MB) do not.
inline constexpr u64 wholeUploadThresholdBytes(u64 ringCapacity) { return ringCapacity / 4; }

/// The route of one GpuSceneBuffers::stageFrame (WholeUploadReason bits, 0 = the frame ring): a forced full and a reallocation
/// always take the whole-mirror route; otherwise it is taken when this sync's frame-ring bytes plus the bytes the frame already
/// allocated in the ring exceed the threshold.
inline constexpr u32 wholeUploadReason(bool forced, bool reallocated, u64 stageBytes, u64 ringFrameBytes, u64 ringCapacity) {
    const u32 reasons = (forced ? u32(WholeUploadForced) : 0u) | (reallocated ? u32(WholeUploadRealloc) : 0u);
    if (reasons != 0) return reasons;
    return stageBytes + ringFrameBytes > wholeUploadThresholdBytes(ringCapacity) ? u32(WholeUploadThreshold) : 0u;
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
