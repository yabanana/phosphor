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
};

/// "forced", "realloc", "forced+realloc" ("none" for 0): the reason of a scene.full_upload_frames entry.
inline std::string wholeUploadReasonName(u32 reasons) {
    static const struct { u32 bit; const char* name; } kNames[] = {
        {WholeUploadForced, "forced"}, {WholeUploadRealloc, "realloc"}};
    std::string name;
    for (const auto& n : kNames) {
        if (!(reasons & n.bit)) continue;
        if (!name.empty()) name += '+';
        name += n.name;
    }
    return name.empty() ? std::string("none") : name;
}

} // namespace phosphor
