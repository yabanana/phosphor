#pragma once
// F16 closure (rule O7): which frame slots a linear capture records in.  Frame f records in slot f % slots (MetalContext::beginFrame), so the
// capture only ever needs a readback buffer in the slots of its frames: a single capture in the slots of its window, a sequence in the slots
// of the multiples of `every`.  LinearCapture::reserve (before the first frame) and LinearCapture::prepareFrame (the frames before the window)
// ask these functions, and tests/test_decal_probe.cpp compares them with an enumeration of the frames.  Header-only, portable.
#include "core/types.h"

namespace phosphor {

/// First frame of the single-capture window: `accumulate` N > 0 averages the N frames ENDING at `frame` (frames count from 0 and the options
/// validate N <= frame + 1); 0 captures `frame` alone.
[[nodiscard]] constexpr u64 captureWindowStart(u64 frame, u32 accumulate) { return accumulate > 0 ? frame + 1 - accumulate : frame; }

/// A frame of the window [captureWindowStart, frame] records in `slot` (of `slots` frame slots).
[[nodiscard]] constexpr bool captureWindowUsesSlot(u32 slot, u32 slots, u64 frame, u32 accumulate) {
    const u64 start = captureWindowStart(frame, accumulate), length = frame + 1 - start, n = slots;
    return length >= n || (slot + n - start % n) % n < length;
}

/// A frame f with f % every == 0 (every >= 1; 0 is read as 1) records in `slot`: slot == (k * every) % slots for some k, that is a multiple
/// of gcd(every, slots).  A sequence with `every` a multiple of the slot count only ever uses slot 0.
[[nodiscard]] constexpr bool captureSequenceUsesSlot(u32 slot, u32 slots, u32 every) {
    u32 a = every ? every : 1u, b = slots;
    while (b) {
        const u32 t = a % b;
        a = b;
        b = t;
    }
    return slot % a == 0;
}

} // namespace phosphor
