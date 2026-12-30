#pragma once

// F17 ticket 31 -- the sub-frame times of the accumulation reference inside the shutter interval (decisions D09, D15).
#include "renderer/post/post_prelude.h"

namespace phosphor {

// Centre of stratum `index` when [-shutterFraction / 2, +shutterFraction / 2] is cut into `count` equal strata, as a
// fraction of the frame time from the frame time.  The integer numerator changes sign exactly when index -> count - 1 - index.
POST_FN float shutterSampleOffset(u32 index, u32 count, float shutterFraction) {
    if (count == 0u)
        return 0.0f;
    return shutterFraction * float(int(2u * index + 1u) - int(count)) / float(2u * count);
}

POST_FN float shutterStratumWidth(u32 count, float shutterFraction) {
    if (count == 0u)
        return 0.0f;
    return shutterFraction / float(count);
}

} // namespace phosphor
