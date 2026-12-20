#pragma once

// F17 ticket 31 -- the sub-frame times of the accumulation reference inside the shutter interval (decisions D09, D15).
#include "renderer/post/post_prelude.h"

namespace phosphor {

POST_FN float shutterSampleOffset(u32 index, u32 count, float shutterFraction) {
    (void)index;
    (void)count;
    (void)shutterFraction;
    return 1.0f;
}

POST_FN float shutterStratumWidth(u32 count, float shutterFraction) {
    (void)count;
    (void)shutterFraction;
    return 1.0f;
}

} // namespace phosphor
