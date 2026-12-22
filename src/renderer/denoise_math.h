#pragma once
// Temporal denoiser rules compiled by both C++ (renderer/denoise_settings.cpp) and MSL (shaders/denoise.metal).
#include "renderer/gpu_types.h"
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif

namespace phosphor {

// History length after a frame of a moving view.  The blend weight never falls below baseAlpha, so a longer history
// would claim a weight it does not have once the view stops and averages by length.  ceil: 1 / 0.08 is a rounding tie
// that C++ and MSL could settle differently.
inline u32 denoiseHistoryLength(u32 frames, float baseAlpha) {
#ifdef __METAL_VERSION__
    using metal::ceil, metal::min;
#else
    using std::ceil, std::min;
#endif
    return u32(min(float(frames), ceil(1.0f / baseAlpha)));
}

} // namespace phosphor
