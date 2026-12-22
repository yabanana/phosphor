#pragma once
// Temporal denoiser rules compiled by both C++ (renderer/denoise_settings.cpp) and MSL (shaders/denoise.metal).
#include "renderer/gpu_types.h"
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif

namespace phosphor {

#ifdef __METAL_VERSION__
namespace denoise_std = metal;
#else
namespace denoise_std = std;
#endif

// Edge-stopping weight of two guide axes, from the cosine between them.
inline float denoiseNormalWeight(float cosine, float phi) {
    return denoise_std::pow(denoise_std::max(0.0f, cosine), phi);
}

// Depth difference relative to the farther receiver; the tolerance grows with the filter stride.
inline float denoiseDepthWeight(float a, float b, float threshold, u32 step) {
    return denoise_std::exp(-denoise_std::abs(a - b) /
                            denoise_std::max(1e-6f, threshold * denoise_std::max(a, b) * float(step)));
}

// Luminance difference in standard deviations of the signal.
inline float denoiseLuminanceWeight(float a, float b, float variance, float phi, float varianceFloor) {
    return denoise_std::exp(-denoise_std::abs(a - b) /
                            (phi * denoise_std::sqrt(denoise_std::max(variance, varianceFloor)) + 1e-6f));
}

// Specular only: roughness difference, times the lobe bound.  Reflection axes further apart than the GGX lobe
// (angle ~ alpha) see different reflected images.
inline float denoiseRoughnessWeight(float cosine, float a, float b, float boundRoughness, float threshold) {
    const float alpha = denoise_std::max(boundRoughness * boundRoughness, 0.002f);
    return denoise_std::exp(-denoise_std::abs(a - b) / denoise_std::max(threshold, 1e-6f)) *
           denoise_std::exp(-denoise_std::max(0.0f, 1.0f - cosine) / (alpha * alpha));
}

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
