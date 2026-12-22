#pragma once
// Denoiser weights and temporal rule, compiled by both C++ (renderer/denoise_settings.cpp) and MSL (shaders/denoise.metal).
#include "renderer/gpu_types.h"
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif

namespace phosphor {

#ifdef __METAL_VERSION__
namespace denoise_std = metal;
#define PHOSPHOR_DENOISE_PARAMS constant const GPUDenoiseParams&
#else
namespace denoise_std = std;
#define PHOSPHOR_DENOISE_PARAMS const GPUDenoiseParams&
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

struct DenoiseTemporalStep {
    u32 frames;                // accumulated frames, this one included
    u32 length;                // history length to store
    float alpha, momentsAlpha; // blend weights of this frame
};

// reusedLength is 0 when no history is reused; spp counts the samples behind this frame.  exactHistory: the history
// is the same refracted point, with no reprojection error to outrun, so it integrates over the whole history cap.
inline DenoiseTemporalStep denoiseTemporalStep(PHOSPHOR_DENOISE_PARAMS p, u32 reusedLength, u32 spp,
                                               bool exactHistory) {
    const bool still = (p.flags & DENOISE_STATIONARY) != 0;
    const float baseAlpha =
        exactHistory ? denoise_std::min(p.temporalAlpha, 1.0f / float(p.maxHistory))
                     : ((p.flags & DENOISE_SOFT_CHANGE) ? 2 * p.temporalAlpha : p.temporalAlpha);
    DenoiseTemporalStep s;
    s.frames = reusedLength ? denoise_std::min(reusedLength, p.maxHistory - 1u) + 1u : 1u;
    // Stationary: a running mean weighted by the samples behind each frame, so the length counts samples; a cap below
    // the per-frame count makes the current frame replace the history.  Moving: the blend weight never falls below
    // baseAlpha, so a longer history would claim a weight it does not have once the view stops and averages by length.
    // ceil: 1 / 0.08 is a rounding tie that C++ and MSL could settle differently.
    s.length = still ? denoise_std::min(reusedLength + spp, p.maxHistory)
                     : u32(denoise_std::min(float(s.frames), denoise_std::ceil(1.0f / baseAlpha)));
    s.alpha = 1;
    s.momentsAlpha = 1;
    if (reusedLength) {
        s.alpha = still ? denoise_std::min(1.0f, float(spp) / float(s.length))
                        : denoise_std::max(baseAlpha, 1.0f / float(s.frames));
        s.momentsAlpha = denoise_std::max(p.momentsAlpha, 1.0f / float(s.frames));
    }
    return s;
}

} // namespace phosphor
