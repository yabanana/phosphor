#pragma once
// F17 (ticket 21): aperture sample i of n and the thin-lens view matrix that keeps the focus plane fixed.
// C++ only (the samples are applied to the camera on the CPU), portable, header-only.
#include "core/types.h"
#include "renderer/post/post_prelude.h"
#include <cmath>

namespace phosphor {

// floor(2^32 / golden ratio): the multiplier of the second sequence coordinate.
inline constexpr u32 kLensSequenceMultiplier = 2654435769u;

inline post_f2 lensUnitSquareSample(u32 index, u32 count) {
    (void)index;
    (void)count;
    return post_f2{0.0f, 0.0f};
}

inline post_f2 lensApertureSample(u32 index, u32 count, u32 bladeCount, float bladeRotation) {
    (void)index;
    (void)count;
    (void)bladeCount;
    (void)bladeRotation;
    return post_f2{0.0f, 0.0f};
}

inline float lensEffectiveApertureRadius(float focalLength, float fNumber, float focusDistance) {
    (void)focalLength;
    (void)fNumber;
    (void)focusDistance;
    return 0.0f;
}

inline post_f2 lensOriginOffset(post_f2 apertureSample, float effectiveApertureRadius) {
    (void)apertureSample;
    (void)effectiveApertureRadius;
    return post_f2{0.0f, 0.0f};
}

inline void lensViewMatrix(float out[16], const float view[16], post_f2 originOffset, float focusDistance) {
    (void)originOffset;
    (void)focusDistance;
    for (int i = 0; i < 16; ++i)
        out[i] = view[i];
}

} // namespace phosphor
