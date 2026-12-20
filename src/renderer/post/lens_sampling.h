#pragma once
// F17 (ticket 21): aperture sample i of n and the thin-lens view matrix that keeps the focus plane fixed.
// C++ only (the samples are applied to the camera on the CPU), portable, header-only.
#include "core/types.h"
#include "renderer/post/post_prelude.h"
#include <cmath>

namespace phosphor {

// floor(2^32 / golden ratio): the multiplier of the second sequence coordinate.
inline constexpr u32 kLensSequenceMultiplier = 2654435769u;

// Sample `index` of `count` in the unit square: stratified in x, golden-ratio sequence in y.
inline post_f2 lensUnitSquareSample(u32 index, u32 count) {
    const float x = (float(index) + 0.5f) / float(count);
    const float y = float((index * kLensSequenceMultiplier) >> 8) / 16777216.0f;
    return post_f2{x, y};
}

// A point of the normalised aperture in image orientation (x right, y down), of length <= 1.  bladeCount 0 is a circle,
// else a regular polygon inscribed in the unit circle (domain 3..16, validated by ticket 04).
inline post_f2 lensApertureSample(u32 index, u32 count, u32 bladeCount, float bladeRotation) {
    const float pi = 3.14159265358979323846f;
    const post_f2 u = lensUnitSquareSample(index, count);
    const float r = std::sqrt(u.x);
    if (bladeCount == 0) {
        const float angle = 2.0f * pi * u.y;
        return post_f2{r * std::cos(angle), r * std::sin(angle)};
    }
    const float x = u.y * float(bladeCount);
    const float kf = std::floor(x);
    const float t = x - kf;
    const float a0 = bladeRotation + 2.0f * pi * kf / float(bladeCount);
    const float a1 = bladeRotation + 2.0f * pi * (kf + 1.0f) / float(bladeCount);
    const float vx = (1.0f - t) * std::cos(a0) + t * std::cos(a1);
    const float vy = (1.0f - t) * std::sin(a0) + t * std::sin(a1);
    return post_f2{r * vx, r * vy};
}

// Effective aperture radius (m): (f / 2N) * s / (s - f).  The second factor makes the pixel shift equal D06 exactly.
inline float lensEffectiveApertureRadius(float focalLength, float fNumber, float focusDistance) {
    return (focalLength / (2.0f * fNumber)) * focusDistance / (focusDistance - focalLength);
}

// Offset of the camera origin in view space (m): image y points down, view y up.
inline post_f2 lensOriginOffset(post_f2 apertureSample, float effectiveApertureRadius) {
    return post_f2{effectiveApertureRadius * apertureSample.x, -effectiveApertureRadius * apertureSample.y};
}

// View matrix (column-major, element (r, c) at c * 4 + r) of a camera moved by originOffset that still looks at the
// focus plane; rows 2 and 3 are unchanged.  `out` may not alias `view`.
inline void lensViewMatrix(float out[16], const float view[16], post_f2 originOffset, float focusDistance) {
    for (int c = 0; c < 4; ++c) {
        out[c * 4 + 0] = view[c * 4 + 0] - (originOffset.x / focusDistance) * view[c * 4 + 2] - originOffset.x * view[c * 4 + 3];
        out[c * 4 + 1] = view[c * 4 + 1] - (originOffset.y / focusDistance) * view[c * 4 + 2] - originOffset.y * view[c * 4 + 3];
        out[c * 4 + 2] = view[c * 4 + 2];
        out[c * 4 + 3] = view[c * 4 + 3];
    }
}

} // namespace phosphor
