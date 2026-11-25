#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 23 -- the maths of the opaque colour pyramid, shared by C++ (renderer/opaque_pyramid_rules.h, the doctests) and MSL
// (shaders/opaque_pyramid.metal).  Scalars only, no glm.
//
//   levels         opaquePyramidLevels(w, h) = floor(log2(max(w, h))) + 1 (0 when both are 0)
//   level size     opaquePyramidLevelSize(size0, l) = max(size0 >> l, 1)  (Metal's rule, as hizLevelSize in meshlet_cull_math.h)
//   reduce         texel (x, y) of level l >= 1 = sum over r, c in -1..2 of w[r + 1] w[c + 1] * src(clamp(2x + c, 0, sw - 1),
//                  clamp(2y + r, 0, sh - 1)) read from level l - 1, w = {1, 3, 3, 1} / 8, rows summed first (the tap index t = c + 1
//                  of opaquePyramidTap / opaquePyramidWeight); with OPAQUE_PYRAMID_CORRUPT_BOX the 2x2 box {0, 1, 1, 0} / 2
//   level 0        opaquePyramidLevel0(v, bits(v)) = min(max(v, 0), kOpaquePyramidMaxValue), non-finite -> 0.  The non-finite test
//                  is an integer test on the bit pattern: the shader library is built in fast math, where isfinite / isnan may be
//                  folded away.  The sign of a zero result is not specified (the PYR-1 metric treats +0 and -0 as equal).
//
// No fp-contract pragma: nothing here must match bit for bit (levels >= 1 are judged with a relative tolerance, level 0 is a clamp and
// a conversion).  The weights are a function, never a program-scope array (shader validation corrupts constant arrays).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_PYR_FN static __attribute__((unused))
#define PHOSPHOR_PYR_MIN(a, b) metal::min(a, b)
#define PHOSPHOR_PYR_MAX(a, b) metal::max(a, b)
#else
#include <algorithm>
#define PHOSPHOR_PYR_FN inline
#define PHOSPHOR_PYR_MIN(a, b) std::min(a, b)
#define PHOSPHOR_PYR_MAX(a, b) std::max(a, b)
#endif

namespace phosphor {

/// The largest finite half value: level 0 clamps to it, so the half conversion of the texture write never produces an infinity.
PHOSPHOR_GPU_CONSTANT float kOpaquePyramidMaxValue = 65504.0f;
/// Threadgroup edge of both kernels (16x16).
PHOSPHOR_GPU_CONSTANT u32 kOpaquePyramidGroup = 16;

/// floor(log2(max(width, height))) + 1; 0 when both are 0.  The loop is bounded by the 32 bits of its operand.
PHOSPHOR_PYR_FN u32 opaquePyramidLevels(u32 width, u32 height) {
    u32 m      = PHOSPHOR_PYR_MAX(width, height);
    u32 levels = 0u;
    for (u32 i = 0u; i < 32u; ++i) {
        if (m == 0u) break;
        ++levels;
        m >>= 1;
    }
    return levels;
}

/// Size of level `level` of a chain whose level 0 has `size0` texels: max(size0 >> level, 1); a level of 32 or more is 1 (the shift
/// would be undefined).
PHOSPHOR_PYR_FN u32 opaquePyramidLevelSize(u32 size0, u32 level) { return level >= 32u ? 1u : PHOSPHOR_PYR_MAX(size0 >> level, 1u); }

/// Weight of tap 0..3: {1, 3, 3, 1} / 8, or the 2x2 box {0, 1, 1, 0} / 2 under OPAQUE_PYRAMID_CORRUPT_BOX.
PHOSPHOR_PYR_FN float opaquePyramidWeight(u32 tap, u32 corrupt) {
    if (corrupt == OPAQUE_PYRAMID_CORRUPT_BOX) return (tap == 1u || tap == 2u) ? 0.5f : 0.0f;
    return (tap == 0u || tap == 3u) ? 0.125f : 0.375f;
}

/// Source coordinate of tap 0..3 of destination texel `dst` in a source of `srcSize` texels: clamp(2 dst + tap - 1, 0, srcSize - 1)
/// without signed arithmetic.
PHOSPHOR_PYR_FN u32 opaquePyramidTap(u32 dst, u32 tap, u32 srcSize) {
    const u32 s = 2u * dst + tap;
    return s == 0u ? 0u : PHOSPHOR_PYR_MIN(s - 1u, srcSize - 1u);
}

/// The bit pattern of a float32 is an infinity or a NaN (all exponent bits set).
PHOSPHOR_PYR_FN bool opaquePyramidNonFinite(u32 bits) { return (bits & 0x7f800000u) == 0x7f800000u; }

/// Level 0 of the chain: `value` clamped to [0, kOpaquePyramidMaxValue], 0 when `bits` (the bit pattern of `value`) is non-finite.
PHOSPHOR_PYR_FN float opaquePyramidLevel0(float value, u32 bits) {
    return opaquePyramidNonFinite(bits) ? 0.0f : PHOSPHOR_PYR_MIN(PHOSPHOR_PYR_MAX(value, 0.0f), kOpaquePyramidMaxValue);
}

} // namespace phosphor

#undef PHOSPHOR_PYR_FN
#undef PHOSPHOR_PYR_MIN
#undef PHOSPHOR_PYR_MAX
