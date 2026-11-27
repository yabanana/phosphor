#pragma once
// F16 ticket 09a: the ONE source of the Transparency resolve and composite arithmetic.  Shared C++ / MSL (scalars only): the C++
// doctests (tests/test_transparency_pass.cpp) run the same functions that shaders/transparency.metal compiles.  Contraction is off on
// both sides (PHOSPHOR_FP_STRICT), so a fused multiply-add never changes a result.  Decision 02: a row with depth +0 is empty (its
// colour is the identity (0, 0, 0, 1)); the sign bit of z3 is ticket 10's overflow mark.  Ticket 09b's row insertion may join this file.
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_OIT_FN static __attribute__((unused))
#else
#define PHOSPHOR_OIT_FN [[nodiscard]] inline
#endif

namespace phosphor {

/// GPUTransparencyParams::debugMode of `--oit-debug rows` (static_cast<u32>(OitDebug::Rows)); ticket 10 adds overflow = 2.
PHOSPHOR_GPU_CONSTANT u32 OIT_DEBUG_ROWS = 1;
/// F16 ticket 10: GPUTransparencyParams::debugMode of `--oit-debug overflow` (static_cast<u32>(OitDebug::Overflow)).
PHOSPHOR_GPU_CONSTANT u32 OIT_DEBUG_OVERFLOW = 2;
/// F16 ticket 10: the words of the blending-array counters (TF_COUNTERS, device atomic_uint[OIT_COUNTER_WORDS]): covered
/// pixels, overflow pixels, two reserved words.
PHOSPHOR_GPU_CONSTANT u32 OIT_COUNTER_COVERED  = 0;
PHOSPHOR_GPU_CONSTANT u32 OIT_COUNTER_OVERFLOW = 1;
PHOSPHOR_GPU_CONSTANT u32 OIT_COUNTER_WORDS    = 4;

/// The resolve's running sums, front to back: premultiplied colour (r, g, b) and transmittance t.
struct OitAccum {
    float r;
    float g;
    float b;
    float t;
};

PHOSPHOR_OIT_FN OitAccum oitResolveBegin() {
    PHOSPHOR_FP_STRICT
    return OitAccum{0.0f, 0.0f, 0.0f, 1.0f};
}

/// One row, front to back: C += T * c.rgb, then T *= c.a.
PHOSPHOR_OIT_FN OitAccum oitResolveStep(OitAccum a, float r, float g, float b, float transmittance) {
    PHOSPHOR_FP_STRICT
    return OitAccum{a.r + a.t * r, a.g + a.t * g, a.b + a.t * b, a.t * transmittance};
}

/// 1 when the row holds a fragment (its depth is not zero; -0 counts as empty).
PHOSPHOR_OIT_FN u32 oitRowOccupied(float z) {
    PHOSPHOR_FP_STRICT
    return z != 0.0f ? 1u : 0u;
}

/// `--oit-debug rows`: n / 4 with n the occupied rows.
PHOSPHOR_OIT_FN float oitDebugRows(float z0, float z1, float z2, float z3) {
    PHOSPHOR_FP_STRICT
    return float(oitRowOccupied(z0) + oitRowOccupied(z1) + oitRowOccupied(z2) + oitRowOccupied(z3)) * 0.25f;
}

/// F16 ticket 10 (inert stubs of the red commit).
PHOSPHOR_OIT_FN u32 oitPixelCovered(float) {
    return 0u;
}

PHOSPHOR_OIT_FN u32 oitPixelMarked(float) {
    return 0u;
}

PHOSPHOR_OIT_FN float oitDebugOverflow(float) {
    return 0.0f;
}

/// True for an accumulation pixel no fragment touched (C == 0, T == 1): the composite does not write it.
PHOSPHOR_OIT_FN bool oitCompositeIdentity(float r, float g, float b, float t) {
    PHOSPHOR_FP_STRICT
    return t == 1.0f && r == 0.0f && g == 0.0f && b == 0.0f;
}

/// One channel of a covered pixel: max(in * T + C, 0) written as a select (+0 for a result <= 0).
PHOSPHOR_OIT_FN float oitCompositeChannel(float in, float t, float c) {
    PHOSPHOR_FP_STRICT
    const float v = in * t + c;
    return v > 0.0f ? v : 0.0f;
}

} // namespace phosphor

#undef PHOSPHOR_OIT_FN
