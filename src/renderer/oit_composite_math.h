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

/// F16 ticket 10: 1 when at least one fragment reached the pixel's rows.  The rows fill front to back, so any inserted
/// fragment leaves row 0 occupied: the reference's `count > 0` for any alpha (a test T < 1 would miss a fragment whose
/// half(1 - a) rounds to 1).
PHOSPHOR_OIT_FN u32 oitPixelCovered(float z0) {
    PHOSPHOR_FP_STRICT
    return oitRowOccupied(z0);
}

/// F16 ticket 10: 1 when the pixel carries the overflow mark (oitInsert of renderer/oit_rows.h left z3 negative; fragment
/// depths are > 0 and the empty row is +0).
PHOSPHOR_OIT_FN u32 oitPixelMarked(float z3) {
    PHOSPHOR_FP_STRICT
    return z3 < 0.0f ? 1u : 0u;
}

/// F16 ticket 10, `--oit-debug overflow`: 1 on a marked pixel, 0 elsewhere.  The resolve writes (v, 0, v, 0), so the
/// composite turns the HDR into the mask: (1, 0, 1) magenta on marked pixels, (0, 0, 0) on every other pixel of the region.
PHOSPHOR_OIT_FN float oitDebugOverflow(float z3) {
    PHOSPHOR_FP_STRICT
    return float(oitPixelMarked(z3));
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

/// F16 ticket 20a: the reactive mask of a pixel under blended coverage (decision 04, owner items B2 / B3).  `existing` is the incoming
/// mask, `t` the accumulated transmittance (prod T of the rows; 1 where no row was written and where only additive rows were), `limit`
/// GPUTransparencyParams::reactiveLimit.  MetalFX temporal (coverage false): max(existing, min(1 - t, limit)); MetalFX temporal
/// denoised (coverage true): 1 where 1 - t > 0, else existing.  Selects only (no max / min call): the same bits in C++ and MSL.
PHOSPHOR_OIT_FN float oitReactiveValue(float existing, float t, float limit, bool coverage) {
    PHOSPHOR_FP_STRICT
    const float covered = 1.0f - t;
    const float capped  = covered < limit ? covered : limit;
    const float raised  = coverage ? (covered > 0.0f ? 1.0f : 0.0f) : capped;
    return raised > existing ? raised : existing;
}

/// F16 ticket 26c: a resolved colour channel clamped to the finite half range [-65504, 65504] before the resolve's half conversion
/// (shaders/transparency.metal): four rows of up to 65504 in magnitude can sum beyond it, and ticket 26's raster-transport rows are
/// signed.  oitHalfRange's selects (renderer/oit_rows.h): a finite sum whose half was finite (|x| < 65520) converts to the same half.
PHOSPHOR_OIT_FN float oitResolveHalfRange(float x) {
    PHOSPHOR_FP_STRICT
    return x < 65504.0f ? (x > -65504.0f ? x : -65504.0f) : 65504.0f;
}

} // namespace phosphor

#undef PHOSPHOR_OIT_FN
