#pragma once
// F16 ticket 09b: the ONE source of the blending-array row insertion (decisions 01 and 02).  Shared C++ / MSL, scalars only: the
// doctests (tests/test_oit_rows.cpp) run the functions that shaders/transparency_draw.metal compiles.  Contraction is
// off on both sides (PHOSPHOR_FP_STRICT).  A row is (premultiplied colour r, g, b; transmittance t; reverse-Z depth z), row
// 0 nearest; z = +0 is an empty row (colour 0, t 1).  Insertion front to back by z: a fragment whose z EQUALS a stored row's
// goes in front of it (decision 02 answer 1, R57); with the four rows occupied the two farthest of the five merge (colour
// near + t_near * far, transmittance t_near * t_far, the nearer depth).  F16 ticket 10: a merge whose carried row is not the
// empty row (a real overflow) sets the overflow mark, the sign bit of z3; the mark is sticky and every comparison reads |z|.
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_OIT_ROWS_FN static __attribute__((unused))
#else
#define PHOSPHOR_OIT_ROWS_FN [[nodiscard]] inline
#endif

namespace phosphor {

/// One blending row in float (the imageblock holds r, g, b, t as half, exact in float, and z as float).
struct OitRow {
    float r;
    float g;
    float b;
    float t;
    float z;
};

/// The four rows, row 0 nearest: named members, no array (decision 01).
struct OitRows {
    OitRow r0;
    OitRow r1;
    OitRow r2;
    OitRow r3;
};

/// The empty row: colour 0, transmittance 1, depth +0 (what transparency_clear_rows writes).
PHOSPHOR_OIT_ROWS_FN OitRow oitEmptyRow() {
    PHOSPHOR_FP_STRICT
    return OitRow{0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
}

/// Clamps a colour channel to the finite half range [-65504, 65504], written as explicit selects (as 09a's clamp): half(x) of
/// |x| >= 65520 is an infinity, and a nearer row with transmittance 0 would then give 0 * inf = NaN in the resolve and the merge.
/// F16 ticket 26c: ticket 26's raster-transport rows carry a signed colour, so the lower bound is clamped too; every finite
/// x >= -65504 (every unsigned row) returns what the upper clamp alone returned.  In C++ a NaN input compares false and so returns
/// 65504; the MSL build compiles the selects with fast math (nnan ninf), which defines them for finite inputs only.
PHOSPHOR_OIT_ROWS_FN float oitHalfRange(float x) {
    PHOSPHOR_FP_STRICT
    return x < 65504.0f ? (x > -65504.0f ? x : -65504.0f) : 65504.0f;
}

/// True when a fragment at depth z goes in front of a stored row at depth rowZ: nearer (reverse-Z: larger) or EQUAL (R57).
PHOSPHOR_OIT_ROWS_FN bool oitInFront(float z, float rowZ) {
    PHOSPHOR_FP_STRICT
    return z >= rowZ;
}

/// F16 ticket 10: a stored depth without the overflow mark, |z|.  Only z3 carries the mark (a negative depth: fragment
/// depths are > 0 under the reverse-Z infinite projection and the empty row is +0, so the sign bit is free); -0 stays -0.
PHOSPHOR_OIT_ROWS_FN float oitRowDepth(float z) {
    PHOSPHOR_FP_STRICT
    return z < 0.0f ? -z : z;
}

/// The farther row composited under the nearer one: colour near + t_near * far, transmittance t_near * t_far, the nearer
/// depth.
PHOSPHOR_OIT_ROWS_FN OitRow oitMergeRows(OitRow nearer, OitRow farther) {
    PHOSPHOR_FP_STRICT
    return OitRow{nearer.r + nearer.t * farther.r, nearer.g + nearer.t * farther.g, nearer.b + nearer.t * farther.b,
                  nearer.t * farther.t, nearer.z};
}

/// Inserts fragment f into the rows: an unrolled compare-and-shift over the four rows (at each row the nearer of the carried
/// row and the stored row stays, the other is carried on), then the carried row (the farthest of the five; the empty row
/// when a row was free) merges into row 3.
/// F16 ticket 10: the compare-and-shift and the merge read |z3|; a merge whose carried row is not the empty row
/// (carry.z != 0: the four rows were occupied, a real overflow) marks the pixel (z3 leaves negative).  Colours,
/// transmittances and |z| are those of the unmarked insertion, bit for bit.  f.z must be > 0: a marked pixel then stays
/// marked, because its four rows are occupied and every later fragment carries an occupied row again.
PHOSPHOR_OIT_ROWS_FN OitRows oitInsert(OitRows rows, OitRow f) {
    PHOSPHOR_FP_STRICT
    rows.r3.z = oitRowDepth(rows.r3.z);
    OitRows out = rows;
    OitRow carry = f;
    const bool in0 = oitInFront(carry.z, rows.r0.z);
    out.r0 = in0 ? carry : rows.r0;
    carry = in0 ? rows.r0 : carry;
    const bool in1 = oitInFront(carry.z, rows.r1.z);
    out.r1 = in1 ? carry : rows.r1;
    carry = in1 ? rows.r1 : carry;
    const bool in2 = oitInFront(carry.z, rows.r2.z);
    out.r2 = in2 ? carry : rows.r2;
    carry = in2 ? rows.r2 : carry;
    const bool in3 = oitInFront(carry.z, rows.r3.z);
    out.r3 = in3 ? carry : rows.r3;
    carry = in3 ? rows.r3 : carry;
    const bool overflow = carry.z != 0.0f;
    out.r3 = oitMergeRows(out.r3, carry);
    out.r3.z = overflow ? -out.r3.z : out.r3.z;
    return out;
}

} // namespace phosphor

#undef PHOSPHOR_OIT_ROWS_FN
