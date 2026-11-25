#pragma once

// ---------------------------------------------------------------------------
// F16.3 (ticket 32) -- the particle depth-order maths, compiled by C++ (renderer/particle_order_reference.cpp, the unit tests) and
// by MSL (shaders/particle_order.metal) from this single source, like particle_math.h.  Scalars only.
//
// The order contract (ticket 32), integer only after the depth is computed:
//   1  d = max(((rx x + ry y) + rz z) + rw, nearPlane) from GPUParticleParams::viewRow and nearPlane (three products and three sums
//      in a fixed order, contraction and reassociation off)
//   2  key = the IEEE-754 bits of d (monotonic for positive floats)
//   3  keyMin, keyMax over the alive particles; shift = the smallest s with (keyMax - keyMin) >> s < slices; slice = (key - keyMin) >> shift
//   4  output position = (particles with a larger slice) + (earlier particles with the same slice); larger slice = farther = first
// The slice count is always a parameter (GPUParticleParams::sortSlices, at most PARTICLE_SORT_SLICES), never a local constant.
//
// Positions are finite by ticket 30's step contract; NaN / inf depths are outside the order contract (C++ std::max(NaN, near) is NaN,
// the fast-math MSL max is unspecified).  No division, no library call but PHOSPHOR_MAX.
//
// RED STUB (ticket 32 step 1): the five functions return 0 until step 2.
// ---------------------------------------------------------------------------

#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

#ifdef __METAL_VERSION__
#define PARTICLE_ORDER_FN static __attribute__((unused))
#define PARTICLE_ORDER_DEV device
#define PARTICLE_ORDER_CONST constant
#define PARTICLE_ORDER_BITS(x) as_type<uint>(x)
#else
#include <bit>
#define PARTICLE_ORDER_FN inline
#define PARTICLE_ORDER_DEV
#define PARTICLE_ORDER_CONST
#define PARTICLE_ORDER_BITS(x) std::bit_cast<u32>(x)
#endif

namespace phosphor {

// --- Argument-table slots of the five order kernels -----------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 PO_PARAMS = 0; // GPUParticleParams (constant)
PHOSPHOR_GPU_CONSTANT u32 PO_POOL = 1;   // pool written by this frame's step
PHOSPHOR_GPU_CONSTANT u32 PO_STATE = 2;  // persistent words (PARTICLE_STATE_ALIVE)
PHOSPHOR_GPU_CONSTANT u32 PO_ORDER = 3;  // u32[capacity]: the draw order, pool indices
PHOSPHOR_GPU_CONSTANT u32 PO_KEYS = 4;   // u32[capacity]
PHOSPHOR_GPU_CONSTANT u32 PO_RANK = 5;   // u32[capacity]
PHOSPHOR_GPU_CONSTANT u32 PO_HIST = 6;   // u32[groupCount * PARTICLE_SORT_SLICES]
PHOSPHOR_GPU_CONSTANT u32 PO_HEADER = 7; // u32[PARTICLE_ORDER_HEADER_WORDS]
PHOSPHOR_GPU_CONSTANT u32 PO_BUFFER_BIND_COUNT = 8;

// --- Header words ---------------------------------------------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_ORDER_HEADER_MIN = 0;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_ORDER_HEADER_MAX = 1;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_ORDER_HEADER_BASE = 2; // slice base s at BASE + s
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_ORDER_HEADER_WORDS = PARTICLE_ORDER_HEADER_BASE + PARTICLE_SORT_SLICES;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_ORDER_NO_SLICE = 0xffffffffu;

PHOSPHOR_STATIC_ASSERT(PARTICLE_SORT_SLICES == PARTICLE_STEP_GROUP, "one histogram row of a group is one thread per slice in the scan");

/// Item 1: d = max(((rx x + ry y) + rz z) + rw, nearPlane), contraction and reassociation off.
PARTICLE_ORDER_FN float particleViewDepth(float, float, float, float, float, float, float, float) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

/// Item 2: the IEEE-754 bits of d (d >= nearPlane > 0: monotonic).
PARTICLE_ORDER_FN u32 particleDepthKey(float) {
    PHOSPHOR_FP_STRICT
    return 0u;
}

/// Item 3: the smallest s in [0, 31] with (keyMax - keyMin) >> s < slices; 0 when keyMax <= keyMin (no wrap-around);
/// slices in [2, 1024]; at most 32 iterations.
PARTICLE_ORDER_FN u32 particleSliceShift(u32, u32, u32) {
    PHOSPHOR_FP_STRICT
    return 0u;
}

/// Item 3: (key - keyMin) >> shift.
PARTICLE_ORDER_FN u32 particleSlice(u32, u32, u32) {
    PHOSPHOR_FP_STRICT
    return 0u;
}

/// Items 1-2 from the ONE view source (review m10): GPUParticleParams::viewRow and nearPlane of the step.
PARTICLE_ORDER_FN u32 particleOrderKey(const PARTICLE_ORDER_DEV GPUParticle&, const PARTICLE_ORDER_CONST GPUParticleParams&) {
    PHOSPHOR_FP_STRICT
    return 0u;
}

} // namespace phosphor

#undef PARTICLE_ORDER_FN
#undef PARTICLE_ORDER_DEV
#undef PARTICLE_ORDER_CONST
#undef PARTICLE_ORDER_BITS
