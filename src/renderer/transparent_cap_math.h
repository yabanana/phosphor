#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 12 -- the counted 4 M triangle cap of the Transparency pass (decision 03), compiled by C++ (renderer/transparent_list.cpp,
// the unit tests) and by MSL (shaders/meshlet_transparent_order.metal: transparent_order_prefix) from this single source.  Integers only.
//
//   budget   transparentTriangleBudget(particleCapacity) = TRANSPARENT_TRIANGLE_CAP - PARTICLE_TRIANGLES_PER_PARTICLE x capacity, 0 when
//            the reservation reaches the cap (directive R12: the particle pool reserves 2 triangles per particle of its capacity).
//   count    an entry's triangles: its mesh's GPUMeshInfo::indexCount / 3 (whole meshes, before meshlet culling).
//   suffix   the inclusive sum of the triangles from an entry to the END of the list in submission order (the end is the nearest
//            instance after ticket 11's sort), saturated at TRANSPARENT_TRIANGLE_SUM_MAX; an entry is admitted iff its suffix <=
//            the budget.  The suffix grows towards the front, so the admitted entries are a contiguous tail and the farthest are
//            the ones skipped.  The budget never exceeds TRANSPARENT_TRIANGLE_CAP < TRANSPARENT_TRIANGLE_SUM_MAX, so a saturated
//            sum is never admitted.
//   capped   the triangles of the skipped entries: total - drawn, TRANSPARENT_TRIANGLE_SUM_MAX when the total saturated.
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_CAP_FN static inline __attribute__((unused))
#else
#define PHOSPHOR_CAP_FN [[nodiscard]] inline
#endif

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_TRIANGLE_SUM_MAX = 0xFFFFFFFFu; // the saturation value of the triangle sums

/// The per-pass budget of the surface instances: the cap minus the static particle reservation, 0 when the reservation reaches it.
PHOSPHOR_CAP_FN u32 transparentTriangleBudget(u32 particleCapacity) {
    return particleCapacity >= TRANSPARENT_TRIANGLE_CAP / PARTICLE_TRIANGLES_PER_PARTICLE
               ? 0u
               : TRANSPARENT_TRIANGLE_CAP - PARTICLE_TRIANGLES_PER_PARTICLE * particleCapacity;
}

/// The triangles an entry of the transparent list counts: its whole mesh (GPUMeshInfo::indexCount / 3).
PHOSPHOR_CAP_FN u32 transparentMeshTriangles(u32 indexCount) { return indexCount / 3u; }

/// a + b saturated at TRANSPARENT_TRIANGLE_SUM_MAX (never a wrapped sum: the cap test needs the order).
PHOSPHOR_CAP_FN u32 transparentTriangleAdd(u32 a, u32 b) {
    return a > TRANSPARENT_TRIANGLE_SUM_MAX - b ? TRANSPARENT_TRIANGLE_SUM_MAX : a + b;
}

/// An entry whose suffix (its triangles plus every later entry's) fits the budget is drawn.
PHOSPHOR_CAP_FN bool transparentTriangleAdmitted(u32 suffix, u32 budget) { return suffix <= budget; }

/// The triangles of the skipped entries from the saturated total and the admitted triangles.
PHOSPHOR_CAP_FN u32 transparentTrianglesCapped(u32 total, u32 drawn) {
    return total == TRANSPARENT_TRIANGLE_SUM_MAX ? TRANSPARENT_TRIANGLE_SUM_MAX : total - drawn;
}

PHOSPHOR_STATIC_ASSERT(TRANSPARENT_TRIANGLE_CAP < TRANSPARENT_TRIANGLE_SUM_MAX, "a saturated sum is never admitted");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_TRIANGLE_CAP % PARTICLE_TRIANGLES_PER_PARTICLE == 0u, "the reservation bound is exact");

} // namespace phosphor

#undef PHOSPHOR_CAP_FN
