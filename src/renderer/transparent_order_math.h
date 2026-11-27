#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 11 -- the back-to-front order of the transparent candidate list, compiled by C++ (renderer/transparent_list.cpp,
// the unit tests) and by MSL (shaders/meshlet_transparent.metal: the key; shaders/meshlet_transparent_order.metal: the sort,
// the prefix and the rewrite) from this single source, like cull_math.h.  Scalars only.
//
//   key     transparentOrderKey: w = cullWorldSphere(model, mesh bounding sphere) (renderer/cull_math.h), the view depth
//           d = ((m3 x + m7 y) + m11 z) + m15 with (m3, m7, m11, m15) = row 3 of the column-major viewProj (the clip w of the
//           reverse-Z infinite projection; the raster jitter changes rows 0 and 1 only), contraction and reassociation off;
//           key = ~ordered(d), ordered = the IEEE-754 bits mapped to a u32 that grows with d (-0 counts as +0, every NaN as
//           one quiet NaN).  Ascending (key, slot) = the farthest instance first, ties by scene-store slot (decision 02
//           answer 4).
//   sort    one threadgroup of TRANSPARENT_ORDER_THREADS threads, a bitonic network over TRANSPARENT_SORT_MAX entries in
//           threadgroup memory (the entries past the slot count are TRANSPARENT_ORDER_PAD, larger than any real entry).
//   limit   more than TRANSPARENT_SORT_MAX slots, or MESHLET_CULL_TRANSPARENT_UNSORTED: the list keeps slot order this frame;
//           above the limit GPUTransparentCounters::unsortedRegions = 1 (never silent).
//   words   MB_GROUP_SUMS gains one word after its five channels: [5g] = the transparent slot total (the scan writes it).
// ---------------------------------------------------------------------------

#include "renderer/cull_math.h"
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_TO_FN static inline __attribute__((unused))
#define PHOSPHOR_TO_DEV device
#define PHOSPHOR_TO_CONST constant
#define PHOSPHOR_TO_BITS(x) as_type<uint>(x)
#else
#include <bit>
#define PHOSPHOR_TO_FN [[nodiscard]] inline
#define PHOSPHOR_TO_DEV
#define PHOSPHOR_TO_CONST
#define PHOSPHOR_TO_BITS(x) std::bit_cast<u32>(x)
#endif

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_ORDER_THREADS = 1024;      // the sort and the prefix: one threadgroup
PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_ORDER_PAD     = 0xFFFFFFFFu; // key and slot of the padding entries of the sort

// RED STUBS: every body is inert until the green commit.
PHOSPHOR_TO_FN float transparentViewDepth(float, float, float, float, float, float, float) { return 0.0f; }

PHOSPHOR_TO_FN u32 transparentDepthKey(float) { return 0u; }

PHOSPHOR_TO_FN u32 transparentOrderKey(const PHOSPHOR_TO_DEV float*, const PHOSPHOR_TO_DEV float*, const PHOSPHOR_TO_CONST float*) {
    return 0u;
}

PHOSPHOR_TO_FN bool transparentOrderLess(u32, u32, u32, u32) { return false; }

PHOSPHOR_TO_FN u32 transparentBitonicFirst(u32, u32) { return 0u; }

PHOSPHOR_TO_FN bool transparentBitonicAscending(u32, u32) { return false; }

PHOSPHOR_TO_FN bool transparentOrderSwap(u32, u32, u32, u32, bool) { return false; }

PHOSPHOR_TO_FN bool transparentOrderOverLimit(u32) { return false; }

PHOSPHOR_TO_FN bool transparentOrderKeepsSlotOrder(u32, u32) { return false; }

PHOSPHOR_TO_FN u32 transparentSlotWeight(u32) { return 0u; }

PHOSPHOR_TO_FN u32 transparentSlotTotalIndex(u32) { return 0u; }

#ifndef __METAL_VERSION__
[[nodiscard]] inline u64 transparentGroupSumWords(u64) { return 0u; }
#endif

PHOSPHOR_STATIC_ASSERT(TRANSPARENT_ORDER_THREADS == MESHLET_SCAN_GROUP, "the order kernels run one candidate-kernel group");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_SORT_MAX == 2u * TRANSPARENT_ORDER_THREADS, "one compare-exchange per thread and step");

} // namespace phosphor

#undef PHOSPHOR_TO_FN
#undef PHOSPHOR_TO_DEV
#undef PHOSPHOR_TO_CONST
#undef PHOSPHOR_TO_BITS
