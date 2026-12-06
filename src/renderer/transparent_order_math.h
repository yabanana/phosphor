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
//   ICB     F16 closure (OIT-5 on the indexed overflow path): transparent_order_write also rewrites the frame slot's transparent
//           order ICB, commands i < transparentOrderCommands every frame (review R1: a CPU bound of the ordered pairs, not every
//           scene-store slot): on an overflow frame command i draws the instance of ordered pair i (its whole mesh, one instance,
//           base instance = its slot) when the cap admitted it, every other command is reset.  The Transparency pass executes
//           those commands in index order in place of the F5 ICB (class, bucket, slot), so an overflow frame submits the
//           transparent instances in the list's order: back to front, or slot order where the list keeps it (above the limit,
//           `unsorted`).  Pairs beyond the commands (transparentOrderShort) never truncate: every command is reset and the F5 ICB
//           executed after the order ICB draws the admitted instances through MB_T_FALLBACK_ADMITTED.  The slots below are read
//           by that kernel only; they live here, not in meshlet_layout.h, so no base shader's include changes.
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

// F16 closure (OIT-5 on the indexed overflow path): the transparent order ICB's slots of transparent_order_write, after the
// MB_T_BIND_COUNT slots of ticket 02; the transparent kernels' argument table is created with MB_T_ORDER_BIND_COUNT.
PHOSPHOR_GPU_CONSTANT u32 MB_T_ORDER_ICB        = 21; // container of the frame slot's transparent order ICB (one resource ID)
PHOSPHOR_GPU_CONSTANT u32 MB_T_INDICES          = 22; // u32[]: the scene index buffer (the commands' index data)
// F16 closure (OIT5, review R1): u32[slotCapacity] by scene-store slot, the admission words of the guard's fallback (the F5 ICB drawn
// after the order ICB reads them as TF_INDEXED_ADMITTED): the cap's words when the order ICB is short this frame, else 0.
PHOSPHOR_GPU_CONSTANT u32 MB_T_FALLBACK_ADMITTED = 23;
PHOSPHOR_GPU_CONSTANT u32 MB_T_ORDER_BIND_COUNT = 24;

/// The view depth of a world point from row 3 of the column-major viewProj: ((m3 x + m7 y) + m11 z) + m15.
PHOSPHOR_TO_FN float transparentViewDepth(float m3, float m7, float m11, float m15, float x, float y, float z) {
    PHOSPHOR_FP_STRICT
    return ((m3 * x + m7 * y) + m11 * z) + m15;
}

/// ~ordered(d): ordered = the IEEE-754 bits of d mapped to a u32 that grows with d (negative values reversed below the
/// positive ones, -0 counted as +0, every NaN as the quiet NaN 0x7FC00000: integer tests, identical on the CPU and the GPU
/// whatever the fast-math mode); inverted, so the farthest depth has the smallest key.
PHOSPHOR_TO_FN u32 transparentDepthKey(float d) {
    const u32 raw     = PHOSPHOR_TO_BITS(d);
    const u32 zeroed  = raw == 0x80000000u ? 0u : raw;
    const u32 bits    = (zeroed & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : zeroed;
    const u32 ordered = (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
    return ~ordered;
}

/// The order key of one instance: its world bounding-sphere centre (cullWorldSphere, the instance cull's sphere) at the view
/// depth of row 3 of `viewProj` (16 floats, column-major).
PHOSPHOR_TO_FN u32 transparentOrderKey(const PHOSPHOR_TO_DEV float* model, const PHOSPHOR_TO_DEV float* sphere,
                                       const PHOSPHOR_TO_CONST float* viewProj) {
    PHOSPHOR_FP_STRICT
    const GPUWorldSphere w = cullWorldSphere(model, sphere);
    return transparentDepthKey(transparentViewDepth(viewProj[3], viewProj[7], viewProj[11], viewProj[15], w.x, w.y, w.z));
}

/// (keyA, slotA) before (keyB, slotB): the smaller key, then the smaller slot.
PHOSPHOR_TO_FN bool transparentOrderLess(u32 keyA, u32 slotA, u32 keyB, u32 slotB) {
    return keyA < keyB || (keyA == keyB && slotA < slotB);
}

/// Bitonic step (k, j), thread `t` of the group: the first index of its pair (the partner is first + j); j and k are powers
/// of two, j < k.  (`thread` is an MSL address-space keyword: never a parameter name here.)
PHOSPHOR_TO_FN u32 transparentBitonicFirst(u32 t, u32 j) { return ((t & ~(j - 1u)) << 1u) | (t & (j - 1u)); }

/// The pair at `first` of step k sorts ascending (else descending).
PHOSPHOR_TO_FN bool transparentBitonicAscending(u32 first, u32 k) { return (first & k) == 0u; }

/// The compare-exchange of a pair: true when the two entries swap.
PHOSPHOR_TO_FN bool transparentOrderSwap(u32 keyA, u32 slotA, u32 keyB, u32 slotB, bool ascending) {
    return ascending ? transparentOrderLess(keyB, slotB, keyA, slotA) : transparentOrderLess(keyA, slotA, keyB, slotB);
}

/// More transparent slots than the sort orders: the frame keeps slot order and reports unsortedRegions = 1.
PHOSPHOR_TO_FN bool transparentOrderOverLimit(u32 slots) { return slots > TRANSPARENT_SORT_MAX; }

/// The list keeps slot order this frame: over the limit, or the `unsorted` control (MESHLET_CULL_TRANSPARENT_UNSORTED).
PHOSPHOR_TO_FN bool transparentOrderKeepsSlotOrder(u32 slots, u32 cullFlags) {
    return transparentOrderOverLimit(slots) || (cullFlags & MESHLET_CULL_TRANSPARENT_UNSORTED) != 0u;
}

/// Meshlets a transparent slot writes (the candidate kernels' cap, shaders/meshlet_transparent.metal splitWeight).
PHOSPHOR_TO_FN u32 transparentSlotWeight(u32 meshletCount) {
    return meshletCount < MESHLET_MAX_PER_MESH ? meshletCount : MESHLET_MAX_PER_MESH;
}

/// MB_GROUP_SUMS word of the transparent slot total: right after the five channels of `groupCount` slot groups.
PHOSPHOR_TO_FN u32 transparentSlotTotalIndex(u32 groupCount) { return groupCount * TRANSPARENT_GROUP_SUM_CHANNELS; }

/// F16 closure (OIT5, review R1): the frame's `pairs` exceed the order ICB's `commands` (GPUMeshletCullParams::
/// transparentOrderCommands, the CPU bound renderer/transparent_list.h transparentOrderBound): the bound is broken (or the ocount
/// control forced one command).  The list is never truncated: no command draws, the fallback admission words hand the frame's
/// admitted instances to the F5 ICB the Transparency pass executes after the order ICB (13b's order, complete), and
/// GPUTransparentCounters::orderShortfall counts the excess (the self-check and the host report it).
PHOSPHOR_TO_FN bool transparentOrderShort(u32 pairs, u32 commands) { return pairs > commands; }
PHOSPHOR_TO_FN u32 transparentOrderShortfall(u32 pairs, u32 commands) { return pairs > commands ? pairs - commands : 0u; }

/// F16 closure (OIT-5 on the indexed overflow path): command `entry` (< `commands`) of the transparent order ICB draws ordered pair
/// `entry` (the instance of its slot) iff the frame overflowed (`gate` nonzero: the meshlet lists were not written and the
/// Transparency pass draws indexed), the entry is one of the `pairs` ordered pairs, the order ICB holds them all (review R1:
/// !transparentOrderShort) and the cap admitted its slot (`admitted`: its MB_T_ADMITTED word); otherwise the command is reset
/// (normal frames execute empty commands).
PHOSPHOR_TO_FN bool transparentOrderCommandDraws(u32 gate, u32 entry, u32 pairs, u32 admitted, u32 commands) {
    return gate != 0u && entry < pairs && !transparentOrderShort(pairs, commands) && admitted != 0u;
}

/// F16 closure (OIT5, review R1): the fallback admission word of a scene-store slot (MB_T_FALLBACK_ADMITTED) -- its cap admission word
/// when the order ICB is short this frame, else 0 (every instance of the fallback's F5 ICB lands outside the clip volume).
PHOSPHOR_TO_FN u32 transparentOrderFallbackAdmission(u32 pairs, u32 commands, u32 admitted) {
    return transparentOrderShort(pairs, commands) ? admitted : 0u;
}

#ifndef __METAL_VERSION__
/// Words of the transparent MB_GROUP_SUMS buffer for `groups` slot groups: the five channels and the slot total.
[[nodiscard]] inline u64 transparentGroupSumWords(u64 groups) { return groups * TRANSPARENT_GROUP_SUM_CHANNELS + 1u; }
#endif

PHOSPHOR_STATIC_ASSERT(TRANSPARENT_ORDER_THREADS == MESHLET_SCAN_GROUP, "the order kernels run one candidate-kernel group");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_SORT_MAX == 2u * TRANSPARENT_ORDER_THREADS, "one compare-exchange per thread and step");
PHOSPHOR_STATIC_ASSERT(MB_T_ORDER_ICB == MB_T_BIND_COUNT && MB_T_INDICES == MB_T_ORDER_ICB + 1u &&
                           MB_T_FALLBACK_ADMITTED == MB_T_INDICES + 1u && MB_T_ORDER_BIND_COUNT == MB_T_FALLBACK_ADMITTED + 1u,
                       "the order ICB's slots follow ticket 02's transparent slots");

} // namespace phosphor

#undef PHOSPHOR_TO_FN
#undef PHOSPHOR_TO_DEV
#undef PHOSPHOR_TO_CONST
#undef PHOSPHOR_TO_BITS
