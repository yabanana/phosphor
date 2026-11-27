// F16 ticket 11 -- back-to-front order of the transparent candidate list: three kernels that run in the "Meshlet candidates"
// pass right after shaders/meshlet_transparent.metal's three, only on a frame whose transparent list is enabled.
//
// Requested with function constant 28 (TRANSPARENCY) = TRANSPARENT_LIST_BITS, as the three candidate kernels, only for a
// scene that declares or holds a blended material; a scene without one never requests them.
//
//   transparent_order_sort    ONE group of TRANSPARENT_ORDER_THREADS threads: the n (key, slot) pairs that the write
//                             kernel compacted in slot order (n = MB_GROUP_SUMS word [5g]) sorted ascending by a bitonic
//                             network over TRANSPARENT_SORT_MAX entries in threadgroup memory (16 KiB); above the limit
//                             or with MESHLET_CULL_TRANSPARENT_UNSORTED the pairs keep slot order; above the limit
//                             GPUTransparentCounters::unsortedRegions = 1.
//   transparent_order_prefix  ONE group: the exclusive prefix of the meshlet counts of the n slots in pair order (chunks of
//                             1024 with a running carry, the scanSingles pattern).
//   transparent_order_write   one thread per pair: the slot's meshlets at the transparent list's position = its prefix
//                             (the same entries as the slot-order list, permuted), skipped on an overflow frame.
//
// Rules: renderer/transparent_order_math.h, the same code the CPU reference runs.  Dispatch rules: sort (1, 1024), prefix
// (1, 1024), write (groupCount, 1024), each after a Dispatch -> Dispatch barrier.  Every loop has a hard bound: the network
// log2(TRANSPARENT_SORT_MAX) x log2(TRANSPARENT_SORT_MAX) steps, the loads two per thread, the prefix ceil(slotCount /
// 1024) chunks, a slot's meshlets MESHLET_MAX_PER_MESH.
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_order_math.h"
#include "pipeline/forward_variants.generated.metal.h" // kTransparency (function constant 28)
using namespace metal;
using namespace phosphor;
static_assert(MB_PARAMS == 0 && MB_INSTANCES == 1 && MB_MESHES == 2 && MB_GROUP_SUMS == 5 && MB_GATE == 9 &&
                  MB_T_CANDIDATES == 16 && MB_T_COUNTERS == 17 && MB_T_ORDER == 18 && MB_T_PREFIX == 19,
              "slots (attribute slots are literals)");
static_assert(TRANSPARENT_ORDER_THREADS == 1024 && TRANSPARENT_SORT_MAX == 2048, "kernels written for these sizes");

// The slot count of the pairs: the scan's total, never above the slot count of the frame.
static uint orderedSlots(constant GPUMeshletCullParams& p, const device uint* groupSums) {
    return min(groupSums[transparentSlotTotalIndex(p.groupCount)], p.slotCount);
}

kernel void transparent_order_sort(constant GPUMeshletCullParams& p [[buffer(0)]],
                                   const device uint* groupSums [[buffer(5)]],
                                   device GPUTransparentCounters* tCounters [[buffer(17)]],
                                   device uint* order [[buffer(18)]],
                                   uint tid [[thread_position_in_threadgroup]]) {
    if ((kTransparency & TRANSPARENCY_BLEND) == 0u) return;
    threadgroup uint keys[TRANSPARENT_SORT_MAX];
    threadgroup uint slots[TRANSPARENT_SORT_MAX];
    const uint n = orderedSlots(p, groupSums);
    if (tid == 0u) tCounters->unsortedRegions = transparentOrderOverLimit(n) ? 1u : 0u;
    if (transparentOrderKeepsSlotOrder(n, p.flags)) return; // the same n and flags in every thread: a uniform return
    for (uint i = tid; i < TRANSPARENT_SORT_MAX; i += TRANSPARENT_ORDER_THREADS) {
        keys[i]  = i < n ? order[2u * i] : TRANSPARENT_ORDER_PAD;
        slots[i] = i < n ? order[2u * i + 1u] : TRANSPARENT_ORDER_PAD;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= TRANSPARENT_SORT_MAX; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint a = transparentBitonicFirst(tid, j);
            const uint b = a + j;
            const uint keyA = keys[a], slotA = slots[a], keyB = keys[b], slotB = slots[b];
            if (transparentOrderSwap(keyA, slotA, keyB, slotB, transparentBitonicAscending(a, k))) {
                keys[a]  = keyB;
                slots[a] = slotB;
                keys[b]  = keyA;
                slots[b] = slotA;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < n; i += TRANSPARENT_ORDER_THREADS) {
        order[2u * i]      = keys[i];
        order[2u * i + 1u] = slots[i];
    }
}

kernel void transparent_order_prefix(constant GPUMeshletCullParams& p [[buffer(0)]],
                                     const device GPUInstance* instances [[buffer(1)]],
                                     const device GPUMeshInfo* meshes [[buffer(2)]],
                                     const device uint* groupSums [[buffer(5)]], const device uint* order [[buffer(18)]],
                                     device uint* prefix [[buffer(19)]], uint tid [[thread_position_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if ((kTransparency & TRANSPARENCY_BLEND) == 0u) return;
    threadgroup uint part[32];
    threadgroup uint carry[1];
    threadgroup uint chunk[1];
    const uint n = orderedSlots(p, groupSums);
    if (tid == 0u) carry[0] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += TRANSPARENT_ORDER_THREADS) {
        const uint i = base + tid;
        const uint v = i < n ? transparentSlotWeight(meshes[instances[order[2u * i + 1u]].meshIndex].meshletCount) : 0u;
        const uint excl = simd_prefix_exclusive_sum(v);
        if (lane == 31u) part[sg] = excl + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint s = part[lane];
            part[lane] = simd_prefix_exclusive_sum(s);
            const uint t = simd_sum(s);
            if (lane == 0u) chunk[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < n) prefix[i] = carry[0] + part[sg] + excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) carry[0] += chunk[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void transparent_order_write(constant GPUMeshletCullParams& p [[buffer(0)]],
                                    const device GPUInstance* instances [[buffer(1)]],
                                    const device GPUMeshInfo* meshes [[buffer(2)]],
                                    const device uint* groupSums [[buffer(5)]], const device uint* gate [[buffer(9)]],
                                    device GPUMeshletCandidate* tCandidates [[buffer(16)]],
                                    const device uint* order [[buffer(18)]], const device uint* prefix [[buffer(19)]],
                                    uint tid [[thread_position_in_grid]]) {
    if ((kTransparency & TRANSPARENCY_BLEND) == 0u) return;
    if (tid >= orderedSlots(p, groupSums) || gate[0] != 0u) return;
    const uint slot = order[2u * tid + 1u];
    const device GPUMeshInfo& mesh = meshes[instances[slot].meshIndex];
    const uint w = transparentSlotWeight(mesh.meshletCount);
    const uint first = mesh.meshletOffset;
    const uint pos = prefix[tid];
    if (ulong(pos) + ulong(w) > ulong(p.candidateCapacity)) return; // never written out of bounds
    for (uint j = 0; j < w; ++j) tCandidates[pos + j] = GPUMeshletCandidate{slot, first + j};
    // --debug-meshlets-corrupt id: entry 0 of the ordered list, as the candidate kernels corrupt it.
    if (p.corruptId == MESHLET_CORRUPT_ID && pos == 0u) {
        tCandidates[0] = w > 1u ? GPUMeshletCandidate{slot, first + 1u}
                                : GPUMeshletCandidate{slot + 1u < p.slotCount ? slot + 1u : 0u, first};
    }
}
