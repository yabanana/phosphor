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
//                             F16 closure (OIT-5 on the indexed overflow path): first, every thread below
//                             transparentOrderCommands (review R1: the CPU bound of the pairs) rewrites command `tid` of the
//                             frame slot's transparent order ICB (MB_T_ORDER_ICB) -- on an overflow frame the indexed draw of
//                             pair tid's instance (its whole mesh, one instance, base instance = its slot: the Transparency
//                             pass binds the identity list as the visible list) when the cap admitted it, reset otherwise
//                             (transparentOrderCommandDraws); so the indexed overflow draw submits the instances in the list's
//                             order instead of the F5 ICB's (class, bucket, slot).  Every thread below the slot count writes
//                             its slot's fallback admission word (MB_T_FALLBACK_ADMITTED): the cap's word when the pairs
//                             exceed the commands (transparentOrderShort: no command draws, the F5 ICB executed after the
//                             order ICB draws the frame), else 0; thread 0 writes GPUTransparentCounters::orderShortfall.
//
// Rules: renderer/transparent_order_math.h, the same code the CPU reference runs.  Dispatch rules: sort (1, 1024), prefix
// (1, 1024), write (groupCount, 1024), each after a Dispatch -> Dispatch barrier.  Every loop has a hard bound: the network
// log2(TRANSPARENT_SORT_MAX) x log2(TRANSPARENT_SORT_MAX) steps, the loads two per thread, the prefix ceil(slotCount /
// 1024) chunks, a slot's meshlets MESHLET_MAX_PER_MESH.
//
// F16 ticket 12 (decision 03, renderer/transparent_cap_math.h): transparent_order_prefix first runs the counted cap -- the
// inclusive suffix sum of the entries' triangles from the end of the list (the nearest) to its front, in chunks of 1024 read
// backwards with a running saturated carry; an entry is admitted iff its suffix <= GPUMeshletCullParams::transparentTriangleBudget
// (a contiguous tail; MB_T_ADMITTED[slot] = 1 or 0 for every listed slot, every frame, overflow frames included) -- then ticket
// 11's prefix over the admitted entries only, the three cap counters and, on a frame that does not overflow, the transparent
// range and the arguments of its one draw over the admitted meshlets; transparent_order_write writes only admitted entries.
// The cap's loop runs ceil(slotCount / 1024) chunks; the SIMD-group scan log2(32) steps.
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_order_math.h"
#include "renderer/transparent_cap_math.h" // F16 ticket 12
#include "pipeline/forward_variants.generated.metal.h" // kTransparency (function constant 28)
using namespace metal;
using namespace phosphor;
static_assert(MB_PARAMS == 0 && MB_INSTANCES == 1 && MB_MESHES == 2 && MB_GROUP_SUMS == 5 && MB_GATE == 9 &&
                  MB_T_CANDIDATES == 16 && MB_T_COUNTERS == 17 && MB_T_ORDER == 18 && MB_T_PREFIX == 19,
              "slots (attribute slots are literals)");
static_assert(MB_T_RANGE == 14 && MB_T_ARGS == 15 && MB_T_ADMITTED == 20, "F16 ticket 12: slots (attribute slots are literals)");
static_assert(MB_T_ORDER_ICB == 21 && MB_T_INDICES == 22 && MB_T_FALLBACK_ADMITTED == 23 && MB_T_COUNTERS == 17,
              "F16 closure: the order ICB's slots (attribute slots are literals)");

// F16 closure: the argument buffer of the transparent order ICB (MB_T_ORDER_ICB), the pattern of shaders/gpu_scene.metal.
struct GPUOrderIcbContainer {
    command_buffer icb [[id(0)]];
};
static_assert(TRANSPARENT_ORDER_THREADS == 1024 && TRANSPARENT_SORT_MAX == 2048, "kernels written for these sizes");

// The slot count of the pairs: the scan's total, never above the slot count of the frame.
static uint orderedSlots(constant GPUMeshletCullParams& p, const device uint* groupSums) {
    return min(groupSums[transparentSlotTotalIndex(p.groupCount)], p.slotCount);
}

// F16 ticket 12: the inclusive prefix of `v` over the SIMD-group's lanes 0..lane with saturating additions (Hillis-Steele,
// log2(32) = 5 steps; every lane of the SIMD-group calls it).
static uint simdSaturatedInclusive(uint v, uint lane) {
    for (ushort d = 1; d < 32; d <<= 1) {
        const uint o = simd_shuffle_up(v, d);
        if (lane >= uint(d)) v = transparentTriangleAdd(v, o);
    }
    return v;
}

// F16 ticket 12: the triangles of entry i of the list (its slot's whole mesh).
static uint entryTriangles(const device GPUInstance* instances, const device GPUMeshInfo* meshes, const device uint* order,
                           uint i) {
    return transparentMeshTriangles(meshes[instances[order[2u * i + 1u]].meshIndex].indexCount);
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
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                     const device uint* gate [[buffer(9)]], // F16 ticket 12: the joint overflow gate
                                     device GPUMeshletDrawRange* tRange [[buffer(14)]], device uint* tArgs [[buffer(15)]],
                                     device GPUTransparentCounters* tCounters [[buffer(17)]],
                                     device uint* admitted [[buffer(20)]]) {
    if ((kTransparency & TRANSPARENCY_BLEND) == 0u) return;
    threadgroup uint part[32];
    threadgroup uint carry[1];
    threadgroup uint chunk[1];
    threadgroup uint first[1]; // F16 ticket 12: the first admitted entry (n when none is)
    threadgroup uint drawn[1]; // F16 ticket 12: the admitted triangles (the first admitted entry's suffix)
    const uint n = orderedSlots(p, groupSums);
    // F16 ticket 12, the cap: round `seen` covers the entries n - 1 - (seen + tid), the list read from its end.
    if (tid == 0u) {
        carry[0] = 0u;
        first[0] = n;
        drawn[0] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint seen = 0u; seen < n; seen += TRANSPARENT_ORDER_THREADS) {
        const uint r = seen + tid;
        const uint e = r < n ? n - 1u - r : 0u;
        const uint t = r < n ? entryTriangles(instances, meshes, order, e) : 0u;
        const uint mine = simdSaturatedInclusive(t, lane);
        if (lane == 31u) part[sg] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint s = simdSaturatedInclusive(part[lane], lane);
            const uint before = simd_shuffle_up(s, ushort(1));
            if (lane == 31u) chunk[0] = s;
            part[lane] = lane == 0u ? 0u : before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint suffix = transparentTriangleAdd(carry[0], transparentTriangleAdd(part[sg], mine));
        const bool keep = r < n && transparentTriangleAdmitted(suffix, p.transparentTriangleBudget);
        if (r < n) admitted[order[2u * e + 1u]] = keep ? 1u : 0u;
        // The admitted entry whose predecessor is not admitted (or entry 0) is the first: one thread at most.
        if (keep && (e == 0u || !transparentTriangleAdmitted(
                                    transparentTriangleAdd(suffix, entryTriangles(instances, meshes, order, e - 1u)),
                                    p.transparentTriangleBudget))) {
            first[0] = e;
            drawn[0] = suffix;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) carry[0] = transparentTriangleAdd(carry[0], chunk[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint firstAdmitted = first[0];
    const uint triangleTotal = carry[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Ticket 11's prefix; F16 ticket 12: the entries before the first admitted one weigh 0 (the admitted tail starts at 0).
    if (tid == 0u) carry[0] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += TRANSPARENT_ORDER_THREADS) {
        const uint i = base + tid;
        const uint v = i < n ? transparentSlotWeight(meshes[instances[order[2u * i + 1u]].meshIndex].meshletCount) : 0u;
        const uint w = i >= firstAdmitted ? v : 0u; // F16 ticket 12
        const uint excl = simd_prefix_exclusive_sum(w);
        if (lane == 31u) part[sg] = excl + w;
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
    // F16 ticket 12: the cap counters every frame; on a frame that does not overflow, the transparent range and the arguments
    // of its one draw over the admitted meshlets (meshlet_tcand_scan wrote them over every transparent meshlet).
    if (tid == 0u) {
        tCounters->trianglesDrawn  = drawn[0];
        tCounters->trianglesCapped = transparentTrianglesCapped(triangleTotal, drawn[0]);
        tCounters->instancesCapped = firstAdmitted;
        if (gate[0] == 0u) {
            const uint tCount = carry[0];
            tRange[0] = GPUMeshletDrawRange{0u, tCount, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
            tArgs[0] = candidateObjectGroups(tCount);
            tArgs[1] = 1u;
            tArgs[2] = 1u;
            tArgs[TRANSPARENT_ARGS_DIRECT + 0u] = candidateDirectGridX(tCount);
            tArgs[TRANSPARENT_ARGS_DIRECT + 1u] = candidateDirectGridY(tCount);
            tArgs[TRANSPARENT_ARGS_DIRECT + 2u] = 1u;
            tCounters->candidates = tCount;
        }
    }
}

kernel void transparent_order_write(constant GPUMeshletCullParams& p [[buffer(0)]],
                                    const device GPUInstance* instances [[buffer(1)]],
                                    const device GPUMeshInfo* meshes [[buffer(2)]],
                                    const device uint* groupSums [[buffer(5)]], const device uint* gate [[buffer(9)]],
                                    device GPUMeshletCandidate* tCandidates [[buffer(16)]],
                                    const device uint* order [[buffer(18)]], const device uint* prefix [[buffer(19)]],
                                    uint tid [[thread_position_in_grid]],
                                    const device uint* admitted [[buffer(20)]], // F16 ticket 12: MB_T_ADMITTED
                                    constant GPUOrderIcbContainer& orderIcb [[buffer(21)]], // F16 closure: MB_T_ORDER_ICB
                                    const device uint* indices [[buffer(22)]],             // F16 closure: MB_T_INDICES
                                    device GPUTransparentCounters* tCounters [[buffer(17)]], // F16 closure (R1): orderShortfall
                                    device uint* fallbackAdmitted [[buffer(23)]]) {        // F16 closure (R1): MB_T_FALLBACK_ADMITTED
    if ((kTransparency & TRANSPARENCY_BLEND) == 0u) return;
    const uint pairs    = orderedSlots(p, groupSums);
    const uint commands = p.transparentOrderCommands; // F16 closure (review R1): the commands the Transparency pass executes
    // F16 closure: command tid of the transparent order ICB, every frame (the Transparency pass executes commands
    // [0, commands) on every frame, so none of them may keep an earlier frame's draw).
    if (tid < commands) {
        const uint slot = tid < pairs ? order[2u * tid + 1u] : 0u;
        render_command cmd(orderIcb.icb, tid);
        if (transparentOrderCommandDraws(gate[0], tid, pairs, tid < pairs ? admitted[slot] : 0u, commands)) {
            const device GPUMeshInfo& mesh = meshes[instances[slot].meshIndex];
            cmd.draw_indexed_primitives(primitive_type::triangle, mesh.indexCount, indices + mesh.indexOffset, 1u,
                                        mesh.vertexOffset, slot);
        } else {
            cmd.reset();
        }
    }
    // F16 closure (review R1): pairs beyond the commands never truncate the list -- the fallback words hand the admitted instances
    // to the F5 ICB executed after the order ICB (0 otherwise), and the shortfall is counted.
    if (tid < p.slotCount) fallbackAdmitted[tid] = transparentOrderFallbackAdmission(pairs, commands, admitted[tid]);
    if (tid == 0u) tCounters->orderShortfall = transparentOrderShortfall(pairs, commands);
    if (tid >= pairs || gate[0] != 0u) return;
    const uint slot = order[2u * tid + 1u];
    if (admitted[slot] == 0u) return; // F16 ticket 12: an entry the cap skipped writes nothing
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
