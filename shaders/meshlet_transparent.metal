// F16 ticket 08 -- the transparent candidate list: three kernels that REPLACE meshlet_cand_count / meshlet_cand_scan /
// meshlet_cand_write of shaders/meshlet.metal (unchanged) in the same "Meshlet candidates" pass, with the same grids,
// only on a frame whose transparent list is enabled (the host dispatches either the base three or these three).
//
// Requested with function constant 28 (TRANSPARENCY) = TRANSPARENT_LIST_BITS, only for a scene that declares or holds a
// blended material; a scene without one never requests them.
//
// Lists: the opaque list is the base list without the transparent slots (three class regions, (class, slot, meshlet)
// order); the transparent list is ONE region in (slot, meshlet) order in its own buffer, with its own range and the
// arguments of ONE draw (object grid, then the direct 2D mesh grid).  The shared rules (class, transparent, grids,
// overflow) live in renderer/transparent_candidates.h, the same code the CPU reference runs.
//
// Joint gate: the frame overflows when EITHER list exceeds its capacity; then both counts are 0, the gate is 1 and the
// F5 ICB path draws every instance (no list is ever truncated).
//
// Dispatch rules (as the base kernels): count and write dispatchThreadgroups(groupCount, 1024), scan (1, 1024), with
// Dispatch -> Dispatch barriers between them.  MB_GROUP_SUMS holds u32[groupCount x 5]: [0, 3g) the opaque class triples,
// [3g, 4g) the transparent meshlet sums, [4g, 5g) the transparent slot counts, then one word [5g], their total (ticket 11).
//
// F16 ticket 11: every frame (overflow frames included) the count kernel adds the transparent slots that write meshlets to
// channel [4g, 5g), the scan turns it into slot offsets and writes the slot total at [5g], and the write kernel compacts
// one (key, slot) pair per such slot into MB_T_ORDER in slot order (key: renderer/transparent_order_math.h).  The kernels
// of shaders/meshlet_transparent_order.metal then sort the pairs back to front and rewrite the transparent list in that
// order; this file still writes the list in slot order first (what the list stays when the order keeps slot order).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_order_math.h"
#include "pipeline/forward_variants.generated.metal.h" // kTransparency (function constant 28)
using namespace metal;
using namespace phosphor;
static_assert(MB_PARAMS == 0 && MB_INSTANCES == 1 && MB_MESHES == 2 && MB_MATERIALS == 3 && MB_SCENE_FLAGS == 4 &&
                  MB_GROUP_SUMS == 5 && MB_RANGES == 6 && MB_ARGS == 7 && MB_COUNTERS == 8 && MB_GATE == 9 &&
                  MB_CANDIDATES == 10 && MB_T_RANGE == 14 && MB_T_ARGS == 15 && MB_T_CANDIDATES == 16 &&
                  MB_T_COUNTERS == 17 && MB_T_BIND_COUNT == 21, "slots (attribute slots are literals)");
static_assert(MESHLET_SCAN_GROUP == 1024 && MESHLET_OBJECT_GROUP == 32 && MESHLET_ARGS_DIRECT == 18 &&
                  TRANSPARENT_ARGS_DIRECT == 3 && TRANSPARENT_ARGS_WORDS == 6, "kernels written for these sizes");
static_assert(sizeof(GPUMeshletCandidate) == 8 && sizeof(GPUMeshletDrawRange) == 16 &&
                  sizeof(GPUMeshletCullParams) == 288 && sizeof(GPUTransparentCounters) == 32 &&
                  sizeof(GPUInstance) == 80 && sizeof(GPUMaterial) == 80 && sizeof(GPUMeshInfo) == 48,
              "layouts (PHOSPHOR_STATIC_ASSERT is empty in MSL)");

// Weight (meshlets) of a slot, its cull class and whether it belongs to the transparent list; 0 for a slot that is not kept.
static uint splitWeight(constant GPUMeshletCullParams& p, uint slot, const device GPUInstance* instances,
                        const device GPUMeshInfo* meshes, const device GPUMaterial* materials,
                        const device uint* sceneFlags, thread uint& cls, thread bool& transparent) {
    cls = 0u;
    transparent = false;
    if (slot >= p.slotCount || (sceneFlags[slot] & 1u) == 0u) return 0u;
    const device GPUInstance& in = instances[slot];
    if ((in.flags & INSTANCE_FLAG_VALID) == 0u) return 0u;
    const uint materialFlags = materials[in.materialIndex].flags;
    cls = candidateCullClass(in.flags, materialFlags);
    transparent = candidateTransparent(materialFlags, kTransparency);
    return min(meshes[in.meshIndex].meshletCount, MESHLET_MAX_PER_MESH);
}

// (1) per slot group: the three opaque class sums and the transparent sum.
kernel void meshlet_tcand_count(constant GPUMeshletCullParams& p [[buffer(0)]],
                                const device GPUInstance* instances [[buffer(1)]],
                                const device GPUMeshInfo* meshes [[buffer(2)]],
                                const device GPUMaterial* materials [[buffer(3)]],
                                const device uint* sceneFlags [[buffer(4)]], device uint* groupSums [[buffer(5)]],
                                uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[4][32];
    threadgroup uint slotSums[32]; // F16 ticket 11: the transparent slots of each SIMD-group
    uint cls = 0u;
    bool transparent = false;
    const uint w = splitWeight(p, tid, instances, meshes, materials, sceneFlags, cls, transparent);
    const uint channel = transparent ? 3u : cls; // 0-2 the opaque classes, 3 the transparent list
    for (uint c = 0; c < 4u; ++c) {
        const uint s = simd_sum(channel == c ? w : 0u);
        if (lane == 0u) sums[c][sg] = s;
    }
    // F16 ticket 11: channel [4g, 5g), one per transparent slot that writes meshlets (one (key, slot) pair each).
    const uint slotOne = transparent && w != 0u ? 1u : 0u;
    const uint slotSum = simd_sum(slotOne);
    if (lane == 0u) slotSums[sg] = slotSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint c = 0; c < 4u; ++c) {
            const uint t = simd_sum(sums[c][lane]);
            if (lane == 0u) groupSums[c < 3u ? gid * 3u + c : p.groupCount * 3u + gid] = t;
        }
        const uint slotTotal = simd_sum(slotSums[lane]); // F16 ticket 11
        if (lane == 0u) groupSums[p.groupCount * 4u + gid] = slotTotal;
    }
}

// Exclusive scan, in place, of `groups` triples (3 independent channels) by ONE
// group of 1024 threads in chunks with running carries; returns the 3 totals
// (valid in every thread).
static uint3 scanTriples(device uint* sums, uint groups, uint tid, uint sg, uint lane, threadgroup uint (&part)[3][32],
                         threadgroup uint (&carry)[3], threadgroup uint (&chunk)[3]) {
    if (tid < 3u) carry[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < groups; base += MESHLET_SCAN_GROUP) {
        const uint idx = base + tid;
        uint excl[3];
        uint v[3];
        for (uint c = 0; c < 3u; ++c) {
            v[c]    = idx < groups ? sums[idx * 3u + c] : 0u;
            excl[c] = simd_prefix_exclusive_sum(v[c]);
            if (lane == 31u) part[c][sg] = excl[c] + v[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint c = 0; c < 3u; ++c) {
                const uint s  = part[c][lane];
                part[c][lane] = simd_prefix_exclusive_sum(s);
                const uint t  = simd_sum(s);
                if (lane == 0u) chunk[c] = t;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idx < groups) {
            for (uint c = 0; c < 3u; ++c) sums[idx * 3u + c] = carry[c] + part[c][sg] + excl[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 3u) carry[tid] += chunk[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint3(carry[0], carry[1], carry[2]);
}

// Exclusive scan, in place, of `groups` single values (one channel): scanTriples' chunked pattern with one carry.
static uint scanSingles(device uint* sums, uint groups, uint tid, uint sg, uint lane, threadgroup uint (&part)[32],
                        threadgroup uint (&carry)[1], threadgroup uint (&chunk)[1]) {
    if (tid == 0u) carry[0] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < groups; base += MESHLET_SCAN_GROUP) {
        const uint idx = base + tid;
        const uint v = idx < groups ? sums[idx] : 0u;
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
        if (idx < groups) sums[idx] = carry[0] + part[sg] + excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) carry[0] += chunk[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return carry[0];
}

// (2) ONE group: scan the opaque triples and the transparent singles, decide the joint overflow, write both lists' ranges
// and indirect arguments, the gate and the counters.
kernel void meshlet_tcand_scan(constant GPUMeshletCullParams& p [[buffer(0)]], device uint* groupSums [[buffer(5)]],
                               device GPUMeshletDrawRange* ranges [[buffer(6)]], device uint* args [[buffer(7)]],
                               device atomic_uint* counters [[buffer(8)]], device uint* gate [[buffer(9)]],
                               device GPUMeshletDrawRange* tRange [[buffer(14)]], device uint* tArgs [[buffer(15)]],
                               device GPUTransparentCounters* tCounters [[buffer(17)]],
                               uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint part[3][32];
    threadgroup uint carry[3];
    threadgroup uint chunk[3];
    threadgroup uint tPart[32];
    threadgroup uint tCarry[1];
    threadgroup uint tChunk[1];
    threadgroup uint sPart[32];  // F16 ticket 11: the slot channel's scan (its own carries: the scans run back to back)
    threadgroup uint sCarry[1];
    threadgroup uint sChunk[1];
    const uint3 total = scanTriples(groupSums, p.groupCount, tid, sg, lane, part, carry, chunk);
    const uint tTotal = scanSingles(groupSums + p.groupCount * 3u, p.groupCount, tid, sg, lane, tPart, tCarry, tChunk);
    // F16 ticket 11: the slot channel becomes the groups' slot offsets; tSlots = the transparent slot total.
    const uint tSlots = scanSingles(groupSums + p.groupCount * 4u, p.groupCount, tid, sg, lane, sPart, sCarry, sChunk);
    if (tid == 0u) {
        const TcU64 opaque = TcU64(total.x) + TcU64(total.y) + TcU64(total.z);
        const uint tCapacity = candidateTransparentCapacity(p.candidateCapacity, p.corruptId);
        const bool overflow = candidateListsOverflow(opaque, tTotal, p.candidateCapacity, tCapacity);
        uint first = 0u;
        for (uint c = 0; c < 3u; ++c) {
            const uint count = overflow ? 0u : total[c];
            ranges[c] = GPUMeshletDrawRange{first, count, c, MESHLET_PHASE_A};
            args[c * 3u + 0u] = candidateObjectGroups(count);
            args[c * 3u + 1u] = 1u;
            args[c * 3u + 2u] = 1u;
            args[MESHLET_ARGS_DIRECT + c * 3u + 0u] = candidateDirectGridX(count);
            args[MESHLET_ARGS_DIRECT + c * 3u + 1u] = candidateDirectGridY(count);
            args[MESHLET_ARGS_DIRECT + c * 3u + 2u] = 1u;
            ranges[3u + c] = GPUMeshletDrawRange{0u, 0u, c, MESHLET_PHASE_B};
            args[(3u + c) * 3u + 0u] = 0u;
            args[(3u + c) * 3u + 1u] = 1u;
            args[(3u + c) * 3u + 2u] = 1u;
            first += count;
        }
        const uint tCount = overflow ? 0u : tTotal;
        tRange[0] = GPUMeshletDrawRange{0u, tCount, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
        tArgs[0] = candidateObjectGroups(tCount);
        tArgs[1] = 1u;
        tArgs[2] = 1u;
        tArgs[TRANSPARENT_ARGS_DIRECT + 0u] = candidateDirectGridX(tCount);
        tArgs[TRANSPARENT_ARGS_DIRECT + 1u] = candidateDirectGridY(tCount);
        tArgs[TRANSPARENT_ARGS_DIRECT + 2u] = 1u;
        gate[0] = overflow ? 1u : 0u;
        atomic_store_explicit(&counters[MESHLET_COUNTER_CANDIDATES], overflow ? 0u : uint(opaque), memory_order_relaxed);
        atomic_store_explicit(&counters[MESHLET_COUNTER_OVERFLOW], overflow ? 1u : 0u, memory_order_relaxed);
        tCounters->candidates = tCount;
        tCounters->overflow = candidateTransparentOverflow(tTotal, tCapacity) ? 1u : 0u;
        groupSums[transparentSlotTotalIndex(p.groupCount)] = tSlots; // F16 ticket 11: word [5g], read by the order kernels
    }
}

// (3) every kept slot writes its meshlets into its list at the list's start + group offset + the intra-group exclusive
// prefix of its channel: stable (class, slot, meshlet) order for the opaque list, (slot, meshlet) for the transparent one.
kernel void meshlet_tcand_write(constant GPUMeshletCullParams& p [[buffer(0)]],
                                const device GPUInstance* instances [[buffer(1)]],
                                const device GPUMeshInfo* meshes [[buffer(2)]],
                                const device GPUMaterial* materials [[buffer(3)]],
                                const device uint* sceneFlags [[buffer(4)]],
                                const device uint* groupOffsets [[buffer(5)]],
                                const device GPUMeshletDrawRange* ranges [[buffer(6)]],
                                const device uint* gate [[buffer(9)]],
                                device GPUMeshletCandidate* candidates [[buffer(10)]],
                                device GPUMeshletCandidate* tCandidates [[buffer(16)]],
                                device uint* order [[buffer(18)]], // F16 ticket 11: MB_T_ORDER, (key, slot) pairs
                                uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint part[4][32];
    threadgroup uint slotPart[32]; // F16 ticket 11: the slot channel's per-SIMD-group sums, then their exclusive prefix
    uint cls = 0u;
    bool transparent = false;
    const uint w = splitWeight(p, tid, instances, meshes, materials, sceneFlags, cls, transparent);
    const uint channel = transparent ? 3u : cls;
    uint mine = 0u;
    for (uint c = 0; c < 4u; ++c) {
        const uint v = channel == c ? w : 0u;
        const uint excl = simd_prefix_exclusive_sum(v);
        if (lane == 31u) part[c][sg] = excl + v;
        if (channel == c) mine = excl;
    }
    // F16 ticket 11: the slot's position among its group's transparent slots (exclusive prefix, slot order).
    const uint slotOne = transparent && w != 0u ? 1u : 0u;
    const uint slotMine = simd_prefix_exclusive_sum(slotOne);
    if (lane == 31u) slotPart[sg] = slotMine + slotOne;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint c = 0; c < 4u; ++c) part[c][lane] = simd_prefix_exclusive_sum(part[c][lane]);
        slotPart[lane] = simd_prefix_exclusive_sum(slotPart[lane]); // F16 ticket 11
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // F16 ticket 11: every frame, overflow frames included, each transparent slot that writes meshlets stores its (key, slot)
    // pair at its slot-order position; shaders/meshlet_transparent_order.metal sorts the pairs.
    if (slotOne != 0u) {
        const uint slotPos = groupOffsets[p.groupCount * 4u + gid] + slotPart[sg] + slotMine;
        if (slotPos < p.slotCount) {
            order[2u * slotPos] =
                transparentOrderKey(instances[tid].modelMatrix, meshes[instances[tid].meshIndex].boundingSphere, p.viewProj);
            order[2u * slotPos + 1u] = tid;
        }
    }
    if (w == 0u || gate[0] != 0u) return;
    const uint first = meshes[instances[tid].meshIndex].meshletOffset;
    if (transparent) {
        const uint pos = groupOffsets[p.groupCount * 3u + gid] + part[3][sg] + mine;
        if (ulong(pos) + ulong(w) > ulong(p.candidateCapacity)) return; // never written out of bounds
        for (uint j = 0; j < w; ++j) tCandidates[pos + j] = GPUMeshletCandidate{tid, first + j};
        // --debug-meshlets-corrupt id also corrupts the transparent list (the device control of its comparison).
        if (p.corruptId == MESHLET_CORRUPT_ID && pos == 0u) {
            tCandidates[0] = w > 1u ? GPUMeshletCandidate{tid, first + 1u}
                                    : GPUMeshletCandidate{tid + 1u < p.slotCount ? tid + 1u : 0u, first};
        }
        return;
    }
    const uint pos = ranges[cls].first + groupOffsets[gid * 3u + cls] + part[cls][sg] + mine;
    if (ulong(pos) + ulong(w) > ulong(p.candidateCapacity)) return; // never written out of bounds
    for (uint j = 0; j < w; ++j) candidates[pos + j] = GPUMeshletCandidate{tid, first + j};
    // --debug-meshlets-corrupt id, as the base write kernel (only value 1 here: 2 is tcount).
    if (p.corruptId == MESHLET_CORRUPT_ID && pos == 0u) {
        candidates[0] = w > 1u ? GPUMeshletCandidate{tid, first + 1u}
                               : GPUMeshletCandidate{tid + 1u < p.slotCount ? tid + 1u : 0u, first};
    }
}
