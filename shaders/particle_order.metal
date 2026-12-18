// F16.3 (ticket 32): the particle depth order, five kernels of the "Particle order" pass.  Contract: renderer/particle_order_math.h (the
// maths shared with the CPU reference), argument slots PO_*, buffer layout renderer/particle_order_reference.h (particleOrderLayout).
//
//   particle_order_clear   ceil(capacity / 1024) groups x 1024 threads: the histogram words to 0, the bounds to (0xffffffff, 0)
//   particle_order_keys    ceil(capacity / 1024) groups x 1024 threads: the key of each alive particle, bounds by SIMD-group min / max
//                          and two atomics
//   particle_order_count   ceil(capacity / 1024) groups x 1024 threads: slice, rank inside the group, per-group histogram
//   particle_order_scan    1 group x 1024 threads: per-slice group offsets, then the slice bases from the far end
//   particle_order_write   ceil(capacity / 1024) groups x 1024 threads: order[base + group offset + rank] = pool index
//
// Dispatch -> Dispatch barriers between consecutive dispatches.  Integer arithmetic only after the key (the key is the one float
// computation, in particleOrderKey).
#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_order_math.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(GPUParticle) == 48, "GPUParticle layout");
static_assert(sizeof(GPUParticleParams) == 256, "GPUParticleParams layout");
static_assert(PARTICLE_STEP_GROUP == 1024 && PARTICLE_SORT_SLICES == 1024, "one histogram row per group of 1024 threads");
static_assert(PARTICLE_MAX_GROUPS <= 1024, "the scan's group loop");
static_assert(PO_PARAMS == 0 && PO_POOL == 1 && PO_STATE == 2 && PO_ORDER == 3 && PO_KEYS == 4 && PO_RANK == 5 &&
                  PO_HIST == 6 && PO_HEADER == 7,
              "particle order slots");

kernel void particle_order_clear(constant GPUParticleParams& p [[buffer(0)]], device uint* hist [[buffer(6)]],
                                 device uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    const uint groupCount = (p.capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    if (tid < groupCount * PARTICLE_SORT_SLICES) hist[tid] = 0u;
    if (tid == 0u) {
        header[PARTICLE_ORDER_HEADER_MIN] = 0xffffffffu;
        header[PARTICLE_ORDER_HEADER_MAX] = 0u;
    }
}

kernel void particle_order_keys(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* pool [[buffer(1)]],
                                const device uint* state [[buffer(2)]], device uint* keys [[buffer(4)]],
                                device atomic_uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    const bool valid = tid < alive;
    const uint key   = valid ? particleOrderKey(pool[tid], p) : 0u;
    if (valid) keys[tid] = key;
    const uint lo = simd_min(valid ? key : 0xffffffffu);
    const uint hi = simd_max(valid ? key : 0u);
    if (lane == 0u && lo <= hi) {
        atomic_fetch_min_explicit(&header[PARTICLE_ORDER_HEADER_MIN], lo, memory_order_relaxed);
        atomic_fetch_max_explicit(&header[PARTICLE_ORDER_HEADER_MAX], hi, memory_order_relaxed);
    }
}

kernel void particle_order_count(constant GPUParticleParams& p [[buffer(0)]], const device uint* state [[buffer(2)]],
                                 const device uint* keys [[buffer(4)]], device uint* rank [[buffer(5)]],
                                 device atomic_uint* hist [[buffer(6)]], const device uint* header [[buffer(7)]],
                                 uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint slices[1024];
    const uint alive  = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    const uint keyMin = header[PARTICLE_ORDER_HEADER_MIN];
    const uint shift  = particleSliceShift(keyMin, header[PARTICLE_ORDER_HEADER_MAX], p.sortSlices);
    const uint s      = tid < alive ? particleSlice(keys[tid], keyMin, shift) : PARTICLE_ORDER_NO_SLICE;
    slices[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < alive) {
        uint r = 0u;
        for (uint j = 0u; j < lid && j < 1024u; ++j) r += slices[j] == s ? 1u : 0u;
        rank[tid] = r;
        atomic_fetch_add_explicit(&hist[gid * PARTICLE_SORT_SLICES + s], 1u, memory_order_relaxed);
    }
}

kernel void particle_order_scan(constant GPUParticleParams& p [[buffer(0)]], device uint* hist [[buffer(6)]],
                                device uint* header [[buffer(7)]], uint t [[thread_position_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    const uint groupCount = (p.capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    const uint s          = PARTICLE_SORT_SLICES - 1u - t;
    uint total            = 0u;
    for (uint g = 0u; g < groupCount && g < PARTICLE_MAX_GROUPS; ++g) {
        const uint h = hist[g * PARTICLE_SORT_SLICES + s];
        hist[g * PARTICLE_SORT_SLICES + s] = total;
        total += h;
    }
    const uint excl = simd_prefix_exclusive_sum(total);
    if (lane == 31u) sums[sg] = excl + total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[lane] = simd_prefix_exclusive_sum(sums[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    header[PARTICLE_ORDER_HEADER_BASE + s] = sums[sg] + excl;
}

kernel void particle_order_write(constant GPUParticleParams& p [[buffer(0)]], const device uint* state [[buffer(2)]],
                                 device uint* order [[buffer(3)]], const device uint* keys [[buffer(4)]],
                                 const device uint* rank [[buffer(5)]], const device uint* hist [[buffer(6)]],
                                 const device uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]],
                                 uint gid [[threadgroup_position_in_grid]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    if (tid >= alive) return; // no SIMD-group function in this kernel
    const uint keyMin = header[PARTICLE_ORDER_HEADER_MIN];
    const uint shift  = particleSliceShift(keyMin, header[PARTICLE_ORDER_HEADER_MAX], p.sortSlices);
    const uint s      = particleSlice(keys[tid], keyMin, shift);
    const uint pos    = header[PARTICLE_ORDER_HEADER_BASE + s] + hist[gid * PARTICLE_SORT_SLICES + s] + rank[tid];
    if (pos < alive) order[pos] = tid; // always true on a correct histogram; a stale one (no-clear) never writes past
                                       // the list
}
