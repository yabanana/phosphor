// particles.metal -- the particle pool kernels of the "Particle step" pass.
//
// One executed step is four dispatches, encoded every frame with a Dispatch -> Dispatch barrier between consecutive ones
// (renderer/particle_layout.h is the contract: slots, group sizes, state and counter words):
//   particle_update         dispatchThreadgroups(ceil(capacity / 1024), 1024): integrate the alive particles in place (dt > 0),
//                           flags[i] = survivor, per-group survivor count (the pattern of scene_cull_flags)
//   particle_compact_scan   dispatchThreadgroups(1, 1024): exclusive scan of the group counts (a single chunk: PARTICLE_MAX_GROUPS
//                           <= 1024), survivors / died counters
//   particle_compact_write  dispatchThreadgroups(ceil(capacity / 1024), 1024): survivor i -> dest[groupOffset + prefix] (stable)
//   particle_spawn          dispatchThreadgroups(ceil(max(capacity, emitterCount) / 64), 64): newborns after the survivors, drops
//                           counted per emitter, new alive word
// The kernels are written for 32 SIMD-groups of 32 lanes (as gpu_scene.metal).  Every thread of a group reaches the SIMD
// reductions.  The bodies of the other three kernels are in particle_step_body.h.
//
// Step contract: a step with dt = 0 writes no particle word (the update writes only flags and counts, the compaction
// copies the pool in order, totalSpawn is 0).  Counters (device atomic_uint): ALIVE, SURVIVORS, DIED, SPAWNED (totalSpawn, dropped
// births included), DROPPED (sum of dropped[e]), WRITTEN (1 once the last kernel ran) and dropped[e] at HEADER + e.  The spawn grid
// is bounded by the pool capacity, not by the CPU's birth count (a table may request up to 2^32 births in one step): the drop of an
// emitter is the integer form of ParticleResim's `count - valid`.  totalSpawn / spawnFirst are u32 (saturated by the table) while
// the CPU sums in u64: they differ only when the births of one step reach 2^32, which no rig does.

#include "particle_step_body.h"

kernel void particle_update(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                            device GPUParticle* source [[buffer(2)]], device uint* flags [[buffer(4)]],
                            device uint* groups [[buffer(5)]], const device uint* state [[buffer(6)]],
                            uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    ParticleIntegrateStep step;
    particleUpdateBody(p, emitters, source, flags, groups, state, sums, tid, gid, sg, lane, step);
}

// ONE threadgroup of 1024 threads: exclusive scan of the group counts in place (counts -> offsets); thread 0 publishes the
// survivors of this step and the counters.
kernel void particle_compact_scan(constant GPUParticleParams& p [[buffer(0)]], device uint* groups [[buffer(5)]],
                                  device uint* state [[buffer(6)]], device atomic_uint* counters [[buffer(7)]],
                                  uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    threadgroup uint total;
    const uint groupCount = (p.capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    const uint v          = tid < groupCount ? groups[tid] : 0u;
    const uint excl       = simd_prefix_exclusive_sum(v);
    if (lane == 31u) sums[sg] = excl + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint s = sums[lane];
        sums[lane]   = simd_prefix_exclusive_sum(s);
        const uint t = simd_sum(s);
        if (lane == 0u) total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < groupCount) groups[tid] = sums[sg] + excl;
    if (tid == 0u) {
        const uint prev = state[PARTICLE_STATE_ALIVE];
        state[PARTICLE_STATE_SURVIVORS] = total;
        atomic_store_explicit(&counters[PARTICLE_COUNTER_SURVIVORS], total, memory_order_relaxed);
        atomic_store_explicit(&counters[PARTICLE_COUNTER_DIED], prev - total, memory_order_relaxed);
    }
}

kernel void particle_compact_write(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* source [[buffer(2)]],
                                   device GPUParticle* dest [[buffer(3)]], const device uint* flags [[buffer(4)]],
                                   const device uint* groups [[buffer(5)]], uint tid [[thread_position_in_grid]],
                                   uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    particleCompactWriteBody<false>(p, source, dest, flags, groups, sums, tid, gid, sg, lane);
}

kernel void particle_spawn(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                           device GPUParticle* dest [[buffer(3)]], device uint* state [[buffer(6)]],
                           device atomic_uint* counters [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    particleSpawnBody<true>(p, emitters, dest, state, counters, tid);
}
