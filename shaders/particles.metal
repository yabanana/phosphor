// particles.metal -- F16 ticket 31a: the particle pool kernels of the "Particle step" pass.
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
// reductions.  Simulated quantities are touched only through renderer/particle_math.h, which holds the arithmetic shared bit for
// bit with the CPU re-simulator (tests/test_particle_step.cpp reads this file and enforces it): no floating-point type, no
// division, no library call and no field of a particle or an emitter other than the integer ones appears here.
//
// Step contract (ticket 30): a step with dt = 0 writes no particle word (the update writes only flags and counts, the compaction
// copies the pool in order, totalSpawn is 0).  Counters (device atomic_uint): ALIVE, SURVIVORS, DIED, SPAWNED (totalSpawn, dropped
// births included), DROPPED (sum of dropped[e]), WRITTEN (1 once the last kernel ran) and dropped[e] at HEADER + e.  The spawn grid
// is bounded by the pool capacity, not by the CPU's birth count (a table may request up to 2^32 births in one step): the drop of an
// emitter is the integer form of ParticleResim's `count - valid`.  totalSpawn / spawnFirst are u32 (saturated by the table) while
// the CPU sums in u64: they differ only when the births of one step reach 2^32, which no rig does.

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

using namespace metal;
using namespace phosphor;

// The attribute slots below are literals (an attribute needs a constant expression); keep them equal to the layout header.
static_assert(sizeof(GPUParticle) == 48, "GPUParticle layout");
static_assert(sizeof(GPUEmitter) == 208, "GPUEmitter layout");
static_assert(sizeof(GPUParticleParams) == 256, "GPUParticleParams layout");
static_assert(PARTICLE_MAX_GROUPS <= PARTICLE_STEP_GROUP, "the compaction scan is one group");
static_assert(PARTICLE_STEP_GROUP == 1024, "the particle kernels are written for 32 SIMD-groups of 32");
static_assert(PS_PARAMS == 0 && PS_EMITTERS == 1 && PS_SOURCE == 2 && PS_DEST == 3 && PS_FLAGS == 4 && PS_GROUPS == 5 &&
                  PS_STATE == 6 && PS_COUNTERS == 7,
              "particle kernel slots");

// (1) one thread per pool index below capacity.  Indices >= alive only write flag 0.  With dt > 0 (a uniform branch) the others
// integrate in place, an orphan (a slot beyond the table) is killed without a call; with dt = 0 nothing is written but the flag.
kernel void particle_update(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                            device GPUParticle* source [[buffer(2)]], device uint* flags [[buffer(4)]],
                            device uint* groups [[buffer(5)]], const device uint* state [[buffer(6)]],
                            uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    const uint alive = state[PARTICLE_STATE_ALIVE];
    bool survive     = false;
    if (tid < p.capacity && tid < alive) {
        if (p.dt > 0.0f) {
            device GPUParticle& q = source[tid];
            const uint slot       = particleEmitterSlot(q.emitter);
            survive = slot < p.emitterCount &&
                      particleIntegrate(q, emitters[slot], p.gravity[0], p.gravity[1], p.gravity[2], p.dt);
        } else {
            survive = true;
        }
    }
    if (tid < p.capacity) flags[tid] = survive ? 1u : 0u;
    const uint n = simd_sum(survive ? 1u : 0u);
    if (lane == 0u) sums[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint t = simd_sum(sums[lane]);
        if (lane == 0u) groups[gid] = t;
    }
}

// (2) ONE threadgroup of 1024 threads: exclusive scan of the group counts in place (counts -> offsets); thread 0 publishes the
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

// (3) every survivor goes to groupOffset + intra-group exclusive prefix: the stable compaction (a byte copy in order when nothing
// died).
kernel void particle_compact_write(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* source [[buffer(2)]],
                                   device GPUParticle* dest [[buffer(3)]], const device uint* flags [[buffer(4)]],
                                   const device uint* groups [[buffer(5)]], uint tid [[thread_position_in_grid]],
                                   uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    const uint f    = (tid < p.capacity && flags[tid] != 0u) ? 1u : 0u;
    const uint excl = simd_prefix_exclusive_sum(f);
    if (lane == 31u) sums[sg] = excl + f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[lane] = simd_prefix_exclusive_sum(sums[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (f != 0u) dest[groups[gid] + sums[sg] + excl] = source[tid];
}

// (4) newborn `tid` lands at dest[survivors + tid]; its emitter is found by a bounded binary search (16 iterations) over
// GPUEmitter::spawnFirst (emitters[0].spawnFirst == 0 and the largest slot with spawnFirst <= tid always has spawnCount > 0).
// Births beyond the room are dropped and counted per emitter (one thread per emitter).  Thread 0 publishes the new alive word.
kernel void particle_spawn(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                           device GPUParticle* dest [[buffer(3)]], device uint* state [[buffer(6)]],
                           device atomic_uint* counters [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    const uint survivors = state[PARTICLE_STATE_SURVIVORS];
    const uint room      = p.capacity - survivors;
    if (tid < p.totalSpawn && tid < room) {
        uint lo = 0u;
        for (uint step = 32768u; step != 0u; step >>= 1u) {
            const uint probe = lo + step;
            if (probe < p.emitterCount && emitters[probe].spawnFirst <= tid) lo = probe;
        }
        particleSpawn(emitters[lo], lo, emitters[lo].firstBirthIndex + (tid - emitters[lo].spawnFirst), dest[survivors + tid]);
    }
    if (tid < p.emitterCount) {
        const uint first   = emitters[tid].spawnFirst;
        const uint count   = emitters[tid].spawnCount;
        const uint valid   = first >= room ? 0u : min(count, room - first);
        const uint dropped = count - valid;
        atomic_store_explicit(&counters[PARTICLE_COUNTER_HEADER + tid], dropped, memory_order_relaxed);
        if (dropped != 0u) atomic_fetch_add_explicit(&counters[PARTICLE_COUNTER_DROPPED], dropped, memory_order_relaxed);
    }
    if (tid == 0u) {
        const uint newAlive = p.totalSpawn >= room ? p.capacity : survivors + p.totalSpawn;
        state[PARTICLE_STATE_ALIVE] = newAlive;
        atomic_store_explicit(&counters[PARTICLE_COUNTER_ALIVE], newAlive, memory_order_relaxed);
        atomic_store_explicit(&counters[PARTICLE_COUNTER_SPAWNED], p.totalSpawn, memory_order_relaxed);
        atomic_store_explicit(&counters[PARTICLE_COUNTER_WRITTEN], 1u, memory_order_relaxed);
    }
}
