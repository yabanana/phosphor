#pragma once

// The bodies of the particle pool kernels: particles.metal instantiates the product's, particles_collide.metal adds the depth
// collision to the update, particles_corrupt.metal selects the broken variants of the negative controls.
//
// Simulated quantities are touched only through renderer/particle_math.h, which holds the arithmetic shared bit for bit with the CPU
// re-simulator (tests/test_particle_step.cpp reads these files and enforces it): no floating-point type, no division, no library
// call and no field of a particle or an emitter other than the integer ones appears here.

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

using namespace metal;
using namespace phosphor;

// The attribute slots of the entries are literals (an attribute needs a constant expression); keep them equal to the layout header.
static_assert(sizeof(GPUParticle) == 48, "GPUParticle layout");
static_assert(sizeof(GPUEmitter) == 208, "GPUEmitter layout");
static_assert(sizeof(GPUParticleParams) == 256, "GPUParticleParams layout");
static_assert(PARTICLE_MAX_GROUPS <= PARTICLE_STEP_GROUP, "the compaction scan is one group");
static_assert(PARTICLE_STEP_GROUP == 1024, "the particle kernels are written for 32 SIMD-groups of 32");
static_assert(PS_PARAMS == 0 && PS_EMITTERS == 1 && PS_SOURCE == 2 && PS_DEST == 3 && PS_FLAGS == 4 && PS_GROUPS == 5 &&
                  PS_STATE == 6 && PS_COUNTERS == 7,
              "particle kernel slots");

// The update of one particle with dt > 0; true when it survives.  Without always_inline the compiler emits a step's operator() as
// a separate function.
struct ParticleIntegrateStep {
    __attribute__((always_inline)) bool operator()(constant GPUParticleParams& p, const device GPUEmitter& e,
                                                   device GPUParticle& q) thread {
        return particleIntegrate(q, e, p.gravity[0], p.gravity[1], p.gravity[2], p.dt);
    }
};

// One thread per pool index below capacity.  Indices >= alive only write flag 0.  With dt > 0 (a uniform branch) the others run the
// step in place, an orphan (a slot beyond the table) is killed without a call; with dt = 0 nothing is written but the flag.
template <typename Step>
static inline void particleUpdateBody(constant GPUParticleParams& p, const device GPUEmitter* emitters, device GPUParticle* source,
                                      device uint* flags, device uint* groups, const device uint* state, threadgroup uint* sums,
                                      uint tid, uint gid, uint sg, uint lane, thread Step& step) {
    const uint alive = state[PARTICLE_STATE_ALIVE];
    bool survive     = false;
    if (tid < p.capacity && tid < alive) {
        if (p.dt > 0.0f) {
            device GPUParticle& q = source[tid];
            const uint slot       = particleEmitterSlot(q.emitter);
            survive               = slot < p.emitterCount && step(p, emitters[slot], q);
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

// Every survivor goes to groupOffset + intra-group exclusive prefix: the stable compaction (a byte copy in order when nothing
// died).  Reversed writes the survivors of each SIMD-group in reverse order.
template <bool Reversed>
static inline void particleCompactWriteBody(constant GPUParticleParams& p, const device GPUParticle* source, device GPUParticle* dest,
                                            const device uint* flags, const device uint* groups, threadgroup uint* sums, uint tid,
                                            uint gid, uint sg, uint lane) {
    const uint f    = (tid < p.capacity && flags[tid] != 0u) ? 1u : 0u;
    const uint excl = simd_prefix_exclusive_sum(f);
    // Every lane takes part in the reduction, so it stays outside the store's branch.
    const uint rank = Reversed ? simd_sum(f) - 1u - excl : excl;
    if (lane == 31u) sums[sg] = excl + f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[lane] = simd_prefix_exclusive_sum(sums[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (f != 0u) dest[groups[gid] + sums[sg] + rank] = source[tid];
}

// Newborn `tid` lands at dest[survivors + tid]; its emitter is found by a bounded binary search (16 iterations) over
// GPUEmitter::spawnFirst (emitters[0].spawnFirst == 0 and the largest slot with spawnFirst <= tid always has spawnCount > 0).
// Births beyond the room are dropped and, with CountDrops, counted per emitter (one thread per emitter).  Thread 0 publishes the
// new alive word.
template <bool CountDrops>
static inline void particleSpawnBody(constant GPUParticleParams& p, const device GPUEmitter* emitters, device GPUParticle* dest,
                                     device uint* state, device atomic_uint* counters, uint tid) {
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
        const uint dropped = CountDrops ? count - valid : 0u;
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
