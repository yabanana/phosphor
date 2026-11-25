// particles_corrupt.metal -- F16 ticket 31b: the two negative-control kernels of --debug-particles-corrupt order|drop.
//
// Each kernel is a copy of its shaders/particles.metal kernel with ONE change, pinned by tests/test_particle_check.cpp (case c): an
// edit of a base kernel by tickets 32 / 34 / 35a must be copied here.  They are requested only with the switch (never archived,
// never in a product run); `seed` changes no kernel (the host uploads the emitter table with seed + 1).
//   particle_compact_write_reversed  the survivors of each SIMD-group are written in reverse order (an unstable compaction)
//   particle_spawn_uncounted         the per-emitter drop count is stored as 0 and DROPPED gets no add (the sum check of
//                                    ParticleStepControl::consume stays consistent)

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

using namespace metal;
using namespace phosphor;

static_assert(PS_PARAMS == 0 && PS_EMITTERS == 1 && PS_SOURCE == 2 && PS_DEST == 3 && PS_FLAGS == 4 && PS_GROUPS == 5 &&
                  PS_STATE == 6 && PS_COUNTERS == 7,
              "particle kernel slots");

// Copy of particle_compact_write: the store reads (n - 1 - excl) instead of excl.
kernel void particle_compact_write_reversed(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* source [[buffer(2)]],
                                            device GPUParticle* dest [[buffer(3)]], const device uint* flags [[buffer(4)]],
                                            const device uint* groups [[buffer(5)]], uint tid [[thread_position_in_grid]],
                                            uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    const uint f    = (tid < p.capacity && flags[tid] != 0u) ? 1u : 0u;
    const uint excl = simd_prefix_exclusive_sum(f);
    const uint n    = simd_sum(f);
    if (lane == 31u) sums[sg] = excl + f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[lane] = simd_prefix_exclusive_sum(sums[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (f != 0u) dest[groups[gid] + sums[sg] + (n - 1u - excl)] = source[tid];
}

// Copy of particle_spawn: the per-emitter drop block stores 0.
kernel void particle_spawn_uncounted(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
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
    if (tid < p.emitterCount)
        atomic_store_explicit(&counters[PARTICLE_COUNTER_HEADER + tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        const uint newAlive = p.totalSpawn >= room ? p.capacity : survivors + p.totalSpawn;
        state[PARTICLE_STATE_ALIVE] = newAlive;
        atomic_store_explicit(&counters[PARTICLE_COUNTER_ALIVE], newAlive, memory_order_relaxed);
        atomic_store_explicit(&counters[PARTICLE_COUNTER_SPAWNED], p.totalSpawn, memory_order_relaxed);
        atomic_store_explicit(&counters[PARTICLE_COUNTER_WRITTEN], 1u, memory_order_relaxed);
    }
}
