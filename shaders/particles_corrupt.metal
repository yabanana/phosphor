// particles_corrupt.metal -- the two negative-control kernels of --debug-particles-corrupt order|drop.
//
// Each one selects the broken variant of a body of particle_step_body.h.  They are requested only with the switch (never archived,
// never in a product run); `seed` changes no kernel (the host uploads the emitter table with seed + 1).
//   particle_compact_write_reversed  the survivors of each SIMD-group are written in reverse order (an unstable compaction)
//   particle_spawn_uncounted         the per-emitter drop count is stored as 0 and DROPPED gets no add (the sum check of
//                                    ParticleStepControl::consume stays consistent)

#include "particle_step_body.h"

kernel void particle_compact_write_reversed(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* source [[buffer(2)]],
                                            device GPUParticle* dest [[buffer(3)]], const device uint* flags [[buffer(4)]],
                                            const device uint* groups [[buffer(5)]], uint tid [[thread_position_in_grid]],
                                            uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    particleCompactWriteBody<true>(p, source, dest, flags, groups, sums, tid, gid, sg, lane);
}

kernel void particle_spawn_uncounted(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                                     device GPUParticle* dest [[buffer(3)]], device uint* state [[buffer(6)]],
                                     device atomic_uint* counters [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    particleSpawnBody<false>(p, emitters, dest, state, counters, tid);
}
