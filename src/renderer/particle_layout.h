#pragma once

// ---------------------------------------------------------------------------
// F16.3 (ticket 31a) -- contract between the particle pool kernels (shaders/particles.metal) and the host
// (platform/metal/particle_passes, renderer/particle_step_control).  Shared by C++ and MSL like gpu_scene_layout.h: argument
// table slots, group sizes, the persistent state words and the counter words.  No struct (the structs are in gpu_types.h).
//
// One "Particle step" pass, four kernels, every dispatch encoded every step (the CPU command count is constant, O8):
//   particle_update         dispatchThreadgroups(ceil(capacity / 1024), 1024 threads)
//   particle_compact_scan   dispatchThreadgroups(1, 1024 threads)
//   particle_compact_write  dispatchThreadgroups(ceil(capacity / 1024), 1024 threads)
//   particle_spawn          dispatchThreadgroups(ceil(max(capacity, emitterCount) / 64), 64 threads)
// Between consecutive dispatches: Dispatch -> Dispatch barrier (S5).
// ---------------------------------------------------------------------------

#include "renderer/gpu_scene_layout.h"
#include "renderer/gpu_types.h"

namespace phosphor {

// --- Argument-table slots of the four kernels -----------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 PS_PARAMS = 0;   // GPUParticleParams (constant)
PHOSPHOR_GPU_CONSTANT u32 PS_EMITTERS = 1; // GPUEmitter[emitterCount]
PHOSPHOR_GPU_CONSTANT u32 PS_SOURCE = 2;   // pool read this step, updated in place
PHOSPHOR_GPU_CONSTANT u32 PS_DEST = 3;     // pool written this step
PHOSPHOR_GPU_CONSTANT u32 PS_FLAGS = 4;    // u32[capacity]: 1 = survivor
PHOSPHOR_GPU_CONSTANT u32 PS_GROUPS = 5;   // u32 per group: survivor counts, then (after the scan) group offsets
PHOSPHOR_GPU_CONSTANT u32 PS_STATE = 6;    // persistent words (PARTICLE_STATE_*)
PHOSPHOR_GPU_CONSTANT u32 PS_COUNTERS = 7; // this frame slot's counter words (PARTICLE_COUNTER_*)
PHOSPHOR_GPU_CONSTANT u32 PS_BUFFER_BIND_COUNT = 8;

// --- Group sizes ----------------------------------------------------------------------------------------------------
/// particle_update / particle_compact_write: one thread per pool index, 1024 per group (32 SIMD-groups of 32).
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_STEP_GROUP = SCENE_CULL_GROUP;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_STEP_GROUP_SHIFT = 10;
/// particle_spawn: one thread per newborn / per emitter.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_SPAWN_GROUP = 64;
/// Groups of the largest pool: the compaction scan is ONE group of PARTICLE_STEP_GROUP threads.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_MAX_GROUPS = PARTICLE_CAPACITY_MAX >> PARTICLE_STEP_GROUP_SHIFT;

// --- Persistent state words (shared buffer, zeroed at activation) ---------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_STATE_ALIVE = 0;     // alive after the last executed step
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_STATE_SURVIVORS = 1; // survivors of this step
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_STATE_WORDS = 4;

// --- Counter words (one shared buffer per frame slot, read by the CPU after the frame) ------------------------------
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_ALIVE = 0;     // alive after this step
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_SURVIVORS = 1;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_DIED = 2;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_SPAWNED = 3;   // the step's totalSpawn, dropped births included
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_DROPPED = 4;   // sum of the per-emitter drops
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_WRITTEN = 5;   // 1 once the last kernel ran
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_HEADER = 8;    // dropped[e] at HEADER + e
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_WORDS = PARTICLE_COUNTER_HEADER + PARTICLE_EMITTER_SLOTS;

PHOSPHOR_STATIC_ASSERT((1u << PARTICLE_STEP_GROUP_SHIFT) == PARTICLE_STEP_GROUP, "particle step group shift");
PHOSPHOR_STATIC_ASSERT(PARTICLE_MAX_GROUPS <= PARTICLE_STEP_GROUP, "the compaction scan is one group of PARTICLE_STEP_GROUP threads");
PHOSPHOR_STATIC_ASSERT(PARTICLE_CAPACITY_MAX % PARTICLE_STEP_GROUP == 0, "the largest pool is a whole number of groups");

} // namespace phosphor
