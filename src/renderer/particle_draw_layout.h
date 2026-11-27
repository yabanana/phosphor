#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 33b -- contract of the particle raster, shared by C++ and MSL like particle_layout.h: the buffers of the particle draw
// in "Transparency arguments" (ticket 02's numbers: renderer/transparency_bindings.h says "the particle draw rebinds 6-10"; 13 and 14
// are 02's TF_PARTICLE_DRAW_RANGE / TF_PARTICLE_DRAWN), the argument-table slots of the one-thread kernel particle_draw_args, the
// "Particle draw arguments" region at the end of "Particle order lists" (its offset: renderer/particle_draw_rules.h) and the 2D mesh
// grid of the draw.  No struct but the grid triple (GPUParticleDrawRange is gpu_types.h's).
//
//   particle_draw_args  one thread, the last dispatch of "Particle order" (--particle-sort on) or of "Particle step" (--particle-sort
//                       off): reads PARTICLE_STATE_ALIVE, writes the indirect mesh arguments and the range record (base 0, count =
//                       alive: directive R12, no per-frame particle cap).
//   particle_mesh       no object stage, PARTICLE_GROUP threads per mesh threadgroup, 4 vertices and 2 triangles per thread, the
//                       grid particleGridArgs(count): 2D, at most PARTICLE_GRID_X_MAX threadgroups per row (CLAUDE.md: a 1D mesh grid
//                       of ~700K threadgroups drew part of the scene).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparency_bindings.h"

#ifdef __METAL_VERSION__
#define PARTICLE_DRAW_FN static inline __attribute__((unused))
#else
#define PARTICLE_DRAW_FN [[nodiscard]] inline
#endif

namespace phosphor {

// --- the particle draw's buffers of "Transparency arguments" (ticket 02: the particle draw rebinds 6-10) --------------------
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_POOL     = 6;  // GPUParticle[]: the pool the last executed step wrote
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_LIT      = 7;  // GPUParticleLit[] (ticket 35a; unbound by ticket 33b)
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_ORDER    = 8;  // u32[]: the draw-order list of ticket 32 (the identity with --particle-sort off)
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_PARAMS   = 9;  // GPUParticleParams: viewRow, nearPlane, emitterCount, corrupt
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_EMITTERS = 10; // GPUEmitter[emitterCount]

// --- particle_draw_args (one argument table per frame slot, "Particle draw args arguments") -----------------------------------
PHOSPHOR_GPU_CONSTANT u32 PD_STATE  = 0; // the persistent state words (PARTICLE_STATE_ALIVE, renderer/particle_layout.h)
PHOSPHOR_GPU_CONSTANT u32 PD_ARGS   = 1; // u32[4]: the indirect mesh arguments (x, y, z) and a zero word
PHOSPHOR_GPU_CONSTANT u32 PD_RANGE  = 2; // GPUParticleDrawRange
PHOSPHOR_GPU_CONSTANT u32 PD_PARAMS = 3; // GPUParticleParams (capacity)
PHOSPHOR_GPU_CONSTANT u32 PD_BUFFER_BIND_COUNT = 4;

// --- "Particle draw arguments": PARTICLE_DRAW_REGION_BYTES at the end of "Particle order lists", zeroed at allocation -----------
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_DRAW_RANGE_OFFSET = 16; // the range record after the four argument words
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_DRAW_REGION_BYTES = 32;
/// TF_PARTICLE_DRAWN: device atomic_uint[PARTICLE_DRAWN_WORDS] per frame slot, word 0 = the particles particle_mesh emitted (ticket 02).
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_DRAWN_WORDS = 4;

// --- the mesh grid ---------------------------------------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_GROUP_SHIFT    = 5;     // PARTICLE_GROUP = 32 threads per mesh threadgroup
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_GRID_X_MAX     = 32768; // threadgroups per grid row (shaders/meshlet.metal's bound)
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_GRID_X_SHIFT   = 15;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_MESH_VERTICES  = 128;   // PARTICLE_GROUP x the 4 corners of a quad
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_MESH_TRIANGLES = 64;    // PARTICLE_GROUP x PARTICLE_TRIANGLES_PER_PARTICLE

/// The threadgroups of the indirect mesh draw (MTLDispatchThreadgroupsIndirectArguments).
struct ParticleGridArgs {
    u32 x;
    u32 y;
    u32 z;
};

/// The 2D grid of `n` drawn entries: groups = ceil(n / PARTICLE_GROUP), {min(groups, PARTICLE_GRID_X_MAX), ceil(groups /
/// PARTICLE_GRID_X_MAX), 1}; n = 0 gives {0, 0, 1} (nothing is launched).  Shifts and masks only (no overflow for any u32 n).
PARTICLE_DRAW_FN ParticleGridArgs particleGridArgs(u32 n) {
    const u32 groups = (n >> PARTICLE_GROUP_SHIFT) + ((n & (PARTICLE_GROUP - 1u)) != 0u ? 1u : 0u);
    const u32 rows   = (groups >> PARTICLE_GRID_X_SHIFT) + ((groups & (PARTICLE_GRID_X_MAX - 1u)) != 0u ? 1u : 0u);
    return ParticleGridArgs{groups < PARTICLE_GRID_X_MAX ? groups : PARTICLE_GRID_X_MAX, rows, 1u};
}

PHOSPHOR_STATIC_ASSERT((1u << PARTICLE_GROUP_SHIFT) == PARTICLE_GROUP, "particle mesh group shift");
PHOSPHOR_STATIC_ASSERT((1u << PARTICLE_GRID_X_SHIFT) == PARTICLE_GRID_X_MAX, "particle grid row shift");
PHOSPHOR_STATIC_ASSERT(PARTICLE_MESH_VERTICES == PARTICLE_GROUP * 4u, "four corners per particle");
PHOSPHOR_STATIC_ASSERT(PARTICLE_MESH_TRIANGLES == PARTICLE_GROUP * PARTICLE_TRIANGLES_PER_PARTICLE, "two triangles per particle");
PHOSPHOR_STATIC_ASSERT(TF_PARTICLE_POOL == MR_MESHLETS && TF_PARTICLE_LIT == MR_MESHLET_VERTICES && TF_PARTICLE_ORDER == MR_MESHLET_TRIANGLES &&
                           TF_PARTICLE_PARAMS == MR_BOUNDS && TF_PARTICLE_EMITTERS == MR_PARAMS,
                       "the particle draw rebinds the meshlet slots 6-10 (ticket 02)");
PHOSPHOR_STATIC_ASSERT(PARTICLE_DRAW_RANGE_OFFSET + 16u == PARTICLE_DRAW_REGION_BYTES, "four argument words, then the 16-byte range");

} // namespace phosphor

#undef PARTICLE_DRAW_FN
