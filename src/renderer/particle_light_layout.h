#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 35a -- contract of the particle lighting kernels (shaders/particles_light.metal) and the host
// (platform/metal/particle_passes.cpp), shared by C++ and MSL like particle_layout.h: the argument-table slots of
// particle_light / particle_light_rt and their group size.  No struct (GPUParticleLit is gpu_types.h's, ticket 02).
//
// "Particle lighting" (one compute pass after "Particle order", or after "Particle step" with --particle-sort off): ONE dispatch
// of ceil(capacity / PARTICLE_LIGHT_GROUP) threadgroups; thread i writes GPUParticleLit i for the alive particle at pool index i
// (indices >= alive write nothing; an unlit particle gets the zero record).  particle_light_rt adds one lite any-hit shadow ray
// towards the sun (RtPayloadLite, rt_alpha_lite linked).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

namespace phosphor {

// --- Argument-table slots (one table per frame slot, "Particle lighting arguments") ----------------------------------
PHOSPHOR_GPU_CONSTANT u32 PL_PARAMS       = 0;  // GPUParticleParams (constant): sun words, environment, flags, capacity, emitterCount
PHOSPHOR_GPU_CONSTANT u32 PL_EMITTERS     = 1;  // GPUEmitter[emitterCount]
PHOSPHOR_GPU_CONSTANT u32 PL_POOL         = 2;  // GPUParticle[]: the pool this frame's step wrote
PHOSPHOR_GPU_CONSTANT u32 PL_STATE        = 3;  // the persistent state words (PARTICLE_STATE_ALIVE, renderer/particle_layout.h)
PHOSPHOR_GPU_CONSTANT u32 PL_LIT          = 4;  // GPUParticleLit[capacity]: "Particle lit records", written
PHOSPHOR_GPU_CONSTANT u32 PL_PROBE_GRID   = 5;  // GPUProbeGridParams (constant; a zero record without GI)
PHOSPHOR_GPU_CONSTANT u32 PL_PROBE_STATES = 6;  // GPUProbeState[] (the lit records stand in without GI: never read)
PHOSPHOR_GPU_CONSTANT u32 PL_SLOT_COUNT   = 7;  // u32 (constant): SceneStore::slotCapacity(), particle_light_rt only
PHOSPHOR_GPU_CONSTANT u32 PL_INSTANCES    = 8;  // GPUInstance[], particle_light_rt only
PHOSPHOR_GPU_CONSTANT u32 PL_TLAS         = 9;  // the instance acceleration structure (RtConsumer::bind), particle_light_rt only
PHOSPHOR_GPU_CONSTANT u32 PL_IFT          = 10; // the slot's intersection function table (RtConsumer::bind), particle_light_rt only
PHOSPHOR_GPU_CONSTANT u32 PL_BUFFER_BIND_COUNT = 11;
PHOSPHOR_GPU_CONSTANT u32 PL_TEX_IRRADIANCE    = 0; // DDGI irradiance atlas of this frame (a dummy texture without GI: never read)
PHOSPHOR_GPU_CONSTANT u32 PL_TEX_MOMENTS       = 1; // DDGI moments atlas of this frame (the same dummy without GI)
PHOSPHOR_GPU_CONSTANT u32 PL_TEXTURE_BIND_COUNT = 2;

// --- Group size -------------------------------------------------------------------------------------------------------
/// particle_light / particle_light_rt: one thread per pool index, PARTICLE_LIGHT_GROUP per threadgroup (two SIMD-groups).
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_LIGHT_GROUP = 64;

} // namespace phosphor
