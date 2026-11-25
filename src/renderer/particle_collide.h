#pragma once

// F16.3 (ticket 34), RED STUB: the signatures of the collision maths with inert bodies (false / nothing).  The next commit replaces
// this file with the shared C++ / MSL implementation.

#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 PS_DEPTH_COPY = 0;
PHOSPHOR_GPU_CONSTANT u32 PS_NORMAL_GUIDE = 1;
PHOSPHOR_GPU_CONSTANT u32 PS_TEXTURE_BIND_COUNT = 2;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_COLLIDED = 6;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_PARAM_COLLIDE_GUIDE = 16;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COLLIDE_TAP = 2;
PHOSPHOR_GPU_CONSTANT float PARTICLE_COLLIDE_MIN_LENGTH = 1e-12f;

inline bool particleCollidePixel(const GPUParticleParams&, const float*, u32&, u32&) { return false; }
inline void particleCollideNdc(const GPUParticleParams&, u32, u32, float&, float&) {}
inline bool particleCollideSurface(const GPUParticleParams&, u32, u32, float, float*) { return false; }
inline bool particleCollideUnit(float, float, float, float*) { return false; }
inline bool particleCollideTapNormal(const float*, const float*, const float*, float*) { return false; }
inline void particleCollideOrient(const GPUParticleParams&, u32, u32, const float*, float*) {}
inline bool particleCollide(const float*, float*, float*, float, const float*, const float*, float, float, float) { return false; }
inline bool particleCollidePlane(const float*, float*, float*, float, float, float, float, float) { return false; }

} // namespace phosphor
