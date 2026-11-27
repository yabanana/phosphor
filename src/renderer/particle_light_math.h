#pragma once
// F16 ticket 35a: STUB of the particle lighting model (red step: inert bodies; the real text lands with the portable step).
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT float PARTICLE_INV_FOUR_PI = 0.0f;
PHOSPHOR_GPU_CONSTANT float PARTICLE_INV_SIX_PI = 0.0f;
PHOSPHOR_GPU_CONSTANT float PARTICLE_SUN_TRACE_DISTANCE = 0.0f;

inline float particleLightChannel(float, float, float) { return 0.0f; }
inline float particleAxisMean(float, float, float, float, float, float) { return 0.0f; }
inline float particleShadedColour(float, float, bool, float) { return 0.0f; }

} // namespace phosphor
