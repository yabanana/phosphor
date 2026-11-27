#pragma once
// F16 ticket 35a: the particle lighting model of owner E5 (decision 08; spec approximation 11), normative for
// shaders/particles_light.metal (the lit record) and shaders/particles_raster.metal (the shaded colour).  Shared C++ / MSL,
// scalars only; every function body starts with PHOSPHOR_FP_STRICT, so the doctests (tests/test_particle_light.cpp) run the
// arithmetic the shaders compile.  No division (the two reciprocals are constants).  The independent reference is
// tools/f16_particles_reference.py (--light), written from the ticket's text, never from this file.
//   light    per channel: E_sun x V / (4 pi) + Lbar; Lbar = (sum of the six axis irradiances) / (6 pi) with GI, else the
//            declared environment radiance; V = 1 without RT (declared), else one lite any-hit ray towards the sun
//   shaded   per channel: colour x (lit ? light : 1) + colour x emissiveStrength; an unlit emitter of emissive strength 0
//            gives colour exactly (x * 1 = x and x + 0 = x in IEEE arithmetic)
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PARTICLE_LIGHT_FN static __attribute__((unused))
#else
#define PARTICLE_LIGHT_FN inline
#endif

namespace phosphor {

/// 1 / (4 pi): the isotropic phase function (the froxel fog of renderer/fog_gi.h with anisotropy 0).
PHOSPHOR_GPU_CONSTANT float PARTICLE_INV_FOUR_PI = 0.0795774715f;
/// 1 / (6 pi): the order-0 radiance of six axis irradiances (renderer/fog_gi.h).
PHOSPHOR_GPU_CONSTANT float PARTICLE_INV_SIX_PI = 0.0530516477f;
/// The far end of the sun ray, m (the fog's maxTraceDistance).
PHOSPHOR_GPU_CONSTANT float PARTICLE_SUN_TRACE_DISTANCE = 1.0e6f;

/// One channel of the incident light per unit albedo: (sunIrradiance x visibility) / (4 pi) + ambient.
PARTICLE_LIGHT_FN float particleLightChannel(float sunIrradiance, float visibility, float ambient) {
    PHOSPHOR_FP_STRICT
    return (sunIrradiance * visibility) * PARTICLE_INV_FOUR_PI + ambient;
}

/// The order-0 radiance of the six axis irradiances (+x, -x, +y, -y, +z, -z): their sum, left to right, / (6 pi).
PARTICLE_LIGHT_FN float particleAxisMean(float ePosX, float eNegX, float ePosY, float eNegY, float ePosZ, float eNegZ) {
    PHOSPHOR_FP_STRICT
    return (((((ePosX + eNegX) + ePosY) + eNegY) + ePosZ) + eNegZ) * PARTICLE_INV_SIX_PI;
}

/// One channel of the shaded radiance: colour x (lit ? light : 1) + colour x emissiveStrength.
PARTICLE_LIGHT_FN float particleShadedColour(float colour, float light, bool lit, float emissiveStrength) {
    PHOSPHOR_FP_STRICT
    return colour * (lit ? light : 1.0f) + colour * emissiveStrength;
}

} // namespace phosphor

#undef PARTICLE_LIGHT_FN
