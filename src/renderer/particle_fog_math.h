#pragma once
// F16 ticket 35b: the particle fog and soft-fade model of decisions 05 and 08, normative for shaders/particles_raster.metal.  Shared
// C++ / MSL, scalars only; every function body starts with PHOSPHOR_FP_STRICT, so the doctests (tests/test_particle_fog.cpp) run the
// arithmetic the shader compiles.  The independent reference is tools/f16_particles_reference.py (--fog, --soft), written from the
// ticket's text, never from this file.
//   fog colour  per channel, once per particle at its centre (particle_mesh): C T + I for an alpha emitter, C T for an additive one (no
//               in-scatter term: decision 05, support id additive_particles_add_no_in_scatter); particle_fs multiplies it by a, so the
//               rows are (a (C T + I), 1 - a) and (a C T, 1); (I, T) = fogLookup (shaders/fog_lookup.h, ticket 17)
//   fog pixel   the pixel of the render size holding the centre's projection: floor((ndc + 1) / 2 n) along x, floor((1 - ndc) / 2 n)
//               along y (NDC y up, pixel rows down), clamped to [0, n - 1]; fogLookup adds the half pixel itself
//   soft fade   saturate((d_scene - d_fragment) / softDistance), d_scene = nearPlane / z (z = the opaque depth copy's raw reverse-Z
//               value at the fragment's pixel: the reverse-Z infinite projection), d_fragment = 1 / position.w; 1 when z <= 0 (no
//               surface) or softDistance <= 0 (no soft fade); particle_fs multiplies the coverage w by it (a = opacity w fade)
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PARTICLE_FOG_FN static __attribute__((unused))
#else
#define PARTICLE_FOG_FN inline
#endif

namespace phosphor {

/// One channel of the fogged colour at the particle centre: colour T + I for an alpha emitter, colour T for an additive one.
PARTICLE_FOG_FN float particleFogColour(float colour, float transmittance, float inScatter, bool additive) {
    PHOSPHOR_FP_STRICT
    return additive ? colour * transmittance : colour * transmittance + inScatter;
}

/// One pixel coordinate of the centre's projection: clip coordinate `c`, clip `w` (the view depth, > 0 for a drawn particle), sign `s`
/// (1 along x, -1 along y), extent `n`: floor((((c / w) s + 1) / 2) n) clamped to [0, n - 1]; 0 for n = 0 or a NaN.
PARTICLE_FOG_FN u32 particleFogPixel(float c, float w, float s, u32 n) {
    PHOSPHOR_FP_STRICT
    const float x = (((c / w) * s + 1.0f) * 0.5f) * static_cast<float>(n);
    if (n == 0u || !(x >= 0.0f)) return 0u;
    return x >= static_cast<float>(n) ? n - 1u : static_cast<u32>(x);
}

/// The soft-fade factor: saturate((nearPlane / z - 1 / positionW) / softDistance); 1 when z <= 0 (no surface behind the fragment) or
/// softDistance <= 0; 0 for a NaN.
PARTICLE_FOG_FN float particleSoftFade(float z, float nearPlane, float positionW, float softDistance) {
    PHOSPHOR_FP_STRICT
    if (!(z > 0.0f) || !(softDistance > 0.0f)) return 1.0f;
    const float gap = (nearPlane / z - 1.0f / positionW) / softDistance;
    if (!(gap > 0.0f)) return 0.0f;
    return gap < 1.0f ? gap : 1.0f;
}

} // namespace phosphor

#undef PARTICLE_FOG_FN
