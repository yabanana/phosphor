#pragma once
// F16 ticket 35b: INERT STUB of the particle fog and soft-fade model (the red step of brief 35b): the declarations of item 1 with bodies
// that compute nothing.  Replaced by the real text in the portable step.
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PARTICLE_FOG_FN static __attribute__((unused))
#else
#define PARTICLE_FOG_FN inline
#endif

namespace phosphor {

PARTICLE_FOG_FN float particleFogColour(float colour, float, float, bool) {
    PHOSPHOR_FP_STRICT
    return colour;
}

PARTICLE_FOG_FN u32 particleFogPixel(float, float, float, u32) {
    PHOSPHOR_FP_STRICT
    return 0u;
}

PARTICLE_FOG_FN float particleSoftFade(float, float, float, float) {
    PHOSPHOR_FP_STRICT
    return 1.0f;
}

} // namespace phosphor

#undef PARTICLE_FOG_FN
