#pragma once
// F16 ticket 33a: the particle appearance contract, RED STUB (the contract itself follows in the next commit of the ticket).
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PARTICLE_LOOK_FN static __attribute__((unused))
#define PARTICLE_LOOK_DEV device
#else
#define PARTICLE_LOOK_FN inline
#define PARTICLE_LOOK_DEV
#endif

namespace phosphor {

/// The corners of one particle quad (two triangles).
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_QUAD_CORNERS = 4;

struct ParticleTint {
    float r;
    float g;
    float b;
    float a;
};

struct ParticleRow {
    float r;
    float g;
    float b;
    float t;
};

PARTICLE_LOOK_FN float particleLifeFraction(float /*age*/, float /*lifetime*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN float particleMix(float /*a*/, float /*b*/, float /*f*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN float particleRadius(float /*size*/, float /*sizeStart*/, float /*sizeEnd*/, float /*f*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN ParticleTint particleTint(const PARTICLE_LOOK_DEV GPUEmitter& /*e*/, float /*f*/) {
    PHOSPHOR_FP_STRICT
    return ParticleTint{0.0f, 0.0f, 0.0f, 0.0f};
}

PARTICLE_LOOK_FN bool particleDrawn(float /*rx*/, float /*ry*/, float /*rz*/, float /*rw*/, float /*x*/, float /*y*/, float /*z*/,
                                    float /*nearPlane*/) {
    PHOSPHOR_FP_STRICT
    return false;
}

PARTICLE_LOOK_FN float particleCornerU(u32 /*c*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN float particleCornerV(u32 /*c*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN float particleCornerAxis(float /*centre*/, float /*radius*/, float /*right*/, float /*up*/, float /*su*/, float /*sv*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN bool particleCovered(float /*u*/, float /*v*/) {
    PHOSPHOR_FP_STRICT
    return false;
}

PARTICLE_LOOK_FN float particleCoverage(float /*u*/, float /*v*/) {
    PHOSPHOR_FP_STRICT
    return 0.0f;
}

PARTICLE_LOOK_FN ParticleRow particleRow(ParticleTint /*tint*/, float /*w*/, u32 /*emitterFlags*/) {
    PHOSPHOR_FP_STRICT
    return ParticleRow{0.0f, 0.0f, 0.0f, 0.0f};
}

} // namespace phosphor

#undef PARTICLE_LOOK_FN
#undef PARTICLE_LOOK_DEV
