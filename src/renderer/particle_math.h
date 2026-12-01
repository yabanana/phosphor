#pragma once

// ---------------------------------------------------------------------------
// F16.3 (ticket 30) -- the particle step contract's arithmetic, compiled by C++ (renderer/particle_resim.cpp, the unit
// tests) and by MSL (the particle kernels of ticket 31a) from this single source, like cull_math.h.  Scalars only.
//
// Particle arithmetic is restricted to + - *, comparisons, integer operations, exact u32 -> float conversion and the
// correctly rounded square root (PHOSPHOR_SQRT): no division, no exp / pow / sin / cos / normalize / length on the
// particle path (tests/test_particle_math.cpp reads this file and enforces it, and that every function body starts with
// PHOSPHOR_FP_STRICT).  Contraction is off in every function (no FMA), so the CPU re-simulator and the GPU kernel compute
// the same bits for the same inputs.
//
// Channels of particleUnit (the random stream of one particle, keyed by the emitter seed and the birth index):
//    0 speed jitter        1 lifetime            2 size jitter
//    3, 4, 5 BOX position (x, y, z)
//    16 + 3t + {0, 1, 2}   SPHERE position, rejection try t < 8      (24 channels, 16 .. 39)
//    16 + 2t + {0, 1}      DISC position, rejection try t < 8        (shape is exclusive, 16 .. 31)
//    48 + 2t + {0, 1}      cone direction (a, b) in the unit disc, rejection try t < 8   (48 .. 63)
//
// GPUParticle::emitter holds the emitter slot (bits 0-15) and the low 16 bits of the emitter generation (bits 16-31).
// ---------------------------------------------------------------------------

#include "renderer/cull_math.h"

// cull_math.h undefines its linkage and address-space macros at its end: these have the same meaning.
#ifdef __METAL_VERSION__
#define PARTICLE_FN static __attribute__((unused))
#define PARTICLE_DEV device
#define PARTICLE_THREAD thread
#else
#define PARTICLE_FN inline
#define PARTICLE_DEV
#define PARTICLE_THREAD
#endif

namespace phosphor {

/// Rejection tries of the SPHERE, DISC and cone sampling.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_SAMPLE_TRIES = 8;
/// First channel of the shape-position tries and of the cone-direction tries.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_CHANNEL_SHAPE = 16;
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_CHANNEL_CONE = 48;

/// Counter-based integer mix of (seed, index, channel): three rounds of the lowbias32 finaliser, one input per round.
PARTICLE_FN u32 particleHash(u32 seed, u32 index, u32 channel) {
    PHOSPHOR_FP_STRICT
    u32 x = seed ^ 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    x ^= index;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    x ^= channel * 0x85ebca6bu;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/// u(c) = float(hash >> 8) * 2^-24, in [0, 1 - 2^-24] (the conversion and the product are exact).
PARTICLE_FN float particleUnit(u32 seed, u32 birthIndex, u32 channel) {
    PHOSPHOR_FP_STRICT
    return float(particleHash(seed, birthIndex, channel) >> 8) * 0.000000059604644775390625f;
}

/// Emitter slot (bits 0-15) of GPUParticle::emitter.
PARTICLE_FN u32 particleEmitterSlot(u32 word) {
    PHOSPHOR_FP_STRICT
    return word & 0xffffu;
}

/// Generation (low 16 bits, bits 16-31) of GPUParticle::emitter.
PARTICLE_FN u32 particleEmitterGeneration(u32 word) {
    PHOSPHOR_FP_STRICT
    return word >> 16;
}

/// GPUParticle::emitter of a particle born from `slot` at `generation` (only the low 16 bits are kept).
PARTICLE_FN u32 particleEmitterWord(u32 slot, u32 generation) {
    PHOSPHOR_FP_STRICT
    return (slot & 0xffffu) | ((generation & 0xffffu) << 16);
}

/// Orphan test of step rule 1: the emitter slot is not EMITTER_FLAG_VALID or its generation (low 16 bits) differs.
PARTICLE_FN bool particleOrphan(u32 word, const PARTICLE_DEV GPUEmitter& slotEmitter) {
    PHOSPHOR_FP_STRICT
    if ((slotEmitter.flags & EMITTER_FLAG_VALID) == 0u) return true;
    return particleEmitterGeneration(word) != (slotEmitter.generation & 0xffffu);
}

/// Local sample position (3 floats) by shape: POINT the origin; BOX extent * (2u - 1); SPHERE and DISC by rejection in the
/// cube / square (radius extent[0], at most PARTICLE_SAMPLE_TRIES tries, all rejected: the origin).
PARTICLE_FN void particleSamplePosition(const PARTICLE_DEV GPUEmitter& e, u32 birthIndex, PARTICLE_THREAD float* out) {
    PHOSPHOR_FP_STRICT
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    if (e.shape == EMITTER_SHAPE_BOX) {
        out[0] = e.shapeExtent[0] * (2.0f * particleUnit(e.seed, birthIndex, 3u) - 1.0f);
        out[1] = e.shapeExtent[1] * (2.0f * particleUnit(e.seed, birthIndex, 4u) - 1.0f);
        out[2] = e.shapeExtent[2] * (2.0f * particleUnit(e.seed, birthIndex, 5u) - 1.0f);
    } else if (e.shape == EMITTER_SHAPE_SPHERE) {
        for (u32 t = 0; t < PARTICLE_SAMPLE_TRIES; ++t) {
            const u32   c  = PARTICLE_CHANNEL_SHAPE + 3u * t;
            const float px = 2.0f * particleUnit(e.seed, birthIndex, c + 0u) - 1.0f;
            const float py = 2.0f * particleUnit(e.seed, birthIndex, c + 1u) - 1.0f;
            const float pz = 2.0f * particleUnit(e.seed, birthIndex, c + 2u) - 1.0f;
            if (px * px + py * py + pz * pz <= 1.0f) {
                out[0] = px * e.shapeExtent[0];
                out[1] = py * e.shapeExtent[0];
                out[2] = pz * e.shapeExtent[0];
                break;
            }
        }
    } else if (e.shape == EMITTER_SHAPE_DISC) {
        for (u32 t = 0; t < PARTICLE_SAMPLE_TRIES; ++t) {
            const u32   c  = PARTICLE_CHANNEL_SHAPE + 2u * t;
            const float px = 2.0f * particleUnit(e.seed, birthIndex, c + 0u) - 1.0f;
            const float py = 2.0f * particleUnit(e.seed, birthIndex, c + 1u) - 1.0f;
            if (px * px + py * py <= 1.0f) {
                out[0] = px * e.shapeExtent[0];
                out[1] = py * e.shapeExtent[0];
                break;
            }
        }
    }
}

/// Unit direction in the cone of half angle spreadAngle around local +Z: d = (a s, b s, sqrt(1 - (a^2 + b^2) s^2)) with
/// s = sinSpread and (a, b) uniform in the unit disc (rejection, (0, 0) when all tries are rejected).
PARTICLE_FN void particleSampleCone(const PARTICLE_DEV GPUEmitter& e, u32 birthIndex, PARTICLE_THREAD float* d) {
    PHOSPHOR_FP_STRICT
    float a = 0.0f;
    float b = 0.0f;
    for (u32 t = 0; t < PARTICLE_SAMPLE_TRIES; ++t) {
        const u32   c  = PARTICLE_CHANNEL_CONE + 2u * t;
        const float qa = 2.0f * particleUnit(e.seed, birthIndex, c + 0u) - 1.0f;
        const float qb = 2.0f * particleUnit(e.seed, birthIndex, c + 1u) - 1.0f;
        if (qa * qa + qb * qb <= 1.0f) {
            a = qa;
            b = qb;
            break;
        }
    }
    const float s = e.sinSpread;
    d[0]          = a * s;
    d[1]          = b * s;
    d[2]          = PHOSPHOR_SQRT(PHOSPHOR_MAX(0.0f, 1.0f - (a * a + b * b) * s * s));
}

/// Step rule 3 and 4: the newborn `p` of emitter slot `slot` with birth index `birthIndex` (age 0, flags 0).
PARTICLE_FN void particleSpawn(const PARTICLE_DEV GPUEmitter& e, u32 slot, u32 birthIndex, PARTICLE_DEV GPUParticle& p) {
    PHOSPHOR_FP_STRICT
    float local[3];
    particleSamplePosition(e, birthIndex, local);
    float d[3];
    particleSampleCone(e, birthIndex, d);

    const float speed = e.velocity[2] * (1.0f + e.speedJitter * (2.0f * particleUnit(e.seed, birthIndex, 0u) - 1.0f));
    const float vx    = e.velocity[0] + speed * d[0];
    const float vy    = e.velocity[1] + speed * d[1];
    const float vz    = 0.0f + speed * d[2];

    const PARTICLE_DEV float* m = e.localToWorld;
    p.position[0] = m[0] * local[0] + m[4] * local[1] + m[8] * local[2] + m[12];
    p.position[1] = m[1] * local[0] + m[5] * local[1] + m[9] * local[2] + m[13];
    p.position[2] = m[2] * local[0] + m[6] * local[1] + m[10] * local[2] + m[14];
    p.velocity[0] = m[0] * vx + m[4] * vy + m[8] * vz;
    p.velocity[1] = m[1] * vx + m[5] * vy + m[9] * vz;
    p.velocity[2] = m[2] * vx + m[6] * vy + m[10] * vz;
    p.age         = 0.0f;
    p.lifetime    = e.lifetimeMin + (e.lifetimeMax - e.lifetimeMin) * particleUnit(e.seed, birthIndex, 1u);
    p.birthIndex  = birthIndex;
    p.emitter     = particleEmitterWord(slot, e.generation);
    p.size        = e.sizeStart * (1.0f + e.sizeJitter * (2.0f * particleUnit(e.seed, birthIndex, 2u) - 1.0f));
    p.flags       = 0u;
}

/// F16 ticket 35b: step rule 4's world position (3 floats) of the newborn with birth index `birthIndex` drawn with the random key
/// `seed` instead of the emitter's: particleSamplePosition's statements and particleSpawn's position statements, in their order,
/// with e.seed replaced by `seed` (with seed == e.seed it equals particleSpawn's p.position bit for bit: tests/test_particle_fog.cpp).
/// A copy, not a call: any edit of particleSamplePosition or particleSpawn changes the AIR of shaders/particles.metal and
/// shaders/particles_corrupt.metal (brief 35b's probe); the reseed control of shaders/particles_raster.metal is its only caller.
PARTICLE_FN void particleSpawnPosition(const PARTICLE_DEV GPUEmitter& e, u32 seed, u32 birthIndex, PARTICLE_THREAD float* out) {
    PHOSPHOR_FP_STRICT
    float local[3] = {0.0f, 0.0f, 0.0f};
    if (e.shape == EMITTER_SHAPE_BOX) {
        local[0] = e.shapeExtent[0] * (2.0f * particleUnit(seed, birthIndex, 3u) - 1.0f);
        local[1] = e.shapeExtent[1] * (2.0f * particleUnit(seed, birthIndex, 4u) - 1.0f);
        local[2] = e.shapeExtent[2] * (2.0f * particleUnit(seed, birthIndex, 5u) - 1.0f);
    } else if (e.shape == EMITTER_SHAPE_SPHERE) {
        for (u32 t = 0; t < PARTICLE_SAMPLE_TRIES; ++t) {
            const u32   c  = PARTICLE_CHANNEL_SHAPE + 3u * t;
            const float px = 2.0f * particleUnit(seed, birthIndex, c + 0u) - 1.0f;
            const float py = 2.0f * particleUnit(seed, birthIndex, c + 1u) - 1.0f;
            const float pz = 2.0f * particleUnit(seed, birthIndex, c + 2u) - 1.0f;
            if (px * px + py * py + pz * pz <= 1.0f) {
                local[0] = px * e.shapeExtent[0];
                local[1] = py * e.shapeExtent[0];
                local[2] = pz * e.shapeExtent[0];
                break;
            }
        }
    } else if (e.shape == EMITTER_SHAPE_DISC) {
        for (u32 t = 0; t < PARTICLE_SAMPLE_TRIES; ++t) {
            const u32   c  = PARTICLE_CHANNEL_SHAPE + 2u * t;
            const float px = 2.0f * particleUnit(seed, birthIndex, c + 0u) - 1.0f;
            const float py = 2.0f * particleUnit(seed, birthIndex, c + 1u) - 1.0f;
            if (px * px + py * py <= 1.0f) {
                local[0] = px * e.shapeExtent[0];
                local[1] = py * e.shapeExtent[0];
                break;
            }
        }
    }
    const PARTICLE_DEV float* m = e.localToWorld;
    out[0] = m[0] * local[0] + m[4] * local[1] + m[8] * local[2] + m[12];
    out[1] = m[1] * local[0] + m[5] * local[1] + m[9] * local[2] + m[13];
    out[2] = m[2] * local[0] + m[6] * local[1] + m[10] * local[2] + m[14];
}

/// Step rule 1 for one particle of a step with dt > 0 (a step with dt = 0 must not call it: it would turn a -0.0
/// component into +0.0).  `slotEmitter` is the particle's emitter slot of this step.  An orphan dies without arithmetic;
/// else v = (v + g gravityScale dt) k with k = max(0, 1 - drag dt), x = x + v dt, age = age + dt, and the particle dies
/// when age >= lifetime.  A dead particle gets PARTICLE_FLAG_DEAD; the function returns true when it survives.
PARTICLE_FN bool particleIntegrate(PARTICLE_DEV GPUParticle& p, const PARTICLE_DEV GPUEmitter& slotEmitter, float gx, float gy,
                                   float gz, float dt) {
    PHOSPHOR_FP_STRICT
    if (particleOrphan(p.emitter, slotEmitter)) {
        p.flags |= PARTICLE_FLAG_DEAD;
        return false;
    }
    const float k = PHOSPHOR_MAX(0.0f, 1.0f - slotEmitter.drag * dt);
    p.velocity[0] = (p.velocity[0] + gx * slotEmitter.gravityScale * dt) * k;
    p.velocity[1] = (p.velocity[1] + gy * slotEmitter.gravityScale * dt) * k;
    p.velocity[2] = (p.velocity[2] + gz * slotEmitter.gravityScale * dt) * k;
    p.position[0] = p.position[0] + p.velocity[0] * dt;
    p.position[1] = p.position[1] + p.velocity[1] * dt;
    p.position[2] = p.position[2] + p.velocity[2] * dt;
    p.age         = p.age + dt;
    if (p.age >= p.lifetime) {
        p.flags |= PARTICLE_FLAG_DEAD;
        return false;
    }
    return true;
}

} // namespace phosphor

#undef PARTICLE_FN
#undef PARTICLE_DEV
#undef PARTICLE_THREAD
