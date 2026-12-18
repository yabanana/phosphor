#pragma once
// F16 ticket 33a: the particle appearance contract, normative for ticket 33b's particle_mesh / particle_fs (tickets
// 35a and 35b extend it).  Shared C++ / MSL, scalars only; every function body starts with PHOSPHOR_FP_STRICT
// (contraction off, and in MSL reassociation off), so the doctests (tests/test_particle_appearance.cpp) run the
// arithmetic the shaders compile.  The image is not bit-gated (PAR-4: p99 <= 1 %), so this file has exactly two
// divisions, each behind its guard: (0) f = age / lifetime and (1) sizeEnd / sizeStart.  The independent reference is
// tools/f16_particles_reference.py, written from ticket 33a's text, never from this file.
//   life       f = age / lifetime while age < lifetime, else 1; colour and opacity = mix(colorStart, colorEnd, f);
//              R = size * mix(1, sizeEnd / sizeStart, f), size = GPUParticle::size (the radius at birth); R = size
//              when sizeStart <= 0; mix(a, b, f) = a + (b - a) f
//   cull       drawn when the centre's view depth ((rx x + ry y) + rz z) + rw is at or beyond nearPlane, with
//              (rx, ry, rz, rw) = GPUParticleParams::viewRow (ticket 32's minus row 2 of the view), unclamped here;
//              every alive particle of the draw order is drawn otherwise (directive R12: no per-frame particle cap)
//   quad       corner (su, sv) = centre + (su R) right + (sv R) up, right and up = rows 0 and 1 of the column-major
//              view ((view[0], view[4], view[8]) and (view[1], view[5], view[9])); corners 0..3 = (-1, -1), (1, -1),
//              (1, 1), (-1, 1); uv = (su, sv); every corner has the centre's view depth, so uv is affine on the screen
//   footprint  r2 = u u + v v; r2 >= 1: the fragment is discarded (the rows stay unchanged); else w = (1 - r2)^2
//   row        a = opacity w; alpha: (colour a, transmittance 1 - a); EMITTER_FLAG_ADDITIVE: (colour a, 1); the row
//              depth is the fragment's reverse-Z depth and ticket 09b's oitInsert stores it (equal depths: the later
//              draw goes in front)
//   order      ticket 32's draw order (back to front by slice, pool order inside a slice; the identity with
//              --particle-sort off)
// No emissive, lighting, fog or soft-fade term: tickets 35a and 35b add them.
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

/// Colour (r, g, b) and opacity a of a particle at its life fraction.
struct ParticleTint {
    float r;
    float g;
    float b;
    float a;
};

/// The blending row of a covered fragment: premultiplied colour (r, g, b) and transmittance t.
struct ParticleRow {
    float r;
    float g;
    float b;
    float t;
};

/// Life fraction: age / lifetime while age < lifetime (division 0), else 1 (a newborn of lifetime 0).
PARTICLE_LOOK_FN float particleLifeFraction(float age, float lifetime) {
    PHOSPHOR_FP_STRICT
    return age < lifetime ? age / lifetime : 1.0f;
}

/// MSL's mix: a + (b - a) f (exactly a when b == a).
PARTICLE_LOOK_FN float particleMix(float a, float b, float f) {
    PHOSPHOR_FP_STRICT
    return a + (b - a) * f;
}

/// World radius: size * mix(1, sizeEnd / sizeStart, f) (division 1); size when sizeStart <= 0.
PARTICLE_LOOK_FN float particleRadius(float size, float sizeStart, float sizeEnd, float f) {
    PHOSPHOR_FP_STRICT
    const float ratio = sizeStart > 0.0f ? sizeEnd / sizeStart : 1.0f;
    return size * particleMix(1.0f, ratio, f);
}

/// Colour and opacity: mix(colorStart, colorEnd, f) per channel.
PARTICLE_LOOK_FN ParticleTint particleTint(const PARTICLE_LOOK_DEV GPUEmitter& e, float f) {
    PHOSPHOR_FP_STRICT
    return ParticleTint{particleMix(e.colorStart[0], e.colorEnd[0], f), particleMix(e.colorStart[1], e.colorEnd[1], f),
                        particleMix(e.colorStart[2], e.colorEnd[2], f), particleMix(e.colorStart[3], e.colorEnd[3], f)};
}

/// The near cull: true when the centre's view depth ((rx x + ry y) + rz z) + rw is at or beyond nearPlane.
PARTICLE_LOOK_FN bool particleDrawn(float rx, float ry, float rz, float rw, float x, float y, float z, float nearPlane) {
    PHOSPHOR_FP_STRICT
    const float d = ((rx * x + ry * y) + rz * z) + rw;
    return d >= nearPlane;
}

/// u of corner c in [0, 4): -1, 1, 1, -1.
PARTICLE_LOOK_FN float particleCornerU(u32 c) {
    PHOSPHOR_FP_STRICT
    return (c == 1u || c == 2u) ? 1.0f : -1.0f;
}

/// v of corner c in [0, 4): -1, -1, 1, 1.
PARTICLE_LOOK_FN float particleCornerV(u32 c) {
    PHOSPHOR_FP_STRICT
    return c >= 2u ? 1.0f : -1.0f;
}

/// One world coordinate of the corner (su, sv): (centre + (su R) right) + (sv R) up (that coordinate of right and up).
PARTICLE_LOOK_FN float particleCornerAxis(float centre, float radius, float right, float up, float su, float sv) {
    PHOSPHOR_FP_STRICT
    return (centre + (su * radius) * right) + (sv * radius) * up;
}

/// True when uv is inside the disc: u u + v v < 1 (a fragment outside is discarded).
PARTICLE_LOOK_FN bool particleCovered(float u, float v) {
    PHOSPHOR_FP_STRICT
    return u * u + v * v < 1.0f;
}

/// The soft-disc coverage (1 - r2)^2 with r2 = u u + v v; 0 outside the disc.
PARTICLE_LOOK_FN float particleCoverage(float u, float v) {
    PHOSPHOR_FP_STRICT
    const float r2 = u * u + v * v;
    const float k  = 1.0f - r2;
    return r2 < 1.0f ? k * k : 0.0f;
}

/// The row of a covered fragment: a = opacity w, colour a, transmittance 1 for EMITTER_FLAG_ADDITIVE emitters, else 1 - a.
PARTICLE_LOOK_FN ParticleRow particleRow(ParticleTint tint, float w, u32 emitterFlags) {
    PHOSPHOR_FP_STRICT
    const float a = tint.a * w;
    const float t = (emitterFlags & EMITTER_FLAG_ADDITIVE) != 0u ? 1.0f : 1.0f - a;
    return ParticleRow{tint.r * a, tint.g * a, tint.b * a, t};
}

} // namespace phosphor

#undef PARTICLE_LOOK_FN
#undef PARTICLE_LOOK_DEV
