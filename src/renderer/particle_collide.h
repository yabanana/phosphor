#pragma once

// ---------------------------------------------------------------------------
// F16.3 (ticket 34) -- the particle depth-collision maths, compiled by C++ (renderer/particle_resim.cpp with its analytic plane,
// the unit tests) and by MSL (shaders/particles_collide.metal, kernel particle_update_depth) from this single source, like
// particle_math.h.  Scalars only.  Rules 2-5 of the ticket's collision contract:
//   2 project p1 with viewProjection; clip.w <= 0 or a pixel outside [0, depthWidth) x [0, depthHeight) -> no collision
//   3 read z at that pixel (reverse-Z infinite projection: z == 0 = no surface); S = the surface point of the pixel centre,
//     q = inverseViewProjection * (ndc.x, ndc.y, z, 1), S = q.xyz / q.w; the normal n comes from the guide, or from the world
//     space differences of three reconstructed points (pixel, pixel + (2, 0), pixel + (0, 2)); a degenerate cross product
//     (length < 1e-12) -> no collision; either normal is turned towards the camera
//   4 d0 = dot(p0 - S, n) - r, d1 = dot(p1 - S, n) - r; collision iff d1 < 0, d1 > -tau, d0 >= -PARTICLE_REST_TOLERANCE and
//     dot(v, n) < 0
//   5 f = d0 > 0 ? d0 / (d0 - d1) : 0; h = p0 + f (p1 - p0) - min(d0, 0) n; v' = v - (1 + e) dot(v, n) n; p1' = h + v' (1 - f) dt;
//     then the clamp c = dot(p1' - S, n) - r, if (c < 0) p1' = p1' - c n.  One collision per particle and step, no loop.
//
// Arithmetic: every function starts with PHOSPHOR_FP_STRICT (contraction off).  Matrices are column-major float[16] (row i, column
// j at [4j + i]); a product row is ((m[i] x + m[4 + i] y) + m[8 + i] z) + m[12 + i] w; dot(a, b) = (a0 b0 + a1 b1) + a2 b2.
// The divisions of this file (the list; particle_math.h stays division-free and 30's scan does not read this file; the collided
// state is not bit-gated, 31b skips it):
//   (0) rule 2 clip.xy / clip.w and the pixel-centre NDC / depthWidth, / depthHeight
//   (1) rule 3 S = q.xyz / q.w
//   (2) rule 5 f = d0 / (d0 - d1)
//   (3) the unit normal c / |c|
// Limits of the depth-tap normal: a tap that lands on sky (z = 0) drops the collision, a tap across a depth discontinuity gives a
// wrong normal (neither occurs on the fixtures).
// ---------------------------------------------------------------------------

#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

#ifdef __METAL_VERSION__
#define PARTICLE_COLLIDE_FN static __attribute__((unused))
#define PARTICLE_COLLIDE_CONST constant
#define PARTICLE_COLLIDE_THREAD thread
#else
#define PARTICLE_COLLIDE_FN inline
#define PARTICLE_COLLIDE_CONST
#define PARTICLE_COLLIDE_THREAD
#endif

namespace phosphor {

/// Texture slots of particle_update_depth (after the eight buffer slots of renderer/particle_layout.h).
PHOSPHOR_GPU_CONSTANT u32 PS_DEPTH_COPY = 0;
PHOSPHOR_GPU_CONSTANT u32 PS_NORMAL_GUIDE = 1;
PHOSPHOR_GPU_CONSTANT u32 PS_TEXTURE_BIND_COUNT = 2;
/// A free header word of the counters (31a): particles that collided in this step.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COUNTER_COLLIDED = 6;
/// GPUParticleParams::flags: the normal comes from the guide texture.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_PARAM_COLLIDE_GUIDE = 16;
/// Pixels between the depth taps of the tap normal.
PHOSPHOR_GPU_CONSTANT u32 PARTICLE_COLLIDE_TAP = 2;
/// A cross product (or guide normal) shorter than this is degenerate.
PHOSPHOR_GPU_CONSTANT float PARTICLE_COLLIDE_MIN_LENGTH = 1e-12f;

PHOSPHOR_STATIC_ASSERT(PARTICLE_COUNTER_COLLIDED > PARTICLE_COUNTER_WRITTEN && PARTICLE_COUNTER_COLLIDED < PARTICLE_COUNTER_HEADER,
                       "the collided counter is a free header word");
PHOSPHOR_STATIC_ASSERT((PARTICLE_PARAM_COLLIDE_GUIDE & (PARTICLE_PARAM_SORT | PARTICLE_PARAM_COLLIDE | PARTICLE_PARAM_SUN_RT |
                                                         PARTICLE_PARAM_GI)) == 0,
                       "the guide bit is a free flag");

/// Rule 2: the pixel of position `x` (3 floats).  False unless clip.w > 0 and the pixel lies in the active region (NaN fails).
PARTICLE_COLLIDE_FN bool particleCollidePixel(const PARTICLE_COLLIDE_CONST GPUParticleParams& p, const PARTICLE_COLLIDE_THREAD float* x,
                                              PARTICLE_COLLIDE_THREAD u32& px, PARTICLE_COLLIDE_THREAD u32& py) {
    PHOSPHOR_FP_STRICT
    const PARTICLE_COLLIDE_CONST float* m = p.viewProjection;
    const float cx = ((m[0] * x[0] + m[4] * x[1]) + m[8] * x[2]) + m[12];
    const float cy = ((m[1] * x[0] + m[5] * x[1]) + m[9] * x[2]) + m[13];
    const float cw = ((m[3] * x[0] + m[7] * x[1]) + m[11] * x[2]) + m[15];
    if (!(cw > 0.0f)) return false;
    const float u = (cx / cw * 0.5f + 0.5f) * float(p.depthWidth);
    const float v = (0.5f - cy / cw * 0.5f) * float(p.depthHeight);
    if (!(u >= 0.0f && u < float(p.depthWidth) && v >= 0.0f && v < float(p.depthHeight))) return false;
    px = u32(u);
    py = u32(v);
    return true;
}

/// The NDC position of the centre of pixel (px, py) (y up, pixel y down).
PARTICLE_COLLIDE_FN void particleCollideNdc(const PARTICLE_COLLIDE_CONST GPUParticleParams& p, u32 px, u32 py,
                                            PARTICLE_COLLIDE_THREAD float& nx, PARTICLE_COLLIDE_THREAD float& ny) {
    PHOSPHOR_FP_STRICT
    nx = (2.0f * float(px) + 1.0f) / float(p.depthWidth) - 1.0f;
    ny = 1.0f - (2.0f * float(py) + 1.0f) / float(p.depthHeight);
}

/// Rule 3: the surface point S of pixel (px, py) with the reverse-Z depth `z` (0 = no surface).  False unless z > 0 and q.w > 0.
PARTICLE_COLLIDE_FN bool particleCollideSurface(const PARTICLE_COLLIDE_CONST GPUParticleParams& p, u32 px, u32 py, float z,
                                                PARTICLE_COLLIDE_THREAD float* S) {
    PHOSPHOR_FP_STRICT
    if (!(z > 0.0f)) return false;
    float nx = 0.0f;
    float ny = 0.0f;
    particleCollideNdc(p, px, py, nx, ny);
    const PARTICLE_COLLIDE_CONST float* m = p.inverseViewProjection;
    const float qx = ((m[0] * nx + m[4] * ny) + m[8] * z) + m[12];
    const float qy = ((m[1] * nx + m[5] * ny) + m[9] * z) + m[13];
    const float qz = ((m[2] * nx + m[6] * ny) + m[10] * z) + m[14];
    const float qw = ((m[3] * nx + m[7] * ny) + m[11] * z) + m[15];
    if (!(qw > 0.0f)) return false;
    S[0] = qx / qw;
    S[1] = qy / qw;
    S[2] = qz / qw;
    return true;
}

/// n = (x, y, z) / |(x, y, z)|; false unless the length is at least PARTICLE_COLLIDE_MIN_LENGTH (NaN fails).
PARTICLE_COLLIDE_FN bool particleCollideUnit(float x, float y, float z, PARTICLE_COLLIDE_THREAD float* n) {
    PHOSPHOR_FP_STRICT
    const float len = PHOSPHOR_SQRT((x * x + y * y) + z * z);
    if (!(len >= PARTICLE_COLLIDE_MIN_LENGTH)) return false;
    n[0] = x / len;
    n[1] = y / len;
    n[2] = z / len;
    return true;
}

/// The depth-tap normal: the unit cross product of the world-space differences a = Sx - S and b = Sy - S.
PARTICLE_COLLIDE_FN bool particleCollideTapNormal(const PARTICLE_COLLIDE_THREAD float* S, const PARTICLE_COLLIDE_THREAD float* Sx,
                                                  const PARTICLE_COLLIDE_THREAD float* Sy, PARTICLE_COLLIDE_THREAD float* n) {
    PHOSPHOR_FP_STRICT
    const float a0 = Sx[0] - S[0];
    const float a1 = Sx[1] - S[1];
    const float a2 = Sx[2] - S[2];
    const float b0 = Sy[0] - S[0];
    const float b1 = Sy[1] - S[1];
    const float b2 = Sy[2] - S[2];
    return particleCollideUnit(a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0, n);
}

/// Review m11: n is turned towards the camera.  qn = inverseViewProjection * (ndc.x, ndc.y, 1, 1) is the pixel's point on the near
/// plane (reverse-Z); n = -n when dot(n, qn.xyz - S qn.w) < 0 (no division).
PARTICLE_COLLIDE_FN void particleCollideOrient(const PARTICLE_COLLIDE_CONST GPUParticleParams& p, u32 px, u32 py,
                                               const PARTICLE_COLLIDE_THREAD float* S, PARTICLE_COLLIDE_THREAD float* n) {
    PHOSPHOR_FP_STRICT
    float nx = 0.0f;
    float ny = 0.0f;
    particleCollideNdc(p, px, py, nx, ny);
    const PARTICLE_COLLIDE_CONST float* m = p.inverseViewProjection;
    const float qx = ((m[0] * nx + m[4] * ny) + m[8] * 1.0f) + m[12];
    const float qy = ((m[1] * nx + m[5] * ny) + m[9] * 1.0f) + m[13];
    const float qz = ((m[2] * nx + m[6] * ny) + m[10] * 1.0f) + m[14];
    const float qw = ((m[3] * nx + m[7] * ny) + m[11] * 1.0f) + m[15];
    const float s  = (n[0] * (qx - S[0] * qw) + n[1] * (qy - S[1] * qw)) + n[2] * (qz - S[2] * qw);
    if (s < 0.0f) {
        n[0] = -n[0];
        n[1] = -n[1];
        n[2] = -n[2];
    }
}

/// Rules 4-5 for one particle: `p0` the old position, `p1` the integrated one (updated), `v` the integrated velocity (updated),
/// `r` the radius, (S, n) the tangent plane, `e` the restitution, `tau` the thickness window.  True when it collided.
PARTICLE_COLLIDE_FN bool particleCollide(const PARTICLE_COLLIDE_THREAD float* p0, PARTICLE_COLLIDE_THREAD float* p1,
                                         PARTICLE_COLLIDE_THREAD float* v, float r, const PARTICLE_COLLIDE_THREAD float* S,
                                         const PARTICLE_COLLIDE_THREAD float* n, float e, float tau, float dt) {
    PHOSPHOR_FP_STRICT
    const float d0 = ((p0[0] - S[0]) * n[0] + (p0[1] - S[1]) * n[1] + (p0[2] - S[2]) * n[2]) - r;
    const float d1 = ((p1[0] - S[0]) * n[0] + (p1[1] - S[1]) * n[1] + (p1[2] - S[2]) * n[2]) - r;
    const float vn = (v[0] * n[0] + v[1] * n[1]) + v[2] * n[2];
    if (!(d1 < 0.0f && d1 > -tau && d0 >= -PARTICLE_REST_TOLERANCE && vn < 0.0f)) return false;
    const float f    = d0 > 0.0f ? d0 / (d0 - d1) : 0.0f;
    const float lift = d0 < 0.0f ? d0 : 0.0f;
    const float hx   = (p0[0] + f * (p1[0] - p0[0])) - lift * n[0];
    const float hy   = (p0[1] + f * (p1[1] - p0[1])) - lift * n[1];
    const float hz   = (p0[2] + f * (p1[2] - p0[2])) - lift * n[2];
    const float k    = (1.0f + e) * vn;
    v[0]             = v[0] - k * n[0];
    v[1]             = v[1] - k * n[1];
    v[2]             = v[2] - k * n[2];
    const float rest = (1.0f - f) * dt;
    p1[0]            = hx + v[0] * rest;
    p1[1]            = hy + v[1] * rest;
    p1[2]            = hz + v[2] * rest;
    const float c    = ((p1[0] - S[0]) * n[0] + (p1[1] - S[1]) * n[1] + (p1[2] - S[2]) * n[2]) - r;
    if (c < 0.0f) {
        p1[0] = p1[0] - c * n[0];
        p1[1] = p1[1] - c * n[1];
        p1[2] = p1[2] - c * n[2];
    }
    return true;
}

/// The analytic plane of PAR-3's reference: S = (p1.x, height, p1.z), n = (0, 1, 0), then particleCollide.
PARTICLE_COLLIDE_FN bool particleCollidePlane(const PARTICLE_COLLIDE_THREAD float* p0, PARTICLE_COLLIDE_THREAD float* p1,
                                              PARTICLE_COLLIDE_THREAD float* v, float r, float height, float e, float tau, float dt) {
    PHOSPHOR_FP_STRICT
    const float S[3] = {p1[0], height, p1[2]};
    const float n[3] = {0.0f, 1.0f, 0.0f};
    return particleCollide(p0, p1, v, r, S, n, e, tau, dt);
}

} // namespace phosphor

#undef PARTICLE_COLLIDE_FN
#undef PARTICLE_COLLIDE_CONST
#undef PARTICLE_COLLIDE_THREAD
