#pragma once

// F17 ticket 42 -- the maths of the look LUT shared by C++ and MSL (decisions D11, D13): the log2 shaper and its inverse, the
// texel-centre coordinate, the tetrahedral lookup of a cell and the two deliberate errors used as negative controls.
#include "renderer/gpu_types.h"
#include "renderer/post/post_prelude.h"

#ifdef __METAL_VERSION__
#else
#include <string_view>
#endif

#ifndef POST_GRADE_HARDWARE_TRILINEAR
#define POST_GRADE_HARDWARE_TRILINEAR 0
#endif

namespace phosphor {

PHOSPHOR_GPU_CONSTANT float POST_GRADE_GREY = 0.18f;
PHOSPHOR_GPU_CONSTANT float POST_GRADE_EXP_MIN = -21.0f;
PHOSPHOR_GPU_CONSTANT float POST_GRADE_EXP_MAX = 18.0f;
PHOSPHOR_GPU_CONSTANT u32 POST_CORRUPT_LUT_SHIFT = 1u << 3;
PHOSPHOR_GPU_CONSTANT u32 POST_CORRUPT_GRADE_ABS = 1u << 4;

struct PostLutTetra {
    post_f3 offset1;
    post_f3 offset2;
    post_f4 weight;
};

// The smallest and largest radiance the table can address; the exponents are held inside the stops that a half float holds.
POST_FN float postGradeFloor(float evMin) {
    return POST_GRADE_GREY * POST_EXP2(POST_MAX(evMin, POST_GRADE_EXP_MIN));
}
POST_FN float postGradeCeil(float evMax) {
    return POST_GRADE_GREY * POST_EXP2(POST_MIN(evMax, POST_GRADE_EXP_MAX));
}

// Radiance to a table coordinate in [0, 1].  The input is clamped to [lo, hi] (lo > 0, so negatives also clamp) before the
// only logarithm of this file: under fast math a logarithm of zero or of a negative number is undefined.
POST_FN float postGradeShape(float x, float evMin, float evMax) {
    float lo = postGradeFloor(evMin);
    float hi = postGradeCeil(evMax);
    float xc = POST_MIN(POST_MAX(x, lo), hi);
    float u = (POST_LOG2(xc / POST_GRADE_GREY) - evMin) / (evMax - evMin);
    return POST_MIN(POST_MAX(u, 0.0f), 1.0f);
}

// The deliberate error grade-abs mirrors a negative component instead of clamping it.
POST_FN post_f3 postGradeShape3(post_f3 rgb, float evMin, float evMax, u32 corrupt) {
    bool mirror = (corrupt & POST_CORRUPT_GRADE_ABS) != 0u;
    float x = (mirror && rgb.x < 0.0f) ? -rgb.x : rgb.x;
    float y = (mirror && rgb.y < 0.0f) ? -rgb.y : rgb.y;
    float z = (mirror && rgb.z < 0.0f) ? -rgb.z : rgb.z;
    post_f3 r;
    r.x = postGradeShape(x, evMin, evMax);
    r.y = postGradeShape(y, evMin, evMax);
    r.z = postGradeShape(z, evMin, evMax);
    return r;
}

// Table value to radiance.  v may lie outside [0, 1] (table values are unconstrained); the exponent clamp keeps the result finite.
POST_FN float postGradeUnshape(float v, float evMin, float evMax) {
    return POST_GRADE_GREY *
           POST_EXP2(POST_MIN(POST_MAX(evMin + v * (evMax - evMin), POST_GRADE_EXP_MIN), POST_GRADE_EXP_MAX));
}
POST_FN post_f3 postGradeUnshape3(post_f3 v, float evMin, float evMax) {
    post_f3 r;
    r.x = postGradeUnshape(v.x, evMin, evMax);
    r.y = postGradeUnshape(v.y, evMin, evMax);
    r.z = postGradeUnshape(v.z, evMin, evMax);
    return r;
}

// Continuous texel index of a shaped value: texel i is at position i.  The deliberate error lut-shift uses u as a normalised
// texture coordinate, which stretches the table by N / (N - 1) about its middle.
POST_FN float postLutPosition(float u, u32 size, u32 corrupt) {
    float n = float(size);
    if ((corrupt & POST_CORRUPT_LUT_SHIFT) == 0u)
        return u * (n - 1.0f);
    return POST_MIN(POST_MAX(u * n - 0.5f, 0.0f), n - 1.0f);
}

// Normalised 3D texture coordinate at which a linear clamp-to-edge sampler returns the interpolation at `position`.
POST_FN float postLutCoord(float position, u32 size) {
    return (position + 0.5f) / float(size);
}

// x: index of the lower texel of the cell (an integer stored in a float); y: fraction inside the cell, in [0, 1].
POST_FN post_f2 postLutCell(float position, u32 size) {
    float i0 = POST_MIN(POST_FLOOR(position), float(size) - 2.0f);
    post_f2 r;
    r.x = i0;
    r.y = position - i0;
    return r;
}
POST_FN PostLutTetra postLutTetra(post_f3 f) {
    PostLutTetra t;
    t.offset1.x = 0.0f;
    t.offset1.y = 0.0f;
    t.offset1.z = 0.0f;
    t.offset2.x = 0.0f;
    t.offset2.y = 0.0f;
    t.offset2.z = 0.0f;
    t.weight.x = 0.0f;
    t.weight.y = 0.0f;
    t.weight.z = 0.0f;
    t.weight.w = 0.0f;
    return t;
}
POST_FN post_f3 postLutBlend4(post_f3 c0, post_f3 c1, post_f3 c2, post_f3 c3, post_f4 w) {
    post_f3 r;
    r.x = 0.0f;
    r.y = 0.0f;
    r.z = 0.0f;
    return r;
}

#ifndef __METAL_VERSION__
inline post_f3 postLutLookupTable(const float *rgb, u32 size, post_f3 u, u32 corrupt) {
    post_f3 r;
    r.x = 0.0f;
    r.y = 0.0f;
    r.z = 0.0f;
    return r;
}
inline u32 postGradeCorruptMask(std::string_view name) { return 0u; }
#endif

} // namespace phosphor
