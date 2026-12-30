#pragma once

// F17 ticket 42 -- the maths of the look LUT shared by C++ and MSL (decisions D11, D13): the log2 shaper and its inverse, the
// texel-centre coordinate, the tetrahedral lookup of a cell and the two deliberate errors used as negative controls.
#include "renderer/gpu_types.h"
#include "renderer/post/post_prelude.h"

#ifndef __METAL_VERSION__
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
// The cell is split into the six tetrahedra that contain its corners (0, 0, 0) and (1, 1, 1); the one that holds `f` follows the
// order of the three fractions (red f.x, green f.y, blue f.z).  A tie takes the earlier branch of the chain.  The weights belong
// to the corners (0, 0, 0), offset1, offset2 and (1, 1, 1); each offset component is 0 or 1.
POST_FN PostLutTetra postLutTetra(post_f3 f) {
    bool a = f.x >= f.y;
    bool b = f.y >= f.z;
    bool c = f.x >= f.z;
    PostLutTetra t;
    float s0;
    float s1;
    float s2;
    if (a && b) {
        t.offset1.x = 1.0f; t.offset1.y = 0.0f; t.offset1.z = 0.0f;
        t.offset2.x = 1.0f; t.offset2.y = 1.0f; t.offset2.z = 0.0f;
        s0 = f.x; s1 = f.y; s2 = f.z;
    } else if (a && c) {
        t.offset1.x = 1.0f; t.offset1.y = 0.0f; t.offset1.z = 0.0f;
        t.offset2.x = 1.0f; t.offset2.y = 0.0f; t.offset2.z = 1.0f;
        s0 = f.x; s1 = f.z; s2 = f.y;
    } else if (a) {
        t.offset1.x = 0.0f; t.offset1.y = 0.0f; t.offset1.z = 1.0f;
        t.offset2.x = 1.0f; t.offset2.y = 0.0f; t.offset2.z = 1.0f;
        s0 = f.z; s1 = f.x; s2 = f.y;
    } else if (b && c) {
        t.offset1.x = 0.0f; t.offset1.y = 1.0f; t.offset1.z = 0.0f;
        t.offset2.x = 1.0f; t.offset2.y = 1.0f; t.offset2.z = 0.0f;
        s0 = f.y; s1 = f.x; s2 = f.z;
    } else if (b) {
        t.offset1.x = 0.0f; t.offset1.y = 1.0f; t.offset1.z = 0.0f;
        t.offset2.x = 0.0f; t.offset2.y = 1.0f; t.offset2.z = 1.0f;
        s0 = f.y; s1 = f.z; s2 = f.x;
    } else {
        t.offset1.x = 0.0f; t.offset1.y = 0.0f; t.offset1.z = 1.0f;
        t.offset2.x = 0.0f; t.offset2.y = 1.0f; t.offset2.z = 1.0f;
        s0 = f.z; s1 = f.y; s2 = f.x;
    }
    t.weight.x = 1.0f - s0;
    t.weight.y = s0 - s1;
    t.weight.z = s1 - s2;
    t.weight.w = s2;
    return t;
}

// Weighted mean of the four corner texels, evaluated left to right.
POST_FN post_f3 postLutBlend4(post_f3 c0, post_f3 c1, post_f3 c2, post_f3 c3, post_f4 w) {
    post_f3 r;
    r.x = c0.x * w.x + c1.x * w.y + c2.x * w.z + c3.x * w.w;
    r.y = c0.y * w.x + c1.y * w.y + c2.y * w.z + c3.y * w.w;
    r.z = c0.z * w.x + c1.z * w.y + c2.z * w.z + c3.z * w.w;
    return r;
}

#ifndef __METAL_VERSION__
// C++ reference of the kernel lookup.  `rgb` holds 3 * size^3 floats, entry (r, g, b) at 3 * (r + size * (g + size * b)).
inline post_f3 postLutTableEntry(const float *rgb, u32 size, u32 r, u32 g, u32 b) {
    const u32 at = 3u * (r + size * (g + size * b));
    post_f3 e;
    e.x = rgb[at];
    e.y = rgb[at + 1u];
    e.z = rgb[at + 2u];
    return e;
}

inline post_f3 postLutLookupTable(const float *rgb, u32 size, post_f3 u, u32 corrupt) {
    const post_f2 cx = postLutCell(postLutPosition(u.x, size, corrupt), size);
    const post_f2 cy = postLutCell(postLutPosition(u.y, size, corrupt), size);
    const post_f2 cz = postLutCell(postLutPosition(u.z, size, corrupt), size);
    const u32 ir = u32(cx.x);
    const u32 ig = u32(cy.x);
    const u32 ib = u32(cz.x);
    post_f3 f;
    f.x = cx.y;
    f.y = cy.y;
    f.z = cz.y;
    const PostLutTetra t = postLutTetra(f);
    const post_f3 c0 = postLutTableEntry(rgb, size, ir, ig, ib);
    const post_f3 c1 = postLutTableEntry(rgb, size, ir + u32(t.offset1.x), ig + u32(t.offset1.y), ib + u32(t.offset1.z));
    const post_f3 c2 = postLutTableEntry(rgb, size, ir + u32(t.offset2.x), ig + u32(t.offset2.y), ib + u32(t.offset2.z));
    const post_f3 c3 = postLutTableEntry(rgb, size, ir + 1u, ig + 1u, ib + 1u);
    return postLutBlend4(c0, c1, c2, c3, t.weight);
}

inline u32 postGradeCorruptMask(std::string_view name) {
    if (name == "lut-shift")
        return POST_CORRUPT_LUT_SHIFT;
    if (name == "grade-abs")
        return POST_CORRUPT_GRADE_ABS;
    return 0u;
}
#endif

} // namespace phosphor
