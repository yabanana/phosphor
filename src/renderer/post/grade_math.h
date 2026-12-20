#pragma once

// F17 ticket 42 -- the maths of the look LUT shared by C++ and MSL (decisions D11, D13): the log2 shaper and its inverse, the
// texel-centre coordinate, the tetrahedral lookup of a cell and the two deliberate errors used as negative controls.
// STUB: every function returns zeros until the tests are green.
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

POST_FN float postGradeFloor(float evMin) { return 0.0f; }
POST_FN float postGradeCeil(float evMax) { return 0.0f; }
POST_FN float postGradeShape(float x, float evMin, float evMax) { return 0.0f; }
POST_FN post_f3 postGradeShape3(post_f3 rgb, float evMin, float evMax, u32 corrupt) {
    post_f3 r;
    r.x = 0.0f;
    r.y = 0.0f;
    r.z = 0.0f;
    return r;
}
POST_FN float postGradeUnshape(float v, float evMin, float evMax) { return 0.0f; }
POST_FN post_f3 postGradeUnshape3(post_f3 v, float evMin, float evMax) {
    post_f3 r;
    r.x = 0.0f;
    r.y = 0.0f;
    r.z = 0.0f;
    return r;
}
POST_FN float postLutPosition(float u, u32 size, u32 corrupt) { return 0.0f; }
POST_FN float postLutCoord(float position, u32 size) { return 0.0f; }
POST_FN post_f2 postLutCell(float position, u32 size) {
    post_f2 r;
    r.x = 0.0f;
    r.y = 0.0f;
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
