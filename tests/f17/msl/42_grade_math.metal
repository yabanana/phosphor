// F17 ticket 42: the grade maths header in one MSL translation unit.  Syntax check only (ctest f17_42_msl_grade_math,
// -Wall -Werror); this file is never part of the metallib.  The header is included before the using-directive, as the
// shaders of tickets 45 and 52 do.  One kernel calls every MSL-visible function and both corruption branches.
#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
#include "renderer/post/grade_math.h"
using namespace metal;
using namespace phosphor;

kernel void test_grade_math(device float *out [[buffer(0)]], constant float4 &in [[buffer(1)]], constant uint4 &bits [[buffer(2)]]) {
    float3 rgb = in.xyz;
    u32 size = bits.x;
    u32 corrupt = bits.y;
    PostLutTetra t = postLutTetra(rgb);
    float sum = postGradeFloor(in.w) + postGradeCeil(in.w) + postGradeShape(in.x, in.z, in.w) +
                postGradeShape3(rgb, in.z, in.w, corrupt).x + postGradeShape3(rgb, in.z, in.w, POST_CORRUPT_GRADE_ABS).x +
                postGradeUnshape(in.x, in.z, in.w) + postGradeUnshape3(rgb, in.z, in.w).x +
                postLutPosition(in.x, size, corrupt) + postLutPosition(in.x, size, POST_CORRUPT_LUT_SHIFT) +
                postLutCoord(in.x, size) + postLutCell(in.x, size).x +
                postLutBlend4(rgb, rgb + t.offset1, rgb + t.offset2, rgb, t.weight).x;
    out[0] = sum + POST_GRADE_GREY + POST_GRADE_EXP_MIN + POST_GRADE_EXP_MAX;
#if POST_GRADE_HARDWARE_TRILINEAR == 0
    out[1] = 0.0f;
#else
    out[1] = 1.0f;
#endif
}
