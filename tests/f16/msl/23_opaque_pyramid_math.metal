// F16 ticket 23: the shared maths header of the opaque colour pyramid in one MSL translation unit.  Syntax check only (ctest
// f16_23_msl_math, -Wall -Werror); this file is never part of the metallib.  One kernel calls every function of the header.
#include <metal_stdlib>

#include "renderer/opaque_pyramid_math.h"

using namespace metal;
using namespace phosphor;

kernel void test_opaque_pyramid_math(device float* out [[buffer(0)]], constant uint4& in [[buffer(1)]]) {
    const float value = as_type<float>(in.x);
    out[0] = float(opaquePyramidLevels(in.x, in.y) + opaquePyramidLevelSize(in.x, in.z) + opaquePyramidTap(in.x, in.y, in.z));
    out[1] = opaquePyramidWeight(in.x & 3u, in.y) + opaquePyramidLevel0(value, in.x) + kOpaquePyramidMaxValue + float(kOpaquePyramidGroup);
    out[2] = opaquePyramidNonFinite(in.x) ? 1.0f : 0.0f;
}
