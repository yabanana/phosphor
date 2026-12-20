#pragma once

// F17 ticket 05 -- first shared post kernel maths, compiled by C++ (tests/f17/test_post_common_math.cpp) and by MSL
// (shaders/post_common.metal).  Pre-exposed radiance (D18), Rec. 709 luminance, output-pixel to render-coordinate
// mapping, and a NaN test written on the bit pattern (the Metal library is built with fast math, under which v != v
// may be folded to false).
#include "renderer/post/post_prelude.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_ABS_MASK = 0x7fffffffu;
PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_INF_BITS = 0x7f800000u;

POST_FN float postLuminance(post_f3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

POST_FN post_f3 postPreExpose(post_f3 radiance, float exposure) {
    return radiance * exposure;
}

POST_FN post_f2 postOutputToRender(post_f2 outputPixel, post_f2 renderToOutput) {
    return (outputPixel + 0.5f) * renderToOutput;
}

POST_FN bool postIsNaN(float v) {
    return (POST_FLOAT_BITS(v) & POST_FLOAT_ABS_MASK) > POST_FLOAT_INF_BITS;
}

} // namespace phosphor
