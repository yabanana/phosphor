#pragma once

#include "renderer/gpu_types.h"
#include "renderer/post/post_prelude.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 POST_FIXTURE_NONE = 0, POST_FIXTURE_IMPULSE = 1, POST_FIXTURE_EDGE = 2,
                          POST_FIXTURE_FOCUS_CHART = 3, POST_FIXTURE_MOTION_BARS = 4, POST_FIXTURE_GAMUT_CHART = 5,
                          POST_FIXTURE_IMPULSE_SWEEP = 6;
PHOSPHOR_GPU_CONSTANT int POST_SWEEP_PITCH = 88, POST_SWEEP_HALF = 308; // 8 x 8 impulses; 308 = 3.5 pitches
PHOSPHOR_GPU_CONSTANT u32 POST_FIXTURE_FLAG_SHIFT = 1u << 0;           // negative control "fixture-shift"
struct GPUPostFixtureParams {
    u32 fixture;
    u32 flags;
    u32 pad0;
    u32 pad1;
}; // 16 bytes
PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostFixtureParams) == 16, "GPUPostFixtureParams layout");

POST_FN post_f3 postFixtureRgb(float r, float g, float b) {
    post_f3 v;
    v.x = r;
    v.y = g;
    v.z = b;
    return v;
}

POST_FN post_f2 postFixtureXy(float x, float y) {
    post_f2 v;
    v.x = x;
    v.y = y;
    return v;
}

POST_FN float postFixtureSweepWeight(u32 x, u32 y, u32 width, u32 height) {
    (void)x; (void)y; (void)width; (void)height;
    return 0.0f;
}

POST_FN post_f3 postFixtureColor(u32 fixture, u32 x, u32 y, u32 width, u32 height, u32 flags) {
    if ((flags & POST_FIXTURE_FLAG_SHIFT) != 0u) x = x + 1u;
    if (fixture == POST_FIXTURE_IMPULSE) {
        if (x == width / 2u && y == height / 2u) return postFixtureRgb(1024.0f, 512.0f, 256.0f);
        return postFixtureRgb(0.0f, 0.0f, 0.0f);
    }
    if (fixture == POST_FIXTURE_EDGE) {
        const float v = x < (3u * width) / 4u ? 0.25f : 4.0f;
        return postFixtureRgb(v, v, v);
    }
    return postFixtureRgb(0.0f, 0.0f, 0.0f);
}

POST_FN float postFixtureDistance(u32 fixture, u32 x, u32 y, u32 width, u32 height) {
    (void)x; (void)y; (void)width; (void)height;
    if (fixture == POST_FIXTURE_IMPULSE || fixture == POST_FIXTURE_EDGE) return 6.0f;
    return 0.0f;
}

POST_FN float postFixtureDepth(u32 fixture, u32 x, u32 y, u32 width, u32 height, float nearPlane) {
    const float d = postFixtureDistance(fixture, x, y, width, height);
    return d > 0.0f ? nearPlane / d : 0.0f;
}

POST_FN post_f2 postFixtureMotion(u32 fixture, u32 x, u32 y, u32 width, u32 height) {
    (void)fixture; (void)x; (void)y; (void)width; (void)height;
    return postFixtureXy(0.0f, 0.0f);
}

} // namespace phosphor
