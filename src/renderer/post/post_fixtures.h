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
    const int dx = int(x) - (int(width / 2u) - POST_SWEEP_HALF);
    const int dy = int(y) - (int(height / 2u) - POST_SWEEP_HALF);
    if (dy < 0 || dy % POST_SWEEP_PITCH != 0) return 0.0f;
    const int r = dy / POST_SWEEP_PITCH; // row of the grid = whole pixels of the shift
    const int e = dx - r;
    if (r > 7 || e < 0) return 0.0f;
    const int c = e / POST_SWEEP_PITCH; // column of the grid = eighths of a pixel of the shift
    const int rem = e % POST_SWEEP_PITCH;
    if (c > 7) return 0.0f;
    if (rem == 0) return float(8 - c) / 8.0f; // the left pixel of the bilinear pair
    if (rem == 1) return float(c) / 8.0f;     // the right pixel; 0 for column 0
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
    if (fixture == POST_FIXTURE_FOCUS_CHART) {
        u32 c = (x * 4u) / width;
        if (c > 3u) c = 3u;
        const u32 r = (y * 2u) / height;
        const u32 x0 = (c * width + 3u) / 4u;
        const u32 y0 = (r * height + 1u) / 2u;
        if (r == 0u) {
            if (c == 0u) {
                if (x == x0 + width / 8u && y == y0 + height / 4u) return postFixtureRgb(256.0f, 256.0f, 256.0f);
                return postFixtureRgb(0.0f, 0.0f, 0.0f);
            }
            if (c == 1u) return postFixtureRgb(2.0f, 0.0f, 0.0f);
            if (c == 2u) return postFixtureRgb(0.0f, 2.0f, 0.0f);
            const float v = (((x / 16u + y / 16u) & 1u) == 0u) ? 1.0f : 0.125f;
            return postFixtureRgb(v, v, v);
        }
        if (c == 0u) {
            const float v = (((x / 4u) & 1u) == 0u) ? 2.0f : 0.125f;
            return postFixtureRgb(v, v, v);
        }
        if (c == 1u) return postFixtureRgb(0.5f, 0.5f, 0.5f);
        if (c == 2u) {
            const float v = (((x / 8u + y / 8u) & 1u) == 0u) ? 2.0f : 0.125f;
            return postFixtureRgb(v, v, v);
        }
        const float v = (((x / 2u + y / 2u) & 1u) == 0u) ? 1.0f : 0.25f;
        return postFixtureRgb(v, v, v);
    }
    if (fixture == POST_FIXTURE_IMPULSE_SWEEP) {
        const float w = postFixtureSweepWeight(x, y, width, height);
        return postFixtureRgb(1024.0f * w, 512.0f * w, 256.0f * w);
    }
    if (fixture == POST_FIXTURE_MOTION_BARS) {
        const u32 t = y < height / 2u ? x / 16u : y / 16u;
        const float v = ((t & 3u) == 0u) ? 4.0f : 0.125f;
        return postFixtureRgb(v, v, v);
    }
    if (fixture == POST_FIXTURE_GAMUT_CHART) {
        u32 c = (x * 16u) / width;
        if (c > 15u) c = 15u;
        const u32 r = (y * 8u) / height;
        const float v = 0.18f * float(1u << c) / 128.0f;
        if (r == 0u) return postFixtureRgb(v * 1.0f, v * 1.0f, v * 1.0f);
        if (r == 1u) return postFixtureRgb(v * 1.0f, v * 0.0f, v * 0.0f);
        if (r == 2u) return postFixtureRgb(v * 0.0f, v * 1.0f, v * 0.0f);
        if (r == 3u) return postFixtureRgb(v * 0.0f, v * 0.0f, v * 1.0f);
        if (r == 4u) return postFixtureRgb(v * 0.0f, v * 1.0f, v * 1.0f);
        if (r == 5u) return postFixtureRgb(v * 1.0f, v * 0.0f, v * 1.0f);
        if (r == 6u) return postFixtureRgb(v * 1.0f, v * 0.5f, v * 0.25f);
        return postFixtureRgb(v * 1.0f, v * -0.25f, v * -0.125f);
    }
    return postFixtureRgb(0.0f, 0.0f, 0.0f);
}

POST_FN float postFixtureDistance(u32 fixture, u32 x, u32 y, u32 width, u32 height) {
    if (fixture == POST_FIXTURE_FOCUS_CHART) {
        const u32 c = (x * 4u) / width;
        const u32 r = (y * 2u) / height;
        if (r == 0u) {
            if (c == 0u) return 6.0f;
            if (c == 1u) return 3.0f;
            if (c == 2u) return 6.0f;
            return 0.0f;
        }
        if (c == 0u) return 1.5f;
        if (c == 1u) return 3.0f;
        if (c == 2u) return 2.0f;
        return 3.0f;
    }
    if (fixture == POST_FIXTURE_IMPULSE || fixture == POST_FIXTURE_EDGE || fixture == POST_FIXTURE_MOTION_BARS ||
        fixture == POST_FIXTURE_GAMUT_CHART ||
        fixture == POST_FIXTURE_IMPULSE_SWEEP)
        return 6.0f;
    return 0.0f;
}

POST_FN float postFixtureDepth(u32 fixture, u32 x, u32 y, u32 width, u32 height, float nearPlane) {
    const float d = postFixtureDistance(fixture, x, y, width, height);
    return d > 0.0f ? nearPlane / d : 0.0f;
}

POST_FN post_f2 postFixtureMotion(u32 fixture, u32 x, u32 y, u32 width, u32 height) {
    (void)x; (void)y; (void)width; (void)height;
    if (fixture == POST_FIXTURE_MOTION_BARS) return postFixtureXy(24.0f, 8.0f);
    return postFixtureXy(0.0f, 0.0f);
}

} // namespace phosphor
