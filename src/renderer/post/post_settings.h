#pragma once
// F17 (ticket 04): user-facing settings of the post chain with unit, range and default (all effects off, D14).
#include "core/types.h"
#include <cmath>
#include <string>

namespace phosphor {

struct LensSettings {
    float sensorHeight = 0.024f; // m, (0, 0.1]
    float fNumber = 2.8f;        // [0.5, 64]
    float focusDistance = 3.0f;  // m along the view axis, greater than the focal length
    u32 bladeCount = 0;          // 0 = circular, else 3..16
    float bladeRotation = 0.0f;  // rad
};

struct BloomSettings {
    bool enabled = false;
    float strength = 0.04f;    // [0, 1]
    u32 levels = 6;            // 1..8
    std::string dirtPath;      // empty = no lens dirt
    float dirtIntensity = 0.0f; // [0, 16]
};

struct DofSettings {
    bool enabled = false;
    float maxRadiusPx = 32.0f; // output px, [1, 64]
};

struct MotionBlurSettings {
    bool enabled = false;
    float shutterFraction = 0.5f; // fraction of the frame time, (0, 1]
    float maxRadiusPx = 32.0f;    // output px, half-spread R, [1, 64]
    u32 samples = 12;             // 4..32
};

struct GradeSettings {
    std::string lutPath;   // .cube file, empty = no look table
    float evMin = -12.0f;  // stops about 0.18
    float evMax = 12.0f;
};

struct LensEffectSettings {
    float chromaticStrength = 0.0f; // [0, 1]
    float vignetteStrength = 0.0f;
    float grainStrength = 0.0f;
    u32 grainSeed = 0;
};

struct PostSettings {
    LensSettings lens;
    BloomSettings bloom;
    DofSettings dof;
    MotionBlurSettings motionBlur;
    GradeSettings grade;
    LensEffectSettings lensEffects;
    bool fused = false; // false = --post-chain explicit
};

// Focal length in metres from the vertical field of view and the sensor height.
inline float lensFocalLength(float fovYRadians, float sensorHeight) {
    return sensorHeight / (2.0f * std::tan(fovYRadians / 2.0f));
}

// Circle-of-confusion diameter in pixels of a point at infinity, for a target targetHeightPx rows high.
inline float lensCocScalePx(const LensSettings &lens, float fovYRadians, float targetHeightPx) {
    const float f = lensFocalLength(fovYRadians, lens.sensorHeight);
    const float a = f / lens.fNumber;
    const float s = lens.focusDistance;
    return (a * f / (s - f)) * (targetHeightPx / lens.sensorHeight);
}

// Signed diameter in pixels: negative in front of the focus plane. depth is reverse-Z (0 at infinity).
inline float lensCocPx(float cocScalePx, float depth, float focusDistance, float nearPlane) {
    return cocScalePx * (1.0f - depth * focusDistance / nearPlane);
}

namespace post_detail {
inline bool inRange(float v, float lo, float hi) { return std::isfinite(v) && v >= lo && v <= hi; }
} // namespace post_detail

inline bool validatePostSettings(const PostSettings &settings, float fovYRadians, std::string &error) {
    using post_detail::inRange;
    if (!std::isfinite(fovYRadians) || fovYRadians <= 0.0f || fovYRadians >= 3.14159265358979323846f) {
        error = "fovYRadians out of range";
        return false;
    }
    auto fail = [&error](const char *field) {
        error = std::string(field) + " out of range";
        return false;
    };
    const LensSettings &l = settings.lens;
    if (!std::isfinite(l.sensorHeight) || !(l.sensorHeight > 0.0f) || l.sensorHeight > 0.1f)
        return fail("lens.sensorHeight");
    if (!inRange(l.fNumber, 0.5f, 64.0f))
        return fail("lens.fNumber");
    const float f = lensFocalLength(fovYRadians, l.sensorHeight);
    if (!std::isfinite(l.focusDistance) || !std::isfinite(f) || !(l.focusDistance > f))
        return fail("lens.focusDistance");
    if (l.bladeCount != 0 && (l.bladeCount < 3 || l.bladeCount > 16))
        return fail("lens.bladeCount");
    if (!std::isfinite(l.bladeRotation))
        return fail("lens.bladeRotation");
    const BloomSettings &b = settings.bloom;
    if (!inRange(b.strength, 0.0f, 1.0f))
        return fail("bloom.strength");
    if (b.levels < 1 || b.levels > 8)
        return fail("bloom.levels");
    if (!inRange(b.dirtIntensity, 0.0f, 16.0f))
        return fail("bloom.dirtIntensity");
    if (!inRange(settings.dof.maxRadiusPx, 1.0f, 64.0f))
        return fail("dof.maxRadiusPx");
    const MotionBlurSettings &m = settings.motionBlur;
    if (!std::isfinite(m.shutterFraction) || !(m.shutterFraction > 0.0f) || m.shutterFraction > 1.0f)
        return fail("motionBlur.shutterFraction");
    if (!inRange(m.maxRadiusPx, 1.0f, 64.0f))
        return fail("motionBlur.maxRadiusPx");
    if (m.samples < 4 || m.samples > 32)
        return fail("motionBlur.samples");
    const GradeSettings &g = settings.grade;
    if (!std::isfinite(g.evMin) || (std::isfinite(g.evMax) && g.evMin >= g.evMax))
        return fail("grade.evMin");
    if (!std::isfinite(g.evMax))
        return fail("grade.evMax");
    const LensEffectSettings &e = settings.lensEffects;
    if (!inRange(e.chromaticStrength, 0.0f, 1.0f))
        return fail("lensEffects.chromaticStrength");
    if (!inRange(e.vignetteStrength, 0.0f, 1.0f))
        return fail("lensEffects.vignetteStrength");
    if (!inRange(e.grainStrength, 0.0f, 1.0f))
        return fail("lensEffects.grainStrength");
    return true;
}

inline bool anyEffect(const PostSettings &settings) {
    return settings.bloom.enabled || settings.dof.enabled || settings.motionBlur.enabled || !settings.grade.lutPath.empty() ||
           settings.lensEffects.chromaticStrength > 0.0f || settings.lensEffects.vignetteStrength > 0.0f ||
           settings.lensEffects.grainStrength > 0.0f;
}

} // namespace phosphor
