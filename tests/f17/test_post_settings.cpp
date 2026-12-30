#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_settings.h"

using namespace phosphor;

namespace {
constexpr float kFov60 = 1.0471976f;

bool near(float v, float ref) { return std::fabs(v - ref) <= 1e-5f * std::fabs(ref); }
bool nearZero(float v) { return std::fabs(v) <= 1e-6f; }

// Validates `settings` with the default field of view; returns the error text ("" when valid).
bool refused(const PostSettings &settings, const char *expected) {
    std::string error;
    const bool ok = validatePostSettings(settings, kFov60, error);
    return !ok && error == expected;
}
} // namespace

TEST_CASE("F17 04: focal length from the field of view") {
    CHECK(near(lensFocalLength(kFov60, 0.024f), 0.020784609690826534f));
}

TEST_CASE("F17 04: circle of confusion is zero at the focus distance and signed around it") {
    const float k = lensCocScalePx(LensSettings{}, kFov60, 1080.0f);
    CHECK(near(k, 2.3304314167552147f));
    const float n = 0.05f;
    CHECK(near(lensCocPx(k, n / 1.5f, 3.0f, n), -2.3304314167552147f));
    CHECK(nearZero(lensCocPx(k, n / 3.0f, 3.0f, n)));
    CHECK(near(lensCocPx(k, n / 6.0f, 3.0f, n), 1.1652157083776074f));
}

TEST_CASE("F17 04: validation refuses each out-of-range field") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::string error;
    SUBCASE("defaults are valid") { CHECK(validatePostSettings(PostSettings{}, kFov60, error)); }
    SUBCASE("lens.sensorHeight") { PostSettings s; s.lens.sensorHeight = 0; CHECK(refused(s, "lens.sensorHeight out of range")); }
    SUBCASE("lens.fNumber") { PostSettings s; s.lens.fNumber = 0; CHECK(refused(s, "lens.fNumber out of range")); }
    SUBCASE("lens.focusDistance low") { PostSettings s; s.lens.focusDistance = 0.01f; CHECK(refused(s, "lens.focusDistance out of range")); }
    SUBCASE("lens.focusDistance inf") { PostSettings s; s.lens.focusDistance = inf; CHECK(refused(s, "lens.focusDistance out of range")); }
    SUBCASE("lens.bladeCount") { PostSettings s; s.lens.bladeCount = 2; CHECK(refused(s, "lens.bladeCount out of range")); }
    SUBCASE("lens.bladeRotation") { PostSettings s; s.lens.bladeRotation = nan; CHECK(refused(s, "lens.bladeRotation out of range")); }
    SUBCASE("bloom.strength") { PostSettings s; s.bloom.strength = 1.5f; CHECK(refused(s, "bloom.strength out of range")); }
    SUBCASE("bloom.levels") { PostSettings s; s.bloom.levels = 9; CHECK(refused(s, "bloom.levels out of range")); }
    SUBCASE("bloom.dirtIntensity") { PostSettings s; s.bloom.dirtIntensity = -1; CHECK(refused(s, "bloom.dirtIntensity out of range")); }
    SUBCASE("dof.maxRadiusPx") { PostSettings s; s.dof.maxRadiusPx = 0.5f; CHECK(refused(s, "dof.maxRadiusPx out of range")); }
    SUBCASE("motionBlur.shutterFraction") { PostSettings s; s.motionBlur.shutterFraction = 0; CHECK(refused(s, "motionBlur.shutterFraction out of range")); }
    SUBCASE("motionBlur.maxRadiusPx") { PostSettings s; s.motionBlur.maxRadiusPx = 65; CHECK(refused(s, "motionBlur.maxRadiusPx out of range")); }
    SUBCASE("motionBlur.samples") { PostSettings s; s.motionBlur.samples = 3; CHECK(refused(s, "motionBlur.samples out of range")); }
    SUBCASE("grade.evMin equal evMax") { PostSettings s; s.grade.evMin = 12; s.grade.evMax = 12; CHECK(refused(s, "grade.evMin out of range")); }
    SUBCASE("grade.evMax NaN") { PostSettings s; s.grade.evMax = nan; CHECK(refused(s, "grade.evMax out of range")); }
    SUBCASE("grade.evMin NaN") { PostSettings s; s.grade.evMin = nan; CHECK(refused(s, "grade.evMin out of range")); }
    SUBCASE("lensEffects.chromaticStrength") { PostSettings s; s.lensEffects.chromaticStrength = 2; CHECK(refused(s, "lensEffects.chromaticStrength out of range")); }
    SUBCASE("lensEffects.vignetteStrength") { PostSettings s; s.lensEffects.vignetteStrength = -0.1f; CHECK(refused(s, "lensEffects.vignetteStrength out of range")); }
    SUBCASE("lensEffects.grainStrength") { PostSettings s; s.lensEffects.grainStrength = 1.5f; CHECK(refused(s, "lensEffects.grainStrength out of range")); }
    SUBCASE("fovYRadians NaN") {
        CHECK(!validatePostSettings(PostSettings{}, nan, error));
        CHECK(error == "fovYRadians out of range");
    }
    SUBCASE("fovYRadians zero") {
        CHECK(!validatePostSettings(PostSettings{}, 0.0f, error));
        CHECK(error == "fovYRadians out of range");
    }
    SUBCASE("dirt intensity without a path is valid here") {
        PostSettings s;
        s.bloom.dirtIntensity = 1;
        CHECK(validatePostSettings(s, kFov60, error));
    }
}

TEST_CASE("F17 04: defaults mean no effect") {
    CHECK(!anyEffect(PostSettings{}));
    { PostSettings s; s.bloom.enabled = true; CHECK(anyEffect(s)); }
    { PostSettings s; s.dof.enabled = true; CHECK(anyEffect(s)); }
    { PostSettings s; s.motionBlur.enabled = true; CHECK(anyEffect(s)); }
    { PostSettings s; s.lensEffects.grainStrength = 0.5f; CHECK(anyEffect(s)); }
}

TEST_CASE("F17 04: a look-table path is the grade switch") {
    CHECK(PostSettings{}.bloom.dirtPath.empty());
    CHECK(PostSettings{}.grade.lutPath.empty());
    { PostSettings s; s.grade.lutPath = "look.cube"; CHECK(anyEffect(s)); }
    { PostSettings s; s.bloom.dirtPath = "dirt.png"; CHECK(!anyEffect(s)); }
}

TEST_CASE("F17 04: parameter blocks have their documented sizes and offsets") {
    CHECK(sizeof(GPUPostChainParams) == 56);
    CHECK(sizeof(GPULensParams) == 32);
    CHECK(sizeof(GPUBloomParams) == 16);
    CHECK(sizeof(GPUMotionBlurParams) == 16);
    CHECK(sizeof(GPUDisplayOpsParams) == 32);
    CHECK(offsetof(GPUPostChainParams, jitterX) == 48);
    CHECK(offsetof(GPUDisplayOpsParams, chromaticStrength) == 16);
}
