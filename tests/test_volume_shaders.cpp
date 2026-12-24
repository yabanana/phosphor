// The kernels of the atmosphere and of the clouds, run on the CPU.
#include "renderer/atmosphere.h"
#include "renderer/atmosphere_bindings.h"
#include "renderer/cloud_settings.h"
#include "renderer/volume_math.h"
#include "renderer/volume_noise.h"

#include <doctest/doctest.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include <metal_stdlib>

namespace {
struct {
    unsigned evaluated = 0, dense = 0;
} density; // what the cloud kernels asked of the density field
} // namespace

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // the shaders define more functions than the tests call
#pragma clang diagnostic ignored "-Wunknown-attributes"
#include "atmosphere.metal"
namespace phosphor {
template <typename... T> float countedCloudShape(T... p) {
    const float value = volumeCloudShape(p...);
    ++density.evaluated;
    density.dense += value > 0;
    return value;
}
} // namespace phosphor
#define volumeCloudShape countedCloudShape
#include "clouds.metal"
#undef volumeCloudShape
#pragma clang diagnostic pop

namespace {

float3 transmittanceTexel, multipleTexel; // the whole of each look-up table
float4 transmittanceLut(float2) { return float4(transmittanceTexel, 1); }
float4 multipleLut(float2) { return float4(multipleTexel, 1); }

DayNightState noon() {
    DayNightState s;
    s.sunIrradiance = glm::dvec3(20);
    s.moonIrradiance = glm::dvec3(1);
    s.moonPhase = 1;
    return s;
}

// One output pixel and one cloud pixel of a camera two metres above the ground.
struct Pixel {
    GPUAtmosphereParams a{};
    GPUCloudParams p{};
    float4 depth{0.f}, scene{0.f}, output, guide;
    atomic_uint counters[8]{};

    Pixel(const AtmosphereSettings& air, const DayNightState& state, glm::vec3 forward) {
        const glm::vec3 camera(0, 2, 0);
        const glm::mat4 projection(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0.1f, 0); // reverse, infinite, 90 degrees
        const glm::mat4 vp = projection * glm::lookAt(camera, camera + forward, glm::vec3(0, 0, 1)), inverse = glm::inverse(vp);
        a = makeAtmosphereParams(air, {}, state, {}, camera, glm::value_ptr(inverse), glm::value_ptr(vp), 1, 1, 0, 0);
        std::copy_n(glm::value_ptr(inverse), 16, p.inverseViewProjection);
        std::copy_n(glm::value_ptr(camera), 3, p.cameraPosition);
        const CloudSettings c;
        p.baseHeight = float(c.baseHeight); p.topHeight = float(c.topHeight); p.coverage = 1; p.densityScale = 1;
        p.noiseScale = float(c.noiseScale); p.erosionScale = float(c.erosionScale); p.seed = c.seed;
        p.extinction = 1e-4f; p.albedo = 1; p.anisotropy = 0.6f; p.maxDistance = 1e5f;
        p.marchSteps = 32; p.lightSteps = 1; p.lightStepDistance = 400;
        p.width = p.height = p.outputWidth = p.outputHeight = 1;
    }
    float3 march() {
        density = {};
        clouds_march(p, a, counters, {&depth, 1}, {transmittanceLut}, {multipleLut}, {&output, 1}, {&guide, 1}, uint2(0u, 0u));
        CHECK(counters[0].value == 0);
        return output.rgb;
    }
};

TEST_CASE("clouds: light is marched only toward a light that the planet leaves visible") {
    transmittanceTexel = float3(0, 0.5f, 0.25f); // a guard on one channel alone would miss it
    multipleTexel = 0.01f;
    DayNightState state = noon();
    const glm::dvec3 up(0, 1, 0), below(0, -1, 0);
    const auto march = [&](glm::dvec3 sun, glm::dvec3 moon) {
        state.sunDirection = sun;
        state.moonDirection = moon;
        return Pixel({}, state, {0, 1, 0}).march();
    };
    const float3 dark = march(below, below);
    const unsigned samples = density.evaluated, dense = density.dense;
    CHECK(samples == 32);
    REQUIRE(dense > 0);
    CHECK(dark.x > 0); // the sky still lights the cloud

    const float3 day = march(up, below);
    CHECK(density.evaluated == samples + dense);
    CHECK(day.x == dark.x);
    CHECK(day.y > day.z);
    CHECK(day.z > dark.z);

    const float3 night = march(below, up);
    CHECK(density.evaluated == samples + dense);
    CHECK(night.y - dark.y == doctest::Approx((day.y - dark.y) / 20));

    march(up, up);
    CHECK(density.evaluated == samples + 2 * dense);
}

} // namespace
