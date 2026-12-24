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
#include <limits>
#include <utility>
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
#include "volume_diagnostics.metal"
#pragma clang diagnostic pop

namespace {

float3 transmittanceTexel, multipleTexel; // the whole of each look-up table
unsigned transmittanceReads = 0;
float4 transmittanceLut(float2) {
    ++transmittanceReads;
    return float4(transmittanceTexel, 1);
}
float4 multipleLut(float2) { return float4(multipleTexel, 1); }

DayNightState noon() {
    DayNightState s;
    s.sunIrradiance = glm::dvec3(20);
    s.moonIrradiance = glm::dvec3(1);
    s.moonPhase = 1;
    return s;
}

constexpr float kNear = 0.1f;

// One output pixel and one cloud pixel of a camera two metres above the ground.
struct Pixel {
    GPUAtmosphereParams a{};
    GPUCloudParams p{};
    float4 depth{0.f}, scene{1, 2, 3, 1}, output, guide;
    atomic_uint counters[8]{};

    Pixel(const AtmosphereSettings& air, const DayNightState& state, glm::vec3 forward) {
        const glm::vec3 camera(0, 2, 0);
        const glm::mat4 projection(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, kNear, 0); // reverse, infinite, 90 degrees
        const glm::mat4 vp = projection * glm::lookAt(camera, camera + forward, glm::vec3(0, 0, 1)), inverse = glm::inverse(vp);
        a = makeAtmosphereParams(air, {}, state, camera, glm::value_ptr(inverse), glm::value_ptr(vp), 1, 1, 0, 0);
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
    // The scene seen through the air: a surface at a distance, or the sky.
    float3 apply(float distance) {
        depth = kNear / distance;
        atmosphere_apply(a, {transmittanceLut}, {multipleLut}, {[](float2) { return float4(0); }}, {&scene, 1}, {&depth, 1}, {&output, 1}, counters, uint2(0u, 0u));
        CHECK(counters[0].value == 0);
        return output.rgb;
    }
    // A direction below the horizon of the sky look-up table.
    float3 skyBelow() {
        std::vector<float4> table(2);
        a.skyWidth = 1; a.skyHeight = 2;
        atmosphere_sky_view(a, {transmittanceLut}, {multipleLut}, {table.data(), 1}, counters, uint2(0u, 1u));
        return table[1].rgb;
    }
    // Multiple scattering at the ground under a sun at the zenith.
    float3 multiple() {
        std::vector<float4> table(2 * 2);
        a.multiWidth = a.multiHeight = 2;
        atmosphere_multiscattering(a, {transmittanceLut}, {table.data(), 2}, counters, uint2(1u, 0u));
        return table[1].rgb;
    }
    void removeAir() {
        for (auto* c : {a.rayleighScattering, a.mieScattering, a.ozoneAbsorption}) std::fill_n(c, 3, 0.f);
        a.mieAbsorption = 0;
    }
};

TEST_CASE("atmosphere: the ground of the planet lights the sky tables, not the air in front of a surface") {
    transmittanceTexel = 1;
    multipleTexel = 0;
    DayNightState state = noon();
    state.sunDirection = state.moonDirection = glm::dvec3(0, 1, 0);
    Pixel down({}, state, {0, -1, 0});
    down.removeAir();
    const float albedo = down.a.groundAlbedo[0];

    CHECK(down.skyBelow().x == doctest::Approx(albedo / M_PI_F * (20 + 1)));
    const float3 seen = down.apply(5); // beyond the ground of the planet, two metres below
    CHECK((seen.x == 1 && seen.y == 2 && seen.z == 3));

    // Half of the directions meet the ground, and what comes back is scattered again.
    const float once = albedo / M_PI_F / 2, multiple = down.multiple().x;
    CHECK(multiple == doctest::Approx(once / (1 - albedo / 2)));
    std::fill_n(down.a.moonIrradiance, 3, 1e3f);
    CHECK(down.multiple().x == multiple);
}

TEST_CASE("atmosphere: the air in front of a near surface takes fewer samples, and at least eight") {
    DayNightState state = noon();
    state.sunDirection = glm::dvec3(0, 1, 0);
    state.moonDirection = glm::dvec3(0, -1, 0); // behind the planet: its table is not read
    Pixel level({}, state, {1, 0, 0});
    REQUIRE(level.a.marchSteps == 64);
    for (const auto& [distance, samples] : {std::pair{10.f, 8u}, {200.f, 22u}, {5000.f, 64u}}) {
        CAPTURE(distance);
        transmittanceReads = 0;
        level.apply(distance);
        CHECK(transmittanceReads == samples);
    }
}

TEST_CASE("atmosphere: the air scatters the light of the sun and of the moon and dims what is behind it") {
    transmittanceTexel = 0.5f;
    multipleTexel = 0.01f;
    DayNightState state = noon();
    state.sunDirection = state.moonDirection = glm::dvec3(0, 1, 0);
    const auto air = [&](double sun, double moon) {
        state.sunIrradiance = glm::dvec3(sun);
        state.moonIrradiance = glm::dvec3(moon);
        Pixel level({}, state, {1, 0, 0});
        level.scene = float4(0, 0, 0, 1);
        return level.apply(1e4f).x;
    };
    const float sunlit = air(20, 0);
    CHECK(sunlit > 0);
    CHECK(air(0, 20) == doctest::Approx(sunlit));
    CHECK(air(20, 20) == doctest::Approx(2 * sunlit));

    // Straight up through an exponential medium of scattering s and scale height H, the optical depth is s H (exp(-2/H) - exp(-top/H)).
    transmittanceTexel = multipleTexel = 0;
    Pixel zenith({}, state, {0, 1, 0});
    zenith.removeAir();
    std::fill_n(zenith.a.mieScattering, 3, 1e-3f);
    const float height = zenith.a.mieScaleHeight;
    CHECK(zenith.apply(9e4f).x == doctest::Approx(std::exp(-1e-3f * height * (std::exp(-2 / height) - std::exp(-9e4f / height)))).epsilon(0.01));
}

TEST_CASE("atmosphere: the disks of the sun and of the moon and the stars stand in the sky") {
    transmittanceTexel = 0.5f;
    DayNightState state = noon();
    const glm::dvec3 side(1, 0.2, 0);
    state.sunDirection = glm::normalize(side);
    state.moonDirection = glm::normalize(glm::dvec3(-1, -0.2, 0)); // full
    const auto sky = [&](glm::vec3 direction) { return Pixel({}, state, direction).apply(std::numeric_limits<float>::infinity()).x; };
    const DayNightSettings settings;
    CHECK(sky(side) == doctest::Approx(0.5 * 20 / (M_PI * std::pow(std::sin(settings.sunAngularRadius), 2))).epsilon(1e-3));
    state.moonDirection = glm::normalize(side);
    state.sunDirection = -state.moonDirection;
    CHECK(sky(side) == doctest::Approx(0.5 * 1 / (2.0 / 3.0 * M_PI * std::pow(std::sin(settings.moonAngularRadius), 2))).epsilon(1e-3));

    state.sunDirection = state.moonDirection = glm::dvec3(0, -1, 0);
    float brightest = 0;
    for (int i = 0; i < 4000; ++i) {
        const float azimuth = float(i) * 0.0061f, height = 0.3f + 0.1f * float(i % 7);
        brightest = std::max(brightest, sky(glm::normalize(glm::vec3(std::cos(azimuth), height, std::sin(azimuth)))));
    }
    CHECK(brightest > 0);
}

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

    transmittanceTexel = float3(0.5f, 0, 0); // the last red of the day
    CHECK(march(up, below).x > dark.x);
}

// A layer of cloud two kilometres from the camera, in front of a surface at ten, that keeps its history.
struct CloudLayer {
    static constexpr uint side = 4;
    using Image = std::vector<float4>;
    GPUCloudParams p{};
    Image raw = Image(side * side, float4(0.5f)), guide = Image(side * side, float4(2000, 10000, 0, 0)), output = raw;
    std::vector<GPUCloudHistory> previous{side * side}, next = previous;
    atomic_uint counters[8]{};

    CloudLayer() {
        const Pixel pixel({}, noon(), {1, 0, 0});
        p = pixel.p;
        std::copy_n(pixel.a.viewProjection, 16, p.previousViewProjection);
        const CloudSettings c;
        p.historyWeight = float(c.historyWeight); p.depthRelativeThreshold = float(c.depthRelativeThreshold); p.positionThreshold = float(c.positionThreshold);
        p.width = p.height = p.outputWidth = p.outputHeight = side;
        p.generation = 7;
    }
    void draw() {
        std::fill_n(counters, 8, atomic_uint{});
        for (uint i = 0; i < side * side; ++i)
            clouds_temporal(p, next.data(), previous.data(), counters, {raw.data(), side}, {guide.data(), side}, {output.data(), side}, uint2(i % side, i / side));
        std::swap(previous, next);
        p.flags = VOLUME_HISTORY_VALID;
    }
    // A chequer around the history, so that the neighbourhood of every pixel contains it.
    void chequer() {
        for (uint i = 0; i < side * side; ++i) raw[i] = float4(0.5f + ((i + i / side) % 2 ? 0.25f : -0.25f));
    }
    // Every pixel, or none, blends the history.
    bool reuses() {
        chequer();
        draw();
        const bool reused = counters[6].value != 0;
        CHECK(counters[6].value == (reused ? side * side : 0));
        for (uint i = 0; i < side * side; ++i)
            for (float value : {output[i].x, output[i].w}) CHECK(value == doctest::Approx(reused ? 0.5f + (raw[i].x - 0.5f) * (1 - p.historyWeight) : raw[i].x));
        return reused;
    }
};

TEST_CASE("clouds: the history is reused where it is of the same cloud, however old it is") {
    CloudLayer clouds;
    clouds.draw();
    CHECK(clouds.counters[6].value == 0); // there was none

    SUBCASE("the same cloud") { CHECK(clouds.reuses()); }
    SUBCASE("a hundred frames") {
        for (int i = 0; i < 100; ++i) {
            clouds.draw();
            CHECK(clouds.counters[6].value == 16);
        }
        CHECK(clouds.reuses());
    }
    SUBCASE("a history that the host declares invalid") {
        clouds.p.flags = 0;
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("another epoch") {
        ++clouds.p.generation;
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("no cloud before") {
        clouds.p.flags = 0;
        clouds.raw.assign(16, float4(0, 0, 0, 1));
        clouds.draw();
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("the wind carries the cloud within the threshold") {
        clouds.p.wind[0] = 10; clouds.p.timeSeconds = 5;
        CHECK(clouds.reuses());
    }
    SUBCASE("the wind carries the cloud beyond the threshold") {
        clouds.p.wind[0] = 10; clouds.p.timeSeconds = 15;
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("the wind brought the cloud from where it was") {
        clouds.p.wind[0] = 10; clouds.p.timeSeconds = 15;
        for (GPUCloudHistory& cloud : clouds.previous) cloud.worldPosition[0] -= 150;
        CHECK(clouds.reuses());
    }
    SUBCASE("a new surface in front") {
        for (float4& texel : clouds.guide) texel.g = 5000;
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("a foreign history is refused, unless the diagnostic asks for it") {
        GPUVolumeDiagnosticParams d{};
        d.fogIndices[0] = 16;
        for (uint i = 0; i < 16; ++i) volume_foreign_cloud_history(d, clouds.previous.data(), i);
        SUBCASE("refused") { CHECK_FALSE(clouds.reuses()); }
        SUBCASE("asked for") {
            clouds.p.corruption = VOLUME_CORRUPT_HISTORY;
            CHECK(clouds.reuses());
            CHECK(clouds.counters[2].value == 16);
        }
    }
}

} // namespace
