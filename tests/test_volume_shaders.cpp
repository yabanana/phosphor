// The kernels of the atmosphere, of the clouds and of the fog, run on the CPU.
#include "renderer/atmosphere.h"
#include "renderer/atmosphere_bindings.h"
#include "renderer/cloud_settings.h"
#include "renderer/fog_gi.h"
#include "renderer/fog_settings.h"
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
#include "msl/fog.metal"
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
    float3 skyBelow(float4 (*lut)(float2) = transmittanceLut) {
        std::vector<float4> table(2);
        a.skyWidth = 1; a.skyHeight = 2;
        atmosphere_sky_view(a, {lut}, {multipleLut}, {table.data(), 1}, counters, uint2(0u, 1u));
        return table[1].rgb;
    }
    // An opaque cloud of unit radiance at a distance, in front of the sky.
    float3 behindAir(float distance) {
        float4 cloud(1, 1, 1, 0), at(distance, p.maxDistance, 0, 0), unused;
        depth = 0.f;
        clouds_apply(p, a, counters, {&depth, 1}, {transmittanceLut}, {multipleLut}, {&cloud, 1}, {&at, 1}, {&output, 1}, {&scene, 1}, {&unused, 1}, uint2(0u, 0u));
        return output.rgb;
    }
    // From the ground straight up to the end of the atmosphere.
    float3 fromGround() {
        atmosphere_transmittance(a, {&output, 1}, counters, uint2(0u, 0u));
        return output.rgb;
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

// The table of transmittance, with the height above the ground where it is read for a value.
float4 heightLut(float2 uv) {
    const AtmosphereSettings s;
    const double n = s.transmittanceHeight, bottom = s.bottomRadius, top = s.topRadius;
    const double rho = (uv.y * n - 0.5) / (n - 1) * std::sqrt((top - bottom) * (top + bottom));
    return float4(float(rho * rho / (2 * bottom)));
}

TEST_CASE("atmosphere: the ground is lit half a metre above the point that the ray meets") {
    DayNightState state = noon();
    state.sunDirection = state.moonDirection = glm::dvec3(0, 1, 0);
    Pixel down({}, state, {0, -1, 0}); // from two metres
    down.removeAir();
    CHECK(down.skyBelow(heightLut).x == doctest::Approx(down.a.groundAlbedo[0] / M_PI_F * (20 + 1) * 0.5f));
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

    // Straight up through an exponential medium of scattering s and scale height H, the optical depth is s H (exp(-bottom/H) - exp(-top/H)).
    transmittanceTexel = multipleTexel = 0;
    Pixel zenith({}, state, {0, 1, 0});
    zenith.removeAir();
    std::fill_n(zenith.a.mieScattering, 3, 1e-3f);
    const auto through = [height = zenith.a.mieScaleHeight](float bottom, float top) {
        return doctest::Approx(std::exp(-1e-3f * height * (std::exp(-bottom / height) - std::exp(-top / height)))).epsilon(0.01);
    };
    CHECK(zenith.apply(9e4f).x == through(2, 9e4f));
    CHECK(zenith.fromGround().x == through(0, 1e5f));
    CHECK(zenith.behindAir(1000).x == 1); // the scene has no air
    zenith.p.flags = CLOUD_SCENE_HAS_ATMOSPHERE;
    CHECK(zenith.behindAir(1000).x == through(2, 1002)); // and none of the air behind the cloud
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
    void makeForeign() {
        GPUVolumeDiagnosticParams d{};
        d.fogIndices[0] = side * side;
        for (uint i = 0; i < side * side; ++i) volume_foreign_cloud_history(d, previous.data(), i);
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
        SUBCASE("and none is asked for") {}
        SUBCASE("and the diagnostic asks for a foreign one") {
            clouds.makeForeign();
            clouds.p.corruption = VOLUME_CORRUPT_HISTORY;
        }
        CHECK_FALSE(clouds.reuses());
    }
    SUBCASE("no cloud now") {
        clouds.raw.assign(16, float4(0, 0, 0, 1));
        clouds.draw();
        CHECK(clouds.counters[6].value == 0);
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
        clouds.makeForeign();
        SUBCASE("refused") { CHECK_FALSE(clouds.reuses()); }
        SUBCASE("asked for") {
            clouds.p.corruption = VOLUME_CORRUPT_HISTORY;
            CHECK(clouds.reuses());
            CHECK(clouds.counters[2].value == 16);
        }
    }
}

// What the fog is told of the probes, of the local lights and of the rays.
struct {
    std::vector<GPURtRay> rays;
    glm::vec3 blocked{0};
    bool refused = false;
} trace;

// A column of the fog in front of a camera two metres above the ground. The sun is above, the moon to one side, a lamp to the other.
struct FogColumn {
    static constexpr uint cells = 4;
    static constexpr float lamp = 7;
    GPUFogParams p{};
    GPUAtmosphereParams a{};
    GPUShadowParams shadows{};
    GPUProbeGridParams probes{};
    std::vector<GPUFogCell> current{cells}, previous = current, next = current;
    std::vector<GPUSampledLight> lights{2};
    atomic_uint counters[8]{};

    explicit FogColumn(double sunHeight = 1) {
        DayNightState state = noon();
        state.sunDirection = glm::dvec3(0, sunHeight, 0);
        state.moonDirection = glm::dvec3(0, 0, 1);
        const Pixel pixel({}, state, {1, 0, 0});
        a = pixel.a;
        const glm::mat4 view = glm::lookAt(glm::vec3(0, 2, 0), glm::vec3(1, 2, 0), glm::vec3(0, 0, 1));
        const FogSettings fog;
        std::copy_n(a.inverseViewProjection, 16, p.inverseViewProjection);
        std::copy_n(a.viewProjection, 16, p.previousViewProjection);
        std::copy_n(glm::value_ptr(view), 16, p.view);
        std::copy_n(a.cameraPosition, 3, p.cameraPosition);
        std::copy_n(a.sunDirection, 3, p.sunDirection); std::copy_n(a.sunIrradiance, 3, p.sunIrradiance);
        std::copy_n(a.moonDirection, 3, p.moonDirection); std::copy_n(a.moonIrradiance, 3, p.moonIrradiance);
        p.gridX = p.gridY = 1; p.gridZ = cells;
        p.nearDistance = float(fog.nearDistance); p.farDistance = float(fog.farDistance);
        p.densityAtBase = float(fog.densityAtBase); p.heightFalloff = float(fog.heightFalloff); p.maxDensity = float(fog.maxDensity);
        p.historyWeight = float(fog.historyWeight); p.positionThreshold = float(fog.positionThreshold); p.depthRelativeThreshold = float(fog.depthRelativeThreshold);
        p.maxTraceDistance = 1e6f;
        p.lightCount = 2; p.maxLocalLights = 2;
        p.generation = 7;
        std::fill_n(p.albedo, 3, 1.f);
        probes.countX = probes.countY = probes.countZ = 2;
        for (GPUShadowCascade& cascade : shadows.cascades) { cascade.viewProjection[14] = 0.5f; cascade.viewProjection[15] = 1; } // every point in the middle
    }
    // The light that the farthest cell scatters: that of a unit irradiance is 1.
    float inject(bool rays, float (*cascade)(float2) = nullptr) {
        trace.rays.clear();
        std::fill_n(counters, 8, atomic_uint{});
        for (uint z = 0; z < cells; ++z) {
            const uint3 cell(0, 0, z);
            if (rays) fog_inject_rt(p, current.data(), probes, nullptr, lights.data(), nullptr, nullptr, nullptr, a, counters, {}, {}, {transmittanceLut}, cell, nullptr, {}, {});
            else fog_inject(p, current.data(), probes, nullptr, lights.data(), nullptr, nullptr, nullptr, a, counters, {}, {}, {transmittanceLut}, cell, shadows, {cascade}, {cascade}, {cascade}, {cascade});
        }
        return current.back().source[0] / current.back().extinction * 4 * M_PI_F;
    }
    void filter() {
        std::fill_n(counters, 8, atomic_uint{});
        for (uint z = 0; z < cells; ++z) fog_temporal(p, next.data(), current.data(), previous.data(), counters, uint3(0, 0, z));
        std::swap(previous, next);
        p.flags = VOLUME_HISTORY_VALID;
    }
    void draw(float source) {
        inject(false);
        for (GPUFogCell& cell : current) std::fill_n(cell.source, 3, source);
        filter();
    }
    // Every cell, or none, blends the history, which has a source of 1.
    bool reuses() {
        draw(2);
        const bool reused = counters[6].value != 0;
        CHECK(counters[6].value == (reused ? cells : 0));
        for (const GPUFogCell& cell : previous) CHECK(cell.source[2] == doctest::Approx(reused ? 2 - p.historyWeight : 2));
        return reused;
    }
};

TEST_CASE("fog: the cascades shadow the sun alone, and a ray shadows any light") {
    transmittanceTexel = 0.5f;
    const auto approx = [](float value) { return doctest::Approx(value).epsilon(1e-4); };
    const auto shadowed = [](float2) { return 1.f; };
    const auto lit = [](float2) { return 0.f; };
    constexpr float sun = 10, moon = 0.5f, lamp = FogColumn::lamp;
    FogColumn fog;
    fog.p.lightCount = 0;
    CHECK(fog.inject(false, shadowed) == approx(sun + moon)); // without cascades to read
    fog.p.lightCount = 2;
    fog.p.flags = VOLUME_SHADOW_CSM;
    CHECK(fog.inject(false, lit) == approx(sun + moon + lamp));
    CHECK(fog.inject(false, shadowed) == approx(moon + lamp));
    CHECK(trace.rays.empty());

    CHECK(fog.inject(true) == approx(sun + moon + lamp));
    REQUIRE(trace.rays.size() == 4 * FogColumn::cells); // two samples of the lamps
    CHECK(trace.rays[0].tmax == 1e6f);
    CHECK(trace.rays[2].tmax == approx(3));
    for (const auto& [direction, rest] : {std::pair{glm::vec3(0, 1, 0), moon + lamp}, {glm::vec3(0, 0, 1), sun + lamp}, {glm::vec3(0, 0, -1), sun + moon}}) {
        trace.blocked = direction;
        CHECK(fog.inject(true) == approx(rest));
    }
    trace.blocked = glm::vec3(0);
    trace.refused = true;
    fog.inject(true);
    trace.refused = false;
    CHECK(fog.counters[0].value == 4 * FogColumn::cells);

    FogColumn night(-1); // no ray toward a light behind the planet
    night.p.lightCount = 0;
    CHECK(night.inject(true) == approx(moon));
    CHECK(trace.rays.size() == FogColumn::cells);
    std::fill_n(night.p.moonIrradiance, 3, 0.f);
    CHECK(night.inject(true) == 0);
    CHECK(trace.rays.empty());
    night.p.flags = VOLUME_ENABLE_GI;
    CHECK(night.inject(true) == approx(4 * M_PI_F));
}

TEST_CASE("fog: the history is reused where it is of the same medium, however old it is") {
    FogColumn fog;
    fog.draw(1);
    CHECK(fog.counters[6].value == 0); // there was none

    SUBCASE("the same medium") { CHECK(fog.reuses()); }
    SUBCASE("a hundred frames") {
        for (int i = 0; i < 100; ++i) {
            fog.draw(1);
            CHECK(fog.counters[6].value == FogColumn::cells);
        }
        CHECK(fog.reuses());
    }
    SUBCASE("a history that the host declares invalid") {
        fog.p.flags = 0;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("another epoch") {
        ++fog.p.generation;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("a cell that had no value") {
        for (GPUFogCell& cell : fog.previous) cell.valid = 0;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("a little denser") {
        fog.p.densityAtBase *= 1.04f;
        CHECK(fog.reuses());
    }
    SUBCASE("much denser") {
        fog.p.densityAtBase *= 1.1f;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("another place") {
        for (GPUFogCell& cell : fog.previous) cell.worldPosition[1] += 1.5f;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("behind the last camera") {
        for (float& value : fog.p.previousViewProjection) value = -value;
        CHECK_FALSE(fog.reuses());
    }
    SUBCASE("a foreign history is refused, unless the diagnostic asks for it") {
        GPUVolumeDiagnosticParams d{};
        d.fogX = d.fogY = 1; d.fogZ = FogColumn::cells;
        for (uint i = 0; i < FogColumn::cells; ++i) volume_foreign_fog_history(d, fog.previous.data(), i);
        SUBCASE("refused") { CHECK_FALSE(fog.reuses()); }
        SUBCASE("asked for") {
            fog.p.corruption = VOLUME_CORRUPT_HISTORY;
            CHECK(fog.reuses());
            CHECK(fog.counters[2].value == FogColumn::cells);
        }
    }
}

} // namespace

float3 giIrradiance(float3, float3, const GPUProbeGridParams&, const GPUProbeState*, texture2d<float>, texture2d<float>, bool) { return M_PI_F; }
// The second of the lamps, three metres away.
DISample diSampleTexturedLight(const GPUSampledLight&, uint index, float2, float3, const GPUEmissiveSurface*, const GPUMaterial*, const DITextureHandle*, u64, u64) {
    CHECK(index == 1);
    return {float3(0, 0, -1), FogColumn::lamp / 2, 3, 1, true, true};
}
GPURtHit rtTrace(const GPURtRay& ray, instance_acceleration_structure, intersection_function_table<triangle_data, instancing>, const GPUInstance*, uint, RtPayloadLite&) {
    trace.rays.push_back(ray);
    GPURtHit hit{};
    hit.t = trace.refused ? -2.f : -1.f;
    hit.hit = glm::dot(trace.blocked, glm::vec3(ray.dx, ray.dy, ray.dz)) > 0.9f;
    return hit;
}
