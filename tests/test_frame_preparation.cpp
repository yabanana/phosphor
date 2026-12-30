#include "options/launch_options.h"
#include "renderer/render_resolution.h"
#include "testbench/scene_lighting.h"
#include "testbench/transparency_validation.h"

#include <doctest/doctest.h>

using namespace phosphor;

TEST_CASE("frame preparation: every resolve mode keeps its shader bits") {
    // Independent shader ABI. Sun, direct, GI, reflection, physical sky, external diffuse, back GI.
    for (u32 bits = 0; bits < 512; ++bits) {
        CAPTURE(bits);
        LaunchOptions options;
        if (bits & 1) options.shadows = ShadowMode::CSM;
        if (bits & 2) options.directLighting = DirectLightingMode::Clustered;
        if (bits & 4) options.gi = GiMode::DDGI;
        if (bits & 8) options.reflections = ReflectionMode::SSR;
        if (bits & 16) options.materialScene = "furnace-base";
        options.corpusRig = bits & 32;
        options.legacyEnvironment = bits & 64;
        const bool composite = bits & 128;
        const bool back = bits & 256;
        const auto lighting = SceneLighting::from(options);
        const u32 actual = lighting.resolveFlags({.compositeReady = composite, .backIrradiance = back});
        CHECK((actual & 7u) == (bits & 7u));
        CHECK(bool(actual & 8u) == (composite && (bits & 8)));
        CHECK(bool(actual & 16u) == (composite || ((bits & 48) && !(bits & 64))));
        CHECK(bool(actual & 32u) == composite);
        CHECK(bool(actual & 64u) == back);
        CHECK((actual & ~127u) == 0u);
    }
}

TEST_CASE("frame preparation: one fixture, changing atmosphere and composite readiness") {
    LaunchOptions options;
    options.reflectionScene = "specular-environment";
    options.reflections = ReflectionMode::RT;
    const auto lighting = SceneLighting::from(options);
    const auto fixture = lighting.environment(nullptr);
    const std::array<float, 3> sky{0.03f, 0.035f, 0.045f};
    CHECK(fixture.lighting.skyRadiance == sky);
    // The existing reference export excludes the analytic reflection fixture.
    CHECK(fixture.reference().skyRadiance == GiEnvironment{}.skyRadiance);
    CHECK(lighting.resolveFlags({.compositeReady = false}) == 0u);
    CHECK(lighting.resolveFlags({.compositeReady = true}) == 56u);
    CHECK(lighting.resolveFlags({.compositeReady = false}) == 0u);

    GiEnvironment live{{1, 2, 3}, 0.02f, 43, true};
    const auto captured = lighting.environment(&live);
    live.skyRadiance[0] = 4;
    ++live.externalRevision;
    CHECK(captured.lighting.skyRadiance[0] == 1);
    CHECK(captured.reference().externalRevision == 43);
    CHECK(captured.reference().sunAngularRadius == 0.02f);
    CHECK(captured.lighting.continuousCelestialUpdate);
    CHECK(lighting.environment(&live).lighting.externalRevision == 44);
    CHECK(lighting.environment(&live).reference().skyRadiance == live.skyRadiance);
}

TEST_CASE("frame preparation: material sky is resolved once, including a black fixture") {
    LaunchOptions options;
    options.materialScene = "oit-test-environment";
    SceneLighting lighting;
    {
        TransparencyValidation::ScopedTestEnvironment setup(0.75f);
        lighting = SceneLighting::from(options);
    }
    const std::array<float, 3> expected{0.75f, 0.75f, 0.75f};
    CHECK(lighting.environment(nullptr).reference().skyRadiance == expected);
    options.materialScene = "pyr-checker";
    const auto black = SceneLighting::from(options);
    CHECK(black.environment(nullptr).lighting.skyRadiance == GiEnvironment{}.skyRadiance);
    CHECK(black.resolveFlags({}) == 16u);
    CHECK(SceneLighting::from({}).resolveFlags({}) == 0u);
    options.corpusRig = true;
    CHECK(SceneLighting::from(options).environment(nullptr).reference().skyRadiance[0] == 0.5f);
}

TEST_CASE("frame preparation: odd extents, smallest target and Hi-Z boundary") {
    LaunchOptions options;
    RenderResolution scale(0.5f);
    const auto size = scale.extent({1281, 721}, 0, options);
    CHECK(size.width == 641);
    CHECK(size.height == 361);
    CHECK(scale.extent({1, 3}, 0, options).height == 32);
    options.referenceScale = 4;
    CHECK(scale.extent({2048, 2048}, 0, options).fitsHiZ());
    CHECK_FALSE(scale.extent({2049, 2048}, 0, options).fitsHiZ());
    CHECK_FALSE(scale.extent({2048, 2049}, 0, options).fitsHiZ());
}

TEST_CASE("frame preparation: only an acquired dynamic frame samples the GPU") {
    LaunchOptions options;
    options.drsBudget = 10;
    RenderResolution scale(0.75f);
    int reads = 0;
    const auto update = [&](u32 frame, float ms) {
        return scale.acquire({1024, 512}, frame, options, [&] { ++reads; return ms; }).render.width;
    };
    CHECK(update(30, 50) == 768);
    options.dynamicResolution = true;
    CHECK(update(0, 50) == 768);
    CHECK(update(29, 50) == 768);
    CHECK(reads == 0);
    CHECK(update(30, 11) == 768);
    CHECK(update(60, 8) == 768);
    CHECK(update(90, 0) == 768);
    CHECK(update(120, 11.01f) == 704);
    CHECK(update(150, 7.99f) == 768);
    CHECK(reads == 5);
    for (u32 i = 6; i < 16; ++i) update(30 * i, 50);
    CHECK(update(480, 50) == 512);
    for (u32 i = 17; i < 27; ++i) update(30 * i, 1);
    CHECK(update(810, 1) == 1024);
}

TEST_CASE("frame preparation: the resolution script also determines the capture reservation") {
    LaunchOptions options;
    options.dynamicResolution = true;
    options.resolutionScript = 30;
    RenderResolution scale(0.625f);
    constexpr u32 widths[] = {1024, 768, 512, 896, 1024};
    int reads = 0;
    for (u32 frame = 0; frame <= 120; ++frame) {
        const auto reserved = scale.extent({1024, 512}, frame, options);
        const auto size = scale.acquire({1024, 512}, frame, options, [&] { ++reads; return 100.0f; });
        CHECK(reserved.width == widths[frame / 30]);
        CHECK(size.render == reserved);
    }
    CHECK(reads == 0);
}

TEST_CASE("frame preparation: graph identity distinguishes render and drawable even with equal backing") {
    using Size = RenderSize;
    const Size native{{1280, 720}, {1280, 720}};
    const Size reduced{{1280, 720}, {640, 360}};
    const Size reference{{640, 360}, {1280, 720}};
    CHECK(native != reduced);
    CHECK(native != reference);
    CHECK(native.backing() == reduced.backing());
    CHECK(native.backing() == reference.backing());
    const Size narrow{{16, 720}, {32, 360}};
    CHECK(narrow.backing().width == 32);
    CHECK(narrow.backing().height == 720);
}

TEST_CASE("frame preparation: parsed resolution controls activate post and agree at first use") {
    const char* argv[] = {"phosphor", "--render-scale", "0.625", "--dynamic-resolution", "--drs-budget", "12"};
    LaunchOptions options;
    std::string error;
    REQUIRE_MESSAGE(parseLaunchOptions(6, argv, options, error), error);
    REQUIRE(options.post);
    RenderResolution scale(options.renderScale);
    const auto reserved = scale.extent({1920, 1080}, 0, options);
    const auto first = scale.acquire({1920, 1080}, 0, options, [] { return 100.0f; });
    CHECK(first.render == reserved);
    CHECK(first.render.width == 1200);
    CHECK(first.render.height == 675);
    CHECK(first.drawable.width == 1920);
    CHECK(first.backing() == first.drawable);
}

TEST_CASE("frame preparation: decals sync before the first graph and reuse the last acquired capacity on drops") {
    using Size = RenderSize;
    using Extent = RenderSize::Extent;
    CHECK(Size{}.decalCapacity({17, 0}, 0) == Extent{32, 32});
    CHECK(Size{}.decalCapacity({641, 481}, 2) == Extent{1282, 962});
    const Size submitted{{640, 480}, {1280, 960}};
    CHECK(submitted.decalCapacity({1024, 600}, 1) == Extent{1280, 960});
    const Size reduced{{640, 480}, {320, 240}};
    CHECK(reduced.decalCapacity({1024, 600}, 2) == Extent{640, 480});
}
