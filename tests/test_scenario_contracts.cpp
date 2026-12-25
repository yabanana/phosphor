// Every validation scenario belongs to exactly one family and the catalogue says what its bench declares.
#include <doctest/doctest.h>

#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "testbench/chess_fixture.h"
#include "testbench/decal_validation.h"
#include "testbench/glass_receiver_validation.h"
#include "testbench/lighting_validation.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/reflection_validation.h"
#include "testbench/scenario_catalogue.h"
#include "testbench/terrain_fixture.h"
#include "testbench/testbench.h"
#include "testbench/transmission_validation.h"
#include "testbench/transmissive_shadow_validation.h"
#include "testbench/transparency_validation.h"

#include <cstddef>
#include <initializer_list>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;
using phosphor::test::NullTextureManager;

namespace {

using Names = std::set<std::string>;

Names names(std::initializer_list<std::span<const std::string_view>> lists,
            std::initializer_list<std::string_view> more = {}) {
    Names out(more.begin(), more.end());
    for (const auto list : lists) out.insert(list.begin(), list.end());
    return out;
}

template <typename Bench>
bool isA(const TestBench& bench) {
    return dynamic_cast<const Bench*>(&bench) != nullptr;
}

float noEnvironment(std::string_view) { return 0.0f; }

struct Family {
    std::string_view name;
    std::string TestBenchParams::*option; // families that share an option share one namespace
    bool (*accepts)(std::string_view);
    std::size_t count; // accepted.size(): guards a list against a silent shrink
    Names accepted, refused;
    // The material families only: what the catalogue must answer.
    ScenarioFamily family = ScenarioFamily::None;
    bool (*built)(const TestBench&) = nullptr;
    float (*environment)(std::string_view) = nullptr;
};

// The lists the families publish, the rigs that are in no list, and one accepted and one refused example per `/` field.
std::vector<Family> families() {
    using T = TransparencyValidation;
    using P = ParticleValidation;
    constexpr auto material = &TestBenchParams::materialScenario;
    return {
        {"terrain", material, TerrainFixture::validScenario, 37,
         names({TerrainFixture::scenarios()},
               {"terrain/layers=2", "terrain/height=off", "terrain/coat=on", "terrain/coat=off", "terrain/coat=zero",
                "terrain/coat=spec/ior=1.4", "terrain/coat=union", "terrain/furnace=on", "terrain/layerblocks=on",
                "terrain/block=coat/blockless=on/weights=0,1,0,0"}),
         {"terrain/layers=5", "terrain/height=half", "terrain/coat=matte", "terrain/ior=1.4", "terrain/furnace=off",
          "terrain/layerblocks=on/furnace=on", "terrain/blockless=on", "terrain/block=coat", "terrain/ramp=up",
          "terrain/weights=1,0,0", "terrain/single=4", "terrain/hit=on", "terrain/owner=on"},
         ScenarioFamily::Terrain, isA<TerrainFixture>, TerrainFixture::environmentRadiance},
        {"chess", material, ChessFixture::validScenario, 14,
         names({ChessFixture::rigs()},
               {"chess-backlight/mask=1", "chess-backlight/mask=1/emit=1", "chess-backlight/transmission=0.5",
                "chess-backlight/tint=white", "chess-backlight/panel=off", "chess-sidelight/weight=0.5",
                "chess-sidelight/scale=2", "chess-sidelight/sss=off", "chess-sidelight/zoom=2",
                "chess-sidelight/view=white", "chess-shadow/tops=hidden"}),
         {"chess-backlight/mask=2", "chess-backlight/emit=1", "chess-sidelight/transmission=0.5",
          "chess-sidelight/tint=white", "chess-shadow/panel=off", "chess-shadow/weight=0.5", "chess-shadow/scale=2",
          "chess-shadow/sss=off", "chess-shadow/zoom=2", "chess-shadow/view=white", "chess-backlight/tops=hidden"},
         ScenarioFamily::Chess, isA<ChessFixture>, ChessFixture::environmentRadiance},
        {"transmission", material, TransmissionValidation::validScenario, 11,
         names({TransmissionValidation::scenarios()}),
         {"transmission-attenuation/bg=1"},
         ScenarioFamily::Transmission, isA<TransmissionValidation>, TransmissionValidation::environmentRadiance},
        {"transparency", material, T::validScenario, 146,
         names({T::scenarios(), T::litScenarios(), T::litVariantScenarios(), T::cullScenarios(),
               T::litShadowScenarios(), T::giRoomScenarios(), T::costScenarios(), T::rasterScenarios(),
               T::fogScenarios(), T::rasterVolumeScenarios(), T::rasterExitScenarios(), T::rasterLiquidScenarios(),
               T::rasterDispersionScenarios()},
               {T::PyramidRig, T::RasterThinOverlap, T::RasterVolumeToggle, T::PaneRoom, T::ClipBlendOrbit, T::ClipGlassOrbit, T::RouteGlass, T::RouteTwinBlend,
                T::RouteMixed, T::RouteToggle, T::PartialRenderRig, T::ActivationToggle, T::TinyQuad,
                "oit-quads/order=sorted", "oit-absorbers/order=front", "oit-planes-1/dup=1", "oit-quads/bg=1",
                "oit-planes-1/light=1", "oit-quads/n=1024", "pane-room/bg=1", "fog-pane-400/opaque=1",
                "route-glass/mirror=1", "route-toggle/routed=1", "route-toggle/blend=1", "route-toggle/thin=1",
                "route-toggle/strip=1", "route-toggle/solo=1", "route-toggle/late=1",
                "route-toggle/late=1/declared=1", "route-toggle/hold=trans", "route-toggle/hold=liquid",
                "route-toggle/hold=thick", "route-toggle/hold=spawn", "route-toggle/hold=own",
                "route-toggle/hold=move", "route-toggle/hold=rebuild", "route-toggle/hold=sheen",
                "route-toggle/hold=tt", "route-toggle/hold=nb-spawn", "route-toggle/hold=nb-rebuild",
                "route-toggle/hold=sheen-new", "route-toggle/hold=nb-glass", "route-toggle/hold=nb-liquid-rebuild",
                "route-toggle/hold=tt-new", "route-toggle/hold=shrink", "route-toggle/hold=trans-new",
                "lit-grid-half/bg=1", "lit-textured-alpha1/tt-twin=1", "lit-textured-alpha1/tt-plain=1",
                "lit-textured-alpha1/xf-candidate=1", "lit-textured-alpha1/xf-twin=1", "lit-shadow-half/bg=1",
                "gi-room-half/bg=1", "ras-thin-smooth/mirror=1", "ras-thin-smooth/untinted=1",
                "ras-thin-smooth/grazing=1", "ras-thin-overlap/back=1", "ras-budget-pane/bg=1",
                "ras-budget-pane/liquid=1", "ras-budget-pane/thickness=0.05",
                "ras-budget-pane/thickness=0.05/dispersion=1", "ras-volume-slab/double-sided=1",
                "ras-volume-slab/mirror=1", "ras-absorption/clear=1", "ras-foreground/mirror=1",
                "ras-foreground/emitter=1", "ras-foreground/emitter=soft", "ras-volume-toggle/state=opaque",
                "ras-volume-toggle/state=blend", "ras-volume-toggle/state=absent", "ras-liquid-flat-bed/hint=0",
                "ras-liquid-flat-bed/mirror=1", "ras-liquid-flat-bed/dispersion=20",
                "ras-liquid-flat-bed/hint=0/dispersion=20", "ras-dispersion/dispersion=0", "ras-dispersion/mirror=1",
                "oit-partial-render/bursts=0", "oit-partial-render/no-far=1", "oit-partial-render/over=1",
                "oit-partial-render/bg=1", "oit-partial-render/particles=1", "cost-pane-1/bg=1", "cost-quad64/env=0",
                "cost-glass-pane/volume=1", "cost-particles/n=1048576", "activation-toggle/declared=1",
                "activation-toggle/grow=1", "activation-toggle/state=opaque", "activation-toggle/state=blend",
                "activation-toggle/state=absent", "tiny-quad/bg=1", "cull-classes/bg=1", "cull-classes/toggle=1",
                "cull-classes/q5-single=1", "cull-mixed-overflow/bg=1", "cull-lit-alpha1/normal-tex=1"}),
         {"oit-planes-1/order=sorted", "oit-quads/dup=1", "oit-quads/bg=0", "oit-planes-6/light=1",
          "oit-absorbers/n=1024", "pyr-checker/bg=1", "pane-room/bg=0", "clip-blend-orbit/bg=1",
          "clip-glass-orbit/bg=1", "fog-pane/opaque=1", "route-mixed/mirror=1", "route-glass/routed=1",
          "route-glass/blend=1", "route-glass/thin=1", "route-toggle/strip=1/blend=1", "route-toggle/solo=1/routed=1",
          "route-toggle/late=1/thin=1", "route-toggle/declared=1", "route-toggle/hold=none", "lit-grid-opaque/bg=1",
          "lit-grid-half/tt-twin=1", "lit-grid-half/tt-plain=1", "lit-grid-half/xf-candidate=1",
          "lit-grid-half/xf-twin=1", "lit-shadow-opaque/bg=1", "gi-room-opaque/bg=1", "ras-thin-rough/untinted=1",
          "ras-thin-rough/grazing=1", "ras-thin-smooth/back=1", "ras-thin-smooth/bg=1", "ras-thin-smooth/liquid=1",
          "ras-thin-smooth/thickness=0.05", "ras-budget-pane/dispersion=1", "ras-absorption/double-sided=1",
          "ras-volume-slab/clear=1", "ras-offscreen/mirror=1", "ras-offscreen/emitter=1",
          "ras-volume-toggle/state=none", "ras-liquid-flat-bed/hint=1", "ras-liquid-flat-bed/mirror=1/dispersion=20",
          "ras-dispersion/dispersion=1", "oit-partial-render/bursts=0/over=1", "oit-partial-render/particles=0",
          "cost-pane-1/env=0", "cost-pane-1/volume=1", "cost-pane-1/n=1048576", "activation-toggle/declared=1/grow=1",
          "activation-toggle/state=none", "tiny-quad/grow=1", "cull-classes/normal-tex=1",
          "cull-mixed-overflow/toggle=1", "cull-mixed-overflow/q5-single=1"},
         ScenarioFamily::Transparency, isA<T>, T::environmentRadiance},
        {"particle", material, P::validScenario, 25,
         names({P::scenarios(), P::collisionScenarios(), P::imageScenarios(), P::litScenarios(), P::mediaScenarios()},
               {"particles-pool/pause=1", "particles-pool/orbit=1", "particles-budget/bg=1",
                "particles-budget/n=1048576", "particles-budget/collide=1", "particles-budget/lit=1",
                "particles-bounce/mirror=1", "particles-bounce-offscreen/onscreen=1", "particles-image-sparse/late=1",
                "particles-lit-sun/late=1", "particles-soft/late=1", "particles-lit-sun/clip=1"}),
         {"particles-budget/pause=1", "particles-budget/orbit=1", "particles-pool/bg=1", "particles-pool/n=1048576",
          "particles-pool/collide=1", "particles-pool/lit=1", "particles-pool/mirror=1",
          "particles-bounce/onscreen=1", "particles-pool/late=1", "particles-soft/clip=1"},
         ScenarioFamily::Particle, isA<P>, P::environmentRadiance},
        {"decal", material, DecalValidation::validScenario, 70,
         names({DecalValidation::scenarios()},
               {"cost-decals/bg=1", "cost-decals/tex=1", "cost-decals/attached=1", "cost-decals/normal=1"}),
         {"decal-mask-64/bg=1", "decal-mask-64/tex=1", "decal-mask-64/attached=1", "decal-mask-64/normal=1",
          "cost-decals/bg=1/tex=1"},
         ScenarioFamily::Decal, isA<DecalValidation>, DecalValidation::environmentRadiance},
        {"transmissive-shadow", material, TransmissiveShadowValidation::validScenario, 17,
         names({TransmissiveShadowValidation::scenarios(), TransmissiveShadowValidation::scenarios(ShadowSuite::Indirect),
               TransmissiveShadowValidation::scenarios(ShadowSuite::Blended), TransmissiveShadowValidation::scenarios(ShadowSuite::OpenGhost)}),
         {"blend-ghost/bg=1"},
         ScenarioFamily::TransmissiveShadow, isA<TransmissiveShadowValidation>, noEnvironment},
        {"glass-receiver", material, GlassReceiverValidation::validScenario, 4,
         names({GlassReceiverValidation::scenarios()}),
         {"glass-btdf-sun/bg=1"},
         ScenarioFamily::GlassReceiver, isA<GlassReceiverValidation>, noEnvironment},
        {"material", material, MaterialValidation::validScenario, 95,
         names({MaterialValidation::scenarios()}),
         {"base-grid-sun/bg=1"},
         ScenarioFamily::Material, isA<MaterialValidation>,
         [](std::string_view name) { return MaterialValidation::spec(name).environment; }},
        {"lighting", &TestBenchParams::lightingScenario,
         LightingValidation::validScenario, 13,
         names({LightingValidation::scenarios()}),
         {"cornell/bg=1"}},
        {"reflection", &TestBenchParams::reflectionScenario,
         ReflectionValidation::validScenario, 13,
         names({ReflectionValidation::scenarios()}),
         {"mirror/bg=1"}},
    };
}

} // namespace

TEST_CASE("rf.03.one_family") {
    const std::vector<Family> all = families();
    const auto claims = [&](const Family& family, const std::string& scenario) {
        int n = 0;
        for (const Family& other : all) n += other.option == family.option && other.accepts(scenario);
        return n;
    };
    for (const Family& family : all) {
        CAPTURE(family.name);
        CHECK(family.accepted.size() == family.count);
        for (const std::string& scenario : family.accepted) {
            CAPTURE(scenario);
            CHECK(family.accepts(scenario));
            CHECK(claims(family, scenario) == 1);
        }
        for (const std::string& scenario : family.refused) {
            CAPTURE(scenario);
            CHECK(claims(family, scenario) == 0);
        }
    }
}

TEST_CASE("rf.75.catalogue_matches_factory") {
    for (const Family& family : families()) {
        CAPTURE(family.name);
        if (family.option != &TestBenchParams::materialScenario) continue;
        for (const std::string& scenario : family.accepted) {
            CAPTURE(scenario);
            const ScenarioFacts facts = materialScenario(scenario);
            REQUIRE(facts.family == family.family);
            TestBenchParams params;
            params.materialScenario = scenario;
            CHECK(family.built(*createTestBench(TestBenchType::PBRGrid, params)));
            // These benches refuse a toggle period that has nothing to toggle.
            params.materialToggleEvery = 60;
            const bool refuses = (family.family == ScenarioFamily::Transparency || family.family == ScenarioFamily::Decal ||
                                  family.family == ScenarioFamily::Material) &&
                                 !facts.toggles && !facts.specularGrid;
            if (refuses)
                CHECK_THROWS_AS((void)createTestBench(TestBenchType::PBRGrid, params), std::invalid_argument);
            else
                CHECK_NOTHROW((void)createTestBench(TestBenchType::PBRGrid, params));
        }
        for (const std::string& scenario : family.refused) {
            CAPTURE(scenario);
            CHECK(materialScenario(scenario).family == ScenarioFamily::None);
        }
    }
    CHECK(materialScenario("").family == ScenarioFamily::None);
}

// The chess overrides path is read after its external asset loads: only a device run covers it.
TEST_CASE("rf.75.factory_forwards_parameters") {
    const auto create = [](const TestBenchParams& params) {
        return createTestBench(TestBenchType::PBRGrid, params);
    };
    const auto scripted = [](const TestBench& bench) {
        glm::vec3 position, target;
        bool cut = false;
        return bench.scriptedCamera(0.0, position, target, cut);
    };
    TestBenchParams params;

    params.materialScenario = "terrain";
    params.terrainTexturesPath = "textures";
    CHECK(create(params)->assetSource() == std::string_view("textures"));

    params.materialScenario = "chess-backlight";
    params.scenePath = "chess.gltf";
    CHECK(create(params)->assetSource() == std::string_view("chess.gltf"));

    params.materialScenario = "transmission-attenuation";
    params.transmissionMotion = true;
    CHECK(scripted(*create(params)));

    params.materialScenario = "specular-grid-sun";
    params.materialMotion = true;
    CHECK(scripted(*create(params)));

    // The add, one held update, the apply and the un-routing update need toggleEvery + 3 updates.
    params.materialScenario = "route-toggle/late=1";
    params.materialToggleEvery = 60;
    params.runUpdates = 62;
    CHECK_THROWS_AS((void)create(params), std::invalid_argument);

    const auto listing = [&](OitOrderKind kind) {
        TestBenchParams ordered;
        ordered.materialScenario = "oit-planes-2";
        ordered.oitOrder.kind = kind;
        const auto bench = create(ordered);
        ECS ecs;
        GpuScene scene;
        NullTextureManager textures;
        bench->setup(ecs, scene, textures);
        const auto listed = dynamic_cast<const TransparencyValidation&>(*bench).blendedListing();
        return std::vector<u32>(listed.begin(), listed.end());
    };
    CHECK(listing(OitOrderKind::Forward) == std::vector<u32>{0, 1});
    CHECK(listing(OitOrderKind::Reversed) == std::vector<u32>{1, 0});
}

TEST_CASE("rf.75.environment") {
    for (const Family& family : families()) {
        if (family.option != &TestBenchParams::materialScenario) continue;
        for (const std::string& scenario : family.accepted) {
            CAPTURE(scenario);
            CHECK(materialScenario(scenario).environment == family.environment(scenario));
        }
    }
}
