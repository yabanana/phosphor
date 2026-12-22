#include "testbench/scenario_catalogue.h"

#include "testbench/chess_fixture.h"
#include "testbench/decal_validation.h"
#include "testbench/glass_receiver_validation.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/terrain_fixture.h"
#include "testbench/transmission_validation.h"
#include "testbench/transmissive_shadow_validation.h"
#include "testbench/transparency_validation.h"

namespace phosphor {
namespace {

// The families are disjoint.
ScenarioFamily familyOf(std::string_view name) {
    if (TerrainFixture::validScenario(name)) return ScenarioFamily::Terrain;
    if (ChessFixture::validScenario(name)) return ScenarioFamily::Chess;
    if (TransmissionValidation::validScenario(name)) return ScenarioFamily::Transmission;
    if (TransparencyValidation::validScenario(name)) return ScenarioFamily::Transparency;
    if (ParticleValidation::validScenario(name)) return ScenarioFamily::Particle;
    if (DecalValidation::validScenario(name)) return ScenarioFamily::Decal;
    if (TransmissiveShadowValidation::validScenario(name)) return ScenarioFamily::TransmissiveShadow;
    if (GlassReceiverValidation::validScenario(name)) return ScenarioFamily::GlassReceiver;
    if (MaterialValidation::validScenario(name)) return ScenarioFamily::Material;
    return ScenarioFamily::None;
}

} // namespace

std::unique_ptr<TestBench> createMaterialScenario(const TestBenchParams& params) {
    const std::string& name = params.materialScenario;
    switch (familyOf(name)) {
    case ScenarioFamily::Terrain: return std::make_unique<TerrainFixture>(name, params.terrainTexturesPath);
    case ScenarioFamily::Chess:
        return std::make_unique<ChessFixture>(name, params.scenePath, params.materialOverridesPath);
    case ScenarioFamily::Transmission:
        return std::make_unique<TransmissionValidation>(name, params.transmissionMotion);
    case ScenarioFamily::Transparency:
        return std::make_unique<TransparencyValidation>(name, params.oitOrder, params.materialToggleEvery,
                                                        params.runUpdates);
    case ScenarioFamily::Particle: return std::make_unique<ParticleValidation>(name);
    case ScenarioFamily::Decal: return std::make_unique<DecalValidation>(name, params.materialToggleEvery);
    case ScenarioFamily::TransmissiveShadow: return std::make_unique<TransmissiveShadowValidation>(name);
    case ScenarioFamily::GlassReceiver: return std::make_unique<GlassReceiverValidation>(name);
    case ScenarioFamily::Material:
    case ScenarioFamily::None: break; // MaterialValidation refuses an unknown name
    }
    auto bench = std::make_unique<MaterialValidation>(name, params.materialToggleEvery);
    bench->setMotion(params.materialMotion);
    return bench;
}

ScenarioFacts materialScenario(std::string_view name) {
    ScenarioFacts facts{.family = familyOf(name)};
    switch (facts.family) {
    case ScenarioFamily::Terrain: facts.environment = TerrainFixture::environmentRadiance(name); break;
    case ScenarioFamily::Chess: facts.environment = ChessFixture::environmentRadiance(name); break;
    case ScenarioFamily::Transmission: facts.environment = TransmissionValidation::environmentRadiance(name); break;
    case ScenarioFamily::Transparency:
        facts.environment = TransparencyValidation::environmentRadiance(name);
        facts.toggles = !TransparencyValidation::toggleTarget(name).empty();
        break;
    case ScenarioFamily::Particle: facts.environment = ParticleValidation::environmentRadiance(name); break;
    case ScenarioFamily::Decal:
        facts.environment = DecalValidation::environmentRadiance(name);
        facts.toggles = !DecalValidation::toggleTarget(name).empty();
        break;
    case ScenarioFamily::Material: {
        const MaterialScenarioSpec& spec = MaterialValidation::spec(name);
        facts.environment = spec.environment;
        facts.specularGrid = spec.hasSpecularGrid();
        break;
    }
    // No declared environment: only their lights reach the scene.
    case ScenarioFamily::TransmissiveShadow:
    case ScenarioFamily::GlassReceiver:
    case ScenarioFamily::None: break;
    }
    return facts;
}

} // namespace phosphor
