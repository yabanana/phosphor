#include "testbench/material_class_fixtures.h"

#include "renderer/gpu_scene.h"
#include "renderer/material_class_export.h"
#include "scene/ecs.h"
#include "scene/texture_manager.h"
#include "testbench/material_validation.h"
#include "testbench/scenario_catalogue.h"
#include "testbench/terrain_fixture.h"
#include "testbench/transmission_validation.h"
#include "testbench/transmissive_shadow_validation.h"

#include <stdexcept>

namespace phosphor::matclass {
namespace {

// A TextureManager that keeps nothing: the export reads materials, never pixels.
class DiscardTextureManager final : public TextureManager {
public:
    DiscardTextureManager() { createDefaultTextures(); }

    [[nodiscard]] u32 textureCount() const override { return count_; }

protected:
    u32 createTexture(const u8*, u32, u32, bool) override { return count_++; }

private:
    u32 count_ = 0;
};

} // namespace

std::vector<std::string> fixtureFamilies() { return {"material", "transmission", "shadow", "terrain"}; }

std::span<const std::string_view> fixtureScenarios(std::string_view family) {
    if (family == "material") return MaterialValidation::scenarios();
    if (family == "transmission") return TransmissionValidation::scenarios();
    if (family == "shadow") return TransmissiveShadowValidation::scenarios();
    if (family == "terrain") return TerrainFixture::scenarios();
    throw std::invalid_argument("unknown fixture family: " + std::string(family));
}

Manifest exportFixtureFamily(std::string_view family) {
    Manifest m;
    m.source = "tools/class_manifest (F15 fixtures, family " + std::string(family) + ")";
    for (const std::string_view scenario : fixtureScenarios(family)) {
        TestBenchParams params;
        params.materialScenario = scenario;
        ECS ecs;
        GpuScene scene;
        DiscardTextureManager textures;
        createMaterialScenario(params)->setup(ecs, scene, textures);
        SceneStore store;
        store.sync(ecs, scene);
        m.scenes.push_back(entryFromStore(std::string(family) + ":" + params.materialScenario, std::string(family), store));
    }
    return m;
}

} // namespace phosphor::matclass
