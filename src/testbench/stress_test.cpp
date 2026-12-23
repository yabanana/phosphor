#include "testbench/stress_test.h"
#include "scene/scene_builder.h"
#include "core/log.h"

#include <random>

namespace phosphor {

void StressTest::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    textures.createDefaultTextures();
    LOG_INFO("StressTest: setting up %u instances...", INSTANCE_COUNT);

    // Low-poly sphere (8 slices x 6 stacks = ~96 triangles)
    const MeshHandle sphere = addMesh(gpuScene, ProceduralMeshes::generateSphere(0.5f, 8, 6));

    std::mt19937 rng(42); // deterministic seed for reproducibility
    std::uniform_real_distribution<float> colorDist(0.1f, 1.0f);
    std::uniform_real_distribution<float> metalDist(0.0f, 1.0f);
    std::uniform_real_distribution<float> roughDist(0.1f, 1.0f);
    std::uniform_real_distribution<float> posDist(-VOLUME_EXTENT, VOLUME_EXTENT);
    std::uniform_real_distribution<float> scaleDist(0.3f, 1.5f);

    for (u32 i = 0; i < INSTANCE_COUNT; ++i) {
        const glm::mat4 local = Trs{.position = glm::vec3(posDist(rng), posDist(rng) * 0.3f, posDist(rng)),
                                    .scale    = glm::vec3(scaleDist(rng))}.matrix();
        rng.discard(1); // unused; the colours of the reference images need the sequence unchanged
        const glm::vec4 color(colorDist(rng), colorDist(rng), colorDist(rng), 1.0f);
        const float metallic  = metalDist(rng);
        const float roughness = roughDist(rng);
        spawn(ecs, gpuScene, {.mesh         = sphere,
                              .local        = local,
                              .material     = withDefaultTextures(textures, {.baseColorFactor = color,
                                                                             .metallicFactor  = metallic,
                                                                             .roughnessFactor = roughness}),
                              .castsShadows = false, // skip shadows for performance
                              .isStatic     = true});
    }

    spawn(ecs, Trs{.position = glm::vec3(0.0f, 100.0f, 0.0f)}.matrix(),
          LightComponent{.color = {1.0f, 0.95f, 0.9f}, .intensity = 4.0f});

    LOG_INFO("StressTest: setup complete (%u entities)", ecs.entityCount());
}

void StressTest::update([[maybe_unused]] float dt, [[maybe_unused]] ECS& ecs) {
    // Static scene -- no per-frame updates
}

CameraSetup StressTest::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(0.0f, 30.0f, 80.0f);
    cam.target   = glm::vec3(0.0f, 0.0f, 0.0f);
    cam.distance = 80.0f;
    cam.orbit    = false; // FPS mode for exploring the volume
    return cam;
}

} // namespace phosphor
