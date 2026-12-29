#include "testbench/pbr_grid.h"
#include "scene/scene_builder.h"

namespace phosphor {

void PBRGrid::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    const MeshHandle sphere = gpuScene.uploadMesh(ProceduralMeshes::generateSphere(0.4f, 32, 16));

    const glm::vec4 red(0.9f, 0.2f, 0.2f, 1.0f);
    const float spacing = 1.2f;
    const float gridOffset = spacing * static_cast<float>(GRID_SIZE - 1) * 0.5f;
    for (u32 row = 0; row < GRID_SIZE; ++row) {
        const float metallic = static_cast<float>(row) / static_cast<float>(GRID_SIZE - 1);
        for (u32 col = 0; col < GRID_SIZE; ++col) {
            // avoid zero roughness singularity
            const float roughness = glm::max(static_cast<float>(col) / static_cast<float>(GRID_SIZE - 1), 0.05f);
            const glm::vec3 position(col * spacing - gridOffset, row * spacing + 0.5f, 0.0f);
            const EntityID entity =
                spawn(ecs, gpuScene, {.mesh     = sphere,
                                      .local    = Trs{.position = position}.matrix(),
                                      .material = withDefaultTextures(textures, {.baseColorFactor = red,
                                                                                 .metallicFactor  = metallic,
                                                                                 .roughnessFactor = roughness})});
            spheres_.push_back({entity, position});
        }
    }

    const auto light = [&](glm::vec3 position, glm::vec3 color) {
        spawn(ecs, Trs{.position = position}.matrix(),
              LightComponent{.type = LightType::Point, .color = color, .intensity = 80.0f, .range = 30.0f});
    };
    light({-6.0f, 8.0f, 6.0f}, {1.0f, 1.0f, 1.0f});
    light({6.0f, 8.0f, 6.0f}, {1.0f, 0.9f, 0.8f});
    light({-6.0f, 8.0f, -6.0f}, {0.8f, 0.9f, 1.0f});
    light({6.0f, 8.0f, -6.0f}, {1.0f, 1.0f, 0.9f});
}

BenchEvents PBRGrid::update(const BenchStep& step, ECS& ecs) {
    rotationAngle_ += step.dt * 0.15f;

    // Spin each sphere in place so the highlights sweep across it
    const glm::quat spin = glm::angleAxis(rotationAngle_, glm::vec3(0.0f, 1.0f, 0.0f));
    for (const Sphere& sphere : spheres_)
        setLocal(ecs, sphere.entity, Trs{sphere.position, spin}.matrix());
    return {};
}

CameraSetup PBRGrid::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(0.0f, 5.0f, 16.0f);
    cam.target   = glm::vec3(0.0f, 5.0f, 0.0f);
    cam.distance = 15.0f;
    cam.orbit    = true;
    return cam;
}

} // namespace phosphor
