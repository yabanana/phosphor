#include "testbench/many_lights.h"
#include "scene/scene_builder.h"
#include "core/log.h"

#include <cmath>
#include <random>

namespace phosphor {

void ManyLights::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    const MeshHandle cube  = gpuScene.uploadMesh(ProceduralMeshes::generateCube(1.0f));
    const MeshHandle plane = gpuScene.uploadMesh(ProceduralMeshes::generatePlane(ROOM_SIZE * 2.0f, ROOM_SIZE * 2.0f, 1, 1));

    // Floor
    spawn(ecs, gpuScene, {.mesh         = plane,
                          .material     = withDefaultTextures(textures, {.baseColorFactor = {0.6f, 0.6f, 0.6f, 1.0f},
                                                                         .roughnessFactor = 0.7f}),
                          .castsShadows = false,
                          .isStatic     = true});

    // Ceiling, mirrored so that its normal points down
    spawn(ecs, gpuScene, {.mesh         = plane,
                          .local        = Trs{.position = {0.0f, ROOM_HEIGHT, 0.0f}, .scale = {1.0f, -1.0f, 1.0f}}.matrix(),
                          .material     = withDefaultTextures(textures, {.baseColorFactor = {0.8f, 0.8f, 0.8f, 1.0f},
                                                                         .roughnessFactor = 0.9f}),
                          .castsShadows = false,
                          .isStatic     = true});

    // Some pillars for visual interest
    const MaterialComponent stone =
        withDefaultTextures(textures, {.baseColorFactor = {0.7f, 0.65f, 0.6f, 1.0f}, .roughnessFactor = 0.5f});
    for (int ix = -2; ix <= 2; ix += 2) {
        for (int iz = -2; iz <= 2; iz += 2) {
            if (ix == 0 && iz == 0) continue;
            spawn(ecs, gpuScene, {.mesh     = cube,
                                  .local    = Trs{.position = glm::vec3(ix * 8.0f, ROOM_HEIGHT * 0.5f, iz * 8.0f),
                                                  .scale    = glm::vec3(0.5f, ROOM_HEIGHT * 0.5f, 0.5f)}.matrix(),
                                  .material = stone,
                                  .isStatic = true});
        }
    }

    // --- 1024 point lights ---
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> colorDist(0.2f, 1.0f);
    std::uniform_real_distribution<float> posDist(-ROOM_SIZE + 2.0f, ROOM_SIZE - 2.0f);
    std::uniform_real_distribution<float> heightDist(1.0f, ROOM_HEIGHT - 1.0f);
    std::uniform_real_distribution<float> radiusDist(1.0f, 8.0f);
    std::uniform_real_distribution<float> speedDist(0.2f, 1.5f);
    std::uniform_real_distribution<float> phaseDist(0.0f, 6.2832f);

    lightAnims_.reserve(lightCount_);

    for (u32 i = 0; i < lightCount_; ++i) {
        glm::vec3 center(posDist(rng), 0.0f, posDist(rng));
        float y = heightDist(rng);
        float radius = radiusDist(rng);
        float speed  = speedDist(rng);
        float phase  = phaseDist(rng);

        const glm::vec3 color(colorDist(rng), colorDist(rng), colorDist(rng));
        const float intensity = 3.0f + colorDist(rng) * 5.0f;
        const float range     = 6.0f + colorDist(rng) * 6.0f;
        const EntityID e =
            spawn(ecs, Trs{.position = {center.x + radius * std::cos(phase), y, center.z + radius * std::sin(phase)}}.matrix(),
                  LightComponent{.type = LightType::Point, .color = color, .intensity = intensity, .range = range});

        lightAnims_.push_back({e, center, radius, speed, phase, y});
    }

    if(areaLights_) {
        std::vector<GPUSampledLight> lights;
        for(u32 shape=0;shape<3;++shape) {
            GPUSampledLight l{};l.id=0x40000000u+shape;l.generation=1;l.type=DI_LIGHT_RECTANGLE+shape;
            l.position[0]=float(shape)*6-6;l.position[1]=6;l.position[2]=0;
            l.axisU[0]=2;l.axisV[2]=1;l.radius=0.5f;
            l.emission[0]=l.emission[1]=l.emission[2]=4;l.range=0;l.flags=DI_LIGHT_TWO_SIDED;
            lights.push_back(l);
        }
        gpuScene.updateSampledLights(std::move(lights));
    }
    LOG_INFO("ManyLights: %u lights created", lightCount_);
}

BenchEvents ManyLights::update(const BenchStep& step, ECS& ecs) {
    if(stationary_)return {};
    time_ += step.dt;
    for (auto& anim : lightAnims_) {
        float angle = anim.phase + time_ * anim.orbitSpeed;
        const glm::vec3 position(anim.center.x + anim.orbitRadius * std::cos(angle), anim.yOffset,
                                 anim.center.z + anim.orbitRadius * std::sin(angle));
        setLocal(ecs, anim.entity, Trs{.position = position}.matrix());
    }
    return {};
}

CameraSetup ManyLights::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(0.0f, 3.0f, 15.0f);
    cam.target   = glm::vec3(0.0f, 3.0f, 0.0f);
    cam.distance = 15.0f;
    cam.orbit    = false; // FPS inside the room
    return cam;
}

} // namespace phosphor
