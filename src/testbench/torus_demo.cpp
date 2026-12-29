#include "testbench/torus_demo.h"
#include "scene/scene_builder.h"

namespace phosphor {

namespace {
const glm::vec3 TorusPosition{0.0f, 1.5f, 0.0f};
} // namespace

void TorusDemo::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    const MeshHandle torus = gpuScene.uploadMesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 64, 32));
    const MaterialComponent gold = withDefaultTextures(
        textures, {.baseColorFactor = {1.0f, 0.766f, 0.336f, 1.0f}, .metallicFactor = 1.0f, .roughnessFactor = 0.3f});
    torusEntity_ = spawn(ecs, gpuScene, {.mesh = torus, .local = Trs{.position = TorusPosition}.matrix(), .material = gold});

    const MeshHandle ground = gpuScene.uploadMesh(ProceduralMeshes::generatePlane(20.0f, 20.0f, 1, 1));
    spawn(ecs, gpuScene, {.mesh         = ground,
                          .material     = withDefaultTextures(textures, {.baseColorFactor = {0.4f, 0.4f, 0.4f, 1.0f},
                                                                         .roughnessFactor = 0.8f}),
                          .castsShadows = false,
                          .isStatic     = true});

    const glm::quat aim =
        glm::quatLookAt(glm::normalize(glm::vec3(-0.5f, -1.0f, -0.5f)), glm::vec3(0.0f, 1.0f, 0.0f));
    spawn(ecs, Trs{glm::vec3(5.0f, 10.0f, 5.0f), aim}.matrix(),
          LightComponent{.color = {1.0f, 0.95f, 0.9f}, .intensity = 3.0f});
}

BenchEvents TorusDemo::update(const BenchStep& step, ECS& ecs) {
    rotationAngle_ += step.dt * 0.5f; // radians per second
    setLocal(ecs, torusEntity_,
             Trs{TorusPosition, glm::angleAxis(rotationAngle_, glm::vec3(0.0f, 1.0f, 0.0f))}.matrix());
    return {};
}

CameraSetup TorusDemo::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(3.0f, 2.5f, 4.0f);
    cam.target   = glm::vec3(0.0f, 0.0f, 0.0f);
    cam.distance = 5.5f;
    cam.orbit    = true;
    return cam;
}

} // namespace phosphor
