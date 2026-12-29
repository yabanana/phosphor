#include "testbench/cornell_box.h"
#include "scene/scene_builder.h"

namespace phosphor {

namespace {

Trs tallBoxPose(float angle) {
    return {{1.0f, 1.5f, -0.8f}, glm::angleAxis(angle, glm::vec3(0.0f, 1.0f, 0.0f)), {0.6f, 1.5f, 0.6f}};
}

} // namespace

void CornellBox::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    const MeshHandle plane = gpuScene.uploadMesh(ProceduralMeshes::generatePlane(5.0f, 5.0f, 1, 1));
    const MeshHandle cube  = gpuScene.uploadMesh(ProceduralMeshes::generateCube(1.0f));

    const auto wall = [&](const Trs& pose, const MaterialComponent& material) {
        spawn(ecs, gpuScene, {.mesh = plane, .local = pose.matrix(), .material = material, .castsShadows = false, .isStatic = true});
    };
    const auto turned = [](float degrees, glm::vec3 axis) { return glm::angleAxis(glm::radians(degrees), axis); };
    const float S = 2.5f; // half-extent of the box
    const glm::vec3 x(1.0f, 0.0f, 0.0f), z(0.0f, 0.0f, 1.0f);
    const auto matte = [&](glm::vec3 color, float roughness) {
        return withDefaultTextures(textures, {.baseColorFactor = glm::vec4(color, 1.0f), .roughnessFactor = roughness});
    };
    const glm::vec3 white(0.73f), red(0.65f, 0.05f, 0.05f), green(0.12f, 0.45f, 0.15f);
    wall({}, matte(white, 0.95f));                                          // floor
    wall({{0.0f, S * 2.0f, 0.0f}, turned(180.0f, z)}, matte(white, 0.95f)); // ceiling
    wall({{0.0f, S, -S}, turned(90.0f, x)}, matte(white, 0.95f));           // back, facing +Z
    wall({{-S, S, 0.0f}, turned(-90.0f, z)}, matte(red, 0.95f));            // left, facing +X
    wall({{S, S, 0.0f}, turned(90.0f, z)}, matte(green, 0.95f));            // right, facing -X

    const auto box = [&](const Trs& pose) {
        return spawn(ecs, gpuScene, {.mesh = cube, .local = pose.matrix(), .material = matte(white, 0.7f)});
    };
    tallBoxEntity_ = box(tallBoxPose(glm::radians(18.0f)));
    box({glm::vec3(-1.0f, 0.75f, 0.5f), turned(-15.0f, {0.0f, 1.0f, 0.0f}), glm::vec3(0.75f)});

    // Emissive ceiling panel: the visible area light of the classic Cornell
    // box, 1.25 x 1.0 of the 5 x 5 plane just below the ceiling (no depth
    // fighting).  The only emissive material of the benches: it exercises the
    // EMISSIVE axis of the forward variants.
    MaterialComponent glow = matte(glm::vec3(0.78f), 0.9f);
    glow.emissiveFactor    = glm::vec3(1.0f, 0.93f, 0.78f) * 4.0f;
    glow.emissiveTexIndex  = textures.getDefaultWhite();
    wall({{0.0f, S * 2.0f - 0.01f, 0.0f}, turned(180.0f, z), {0.25f, 1.0f, 0.2f}}, glow);

    // A bright point light approximates the panel's direct light.
    spawn(ecs, Trs{.position = {0.0f, S * 2.0f - 0.05f, 0.0f}}.matrix(),
          LightComponent{.type = LightType::Point, .color = {1.0f, 0.93f, 0.78f}, .intensity = 30.0f, .range = 12.0f});
}

BenchEvents CornellBox::update(const BenchStep& step, ECS& ecs) {
    rotationAngle_ += step.dt * 0.3f;
    setLocal(ecs, tallBoxEntity_, tallBoxPose(18.0f * glm::radians(1.0f) + rotationAngle_).matrix());
    return {};
}

CameraSetup CornellBox::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(0.0f, 2.5f, 7.5f);
    cam.target   = glm::vec3(0.0f, 2.5f, 0.0f);
    cam.distance = 7.5f;
    cam.orbit    = false;
    return cam;
}

} // namespace phosphor
