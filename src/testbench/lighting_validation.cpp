#include "testbench/lighting_validation.h"
#include "scene/scene_builder.h"
#include "testbench/sun.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
constexpr float pi = 3.14159265358979323846f;
// Full sizes of the meshes update() moves.
const glm::vec3 EmissivePanelSize(1.0f, 1.0f, 0.8f);
const glm::vec3 DisocclusionCasterSize(1.7f, 3.4f, 0.08f);
const glm::vec3 MotionRestCasterSize(0.8f);
constexpr glm::vec3 White(0.73f);
// "motion-rest" box: at rest, then 32 frames along +X, at rest again, then one jump at frame 96.
glm::vec3 motionRestBox(long frame) {
    const float x = frame >= 96 ? -0.8f : -1.6f + 0.075f * float(std::clamp(frame - 31, 0L, 32L));
    return {x, 0.4f, 0.8f};
}
// "polar-panel-x" is "polar-panel" turned so that its axis is +X instead of +Z.
const glm::quat PolarAlongZ(1, 0, 0, 0), PolarAlongX = glm::angleAxis(pi * 0.5f, glm::vec3(0, 1, 0));

CameraSetup polarCamera(const glm::quat& turn) {
    return {turn * glm::vec3(1.2f, 2, 1.5f), turn * glm::vec3(0, 2, -2), 3.7f, false};
}
constexpr CameraSetup RoomCamera{{0, 2, 7.5f}, {0, 2, 0}, 7.5f, false};
constexpr CameraSetup MotionRestCamera{{0, 4, 8}, {0, 0.5f, 0}, 8.732125f, false};

// What a scripted camera sees; a change of index is a cut.
struct Shot {
    u32       index;
    glm::vec3 position, target;
};
// Teleports at t=2 and at each eight-second loop boundary.
Shot disocclusionShot(double time) {
    const double phase = std::fmod(time, 8.0);
    if (phase >= 2) return {1, {1.4f, 2, 7.5f}, {0, 2, 0}};
    return {0, {0.15f * std::sin(float(phase)), 2, 7.5f}, {0, 2, 0}};
}
// Jumps once, between the times of frames 127 and 128.
Shot motionRestShot(double time) {
    const u32 index = time > 128.5 / 60 ? 1 : 0;
    return {index, MotionRestCamera.position + glm::vec3(float(index), 0, 0), MotionRestCamera.target};
}
}

struct LightingValidation::Builder {
    ECS& ecs;
    const GpuScene& scene;
    TextureManager& textures;
    MeshHandle plane, cube; // unit full extent: the scale of a pose is a physical size

    // The material has no texture: the default normal/MR ones would change the
    // analytic numerics.  Room planes and emitting panels are one-sided, facing inward.
    EntityID add(MeshHandle mesh, const Trs& pose, glm::vec3 color, glm::vec3 emission = glm::vec3(0.0f),
                 bool isStatic = true) const {
        return spawn(ecs, scene, {.mesh     = mesh,
                                  .local    = pose.matrix(),
                                  .material = MaterialComponent{.baseColorFactor = glm::vec4(color, 1),
                                                                .roughnessFactor = 1,
                                                                .emissiveFactor  = emission},
                                  .isStatic = isStatic});
    }
    // 4x4x4 box, front (+Z) open. All five walls have inward normals.
    void walls() const {
        add(plane, {.scale = {4, 1, 4}}, White);
        add(plane, {{0, 4, 0}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), {4, 1, 4}}, White);
        add(plane, {{0, 2, -2}, glm::angleAxis(pi * 0.5f, glm::vec3(1, 0, 0)), {4, 1, 4}}, White);
        add(plane, {{-2, 2, 0}, glm::angleAxis(-pi * 0.5f, glm::vec3(0, 0, 1)), {4, 1, 4}}, {0.65f, 0.05f, 0.05f});
        add(plane, {{2, 2, 0}, glm::angleAxis(pi * 0.5f, glm::vec3(0, 0, 1)), {4, 1, 4}}, {0.12f, 0.45f, 0.15f});
    }
    // The room with its two boxes; returns the panel that lights it.  Physical emissive mesh ONLY; no co-located point
    // approximation, which would double count the light in F11/F12 and invalidate a GI reference.
    EntityID litRoom(bool staticPanel = true) const {
        walls();
        add(cube, {{-0.85f, 0.6f, 0.45f}, glm::angleAxis(-0.2f, glm::vec3(0, 1, 0)), {1, 1.2f, 1}}, White);
        add(cube, {{0.85f, 1.0f, -0.65f}, glm::angleAxis(0.25f, glm::vec3(0, 1, 0)), {0.8f, 2, 0.8f}}, White);
        return add(plane, {{0, 3.98f, -0.3f}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), EmissivePanelSize},
                   glm::vec3(0.8f), glm::vec3(12), staticPanel);
    }
    void ground(float width = 12, float depth = 12) const { add(plane, {.scale = {width, 1, depth}}, glm::vec3(0.7f)); }
    EntityID sun(glm::vec3 toward) const { return spawnSun(ecs, toward, 3); }
};

struct LightingValidation::Scene {
    std::string_view name;
    void (LightingValidation::*build)(const Builder&);
    CameraSetup camera;
    void (LightingValidation::*animate)(ECS&) = nullptr; // null: a deterministic static reference
    Shot (*path)(double time)                 = nullptr; // of a scripted camera
};

std::span<const LightingValidation::Scene> LightingValidation::scenes() {
    using L = LightingValidation;
    static const Scene all[]{
        {"cornell", &L::cornell, RoomCamera},
        {"thin-walls", &L::thinWalls, {{1.4f, 2, 7.5f}, {0.2f, 1.9f, 0}, 7.5f, false}},
        {"moving-sun", &L::sunlitBoxes, {{0, 5, 9}, {0, 0.5f, 0}, 10, false}, &L::moveSun},
        {"moving-emissive", &L::movablePanel, RoomCamera, &L::movePanel},
        {"offscreen-caster", &L::offscreenCaster, {{0, 2, 7}, {0, 0, 0}, 7, false}},
        {"shadow-bias", &L::shadowBias, {{0, 4, 7}, {0, 0.5f, 0}, 8, false}},
        {"disocclusion", &L::disocclusion, RoomCamera, &L::moveOccluder, disocclusionShot},
        {"shadow-penumbra", &L::shadowPenumbra, {{0, 3, 6}, {0, 0, 0}, 6.708204f, false}},
        {"alpha-mip-shadow", &L::alphaMipShadow, {{0, 1.5f, 4}, {0, 1.5f, 0}, 4, false}},
        {"emissive-step", &L::cornell, RoomCamera, &L::stepEmission},
        {"polar-panel", &L::polarPanelZ, polarCamera(PolarAlongZ)},
        {"polar-panel-x", &L::polarPanelX, polarCamera(PolarAlongX)},
        {"motion-rest", &L::motionRest, MotionRestCamera, &L::moveRestingBox, motionRestShot},
    };
    return all;
}

const LightingValidation::Scene& LightingValidation::sceneNamed(std::string_view name) {
    const auto scene = std::ranges::find(scenes(), name, &Scene::name);
    if (scene == scenes().end()) throw std::invalid_argument("Unknown lighting validation scenario: " + std::string(name));
    return *scene;
}
LightingValidation::LightingValidation(std::string_view scenario)
    : scene_(sceneNamed(scenario)), name_("Lighting validation: " + std::string(scenario)) {}
bool LightingValidation::validScenario(std::string_view scenario) {
    return std::ranges::find(scenes(), scenario, &Scene::name) != scenes().end();
}
std::vector<std::string_view> LightingValidation::scenarios() {
    std::vector<std::string_view> names;
    for (const Scene& scene : scenes()) names.push_back(scene.name);
    return names;
}

void LightingValidation::cornell(const Builder& objects) { panel_ = objects.litRoom(); }
void LightingValidation::movablePanel(const Builder& objects) { panel_ = objects.litRoom(false); }
void LightingValidation::thinWalls(const Builder& objects) {
    objects.walls();
    // CLOSED 10mm wall; actual separate faces, not a doubled zero-thickness
    // plane. Left-side panel lights left compartment, exposing GI leaks.
    thinWall_ = objects.add(objects.cube, {.position = {0, 2, -0.35f}, .scale = {ThinWallThickness, 4, 3.3f}}, White);
    embeddedSolid_ = objects.add(objects.cube, {.position = embeddedProbeAnchor(), .scale = {0.8f, 1.0f, 0.8f}}, White);
    panel_ = objects.add(objects.plane, {{-1.1f, 3.98f, -0.5f}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), {0.8f, 1, 0.8f}},
                         glm::vec3(0.8f), glm::vec3(12));
}
void LightingValidation::disocclusion(const Builder& objects) {
    panel_ = objects.litRoom();
    mover_ = objects.add(objects.cube, {.position = {0, 1.8f, 1.1f}, .scale = DisocclusionCasterSize}, glm::vec3(0.6f), {}, false);
}

void LightingValidation::polarPanel(const Builder& objects, const glm::quat& turn) {
    const auto turnedPlane = [&](const Trs& pose, glm::vec3 color) {
        objects.add(objects.plane, {turn * pose.position, turn * pose.rotation, pose.scale}, color);
    };
    const glm::vec3 black(0.0f), white(0.73f), wall(4, 1, 4);
    turnedPlane({.scale = wall}, black);
    turnedPlane({{0, 4, 0}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), wall}, black);
    turnedPlane({{-2, 2, 0}, glm::angleAxis(-pi * 0.5f, glm::vec3(0, 0, 1)), wall}, black);
    turnedPlane({{2, 2, 0}, glm::angleAxis(pi * 0.5f, glm::vec3(0, 0, 1)), wall}, black);
    // Only the back wall and the panel reflect: the lit panel is the back wall's only source of light.
    // The panel covers 9 degrees of half-angle along +Z from the box centre; the spot between them
    // lights all of it.
    turnedPlane({{0, 2, -2}, glm::angleAxis(pi * 0.5f, glm::vec3(1, 0, 0)), wall}, white);
    const float width = 2 * 2.0f * std::tan(glm::radians(9.0f));
    turnedPlane({{0, 2, 2}, glm::angleAxis(-pi * 0.5f, glm::vec3(1, 0, 0)), {width, 1, width}}, white);
    spawn(objects.ecs, Trs{turn * glm::vec3(0, 2, 1), turn * orientLight({0, 0, -1})}.matrix(),
          LightComponent{.type           = LightType::Spot,
                         .intensity      = 10,
                         .innerConeAngle = glm::radians(30.0f),
                         .outerConeAngle = glm::radians(35.0f)});
}

void LightingValidation::polarPanelZ(const Builder& objects) { polarPanel(objects, PolarAlongZ); }
void LightingValidation::polarPanelX(const Builder& objects) { polarPanel(objects, PolarAlongX); }

void LightingValidation::motionRest(const Builder& objects) {
    const MeshHandle plane = objects.plane, cube = objects.cube;
    objects.ground();
    objects.add(cube, {.position = {-2, 0.5f, -1}, .scale = {0.8f, 1, 0.8f}}, glm::vec3(0.7f));
    objects.add(cube, {.position = {2.2f, 0.75f, -1.5f}, .scale = {0.8f, 1.5f, 0.8f}}, glm::vec3(0.7f));
    panel_ = objects.add(plane, {.position = {2.2f, 2.4f, -1}, .rotation = glm::angleAxis(pi, glm::vec3(0, 0, 1))},
                         glm::vec3(0.8f), glm::vec3(12));
    mover_ = objects.add(cube, {.position = motionRestBox(0), .scale = MotionRestCasterSize},
                         glm::vec3(0.6f), {}, false);
    sun_ = objects.sun({-0.4f, 1, 0.2f});
}

void LightingValidation::offscreenCaster(const Builder& objects) {
    objects.ground(30, 20);
    // For a 60deg vertical,16:9 camera at (0,2,7), this caster is outside
    // the camera frustum. Toward-light(-2,1,0) projects its centre onto
    // receiver origin; independent sun/caster culling must retain it.
    mover_ = objects.add(objects.cube, {.position = {-12, 6, 0}, .scale = {1, 2, 1}}, glm::vec3(0.4f));
    sun_ = objects.sun({-2, 1, 0});
}
void LightingValidation::shadowPenumbra(const Builder& objects) {
    objects.ground();
    // Exact zero-thickness plates, outside the main camera. Their straight
    // X edges yield a disk-CDF shadow profile on the ground. The Z extent
    // keeps the protocol's |z|<=0.2 receiver band away from end effects.
    objects.add(objects.plane, {.position = {-1.2f, 8.0f, 0}, .scale = {0.8f, 1, 2}}, glm::vec3(0.5f));
    objects.add(objects.plane, {.position = {1.2f, 32.0f, 0}, .scale = {0.8f, 1, 2}}, glm::vec3(0.5f));
    sun_ = objects.sun({0, 1, 0});
}
void LightingValidation::alphaMipShadow(const Builder& objects) {
    objects.ground();
    const auto facingCamera = glm::angleAxis(pi * 0.5f, glm::vec3(1, 0, 0));
    objects.add(objects.plane, {{0, 1.5f, -0.2f}, facingCamera, {3, 1, 3}}, glm::vec3(0.2f));
    alphaReceiver_ = objects.add(objects.plane, {{0, 1.5f, 0}, facingCamera, {3, 1, 3}}, glm::vec3(0.7f));
    // Light projects this off-axis caster onto the alpha receiver. Missing
    // receiver pixels cannot hide behind an everywhere-lit shadow mask.
    mover_ = objects.add(objects.cube, {.position = {-4, 2, 1}, .scale = {0.8f, 0.8f, 0.2f}}, glm::vec3(0.4f));
    sun_ = objects.sun({-4, 0.5f, 1});
    std::vector<u8> rgba(size_t(AlphaTextureSide) * AlphaTextureSide * 4, 255);
    for (u32 y = 0; y < AlphaTextureSide; ++y)
        for (u32 x = 0; x < AlphaTextureSide; ++x)
            rgba[(size_t(y) * AlphaTextureSide + x) * 4 + 3] = ((x ^ y) & 1u) ? 255 : 0;
    auto& material = objects.ecs.getComponent<MaterialComponent>(alphaReceiver_);
    material.baseColorTexIndex =
        objects.textures.loadTextureFromMemory(rgba.data(), AlphaTextureSide, AlphaTextureSide, 4, false);
    material.alphaCutoff = AlphaMipCutoff;
}
void LightingValidation::shadowBias(const Builder& objects) {
    objects.ground();
    // Horizontal 5mm plates at distinct receiver distances. With vertical
    // nominal sun, expected geometric disk penumbra radius ~h*tan(alpha).
    // This is an analytic geometry relation, NOT a measured output claim.
    for (u32 i = 0; i < 3; ++i) {
        const float x = float(i) * 2 - 2, heights[] = {0.02f, 0.5f, 2.0f};
        objects.add(objects.cube, {.position = {x, heights[i], 0}, .scale = {0.8f, 0.005f, 0.8f}}, glm::vec3(0.5f));
        objects.add(objects.cube, {.position = {x, 0.6f, -1.5f}, .scale = {0.005f, 1.2f, 0.8f}}, glm::vec3(0.5f));
    }
    sun_ = objects.sun({0, 1, 0});
}
void LightingValidation::sunlitBoxes(const Builder& objects) {
    objects.ground();
    objects.add(objects.cube, {.position = {-1.4f, 0.5f, 0}, .scale = {0.8f, 1, 0.8f}}, glm::vec3(0.7f));
    mover_ = objects.add(objects.cube, {.position = {0.7f, 1.1f, -0.5f}, .scale = {1, 2.2f, 1}}, glm::vec3(0.6f));
    objects.add(objects.cube, {.position = {2, 0.025f, 1}, .scale = {1, 0.005f, 1}}, glm::vec3(0.5f));
    sun_ = objects.sun({-0.4f, 1, 0.2f});
}

void LightingValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    (this->*scene_.build)({.ecs      = ecs,
                           .scene    = scene,
                           .textures = textures,
                           .plane    = scene.uploadMesh(ProceduralMeshes::generatePlane(1, 1, 1, 1)),
                           .cube     = scene.uploadMesh(ProceduralMeshes::generateCube(0.5f))});
}

void LightingValidation::update(float dt, ECS& ecs) {
    if (!std::isfinite(dt) || dt < 0) throw std::invalid_argument("Lighting fixture dt must be finite and nonnegative");
    if (dt == 0) return;
    time_ += dt;
    if (scene_.animate) (this->*scene_.animate)(ecs);
}
// All animation frequencies are integer multiples of 1/20 rad/s; keep
// trigonometric inputs bounded even for a large finite scripted dt.
float LightingValidation::phase() const { return float(std::fmod(time_, 40.0 * double(pi))); }

void LightingValidation::stepEmission(ECS& ecs) {
    // The first positive update precedes render frame0, hence update257 is frame256.
    if (positiveStepUpdates_++ == EmissiveStepFrame) ecs.getComponent<MaterialComponent>(panel_).emissiveFactor = glm::vec3(6.0f);
}
void LightingValidation::moveSun(ECS& ecs) {
    const float t = phase();
    const glm::vec3 towardSun(0.6f * std::sin(t * 0.5f), 1, 0.6f * std::cos(t * 0.5f));
    setLocal(ecs, sun_, Trs{.rotation = orientLight(towardSun)}.matrix());
}
void LightingValidation::movePanel(ECS& ecs) {
    const float t = phase();
    setLocal(ecs, panel_, Trs{{0.9f * std::sin(t * 0.7f), 3.98f, -0.3f + 0.45f * std::sin(t * 0.4f)},
                              glm::angleAxis(pi, glm::vec3(0, 0, 1)), EmissivePanelSize}.matrix());
    ecs.getComponent<MaterialComponent>(panel_).emissiveFactor = glm::vec3(12.0f + 4.0f * std::sin(t * 0.35f));
}
void LightingValidation::moveRestingBox(ECS& ecs) {
    // Frame f is drawn at time (f+1)/60; rounding keeps the rest intervals exact.
    const glm::vec3 position = motionRestBox(std::lround(time_ * 60) - 1);
    if (glm::vec3(std::as_const(ecs).getComponent<TransformComponent>(mover_).local[3]) != position)
        setLocal(ecs, mover_, Trs{.position = position, .scale = MotionRestCasterSize}.matrix());
}
void LightingValidation::moveOccluder(ECS& ecs) {
    setLocal(ecs, mover_,
             Trs{.position = {1.3f * std::sin(phase() * 1.2f), 1.8f, 1.1f}, .scale = DisocclusionCasterSize}.matrix());
}

CameraSetup LightingValidation::getDefaultCamera() const { return scene_.camera; }
bool LightingValidation::scriptedCamera(double time, glm::vec3& position, glm::vec3& target, bool& cut) const {
    cut = false;
    if (!scene_.path || !std::isfinite(time) || time < 0) return false;
    // Report exactly once per transition; the first sample is covered by the scene reset.
    const Shot shot = scene_.path(time);
    cut = cameraSegment_ != ~0u && cameraSegment_ != shot.index;
    cameraSegment_ = shot.index;
    position = shot.position;
    target = shot.target;
    return true;
}
} // namespace phosphor
