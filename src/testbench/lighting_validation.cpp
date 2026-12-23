#include "testbench/lighting_validation.h"
#include "scene/scene_builder.h"
#include "testbench/sun.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
constexpr std::array<std::string_view, 13> kScenarios{
    "cornell", "thin-walls", "moving-sun", "moving-emissive",
    "offscreen-caster", "shadow-bias", "disocclusion",
    "shadow-penumbra", "alpha-mip-shadow", "emissive-step", "polar-panel", "polar-panel-x", "motion-rest"};
constexpr float pi = 3.14159265358979323846f;
// Full sizes of the meshes update() moves.
const glm::vec3 EmissivePanelSize(1.0f, 1.0f, 0.8f);
const glm::vec3 DisocclusionCasterSize(1.7f, 3.4f, 0.08f);
const glm::vec3 MotionRestCasterSize(0.8f);
// "motion-rest" box: at rest, then 32 frames along +X, at rest again, then one jump at frame 96.
glm::vec3 motionRestBox(long frame) {
    const float x = frame >= 96 ? -0.8f : -1.6f + 0.075f * float(std::clamp(frame - 31, 0L, 32L));
    return {x, 0.4f, 0.8f};
}
// "polar-panel-x" is "polar-panel" turned so that its axis is +X instead of +Z.
glm::quat polarTurn(std::string_view scenario) {
    return scenario == "polar-panel-x" ? glm::angleAxis(pi * 0.5f, glm::vec3(0, 1, 0)) : glm::quat(1, 0, 0, 0);
}
}

struct LightingValidation::Builder {
    ECS& ecs;
    const GpuScene& scene;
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
};

LightingValidation::LightingValidation(std::string scenario) : scenario_(std::move(scenario)) {
    if (!validScenario(scenario_)) throw std::invalid_argument("Unknown lighting validation scenario: " + scenario_);
    name_ = "Lighting validation: " + scenario_;
}
bool LightingValidation::validScenario(std::string_view scenario) {
    return std::find(kScenarios.begin(), kScenarios.end(), scenario) != kScenarios.end();
}
std::span<const std::string_view> LightingValidation::scenarios() { return kScenarios; }

void LightingValidation::room(const Builder& objects) {
    const MeshHandle plane = objects.plane, cube = objects.cube;
    // 4x4x4 box, front (+Z) open. All five walls have inward normals.
    const glm::vec3 white(0.73f), red(0.65f, 0.05f, 0.05f), green(0.12f, 0.45f, 0.15f);
    objects.add(plane, {.scale = {4, 1, 4}}, white);
    objects.add(plane, {{0, 4, 0}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), {4, 1, 4}}, white);
    objects.add(plane, {{0, 2, -2}, glm::angleAxis(pi * 0.5f, glm::vec3(1, 0, 0)), {4, 1, 4}}, white);
    objects.add(plane, {{-2, 2, 0}, glm::angleAxis(-pi * 0.5f, glm::vec3(0, 0, 1)), {4, 1, 4}}, red);
    objects.add(plane, {{2, 2, 0}, glm::angleAxis(pi * 0.5f, glm::vec3(0, 0, 1)), {4, 1, 4}}, green);
    if (scenario_ == "thin-walls") {
        // CLOSED 10mm wall; actual separate faces, not a doubled zero-thickness
        // plane. Left-side panel lights left compartment, exposing GI leaks.
        thinWall_ = objects.add(cube, {.position = {0, 2, -0.35f}, .scale = {ThinWallThickness, 4, 3.3f}}, white);
        embeddedSolid_ = objects.add(cube, {.position = embeddedProbeAnchor(), .scale = {0.8f, 1.0f, 0.8f}}, white);
        panel_ = objects.add(plane, {{-1.1f, 3.98f, -0.5f}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), {0.8f, 1, 0.8f}},
                             glm::vec3(0.8f), glm::vec3(12));
    } else {
        objects.add(cube, {{-0.85f, 0.6f, 0.45f}, glm::angleAxis(-0.2f, glm::vec3(0, 1, 0)), {1, 1.2f, 1}}, white);
        objects.add(cube, {{0.85f, 1.0f, -0.65f}, glm::angleAxis(0.25f, glm::vec3(0, 1, 0)), {0.8f, 2, 0.8f}}, white);
        panel_ = objects.add(plane, {{0, 3.98f, -0.3f}, glm::angleAxis(pi, glm::vec3(0, 0, 1)), EmissivePanelSize},
                             glm::vec3(0.8f), glm::vec3(12), scenario_ != "moving-emissive");
    }
    // Physical emissive mesh ONLY; no co-located point approximation, which
    // would double count the light in F11/F12 and invalidate a GI reference.
    if (scenario_ == "disocclusion")
        mover_ = objects.add(cube, {.position = {0, 1.8f, 1.1f}, .scale = DisocclusionCasterSize},
                             glm::vec3(0.6f), {}, false);
}

void LightingValidation::polarPanel(const Builder& objects) {
    const glm::quat turn = polarTurn(scenario_);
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

void LightingValidation::motionRest(const Builder& objects) {
    const MeshHandle plane = objects.plane, cube = objects.cube;
    objects.add(plane, {.scale = {12, 1, 12}}, glm::vec3(0.7f));
    objects.add(cube, {.position = {-2, 0.5f, -1}, .scale = {0.8f, 1, 0.8f}}, glm::vec3(0.7f));
    objects.add(cube, {.position = {2.2f, 0.75f, -1.5f}, .scale = {0.8f, 1.5f, 0.8f}}, glm::vec3(0.7f));
    panel_ = objects.add(plane, {.position = {2.2f, 2.4f, -1}, .rotation = glm::angleAxis(pi, glm::vec3(0, 0, 1))},
                         glm::vec3(0.8f), glm::vec3(12));
    mover_ = objects.add(cube, {.position = motionRestBox(0), .scale = MotionRestCasterSize},
                         glm::vec3(0.6f), {}, false);
    sun_ = spawnSun(objects.ecs, {-0.4f, 1, 0.2f}, 3);
}

void LightingValidation::exterior(const Builder& objects) {
    const MeshHandle plane = objects.plane, cube = objects.cube;
    ECS& ecs = objects.ecs;
    const bool offscreen = scenario_ == "offscreen-caster";
    objects.add(plane, {.scale = offscreen ? glm::vec3(30, 1, 20) : glm::vec3(12, 1, 12)}, glm::vec3(0.7f));
    if (offscreen) {
        // For a 60deg vertical,16:9 camera at (0,2,7), this caster is outside
        // the camera frustum. Toward-light(-2,1,0) projects its centre onto
        // receiver origin; independent sun/caster culling must retain it.
        mover_ = objects.add(cube, {.position = {-12, 6, 0}, .scale = {1, 2, 1}}, glm::vec3(0.4f));
        sun_ = spawnSun(ecs, {-2, 1, 0}, 3);
    } else if (scenario_ == "shadow-penumbra") {
        // Exact zero-thickness plates, outside the main camera. Their straight
        // X edges yield a disk-CDF shadow profile on the ground. The Z extent
        // keeps the protocol's |z|<=0.2 receiver band away from end effects.
        objects.add(plane, {.position = {-1.2f, 8.0f, 0}, .scale = {0.8f, 1, 2}}, glm::vec3(0.5f));
        objects.add(plane, {.position = {1.2f, 32.0f, 0}, .scale = {0.8f, 1, 2}}, glm::vec3(0.5f));
        sun_ = spawnSun(ecs, {0, 1, 0}, 3);
    } else if (scenario_ == "alpha-mip-shadow") {
        const auto facingCamera = glm::angleAxis(pi * 0.5f, glm::vec3(1, 0, 0));
        objects.add(plane, {{0, 1.5f, -0.2f}, facingCamera, {3, 1, 3}}, glm::vec3(0.2f));
        alphaReceiver_ = objects.add(plane, {{0, 1.5f, 0}, facingCamera, {3, 1, 3}}, glm::vec3(0.7f));
        // Light projects this off-axis caster onto the alpha receiver. Missing
        // receiver pixels cannot hide behind an everywhere-lit shadow mask.
        mover_ = objects.add(cube, {.position = {-4, 2, 1}, .scale = {0.8f, 0.8f, 0.2f}}, glm::vec3(0.4f));
        sun_ = spawnSun(ecs, {-4, 0.5f, 1}, 3);
    } else if (scenario_ == "shadow-bias") {
        // Horizontal 5mm plates at distinct receiver distances. With vertical
        // nominal sun, expected geometric disk penumbra radius ~h*tan(alpha).
        // This is an analytic geometry relation, NOT a measured output claim.
        for (u32 i = 0; i < 3; ++i) {
            const float x = float(i) * 2 - 2, heights[] = {0.02f, 0.5f, 2.0f};
            objects.add(cube, {.position = {x, heights[i], 0}, .scale = {0.8f, 0.005f, 0.8f}}, glm::vec3(0.5f));
            objects.add(cube, {.position = {x, 0.6f, -1.5f}, .scale = {0.005f, 1.2f, 0.8f}}, glm::vec3(0.5f));
        }
        sun_ = spawnSun(ecs, {0, 1, 0}, 3);
    } else {
        objects.add(cube, {.position = {-1.4f, 0.5f, 0}, .scale = {0.8f, 1, 0.8f}}, glm::vec3(0.7f));
        mover_ = objects.add(cube, {.position = {0.7f, 1.1f, -0.5f}, .scale = {1, 2.2f, 1}}, glm::vec3(0.6f));
        objects.add(cube, {.position = {2, 0.025f, 1}, .scale = {1, 0.005f, 1}}, glm::vec3(0.5f));
        sun_ = spawnSun(ecs, {-0.4f, 1, 0.2f}, 3);
    }
}

void LightingValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    textures.createDefaultTextures(); // idempotent; no extra texture assets
    const Builder objects{.ecs   = ecs,
                          .scene = scene,
                          .plane = addMesh(scene, ProceduralMeshes::generatePlane(1, 1, 1, 1)),
                          .cube  = addMesh(scene, ProceduralMeshes::generateCube(0.5f))};
    if (scenario_.starts_with("polar-panel")) polarPanel(objects);
    else if (scenario_ == "cornell" || scenario_ == "thin-walls" || scenario_ == "moving-emissive" ||
             scenario_ == "disocclusion" || scenario_ == "emissive-step") room(objects);
    else if (scenario_ == "motion-rest") motionRest(objects);
    else exterior(objects);
    if (scenario_ == "alpha-mip-shadow") {
        std::vector<u8> rgba(size_t(AlphaTextureSide) * AlphaTextureSide * 4, 255);
        for (u32 y = 0; y < AlphaTextureSide; ++y)
            for (u32 x = 0; x < AlphaTextureSide; ++x)
                rgba[(size_t(y) * AlphaTextureSide + x) * 4 + 3] = ((x ^ y) & 1u) ? 255 : 0;
        auto& material = ecs.getComponent<MaterialComponent>(alphaReceiver_);
        material.baseColorTexIndex = textures.loadTextureFromMemory(rgba.data(), AlphaTextureSide, AlphaTextureSide, 4, false);
        material.alphaCutoff = AlphaMipCutoff;
    }
}

void LightingValidation::update(float dt, ECS& ecs) {
    if (!std::isfinite(dt) || dt < 0) throw std::invalid_argument("Lighting fixture dt must be finite and nonnegative");
    if (dt == 0) return;
    time_ += dt;
    if (scenario_ == "emissive-step") {
        // First positive update precedes render frame0, hence update257 is
        // frame256. Saturation makes this a one-shot even in a long run.
        const bool transition = positiveStepUpdates_ == EmissiveStepFrame;
        if (positiveStepUpdates_ <= EmissiveStepFrame) ++positiveStepUpdates_;
        if (transition) ecs.getComponent<MaterialComponent>(panel_).emissiveFactor = glm::vec3(6.0f);
        return; // Geometry/camera stay identical to static Cornell thereafter.
    }
    // All animation frequencies are integer multiples of 1/20 rad/s; keep
    // trigonometric inputs bounded even for a large finite scripted dt.
    const float t = float(std::fmod(time_, 40.0 * double(pi)));
    if (scenario_ == "moving-sun") {
        const glm::vec3 towardSun(0.6f * std::sin(t * 0.5f), 1, 0.6f * std::cos(t * 0.5f));
        setLocal(ecs, sun_, Trs{.rotation = orientLight(towardSun)}.matrix());
    } else if (scenario_ == "moving-emissive") {
        setLocal(ecs, panel_, Trs{{0.9f * std::sin(t * 0.7f), 3.98f, -0.3f + 0.45f * std::sin(t * 0.4f)},
                                  glm::angleAxis(pi, glm::vec3(0, 0, 1)), EmissivePanelSize}.matrix());
        ecs.getComponent<MaterialComponent>(panel_).emissiveFactor = glm::vec3(12.0f + 4.0f * std::sin(t * 0.35f));
    } else if (scenario_ == "motion-rest") {
        // Frame f is drawn at time (f+1)/60; rounding keeps the rest intervals exact.
        const glm::vec3 position = motionRestBox(std::lround(time_ * 60) - 1);
        if (glm::vec3(std::as_const(ecs).getComponent<TransformComponent>(mover_).worldMatrix[3]) != position)
            setLocal(ecs, mover_, Trs{.position = position, .scale = MotionRestCasterSize}.matrix());
    } else if (scenario_ == "disocclusion") {
        setLocal(ecs, mover_,
                 Trs{.position = {1.3f * std::sin(t * 1.2f), 1.8f, 1.1f}, .scale = DisocclusionCasterSize}.matrix());
    }
    // Cornell/thin-walls/offscreen/bias remain deterministic static references.
}

CameraSetup LightingValidation::getDefaultCamera() const {
    if (scenario_.starts_with("polar-panel")) {
        const glm::quat turn = polarTurn(scenario_);
        return {turn * glm::vec3(1.2f, 2, 1.5f), turn * glm::vec3(0, 2, -2), 3.7f, false};
    }
    if (scenario_ == "offscreen-caster") return {{0, 2, 7}, {0, 0, 0}, 7, false};
    if (scenario_ == "motion-rest") return {{0, 4, 8}, {0, 0.5f, 0}, 8.732125f, false};
    if (scenario_ == "shadow-bias") return {{0, 4, 7}, {0, 0.5f, 0}, 8, false};
    if (scenario_ == "shadow-penumbra") return {{0, 3, 6}, {0, 0, 0}, 6.708204f, false};
    if (scenario_ == "alpha-mip-shadow") return {{0, 1.5f, 4}, {0, 1.5f, 0}, 4, false};
    if (scenario_ == "moving-sun") return {{0, 5, 9}, {0, 0.5f, 0}, 10, false};
    if (scenario_ == "thin-walls") return {{1.4f, 2, 7.5f}, {0.2f, 1.9f, 0}, 7.5f, false};
    return {{0, 2, 7.5f}, {0, 2, 0}, 7.5f, false};
}
bool LightingValidation::scriptedCamera(double time, glm::vec3& position, glm::vec3& target, bool& cut) const {
    cut = false;
    const bool motionRest = scenario_ == "motion-rest";
    if ((!motionRest && scenario_ != "disocclusion") || !std::isfinite(time) || time < 0) return false;
    // "disocclusion" teleports at t=2 and each eight-second loop boundary;
    // "motion-rest" once, between the times of frames 127 and 128. Report exactly
    // once per transition; the first sample is covered by the scene reset.
    const double phase = std::fmod(time, 8.0);
    const u32 segment = (motionRest ? time > 128.5 / 60 : phase >= 2) ? 1u : 0u;
    cut = cameraSegment_ != ~0u && cameraSegment_ != segment;
    cameraSegment_ = segment;
    if (motionRest) {
        const CameraSetup rest = getDefaultCamera();
        position = rest.position + glm::vec3(float(segment), 0, 0);
        target = rest.target;
    } else {
        position = segment == 0 ? glm::vec3(0.15f * std::sin(float(phase)), 2, 7.5f) : glm::vec3(1.4f, 2, 7.5f);
        target = {0, 2, 0};
    }
    return true;
}
} // namespace phosphor
