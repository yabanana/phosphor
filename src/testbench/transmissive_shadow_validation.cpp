#include "testbench/transmissive_shadow_validation.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <glm/gtc/quaternion.hpp>

namespace phosphor {
namespace {
// The names are mirrored by tools/f15_check.py SCENARIOS (tests/test_transmissive_shadow_validation.cpp compares both).
// transmissive-shadow-curved (the last) is the report-only curved-glass case.
constexpr std::array<std::string_view, 5> kAll{"transmissive-shadow-pane-sun", "transmissive-shadow-water-sun", "transmissive-shadow-volume-pane",
                                               "transmissive-shadow-point", "transmissive-shadow-curved"};
constexpr std::array<std::string_view, 6> kIndirect{"transmissive-shadow-gi-pane", "transmissive-shadow-gi-open", "transmissive-shadow-refl-pane",
                                                    "transmissive-shadow-refl-open", "transmissive-shadow-sss-pane", "transmissive-shadow-sss-open"};
// F16 ticket 18a: the rigs of the ray rules of blended instances (not in kAll: the planar keys keep their five names).
constexpr std::array<std::string_view, 4> kBlended{"coverage-shadow-panes-sun", "coverage-shadow-opaque-twin", "blend-ghost", "blend-ghost-none"};
// F16 closure round (decision D12, coverage gap): the ghost rig without a room, so the F14 clock sun reaches the froxels the pane could shadow.
constexpr std::array<std::string_view, 2> kOpenGhost{"blend-ghost-open", "blend-ghost-open-none"};
constexpr float pi = 3.14159265358979323846f;

glm::quat orientLight(glm::vec3 towardLight) {
    // Same convention as the material fixtures: local -Z through the entity matrix is the direction the light travels.
    const glm::vec3 direction = -glm::normalize(towardLight), forward(0, 0, -1);
    const float cosine = std::clamp(glm::dot(forward, direction), -1.0f, 1.0f);
    if (cosine > 0.999999f) return glm::quat(1, 0, 0, 0);
    if (cosine < -0.999999f) return glm::angleAxis(pi, glm::vec3(0, 1, 0));
    return glm::angleAxis(std::acos(cosine), glm::normalize(glm::cross(forward, direction)));
}

// A horizontal thin-walled pane (one quad facing +Y, double sided: it is seen from below by the shadow rays).
ShadowCaster thinPane(float x, float side, glm::vec3 tint) {
    ShadowCaster c;
    c.glass.shape = GlassObject::Shape::Pane;
    c.glass.center = {x, TransmissiveShadowValidation::CasterHeight, 0.0f};
    c.glass.scale = {side, 1.0f, side};
    c.glass.baseColor = tint;
    c.glass.thickness = 0.0f;
    c.glass.doubleSided = true;
    return c;
}
// A horizontal slab (a scaled cube, SINGLE SIDED closed mesh: the shadow ray enters the front face of its underside and leaves
// through the back face of its top).  `thickness` = the world thickness (mesh-local thicknessFactor 1 after the scale).
ShadowCaster slab(float x, float y, float side, float thickness, float ior, glm::vec3 attenuationColor = glm::vec3(1.0f),
                  float attenuationDistance = std::numeric_limits<float>::infinity()) {
    ShadowCaster c;
    c.glass.shape = GlassObject::Shape::Cube;
    c.glass.center = {x, y, 0.0f};
    c.glass.scale = {side, thickness, side};
    c.glass.ior = ior;
    c.glass.thickness = 1.0f;
    c.glass.attenuationColor = attenuationColor;
    c.glass.attenuationDistance = attenuationDistance;
    return c;
}
ShadowCaster opaqueSlab(float x, float y, float side, float thickness) {
    ShadowCaster c = slab(x, y, side, thickness, 1.5f);
    c.opaque = true;
    c.glass.thickness = 0.0f;
    return c;
}
ShadowCaster glassSphere(float x, float y, float ior, glm::vec3 attenuationColor = glm::vec3(1.0f),
                         float attenuationDistance = std::numeric_limits<float>::infinity()) {
    ShadowCaster c;
    c.glass.shape = GlassObject::Shape::Sphere;
    c.glass.center = {x, y, 0.0f};
    c.glass.ior = ior;
    c.glass.thickness = 0.8f;   // the path through the centre: 2 * SphereRadius
    c.glass.attenuationColor = attenuationColor;
    c.glass.attenuationDistance = attenuationDistance;
    return c;
}

glm::vec3 towardSun(float degreesFromVertical) {
    // The sun sits behind the casters as seen by the camera (towards -Z): the shadows fall towards the camera, in front of the
    // glass on the screen, so the camera never looks at the floor through a caster.
    const float a = glm::radians(degreesFromVertical);
    return {0.0f, std::cos(a), -std::sin(a)};
}

// F16 ticket 18a: a horizontal blended pane (glTF BLEND, double sided, base colour white with alpha 'alpha').
ShadowCaster blendPane(float x, float alpha, bool checker) {
    ShadowCaster c = thinPane(x, 1.2f, glm::vec3(1.0f));
    c.blend = true;
    c.alpha = alpha;
    c.checker = checker;
    return c;
}
// F16 ticket 18a: one wall of the room (the cube mesh has half extent SlabHalfExtent = 0.5, so the scale is the size).
ShadowCaster roomBox(glm::vec3 centre, glm::vec3 size, glm::vec3 base) {
    ShadowCaster c = opaqueSlab(0.0f, 0.0f, 1.0f, 1.0f);
    c.glass.center = centre;
    c.glass.scale = size;
    c.opaqueBase = base;
    return c;
}

// F15.1 (ticket 14, round 3): the huge pane of the indirect fixtures.  60 m above the origin (the probe rays reach 100 m but the grid of the
// fixture ends below 10 m: the atlas lookup at the pane is 0, so the pane adds no bounce), centred where the sun ray from the scene meets
// its height (towardSun 30 degrees from the vertical: 60 m x tan 30 = 34.64 m towards -Z); 120 m wide: every sun ray of the scene crosses it.
ShadowCaster hugePane(glm::vec3 tint, float degrees, float zSign = 1.0f) {
    ShadowCaster c = thinPane(0.0f, 120.0f, tint);
    c.glass.center = {0.0f, 60.0f, -zSign * 60.0f * std::tan(glm::radians(degrees))};
    return c;
}
ShadowCaster mirrorWall() {
    ShadowCaster c = slab(0.0f, 1.0f, 1.0f, 1.0f, 1.5f);
    c.glass.center = {0.0f, 1.0f, -1.5f};
    c.glass.scale = {6.0f, 2.0f, 0.05f};
    c.opaque = true;
    c.mirror = true;
    c.glass.thickness = 0.0f;
    return c;
}

std::vector<ShadowScenarioSpec> specs() {
    std::vector<ShadowScenarioSpec> all;
    const glm::vec3 green(0.4f, 0.9f, 0.45f);
    const float H = TransmissiveShadowValidation::CasterHeight;
    // 1. Sun 25 degrees from the pane normal.  Thin-walled clear pane (one Fresnel surface), thin-walled GREEN tinted pane,
    //    thick clear pane (two Fresnel surfaces, no absorption) and an opaque slab for comparison.
    {
        ShadowScenarioSpec s;
        s.name = "transmissive-shadow-pane-sun";
        s.casters = {thinPane(-2.1f, 0.9f, glm::vec3(1.0f)), thinPane(-0.7f, 0.9f, green), slab(0.7f, H, 0.9f, 0.06f, 1.5f),
                     opaqueSlab(2.1f, H, 0.9f, 0.06f)};
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = towardSun(25.0f);
        all.push_back(std::move(s));
    }
    // 2. Flat shallow water (ior 1.33 slabs 0.12 m deep), sun 20 degrees from the normal: clear water, murky water
    //    (attenuation colour (0.45, 0.75, 0.9) at 0.3 m: transmittance (0.72, 0.89, 0.96) at normal incidence over the depth) and an
    //    opaque slab.  Fresnel is only 2 % per surface here: the Fresnel-ignored control is dropped for this key (4 % < the 5 % bound).
    {
        ShadowScenarioSpec s;
        s.name = "transmissive-shadow-water-sun";
        s.casters = {slab(-1.4f, 0.5f, 0.9f, 0.12f, 1.33f), slab(0.0f, 0.5f, 0.9f, 0.12f, 1.33f, {0.45f, 0.75f, 0.9f}, 0.3f),
                     opaqueSlab(1.4f, 0.5f, 0.9f, 0.12f)};
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = towardSun(20.0f);
        all.push_back(std::move(s));
    }
    // 3. Thick glass panes (0.1 m) with volume attenuation (colour, distance), sun 20 degrees from the normal.  The attenuation
    //    is moderate: the straight-line Beer-Lambert path is 3.6 % longer than the refracted one at this angle, which costs at
    //    most 1.9 % of the transmittance at the strongest channel (the declared-model difference, measured by the reference).
    {
        ShadowScenarioSpec s;
        s.name = "transmissive-shadow-volume-pane";
        s.casters = {slab(-1.4f, H, 0.9f, 0.1f, 1.5f, {0.5f, 0.8f, 1.0f}, 0.2f), slab(0.0f, H, 0.9f, 0.1f, 1.5f, {1.0f, 0.6f, 0.35f}, 0.2f),
                     slab(1.4f, H, 0.9f, 0.1f, 1.5f, {0.65f, 0.65f, 0.65f}, 0.15f)};
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = towardSun(20.0f);
        all.push_back(std::move(s));
    }
    // 4. One local point light 4.5 m above the floor (DI visibility through glass: lights a floor point through a caster at up to
    //    26 degrees from the vertical): the panes of key 1 at 0.7 m.
    {
        ShadowScenarioSpec s;
        s.name = "transmissive-shadow-point";
        s.casters = {thinPane(-1.8f, 0.7f, glm::vec3(1.0f)), thinPane(-0.6f, 0.7f, green), slab(0.6f, H, 0.7f, 0.06f, 1.5f),
                     opaqueSlab(1.8f, H, 0.7f, 0.06f)};
        s.pointLights = {{{0.0f, 4.5f, -0.3f}, 60.0f, 100.0f}};
        all.push_back(std::move(s));
    }
    // 5. Curved glass (qualitative, report only: caustics are excluded by declaration): a clear and an absorbing glass sphere.
    {
        ShadowScenarioSpec s;
        s.name = "transmissive-shadow-curved";
        s.casters = {glassSphere(-1.0f, 0.9f, 1.5f), glassSphere(1.0f, 0.9f, 1.5f, {0.5f, 0.8f, 1.0f}, 0.6f)};
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = towardSun(25.0f);
        all.push_back(std::move(s));
    }
    // 6. The indirect-light fixtures (see the header): sun 30 degrees from the vertical, green pane, camera 30 degrees above the floor.
    const glm::vec3 green2(0.4f, 0.9f, 0.45f);
    for (const bool refl : {false, true}) {
        for (const bool withPane : {true, false}) {
            ShadowScenarioSpec s;
            s.name = refl ? (withPane ? "transmissive-shadow-refl-pane" : "transmissive-shadow-refl-open")
                          : (withPane ? "transmissive-shadow-gi-pane" : "transmissive-shadow-gi-open");
            if (withPane) s.casters.push_back(hugePane(green2, 30.0f));
            if (refl) {
                s.casters.push_back(mirrorWall());
                s.cameraTarget = {0.0f, 0.5f, 1.0f};
                s.cameraDistance = 5.0f;
                s.cameraElevationDegrees = 25.0f;
            } else {
                s.casters.push_back(opaqueSlab(0.0f, 0.5f, 1.0f, 1.0f));
                s.cameraTarget = {0.0f, 0.4f, 0.3f};
                s.cameraDistance = 4.0f;
                s.cameraElevationDegrees = 30.0f;
            }
            s.sun = true;
            s.sunIrradiance = 3.0f;
            s.towardSun = towardSun(30.0f);
            all.push_back(std::move(s));
        }
    }
    // 7. The subsurface receiver (rt-walk): a volumetric subsurface sphere (weight 1, radius 0.08 m, skin colour) on the floor, the sun from +Z
    //    (towards the camera) so the camera sees the lit side; the same pane as above.
    for (const bool withPane : {true, false}) {
        ShadowScenarioSpec s;
        s.name = withPane ? "transmissive-shadow-sss-pane" : "transmissive-shadow-sss-open";
        if (withPane) s.casters.push_back(hugePane(green2, 30.0f, -1.0f));
        ShadowCaster ball = glassSphere(0.0f, TransmissionValidation::SphereRadius, 1.5f);
        ball.opaque = true;
        ball.sss = true;
        s.casters.push_back(ball);
        s.cameraTarget = {0.0f, 0.4f, 0.0f};
        s.cameraDistance = 2.0f;
        s.cameraElevationDegrees = 25.0f;
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = {0.0f, std::cos(glm::radians(30.0f)), std::sin(glm::radians(30.0f))};
        all.push_back(std::move(s));
    }
    // F16 ticket 18a: the rigs of the ray rules of blended instances.
    // 8. coverage-shadow-panes-sun: four blended panes of coverage 0.25 / 0.5 / 0.75 / 1.0 and a mirrored 1.0 pane with the alpha checker
    //    (0.2 / 0.8) under the sun; coverage-shadow-opaque-twin: the alpha-1 pane (index 3) authored opaque.
    for (const bool twin : {false, true}) {
        ShadowScenarioSpec s;
        s.name = twin ? "coverage-shadow-opaque-twin" : "coverage-shadow-panes-sun";
        s.casters = {blendPane(-3.2f, 0.25f, false), blendPane(-1.6f, 0.5f, false), blendPane(0.0f, 0.75f, false), blendPane(1.6f, 1.0f, false),
                     blendPane(3.2f, 1.0f, true)};
        s.casters[4].glass.scale = {-1.2f, 1.0f, 1.2f}; // mirrored
        if (twin) {
            ShadowCaster opaque = blendPane(1.6f, 1.0f, false);
            opaque.blend = false;
            opaque.opaque = true;
            opaque.opaqueBase = glm::vec3(1.0f);
            s.casters[3] = opaque;
        }
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = towardSun(20.0f);
        s.cameraTarget = {0.0f, 0.4f, 0.0f};
        s.cameraDistance = 6.0f;
        s.cameraElevationDegrees = 35.0f;
        all.push_back(std::move(s));
    }
    // 9. blend-ghost: the room (five opaque boxes), an opaque sphere and LAST an invisible (alpha 0) emissive pane facing +Z; blend-ghost-none
    //    is the same room without the pane.
    for (const bool withPane : {true, false}) {
        ShadowScenarioSpec s;
        s.name = withPane ? "blend-ghost" : "blend-ghost-none";
        s.floorPlane = false;
        s.casters = TransmissiveShadowValidation::roomCasters();
        ShadowCaster sphere = opaqueSlab(0.0f, 0.0f, 1.0f, 1.0f);
        sphere.glass.shape = GlassObject::Shape::Sphere;
        sphere.glass.center = {0.8f, 0.5f, 0.0f};
        sphere.glass.scale = glm::vec3(1.25f); // radius 0.5 = 1.25 x TransmissionValidation::SphereRadius (0.4)
        s.casters.push_back(sphere);
        if (withPane) {
            ShadowCaster pane = thinPane(0.0f, 2.0f, glm::vec3(0.8f));
            pane.glass.center = {0.0f, 1.5f, 0.5f};
            pane.blend = true;
            pane.alpha = 0.0f;
            pane.emissive = glm::vec3(2.0f);
            // local +Y -> world +Z (the pane faces +z); local Z -> world -Y: y in [0.5, 2.5]
            pane.rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(1, 0, 0));
            s.casters.push_back(pane);
        }
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = glm::normalize(glm::vec3(0.0f, 0.35f, 0.94f));
        s.cameraTarget = {0.0f, 1.2f, 0.0f};
        s.cameraDistance = 4.0f;
        s.cameraElevationDegrees = 6.0f;
        all.push_back(std::move(s));
    }
    // 10. blend-ghost-open (F16 closure round, decision D12): the blend-ghost rig WITHOUT the room, on the 16 m floor, with the invisible emissive pane
    //     high above it (world y in [3.7, 7.7], z = 0.5, facing +Z): under the F14 clock sun (the frozen noon lies towards -Z at 45 degrees elevation) its
    //     sun-shadow volume cuts the line of sight of the near field (the points with y + z in [4.2, 8.2]; the camera at y + z = 5.6 sits inside it),
    //     while its shadow on the floor falls at z in [4.2, 8.2], behind the camera (z = 3.98).  The camera (60 degrees vertical field of view, 6 degrees
    //     above its target, so looking 6 degrees down) sees up to +24 degrees; the pane's lower edge stands at +30.9 degrees (3.478 m away, 2.082 m
    //     above the eye), so NO part of the pane is in direct view (review of the closure round: the first placement, y in [3, 7], had its lower edge
    //     at +21.7 degrees, about 2 % of the pane in view): the CSM froxel source is the only image path on which the pane could show.
    //     blend-ghost-open-none is the same scene without the pane.
    for (const bool withPane : {true, false}) {
        ShadowScenarioSpec s;
        s.name = withPane ? "blend-ghost-open" : "blend-ghost-open-none";
        ShadowCaster sphere = opaqueSlab(0.0f, 0.0f, 1.0f, 1.0f);
        sphere.glass.shape = GlassObject::Shape::Sphere;
        sphere.glass.center = {0.8f, 0.5f, 0.0f};
        sphere.glass.scale = glm::vec3(1.25f);
        s.casters.push_back(sphere);
        if (withPane) {
            ShadowCaster pane = thinPane(0.0f, 4.0f, glm::vec3(0.8f));
            pane.glass.center = {0.0f, 5.7f, 0.5f};
            pane.blend = true;
            pane.alpha = 0.0f;
            pane.emissive = glm::vec3(2.0f);
            pane.rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(1, 0, 0)); // local +Y -> world +Z, local Z -> world -Y: y in [3.7, 7.7]
            s.casters.push_back(pane);
        }
        s.sun = true;
        s.sunIrradiance = 3.0f;
        s.towardSun = glm::normalize(glm::vec3(0.0f, 0.35f, 0.94f));
        s.cameraTarget = {0.0f, 1.2f, 0.0f};
        s.cameraDistance = 4.0f;
        s.cameraElevationDegrees = 6.0f;
        all.push_back(std::move(s));
    }
    return all;
}
const std::vector<ShadowScenarioSpec>& table() {
    static const std::vector<ShadowScenarioSpec> all = specs();
    return all;
}
} // namespace

TransmissiveShadowValidation::TransmissiveShadowValidation(std::string scenario) : scenario_(std::move(scenario)) {
    if (!validScenario(scenario_)) throw std::invalid_argument("Unknown transmissive shadow validation scenario: " + scenario_);
    name_ = "Transmissive shadow validation: " + scenario_;
}
bool TransmissiveShadowValidation::validScenario(std::string_view scenario) {
    return std::find(kAll.begin(), kAll.end(), scenario) != kAll.end() || std::find(kIndirect.begin(), kIndirect.end(), scenario) != kIndirect.end() ||
           std::find(kBlended.begin(), kBlended.end(), scenario) != kBlended.end() ||
           std::find(kOpenGhost.begin(), kOpenGhost.end(), scenario) != kOpenGhost.end();
}
std::span<const std::string_view> TransmissiveShadowValidation::scenarios() { return kAll; }
std::span<const std::string_view> TransmissiveShadowValidation::indirectScenarios() { return kIndirect; }
std::span<const std::string_view> TransmissiveShadowValidation::blendedScenarios() { return kBlended; }
std::span<const std::string_view> TransmissiveShadowValidation::openGhostScenarios() { return kOpenGhost; }
std::vector<ShadowCaster> TransmissiveShadowValidation::roomCasters() {
    // Interior x in [-2, 2], y in [0, 3], z in [-2, 2], walls 0.1 m, front open: floor, ceiling, back, left, right.
    return {roomBox({0.0f, -0.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f}), roomBox({0.0f, 3.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f}),
            roomBox({0.0f, 1.5f, -2.05f}, {4.2f, 3.0f, 0.1f}, {0.7f, 0.7f, 0.7f}), roomBox({-2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.8f, 0.1f, 0.1f}),
            roomBox({2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.1f, 0.8f, 0.1f})};
}
const ShadowScenarioSpec& TransmissiveShadowValidation::spec(std::string_view scenario) {
    for (const auto& s : table())
        if (s.name == scenario) return s;
    throw std::invalid_argument("Unknown transmissive shadow validation scenario: " + std::string(scenario));
}

void TransmissiveShadowValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (!casters_.empty() || floor_ != INVALID_ENTITY) throw std::logic_error("Transmissive shadow fixture already set up");
    textures.createDefaultTextures(); // idempotent; materials reference none of them
    const auto& s = spec(scenario_);
    auto upload = [&](const MeshData& m) { return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices); };
    const u32 sphereMesh = upload(ProceduralMeshes::generateSphere(TransmissionValidation::SphereRadius, TransmissionValidation::SphereSlices,
                                                                   TransmissionValidation::SphereStacks));
    const u32 cubeMesh = upload(ProceduralMeshes::generateCube(SlabHalfExtent));
    const u32 planeMesh = upload(ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1)); // unit square facing +Y, scaled per instance
    u32 materialIndex = 0;
    // F16 ticket 18a: the alpha checker (64 x 64 RGBA8, linear, rgb 255) only when a caster of the spec wants it.
    u32 checkerTexture = INVALID_TEXTURE_INDEX;
    if (std::any_of(s.casters.begin(), s.casters.end(), [](const ShadowCaster& c) { return c.checker; })) {
        std::vector<u8> rgba(static_cast<size_t>(CheckerSide) * CheckerSide * 4, 255);
        for (u32 y = 0; y < CheckerSide; ++y)
            for (u32 x = 0; x < CheckerSide; ++x)
                rgba[(static_cast<size_t>(y) * CheckerSide + x) * 4 + 3] = ((x / CheckerCell) + (y / CheckerCell)) % 2 == 0 ? CheckerAlphaLow : CheckerAlphaHigh;
        checkerTexture = textures.loadTextureFromMemory(rgba.data(), CheckerSide, CheckerSide, 4, false);
    }
    if (s.floorPlane) {
        floor_ = ecs.createEntity();
        TransformComponent transform;
        transform.position = {0.0f, 0.0f, 0.0f};
        transform.scale = {FloorSize, 1.0f, FloorSize};
        transform.updateMatrix();
        ecs.addComponent(floor_, std::move(transform));
        MeshInstanceComponent instance;
        instance.meshHandle = planeMesh;
        instance.materialIndex = materialIndex++;
        instance.setVisible(true);
        instance.setCastsShadows(true); // the snapshot reader requires visible AND shadow roles to be equal
        instance.setStatic(true);
        ecs.addComponent(floor_, std::move(instance));
        MaterialComponent material;
        material.baseColorFactor = glm::vec4(s.floorBase, 1.0f);
        material.metallicFactor = 0.0f;
        material.roughnessFactor = s.floorRoughness;
        ecs.addComponent(floor_, std::move(material));
    }
    for (const ShadowCaster& caster : s.casters) {
        const GlassObject& g = caster.glass;
        const EntityID e = ecs.createEntity();
        casters_.push_back(e);
        TransformComponent transform;
        transform.position = g.center;
        transform.scale = g.scale;
        transform.rotation = caster.rotation;
        transform.updateMatrix();
        ecs.addComponent(e, std::move(transform));
        MeshInstanceComponent instance;
        instance.meshHandle = g.shape == GlassObject::Shape::Sphere ? sphereMesh : g.shape == GlassObject::Shape::Cube ? cubeMesh : planeMesh;
        instance.materialIndex = materialIndex++;
        instance.setVisible(true);
        instance.setCastsShadows(true);
        instance.setStatic(true);
        ecs.addComponent(e, std::move(instance));
        MaterialComponent material;
        if (caster.sss) {
            auto description = std::make_shared<MaterialDescription>();
            description->subsurface.emplace();
            auto& block = *description->subsurface;
            block.mode = SubsurfaceMode::Volumetric;
            block.weight = 1.0f;
            block.color = {0.85f, 0.55f, 0.45f};
            block.radius = 0.08f;
            block.radiusScale = {1.0f, 0.5f, 0.25f};
            block.anisotropy = 0.0f;
            description->volume.emplace(); // a solid: thickness = the sphere diameter
            description->volume->thickness = 2.0f * TransmissionValidation::SphereRadius;
            material.extension = std::move(description);
            material.baseColorFactor = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
            material.metallicFactor = 0.0f;
            material.roughnessFactor = 0.35f;
        } else if (caster.mirror) {
            material.baseColorFactor = glm::vec4(1.0f);
            material.metallicFactor = 1.0f;
            material.roughnessFactor = 0.02f; // below the engine's mirror band (0.1): the ideal mirror direction
        } else if (caster.blend) {
            material.baseColorFactor = glm::vec4(g.baseColor, caster.alpha);
            material.metallicFactor = 0.0f;
            material.roughnessFactor = 1.0f;
            material.emissiveFactor = caster.emissive;
            material.blend = true;
            material.doubleSided = g.doubleSided;
            if (caster.checker) material.baseColorTexIndex = checkerTexture;
        } else if (caster.opaque) {
            material.baseColorFactor = glm::vec4(caster.opaqueBase, 1.0f);
            material.metallicFactor = 0.0f;
            material.roughnessFactor = 1.0f;
            material.doubleSided = g.doubleSided;
        } else {
            auto description = std::make_shared<MaterialDescription>();
            description->specular.emplace();
            description->specular->ior = g.ior;
            description->transmission.emplace();
            description->transmission->factor = g.transmission;
            description->volume.emplace();
            description->volume->thickness = g.thickness;
            description->volume->attenuationColor = {g.attenuationColor.x, g.attenuationColor.y, g.attenuationColor.z};
            description->volume->attenuationDistance = g.attenuationDistance;
            material.extension = std::move(description);
            material.baseColorFactor = glm::vec4(g.baseColor, 1.0f);
            material.metallicFactor = 0.0f;
            material.roughnessFactor = g.roughness;
            material.doubleSided = g.doubleSided;
        }
        // INVALID texture indices intentionally use the exact shader fallbacks (factors stay untouched).
        ecs.addComponent(e, std::move(material));
    }
    if (s.sun) {
        sun_ = ecs.createEntity();
        TransformComponent transform;
        transform.rotation = orientLight(s.towardSun);
        transform.updateMatrix();
        ecs.addComponent(sun_, std::move(transform));
        LightComponent light;
        light.type = LightType::Directional;
        light.color = glm::vec3(1.0f);
        light.intensity = s.sunIrradiance;
        ecs.addComponent(sun_, std::move(light));
    }
    for (const ShadowPointLight& point : s.pointLights) {
        const EntityID e = ecs.createEntity();
        pointLights_.push_back(e);
        TransformComponent transform;
        transform.position = point.position;
        transform.updateMatrix();
        ecs.addComponent(e, std::move(transform));
        LightComponent light;
        light.type = LightType::Point;
        light.color = glm::vec3(1.0f);
        light.intensity = point.intensity;
        light.range = point.range;
        ecs.addComponent(e, std::move(light));
    }
}

void TransmissiveShadowValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : casters_) ecs.destroyEntity(e);
    for (EntityID e : pointLights_) ecs.destroyEntity(e);
    if (floor_ != INVALID_ENTITY) ecs.destroyEntity(floor_);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    casters_.clear();
    pointLights_.clear();
    floor_ = sun_ = INVALID_ENTITY;
}

CameraSetup TransmissiveShadowValidation::getDefaultCamera() const {
    const auto& s = spec(scenario_);
    const float elevation = glm::radians(s.cameraElevationDegrees);
    const glm::vec3 offset = s.cameraDistance * glm::vec3(0.0f, std::sin(elevation), std::cos(elevation));
    return {s.cameraTarget + offset, s.cameraTarget, s.cameraDistance, false};
}
} // namespace phosphor
