#include "testbench/decal_validation.h"

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

// The names are mirrored by the runner module of brief 37b.
constexpr std::array<std::string_view, 5> kAll{"decal-mask-64", "decal-mask-near", "decal-mask-behind", "decal-mask-appear", "cost-decals"};
constexpr std::string_view kCost = "cost-decals";

struct Parsed {
    bool             ok = false;
    std::string_view base;
    bool             bg = false;
};

// `name`, or `cost-decals/bg=1` (the only field, on the only rig that takes one).
Parsed parse(std::string_view scenario) {
    Parsed out;
    const size_t slash = scenario.find('/');
    const std::string_view base = scenario.substr(0, slash);
    const auto it = std::find(kAll.begin(), kAll.end(), base);
    if (it == kAll.end()) return out;
    out.base = *it; // the stable view
    if (slash != std::string_view::npos) {
        if (out.base != kCost || scenario.substr(slash + 1) != "bg=1") return out;
        out.bg = true;
    }
    out.ok = true;
    return out;
}

DecalRigDecal maskDecal(u32 k, u32 i, u32 j) {
    DecalRigDecal d;
    d.centre = {(static_cast<float>(i) - 3.5f) * 0.9f, 0.0f, (static_cast<float>(j) - 3.5f) * 0.9f};
    d.size = {0.6f + 0.05f * static_cast<float>(k % 4u), 0.6f, 0.5f};
    d.rotation = glm::angleAxis(glm::radians(5.625f * static_cast<float>(k)), glm::vec3(0.0f, 1.0f, 0.0f)) *
                 glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    d.component.sortOrder = static_cast<i32>(k);
    d.component.channels = DECAL_CHANNEL_BASE_COLOR;
    d.component.baseColorFactor = {1.0f, 0.0f, 0.0f, 1.0f};
    d.component.opacity = 1.0f;
    return d;
}

std::vector<DecalRigDecal> mask64Decals() {
    std::vector<DecalRigDecal> out;
    for (u32 j = 0; j < 8; ++j)
        for (u32 i = 0; i < 8; ++i) out.push_back(maskDecal(8u * j + i, i, j));
    return out;
}

DecalRigDecal singleDecal(glm::vec3 centre, glm::vec3 size) {
    DecalRigDecal d;
    d.centre = centre;
    d.size = size;
    d.component.channels = DECAL_CHANNEL_BASE_COLOR;
    d.component.baseColorFactor = {1.0f, 0.0f, 0.0f, 1.0f};
    d.component.opacity = 1.0f;
    return d;
}

std::vector<DecalRigDecal> costDecals() {
    std::vector<DecalRigDecal> out;
    for (u32 j = 0; j < 8; ++j) {
        for (u32 i = 0; i < 8; ++i) {
            const u32 k = 8u * j + i;
            DecalRigDecal d;
            d.centre = {(static_cast<float>(i) - 3.5f) * 1.2830f, 2.81f + (static_cast<float>(j) - 3.5f) * 0.6415f, -3.0f};
            d.size = {1.0264f, 0.57735f, 0.5f};
            d.component.channels = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC |
                                   DECAL_CHANNEL_OCCLUSION | DECAL_CHANNEL_EMISSION;
            d.component.baseColorFactor = {0.8f, 0.3f, 0.2f, 1.0f};
            d.component.roughness = 0.3f;
            d.component.metallic = 0.5f;
            d.component.occlusion = 0.7f;
            d.component.emissiveFactor = {0.1f, 0.1f, 0.1f};
            d.component.opacity = 1.0f;
            d.component.sortOrder = static_cast<i32>(k);
            out.push_back(d);
        }
    }
    return out;
}

// One lit, single-sided library material authored as a description (the route of ticket 06, as 04's addLibraryMaterial): the scene is
// given a placeholder record first and the description route fills it.
u32 addLitMaterial(GpuScene& scene, const std::string& name, float roughness, float metallic) {
    MaterialDescription d;
    d.base.baseColor = {0.5f, 0.5f, 0.5f, 1.0f};
    d.base.metallic = metallic;
    d.base.roughness = roughness;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

} // namespace

// ---- spec ------------------------------------------------------------------------------------------------------------

bool DecalValidation::validScenario(std::string_view scenario) { return parse(scenario).ok; }
std::span<const std::string_view> DecalValidation::scenarios() { return kAll; }

float DecalValidation::environmentRadiance(std::string_view scenario) {
    const Parsed p = parse(scenario);
    return p.ok && p.base == kCost ? 0.5f : 0.0f;
}

DecalScenarioSpec DecalValidation::spec(std::string_view scenario) {
    const Parsed p = parse(scenario);
    if (!p.ok) throw std::invalid_argument("Unknown decal validation scenario: " + std::string(scenario));
    DecalScenarioSpec s;
    s.name = std::string(scenario);
    s.base = p.base;
    s.bg = p.bg;
    if (p.base == kCost) {
        s.cameraPosition = {0.0f, 1.0f, 5.0f};
        s.cameraTarget = {0.0f, 1.0f, 0.0f};
        s.environment = 0.5f;
        s.room = true;
        if (!p.bg) s.decals = costDecals();
        return s;
    }
    s.cameraPosition = {0.0f, 2.5f, 4.0f};
    s.cameraTarget = {0.0f, 0.0f, 0.0f};
    s.floor = true;
    if (p.base == "decal-mask-64") {
        s.decals = mask64Decals();
    } else if (p.base == "decal-mask-near") {
        s.decals.push_back(singleDecal({0.0f, 2.5f, 4.0f}, {4.0f, 4.0f, 4.0f}));
    } else if (p.base == "decal-mask-behind") {
        s.decals.push_back(singleDecal({0.0f, 2.5f, 9.0f}, {1.0f, 1.0f, 1.0f}));
    } else { // decal-mask-appear: the first decal of decal-mask-64, created by the 61st call of update
        s.decals.push_back(maskDecal(0, 0, 0));
        s.appearAtUpdate = AppearUpdate;
    }
    return s;
}

// ---- bench -----------------------------------------------------------------------------------------------------------

DecalValidation::DecalValidation(std::string scenario) : scenario_(std::move(scenario)), spec_(spec(scenario_)) { // throws for an unknown name
    name_ = "Decal validation: " + scenario_;
}

void DecalValidation::createDecals(ECS& ecs) {
    for (const DecalRigDecal& d : spec_.decals) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = d.centre;
        transform.rotation = d.rotation;
        transform.scale = d.size;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        ecs.addComponent(e, DecalComponent(d.component));
        decals_.push_back(e);
    }
}

void DecalValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (setUp_) throw std::logic_error("Decal fixture already set up");
    setUp_ = true;
    updates_ = 0;
    textures.createDefaultTextures(); // idempotent; the materials reference none of them

    // Local copy of the instance lambda of 04 / 31a.
    const auto instance = [&](u32 mesh, glm::vec3 position, glm::quat rotation, u32 material) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = position;
        transform.rotation = rotation;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        MeshInstanceComponent mi;
        mi.meshHandle = mesh;
        mi.materialIndex = material;
        mi.setVisible(true);
        mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
        mi.setStatic(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    };
    const auto upload = [&](const MeshData& m) { return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices); };
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);

    if (spec_.floor) {
        const u32 material = addLitMaterial(scene, "decal-floor", 0.8f, 0.0f);
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 8.0f, 32, 32)), {0.0f, 0.0f, 0.0f}, identity, material));
    }
    if (spec_.room) {
        const u32 material = addLitMaterial(scene, "decal-room", 0.5f, 0.0f);
        const glm::vec3 xAxis(1.0f, 0.0f, 0.0f), zAxis(0.0f, 0.0f, 1.0f);
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(12.0f, 9.0f, 1, 1)), {0.0f, 0.0f, 1.5f}, identity, material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(12.0f, 8.0f, 1, 1)), {0.0f, 4.0f, -3.0f},
                                     glm::angleAxis(glm::radians(90.0f), xAxis), material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 9.0f, 1, 1)), {-6.0f, 4.0f, 1.5f},
                                     glm::angleAxis(glm::radians(-90.0f), zAxis), material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 9.0f, 1, 1)), {6.0f, 4.0f, 1.5f},
                                     glm::angleAxis(glm::radians(90.0f), zAxis), material));
        // The sun, created after every instance (a light entity takes no SceneStore slot).
        sun_ = ecs.createEntity();
        const glm::vec3 towardSun = glm::normalize(glm::vec3(-0.45f, 0.55f, 0.70f));
        TransformComponent transform;
        transform.rotation = glm::quatLookAt(-towardSun, glm::vec3(0.0f, 1.0f, 0.0f));
        transform.updateMatrix();
        ecs.addComponent(sun_, TransformComponent(transform));
        LightComponent light;
        light.type = LightType::Directional;
        light.color = glm::vec3(1.0f);
        light.intensity = 3.0f;
        ecs.addComponent(sun_, LightComponent(light));
    }
    if (spec_.appearAtUpdate < 0) createDecals(ecs);
}

void DecalValidation::update(float, ECS& ecs) {
    // decal-mask-appear: frame-keyed, the 61st call (index 60) creates the decal, once.
    if (spec_.appearAtUpdate >= 0 && updates_ == spec_.appearAtUpdate && decals_.empty()) createDecals(ecs);
    ++updates_;
}

void DecalValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : decals_) ecs.destroyEntity(e);
    for (EntityID e : geometry_) ecs.destroyEntity(e);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    decals_.clear();
    geometry_.clear();
    sun_ = INVALID_ENTITY;
    updates_ = 0;
    setUp_ = false;
}

CameraSetup DecalValidation::getDefaultCamera() const {
    return {spec_.cameraPosition, spec_.cameraTarget, glm::length(spec_.cameraTarget - spec_.cameraPosition), false};
}

} // namespace phosphor
