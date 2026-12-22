// F16 ticket 45: the cost rigs of decision 13 in the transparency bench (names, forms, room, CPU pixel coverage at 1920 x 1080, the glass
// pane, the particle rig, launcher acceptance).  Every expected value is typed from the ticket / the brief, never produced by the bench.
#include <doctest/doctest.h>
#include "options/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/scenario_catalogue.h"
#include "null_texture_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {
struct CostWorld {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

// The parseArgs body of tests/test_transparency_validation.cpp:161-167.
bool parseCostArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

constexpr double kPi = 3.14159265358979323846;

// Pixel of a world point under the camera (0, 1, 5) -> (0, 1, 0), vertical field of view 60 degrees, 1920 x 1080.
glm::dvec2 project(glm::vec3 p) {
    const double t     = std::tan(30.0 * kPi / 180.0);
    const double depth = 5.0 - static_cast<double>(p.z);
    return {960.0 + (static_cast<double>(p.x) / depth) / t * 540.0, 540.0 - ((static_cast<double>(p.y) - 1.0) / depth) / t * 540.0};
}

struct PixelRect {
    double x0, y0, x1, y1;
};

// Minimum / maximum of the four projected corners of the mesh's local bounds (z = 0) through the entity's world matrix.
PixelRect pixelRect(const CostWorld& w, EntityID entity) {
    const MeshInstanceComponent& mi = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(entity);
    const TransformComponent& t     = std::as_const(w.ecs).getComponent<TransformComponent>(entity);
    const MeshLocalBounds& b        = w.scene.meshLocalBounds()[static_cast<size_t>(mi.meshHandle)];
    PixelRect r{1.0e30, 1.0e30, -1.0e30, -1.0e30};
    for (const float cx : {b.minimum.x, b.maximum.x})
        for (const float cy : {b.minimum.y, b.maximum.y}) {
            const glm::vec4 world = t.worldMatrix * glm::vec4(cx, cy, 0.0f, 1.0f);
            const glm::dvec2 p    = project(glm::vec3(world));
            r.x0 = std::min(r.x0, p.x);
            r.y0 = std::min(r.y0, p.y);
            r.x1 = std::max(r.x1, p.x);
            r.y1 = std::max(r.y1, p.y);
        }
    return r;
}

// How many of the rects (rounded to integers) cover each pixel centre (i + 0.5, j + 0.5) of the 1920 x 1080 image.
std::vector<u8> coverageOf(const std::vector<PixelRect>& rects) {
    constexpr long kWidth = 1920, kHeight = 1080;
    std::vector<u8> count(static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight), 0);
    for (const PixelRect& r : rects) {
        const long x0 = std::clamp(std::lround(r.x0), 0L, kWidth), x1 = std::clamp(std::lround(r.x1), 0L, kWidth);
        const long y0 = std::clamp(std::lround(r.y0), 0L, kHeight), y1 = std::clamp(std::lround(r.y1), 0L, kHeight);
        for (long y = y0; y < y1; ++y)
            for (long x = x0; x < x1; ++x) ++count[static_cast<size_t>(y) * static_cast<size_t>(kWidth) + static_cast<size_t>(x)];
    }
    return count;
}

u32 libraryIndexOf(const GpuScene& scene, const std::string& name) {
    const std::optional<u32> index = scene.findMaterial(name);
    REQUIRE_MESSAGE(index.has_value(), name);
    return index.value_or(0);
}

u32 instanceTotal(const CostWorld& w) { return std::as_const(w.ecs).getArray<MeshInstanceComponent>().size(); }

u32 materialOf(const CostWorld& w, EntityID e) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex; }

bool within(float a, float b, float tolerance) { return std::abs(a - b) <= tolerance; }

void buildCost(CostWorld& w, TransparencyValidation& bench) {
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
}

bool inList(std::span<const std::string_view> list, std::string_view name) { return std::find(list.begin(), list.end(), name) != list.end(); }

struct CostForm {
    const char* scenario;
    const char* base;
    bool bg, volume, bigPool;
    float environment;
};

constexpr std::array<CostForm, 17> kCostForms{{
    {"cost-quad64", "cost-quad64", false, false, false, 0.5f},
    {"cost-pane-1", "cost-pane-1", false, false, false, 0.5f},
    {"cost-pane-2", "cost-pane-2", false, false, false, 0.5f},
    {"cost-four-panes", "cost-four-panes", false, false, false, 0.5f},
    {"cost-glass-pane", "cost-glass-pane", false, false, false, 0.5f},
    {"cost-particles", "cost-particles", false, false, false, 0.5f},
    {"cost-quad64/bg=1", "cost-quad64", true, false, false, 0.5f},
    {"cost-pane-1/bg=1", "cost-pane-1", true, false, false, 0.5f},
    {"cost-pane-2/bg=1", "cost-pane-2", true, false, false, 0.5f},
    {"cost-four-panes/bg=1", "cost-four-panes", true, false, false, 0.5f},
    {"cost-glass-pane/bg=1", "cost-glass-pane", true, false, false, 0.5f},
    {"cost-particles/bg=1", "cost-particles", true, false, false, 0.5f},
    {"cost-quad64/env=0", "cost-quad64", false, false, false, 0.0f},
    {"cost-quad64/env=0/bg=1", "cost-quad64", true, false, false, 0.0f},
    {"cost-quad64/bg=1/env=0", "cost-quad64", true, false, false, 0.0f},
    {"cost-glass-pane/volume=1", "cost-glass-pane", false, true, false, 0.5f},
    {"cost-particles/n=1048576", "cost-particles", false, false, true, 0.5f},
}};
} // namespace

TEST_CASE("F16 45 C1: the cost rigs are bench scenes outside every other list") {
    const auto names = TransparencyValidation::costScenarios();
    const std::array<std::string_view, 6> expected{"cost-quad64", "cost-pane-1", "cost-pane-2", "cost-four-panes", "cost-glass-pane", "cost-particles"};
    REQUIRE(names.size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        CAPTURE(i);
        CHECK(names[i] == expected[i]);
    }
    for (const CostForm& form : kCostForms) {
        CAPTURE(form.scenario);
        REQUIRE(TransparencyValidation::validScenario(form.scenario));
        const TransparencyScenarioSpec s = TransparencyValidation::spec(form.scenario);
        CHECK(s.base == form.base);
        CHECK(s.cost == form.base);
        CHECK(s.bg == form.bg);
        CHECK(s.costVolume == form.volume);
        CHECK(s.costBigPool == form.bigPool);
        CHECK(TransparencyValidation::environmentRadiance(form.scenario) == form.environment);
        CHECK(materialScenario(form.scenario).environment == form.environment);
        CHECK_FALSE(DecalValidation::validScenario(form.scenario));
        CHECK_FALSE(ParticleValidation::validScenario(form.scenario));
    }
    for (const char* refused : {"cost-quad64/env=1", "cost-quad64/env=0/env=0", "cost-quad64/bg=1/bg=1", "cost-pane-1/env=0",
                                "cost-glass-pane/volume=1/bg=1", "cost-glass-pane/bg=1/volume=1", "cost-glass-pane/volume=0",
                                "cost-particles/n=65536", "cost-particles/n=1048576/bg=1", "cost-four-panes/volume=1", "cost-quad64/",
                                "cost-pane-3", "cost-decals"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    const std::array<std::span<const std::string_view>, 6> others{TransparencyValidation::scenarios(), TransparencyValidation::litScenarios(),
                                                                  TransparencyValidation::litVariantScenarios(),
                                                                  TransparencyValidation::litShadowScenarios(),
                                                                  TransparencyValidation::giRoomScenarios(), TransparencyValidation::rasterScenarios()};
    for (const std::string_view name : expected)
        for (const std::span<const std::string_view>& list : others) {
            CAPTURE(name);
            CHECK_FALSE(inList(list, name));
        }
    // Control: the other scenarios carry no cost field and no environment.
    CHECK(TransparencyValidation::spec("tiny-quad").cost.empty());
    CHECK(TransparencyValidation::environmentRadiance("pyr-checker") == 0.0f);
    CHECK(inList(others[0], "oit-quads"));
}

TEST_CASE("F16 45 C2: the room, the sun and the /bg=1 twins") {
    for (const char* name : {"cost-quad64/bg=1", "cost-pane-1/bg=1", "cost-pane-2/bg=1", "cost-four-panes/bg=1", "cost-glass-pane/bg=1",
                             "cost-particles/bg=1"}) {
        CAPTURE(name);
        CostWorld w;
        TransparencyValidation bench(name);
        buildCost(w, bench);
        CHECK(instanceTotal(w) == 4);
        CHECK(bench.backdrop().size() == 4);
        CHECK(bench.blended().empty());
        CHECK(std::as_const(w.ecs).getArray<ParticleEmitterComponent>().size() == 0);
    }
    CostWorld w;
    TransparencyValidation bench("cost-quad64/bg=1");
    buildCost(w, bench);
    REQUIRE(bench.backdrop().size() == 4);
    struct Room {
        glm::vec3 position, scale;
        glm::quat rotation;
    };
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const std::array<Room, 4> room{{
        {{0.0f, 0.0f, -1.0f}, {12.0f, 4.0f, 1.0f}, glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f))},
        {{0.0f, 4.0f, -3.0f}, {12.0f, 8.0f, 1.0f}, identity},
        {{-6.0f, 4.0f, -1.0f}, {4.0f, 8.0f, 1.0f}, glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f))},
        {{6.0f, 4.0f, -1.0f}, {4.0f, 8.0f, 1.0f}, glm::angleAxis(glm::radians(-90.0f), glm::vec3(0.0f, 1.0f, 0.0f))},
    }};
    const u32 roomMaterial = libraryIndexOf(w.scene, "cost-room");
    for (size_t k = 0; k < 4; ++k) {
        CAPTURE(k);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[k]);
        for (int c = 0; c < 3; ++c) {
            CHECK(within(t.position[c], room[k].position[c], 1e-6f));
            CHECK(within(t.scale[c], room[k].scale[c], 1e-6f));
        }
        CHECK(within(t.rotation.w, room[k].rotation.w, 1e-6f));
        CHECK(within(t.rotation.x, room[k].rotation.x, 1e-6f));
        CHECK(within(t.rotation.y, room[k].rotation.y, 1e-6f));
        CHECK(within(t.rotation.z, room[k].rotation.z, 1e-6f));
        CHECK(materialOf(w, bench.backdrop()[k]) == roomMaterial);
    }
    const MaterialDescription& d = w.scene.materialDescriptions()[roomMaterial];
    CHECK(d.base.baseColor == std::array<float, 4>{0.5f, 0.5f, 0.5f, 1.0f});
    CHECK(d.base.metallic == 0.0f);
    CHECK(d.base.roughness == 0.5f);
    CHECK_FALSE(d.base.doubleSided);
    CHECK_FALSE(d.base.unlit);
    CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
    CHECK((w.scene.materials()[roomMaterial].flags & MATERIAL_FLAG_BLEND) == 0);
    REQUIRE(bench.sun() != INVALID_ENTITY);
    const LightComponent& sun = std::as_const(w.ecs).getComponent<LightComponent>(bench.sun());
    CHECK(sun.type == LightType::Directional);
    CHECK(sun.color == glm::vec3(1.0f, 1.0f, 1.0f));
    CHECK(sun.intensity == 3.0f);
    const glm::vec3 travel   = std::as_const(w.ecs).getComponent<TransformComponent>(bench.sun()).rotation * glm::vec3(0.0f, 0.0f, -1.0f);
    const glm::vec3 expected = -glm::normalize(glm::vec3(-0.45f, 0.55f, 0.70f));
    for (int c = 0; c < 3; ++c) CHECK(within(travel[c], expected[c], 1e-5f));
    const TransformComponent& floor = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[0]);
    CHECK(within(floor.position.z + 0.5f * floor.scale.y, 1.0f, 1e-6f));
}

TEST_CASE("F16 45 C3: CPU pixel coverage of the pane rigs at 1920 x 1080") {
    struct Rig {
        const char* scenario;
        std::vector<PixelRect> rects;
        std::vector<float> z;
    };
    const std::vector<Rig> rigs{
        {"cost-quad64", {{928, 508, 992, 572}}, {2.0f}},
        {"cost-pane-1", {{0, 0, 1920, 1080}}, {2.0f}},
        {"cost-pane-2", {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}}, {2.0f, 1.5f}},
        {"cost-four-panes", {{0, 0, 960, 1080}, {960, 0, 1920, 1080}, {0, 0, 1920, 540}, {0, 540, 1920, 1080}}, {2.0f, 1.8f, 1.6f, 1.4f}},
    };
    for (const Rig& rig : rigs) {
        CAPTURE(rig.scenario);
        CostWorld w;
        TransparencyValidation bench(rig.scenario);
        buildCost(w, bench);
        REQUIRE(bench.blended().size() == rig.rects.size());
        std::vector<PixelRect> measured;
        measured.reserve(rig.rects.size());
        float smallestZ = 1.0e30f;
        const u32 paneMaterial = libraryIndexOf(w.scene, "cost-pane");
        for (size_t k = 0; k < rig.rects.size(); ++k) {
            CAPTURE(k);
            const EntityID e = bench.blended()[k];
            const PixelRect r = pixelRect(w, e);
            CHECK(std::abs(r.x0 - rig.rects[k].x0) < 1e-3);
            CHECK(std::abs(r.y0 - rig.rects[k].y0) < 1e-3);
            CHECK(std::abs(r.x1 - rig.rects[k].x1) < 1e-3);
            CHECK(std::abs(r.y1 - rig.rects[k].y1) < 1e-3);
            const float z = std::as_const(w.ecs).getComponent<TransformComponent>(e).position.z;
            CHECK(within(z, rig.z[k], 1e-6f));
            smallestZ = std::min(smallestZ, z);
            measured.push_back(r);
            CHECK(materialOf(w, e) == paneMaterial);
        }
        const MaterialDescription& d = w.scene.materialDescriptions()[paneMaterial];
        CHECK(d.base.baseColor == std::array<float, 4>{0.8f, 0.8f, 0.8f, 0.5f});
        CHECK(d.base.metallic == 0.0f);
        CHECK(d.base.roughness == 0.5f);
        CHECK_FALSE(d.base.doubleSided);
        CHECK_FALSE(d.base.unlit);
        CHECK(d.base.alphaMode == MaterialAlphaMode::Blend);
        CHECK((w.scene.materials()[paneMaterial].flags & MATERIAL_FLAG_BLEND) != 0);
        REQUIRE(bench.backdrop().size() == 4);
        const TransformComponent& floor = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[0]);
        CHECK(floor.position.z + 0.5f * floor.scale.y < smallestZ);
        const std::vector<u8> count = coverageOf(measured);
        const std::string_view name = rig.scenario;
        if (name == "cost-quad64") {
            const auto once = static_cast<size_t>(std::count(count.begin(), count.end(), static_cast<u8>(1)));
            const auto none = static_cast<size_t>(std::count(count.begin(), count.end(), static_cast<u8>(0)));
            CHECK(once == 4096);
            CHECK(none == count.size() - 4096);
        } else {
            const u8 each = name == "cost-pane-1" ? static_cast<u8>(1) : static_cast<u8>(2);
            CHECK(static_cast<size_t>(std::count(count.begin(), count.end(), each)) == count.size());
        }
    }
    // Control: the /bg=1 twin has no blended instance and covers no pixel.
    CostWorld w;
    TransparencyValidation bench("cost-quad64/bg=1");
    buildCost(w, bench);
    CHECK(bench.blended().empty());
    const std::vector<u8> none = coverageOf({});
    CHECK(std::count(none.begin(), none.end(), static_cast<u8>(0)) == 1920 * 1080);
}

TEST_CASE("F16 45 C4: the glass pane and its volume variant") {
    for (const char* name : {"cost-glass-pane", "cost-glass-pane/volume=1"}) {
        CAPTURE(name);
        const bool volume = std::string_view(name) == "cost-glass-pane/volume=1";
        CostWorld w;
        TransparencyValidation bench(name);
        buildCost(w, bench);
        CHECK(instanceTotal(w) == 5);
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        EntityID glass        = INVALID_ENTITY;
        size_t outside        = 0;
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e = instances.entities()[i];
            if (std::find(bench.backdrop().begin(), bench.backdrop().end(), e) != bench.backdrop().end()) continue;
            glass = e;
            ++outside;
        }
        REQUIRE(outside == 1);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(glass);
        CHECK(within(t.position.x, -1.539601f, 1e-5f));
        CHECK(within(t.position.y, 1.0f, 1e-5f));
        CHECK(within(t.position.z, 2.0f, 1e-5f));
        CHECK(t.scale == glm::vec3(1.0f, 1.0f, 1.0f));
        CHECK(t.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        const MeshLocalBounds& b = w.scene.meshLocalBounds()[static_cast<size_t>(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(glass).meshHandle)];
        CHECK(within(b.minimum.x, -1.539601f, 1e-5f));
        CHECK(within(b.minimum.y, -1.732051f, 1e-5f));
        CHECK(within(b.minimum.z, 0.0f, 1e-5f));
        CHECK(within(b.maximum.x, 1.539601f, 1e-5f));
        CHECK(within(b.maximum.y, 1.732051f, 1e-5f));
        CHECK(within(b.maximum.z, 0.0f, 1e-5f));
        const PixelRect r = pixelRect(w, glass);
        CHECK(std::abs(r.x0 - 0.0) < 1e-3);
        CHECK(std::abs(r.y0 - 0.0) < 1e-3);
        CHECK(std::abs(r.x1 - 960.0) < 1e-3);
        CHECK(std::abs(r.y1 - 1080.0) < 1e-3);
        float smallestColumn = 1.0e30f;
        for (int c = 0; c < 3; ++c) smallestColumn = std::min(smallestColumn, glm::length(glm::vec3(t.worldMatrix[c])));
        CHECK(within(smallestColumn, 1.0f, 1e-6f));
        const u32 index = materialOf(w, glass);
        CHECK(index == libraryIndexOf(w.scene, "cost-glass"));
        const MaterialDescription& d = w.scene.materialDescriptions()[index];
        CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
        CHECK(d.base.metallic == 0.0f);
        CHECK(d.base.roughness == 0.2f);
        CHECK(d.base.doubleSided);
        CHECK_FALSE(d.base.unlit);
        CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
        CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
        CHECK(d.specular.has_value());
        CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
        CHECK((w.scene.materials()[index].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
        CHECK((w.scene.materials()[index].flags & MATERIAL_FLAG_BLEND) == 0);
        if (volume) {
            CHECK(d.volume.value_or(VolumeBlock{}).thickness == 0.05f);
            CHECK(std::isinf(d.volume.value_or(VolumeBlock{}).attenuationDistance));
            CHECK(featureActive(d, MaterialFeature::Volume));
        } else {
            CHECK_FALSE(d.volume.has_value());
            CHECK_FALSE(featureActive(d, MaterialFeature::Volume));
        }
    }
    // Control: the /bg=1 twin keeps the four room instances and no glass.
    CostWorld w;
    TransparencyValidation bench("cost-glass-pane/bg=1");
    buildCost(w, bench);
    CHECK(instanceTotal(w) == 4);
}

TEST_CASE("F16 45 C5: the particle rig") {
    for (const bool big : {false, true}) {
        CAPTURE(big);
        const std::vector<ParticleRigEmitter> emitters = TransparencyValidation::costEmitters(big);
        REQUIRE(emitters.size() == 16);
        for (size_t k = 0; k < 16; ++k) {
            CAPTURE(k);
            const ParticleRigEmitter& e = emitters[k];
            const float column          = static_cast<float>(k % 4);
            const float row             = std::floor(static_cast<float>(k) / 4.0f);
            CHECK(within(e.position.x, -3.0f + 2.0f * column, 1e-6f));
            CHECK(within(e.position.y, 0.6f + 0.8f * row, 1e-6f));
            CHECK(within(e.position.z, 0.0f, 1e-6f));
            CHECK(e.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
            const ParticleEmitterComponent& c = e.component;
            CHECK(c.shape == EMITTER_SHAPE_BOX);
            CHECK(c.shapeExtent == glm::vec3(1.0f, 0.4f, 0.2f));
            CHECK(c.velocity == glm::vec3(0.0f, 0.0f, 0.0f));
            CHECK(c.spreadAngle == 0.0f);
            CHECK(c.rate == (big ? 16384.0f : 1024.0f));
            CHECK(c.lifetimeMin == 4.0f);
            CHECK(c.lifetimeMax == 4.0f);
            CHECK(c.gravityScale == 0.0f);
            CHECK(c.drag == 0.0f);
            CHECK(c.sizeStart == 0.0107f);
            CHECK(c.sizeEnd == 0.0107f);
            CHECK(c.restitution == 0.0f);
            CHECK(c.collisionThickness == 0.0f);
            CHECK(c.colorStart == glm::vec4(0.8f, 0.8f, 0.8f, 0.5f));
            CHECK(c.colorEnd == glm::vec4(0.8f, 0.8f, 0.8f, 0.5f));
            CHECK(c.emissiveStrength == 0.0f);
            CHECK(c.speedJitter == 0.0f);
            CHECK(c.sizeJitter == 0.0f);
            CHECK(c.softDistance == 0.0f);
            CHECK(c.seed == 101u + static_cast<u32>(k));
            CHECK(c.flags == EMITTER_FLAG_LIT);
        }
    }
    const std::vector<ParticleRigEmitter> small = TransparencyValidation::costEmitters(false);
    const std::vector<ParticleRigEmitter> large = TransparencyValidation::costEmitters(true);
    REQUIRE(small.size() == 16);
    REQUIRE(large.size() == 16);
    // 16 emitters x rate x lifetime = the pool (read from the table, never typed here).
    CHECK(static_cast<float>(small.size()) * small[0].component.rate * small[0].component.lifetimeMax == 65536.0f);
    CHECK(static_cast<float>(large.size()) * large[0].component.rate * large[0].component.lifetimeMax == 1048576.0f);
    // 4 px at 5 m: the particle diameter over the pixel footprint at 5 m, the radius READ from the table.
    const double metresPerPixel = 2.0 * 5.0 * std::tan(30.0 * kPi / 180.0) / 1080.0;
    const double pixels         = 2.0 * static_cast<double>(small[0].component.sizeStart) / metresPerPixel;
    CHECK(pixels >= 3.99);
    CHECK(pixels <= 4.01);
    for (const ParticleRigEmitter& e : small)
        for (const float sx : {-1.0f, 1.0f})
            for (const float sy : {-1.0f, 1.0f})
                for (const float sz : {-1.0f, 1.0f}) {
                    const glm::vec3 corner = e.position + glm::vec3(sx, sy, sz) * e.component.shapeExtent;
                    const glm::dvec2 p     = project(corner);
                    CHECK(p.x >= 0.0);
                    CHECK(p.x <= 1920.0);
                    CHECK(p.y >= 0.0);
                    CHECK(p.y <= 1080.0);
                    CHECK(static_cast<double>(corner.y) >= 0.2 - 1e-6);
                    CHECK(static_cast<double>(corner.z) >= -0.2 - 1e-6);
                    CHECK(static_cast<double>(corner.z) <= 0.2 + 1e-6);
                }
    struct Rig {
        const char* scenario;
        u32 instances;
        size_t emitters;
        float rate;
    };
    for (const Rig& rig : {Rig{"cost-particles", 4, 16, 1024.0f}, Rig{"cost-particles/n=1048576", 4, 16, 16384.0f}, Rig{"cost-particles/bg=1", 4, 0, 0.0f}}) {
        CAPTURE(rig.scenario);
        CostWorld w;
        TransparencyValidation bench(rig.scenario);
        buildCost(w, bench);
        CHECK(instanceTotal(w) == rig.instances);
        const auto& array = std::as_const(w.ecs).getArray<ParticleEmitterComponent>();
        REQUIRE(array.size() == rig.emitters);
        for (size_t k = 0; k < rig.emitters; ++k) {
            const EntityID e            = array.entities()[k];
            const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
            CHECK(within(t.position.x, -3.0f + 2.0f * static_cast<float>(k % 4), 1e-6f));
            CHECK(within(t.position.y, 0.6f + 0.8f * std::floor(static_cast<float>(k) / 4.0f), 1e-6f));
            CHECK(within(t.position.z, 0.0f, 1e-6f));
            CHECK(array.data()[k].rate == rig.rate);
        }
    }
}

namespace {
// The literal scene lists of tools/f16_costs.py (B3): COMMON, RT_OFF, TEMPORAL.
std::vector<std::string> commonTokens() {
    return {"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on",
            "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64",
            "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom", "--fog", "on", "--post",
            "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256", "--warmup", "384",
            "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync"};
}
std::vector<std::string> rtOffTokens() {
    return {"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
            "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080",
            "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync",
            "--gpu-timing-serial", "--pipeline-sync"};
}
std::vector<std::string> temporalTokens() {
    return {"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
            "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--fog", "off", "--post", "--upscaler", "temporal", "--resolution", "1920x1080",
            "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync",
            "--gpu-timing-serial", "--pipeline-sync"};
}

// A copy of `tokens` whose value after `flag` is replaced.
std::vector<std::string> withValue(std::vector<std::string> tokens, const std::string& flag, const std::string& value) {
    for (size_t i = 0; i + 1 < tokens.size(); ++i)
        if (tokens[i] == flag) {
            tokens[i + 1] = value;
            return tokens;
        }
    REQUIRE_MESSAGE(false, flag);
    return tokens;
}

std::vector<std::string> plus(std::vector<std::string> tokens, const std::vector<std::string>& more) {
    tokens.insert(tokens.end(), more.begin(), more.end());
    return tokens;
}

bool accepted(const std::vector<std::string>& args, std::string& error) {
    LaunchOptions o;
    return parseCostArgs(args, o, error);
}
} // namespace

TEST_CASE("F16 45 C6: the cost commands are accepted by the launcher") {
    std::string error;
    CAPTURE(error);
    const std::vector<std::string> common   = commonTokens();
    const std::vector<std::string> temporal = temporalTokens();
    for (const char* rig : {"cost-quad64", "cost-pane-1", "cost-pane-2", "cost-four-panes", "cost-glass-pane", "cost-particles", "cost-quad64/bg=1",
                            "cost-pane-1/bg=1", "cost-pane-2/bg=1", "cost-four-panes/bg=1", "cost-glass-pane/bg=1", "cost-particles/bg=1",
                            "cost-quad64/env=0", "cost-glass-pane/volume=1", "cost-decals", "cost-decals/bg=1", "cost-decals/tex=1",
                            "cost-decals/attached=1"}) {
        CAPTURE(rig);
        CHECK(accepted(plus(common, {"--material-scenario", rig}), error));
    }
    CHECK(accepted(plus(common, {"--material-scenario", "cost-particles/n=1048576", "--particle-capacity", "1048576"}), error));
    const std::vector<std::string> glassRaster = plus(common, {"--material-scenario", "cost-glass-pane", "--transmission", "raster"});
    CHECK(accepted(glassRaster, error));
    CHECK_FALSE(accepted(plus(glassRaster, {"--transparency", "off"}), error));
    CHECK(error.find("--transmission raster is refused with --transparency off") != std::string::npos);
    CHECK(accepted(plus(common, {"--material-scenario", "cost-glass-pane", "--transparency", "off"}), error));
    CHECK(accepted(plus(rtOffTokens(), {"--material-scenario", "cost-four-panes"}), error));
    CHECK(accepted(plus(temporal, {"--material-scenario", "cost-quad64/env=0"}), error));
    CHECK(accepted(plus(temporal, {"--material-scenario", "cost-quad64/env=0/bg=1"}), error));
    CHECK_FALSE(accepted(plus(temporal, {"--material-scenario", "cost-quad64"}), error));
    CHECK(error.find("requires --lighting-denoise custom") != std::string::npos);
    CHECK_FALSE(accepted(plus(withValue(temporal, "--fog", "on"), {"--material-scenario", "cost-quad64/env=0"}), error));
    CHECK(error.find("standard temporal ABI is RGBA16") != std::string::npos);
    CHECK(accepted(plus(withValue(withValue(common, "--frames", "64"), "--warmup", "0"),
                        {"--material-scenario", "cost-four-panes", "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}),
                   error));
    CHECK(accepted(plus(withValue(withValue(common, "--frames", "8"), "--warmup", "0"),
                        {"--material-scenario", "cost-glass-pane", "--transmission", "raster", "--dump-graph", "/tmp/row5.dot"}),
                   error));
}
