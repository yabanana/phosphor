// F16 ticket 18a (engine side): the ray and light-list rules of blended instances.  Portable doctests (no GPU): the host rules of
// renderer/rt_blend_rules.h, the readback check, the RT proxy, the light list, the four bench rigs, the launcher forms the runner side relies
// on and the source scans of the shader and host edits.  Every literal is typed from the ticket or the brief, never produced by the code
// under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "renderer/gpu_types.h"
#include "renderer/local_light_scene.h"
#include "renderer/rt_blend_rules.h"
#include "renderer/rt_check.h"
#include "renderer/rt_proxy.h"
#include "testbench/chess_fixture.h"
#include "testbench/decal_validation.h"
#include "testbench/glass_receiver_validation.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/terrain_fixture.h"
#include "testbench/transmission_validation.h"
#include "testbench/transmissive_shadow_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/scenario_catalogue.h"

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// ---- helpers copied from tests/test_rt_check.cpp (never include another test file) -----------------------------------------------

std::vector<u8> rgba(std::initializer_list<u8> alpha) {
    std::vector<u8> result;
    for (u8 a : alpha) result.insert(result.end(), {255, 255, 255, a});
    return result;
}
GPUInstance instance(u32 material, float z = 0) {
    GPUInstance i{};
    i.modelMatrix[0] = i.modelMatrix[5] = i.modelMatrix[10] = i.modelMatrix[15] = 1;
    i.modelMatrix[14] = z;
    i.flags = INSTANCE_FLAG_VALID | 3;
    i.generation = material + 1;
    i.materialIndex = material;
    return i;
}
GPURtRay ray(float x = -0.5f, float y = -0.5f) {
    return {x, y, 2, 0, 0, 0, -1, 100, RT_MASK_PRIMARY, RT_PROBE_PRIMARY, 0, 0};
}
struct Scene {
    std::vector<GPUVertex> vertices = std::vector<GPUVertex>(4);
    std::array<u32, 6> indices{0, 1, 2, 0, 2, 3};
    std::array<GPURtMesh, 1> meshes{};
    std::array<GPUInstance, 2> instances{instance(0), instance(1, -1)};
    std::array<GPUMaterial, 2> materials{};
    std::vector<RtCpuTexture> textures;
    RtChecker checker;
    RtReference reference;
    Scene() {
        vertices[0].px = -1; vertices[0].py = -1;
        vertices[1].px = 1; vertices[1].py = -1; vertices[1].u = 1;
        vertices[2].px = 1; vertices[2].py = 1; vertices[2].u = vertices[2].v = 1;
        vertices[3].px = -1; vertices[3].py = 1; vertices[3].v = 1;
        meshes[0].indexCount = 6;
        for (auto& m : materials) { m.baseColor[3] = 1; m.baseColorTex = INVALID_TEXTURE_INDEX; }
        materials[0].alphaCutoff = 0.5;
        materials[0].baseColorTex = 0;
        textures.push_back(rtMakeCpuTexture(rgba({0, 255, 255, 0}), 2, 2, true));
        textures[0].exactMips = true;
        checker.setGeometry(vertices, indices, meshes);
        reference.setGeometry(vertices, indices, meshes);
        refresh();
    }
    void refresh() { reference.setMaterials(materials); reference.setInstances(instances); }
    RtCheckResult check(const GPURtRay& r, const GPURtHit& h) {
        return checker.check(std::span(&r, 1), std::span(&h, 1), instances, materials, textures);
    }
};

} // namespace

// ---- T1 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18a: blendedCastersRequested and transmittedShadowCasters follow the typed table") {
    CHECK_FALSE(transmittedShadowCasters(0u, false, 0u, 0u));
    CHECK(transmittedShadowCasters(MATERIAL_FEATURE_TRANSMISSION, false, 0u, 0u));
    CHECK(transmittedShadowCasters(0u, true, 1u, 0u));
    CHECK(transmittedShadowCasters(0u, true, 0u, 1u));
    CHECK(transmittedShadowCasters(0u, true, 0xFFFFFFFFu, 1u)); // no wrap
    CHECK_FALSE(transmittedShadowCasters(0u, false, 3u, 2u));   // --transparency off: the counts are not consulted
    CHECK_FALSE(transmittedShadowCasters(0u, true, 0u, 0u));
    CHECK_FALSE(transmittedShadowCasters(MATERIAL_FEATURE_CLEARCOAT, true, 0u, 0u));
    const std::array<u32, 4> unions{0u, MATERIAL_FEATURE_CLEARCOAT, MATERIAL_FEATURE_TRANSMISSION, MATERIAL_FEATURES_ALL};
    for (const u32 featureUnion : unions) {
        const bool f15 = (featureUnion & MATERIAL_FEATURE_TRANSMISSION) != 0u; // the F15 predicate, written here
        CHECK(transmittedShadowCasters(featureUnion, false, 7u, 7u) == f15);
        CHECK(transmittedShadowCasters(featureUnion, false, 0u, 0u) == f15);
        CHECK(transmittedShadowCasters(featureUnion, true, 0u, 0u) == f15);
    }
    CHECK(blendedCastersRequested(true, 0u, 2u));
    CHECK_FALSE(blendedCastersRequested(false, 5u, 0u));
    CHECK(blendedCastersRequested(true, 1u, 0u));
    CHECK_FALSE(blendedCastersRequested(true, 0u, 0u));
}

// ---- T2 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18a: rtCorruption and rtTransmittanceFlags follow the typed tables and equal the base expressions elsewhere") {
    CHECK(rtCorruption(0u, false, 0u) == 0u);
    CHECK(rtCorruption(1u, true, 0u) == 1u);
    CHECK(rtCorruption(3u, true, 0u) == 3u);
    CHECK(rtCorruption(2u, false, 0u) == 0u);
    CHECK(rtCorruption(0u, false, 8u) == 4u);
    CHECK(rtCorruption(0u, true, 8u) == 4u);
    CHECK(rtCorruption(1u, true, 8u) == 1u);
    CHECK(rtCorruption(0u, false, 7u) == 0u);
    for (u32 x = 0u; x <= 3u; ++x)
        for (const bool diagnostic : {false, true})
            for (u32 t = 0u; t <= 12u; ++t) {
                if (t == 8u) continue;
                CHECK(rtCorruption(x, diagnostic, t) == (diagnostic ? x : 0u)); // the base expression
            }
    CHECK(rtTransmittanceFlags(true, false, 0u) == 0u);
    CHECK(rtTransmittanceFlags(false, false, 0u) == 1u);
    CHECK(rtTransmittanceFlags(true, true, 0u) == 2u);
    CHECK(rtTransmittanceFlags(true, false, 7u) == 4u);
    CHECK(rtTransmittanceFlags(false, true, 7u) == 7u);
    CHECK(rtTransmittanceFlags(true, false, 8u) == 0u);
    for (u32 t = 0u; t <= 12u; ++t) {
        if (t == 7u) continue;
        for (const bool dedup : {false, true})
            for (const bool inject : {false, true})
                CHECK(rtTransmittanceFlags(dedup, inject, t) == ((dedup ? 0u : 1u) | (inject ? 2u : 0u)));
    }
}

// ---- T3 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18a: the readback check rejects a blended hit for primary and diffuse rays") {
    Scene s;
    s.materials[0].flags = MATERIAL_FLAG_BLEND;
    s.materials[0].alphaCutoff = 0.0f;
    s.materials[0].baseColorTex = INVALID_TEXTURE_INDEX;
    s.materials[0].baseColor[3] = 1.0f; // full coverage
    s.refresh();
    GPURtRay diffuse = ray();
    diffuse.type = RT_PROBE_DIFFUSE;
    diffuse.mask = RT_MASK_INDIRECT;
    const std::array<GPURtRay, 2> rays{ray(), diffuse};
    for (const GPURtRay& r : rays) {
        const GPURtHit behind = s.reference.nearest(r, [](const auto&, const auto& h) { return h.material == 1; }).gpu();
        const GPURtHit front = s.reference.nearest(r, [](const auto&, const auto&) { return true; }).gpu();
        REQUIRE(behind.hit == 1u);
        REQUIRE(front.hit == 1u);
        REQUIRE(front.slot == 0u);
        REQUIRE(behind.slot == 1u);
        CHECK(s.check(r, behind).ok());
        CHECK_FALSE(s.check(r, front).ok());
    }
    // Control: without bit 4 the check sees the cutoff-0 material as an accepted front hit.
    s.materials[0].flags = 0u;
    s.refresh();
    for (const GPURtRay& r : rays) {
        const GPURtHit behind = s.reference.nearest(r, [](const auto&, const auto& h) { return h.material == 1; }).gpu();
        const GPURtHit front = s.reference.nearest(r, [](const auto&, const auto&) { return true; }).gpu();
        CHECK(s.check(r, front).ok());
        CHECK_FALSE(s.check(r, behind).ok());
    }
}

// ---- T4 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18a: the RT proxy protects every mesh user of a blended material") {
    std::array<GPUMaterial, 2> materials{};
    for (auto& m : materials) m.emissiveTex = INVALID_TEXTURE_INDEX;
    materials[0].flags = MATERIAL_FLAG_BLEND;
    std::array<GPUInstance, 2> instances{};
    instances[0].meshIndex = 0;
    instances[0].materialIndex = 0;
    instances[1].meshIndex = 1;
    instances[1].materialIndex = 1;
    CHECK(rtProxyProtectedMeshes(2, instances, materials) == std::vector<u32>{0});
    materials[0].flags = 0u; // control: without bit 4 nothing is protected
    CHECK(rtProxyProtectedMeshes(2, instances, materials).empty());
}

// ---- T5 ---------------------------------------------------------------------------------------------------------------------------

namespace {

// One unit plane (2 triangles) instanced once per call, each with its own material (the entity setup of the bench's floor block).
struct LightRig {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    u32 planeMesh = 0;
    u32 materials = 0;
    LightRig() {
        const MeshData m = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
        planeMesh = scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices);
    }
    void addEmissivePlane(bool blend) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        MeshInstanceComponent mesh;
        mesh.meshHandle = planeMesh;
        mesh.materialIndex = materials++;
        mesh.setVisible(true);
        mesh.setCastsShadows(true);
        mesh.setStatic(true);
        ecs.addComponent(e, MeshInstanceComponent(mesh));
        MaterialComponent material;
        material.emissiveFactor = glm::vec3(2.0f);
        material.blend = blend;
        material.doubleSided = true;
        ecs.addComponent(e, std::move(material));
    }
    size_t lights() {
        store.sync(ecs, scene);
        LocalLightScene l;
        l.rebuild(scene, store, {});
        return l.lights.size();
    }
};

} // namespace

TEST_CASE("F16 18a: a blended emissive mesh is not a sampled light") {
    {
        LightRig rig;
        rig.addEmissivePlane(true);
        CHECK(rig.lights() == 0u);
    }
    {
        LightRig rig; // control: not blended
        rig.addEmissivePlane(false);
        CHECK(rig.lights() == 2u);
    }
    {
        LightRig rig; // control: the --transparency off hold keeps bit 4 away from the GPU record
        rig.store.setBlendGate(false);
        rig.addEmissivePlane(true);
        CHECK(rig.lights() == 2u);
    }
    {
        LightRig rig; // an opaque emissive instance next to the blended one is still sampled
        rig.addEmissivePlane(true);
        rig.addEmissivePlane(false);
        CHECK(rig.lights() == 2u);
    }
}

// ---- T6 ---------------------------------------------------------------------------------------------------------------------------

namespace {

void expectVec(const glm::vec3& v, float x, float y, float z) {
    CHECK(v.x == doctest::Approx(x).epsilon(1e-5));
    CHECK(v.y == doctest::Approx(y).epsilon(1e-5));
    CHECK(v.z == doctest::Approx(z).epsilon(1e-5));
}

void expectPane(const ShadowCaster& c, float x, float alpha, bool checker, float scaleX) {
    CHECK(c.glass.shape == GlassObject::Shape::Pane);
    expectVec(c.glass.center, x, 0.8f, 0.0f);
    expectVec(c.glass.scale, scaleX, 1.0f, 1.2f);
    expectVec(c.glass.baseColor, 1.0f, 1.0f, 1.0f);
    CHECK(c.glass.thickness == 0.0f);
    CHECK(c.glass.doubleSided);
    CHECK(c.blend);
    CHECK_FALSE(c.opaque);
    CHECK(c.alpha == alpha);
    CHECK(c.checker == checker);
    expectVec(c.emissive, 0.0f, 0.0f, 0.0f);
    CHECK(c.rotation.w == 1.0f);
}

void expectBox(const ShadowCaster& c, glm::vec3 centre, glm::vec3 size, glm::vec3 base) {
    CHECK(c.glass.shape == GlassObject::Shape::Cube);
    CHECK(c.opaque);
    CHECK_FALSE(c.blend);
    expectVec(c.glass.center, centre.x, centre.y, centre.z);
    expectVec(c.glass.scale, size.x, size.y, size.z);
    expectVec(c.opaqueBase, base.x, base.y, base.z);
}

} // namespace

TEST_CASE("F16 18a: the four blended-instance rigs exist as valid scenarios outside scenarios()") {
    using Bench = TransmissiveShadowValidation;
    REQUIRE(Bench::blendedScenarios().size() == 4u);
    const std::array<std::string_view, 4> names{"coverage-shadow-panes-sun", "coverage-shadow-opaque-twin", "blend-ghost", "blend-ghost-none"};
    for (size_t i = 0; i < names.size(); ++i) {
        CHECK(Bench::blendedScenarios()[i] == names[i]);
        CHECK(Bench::validScenario(names[i]));
        for (const auto& listed : Bench::scenarios()) CHECK(listed != names[i]);
        for (const auto& listed : Bench::indirectScenarios()) CHECK(listed != names[i]);
    }
    CHECK(Bench::scenarios().size() == 5u);
    for (const auto name : names) {
        CHECK_FALSE(TerrainFixture::validScenario(name));
        CHECK_FALSE(ChessFixture::validScenario(name));
        CHECK_FALSE(TransmissionValidation::validScenario(name));
        CHECK_FALSE(TransparencyValidation::validScenario(name));
        CHECK_FALSE(ParticleValidation::validScenario(name));
        CHECK_FALSE(DecalValidation::validScenario(name));
        CHECK_FALSE(GlassReceiverValidation::validScenario(name));
        CHECK_FALSE(MaterialValidation::validScenario(name));
        CHECK(materialScenario(name).environment == 0.0f);
    }

    // The room: floor, ceiling, back, left, right.
    const std::vector<ShadowCaster> room = Bench::roomCasters();
    REQUIRE(room.size() == 5u);
    expectBox(room[0], {0.0f, -0.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f});
    expectBox(room[1], {0.0f, 3.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f});
    expectBox(room[2], {0.0f, 1.5f, -2.05f}, {4.2f, 3.0f, 0.1f}, {0.7f, 0.7f, 0.7f});
    expectBox(room[3], {-2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.8f, 0.1f, 0.1f});
    expectBox(room[4], {2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.1f, 0.8f, 0.1f});

    // Derivations (double precision): towardSun(20) = (0, cos 20, -sin 20) = (0, 0.9396926, -0.3420201); normalize(0, 0.35, 0.94) has length
    // sqrt(1.0061) = 1.0030454, so (0, 0.3489374, 0.9371461).  Cameras: target + distance * (0, sin e, cos e): coverage (0, 0.4 + 6 sin 35,
    // 6 cos 35) = (0, 3.8414586, 4.9149123); ghost (0, 1.2 + 4 sin 6, 4 cos 6) = (0, 1.6181139, 3.9780876).
    const ShadowScenarioSpec& panes = Bench::spec("coverage-shadow-panes-sun");
    REQUIRE(panes.casters.size() == 5u);
    expectPane(panes.casters[0], -3.2f, 0.25f, false, 1.2f);
    expectPane(panes.casters[1], -1.6f, 0.5f, false, 1.2f);
    expectPane(panes.casters[2], 0.0f, 0.75f, false, 1.2f);
    expectPane(panes.casters[3], 1.6f, 1.0f, false, 1.2f);
    expectPane(panes.casters[4], 3.2f, 1.0f, true, -1.2f);
    CHECK(panes.sun);
    CHECK(panes.sunIrradiance == 3.0f);
    expectVec(panes.towardSun, 0.0f, 0.9396926f, -0.3420201f);
    CHECK(panes.floorPlane);
    CHECK(panes.floorRoughness == 1.0f);
    expectVec(panes.floorBase, 0.8f, 0.8f, 0.8f);
    {
        const Bench bench("coverage-shadow-panes-sun");
        const CameraSetup camera = bench.getDefaultCamera();
        expectVec(camera.position, 0.0f, 3.8414586f, 4.9149123f);
        CHECK(camera.target == glm::vec3(0.0f, 0.4f, 0.0f));
    }

    const ShadowScenarioSpec& twin = Bench::spec("coverage-shadow-opaque-twin");
    REQUIRE(twin.casters.size() == 5u);
    for (const size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{4}}) CHECK(twin.casters[i].blend);
    const ShadowCaster& opaquePane = twin.casters[3];
    CHECK_FALSE(opaquePane.blend);
    CHECK(opaquePane.opaque);
    CHECK(opaquePane.glass.doubleSided);
    expectVec(opaquePane.opaqueBase, 1.0f, 1.0f, 1.0f);
    expectVec(opaquePane.glass.center, 1.6f, 0.8f, 0.0f);
    expectVec(opaquePane.glass.scale, 1.2f, 1.0f, 1.2f);
    expectVec(twin.towardSun, 0.0f, 0.9396926f, -0.3420201f);

    const ShadowScenarioSpec& ghost = Bench::spec("blend-ghost");
    const ShadowScenarioSpec& none = Bench::spec("blend-ghost-none");
    REQUIRE(ghost.casters.size() == 7u);
    REQUIRE(none.casters.size() == 6u);
    CHECK_FALSE(ghost.floorPlane);
    CHECK_FALSE(none.floorPlane);
    for (size_t i = 0; i < 5u; ++i) expectBox(ghost.casters[i], room[i].glass.center, room[i].glass.scale, room[i].opaqueBase);
    const ShadowCaster& sphere = ghost.casters[5];
    CHECK(sphere.glass.shape == GlassObject::Shape::Sphere);
    CHECK(sphere.opaque);
    expectVec(sphere.glass.center, 0.8f, 0.5f, 0.0f);
    expectVec(sphere.glass.scale, 1.25f, 1.25f, 1.25f);
    const ShadowCaster& pane = ghost.casters.back();
    CHECK(pane.blend);
    CHECK(pane.alpha == 0.0f);
    CHECK(pane.glass.shape == GlassObject::Shape::Pane);
    expectVec(pane.glass.center, 0.0f, 1.5f, 0.5f);
    expectVec(pane.glass.scale, 2.0f, 1.0f, 2.0f);
    expectVec(pane.glass.baseColor, 0.8f, 0.8f, 0.8f);
    expectVec(pane.emissive, 2.0f, 2.0f, 2.0f);
    CHECK(pane.glass.doubleSided);
    CHECK(pane.rotation.w == doctest::Approx(0.70710678f).epsilon(1e-5));
    CHECK(pane.rotation.x == doctest::Approx(0.70710678f).epsilon(1e-5));
    CHECK(pane.rotation.y == doctest::Approx(0.0f).epsilon(1e-5));
    CHECK(pane.rotation.z == doctest::Approx(0.0f).epsilon(1e-5));
    CHECK(ghost.sun);
    CHECK(ghost.sunIrradiance == 3.0f);
    expectVec(ghost.towardSun, 0.0f, 0.3489374f, 0.9371461f);
    for (size_t i = 0; i < none.casters.size(); ++i) {
        CHECK(none.casters[i].glass.shape == ghost.casters[i].glass.shape);
        CHECK(none.casters[i].glass.center == ghost.casters[i].glass.center);
        CHECK(none.casters[i].glass.scale == ghost.casters[i].glass.scale);
        CHECK(none.casters[i].opaque == ghost.casters[i].opaque);
        CHECK(none.casters[i].blend == ghost.casters[i].blend);
        CHECK(none.casters[i].opaqueBase == ghost.casters[i].opaqueBase);
    }
    CHECK(none.towardSun == ghost.towardSun);
    {
        const Bench bench("blend-ghost");
        const CameraSetup camera = bench.getDefaultCamera();
        expectVec(camera.position, 0.0f, 1.6181139f, 3.9780876f);
        CHECK(camera.target == glm::vec3(0.0f, 1.2f, 0.0f));
    }
}

// ---- T7 ---------------------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene and synced into a store, as the engine does.
struct BenchRig {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransmissiveShadowValidation bench;
    explicit BenchRig(const std::string& name, bool gateOpen = true) : bench(name) {
        store.setBlendGate(gateOpen);
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
    }
    [[nodiscard]] std::vector<u32> validSlots() const {
        std::vector<u32> slots;
        const auto instances = store.instances();
        for (u32 i = 0; i < instances.size(); ++i)
            if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) slots.push_back(i);
        return slots;
    }
    [[nodiscard]] size_t lights() const {
        LocalLightScene l;
        l.rebuild(scene, store, {});
        return l.lights.size();
    }
};

} // namespace

TEST_CASE("F16 18a: the rigs build through the real store with the typed counts, checker and slot layout") {
    struct Row {
        const char* name;
        u32 instances, blended;
    };
    const std::array<Row, 4> rows{Row{"coverage-shadow-panes-sun", 6u, 5u}, Row{"coverage-shadow-opaque-twin", 6u, 4u}, Row{"blend-ghost", 7u, 1u},
                                  Row{"blend-ghost-none", 6u, 0u}};
    for (const Row& row : rows) {
        const BenchRig rig(row.name);
        CAPTURE(row.name);
        CHECK(rig.store.instanceCount() == row.instances);
        CHECK(rig.validSlots().size() == row.instances);
        CHECK(rig.store.blendedInstanceCount() == row.blended);
    }

    // The checker upload (the only 64 x 64 upload) and the mirrored pane.
    {
        const BenchRig rig("coverage-shadow-panes-sun");
        const test::NullTextureManager::Upload* checker = nullptr;
        size_t count = 0;
        for (const auto& upload : rig.textures.uploads)
            if (upload.width == 64u && upload.height == 64u) {
                checker = &upload;
                ++count;
            }
        REQUIRE(count == 1u);
        REQUIRE(checker != nullptr);
        CHECK_FALSE(checker->sRGB);
        const auto texel = [&](u32 x, u32 y, u32 channel) { return checker->rgba[(static_cast<size_t>(y) * 64u + x) * 4u + channel]; };
        CHECK(texel(0, 0, 3) == 51);
        CHECK(texel(8, 0, 3) == 204);
        CHECK(texel(0, 8, 3) == 204);
        CHECK(texel(8, 8, 3) == 51);
        CHECK(texel(0, 0, 0) == 255);
        CHECK(texel(8, 0, 1) == 255);
        CHECK(texel(0, 8, 2) == 255);
        u32 mirrored = 0;
        for (const u32 slot : rig.validSlots()) {
            const GPUInstance& i = rig.store.instances()[slot];
            if ((i.flags & INSTANCE_FLAG_MIRRORED) == 0u) continue;
            ++mirrored;
            CHECK(rig.store.materials()[i.materialIndex].baseColorTex != INVALID_TEXTURE_INDEX); // the checker pane
        }
        CHECK(mirrored == 1u);
    }

    const BenchRig ghost("blend-ghost");
    const BenchRig none("blend-ghost-none");
    const std::vector<u32> ghostSlots = ghost.validSlots(), noneSlots = none.validSlots();
    REQUIRE(ghostSlots.size() == 7u);
    REQUIRE(noneSlots.size() == 6u);
    CHECK(ghost.store.slotCapacity() == 192u);
    CHECK(none.store.slotCapacity() == 128u);
    // The pane: the highest valid slot, in the third bucket region, with the typed material and matrix.
    const u32 paneSlot = ghostSlots.back();
    CHECK(paneSlot >= 128u);
    for (size_t k = 0; k + 1 < ghostSlots.size(); ++k) CHECK(ghostSlots[k] < 128u);
    {
        const GPUInstance& pane = ghost.store.instances()[paneSlot];
        const GPUMaterial& material = ghost.store.materials()[pane.materialIndex];
        CHECK((material.flags & MATERIAL_FLAG_BLEND) != 0u);
        CHECK((material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
        CHECK(material.emissive[0] == 2.0f);
        CHECK(material.emissive[1] == 2.0f);
        CHECK(material.emissive[2] == 2.0f);
        CHECK(material.baseColor[3] == 0.0f);
        // (0, 1, 0, 0) -> (0, 0, 1, 0): the second column of the column-major matrix.
        CHECK(pane.modelMatrix[4] == doctest::Approx(0.0f).epsilon(1e-5));
        CHECK(pane.modelMatrix[5] == doctest::Approx(0.0f).epsilon(1e-5));
        CHECK(pane.modelMatrix[6] == doctest::Approx(1.0f).epsilon(1e-5));
        CHECK(pane.modelMatrix[7] == doctest::Approx(0.0f).epsilon(1e-5));
        CHECK((pane.flags & INSTANCE_FLAG_MIRRORED) == 0u);
    }
    // Every slot of blend-ghost-none is byte-equal in blend-ghost, and so is the material each references.
    for (const u32 slot : noneSlots) {
        CAPTURE(slot);
        const GPUInstance& a = none.store.instances()[slot];
        const GPUInstance& b = ghost.store.instances()[slot];
        CHECK(std::memcmp(&a, &b, sizeof(GPUInstance)) == 0);
        REQUIRE(a.materialIndex == b.materialIndex);
        CHECK(std::memcmp(&none.store.materials()[a.materialIndex], &ghost.store.materials()[b.materialIndex], sizeof(GPUMaterial)) == 0);
    }
    // The buckets: the pane's is last (cull class None, plane mesh).
    const auto noneBuckets = none.store.gpuBuckets();
    const auto ghostBuckets = ghost.store.gpuBuckets();
    REQUIRE(ghostBuckets.size() == noneBuckets.size() + 1u);
    CHECK(std::memcmp(noneBuckets.data(), ghostBuckets.data(), noneBuckets.size() * sizeof(GPUDrawBucket)) == 0);
    // The light list: the blended emissive pane is not a light; with the gate closed before the build it is (the base's list of the rig).
    CHECK(ghost.lights() == 0u);
    CHECK(none.lights() == 0u);
    const BenchRig held("blend-ghost", false);
    CHECK(held.lights() == 2u);
}

// ---- T8 ---------------------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

using Args = std::vector<std::string>;

void append(Args& a, const Args& more) { a.insert(a.end(), more.begin(), more.end()); }

// Appends the extras; an option already present has its value replaced (a flag without a value is appended once).
void apply(Args& a, const Args& extra) {
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2u : 1u;
    }
}

Args coverageCommand(const std::string& scenario, const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
              "--rt", "on", "--shadows", "rt", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off",
              "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
              "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
    apply(a, extra);
    return a;
}

Args ghostCommand(const std::string& scenario, char mode, const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
              "--resolution", "1280x720", "--frames", "64", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
              "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
    if (mode == 'A')
        append(a, {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "rt",
                   "--ao", "rtao", "--lighting-denoise", "custom", "--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off"});
    else if (mode == 'B')
        append(a, {"--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "cache", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise",
                   "custom"});
    else
        append(a, {"--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "restir", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise",
                   "custom"});
    apply(a, extra);
    return a;
}

bool accepted(const Args& command, std::string& error) {
    LaunchOptions o;
    return parseArgs(command, o, error);
}

void expectAccepted(const Args& command, const std::string& label) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

void expectRefused(const Args& command, const std::string& label, const std::string& fragment) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CHECK_FALSE(ok);
    CHECK(error.find(fragment) != std::string::npos);
}

} // namespace

TEST_CASE("F16 18a: the launcher accepts every command of the runner side and refuses the declared ones") {
    for (const char* scenario : {"coverage-shadow-panes-sun", "coverage-shadow-opaque-twin"}) {
        expectAccepted(coverageCommand(scenario, {}), "coverage plain");
        expectAccepted(coverageCommand(scenario, {"--debug-rt", "1", "--frames", "16"}), "coverage debug-rt");
        for (const char* probe : {"primary", "shadow", "ao", "diffuse"})
            expectAccepted(coverageCommand(scenario, {"--debug-rt", "1", "--rt-probe", probe, "--frames", "16"}), probe);
    }
    expectAccepted(coverageCommand("coverage-shadow-panes-sun", {"--debug-transparency-corrupt", "caster-opaque"}), "caster-opaque");
    for (const char* corrupt : {"transform", "mask", "blas"})
        expectAccepted(coverageCommand("coverage-shadow-panes-sun", {"--debug-rt", "1", "--frames", "16", "--debug-rt-corrupt", corrupt}), corrupt);
    expectAccepted(coverageCommand("coverage-shadow-panes-sun", {"--shadows", "off"}), "twin control shadows off");
    expectAccepted(coverageCommand("coverage-shadow-opaque-twin", {"--shadows", "off"}), "twin shadows off");

    for (const char* scenario : {"blend-ghost", "blend-ghost-none"}) {
        for (const char mode : {'A', 'B', 'C'}) {
            expectAccepted(ghostCommand(scenario, mode, {}), "ghost mode");
            expectAccepted(ghostCommand(scenario, mode, {"--debug-transparency-corrupt", "tlas-opaque"}), "ghost tlas-opaque");
            expectAccepted(ghostCommand(scenario, mode, {"--debug-async-compute"}), "ghost async");
        }
        expectAccepted(ghostCommand(scenario, 'A', {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}), "ghost forced overflow");
        expectAccepted(ghostCommand(scenario, 'A', {"--force-family", "apple9"}), "ghost apple9");
        expectAccepted(ghostCommand(scenario, 'A', {"--debug-graph-transients"}), "ghost transients");
        expectAccepted(ghostCommand(scenario, 'A', {"--debug-rt", "1"}), "ghost debug-rt");
    }

    // Refusals: each differs from an accepted command by the named options only.
    expectRefused(ghostCommand("blend-ghost", 'C', {"--force-family", "apple9"}), "mode C apple9", "ReSTIR GI requires the full T2 preset");
    expectRefused(coverageCommand("coverage-shadow-panes-sun", {"--rt", "off", "--shadows", "csm", "--debug-transparency-corrupt", "tlas-opaque"}),
                  "tlas-opaque without rt", "requires --rt on");
    expectAccepted(coverageCommand("coverage-shadow-panes-sun", {"--rt", "off", "--shadows", "csm"}), "rt off csm without the control");
    expectRefused(coverageCommand("coverage-shadow-panes-sun", {"--shadows", "off", "--debug-transparency-corrupt", "caster-opaque"}),
                  "caster-opaque without shadows", "requires --shadows rt|csm");
}

// ---- T9 source scans --------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.replace(at, from.size(), to);
    return out;
}

std::string stripLineComments(const std::string& text) {
    std::string out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(start, end - start);
        const size_t comment = line.find("//");
        if (comment != std::string::npos) line.erase(comment);
        out += line;
        out += '\n';
        start = end + 1;
    }
    return out;
}

// From the first occurrence of `signature` to the next closing brace at column 0 (the whole function text); empty when absent.
std::string functionText(const std::string& text, const std::string& signature) {
    const size_t at = text.find(signature);
    if (at == std::string::npos) return {};
    const size_t close = text.find("\n}\n", at);
    if (close == std::string::npos) return {};
    return text.substr(at, close + 3 - at);
}

std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

std::string lineContaining(const std::string& text, const std::string& marker) {
    const size_t at = text.find(marker);
    if (at == std::string::npos) return {};
    const size_t begin = text.rfind('\n', at);
    const size_t end = text.find('\n', at);
    return text.substr(begin == std::string::npos ? 0 : begin + 1, (end == std::string::npos ? text.size() : end) - (begin == std::string::npos ? 0 : begin + 1));
}

// The rule scan of shaders/rt_intersections.metal (T9 e).
bool intersectionRulesHold(const std::string& raw) {
    const std::string text = stripLineComments(raw);
    if (countOf(raw, "// 18A-BRANCH") != 2u) return false;
    const std::string generic = functionText(text, "bool rt_alpha_generic(");
    const std::string lite = functionText(text, "bool rt_alpha_lite(");
    const std::string blend = functionText(text, "inline bool rtBlendHit(");
    if (generic.empty() || lite.empty() || blend.empty()) return false;
    // The marked lines: one statement each, on a single line.
    bool genericMarked = false, liteMarked = false;
    size_t at = raw.find("// 18A-BRANCH");
    while (at != std::string::npos) {
        const size_t lineBreak = raw.rfind('\n', at);
        const size_t begin = lineBreak == std::string::npos ? 0u : lineBreak + 1u;
        const std::string marked = raw.substr(begin, raw.find('\n', at) - begin);
        if (marked.find("MATERIAL_FLAG_BLEND") != std::string::npos && marked.find("return rtBlendHit(") != std::string::npos) genericMarked = true;
        if (marked.find("MATERIAL_FLAG_BLEND") != std::string::npos && marked.find("return (params.transmittanceFlags") != std::string::npos) liteMarked = true;
        at = raw.find("// 18A-BRANCH", at + 1);
    }
    if (!genericMarked || !liteMarked) return false;
    if (countOf(generic, "rtBlendHit(") != 1u) return false;
    const size_t call = generic.find("rtBlendHit(");
    const size_t transmissive = generic.find("const bool transmissive");
    if (transmissive == std::string::npos || call > transmissive) return false;
    if (countOf(lite, "MATERIAL_FLAG_BLEND") != 1u) return false;
    const size_t liteTest = lite.find("MATERIAL_FLAG_BLEND");
    const size_t liteCutoff = lite.find("if (m.alphaCutoff <= 0.0f)");
    if (liteCutoff == std::string::npos || liteTest > liteCutoff) return false;
    if (blend.find("opaqueAlphaTests") != std::string::npos) return false;
    if (countOf(text, "rtCoverageAlpha(") != 2u || countOf(blend, "rtCoverageAlpha(") != 1u) return false;
    if (countOf(text, "rtBlendSeen(") != 2u || countOf(blend, "rtBlendSeen(") != 1u) return false;
    if (blend.find("rtAlphaMaskedTest(") != std::string::npos || blend.find("rtAccumulateTransmittance(") != std::string::npos) return false;
    if (countOf(raw, "seen |= all(payload.listed[i]") != 2u) return false;
    return countOf(raw, "if (seen && (transmittanceFlags & RT_TRANSMITTANCE_NO_DEDUP) == 0u) return;") == 1u;
}

// The drift scan (T9 f): the cut-out test's body, each cutoff comparison removed, equals the coverage copy line for line.
bool coverageCopyInStep(const std::string& raw) {
    const std::string masked = functionText(raw, "inline bool rtAlphaMaskedTest(");
    const std::string coverage = functionText(raw, "inline float rtCoverageAlpha(");
    if (masked.empty() || coverage.empty()) return false;
    const std::string primitiveLine = "    if (primitive >= mesh.indexCount / 3u) return false;\n";
    const size_t from = masked.find(primitiveLine);
    const std::string signatureEnd = "GPUVertexColorPtr vertexColors) {\n";
    const size_t copyFrom = coverage.find(signatureEnd);
    if (from == std::string::npos || copyFrom == std::string::npos) return false;
    std::string body = masked.substr(from + primitiveLine.size());
    if (countOf(body, " >= m.alphaCutoff") != 3u) return false;
    std::string stripped;
    const std::string cut = " >= m.alphaCutoff";
    for (size_t at = 0; at < body.size();) {
        if (body.compare(at, cut.size(), cut) == 0) at += cut.size();
        else stripped += body[at++];
    }
    const std::vector<std::string> a = linesOf(stripped), b = linesOf(coverage.substr(copyFrom + signatureEnd.size()));
    return a.size() > 30u && a == b;
}

} // namespace

TEST_CASE("F16 18a: the blended-hit rules sit in the intersection functions as prescribed") {
    const std::string raw = readSource("shaders/rt_intersections.metal");
    REQUIRE_FALSE(raw.empty());
    CHECK(intersectionRulesHold(raw));
    // Canary: the generic call moved after the glass test.
    {
        const std::string line = lineContaining(raw, "return rtBlendHit(");
        REQUIRE_FALSE(line.empty());
        std::string moved = replaceOnce(raw, line + "\n", "");
        moved = replaceOnce(moved, "    if (m.alphaCutoff <= 0.0f) {\n        if (transmissive && payload.type", line + "\n    if (m.alphaCutoff <= 0.0f) {\n        if (transmissive && payload.type");
        CHECK_FALSE(intersectionRulesHold(moved));
    }
    // Canary: rtBlendHit counts an opaque alpha test.
    CHECK_FALSE(intersectionRulesHold(replaceOnce(raw, "    payload.lnTransmittance[0] += ln;", "    ++payload.opaqueAlphaTests; payload.lnTransmittance[0] += ln;")));
    // Canary: the generic branch split over two lines, the marker on the second only (the earlier draft's form).
    CHECK_FALSE(intersectionRulesHold(replaceOnce(raw, "if ((m.flags & MATERIAL_FLAG_BLEND) != 0u) return rtBlendHit(", "if ((m.flags & MATERIAL_FLAG_BLEND) != 0u)\n        return rtBlendHit(")));
    // Canary: rtAccumulateTransmittance calls rtBlendSeen.
    CHECK_FALSE(intersectionRulesHold(replaceOnce(raw, "const device GPUMaterialExtRecord* extensions, uint transmittanceFlags) {\n",
                                                  "const device GPUMaterialExtRecord* extensions, uint transmittanceFlags) {\n    (void)rtBlendSeen(primitive, slot, payload, transmittanceFlags);\n")));
}

TEST_CASE("F16 18a: the coverage copy stays in step with the cut-out test") {
    const std::string raw = readSource("shaders/rt_intersections.metal");
    REQUIRE_FALSE(raw.empty());
    CHECK(coverageCopyInStep(raw));
    CHECK_FALSE(coverageCopyInStep(replaceOnce(raw, "return m.baseColor[3] * colorAlpha;", "return m.baseColor[3];")));
    CHECK_FALSE(coverageCopyInStep(replaceOnce(raw,
        "    const float alpha = m.baseColor[3] * float(half(texture.sample(kRtAlphaSampler, uv, level(lod)).a)) * colorAlpha;\n    return alpha;\n}",
        "    return m.baseColor[3] * float(half(texture.sample(kRtAlphaSampler, uv, level(lod)).a)) * colorAlpha;\n}")));
}

namespace {

bool sunServingHolds(const std::string& text) {
    const std::string call = "transmittedShadowCasters(store.featureUnion(),effective,blended,held)";
    const std::string state = "coverageSun=!blendedCastersRequested(effective,blended,held)||sunServed!=kernels[Sun];";
    const std::string prepare = "sunConsumer->prepare(f.slot,sunServed);";
    if (countOf(text, call) != 1u || countOf(text, state) != 1u) return false;
    const size_t callAt = text.find(call), stateAt = text.find(state), prepareAt = text.find(prepare, callAt);
    const size_t open = text.rfind("if(sunConsumer){", callAt);
    return open != std::string::npos && prepareAt != std::string::npos && open < callAt && callAt < prepareAt && open < stateAt && stateAt < prepareAt;
}

bool glassWalkHolds(const std::string& text) {
    // F16.46 (WP UNION): prepareFrame's choice; unionPipelinesReady's request of the glass walk for a held delta's target union runs the
    // portable body (renderer/union_owner_readiness.h since review round 1, T3: checked by the caller).
    return countOf(text, "transmittedShadowCasters(") == 1u &&
           text.find("const bool glass = (store.featureUnion() & MATERIAL_FEATURE_TRANSMISSION) != 0u;") == std::string::npos;
}

bool rtParamsHold(const std::string& text) {
    return countOf(text, "rtCorruption(") == 1u && countOf(text, "rtTransmittanceFlags(") == 1u &&
           text.find("diagnostic ? static_cast<u32>(options.debugRtCorrupt) : RT_CORRUPT_NONE") == std::string::npos;
}

bool glassInitHolds(const std::string& text) {
    const std::string call = "setTransparencyEffective(options_.visibility && options_.transparency)";
    if (countOf(text, call) != 1u) return false;
    const std::string init = functionText(text, "void Engine::initF16Glass() {");
    return !init.empty() && countOf(init, call) == 1u;
}

} // namespace

TEST_CASE("F16 18a: the host serving of blended casters sits where the brief puts it") {
    const std::string shadows = readSource("src/platform/metal/shadow_passes.cpp");
    REQUIRE_FALSE(shadows.empty());
    CHECK(sunServingHolds(shadows));
    // Canary: the base block.
    CHECK_FALSE(sunServingHolds(replaceOnce(shadows, "transmittedShadowCasters(store.featureUnion(),effective,blended,held)", "(store.featureUnion()&MATERIAL_FLAG_BLEND)!=0u")));

    const std::string visibility = readSource("src/platform/metal/visibility_renderer.cpp");
    REQUIRE_FALSE(visibility.empty());
    CHECK(glassWalkHolds(visibility));
    const std::string owners = readSource("src/renderer/union_owner_readiness.h"); // review round 1 (T3): the union body's glass walk
    CHECK(countOf(owners, "if (walkPossible && transmittedShadowCasters(lobes, in.transparencyEffective, in.blendedInstances,") == 1u);
    CHECK(countOf(visibility, "in.heldBlendInstances    = transparencyEffective_ ? store.heldBlendInstanceCount() : 0u;") == 1u);
    {
        // Canary: the base line instead of the call.
        const size_t at = visibility.find("const bool glass = transmittedShadowCasters(");
        REQUIRE(at != std::string::npos);
        const size_t end = visibility.find("heldBlendInstanceCount() : 0u);", at);
        REQUIRE(end != std::string::npos);
        std::string base = visibility;
        base.replace(at, end + std::string("heldBlendInstanceCount() : 0u);").size() - at, "const bool glass = (store.featureUnion() & MATERIAL_FEATURE_TRANSMISSION) != 0u;");
        CHECK_FALSE(glassWalkHolds(base));
    }

    const std::string acceleration = readSource("src/platform/metal/acceleration_structures.cpp");
    REQUIRE_FALSE(acceleration.empty());
    CHECK(rtParamsHold(acceleration));
    CHECK_FALSE(rtParamsHold(replaceOnce(acceleration, "rtCorruption(static_cast<u32>(options.debugRtCorrupt), diagnostic, options.debugTransparencyCorrupt)",
                                         "diagnostic ? static_cast<u32>(options.debugRtCorrupt) : RT_CORRUPT_NONE")));

    const std::string glass = readSource("src/app/engine_f16_glass.cpp");
    REQUIRE_FALSE(glass.empty());
    CHECK(glassInitHolds(glass));
    {
        // Canary: the call placed in prepareF16Glass.
        const std::string line = lineContaining(glass, "setTransparencyEffective(");
        REQUIRE_FALSE(line.empty());
        std::string moved = replaceOnce(glass, line + "\n", "");
        moved = replaceOnce(moved, "void Engine::prepareF16Glass(u32 renderWidth, u32 renderHeight) {\n",
                            "void Engine::prepareF16Glass(u32 renderWidth, u32 renderHeight) {\n" + line + "\n");
        CHECK_FALSE(glassInitHolds(moved));
    }
}
