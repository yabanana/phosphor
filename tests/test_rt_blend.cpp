// F16 ticket 18a (engine side): the ray and light-list rules of blended instances.  Portable doctests (no GPU): the host rules of
// renderer/rt_blend_rules.h, the readback check, the RT proxy, the light list, the four bench rigs, the launcher forms the runner side relies
// on and the source scans of the shader and host edits.  Every literal is typed from the ticket or the brief, never produced by the code
// under test.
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

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cstddef>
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
        ecs.addComponent(e, std::move(transform));
        MeshInstanceComponent mesh;
        mesh.meshHandle = planeMesh;
        mesh.materialIndex = materials++;
        mesh.setVisible(true);
        mesh.setCastsShadows(true);
        mesh.setStatic(true);
        ecs.addComponent(e, std::move(mesh));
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
        CHECK(MaterialValidation::environmentRadiance(name) == 0.0f);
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
