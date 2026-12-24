#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/scene_extract.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <cstring>

using namespace phosphor;

namespace {

EntityID addInstance(ECS& ecs, MeshHandle mesh, u32 materialIndex, bool withMaterial, bool visible = true) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{});
    MeshInstanceComponent mi{};
    mi.meshHandle = mesh;
    mi.materialIndex = materialIndex;
    mi.setVisible(visible);
    ecs.addComponent(e, std::move(mi));
    if (withMaterial) {
        MaterialComponent mc{};
        mc.roughnessFactor = 0.25f + 0.01f * static_cast<float>(e);
        ecs.addComponent(e, std::move(mc));
    }
    return e;
}

} // namespace

TEST_CASE("per-entity materials are appended after the library") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshHandle mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    GPUMaterial lib{};
    lib.roughness = 0.9f;
    scene.addMaterial(lib); // library index 0

    ECS ecs;
    addInstance(ecs, mesh, 0, /*withMaterial*/ false);
    addInstance(ecs, mesh, 0, /*withMaterial*/ true);

    FrameScene frame;
    extractFrameScene(ecs, scene, frame);

    REQUIRE(frame.instances.size() == 2);
    REQUIRE(frame.materials.size() == 2);
    CHECK(frame.materials[0].roughness == doctest::Approx(0.9f));
    CHECK(frame.instances[0].materialIndex == 0);
    CHECK(frame.instances[1].materialIndex == 1);
}

TEST_CASE("invisible instances, unknown meshes and bad material indices are handled") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshHandle mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);

    ECS ecs;
    addInstance(ecs, mesh, 0, false, /*visible*/ false);
    addInstance(ecs, mesh + 7, 0, true);  // unknown mesh
    addInstance(ecs, mesh, 42, false);    // no library material 42

    FrameScene frame;
    extractFrameScene(ecs, scene, frame);

    REQUIRE(frame.instances.size() == 1);
    REQUIRE(!frame.materials.empty());
    CHECK(frame.instances[0].materialIndex < frame.materials.size());
}

TEST_CASE("instances are sorted by mesh and grouped into batches") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
    const MeshHandle a = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    const MeshHandle b = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);

    ECS ecs;
    addInstance(ecs, b, 0, true);
    addInstance(ecs, a, 0, true);
    addInstance(ecs, b, 0, true);
    addInstance(ecs, a, 0, true);
    addInstance(ecs, b, 0, true);

    FrameScene frame;
    extractFrameScene(ecs, scene, frame);

    REQUIRE(frame.batches.size() == 2);
    CHECK(frame.batches[0].meshIndex == a);
    CHECK(frame.batches[0].firstInstance == 0);
    CHECK(frame.batches[0].instanceCount == 2);
    CHECK(frame.batches[1].meshIndex == b);
    CHECK(frame.batches[1].firstInstance == 2);
    CHECK(frame.batches[1].instanceCount == 3);
    for (const DrawBatch& batch : frame.batches) {
        for (u32 i = batch.firstInstance; i < batch.firstInstance + batch.instanceCount; ++i) {
            CHECK(frame.instances[i].meshIndex == batch.meshIndex);
        }
    }
}

TEST_CASE("lights take position and forward direction from their transform") {
    GpuScene scene;
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{.position = glm::vec3(1.0f, 2.0f, 3.0f)}.matrix()});
    LightComponent lc{};
    lc.type = LightType::Point;
    lc.intensity = 5.0f;
    ecs.addComponent(e, std::move(lc));

    FrameScene frame;
    extractFrameScene(ecs, scene, frame);

    REQUIRE(frame.lights.size() == 1);
    CHECK(frame.lights[0].type == LIGHT_POINT);
    CHECK(frame.lights[0].position[1] == doctest::Approx(2.0f));
    CHECK(frame.lights[0].direction[2] == doctest::Approx(-1.0f));
    CHECK(frame.lights[0].intensity == doctest::Approx(5.0f));
}

TEST_CASE("instances with a negative-determinant transform are flagged as mirrored") {
    GpuScene scene;
    const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
    const MeshHandle mesh = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);

    ECS ecs;
    addInstance(ecs, mesh, 0, false);
    const EntityID mirrored = addInstance(ecs, mesh, 0, false);
    auto& xf = ecs.getComponent<TransformComponent>(mirrored);
    xf.worldMatrix = Trs{.scale = {1.0f, -1.0f, 1.0f}}.matrix(); // e.g. a ceiling made from a floor plane

    FrameScene fs;
    extractFrameScene(ecs, scene, fs);
    REQUIRE(fs.instances.size() == 2);
    u32 mirroredCount = 0;
    for (const GPUInstance& gi : fs.instances) {
        CHECK((gi.flags & 1u) != 0); // component flags (visible) are preserved
        if (gi.flags & INSTANCE_FLAG_MIRRORED) ++mirroredCount;
    }
    CHECK(mirroredCount == 1);
}

namespace {
void mirror(ECS& ecs, EntityID e) {
    ecs.getComponent<TransformComponent>(e).worldMatrix = Trs{.scale = {1.0f, -1.0f, 1.0f}}.matrix();
}
} // namespace

TEST_CASE("mirrored instances get their own BackMirrored batch") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshHandle mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    ECS ecs;
    addInstance(ecs, mesh, 0, false);
    mirror(ecs, addInstance(ecs, mesh, 0, false));
    addInstance(ecs, mesh, 0, false);

    FrameScene fs;
    extractFrameScene(ecs, scene, fs);
    REQUIRE(fs.batches.size() == 2);
    CHECK(fs.batches[0].cull == CullClass::Back);
    CHECK(fs.batches[0].instanceCount == 2);
    CHECK(fs.batches[1].cull == CullClass::BackMirrored);
    CHECK(fs.batches[1].instanceCount == 1);
}

TEST_CASE("double-sided materials disable culling, even for mirrored instances") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshHandle mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    GPUMaterial lib{};
    lib.flags = MATERIAL_FLAG_DOUBLE_SIDED;
    scene.addMaterial(lib);

    ECS ecs;
    addInstance(ecs, mesh, 0, false);
    mirror(ecs, addInstance(ecs, mesh, 0, false));
    addInstance(ecs, mesh, 0, true); // per-entity material, single-sided

    FrameScene fs;
    extractFrameScene(ecs, scene, fs);
    REQUIRE(fs.batches.size() == 2);
    CHECK(fs.batches[0].cull == CullClass::Back);
    CHECK(fs.batches[0].instanceCount == 1);
    CHECK(fs.batches[1].cull == CullClass::None);
    CHECK(fs.batches[1].instanceCount == 2);
}

TEST_CASE("a double-sided MaterialComponent maps to the GPU flag") {
    MaterialComponent mc{};
    CHECK((toGPUMaterial(mc).flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
    mc.doubleSided = true;
    CHECK((toGPUMaterial(mc).flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
}

TEST_CASE("mixed instances of several meshes produce contiguous, consistent batches") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
    const MeshHandle a = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    const MeshHandle b = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);
    GPUMaterial single{};
    GPUMaterial dbl{};
    dbl.flags = MATERIAL_FLAG_DOUBLE_SIDED;
    scene.addMaterial(single); // 0
    scene.addMaterial(dbl);    // 1

    ECS ecs;
    for (u32 i = 0; i < 24; ++i) {
        const EntityID e = addInstance(ecs, (i % 2) ? a : b, (i % 3 == 0) ? 1 : 0, false);
        if (i % 5 == 0) mirror(ecs, e);
    }
    addInstance(ecs, b, 99, false); // invalid material falls back to 0 (single-sided)

    FrameScene fs;
    extractFrameScene(ecs, scene, fs);
    REQUIRE(fs.instances.size() == 25);

    u32 covered = 0;
    for (size_t k = 0; k < fs.batches.size(); ++k) {
        const DrawBatch& batch = fs.batches[k];
        CHECK(batch.instanceCount > 0);
        CHECK(batch.firstInstance == covered); // contiguous, in order, no gaps or overlaps
        for (u32 i = batch.firstInstance; i < batch.firstInstance + batch.instanceCount; ++i) {
            const GPUInstance& gi = fs.instances[i];
            CHECK(gi.meshIndex == batch.meshIndex);
            CullClass expected = CullClass::Back;
            if (fs.materials[gi.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) expected = CullClass::None;
            else if (gi.flags & INSTANCE_FLAG_MIRRORED) expected = CullClass::BackMirrored;
            CHECK(batch.cull == expected);
        }
        covered += batch.instanceCount;
        // Adjacent batches never share (mesh, class): they would have been merged.
        if (k > 0) CHECK((fs.batches[k - 1].meshIndex != batch.meshIndex || fs.batches[k - 1].cull != batch.cull));
    }
    CHECK(covered == fs.instances.size());
}

TEST_CASE("forward pass work counts draws, indices and unique vertices per instance (OPT-0.4)") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshData cube2 = ProceduralMeshes::generateSphere(1.0f, 12, 8); // different vertex count
    const MeshHandle a = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    const MeshHandle b = scene.uploadMesh(cube2.positions, cube2.normals, cube2.tangents, cube2.uvs, cube2.indices);
    GPUMaterial lib{};
    scene.addMaterial(lib);
    ECS ecs;
    for (int i = 0; i < 3; ++i) addInstance(ecs, a, 0, false);
    addInstance(ecs, b, 0, false);
    FrameScene frame;
    extractFrameScene(ecs, scene, frame);
    frame.lights.resize(5);
    const ForwardWork w = forwardPassWork(scene, frame, 320, 200);
    CHECK(w.draws == frame.batches.size());
    CHECK(w.instances == 4);
    CHECK(w.indices == 3 * cube.indices.size() + cube2.indices.size());
    CHECK(w.vertices == 3 * cube.positions.size() + cube2.positions.size());
    CHECK(cube.positions.size() != cube2.positions.size());
    CHECK(w.pixels == 64000);
    CHECK(w.lights == 5);
}

TEST_CASE("rf.90.trs_matrix_matches_update") {
    const Trs trs{{1.0f, -2.0f, 3.0f}, glm::angleAxis(0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, 3.0f))), {2.0f, 3.0f, 0.5f}};
    const glm::mat4 expected = glm::translate(glm::mat4{1.0f}, trs.position) * glm::mat4_cast(trs.rotation)
                             * glm::scale(glm::mat4{1.0f}, trs.scale);
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            CAPTURE(column);
            CAPTURE(row);
            CHECK(trs.matrix()[column][row] == expected[column][row]);
        }
    }
}

TEST_CASE("rf.90b.light_from_the_matrix_alone") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{.position = {4.0f, 5.0f, 6.0f}}.matrix()});
    ecs.addComponent(e, LightComponent{.type = LightType::Point});

    std::vector<GPULight> lights;
    extractLights(ecs, lights);
    REQUIRE(lights.size() == 1);
    CHECK(glm::vec3(lights[0].position[0], lights[0].position[1], lights[0].position[2]) == glm::vec3(4.0f, 5.0f, 6.0f));
}

TEST_CASE("rf.90.zero_scale_light_is_finite") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{.scale = glm::vec3(0.0f)}.matrix()});
    ecs.addComponent(e, LightComponent{.type = LightType::Spot});

    std::vector<GPULight> lights;
    extractLights(ecs, lights);
    REQUIRE(lights.size() == 1);
    const glm::vec3 direction(lights[0].direction[0], lights[0].direction[1], lights[0].direction[2]);
    CHECK(direction == glm::vec3(0.0f, -1.0f, 0.0f));
}

TEST_CASE("rf.90.unsupported_lights_are_counted") {
    ECS ecs;
    const auto addLight = [&](const glm::mat4& local) {
        const EntityID e = ecs.createEntity();
        ecs.addComponent(e, TransformComponent{.worldMatrix = local});
        ecs.addComponent(e, LightComponent{});
        return e;
    };
    const EntityID valid = addLight(glm::mat4{1.0f});
    ecs.addComponent(addLight(glm::mat4{1.0f}), HierarchyComponent{ecs.ref(valid)});
    ecs.addComponent(addLight(glm::mat4{1.0f}), MotionComponent{});
    addLight(Trs{.scale = glm::vec3(0.0f)}.matrix());

    CHECK(unsupportedLights(ecs) == 3);
}

TEST_CASE("a point light needs no direction") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{.position = {4.0f, 5.0f, 6.0f}, .scale = {1.0f, 1.0f, 0.0f}}.matrix()});
    ecs.addComponent(e, LightComponent{.type = LightType::Point});
    std::vector<GPULight> lights;
    extractLights(ecs, lights);
    REQUIRE(lights.size() == 1);
    CHECK(glm::vec3(lights[0].position[0], lights[0].position[1], lights[0].position[2]) == glm::vec3(4.0f, 5.0f, 6.0f));
    CHECK(unsupportedLights(ecs) == 0);
}

TEST_CASE("procedural materials start opaque and opt into alpha test") {
    MaterialComponent material;
    CHECK(material.alphaCutoff == 0.0f);
    material.alphaCutoff = 0.5f;
    CHECK(material.alphaCutoff == 0.5f);
}

// --- F16 ticket 14a: the light list of the lit transparent fragments (selectTransparentLights; brief 14a S1-S4) -----------------
namespace {

// A light record identified by its intensity (the list index it is created at, unless given).
GPULight lightAt(u32 type, float x, float y, float z, float tag) {
    GPULight l{};
    l.type        = type;
    l.position[0] = x;
    l.position[1] = y;
    l.position[2] = z;
    l.direction[1] = -1.0f;
    l.intensity   = tag;
    l.range       = 10.0f;
    return l;
}

// The tags (intensities) of a list, in order.
std::vector<float> tagsOf(const std::vector<GPULight>& lights) {
    std::vector<float> tags;
    tags.reserve(lights.size());
    for (const GPULight& l : lights) tags.push_back(l.intensity);
    return tags;
}

// The four lights of LIT-1's lit-grid rig, created in the ticket's order: the sun, two points, the spot; camera (0, 2, 5.5).
std::vector<GPULight> litGridLights() {
    return {lightAt(LIGHT_DIRECTIONAL, 0.0f, 0.0f, 0.0f, 0.0f), lightAt(LIGHT_POINT, -2.0f, 2.0f, 3.0f, 1.0f),
            lightAt(LIGHT_POINT, 2.5f, 3.5f, 2.5f, 2.0f), lightAt(LIGHT_SPOT, 0.0f, 5.0f, 3.0f, 3.0f)};
}

} // namespace

TEST_CASE("F16 14a S1: at most the limit of local lights and no dropped sun keep the engine's list") {
    std::vector<GPULight> out = {lightAt(LIGHT_POINT, 9.0f, 9.0f, 9.0f, 99.0f)}; // stale content: must be cleared
    u32 sunOut = 7;
    const std::vector<GPULight> grid = litGridLights();
    CHECK_FALSE(selectTransparentLights(grid, glm::vec3(0.0f, 2.0f, 5.5f), 8, 0xFFFFFFFFu, false, out, sunOut));
    CHECK(out.empty());
    CHECK(sunOut == 0xFFFFFFFFu);
    CHECK_FALSE(selectTransparentLights(grid, glm::vec3(0.0f, 2.0f, 5.5f), 8, 0u, false, out, sunOut));
    CHECK(sunOut == 0u);
    // Exactly the limit: one directional light and eight local lights.
    std::vector<GPULight> eight = {lightAt(LIGHT_DIRECTIONAL, 0.0f, 0.0f, 0.0f, 0.0f)};
    for (u32 k = 1; k <= 8; ++k) eight.push_back(lightAt(LIGHT_POINT, static_cast<float>(k), 0.0f, 0.0f, static_cast<float>(k)));
    CHECK_FALSE(selectTransparentLights(eight, glm::vec3(0.0f), 8, 0u, false, out, sunOut));
    CHECK(out.empty());
    // Control (code under test): one local light more selects a list of the sun and the eight nearest.
    eight.push_back(lightAt(LIGHT_POINT, 20.0f, 0.0f, 0.0f, 9.0f));
    CHECK(selectTransparentLights(eight, glm::vec3(0.0f), 8, 0u, false, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    CHECK(sunOut == 0u);
}

TEST_CASE("F16 14a S2: directional lights first in list order, then the nearest local lights by distance") {
    // Squared distances to the camera at the origin: index 2: 1, 6: 4, 3: 9, 9: 16, 0: 25, 7: 36, 4: 49, 8: 64, 11: 81, 10: 100,
    // 12: 121, 13: 144; indices 1 and 5 are directional, 5 is the sun.
    const std::vector<GPULight> lights = {
        lightAt(LIGHT_POINT, 0.0f, 0.0f, 5.0f, 0.0f),   lightAt(LIGHT_DIRECTIONAL, 0.0f, 0.0f, 0.0f, 1.0f),
        lightAt(LIGHT_POINT, 1.0f, 0.0f, 0.0f, 2.0f),   lightAt(LIGHT_SPOT, 0.0f, 3.0f, 0.0f, 3.0f),
        lightAt(LIGHT_POINT, 0.0f, 0.0f, -7.0f, 4.0f),  lightAt(LIGHT_DIRECTIONAL, 0.0f, 0.0f, 0.0f, 5.0f),
        lightAt(LIGHT_POINT, 2.0f, 0.0f, 0.0f, 6.0f),   lightAt(LIGHT_POINT, 0.0f, 6.0f, 0.0f, 7.0f),
        lightAt(LIGHT_POINT, 0.0f, 0.0f, 8.0f, 8.0f),   lightAt(LIGHT_POINT, 4.0f, 0.0f, 0.0f, 9.0f),
        lightAt(LIGHT_SPOT, 0.0f, 10.0f, 0.0f, 10.0f),  lightAt(LIGHT_POINT, 0.0f, 0.0f, -9.0f, 11.0f),
        lightAt(LIGHT_POINT, 11.0f, 0.0f, 0.0f, 12.0f), lightAt(LIGHT_POINT, 0.0f, 12.0f, 0.0f, 13.0f)};
    std::vector<GPULight> out;
    u32 sunOut = 0;
    REQUIRE(selectTransparentLights(lights, glm::vec3(0.0f), 8, 5u, false, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{1.0f, 5.0f, 2.0f, 6.0f, 3.0f, 9.0f, 0.0f, 7.0f, 4.0f, 8.0f});
    CHECK(sunOut == 1u);
    // The records are copied unchanged.
    CHECK(std::memcmp(&out[2], &lights[2], sizeof(GPULight)) == 0);
    CHECK(std::memcmp(&out[9], &lights[8], sizeof(GPULight)) == 0);
    // Control (code under test): a sun that is not in the list gives no index.
    CHECK(selectTransparentLights(lights, glm::vec3(0.0f), 8, 0xFFFFFFFFu, false, out, sunOut));
    CHECK(sunOut == 0xFFFFFFFFu);
}

TEST_CASE("F16 14a S3: equal distances are ordered by list index") {
    // Camera (1, 1, 1); offsets with squared distances 1, 4, 9, 16, 25, 36, 49, then two at 64 (indices 7 and 8).
    const glm::vec3 camera(1.0f, 1.0f, 1.0f);
    std::vector<GPULight> lights = {
        lightAt(LIGHT_POINT, 2.0f, 1.0f, 1.0f, 0.0f), lightAt(LIGHT_POINT, 1.0f, 3.0f, 1.0f, 1.0f), lightAt(LIGHT_POINT, 1.0f, 1.0f, 4.0f, 2.0f),
        lightAt(LIGHT_POINT, 5.0f, 1.0f, 1.0f, 3.0f), lightAt(LIGHT_POINT, 1.0f, 6.0f, 1.0f, 4.0f), lightAt(LIGHT_POINT, 1.0f, 1.0f, 7.0f, 5.0f),
        lightAt(LIGHT_POINT, 8.0f, 1.0f, 1.0f, 6.0f), lightAt(LIGHT_POINT, 9.0f, 1.0f, 1.0f, 7.0f), lightAt(LIGHT_POINT, 1.0f, 9.0f, 1.0f, 8.0f)};
    std::vector<GPULight> out;
    u32 sunOut = 0;
    REQUIRE(selectTransparentLights(lights, camera, 8, 0xFFFFFFFFu, false, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    CHECK(out[7].position[0] == 9.0f);
    // Control (code under test, the ticket's): the equal-distance pair with its index order reversed changes the output.
    std::swap(lights[7], lights[8]);
    std::vector<GPULight> swapped;
    REQUIRE(selectTransparentLights(lights, camera, 8, 0xFFFFFFFFu, false, swapped, sunOut));
    CHECK(tagsOf(swapped) == std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 8.0f});
    CHECK(swapped[7].position[1] == 9.0f);
    CHECK(std::memcmp(&swapped[7], &out[7], sizeof(GPULight)) != 0);
}

TEST_CASE("F16 14a S4: the sun switch drops the sun record") {
    // lit-grid: squared distances to (0, 2, 5.5): point 1 = 10.25, spot 3 = 15.25, point 2 = 17.5.
    const glm::vec3 camera(0.0f, 2.0f, 5.5f);
    std::vector<GPULight> out;
    u32 sunOut = 0;
    // No shadow module (sunIn none): the first directional light is the sun.
    REQUIRE(selectTransparentLights(litGridLights(), camera, 8, 0xFFFFFFFFu, true, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{1.0f, 3.0f, 2.0f});
    CHECK(sunOut == 0xFFFFFFFFu);
    // A shadow module's sun index: dropped, no index.
    REQUIRE(selectTransparentLights(litGridLights(), camera, 8, 0u, true, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{1.0f, 3.0f, 2.0f});
    CHECK(sunOut == 0xFFFFFFFFu);
    // Two directional lights: the record sunIn names is dropped when given, else the first one.
    std::vector<GPULight> two = litGridLights();
    two.push_back(lightAt(LIGHT_DIRECTIONAL, 0.0f, 0.0f, 0.0f, 4.0f));
    REQUIRE(selectTransparentLights(two, camera, 8, 4u, true, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{0.0f, 1.0f, 3.0f, 2.0f});
    REQUIRE(selectTransparentLights(two, camera, 8, 0xFFFFFFFFu, true, out, sunOut));
    CHECK(tagsOf(out) == std::vector<float>{4.0f, 1.0f, 3.0f, 2.0f});
    // Control (code under test): without the switch the engine's list is kept.
    CHECK_FALSE(selectTransparentLights(two, camera, 8, 4u, false, out, sunOut));
    CHECK(sunOut == 4u);
    // Nothing to drop (no directional light, no sun index): the engine's list is kept.
    const std::vector<GPULight> locals = {lightAt(LIGHT_POINT, 1.0f, 0.0f, 0.0f, 0.0f)};
    CHECK_FALSE(selectTransparentLights(locals, camera, 8, 0xFFFFFFFFu, true, out, sunOut));
}
