#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/meshlet_layout.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <stdexcept>

using namespace phosphor;

namespace {

// Separate triangles cooked one per meshlet: the triangle count is the meshlet count.
MeshHandle uploadMeshlets(GpuScene& scene, u32 count) {
    MeshData m;
    for (u32 i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        m.positions.insert(m.positions.end(), {{x, 0, 0}, {x + 0.5f, 0, 0}, {x, 1, 0}});
        m.indices.insert(m.indices.end(), {3 * i, 3 * i + 1, 3 * i + 2});
    }
    return scene.uploadMesh(m);
}

MeshletBuildOptions oneTrianglePerMeshlet() {
    MeshletBuildOptions cook;
    cook.maxTriangles = 1;
    return cook;
}

} // namespace

TEST_CASE("uploadMesh records per-mesh offsets into the global arrays") {
    GpuScene scene;
    const MeshData cube   = ProceduralMeshes::generateCube(1.0f);
    const MeshData sphere = ProceduralMeshes::generateSphere(1.0f, 16, 8);

    const u64 v0 = scene.geometryVersion();
    const MeshHandle a = scene.uploadMesh(cube);
    const MeshHandle b = scene.uploadMesh(sphere);
    CHECK(scene.geometryVersion() > v0);

    REQUIRE(a == 0);
    REQUIRE(b == 1);
    REQUIRE(scene.getMeshCount() == 2);

    const GPUMeshInfo& ia = scene.meshInfos()[a];
    const GPUMeshInfo& ib = scene.meshInfos()[b];
    CHECK(ia.vertexOffset == 0);
    CHECK(ia.indexOffset == 0);
    CHECK(ia.indexCount == cube.indices.size());
    CHECK(ib.vertexOffset == cube.positions.size());
    CHECK(ib.indexOffset == cube.indices.size());
    CHECK(ib.indexCount == sphere.indices.size());
    CHECK(ib.meshletOffset == ia.meshletCount);
    CHECK(scene.vertices().size() == cube.positions.size() + sphere.positions.size());
    CHECK(scene.indices().size() == cube.indices.size() + sphere.indices.size());
}

TEST_CASE("uploadMesh stores the attributes a mesh has, fills in the others and refuses one of another length") {
    const MeshData whole{.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
                         .normals   = {{0, 0, 1}, {0, 0, 1}, {1, 0, 0}},
                         .tangents  = {{1, 0, 0, -1}, {1, 0, 0, -1}, {0, 1, 0, -1}},
                         .uvs       = {{0, 1}, {1, 1}, {0, 0.5f}},
                         .indices   = {0, 1, 2},
                         .colors    = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}};
    GpuScene scene;
    scene.uploadMesh(whole);
    scene.uploadMesh({.positions = whole.positions, .indices = whole.indices});
    REQUIRE(scene.vertices().size() == 6);
    REQUIRE(scene.vertexColors().size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        CAPTURE(i);
        const bool given = i < 3;
        const GPUVertex& v = scene.vertices()[i];
        CHECK(glm::vec3(v.px, v.py, v.pz) == whole.positions[i % 3]);
        CHECK(glm::vec3(v.nx, v.ny, v.nz) == (given ? whole.normals[i] : glm::vec3(0, 1, 0)));
        CHECK(glm::vec4(v.tx, v.ty, v.tz, v.tw) == (given ? whole.tangents[i] : glm::vec4(1, 0, 0, 1)));
        CHECK(glm::vec2(v.u, v.v) == (given ? whole.uvs[i] : glm::vec2(0)));
        CHECK(scene.vertexColors()[i] == (given ? whole.colors[i] : glm::vec4(1)));
    }

    const auto refused = [&](auto attribute) {
        MeshData shorter = whole;
        (shorter.*attribute).pop_back();
        CHECK_THROWS_AS(scene.uploadMesh(shorter), std::invalid_argument);
    };
    refused(&MeshData::normals);
    refused(&MeshData::tangents);
    refused(&MeshData::uvs);
    refused(&MeshData::colors);
    CHECK(scene.getMeshCount() == 2);
    CHECK(scene.vertices().size() == 6);
}

TEST_CASE("meshlet data stays inside the global buffers") {
    GpuScene scene;
    scene.uploadMesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 32, 16));
    scene.uploadMesh(ProceduralMeshes::generatePlane(4.0f, 4.0f, 8, 8));

    const auto& meshlets = scene.meshlets();
    REQUIRE(!meshlets.empty());
    CHECK(scene.meshletBounds().size() == meshlets.size());

    for (const GPUMeshInfo& info : scene.meshInfos()) {
        for (u32 m = info.meshletOffset; m < info.meshletOffset + info.meshletCount; ++m) {
            const Meshlet& ml = meshlets[m];
            REQUIRE(ml.vertexOffset + ml.vertexCount <= scene.meshletVertices().size());
            REQUIRE(ml.triangleOffset + ml.triangleCount * 3 <= scene.meshletTriangles().size());
            CHECK(ml.vertexCount <= MESHLET_MAX_VERTICES);
            CHECK(ml.triangleCount <= MESHLET_MAX_TRIANGLES);
            for (u32 v = 0; v < ml.vertexCount; ++v) {
                const u32 global = scene.meshletVertices()[ml.vertexOffset + v];
                // Global vertex index must land inside this mesh's vertex range.
                CHECK(global >= info.vertexOffset);
                CHECK(global < scene.vertices().size());
            }
            for (u32 t = 0; t < ml.triangleCount * 3; ++t) {
                CHECK(scene.meshletTriangles()[ml.triangleOffset + t] < ml.vertexCount);
            }
        }
    }
}

TEST_CASE("addMaterial appends to the library and clear resets everything") {
    GpuScene scene;
    GPUMaterial m{};
    CHECK(scene.addMaterial(m) == 0);
    CHECK(scene.addMaterial(m) == 1);
    scene.uploadMesh(ProceduralMeshes::generateCube(0.5f));

    const u64 before = scene.geometryVersion();
    scene.clear();
    CHECK(scene.geometryVersion() > before);
    CHECK(scene.materials().empty());
    CHECK(scene.getMeshCount() == 0);
    CHECK(scene.vertices().empty());
}

TEST_CASE("rf.31.sealed_upload_throws") {
    GpuScene scene;
    scene.uploadMesh(ProceduralMeshes::generatePlane(2.0f, 2.0f, 1, 1));
    scene.sealGeometry();

    CHECK_THROWS_AS(scene.uploadMesh(ProceduralMeshes::generateCube(1.0f)), std::logic_error);
    CHECK(scene.getMeshCount() == 1);
}

TEST_CASE("rf.31.refusal_changes_nothing") {
    GpuScene scene;
    scene.uploadMesh(ProceduralMeshes::generatePlane(2.0f, 2.0f, 1, 1));
    scene.sealGeometry();
    const u64    version  = scene.geometryVersion();
    const u32    meshes   = scene.getMeshCount();
    const size_t vertices = scene.vertices().size();

    CHECK_THROWS(scene.uploadMesh(ProceduralMeshes::generateCube(1.0f)));
    CHECK(scene.geometryVersion() == version);
    CHECK(scene.getMeshCount() == meshes);
    CHECK(scene.vertices().size() == vertices);
}

TEST_CASE("rf.31.clear_reopens") {
    GpuScene scene;
    scene.sealGeometry();
    scene.clear();

    scene.uploadMesh(ProceduralMeshes::generateCube(1.0f));
    CHECK(scene.getMeshCount() == 1);
}

TEST_CASE("procedural meshes are well formed") {
    const MeshData meshes[] = {
        ProceduralMeshes::generateTorus(1.0f, 0.25f, 24, 12),
        ProceduralMeshes::generateSphere(1.0f, 16, 8),
        ProceduralMeshes::generateCube(1.0f),
        ProceduralMeshes::generatePlane(2.0f, 2.0f, 3, 3),
    };
    for (const MeshData& m : meshes) {
        REQUIRE(m.indices.size() % 3 == 0);
        CHECK(m.normals.size() == m.positions.size());
        for (u32 i : m.indices) CHECK(i < m.positions.size());
        for (const auto& n : m.normals) CHECK(glm::length(n) == doctest::Approx(1.0f).epsilon(1e-3));
    }
}

// ---------------------------------------------------------------------------
// Review (ticket 04): setMaterialDescription semantics.
// ---------------------------------------------------------------------------
namespace {
constexpr u32 kWhite = 90, kMr = 91, kNormal = 92;
constexpr BaseTextures kDefaults{kWhite, kMr, kNormal, kWhite, kWhite};

GPUMaterial texturedMaterial() {
    GPUMaterial g{};
    g.baseColorTex = 10;
    g.metallicRoughnessTex = 11;
    g.normalTex = 12;
    g.occlusionTex = 13;
    g.emissiveTex = 14;
    return g;
}

MaterialDescription describedWithAllTextures() {
    MaterialDescription d;
    d.base.baseColorTexture.index         = 10;
    d.base.metallicRoughnessTexture.index = 11;
    d.base.normalTexture.index            = 12;
    d.base.occlusionTexture.index         = 13;
    d.base.emissiveTexture.index          = 14;
    return d;
}
} // namespace

TEST_CASE("GpuScene::setMaterialDescription: a removed texture binds the documented default, never the old one") {
    GpuScene scene;
    scene.setBaseTextureDefaults(kDefaults);
    scene.addMaterial(texturedMaterial(), describedWithAllTextures(), "m", MaterialSupportReport{});

    MaterialDescription edited = describedWithAllTextures();
    edited.base.normalTexture = textureSlot(TextureColorSpace::Linear); // removed
    edited.base.emissiveTexture = textureSlot(TextureColorSpace::SRGB); // removed
    REQUIRE(scene.setMaterialDescription(0, edited));
    const GPUMaterial& g = scene.materials()[0];
    CHECK(g.normalTex == kNormal);
    CHECK(g.emissiveTex == kWhite);
    CHECK(g.baseColorTex == 10u); // untouched slots keep their texture
    CHECK(g.metallicRoughnessTex == 11u);
    CHECK(g.occlusionTex == 13u);

    // Removing every texture binds the three defaults.
    MaterialDescription bare;
    REQUIRE(scene.setMaterialDescription(0, bare));
    CHECK(g.baseColorTex == kWhite);
    CHECK(g.metallicRoughnessTex == kMr);
    CHECK(g.normalTex == kNormal);
    CHECK(g.occlusionTex == kWhite);
    CHECK(g.emissiveTex == kWhite);
}

TEST_CASE("GpuScene::setMaterialDescription: without registered defaults a removed texture is the shader fallback") {
    GpuScene scene;
    scene.addMaterial(texturedMaterial(), describedWithAllTextures(), "m", MaterialSupportReport{});
    REQUIRE(scene.setMaterialDescription(0, MaterialDescription{}));
    CHECK(scene.materials()[0].baseColorTex == INVALID_TEXTURE_INDEX);
    CHECK(scene.materials()[0].normalTex == INVALID_TEXTURE_INDEX);
}

TEST_CASE("GpuScene::setMaterialDescription: a path that is not resolved yet keeps the current binding") {
    GpuScene scene;
    scene.setBaseTextureDefaults(kDefaults);
    scene.addMaterial(texturedMaterial(), describedWithAllTextures(), "m", MaterialSupportReport{});
    MaterialDescription d = describedWithAllTextures();
    d.base.baseColorTexture.index = INVALID_TEXTURE_INDEX;
    d.base.baseColorTexture.path  = "wax.png";
    REQUIRE(scene.setMaterialDescription(0, d));
    CHECK(scene.materials()[0].baseColorTex == 10u);
}

TEST_CASE("GpuScene::setMaterialDescription: the support entry is recomputed from the new description") {
    GpuScene scene;
    MaterialDescription plain;
    scene.addMaterial(GPUMaterial{}, plain, "wax", buildSupportReport(plain, MaterialSourceInfo{}));
    REQUIRE(scene.materialSupport()[0].features.empty());

    MaterialDescription sheened;
    sheened.sheen = SheenBlock{};
    sheened.sheen->color = {0.5f, 0.5f, 0.5f};
    REQUIRE(scene.setMaterialDescription(0, sheened));
    REQUIRE(scene.materialSupport()[0].features.size() == 1);
    CHECK(scene.materialSupport()[0].features[0].feature == "sheen");
    CHECK(scene.materialSupport()[0].features[0].level == currentSupportTable()
                                                              .features[static_cast<size_t>(MaterialFeature::Sheen)].level);
    CHECK(scene.materialSupport()[0].name == "wax");

    // A removed feature disappears from the report.
    REQUIRE(scene.setMaterialDescription(0, plain));
    CHECK(scene.materialSupport()[0].features.empty());
}

TEST_CASE("GpuScene::setMaterialDescription: the GPU emissive is clamped to >= 0, the description keeps the value") {
    GpuScene scene;
    scene.addMaterial(GPUMaterial{}, MaterialDescription{}, "m", MaterialSupportReport{});
    MaterialDescription d;
    d.base.emissive = {-2.0f, 0.5f, 3.0f};
    REQUIRE(scene.setMaterialDescription(0, d));
    CHECK(scene.materials()[0].emissive[0] == 0.0f);
    CHECK(scene.materials()[0].emissive[1] == 0.5f);
    CHECK(scene.materials()[0].emissive[2] == 3.0f);
    CHECK(scene.materialDescriptions()[0].base.emissive[0] == -2.0f);
}

TEST_CASE("rf.55.material_edit_after_sync") {
    GpuScene scene;
    GPUMaterial g{};
    g.roughness = 0.9f;
    scene.addMaterial(g, MaterialDescription{}, "m", MaterialSupportReport{});
    ECS        ecs;
    SceneStore store;
    CHECK(scene.materialEditVersion() == 0);
    MaterialDescription d;
    d.base.roughness = 0.1f;
    CHECK(scene.setMaterialDescription(0, d));
    CHECK(scene.materials()[0].roughness == doctest::Approx(0.1f));
    CHECK(scene.materialEditVersion() == 1);

    // Edits stay valid once the store mirrors the library: its next sync picks them up.
    store.sync(ecs, scene);
    ecs.endFrame();
    d.base.roughness = 0.7f;
    CHECK(scene.setMaterialDescription(0, d));
    CHECK(scene.materials()[0].roughness == doctest::Approx(0.7f));
    CHECK(scene.materialEditVersion() == 2);
    store.sync(ecs, scene);
    CHECK(store.materials()[0].roughness == doctest::Approx(0.7f));
}

TEST_CASE("rf.19.limit-accepted") {
    GpuScene scene;
    scene.setMeshletOptions(oneTrianglePerMeshlet(), MESHLET_MAX_PER_MESH);

    REQUIRE(uploadMeshlets(scene, MESHLET_MAX_PER_MESH) == 0);
    CHECK(scene.meshInfos()[0].meshletCount == MESHLET_MAX_PER_MESH);
}

TEST_CASE("rf.19.indexed-accepts") {
    GpuScene scene;
    scene.setMeshletOptions(oneTrianglePerMeshlet(), ~0u);

    REQUIRE(uploadMeshlets(scene, MESHLET_MAX_PER_MESH + 1) == 0);
    CHECK(scene.meshInfos()[0].meshletCount == MESHLET_MAX_PER_MESH + 1);
}

TEST_CASE("rf.19.limit-refused-unchanged") {
    GpuScene scene;
    scene.setMeshletOptions(oneTrianglePerMeshlet(), MESHLET_MAX_PER_MESH);
    scene.uploadMesh(ProceduralMeshes::generateCube(1.0f));
    const u64    version   = scene.geometryVersion();
    const size_t vertices  = scene.vertices().size();
    const size_t indices   = scene.indices().size();
    const size_t meshlets  = scene.meshlets().size();
    const size_t refs      = scene.meshletVertices().size();
    const size_t triangles = scene.meshletTriangles().size();
    const size_t bounds    = scene.meshletBounds().size();

    CHECK_THROWS_AS(uploadMeshlets(scene, MESHLET_MAX_PER_MESH + 1), std::runtime_error);

    CHECK(scene.geometryVersion() == version);
    CHECK(scene.getMeshCount() == 1);
    CHECK(scene.meshLocalBounds().size() == 1);
    CHECK(scene.vertices().size() == vertices);
    CHECK(scene.indices().size() == indices);
    CHECK(scene.meshlets().size() == meshlets);
    CHECK(scene.meshletVertices().size() == refs);
    CHECK(scene.meshletTriangles().size() == triangles);
    CHECK(scene.meshletBounds().size() == bounds);
}

TEST_CASE("Scene materials: a name finds its first material and no empty name") {
    GpuScene scene;
    const auto add = [&](const char* name) {
        return scene.addMaterial(GPUMaterial{}, MaterialDescription{}, name, MaterialSupportReport{});
    };
    scene.addMaterial(GPUMaterial{});
    const u32 paint = add("paint");
    add("");
    const u32 glass = add("glass");
    add("paint");
    CHECK(scene.findMaterial("paint") == paint);
    CHECK(scene.findMaterial("glass") == glass);
    CHECK_FALSE(scene.findMaterial("").has_value());
    CHECK_FALSE(scene.findMaterial("wood").has_value());
    scene.clear();
    CHECK_FALSE(scene.findMaterial("paint").has_value());
}
