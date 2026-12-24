// One material record per description, whatever path the material comes from.
#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_record.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/gltf_loader.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace phosphor;
using nlohmann::json;
using phosphor::test::NullTextureManager;

namespace {

// One material, glTF JSON: random core parameters, each texture slot present or not.
json randomMaterial(std::mt19937& gen) {
    auto unit = [&] { return std::uniform_real_distribution<float>(0.0f, 1.0f)(gen); };
    auto coin = [&] { return unit() < 0.5f; };
    const char* modes[] = {"OPAQUE", "MASK", "BLEND"};
    json pbr = {{"baseColorFactor", {unit(), unit(), unit(), unit()}}, {"metallicFactor", unit()}, {"roughnessFactor", unit()}};
    json m = {{"alphaMode", modes[gen() % 3]},
              {"doubleSided", coin()},
              {"emissiveFactor", {unit(), unit(), unit()}}};
    if (m["alphaMode"] == "MASK") m["alphaCutoff"] = unit();
    const json texture = {{"index", 0}};
    if (coin()) pbr["baseColorTexture"] = texture;
    if (coin()) pbr["metallicRoughnessTexture"] = texture;
    if (coin()) m["normalTexture"] = {{"index", 0}, {"scale", unit()}};
    if (coin()) m["occlusionTexture"] = {{"index", 0}, {"strength", unit()}};
    if (coin()) m["emissiveTexture"] = texture;
    m["pbrMetallicRoughness"] = pbr;
    if (coin()) m["extensions"]["KHR_materials_emissive_strength"] = {{"emissiveStrength", -unit()}};
    if (gen() % 8 == 0) m["extensions"]["KHR_materials_unlit"] = json::object();
    return m;
}

// Loads a file with one triangle per material, so that every material is processed, in order.
void loadMaterials(const json& materials, GpuScene& scene, NullTextureManager& textures) {
    // The buffer holds the triangle (0,0,0), (1,0,0), (0,1,0).
    json model = json::parse(R"({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": []}],
        "textures": [{"source": 0}],
        "images": [{"uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="}],
        "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}]
    })");
    model["materials"] = materials;
    for (size_t i = 0; i < materials.size(); ++i)
        model["meshes"][0]["primitives"].push_back({{"attributes", {{"POSITION", 0}}}, {"material", i}});
    const auto path = std::filesystem::temp_directory_path() / "phosphor_material_record.gltf";
    { std::ofstream(path) << model; }
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
}

MaterialComponent componentOf(const BaseMaterial& b, const NullTextureManager& textures) {
    auto bound = [](const MaterialTextureRef& ref, u32 fallback) { return ref.present() ? ref.index : fallback; };
    MaterialComponent mc{};
    mc.baseColorFactor           = {b.baseColor[0], b.baseColor[1], b.baseColor[2], b.baseColor[3]};
    mc.metallicFactor            = b.metallic;
    mc.roughnessFactor           = b.roughness;
    mc.normalScale               = b.normalScale;
    mc.occlusionStrength         = b.occlusionStrength;
    mc.emissiveFactor            = {b.emissive[0], b.emissive[1], b.emissive[2]};
    mc.alphaCutoff               = b.alphaCutoff;
    mc.blend                     = b.alphaMode == MaterialAlphaMode::Blend;
    mc.doubleSided               = b.doubleSided;
    mc.baseColorTexIndex         = bound(b.baseColorTexture, textures.getDefaultWhite());
    mc.metallicRoughnessTexIndex = bound(b.metallicRoughnessTexture, textures.getDefaultMR());
    mc.normalTexIndex            = bound(b.normalTexture, textures.getDefaultNormal());
    mc.occlusionTexIndex         = bound(b.occlusionTexture, textures.getDefaultWhite());
    mc.emissiveTexIndex          = bound(b.emissiveTexture, textures.getDefaultWhite());
    return mc;
}

} // namespace

TEST_CASE("rf.78.paths_agree: glTF load, description edit and entity component give the same record") {
    std::mt19937 gen(78);
    json materials = json::array();
    for (int i = 0; i < 64; ++i) materials.push_back(randomMaterial(gen));
    GpuScene loaded;
    NullTextureManager textures;
    textures.createDefaultTextures();
    loadMaterials(materials, loaded, textures);
    REQUIRE(loaded.materials().size() == materials.size());

    GpuScene edited;
    edited.setBaseTextureDefaults(loaded.baseTextureDefaults());
    u32 unlit = 0, negative = 0;
    for (u32 i = 0; i < materials.size(); ++i) {
        CAPTURE(materials[i].dump());
        const MaterialDescription& description = loaded.materialDescriptions()[i];
        edited.addMaterial(toGPUMaterial(MaterialComponent{}));
        REQUIRE(edited.setMaterialDescription(i, description));
        const GPUMaterial& fromLoader = loaded.materials()[i];
        const GPUMaterial& fromEdit = edited.materials()[i];
        CHECK(std::memcmp(&fromLoader, &fromEdit, sizeof(GPUMaterial)) == 0);

        // A component has no unlit field: an entity material never gets the flag.
        GPUMaterial fromComponent = toGPUMaterial(componentOf(description.base, textures));
        CHECK((fromComponent.flags & MATERIAL_FLAG_UNLIT) == 0u);
        unlit += description.base.unlit ? 1u : 0u;
        if (description.base.unlit) fromComponent.flags |= MATERIAL_FLAG_UNLIT;
        CHECK(std::memcmp(&fromComponent, &fromEdit, sizeof(GPUMaterial)) == 0);
        negative += description.base.emissive[0] < 0.0f ? 1u : 0u;
    }
    CHECK(unlit > 0);
    CHECK(negative > 0);
}

TEST_CASE("rf.78.base_record: every base parameter reaches its field, a negative emission as zero") {
    BaseMaterial b;
    b.baseColor         = {0.125f, 0.25f, 0.375f, 0.5f};
    b.metallic          = 0.625f;
    b.roughness         = 0.75f;
    b.normalScale       = 1.5f;
    b.occlusionStrength = 0.875f;
    b.emissive          = {2.0f, -3.0f, 4.0f};
    b.alphaCutoff       = 0.3125f;
    b.alphaMode         = MaterialAlphaMode::Mask;
    b.doubleSided       = true;
    const GPUMaterial g =
        baseRecord(b, {.baseColor = 1, .metallicRoughness = 2, .normal = 3, .occlusion = 4, .emissive = 5});
    CHECK(g.baseColor[0] == 0.125f);
    CHECK(g.baseColor[1] == 0.25f);
    CHECK(g.baseColor[2] == 0.375f);
    CHECK(g.baseColor[3] == 0.5f);
    CHECK(g.metallic == 0.625f);
    CHECK(g.roughness == 0.75f);
    CHECK(g.normalScale == 1.5f);
    CHECK(g.occlusionStrength == 0.875f);
    CHECK(g.baseColorTex == 1u);
    CHECK(g.metallicRoughnessTex == 2u);
    CHECK(g.normalTex == 3u);
    CHECK(g.occlusionTex == 4u);
    CHECK(g.emissiveTex == 5u);
    CHECK(g.emissive[0] == 2.0f);
    CHECK(g.emissive[1] == 0.0f);
    CHECK(g.emissive[2] == 4.0f);
    CHECK(g.alphaCutoff == 0.3125f);
    CHECK(g.flags == MATERIAL_FLAG_DOUBLE_SIDED);
    CHECK(g.extensionIndex == MATERIAL_EXTENSION_INVALID);
    CHECK(g.textureTransformIndex == 0u);
}

TEST_CASE("rf.sc16.slot_rule: an empty slot binds its default, a resolved texture itself, an unresolved one keeps the current") {
    const BaseTextures current{1, 2, 3, 4, 5}, defaults{11, 12, 13, 14, 15};
    const auto bound = [&](const BaseMaterial& b) {
        GpuScene scene;
        scene.setBaseTextureDefaults(defaults);
        scene.addMaterial(baseRecord({}, current));
        MaterialDescription d;
        d.base = b;
        REQUIRE(scene.setMaterialDescription(0, d));
        const GPUMaterial& g = scene.materials()[0];
        return std::array<u32, 5>{g.baseColorTex, g.metallicRoughnessTex, g.normalTex, g.occlusionTex, g.emissiveTex};
    };
    CHECK(bound({}) == std::array<u32, 5>{11, 12, 13, 14, 15});
    MaterialTextureRef BaseMaterial::*const slots[] = {
        &BaseMaterial::baseColorTexture, &BaseMaterial::metallicRoughnessTexture, &BaseMaterial::normalTexture,
        &BaseMaterial::occlusionTexture, &BaseMaterial::emissiveTexture};
    for (u32 i = 0; i < 5; ++i) {
        CAPTURE(i);
        BaseMaterial b;
        std::array<u32, 5> expected{11, 12, 13, 14, 15};
        (b.*slots[i]).path = "later.png";
        expected[i] = i + 1;
        CHECK(bound(b) == expected);
        (b.*slots[i]).index = 7;
        expected[i] = 7;
        CHECK(bound(b) == expected);
    }
}

TEST_CASE("rf.78.flag_table: the feature, thickness and transform bits of a stored record") {
    GpuScene scene;
    auto add = [&](const MaterialDescription& d) {
        const u32 index = scene.addMaterial(GPUMaterial{}, MaterialDescription{}, {}, {});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    };
    std::vector<u32> expected;
    auto row = [&](u32 flags, auto fill) {
        MaterialDescription d;
        fill(d);
        expected.push_back(flags);
        return add(d);
    };
    row(0x0u, [](MaterialDescription&) {});
    row(0x100u, [](MaterialDescription& d) { d.specular = SpecularBlock{}; d.specular->specularFactor = 0.5f; });
    row(0x200u, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{1.0f}; });
    const u32 sheen = row(0x400u, [](MaterialDescription& d) { d.sheen = SheenBlock{{0.5f, 0.5f, 0.5f}}; });
    row(0x800u, [](MaterialDescription& d) { d.anisotropy = AnisotropyBlock{0.5f}; });
    row(0x1000u, [](MaterialDescription& d) { d.iridescence = IridescenceBlock{1.0f}; });
    row(0x2000u, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; });
    row(0x6000u, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; d.volume = VolumeBlock{1.0f}; });
    row(0x6020u, [](MaterialDescription& d) {
        d.transmission = TransmissionBlock{1.0f};
        d.volume = VolumeBlock{1.0f};
        d.volume->thicknessSource = ThicknessSource::SceneDepth;
    });
    row(0x8000u, [](MaterialDescription& d) { d.subsurface = SubsurfaceBlock{}; d.subsurface->weight = 1.0f; });
    auto perSlot = [](MaterialDescription& d) {
        d.base.baseColorTexture.index = 0u;
        d.base.baseColorTexture.transform = UvTransform{{0.0f, 0.0f}, 0.0f, {2.0f, 2.0f}};
        d.base.emissiveTexture.index = 0u;
        d.base.emissiveTexture.transform = UvTransform{{0.0f, 0.0f}, 0.5f, {1.0f, 1.0f}};
    };
    row(0x2u, perSlot);
    const u32 layerWithTransform = row(0xAu, perSlot); // 0x8: it is a layer of the stack below
    // A stack stores its own LAYERS bit plus what its layers blend (the sheen).
    row(0x10400u, [&](MaterialDescription& d) {
        d.layers.emplace();
        d.layers->mask.index = 0u;
        for (const u32 index : {sheen, layerWithTransform}) {
            MaterialLayer layer;
            layer.materialIndex = index;
            d.layers->layers.push_back(layer);
        }
    });

    ECS ecs;
    SceneStore store;
    store.sync(ecs, scene);
    REQUIRE(store.materials().size() == expected.size());
    for (u32 i = 0; i < expected.size(); ++i) {
        CAPTURE(i);
        CHECK(store.materials()[i].flags == expected[i]);
    }
    CHECK(store.verifyAgainstEcs(ecs, scene).empty());
}
