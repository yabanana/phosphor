#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "scene/components.h"
#include "scene/gltf_loader.h"
#include "renderer/material_description.h"
#include "renderer/meshlet_layout.h"
#include "testbench/scene_viewer.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;
using phosphor::test::NullTextureManager;

namespace {

std::string base64(const std::vector<unsigned char>& data) {
    static const char* kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < data.size(); i += 3) {
        const u32 n = (u32{data[i]} << 16) | (i + 1 < data.size() ? u32{data[i + 1]} << 8 : 0) |
                      (i + 2 < data.size() ? u32{data[i + 2]} : 0);
        out += kAlphabet[(n >> 18) & 63];
        out += kAlphabet[(n >> 12) & 63];
        out += i + 1 < data.size() ? kAlphabet[(n >> 6) & 63] : '=';
        out += i + 2 < data.size() ? kAlphabet[n & 63] : '=';
    }
    return out;
}

template <typename T>
void append(std::vector<unsigned char>& bytes, const std::vector<T>& values) {
    const size_t at = bytes.size();
    bytes.resize(at + values.size() * sizeof(T));
    std::memcpy(bytes.data() + at, values.data(), values.size() * sizeof(T));
}

// A quad facing +Z with POSITION, TEXCOORD_0 and indices only: no NORMAL,
// no TANGENT.  glTF UVs: origin at the top-left, V grows downwards.
std::vector<unsigned char> quadBytes() {
    const std::vector<float> positions = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
    const std::vector<float> uvs       = {0, 1, 1, 1, 1, 0, 0, 0};
    const std::vector<unsigned short> indices = {0, 1, 2, 0, 2, 3}; // counter-clockwise about +Z
    std::vector<unsigned char> bytes;
    append(bytes, positions); // 48 bytes
    append(bytes, uvs);       // 32 bytes
    append(bytes, indices);   // 12 bytes
    return bytes;
}

std::string quadWithoutNormalsOrTangents(const std::string& materialJson = "") {
    const std::vector<unsigned char> bytes = quadBytes();
    return R"({
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2)" +
           std::string(materialJson.empty() ? "" : R"(, "material": 0)") + R"(}]}],)" +
           std::string(materialJson.empty() ? "" : R"(
  "materials": [)" + materialJson + R"(],)") + R"(
  "buffers": [{"byteLength": 92, "uri": "data:application/octet-stream;base64,)" + base64(bytes) + R"("}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0,  "byteLength": 48},
    {"buffer": 0, "byteOffset": 48, "byteLength": 32},
    {"buffer": 0, "byteOffset": 80, "byteLength": 12}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}
  ]
})";
}

} // namespace

TEST_CASE("glTF loader: missing normals and tangents are generated per the spec") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "phosphor_quad_no_tangents.gltf";
    {
        std::ofstream out(path);
        out << quadWithoutNormalsOrTangents();
    }

    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);

    REQUIRE(scene.getMeshCount() == 1);
    const auto& vertices = scene.vertices();
    REQUIRE(vertices.size() == 4); // flat normals and tangents agree: nothing split
    for (const GPUVertex& v : vertices) {
        CAPTURE(v.px);
        CAPTURE(v.py);
        // Flat normal of a counter-clockwise quad facing +Z.
        CHECK(v.nx == doctest::Approx(0.0f));
        CHECK(v.ny == doctest::Approx(0.0f));
        CHECK(v.nz == doctest::Approx(1.0f));
        // MikkTSpace tangent along +U = +X; bitangent cross(N, T) * w = +Y,
        // i.e. towards decreasing V (up in the image), so w = +1.
        CHECK(v.tx == doctest::Approx(1.0f));
        CHECK(v.ty == doctest::Approx(0.0f));
        CHECK(v.tz == doctest::Approx(0.0f));
        CHECK(v.tw == doctest::Approx(1.0f));
    }
}

TEST_CASE("glTF loader: doubleSided materials carry the flag to the GPU material") {
    for (const bool doubleSided : {false, true}) {
        CAPTURE(doubleSided);
        const std::filesystem::path path = std::filesystem::temp_directory_path() / "phosphor_quad_double_sided.gltf";
        {
            std::ofstream out(path);
            out << quadWithoutNormalsOrTangents(std::string(R"({"doubleSided": )") +
                                                (doubleSided ? "true" : "false") + "}");
        }

        GpuScene scene;
        NullTextureManager textures;
        ECS ecs;
        loadGltf(path.string(), scene, textures, ecs);
        std::filesystem::remove(path);

        REQUIRE(!scene.materials().empty());
        const bool flagged = (scene.materials().back().flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
        CHECK(flagged == doubleSided);
    }
}

TEST_CASE("glTF loader preserves primitive materials and reuses geometry across nodes") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(R"({"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}})"));
    auto primitive = model["meshes"][0]["primitives"][0];
    primitive["material"] = 1;
    model["meshes"][0]["primitives"].push_back(primitive);
    model["materials"].push_back(nlohmann::json::parse(R"({"pbrMetallicRoughness":{"baseColorFactor":[0,1,0,1]}})"));
    model["nodes"].push_back({{"mesh",0}, {"matrix",{-1,0,0,0, 0.5,1,0,0, 0,0,1,0, 3,0,0,1}}});
    model["scenes"][0]["nodes"].push_back(1);
    const auto path = std::filesystem::temp_directory_path() / "phosphor_primitive_materials.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    const auto created = std::as_const(ecs).getArray<MeshInstanceComponent>().entities();
    REQUIRE(created.size() == 4);
    REQUIRE(scene.getMeshCount() == 2);
    for (size_t i = 0; i < 4; ++i) {
        const auto id = created[i];
        const auto& instance = ecs.getComponent<MeshInstanceComponent>(id);
        const auto& material = scene.materials()[instance.materialIndex];
        CHECK(material.baseColor[0] == (i % 2 == 0 ? 1.0f : 0.0f));
        CHECK(material.baseColor[1] == (i % 2 == 0 ? 0.0f : 1.0f));
        if (i >= 2) {
            const auto& matrix = ecs.getComponent<TransformComponent>(id).local;
            CHECK(matrix[0][0] == -1.0f);
            CHECK(matrix[1][0] == 0.5f);
            CHECK(matrix[3][0] == 3.0f);
        }
    }
}

TEST_CASE("glTF alpha cutoff applies only to MASK, never OPAQUE") {
    for (const auto* mode : {"OPAQUE", "MASK"}) {
        const auto path = std::filesystem::temp_directory_path() / "phosphor_alpha_mode.gltf";
        { std::ofstream out(path); out << quadWithoutNormalsOrTangents(
            std::string(R"({"alphaMode":")") + mode + R"(","alphaCutoff":0.7})"); }
        GpuScene scene;
        NullTextureManager textures;
        ECS ecs;
        loadGltf(path.string(), scene, textures, ecs);
        std::filesystem::remove(path);
        CHECK(scene.materials().back().alphaCutoff == doctest::Approx(std::string(mode) == "MASK" ? 0.7f : 0.0f));
    }
}

TEST_CASE("glTF implicit default material does not reuse a preceding explicit material") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(R"({"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}})"));
    auto primitive = model["meshes"][0]["primitives"][0];
    primitive.erase("material");
    model["meshes"][0]["primitives"].push_back(primitive);
    const auto path = std::filesystem::temp_directory_path() / "phosphor_default_material.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    const auto instances = std::as_const(ecs).getArray<MeshInstanceComponent>().data();
    REQUIRE(instances.size() == 2);
    const auto first = instances[0].materialIndex;
    const auto second = instances[1].materialIndex;
    REQUIRE(first != second);
    CHECK(scene.materials()[second].baseColor[1] == 1.0f);
    CHECK(scene.materials()[second].metallic == 1.0f);
    CHECK(scene.materials()[second].alphaCutoff == 0.0f);
}

TEST_CASE("glTF texture reuse keeps sRGB and linear interpretations distinct") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"normalTexture":{"index":0}})"));
    model["images"] = {{{"uri", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j4L8AAAAASUVORK5CYII="}}};
    model["textures"] = {{{"source",0}}};
    const auto path = std::filesystem::temp_directory_path() / "phosphor_texture_color_space.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    const auto& material = scene.materials().back();
    REQUIRE(material.baseColorTex != material.normalTex);
    CHECK(textures.uploads[material.baseColorTex].sRGB);
    CHECK_FALSE(textures.uploads[material.normalTex].sRGB);
}

namespace {
/// Why the file is refused; empty when it is loaded.
std::string refusalOf(const std::filesystem::path& path, GpuScene& scene, TextureManager& textures, ECS& ecs) {
    try {
        loadGltf(path.string(), scene, textures, ecs);
        return {};
    } catch (const std::runtime_error& refusal) {
        return refusal.what();
    }
}

bool loadModelJson(const nlohmann::json& model, GpuScene& scene, const char* name) {
    const auto path = std::filesystem::temp_directory_path() / name;
    { std::ofstream out(path); out << model; }
    NullTextureManager textures;
    ECS ecs;
    const std::string refusal = refusalOf(path, scene, textures, ecs);
    std::filesystem::remove(path);
    return refusal.empty();
}
const char* kTinyPng = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==";
} // namespace

TEST_CASE("glTF loader (F15): materials keep description, name and support report; core-only mask is empty") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"plain","pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}})"));
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_core_only.gltf"));
    REQUIRE(scene.materials().size() == 1);
    REQUIRE(scene.materialDescriptions().size() == 1);
    CHECK(featureMask(scene.materialDescriptions()[0]) == 0);
    CHECK(scene.materialNames()[0] == "plain");
    CHECK(scene.findMaterial("plain") == std::optional<u32>(0u));
    CHECK_FALSE(scene.findMaterial("nope").has_value());
    CHECK(scene.materialDescriptions()[0].base.baseColor[0] == 1.0f);
    REQUIRE(scene.materialSupport()[0].valid());
    CHECK(scene.materialSupport()[0].features.empty());
}

TEST_CASE("glTF loader (F15): extension materials are described and emissive strength is folded") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"coat","emissiveFactor":[1,0.5,0],"extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":1},
            "KHR_materials_emissive_strength":{"emissiveStrength":4}}})"));
    model["extensionsUsed"] = {"KHR_materials_clearcoat", "KHR_materials_emissive_strength", "KHR_materials_variants"};
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_ext.gltf"));
    CHECK(featureMask(scene.materialDescriptions()[0]) == featureBit(MaterialFeature::Clearcoat));
    CHECK(scene.materials()[0].emissive[0] == doctest::Approx(4.0f));
    CHECK(scene.materials()[0].emissive[1] == doctest::Approx(2.0f));
    REQUIRE(scene.assetUnknownExtensions().size() == 1);
    CHECK(scene.assetUnknownExtensions()[0] == "KHR_materials_variants");
}

TEST_CASE("glTF loader (F15): extensionsRequired with an unsupported extension is refused") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(R"({"name":"m"})"));
    model["extensionsUsed"]     = {"KHR_draco_mesh_compression"};
    model["extensionsRequired"] = {"KHR_draco_mesh_compression"};
    GpuScene scene;
    CHECK_FALSE(loadModelJson(model, scene, "phosphor_f15_required.gltf"));
    CHECK(scene.getMeshCount() == 0);
}

TEST_CASE("glTF loader (F15): a uniform KHR_texture_transform is baked into UV0") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"extensions":{"KHR_texture_transform":{"offset":[0.5,0.25],"scale":[2,3]}}}}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", kTinyPng}}});
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_uv_bake.gltf"));
    REQUIRE(scene.vertices().size() == 4);
    // Quad UVs (0,1) (1,1) (1,0) (0,0); uv' = offset + scale * uv.
    int seen = 0;
    for (const GPUVertex& v : scene.vertices()) {
        if (v.px == -1 && v.py == -1) { CHECK(v.u == doctest::Approx(0.5f)); CHECK(v.v == doctest::Approx(3.25f)); ++seen; }
        if (v.px == 1 && v.py == -1)  { CHECK(v.u == doctest::Approx(2.5f)); CHECK(v.v == doctest::Approx(3.25f)); ++seen; }
        if (v.px == 1 && v.py == 1)   { CHECK(v.u == doctest::Approx(2.5f)); CHECK(v.v == doctest::Approx(0.25f)); ++seen; }
        if (v.px == -1 && v.py == 1)  { CHECK(v.u == doctest::Approx(0.5f)); CHECK(v.v == doctest::Approx(0.25f)); ++seen; }
    }
    CHECK(seen == 4);
}

TEST_CASE("glTF loader (F15, ticket 22): per-slot transforms leave the UVs untouched and the material carries them") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"extensions":{"KHR_texture_transform":{"scale":[2,2]}}}},
            "normalTexture":{"index":0}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", kTinyPng}}});
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_uv_perslot.gltf"));
    for (const GPUVertex& v : scene.vertices()) CHECK((v.u == 0.0f || v.u == 1.0f));
    CHECK(analyzeTextureTransforms(scene.materialDescriptions()[0]).status == TextureTransformStatus::PerSlot);
    bool implemented = false;
    for (const auto& f : scene.materialSupport()[0].encodings)
        if (f.feature == "texture_transform") implemented = f.level == SupportLevel::Implemented;
    CHECK(implemented);
}

TEST_CASE("glTF loader (F15, ticket 22): the UV set every texture samples is copied into UV0; mixed sets are reported unsupported") {
    auto withSecondSet = [](const std::string& materialJson) {
        auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(materialJson));
        std::vector<unsigned char> bytes = quadBytes();
        const std::vector<float> uv1 = {0.25f, 0.75f, 0.5f, 0.75f, 0.5f, 0.25f, 0.25f, 0.25f};
        append(bytes, uv1); // 32 bytes at offset 92
        model["buffers"][0]["byteLength"] = 124;
        model["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64(bytes);
        model["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", 92}, {"byteLength", 32}});
        model["accessors"].push_back({{"bufferView", 3}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}});
        model["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = 3;
        model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
        model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", kTinyPng}}});
        return model;
    };
    SUBCASE("every texture on set 1 (no transform): UV0 := TEXCOORD_1") {
        auto model = withSecondSet(R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}},"normalTexture":{"index":0,"texCoord":1}})");
        GpuScene scene;
        REQUIRE(loadModelJson(model, scene, "phosphor_f15_uv_set1.gltf"));
        int seen = 0;
        for (const GPUVertex& v : scene.vertices()) {
            if (v.px == -1 && v.py == -1) { CHECK(v.u == doctest::Approx(0.25f)); CHECK(v.v == doctest::Approx(0.75f)); ++seen; }
            if (v.px == 1 && v.py == 1)   { CHECK(v.u == doctest::Approx(0.5f));  CHECK(v.v == doctest::Approx(0.25f)); ++seen; }
        }
        CHECK(seen == 2);
    }
    SUBCASE("a uniform transform on set 1 is baked into that set") {
        auto model = withSecondSet(R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1,"extensions":{"KHR_texture_transform":{"offset":[1,0]}}}}})");
        GpuScene scene;
        REQUIRE(loadModelJson(model, scene, "phosphor_f15_uv_set1_bake.gltf"));
        for (const GPUVertex& v : scene.vertices())
            if (v.px == -1 && v.py == -1) { CHECK(v.u == doctest::Approx(1.25f)); CHECK(v.v == doctest::Approx(0.75f)); }
    }
    SUBCASE("two sets inside one material: UV0 stays, the report says why") {
        auto model = withSecondSet(R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}},"normalTexture":{"index":0}})");
        GpuScene scene;
        REQUIRE(loadModelJson(model, scene, "phosphor_f15_uv_mixed.gltf"));
        for (const GPUVertex& v : scene.vertices()) CHECK((v.u == 0.0f || v.u == 1.0f));
        bool unsupported = false;
        for (const auto& f : scene.materialSupport()[0].encodings)
            if (f.feature == "texture_transform") unsupported = f.level == SupportLevel::Unsupported;
        CHECK(unsupported);
    }
}

TEST_CASE("glTF loader: a required extension not understood by this loader (KHR_texture_basisu) refuses the asset, an optional one loads") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"extensions":{"KHR_materials_transmission":{"transmissionFactor":0.5}}})"));
    model["extensionsUsed"] = {"KHR_materials_transmission"};
    SUBCASE("optional") {
        GpuScene scene;
        CHECK(loadModelJson(model, scene, "phosphor_f15_optional_transmission.gltf"));
    }
    SUBCASE("required") {
        // Every extension the loader parses is rendered since F16 ticket 29 (dispersion): a required extension it does not understand is
        // the refused case.
        model["extensionsUsed"] = {"KHR_texture_basisu"};
        model["extensionsRequired"] = {"KHR_texture_basisu"};
        const auto path = std::filesystem::temp_directory_path() / "phosphor_f16_required_basisu.gltf";
        { std::ofstream out(path); out << model; }
        GpuScene scene;
        NullTextureManager textures;
        ECS ecs;
        CHECK(refusalOf(path, scene, textures, ecs).find("KHR_texture_basisu (not understood by this loader)") != std::string::npos);
        std::filesystem::remove(path);
        CHECK(scene.getMeshCount() == 0);
    }
}

// ---------------------------------------------------------------------------
// Review (ticket 04): out-of-range input and once-per-material parsing.
// ---------------------------------------------------------------------------
namespace {
bool anyContains(const std::vector<std::string>& list, const std::string& needle) {
    for (const auto& s : list)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}
} // namespace

TEST_CASE("glTF loader: a negative emissiveStrength keeps the authored value but the GPU emissive is clamped to 0") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"neg","emissiveFactor":[1,0.5,0],"extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":-2}}})"));
    model["extensionsUsed"] = {"KHR_materials_emissive_strength"};
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_negative_emissive.gltf"));
    // description: authored -2 * (1, 0.5, 0)
    CHECK(scene.materialDescriptions()[0].base.emissive[0] == doctest::Approx(-2.0f));
    CHECK(scene.materialDescriptions()[0].base.emissive[1] == doctest::Approx(-1.0f));
    // GPU: never negative
    for (float e : scene.materials()[0].emissive) CHECK(e == 0.0f);
    CHECK(anyContains(scene.materialSupport()[0].warnings, "emissiveStrength"));
}

TEST_CASE("glTF loader: a negative texCoord is a warning listed in the support report") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"neg","pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":-1}}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", kTinyPng}}});
    GpuScene scene;
    REQUIRE(loadModelJson(model, scene, "phosphor_f15_negative_texcoord.gltf"));
    CHECK(anyContains(scene.materialSupport()[0].warnings, "negative texCoord"));
    CHECK(scene.materialDescriptions()[0].base.baseColorTexture.texCoord == 0u);
}

TEST_CASE("glTF loader: a texture index out of range is no texture, with a warning") {
    // textures[] has one entry; index 7 does not exist (core slot and extension slot).
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"oob","pbrMetallicRoughness":{"baseColorTexture":{"index":7}},
            "extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":1,"clearcoatTexture":{"index":9}}}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", kTinyPng}}});
    GpuScene scene;
    NullTextureManager textures;
    const auto path = std::filesystem::temp_directory_path() / "phosphor_f15_oob_texture.gltf";
    { std::ofstream out(path); out << model; }
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    const auto& d = scene.materialDescriptions()[0];
    CHECK_FALSE(d.base.baseColorTexture.present());
    REQUIRE(d.clearcoat.has_value());
    CHECK_FALSE(d.clearcoat->factorTexture.present());
    // The GPU record binds the documented default of the slot.
    CHECK(scene.materials()[0].baseColorTex == textures.getDefaultWhite());
    CHECK(anyContains(scene.materialSupport()[0].warnings, "baseColorTexture"));
    CHECK(anyContains(scene.materialSupport()[0].warnings, "clearcoatTexture"));
}

TEST_CASE("glTF loader: each material is parsed once, however many primitives use it") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(R"({"name":"shared"})"));
    auto primitive = model["meshes"][0]["primitives"][0];
    model["meshes"][0]["primitives"].push_back(primitive);
    model["meshes"][0]["primitives"].push_back(primitive);
    model["materials"].push_back(nlohmann::json::parse(R"({"name":"unused"})"));
    model["nodes"].push_back({{"mesh", 0}});
    model["scenes"][0]["nodes"].push_back(1);
    const auto path = std::filesystem::temp_directory_path() / "phosphor_f15_parse_once.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    CHECK(ecs.entityCount() == 6); // two nodes x three primitives
    CHECK(scene.materials().size() == 1);
}

// ---------------------------------------------------------------------------
// Textures and refusals.
// ---------------------------------------------------------------------------
namespace {
// An RGBA PNG of 8 or 16 bits with uncompressed deflate blocks. stb_image checks neither the CRCs nor the Adler sum.
void writePng(const std::filesystem::path& path, u32 width, u32 height, u32 depth, const std::vector<u16>& samples) {
    const auto big = [](std::vector<u8>& out, u32 v, u32 bytes) {
        while (bytes--) out.push_back(static_cast<u8>(v >> (8 * bytes)));
    };
    std::vector<u8> rows;
    for (size_t i = 0; i < samples.size(); ++i) {
        if (i % (width * 4) == 0) rows.push_back(0); // filter: none
        big(rows, samples[i], depth / 8);
    }
    std::vector<u8> deflate{0x78, 0x01};
    for (size_t at = 0; at < rows.size(); at += 0xFFFF) {
        const u32 size = static_cast<u32>(std::min<size_t>(0xFFFF, rows.size() - at));
        deflate.push_back(at + size == rows.size() ? 1 : 0); // last block, stored
        for (const u32 v : {size, ~size}) deflate.insert(deflate.end(), {static_cast<u8>(v), static_cast<u8>(v >> 8)});
        deflate.insert(deflate.end(), rows.begin() + static_cast<std::ptrdiff_t>(at),
                       rows.begin() + static_cast<std::ptrdiff_t>(at + size));
    }
    big(deflate, 0, 4);

    std::vector<u8> png{137, 80, 78, 71, 13, 10, 26, 10};
    const auto chunk = [&](const char* type, const std::vector<u8>& data) {
        big(png, static_cast<u32>(data.size()), 4);
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        big(png, 0, 4);
    };
    std::vector<u8> header;
    big(header, width, 4);
    big(header, height, 4);
    header.insert(header.end(), {static_cast<u8>(depth), 6, 0, 0, 0});
    chunk("IHDR", header);
    chunk("IDAT", deflate);
    chunk("IEND", {});
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
}
} // namespace

TEST_CASE("rf.12.png16: a 16-bit image is rounded to 8 bits, an 8-bit one is passed through") {
    const auto dir = std::filesystem::temp_directory_path() / "phosphor_png16";
    std::filesystem::create_directories(dir);
    writePng(dir / "normal.png", 1, 1, 16, {0x8000, 0x8000, 0xFFFF, 0xFFFF});
    std::vector<u16> ramp(65536); // every 16-bit value once
    for (size_t i = 0; i < ramp.size(); ++i) ramp[i] = static_cast<u16>(i);
    writePng(dir / "ramp.png", 128, 128, 16, ramp);
    writePng(dir / "bytes.png", 1, 1, 8, {1, 2, 3, 4});

    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"normalTexture":{"index":0},"pbrMetallicRoughness":{"baseColorTexture":{"index":1}},"emissiveTexture":{"index":2}})"));
    model["textures"] = {{{"source", 0}}, {{"source", 1}}, {{"source", 2}}};
    model["images"] = {{{"uri", "normal.png"}}, {{"uri", "ramp.png"}}, {{"uri", "bytes.png"}}};
    { std::ofstream out(dir / "model.gltf"); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf((dir / "model.gltf").string(), scene, textures, ecs);
    std::filesystem::remove_all(dir);

    const GPUMaterial& material = scene.materials()[0];
    CHECK(textures.uploads.at(material.normalTex).rgba == std::vector<u8>{128, 128, 255, 255});
    CHECK(textures.uploads.at(material.emissiveTex).rgba == std::vector<u8>{1, 2, 3, 4});
    const std::vector<u8>& narrowed = textures.uploads.at(material.baseColorTex).rgba;
    REQUIRE(narrowed.size() == ramp.size());
    size_t misrounded = 0;
    // 65535 = 255 * 257: the nearest 8-bit value is within half of 257.
    for (size_t i = 0; i < ramp.size(); ++i) misrounded += std::abs(narrowed[i] * 257 - static_cast<int>(i)) > 128;
    CHECK(misrounded == 0);
}

TEST_CASE("rf.12.missing_texture_per_slot: a missing image leaves every slot on its own default") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"name":"missing","normalTexture":{"index":0},"occlusionTexture":{"index":0},"emissiveTexture":{"index":0},
            "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", "phosphor_no_such_image.png"}}});
    const auto path = std::filesystem::temp_directory_path() / "phosphor_missing_texture.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);

    const GPUMaterial& material = scene.materials()[0];
    CHECK(material.baseColorTex == textures.getDefaultWhite());
    CHECK(material.metallicRoughnessTex == textures.getDefaultMR());
    CHECK(material.normalTex == textures.getDefaultNormal());
    CHECK(material.occlusionTex == textures.getDefaultWhite());
    CHECK(material.emissiveTex == textures.getDefaultWhite());
    for (const char* slot : {"baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture",
                             "emissiveTexture"})
        CHECK_MESSAGE(anyContains(scene.materialSupport()[0].warnings, slot), slot);
}

namespace {
namespace fs = std::filesystem;

// An empty directory; it and any change of the current one are undone at the end.
struct TemporaryDirectory {
    fs::path root;
    fs::path cwd = fs::current_path();

    explicit TemporaryDirectory(const char* name) : root(fs::temp_directory_path() / name) {
        fs::remove_all(root);
        fs::create_directories(root);
    }
    ~TemporaryDirectory() {
        fs::current_path(cwd);
        fs::remove_all(root);
    }
};

// An asset directory next to an outside one.  The files outside are as valid as those inside, so a wrong path that is
// followed shows in what is loaded.
struct UriSandbox : TemporaryDirectory {
    explicit UriSandbox(bool image) : TemporaryDirectory("phosphor_uri_sandbox") {
        fs::create_directories(root / "asset" / "data");
        fs::create_directories(root / "outside");
        for (const char* name : {"quad", "a+b", "c d", "50%", "e%20f", "g%2z"}) put(root / "asset" / "data" / name, image, 1);
        put(root / "outside" / "secret", image, 9);
        fs::create_directory_symlink(root / "outside", root / "asset" / "link");
        fs::create_directory_symlink(root / "outside", root / "asset" / "ra%77"); // the URI ra%77 names "raw"
        fs::create_symlink("loop", root / "asset" / "loop");
    }
    static void put(const fs::path& path, bool image, u16 texel) {
        if (image) return writePng(path, 1, 1, 8, {texel, texel, texel, 255});
        const std::vector<unsigned char> bytes = quadBytes();
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), std::ssize(bytes));
    }
};

// What becomes of a URI, besides the text of a refusal.
const std::string kLoaded = "loaded", kMissing = "missing";

std::string uriOutcome(const fs::path& model, bool image) {
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    const std::string refusal = refusalOf(model, scene, textures, ecs);
    if (refusal.find("File not found") != std::string::npos) return kMissing; // tinygltf's words for a buffer
    if (!refusal.empty()) return refusal;
    if (!image) return kLoaded;
    const u32 bound = scene.materials()[0].baseColorTex;
    if (bound == textures.getDefaultWhite()) return kMissing;
    return textures.uploads.at(bound).rgba[0] == 1 ? kLoaded : "read outside the asset directory";
}
} // namespace

TEST_CASE("rf.sc01.external_uris: a URI is decoded once and names a file of the asset directory, or the glTF is refused") {
    struct Case { std::string uri, outcome; };
    for (const bool image : {false, true}) {
        const UriSandbox box(image);
        const std::vector<Case> cases = {
            {"data/quad", kLoaded},
            {"./data/quad", kLoaded},
            {"data%2Fquad", kLoaded},
            {"data/a+b", kLoaded}, // only a form encodes a space as '+'
            {"data/c%20d", kLoaded},
            {"data/e%2520f", kLoaded},
            {"data/qua%64", kLoaded},
            {"data/50%", kLoaded}, // not an escape
            {"data/g%2z", kLoaded}, // nor is half of one
            {"data/absent", kMissing},
            {"secret", kMissing},       // in the current directory
            {"ra%77/secret", kMissing}, // the undecoded name leads outside
            {"../outside/secret", "../outside/secret' contains a '..' segment"},
            {"%2e%2e/outside/secret", "../outside/secret' contains a '..' segment"},
            {"data/../../outside/secret", "data/../../outside/secret' contains a '..' segment"},
            {"data\\..\\..\\outside\\secret", "contains a '..' segment"},
            {(box.root / "outside" / "secret").string(), "is absolute or has a scheme"},
            {"\\\\server\\share\\secret", "is absolute or has a scheme"},
            {"C:/secret", "C:/secret' is absolute or has a scheme"},
            {"file:secret", "file:secret' is absolute or has a scheme"},
            {"http://example.com/secret", "http://example.com/secret' is absolute or has a scheme"},
            {"link/secret", "link/secret' resolves outside the asset directory"},
            {"loop/secret", "symbolic links"}, // the words of the system for a path without an end
            {"data/quad%00.bin", "data/quad%00.bin' contains a NUL byte"},
        };
        for (const Case& c : cases) {
            auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}})"));
            model["textures"] = {{{"source", 0}}};
            model["images"]   = {{{"uri", image ? c.uri : kTinyPng}}};
            if (!image) model["buffers"][0]["uri"] = c.uri;
            { std::ofstream(box.root / "asset" / "model.gltf") << model; }
            // The glTF named by a path, then by its bare name.
            for (const auto& [directory, path] : {std::pair{box.root / "outside", box.root / "asset" / "model.gltf"},
                                                  std::pair{box.root / "asset", fs::path("model.gltf")}}) {
                CAPTURE(image);
                CAPTURE(c.uri);
                CAPTURE(path.string());
                fs::current_path(directory);
                const std::string outcome = uriOutcome(path, image);
                CHECK_MESSAGE(outcome.find(c.outcome) != std::string::npos, outcome);
            }
        }
    }
}

TEST_CASE("rf.12.error_reason: a missing default scene is named and leaves the scene untouched") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents());
    std::string expected;
    SUBCASE("no scenes") {
        model.erase("scene");
        model["scenes"] = nlohmann::json::array();
        expected = "scene 0 does not exist (the file has 0)";
    }
    SUBCASE("index out of range") {
        model["scene"] = 5;
        expected = "scene 5 does not exist (the file has 1)";
    }
    model["extensionsUsed"] = {"VENDOR_unknown"};
    const auto path = std::filesystem::temp_directory_path() / "phosphor_no_scenes.gltf";
    { std::ofstream out(path); out << model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    CHECK(refusalOf(path, scene, textures, ecs).find(expected) != std::string::npos);
    std::filesystem::remove(path);
    CHECK(scene.assetUnknownExtensions().empty());
    CHECK(scene.getMeshCount() == 0);
}

namespace {
using nlohmann::json;

// The quad with NORMAL and TANGENT as well: nothing is generated, so the loaded vertices keep the file's order.
struct FullQuad {
    json model = json::parse(quadWithoutNormalsOrTangents());
    std::vector<unsigned char> bytes = quadBytes();
    json& attributes() { return model["meshes"][0]["primitives"][0]["attributes"]; }

    FullQuad() {
        attributes()["NORMAL"]  = add<float>({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, 5126, "VEC3", 4);
        attributes()["TANGENT"] = add<float>({1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1}, 5126, "VEC4", 4);
    }
    // Appends a buffer view and an accessor over `values`; returns the accessor index.
    template <typename T>
    size_t add(const std::vector<T>& values, int componentType, const char* type, size_t count) {
        const size_t at = bytes.size();
        append(bytes, values);
        model["buffers"][0] = {{"byteLength", bytes.size()}, {"uri", "data:application/octet-stream;base64," + base64(bytes)}};
        model["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", at}, {"byteLength", bytes.size() - at}});
        model["accessors"].push_back({{"bufferView", model["bufferViews"].size() - 1}, {"componentType", componentType},
                                      {"count", count}, {"type", type}});
        return model["accessors"].size() - 1;
    }
    // Hangs the node of the quad below a light and another light below it.
    void putBetweenLights(const char* type) {
        const json light = {{"extensions", {{"KHR_lights_punctual", {{"light", 0}}}}}};
        model["extensions"] = {{"KHR_lights_punctual", {{"lights", {{{"type", type}, {"spot", json::object()}}}}}}};
        model["nodes"]      = {light, {{"mesh", 0}, {"children", {2}}}, light};
        model["nodes"][0]["children"] = {1};
    }
    // Gives the quad a material that turns its UVs by a quarter.
    void turnUvs() {
        model["materials"] = json::parse(R"([{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"extensions":{
            "KHR_texture_transform":{"rotation":1.57079632679}}}}}])");
        model["textures"] = {{{"source", 0}}};
        model["images"]   = {{{"uri", kTinyPng}}};
        model["meshes"][0]["primitives"][0]["material"] = 0;
    }
};
} // namespace

TEST_CASE("rf.11.uv_normalised") {
    FullQuad quad;
    SUBCASE("unsigned short") {
        quad.attributes()["TEXCOORD_0"] = quad.add<u16>({0, 65535, 65535, 65535, 65535, 0, 0, 0}, 5123, "VEC2", 4);
    }
    SUBCASE("unsigned byte") {
        quad.attributes()["TEXCOORD_0"] = quad.add<u8>({0,   255, 7, 7, 255, 255, 7, 7,
                                                        255, 0,   7, 7, 0,   0,   7, 7}, 5121, "VEC2", 4);
        quad.model["bufferViews"].back()["byteStride"] = 4;
    }
    quad.model["accessors"].back()["normalized"] = true;
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_uv_normalised.gltf"));
    REQUIRE(scene.vertices().size() == 4);
    const float expected[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    for (size_t i = 0; i < 4; ++i) {
        CHECK(scene.vertices()[i].u == expected[i][0]);
        CHECK(scene.vertices()[i].v == expected[i][1]);
    }
}

TEST_CASE("rf.11.uv_float_unchanged") {
    FullQuad quad;
    const std::vector<float> uvs = {0.1f, 0.7f, -2.5f, 1e-7f, 3.25f, 0.3f, 1.0f / 3.0f, 0.9f};
    quad.attributes()["TEXCOORD_0"] = quad.add(uvs, 5126, "VEC2", 4);
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_uv_float.gltf"));
    REQUIRE(scene.vertices().size() == 4);
    for (size_t i = 0; i < 4; ++i) CHECK(std::memcmp(&scene.vertices()[i].u, &uvs[2 * i], 2 * sizeof(float)) == 0);
}

TEST_CASE("glTF loader: supplied tangents turn with the UVs that a shared transform is baked into") {
    FullQuad quad;
    quad.turnUvs();
    json& primitives = quad.model["meshes"][0]["primitives"];
    primitives.push_back(primitives[0]);
    primitives[1]["attributes"].erase("TEXCOORD_0"); // no UVs to turn: the tangents stay
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_tangent_bake.gltf"));
    REQUIRE(scene.vertices().size() == 8);
    for (size_t i = 0; i < 8; ++i) {
        CAPTURE(i);
        const GPUVertex& v = scene.vertices()[i];
        const glm::vec4 tangent(v.tx, v.ty, v.tz, v.tw);
        if (i < 4) {
            CHECK(v.u == doctest::Approx((v.py - 1) / 2)); // the turned U grows with y
            CHECK(glm::length(tangent - glm::vec4(0, 1, 0, 1)) < 1e-6f);
        } else {
            CHECK(tangent == glm::vec4(1, 0, 0, 1));
        }
    }
}

TEST_CASE("glTF loader: without normals the supplied tangents stay as they are under a shared transform") {
    FullQuad quad;
    quad.turnUvs();
    quad.attributes().erase("NORMAL");
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_tangent_without_normal.gltf"));
    REQUIRE(scene.vertices().size() == 4);
    for (const GPUVertex& v : scene.vertices()) {
        CHECK(v.u == doctest::Approx((v.py - 1) / 2)); // the UVs are turned
        CHECK(glm::vec4(v.tx, v.ty, v.tz, v.tw) == glm::vec4(1, 0, 0, 1));
        CHECK(glm::vec3(v.nx, v.ny, v.nz) == glm::vec3(0, 0, 1)); // generated
    }
}

TEST_CASE("rf.11.stride") {
    FullQuad quad;
    // Position and normal interleaved in one view.
    const size_t position = quad.add<float>({-1, -1, 0, 0, 0, 1, 1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, -1, 1, 0, 0, 0, 1},
                                            5126, "VEC3", 4);
    quad.model["bufferViews"].back()["byteStride"] = 24;
    json normal = quad.model["accessors"][position];
    normal["byteOffset"] = 12;
    quad.model["accessors"].push_back(normal);
    quad.attributes()["POSITION"] = position;
    quad.attributes()["NORMAL"]   = position + 1;
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_stride.gltf"));
    REQUIRE(scene.vertices().size() == 4);
    const float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (size_t i = 0; i < 4; ++i) {
        const GPUVertex& v = scene.vertices()[i];
        CHECK(v.px == corners[i][0]);
        CHECK(v.py == corners[i][1]);
        CHECK(v.pz == 0.0f);
        CHECK(v.nz == 1.0f);
    }
}

TEST_CASE("rf.11.unreadable_stream") {
    FullQuad quad;
    json& position = quad.model["accessors"][0];
    size_t meshes = 0; // an unreadable POSITION skips the primitive
    SUBCASE("no buffer view") { position.erase("bufferView"); }
    SUBCASE("sparse") {
        position["sparse"] = {{"count", 1}, {"indices", {{"bufferView", 2}, {"componentType", 5123}}}, {"values", {{"bufferView", 0}}}};
    }
    SUBCASE("past the end of the buffer") { position["count"] = 1000; }
    SUBCASE("a count whose size in bytes wraps") { position["count"] = (u64{1} << 62) + 1; }
    SUBCASE("one element past the end of the buffer") {
        quad.attributes()["POSITION"] = quad.add<float>({-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0}, 5126, "VEC3", 5);
    }
    SUBCASE("a start past the end of the buffer") { position["byteOffset"] = quad.bytes.size() + 4; }
    SUBCASE("an accessor index past the last") { quad.attributes()["POSITION"] = 99; }
    SUBCASE("a negative accessor index") { quad.attributes()["POSITION"] = -1; }
    SUBCASE("a buffer view over a missing buffer") { quad.model["bufferViews"][0]["buffer"] = 7; }
    SUBCASE("an optional stream shorter than POSITION is ignored") {
        quad.model["accessors"][quad.attributes()["NORMAL"].get<size_t>()]["count"] = 3; // flat ones are generated
        quad.attributes().erase("TEXCOORD_0");
        meshes = 1;
    }
    SUBCASE("past the end of its view, inside the buffer") { quad.model["bufferViews"][0]["byteLength"] = 36; }
    SUBCASE("a view past the end of the buffer") { quad.model["bufferViews"][0]["byteLength"] = quad.bytes.size() + 1; }
    SUBCASE("not float") { position["componentType"] = 5123; }
    SUBCASE("integers marked normalised, which only texture coordinates and colours may be") {
        quad.attributes()["POSITION"] = quad.add<u16>({0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, 5123, "VEC3", 4);
        quad.model["accessors"].back()["normalized"] = true;
    }
    SUBCASE("a frame in integers marked normalised is ignored") {
        quad.attributes()["NORMAL"]  = quad.add<u16>({65535, 0, 0, 65535, 0, 0, 65535, 0, 0, 65535, 0, 0}, 5123, "VEC3", 4);
        quad.model["accessors"].back()["normalized"] = true;
        quad.attributes()["TANGENT"] = quad.add<u16>({0, 0, 65535, 65535, 0, 0, 65535, 65535, 0, 0, 65535, 65535, 0, 0, 65535, 65535}, 5123, "VEC4", 4);
        quad.model["accessors"].back()["normalized"] = true;
        quad.attributes().erase("TEXCOORD_0");
        meshes = 1;
    }
    SUBCASE("an unreadable optional stream is only ignored") {
        quad.model["accessors"][1]["componentType"] = 5123; // TEXCOORD_0, integers that are not marked normalised
        meshes = 1;
    }
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_unreadable.gltf"));
    REQUIRE(scene.getMeshCount() == meshes);
    for (const GPUVertex& v : scene.vertices()) {
        CHECK(v.u == 0.0f);
        CHECK(v.v == 0.0f);
        CHECK(v.nz == 1.0f);
        CHECK(v.tz == 0.0f);
    }
}

TEST_CASE("rf.11.index_range") {
    FullQuad quad;
    json& primitive = quad.model["meshes"][0]["primitives"][0];
    SUBCASE("an index outside the vertices") { primitive["indices"] = quad.add<u16>({0, 1, 2, 0, 2, 4}, 5123, "SCALAR", 6); }
    SUBCASE("a component type that cannot index") { quad.model["accessors"][2]["componentType"] = 5122; }
    SUBCASE("no buffer view") { quad.model["accessors"][2].erase("bufferView"); }
    SUBCASE("past the end of the view, inside the buffer") { quad.model["bufferViews"][2]["byteLength"] = 6; }
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_index_range.gltf"));
    CHECK(scene.getMeshCount() == 0);
}

TEST_CASE("rf.11.incomplete_triangle") {
    FullQuad quad;
    size_t expected = 0;
    SUBCASE("the last triangle is dropped") {
        quad.model["accessors"][2]["count"] = 4;
        expected = 3;
    }
    SUBCASE("no triangle is left") { quad.model["accessors"][2]["count"] = 2; }
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_incomplete_triangle.gltf"));
    CHECK(scene.indices().size() == expected);
    CHECK(scene.getMeshCount() == (expected ? 1 : 0));
}

TEST_CASE("rf.19.gltf-refuses-file") {
    // One primitive that fits, one of 65,537 separate triangles cooked one per meshlet, one that fits.
    FullQuad quad;
    std::vector<float> positions;
    for (u32 i = 0; i <= MESHLET_MAX_PER_MESH; ++i) {
        const float x = static_cast<float>(i);
        positions.insert(positions.end(), {x, 0, 0, x + 0.5f, 0, 0, x, 1, 0});
    }
    json& primitives = quad.model["meshes"][0]["primitives"];
    const json small = primitives[0];
    primitives.push_back({{"attributes", {{"POSITION", quad.add(positions, 5126, "VEC3", positions.size() / 3)}}}});
    primitives.push_back(small);
    quad.putBetweenLights("point");
    const auto path = std::filesystem::temp_directory_path() / "phosphor_meshlet_limit.gltf";
    { std::ofstream out(path); out << quad.model; }

    GpuScene scene;
    MeshletBuildOptions cook;
    cook.maxTriangles = 1;
    scene.setMeshletOptions(cook, MESHLET_MAX_PER_MESH);
    NullTextureManager textures;
    ECS ecs;
    const EntityID earlier = ecs.createEntity();
    const std::string refusal = refusalOf(path, scene, textures, ecs);
    std::filesystem::remove(path);

    CHECK(refusal.starts_with("refusing to load glTF " + path.string() + ": "));
    CHECK(refusal.find("65537 meshlets") != std::string::npos);
    CHECK(refusal.find("at most 65536") != std::string::npos);
    CHECK(scene.getMeshCount() == 1); // nothing is uploaded after the refusal
    CHECK(ecs.entityCount() == 1);
    ecs.addComponent(earlier, TransformComponent{}); // throws for a destroyed entity
}

TEST_CASE("rf.19.any_error: an error of any type refuses the file") {
    struct : TextureManager {
        u32 textureCount() const override { return 0; }
        u32 createTexture(const u8*, u32, u32, bool) override { throw std::logic_error("no device"); }
    } textures;
    FullQuad quad;
    quad.putBetweenLights("point");
    quad.model["images"]    = {{{"uri", kTinyPng}}};
    quad.model["textures"]  = {{{"source", 0}}};
    quad.model["materials"] = {{{"normalTexture", {{"index", 0}}}}};
    quad.model["meshes"][0]["primitives"][0]["material"] = 0;
    const auto path = std::filesystem::temp_directory_path() / "phosphor_any_error.gltf";
    { std::ofstream(path) << quad.model; }
    GpuScene scene;
    ECS ecs;
    CHECK(refusalOf(path, scene, textures, ecs) == "refusing to load glTF " + path.string() + ": no device");
    std::filesystem::remove(path);
    CHECK(ecs.entityCount() == 0);
}

TEST_CASE("rf.sc08.entities: a load returns the entities of its file, in the order of the nodes") {
    FullQuad quad;
    quad.putBetweenLights("spot");
    const auto path = std::filesystem::temp_directory_path() / "phosphor_entities.gltf";
    { std::ofstream(path) << quad.model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    ecs.createEntity();
    const std::vector<EntityID> entities = loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    REQUIRE(entities.size() == 3);
    CHECK(ecs.hasComponent<LightComponent>(entities[0]));
    CHECK(ecs.hasComponent<MeshInstanceComponent>(entities[1]));
    CHECK(ecs.hasComponent<LightComponent>(entities[2]));
    CHECK(ecs.entityCount() == 4);
}

TEST_CASE("rf.sc08.viewer: the first default asset that loads is the scene, a refused required one gives the reason") {
    const TemporaryDirectory directory("phosphor_viewer_assets");
    fs::create_directories(directory.root / "assets" / "sponza");
    FullQuad quad;
    json& primitives = quad.model["meshes"][0]["primitives"];
    json twoTriangles = primitives[0];
    primitives[0]["indices"] = quad.add<u16>({0, 1, 2}, 5123, "SCALAR", 3);
    primitives[0]["material"] = 0;
    quad.model["materials"] = {{{"name", "rock"}, {"pbrMetallicRoughness", {{"roughnessFactor", 0.75}}}}};
    for (const char* asset : {"assets/sponza/Sponza.gltf", "assets/FlightHelmet.gltf"}) std::ofstream(directory.root / asset) << quad.model;
    quad.model["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = 0.25;
    primitives.push_back(twoTriangles);
    { std::ofstream(directory.root / "assets/Sponza.gltf") << quad.model; }

    GpuScene scene;
    MeshletBuildOptions cook;
    cook.maxTriangles = 1;
    scene.setMeshletOptions(cook, 1);
    NullTextureManager textures;
    ECS ecs;
    fs::current_path(directory.root);
    SceneViewer viewer;
    viewer.setup(ecs, scene, textures);
    CHECK(std::string(viewer.assetSource()) == "assets/sponza/Sponza.gltf");
    const std::optional<u32> rock = scene.findMaterial("rock");
    REQUIRE(rock.has_value());
    CHECK(scene.materials()[*rock].roughness == 0.75f);

    CHECK_THROWS_WITH_AS(SceneViewer("assets/Sponza.gltf").setup(ecs, scene, textures),
                         doctest::Contains("refusing to load glTF assets/Sponza.gltf: GpuScene::uploadMesh: the mesh cooks into 2 meshlets"), std::runtime_error);
    CHECK_THROWS_WITH_AS(SceneViewer("procedural", "edits.json").setup(ecs, scene, textures),
                         "--material-overrides needs a loaded glTF scene: edits.json", std::runtime_error);
}

TEST_CASE("rf.sc08.viewer_light: a file is lit by its own lights, or by the sun of the declared rig") {
    FullQuad quad;
    quad.model["extensions"] = {{"KHR_lights_punctual", {{"lights", {{{"type", "point"}}}}}}};
    quad.model["nodes"][0]["extensions"] = {{"KHR_lights_punctual", {{"light", 0}}}};
    const auto path = std::filesystem::temp_directory_path() / "phosphor_viewer_light.gltf";
    { std::ofstream(path) << quad.model; }
    for (const bool rig : {false, true}) {
        CAPTURE(rig);
        GpuScene scene;
        NullTextureManager textures;
        ECS ecs;
        SceneViewer viewer(path.string(), "", CorpusRigRequest{.enabled = rig});
        CHECK(viewer.getDefaultCamera().position == glm::vec3(0.0f, 4.0f, 10.0f)); // nothing is loaded yet
        viewer.setup(ecs, scene, textures);
        const auto lights = std::as_const(ecs).getArray<LightComponent>().data();
        REQUIRE(lights.size() == 1);
        CHECK(lights[0].type == (rig ? LightType::Directional : LightType::Point));
        const CorpusRigView view = frameCorpusRig({-1, -1, 0}, {1, 1, 0}, 0.0f, 0.0f, glm::radians(60.0f), CorpusRigRequest{}.aspect);
        CHECK(viewer.getDefaultCamera().position == (rig ? view.position : glm::vec3(0.0f, 3.0f, 0.0f)));
    }
    std::filesystem::remove(path);
}

TEST_CASE("rf.sc02.index_out_of_range: a mesh or a material that does not exist is skipped, like a missing node") {
    bool material = false;
    SUBCASE("mesh") {}
    SUBCASE("material") { material = true; }
    for (const int bad : {1, 2, 1'000'000'000}) { // the file has one mesh and one material
        CAPTURE(bad);
        FullQuad quad;
        if (!material) {
            quad.model["nodes"] = {{{"mesh", 0}}, {{"mesh", bad}, {"children", {2}}}, {{"mesh", 0}}};
            quad.model["scenes"][0]["nodes"] = {0, 1};
        } else {
            quad.model["materials"] = {{{"pbrMetallicRoughness", {{"baseColorFactor", {0, 1, 0, 1}}}}}};
            json& primitives = quad.model["meshes"][0]["primitives"];
            primitives.push_back(primitives[0]);
            primitives[1]["material"] = bad; // the implicit default, as for primitives[0]
        }
        const auto path = std::filesystem::temp_directory_path() / "phosphor_index_out_of_range.gltf";
        { std::ofstream(path) << quad.model; }
        GpuScene scene;
        NullTextureManager textures;
        ECS ecs;
        CHECK(refusalOf(path, scene, textures, ecs) == "");
        std::filesystem::remove(path);
        CHECK(ecs.entityCount() == 2);
        REQUIRE(scene.materials().size() == 1);
        CHECK(scene.materials()[0].baseColor[0] == 1.0f);
    }
}

TEST_CASE("rf.sc09.skipped_primitive_adds_no_material") {
    FullQuad quad;
    quad.model["materials"] = {{{"name", "unused"}}, {{"name", "drawn"}}};
    json& primitives = quad.model["meshes"][0]["primitives"];
    primitives[0]["material"] = 1;
    json skipped = primitives[0];
    skipped["material"] = 0;
    SUBCASE("without positions") { skipped["attributes"].erase("POSITION"); }
    SUBCASE("with unusable indices") { skipped["indices"] = quad.add<u16>({0, 1, 4}, 5123, "SCALAR", 3); }
    primitives.insert(primitives.begin(), skipped);
    GpuScene scene;
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_skipped_primitive.gltf"));
    CHECK(scene.getMeshCount() == 1);
    CHECK(scene.materialNames() == std::vector<std::string>{"drawn"});
}

TEST_CASE("rf.sc09.own_material: the texture coordinates follow the material of their primitive") {
    FullQuad quad;
    quad.model["images"]    = {{{"uri", kTinyPng}}};
    quad.model["textures"]  = {{{"source", 0}}};
    quad.model["materials"] = json::parse(
        R"([{"normalTexture":{"index":0,"extensions":{"KHR_texture_transform":{"offset":[5,0]}}}}, {}])");
    json& primitives = quad.model["meshes"][0]["primitives"];
    primitives.push_back(primitives[0]);
    primitives[0]["material"] = 0;
    primitives[1]["material"] = 1;
    GpuScene scene;
    scene.addMaterial(GPUMaterial{}); // an index of the file is not one of the scene
    REQUIRE(loadModelJson(quad.model, scene, "phosphor_own_material.gltf"));
    REQUIRE(scene.vertices().size() == 8);
    const float u[] = {5, 6, 6, 5, 0, 1, 1, 0};
    for (size_t i = 0; i < 8; ++i) CHECK(scene.vertices()[i].u == u[i]);
}

TEST_CASE("rf.sc15.node_transform: translation * rotation * scale, an absent part is the identity") {
    std::minstd_rand random(15);
    std::uniform_real_distribution<float> value(-3.0f, 3.0f);
    FullQuad quad;
    quad.model["nodes"] = json::array();
    quad.model["scenes"][0]["nodes"] = json::array();
    std::vector<glm::mat4> expected;
    for (u32 i = 0; i < 64; ++i) { // the 8 combinations of parts, 8 times
        const glm::vec3 t(value(random), value(random), value(random)), s(value(random), value(random), value(random));
        const glm::quat q = glm::normalize(glm::quat(value(random), value(random), value(random), value(random)));
        json node = {{"mesh", 0}};
        glm::mat4 local{1.0f};
        if (i & 1u) {
            node["translation"] = {t.x, t.y, t.z};
            local = glm::translate(local, t);
        }
        if (i & 2u) {
            node["rotation"] = {q.x, q.y, q.z, q.w};
            local = local * glm::mat4_cast(q);
        }
        if (i & 4u) {
            node["scale"] = {s.x, s.y, s.z};
            local = local * glm::scale(glm::mat4{1.0f}, s);
        }
        quad.model["nodes"].push_back(node);
        quad.model["scenes"][0]["nodes"].push_back(i);
        expected.push_back(local);
    }
    const auto path = std::filesystem::temp_directory_path() / "phosphor_node_transform.gltf";
    { std::ofstream(path) << quad.model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    const std::vector<EntityID> entities = loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    REQUIRE(entities.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        CAPTURE(i);
        CHECK(ecs.getComponent<TransformComponent>(entities[i]).local == expected[i]);
    }
}

TEST_CASE("rf.11.node_cycle") {
    FullQuad quad;
    quad.model["nodes"] = {{{"mesh", 0}, {"children", {1, 7}}}, {{"mesh", 0}, {"children", {0}}}};
    quad.model["scenes"][0]["nodes"] = {0, 9};
    const auto path = std::filesystem::temp_directory_path() / "phosphor_node_cycle.gltf";
    { std::ofstream out(path); out << quad.model; }
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    loadGltf(path.string(), scene, textures, ecs);
    std::filesystem::remove(path);
    CHECK(ecs.entityCount() == 2);
}
