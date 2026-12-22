#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "scene/components.h"
#include "scene/gltf_loader.h"
#include "renderer/material_description.h"
#include "renderer/meshlet_layout.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "scene/gltf_contained_fs.h"
#include <tiny_gltf.h>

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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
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
        textures.createDefaultTextures();
        ECS ecs;
        GltfLoader loader(scene, textures, ecs);
        REQUIRE(loader.loadFromFile(path.string()));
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    REQUIRE(loader.createdEntities().size() == 4);
    REQUIRE(scene.getMeshCount() == 2);
    for (size_t i = 0; i < 4; ++i) {
        const auto id = loader.createdEntities()[i];
        const auto& instance = ecs.getComponent<MeshInstanceComponent>(id);
        const auto& material = scene.materials()[instance.materialIndex];
        CHECK(material.baseColor[0] == (i % 2 == 0 ? 1.0f : 0.0f));
        CHECK(material.baseColor[1] == (i % 2 == 0 ? 0.0f : 1.0f));
        if (i >= 2) {
            const auto& matrix = ecs.getComponent<TransformComponent>(id).worldMatrix;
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
        textures.createDefaultTextures();
        ECS ecs;
        GltfLoader loader(scene, textures, ecs);
        REQUIRE(loader.loadFromFile(path.string()));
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    REQUIRE(loader.createdEntities().size() == 2);
    const auto first = ecs.getComponent<MeshInstanceComponent>(loader.createdEntities()[0]).materialIndex;
    const auto second = ecs.getComponent<MeshInstanceComponent>(loader.createdEntities()[1]).materialIndex;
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    const auto& material = scene.materials().back();
    REQUIRE(material.baseColorTex != material.normalTex);
    CHECK(textures.uploads[material.baseColorTex].sRGB);
    CHECK_FALSE(textures.uploads[material.normalTex].sRGB);
}

namespace {
bool loadModelJson(const nlohmann::json& model, GpuScene& scene, const char* name) {
    const auto path = std::filesystem::temp_directory_path() / name;
    { std::ofstream out(path); out << model; }
    NullTextureManager textures;
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    const bool ok = loader.loadFromFile(path.string());
    std::filesystem::remove(path);
    return ok;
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

TEST_CASE("glTF loader (F15): image URIs outside the asset directory are refused") {
    auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents(
        R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}})"));
    model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
    model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", "../escape.png"}}});
    GpuScene scene;
    CHECK_FALSE(loadModelJson(model, scene, "phosphor_f15_uri_escape.gltf"));
}

// ---------------------------------------------------------------------------
// Review (ticket 04): URI containment before any read, for images AND buffers.
// ---------------------------------------------------------------------------
namespace {

namespace fs = std::filesystem;

// asset/ (the glTF and an inside buffer/image) next to outside/ (sentinels).
struct UriSandbox {
    fs::path root, asset, outside;
    explicit UriSandbox(const char* name) {
        root    = fs::temp_directory_path() / name;
        asset   = root / "asset";
        outside = root / "outside";
        fs::remove_all(root);
        fs::create_directories(asset / "data");
        fs::create_directories(outside);
        write(outside / "secret.bin", quadBytes());
        write(outside / "secret.png", {1, 2, 3});
        write(asset / "data" / "quad.bin", quadBytes());
    }
    ~UriSandbox() { fs::remove_all(root); }
    static void write(const fs::path& p, const std::vector<unsigned char>& bytes) {
        std::ofstream out(p, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    // The quad asset with its buffer at `bufferUri` and optionally one image URI.
    fs::path writeGltf(const std::string& bufferUri, const std::string& imageUri = "") const {
        auto model = nlohmann::json::parse(quadWithoutNormalsOrTangents());
        model["buffers"][0]["uri"] = bufferUri;
        if (!imageUri.empty()) {
            model["images"]   = nlohmann::json::array({nlohmann::json{{"uri", imageUri}}});
            model["textures"] = nlohmann::json::array({nlohmann::json{{"source", 0}}});
        }
        const fs::path path = asset / "model.gltf";
        std::ofstream out(path);
        out << model;
        return path;
    }
};

struct RawLoad {
    bool                     ok = false;
    std::vector<std::string> refusals, reads;
    std::string              err;
};

RawLoad rawLoad(const fs::path& path) {
    ContainedFileSystem files(path.string());
    tinygltf::TinyGLTF loader;
    std::string installError;
    REQUIRE(files.install(loader, installError));
    tinygltf::Model model;
    RawLoad r;
    std::string warn;
    r.ok       = loader.LoadASCIIFromFile(&model, &r.err, &warn, path.string());
    r.refusals = files.refusals();
    r.reads    = files.reads();
    return r;
}

bool readSomething(const std::vector<std::string>& reads, const std::string& needle) {
    for (const auto& r : reads)
        if (r.find(needle) != std::string::npos) return true;
    return false;
}

} // namespace

TEST_CASE("glTF contained file system: an escaping buffer or image URI is refused without opening the file") {
    UriSandbox box("phosphor_uri_fs_escape");
    SUBCASE("buffer with a .. segment") {
        const auto r = rawLoad(box.writeGltf("../outside/secret.bin"));
        CHECK_FALSE(r.ok);
        REQUIRE(r.refusals.size() == 1);
        CHECK(r.refusals[0].find("../outside/secret.bin") != std::string::npos);
        CHECK_FALSE(readSomething(r.reads, "secret.bin"));
    }
    SUBCASE("buffer with a percent-encoded .. segment") {
        const auto r = rawLoad(box.writeGltf("%2e%2e/outside/secret.bin"));
        CHECK_FALSE(r.ok);
        CHECK_FALSE(r.refusals.empty());
        CHECK_FALSE(readSomething(r.reads, "secret.bin"));
    }
    SUBCASE("buffer with an absolute path") {
        const auto r = rawLoad(box.writeGltf((box.outside / "secret.bin").string()));
        CHECK_FALSE(r.ok);
        CHECK_FALSE(r.refusals.empty());
        CHECK_FALSE(readSomething(r.reads, "secret.bin"));
    }
    SUBCASE("buffer through a symlink to the outside") {
        std::error_code ec;
        fs::create_directory_symlink(box.outside, box.asset / "link", ec);
        if (ec) return; // symlinks unavailable on this file system
        const auto r = rawLoad(box.writeGltf("link/secret.bin"));
        CHECK_FALSE(r.ok);
        REQUIRE_FALSE(r.refusals.empty());
        CHECK(r.refusals[0].find("outside the asset directory") != std::string::npos);
        CHECK_FALSE(readSomething(r.reads, "secret.bin"));
    }
    SUBCASE("image with a .. segment (inside buffer is fine)") {
        const auto r = rawLoad(box.writeGltf("data/quad.bin", "../outside/secret.png"));
        REQUIRE_FALSE(r.refusals.empty());
        CHECK(r.refusals[0].find("../outside/secret.png") != std::string::npos);
        CHECK_FALSE(readSomething(r.reads, "secret.png"));
    }
}

TEST_CASE("glTF contained file system: files inside the asset directory are read, nothing from the current directory") {
    UriSandbox box("phosphor_uri_fs_inside");
    const auto r = rawLoad(box.writeGltf("data/quad.bin"));
    CHECK(r.ok);
    CHECK(r.refusals.empty());
    CHECK(readSomething(r.reads, "model.gltf"));
    CHECK(readSomething(r.reads, "data/quad.bin"));
    // A missing buffer is a plain failure, not a refusal and never found elsewhere.
    const auto missing = rawLoad(box.writeGltf("data/absent.bin"));
    CHECK_FALSE(missing.ok);
    CHECK(missing.refusals.empty());
    // The cwd fallback must not rescue it: put a same-named file in the cwd.
    const fs::path cwd = fs::current_path();
    fs::current_path(box.outside);
    UriSandbox::write(box.outside / "elsewhere.bin", quadBytes());
    const auto fallback = rawLoad(box.writeGltf("elsewhere.bin"));
    fs::current_path(cwd);
    CHECK_FALSE(fallback.ok);
    CHECK_FALSE(readSomething(fallback.reads, "elsewhere.bin"));
}

TEST_CASE("glTF loader: an escaping buffer URI fails the load and names the URI") {
    UriSandbox box("phosphor_uri_loader_escape");
    GpuScene scene;
    NullTextureManager textures;
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    // The sentinel is a valid buffer: without containment it would load.
    CHECK_FALSE(loader.loadFromFile(box.writeGltf("../outside/secret.bin").string()));
    CHECK(loader.lastError().find("../outside/secret.bin") != std::string::npos);
    CHECK(scene.getMeshCount() == 0);
    // The same asset with an inside buffer loads.
    CHECK(loader.loadFromFile(box.writeGltf("data/quad.bin").string()));
    CHECK(loader.lastError().empty());
    CHECK(scene.getMeshCount() == 1);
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
        textures.createDefaultTextures();
        ECS ecs;
        GltfLoader loader(scene, textures, ecs);
        CHECK_FALSE(loader.loadFromFile(path.string()));
        std::filesystem::remove(path);
        CHECK(loader.lastError().find("KHR_texture_basisu (not understood by this loader)") != std::string::npos);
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
    textures.createDefaultTextures();
    const auto path = std::filesystem::temp_directory_path() / "phosphor_f15_oob_texture.gltf";
    { std::ofstream out(path); out << model; }
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    CHECK(loader.createdEntities().size() == 6); // two nodes x three primitives
    CHECK(scene.materials().size() == 1);
    CHECK(loader.materialParseCount() == 1);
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile((dir / "model.gltf").string()));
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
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
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    CHECK_FALSE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    CHECK(loader.lastError() == expected);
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
    SUBCASE("not float") { position["componentType"] = 5123; }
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
    }
}

TEST_CASE("rf.11.index_range") {
    FullQuad quad;
    json& primitive = quad.model["meshes"][0]["primitives"][0];
    SUBCASE("an index outside the vertices") { primitive["indices"] = quad.add<u16>({0, 1, 2, 0, 2, 4}, 5123, "SCALAR", 6); }
    SUBCASE("a component type that cannot index") { quad.model["accessors"][2]["componentType"] = 5122; }
    SUBCASE("no buffer view") { quad.model["accessors"][2].erase("bufferView"); }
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
    const auto path = std::filesystem::temp_directory_path() / "phosphor_meshlet_limit.gltf";
    { std::ofstream out(path); out << quad.model; }

    GpuScene scene;
    MeshletBuildOptions cook;
    cook.maxTriangles = 1;
    scene.setMeshletOptions(cook, MESHLET_MAX_PER_MESH);
    NullTextureManager textures;
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    CHECK_FALSE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);

    CHECK(loader.lastError().find("65537 meshlets") != std::string::npos);
    CHECK(loader.lastError().find("at most 65536") != std::string::npos);
    CHECK(scene.getMeshCount() == 1); // nothing is uploaded after the refusal
    CHECK(loader.createdEntities().empty());
    CHECK(std::as_const(ecs).getArray<TransformComponent>().size() == 0);
    CHECK(std::as_const(ecs).getArray<MeshInstanceComponent>().size() == 0);
}

TEST_CASE("rf.11.node_cycle") {
    FullQuad quad;
    quad.model["nodes"] = {{{"mesh", 0}, {"children", {1, 7}}}, {{"mesh", 0}, {"children", {0}}}};
    quad.model["scenes"][0]["nodes"] = {0, 9};
    const auto path = std::filesystem::temp_directory_path() / "phosphor_node_cycle.gltf";
    { std::ofstream out(path); out << quad.model; }
    GpuScene scene;
    NullTextureManager textures;
    textures.createDefaultTextures();
    ECS ecs;
    GltfLoader loader(scene, textures, ecs);
    REQUIRE(loader.loadFromFile(path.string()));
    std::filesystem::remove(path);
    CHECK(loader.createdEntities().size() == 2);
}
