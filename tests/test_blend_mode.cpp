// F16 ticket 06: blend mode end to end (description, file, glTF loader, GPU flag).  Expected values come from the glTF 2.0
// alphaMode rules (cutoff only for MASK, BLEND has no cutoff), from the spec's version rule (version-1 files load unchanged)
// and from the flag bit numbering of gpu_types.h, not from the code under test.
#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_description.h"
#include "renderer/material_description_io.h"
#include "scene/ecs.h"
#include "scene/gltf_loader.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace phosphor;
using phosphor::test::NullTextureManager;

namespace {

// Quad helpers copied from tests/test_gltf_unlit_lights.cpp (one +Z facing quad with a material and a data URI buffer).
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

template <typename T> void append(std::vector<unsigned char>& bytes, const std::vector<T>& values) {
    const size_t at = bytes.size();
    bytes.resize(at + values.size() * sizeof(T));
    std::memcpy(bytes.data() + at, values.data(), values.size() * sizeof(T));
}

struct Quad {
    std::string materialJson;
    std::string extra;
};

std::string quadJson(const Quad& q) {
    const std::vector<float> positions = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
    const std::vector<float> normals   = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    const std::vector<float> uvs       = {0, 1, 1, 1, 1, 0, 0, 0};
    const std::vector<unsigned short> indices = {0, 1, 2, 0, 2, 3};
    std::vector<unsigned char> bytes;
    append(bytes, positions); // 0..48
    append(bytes, normals);   // 48..96
    append(bytes, uvs);       // 96..128
    append(bytes, indices);   // 128..140
    const std::string attrs = R"("POSITION":0,"NORMAL":1,"TEXCOORD_0":2)";
    const std::string views = R"({"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":48},
        {"buffer":0,"byteOffset":96,"byteLength":32},{"buffer":0,"byteOffset":128,"byteLength":12})";
    const std::string accessors = R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
        {"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},
        {"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},
        {"bufferView":3,"componentType":5123,"count":6,"type":"SCALAR"})";
    return R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)" +
           std::string(R"("meshes":[{"primitives":[{"attributes":{)") + attrs + R"(},"indices":3,"material":0}]}],)" +
           R"("materials":[)" + q.materialJson + "]," + q.extra + R"("buffers":[{"byteLength":)" + std::to_string(bytes.size()) +
           R"(,"uri":"data:application/octet-stream;base64,)" + base64(bytes) + R"("}],"bufferViews":[)" + views +
           R"(],"accessors":[)" + accessors + "]}";
}

struct Loaded {
    GpuScene scene;
    NullTextureManager textures;
    ECS ecs;
    bool ok = false;
};

// One temp file per load (phosphor_f16_06_<n>.gltf), removed after the load.
void load(Loaded& l, const std::string& json) {
    static int counter = 0;
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("phosphor_f16_06_" + std::to_string(counter++) + ".gltf");
    {
        std::ofstream out(path);
        out << json;
    }
    l.textures.createDefaultTextures();
    GltfLoader loader(l.scene, l.textures, l.ecs);
    l.ok = loader.loadFromFile(path.string());
    std::filesystem::remove(path);
}

constexpr u32 kFlagByte = (1u << MATERIAL_FEATURE_SHIFT) - 1u;

struct QuadCase {
    const char* material;
    const char* extra;
    u32         flags;
    float       cutoff;
};

const char* kDescriptionHead = R"({"schema":"phosphor-material-description","version":)";

} // namespace

TEST_CASE("F16 06: glTF alphaMode reaches the GPU flag byte and the cutoff") {
    const QuadCase cases[] = {
        {R"({"alphaMode":"OPAQUE"})", "", 0u, 0.0f},
        {R"({"alphaMode":"MASK","alphaCutoff":0.5})", "", 0u, 0.5f},
        {R"({"alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,0.5]}})", "", MATERIAL_FLAG_BLEND, 0.0f},
        {R"({"alphaMode":"BLEND","doubleSided":true,"extensions":{"KHR_materials_unlit":{}}})",
         R"("extensionsUsed":["KHR_materials_unlit"],)", MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND, 0.0f},
    };
    for (const QuadCase& c : cases) {
        CAPTURE(c.material);
        Quad q;
        q.materialJson = c.material;
        q.extra        = c.extra;
        Loaded l;
        load(l, quadJson(q));
        REQUIRE(l.ok);
        REQUIRE(l.scene.materials().size() == 1);
        const GPUMaterial& m = l.scene.materials()[0];
        CHECK((m.flags & kFlagByte) == c.flags);
        CHECK(m.alphaCutoff == doctest::Approx(c.cutoff));
    }
}

TEST_CASE("F16 06: description file versions 1 and 2 load, 3 is refused with its number") {
    std::vector<NamedMaterial> out;
    std::string error;
    for (const char* v : {"1", "2"}) {
        CAPTURE(v);
        error.clear();
        CHECK_MESSAGE(loadMaterialDescriptions(std::string(kDescriptionHead) + v + R"(,"materials":[{"name":"a"}]})", out, error), error);
    }
    CHECK_FALSE(loadMaterialDescriptions(std::string(kDescriptionHead) + R"(3,"materials":[]})", out, error));
    CHECK(error.find("version 3") != std::string::npos);
    CHECK(MATERIAL_DESCRIPTION_VERSION == 2);
}

TEST_CASE("F16 06: a version-2 file with alphaMode blend loads and re-saves the key") {
    std::vector<NamedMaterial> out;
    std::string error;
    REQUIRE_MESSAGE(loadMaterialDescriptions(std::string(kDescriptionHead) +
                                                 R"(2,"materials":[{"name":"glass","base":{"alphaMode":"blend"}}]})",
                                             out, error),
                    error);
    REQUIRE(out.size() == 1);
    std::string json;
    REQUIRE_MESSAGE(saveMaterialDescriptions(out, json, error), error);
    CHECK(json.find(R"("alphaMode": "blend")") != std::string::npos);
}
