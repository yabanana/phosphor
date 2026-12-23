// F16 ticket 06: blend mode end to end (description, file, glTF loader, GPU flag).  Expected values come from the glTF 2.0
// alphaMode rules (cutoff only for MASK, BLEND has no cutoff), from the spec's version rule (version-1 files load unchanged)
// and from the flag bit numbering of gpu_types.h, not from the code under test.
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_description.h"
#include "renderer/material_description_io.h"
#include "renderer/material_support.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/gltf_loader.h"
#include "testbench/transparency_validation.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <string_view>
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
    const char*       material;
    const char*       extra;
    u32               flags;
    float             cutoff;
    MaterialAlphaMode mode;
};

// The four one-material quads of fixture (1): OPAQUE, MASK 0.5, BLEND with alpha 0.5, BLEND + doubleSided + KHR_materials_unlit.
const QuadCase kQuadCases[] = {
    {R"({"alphaMode":"OPAQUE"})", "", 0u, 0.0f, MaterialAlphaMode::Opaque},
    {R"({"alphaMode":"MASK","alphaCutoff":0.5})", "", 0u, 0.5f, MaterialAlphaMode::Mask},
    {R"({"alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,0.5]}})", "", MATERIAL_FLAG_BLEND, 0.0f,
     MaterialAlphaMode::Blend},
    {R"({"alphaMode":"BLEND","doubleSided":true,"extensions":{"KHR_materials_unlit":{}}})", R"("extensionsUsed":["KHR_materials_unlit"],)",
     MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND, 0.0f, MaterialAlphaMode::Blend},
};

const char* kDescriptionHead = R"({"schema":"phosphor-material-description","version":)";

} // namespace

TEST_CASE("F16 06: glTF alphaMode reaches the GPU flag byte and the cutoff") {
    for (const QuadCase& c : kQuadCases) {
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

TEST_CASE("F16 06: glTF alphaMode reaches the description and the support report") {
    for (const QuadCase& c : kQuadCases) {
        CAPTURE(c.material);
        Quad q;
        q.materialJson = c.material;
        q.extra        = c.extra;
        Loaded l;
        load(l, quadJson(q));
        REQUIRE(l.ok);
        REQUIRE(l.scene.materialDescriptions().size() == 1);
        CHECK(l.scene.materialDescriptions()[0].base.alphaMode == c.mode);
        // The description of a loaded material always passes validate() (the cutoff rule included).
        CHECK(validate(l.scene.materialDescriptions()[0]).empty());
        bool listed = false;
        for (const FeatureSupport& e : l.scene.materialSupport()[0].encodings) listed |= e.feature == "alpha_blend";
        CHECK(listed == (c.mode == MaterialAlphaMode::Blend));
    }
}

TEST_CASE("F16 06: a glTF MASK material with an explicit cutoff of 0 is reported as an invalid value") {
    // Declared consequence of the cutoff rule (the corpus has no such material): MASK with 0 cannot be a mask.
    Quad q;
    q.materialJson = R"({"alphaMode":"MASK","alphaCutoff":0})";
    Loaded l;
    load(l, quadJson(q));
    REQUIRE(l.ok);
    REQUIRE(l.scene.materialSupport().size() == 1);
    bool saw = false;
    for (const std::string& w : l.scene.materialSupport()[0].warnings) saw |= w.find("alphaMode mask requires base.alphaCutoff > 0") != std::string::npos;
    CHECK(saw);
}

// --- (G) ECS component, (H) GpuScene description route -----------------------------------------------------------------

TEST_CASE("F16 06: toGPUMaterial of a blended component sets bit 4 and drops the cutoff") {
    MaterialComponent blended;
    blended.blend       = true;
    blended.alphaCutoff = 0.5f;
    const GPUMaterial g = toGPUMaterial(blended);
    CHECK((g.flags & MATERIAL_FLAG_BLEND) != 0);
    CHECK(g.alphaCutoff == 0.0f);

    SUBCASE("negative control: without blend the cutoff stays and no bit is set") {
        MaterialComponent masked;
        masked.alphaCutoff = 0.5f;
        const GPUMaterial m = toGPUMaterial(masked);
        CHECK((m.flags & MATERIAL_FLAG_BLEND) == 0);
        CHECK(m.alphaCutoff == 0.5f);
    }
    SUBCASE("double-sided and blend are independent bits") {
        blended.doubleSided = true;
        const GPUMaterial d = toGPUMaterial(blended);
        CHECK((d.flags & kFlagByte) == (MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_BLEND));
    }
}

TEST_CASE("F16 06: setMaterialDescription sets and clears bit 4 and keeps the other flags") {
    GpuScene scene;
    GPUMaterial g{};
    g.flags = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_SCENE_THICKNESS; // flags the description does not own
    const u32 index = scene.addMaterial(g, MaterialDescription{}, "m", MaterialSupportReport{});

    MaterialDescription d;
    d.base.alphaMode   = MaterialAlphaMode::Blend;
    d.base.doubleSided = true;
    REQUIRE(scene.setMaterialDescription(index, d));
    CHECK(scene.materials()[index].flags == (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_BLEND));

    d.base.alphaMode = MaterialAlphaMode::Opaque;
    REQUIRE(scene.setMaterialDescription(index, d));
    CHECK(scene.materials()[index].flags == (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_DOUBLE_SIDED));

    d.base.alphaMode   = MaterialAlphaMode::Mask; // mask is a cutoff, not a flag
    d.base.alphaCutoff = 0.5f;
    REQUIRE(scene.setMaterialDescription(index, d));
    CHECK((scene.materials()[index].flags & MATERIAL_FLAG_BLEND) == 0);
    CHECK(scene.materials()[index].alphaCutoff == 0.5f);

    d.base.alphaMode   = MaterialAlphaMode::Blend;
    d.base.alphaCutoff = 0.0f;
    d.base.unlit       = true;
    REQUIRE(scene.setMaterialDescription(index, d));
    CHECK((scene.materials()[index].flags & kFlagByte) ==
          (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND));
    CHECK(scene.materials()[index].alphaCutoff == 0.0f);
}

// --- (I) support report ------------------------------------------------------------------------------------------------------

namespace {
std::vector<std::string> encodingNames(const MaterialSupportReport& r) {
    std::vector<std::string> out;
    out.reserve(r.encodings.size());
    for (const FeatureSupport& e : r.encodings) out.push_back(e.feature);
    return out;
}
} // namespace

TEST_CASE("F16 06: the support report lists the alpha_blend encoding for blend materials only") {
    const MaterialSupportTable& table = currentSupportTable();
    REQUIRE(std::string(table.alphaBlend.approximation).size() > 0);
    MaterialSourceInfo info;
    info.name = "m";

    MaterialDescription blend;
    blend.base.alphaMode = MaterialAlphaMode::Blend;
    const MaterialSupportReport r = buildSupportReport(blend, info);
    REQUIRE(encodingNames(r) == std::vector<std::string>{"alpha_blend"});
    CHECK(r.encodings[0].level == SupportLevel::Approximated);
    CHECK(r.encodings[0].approximation == std::string(table.alphaBlend.approximation));
    CHECK(r.features.empty());

    CHECK(encodingNames(buildSupportReport(MaterialDescription{}, info)).empty());
    MaterialDescription mask;
    mask.base.alphaMode   = MaterialAlphaMode::Mask;
    mask.base.alphaCutoff = 0.5f;
    CHECK(encodingNames(buildSupportReport(mask, info)).empty());

    MaterialDescription unlitBlend = blend;
    unlitBlend.base.unlit = true;
    lowerUnlit(unlitBlend);
    CHECK(encodingNames(buildSupportReport(unlitBlend, info)) == std::vector<std::string>{"unlit", "alpha_blend"});

    SUBCASE("the JSON keeps the per-material keys and counts the encoding in the root totals") {
        const std::vector<MaterialSupportReport> list{r, buildSupportReport(MaterialDescription{}, info)};
        const auto json = nlohmann::json::parse(supportToJson(list, {}));
        const auto& m0 = json.at("materials").at(0);
        std::set<std::string> keys;
        for (const auto& item : m0.items()) keys.insert(item.key());
        CHECK(keys == std::set<std::string>{"name", "base", "features", "encodings", "unknown_extensions", "warnings"});
        REQUIRE(m0.at("encodings").size() == 1);
        CHECK(m0.at("encodings").at(0).at("feature") == "alpha_blend");
        CHECK(json.at("materials").at(1).at("encodings").size() == 0);
        CHECK(json.at("encodings").at("approximated") == 1);
        // The MATERIALS line: the feature totals do not move, the encodings list gains the entry.
        const std::string line = formatSupportSummary(list, {});
        CHECK(line.find("implemented=0 approximated=0 unsupported=0") != std::string::npos);
        CHECK(line.find("alpha_blend:approximated(1)") != std::string::npos);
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
    CHECK(MaterialDescription{}.base.alphaMode == MaterialAlphaMode::Opaque);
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

// --- (D) reader, writer, derivation, validation ------------------------------------------------------------------------

namespace {
bool mentions(const std::vector<std::string>& problems, const std::string& needle) {
    for (const std::string& p : problems)
        if (p.find(needle) != std::string::npos) return true;
    return false;
}

std::string withBase(const char* version, const std::string& baseJson) {
    return std::string(kDescriptionHead) + version + R"(,"materials":[{"name":"m","base":)" + baseJson + "}]}";
}
} // namespace

TEST_CASE("F16 06: alphaMode values: an illegal value and a non-string are refused naming the key") {
    std::vector<NamedMaterial> out;
    std::string error;
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"translucent"})"), out, error));
    CHECK(error.find("alphaMode") != std::string::npos);
    CHECK(error.find("unknown value 'translucent'") != std::string::npos);
    error.clear();
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":2})"), out, error));
    CHECK(error.find("alphaMode") != std::string::npos);
    CHECK(error.find("expected a string") != std::string::npos);
    error.clear();
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":null})"), out, error));
    CHECK(error.find("alphaMode") != std::string::npos);
}

TEST_CASE("F16 06: the cutoff rule: alphaCutoff > 0 exactly when mask") {
    auto problemsOf = [](MaterialAlphaMode mode, float cutoff) {
        MaterialDescription d;
        d.base.alphaMode   = mode;
        d.base.alphaCutoff = cutoff;
        return validate(d);
    };
    CHECK(mentions(problemsOf(MaterialAlphaMode::Mask, 0.0f), "base.alphaMode mask requires base.alphaCutoff > 0"));
    CHECK(mentions(problemsOf(MaterialAlphaMode::Opaque, 0.5f), "base.alphaCutoff 0.500000 requires base.alphaMode mask"));
    CHECK(mentions(problemsOf(MaterialAlphaMode::Blend, 0.5f), "requires base.alphaMode mask"));
    CHECK(problemsOf(MaterialAlphaMode::Opaque, 0.0f).empty());
    CHECK(problemsOf(MaterialAlphaMode::Mask, 0.5f).empty());
    CHECK(problemsOf(MaterialAlphaMode::Blend, 0.0f).empty());

    // The same rules through the file: a mask without a cutoff, an opaque with one and a blend with one are refused.
    std::vector<NamedMaterial> out;
    std::string error;
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"mask"})"), out, error));
    CHECK(error.find("base.alphaMode mask requires base.alphaCutoff > 0") != std::string::npos);
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"opaque","alphaCutoff":0.5})"), out, error));
    CHECK_FALSE(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"blend","alphaCutoff":0.5})"), out, error));
    CHECK(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"mask","alphaCutoff":0.5})"), out, error));
    CHECK(out[0].description.base.alphaMode == MaterialAlphaMode::Mask);
    CHECK(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"blend"})"), out, error));
    CHECK(out[0].description.base.alphaMode == MaterialAlphaMode::Blend);
    CHECK(loadMaterialDescriptions(withBase("2", R"({"alphaMode":"opaque"})"), out, error));
    CHECK(out[0].description.base.alphaMode == MaterialAlphaMode::Opaque);
}

TEST_CASE("F16 06: an absent alphaMode is derived from the cutoff, in descriptions and in overrides") {
    std::vector<NamedMaterial> out;
    std::string error;
    REQUIRE_MESSAGE(loadMaterialDescriptions(withBase("2", R"({"alphaCutoff":0.25})"), out, error), error);
    CHECK(out[0].description.base.alphaMode == MaterialAlphaMode::Mask);
    REQUIRE_MESSAGE(loadMaterialDescriptions(withBase("2", R"({"roughness":0.5})"), out, error), error);
    CHECK(out[0].description.base.alphaMode == MaterialAlphaMode::Opaque);

    const std::string head = R"({"schema":"phosphor-material-overrides","version":2,"overrides":[{"name":"m","base":)";
    SUBCASE("an override with a cutoff on an opaque material derives mask") {
        std::vector<NamedMaterial> materials(1);
        materials[0].name = "m";
        REQUIRE_MESSAGE(applyMaterialOverrides(head + R"({"alphaCutoff":0.5}}]})", materials, error), error);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Mask);
        CHECK(materials[0].description.base.alphaCutoff == doctest::Approx(0.5f));
    }
    SUBCASE("the same override on a blend material is refused and changes nothing") {
        std::vector<NamedMaterial> materials(1);
        materials[0].name = "m";
        materials[0].description.base.alphaMode = MaterialAlphaMode::Blend;
        CHECK_FALSE(applyMaterialOverrides(head + R"({"alphaCutoff":0.5}}]})", materials, error));
        CHECK(error.find("requires base.alphaMode mask") != std::string::npos);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Blend);
        CHECK(materials[0].description.base.alphaCutoff == 0.0f);
    }
    SUBCASE("an override that removes the cutoff of a mask material derives opaque") {
        std::vector<NamedMaterial> materials(1);
        materials[0].name = "m";
        materials[0].description.base.alphaMode   = MaterialAlphaMode::Mask;
        materials[0].description.base.alphaCutoff = 0.5f;
        REQUIRE_MESSAGE(applyMaterialOverrides(head + R"({"alphaCutoff":0}}]})", materials, error), error);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Opaque);
    }
    SUBCASE("an override can switch a material to blend and back to opaque") {
        std::vector<NamedMaterial> materials(1);
        materials[0].name = "m";
        REQUIRE_MESSAGE(applyMaterialOverrides(head + R"({"alphaMode":"blend"}}]})", materials, error), error);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Blend);
        REQUIRE_MESSAGE(applyMaterialOverrides(head + R"({"alphaMode":"opaque"}}]})", materials, error), error);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Opaque);
    }
    SUBCASE("an override without a base block leaves the mode alone") {
        std::vector<NamedMaterial> materials(1);
        materials[0].name = "m";
        materials[0].description.base.alphaMode = MaterialAlphaMode::Blend;
        REQUIRE_MESSAGE(applyMaterialOverrides(R"({"schema":"phosphor-material-overrides","version":2,"overrides":[{"name":"m","clearcoat":{"factor":1}}]})",
                                               materials, error),
                        error);
        CHECK(materials[0].description.base.alphaMode == MaterialAlphaMode::Blend);
    }
}

TEST_CASE("F16 06: the writer writes alphaMode only for blend") {
    std::vector<NamedMaterial> in(3);
    in[0].name = "opaque";
    in[1].name = "mask";
    in[1].description.base.alphaMode   = MaterialAlphaMode::Mask;
    in[1].description.base.alphaCutoff = 0.5f;
    in[2].name = "blend";
    in[2].description.base.alphaMode = MaterialAlphaMode::Blend;
    std::string json, error;
    REQUIRE_MESSAGE(saveMaterialDescriptions(in, json, error), error);
    const auto doc = nlohmann::json::parse(json);
    CHECK_FALSE(doc.at("materials").at(0).at("base").contains("alphaMode"));
    CHECK_FALSE(doc.at("materials").at(1).at("base").contains("alphaMode"));
    CHECK(doc.at("materials").at(1).at("base").at("alphaCutoff") == 0.5);
    CHECK(doc.at("materials").at(2).at("base").at("alphaMode") == "blend");
    std::vector<NamedMaterial> back;
    REQUIRE_MESSAGE(loadMaterialDescriptions(json, back, error), error);
    REQUIRE(back.size() == 3);
    CHECK(back[0].description.base.alphaMode == MaterialAlphaMode::Opaque);
    CHECK(back[1].description.base.alphaMode == MaterialAlphaMode::Mask);
    CHECK(back[2].description.base.alphaMode == MaterialAlphaMode::Blend);
}

// --- (E) version-1 round trip --------------------------------------------------------------------------------------------

namespace {
std::string replaceOnce(std::string text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE_MESSAGE(at != std::string::npos, from);
    text.replace(at, from.size(), to);
    return text;
}
} // namespace

TEST_CASE("F16 06: a version-1 description file loads, saves as version 2 without alphaMode, and re-saves byte-identical as version 1") {
    const std::string v1 = std::string(kDescriptionHead) +
                           R"(1,"materials":[{"name":"leaf","base":{"alphaCutoff":0.5,"doubleSided":true}},{"name":"plain","base":{"roughness":0.5}}]})";
    std::vector<NamedMaterial> loaded;
    std::string error;
    REQUIRE_MESSAGE(loadMaterialDescriptions(v1, loaded, error), error);
    REQUIRE(loaded.size() == 2);
    CHECK(loaded[0].description.base.alphaMode == MaterialAlphaMode::Mask);
    CHECK(loaded[1].description.base.alphaMode == MaterialAlphaMode::Opaque);

    std::string saved;
    REQUIRE_MESSAGE(saveMaterialDescriptions(loaded, saved, error), error);
    CHECK(saved.find(R"("version": 2)") != std::string::npos);
    CHECK(saved.find("alphaMode") == std::string::npos);

    // The same text with its version set back to 1 loads to the same descriptions and re-saves byte for byte.
    const std::string asV1 = replaceOnce(saved, R"("version": 2)", R"("version": 1)");
    std::vector<NamedMaterial> again;
    REQUIRE_MESSAGE(loadMaterialDescriptions(asV1, again, error), error);
    std::string resaved;
    REQUIRE_MESSAGE(saveMaterialDescriptions(again, resaved, error), error);
    CHECK(resaved == saved);

    SUBCASE("negative control: a blend material does not survive as a version-1 text (the key stays)") {
        loaded[0].description.base.alphaMode   = MaterialAlphaMode::Blend;
        loaded[0].description.base.alphaCutoff = 0.0f;
        std::string blended;
        REQUIRE_MESSAGE(saveMaterialDescriptions(loaded, blended, error), error);
        CHECK(blended.find(R"("alphaMode": "blend")") != std::string::npos);
        CHECK(blended != saved);
    }
}

// --- (F) the committed version-1 overrides fixture ----------------------------------------------------------------------

TEST_CASE("F16 06: the committed version-1 overrides fixture gives equal results as version 1 and as version 2") {
    const std::string path = std::string(PHOSPHOR_SOURCE_DIR) + "/fixtures/chess/chess-subsurface.overrides.json";
    std::ifstream file(path);
    REQUIRE_MESSAGE(file.good(), path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const nlohmann::json doc = nlohmann::json::parse(text);
    REQUIRE(doc.at("version") == 1);
    std::vector<NamedMaterial> base;
    for (const auto& o : doc.at("overrides")) {
        NamedMaterial m;
        m.name = o.at("name").get<std::string>(); // the names come from the file
        base.push_back(std::move(m));
    }
    REQUIRE(base.size() >= 2);

    std::vector<NamedMaterial> a = base, b = base;
    std::string error;
    REQUIRE_MESSAGE(applyMaterialOverrides(text, a, error), error);
    const std::string asV2 = replaceOnce(text, R"("version": 1)", R"("version": 2)");
    REQUIRE_MESSAGE(applyMaterialOverrides(asV2, b, error), error);
    std::string savedA, savedB;
    REQUIRE_MESSAGE(saveMaterialDescriptions(a, savedA, error), error);
    REQUIRE_MESSAGE(saveMaterialDescriptions(b, savedB, error), error);
    CHECK(savedA == savedB);
    CHECK(savedA.find("alphaMode") == std::string::npos); // nothing in the fixture is blended
    for (const NamedMaterial& m : a) CHECK(m.description.base.alphaMode == MaterialAlphaMode::Opaque);

    SUBCASE("negative control: a version-3 copy of the fixture is refused with its number") {
        std::vector<NamedMaterial> c = base;
        CHECK_FALSE(applyMaterialOverrides(replaceOnce(text, R"("version": 1)", R"("version": 3)"), c, error));
        CHECK(error.find("version 3") != std::string::npos);
    }
}

// --- (J) the report fields, (K) the opaque-blend warning ---------------------------------------------------------------------

namespace {
bool parseArgs(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}
} // namespace

TEST_CASE("F16 06: fillF16ReportState copies the presence facts into the transparency object") {
    LaunchOptions o;
    std::string error;
    REQUIRE_MESSAGE(parseArgs({"--render-path", "visibility"}, o, error), error);
    F16SceneFacts facts = f16FactsFromOptions(o);
    CHECK(facts.blendedInstances == 0); // an options-only caller leaves the counters at zero
    CHECK(facts.heldBlendMaterials == 0);
    facts.blendedInstances   = 7;
    facts.heldBlendMaterials = 2;
    BenchReport report;
    fillF16ReportState(o, facts, report);
    const nlohmann::json doc = nlohmann::json::parse(reportToJson(report));
    CHECK(doc.at("transparency").at("blended_instances_last") == 7);
    CHECK(doc.at("transparency").at("held_blend_materials_last") == 2);

    SUBCASE("negative control: zero facts report zero") {
        BenchReport zero;
        fillF16ReportState(o, f16FactsFromOptions(o), zero);
        const nlohmann::json z = nlohmann::json::parse(reportToJson(zero));
        CHECK(z.at("transparency").at("blended_instances_last") == 0);
        CHECK(z.at("transparency").at("held_blend_materials_last") == 0);
    }
}

TEST_CASE("F16 06: the opaque-blend warning: causes, precedence, silence and the exact text") {
    LaunchOptions on, off;
    std::string error;
    REQUIRE_MESSAGE(parseArgs({"--render-path", "visibility"}, on, error), error);
    REQUIRE_MESSAGE(parseArgs({"--render-path", "visibility", "--transparency", "off"}, off, error), error);
    REQUIRE(on.transparency);
    REQUIRE_FALSE(off.transparency);

    CHECK(f16OpaqueBlendWarning(off, true, 3) == "blended materials rendered opaque: 3 instance(s) (--transparency off)");
    CHECK(f16OpaqueBlendWarning(on, false, 1) == "blended materials rendered opaque: 1 instance(s) (legacy forward path)");
    CHECK(f16OpaqueBlendWarning(off, false, 5) == "blended materials rendered opaque: 5 instance(s) (--transparency off)"); // the option wins
    CHECK(f16OpaqueBlendWarning(on, true, 9).empty());   // effective: the blended instances are composited, nothing to warn about
    CHECK(f16OpaqueBlendWarning(off, true, 0).empty());  // no blended instance at all
    CHECK(f16OpaqueBlendWarning(on, false, 0).empty());

    SUBCASE("the cause follows the report's reason") {
        BenchReport r;
        F16SceneFacts facts;
        facts.visibilityPath = true;
        fillF16ReportState(off, facts, r);
        CHECK(r.transparency.reason == "off");
        fillF16ReportState(on, facts, r);
        CHECK(r.transparency.reason.empty());
        facts.visibilityPath = false;
        fillF16ReportState(on, facts, r);
        CHECK(r.transparency.reason == "forward path");
    }
}

// --- (L) the OIT rigs: description route, byte-identical records, referenced blended instances ----------------------------

namespace {

// TEST-LOCAL verbatim copy of ticket 04's record construction (transparency_validation.cpp addLibraryMaterial at the base of 06): the
// description is lowered by hand and the GPU record is built field by field with the BLEND bit set directly.
GPUMaterial legacyRigRecord(glm::vec3 colour, float alpha, bool lit, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = true;
    d.base.unlit = !lit;
    lowerUnlit(d);
    GPUMaterial g{};
    for (size_t i = 0; i < 4; ++i) g.baseColor[i] = d.base.baseColor[i];
    g.metallic = d.base.metallic;
    g.roughness = d.base.roughness;
    g.normalScale = d.base.normalScale;
    g.occlusionStrength = d.base.occlusionStrength;
    g.baseColorTex = g.normalTex = g.metallicRoughnessTex = g.occlusionTex = g.emissiveTex = INVALID_TEXTURE_INDEX;
    for (size_t i = 0; i < 3; ++i) g.emissive[i] = std::max(0.0f, d.base.emissive[i]);
    g.alphaCutoff = d.base.alphaCutoff;
    g.flags = MATERIAL_FLAG_DOUBLE_SIDED | (lit ? 0u : MATERIAL_FLAG_UNLIT) | (blend ? MATERIAL_FLAG_BLEND : 0u);
    g.extensionIndex = MATERIAL_EXTENSION_INVALID;
    return g;
}

struct RigInput {
    glm::vec3 colour{0.0f};
    float     alpha = 1.0f;
    bool      blend = false;
};

// The inputs of one rig material, derived from its NAME through the bench's public tables.
RigInput rigInputOf(const std::string& name, const TransparencyScenarioSpec& s) {
    RigInput in;
    const auto numberAfter = [&](const std::string& prefix) { return static_cast<size_t>(std::stoul(name.substr(prefix.size()))); };
    if (name == "oit-backdrop-a") {
        in.colour = TransparencyValidation::backdropColour(0, 0);
    } else if (name == "oit-backdrop-b") {
        in.colour = TransparencyValidation::backdropColour(1, 0);
    } else if (name == "oit-occluder") {
        const TransparencyQuad q = TransparencyValidation::occluderQuad();
        in.colour = q.colour;
        in.alpha  = q.alpha;
    } else if (name.rfind("oit-plane-", 0) == 0) {
        const TransparencyPlane p = TransparencyValidation::planeTable().at(numberAfter("oit-plane-"));
        in.colour = s.light ? p.colour * TransparencyValidation::LitColourScale : p.colour;
        in.alpha  = p.alpha;
        in.blend  = true;
    } else if (name.rfind("oit-quad-", 0) == 0) {
        const TransparencyQuad q = TransparencyValidation::generateQuads(TransparencyValidation::QuadSeed).at(numberAfter("oit-quad-"));
        in.colour = s.absorbers ? glm::vec3(0.0f) : q.colour;
        in.alpha  = q.alpha;
        in.blend  = true;
    } else {
        FAIL("unknown rig material name " << name);
    }
    return in;
}

struct RigWorld {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    NullTextureManager textures;
};

struct RigPresence {
    const char* scenario;
    u32 blendedInstances;
    u32 blendedMaterials;
};

std::vector<RigPresence> rigPresence() {
    std::vector<RigPresence> out = {
        {"oit-backdrop", 0, 0}, {"oit-planes-1", 1, 1}, {"oit-planes-2", 2, 2}, {"oit-planes-3", 3, 3}, {"oit-planes-4", 4, 4},
        {"oit-planes-6", 6, 6}, {"oit-planes-8", 8, 8}, {"oit-quads", 64, 64}, {"oit-absorbers", 32, 32}, {"oit-occluded", 4, 4},
        {"oit-planes-1/light=1", 1, 1}, {"oit-planes-2/light=1", 2, 2}, {"oit-planes-3/light=1", 3, 3}, {"oit-planes-4/light=1", 4, 4},
        {"oit-planes-4/dup=1", 5, 4}, // five instances, four blended materials: the negative control of the presence rule
        {"oit-quads/order=sorted", 64, 64},
    };
    return out;
}

} // namespace

TEST_CASE("F16 06: the OIT rigs author their blended materials through the description, byte for byte as before") {
    std::vector<std::string> scenarios;
    for (const std::string_view base : TransparencyValidation::scenarios()) {
        scenarios.emplace_back(base);
        scenarios.push_back(std::string(base) + "/bg=1");
    }
    for (const char* extra : {"oit-planes-1/light=1", "oit-planes-2/light=1", "oit-planes-3/light=1", "oit-planes-4/light=1",
                              "oit-planes-4/dup=1", "oit-quads/order=sorted"})
        scenarios.emplace_back(extra);
    REQUIRE(scenarios.size() == 26);

    for (const std::string& scenario : scenarios) {
        CAPTURE(scenario);
        REQUIRE(TransparencyValidation::validScenario(scenario));
        const TransparencyScenarioSpec spec = TransparencyValidation::spec(scenario);
        RigWorld w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        REQUIRE(w.scene.materials().size() > 0);
        REQUIRE(w.scene.materials().size() == w.scene.materialNames().size());
        for (size_t i = 0; i < w.scene.materials().size(); ++i) {
            const std::string& name = w.scene.materialNames()[i];
            CAPTURE(name);
            const RigInput in = rigInputOf(name, spec);
            const GPUMaterial expected = legacyRigRecord(in.colour, in.alpha, spec.light, in.blend);
            CHECK(std::memcmp(&w.scene.materials()[i], &expected, sizeof(GPUMaterial)) == 0);
            CHECK(w.scene.materialDescriptions()[i].base.alphaMode == (in.blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque));
            CHECK(w.scene.materialSupport()[i].valid()); // the declared side effect: the rig materials carry a support report
        }
    }

    SUBCASE("negative control: a rig description with doubleSided = false differs exactly in the double-sided flag") {
        RigWorld w;
        TransparencyValidation bench("oit-planes-2");
        bench.setup(w.ecs, w.scene, w.textures);
        const std::optional<u32> index = w.scene.findMaterial("oit-plane-0");
        REQUIRE(index.has_value());
        const u32 i = index.value_or(0);
        const TransparencyScenarioSpec spec = TransparencyValidation::spec("oit-planes-2");
        const RigInput in = rigInputOf("oit-plane-0", spec);
        const GPUMaterial expected = legacyRigRecord(in.colour, in.alpha, false, true);
        MaterialDescription d = w.scene.materialDescriptions()[i];
        d.base.doubleSided = false;
        REQUIRE(w.scene.setMaterialDescription(i, d));
        GPUMaterial got = w.scene.materials()[i];
        CHECK((got.flags ^ expected.flags) == MATERIAL_FLAG_DOUBLE_SIDED);
        got.flags = expected.flags;
        CHECK(std::memcmp(&got, &expected, sizeof(GPUMaterial)) == 0);
    }
}

TEST_CASE("F16 06: rig presence: referenced blended instances through a SceneStore sync") {
    for (const RigPresence& row : rigPresence()) {
        CAPTURE(row.scenario);
        REQUIRE(TransparencyValidation::validScenario(row.scenario));
        for (const bool bg : {false, true}) {
            const std::string scenario = std::string(row.scenario) + (bg ? "/bg=1" : "");
            CAPTURE(scenario);
            REQUIRE(TransparencyValidation::validScenario(scenario));
            RigWorld w;
            TransparencyValidation bench(scenario);
            bench.setup(w.ecs, w.scene, w.textures);
            w.store.sync(w.ecs, w.scene);
            CHECK(w.store.verifyAgainstEcs(w.ecs, w.scene).empty());
            CHECK(w.store.blendedInstanceCount() == (bg ? 0u : row.blendedInstances));
            CHECK(w.store.blendMaterialCount() == (bg ? 0u : row.blendedMaterials));
            CHECK(w.store.heldBlendMaterialCount() == 0);
            CHECK(w.store.heldBlendInstanceCount() == 0);
        }
    }

    SUBCASE("with the gate closed before the first sync oit-planes-4 applies nothing and holds its four materials") {
        RigWorld w;
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.setBlendGate(false);
        w.store.sync(w.ecs, w.scene);
        CHECK(w.store.verifyAgainstEcs(w.ecs, w.scene).empty());
        CHECK(w.store.blendedInstanceCount() == 0);
        CHECK(w.store.heldBlendMaterialCount() == 4);
        CHECK(w.store.heldBlendInstanceCount() == 4);
        for (const GPUMaterial& m : w.store.materials()) CHECK((m.flags & MATERIAL_FLAG_BLEND) == 0);
    }
}
