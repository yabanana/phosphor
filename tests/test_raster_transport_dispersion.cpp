// F16 ticket 29: dispersion on the raster transport, engine side (RAS-6) -- KHR_materials_dispersion parsed, stored, packed, reported and
// sampled with one pyramid tap per colour channel.
// M1 the per-channel index of refraction (src/renderer/raster_transport_math.h), D1 the description field, validate() and the file key,
// D2 the glTF loader (parsed into the volume block, accepted when required), D3 the record word (word 17 of GPUMaterialExt1, offset
// 68), D4 the support report's encoding and its transport, P1-P4 the source scans of the per-channel index of refraction, of
// shaders/raster_transport.h (the record read and the three-tap sample), of shaders/transparency_shading.h (the parameter, the helper,
// the run-time test and the arm) and of the four lit Transparency modules (every body passes its material's dispersion).
// Every expected value is typed from the ticket, KHR_materials_dispersion or brief 29 (.scratch/f16/briefs/29.md); none is produced by
// the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_description_io.h"
#include "renderer/material_extension_pack.h"
#include "renderer/material_support.h"
#include "renderer/raster_transport_math.h"
#include "scene/gltf_material_extensions.h"

#include <json.hpp>
#include <tiny_gltf.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_lit_rt.cpp) ---------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

size_t matching(const std::string& s, size_t open) {
    const char o = s[open];
    const char c = o == '(' ? ')' : '}';
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == o) ++depth;
        if (s[i] == c && --depth == 0) return i;
    }
    return std::string::npos;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    return text.substr(0, at) + to + text.substr(at + from.size());
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

bool inOrderOnce(const std::string& hay, const std::vector<std::string>& needles) {
    size_t previous = 0;
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
        const size_t at = hay.find(n);
        if (at < previous) return false;
        previous = at + n.size();
    }
    return true;
}

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- the glTF loader helper (verbatim copy of tests/test_gltf_materials.cpp) ----------------------------------------------------------
tinygltf::Model loadModel(const std::string& json) {
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    std::string err, warn;
    REQUIRE_MESSAGE(loader.LoadASCIIFromString(&model, &err, &warn, json.c_str(),
                                               static_cast<unsigned>(json.size()), ""),
                    err);
    return model;
}

// --- the includers of shaders/transparency_shading.h (27's text, tests/test_raster_transport_volume.cpp) ------------------------------
using CodeList = std::vector<std::pair<std::string, std::string>>;

// (file name, raw text) of every shaders/*.metal file that includes shaders/transparency_shading.h, sorted by name.
CodeList litIncluders() {
    CodeList files;
    const std::filesystem::path root = std::filesystem::path(PHOSPHOR_SOURCE_DIR "/shaders");
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".metal") continue;
        std::string text = readFile(entry.path());
        if (text.find("#include \"transparency_shading.h\"") == std::string::npos) continue;
        files.emplace_back(entry.path().filename().string(), std::move(text));
    }
    std::sort(files.begin(), files.end());
    return files;
}

// --- file-local helpers ---------------------------------------------------------------------------------------------------------------
// One glTF material (JSON text) parsed with the identity texture resolver of tests/test_gltf_materials.cpp.
GltfMaterialParse parseOne(const std::string& materialJson) {
    const tinygltf::Model model = loadModel(R"({"asset":{"version":"2.0"},"materials":[)" + materialJson + "]}");
    return parseGltfMaterial(model.materials.at(0), [](int index, bool) { return static_cast<u32>(index + 100); });
}

bool anyWarning(const GltfMaterialParse& p, const std::string& needle) {
    for (const auto& w : p.info.warnings)
        if (w.find(needle) != std::string::npos) return true;
    return false;
}

float wordF(const GPUMaterialExtRecord& r, size_t i) {
    float f = 0.0f;
    std::memcpy(&f, &r.w[i], sizeof(f));
    return f;
}

// A transmissive volume of the given thickness hint and dispersion, everything else default.
MaterialDescription glass(float thickness, float dispersion) {
    MaterialDescription d;
    TransmissionBlock   transmission{};
    transmission.factor = 1.0f;
    d.transmission      = transmission;
    VolumeBlock volume{};
    volume.thickness  = thickness;
    volume.dispersion = dispersion;
    d.volume          = volume;
    return d;
}

bool mentions(const std::vector<std::string>& problems, const std::string& needle) {
    for (const std::string& p : problems)
        if (p.find(needle) != std::string::npos) return true;
    return false;
}

// The first encoding of the report with that feature name, else nullptr.
const FeatureSupport* encodingOf(const MaterialSupportReport& r, const std::string& name) {
    for (const FeatureSupport& e : r.encodings) {
        if (e.feature == name) return &e;
    }
    return nullptr;
}

// --- the needles (whitespace-free code of the item texts of brief 29) -------------------------------------------------------------------
const char* const MATH_HEAD = "rasterTransportDispersionIor(floatior,floatdispersion,u32channel){";
const char* const MATH_BODY =
    "constfloathalfSpread=(ior-1.0f)*0.025f*dispersion;if(channel==0u)returnPHOSPHOR_RAS_MAX(ior-halfSpread,1.0f);returnchannel==2u?ior+halfSpread:ior;";
const char* const DISP_HEAD =
    "static__attribute__((unused))floatrasterTransportDispersion(constantFrameConstants&frame,constdeviceGPUMaterial&m){";
const char* const DISP_BODY =
    "if(!rasterTransportVolumeBoundary(m.flags)||m.extensionIndex==MATERIAL_EXTENSION_INVALID)return0.0f;returnreinterpret_cast<constdeviceGPUMaterialExt1*>(frame.materialExtensions+m.extensionIndex+1u)->dispersion;";
const char* const TAP_HEAD =
    "static__attribute__((unused))float3rasterTransportDispersive(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatior,floatdispersion,float3thickness,floatroughness,uintlevels,RasterTransportViewview,uint2pixel,uintwidth,uintheight,floatfragmentDepth,float3fallback){";
const char* const TAP_BODY =
    "constfloat3eyeOffset=view.eye-worldPos;constfloat3V=eyeOffset*rsqrt(dot(eyeOffset,eyeOffset));constfloatlodG=rasterTransportLod(roughness,ior,width,levels);floatclipW=0.0f;constfloat2uv=rasterTransportExitUv(worldPos,normal,V,ior,thickness.y,view.viewProjection,clipW);if(rasterTransportOnScreen(uv.x,uv.y,clipW)){constRasterTransportTexeltexel=rasterTransportTexel(uv.x,uv.y,width,height);if(rasterTransportInFront(opaqueDepth.read(uint2(texel.x,texel.y),0u).x,fragmentDepth))returnrasterTransportThin(pyramid,pixel,lodG,width,height);}constfloatw=rasterTransportEdgeWeight(uv.x,uv.y,clipW);if(!(w>0.0f))returnfallback;constfloatiorR=rasterTransportDispersionIor(ior,dispersion,0u);constfloatiorB=rasterTransportDispersionIor(ior,dispersion,2u);floatclipR=0.0f;floatclipB=0.0f;constfloat2uvR=rasterTransportExitUv(worldPos,normal,V,iorR,thickness.x,view.viewProjection,clipR);constfloat2uvB=rasterTransportExitUv(worldPos,normal,V,iorB,thickness.z,view.viewProjection,clipB);constfloat2uvG=clamp(uv,0.0f,1.0f);constfloatred=pyramid.sample(kRasterTransportSampler,clipR>1e-6f?clamp(uvR,0.0f,1.0f):uvG,level(rasterTransportLod(roughness,iorR,width,levels))).r;constfloatgreen=pyramid.sample(kRasterTransportSampler,uvG,level(lodG)).g;constfloatblue=pyramid.sample(kRasterTransportSampler,clipB>1e-6f?clamp(uvB,0.0f,1.0f):uvG,level(rasterTransportLod(roughness,iorB,width,levels))).b;constfloat3sampled=float3(red,green,blue);returnw<1.0f?w*sampled+(1.0f-w)*fallback:sampled;";
const char* const HELPER_HEAD =
    "static__attribute__((unused))float3transparencyDispersiveBackground(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatgreenIor,floatdispersion,float3thickness,floatroughness,RasterTransportViewview,uint2pixel,uintwidth,uintheight,uintlevels,floatfragmentDepth,RasterTransportFallbackfallback){";
const char* const HELPER_BODY =
    "returnrasterTransportDispersive(pyramid,opaqueDepth,worldPos,normal,greenIor,dispersion,thickness,roughness,levels,view,pixel,width,height,fragmentDepth,transparencyFallbackRadiance(worldPos,normal,greenIor,view,fallback));";
const char* const ROW_HEAD_A = "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,";
const char* const HEAD_NEEDLE = ",boolfogOn,float4fog,floatdispersion,";
const char* const ROW_HEAD_B = ",float3worldPos,RasterTransportViewview){";
const char* const THICK =
    "constboolthick=lobeHas(value.lobes.features,MATERIAL_FEATURE_VOLUME)&&value.lobes.volumeThickness>0.0f;";
// E3 (c)'s two statements; 28's merged names and the helper's merged parameter order (fragmentDepth first).
const char* const DISPERSIVE =
    "constbooldispersive=(thick||liquid)&&dispersion>0.0f;constfloat3dispersiveThickness=dispersive&&liquid?float3(rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,rasterTransportDispersionIor(value.lobes.ior,dispersion,0u),view),liquidPath,rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,rasterTransportDispersionIor(value.lobes.ior,dispersion,2u),view)):float3(value.lobes.volumeThickness);";
const char* const ARM =
    "constfloat3bgR=levels==0u?float3(0.0f):dispersive?transparencyDispersiveBackground(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,dispersion,dispersiveThickness,value.roughness,view,pixel,width,height,levels,fragmentDepth,fallback):";
const char* const CALL_NEEDLE = ",fogOn,fogLT,rasterTransportDispersion(frame,materials[in.materialIndex]),";

} // namespace

// ===== M: the arithmetic ===========================================================================================================

TEST_CASE("F16 29 M1: rasterTransportDispersionIor splits the index of refraction per colour channel") {
    const float tol = 1e-6f;
    // The ticket / KHR_materials_dispersion: ior 1.5, dispersion 1 -> (1.4875, 1.5, 1.5125).
    CHECK(std::fabs(rasterTransportDispersionIor(1.5f, 1.0f, 0u) - 1.4875f) <= tol);
    CHECK(rasterTransportDispersionIor(1.5f, 1.0f, 1u) == 1.5f);
    CHECK(std::fabs(rasterTransportDispersionIor(1.5f, 1.0f, 2u) - 1.5125f) <= tol);
    // Dispersion 20 -> (1.25, 1.5, 1.75), exact (halfSpread rounds to 0.25).
    CHECK(rasterTransportDispersionIor(1.5f, 20.0f, 0u) == 1.25f);
    CHECK(rasterTransportDispersionIor(1.5f, 20.0f, 1u) == 1.5f);
    CHECK(rasterTransportDispersionIor(1.5f, 20.0f, 2u) == 1.75f);
    // Ior 1.02, dispersion 100: red clamps to 1 (1.02 - 0.05 = 0.97 < 1).
    CHECK(rasterTransportDispersionIor(1.02f, 100.0f, 0u) == 1.0f);
    CHECK(rasterTransportDispersionIor(1.02f, 100.0f, 1u) == 1.02f);
    CHECK(std::fabs(rasterTransportDispersionIor(1.02f, 100.0f, 2u) - 1.07f) <= tol);
    // Control (the collapse the run-time test relies on): dispersion 0 gives the material's ior to every channel.
    CHECK(rasterTransportDispersionIor(1.5f, 0.0f, 0u) == 1.5f);
    CHECK(rasterTransportDispersionIor(1.33f, 0.0f, 0u) == 1.33f);
    CHECK(rasterTransportDispersionIor(1.33f, 0.0f, 2u) == 1.33f);
}

// ===== D: the description, the loader, the record and the report ===================================================================

TEST_CASE("F16 29 D1: VolumeBlock::dispersion, validate() and the description file key") {
    CHECK(VolumeBlock{}.dispersion == 0.0f);

    const std::vector<float> legal{0.0f, 1.0f, 20.0f};
    for (const float d : legal) {
        CAPTURE(d);
        CHECK(validate(glass(0.2f, d)).empty());
    }
    const std::vector<std::string> negative = validate(glass(0.2f, -0.5f));
    REQUIRE(negative.size() == 1u);
    CHECK(mentions(negative, "volume.dispersion"));
    CHECK(mentions(validate(glass(0.2f, std::numeric_limits<float>::infinity())), "volume.dispersion is not finite"));
    CHECK(mentions(validate(glass(0.2f, std::nanf(""))), "volume.dispersion"));

    // The file: written only when non-zero.
    const std::vector<NamedMaterial> materials{{"flint", glass(0.2f, 20.0f)}, {"crown", glass(0.2f, 0.0f)}};
    std::string                      json;
    std::string                      error;
    REQUIRE_MESSAGE(saveMaterialDescriptions(materials, json, error), error);
    const nlohmann::json doc = nlohmann::json::parse(json);
    CHECK(doc.at("materials").at(0).at("volume").at("dispersion").get<double>() == 20.0);
    CHECK_FALSE(doc.at("materials").at(1).at("volume").contains("dispersion"));

    std::vector<NamedMaterial> loaded;
    REQUIRE_MESSAGE(loadMaterialDescriptions(json, loaded, error), error);
    REQUIRE(loaded.size() == 2u);
    REQUIRE(loaded[0].description.volume.has_value());
    REQUIRE(loaded[1].description.volume.has_value());
    CHECK(loaded[0].description.volume.value_or(VolumeBlock{}).dispersion == 20.0f);
    CHECK(loaded[1].description.volume.value_or(VolumeBlock{}).dispersion == 0.0f);

    // Control (the reader goes through validate): a negative value in a file is refused with the field named.
    const std::string negativeFile =
        R"({"schema":"phosphor-material-description","version":2,"materials":[{"name":"g","transmission":{"factor":1},"volume":{"thickness":0.2,"dispersion":-1}}]})";
    std::vector<NamedMaterial> refused;
    std::string                refusedError;
    CHECK_FALSE(loadMaterialDescriptions(negativeFile, refused, refusedError));
    CHECK(refusedError.find("volume.dispersion") != std::string::npos);
}

TEST_CASE("F16 29 D2: the glTF loader parses KHR_materials_dispersion into the volume block and honours it as required") {
    const auto has = [](const std::vector<std::string>& list, const std::string& name) {
        return std::find(list.begin(), list.end(), name) != list.end();
    };

    const GltfMaterialParse p = parseOne(
        R"({"extensions":{"KHR_materials_transmission":{"transmissionFactor":1},"KHR_materials_volume":{"thicknessFactor":0.5},"KHR_materials_dispersion":{"dispersion":0.5}}})");
    REQUIRE(p.description.volume.has_value());
    CHECK(p.description.volume.value_or(VolumeBlock{}).dispersion == 0.5f);
    CHECK_FALSE(has(p.info.unknownExtensions, "KHR_materials_dispersion"));
    CHECK(has(p.info.extensions, "KHR_materials_dispersion"));

    // The extension depends on KHR_materials_volume: without the block the value is dropped with a warning.
    const GltfMaterialParse bare = parseOne(
        R"({"extensions":{"KHR_materials_transmission":{"transmissionFactor":1},"KHR_materials_dispersion":{"dispersion":0.5}}})");
    CHECK_FALSE(bare.description.volume.has_value());
    CHECK(anyWarning(bare, "KHR_materials_dispersion requires KHR_materials_volume"));

    CHECK(isSupportedGltfExtension("KHR_materials_dispersion"));
    CHECK(isExtensionRendered("KHR_materials_dispersion", currentSupportTable()));
    const tinygltf::Model required = loadModel(
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_materials_dispersion"],"extensionsRequired":["KHR_materials_dispersion"]})");
    CHECK(unsupportedRequiredExtensions(required).empty());

    // Control (the answer comes from 03's entry): a table that does not render dispersion refuses the required asset.
    MaterialSupportTable table = currentSupportTable();
    table.dispersion.level     = SupportLevel::Unsupported;
    CHECK_FALSE(isExtensionRendered("KHR_materials_dispersion", table));
    const std::vector<RequiredExtensionProblem> problems = unsupportedRequiredExtensions(required, table);
    REQUIRE(problems.size() == 1u);
    CHECK(problems[0].name == "KHR_materials_dispersion");
    CHECK(problems[0].reason.find("not rendered") != std::string::npos);
}

TEST_CASE("F16 29 D3: the dispersion is word 17 of GPUMaterialExt1 (offset 68) and no other word moves") {
    // 02's table: 17 words of 4 bytes before it.
    CHECK(offsetof(GPUMaterialExt1, dispersion) == 68u);
    CHECK(packMaterialExtensions(MaterialDescription{})[1].w[17] == 0u);

    const MaterialExtGroup flint = packMaterialExtensions(glass(0.2f, 20.0f));
    CHECK(wordF(flint[1], 17) == 20.0f);
    CHECK(unpackExtRecord<GPUMaterialExt1>(flint[1]).dispersion == 20.0f);

    // A value the shader must never see packs 0 (inf, NaN, negative).
    const std::vector<float> bad{std::numeric_limits<float>::infinity(), std::nanf(""), -1.0f};
    for (const float value : bad) {
        CAPTURE(value);
        CHECK(packMaterialExtensions(glass(0.2f, value))[1].w[17] == 0u);
    }

    // Control (code under test): dispersion 1 packs 1, and the dispersion is the ONLY word that differs between two groups.
    const MaterialExtGroup one  = packMaterialExtensions(glass(0.2f, 1.0f));
    const MaterialExtGroup zero = packMaterialExtensions(glass(0.2f, 0.0f));
    CHECK(wordF(one[1], 17) == 1.0f);
    size_t differing = 0;
    for (size_t record = 0; record < one.size(); ++record) {
        for (size_t word = 0; word < 20u; ++word) {
            if (one[record].w[word] != zero[record].w[word]) ++differing;
        }
    }
    CHECK(differing == 1u);
}

TEST_CASE("F16 29 D4: the support report lists the dispersion encoding with the transmission's transport") {
    const GltfMaterialParse p = parseOne(
        R"({"name":"prism","extensions":{"KHR_materials_transmission":{"transmissionFactor":1},"KHR_materials_volume":{"thicknessFactor":0.2},"KHR_materials_dispersion":{"dispersion":1}}})");
    const MaterialSupportReport r = buildSupportReport(p.description, p.info);
    const FeatureSupport*       e = encodingOf(r, "dispersion");
    REQUIRE(e != nullptr);
    CHECK(e->level == SupportLevel::Approximated);
    CHECK(e->approximation == std::string(currentSupportTable().dispersion.approximation));
    CHECK(countOf(e->approximation, "three_pyramid_taps_per_channel_ior") == 1u);
    CHECK(countOf(e->approximation, "green_channel_decides_path_foreground_and_fade") == 1u);
    CHECK(countOf(e->approximation, "ignored_on_rt_transport_and_probes") == 1u);
    CHECK(e->source == "KHR_materials_dispersion");
    CHECK(e->label == InputLabel::Ratified);
    CHECK(e->transport.empty());

    // The transport of the transmission: a routed material is raster, an unrouted one carries the run's F15 transport.
    const std::vector<u8> routed{1};
    const std::vector<u8> unrouted{0};
    const std::vector<MaterialSupportReport> raster = withTransmissionTransport({r}, routed, "rt");
    REQUIRE(raster.size() == 1u);
    const FeatureSupport* onRaster = encodingOf(raster[0], "dispersion");
    REQUIRE(onRaster != nullptr);
    CHECK(onRaster->transport == "raster");
    const std::vector<MaterialSupportReport> probes = withTransmissionTransport({r}, unrouted, "probes");
    REQUIRE(probes.size() == 1u);
    const FeatureSupport* onProbes = encodingOf(probes[0], "dispersion");
    REQUIRE(onProbes != nullptr);
    CHECK(onProbes->transport == "probes");
    CHECK(formatSupportSummary({r}, {}).find("dispersion:approximated(1)") != std::string::npos);

    // A description-file material: no glTF extension, a Phosphor field.
    MaterialSourceInfo info;
    info.name                          = "flint";
    const MaterialSupportReport file   = buildSupportReport(glass(0.2f, 1.0f), info);
    const FeatureSupport*       onFile = encodingOf(file, "dispersion");
    REQUIRE(onFile != nullptr);
    CHECK(onFile->source == "material-description-file");
    CHECK(onFile->label == InputLabel::Phosphor);

    // Controls (code under test): no value, an inactive volume and a volume without transmission have no encoding.
    CHECK(encodingOf(buildSupportReport(glass(0.2f, 0.0f), info), "dispersion") == nullptr);
    CHECK(encodingOf(buildSupportReport(glass(0.0f, 1.0f), info), "dispersion") == nullptr);
    MaterialDescription noTransmission = glass(0.2f, 1.0f);
    noTransmission.transmission.reset();
    CHECK(encodingOf(buildSupportReport(noTransmission, info), "dispersion") == nullptr);
}

// ===== P: the source scans =========================================================================================================

TEST_CASE("F16 29 P1: raster_transport_math.h holds the per-channel index of refraction") {
    const std::string math = codeOf("src/renderer/raster_transport_math.h");
    CHECK(countOf(math, MATH_HEAD) == 1u);
    CHECK(bodyAfter(math, MATH_HEAD) == MATH_BODY);
    // Canaries: the spread constant and the clamp of the red channel.
    CHECK(bodyAfter(damage(math, "*0.025f*dispersion;", "*0.05f*dispersion;"), MATH_HEAD) != MATH_BODY);
    CHECK(bodyAfter(damage(math, "returnPHOSPHOR_RAS_MAX(ior-halfSpread,1.0f);", "returnior-halfSpread;"), MATH_HEAD) != MATH_BODY);
}

TEST_CASE("F16 29 P2: raster_transport.h reads the record word and taps once per channel with the green channel's decisions") {
    const std::string code = codeOf("shaders/raster_transport.h");
    const auto        holds = [](const std::string& c) {
        return bodyAfter(c, DISP_HEAD) == DISP_BODY && bodyAfter(c, TAP_HEAD) == TAP_BODY;
    };
    CHECK(bodyAfter(code, DISP_HEAD) == DISP_BODY);
    CHECK(bodyAfter(code, TAP_HEAD) == TAP_BODY);
    CHECK(countOf(code, "normalize(view.eye-worldPos)") == 1u);
    CHECK(countOf(code, "rasterTransportVolume(") == 1u);
    // Canaries: `single-ior` (decision 12's control: the channel's index of refraction replaced by the green one, once per channel), the
    // channel of the green tap, the record word and the green foreground decision.
    CHECK_FALSE(holds(damage(code, "constfloatiorR=rasterTransportDispersionIor(ior,dispersion,0u);", "constfloatiorR=ior;")));
    CHECK_FALSE(holds(damage(code, "constfloatiorB=rasterTransportDispersionIor(ior,dispersion,2u);", "constfloatiorB=ior;")));
    CHECK_FALSE(holds(damage(code, "level(lodG)).g;", "level(lodG)).r;")));
    CHECK_FALSE(holds(damage(code, "->dispersion;", "->attenuationDistance;")));
    CHECK_FALSE(holds(damage(code, "returnrasterTransportThin(pyramid,pixel,lodG,width,height);", "returnfallback;")));
}

TEST_CASE("F16 29 P3: transparencyRowAt takes the dispersion and tests it at run time before the arms") {
    const std::string code = codeOf("shaders/transparency_shading.h");
    const auto        holds = [](const std::string& c) {
        const size_t helperAt = c.find(HELPER_HEAD);
        const size_t rowAt    = c.find(ROW_HEAD_A);
        return inOrderOnce(c, {ROW_HEAD_A, HEAD_NEEDLE, ROW_HEAD_B}) && countOf(c, HELPER_HEAD) == 1u &&
               bodyAfter(c, HELPER_HEAD) == HELPER_BODY && helperAt != std::string::npos && rowAt != std::string::npos &&
               helperAt < rowAt && inOrderOnce(bodyAfter(c, ROW_HEAD_B), {THICK, DISPERSIVE, ARM});
    };
    CHECK(holds(code));
    // Canaries: dispersion 0 sent down the three-tap path (the identity lost); the fallback radiance of the green channel dropped.
    CHECK_FALSE(holds(damage(code, "&&dispersion>0.0f;", "&&dispersion>=0.0f;")));
    CHECK_FALSE(holds(damage(code, "transparencyFallbackRadiance(worldPos,normal,greenIor,view,fallback)", "fallback.environment")));
}

TEST_CASE("F16 29 P4: every lit body passes its material's dispersion right after the fog") {
    const CodeList raw = litIncluders();
    REQUIRE(raw.size() >= 4u);
    CodeList files;
    files.reserve(raw.size());
    for (const std::pair<std::string, std::string>& file : raw) files.emplace_back(file.first, noWs(stripNonCode(file.second)));

    // Per file the fragment entries and the row calls agree; at least six entries in all.
    const auto holds = [](const CodeList& list) {
        size_t entries = 0;
        for (const std::pair<std::string, std::string>& file : list) {
            const size_t heads = countOf(file.second, "fragmentOitOuttransparency_lit");
            if (heads != countOf(file.second, CALL_NEEDLE)) return false;
            entries += heads;
        }
        return entries >= 6u;
    };
    CHECK(holds(files));

    // Canary: the CSM module holds the call twice; one argument removed breaks the equality.
    const std::string argument = "rasterTransportDispersion(frame,materials[in.materialIndex]),";
    CodeList          damaged  = files;
    bool              found    = false;
    for (std::pair<std::string, std::string>& file : damaged) {
        if (file.first != "transparency_lit_csm.metal") continue;
        REQUIRE(countOf(file.second, argument) >= 1u);
        file.second = replaceOnce(file.second, argument, "");
        found       = true;
    }
    REQUIRE(found);
    CHECK_FALSE(holds(damaged));
}

// ===== F16 29b: one predicate for the packed record word and the support report (the 29 merge review's finding 2) ==================

TEST_CASE("F16 29b D5: the support report lists the dispersion exactly when the record packs it (packedDispersion)") {
    // The shared predicate (src/renderer/material_description.h): a finite positive value is kept, everything else is 0.
    CHECK(packedDispersion(20.0f) == 20.0f);
    CHECK(packedDispersion(1.0e38f) == 1.0e38f);
    const std::vector<float> dropped{std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::nanf(""),
                                     -1.0f, 0.0f};
    for (const float value : dropped) {
        CAPTURE(value);
        CHECK(packedDispersion(value) == 0.0f);
    }

    // The finding: +inf was reported (`dispersion > 0`) but packed 0.  Now it is neither reported nor packed.
    MaterialSourceInfo info;
    info.name                          = "flint";
    const MaterialDescription infinite = glass(0.2f, std::numeric_limits<float>::infinity());
    CHECK(encodingOf(buildSupportReport(infinite, info), "dispersion") == nullptr);
    CHECK(packMaterialExtensions(infinite)[1].w[17] == 0u);

    // The same through the glTF loader: 1e39 is past the float range, so the parsed value is +inf (validate() only warns).
    const GltfMaterialParse p = parseOne(
        R"({"name":"prism","extensions":{"KHR_materials_transmission":{"transmissionFactor":1},"KHR_materials_volume":{"thicknessFactor":0.2},"KHR_materials_dispersion":{"dispersion":1e39}}})");
    REQUIRE(p.description.volume.has_value());
    REQUIRE(std::isinf(p.description.volume.value_or(VolumeBlock{}).dispersion));
    CHECK(encodingOf(buildSupportReport(p.description, p.info), "dispersion") == nullptr);
    CHECK(packMaterialExtensions(p.description)[1].w[17] == 0u);

    // Agreement on both sides of the predicate: listed <=> packed non-zero (20, 1 and 1e38 are listed and packed: the controls).
    struct Row {
        float value;
        bool  listed;
    };
    const std::vector<Row> rows{{20.0f, true},
                                {1.0f, true},
                                {1.0e38f, true},
                                {std::numeric_limits<float>::infinity(), false},
                                {-std::numeric_limits<float>::infinity(), false},
                                {std::nanf(""), false},
                                {-1.0f, false},
                                {0.0f, false}};
    for (const Row& row : rows) {
        CAPTURE(row.value);
        const MaterialDescription d = glass(0.2f, row.value);
        CHECK((encodingOf(buildSupportReport(d, info), "dispersion") != nullptr) == row.listed);
        CHECK((packMaterialExtensions(d)[1].w[17] != 0u) == row.listed);
    }
}
