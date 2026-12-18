// F16 ticket 28: liquids with a scene-depth thickness (RAS-4), engine side -- thirteen cases, no GPU.
// M1-M3 the arithmetic of src/renderer/raster_transport_math.h (the path of a plane-parallel layer from synthetic depths, the
// background, the cosine floor and the cap, the liquid predicate and the subset rule), D1-D3 the thickness source of the material
// description (featureActive(Volume), validate(), the description file round trip), S1 the SceneStore flag and liquid count, S2 the
// support report's `thickness_source` encoding, P1-P5 the source scans of shaders/raster_transport.h, shaders/transparency_shading.h,
// shaders/material_shading.h, the four lit modules and the host code (store, glass lane).  Every expected value is typed from the
// ticket / decision 07 / brief 28 (.scratch/f16/briefs/28.md); none is produced by the code under test.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_description_io.h"
#include "renderer/material_support.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/raster_transport_math.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_lit_rt.cpp) -----------------------------------------------------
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

// --- description helpers ---------------------------------------------------------------------------------------------------------------
// `d` with its volume block (a default one when it has none) given `source` and `thickness`; never d.volume->... (the optional is checked
// by value_or, clang-tidy bugprone-unchecked-optional-access).
MaterialDescription withVolume(MaterialDescription d, ThicknessSource source, float thickness) {
    VolumeBlock v     = d.volume.value_or(VolumeBlock{});
    v.thicknessSource = source;
    v.thickness       = thickness;
    d.volume          = v;
    return d;
}

// A description with a transmission block of factor 1 and nothing else.
MaterialDescription transmissive() {
    MaterialDescription d;
    d.transmission = TransmissionBlock{1.0f};
    return d;
}

// The number of validate() messages that contain `needle`.
size_t messagesNaming(const std::vector<std::string>& messages, const char* needle) {
    return static_cast<size_t>(std::count_if(messages.begin(), messages.end(), [needle](const std::string& m) { return m.find(needle) != std::string::npos; }));
}

// --- the store fixture (a copy of tests/test_transmission_route.cpp's World; `library` takes a volume block, `ownLiquid` replaces
// `ownTransmissive`) --------------------------------------------------------------------------------------------------------------------
constexpr u32 FEATURE = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;

struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    // A library material whose record and description agree.  `rawThick` sets MATERIAL_FLAG_SCENE_THICKNESS on the record given to
    // addMaterial (setMaterialDescription keeps every bit it does not own); `volume` is the description's volume block.
    u32 library(const std::string& name, bool blend, bool transmission, bool rawThick, const std::optional<VolumeBlock>& volume) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (rawThick) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        d.volume = volume;
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    // An instance of the cube on library material `materialIndex`, or with its own MaterialComponent.
    EntityID instance(u32 materialIndex) {
        const EntityID e = ecs.createEntity();
        TransformComponent xf{};
        xf.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f);
        xf.updateMatrix();
        ecs.addComponent(e, TransformComponent(xf)); // trivially copyable: addComponent takes an rvalue, a copy is the move
        MeshInstanceComponent mi{};
        mi.meshHandle    = mesh;
        mi.materialIndex = materialIndex;
        mi.setVisible(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    }

    EntityID ownLiquid() {
        const EntityID e = instance(0);
        MaterialComponent mc{};
        mc.blend = false;
        auto ext = std::make_shared<MaterialDescription>();
        ext->transmission = TransmissionBlock{1.0f};
        ext->volume       = VolumeBlock{};
        ext->volume->thicknessSource = ThicknessSource::SceneDepth;
        mc.extension      = std::move(ext);
        ecs.addComponent(e, std::move(mc));
        return e;
    }

    void edit(u32 index, MaterialAlphaMode mode) {
        MaterialDescription d = scene.materialDescriptions()[index];
        d.base.alphaMode = mode;
        REQUIRE(scene.setMaterialDescription(index, d));
    }

    void sync() { store.sync(ecs, scene); }
    std::string verify() const { return store.verifyAgainstEcs(ecs, scene); }
};

// The test's own brute force over the store's mirror (what the GPU holds): valid slots whose record has the transmission feature bit
// with a valid extension index, MATERIAL_FLAG_SCENE_THICKNESS and the VOLUME feature bit.
u32 bruteLiquid(const SceneStore& store) {
    const auto materials = store.materials();
    const auto instances = store.instances();
    u32        n         = 0;
    for (const GPUInstance& gi : instances) {
        if ((gi.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        REQUIRE(gi.materialIndex < materials.size());
        const GPUMaterial& m = materials[gi.materialIndex];
        const bool transmissive = (m.flags & FEATURE) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID;
        const bool thick        = (m.flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u;
        const bool volume       = ((m.flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURE_VOLUME) != 0u;
        if (transmissive && thick && volume) ++n;
    }
    return n;
}

// The number of records of the store's mirror that carry MATERIAL_FLAG_SCENE_THICKNESS.
u32 flaggedMaterials(const SceneStore& store) {
    const auto materials = store.materials();
    return static_cast<u32>(std::count_if(materials.begin(), materials.end(),
                                          [](const GPUMaterial& m) { return (m.flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u; }));
}

// sync + verify + the typed counts + the brute force + the subset rule + the flagged records + the ECS change lists cleared (what the
// engine does per frame).
void step(World& w, const char* what, u32 rasterTransport, u32 liquid, u32 rasterVolume, u32 flagged) {
    const std::string stepName = what;
    CAPTURE(stepName);
    w.sync();
    const std::string v = w.verify();
    REQUIRE_MESSAGE(v.empty(), v);
    CHECK(w.store.rasterTransportInstances() == rasterTransport);
    CHECK(w.store.liquidInstances() == liquid);
    CHECK(w.store.rasterVolumeInstances() == rasterVolume);
    CHECK(bruteLiquid(w.store) == liquid);
    CHECK(w.store.liquidInstances() <= w.store.rasterVolumeInstances());
    CHECK(flaggedMaterials(w.store) == flagged);
    w.ecs.endFrame();
}

} // namespace

// ===== M: the arithmetic ==========================================================================================================

TEST_CASE("F16 28 M1: rasterTransportLiquidPath is the exact path of a plane-parallel layer from synthetic depths") {
    // (viewDistance, depthFragment, depthOpaque, cosSurfaceView, cosSurfaceRefracted) -> x = H / cosSurfaceRefracted, camera (0, 3, 2)
    // looking at (0, 0, -1), near 0.05, layer y = 0 over a bed at y = -H, ior 1.33 (float64 closed form, brief 28 "Typed numbers").
    CHECK(std::fabs(rasterTransportLiquidPath(4.242640687f, 0.01178511302f, 0.01010152545f, 0.7071067812f, 0.8469583573f) - 0.590347797f) <= 1e-5f);
    CHECK(std::fabs(rasterTransportLiquidPath(6.020797289f, 0.008838834765f, 0.007576144084f, 0.4982728791f, 0.7583092993f) - 0.659361557f) <= 1e-5f);
    CHECK(std::fabs(rasterTransportLiquidPath(4.007804885f, 0.01488645855f, 0.01275982162f, 0.7485394339f, 0.8668528248f) - 0.576799182f) <= 1e-5f);

    // Control (code under test, the depth enters): the bed at H = 1 gives twice the path.
    const float deeper = rasterTransportLiquidPath(4.242640687f, 0.01178511302f, 0.008838834765f, 0.7071067812f, 0.8469583573f);
    CHECK(std::fabs(deeper - 1.180695593f) <= 1e-5f);
    CHECK(std::fabs(deeper - 0.590347797f) > 0.5f);
}

TEST_CASE("F16 28 M2: the background, the cosine floor and the cap of rasterTransportLiquidPath") {
    CHECK(rasterTransportLiquidPath(4.0f, 0.01f, 0.0f, 0.5f, 1.0f) == 5000.0f); // the cleared depth 0: s = 1e4
    CHECK(rasterTransportLiquidPath(4.0f, 0.01f, 0.0f, 1.0f, 0.5f) == 1e4f);    // 2e4 capped
    CHECK(rasterTransportLiquidPath(1.0f, 0.02f, 0.01f, 0.5f, 0.05f) == 5.0f);  // the floor 0.1 acts below 0.1
    CHECK(rasterTransportLiquidPath(3.0f, 0.01f, 0.01f, 0.7f, 0.8f) == 0.0f);   // equal depths

    // Control (the floor acts below 0.1 only).
    CHECK(rasterTransportLiquidPath(1.0f, 0.02f, 0.01f, 0.5f, 0.2f) == 2.5f);
}

TEST_CASE("F16 28 M3: rasterTransportLiquid needs MATERIAL_FLAG_SCENE_THICKNESS and the VOLUME feature bit; a routed liquid is a volume boundary") {
    const u32 liquid = MATERIAL_FLAG_SCENE_THICKNESS | (MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT);
    CHECK(rasterTransportLiquid(liquid));
    CHECK(rasterTransportLiquid(liquid | MATERIAL_FLAG_BLEND | (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)));
    CHECK_FALSE(rasterTransportLiquid(MATERIAL_FLAG_SCENE_THICKNESS));
    CHECK_FALSE(rasterTransportLiquid(MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT));
    CHECK_FALSE(rasterTransportLiquid(0u));

    // Control (the shift matters): unshifted, the VOLUME bit is bit 6 of the flags (= 96 with the flag), a flag bit.
    CHECK_FALSE(rasterTransportLiquid(MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FEATURE_VOLUME));

    // The subset rule (R13): a routed liquid is a routed volume boundary.
    const u32 f = MATERIAL_FLAG_SCENE_THICKNESS | ((MATERIAL_FEATURE_TRANSMISSION | MATERIAL_FEATURE_VOLUME) << MATERIAL_FEATURE_SHIFT);
    CHECK(rasterTransportLiquid(f));
    CHECK(rasterTransportMaterial(f, 0u, false));
    CHECK(rasterTransportVolumeBoundary(f));

    CHECK(OpaqueDepthCopyState::Liquid == 2u); // 23b's frozen bit
}

// ===== D: the description =========================================================================================================

TEST_CASE("F16 28 D1: the thickness source, featureActive(Volume) and sceneDepthThickness") {
    CHECK(VolumeBlock{}.thicknessSource == ThicknessSource::Hint);

    const MaterialDescription liquid = withVolume(transmissive(), ThicknessSource::SceneDepth, 0.0f);
    CHECK(featureActive(liquid, MaterialFeature::Volume));
    CHECK(sceneDepthThickness(liquid));
    CHECK(featureMask(liquid) == 96u); // TRANSMISSION 32 | VOLUME 64

    const MaterialDescription hint = withVolume(transmissive(), ThicknessSource::Hint, 0.0f);
    CHECK_FALSE(featureActive(hint, MaterialFeature::Volume));
    CHECK(featureMask(hint) == 32u);
    CHECK_FALSE(sceneDepthThickness(hint));

    const MaterialDescription thick = withVolume(transmissive(), ThicknessSource::Hint, 0.1f);
    CHECK(featureActive(thick, MaterialFeature::Volume));

    CHECK_FALSE(sceneDepthThickness(transmissive())); // no volume block

    // Control (the rule is keyed on the source, the hint-0 case): the same thickness 0, the source decides.
    CHECK_FALSE(featureActive(withVolume(transmissive(), ThicknessSource::Hint, 0.0f), MaterialFeature::Volume));
    CHECK(featureActive(withVolume(transmissive(), ThicknessSource::SceneDepth, 0.0f), MaterialFeature::Volume));
}

TEST_CASE("F16 28 D2: validate refuses scene depth without transmission, on a layer stack and with a volumetric subsurface block") {
    const MaterialDescription legal = withVolume(transmissive(), ThicknessSource::SceneDepth, 0.0f);
    CHECK(validate(legal).empty());

    // Without a transmission block, and with a transmission block of factor 0: exactly the one message.
    const MaterialDescription noTransmission = withVolume(MaterialDescription{}, ThicknessSource::SceneDepth, 0.0f);
    const std::vector<std::string> bare = validate(noTransmission);
    REQUIRE(bare.size() == 1u);
    CHECK(bare[0] == "volume.thicknessSource scene-depth requires transmission");

    MaterialDescription zeroFactor = withVolume(MaterialDescription{}, ThicknessSource::SceneDepth, 0.0f);
    zeroFactor.transmission        = TransmissionBlock{0.0f};
    const std::vector<std::string> zero = validate(zeroFactor);
    REQUIRE(zero.size() == 1u);
    CHECK(zero[0] == "volume.thicknessSource scene-depth requires transmission");

    // A layer stack.
    MaterialDescription layered = legal;
    LayerStack          stack;
    stack.mask.index = 7u;
    MaterialLayer layer;
    layer.materialName = "x";
    stack.layers.push_back(layer);
    layered.layers = stack;
    CHECK(messagesNaming(validate(layered), "volume.thicknessSource scene-depth is refused on a layer stack") == 1u);

    // A volumetric subsurface block.
    MaterialDescription subsurface = withVolume(transmissive(), ThicknessSource::SceneDepth, 0.1f);
    SubsurfaceBlock     block;
    block.mode            = SubsurfaceMode::Volumetric;
    block.weight          = 0.5f;
    subsurface.subsurface = block;
    const std::vector<std::string> refused = validate(subsurface);
    CHECK(messagesNaming(refused, "volume.thicknessSource scene-depth is refused with a volumetric subsurface block") == 1u);
    CHECK(messagesNaming(refused, "thicknessSource") == 1u); // no other message names the field

    // Control (keyed on the source): the three illegal descriptions with a hint source give no message that names the field.
    CHECK(messagesNaming(validate(withVolume(noTransmission, ThicknessSource::Hint, 0.0f)), "thicknessSource") == 0u);
    CHECK(messagesNaming(validate(withVolume(layered, ThicknessSource::Hint, 0.0f)), "thicknessSource") == 0u);
    CHECK(messagesNaming(validate(withVolume(subsurface, ThicknessSource::Hint, 0.1f)), "thicknessSource") == 0u);
}

TEST_CASE("F16 28 D3: the description file round trip of volume.thicknessSource") {
    const MaterialDescription liquid = withVolume(transmissive(), ThicknessSource::SceneDepth, 0.0f);
    std::string               json;
    std::string               error;
    REQUIRE(saveMaterialDescriptions({{"water", liquid}}, json, error));
    CHECK(countOf(json, "\"thicknessSource\": \"scene-depth\"") == 1u);

    std::vector<NamedMaterial> loaded;
    REQUIRE(loadMaterialDescriptions(json, loaded, error));
    REQUIRE(loaded.size() == 1u);
    CHECK(loaded[0].description.volume.value_or(VolumeBlock{}).thicknessSource == ThicknessSource::SceneDepth);
    std::string again;
    REQUIRE(saveMaterialDescriptions(loaded, again, error));
    CHECK(again == json);

    // A version-1 file loads with Hint.
    const std::string versionOne =
        R"({"schema": "phosphor-material-description", "version": 1, "materials": [{"name": "glass", "transmission": {"factor": 1.0}, "volume": {"thickness": 0.1}}]})";
    std::vector<NamedMaterial> legacy;
    REQUIRE(loadMaterialDescriptions(versionOne, legacy, error));
    REQUIRE(legacy.size() == 1u);
    CHECK(legacy[0].description.volume.value_or(VolumeBlock{}).thicknessSource == ThicknessSource::Hint);

    // An unknown value and a non-string value are refused with the path.
    const std::string unknownValue =
        R"({"schema": "phosphor-material-description", "version": 2, "materials": [{"name": "water", "transmission": {"factor": 1.0}, "volume": {"thicknessSource": "liquid"}}]})";
    std::vector<NamedMaterial> refused;
    std::string                refusedError;
    CHECK_FALSE(loadMaterialDescriptions(unknownValue, refused, refusedError));
    CHECK(refusedError.find("thicknessSource") != std::string::npos);
    CHECK(refusedError.find("unknown value 'liquid'") != std::string::npos);
    const std::string numberValue =
        R"({"schema": "phosphor-material-description", "version": 2, "materials": [{"name": "water", "transmission": {"factor": 1.0}, "volume": {"thicknessSource": 1}}]})";
    std::string numberError;
    CHECK_FALSE(loadMaterialDescriptions(numberValue, refused, numberError));
    CHECK(numberError.find("expected a string") != std::string::npos);

    // An override sets SceneDepth and keeps the thickness of the loaded version-1 material.
    const std::string overrideJson =
        R"({"schema": "phosphor-material-overrides", "version": 2, "overrides": [{"name": "glass", "volume": {"thicknessSource": "scene-depth"}}]})";
    std::string overrideError;
    REQUIRE(applyMaterialOverrides(overrideJson, legacy, overrideError));
    const VolumeBlock overridden = legacy[0].description.volume.value_or(VolumeBlock{});
    CHECK(overridden.thicknessSource == ThicknessSource::SceneDepth);
    CHECK(overridden.thickness == 0.1f);

    // D2 through the override path: a scene-depth source on a material without a transmission block is refused.
    const std::string plainJson =
        R"({"schema": "phosphor-material-overrides", "version": 2, "overrides": [{"name": "plain", "volume": {"thicknessSource": "scene-depth"}}]})";
    std::vector<NamedMaterial> plain{{"plain", MaterialDescription{}}};
    std::string                plainError;
    CHECK_FALSE(applyMaterialOverrides(plainJson, plain, plainError));
    CHECK(plainError.find("requires transmission") != std::string::npos);

    // Control (the writer omits Hint): a hint volume saves without the key.
    std::string hintJson;
    REQUIRE(saveMaterialDescriptions({{"water", withVolume(transmissive(), ThicknessSource::Hint, 0.1f)}}, hintJson, error));
    CHECK(hintJson.find("thicknessSource") == std::string::npos);
}

// ===== S: the store and the support report ========================================================================================

TEST_CASE("F16 28 S1: SceneStore sets the liquid flag from the description and counts the liquid instances") {
    World w;
    w.store.setTransmissionRouting(true, false);

    VolumeBlock water;
    water.attenuationColor    = {0.25f, 0.6f, 0.8f};
    water.attenuationDistance = 1.0f;
    water.thicknessSource     = ThicknessSource::SceneDepth;
    VolumeBlock water2        = water;
    water2.thickness          = 0.05f;

    const u32 glass     = w.library("glass", false, true, false, std::nullopt);
    const u32 waterMat  = w.library("water", false, true, false, water);
    const u32 water2Mat = w.library("water2", true, true, false, water2);
    const u32 hint      = w.library("hint", false, true, false, VolumeBlock{0.2f});
    const u32 raw       = w.library("raw", false, true, true, std::nullopt); // the raw record carries the flag itself (24's fixture)
    w.instance(glass);    // e0
    w.instance(waterMat); // e1
    const EntityID e2 = w.instance(water2Mat);
    const EntityID e3 = w.instance(hint);
    w.instance(raw); // e4: the raw record's own flag, no volume feature
    w.ownLiquid();   // e5: a component material with a scene-depth description

    step(w, "sync", 4u, 3u, 3u, 4u);

    // The producer is the store: the library record never carries the flag, the applied one does (and the volume feature bit).
    const auto applied = w.store.materials();
    REQUIRE(raw < applied.size());
    CHECK((applied[waterMat].flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u);
    CHECK((applied[waterMat].flags & (MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT)) != 0u);
    CHECK((w.scene.materials()[waterMat].flags & MATERIAL_FLAG_SCENE_THICKNESS) == 0u);
    CHECK((applied[hint].flags & MATERIAL_FLAG_SCENE_THICKNESS) == 0u);
    CHECK((applied[raw].flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u); // kept (the OR rule)

    w.ecs.getComponent<MeshInstanceComponent>(e3).materialIndex = waterMat;
    step(w, "e3 -> water", 5u, 4u, 4u, 4u);

    // water re-described with source Hint: thickness 0, so no volume feature and no flag.
    REQUIRE(w.scene.setMaterialDescription(waterMat, withVolume(w.scene.materialDescriptions()[waterMat], ThicknessSource::Hint, 0.0f)));
    step(w, "water re-described with Hint", 3u, 2u, 2u, 3u);

    w.ecs.destroyEntity(e2);
    step(w, "e2 destroyed", 2u, 1u, 1u, 3u);

    // The final state with routing disabled.
    SceneStore off;
    off.setTransmissionRouting(false, false);
    off.sync(w.ecs, w.scene);
    const std::string offVerify = off.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(offVerify.empty(), offVerify);
    CHECK(off.liquidInstances() == 0u);

    // Routing configured AFTER the sync: F16 closure (OIT5, third review item 2) -- the setter recounts every routed count from the
    // applied records (it used to apply to later writes only, which left 0 here against the brute force's 1, e5).
    SceneStore late;
    late.sync(w.ecs, w.scene);
    late.setTransmissionRouting(true, false);
    CHECK(late.liquidInstances() == 1u);
    CHECK(bruteLiquid(late) == 1u);
}

TEST_CASE("F16 28 S2: the support report lists thickness_source labelled Phosphor for a scene-depth material") {
    MaterialSourceInfo info;
    info.name = "water";
    const MaterialDescription   liquid = withVolume(transmissive(), ThicknessSource::SceneDepth, 0.0f);
    const MaterialSupportReport report = buildSupportReport(liquid, info);

    const auto isSource = [](const FeatureSupport& e) { return e.feature == "thickness_source"; };
    REQUIRE(std::count_if(report.encodings.begin(), report.encodings.end(), isSource) == 1);
    const auto encoding = std::find_if(report.encodings.begin(), report.encodings.end(), isSource);
    REQUIRE(encoding != report.encodings.end());
    CHECK(encoding->level == SupportLevel::Approximated);
    CHECK(encoding->label == InputLabel::Phosphor);
    CHECK(encoding->source == "material-description-file");
    CHECK(encoding->approximation ==
          "liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer;liquid_depth_lookup_at_own_pixel_not_refracted_texel");
    const auto isVolume = [](const FeatureSupport& f) { return f.feature == "volume"; };
    CHECK(std::any_of(report.features.begin(), report.features.end(), isVolume));

    // The two ids are 03's: each occurs exactly once in the table's raster-transport entry, followed by ';' or the end.
    const std::string table  = currentSupportTable().rasterTransport.approximation;
    const auto        idOnce = [&table](const char* id) {
        std::string followed = id;
        followed += ';';
        const std::string bare = id;
        const bool        ends = table.size() >= bare.size() && table.compare(table.size() - bare.size(), bare.size(), bare) == 0;
        return countOf(table, followed) + (ends ? 1u : 0u) == 1u;
    };
    CHECK(idOnce("liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer"));
    CHECK(idOnce("liquid_depth_lookup_at_own_pixel_not_refracted_texel"));

    // Control (the encoding follows the source): a hint volume of thickness 0 has no such encoding and no volume feature.
    const MaterialSupportReport hint = buildSupportReport(withVolume(transmissive(), ThicknessSource::Hint, 0.0f), info);
    CHECK(std::count_if(hint.encodings.begin(), hint.encodings.end(), isSource) == 0);
    CHECK_FALSE(std::any_of(hint.features.begin(), hint.features.end(), isVolume));
}

// ===== P: the source scans ========================================================================================================

namespace {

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

constexpr const char* FRAGMENT_ENTRY = "fragmentOitOuttransparency_lit";
// The row call from 28's argument on: it starts at in.normal, so an argument ticket 29 inserts between fogLT and in.normal leaves it intact.
constexpr const char* CALL_SUFFIX_28 = ",in.normal,opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));";

// Each (name, code) pair: as many call suffixes as fragment entries; at least six fragment entries over the list.
bool bodiesOk(const CodeList& codes) {
    size_t entries = 0;
    for (const auto& file : codes) {
        const std::string& code = file.second;
        const size_t fragments  = countOf(code, FRAGMENT_ENTRY);
        entries += fragments;
        if (countOf(code, CALL_SUFFIX_28) != fragments) return false;
    }
    return entries >= 6u;
}

} // namespace

TEST_CASE("F16 28 P1: raster_transport.h holds the liquid path of one ior from the depth samples and the math header its two helpers") {
    const std::string code = codeOf("shaders/raster_transport.h");
    const std::string math = codeOf("src/renderer/raster_transport_math.h");

    const char* const THICKNESS_HEAD =
        "static__attribute__((unused))floatrasterTransportLiquidThickness(floatfragmentDepth,floatdepthOpaque,float3worldPos,float3vertexNormal,float3normal,floatior,RasterTransportViewview){";
    const char* const THICKNESS_BODY =
        "constfloat3toEye=view.eye-worldPos;constfloatviewDistance=length(toEye);constfloat3v=toEye/viewDistance;constfloat3plane=normalize(vertexNormal);constRasterTransportVecr=rasterTransportDirection(rasterTransportVecOf(v),rasterTransportVecOf(normal),ior);returnrasterTransportLiquidPath(viewDistance,fragmentDepth,depthOpaque,abs(dot(plane,v)),abs(dot(plane,float3(r.x,r.y,r.z))));";

    const auto shaderOk = [&](const std::string& c) {
        if (bodyAfter(c, THICKNESS_HEAD) != THICKNESS_BODY) return false;
        if (countOf(c, "normalize(view.eye-worldPos)") != 1u) return false;
        return countOf(c, "opaqueDepth.read(pixel,0u)") == 0u; // the helper reads no texture: the caller's one read serves every channel
    };
    const auto mathOk = [](const std::string& m) {
        if (bodyAfter(m, "boolrasterTransportLiquid(u32materialFlags){") !=
            "return(materialFlags&MATERIAL_FLAG_SCENE_THICKNESS)!=0u&&((materialFlags>>MATERIAL_FEATURE_SHIFT)&MATERIAL_FEATURE_VOLUME)!=0u;")
            return false;
        return bodyAfter(m, "floatrasterTransportLiquidPath(floatviewDistance,floatdepthFragment,floatdepthOpaque,floatcosSurfaceView,floatcosSurfaceRefracted){") ==
               "constfloats=depthOpaque>0.0f?viewDistance*(depthFragment/depthOpaque-1.0f):1e4f;returnPHOSPHOR_RAS_MIN(s*cosSurfaceView/PHOSPHOR_RAS_MAX(cosSurfaceRefracted,0.1f),1e4f);";
    };
    CHECK(shaderOk(code));
    CHECK(mathOk(math));

    // Canaries: the refracted cosine lost (the ior no longer enters the path); no cosine floor.
    CHECK_FALSE(shaderOk(damage(code, "abs(dot(plane,float3(r.x,r.y,r.z)))", "abs(dot(plane,v))")));
    CHECK_FALSE(mathOk(damage(math, "PHOSPHOR_RAS_MAX(cosSurfaceRefracted,0.1f)", "cosSurfaceRefracted")));
}

TEST_CASE("F16 28 P2: transparencyRowAt takes the vertex normal and evaluates the liquid before 27's thick predicate") {
    const std::string code = codeOf("shaders/transparency_shading.h");

    const char* const HELPER_HEAD =
        "static__attribute__((unused))float3transparencyLiquidBackground(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatior,floatroughness,floatpath,RasterTransportViewview,uint2pixel,uintwidth,uintheight,uintlevels,floatfragmentDepth,RasterTransportFallbackfallback){";
    const char* const ROW_HEAD = "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,";
    const char* const TAIL =
        ",boolfogOn,float4fog,floatdispersion,float3vertexNormal,texture2d<float>opaqueDepth,floatfragmentDepth,RasterTransportFallbackfallback,float3worldPos,RasterTransportViewview){";
    const char* const HELPER_BODY =
        "returnrasterTransportVolume(pyramid,opaqueDepth,worldPos,normal,ior,path,rasterTransportLod(roughness,ior,width,levels),view,pixel,width,height,fragmentDepth,transparencyFallbackRadiance(worldPos,normal,ior,view,fallback));";
    const char* const ABSORPTION =
        "if(liquid)value.transmittedWeight*=bsdfVolumeAbsorption(float3(value.lobes.attenuationColor[0],value.lobes.attenuationColor[1],value.lobes.attenuationColor[2]),value.lobes.attenuationDistance,liquidPath);";

    const auto rowOk = [&](const std::string& c) {
        if (!inOrderOnce(c, {HELPER_HEAD, ROW_HEAD, TAIL})) return false;
        if (bodyAfter(c, HELPER_HEAD) != HELPER_BODY) return false;
        const std::string body = bodyAfter(c, TAIL);
        if (!inOrderOnce(body, {"constfloat3bg0=levels!=0u?pyramid.read(pixel,0u).rgb:float3(0.0f);",
                                "constboolliquid=levels!=0u&&rasterTransportLiquid(materialFlags);",
                                "constfloatliquidDepth=liquid?opaqueDepth.read(pixel,0u).x:0.0f;",
                                "constfloatliquidPath=liquid?rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,value.lobes.ior,view):0.0f;",
                                ABSORPTION,
                                "constboolthick=lobeHas(value.lobes.features,MATERIAL_FEATURE_VOLUME)&&value.lobes.volumeThickness>0.0f;",
                                "constfloat3bgR=levels==0u?float3(0.0f):dispersive?transparencyDispersiveBackground(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,dispersion,dispersiveThickness,value.roughness,view,pixel,width,height,levels,fragmentDepth,fallback):liquid?transparencyLiquidBackground(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,value.roughness,liquidPath,view,pixel,width,height,levels,fragmentDepth,fallback):thick?",
                                "constRasterTransportRowrow="}))
            return false;
        return countOf(body, "opaqueDepth.read(pixel,0u)") == 1u; // ONE read of the copy, at the own pixel
    };
    CHECK(rowOk(code));

    // Canaries: the scene path's absorption lost; the thickness taken from the hint (the RAS-4 control in CPU form); no lookup of the copy.
    CHECK_FALSE(rowOk(damage(code, ABSORPTION, "")));
    CHECK_FALSE(rowOk(damage(code, "liquidPath,view,pixel,width,height,levels", "value.lobes.volumeThickness,view,pixel,width,height,levels")));
    CHECK_FALSE(rowOk(damage(code, "opaqueDepth.read(pixel,0u).x", "fragmentDepth")));
}

TEST_CASE("F16 28 P3: every lit body passes in.normal before 27b's arguments") {
    const CodeList includers = litIncluders();
    REQUIRE(includers.size() >= 4u);
    for (const char* name : {"transparency_lit.metal", "transparency_lit_vc.metal", "transparency_lit_rt.metal", "transparency_lit_csm.metal"}) {
        const bool found = std::any_of(includers.begin(), includers.end(), [name](const auto& file) { return file.first == name; });
        CHECK(found);
    }

    CodeList codes;
    codes.reserve(includers.size());
    for (const auto& file : includers) codes.emplace_back(file.first, noWs(stripNonCode(file.second)));
    CHECK(bodiesOk(codes));

    // Canary (replaceOnce on a copy of the list: the CSM module holds the needle twice, damage would refuse): one CSM call without
    // the plane argument.
    CodeList csmDamaged = codes;
    for (auto& file : csmDamaged) {
        if (file.first == "transparency_lit_csm.metal") file.second = replaceOnce(file.second, ",in.normal,opaqueDepth,", ",in.worldPos,opaqueDepth,");
    }
    CHECK_FALSE(bodiesOk(csmDamaged));
}

TEST_CASE("F16 28 P4: material_shading.h's liquid block keys the absorption on both bits and the flag; its #else line is the base line") {
    const std::string raw = repoText("shaders/material_shading.h"); // stripNonCode would drop the # lines

    const std::string liquidBlock =
        "    if (transOn && transFactor > 0.0f) {\n"
        "#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // F16 ticket 28 (directive N6): a raster-transport liquid's row applies the absorption over the scene path\n"
        "        const bool sceneThickness =\n"
        "            (kTransparency & TRANSPARENCY_FRAGMENT) != 0u && (kTransparency & TRANSPARENCY_RASTER_TRANSPORT) != 0u &&\n"
        "            (m.flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u;\n"
        "        const float3 absorption = volThickness > 0.0f && !sceneThickness ? bsdfVolumeAbsorption(volAttenuationColor, volAttenuationDistance, volThickness) : float3(1.0f);\n"
        "#else\n"
        "        const float3 absorption = volThickness > 0.0f ? bsdfVolumeAbsorption(volAttenuationColor, volAttenuationDistance, volThickness) : float3(1.0f);\n"
        "#endif";
    const std::string baseLine =
        "        const float3 absorption = volThickness > 0.0f ? bsdfVolumeAbsorption(volAttenuationColor, volAttenuationDistance, volThickness) : float3(1.0f);";

    const auto blockOk = [&](const std::string& text) {
        if (countOf(text, liquidBlock) != 1u) return false;
        if (countOf(text, baseLine) != 1u) return false;
        if (countOf(text, "sceneThickness") != 2u) return false;
        return countOf(text, "PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE") == 3u;
    };
    CHECK(blockOk(raw));

    // Canaries: the key reduced to bit 3 alone (the ticket's text, R7); the non-lit modules' line changed.
    CHECK_FALSE(blockOk(damage(raw, "            (kTransparency & TRANSPARENCY_FRAGMENT) != 0u && (kTransparency & TRANSPARENCY_RASTER_TRANSPORT) != 0u &&",
                               "            (kTransparency & TRANSPARENCY_FRAGMENT) != 0u &&")));
    CHECK_FALSE(blockOk(damage(raw, "#else\n        const float3 absorption = volThickness > 0.0f ?", "#else\n        const float3 absorption = volThickness >= 0.0f ?")));
}

TEST_CASE("F16 28 P5: the store produces the flag and counts the liquid, the glass lane sets the Liquid bit") {
    const std::string storeCpp = codeOf("src/renderer/scene_store.cpp");
    const std::string storeH   = codeOf("src/renderer/scene_store.h");
    const std::string glass    = codeOf("src/app/engine_f16_glass.cpp");

    const auto eachOnce = [](const std::string& hay, const std::vector<std::string>& needles) {
        for (const std::string& n : needles) {
            if (countOf(hay, n) != 1u) return false;
        }
        return true;
    };
    const auto storeOk = [&eachOnce](const std::string& cpp, const std::string& h) {
        return eachOnce(cpp, {"gm.flags=(gm.flags&~(MATERIAL_FEATURES_ALL<<MATERIAL_FEATURE_SHIFT))|(mask<<MATERIAL_FEATURE_SHIFT);if(desc&&sceneDepthThickness(*desc))gm.flags|=MATERIAL_FLAG_SCENE_THICKNESS;",
                              "exp.flags=(exp.flags&~(MATERIAL_FEATURES_ALL<<MATERIAL_FEATURE_SHIFT))|(mask<<MATERIAL_FEATURE_SHIFT);if(desc&&sceneDepthThickness(*desc))exp.flags|=MATERIAL_FLAG_SCENE_THICKNESS;",
                              "[[nodiscard]]boolroutedLiquid(constGPUMaterial&m)const{returnrouted(m)&&rasterTransportLiquid(m.flags);}",
                              "if(routedLiquid(materials_[m]))++lqInstances_;", "if(routedLiquid(materials_[m]))--lqInstances_;",
                              "if(lqInstances!=lqInstances_)return;", "u32SceneStore::liquidInstances()const{returnimpl_->lqInstances_;}"}) &&
               countOf(h, "u32liquidInstances()const;") == 1u;
    };
    const auto glassOk = [](const std::string& c) {
        return inOrderOnce(bodyAfter(c, "voidEngine::prepareF16Glass(u32renderWidth,u32renderHeight){"),
                           {"if(store_&&store_->rasterVolumeInstances()>0u)consumers|=OpaqueDepthCopy::RasterVolume;",
                            "if(store_&&store_->liquidInstances()>0u)consumers|=OpaqueDepthCopy::Liquid;", "depthCopy_->setConsumers(consumers);"});
    };
    CHECK(storeOk(storeCpp, storeH));
    CHECK(glassOk(glass));

    // Canaries: no producer; the wrong consumer bit; the count not maintained.
    CHECK_FALSE(storeOk(damage(storeCpp, "if(desc&&sceneDepthThickness(*desc))gm.flags|=MATERIAL_FLAG_SCENE_THICKNESS;", ""), storeH));
    CHECK_FALSE(glassOk(damage(glass, "consumers|=OpaqueDepthCopy::Liquid;", "consumers|=OpaqueDepthCopy::RasterVolume;")));
    CHECK_FALSE(storeOk(damage(storeCpp, "if(routedLiquid(materials_[m]))++lqInstances_;", ""), storeH));
}
