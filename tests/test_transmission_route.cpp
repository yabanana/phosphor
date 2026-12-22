// F16 ticket 24 (engine side): transmission routing and the raster-transport draw path -- the routing table of decision 07 (R1), the
// predicate and its GPU form (R2), the SceneStore routed counts (R3), the list facts and bits (R4), the descriptors (R5), the presence set
// (R6), the skip twins per bits (R7), the support transport (R8), the rigs (R9), the launcher (R10) and source scans of the host hooks
// (R11).  Every expected value is typed from the ticket (.scratch/f16/issues/24-transmission-routing-raster-draw-path.md), decision 07 or
// the brief (.scratch/f16/briefs/24.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparent_order.cpp) ------------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines.  Newlines are kept.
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

// Index of the delimiter that closes the one at `open` (`open` is a '(' or a '{'), or npos.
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

// `text` with the FIRST `from` replaced by `to`; unchanged when `from` is absent (a canary that finds nothing changes nothing).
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

// Comments, strings and preprocessor lines removed, then every whitespace character removed.
std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

// Body (between the braces) of the function whose whitespace-free head ends in '{'; empty when absent.
std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

// Every needle occurs exactly once in `hay`, and in the given order.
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

bool eachOnce(const std::string& hay, const std::vector<std::string>& needles) {
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
    }
    return true;
}

// `code` with the one occurrence of `from` replaced by `to` (the anchor is required to exist exactly once).
std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

bool parseArgs(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

constexpr u32 FEATURE = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;

// --- the store fixture (a copy of tests/test_scene_store_blend.cpp's World with the transmission blocks of ticket 24) -----------

struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    // A library material whose record and description agree.  `thick` sets MATERIAL_FLAG_SCENE_THICKNESS on the record given to
    // addMaterial (setMaterialDescription keeps every bit it does not own).
    u32 library(const std::string& name, bool blend, bool transmission, bool thick) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (thick) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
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

    EntityID ownTransmissive(bool blend) {
        const EntityID e = instance(0);
        MaterialComponent mc{};
        mc.blend = blend;
        auto ext = std::make_shared<MaterialDescription>();
        ext->transmission = TransmissionBlock{1.0f};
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

struct RtCounts {
    u32 instances = 0, materials = 0;
    bool operator==(const RtCounts&) const = default;
};

// The test's brute force over the store's own mirror (what the GPU holds), with the test's own routing rule.
RtCounts bruteRt(const SceneStore& store, bool routeAll) {
    const auto materials = store.materials();
    std::vector<u8> seen(materials.size(), u8{0});
    RtCounts c;
    for (const GPUInstance& gi : store.instances()) {
        if ((gi.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        REQUIRE(gi.materialIndex < materials.size());
        const GPUMaterial& m = materials[gi.materialIndex];
        const bool transmissive = (m.flags & FEATURE) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID;
        const bool routed = transmissive && ((m.flags & (MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS)) != 0u || routeAll);
        if (!routed) continue;
        ++c.instances;
        if (seen[gi.materialIndex] == 0) {
            seen[gi.materialIndex] = 1;
            ++c.materials;
        }
    }
    return c;
}

RtCounts reportedRt(const SceneStore& store) { return {store.rasterTransportInstances(), store.rasterTransportMaterials()}; }

// R2's invariant on the mirror: no transmission feature bit without a valid extension group; the GPU form equals the host form.
void mirrorAgrees(const SceneStore& store) {
    for (const GPUMaterial& m : store.materials()) {
        if ((m.flags & FEATURE) != 0u) CHECK(m.extensionIndex != MATERIAL_EXTENSION_INVALID);
        if ((m.flags & FEATURE) != 0u && m.extensionIndex == MATERIAL_EXTENSION_INVALID) continue;
        for (const bool routeAll : {false, true}) {
            const u32 bits = transparencyListBits(true, 1u, routeAll);
            CHECK(rasterTransportCandidate(m.flags, bits) == rasterTransportMaterial(m.flags, m.extensionIndex, routeAll));
        }
    }
}

// sync + verify + typed counts + brute force + the R2 invariant + the ECS change lists cleared (what the engine does per frame).
void step(World& w, const char* what, RtCounts typed, bool routeAll) {
    const std::string stepName = what;
    CAPTURE(stepName);
    w.sync();
    const std::string v = w.verify();
    REQUIRE_MESSAGE(v.empty(), v);
    CHECK(reportedRt(w.store) == typed);
    CHECK(bruteRt(w.store, routeAll) == typed);
    mirrorAgrees(w.store);
    w.ecs.endFrame();
}

// The R3 scene: library `opaque`, `glass` (transmission, Opaque), `blend-glass` (transmission, Blend), `liquid` (transmission, Opaque,
// scene thickness), `unused` (transmission, Blend, never referenced); instances e0 -> opaque, e1 -> glass, e2, e3 -> blend-glass, e4 -> liquid.
struct Scene3 {
    World    w;
    u32      opaque = 0, glass = 0, blendGlass = 0, liquid = 0, unused = 0;
    EntityID e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0;
    Scene3() {
        opaque     = w.library("opaque", false, false, false);
        glass      = w.library("glass", false, true, false);
        blendGlass = w.library("blend-glass", true, true, false);
        liquid     = w.library("liquid", false, true, true);
        unused     = w.library("unused", true, true, false);
        e0         = w.instance(opaque);
        e1         = w.instance(glass);
        e2         = w.instance(blendGlass);
        e3         = w.instance(blendGlass);
        e4         = w.instance(liquid);
    }
};

// A fresh store on the world's CURRENT state, routing configured before its sync.
RtCounts freshCounts(World& w, bool enabled, bool routeAll, bool* routeAllOut = nullptr) {
    SceneStore s;
    s.setTransmissionRouting(enabled, routeAll);
    s.sync(w.ecs, w.scene);
    const std::string v = s.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(v.empty(), v);
    if (routeAllOut != nullptr) *routeAllOut = s.transmissionRouteAll();
    return reportedRt(s);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// R1: the routing table of decision 07 (ticket "Contracts"): 4 modes x RT on / off x 5 kinds = 40 rows, typed.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

struct Kind {
    const char* name;
    u32 flags, extension;
    bool routedRaster, routedOther; // rasterTransportMaterial under --transmission raster / under the other modes
    u32 bitsRaster, bitsOther;      // the list bits of a one-instance scene
    bool drawnRaster, drawnOther;   // drawn by the Transparency pass: candidateTransparent(flags, bits)
};

constexpr std::array<Kind, 5> kKinds{{
    {"opaque", 0u, MATERIAL_EXTENSION_INVALID, false, false, 0u, 0u, false, false},
    {"blend", MATERIAL_FLAG_BLEND, MATERIAL_EXTENSION_INVALID, false, false, 1u, 1u, true, true},
    {"glass", FEATURE, 0u, true, false, 7u, 0u, true, false},
    {"blend-glass", FEATURE | MATERIAL_FLAG_BLEND, 0u, true, true, 7u, 3u, true, true},
    {"liquid", FEATURE | MATERIAL_FLAG_SCENE_THICKNESS, 0u, true, true, 7u, 3u, true, true},
}};

constexpr std::array<const char*, 4> kModes{"auto", "rt", "probes", "raster"};

// The control: bit 1 derived from routeAll alone (the wrong rule the ticket's negative control names).
u32 bitsFromRouteAllOnly(bool routeAll, bool wanted) {
    return !wanted ? 0u : (TRANSPARENCY_BLEND | (routeAll ? (TRANSPARENCY_RASTER_TRANSPORT | TRANSPARENCY_ROUTE_TRANSMISSIVE) : 0u));
}

} // namespace

TEST_CASE("F16 24 R1: the routing table of decision 07 (modes x RT x kinds)") {
    u32 refused = 0, accepted = 0;
    for (const char* mode : kModes) {
        for (const char* rt : {"on", "off"}) {
            LaunchOptions o;
            std::string error;
            const std::string modeName = mode, rtName = rt;
            const bool expectRefused = (modeName == "rt" && rtName == "off") || (modeName == "probes" && rtName == "on");
            const bool parsed = parseArgs({"--render-path", "visibility", "--rt", rt, "--transmission", mode}, o, error);
            CAPTURE(modeName);
            CAPTURE(rtName);
            CAPTURE(error);
            CHECK(parsed == !expectRefused);
            if (expectRefused) {
                refused += 5; // five kinds
                continue;
            }
            accepted += 5;
            const bool rtOn = rtName == "on";
            const std::string effective = transmissionTransportName(effectiveTransmission(o.transmission, rtOn));
            const std::string wantName = modeName == "auto" ? (rtOn ? "rt" : "probes") : modeName;
            CHECK(effective == wantName);
            const bool routeAll = o.transmission == TransmissionTransport::Raster && o.debugTransmissionRoute;
            CHECK(routeAll == (modeName == "raster"));
            for (const Kind& k : kKinds) {
                const std::string kindName = k.name;
                CAPTURE(kindName);
                const bool wantRouted = routeAll ? k.routedRaster : k.routedOther;
                const bool routed = rasterTransportMaterial(k.flags, k.extension, routeAll);
                CHECK(routed == wantRouted);
                const bool wanted = (k.flags & MATERIAL_FLAG_BLEND) != 0u || routed;
                const u32 bits = transparencyListBits(wanted, routed ? 1u : 0u, routeAll);
                CHECK(bits == (routeAll ? k.bitsRaster : k.bitsOther));
                CHECK(candidateTransparent(k.flags, bits) == (routeAll ? k.drawnRaster : k.drawnOther));
                if ((bits & TRANSPARENCY_ROUTE_TRANSMISSIVE) != 0u) CHECK((bits & TRANSPARENCY_RASTER_TRANSPORT) != 0u);
                CHECK(((bits & TRANSPARENCY_RASTER_TRANSPORT) != 0u) == routed);
            }
        }
    }
    CHECK(refused == 10);
    CHECK(accepted == 30);

    // Extra rows: --debug-transmission-route off with --transmission raster (both RT states): nothing is routed by routeAll.
    for (const char* rt : {"on", "off"}) {
        LaunchOptions o;
        std::string error;
        const std::string rtName = rt;
        CAPTURE(rtName);
        CAPTURE(error);
        REQUIRE(parseArgs({"--render-path", "visibility", "--rt", rt, "--transmission", "raster", "--debug-transmission-route", "off"}, o, error));
        const bool routeAll = o.transmission == TransmissionTransport::Raster && o.debugTransmissionRoute;
        CHECK_FALSE(routeAll);
        const Kind& glass = kKinds[2];
        const Kind& blendGlass = kKinds[3];
        CHECK_FALSE(rasterTransportMaterial(glass.flags, glass.extension, routeAll));
        CHECK(transparencyListBits(false, 0u, routeAll) == 0u);
        CHECK(rasterTransportMaterial(blendGlass.flags, blendGlass.extension, routeAll));
        CHECK(transparencyListBits(true, 1u, routeAll) == 3u);
    }

    // The ticket's control: bit 1 from routeAll alone disagrees with the table on the row (auto, RT on, blend-glass).
    {
        const Kind& blendGlass = kKinds[3];
        CHECK(bitsFromRouteAllOnly(false, true) == 1u);
        CHECK(blendGlass.bitsOther == 3u);
        CHECK(bitsFromRouteAllOnly(false, true) != blendGlass.bitsOther);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R2: the predicate and the GPU form.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 24 R2: candidateTransparent is the hand rule for every flag combination and constant") {
    const std::array<u32, 4> flagBits{MATERIAL_FLAG_BLEND, MATERIAL_FLAG_SCENE_THICKNESS, FEATURE, MATERIAL_FLAG_DOUBLE_SIDED};
    const std::array<u32, 10> constants{0u, 1u, 2u, 3u, 6u, 7u, 8u, 9u, 11u, 15u};
    u32 combinations = 0;
    for (u32 mask = 0; mask < 16u; ++mask) {
        u32 flags = 0u;
        for (u32 i = 0; i < 4u; ++i)
            if ((mask & (1u << i)) != 0u) flags |= flagBits[i];
        for (const u32 bits : constants) {
            for (const u32 extension : {0u, MATERIAL_EXTENSION_INVALID}) {
                CAPTURE(flags);
                CAPTURE(bits);
                CAPTURE(extension);
                const bool blend = (flags & MATERIAL_FLAG_BLEND) != 0u, thick = (flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u,
                           feature = (flags & FEATURE) != 0u;
                const bool hand = ((bits & 1u) != 0u && blend) || ((bits & 2u) != 0u && feature && (blend || thick || (bits & 4u) != 0u));
                CHECK(candidateTransparent(flags, bits) == hand);
                if (bits == 0u || bits == 1u || bits == 8u || bits == 9u) CHECK(candidateTransparent(flags, bits) == (((bits & 1u) != 0u) && blend));
                ++combinations;
            }
        }
    }
    CHECK(combinations == 16u * 10u * 2u);
}

TEST_CASE("F16 24 R2: the GPU form and the host form agree on every record a store holds; a record without a group makes them differ") {
    Scene3 s;
    s.w.store.setTransmissionRouting(true, false);
    step(s.w, "sync", {3, 2}, false);
    // The control: a record with the feature bit and an invalid index (never produced by a store) separates the two forms.
    const u32 flags = FEATURE | MATERIAL_FLAG_BLEND;
    CHECK(rasterTransportCandidate(flags, transparencyListBits(true, 1u, false)));
    CHECK_FALSE(rasterTransportMaterial(flags, MATERIAL_EXTENSION_INVALID, false));
    CHECK(rasterTransportCandidate(flags, transparencyListBits(true, 1u, false)) != rasterTransportMaterial(flags, MATERIAL_EXTENSION_INVALID, false));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R3: the store counts (ticket acceptance 1).
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 24 R3: the routed counts follow every instance and material write") {
    Scene3 s;
    World& w = s.w;
    w.store.setTransmissionRouting(true, false);
    step(w, "sync", {3, 2}, false);
    CHECK_FALSE(w.store.transmissionRouteAll());

    w.ecs.getComponent<MeshInstanceComponent>(s.e1).materialIndex = s.blendGlass;
    step(w, "e1 -> blend-glass", {4, 2}, false);

    w.edit(s.glass, MaterialAlphaMode::Blend);
    step(w, "glass edited to Blend (unreferenced)", {4, 2}, false);

    w.ecs.getComponent<MeshInstanceComponent>(s.e0).materialIndex = s.glass;
    step(w, "e0 -> glass", {5, 3}, false);

    w.ecs.destroyEntity(s.e4);
    step(w, "e4 destroyed", {4, 2}, false);

    const EntityID e5 = w.ownTransmissive(true);
    step(w, "e5 with its own blended transmissive material", {5, 3}, false);

    w.ecs.getComponent<MaterialComponent>(e5).blend = false;
    step(w, "e5 opaque", {4, 2}, false);

    // `unused` counts nothing but is routed (the support report lists it).
    CHECK(w.store.routedToRasterTransport(s.unused));
    CHECK(w.store.routedToRasterTransport(s.blendGlass));
    CHECK_FALSE(w.store.routedToRasterTransport(s.opaque));
    CHECK_FALSE(w.store.routedToRasterTransport(1000000u));

    // The World's FINAL state through fresh stores (the World's own store is not synced again).
    bool routeAllFlag = false;
    CHECK(freshCounts(w, true, true, &routeAllFlag) == RtCounts{5, 3});
    CHECK(routeAllFlag);
    CHECK(freshCounts(w, false, false, &routeAllFlag) == RtCounts{0, 0});
    CHECK_FALSE(routeAllFlag);
    CHECK(freshCounts(w, false, true, &routeAllFlag) == RtCounts{0, 0});
    CHECK_FALSE(routeAllFlag);
    {
        SceneStore neverConfigured;
        neverConfigured.sync(w.ecs, w.scene);
        CHECK(reportedRt(neverConfigured) == RtCounts{0, 0});
        CHECK_FALSE(neverConfigured.transmissionRouteAll());
        CHECK_FALSE(neverConfigured.routedToRasterTransport(s.blendGlass));
    }

    // The initial scene, never stepped, routed by routeAll: e1 -> glass, e2, e3 -> blend-glass, e4 -> liquid.
    {
        Scene3 initial;
        CHECK(freshCounts(initial.w, true, true) == RtCounts{4, 3});
    }

    // Routing configured AFTER the sync: F16 closure (OIT5, third review item 2) -- the setter recounts every routed count from the
    // applied records (it used to apply to later writes only: 0 against the brute force's 4, which the verify check reported).
    {
        SceneStore late;
        late.sync(w.ecs, w.scene);
        late.setTransmissionRouting(true, false);
        CHECK(late.rasterTransportInstances() == 4u);
        CHECK(bruteRt(late, false).instances == 4u); // e0, e1, e2, e3 (e5 is Opaque without routeAll)
        CHECK(late.verifyAgainstEcs(w.ecs, w.scene).empty());
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R4: the list facts and bits.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 24 R4: the list facts carry the routed counts and the bits follow them") {
    // A store with only a routed glass instance (no blended material).
    World glass;
    const u32 glassMaterial = glass.library("glass", false, true, false);
    glass.instance(glassMaterial);
    // A store with only a blended non-transmissive instance.
    World blended;
    blended.instance(blended.library("blended", true, false, false));

    SceneStore routed;
    routed.setTransmissionRouting(true, true);
    routed.sync(glass.ecs, glass.scene);
    const TransparentListFacts routedFacts = transparentListFacts(true, true, routed);
    CHECK(routedFacts.rasterTransportInstances == 1u);
    CHECK(routedFacts.routeAll);
    CHECK(routedFacts.blendedInstances == 0u);
    CHECK(routedFacts.blendMaterials == 0u);
    CHECK(transparentKernelsWanted(routedFacts));
    CHECK(transparentListWanted(routedFacts));
    CHECK(transparentListBits(routedFacts) == 7u);
    CHECK(transparentListBits(transparentListFacts(false, true, routed)) == 0u);
    CHECK(transparentListBits(transparentListFacts(true, false, routed)) == 0u);

    SceneStore unrouted;
    unrouted.setTransmissionRouting(true, false);
    unrouted.sync(glass.ecs, glass.scene);
    const TransparentListFacts unroutedFacts = transparentListFacts(true, true, unrouted);
    CHECK(unroutedFacts.rasterTransportInstances == 0u);
    CHECK_FALSE(unroutedFacts.routeAll);
    CHECK_FALSE(transparentKernelsWanted(unroutedFacts));
    CHECK_FALSE(transparentListWanted(unroutedFacts));
    CHECK(transparentListBits(unroutedFacts) == 0u);

    SceneStore blendedOnly;
    blendedOnly.setTransmissionRouting(true, false);
    blendedOnly.sync(blended.ecs, blended.scene);
    const TransparentListFacts blendedFacts = transparentListFacts(true, true, blendedOnly);
    CHECK(blendedFacts.blendedInstances == 1u);
    CHECK(transparentListBits(blendedFacts) == 1u);
    CHECK(transparentListBits(blendedFacts) == TRANSPARENT_LIST_BITS);
    CHECK(transparentListBits(transparentListFacts(true, false, blendedOnly)) == 0u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R5: the descriptors.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

pipe::PipelineDesc typedBase() {
    pipe::PipelineDesc d;
    d.kind                   = pipe::PipelineKind::Render;
    d.label                  = "Visibility overflow fallback";
    d.functions              = {"forward_surface_vs", "forward_surface_lit_fs", ""};
    d.indirectCommandBuffers = true;
    d.imageblockSampleLength = 16;
    d.linkedFunctions        = {"linkedA", "linkedB"};
    d.output(0, rg::Format::RGBA16Float).output(1, rg::Format::RGBA16Float);
    d.constant(22, pipe::ConstantType::UInt, 5);
    return d;
}

// The bits of the constant `index`, or ~0u when absent; `count` receives how many constants carry that index.
u32 constantBits(const pipe::PipelineDesc& d, u32 index, u32& count) {
    u32 bits = 0xFFFFFFFFu;
    count    = 0;
    for (u32 i = 0; i < d.constantCount; ++i) {
        if (d.constants[i].index != index) continue;
        bits = d.constants[i].bits;
        ++count;
    }
    return bits;
}

u32 listBitsOf(const pipe::PipelineDesc& d) {
    u32 count = 0;
    const u32 bits = constantBits(d, 28u, count);
    CHECK(count == 1u);
    return bits;
}

} // namespace

TEST_CASE("F16 24 R5: the descriptors take the frame's list bits and keep the base for bit 1") {
    for (const char* kernel : {KERNEL_MESHLET_TCAND_COUNT, KERNEL_MESHLET_TCAND_SCAN, KERNEL_MESHLET_TCAND_WRITE, KERNEL_TRANSPARENT_ORDER_SORT,
                               KERNEL_TRANSPARENT_ORDER_PREFIX, KERNEL_TRANSPARENT_ORDER_WRITE}) {
        const std::string name = kernel;
        CAPTURE(name);
        const pipe::PipelineDesc base = transparentCandidateKernelDesc(kernel);
        const pipe::PipelineDesc one  = transparentCandidateKernelDesc(kernel, 1u);
        CHECK(pipe::canonicalString(base) == pipe::canonicalString(one));
        CHECK(base.label == one.label);
        CHECK(base.constantCount == 1u);
        CHECK(listBitsOf(base) == 1u);
        for (const u32 bits : {3u, 7u}) {
            const pipe::PipelineDesc d = transparentCandidateKernelDesc(kernel, bits);
            CAPTURE(bits);
            CHECK(d.constantCount == 1u);
            CHECK(d.constants[0].index == 28u);
            CHECK(d.constants[0].type == pipe::ConstantType::UInt);
            CHECK(listBitsOf(d) == bits);
            CHECK(d.label == base.label);
            CHECK(d.functions == base.functions);
            CHECK(d.kind == base.kind);
            CHECK(pipe::canonicalString(d) != pipe::canonicalString(base));
        }
    }

    // The skip twin.
    const pipe::PipelineDesc base = typedBase();
    const std::optional<pipe::PipelineDesc> twinDefault = overflowSkipDesc(base);
    const std::optional<pipe::PipelineDesc> twinOne     = overflowSkipDesc(base, 1u);
    const std::optional<pipe::PipelineDesc> twinSeven   = overflowSkipDesc(base, 7u);
    REQUIRE(twinDefault.has_value());
    REQUIRE(twinOne.has_value());
    REQUIRE(twinSeven.has_value());
    CHECK(pipe::canonicalString(*twinDefault) == pipe::canonicalString(*twinOne));
    REQUIRE(twinSeven->constantCount == twinOne->constantCount);
    CHECK(twinSeven->constantCount == 2u);
    CHECK(twinSeven->constants[twinSeven->constantCount - 1u].index == 28u);
    CHECK(twinSeven->constants[twinSeven->constantCount - 1u].type == pipe::ConstantType::UInt);
    CHECK(twinSeven->constants[twinSeven->constantCount - 1u].bits == 7u);
    CHECK(listBitsOf(*twinOne) == 1u);
    for (u32 i = 0; i + 1u < twinSeven->constantCount; ++i) {
        CHECK(twinSeven->constants[i].index == twinOne->constants[i].index);
        CHECK(twinSeven->constants[i].bits == twinOne->constants[i].bits);
    }
    CHECK(twinSeven->label == twinOne->label);
    CHECK(twinSeven->functions == twinOne->functions);
    CHECK(twinSeven->linkedFunctions == twinOne->linkedFunctions);
    CHECK(twinSeven->kind == twinOne->kind);
    CHECK(twinSeven->indirectCommandBuffers == twinOne->indirectCommandBuffers);
    CHECK(twinSeven->imageblockSampleLength == twinOne->imageblockSampleLength);

    // The Transparency draws: bit 3 is added to the frame's bits (F16 ticket 14a: the lit pair replaces the unlit and indexed draws).
    CHECK(pipe::canonicalString(transparencyLitMeshDesc(0u)) == pipe::canonicalString(transparencyLitMeshDesc(0u, 1u)));
    CHECK(pipe::canonicalString(transparencyLitIndexedDesc(0u)) == pipe::canonicalString(transparencyLitIndexedDesc(0u, 1u)));
    CHECK(listBitsOf(transparencyLitMeshDesc(0u)) == 9u);
    CHECK(listBitsOf(transparencyLitMeshDesc(0u, 3u)) == 11u);
    CHECK(listBitsOf(transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 7u)) == 15u);
    CHECK(listBitsOf(transparencyLitIndexedDesc(0u)) == 9u);
    CHECK(listBitsOf(transparencyLitIndexedDesc(0u, 3u)) == 11u);
    CHECK(listBitsOf(transparencyLitIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 7u)) == 15u);

    // F16 ticket 14a: 09a's three carry no list bits (constant 28 = TRANSPARENCY_FRAGMENT only); the lit pair takes them.
    const std::vector<pipe::PipelineDesc> base3 = transparencyRequestList();
    REQUIRE(base3.size() == 3u);
    for (const pipe::PipelineDesc& d : base3) CHECK(listBitsOf(d) == 8u);
    // Control (code under test): the lit pair's key follows the bits for one union.
    CHECK(pipe::canonicalString(transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 7u)) !=
          pipe::canonicalString(transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT)));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R6: the presence set.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
};

TransparencyFrameFacts routedFacts(u32 blended, u32 routed, bool listRuns, bool final) {
    TransparencyFrameFacts f;
    f.effective                = true;
    f.blendedInstances         = blended;
    f.rasterTransportInstances = routed;
    f.listRuns                 = listRuns;
    f.pipelinesFinal           = final;
    return f;
}

} // namespace

TEST_CASE("F16 24 R6: a routed-only scene wants the Transparency pass") {
    CHECK(transparencyPassWanted(routedFacts(0, 3, true, true)));
    CHECK_FALSE(transparencyPassWanted(routedFacts(0, 0, true, true)));
    CHECK_FALSE(transparencyPassWanted(routedFacts(0, 3, false, true)));
    CHECK(transparencyPassWanted(routedFacts(2, 0, true, true))); // the base rule is unchanged

    StateUnderTest state;
    state.update(routedFacts(0, 3, true, false));
    CHECK(state.wanted());
    CHECK_FALSE(state.present());
    CHECK(state.deferredFrames() == 1u);
    CHECK(state.version() == 0u);
    state.update(routedFacts(0, 3, true, true));
    CHECK(state.present());
    CHECK(state.version() == 1u);
    state.update(routedFacts(0, 0, true, true));
    CHECK_FALSE(state.present());
    CHECK(state.version() == 2u);
    CHECK(state.deferredFrames() == 1u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R7: the skip twins per bits.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

class FakeCache final : public OverflowSkipCache {
public:
    std::vector<pipe::PipelineDesc> descs;
    std::set<pipe::PipelineHandle> finals;
    std::unordered_map<pipe::PipelineKey, pipe::PipelineHandle> byKey;
    std::vector<pipe::PipelineDesc> asked;
    u32 requests = 0, waits = 0;
    pipe::PipelineHandle lastRequested = pipe::INVALID_PIPELINE;

    pipe::PipelineHandle addBase(const pipe::PipelineDesc& d) {
        descs.push_back(d);
        return static_cast<pipe::PipelineHandle>(descs.size() - 1);
    }
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return descs.at(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override {
        ++requests;
        asked.push_back(desc);
        const pipe::PipelineKey key = pipe::pipelineKey(desc);
        const auto known            = byKey.find(key);
        if (known != byKey.end()) {
            lastRequested = known->second;
            return known->second;
        }
        const pipe::PipelineHandle h = addBase(desc);
        byKey.emplace(key, h);
        lastRequested = h;
        return h;
    }
    void waitReady(pipe::PipelineHandle h) override {
        ++waits;
        finals.insert(h);
    }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return finals.count(h) != 0; }
};

} // namespace

TEST_CASE("F16 24 R7: the skip twins are requested and served per list bits; 0 is ignored") {
    FakeCache cache;
    const pipe::PipelineHandle base = cache.addBase(typedBase());
    OverflowSkipPipelines owner("test pass");
    CHECK(owner.listBits() == 1u);

    owner.setListBits(7u);
    owner.request(cache, base, true);
    // F16 R7 (third review, finding 1): a routed load also waits for the TRANSPARENCY_BLEND twin (un-routing the last routed instance is an
    // edit the BLEND gate never holds).
    REQUIRE(cache.requests == 2u);
    CHECK(pipe::canonicalString(cache.asked[0]).find("c28:u=7") != std::string::npos);
    CHECK(listBitsOf(cache.asked[0]) == 7u);
    CHECK(listBitsOf(cache.asked[1]) == 1u);
    const pipe::PipelineHandle twin7 = cache.byKey.at(pipe::pipelineKey(cache.asked[0]));
    const pipe::PipelineHandle twin1 = cache.byKey.at(pipe::pipelineKey(cache.asked[1]));
    CHECK(cache.isFinal(twin7));
    CHECK(cache.isFinal(twin1));
    CHECK(cache.waits == 2u);
    CHECK(owner.lookups() == 2u);

    owner.setListBits(1u);
    owner.setFrame(true, false, true);
    CHECK(owner.serve(cache, base) == twin1); // prewarmed at the load: served at once
    CHECK(owner.misses() == 0u);

    owner.setListBits(3u);
    const pipe::PipelineHandle first = owner.serve(cache, base);
    CHECK(cache.requests == 3u);
    CHECK(listBitsOf(cache.asked[2]) == 3u);
    CHECK(owner.lookups() == 3u);
    CHECK(first == base); // the bits-3 twin is not final: a counted miss, the base is encoded
    CHECK_FALSE(owner.served());
    CHECK(owner.misses() == 1u);

    owner.setListBits(7u);
    const pipe::PipelineHandle second = owner.serve(cache, base);
    CHECK(cache.requests == 3u);
    CHECK(owner.served());
    CHECK(second == twin7);
    CHECK(owner.lookups() == 3u);

    owner.setListBits(0u);
    CHECK(owner.listBits() == 7u);
    const pipe::PipelineHandle third = owner.serve(cache, base);
    CHECK(cache.requests == 3u);
    CHECK(third == twin7);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R8: the support transport.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

// A verbatim copy of the BASE supportToJson (material_support.cpp at this brief's base) and the file-local helpers it uses.
bool hasExtension(const std::vector<std::string>& list, const char* name) {
    return std::find(list.begin(), list.end(), name) != list.end();
}

using LevelCounts = std::array<u32, 3>;

void addUnknown(std::vector<std::string>& unknown, const std::vector<std::string>& more) {
    for (const auto& e : more)
        if (!hasExtension(unknown, e.c_str())) unknown.push_back(e);
}

std::string baseSupportToJson(const std::vector<MaterialSupportReport>& materials,
                              const std::vector<std::string>& assetUnknown) {
    using Json = nlohmann::json;
    auto supportJson = [](const FeatureSupport& f) {
        Json e;
        e["feature"]       = f.feature;
        e["support"]       = supportLevelName(f.level);
        e["approximation"] = f.approximation;
        e["source"]        = f.source;
        e["label"]         = inputLabelName(f.label);
        return e;
    };
    auto countsJson = [](const LevelCounts& c) {
        return Json{{"implemented", c[0]}, {"approximated", c[1]}, {"unsupported", c[2]}};
    };
    Json root;
    root["schema"] = "phosphor.materials.v3"; // v3 (F16 ticket 03): root `systems` (particles, decals); per-material keys are the v2 keys
    root["count"]  = materials.size();
    LevelCounts base{}, features{}, encodings{};
    Json list = Json::array();
    std::vector<std::string> unknown = assetUnknown;
    for (const auto& m : materials) {
        Json mj;
        mj["name"] = m.name;
        if (m.valid()) {
            ++base[static_cast<size_t>(m.base.level)];
            mj["base"] = supportJson(m.base);
        }
        Json fj = Json::array(), ej = Json::array();
        for (const auto& f : m.features) {
            ++features[static_cast<size_t>(f.level)];
            fj.push_back(supportJson(f));
        }
        for (const auto& f : m.encodings) {
            ++encodings[static_cast<size_t>(f.level)];
            ej.push_back(supportJson(f));
        }
        mj["features"]           = std::move(fj);
        mj["encodings"]          = std::move(ej);
        mj["unknown_extensions"] = m.unknownExtensions;
        mj["warnings"]           = m.warnings;
        addUnknown(unknown, m.unknownExtensions);
        list.push_back(std::move(mj));
    }
    root["base"]                     = countsJson(base);
    root["features"]                 = countsJson(features);
    root["encodings"]                = countsJson(encodings);
    root["unknown_extensions"]       = unknown;
    root["asset_unknown_extensions"] = assetUnknown;
    root["materials"]                = std::move(list);
    {
        // F16: particles and decals are not materials; their declared approximations live in a systems section.
        const MaterialSupportTable& table = currentSupportTable();
        Json systems = Json::array();
        const auto addSystem = [&](const char* name, const FeatureSupportEntry& entry) {
            systems.push_back(Json{{"system", name}, {"support", supportLevelName(entry.level)}, {"approximation", entry.approximation}});
        };
        addSystem("particles", table.systems.particles);
        addSystem("decals", table.systems.decals);
        root["systems"] = std::move(systems);
    }
    return root.dump(2);
}

MaterialSupportReport reportOf(const std::string& name, bool transmission) {
    MaterialDescription d;
    if (transmission) d.transmission = TransmissionBlock{1.0f};
    MaterialSourceInfo info;
    info.name = name;
    return buildSupportReport(d, info);
}

const FeatureSupport* transmissionFeature(const MaterialSupportReport& r) {
    for (const FeatureSupport& f : r.features)
        if (f.feature == std::string(featureName(MaterialFeature::Transmission))) return &f;
    return nullptr;
}

size_t transportKeys(const std::string& json) { return countOf(json, "\"transport\""); }

} // namespace

TEST_CASE("F16 24 R8: the transport is attached at report time and omitted when empty") {
    const std::vector<std::string> none;
    const MaterialSupportReport plain = reportOf("plain", false);
    const MaterialSupportReport glass = reportOf("glass", true);
    REQUIRE(plain.valid());
    REQUIRE(glass.valid());
    REQUIRE(transmissionFeature(glass) != nullptr);
    CHECK(transmissionFeature(plain) == nullptr);

    // A report without transmission serialises exactly as the base serialiser does.
    CHECK(supportToJson({plain}, none) == baseSupportToJson({plain}, none));
    CHECK(transportKeys(supportToJson({plain}, none)) == 0u);

    const std::string originalApproximation = transmissionFeature(glass)->approximation;
    const std::string rasterIds             = currentSupportTable().rasterTransport.approximation;
    REQUIRE_FALSE(rasterIds.empty());
    CHECK(rasterIds != originalApproximation);

    const std::vector<u8> one{1};
    const std::vector<u8> zero{0};
    const std::vector<MaterialSupportReport> routed = withTransmissionTransport({glass}, one, "probes");
    REQUIRE(routed.size() == 1u);
    REQUIRE(transmissionFeature(routed[0]) != nullptr);
    CHECK(transmissionFeature(routed[0])->transport == "raster");
    CHECK(transmissionFeature(routed[0])->approximation == rasterIds);

    const std::vector<MaterialSupportReport> unrouted = withTransmissionTransport({glass}, zero, "probes");
    REQUIRE(transmissionFeature(unrouted[0]) != nullptr);
    CHECK(transmissionFeature(unrouted[0])->transport == "probes");
    CHECK(transmissionFeature(unrouted[0])->approximation == originalApproximation);

    // Beyond routed.size(), an invalid report and the other features are copied unchanged but for the transmission entry's transport.
    const std::vector<MaterialSupportReport> beyond = withTransmissionTransport({plain, glass}, one, "rt");
    CHECK(transmissionFeature(beyond[1])->transport == "rt");
    CHECK(beyond[0].features.size() == plain.features.size());
    const MaterialSupportReport invalid;
    const std::vector<MaterialSupportReport> withInvalid = withTransmissionTransport({invalid}, one, "rt");
    CHECK_FALSE(withInvalid[0].valid());

    // The JSON of the routed report has exactly one "transport" key more than the base serialiser's, the others none.
    const std::string routedJson = supportToJson(routed, none);
    CHECK(transportKeys(routedJson) == transportKeys(baseSupportToJson(routed, none)) + 1u);
    CHECK(transportKeys(baseSupportToJson(routed, none)) == 0u);
    CHECK(transportKeys(supportToJson({plain}, none)) == transportKeys(baseSupportToJson({plain}, none)));

    // Control: a serialiser that writes "" for an empty transport differs from the base on the non-transmissive report.
    nlohmann::json emptyWriter = nlohmann::json::parse(baseSupportToJson({plain}, none));
    for (nlohmann::json& m : emptyWriter["materials"]) m["base"]["transport"] = "";
    CHECK(emptyWriter.dump(2) != baseSupportToJson({plain}, none));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R9 (names): the four route rigs and their fields are valid scenarios outside scenarios().
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 24 R9: the route rigs are valid scenarios outside the ten names") {
    REQUIRE(TransparencyValidation::validScenario("route-glass"));
    for (const char* name : {"route-glass", "route-twin-blend", "route-mixed", "route-toggle", "route-glass/mirror=1", "route-twin-blend/mirror=1"}) {
        const std::string rig = name;
        CAPTURE(rig);
        CHECK(TransparencyValidation::validScenario(rig));
    }
    for (const char* name : {"route-mixed/mirror=1", "route-toggle/mirror=1", "route-glass/mirror=0", "route-glass/mirror=1/mirror=1", "route-glass/bg=1",
                             "route-twin-blend/mirror=0", "route-mixed/bg=1", "route-glass/", "route-glas"}) {
        const std::string rig = name;
        CAPTURE(rig);
        CHECK_FALSE(TransparencyValidation::validScenario(rig));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10);
    for (const std::string_view name : TransparencyValidation::scenarios()) CHECK(name.rfind("route-", 0) != 0);
    for (const char* name : {"route-glass", "route-twin-blend", "route-mixed", "route-toggle"}) {
        const std::string rig = name;
        CAPTURE(rig);
        CHECK(TransparencyValidation::environmentRadiance(rig) == 0.5f);
        CHECK(TransparencyValidation::toggleTarget(rig).empty() == (rig != "route-toggle"));
        const TransparencyValidation bench(rig);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.0f, 4.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.0f, 0.0f));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R11: source scans (each predicate with a canary it rejects).
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 24 R11: the lane statements of engine_f16_oit.cpp") {
    const std::string code = codeOf("src/app/engine_f16_oit.cpp");

    const std::string load = bodyAfter(code, "voidEngine::loadF16TransparentList(){");
    REQUIRE_FALSE(load.empty());
    const std::vector<std::string> loadNeedles{"if(transparentKernelsWanted(facts))mesh_->requestTransparentKernels(true);",
                                               "if(transparentKernelsWanted(facts))mesh_->retargetTransparentKernels(transparentListBits(facts),true);",
                                               "if(transparency_)transparency_->setListBits(transparentListBits(facts));",
                                               "transparency_->requestAll(true);"};
    CHECK(inOrderOnce(load, loadNeedles));
    CHECK_FALSE(inOrderOnce(damage(load, loadNeedles[1], ""), loadNeedles));

    const std::string prepare = bodyAfter(code, "boolEngine::prepareF16TransparentList(){");
    REQUIRE_FALSE(prepare.empty());
    const std::vector<std::string> prepareNeedles{"mesh_->requestTransparentKernels(false);",
                                                  "mesh_->retargetTransparentKernels(transparentListBits(facts),false);"};
    CHECK(inOrderOnce(prepare, prepareNeedles));
    CHECK_FALSE(inOrderOnce(damage(prepare, prepareNeedles[1], ""), prepareNeedles));

    const std::string pass = bodyAfter(code, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    REQUIRE_FALSE(pass.empty());
    const std::vector<std::string> passNeedles{"transparency_->setListBits(transparentListBits(list));",
                                               "if(transparentKernelsWanted(list))transparency_->requestAll(false);",
                                               "facts.blendedInstances=store_->blendedInstanceCount();",
                                               "facts.rasterTransportInstances=list.rasterTransportInstances;"};
    CHECK(inOrderOnce(pass, passNeedles));
    CHECK_FALSE(inOrderOnce(damage(pass, passNeedles[3], ""), passNeedles));

    const std::string loadSkip = bodyAfter(code, "voidEngine::loadF16OverflowSkip(){");
    REQUIRE_FALSE(loadSkip.empty());
    const std::string loadBits =
        "constu32bits=transparentListBits(transparentListFacts(options_.visibility,options_.transparency,*store_));";
    CHECK(countOf(loadSkip, loadBits) == 1);
    CHECK(countOf(loadSkip, "requestTransparentOverflow(true,bits)") == 3);
    CHECK(countOf(damage(loadSkip, loadBits, ""), loadBits) == 0);

    const std::string prepareSkip = bodyAfter(code, "voidEngine::prepareF16OverflowSkip(){");
    REQUIRE_FALSE(prepareSkip.empty());
    CHECK(countOf(prepareSkip, "constu32bits=transparentListBits(facts);") == 1);
    CHECK(countOf(prepareSkip, "requestTransparentOverflow(false,bits)") == 3);
    CHECK(countOf(prepareSkip, "setTransparentOverflowSkip(skip,control,wanted,bits)") == 3);
    CHECK(countOf(damage(prepareSkip, "constu32bits=transparentListBits(facts);", ""), "constu32bits=transparentListBits(facts);") == 0);
}

TEST_CASE("F16 24 R11: MeshRenderer retargets the six kernels and records the bits of the slot") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");

    const std::string retarget = bodyAfter(code, "voidMeshRenderer::retargetTransparentKernels(u32listBits,boolloading){");
    REQUIRE_FALSE(retarget.empty());
    const std::vector<std::string> pairs{"{&kTCandCount_,KERNEL_MESHLET_TCAND_COUNT}", "{&kTCandScan_,KERNEL_MESHLET_TCAND_SCAN}",
                                         "{&kTCandWrite_,KERNEL_MESHLET_TCAND_WRITE}", "{&kTOrderSort_,KERNEL_TRANSPARENT_ORDER_SORT}",
                                         "{&kTOrderPrefix_,KERNEL_TRANSPARENT_ORDER_PREFIX}", "{&kTOrderWrite_,KERNEL_TRANSPARENT_ORDER_WRITE}"};
    CHECK(eachOnce(retarget, pairs));
    CHECK(countOf(retarget, "transparentCandidateKernelDesc(k.second,listBits)") == 1);
    CHECK_FALSE(eachOnce(damage(retarget, pairs[3], ""), pairs));

    const std::string prepare = bodyAfter(code, "voidMeshRenderer::prepareTransparentList(constFrameParams&params){");
    REQUIRE_FALSE(prepare.empty());
    const std::string first = "tSlotBits_[params.slot]=tKernelBits_;";
    CHECK(prepare.rfind(first, 0) == 0);
    CHECK(countOf(prepare, first) == 1);
    // Canary: the statement moved after `frame_.transparentList=`.
    const std::string without = damage(prepare, first, "");
    const size_t assignAt     = without.find("frame_.transparentList=");
    REQUIRE(assignAt != std::string::npos);
    const size_t assignEnd = without.find(';', assignAt);
    REQUIRE(assignEnd != std::string::npos);
    const std::string moved = without.substr(0, assignEnd + 1) + first + without.substr(assignEnd + 1);
    CHECK(countOf(moved, first) == 1);
    CHECK_FALSE(moved.rfind(first, 0) == 0);
    CHECK(moved.find(first) > moved.find("frame_.transparentList="));
}

TEST_CASE("F16 24 R11: TransparencyPasses replaces the draw handles and requests its list with the bits") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");

    const std::string setBits = bodyAfter(code, "voidTransparencyPasses::setListBits(u32bits){");
    REQUIRE_FALSE(setBits.empty());
    // F16 ticket 14a: setListBits only selects the drawn lit pair (requestLit requests it with the caller's loading flag).
    const std::vector<std::string> handles{"if(bits==0u||bits==listBits_)return;", "listBits_=bits;"};
    CHECK(eachOnce(setBits, handles));
    CHECK_FALSE(eachOnce(damage(setBits, handles[1], ""), handles));

    const std::string all = bodyAfter(code, "voidTransparencyPasses::requestAll(boolloading){");
    REQUIRE_FALSE(all.empty());
    CHECK(countOf(all, "transparencyRequestList()") == 1); // F16 ticket 14a: 09a's three carry no list bits
    CHECK(countOf(all, "listBits_") == 0);
    CHECK(countOf(damage(all, "transparencyRequestList()", "transparencyRequestList(listBits_)"), "listBits_") == 1);
}

TEST_CASE("F16 24 R11: the three owners forward the bits before their unchanged call") {
    struct Owner {
        const char* file;
        const char* requestHead;
        const char* requestBody;
        const char* skipHead;
        const char* skipBody;
    };
    const std::array<Owner, 3> owners{{
        {"src/platform/metal/visibility_renderer.cpp",
         "voidVisibilityRenderer::requestTransparentOverflow(boolloading,u32listBits){",
         "overflowSkip_.setListBits(listBits);requestOverflowSkip(overflowSkip_,pipelines_,fallback_,loading);",
         "voidVisibilityRenderer::setTransparentOverflowSkip(boolskip,boolcontrol,boolwanted,u32listBits){",
         "overflowSkip_.setListBits(listBits);overflowSkip_.setFrame(skip,control,wanted);"},
        {"src/platform/metal/shadow_passes.cpp", "voidShadowPasses::requestTransparentOverflow(boolloading,u32listBits){",
         "impl_->overflowSkip.setListBits(listBits);requestOverflowSkip(impl_->overflowSkip,impl_->pipelines,impl_->receiver,loading);",
         "voidShadowPasses::setTransparentOverflowSkip(boolskip,boolcontrol,boolwanted,u32listBits){",
         "impl_->overflowSkip.setListBits(listBits);impl_->overflowSkip.setFrame(skip,control,wanted);"},
        {"src/platform/metal/direct_lighting_passes.cpp", "voidDirectLightingPasses::requestTransparentOverflow(boolloading,u32listBits){",
         "impl_->overflowSkip.setListBits(listBits);requestOverflowSkip(impl_->overflowSkip,impl_->p,impl_->receiver,loading);",
         "voidDirectLightingPasses::setTransparentOverflowSkip(boolskip,boolcontrol,boolwanted,u32listBits){",
         "impl_->overflowSkip.setListBits(listBits);impl_->overflowSkip.setFrame(skip,control,wanted);"},
    }};
    for (const Owner& o : owners) {
        const std::string file = o.file;
        CAPTURE(file);
        const std::string code = codeOf(o.file);
        const std::string request = bodyAfter(code, o.requestHead);
        const std::string skip = bodyAfter(code, o.skipHead);
        CHECK(request == o.requestBody);
        CHECK(skip == o.skipBody);
        // Canary: a wrapper without the forwarding statement differs.
        CHECK(damage(request, "setListBits(listBits);", "") != o.requestBody);
    }
}

TEST_CASE("F16 24 R11: the glass lane, the engine hunk and the self-check carry the routed bits") {
    const std::string glass = codeOf("src/app/engine_f16_glass.cpp");
    const std::string pyramid =
        "opaquePyramid_->setRequested(options_.debugOpaquePyramid||(store_&&store_->rasterTransportInstances()>0u));";
    CHECK(countOf(glass, pyramid) == 1);
    CHECK(countOf(damage(glass, pyramid, "opaquePyramid_->setRequested(options_.debugOpaquePyramid);"), pyramid) == 0);

    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string hunk =
        "store_->setBlendGate(options_.visibility&&options_.transparency);"
        "store_->setTransmissionRouting(options_.visibility&&options_.transparency,"
        "options_.transmission==TransmissionTransport::Raster&&options_.debugTransmissionRoute);";
    CHECK(countOf(engine, hunk) == 1);
    CHECK(countOf(damage(engine, hunk, "store_->setBlendGate(options_.visibility&&options_.transparency);"), hunk) == 0);

    const std::string check = codeOf("src/platform/metal/meshlet_check.cpp");
    const std::string bits = "in.transparencyBits=mesh.transparentSlotBits(slot);";
    CHECK(countOf(check, bits) == 1);
    const size_t listAt = check.find("in.transparentList=");
    const size_t bitsAt = check.find(bits);
    REQUIRE(listAt != std::string::npos);
    CHECK(bitsAt > listAt);
    CHECK(countOf(damage(check, bits, ""), bits) == 0);
}

TEST_CASE("F16 24 R11: no shader names the routing header and the includers of the predicate are the five of gate 24-HEADER-SCOPE") {
    const auto includers = [](const std::string& needle, const std::vector<std::string>& extra) {
        std::vector<std::string> names = extra;
        const std::filesystem::path root = std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders";
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
            if (!entry.is_regular_file()) continue;
            const std::string ext = entry.path().extension().string();
            if (ext != ".metal" && ext != ".h" && ext != ".inc" && ext != ".def") continue;
            if (readFile(entry.path()).find(needle) != std::string::npos) names.push_back(entry.path().filename().string());
        }
        std::sort(names.begin(), names.end());
        return names;
    };
    CHECK(includers("transmission_route.h", {}).empty());
    const std::vector<std::string> five{"forward.metal", "forward_overflow_skip.metal", "material_passes_decals.metal", "meshlet_transparent.metal",
                                        "meshlet_transparent_order.metal", "transparency_draw.metal",
                                        "transparency_lit_vc.metal"}; // F16 ticket 14b: the _vc module copies transparency_vs (candidateTransparent)
    CHECK(includers("transparent_candidates.h", {}) == five);
    // Canary: a sixth name in the list the predicate reads.
    CHECK(includers("transparent_candidates.h", {"sixth.metal"}) != five);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// R9 (store): the rigs through a real store; R10: the launcher accepts the frozen commands.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

struct RigWorld {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

struct RigCounts {
    RtCounts routed;
    u32 blended = 0, instances = 0, bits = 0;
};

RigCounts rigCounts(const SceneStore& store) {
    RigCounts c;
    c.routed    = reportedRt(store);
    c.blended   = store.blendedInstanceCount();
    c.instances = store.instanceCount();
    c.bits      = transparentListBits(transparentListFacts(true, true, store));
    return c;
}

void syncRig(RigWorld& w) {
    w.store.sync(w.ecs, w.scene);
    const std::string v = w.store.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(v.empty(), v);
    w.ecs.endFrame();
}

// Builds `scenario`, configures the routing BEFORE the first sync and returns the counts after it.
RigCounts rigAt(const std::string& scenario, bool routeAll) {
    RigWorld w;
    TransparencyValidation bench(scenario);
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.setTransmissionRouting(true, routeAll);
    syncRig(w);
    return rigCounts(w.store);
}

} // namespace

TEST_CASE("F16 24 R9: the rigs through a real store: routed counts, bits, mirror and support") {
    // route-glass: instance counts 384 cells + 3; routed (3, 3) under raster, (0, 0) otherwise (and with routeAll false).
    for (const bool routeAll : {false, true}) {
        const RigCounts glass = rigAt("route-glass", routeAll);
        CHECK(glass.instances == 387u);
        CHECK(glass.routed == (routeAll ? RtCounts{3, 3} : RtCounts{0, 0}));
        CHECK(glass.bits == (routeAll ? 7u : 0u));
        const RigCounts twin = rigAt("route-twin-blend", routeAll);
        CHECK(twin.instances == 387u);
        CHECK(twin.routed == RtCounts{0, 0});
        CHECK(twin.blended == 3u);
        CHECK(twin.bits == 1u);
        const RigCounts mixed = rigAt("route-mixed", routeAll);
        CHECK(mixed.instances == 388u);
        CHECK(mixed.routed == (routeAll ? RtCounts{4, 4} : RtCounts{1, 1}));
        CHECK(mixed.blended == 1u);
        CHECK(mixed.bits == (routeAll ? 7u : 3u));
        const RigCounts toggle = rigAt("route-toggle", routeAll);
        CHECK(toggle.instances == 387u);
        CHECK(toggle.routed == (routeAll ? RtCounts{3, 3} : RtCounts{0, 0}));
        CHECK(toggle.bits == (routeAll ? 7u : 0u));
    }

    // route-toggle: the pane flips every 20th update.
    for (const bool routeAll : {false, true}) {
        RigWorld w;
        TransparencyValidation bench("route-toggle", OitOrder{}, 20);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.setTransmissionRouting(true, routeAll);
        syncRig(w);
        CHECK(rigCounts(w.store).routed == (routeAll ? RtCounts{3, 3} : RtCounts{0, 0}));
        for (u32 i = 0; i < 19; ++i) bench.update(0.0f, w.ecs);
        CHECK_FALSE(bench.takeToggleEvent());
        syncRig(w);
        CHECK(rigCounts(w.store).routed == (routeAll ? RtCounts{3, 3} : RtCounts{0, 0}));
        bench.update(0.0f, w.ecs); // the 20th
        CHECK(bench.takeToggleEvent());
        CHECK_FALSE(bench.takeToggleEvent());
        syncRig(w);
        const RigCounts flipped = rigCounts(w.store);
        CHECK(flipped.routed == (routeAll ? RtCounts{3, 3} : RtCounts{1, 1}));
        CHECK(flipped.blended == 1u);
        CHECK(flipped.bits == (routeAll ? 7u : 3u));
        for (u32 i = 0; i < 19; ++i) bench.update(0.0f, w.ecs);
        CHECK_FALSE(bench.takeToggleEvent());
        bench.update(0.0f, w.ecs); // the 40th
        CHECK(bench.takeToggleEvent());
        syncRig(w);
        const RigCounts back = rigCounts(w.store);
        CHECK(back.routed == (routeAll ? RtCounts{3, 3} : RtCounts{0, 0}));
        CHECK(back.bits == (routeAll ? 7u : 0u));
    }

    // /mirror=1: the slab instance (second route object) is mirrored, the others are not.
    for (const char* name : {"route-glass/mirror=1", "route-twin-blend/mirror=1", "route-glass", "route-twin-blend"}) {
        const std::string rig = name;
        CAPTURE(rig);
        RigWorld w;
        TransparencyValidation bench(rig);
        bench.setup(w.ecs, w.scene, w.textures);
        syncRig(w);
        const bool mirrored = rig.find("mirror=1") != std::string::npos;
        const std::span<const EntityID> objects = bench.routeObjects();
        REQUIRE(objects.size() == 3u);
        for (size_t i = 0; i < objects.size(); ++i) {
            const u32 slot = w.store.slotOf(objects[i]);
            REQUIRE(slot != ~0u);
            const bool flag = (w.store.instances()[slot].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flag == (mirrored && i == 1u));
        }
    }

    // The support reports of the library materials: valid, with the transmission feature for the glass and the mixed pane, none for the twin.
    {
        RigWorld w;
        TransparencyValidation bench("route-mixed");
        bench.setup(w.ecs, w.scene, w.textures);
        RigWorld t;
        TransparencyValidation twin("route-twin-blend");
        twin.setup(t.ecs, t.scene, t.textures);
        const auto hasTransmission = [](const GpuScene& scene, const char* name) {
            const std::optional<u32> index = scene.findMaterial(name);
            REQUIRE_MESSAGE(index.has_value(), name);
            const MaterialSupportReport& r = scene.materialSupport()[index.value_or(0u)];
            REQUIRE(r.valid());
            return transmissionFeature(r) != nullptr;
        };
        for (const char* name : {"route-glass-pane", "route-glass-slab", "route-glass-sphere", "route-mixed-pane"}) CHECK(hasTransmission(w.scene, name));
        for (const char* name : {"route-twin-pane", "route-twin-slab", "route-twin-sphere"}) CHECK_FALSE(hasTransmission(t.scene, name));
    }

    CHECK_THROWS_AS(TransparencyValidation("route-glass", OitOrder{}, 20), std::invalid_argument);
    CHECK_NOTHROW(TransparencyValidation("route-toggle", OitOrder{}, 20));
}

namespace {

struct Opt {
    std::string key, value;
};

// The frozen base command of "Frozen for brief 24b1".
std::vector<Opt> baseCommand(const std::string& scenario) {
    return {{"--scene", "procedural"}, {"--bench", "2"}, {"--material-scenario", scenario}, {"--render-path", "visibility"},
            {"--geometry-path", "mesh"}, {"--rt", "off"}, {"--shadows", "off"}, {"--lighting", "legacy"}, {"--gi", "off"},
            {"--reflections", "off"}, {"--ao", "off"}, {"--lighting-denoise", "custom"}, {"--post", ""}, {"--upscaler", "native"},
            {"--resolution", "1280x720"}, {"--frames", "4"}, {"--warmup", "0"}, {"--fixed-timestep", ""}, {"--lighting-seed", "1"},
            {"--no-ui", ""}, {"--no-vsync", ""}, {"--no-gpu-timing", ""}, {"--pipeline-sync", ""}, {"--offscreen", ""},
            {"--debug-material-module", "exact-all"}};
}

void setOpt(std::vector<Opt>& command, const std::string& key, const std::string& value) {
    for (Opt& o : command) {
        if (o.key == key) {
            o.value = value;
            return;
        }
    }
    command.push_back({key, value});
}

bool parseCommand(const std::vector<Opt>& command, LaunchOptions& out, std::string& error) {
    std::vector<std::string> words;
    words.reserve(command.size() * 2u);
    for (const Opt& o : command) {
        words.push_back(o.key);
        if (!o.value.empty()) words.push_back(o.value);
    }
    std::vector<const char*> argv;
    argv.reserve(words.size());
    for (const std::string& w : words) argv.push_back(w.c_str());
    return parseArgs(argv, out, error);
}

void captureTail(std::vector<Opt>& command) {
    setOpt(command, "--capture-linear", "/tmp/route/engine.pfm");
    setOpt(command, "--capture-linear-frame", "3");
    setOpt(command, "--capture-linear-signal", "hdr");
    setOpt(command, "--report", "/tmp/route/report.json");
}

} // namespace

TEST_CASE("F16 24 R10: the frozen commands of the runner parse; the two refusals name their option") {
    for (const char* name : {"route-glass", "route-twin-blend", "route-mixed", "route-toggle", "route-glass/mirror=1", "route-twin-blend/mirror=1"}) {
        for (const char* mode : {"raster", "auto"}) {
            const std::string rig = name, transmission = mode;
            CAPTURE(rig);
            CAPTURE(transmission);
            std::vector<Opt> command = baseCommand(rig);
            setOpt(command, "--transmission", transmission);
            captureTail(command);
            LaunchOptions o;
            std::string error;
            CHECK_MESSAGE(parseCommand(command, o, error), error);
        }
    }
    const auto check = [](const char* label, const std::vector<Opt>& command) {
        LaunchOptions o;
        std::string error;
        const bool ok = parseCommand(command, o, error);
        const std::string what = std::string(label) + ": " + error;
        CHECK_MESSAGE(ok, what);
    };
    {
        std::vector<Opt> command = baseCommand("route-glass");
        setOpt(command, "--transmission", "raster");
        captureTail(command);
        std::vector<Opt> overflow = command;
        setOpt(overflow, "--debug-meshlets", "1");
        setOpt(overflow, "--debug-meshlets-corrupt", "count");
        check("overflow", overflow);
        std::vector<Opt> apple9 = command;
        setOpt(apple9, "--force-family", "apple9");
        check("apple9", apple9);
        std::vector<Opt> async = command;
        setOpt(async, "--debug-async-compute", "");
        check("async", async);
        std::vector<Opt> transients = command;
        setOpt(transients, "--debug-graph-transients", "");
        check("transients", transients);
        std::vector<Opt> rt = command;
        setOpt(rt, "--rt", "on");
        setOpt(rt, "--shadows", "rt");
        setOpt(rt, "--lighting", "restir");
        setOpt(rt, "--debug-lighting", "1");
        check("rt", rt);
        std::vector<Opt> control = command;
        setOpt(control, "--debug-transmission-route", "off");
        check("control", control);
    }
    {
        // The activation command (04's script adds its own frame options).
        std::vector<Opt> activation = baseCommand("route-toggle");
        setOpt(activation, "--material-toggle-every", "20");
        setOpt(activation, "--transmission", "auto");
        check("activation", activation);
    }
    {
        // --material-toggle-every on a rig without a toggle target is refused and named.
        std::vector<Opt> command = baseCommand("route-glass");
        setOpt(command, "--material-toggle-every", "20");
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseCommand(command, o, error));
        CHECK(error.find("--material-toggle-every") != std::string::npos);
    }
    {
        // The environment rule: the rigs declare an environment, so reflections off needs --lighting-denoise custom.
        std::vector<Opt> command = baseCommand("route-glass");
        setOpt(command, "--reflections", "off");
        setOpt(command, "--lighting-denoise", "off");
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseCommand(command, o, error));
        CHECK(error.find("--lighting-denoise custom") != std::string::npos);
    }
}
