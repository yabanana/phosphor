// F16 ticket 27b: raster transport of volumes, engine side -- the foreground test from the opaque depth copy and the off-screen fallback.
// M1-M4 the arithmetic of src/renderer/raster_transport_math.h (edge weight, relative foreground margin, on-screen test and integer
// texel) and the SceneStore routed-volume count, S1 the depth-copy term of the serving rule, S2 the two support ids of 03's
// rasterTransport entry, G1 the one Fragment read of the opaque depth copy in the "Transparency" pass, P1-P5 the source scans of
// shaders/raster_transport.h, shaders/transparency_shading.h, the four lit modules and the host code (rules header, passes, glass
// lane, store, prewarm).  Every expected value is typed from ticket 25 / decision 07 / brief 27b (.scratch/f16/briefs/27b.md); none is
// produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/raster_transport_math.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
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

bool eachOnce(const std::string& hay, const std::vector<std::string>& needles) {
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
    }
    return true;
}

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- graph helpers (copies of tests/test_transparency_lit_rt.cpp) --------------------------------------------------------------------
struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
};

TransparencyFrameFacts presentFacts() {
    TransparencyFrameFacts f;
    f.effective        = true;
    f.blendedInstances = 1;
    f.listRuns         = true;
    f.pipelinesFinal   = true;
    return f;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

// The reads of the Transparency pass on `resource` whose stages are exactly `stages`.
u32 readsAt(const rg::PassNode& pass, u32 resource, rg::Stages stages) {
    u32 n = 0;
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource && a.usage == rg::Usage::ShaderRead && a.stages == stages) ++n;
    return n;
}

// --- the store fixture (a copy of tests/test_transmission_route.cpp's World; `library` takes a fifth parameter, a volume block) --------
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

    // A library material whose record and description agree.  `thick` sets MATERIAL_FLAG_SCENE_THICKNESS on the record given to
    // addMaterial (setMaterialDescription keeps every bit it does not own); `volume` adds a volume block.
    u32 library(const std::string& name, bool blend, bool transmission, bool thick, bool volume) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (thick) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        if (volume) d.volume = VolumeBlock{0.2f};
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    // An instance of the cube on library material `materialIndex`.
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

    void edit(u32 index, MaterialAlphaMode mode) {
        MaterialDescription d = scene.materialDescriptions()[index];
        d.base.alphaMode = mode;
        REQUIRE(scene.setMaterialDescription(index, d));
    }

    void sync() { store.sync(ecs, scene); }
    std::string verify() const { return store.verifyAgainstEcs(ecs, scene); }
};

// The test's own brute force over the store's mirror (what the GPU holds): valid slots whose material is routed (the transmission feature
// bit with a valid extension index and BLEND or SCENE_THICKNESS, or any such material with `routeAll`) and a volume boundary
// (TRANSMISSION 32 and VOLUME 64 in the feature bits).
u32 bruteVolume(const SceneStore& store, bool routeAll) {
    const auto materials = store.materials();
    const auto instances = store.instances();
    u32        n         = 0;
    for (const GPUInstance& gi : instances) {
        if ((gi.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        REQUIRE(gi.materialIndex < materials.size());
        const GPUMaterial& m = materials[gi.materialIndex];
        const bool transmissive = (m.flags & FEATURE) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID;
        const bool routed       = transmissive && ((m.flags & (MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS)) != 0u || routeAll);
        const bool volume       = ((m.flags >> MATERIAL_FEATURE_SHIFT) & 96u) == 96u;
        if (routed && volume) ++n;
    }
    return n;
}

// sync + verify + the typed counts + the brute force + the ECS change lists cleared (what the engine does per frame).
void step(World& w, const char* what, u32 rasterTransport, u32 rasterVolume) {
    const std::string stepName = what;
    CAPTURE(stepName);
    w.sync();
    const std::string v = w.verify();
    REQUIRE_MESSAGE(v.empty(), v);
    CHECK(w.store.rasterTransportInstances() == rasterTransport);
    CHECK(w.store.rasterVolumeInstances() == rasterVolume);
    CHECK(bruteVolume(w.store, false) == rasterVolume);
    w.ecs.endFrame();
}

// The bits of the function constant 28 of a descriptor (the list can hold other constants before or after it).
u32 constant28(const pipe::PipelineDesc& d) {
    for (u32 i = 0; i < d.constantCount; ++i)
        if (d.constants[i].index == 28) return d.constants[i].bits;
    return 0xFFFFFFFFu;
}

struct DepthStateUnderTest : OpaqueDepthCopyState {
    using OpaqueDepthCopyState::update;
};

} // namespace

// ===== M: the arithmetic ==========================================================================================================

TEST_CASE("F16 27b M1: rasterTransportEdgeWeight is ticket 25's S5 table, 0 off screen and behind the camera") {
    const float v     = 0.5f;
    const float clipW = 1.0f;
    CHECK(rasterTransportEdgeWeight(-0.01f, v, clipW) == 0.0f);
    CHECK(rasterTransportEdgeWeight(0.0f, v, clipW) == 0.0f);
    CHECK(rasterTransportEdgeWeight(0.025f, v, clipW) == 0.5f);
    CHECK(rasterTransportEdgeWeight(0.05f, v, clipW) == 1.0f);
    CHECK(rasterTransportEdgeWeight(0.2f, v, clipW) == 1.0f);
    CHECK(rasterTransportEdgeWeight(0.0125f, v, clipW) == 0.25f);
    CHECK(rasterTransportEdgeWeight(1.0f, v, clipW) == 0.0f);
    CHECK(rasterTransportEdgeWeight(1.01f, v, clipW) == 0.0f);
    CHECK(std::fabs(rasterTransportEdgeWeight(0.975f, v, clipW) - 0.5f) <= 1e-6f);
    // The v axis.
    CHECK(rasterTransportEdgeWeight(0.5f, 0.025f, clipW) == 0.5f);

    // Behind the camera plane: weight 0 whatever the uv.
    for (const float behind : {0.0f, 1e-6f, -2.0f}) CHECK(rasterTransportEdgeWeight(0.5f, 0.5f, behind) == 0.0f);
    // A NaN clip w gives the fallback weight, never a NaN (the guard is !(clipW > 1e-6f); the C++ build has no fast maths).
    CHECK(rasterTransportEdgeWeight(0.5f, 0.5f, std::nanf("")) == 0.0f);

    // Control: just in front of the plane the weight is not zero.
    CHECK(rasterTransportEdgeWeight(0.5f, 0.5f, 2e-6f) == 1.0f);
}

TEST_CASE("F16 27b M2: rasterTransportInFront is the relative 1e-3 margin of the view depth (near 0.05)") {
    const float nearPlane     = 0.05f;
    const float fragmentDepth = nearPlane / 4.0f;
    CHECK(rasterTransportInFront(nearPlane / 3.0f, fragmentDepth));
    CHECK(rasterTransportInFront(nearPlane / 3.992f, fragmentDepth));
    CHECK_FALSE(rasterTransportInFront(nearPlane / 4.0f, fragmentDepth));
    CHECK_FALSE(rasterTransportInFront(nearPlane / 5.0f, fragmentDepth));
    // The cleared reverse-Z depth (the sky): nothing in front.
    CHECK_FALSE(rasterTransportInFront(0.0f, fragmentDepth));

    // Control (the margin): half the margin closer than the fragment is not in front.
    CHECK_FALSE(rasterTransportInFront(nearPlane / 3.998f, fragmentDepth));
}

TEST_CASE("F16 27b M3: the on-screen test and the integer texel of the region") {
    CHECK(rasterTransportOnScreen(0.5f, 0.5f, 1.0f));
    CHECK(rasterTransportOnScreen(0.0f, 0.0f, 1.0f));
    CHECK(rasterTransportOnScreen(0.99999994f, 0.5f, 1.0f));
    CHECK_FALSE(rasterTransportOnScreen(1.0f, 0.5f, 1.0f));
    CHECK_FALSE(rasterTransportOnScreen(0.5f, 1.0f, 1.0f));
    CHECK_FALSE(rasterTransportOnScreen(-1e-7f, 0.5f, 1.0f));
    CHECK_FALSE(rasterTransportOnScreen(0.5f, 0.5f, 1e-6f));
    CHECK_FALSE(rasterTransportOnScreen(0.5f, 0.5f, -1.0f));

    const RasterTransportTexel centre = rasterTransportTexel(0.5f, 0.5f, 1280u, 720u);
    CHECK(centre.x == 640u);
    CHECK(centre.y == 360u);
    const RasterTransportTexel quarter = rasterTransportTexel(0.25f, 0.75f, 1280u, 720u);
    CHECK(quarter.x == 320u);
    CHECK(quarter.y == 540u);
    const RasterTransportTexel origin = rasterTransportTexel(0.0f, 0.0f, 1280u, 720u);
    CHECK(origin.x == 0u);
    CHECK(origin.y == 0u);
    const RasterTransportTexel last = rasterTransportTexel(0.99999994f, 0.99999994f, 1280u, 720u);
    CHECK(last.x == 1279u);
    CHECK(last.y == 719u);

    // Control (the clamp): uv 1.0 would be texel 1280 / 720, one past the region.
    const RasterTransportTexel clamped = rasterTransportTexel(1.0f, 1.0f, 1280u, 720u);
    CHECK(clamped.x == 1279u);
    CHECK(clamped.y == 719u);
}

TEST_CASE("F16 27b M4: SceneStore::rasterVolumeInstances follows every instance, material and routing write") {
    World w;
    w.store.setTransmissionRouting(true, false);
    const u32 glass    = w.library("glass", true, true, false, false);
    const u32 vol      = w.library("vol", false, true, false, true);
    const u32 blendVol = w.library("blendVol", true, true, false, true);
    const u32 volOnly  = w.library("volOnly", true, false, false, true);
    const EntityID e0  = w.instance(glass);
    const EntityID e1  = w.instance(vol);
    const EntityID e2  = w.instance(blendVol);
    w.instance(blendVol); // e3
    w.instance(volOnly);  // e4: a volume without transmission is not a routed volume

    step(w, "sync", 3u, 2u);

    w.ecs.getComponent<MeshInstanceComponent>(e1).materialIndex = blendVol;
    step(w, "e1 -> blendVol", 4u, 3u);

    w.edit(vol, MaterialAlphaMode::Blend);
    step(w, "vol edited to Blend (unreferenced)", 4u, 3u);

    w.ecs.getComponent<MeshInstanceComponent>(e0).materialIndex = vol;
    step(w, "e0 -> vol", 4u, 4u);

    w.ecs.destroyEntity(e2);
    step(w, "e2 destroyed", 3u, 3u);

    w.edit(blendVol, MaterialAlphaMode::Opaque);
    step(w, "blendVol edited to Opaque", 1u, 1u);

    // The final state through fresh stores (routing configured before their sync).
    const auto fresh = [&w](bool enabled, bool routeAll) {
        SceneStore s;
        s.setTransmissionRouting(enabled, routeAll);
        s.sync(w.ecs, w.scene);
        const std::string v = s.verifyAgainstEcs(w.ecs, w.scene);
        REQUIRE_MESSAGE(v.empty(), v);
        return s.rasterVolumeInstances();
    };
    CHECK(fresh(true, true) == 3u); // e0, e1, e3 (e4's material has no transmission)
    CHECK(fresh(false, false) == 0u);

    // Routing configured AFTER the sync: F16 closure (OIT5, third review item 2) -- the setter recounts every routed count from the
    // applied records (it used to apply to later writes only, which left 0 here against the brute force's 1, e0).
    SceneStore late;
    late.sync(w.ecs, w.scene);
    late.setTransmissionRouting(true, false);
    CHECK(late.rasterVolumeInstances() == 1u);
    CHECK(bruteVolume(late, false) == 1u);
}

// ===== S: the serving rule's term and the support ids =============================================================================

TEST_CASE("F16 27b S1: the depth-copy term of the serving rule") {
    CHECK_FALSE(transparencyNeedsDepthCopy(0u, true));
    CHECK_FALSE(transparencyNeedsDepthCopy(1u, true)); // TRANSPARENCY_BLEND
    CHECK_FALSE(transparencyNeedsDepthCopy(3u, false));
    CHECK_FALSE(transparencyNeedsDepthCopy(7u, false));
    CHECK(transparencyNeedsDepthCopy(3u, true));
    CHECK(transparencyNeedsDepthCopy(7u, true));
    CHECK(transparencyNeedsDepthCopy(transparencyListBits(true, 1u, false), true));
    CHECK(OpaqueDepthCopyState::RasterVolume == 1u);

    // Control (the descriptors that sample the pyramid carry the bit, 26's S1 method).
    const u32 bits28Routed = constant28(transparencyLitMeshDesc(0u, 3u));
    const u32 bits28Plain  = constant28(transparencyLitMeshDesc(0u, 1u));
    CHECK(bits28Routed == 11u);
    CHECK(bits28Plain == 9u);
    CHECK(transparencyNeedsDepthCopy(bits28Routed & 7u, true));
    CHECK_FALSE(transparencyNeedsDepthCopy(bits28Plain & 7u, true));
}

TEST_CASE("F16 27b S2: the two support ids of 03's rasterTransport entry") {
    const std::string table = currentSupportTable().rasterTransport.approximation;
    const auto        idsOk = [](const std::string& text) {
        return countOf(text, "foreground_test_relative_view_depth_margin_0_001;") == 1u &&
               countOf(text, "offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen;") == 1u;
    };
    CHECK(idsOk(table));
    // Canary: a wrong margin in the first id must be refused.
    CHECK_FALSE(idsOk(damage(table, "foreground_test_relative_view_depth_margin_0_001;", "foreground_test_relative_view_depth_margin_0_01;")));
}

// ===== G: the graph ===============================================================================================================

namespace {

// Which references of TransparencyDrawRefs the stand-in frame fills.
enum class Refs { None, DepthCopy, DepthCopyAndParticleSame, DepthCopyAndParticleDecoy, ParticleOnly };

struct DepthGraph {
    rg::TextureRef copy;
    rg::TextureRef decoy;
};

// The stand-in frame of G1: the opaque raster pass (depth, IDs), the opaque depth copy pass, a decoy depth writer, a compute pass that
// creates the HDR, the Transparency passes with the references of `refs`, and a post pass.
DepthGraph buildDepthGraph(rg::RenderGraph& g, const TransparencyPassState& state, Refs refs) {
    DepthGraph     s;
    rg::TextureRef depth;
    rg::TextureRef hdr;
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        depth = b.writeDepth(depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
    }, {});
    DepthStateUnderTest depthState;
    depthState.update(OpaqueDepthCopyState::RasterVolume, true, false, 1280u, 720u);
    REQUIRE(depthState.present());
    s.copy = addOpaqueDepthCopyPasses(g, depthState, depth, depth, {}, {});
    REQUIRE(s.copy.valid());
    g.addPass("Decoy depth", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.decoy = b.write(b.createTexture("Decoy depth", {rg::Format::R32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(depth, rg::Usage::ShaderRead, rg::StageDispatch);
        hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    if (refs == Refs::DepthCopy || refs == Refs::DepthCopyAndParticleSame || refs == Refs::DepthCopyAndParticleDecoy) draw.depthCopy = s.copy;
    if (refs == Refs::DepthCopyAndParticleSame || refs == Refs::ParticleOnly) draw.particleDepth = s.copy;
    if (refs == Refs::DepthCopyAndParticleDecoy) draw.particleDepth = s.decoy;
    const TransparencyGraphRefs out = addTransparencyPasses(g, state, hdr, depth, {}, {}, draw);
    const rg::TextureRef finalHdr   = out.hdr.valid() ? out.hdr : hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// Every access of the pass's `reads` on `resource` (whatever its stages).
u32 copyReads(const rg::PassNode& pass, u32 resource) {
    u32 n = 0;
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource) ++n;
    return n;
}

// Some barrier of the compiled frame lists `resource`, releases the Fragment stage and waits for a Dispatch producer.
bool dispatchToFragmentBarrierListing(const rg::CompiledGraph& c, u32 resource) {
    for (const rg::PassBarriers& pb : c.barriers)
        for (const rg::Barrier& b : pb.barriers) {
            if ((b.afterStages & rg::StageDispatch) == 0 || (b.beforeStages & rg::StageFragment) == 0) continue;
            if (std::find(b.resources.begin(), b.resources.end(), resource) != b.resources.end()) return true;
        }
    return false;
}

} // namespace

TEST_CASE("F16 27b G1: the Transparency pass reads the opaque depth copy once at the Fragment stage behind a Dispatch -> Fragment barrier") {
    StateUnderTest state;
    state.update(presentFacts());
    REQUIRE(state.present());

    // (i) the lit fragment's read alone.
    {
        rg::RenderGraph        g;
        const DepthGraph       s = buildDepthGraph(g, state, Refs::DepthCopy);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int transparency = passIndex(g, "Transparency");
        REQUIRE(transparency >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(transparency)];
        CHECK(readsAt(t, s.copy.resource, rg::StageFragment) == 1u);
        CHECK(copyReads(t, s.copy.resource) == 1u);
        CHECK(dispatchToFragmentBarrierListing(c, s.copy.resource));
    }

    // (ii) the particle draw's reference is the same copy: 35b's read serves the lit fragment too, one access in all.
    {
        rg::RenderGraph        g;
        const DepthGraph       s = buildDepthGraph(g, state, Refs::DepthCopyAndParticleSame);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int transparency = passIndex(g, "Transparency");
        REQUIRE(transparency >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(transparency)];
        CHECK(copyReads(t, s.copy.resource) == 1u);
        CHECK(readsAt(t, s.copy.resource, rg::StageFragment) == 1u);
    }

    // (iii) the particle draw's reference is another texture: one Fragment read of each.
    {
        rg::RenderGraph        g;
        const DepthGraph       s = buildDepthGraph(g, state, Refs::DepthCopyAndParticleDecoy);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int transparency = passIndex(g, "Transparency");
        REQUIRE(transparency >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(transparency)];
        CHECK(readsAt(t, s.copy.resource, rg::StageFragment) == 1u);
        CHECK(readsAt(t, s.decoy.resource, rg::StageFragment) == 1u);
    }

    // Controls (code under test).  (iv) neither reference: no read of the copy and no barrier that lists it for the Fragment stage.
    {
        rg::RenderGraph        g;
        const DepthGraph       s = buildDepthGraph(g, state, Refs::None);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int transparency = passIndex(g, "Transparency");
        REQUIRE(transparency >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(transparency)];
        CHECK(copyReads(t, s.copy.resource) == 0u);
        CHECK_FALSE(dispatchToFragmentBarrierListing(c, s.copy.resource));
    }
    // (v) the particle reference alone: its read is the one access (35b's line, which (ii) relies on).
    {
        rg::RenderGraph        g;
        const DepthGraph       s = buildDepthGraph(g, state, Refs::ParticleOnly);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int transparency = passIndex(g, "Transparency");
        REQUIRE(transparency >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(transparency)];
        CHECK(copyReads(t, s.copy.resource) == 1u);
    }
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
// E4: the row call carries the depth copy, the fragment's depth and the fallback inputs before the exit inputs (28 inserts in.normal
// before opaqueDepth without touching this suffix).
constexpr const char* CALL_SUFFIX_27B = ",opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));";
constexpr const char* CALL_SUFFIX_27  = ",in.worldPos,rasterTransportView(frame));";

// Each (name, code) pair: as many call suffixes as fragment entries; at least six fragment entries over the list.
bool bodiesOk(const CodeList& codes) {
    size_t entries = 0;
    for (const auto& file : codes) {
        const std::string& code = file.second;
        const size_t fragments  = countOf(code, FRAGMENT_ENTRY);
        entries += fragments;
        if (countOf(code, CALL_SUFFIX_27B) != fragments) return false;
    }
    return entries >= 6u;
}

} // namespace

TEST_CASE("F16 27b P1: raster_transport.h and the math header hold the foreground test and the fallback blend") {
    const std::string code = codeOf("shaders/raster_transport.h");
    const std::string math = codeOf("src/renderer/raster_transport_math.h");

    const char* const FALLBACK_INPUT_HEAD =
        "static__attribute__((unused))RasterTransportFallbackrasterTransportFallback(constantGPUTransparencyParams&p){";
    const char* const FALLBACK_INPUT_BODY =
        "returnRasterTransportFallback{float3(p.environment[0],p.environment[1],p.environment[2]),(p.flags&TRANSPARENCY_PARAM_PHYSICAL_GI)!=0u};";
    const char* const VOLUME_HEAD =
        "static__attribute__((unused))float3rasterTransportVolume(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatior,floatthickness,floatlod,RasterTransportViewview,uint2pixel,uintwidth,uintheight,floatfragmentDepth,float3fallback){";
    const char* const VOLUME_BODY =
        "floatclipW=0.0f;constfloat2uv=rasterTransportExitUv(worldPos,normal,normalize(view.eye-worldPos),ior,thickness,view.viewProjection,clipW);if(rasterTransportOnScreen(uv.x,uv.y,clipW)){constRasterTransportTexeltexel=rasterTransportTexel(uv.x,uv.y,width,height);if(rasterTransportInFront(opaqueDepth.read(uint2(texel.x,texel.y),0u).x,fragmentDepth))returnrasterTransportThin(pyramid,pixel,lod,width,height);}constfloatw=rasterTransportEdgeWeight(uv.x,uv.y,clipW);if(!(w>0.0f))returnfallback;constfloat3sampled=pyramid.sample(kRasterTransportSampler,clamp(uv,0.0f,1.0f),level(lod)).rgb;returnw>=1.0f?sampled:w*sampled+(1.0f-w)*fallback;";

    const auto shaderOk = [&](const std::string& c) {
        if (countOf(c, "structRasterTransportFallback{float3environment;boolphysicalGI;};") != 1u) return false;
        if (bodyAfter(c, FALLBACK_INPUT_HEAD) != FALLBACK_INPUT_BODY) return false;
        if (bodyAfter(c, VOLUME_HEAD) != VOLUME_BODY) return false;
        if (countOf(c, "normalize(view.eye-worldPos)") != 1u) return false;
        return countOf(c, "rasterTransportVolume(") == 1u;
    };
    const auto mathOk = [](const std::string& m) {
        if (countOf(m, "structRasterTransportTexel{u32x;u32y;};") != 1u) return false;
        if (bodyAfter(m, "rasterTransportOnScreen(floatu,floatv,floatclipW){") != "returnclipW>1e-6f&&u>=0.0f&&u<1.0f&&v>=0.0f&&v<1.0f;") return false;
        if (bodyAfter(m, "rasterTransportTexel(floatu,floatv,u32width,u32height){") !=
            "returnRasterTransportTexel{PHOSPHOR_RAS_MIN(u32(u*float(width)),width-1u),PHOSPHOR_RAS_MIN(u32(v*float(height)),height-1u)};")
            return false;
        if (bodyAfter(m, "rasterTransportEdgeWeight(floatu,floatv,floatclipW){") !=
            "if(!(clipW>1e-6f))return0.0f;constfloatm=PHOSPHOR_RAS_MIN(PHOSPHOR_RAS_MIN(u,1.0f-u),PHOSPHOR_RAS_MIN(v,1.0f-v));returnPHOSPHOR_RAS_CLAMP(m/0.05f,0.0f,1.0f);")
            return false;
        return bodyAfter(m, "rasterTransportInFront(floatdepthSample,floatdepthFragment){") == "returndepthSample*(1.0f-1e-3f)>depthFragment;";
    };
    CHECK(shaderOk(code));
    CHECK(mathOk(math));

    // Canaries (the RAS controls' CPU form): no-foreground-test, edge-clamp (two removals), a wrong fade width.
    CHECK_FALSE(shaderOk(damage(
        code,
        "if(rasterTransportInFront(opaqueDepth.read(uint2(texel.x,texel.y),0u).x,fragmentDepth))returnrasterTransportThin(pyramid,pixel,lod,width,height);",
        "")));
    const std::string noFallback = damage(code, "if(!(w>0.0f))returnfallback;constfloat3sampled=", "constfloat3sampled=");
    CHECK_FALSE(shaderOk(damage(noFallback, "returnw>=1.0f?sampled:w*sampled+(1.0f-w)*fallback;", "returnsampled;")));
    CHECK_FALSE(mathOk(damage(math, "m/0.05f", "m/0.5f")));
}

TEST_CASE("F16 27b P2: transparency_shading.h binds texture 8, takes the three parameters and evaluates the fallback radiance") {
    const std::string raw  = repoText("shaders/transparency_shading.h");
    const std::string code = codeOf("shaders/transparency_shading.h");

    const char* const ROW_HEAD_A = "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,";
    const char* const ROW_HEAD_B =
        ",boolfogOn,float4fog,floatdispersion,float3vertexNormal,texture2d<float>opaqueDepth,floatfragmentDepth,RasterTransportFallbackfallback,float3worldPos,RasterTransportViewview){";
    const char* const ROW_TAIL =
        ",texture2d<float>opaqueDepth,floatfragmentDepth,RasterTransportFallbackfallback,float3worldPos,RasterTransportViewview){";
    const char* const ARM =
        "thick?rasterTransportVolume(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,value.lobes.volumeThickness,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),view,pixel,width,height,fragmentDepth,transparencyFallbackRadiance(worldPos,value.normal,value.lobes.ior,view,fallback)):rasterTransportThin(pyramid,pixel,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),width,height)";
    const char* const FALLBACK_HEAD =
        "static__attribute__((unused))float3transparencyFallbackRadiance(float3worldPos,float3normal,floatior,RasterTransportViewview,RasterTransportFallbackfallback){";
    const char* const FALLBACK_BODY =
        "constRasterTransportVecd=rasterTransportDirection(rasterTransportVecOf(normalize(view.eye-worldPos)),rasterTransportVecOf(normal),ior);returnfallback.physicalGI?fallback.environment:hemisphere(normalize(float3(d.x,d.y,d.z)));";

    const auto shadingOk = [&](const std::string& c) {
        // Battery fix F3: texture 8 is read from the TF_TEXTURES handle table, right after the pyramid (TRANSPARENCY_FRAGMENT_TEXTURES).
        if (countOf(noWs(raw), "texture2d<float>pyramid=surfaceTextures.pyramid;\\__attribute__((unused))texture2d<float>opaqueDepth=surfaceTextures.opaqueDepth") != 1u)
            return false;
        if (!inOrderOnce(c, {ROW_HEAD_A, ROW_HEAD_B})) return false;
        if (countOf(bodyAfter(c, ROW_TAIL), ARM) != 1u) return false;
        if (countOf(c, FALLBACK_HEAD) != 1u) return false;
        if (c.find(FALLBACK_HEAD) > c.find(ROW_HEAD_A)) return false;
        return bodyAfter(c, FALLBACK_HEAD) == FALLBACK_BODY;
    };
    CHECK(shadingOk(code));

    // Canaries: the hemisphere rule lost (the fallback is the bare environment); the incident direction instead of the refracted one's mirror.
    CHECK_FALSE(shadingOk(damage(code, "transparencyFallbackRadiance(worldPos,value.normal,value.lobes.ior,view,fallback)", "fallback.environment")));
    CHECK_FALSE(shadingOk(damage(code, "hemisphere(normalize(float3(d.x,d.y,d.z)))", "hemisphere(normalize(float3(-d.x,-d.y,-d.z)))")));
}

TEST_CASE("F16 27b P3: every lit body passes the depth copy, its depth and the fallback inputs to its row") {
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

    // Canary (replaceOnce on a copy of the list: the CSM module holds the suffix twice, damage would refuse): one CSM call back to 27's
    // suffix.
    CodeList csmDamaged = codes;
    for (auto& file : csmDamaged) {
        if (file.first == "transparency_lit_csm.metal") file.second = replaceOnce(file.second, CALL_SUFFIX_27B, CALL_SUFFIX_27);
    }
    CHECK_FALSE(bodiesOk(csmDamaged));
}

TEST_CASE("F16 27b P4: the consumer bit, the serving rule, the read and the binding sit where the brief puts them") {
    // transparency_passes_lit.cpp: the serving rule, after 26's pyramid line.
    const std::string lit = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    const auto        litOk = [](const std::string& c) {
        return inOrderOnce(bodyAfter(c, "boolTransparencyPasses::litReady()const{"),
                           {"if(!rasterTransportServable())returnfalse;", "if(!rasterVolumeServable())returnfalse;", "returnpipelines_.isFinal(pair->mesh)"});
    };
    CHECK(litOk(lit));

    // transparency_passes.cpp: the read declared after the pyramid's, the binding before 26's and the draw.
    const std::string passes = codeOf("src/platform/metal/transparency_passes.cpp");
    const auto        passesOk = [](const std::string& c) {
        const std::string graphBody = bodyAfter(
            c, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,rg::TextureRefdepth,constTransparencyDrawRefs&draw){");
        if (!inOrderOnce(graphBody, {"declareRasterTransportRead(reads);", "declareDepthCopyRead(reads);", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
            return false;
        const std::string rasterBody = bodyAfter(c, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
        if (!inOrderOnce(rasterBody, {"dispatchThreadsPerTile(", "if(drawEncoded())bindDepthCopy(ctx);",
                                      "if(drawEncoded())bindRasterTransport(ctx);if(drawEncoded())encodeTransparentDraws(enc);"}))
            return false;
        return countOf(c, "bindDepthCopy(") == 1u && countOf(c, "declareDepthCopyRead(") == 1u;
    };
    CHECK(passesOk(passes));

    // transparency_passes_raster.cpp: the four definitions.
    const std::string raster   = codeOf("src/platform/metal/transparency_passes_raster.cpp");
    const auto        rasterOk = [](const std::string& c) {
        if (bodyAfter(c, "boolTransparencyPasses::rasterVolumeRequested()const{") !=
            "returndepthCopy_!=nullptr&&(depthCopy_->consumers()&OpaqueDepthCopyState::RasterVolume)!=0u;")
            return false;
        if (bodyAfter(c, "boolTransparencyPasses::rasterVolumeServable()const{") !=
            "return!transparencyNeedsDepthCopy(listBits_,rasterVolumeRequested())||(depthCopy_!=nullptr&&depthCopy_->present());")
            return false;
        if (bodyAfter(c, "voidTransparencyPasses::declareDepthCopyRead(TransparencyDrawRefs&reads){") !=
            "reads.depthCopy=pyramidRef_.valid()&&depthCopy_!=nullptr&&depthCopy_->present()?depthCopy_->texture():rg::TextureRef{};depthCopyRef_=reads.depthCopy;")
            return false;
        return bodyAfter(c, "voidTransparencyPasses::bindDepthCopy(rg::PassContext&ctx)const{") ==
               "if(transparencyNeedsDepthCopy(listBits_,rasterVolumeRequested())&&!depthCopyRef_.valid())throwstd::logic_error();MTL::Texture*texture=depthCopyRef_.valid()?static_cast<MTL::Texture*>(ctx.texture(depthCopyRef_)):litColour_;if(texture==nullptr||rasterTable_==nullptr||indexedTable_==nullptr)throwstd::logic_error();bindSurfaceTexture(rasterTable_,texture,TF_TEX_OPAQUE_DEPTH);bindSurfaceTexture(indexedTable_,texture,TF_TEX_OPAQUE_DEPTH);surfaceDepthTexture_=texture;"; // battery fix F3
    };
    CHECK(rasterOk(raster));

    // transparency_passes.h: the declarations and members.
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(eachOnce(header, {"classOpaqueDepthCopy;", "voidsetDepthCopySource(constOpaqueDepthCopy*copy){depthCopy_=copy;}",
                            "boolrasterVolumeRequested()const;", "boolrasterVolumeServable()const;", "voiddeclareDepthCopyRead(TransparencyDrawRefs&reads);",
                            "voidbindDepthCopy(rg::PassContext&ctx)const;", "constOpaqueDepthCopy*depthCopy_=nullptr;", "rg::TextureRefdepthCopyRef_;"}));

    // transparency_pass_rules.h: the term, the member and the one shared read.
    const std::string rules   = codeOf("src/renderer/transparency_pass_rules.h");
    const auto        rulesOk = [](const std::string& c) {
        if (bodyAfter(c, "inlinebooltransparencyNeedsDepthCopy(u32listBits,boolrasterVolume){") != "returntransparencyNeedsPyramid(listBits)&&rasterVolume;")
            return false;
        if (!inOrderOnce(c, {"if(draw.particleDepth.valid())b.read(draw.particleDepth,rg::Usage::ShaderRead,rg::StageFragment);",
                             "if(draw.pyramid.valid())b.read(draw.pyramid,rg::Usage::ShaderRead,rg::StageFragment);",
                             "if(draw.depthCopy.valid()&&draw.depthCopy!=draw.particleDepth)b.read(draw.depthCopy,rg::Usage::ShaderRead,rg::StageFragment);"}))
            return false;
        return countOf(c, "rg::TextureRefdepthCopy;") == 1u;
    };
    CHECK(rulesOk(rules));

    // engine_f16_glass.cpp: the copy handed to the pass, the consumer bit after 35b's line and before setConsumers.
    const std::string glass   = codeOf("src/app/engine_f16_glass.cpp");
    const auto        glassOk = [](const std::string& c) {
        if (!inOrderOnce(bodyAfter(c, "voidEngine::initF16Glass(){"), {"if(transparency_&&opaquePyramid_)transparency_->setPyramidSource(opaquePyramid_.get());",
                                                                       "if(transparency_&&depthCopy_)transparency_->setDepthCopySource(depthCopy_.get());"}))
            return false;
        return inOrderOnce(bodyAfter(c, "voidEngine::prepareF16Glass(u32renderWidth,u32renderHeight){"),
                           {"if(particles_&&particles_->softFade())consumers|=OpaqueDepthCopy::SoftParticles;",
                            "if(store_&&store_->rasterVolumeInstances()>0u)consumers|=OpaqueDepthCopy::RasterVolume;", "depthCopy_->setConsumers(consumers);"});
    };
    CHECK(glassOk(glass));

    // scene_store.{h,cpp}: the count and the predicate.
    const std::string storeCpp = codeOf("src/renderer/scene_store.cpp");
    const std::string storeH   = codeOf("src/renderer/scene_store.h");
    const auto        storeOk  = [](const std::string& cpp, const std::string& h) {
        return eachOnce(cpp, {"u32SceneStore::rasterVolumeInstances()const{returnimpl_->rvInstances_;}",
                              "[[nodiscard]]boolroutedVolume(constGPUMaterial&m)const{returnrouted(m)&&rasterTransportVolumeBoundary(m.flags);}"}) &&
               countOf(h, "u32rasterVolumeInstances()const;") == 1u;
    };
    CHECK(storeOk(storeCpp, storeH));

    // Canaries (code under test): the litReady line removed; the binding moved after the draw call; the consumer bit replaced by 28's;
    // the de-duplication of the shared read lost.
    CHECK_FALSE(litOk(damage(lit, "if(!rasterVolumeServable())returnfalse;", "")));
    const std::string unbound = damage(passes, "if(drawEncoded())bindDepthCopy(ctx);", "");
    CHECK_FALSE(passesOk(damage(unbound, "if(drawEncoded())encodeTransparentDraws(enc);",
                                "if(drawEncoded())encodeTransparentDraws(enc);if(drawEncoded())bindDepthCopy(ctx);")));
    CHECK_FALSE(glassOk(damage(glass, "consumers|=OpaqueDepthCopy::RasterVolume", "consumers|=OpaqueDepthCopy::Liquid")));
    CHECK_FALSE(rulesOk(damage(rules, "&&draw.depthCopy!=draw.particleDepth", "")));
}

TEST_CASE("F16 27b P5: the opaque depth copy's load prewarm") {
    const std::string module = codeOf("src/platform/metal/opaque_depth_copy.cpp");
    const auto        moduleOk = [](const std::string& c) {
        if (bodyAfter(c, "voidOpaqueDepthCopy::prewarm(boolloading){") !=
            "if(pipeline_==pipe::INVALID_PIPELINE)pipeline_=pipelines_.request(copyDesc(),loading);if(loading)pipelines_.waitReady(pipeline_);")
            return false;
        if (bodyAfter(c, "boolOpaqueDepthCopy::pipelinesFinal()const{") != "returnpipeline_!=pipe::INVALID_PIPELINE&&pipelines_.isFinal(pipeline_);")
            return false;
        return bodyAfter(c, "voidOpaqueDepthCopy::prepareFrame(u32width,u32height,boolcheckFrame){")
                   .rfind("checkEncoded_=false;constboolfinal=pipelinesFinal();update(mask_,final,checkFrame,width,height);", 0) == 0u;
    };
    CHECK(moduleOk(module));

    const std::string header = codeOf("src/platform/metal/opaque_depth_copy.h");
    CHECK(eachOnce(header, {"voidprewarm(boolloading);", "boolpipelinesFinal()const;"}));

    const std::string raw  = repoText("src/app/engine_f16_oit.cpp");
    const std::string lane = codeOf("src/app/engine_f16_oit.cpp");
    const auto        laneOk = [&raw](const std::string& c) {
        if (countOf(raw, "#include \"platform/metal/opaque_depth_copy.h\"") != 1u) return false;
        return inOrderOnce(
            bodyAfter(c, "voidEngine::loadF16TransparentList(){"),
            {"if(opaquePyramid_&&transparentKernelsWanted(facts)&&facts.rasterTransportInstances+facts.pendingRasterTransportInstances>0u)opaquePyramid_->prewarm(true);",
             "if(depthCopy_&&transparentKernelsWanted(facts)&&store_->rasterVolumeInstances()>0u)depthCopy_->prewarm(true);"});
    };
    CHECK(laneOk(lane));

    // Canaries: a load that does not wait; a prewarm that does not wait for the pipeline.
    CHECK_FALSE(laneOk(damage(lane, "depthCopy_->prewarm(true);", "depthCopy_->prewarm(false);")));
    CHECK_FALSE(moduleOk(damage(module, "if(loading)pipelines_.waitReady(pipeline_);", "")));
}

// ===== F16 ticket 27c (brief 27c): the particle draw's TF_TEX_OPAQUE_DEPTH in a routed-volume frame, the band blend's NaN guard =========

namespace {

constexpr const char* CACHE_27C = "surfaceDepthTexture_=texture;";
constexpr const char* READS_27C = "constboolsurfaceReadsDepth=drawEncoded()&&transparencyNeedsDepthCopy(listBits_,rasterVolumeRequested());";
constexpr const char* CHOICE_27C =
    "MTL::Texture*constsoftDepth=particleDepth_!=nullptr?particleDepth_:(surfaceReadsDepth?surfaceDepthTexture_:particleDepthStandIn_);";
constexpr const char* VOLUME_HEAD_27C =
    "static__attribute__((unused))float3rasterTransportVolume(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatior,floatthickness,floatlod,RasterTransportViewview,uint2pixel,uintwidth,uintheight,floatfragmentDepth,float3fallback){";
constexpr const char* GUARD_27C =
    "constfloatw=rasterTransportEdgeWeight(uv.x,uv.y,clipW);if(!(w>0.0f))returnfallback;constfloat3sampled=";

// Every preprocessor line of a scanned file is an #include or #pragma once: codeOf drops directive lines, so an #if around a pinned
// statement would hide it from the scans below.
bool includesOnly27c(const std::string& raw) {
    std::istringstream lines(raw);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t at = line.find_first_not_of(" \t");
        if (at == std::string::npos || line[at] != '#') continue;
        if (line.compare(at, 8, "#include") != 0 && line.compare(at, 12, "#pragma once") != 0) return false;
    }
    return true;
}

// bindDepthCopy caches the texture it bound (the only writer), the particle draw rebinds it while the surface draws' routed volume
// fragments read slot 8 and keeps 35b's choice otherwise (the soft copy first, the stand-in last), encodeRaster binds before the particle
// draw (the cache is this frame's), the member is declared once.
bool particleDepth27cOk(const std::string& raster, const std::string& particles, const std::string& passes, const std::string& header) {
    const std::string bind = bodyAfter(raster, "voidTransparencyPasses::bindDepthCopy(rg::PassContext&ctx)const{");
    if (!inOrderOnce(bind, {"bindSurfaceTexture(rasterTable_,texture,TF_TEX_OPAQUE_DEPTH);", // battery fix F3: the TF_TEXTURES handles
                            "bindSurfaceTexture(indexedTable_,texture,TF_TEX_OPAQUE_DEPTH);", CACHE_27C}))
        return false;
    if (countOf(raster, "surfaceDepthTexture_") != 1u) return false;
    const std::string draw = bodyAfter(particles, "voidTransparencyPasses::encodeParticleDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(draw, {"rasterTable_->setAddress(drawn->gpuAddress(),TF_PARTICLE_DRAWN);", READS_27C, CHOICE_27C,
                            "rasterTable_->setTexture(softDepth->gpuResourceID(),TF_TEX_OPAQUE_DEPTH);", "enc->drawMeshThreadgroups("}))
        return false;
    if (countOf(particles, "surfaceDepthTexture_") != 1u) return false;
    const std::string encode = bodyAfter(passes, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
    if (!inOrderOnce(encode, {"if(drawEncoded())bindDepthCopy(ctx);", "if(particleDrawEncoded())encodeParticleDraw(enc);"})) return false;
    return countOf(header, "mutableMTL::Texture*surfaceDepthTexture_=nullptr;") == 1u && countOf(header, "surfaceDepthTexture_") == 1u;
}

} // namespace

TEST_CASE("F16 27c P1: the particle draw rebinds the surface draws' depth copy in a frame whose routed volume reads it") {
    const std::string raster    = codeOf("src/platform/metal/transparency_passes_raster.cpp");
    const std::string particles = codeOf("src/platform/metal/transparency_passes_particles.cpp");
    const std::string passes    = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string header    = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(particleDepth27cOk(raster, particles, passes, header));
    const std::vector<std::string> files{"src/platform/metal/transparency_passes_raster.cpp", "src/platform/metal/transparency_passes_particles.cpp",
                                         "src/platform/metal/transparency_passes.cpp", "src/platform/metal/transparency_passes.h"};
    for (const std::string& file : files) {
        CAPTURE(file);
        CHECK(includesOnly27c(repoText(file.c_str())));
    }

    // Canaries (code under test): an #if line before the rule; 35b's choice back (the stand-in in a routed frame); the copy in every frame
    // with a surface draw (identity of frames without a routed volume lost); the soft copy no longer first (fading frames changed); the
    // cache removed; the particle draw encoded before the binding.
    CHECK_FALSE(includesOnly27c(damage(repoText("src/platform/metal/transparency_passes_particles.cpp"), "    const bool surfaceReadsDepth = ",
                                       "#if 0\n#endif\n    const bool surfaceReadsDepth = ")));
    CHECK_FALSE(particleDepth27cOk(raster, damage(particles, CHOICE_27C, "MTL::Texture*constsoftDepth=particleDepth_!=nullptr?particleDepth_:particleDepthStandIn_;"),
                                   passes, header));
    CHECK_FALSE(particleDepth27cOk(raster, damage(particles, "drawEncoded()&&transparencyNeedsDepthCopy(listBits_,rasterVolumeRequested())", "drawEncoded()"),
                                   passes, header));
    CHECK_FALSE(particleDepth27cOk(raster,
                                   damage(particles, "particleDepth_!=nullptr?particleDepth_:(surfaceReadsDepth?surfaceDepthTexture_:particleDepthStandIn_)",
                                          "surfaceReadsDepth?surfaceDepthTexture_:(particleDepth_!=nullptr?particleDepth_:particleDepthStandIn_)"),
                                   passes, header));
    CHECK_FALSE(particleDepth27cOk(damage(raster, CACHE_27C, ""), particles, passes, header));
    const std::string unbound = damage(passes, "if(drawEncoded())bindDepthCopy(ctx);", "");
    CHECK_FALSE(particleDepth27cOk(raster, particles,
                                   damage(unbound, "if(particleDrawEncoded())encodeParticleDraw(enc);",
                                          "if(particleDrawEncoded())encodeParticleDraw(enc);if(drawEncoded())bindDepthCopy(ctx);"),
                                   header));
}

TEST_CASE("F16 27c P2: the band blend of rasterTransportVolume returns the fallback for a NaN weight") {
    const std::string raw  = repoText("shaders/raster_transport.h");
    const std::string code = codeOf("shaders/raster_transport.h");
    const auto        guardOk = [](const std::string& c) {
        return countOf(bodyAfter(c, VOLUME_HEAD_27C), GUARD_27C) == 1u && countOf(c, "if(w<=0.0f)") == 0u;
    };
    CHECK(guardOk(code));
    CHECK(includesOnly27c(raw));

    // Canaries: 27b's comparison back (a NaN weight blends NaN); the guard removed; an #if line before the blend.
    CHECK_FALSE(guardOk(damage(code, "if(!(w>0.0f))returnfallback;constfloat3sampled=", "if(w<=0.0f)returnfallback;constfloat3sampled=")));
    CHECK_FALSE(guardOk(damage(code, "if(!(w>0.0f))returnfallback;constfloat3sampled=", "constfloat3sampled=")));
    CHECK_FALSE(includesOnly27c(damage(raw, "    const float3 sampled = pyramid.sample(", "#if 0\n#endif\n    const float3 sampled = pyramid.sample(")));
}
