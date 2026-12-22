// F16 ticket 18b (engine side): the CSM rules of blended casters.  Portable doctests (no GPU): the portable rules of renderer/shadow_math.h,
// the four bench rigs through the real store, the launcher forms the runner side relies on and the source scans of the shader and host
// edits.  Every literal is typed from the ticket or the brief, never produced by the code under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "renderer/gpu_types.h"
#include "renderer/rt_blend_rules.h"
#include "renderer/shadow_math.h"
#include "testbench/transmissive_shadow_validation.h"

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

// ---- T1 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18b: shadowCasterCoverage and shadowCoverageActivates") {
    const u32 transmission = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;
    for (const u32 flags : {MATERIAL_FLAG_BLEND, MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_BLEND | transmission, 0xFFFFFFFFu}) {
        CAPTURE(flags);
        CHECK(shadowCasterCoverage(flags));
    }
    const u32 five = MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_LAYER_TRANSFORM |
                     MATERIAL_FLAG_SCENE_THICKNESS;
    for (const u32 flags : {0u, MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_TEXTURE_TRANSFORM, MATERIAL_FLAG_UNLIT, MATERIAL_FLAG_LAYER_TRANSFORM,
                            MATERIAL_FLAG_SCENE_THICKNESS, five, MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT, 0xFFFFFFFFu & ~MATERIAL_FLAG_BLEND}) {
        CAPTURE(flags);
        CHECK_FALSE(shadowCasterCoverage(flags));
    }
    // A blended AND transmissive material: both predicates hold (the order of the shader tests decides).
    CHECK(shadowCasterCoverage(MATERIAL_FLAG_BLEND | transmission));
    CHECK(shadowCasterTransmissive(MATERIAL_FLAG_BLEND | transmission, 0u, 0.0f));

    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 0.25f));
    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 1.0f));
    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED, 1e-6f));
    CHECK(shadowCoverageActivates(0xFFFFFFFFu, 0.5f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 0.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, -0.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, -0.5f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, std::numeric_limits<float>::quiet_NaN()));
    CHECK_FALSE(shadowCoverageActivates(0u, 1.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_DOUBLE_SIDED, 1.0f));
    CHECK_FALSE(shadowCoverageActivates(0xFFFFFFFFu & ~MATERIAL_FLAG_BLEND, 1.0f));
}

// ---- T2 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18b: shadowCorruption, the typed table and the identity with the base expression") {
    CHECK(shadowCorruption(0u, true, 0u) == 0u);
    CHECK(shadowCorruption(0u, true, 7u) == 5u);
    CHECK(shadowCorruption(0u, false, 7u) == 0u);
    CHECK(shadowCorruption(1u, true, 7u) == 1u);
    CHECK(shadowCorruption(4u, true, 7u) == 4u);
    CHECK(shadowCorruption(5u, true, 0u) == 0u);
    CHECK(shadowCorruption(5u, true, 7u) == 5u);
    CHECK(shadowCorruption(7u, false, 0u) == 0u);
    CHECK(shadowCorruption(0u, true, 8u) == 0u);
    CHECK(shadowCorruption(3u, false, 8u) == 3u);
    for (u32 l = 0u; l <= 7u; ++l) {
        for (const bool cascaded : {false, true}) {
            for (u32 t = 0u; t <= 12u; ++t) {
                if (cascaded && t == 7u) continue;
                CAPTURE(l);
                CAPTURE(cascaded);
                CAPTURE(t);
                CHECK(shadowCorruption(l, cascaded, t) == (l <= 4u ? l : 0u));
            }
        }
    }
    for (u32 l = 1u; l <= 4u; ++l) {
        CAPTURE(l);
        CHECK(shadowCorruption(l, true, 7u) == l);
    }
}

// ---- T5 ---------------------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene and synced into a store, as the engine does.
struct BenchRig {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransmissiveShadowValidation bench;
    explicit BenchRig(const std::string& name, bool gateOpen = true) : bench(name) {
        store.setBlendGate(gateOpen);
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
    }
    [[nodiscard]] std::vector<u32> validSlots() const {
        std::vector<u32> slots;
        const auto instances = store.instances();
        for (u32 i = 0; i < instances.size(); ++i)
            if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) slots.push_back(i);
        return slots;
    }
    // The valid slots whose instance casts and whose material satisfies the predicate (mode 0: activates the map, 1: coverage caster,
    // 2: transmissive caster, the control).
    [[nodiscard]] u32 count(int mode) const {
        u32 n = 0;
        const auto instances = store.instances();
        const auto materials = store.materials();
        for (const u32 slot : validSlots()) {
            const GPUInstance& i = instances[slot];
            if ((i.flags & 2u) == 0u || i.materialIndex >= materials.size()) continue;
            const GPUMaterial& m = materials[i.materialIndex];
            bool hit = false;
            if (mode == 0) hit = shadowCoverageActivates(m.flags, m.baseColor[3]);
            else if (mode == 1) hit = shadowCasterCoverage(m.flags);
            else hit = shadowCasterTransmissive(m.flags, m.extensionIndex, m.alphaCutoff);
            if (hit) ++n;
        }
        return n;
    }
};

} // namespace

TEST_CASE("F16 18b: the rigs through the real store give the typed activation counts") {
    struct Row {
        const char* name;
        u32 activates, coverage;
        bool requested;
    };
    const std::array<Row, 4> rows{Row{"coverage-shadow-panes-sun", 5u, 5u, true}, Row{"coverage-shadow-opaque-twin", 4u, 4u, true},
                                  Row{"blend-ghost", 0u, 1u, true}, Row{"blend-ghost-none", 0u, 0u, false}};
    for (const Row& row : rows) {
        CAPTURE(row.name);
        {
            const BenchRig rig(row.name);
            CHECK(rig.count(0) == row.activates);
            CHECK(rig.count(1) == row.coverage);
        }
        {
            const BenchRig closed(row.name, false);
            CHECK(closed.count(0) == 0u);
            CHECK(closed.count(1) == 0u);
            CHECK(blendedCastersRequested(true, closed.store.blendedInstanceCount(), closed.store.heldBlendInstanceCount()) == row.requested);
            CHECK_FALSE(blendedCastersRequested(false, closed.store.blendedInstanceCount(), closed.store.heldBlendInstanceCount()));
        }
    }
    // The held counts of the closed gate: 5 / 4 / 1 / 0.
    const std::array<u32, 4> held{5u, 4u, 1u, 0u};
    for (size_t k = 0; k < rows.size(); ++k) {
        CAPTURE(rows[k].name);
        const BenchRig closed(rows[k].name, false);
        CHECK(closed.store.heldBlendInstanceCount() == held[k]);
    }
    // Control: the panes are not glass.
    {
        const BenchRig rig("coverage-shadow-panes-sun");
        CHECK(rig.count(2) == 0u);
    }
    // The F15 rigs: no map activation by this ticket.
    using Bench = TransmissiveShadowValidation;
    for (const auto& list : {Bench::scenarios(), Bench::indirectScenarios()}) {
        for (const std::string_view name : list) {
            const BenchRig rig{std::string(name)};
            CAPTURE(name);
            CHECK(rig.count(0) == 0u);
            CHECK(rig.count(1) == 0u);
        }
    }
}

// ---- T4 ---------------------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

using Args = std::vector<std::string>;

void append(Args& a, const Args& more) { a.insert(a.end(), more.begin(), more.end()); }

// Appends the extras; an option already present has its value replaced (a flag without a value is appended once).
void apply(Args& a, const Args& extra) {
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2u : 1u;
    }
}

Args f15CsmCommand(const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "coverage-shadow-panes-sun", "--render-path", "visibility",
              "--geometry-path", "mesh", "--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
              "--lighting-denoise", "off", "--reflection-samples", "8", "--lighting-seed", "1", "--post", "--upscaler", "native", "--resolution",
              "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--debug-lighting", "1",
              "--pipeline-sync", "--specular-ms", "on", "--capture-linear", "OUT/coverage/engine.pfm", "--capture-linear-frame", "127",
              "--capture-linear-accumulate", "8", "--capture-linear-signal", "hdr", "--export-reference", "OUT/coverage/snapshot",
              "--export-reference-frame", "127", "--report", "OUT/coverage/report.json"};
    apply(a, extra);
    return a;
}

Args ghostCsmCommand(const std::string& scenario, const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
              "--resolution", "1280x720", "--frames", "64", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
              "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
    append(a, {"--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
               "off", "--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off"});
    apply(a, extra);
    return a;
}

bool accepted(const Args& command, std::string& error) {
    LaunchOptions o;
    return parseArgs(command, o, error);
}

void expectAccepted(const Args& command, const std::string& label) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

void expectRefused(const Args& command, const std::string& label, const std::string& fragment) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK_FALSE(ok);
    CHECK(error.find(fragment) != std::string::npos);
}

} // namespace

TEST_CASE("F16 18b: the launcher accepts every command of the runner side and refuses the declared ones") {
    const Args control = {"--debug-transparency-corrupt", "caster-opaque"};
    expectAccepted(f15CsmCommand({}), "f15 csm plain");
    expectAccepted(f15CsmCommand(control), "f15 csm caster-opaque");
    for (const char* extra : {"--shadow-cache", "--force-family", "--debug-async-compute", "--debug-graph-transients"}) {
        Args e;
        if (std::string(extra) == "--shadow-cache") e = {extra, "on"};
        else if (std::string(extra) == "--force-family") e = {extra, "apple9"};
        else e = {extra};
        expectAccepted(f15CsmCommand(e), extra);
        Args withControl = e;
        append(withControl, control);
        expectAccepted(f15CsmCommand(withControl), extra);
    }
    expectAccepted(ghostCsmCommand("blend-ghost", {}), "ghost csm plain");
    expectAccepted(ghostCsmCommand("blend-ghost", {"--debug-transmittance-map", "off"}), "ghost csm transmittance map off");
    expectAccepted(ghostCsmCommand("blend-ghost", control), "ghost csm caster-opaque");
    expectAccepted(ghostCsmCommand("blend-ghost-none", {}), "ghost none csm plain");

    // Refusals: each differs from an accepted command by the named options only.
    expectRefused(f15CsmCommand({"--rt", "on", "--shadows", "rt", "--shadow-cache", "on"}), "shadow cache without csm",
                  "--shadow-cache on requires --shadows csm");
    expectRefused(ghostCsmCommand("blend-ghost", {"--rt", "on", "--shadows", "rt", "--debug-transmittance-map", "off"}), "map off without csm",
                  "--debug-transmittance-map off requires --shadows csm");
    {
        Args off = {"--shadows", "off"};
        append(off, control);
        expectRefused(ghostCsmCommand("blend-ghost", off), "caster-opaque without shadows", "requires --shadows rt|csm");
    }
}

// ---- T3 source scans --------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.replace(at, from.size(), to);
    return out;
}

std::string stripLineComments(const std::string& text) {
    std::string out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(start, end - start);
        const size_t comment = line.find("//");
        if (comment != std::string::npos) line.erase(comment);
        out += line;
        out += '\n';
        start = end + 1;
    }
    return out;
}

// From the first occurrence of `signature` to the next closing brace at column 0 (the whole function text); empty when absent.
std::string functionText(const std::string& text, const std::string& signature) {
    const size_t at = text.find(signature);
    if (at == std::string::npos) return {};
    const size_t close = text.find("\n}\n", at);
    if (close == std::string::npos) return {};
    return text.substr(at, close + 3 - at);
}

std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t") + 1 - a);
}

size_t lineCount(const std::string& text, const std::string& line) {
    size_t n = 0;
    for (const std::string& l : linesOf(text))
        if (l == line) ++n;
    return n;
}

// Removes the first line equal to `line` at or after `signature`.
std::string eraseLine(const std::string& text, const std::string& signature, const std::string& line) {
    const size_t sig = text.find(signature);
    REQUIRE(sig != std::string::npos);
    const std::string needle = "\n" + line + "\n";
    const size_t at = text.find(needle, sig);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.erase(at, needle.size() - 1u);
    return out;
}

// Inserts `line` as its own line right before (or after) the first line equal to `anchor` at or after `signature`.
std::string insertLine(const std::string& text, const std::string& signature, const std::string& anchor, const std::string& line, bool after) {
    const size_t sig = text.find(signature);
    REQUIRE(sig != std::string::npos);
    const std::string needle = "\n" + anchor + "\n";
    const size_t at = text.find(needle, sig);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.insert(after ? at + needle.size() : at + 1u, line + "\n");
    return out;
}

struct Stage {
    const char* signature;
    const char* statement;
    const char* anchor;
    bool anchorAfter;
};

// One marked line in the stage, once, with its neighbour the item's anchor.
bool stageHolds(const std::string& raw, const Stage& stage) {
    const std::string fn = functionText(raw, stage.signature);
    if (fn.empty()) return false;
    const std::vector<std::string> lines = linesOf(fn);
    size_t found = 0, index = 0;
    for (size_t k = 0; k < lines.size(); ++k)
        if (lines[k] == stage.statement) {
            ++found;
            index = k;
        }
    if (found != 1u) return false;
    if (stage.anchorAfter) return index + 1u < lines.size() && lines[index + 1u] == stage.anchor;
    return index > 0u && lines[index - 1u] == stage.anchor;
}

const char* const kDepthVertexLine = "    if(shadowCoverageCaster(p,materials,i.materialIndex)) return invalid; // 18B-BRANCH";
const char* const kDepthMeshLine = "        valid=valid&&!shadowCoverageCaster(p,materials,i.materialIndex); // 18B-BRANCH";
const char* const kTransmitVertexLine =
    "    if(shadowCoverageDraw(p,casterFlags,slot,i,materials)) return shadowTransmitVertexOut(vertices[vertexId],i,p); // 18B-BRANCH";
const char* const kTransmitMeshLine = "        valid=valid||shadowCoverageDraw(p,casterFlags,slot,i,materials); // 18B-BRANCH";
const char* const kTransmitFragmentLine =
    "    if(p.corruption!=SHADOW_CORRUPT_BLEND_DEPTH && shadowCasterCoverage(m.flags)) return shadowCoverageLn(m,materials,textures,extensions,in); // 18B-BRANCH";

bool shadowsRulesHold(const std::string& raw) {
    if (countOf(raw, "// 18B-BRANCH") != 7u) return false;
    if (lineCount(raw, kDepthVertexLine) != 2u || lineCount(raw, kDepthMeshLine) != 2u || lineCount(raw, kTransmitVertexLine) != 1u ||
        lineCount(raw, kTransmitMeshLine) != 1u || lineCount(raw, kTransmitFragmentLine) != 1u)
        return false;
    const char* const depthVertexAnchor = "        shadowTransmitCaster(p,materials,i.materialIndex)) return invalid;";
    const char* const depthMeshAnchor = "              !shadowTransmitCaster(p,materials,i.materialIndex);";
    const std::array<Stage, 7> stages{
        Stage{"vertex ShadowDepthOut shadow_depth_vertex(", kDepthVertexLine, depthVertexAnchor, false},
        Stage{"[[mesh]] void shadow_depth_mesh(ShadowDepthMesh out", kDepthMeshLine, depthMeshAnchor, false},
        Stage{"vertex ShadowDepthOutVC shadow_depth_vertex_vc(", kDepthVertexLine, depthVertexAnchor, false},
        Stage{"[[mesh]] void shadow_depth_mesh_vc(", kDepthMeshLine, depthMeshAnchor, false},
        Stage{"vertex ShadowTransmitOut shadow_transmit_vertex(", kTransmitVertexLine,
              "    if(!(casterFlags[slot]&(1u<<p.cascadeIndex)) || i.materialIndex>=p.materialCount ||", true},
        Stage{"[[mesh]] void shadow_transmit_mesh(", kTransmitMeshLine, "              shadowTransmitCaster(p,materials,i.materialIndex);", false},
        Stage{"fragment float4 shadow_transmit_fragment(", kTransmitFragmentLine, "    const device GPUMaterial& m=materials[in.material];", false}};
    for (const Stage& stage : stages)
        if (!stageHolds(raw, stage)) return false;
    const std::string text = stripLineComments(raw);
    if (countOf(text, "shadowCoverageCaster(") != 6u || countOf(text, "shadowCoverageDraw(") != 3u || countOf(text, "shadowCoverageLn(") != 2u ||
        countOf(text, "shadowCasterCoverage(") != 2u)
        return false;
    // The drift scan: the three alpha statements of shadowCoverageLn are those of the cut-out test of shadow_depth_fragment.
    const std::vector<std::string> ln = linesOf(functionText(raw, "static float4 shadowCoverageLn("));
    const std::vector<std::string> depth = linesOf(functionText(raw, "fragment void shadow_depth_fragment("));
    if (ln.size() < 6u) return false;
    size_t cutoff = depth.size();
    for (size_t k = 0; k < depth.size(); ++k)
        if (depth[k] == "    if(m.alphaCutoff>0) {") {
            cutoff = k;
            break;
        }
    if (cutoff + 3u >= depth.size()) return false;
    for (size_t k = 0; k < 3u; ++k)
        if (trimmed(ln[2u + k]) != trimmed(depth[cutoff + 1u + k])) return false;
    return true;
}

bool cacheRulesHold(const std::string& raw) {
    if (countOf(raw, "// 18B-BRANCH") != 4u) return false;
    const char* const vertexLine = "    if(cacheCoverageCaster(p,materials,i.materialIndex)) return invalid; // 18B-BRANCH";
    const char* const meshLine = "        valid=valid&&!cacheCoverageCaster(p,materials,i.materialIndex); // 18B-BRANCH";
    if (lineCount(raw, vertexLine) != 2u || lineCount(raw, meshLine) != 2u) return false;
    const char* const vertexAnchor = "        cacheTransmitCaster(p,materials,i.materialIndex)) return invalid;";
    const char* const meshAnchor =
        "              i.meshIndex<p.meshCount && i.materialIndex<p.materialCount && !cacheTransmitCaster(p,materials,i.materialIndex);";
    const std::array<Stage, 4> stages{Stage{"vertex CacheDepthOut shadow_cache_depth_vertex(", vertexLine, vertexAnchor, false},
                                      Stage{"[[mesh]] void shadow_cache_depth_mesh(CacheMesh out", meshLine, meshAnchor, false},
                                      Stage{"vertex CacheDepthOutVC shadow_cache_depth_vertex_vc(", vertexLine, vertexAnchor, false},
                                      Stage{"[[mesh]] void shadow_cache_depth_mesh_vc(", meshLine, meshAnchor, false}};
    for (const Stage& stage : stages)
        if (!stageHolds(raw, stage)) return false;
    return countOf(stripLineComments(raw), "cacheCoverageCaster(") == 5u;
}

} // namespace

TEST_CASE("F16 18b: the CSM caster stages carry the marked coverage lines in the prescribed places") {
    const std::string shadows = readSource("shaders/shadows.metal");
    REQUIRE_FALSE(shadows.empty());
    CHECK(shadowsRulesHold(shadows));
    // Canary: the first depth-vertex marked line moved before that stage's base `if(`.
    {
        const std::string sig = "vertex ShadowDepthOut shadow_depth_vertex(";
        const std::string moved = insertLine(eraseLine(shadows, sig, kDepthVertexLine), sig,
                                             "    if(!(casterFlags[slot]&(1u<<p.cascadeIndex)) || i.materialIndex>=p.materialCount ||",
                                             kDepthVertexLine, false);
        CHECK_FALSE(shadowsRulesHold(moved));
    }
    // Canary: the fragment marked line lost its marker.
    CHECK_FALSE(shadowsRulesHold(replaceOnce(shadows, " // 18B-BRANCH\n    float3 n=cross(dfdx(in.world),dfdy(in.world));",
                                             "\n    float3 n=cross(dfdx(in.world),dfdy(in.world));")));
    // Canary: the fragment marked line moved after the cosine.
    {
        const std::string sig = "fragment float4 shadow_transmit_fragment(";
        const std::string moved = insertLine(eraseLine(shadows, sig, kTransmitFragmentLine), sig, "    const float cosine=abs(dot(n,light));",
                                             kTransmitFragmentLine, true);
        CHECK_FALSE(shadowsRulesHold(moved));
    }
    // Canary: the texture line of shadowCoverageLn reads level(1).
    {
        const size_t fn = shadows.find("static float4 shadowCoverageLn(");
        REQUIRE(fn != std::string::npos);
        const size_t level = shadows.find("level(0)", fn);
        REQUIRE(level != std::string::npos);
        std::string drifted = shadows;
        drifted.replace(level, 8u, "level(1)");
        CHECK_FALSE(shadowsRulesHold(drifted));
    }

    const std::string cache = readSource("shaders/shadow_cache.metal");
    REQUIRE_FALSE(cache.empty());
    CHECK(cacheRulesHold(cache));
    CHECK_FALSE(cacheRulesHold(replaceOnce(cache, " // 18B-BRANCH", "")));
}

namespace {

// The host rules: the activation, the request, the readiness state, the corruption value and the accessor, in their places.
bool hostRulesHold(const std::string& cpp, const std::string& header) {
    const std::string wanted = "bool wantTransmissive=(transmissive||blended) && settings.mode==ShadowTechnique::Cascaded;";
    const std::string blendLine =
        "blended=shadowCoverageActivates(materials[instance.materialIndex].flags,materials[instance.materialIndex].baseColor[3]);";
    const std::string request = "if(coverageRequested)requestTransmitPipelines();";
    // F16.46 (WP UNION) review round 3 (LIT): final, failed or usable under fallbackOnly (PipelineCache::gateReady), never a plain fallback.
    const std::string ready = "coverageMap=!coverageRequested||(pipelines.gateReady(transmitIndexed)&&pipelines.gateReady(transmitMesh));";
    const std::string corruption =
        "params.corruption=shadowCorruption(options.debugLightingCorrupt,settings.mode==ShadowTechnique::Cascaded,options.debugTransparencyCorrupt);";
    const std::string accessor =
        "bool ShadowPasses::coverageMapReady()const{return impl_->settings.mode!=ShadowTechnique::Cascaded||impl_->coverageMap;}";
    for (const std::string* needle : {&wanted, &blendLine, &request, &ready, &corruption, &accessor})
        if (countOf(cpp, *needle) != 1u) return false;
    if (cpp.find("bool wantTransmissive=transmissive &&") != std::string::npos) return false;
    if (cpp.find("options.debugLightingCorrupt<=4?options.debugLightingCorrupt:0") != std::string::npos) return false;
    const size_t bounds = cpp.find("void fullCasterBounds(");
    const size_t blendAt = cpp.find(blendLine);
    const size_t featured = cpp.find("hasFeatureCasters=featured;");
    if (bounds == std::string::npos || featured == std::string::npos || !(bounds < blendAt && blendAt < featured)) return false;
    const size_t prepare = cpp.find("void prepare(const SceneStore& store");
    const size_t requestAt = cpp.find(request);
    const size_t call = cpp.find("fullCasterBounds(store,f);");
    const size_t readyAt = cpp.find(ready);
    if (prepare == std::string::npos || call == std::string::npos || !(prepare < requestAt && requestAt < call && call < readyAt)) return false;
    return countOf(header, "[[nodiscard]] bool coverageMapReady() const;") == 1u;
}

} // namespace

TEST_CASE("F16 18b: the host activation, request, readiness and corruption lines are in place") {
    const std::string cpp = readSource("src/platform/metal/shadow_passes.cpp");
    const std::string header = readSource("src/platform/metal/shadow_passes.h");
    REQUIRE_FALSE(cpp.empty());
    REQUIRE_FALSE(header.empty());
    CHECK(hostRulesHold(cpp, header));
    // Canary: the base corruption line restored.
    CHECK_FALSE(hostRulesHold(
        replaceOnce(cpp, "params.corruption=shadowCorruption(options.debugLightingCorrupt,settings.mode==ShadowTechnique::Cascaded,options.debugTransparencyCorrupt);",
                    "params.corruption=options.debugLightingCorrupt<=4?options.debugLightingCorrupt:0;"),
        header));
    // Canary: the request moved after the fullCasterBounds call.
    CHECK_FALSE(hostRulesHold(replaceOnce(cpp, "        if(coverageRequested)requestTransmitPipelines();\n        fullCasterBounds(store,f);\n",
                                          "        fullCasterBounds(store,f);\n        if(coverageRequested)requestTransmitPipelines();\n"),
                              header));
    // Canary: the base wantTransmissive line restored.
    CHECK_FALSE(hostRulesHold(replaceOnce(cpp, "bool wantTransmissive=(transmissive||blended) && settings.mode==ShadowTechnique::Cascaded;",
                                          "bool wantTransmissive=transmissive && settings.mode==ShadowTechnique::Cascaded;"),
                              header));
    // Canary: a fallback counted as ready.
    CHECK_FALSE(hostRulesHold(replaceOnce(cpp, "pipelines.gateReady(transmitMesh));", "pipelines.available(transmitMesh));"), header));
    // Canary: an alpha-0 caster activating the map.
    CHECK_FALSE(hostRulesHold(replaceOnce(cpp, "shadowCoverageActivates(materials[instance.materialIndex].flags,materials[instance.materialIndex].baseColor[3]);",
                                          "shadowCasterCoverage(materials[instance.materialIndex].flags);"),
                              header));
}
