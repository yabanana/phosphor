// F16 ticket 22 (engine side): the BLEND gate of the run-time activation -- the readiness over eight members (G1), the counters and the two
// log lines (G2), the pending routed count (G3), the gate bits (G4), the skip twins of the gate bits (G5), the held frames and the
// always-present rule of the pass state (G6), the launcher (G7), the activation rigs (G8), the gate on the rig through a real store (G9) and
// source scans of the host hooks (G10).  Every expected value is typed from the ticket (.scratch/f16/issues/22-runtime-activation-and-absence.md)
// or the brief (.scratch/f16/briefs/22.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/oit_order.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/frame_trace.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/blend_gate.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_list.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <set>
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

bool endsWith(const std::string& s, const std::string& tail) { return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0; }

bool startsWith(const std::string& s, const std::string& head) { return s.compare(0, head.size(), head) == 0; }

// `body` without the block that starts with `head` (a whitespace-free head ending in '{') and ends at its matching brace.
std::string removeBlock(const std::string& body, const std::string& head) {
    const size_t at = body.find(head);
    if (at == std::string::npos) return body;
    const size_t close = matching(body, at + head.size() - 1);
    if (close == std::string::npos) return body;
    return body.substr(0, at) + body.substr(close + 1);
}

// True when `body` assigns (a single '=') an identifier that starts with `prefix`.
bool assignsIdentifier(const std::string& body, const std::string& prefix) {
    for (size_t at = body.find(prefix); at != std::string::npos; at = body.find(prefix, at + prefix.size())) {
        size_t end = at + prefix.size();
        while (end < body.size() && (std::isalnum(static_cast<unsigned char>(body[end])) != 0 || body[end] == '_')) ++end;
        if (end + 1 < body.size() && body[end] == '=' && body[end + 1] != '=') return true;
    }
    return false;
}

// The shader files (.metal, .h, .inc) whose #include lines name one of `headers`.
std::vector<std::string> shaderIncluders(const std::vector<std::string>& headers) {
    std::vector<std::string> found;
    const std::filesystem::path root = std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders";
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file()) continue;
        const std::string extension = entry.path().extension().string();
        if (extension != ".metal" && extension != ".h" && extension != ".inc") continue;
        std::istringstream lines(readFile(entry.path()));
        std::string line;
        bool hit = false;
        while (std::getline(lines, line)) {
            const size_t include = line.find("#include");
            if (include == std::string::npos) continue;
            for (const std::string& header : headers)
                if (line.find(header, include) != std::string::npos) hit = true;
        }
        if (hit) found.push_back(entry.path().filename().string());
    }
    return found;
}

using Args = std::vector<std::string>;

Args words(const std::string& text) {
    Args out;
    std::istringstream in(text);
    std::string word;
    while (in >> word) out.push_back(word);
    return out;
}

bool parseArgs(const Args& args, LaunchOptions& out, std::string& error) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1);
    argv.push_back("phosphor");
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// --- the store fixtures (copies of tests/test_transmission_route.cpp's World and RigWorld) -----------------------------------------

struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    // A library material whose record and description agree.
    u32 library(const std::string& name, bool blend, bool transmission) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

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

    void sync() {
        store.sync(ecs, scene);
        const std::string v = store.verifyAgainstEcs(ecs, scene);
        REQUIRE_MESSAGE(v.empty(), v);
        ecs.endFrame();
    }
};

struct RigWorld {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

void syncRig(RigWorld& w) {
    w.store.sync(w.ecs, w.scene);
    const std::string v = w.store.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(v.empty(), v);
    w.ecs.endFrame();
}

// A rig built into a RigWorld (the world is declared first, so the bench is constructed after it).
struct Rig {
    RigWorld w;
    TransparencyValidation bench;
    Rig(const std::string& name, u32 toggleEvery) : bench(name, OitOrder{}, toggleEvery) { bench.setup(w.ecs, w.scene, w.textures); }
};

bool sameMaterials(const SceneStore& a, const SceneStore& b) {
    const auto ma = a.materials();
    const auto mb = b.materials();
    return ma.size() == mb.size() && !ma.empty() && std::memcmp(ma.data(), mb.data(), ma.size_bytes()) == 0;
}

// The eight members of the readiness, by bit: pass 0, lit 1, kernels 2, overflowFallback 3, overflowReceivers 4, overflowMaterials 5,
// coverageSun 6, coverageMap 7.
TransparencyReadiness readinessOf(u32 combination) {
    TransparencyReadiness r;
    r.pass              = (combination & 1u) != 0u;
    r.lit               = (combination & 2u) != 0u;
    r.kernels           = (combination & 4u) != 0u;
    r.overflowFallback  = (combination & 8u) != 0u;
    r.overflowReceivers = (combination & 16u) != 0u;
    r.overflowMaterials = (combination & 32u) != 0u;
    r.coverageSun       = (combination & 64u) != 0u;
    r.coverageMap       = (combination & 128u) != 0u;
    return r;
}

bool readyWithoutCoverage(const TransparencyReadiness& r) {
    return r.pass && r.lit && r.kernels && r.overflowFallback && r.overflowReceivers && r.overflowMaterials && r.coverageMap;
}

bool readyWithoutMap(const TransparencyReadiness& r) {
    return r.pass && r.lit && r.kernels && r.overflowFallback && r.overflowReceivers && r.overflowMaterials && r.coverageSun;
}

// --- G5: the fake cache of tests/test_overflow_skip.cpp -----------------------------------------------------------------------------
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

// The bits of the function constant 28 of the LAST constant of a requested descriptor, or ~0u when it is not constant 28 of type UInt.
u32 lastConstantBits(const pipe::PipelineDesc& d) {
    if (d.constantCount == 0u) return ~0u;
    const pipe::FunctionConstant& c = d.constants[d.constantCount - 1u];
    return c.index == 28 && c.type == pipe::ConstantType::UInt ? c.bits : ~0u;
}

// --- G7: the frozen command lines of brief 22b ----------------------------------------------------------------------------------------
struct Line {
    std::string label;
    Args args;
};

std::string benchArgs(const std::string& scenario, const std::string& resolution) {
    std::string text = "--scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution ";
    text += resolution;
    text += " --fixed-timestep --lighting-seed 1 --material-scenario ";
    text += scenario;
    return text;
}

std::vector<Line> frozenLines() {
    std::vector<Line> lines;
    const auto add = [&lines](const std::string& label, const std::string& text) { lines.push_back({label, words(text)}); };
    const std::string toggle   = "activation-toggle";
    const std::string declared = "activation-toggle/declared=1";
    const std::string w600     = "--frames 600 --warmup 120 --no-vsync --no-ui --frame-trace out/trace.csv ";
    const std::string full     = "1920x1080";
    const std::string half     = "960x540";
    // 1. hitch, sync-cold control, hitch-declared.
    const std::string hitch = w600 + benchArgs(toggle, full) + " --material-toggle-every 150 --report out/report.json";
    add("hitch", hitch);
    add("hitch sync-cold", hitch + " --pipeline-sync --no-pipeline-archive");
    add("hitch-declared", w600 + benchArgs(declared, full) + " --material-toggle-every 20 --report out/report.json");
    // 2. the matrix rows.
    add("matrix apple9", hitch + " --force-family apple9");
    add("matrix csm", hitch + " --rt off --shadows csm");
    add("matrix temporal", hitch + " --post --upscaler temporal");
    add("matrix atmosphere", hitch + " --atmosphere on --fog on");
    add("matrix rt", hitch + " --rt on --shadows rt --lighting restir --gi ddgi");
    // 3. the toggle acceptance and its no-toggle control (through tools/f16_activation_check.sh).
    const std::string accept = "--frames 600 --warmup 120 --no-vsync --no-ui --frame-trace out/activation-trace.csv " + benchArgs(toggle, full);
    add("acceptance", accept + " --material-toggle-every 20");
    add("acceptance no-toggle", accept + " --material-toggle-every 0");
    // 4. the sequence rows.
    const std::string sequenceTail = " --no-ui --no-vsync --capture-sequence out/seq --frame-trace out/trace.csv --report out/report.json";
    const std::string sequence = benchArgs(toggle, half) + " --frames 360 --warmup 0 --material-toggle-every 120" + sequenceTail;
    add("sequence", sequence);
    add("sequence rerun", benchArgs(toggle, half) + " --frames 720 --warmup 0 --material-toggle-every 240" + sequenceTail);
    add("sequence cold", sequence + " --no-pipeline-archive");
    add("sequence gate-off", sequence + " --no-pipeline-archive --debug-transparency-corrupt blend-gate-off");
    add("sequence declared", benchArgs(declared, half) + " --frames 360 --warmup 0 --material-toggle-every 120" + sequenceTail);
    // 5. the static references.
    for (const char* state : {"opaque", "blend", "absent"}) {
        std::string name = "activation-toggle/state=";
        name += state;
        std::string text = benchArgs(name, half);
        text += " --frames 8 --warmup 0 --pipeline-sync --no-ui --no-vsync --capture-sequence out/ref-";
        text += state;
        std::string label = "reference ";
        label += state;
        add(label, text);
    }
    // 6. the RT twin pair.
    const std::string twin = benchArgs(toggle, half) + " --rt on --shadows rt --lighting restir --gi ddgi --frames 48 --warmup 0 --material-toggle-every 16 --pipeline-sync --no-ui --no-vsync --capture-sequence ";
    add("twin refit", twin + "out/twin-refit");
    add("twin rebuild", twin + "out/twin-rebuild --rt-tlas-rebuild-every 1");
    // 7. overflow, 8. async and transients.
    add("overflow", benchArgs(toggle, full) + " --frames 120 --warmup 0 --material-toggle-every 30 --no-ui --no-vsync --report out/report.json --debug-meshlets 1 --debug-meshlets-corrupt count");
    const std::string async = benchArgs(toggle, full) + " --frames 240 --warmup 0 --material-toggle-every 60 --no-ui --no-vsync --report out/report.json";
    add("async", async + " --debug-async-compute");
    add("transients", async + " --debug-graph-transients");
    // 9. the oit-backdrop pair.
    const std::string backdrop = "--scene procedural --bench 2 --material-scenario oit-backdrop --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --pipeline-sync ";
    add("backdrop on", backdrop + "--capture out/on.png --report out/backdrop-on.json --dump-graph out/backdrop-on.dot");
    add("backdrop off", backdrop + "--capture out/off.png --report out/backdrop-off.json --dump-graph out/backdrop-off.dot --transparency off");
    // 10. the tiny-quad memory pair and its timing arms.
    for (const char* name : {"tiny-quad", "tiny-quad/bg=1"}) {
        std::string text = benchArgs(name, full);
        text += " --frames 8 --warmup 0 --pipeline-sync --no-ui --no-vsync --report out/R.json --dump-graph out/R.dot";
        std::string label = "tiny-quad memory ";
        label += name;
        add(label, text);
    }
    const std::string band = "--scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1920x1080 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --frames 256 --warmup 128 --gpu-timing-serial";
    add("tiny-quad timing quad", band + " --material-scenario tiny-quad");
    add("tiny-quad timing bg", band + " --material-scenario tiny-quad/bg=1");
    // 11. the always-present control pair and the allocation pair.
    const std::string grid = "--scene procedural --bench 2 --material-scenario base-grid-sun --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --reflection-samples 8 --lighting-seed 1 --post --upscaler native --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --debug-lighting 1 --pipeline-sync --specular-ms on --report out/R.json";
    const std::string capture = " --capture-linear out/ARM.pfm --capture-linear-frame 127 --capture-linear-signal hdr";
    add("always-present control", grid + " --debug-transparency-corrupt always-present" + capture);
    add("always-present base", grid + capture);
    add("allocation pair on", grid);
    add("allocation pair off", grid + " --transparency off");
    return lines;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// G1: the readiness and the gate.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G1: the readiness is the conjunction of eight members and the gate follows it") {
    bool readyMatches = true, closedWithoutModule = true, openUnderControl = true, gateFollows = true;
    u32 readyCount = 0;
    for (u32 combination = 0; combination < 256u; ++combination) {
        const TransparencyReadiness r = readinessOf(combination);
        const bool all                = combination == 255u; // the index of the one combination with all eight members true
        readyMatches                  = readyMatches && transparencyReady(r) == all;
        if (transparencyReady(r)) ++readyCount;
        closedWithoutModule = closedWithoutModule && !blendGateOpen(false, false, r) && !blendGateOpen(false, true, r);
        openUnderControl    = openUnderControl && blendGateOpen(true, true, r);
        gateFollows         = gateFollows && blendGateOpen(true, false, r) == all;
    }
    CHECK(readyMatches);
    CHECK(readyCount == 1u);
    CHECK(closedWithoutModule);
    CHECK(openUnderControl);
    CHECK(gateFollows);
    // Controls: the conjunctions without one member disagree with transparencyReady on the combination where only that member is false.
    const TransparencyReadiness onlySunFalse = readinessOf(255u & ~64u);
    const TransparencyReadiness onlyMapFalse = readinessOf(255u & ~128u);
    CHECK(readyWithoutCoverage(onlySunFalse));
    CHECK_FALSE(transparencyReady(onlySunFalse));
    CHECK(readyWithoutMap(onlyMapFalse));
    CHECK_FALSE(transparencyReady(onlyMapFalse));
    CHECK_FALSE(blendGateOpen(true, false, onlySunFalse));
    CHECK_FALSE(blendGateOpen(true, false, onlyMapFalse));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G2: the counters and the two lines.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G2: the counters, the gate line and the activation line") {
    BlendGateCounters c;
    c.sync(false, 0, 1);
    c.sync(false, 1, 1);
    CHECK(c.applies == 0u);
    c.sync(true, 1, 0);
    CHECK(c.applies == 1u);
    c.sync(true, 0, 0);
    CHECK(c.applies == 1u);
    c.sync(true, 2, 1);
    CHECK(c.applies == 1u);
    c.frame(0, false, false);
    CHECK(c.appliedAbsentFrames == 0u);
    CHECK(c.uncoveredBlendFrames == 0u);
    c.frame(1, false, true);
    CHECK(c.appliedAbsentFrames == 1u);
    CHECK(c.uncoveredBlendFrames == 0u);
    c.frame(2, true, false);
    CHECK(c.appliedAbsentFrames == 1u);
    CHECK(c.uncoveredBlendFrames == 1u);
    c.activationAllocations = 21;
    const std::string gate  = blendGateLine(c, 3);
    CHECK(gate == "TRANSPARENCY-GATE held-frames 3 | applies 1 | applied-absent-frames 1 | uncovered-blend-frames 1 | activation-allocations 21");
    const std::string activation = activationLine(119, 21, true);
    CHECK(activation == "TRANSPARENCY-ACTIVATION frame 119 | allocations 21 | measured 1");
    CHECK(endsWith(activationLine(0, 3, false), "measured 0"));
    for (const std::string& line : {gate, activation}) {
        CHECK(line.find("FAIL") == std::string::npos);
        CHECK(line.find("ERROR") == std::string::npos);
    }
    // blendGateLineWanted: false for a fresh counter without held frames and without the control; true for each field alone.
    const BlendGateCounters fresh;
    CHECK_FALSE(blendGateLineWanted(fresh, 0, false));
    CHECK(blendGateLineWanted(fresh, 1, false));
    CHECK(blendGateLineWanted(fresh, 0, true));
    BlendGateCounters applies;
    applies.applies = 1;
    CHECK(blendGateLineWanted(applies, 0, false));
    BlendGateCounters absent;
    absent.appliedAbsentFrames = 1;
    CHECK(blendGateLineWanted(absent, 0, false));
    BlendGateCounters uncovered;
    uncovered.uncoveredBlendFrames = 1;
    CHECK(blendGateLineWanted(uncovered, 0, false));
    BlendGateCounters allocations;
    allocations.activationAllocations = 1;
    CHECK(blendGateLineWanted(allocations, 0, false));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G3: the pending routed count and the gate bits through the store.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G3: pending routed instances, the gate bits predict the applied bits") {
    World w;
    const u32 glass = w.library("glass", false, true);
    const u32 plain = w.library("plain", false, false);
    w.instance(glass);
    w.instance(glass);
    w.instance(plain);
    w.store.setTransmissionRouting(true, false);
    w.sync();
    CHECK(w.store.pendingRasterTransportInstances() == 0u);
    w.store.setBlendGate(false);
    w.edit(glass, MaterialAlphaMode::Blend);
    w.sync();
    CHECK(w.store.heldBlendMaterialCount() == 1u);
    CHECK(w.store.heldBlendInstanceCount() == 2u);
    CHECK(w.store.pendingRasterTransportInstances() == 2u);
    CHECK(w.store.rasterTransportInstances() == 0u);
    const TransparentListFacts held = transparentListFacts(true, true, w.store);
    const u32 bitsBefore            = transparentListBits(held);
    const u32 gateBefore            = transparentGateBits(held);
    CHECK(bitsBefore == 1u);
    CHECK(gateBefore == 3u);
    w.edit(plain, MaterialAlphaMode::Blend);
    w.sync();
    CHECK(w.store.heldBlendMaterialCount() == 2u);
    CHECK(w.store.pendingRasterTransportInstances() == 2u); // plain is not transmissive: it does not become routed
    w.store.setBlendGate(true);
    w.sync();
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    CHECK(w.store.pendingRasterTransportInstances() == 0u);
    CHECK(w.store.rasterTransportInstances() == 2u);
    const u32 bitsAfter = transparentListBits(transparentListFacts(true, true, w.store));
    CHECK(bitsAfter == 3u);
    // Control: the gate bits before the apply equal the bits after it, the frame's bits before it do not (readiness checked on the
    // frame's bits would have been checked on the wrong pipelines).
    CHECK(bitsBefore != bitsAfter);
    CHECK(gateBefore == bitsAfter);

    // A second store on the final scene, configured (true, true) with the gate closed before its first sync (build-time BLEND is held).
    SceneStore second;
    second.setTransmissionRouting(true, true);
    second.setBlendGate(false);
    second.sync(w.ecs, w.scene);
    CHECK(second.heldBlendMaterialCount() > 0u);
    CHECK(second.pendingRasterTransportInstances() == 0u); // glass is routed while held under routeAll
    const TransparentListFacts secondFacts = transparentListFacts(true, true, second);
    CHECK(transparentGateBits(secondFacts) == 7u);
    CHECK(transparentListBits(secondFacts) == 7u);
    // A third store, never configured: routing is disabled.
    SceneStore third;
    third.setBlendGate(false);
    third.sync(w.ecs, w.scene);
    CHECK(third.heldBlendMaterialCount() > 0u);
    CHECK(third.pendingRasterTransportInstances() == 0u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G4: the gate bits of hand-built facts.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G4: transparentGateBits of hand-built facts") {
    const auto facts = [](u32 rt, u32 pending, bool routeAll) {
        TransparentListFacts f;
        f.visibility                      = true;
        f.transparency                    = true;
        f.blendMaterials                  = 1;
        f.rasterTransportInstances        = rt;
        f.pendingRasterTransportInstances = pending;
        f.routeAll                        = routeAll;
        return f;
    };
    TransparentListFacts off = facts(0, 0, false);
    off.visibility           = false;
    CHECK(transparentGateBits(off) == 0u);
    TransparentListFacts noTransparency = facts(0, 0, false);
    noTransparency.transparency         = false;
    CHECK(transparentGateBits(noTransparency) == 0u);
    CHECK(transparentGateBits(facts(0, 0, false)) == 1u);
    CHECK(transparentGateBits(facts(0, 2, false)) == 3u);
    CHECK(transparentGateBits(facts(1, 0, false)) == 3u);
    CHECK(transparentGateBits(facts(0, 0, true)) == 1u);
    CHECK(transparentGateBits(facts(1, 0, true)) == 7u);
    // The identity claim: with a blended material and no pending count the gate bits are the frame's bits.
    for (const u32 rt : {0u, 1u})
        for (const bool routeAll : {false, true}) {
            const TransparentListFacts f = facts(rt, 0, routeAll);
            CHECK(transparentGateBits(f) == transparentListBits(f));
        }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G5: the skip twins of the gate bits.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G5: prewarm and readyFor of the twin of the last served base") {
    SUBCASE("a: armed owner, the twin of bits 1 is served, the twin of bits 3 is prewarmed") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines o("Visibility overflow fallback");
        CHECK_FALSE(o.readyFor(cache, 1));
        o.prewarm(cache, 3);
        CHECK(cache.requests == 0u); // before any serve
        o.request(cache, base, false);
        o.setFrame(false, false, true);
        CHECK(o.serve(cache, base) == base);
        REQUIRE(cache.requests == 1u);
        CHECK(lastConstantBits(cache.asked[0]) == 1u);
        CHECK_FALSE(o.readyFor(cache, 1));
        cache.waitReady(cache.lastRequested);
        CHECK(o.readyFor(cache, 1));
        CHECK_FALSE(o.readyFor(cache, 3));
        o.prewarm(cache, 3);
        REQUIRE(cache.requests == 2u);
        CHECK(lastConstantBits(cache.asked[1]) == 3u);
        CHECK(o.listBits() == 1u);
        CHECK(o.lookups() == 2u);
        o.prewarm(cache, 3);
        CHECK(cache.requests == 2u);
        CHECK_FALSE(o.readyFor(cache, 3));
        cache.waitReady(cache.lastRequested);
        CHECK(o.readyFor(cache, 3));
        CHECK(o.serve(cache, base) == base); // the skip is off: the base, and no request
        CHECK(cache.requests == 2u);
        // Disarmed: the cached twins stay ready, nothing is requested.
        o.setFrame(false, false, false);
        CHECK(o.serve(cache, base) == base);
        CHECK(o.readyFor(cache, 3));
        o.prewarm(cache, 7);
        CHECK(cache.requests == 2u);
        // Contrast: ready() needs the armed state, readyFor() does not.
        CHECK_FALSE(o.ready(cache));
        CHECK(o.readyFor(cache, 1));
    }
    SUBCASE("b: the overflow-opaque control is ready and requests nothing") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines o("Visibility overflow fallback");
        o.request(cache, base, false);
        o.setFrame(false, true, false);
        CHECK(o.serve(cache, base) == base);
        CHECK(o.readyFor(cache, 7));
        const u32 before = cache.requests;
        o.prewarm(cache, 7);
        CHECK(cache.requests == before);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G6: the pass state.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {
struct StateProbe : TransparencyPassState {
    using TransparencyPassState::update;
    using TransparencyPassState::updateDraw;
};

TransparencyFrameFacts contentFacts(bool effective, u32 blended, bool listRuns) {
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = blended;
    f.listRuns         = listRuns;
    f.pipelinesFinal   = true;
    return f;
}
} // namespace

TEST_CASE("F16 22 G6: held frames join the deferred draws, forcePresent makes the pass wanted without content") {
    StateProbe state;
    for (int i = 0; i < 3; ++i) state.noteHeldFrame(true);
    for (int i = 0; i < 2; ++i) state.noteHeldFrame(false);
    CHECK(state.heldFrames() == 3u);
    const TransparencyFrameFacts present = contentFacts(true, 4, true);
    state.update(present);
    state.updateDraw(false);
    state.update(present);
    state.updateDraw(false);
    CHECK(state.skippedDraws() == 2u);
    TransparencyReport report;
    state.fill(report);
    CHECK(report.deferredDraws == 5u);
    CHECK(report.deferredFramesTotal == 0u); // the held frames do not change 09a's counter
    // forcePresent.
    StateProbe forced;
    TransparencyFrameFacts f;
    f.effective      = true;
    f.pipelinesFinal = true;
    f.forcePresent   = true;
    forced.update(f);
    CHECK(forced.present());
    CHECK(forced.version() == 1u);
    StateProbe notEffective;
    f.effective = false;
    notEffective.update(f);
    CHECK_FALSE(notEffective.wanted());
    // The 09a rows keep their results with forcePresent false.
    StateProbe a, b, c, d;
    a.update(contentFacts(true, 4, true));
    b.update(contentFacts(false, 4, true));
    c.update(contentFacts(true, 0, true));
    d.update(contentFacts(true, 4, false));
    CHECK(a.present());
    CHECK_FALSE(b.present());
    CHECK_FALSE(c.present());
    CHECK_FALSE(d.present());
    // Control: a state with no held frame reports exactly its skipped draws.
    StateProbe none;
    none.update(present);
    none.updateDraw(false);
    TransparencyReport noneReport;
    none.fill(noneReport);
    CHECK(none.heldFrames() == 0u);
    CHECK(noneReport.deferredDraws == none.skippedDraws());
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G7: the launcher.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G7: the toggle acceptance compares the base name and every frozen command line parses") {
    CHECK(transparencyToggleAccepted("activation-toggle/declared=1", true));
    CHECK_FALSE(transparencyToggleAccepted("activation-toggle/declared=1", false));
    CHECK_FALSE(transparencyToggleAccepted("activation-toggle2", true));
    CHECK_FALSE(transparencyToggleAccepted("tiny-quad", true));
    for (const char* scenario : {"activation-toggle", "activation-toggle/declared=1"}) {
        CAPTURE(scenario);
        std::string text = "--bench 2 --material-toggle-every 20 --material-scenario ";
        text += scenario;
        LaunchOptions o;
        std::string error;
        CHECK(parseArgs(words(text), o, error));
        CHECK(o.materialToggleEvery == 20u);
    }
    for (const char* scenario : {"activation-toggle/state=opaque", "tiny-quad"}) {
        CAPTURE(scenario);
        std::string text = "--bench 2 --material-toggle-every 20 --material-scenario ";
        text += scenario;
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(words(text), o, error));
        CHECK(error.find("--material-toggle-every") != std::string::npos);
        CHECK(error.find("--material-scenario") != std::string::npos);
    }
    const std::vector<Line> lines = frozenLines();
    CHECK(lines.size() == 33u); // hitch 3, matrix 5, acceptance 2, sequence 5, references 3, twin 2, overflow 1, async 2, backdrop 2, tiny-quad 4, always-present 4
    for (const Line& line : lines) {
        CAPTURE(line.label);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(line.args, o, error);
        CHECK_MESSAGE(ok, error);
    }
    // Control: the sequence line on a static reference (no toggle target) with a toggle interval is refused.
    LaunchOptions o;
    std::string error;
    const std::string refused = benchArgs("activation-toggle/state=opaque", "960x540") +
                                " --frames 360 --warmup 0 --material-toggle-every 120 --no-ui --no-vsync --capture-sequence out/seq --frame-trace out/trace.csv --report out/report.json";
    CHECK_FALSE(parseArgs(words(refused), o, error));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G8: the rigs.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G8: the activation rigs, their names, their data and their store counts") {
    REQUIRE(TransparencyValidation::validScenario("activation-toggle"));
    const std::array<const char*, 7> valid = {"activation-toggle",         "activation-toggle/declared=1", "activation-toggle/state=opaque",
                                              "activation-toggle/state=blend", "activation-toggle/state=absent", "tiny-quad", "tiny-quad/bg=1"};
    const std::array<const char*, 8> refused = {"activation-toggle/declared=0", "activation-toggle/state=hidden", "activation-toggle/declared=1/state=blend",
                                                "activation-toggle/bg=1",       "activation-toggle/mirror=1",    "tiny-quad/declared=1",
                                                "tiny-quad/bg=0",               "tiny-quad/bg=1/bg=1"};
    for (const char* name : valid) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
        CHECK(TransparencyValidation::environmentRadiance(name) == 0.0f);
        const bool toggles = std::string_view(name) == "activation-toggle" || std::string_view(name) == "activation-toggle/declared=1";
        CHECK(TransparencyValidation::toggleTarget(name).empty() == !toggles);
        const TransparencyValidation bench(name);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.5f, 5.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.5f, 0.0f));
    }
    for (const char* name : refused) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10u);
    for (const std::string_view name : TransparencyValidation::scenarios()) {
        CHECK(name.rfind("activation-toggle", 0) != 0u);
        CHECK(name != "tiny-quad");
    }
    const auto make = [](const std::string& name, u32 every) {
        const TransparencyValidation bench(name, OitOrder{}, every);
        (void)bench;
    };
    CHECK_THROWS_AS(make("activation-toggle/state=opaque", 20u), std::invalid_argument);
    CHECK_THROWS_AS(make("tiny-quad", 20u), std::invalid_argument);
    CHECK_NOTHROW(make("activation-toggle", 20u));
    CHECK_NOTHROW(make("activation-toggle/declared=1", 20u));

    // Through a real store, the gate open, one sync.
    const std::array<u32, 7> instances      = {21, 21, 21, 21, 20, 21, 20};
    const std::array<u32, 7> blendMaterials = {0, 1, 0, 1, 0, 1, 0};
    const std::array<u32, 7> blendedCounts  = {0, 0, 0, 1, 0, 1, 0};
    for (size_t k = 0; k < valid.size(); ++k) {
        const std::string rigName = valid[k];
        CAPTURE(rigName);
        Rig rig(valid[k], 0u);
        syncRig(rig.w);
        CHECK(rig.w.store.instanceCount() == instances[k]);
        CHECK(rig.w.store.blendMaterialCount() == blendMaterials[k]);
        CHECK(rig.w.store.blendedInstanceCount() == blendedCounts[k]);
        // The brief typed 0 for every rig; the unlit tiny quad (04's addLibraryMaterial, lowerUnlit adds a specular block of factor 0:
        // src/renderer/material_description.cpp:66-70) carries MATERIAL_FEATURE_SPECULAR_IOR (1), the other six rigs 0 (report, deviation D1).
        CHECK(rig.w.store.featureUnion() == (rigName == "tiny-quad" ? MATERIAL_FEATURE_SPECULAR_IOR : 0u));
    }
    {
        Rig rig("activation-toggle", 0u);
        syncRig(rig.w);
        const ECS& ecs = rig.w.ecs;
        const std::span<const EntityID> spheres = rig.bench.activationSpheres();
        REQUIRE(spheres.size() == 20u);
        const glm::vec3 first = ecs.getComponent<TransformComponent>(spheres[0]).position;
        const glm::vec3 fifth = ecs.getComponent<TransformComponent>(spheres[4]).position;
        const glm::vec3 last  = ecs.getComponent<TransformComponent>(spheres[19]).position;
        CHECK(first == glm::vec3(-2.0f, 0.0f, -2.0f));
        CHECK(fifth == glm::vec3(2.0f, 0.0f, -2.0f));
        CHECK(last == glm::vec3(2.0f, 3.0f, -2.0f));
        REQUIRE(rig.bench.activationPane() != INVALID_ENTITY);
        const TransformComponent& pane = ecs.getComponent<TransformComponent>(rig.bench.activationPane());
        CHECK(pane.position == glm::vec3(0.0f, 1.5f, 0.0f));
        CHECK(pane.scale == glm::vec3(2.0f, 1.5f, 1.0f));
        CHECK(rig.bench.tinyQuad() == INVALID_ENTITY);
        std::vector<GPULight> lights;
        extractLights(ecs, lights);
        REQUIRE(lights.size() == 1u);
        CHECK(lights[0].type == 0u); // directional
        CHECK(lights[0].intensity == 3.0f);
        const float norm = std::sqrt(1.01f);
        CHECK(std::abs(lights[0].direction[0] - (-0.4f / norm)) < 1e-5f);
        CHECK(std::abs(lights[0].direction[1] - (-0.7f / norm)) < 1e-5f);
        CHECK(std::abs(lights[0].direction[2] - (-0.6f / norm)) < 1e-5f);
    }
    {
        Rig rig("tiny-quad", 0u);
        syncRig(rig.w);
        REQUIRE(rig.bench.tinyQuad() != INVALID_ENTITY);
        const ECS& ecs = rig.w.ecs;
        const TransformComponent& quad = ecs.getComponent<TransformComponent>(rig.bench.tinyQuad());
        CHECK(quad.scale == glm::vec3(0.342f, 0.342f, 1.0f));
        CHECK(rig.bench.activationPane() == INVALID_ENTITY);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G9: the R7 behaviour on the rig through a real store.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 22 G9: a held BLEND edit is uploaded opaque until the gate opens, the removal is never held") {
    Rig toggled("activation-toggle", 20u);
    Rig opaque("activation-toggle/state=opaque", 0u);
    Rig blend("activation-toggle/state=blend", 0u);
    syncRig(opaque.w);
    syncRig(blend.w);
    syncRig(toggled.w); // the build: the gate is open
    toggled.w.store.setBlendGate(false);
    for (int i = 0; i < 19; ++i) {
        toggled.bench.update(0.016f, toggled.w.ecs);
        CHECK_FALSE(toggled.bench.takeToggleEvent());
    }
    toggled.bench.update(0.016f, toggled.w.ecs);
    CHECK(toggled.bench.takeToggleEvent());
    syncRig(toggled.w);
    CHECK(toggled.w.store.heldBlendMaterialCount() == 1u);
    CHECK(toggled.w.store.blendedInstanceCount() == 0u);
    CHECK(sameMaterials(toggled.w.store, opaque.w.store)); // drawn exactly as state=opaque
    toggled.w.store.setBlendGate(true);
    syncRig(toggled.w);
    CHECK(toggled.w.store.heldBlendMaterialCount() == 0u);
    CHECK(toggled.w.store.blendedInstanceCount() == 1u);
    CHECK(sameMaterials(toggled.w.store, blend.w.store));
    toggled.w.store.setBlendGate(false);
    for (int i = 0; i < 19; ++i) toggled.bench.update(0.016f, toggled.w.ecs);
    toggled.bench.update(0.016f, toggled.w.ecs);
    CHECK(toggled.bench.takeToggleEvent()); // the OPAQUE edit
    syncRig(toggled.w);
    CHECK(toggled.w.store.heldBlendMaterialCount() == 0u); // a removal is never held
    CHECK(toggled.w.store.blendedInstanceCount() == 0u);
    CHECK(sameMaterials(toggled.w.store, opaque.w.store));
    // Control: the same toggle synced with the gate OPEN at the toggle differs from state=opaque.
    Rig open("activation-toggle", 20u);
    syncRig(open.w);
    for (int i = 0; i < 20; ++i) open.bench.update(0.016f, open.w.ecs);
    syncRig(open.w);
    CHECK(open.w.store.blendedInstanceCount() == 1u);
    CHECK_FALSE(sameMaterials(open.w.store, opaque.w.store));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G10: source scans of the host hooks.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

bool engineHolds(const std::string& code) {
    return countOf(code, "beginF16BlendSync();store_->sync(*ecs_,*gpuScene_);") == 1 &&
           countOf(code, "store_->setBlendGate(options_.visibility&&options_.transparency);") == 1;
}

const std::vector<std::string>& readinessAssignments() {
    static const std::vector<std::string> assignments = {
        "r.pass=transparency_->passReady();",
        "r.lit=transparency_->litReadyFor(featureUnion,bits);",
        "r.kernels=mesh_->transparentKernelsReadyFor(bits);",
        "r.overflowFallback=overflowControl||!visibility_||visibility_->transparentOverflowReadyFor(bits);",
        "r.overflowReceivers=overflowControl||!shadows_||shadows_->transparentOverflowReadyFor(bits);",
        "r.overflowMaterials=overflowControl||!directLighting_||directLighting_->transparentOverflowReadyFor(bits);",
        "r.coverageSun=!shadows_||shadows_->coverageSunPrewarmed();",
        "r.coverageMap=!shadows_||(shadows_->coverageMapReady()&&shadows_->coverageMapPrewarmed());"};
    return assignments;
}

bool gateOpenHolds(const std::string& body) {
    return eachOnce(body, readinessAssignments()) &&
           endsWith(body, "returnblendGateOpen(transparency_!=nullptr,options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_BLEND_GATE_OFF,r);");
}

const std::vector<std::string>& frameOrder() {
    static const std::vector<std::string> order = {
        "noteF16BlendSync();",
        "constu64allocationsBefore=context_->memory().allocationCount();",
        "transparency_->setListBits(transparentListBits(list));",
        "transparency_->requestAll(false);if(transparentKernelsWanted(list))transparency_->requestLit(false,store_->featureUnion());",
        "if(list.heldBlendMaterials>0u)transparency_->prewarmLit(store_->featureUnion(),transparentGateBits(list));",
        "if(shadows_&&transparentKernelsWanted(list))shadows_->prewarmCoverageSun(false);",
        "if(shadows_&&transparentKernelsWanted(list))shadows_->prewarmCoverageMap(false);",
        "noteF16ActivationAllocations(allocationsBefore,true);",
        "facts.forcePresent=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_ALWAYS_PRESENT;",
        "transparency_->prepareFrame(facts,params);",
        "noteF16TransparencyFrame();"};
    return order;
}

const std::vector<std::string>& kernelPrewarmOrder() {
    static const std::vector<std::string> order = {"mesh_->retargetTransparentKernels(transparentListBits(facts),false);",
                                                   "if(facts.heldBlendMaterials>0u)mesh_->prewarmTransparentKernels(transparentGateBits(facts));"};
    return order;
}

const std::vector<std::string>& overflowOrder() {
    static const std::vector<std::string> order = {"if(wanted){",
                                                   "visibility_->requestTransparentOverflow(false,bits);",
                                                   "if(shadows_)shadows_->requestTransparentOverflow(false,bits);",
                                                   "if(directLighting_)directLighting_->requestTransparentOverflow(false,bits);",
                                                   "visibility_->prewarmTransparentOverflow(gate);",
                                                   "if(shadows_)shadows_->prewarmTransparentOverflow(gate);",
                                                   "if(directLighting_)directLighting_->prewarmTransparentOverflow(gate);"};
    return order;
}

const std::vector<std::string>& loadOrder() {
    static const std::vector<std::string> order = {
        "if(transparency_&&(transparentKernelsWanted(facts)||options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_ALWAYS_PRESENT))transparency_->requestAll(true);",
        "if(transparency_&&transparentKernelsWanted(facts))transparency_->requestLit(true,store_->featureUnion());",
        "if(shadows_&&transparentKernelsWanted(facts))shadows_->prewarmCoverageSun(true);",
        "if(shadows_&&transparentKernelsWanted(facts))shadows_->prewarmCoverageMap(true);"};
    return order;
}

constexpr const char* kOverflowBlock =
    "if(facts.heldBlendMaterials>0u){constu32gate=transparentGateBits(facts);visibility_->prewarmTransparentOverflow(gate);"
    "if(shadows_)shadows_->prewarmTransparentOverflow(gate);if(directLighting_)directLighting_->prewarmTransparentOverflow(gate);}";

const std::vector<std::string>& transparencyFrameNeedles() {
    static const std::vector<std::string> needles = {"if(version!=f16TransparencyVersion_&&measuring()&&!pendingSwitch_&&f16Activated_){frameFlags_|=FrameBenchSwitch;",
                                                     "if(version!=f16TransparencyVersion_&&f16Activated_)markF16ActivationFrame();"};
    return needles;
}

bool finishHolds(const std::string& body) {
    return inOrderOnce(body, {"flushF16ActivationFrame();", "blendGateLine(", "if(!imageblockProbe_)returntrue;"});
}

bool flushHolds(const std::string& body) {
    return inOrderOnce(body, {"constu64now=context_->memory().allocationCount()+TemporalWorker::totalGpuAllocations();",
                              "activationLine(f16ActivationFrame_,now-f16FrameAllocations_,f16ActivationMeasured_).c_str());", "f16FrameAllocations_=now;"});
}

// Whitespace-free code with the string literals removed (codeOf): the descriptor literal of the sun kernel is gone from these texts.
constexpr const char* kSunPrewarm =
    "if(!impl_->sunConsumer)return;if(impl_->sunGlass==pipe::INVALID_PIPELINE)impl_->sunGlass=impl_->pipelines.request(lighting::kernel(,true),loading);"
    "if(loading)impl_->pipelines.waitReady(impl_->sunGlass);";
constexpr const char* kSunPrewarmed =
    "return!impl_->sunConsumer||(impl_->sunGlass!=pipe::INVALID_PIPELINE&&impl_->pipelines.isFinal(impl_->sunGlass));";
constexpr const char* kMapPrewarm =
    "if(impl_->settings.mode!=ShadowTechnique::Cascaded)return;impl_->requestTransmitPipelines(loading);"
    "if(loading){impl_->pipelines.waitReady(impl_->transmitIndexed);impl_->pipelines.waitReady(impl_->transmitMesh);}";
constexpr const char* kMapPrewarmed =
    "returnimpl_->settings.mode!=ShadowTechnique::Cascaded||(impl_->transmitRequested&&impl_->pipelines.isFinal(impl_->transmitIndexed)&&"
    "impl_->pipelines.isFinal(impl_->transmitMesh));";

bool shadowSunHolds(const std::string& code, const std::string& raw) {
    return bodyAfter(code, "voidShadowPasses::prewarmCoverageSun(boolloading){") == kSunPrewarm &&
           bodyAfter(code, "boolShadowPasses::coverageSunPrewarmed()const{") == kSunPrewarmed &&
           countOf(code, "pipe::PipelineHandlesunGlass=pipe::INVALID_PIPELINE;") == 1 &&
           countOf(code, "coverageSun=!blendedCastersRequested(effective,blended,held)||sunServed!=kernels[Sun];") == 1 &&
           countOf(raw, "lighting::kernel(\"shadow_sun_rt\",true)") == 2;
}

bool shadowMapHolds(const std::string& code) {
    return bodyAfter(code, "voidShadowPasses::prewarmCoverageMap(boolloading){") == kMapPrewarm &&
           bodyAfter(code, "boolShadowPasses::coverageMapPrewarmed()const{") == kMapPrewarmed &&
           eachOnce(code, {"voidrequestTransmitPipelines(boolloading=false){", "transmitIndexed=pipelines.request(d,loading);",
                           "transmitMesh=pipelines.request(d,loading);", "if(coverageRequested)requestTransmitPipelines();",
                           "if(wantTransmissive){requestTransmitPipelines();"}) &&
           countOf(code, "transmitIndexed=pipelines.request(d);") == 0;
}

bool litHolds(const std::string& code) {
    const std::string ready   = bodyAfter(code, "boolTransparencyPasses::litReadyFor(u32featureUnion,u32listBits)const{");
    const std::string prewarm = bodyAfter(code, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){");
    return inOrderOnce(ready, {"if(burst_){", "if(burst==pipe::INVALID_PIPELINE||!pipelines_.isFinal(burst)||pipelines_.render(burst)==nullptr)returnfalse;",
                               "for(constLitPipelines&known:lit_)"}) &&
           countOf(prewarm, "burstPrewarm_=pipelines_.request(transparencyBurstMeshDesc(listBits));") == 1;
}

bool litPrewarmPure(const std::string& code) {
    const std::string prewarm = bodyAfter(code, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){");
    return !prewarm.empty() && countOf(prewarm, "litMask_=") == 0 && countOf(prewarm, "listBits_=") == 0;
}

bool meshHolds(const std::string& code) {
    const std::string prewarm = bodyAfter(code, "voidMeshRenderer::prewarmTransparentKernels(u32listBits){");
    const std::string ready   = bodyAfter(code, "boolMeshRenderer::transparentKernelsReadyFor(u32listBits)const{");
    return countOf(prewarm, "pipelines_.request(transparentCandidateKernelDesc(names[i],listBits))") == 1 && !assignsIdentifier(prewarm, "kTCand") &&
           !assignsIdentifier(prewarm, "kTOrder") && !assignsIdentifier(prewarm, "tKernelBits_") &&
           startsWith(ready, "if(listBits==tKernelBits_)returntransparentKernelsReady();") && countOf(code, "ready()&&scene_.kernelsReady()") == 1;
}

} // namespace

TEST_CASE("F16 22 G10: the host hooks, the shadow prewarms, the owners and the frame flag are in place") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string lane   = codeOf("src/app/engine_f16_oit.cpp");
    // (a) the engine: the call before the sync, the load line.
    CHECK(engineHolds(engine));
    CHECK_FALSE(engineHolds(damage(engine, "beginF16BlendSync();store_->sync(*ecs_,*gpuScene_);", "store_->sync(*ecs_,*gpuScene_);beginF16BlendSync();")));
    // (b) the readiness composition.
    const std::string gateBody = bodyAfter(lane, "boolEngine::f16BlendGateOpen()const{");
    CHECK(gateOpenHolds(gateBody));
    CHECK_FALSE(gateOpenHolds(damage(gateBody, "r.coverageSun=!shadows_||shadows_->coverageSunPrewarmed();", "")));
    CHECK_FALSE(gateOpenHolds(damage(gateBody, "coverageSunPrewarmed()", "coverageSunReady()")));
    CHECK_FALSE(gateOpenHolds(damage(gateBody, "&&shadows_->coverageMapPrewarmed()", "")));
    // (c) prepareF16Transparency.
    const std::string frameBody = bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight){");
    CHECK(inOrderOnce(frameBody, frameOrder()));
    const std::string movedFrame = damage(damage(frameBody, "noteF16TransparencyFrame();", ""), "transparency_->prepareFrame(facts,params);",
                                          "noteF16TransparencyFrame();transparency_->prepareFrame(facts,params);");
    CHECK_FALSE(inOrderOnce(movedFrame, frameOrder()));
    // (d) prepareF16TransparentList.
    const std::string listBody = bodyAfter(lane, "boolEngine::prepareF16TransparentList(){");
    CHECK(inOrderOnce(listBody, kernelPrewarmOrder()));
    CHECK_FALSE(inOrderOnce(damage(listBody, kernelPrewarmOrder()[1], ""), kernelPrewarmOrder()));
    // (e) prepareF16OverflowSkip.
    const std::string overflowBody = bodyAfter(lane, "voidEngine::prepareF16OverflowSkip(){");
    CHECK(inOrderOnce(overflowBody, overflowOrder()));
    std::string movedHead = kOverflowBlock;
    movedHead += "if(wanted){";
    const std::string movedOverflow = damage(damage(overflowBody, kOverflowBlock, ""), "if(wanted){", movedHead);
    CHECK_FALSE(inOrderOnce(movedOverflow, overflowOrder()));
    // (f) loadF16TransparentList.
    const std::string loadBody = bodyAfter(lane, "voidEngine::loadF16TransparentList(){");
    CHECK(inOrderOnce(loadBody, loadOrder()));
    CHECK_FALSE(inOrderOnce(damage(loadBody, loadOrder()[1],
                                   "if(transparency_&&(transparentKernelsWanted(facts)||options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_ALWAYS_PRESENT))transparency_->requestLit(true,store_->featureUnion());"),
                            loadOrder()));
    CHECK_FALSE(inOrderOnce(damage(loadBody, "prewarmCoverageSun(true)", "prewarmCoverageSun(false)"), loadOrder()));
    CHECK_FALSE(inOrderOnce(damage(loadBody, "prewarmCoverageMap(true)", "prewarmCoverageMap(false)"), loadOrder()));
    // (g) noteF16TransparencyFrame.
    const std::string transparencyFrame = bodyAfter(lane, "voidEngine::noteF16TransparencyFrame(){");
    CHECK(inOrderOnce(transparencyFrame, transparencyFrameNeedles()));
    CHECK_FALSE(inOrderOnce(damage(transparencyFrame, "&&!pendingSwitch_&&f16Activated_", "&&f16Activated_"), transparencyFrameNeedles()));
    CHECK_FALSE(inOrderOnce(damage(transparencyFrame, "&&!pendingSwitch_&&f16Activated_", "&&!pendingSwitch_"), transparencyFrameNeedles())); // A2
    CHECK_FALSE(inOrderOnce(damage(transparencyFrame, "if(version!=f16TransparencyVersion_&&f16Activated_)markF16ActivationFrame();",
                                   "if(version!=f16TransparencyVersion_)markF16ActivationFrame();"),
                            transparencyFrameNeedles()));
    // (h) noteF16BlendSync.
    const std::string syncBody = bodyAfter(lane, "voidEngine::noteF16BlendSync(){");
    const std::vector<std::string> syncNeedles = {"transparency_->noteHeldFrame(held>0u);", "if(held>0u){frameFlags_|=FrameHeldBlend;markF16ActivationFrame();}"};
    CHECK(inOrderOnce(syncBody, syncNeedles));
    CHECK_FALSE(inOrderOnce(damage(syncBody, "FrameHeldBlend;markF16ActivationFrame();", "FrameHeldBlend;"), syncNeedles));
    // (i) finishF16Oit: the flush, then the line, both before the probe's early return.
    const std::string finishBody = bodyAfter(lane, "boolEngine::finishF16Oit(){");
    CHECK(finishHolds(finishBody));
    CHECK_FALSE(finishHolds(damage(damage(finishBody, "flushF16ActivationFrame();", ""), "if(!imageblockProbe_)returntrue;",
                                   "flushF16ActivationFrame();if(!imageblockProbe_)returntrue;")));
    // (o) the allocation lines.
    const std::string beginBody = bodyAfter(lane, "voidEngine::beginF16BlendSync(){");
    CHECK(startsWith(beginBody, "flushF16ActivationFrame();f16GateOpen_=f16BlendGateOpen();"));
    CHECK_FALSE(startsWith(damage(damage(beginBody, "flushF16ActivationFrame();", ""), "store_->setBlendGate(f16GateOpen_);",
                                  "store_->setBlendGate(f16GateOpen_);flushF16ActivationFrame();"),
                           "flushF16ActivationFrame();f16GateOpen_=f16BlendGateOpen();"));
    const std::string flushBody = bodyAfter(lane, "voidEngine::flushF16ActivationFrame(){");
    CHECK(flushHolds(flushBody));
    CHECK_FALSE(flushHolds(damage(flushBody, "+TemporalWorker::totalGpuAllocations()", "")));
    const std::string allocationsBody = bodyAfter(lane, "voidEngine::noteF16ActivationAllocations(u64before,boolstructureChange){");
    CHECK(countOf(allocationsBody, "markF16ActivationFrame();") == 1);
    CHECK(countOf(allocationsBody, "activationLine(") == 0);
    CHECK(countOf(lane, "activationLine(") == 1);
    // (p) the full-payload sun kernel and (p') the coverage map.
    const std::string shadowCode = codeOf("src/platform/metal/shadow_passes.cpp");
    const std::string shadowRaw  = noWs(repoText("src/platform/metal/shadow_passes.cpp"));
    CHECK(shadowSunHolds(shadowCode, shadowRaw));
    CHECK_FALSE(shadowSunHolds(damage(shadowCode, "if(loading)impl_->pipelines.waitReady(impl_->sunGlass);", ""), shadowRaw));
    CHECK(shadowMapHolds(shadowCode));
    CHECK_FALSE(shadowMapHolds(damage(shadowCode, "if(loading){impl_->pipelines.waitReady(impl_->transmitIndexed);impl_->pipelines.waitReady(impl_->transmitMesh);}", "")));
    CHECK_FALSE(shadowMapHolds(damage(shadowCode, "transmitIndexed=pipelines.request(d,loading);", "transmitIndexed=pipelines.request(d);")));
    // (q), (k): the lit pair's readiness and prewarm.
    const std::string litCode = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    CHECK(litHolds(litCode));
    CHECK_FALSE(litHolds(removeBlock(litCode, "if(burst_){")));
    CHECK(litPrewarmPure(litCode));
    CHECK_FALSE(litPrewarmPure(damage(litCode, "burstPrewarmBits_=listBits;", "listBits_=listBits;burstPrewarmBits_=listBits;")));
    // (j) the kernels.
    const std::string meshCode = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    CHECK(meshHolds(meshCode));
    CHECK_FALSE(meshHolds(damage(meshCode, "tPrewarmBits_=listBits;", "kTCandCount_=tPrewarm_[0];tPrewarmBits_=listBits;")));
    // (l) the six owner wrappers.
    const std::string visibility = codeOf("src/platform/metal/visibility_renderer.cpp");
    const std::string shadows    = shadowCode;
    const std::string lighting   = codeOf("src/platform/metal/direct_lighting_passes.cpp");
    const std::string visibilityPrewarm = "OverflowSkipCacheAdapteradapter(pipelines_);overflowSkip_.prewarm(adapter,listBits);";
    const std::string visibilityReady   = "constOverflowSkipCacheAdapteradapter(pipelines_);returnoverflowSkip_.readyFor(adapter,listBits);";
    const std::string shadowsPrewarm    = "OverflowSkipCacheAdapteradapter(impl_->pipelines);impl_->overflowSkip.prewarm(adapter,listBits);";
    const std::string shadowsReady      = "constOverflowSkipCacheAdapteradapter(impl_->pipelines);returnimpl_->overflowSkip.readyFor(adapter,listBits);";
    const std::string lightingPrewarm   = "OverflowSkipCacheAdapteradapter(impl_->p);impl_->overflowSkip.prewarm(adapter,listBits);";
    const std::string lightingReady     = "constOverflowSkipCacheAdapteradapter(impl_->p);returnimpl_->overflowSkip.readyFor(adapter,listBits);";
    CHECK(bodyAfter(visibility, "voidVisibilityRenderer::prewarmTransparentOverflow(u32listBits){") == visibilityPrewarm);
    CHECK(bodyAfter(visibility, "boolVisibilityRenderer::transparentOverflowReadyFor(u32listBits)const{") == visibilityReady);
    CHECK(bodyAfter(shadows, "voidShadowPasses::prewarmTransparentOverflow(u32listBits){") == shadowsPrewarm);
    CHECK(bodyAfter(shadows, "boolShadowPasses::transparentOverflowReadyFor(u32listBits)const{") == shadowsReady);
    CHECK(bodyAfter(lighting, "voidDirectLightingPasses::prewarmTransparentOverflow(u32listBits){") == lightingPrewarm);
    CHECK(bodyAfter(lighting, "boolDirectLightingPasses::transparentOverflowReadyFor(u32listBits)const{") == lightingReady);
    CHECK_FALSE(bodyAfter(damage(visibility, ".prewarm(adapter,listBits);", ".request(adapter,listBits);"),
                          "voidVisibilityRenderer::prewarmTransparentOverflow(u32listBits){") == visibilityPrewarm);
    // (m) the frame flag.
    CHECK(countOf(codeOf("src/diagnostics/frame_trace.h"), "FrameHeldBlend=1u<<5,") == 1);
    CHECK(countOf(codeOf("src/diagnostics/frame_trace.cpp"), "constexpru32kNonSteadyFlags=FrameBenchSwitch|FrameResize|FrameGraphCompile;") == 1);
    CHECK(FrameHeldBlend == 32u);
    // (n) no shader includes the new header (the canary names a header five shaders include).
    CHECK(shaderIncluders({"blend_gate.h"}).empty());
    CHECK_FALSE(shaderIncluders({"transparent_candidates.h"}).empty());
}
