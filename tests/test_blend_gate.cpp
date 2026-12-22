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
#include "renderer/feature_serve.h" // F16.46 (WP UNION) review round 3 (LIT): unionPipelineReady
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_kernel_sets.h"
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
    BlendGateCounters c; // F16 R7 residual review 7: held before/after, applied before/after
    c.sync(0, 1, 0, 0);
    c.sync(1, 1, 0, 0);
    CHECK(c.applies == 0u);
    c.sync(1, 0, 0, 1);
    CHECK(c.applies == 1u);
    c.sync(0, 0, 1, 1);
    CHECK(c.applies == 1u);
    c.sync(2, 1, 1, 2);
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
    // F16 R7 residual review 1: a held BLEND edit that adds a routed form (glass: TRANSMISSION, routed under routeAll) keeps its whole
    // previous form -- at this first build the stripped base -- so the glass is pending, not routed, while held; the gate bits are the
    // routed value the apply will draw with.
    CHECK(second.pendingRasterTransportInstances() == 2u);
    CHECK(second.rasterTransportInstances() == 0u);
    const TransparentListFacts secondFacts = transparentListFacts(true, true, second);
    CHECK(transparentGateBits(secondFacts) == 7u);
    CHECK(transparentListBits(secondFacts) == 1u);
    second.setBlendGate(true);
    second.sync(w.ecs, w.scene);
    CHECK(second.heldBlendMaterialCount() == 0u);
    CHECK(second.rasterTransportInstances() == 2u);
    CHECK(transparentListBits(transparentListFacts(true, true, second)) == 7u);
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
// F16.46 (WP EXCL review): activation-toggle's flips wait for a held BLEND edit (testbench/toggle_schedule.h).
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

// The updates (1-based) at which the schedule fires over `updates` calls, `held(u)` the hold handed over before update u.
template <typename Held>
std::vector<u32> firingUpdates(ActivationToggleSchedule& schedule, u32 updates, Held held) {
    std::vector<u32> fired;
    for (u32 u = 1; u <= updates; ++u)
        if (schedule.update(held(u))) fired.push_back(u);
    return fired;
}

} // namespace

TEST_CASE("F16.46 activation-toggle schedule: fast edits keep the N grid, a held edit defers the next flip, the wait is bounded") {
    // Fast compiles: never held, or held a few updates after each BLEND flip (the odd ones) -- exactly the old `++updates_ % N` grid.
    ActivationToggleSchedule never(150);
    CHECK(firingUpdates(never, 720, [](u32) { return false; }) == std::vector<u32>{150, 300, 450, 600});
    ActivationToggleSchedule shortHold(150);
    CHECK(firingUpdates(shortHold, 720, [](u32 u) { return (u > 150 && u <= 153) || (u > 450 && u <= 452); }) ==
          std::vector<u32>{150, 300, 450, 600});
    u32 waited = 7;
    CHECK_FALSE(shortHold.pending(waited));
    CHECK(waited == 0u);
    CHECK(shortHold.takeTimeout() == 0u);
    // A slow first activation (held after the flip at 150 until the sync of update 385): the OPAQUE flip due at 300 fires at 386, the
    // first update after the apply; the later flips keep their grid frames.
    ActivationToggleSchedule slow(150);
    CHECK(firingUpdates(slow, 720, [](u32 u) { return u > 150 && u <= 385; }) == std::vector<u32>{150, 386, 450, 600});
    CHECK(slow.takeTimeout() == 0u);
    CHECK_FALSE(slow.pending(waited));
    // Held past the next due flip too: the overdue flips fire in order on consecutive updates, none is dropped (the pane's parity).
    ActivationToggleSchedule overdue(150);
    CHECK(firingUpdates(overdue, 720, [](u32 u) { return u > 150 && u <= 470; }) == std::vector<u32>{150, 471, 472, 600});
    // The bound: after `bound` waited updates the flip fires anyway and the timeout is reported once.
    ActivationToggleSchedule bounded(150, 10);
    CHECK(firingUpdates(bounded, 320, [](u32 u) { return u > 150; }) == std::vector<u32>{150, 310});
    CHECK(bounded.takeTimeout() == 10u);
    CHECK(bounded.takeTimeout() == 0u);
    // A flip still due when the run ends: pending, with the updates it waited (the run's schedule was cut).
    ActivationToggleSchedule cut(150);
    CHECK(firingUpdates(cut, 400, [](u32 u) { return u > 150; }) == std::vector<u32>{150});
    CHECK(cut.pending(waited));
    CHECK(waited == 101u); // due at update 300, held through 400
    CHECK(cut.takeTimeout() == 0u);
    // Inert without a period.
    ActivationToggleSchedule inert(0);
    CHECK(firingUpdates(inert, 400, [](u32) { return true; }).empty());
    CHECK_FALSE(inert.pending(waited));
    // Negative control of the grid check: a flip moved by one update is told apart.
    ActivationToggleSchedule moved(150);
    CHECK(firingUpdates(moved, 720, [](u32 u) { return u > 150 && u <= 300; }) != std::vector<u32>{150, 300, 450, 600});
}

TEST_CASE("F16.46 activation-toggle bench: the OPAQUE flip waits for the held BLEND edit of a real store, the other rigs ignore the hold") {
    Rig toggled("activation-toggle", 20u);
    syncRig(toggled.w); // the build: the gate is open
    toggled.w.store.setBlendGate(false);
    u64 frame = 0; // the produced frame index Engine::frame passes (not read by activation-toggle)
    auto step = [&](Rig& rig) {
        rig.bench.observeBlendGate(frame++, rig.w.store.heldBlendMaterialCount()); // as Engine::frame hands it over
        rig.bench.update(0.016f, rig.w.ecs);
        const bool event = rig.bench.takeToggleEvent();
        syncRig(rig.w);
        return event;
    };
    std::vector<u32> flips;
    for (u32 u = 1; u <= 60; ++u) {
        if (u == 45) toggled.w.store.setBlendGate(true); // the pipelines become final: the sync of update 45 applies the held edit
        if (step(toggled)) flips.push_back(u);
    }
    CHECK(flips == std::vector<u32>{20, 46, 60}); // the OPAQUE flip due at 40 waits for the apply at 45; the third keeps its frame
    CHECK(toggled.w.store.blendedInstanceCount() == 1u);
    CHECK(toggled.bench.takeToggleTimeout() == 0u);
    u32 waited = 0;
    CHECK_FALSE(toggled.bench.pendingToggle(waited));
    // The same run with the gate open throughout (fast compiles): the grid 20, 40, 60.
    Rig fast("activation-toggle", 20u);
    syncRig(fast.w);
    std::vector<u32> fastFlips;
    for (u32 u = 1; u <= 60; ++u)
        if (step(fast)) fastFlips.push_back(u);
    CHECK(fastFlips == std::vector<u32>{20, 40, 60});
    // A gate that never opens: the OPAQUE flip is still due at the end (the engine prints ACTIVATION RIG TIMEOUT ... (the run ended)).
    Rig stuck("activation-toggle", 20u);
    syncRig(stuck.w);
    stuck.w.store.setBlendGate(false);
    for (u32 u = 1; u <= 50; ++u) step(stuck);
    CHECK(stuck.bench.pendingToggle(waited));
    CHECK(waited == 11u); // due at 40, held through 50
    // The base TestBench (every other bench) ignores the hold and never reports a pending flip.
    struct Plain final : TestBench {
        void setup(ECS&, GpuScene&, TextureManager&) override {}
        void update(float, ECS&) override {}
        void teardown(ECS&, GpuScene&) override {}
        [[nodiscard]] const char* getName() const override { return "plain"; }
        [[nodiscard]] CameraSetup getDefaultCamera() const override { return {}; }
    } plain;
    plain.observeBlendGate(1u, 1u);
    CHECK(plain.takeToggleTimeout() == 0u);
    CHECK_FALSE(plain.pendingToggle(waited));
}

TEST_CASE("F16.46 activation-toggle host: the hold before the update, the timeout after it, the end-of-run check before the gate line") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string lane   = codeOf("src/app/engine_f16_oit.cpp");
    // Merge of R7 residual into phase/f16: the observed count is every held delta (SceneStore::heldEditCount: BLEND edits, routed edits,
    // placements), the engine's one held count.
    const std::vector<std::string> update = {"activeBench_->observeBlendGate(presentedFrames_,store_?store_->heldEditCount():0u);"
                                             "activeBench_->update(dt,*ecs_);"
                                             "noteF16ToggleTimeout(activeBench_->takeToggleTimeout());"};
    const std::vector<std::string> finish = {"if(!finishF16ActivationToggle())exitCode_=1;if(!finishF16Oit())exitCode_=1;"};
    CHECK(inOrderOnce(engine, update));
    CHECK(inOrderOnce(engine, finish));
    CHECK_FALSE(inOrderOnce(damage(engine, "activeBench_->observeBlendGate(presentedFrames_,store_?store_->heldEditCount():0u);", ""),
                            update));
    CHECK_FALSE(inOrderOnce(damage(engine, "noteF16ToggleTimeout(activeBench_->takeToggleTimeout());", ""), update));
    CHECK_FALSE(inOrderOnce(damage(engine, "if(!finishF16ActivationToggle())exitCode_=1;", ""), finish));
    const std::string timeout = bodyAfter(lane, "voidEngine::noteF16ToggleTimeout(u32waited){");
    CHECK(inOrderOnce(timeout, {"if(waited==0u)return;", "std::printf(", "exitCode_=1;"}));
    CHECK_FALSE(inOrderOnce(damage(timeout, "exitCode_=1;", ""), {"if(waited==0u)return;", "std::printf(", "exitCode_=1;"}));
    const std::string end = bodyAfter(lane, "boolEngine::finishF16ActivationToggle(){");
    CHECK(inOrderOnce(end, {"if(!activeBench_||!activeBench_->pendingToggle(waited))returntrue;", "std::printf(", "returnfalse;"}));
    CHECK_FALSE(inOrderOnce(damage(end, "returnfalse;", "returntrue;"),
                            {"if(!activeBench_||!activeBench_->pendingToggle(waited))returntrue;", "std::printf(", "returnfalse;"}));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// G10: source scans of the host hooks.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

bool engineHolds(const std::string& code) {
    return countOf(code, "beginF16BlendSync();store_->sync(*ecs_,*gpuScene_);") == 1 &&
           countOf(code, "store_->setBlendGate(options_.visibility&&options_.transparency);") == 1;
}

// Engine::f16BlendGateOpen hands the composition the gate bits and the target union as both unions.
bool gateOpenHolds(const std::string& body) {
    return eachOnce(body, {"in.gateBits=transparentGateBits(facts);",
                           "in.targetUnion=transparentTargetUnion(facts,store_->pipelineFeatureUnion());in.currentUnion=in.targetUnion;",
                           "in.blendForms=transparentGateNeedsBlendForms(facts);", "r=composeBlendGate(in).readiness;"}) &&
           // And the union-keyed owners' term of the union it covers (f16UnionCover_).
           endsWith(body, "returnblendGateOpenForUnion(transparency_!=nullptr,options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_BLEND_GATE_OFF,r,"
                          "f16UnionCover_);");
}

// The one list of owners both gates wait for.
bool composeHolds(const std::string& body) {
    return eachOnce(body, {"returncomposeRoutedGate(in,[&](RoutedGateTermterm,u32featureUnion,u32listBits){",
                           "in.overflowControl=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;",
                           "in.noFullTwins=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_NO_FULL_TWINS;",
                           "in.pass=transparency_->passGateReady();", // final, failed or usable (the frame: passReady)
                           "in.coverageSun=!shadows_||shadows_->coverageSunPrewarmed();",
                           "in.coverageMap=!shadows_||(shadows_->coverageMapReady()&&shadows_->coverageMapPrewarmed());",
                           "caseRoutedGateTerm::Lit:returntransparency_->litReadyFor(featureUnion,listBits);",
                           "caseRoutedGateTerm::Kernels:returnmesh_->transparentKernelsReadyFor(listBits);",
                           "caseRoutedGateTerm::OverflowFallback:return!visibility_||visibility_->transparentOverflowReadyFor(listBits);",
                           "caseRoutedGateTerm::OverflowReceivers:return!shadows_||shadows_->transparentOverflowReadyFor(listBits);",
                           "caseRoutedGateTerm::OverflowMaterials:return!directLighting_||directLighting_->transparentOverflowReadyFor(listBits);"});
}

const std::vector<std::string>& frameOrder() {
    static const std::vector<std::string> order = {
        "noteF16BlendSync();",
        "constu64allocationsBefore=context_->memory().allocationCount();",
        "transparency_->setListBits(transparentListBits(list));",
        "transparency_->requestAll(false);if(transparentKernelsWanted(list))transparency_->requestLit(false,store_->pipelineFeatureUnion());",
        "if(transparentHeldEdits(list)>0u)transparency_->prewarmLit(targetUnion,transparentGateBits(list));", // F16 R7 residual: any held delta, the target union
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
                                                   "if(transparentHeldEdits(facts)>0u)mesh_->prewarmTransparentKernels(transparentGateBits(facts));"}; // F16 R7 residual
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
        "if(transparency_&&transparentKernelsWanted(facts))transparency_->requestLit(true,store_->pipelineFeatureUnion());",
        "if(shadows_&&transparentKernelsWanted(facts))shadows_->prewarmCoverageSun(true);",
        "if(shadows_&&transparentKernelsWanted(facts))shadows_->prewarmCoverageMap(true);"};
    return order;
}

constexpr const char* kOverflowBlock =
    "if(transparentHeldEdits(facts)>0u){constu32gate=transparentGateBits(facts);visibility_->prewarmTransparentOverflow(gate);" // F16 R7 residual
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
    "return!impl_->sunConsumer||impl_->pipelines.gateReady(impl_->sunGlass);"; // review round 3 (LIT): final, failed or usable
constexpr const char* kMapPrewarm =
    "if(impl_->settings.mode!=ShadowTechnique::Cascaded)return;impl_->requestTransmitPipelines(loading);"
    "if(loading){impl_->pipelines.waitReady(impl_->transmitIndexed);impl_->pipelines.waitReady(impl_->transmitMesh);}";
constexpr const char* kMapPrewarmed =
    "returnimpl_->settings.mode!=ShadowTechnique::Cascaded||(impl_->transmitRequested&&impl_->pipelines.gateReady(impl_->transmitIndexed)&&"
    "impl_->pipelines.gateReady(impl_->transmitMesh));"; // review round 3 (LIT)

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
    // F16.46 (WP UNION) review round 3 (LIT): the burst and the pair read PipelineCache::gateReady (final, failed or usable under fallbackOnly).
    return inOrderOnce(ready, {"if(burst_){", "if(!pipelines_.gateReady(burst))returnfalse;", "for(constLitPipelines&known:lit_)",
                               "returnpipelines_.gateReady(known.mesh)&&pipelines_.gateReady(known.indexed);"}) &&
           countOf(ready, "isFinal") == 0 &&
           countOf(prewarm, "burstPrewarm_=pipelines_.request(transparencyBurstMeshDesc(listBits));") == 1;
}

bool litPrewarmPure(const std::string& code) {
    const std::string prewarm = bodyAfter(code, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){");
    return !prewarm.empty() && countOf(prewarm, "litMask_=") == 0 && countOf(prewarm, "listBits_=") == 0;
}

// F16 ticket 22c: the current bits' set and every set this run requested, read alike.  F16.46 (WP UNION) review round 3 (LIT): the current
// set is the six members (ticket 22's transparentKernelsReady stays the frame's final-only rule), each read by PipelineCache::gateReady.
// Review round 4 (R4-4): the current set is transparentKernelSet(), the frame's own list (the single-source test below).
constexpr const char* kKernelsReadyHead =
    "constTransparentKernelSets::Setcurrent=transparentKernelSet();"
    "constTransparentKernelSets::Set*set=listBits==tKernelBits_?&current:tKnown_.find(listBits);";

bool meshHolds(const std::string& code) {
    const std::string prewarm = bodyAfter(code, "voidMeshRenderer::prewarmTransparentKernels(u32listBits){");
    const std::string ready   = bodyAfter(code, "boolMeshRenderer::transparentKernelsReadyFor(u32listBits)const{");
    return countOf(prewarm, "pipelines_.request(transparentCandidateKernelDesc(names[i],listBits))") == 1 && !assignsIdentifier(prewarm, "kTCand") &&
           !assignsIdentifier(prewarm, "kTOrder") && !assignsIdentifier(prewarm, "tKernelBits_") &&
           startsWith(ready, kKernelsReadyHead) && countOf(code, "ready()&&scene_.kernelsReady()") == 1;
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
    CHECK_FALSE(gateOpenHolds(damage(gateBody, "in.currentUnion=in.targetUnion;", "")));
    const std::string composeBody = bodyAfter(lane, "RoutedGateCompositionEngine::composeBlendGate(RoutedGateInputsin)const{");
    CHECK(composeHolds(composeBody));
    CHECK_FALSE(composeHolds(damage(composeBody, "in.coverageSun=!shadows_||shadows_->coverageSunPrewarmed();", "")));
    CHECK_FALSE(composeHolds(damage(composeBody, "coverageSunPrewarmed()", "coverageSunReady()")));
    CHECK_FALSE(composeHolds(damage(composeBody, "&&shadows_->coverageMapPrewarmed()", "")));
    CHECK_FALSE(composeHolds(damage(composeBody, "u32featureUnion,u32listBits", "u32listBits,u32featureUnion")));
    // (c) prepareF16Transparency.
    const std::string frameBody = bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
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
                                   "if(transparency_&&(transparentKernelsWanted(facts)||options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_ALWAYS_PRESENT))transparency_->requestLit(true,store_->pipelineFeatureUnion());"),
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
    // Rule O7 (WP EXCL decision 5): a presence change on a bench toggle frame of a run not yet activated is listed (pending mark, the
    // frame, measured) without marking the run activated; canaries: the toggle condition dropped, the run marked activated.
    const std::vector<std::string> toggleNeedles = {
        "if(version!=f16TransparencyVersion_&&f16Activated_)markF16ActivationFrame();elseif(version!=f16TransparencyVersion_&&"
        "f16ToggleThisFrame_&&!f16ActivationPending_){f16ActivationPending_=true;f16ActivationFrame_=presentedFrames_;"
        "f16ActivationMeasured_=measuring();}"};
    CHECK(inOrderOnce(transparencyFrame, toggleNeedles));
    CHECK_FALSE(inOrderOnce(damage(transparencyFrame, "&&f16ToggleThisFrame_&&", "&&"), toggleNeedles));
    CHECK_FALSE(inOrderOnce(damage(transparencyFrame, "{f16ActivationPending_=true;", "{f16Activated_=true;f16ActivationPending_=true;"),
                            toggleNeedles));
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
    // F16.46 (WP UNION): the owners' term first (both halves read it).
    CHECK(startsWith(beginBody, "flushF16ActivationFrame();f16UnionCover_=f16UnionCover();f16GateOpen_=f16BlendGateOpen();"));
    CHECK_FALSE(startsWith(damage(damage(beginBody, "flushF16ActivationFrame();", ""), "store_->setBlendGate(f16GateOpen_,f16BlendGateUnion());",
                                  "store_->setBlendGate(f16GateOpen_,f16BlendGateUnion());flushF16ActivationFrame();"),
                           "flushF16ActivationFrame();f16UnionCover_=f16UnionCover();f16GateOpen_=f16BlendGateOpen();"));
    CHECK_FALSE(startsWith(damage(beginBody, "f16UnionCover_=f16UnionCover();", ""),
                           "flushF16ActivationFrame();f16UnionCover_=f16UnionCover();f16GateOpen_=f16BlendGateOpen();"));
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
    const std::string lighting   = codeOf("src/platform/metal/direct_lighting_passes.cpp");
    const std::string visibilityPrewarm = "OverflowSkipCacheAdapteradapter(pipelines_);overflowSkip_.prewarm(adapter,listBits);";
    const std::string visibilityReady   = "constOverflowSkipCacheAdapteradapter(pipelines_);returnoverflowSkip_.readyFor(adapter,listBits);";
    const std::string shadowsPrewarm    = "OverflowSkipCacheAdapteradapter(impl_->pipelines);impl_->overflowSkip.prewarm(adapter,listBits);";
    const std::string shadowsReady      = "constOverflowSkipCacheAdapteradapter(impl_->pipelines);returnimpl_->overflowSkip.readyFor(adapter,listBits);";
    const std::string lightingPrewarm   = "OverflowSkipCacheAdapteradapter(impl_->p);impl_->overflowSkip.prewarm(adapter,listBits);";
    const std::string lightingReady     = "constOverflowSkipCacheAdapteradapter(impl_->p);returnimpl_->overflowSkip.readyFor(adapter,listBits);";
    CHECK(bodyAfter(visibility, "voidVisibilityRenderer::prewarmTransparentOverflow(u32listBits){") == visibilityPrewarm);
    CHECK(bodyAfter(visibility, "boolVisibilityRenderer::transparentOverflowReadyFor(u32listBits)const{") == visibilityReady);
    CHECK(bodyAfter(shadowCode, "voidShadowPasses::prewarmTransparentOverflow(u32listBits){") == shadowsPrewarm);
    CHECK(bodyAfter(shadowCode, "boolShadowPasses::transparentOverflowReadyFor(u32listBits)const{") == shadowsReady);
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

// =================================================================================================================================
// F16 ticket 22c: the three defects of ticket 22's correctness review -- a later BLEND flip of a routed material held one frame (C0,
// C1, C4), the gate closed on a declared scene's first frame (C2), the apply of a sync whose drawable is not acquired not counted (C3).
// Every expected value is typed from the brief (.scratch/f16/briefs/22c.md); none is produced by the code under test.  No GPU.
// =================================================================================================================================

namespace {

constexpr std::array<const char*, 6> kKernelNames22c{KERNEL_MESHLET_TCAND_COUNT,    KERNEL_MESHLET_TCAND_SCAN,
                                                     KERNEL_MESHLET_TCAND_WRITE,    KERNEL_TRANSPARENT_ORDER_SORT,
                                                     KERNEL_TRANSPARENT_ORDER_PREFIX, KERNEL_TRANSPARENT_ORDER_WRITE};

// A test-local twin of MeshRenderer's list-kernel bookkeeping (src/platform/metal/mesh_renderer_transparent.cpp: the first request of
// requestTransparentKernels, retargetTransparentKernels, prewarmTransparentKernels, transparentKernelsReadyFor; C4 pins the same
// statements in the source) over the fake cache, with the real TransparentKernelSets.
struct KernelBook {
    FakeCache&                 cache;
    bool                       requested  = false;
    u32                        kernelBits = TRANSPARENCY_BLEND;
    TransparentKernelSets::Set current{};
    u32                        prewarmBits = 0;
    TransparentKernelSets::Set prewarm{};
    TransparentKernelSets      known;

    explicit KernelBook(FakeCache& c) : cache(c) {}

    TransparentKernelSets::Set requestSet(u32 bits) {
        TransparentKernelSets::Set s{};
        for (size_t i = 0; i < s.size(); ++i) s[i] = cache.request(transparentCandidateKernelDesc(kKernelNames22c[i], bits));
        return s;
    }
    void request() { // requestTransparentKernels' first call: the six kernels with the default bits
        if (requested) return;
        current   = requestSet(TRANSPARENCY_BLEND);
        requested = true;
    }
    void retarget(u32 bits) {
        if (!requested || bits == 0u || bits == kernelBits) return;
        known.remember(kernelBits, current); // C4 (a): the replaced set, before the request loop
        current    = requestSet(bits);
        kernelBits = bits;
    }
    void prewarmFor(u32 bits) {
        if (!requested || bits == 0u || bits == kernelBits || bits == prewarmBits) return;
        prewarm     = requestSet(bits);
        prewarmBits = bits;
        known.remember(bits, prewarm); // C4 (b)
    }
    [[nodiscard]] bool finalSet(const TransparentKernelSets::Set& s) const {
        for (const pipe::PipelineHandle h : s)
            if (h == pipe::INVALID_PIPELINE || !cache.isFinal(h)) return false;
        return true;
    }
    // Ticket 22c's rule (C4 (c)): the current set for the current bits, otherwise the set remembered for the bits.
    [[nodiscard]] bool readyFor(u32 bits) const {
        if (bits == kernelBits) return requested && finalSet(current);
        const TransparentKernelSets::Set* s = known.find(bits);
        return s != nullptr && finalSet(*s);
    }
    // Ticket 22's rule at the base (the defect): the current bits or the prewarmed bits only.
    [[nodiscard]] bool baseReadyFor(u32 bits) const {
        if (bits == kernelBits) return requested && finalSet(current);
        return bits != 0u && bits == prewarmBits && finalSet(prewarm);
    }
    // The compiles requested on a frame are final before the next frame's gate.
    void compileAll() {
        const auto entries = static_cast<pipe::PipelineHandle>(cache.descs.size());
        for (pipe::PipelineHandle h = 0; h < entries; ++h) cache.waitReady(h);
    }
};

enum class Flip22c { None, Blend, Opaque };

// One engine frame: Engine::beginF16BlendSync (the gate from the kernel readiness of the gate bits; the seven other members true: the
// lit pairs and the skip twins keep every pair and twin they requested), the bench edit, SceneStore::sync, the kernel calls of
// prepareF16TransparentList, the compiles finished at the end.  `opened` receives the frame's gate; returns the held count after the sync.
u32 replayFrame22c(World& w, u32 material, KernelBook& book, bool fixedRule, Flip22c flip, bool& opened) {
    const u32 gateBits = transparentGateBits(transparentListFacts(true, true, w.store));
    TransparencyReadiness r = readinessOf(255u);
    r.kernels               = fixedRule ? book.readyFor(gateBits) : book.baseReadyFor(gateBits);
    opened                  = blendGateOpen(true, false, r);
    w.store.setBlendGate(opened);
    if (flip == Flip22c::Blend) w.edit(material, MaterialAlphaMode::Blend);
    if (flip == Flip22c::Opaque) w.edit(material, MaterialAlphaMode::Opaque);
    w.sync();
    const TransparentListFacts facts = transparentListFacts(true, true, w.store);
    if (transparentKernelsWanted(facts)) {
        book.request();
        book.retarget(transparentListBits(facts));
        if (facts.heldBlendMaterials > 0u) book.prewarmFor(transparentGateBits(facts));
    }
    book.compileAll();
    return w.store.heldBlendMaterialCount();
}

struct Replay22c {
    std::vector<u32>           heldFrames; // frames whose sync ended with a held edit
    std::vector<u32>           openFrames; // frames whose gate was open
    std::vector<u32>           routed;     // SceneStore::rasterTransportInstances() after each frame's sync
    size_t                     entries    = 0; // the fake cache's registry entries after the replay (one per distinct descriptor)
    u32                        kernelBits = 0; // the twin's current bits after the replay
    TransparentKernelSets::Set remembered{};   // the set remembered for bits 1 (INVALID handles when none)
    TransparentKernelSets::Set requested{};    // the handles requests of the six bits-1 descriptors return after the replay
};

// The World of route-toggle: one transmissive material (BLEND at load when `blendAtLoad`) on two instances, routing enabled (ticket 24's
// `--transmission auto`: a BLEND transmissive material is routed); the load lane of loadF16TransparentList; then one frame per flip.
Replay22c replay22c(bool fixedRule, const std::vector<Flip22c>& flips, bool blendAtLoad) {
    World w;
    const u32 glass = w.library("glass", blendAtLoad, true);
    w.instance(glass);
    w.instance(glass);
    w.store.setTransmissionRouting(true, false);
    w.sync(); // the build: the load gate is open
    FakeCache  cache;
    KernelBook book(cache);
    const TransparentListFacts load = transparentListFacts(true, true, w.store);
    if (transparentKernelsWanted(load)) {
        book.request();
        book.retarget(transparentListBits(load));
        book.compileAll(); // the load waits for them
    }
    Replay22c out;
    out.heldFrames.reserve(flips.size());
    out.openFrames.reserve(flips.size());
    out.routed.reserve(flips.size());
    for (size_t i = 0; i < flips.size(); ++i) {
        bool      opened = false;
        const u32 held   = replayFrame22c(w, glass, book, fixedRule, flips[i], opened);
        if (held > 0u) out.heldFrames.push_back(static_cast<u32>(i));
        if (opened) out.openFrames.push_back(static_cast<u32>(i));
        out.routed.push_back(w.store.rasterTransportInstances());
    }
    out.entries    = cache.descs.size();
    out.kernelBits = book.kernelBits;
    out.remembered.fill(pipe::INVALID_PIPELINE);
    if (const TransparentKernelSets::Set* s = book.known.find(TRANSPARENCY_BLEND)) out.remembered = *s;
    for (size_t i = 0; i < out.requested.size(); ++i)
        out.requested[i] = cache.request(transparentCandidateKernelDesc(kKernelNames22c[i], TRANSPARENCY_BLEND));
    return out;
}

bool kernelSetsHold(const std::string& code) {
    const std::string retarget = bodyAfter(code, "voidMeshRenderer::retargetTransparentKernels(u32listBits,boolloading){");
    const std::string prewarm  = bodyAfter(code, "voidMeshRenderer::prewarmTransparentKernels(u32listBits){");
    const std::string ready    = bodyAfter(code, "boolMeshRenderer::transparentKernelsReadyFor(u32listBits)const{");
    return inOrderOnce(retarget, {"tKnown_.remember(tKernelBits_,transparentKernelSet());",
                                  "for(constauto&k:kernels)*k.first=pipelines_.request(transparentCandidateKernelDesc(k.second,listBits),loading);",
                                  "tKernelBits_=listBits;"}) &&
           inOrderOnce(prewarm, {"tPrewarmBits_=listBits;", "tKnown_.remember(listBits,tPrewarm_);"}) &&
           startsWith(ready, std::string(kKernelsReadyHead) + "if(set==nullptr||!tCandTable_)returnfalse;") &&
           countOf(ready, "tPrewarm") == 0 && countOf(code, "tKnown_.remember(") == 2;
}

// The #include targets of `text`, in order (raw text: the preprocessor lines are what this scan reads).
std::vector<std::string> includeTargets(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream       lines(text);
    std::string              line;
    while (std::getline(lines, line)) {
        const size_t at = line.find("#include");
        if (at != std::string::npos) out.push_back(noWs(line.substr(at + 8)));
    }
    return out;
}

bool portableHeader22c(const std::string& text) {
    const std::vector<std::string> want = {"\"core/types.h\"", "\"pipeline/pipeline_registry.h\"", "\"renderer/gpu_types.h\"", "<array>"};
    return includeTargets(text) == want;
}

bool loadBaseHolds(const std::string& code) {
    const std::string request = bodyAfter(code, "voidOverflowSkipPipelines::request(OverflowSkipCache&cache,pipe::PipelineHandlebase,boolloading){");
    return inOrderOnce(request, {"armed_=true;", "if(!loading||base==pipe::INVALID_PIPELINE)return;", "lastBase_=base;", "lastTwin_=twinOf(cache,base);"}) &&
           countOf(code, "lastBase_=base;") == 2;
}

const char* const kUnacquiredBody22c =
    "if(transparency_)f16Gate_.sync(f16HeldBefore_,store_->heldEditCount(),f16AppliedBefore_,store_->heldAppliedCount());"; // R7 residual review 7
// F16 closure (OIT5, third review item 1): the unacquired iteration's particle step is undone after 22c's count.
const char* const kUnacquiredParticles = "if(particles_)particles_->dropUnsubmittedSync();";

bool unacquiredHolds(const std::string& engine, const std::string& lane, const std::string& header) {
    // F16 closure (OIT5, third review item 1): the block first requests the next sync's whole scene upload.
    // Fourth review item 2: only when the lost sync produced GPU work.  Fifth review item 3: the lost sync's own structure change is
    // counted here (measured).
    return bodyAfter(engine, "if(!acquired){") ==
               "if(store_->stats().hasGpuWork())store_->requestFullUpload();if(measuring()){++sceneSamples_.unacquiredFrames;"
               "if(store_->stats().ownStructure)++sceneSamples_.structureChanges;}"
               "if(rtProxyTransition_)rtProxyTransition_->noteUnacquired();"
               "noteF16UnacquiredSync();pool->release();returnfalse;" &&
           countOf(engine, "noteF16UnacquiredSync();") == 1 && countOf(header, "voidnoteF16UnacquiredSync();") == 1 &&
           bodyAfter(lane, "voidEngine::noteF16UnacquiredSync(){") == std::string(kUnacquiredBody22c) + kUnacquiredParticles;
}

} // namespace

TEST_CASE("F16 22c C0: TransparentKernelSets remembers one set per list-bits value") {
    TransparentKernelSets sets;
    for (const u32 bits : {0u, 1u, 3u, 7u, 8u}) CHECK(sets.find(bits) == nullptr);
    sets.remember(3u, {10u, 11u, 12u, 13u, 14u, 15u});
    const TransparentKernelSets::Set* three = sets.find(3u);
    REQUIRE(three != nullptr);
    CHECK((*three)[0] == 10u);
    CHECK((*three)[5] == 15u);
    CHECK(sets.find(1u) == nullptr);
    CHECK(sets.find(7u) == nullptr);
    // 0 and values out of range are ignored.
    sets.remember(0u, {20u, 21u, 22u, 23u, 24u, 25u});
    sets.remember(8u, {30u, 31u, 32u, 33u, 34u, 35u});
    CHECK(sets.find(0u) == nullptr);
    CHECK(sets.find(8u) == nullptr);
    // The last call for a value wins; the other values keep theirs.
    sets.remember(1u, {40u, 41u, 42u, 43u, 44u, 45u});
    sets.remember(3u, {50u, 51u, 52u, 53u, 54u, 55u});
    const TransparentKernelSets::Set* one = sets.find(1u);
    REQUIRE(one != nullptr);
    CHECK((*one)[2] == 42u);
    three = sets.find(3u);
    REQUIRE(three != nullptr);
    CHECK((*three)[4] == 54u);
}

TEST_CASE("F16 22c C1: route-toggle replay -- a later BLEND flip of a routed material applies on its frame, nothing new is requested") {
    using F = Flip22c;
    // Frames 0..10: idle, BLEND (first flip), idle, OPAQUE, idle, BLEND, idle, OPAQUE, idle, BLEND, idle.
    const std::vector<F> flips{F::None, F::Blend, F::None, F::Opaque, F::None, F::Blend, F::None, F::Opaque, F::None, F::Blend, F::None};

    const Replay22c fixed = replay22c(true, flips, false);
    CHECK(fixed.heldFrames == std::vector<u32>{1u});
    CHECK(fixed.openFrames == std::vector<u32>{2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u});
    CHECK(fixed.routed == std::vector<u32>{0u, 0u, 2u, 0u, 0u, 2u, 2u, 0u, 0u, 2u, 2u});
    CHECK(fixed.entries == 12u); // six kernels x the bits 1 and 3: the later flips add no registry entry
    CHECK(fixed.kernelBits == 3u);
    CHECK(fixed.remembered[0] != pipe::INVALID_PIPELINE);
    CHECK(fixed.remembered == fixed.requested); // the remembered bits-1 handles are the ones a retarget to bits 1 binds

    // Documentation of the defect, not a control (baseReadyFor copies ticket 22's rule): every later BLEND flip is held one frame.
    const Replay22c base = replay22c(false, flips, false);
    CHECK(base.heldFrames == std::vector<u32>{1u, 5u, 9u});
    CHECK(base.openFrames == std::vector<u32>{2u, 3u, 6u, 7u, 10u});
    CHECK(base.routed == std::vector<u32>{0u, 0u, 2u, 0u, 0u, 0u, 2u, 0u, 0u, 0u, 2u});
    CHECK(base.entries == 12u);

    // Identity: scenes that never flip.  A routed scene declared at load (blended glass): no held frame, the same gates under both
    // rules, the twelve entries of the load (the bits-1 set of the first request and the bits-3 set of the retarget).
    const std::vector<F> idle(6, F::None);
    const Replay22c declaredFixed = replay22c(true, idle, true);
    const Replay22c declaredBase  = replay22c(false, idle, true);
    CHECK(declaredFixed.heldFrames.empty());
    CHECK(declaredFixed.openFrames == std::vector<u32>{0u, 1u, 2u, 3u, 4u, 5u});
    CHECK(declaredFixed.openFrames == declaredBase.openFrames);
    CHECK(declaredFixed.routed == std::vector<u32>{2u, 2u, 2u, 2u, 2u, 2u});
    CHECK(declaredFixed.entries == 12u);
    CHECK(declaredBase.entries == 12u);
    // A scene without a blended material: nothing requested, the gate never opens (ticket 22: nothing requested, nothing ready).
    const Replay22c plainFixed = replay22c(true, idle, false);
    const Replay22c plainBase  = replay22c(false, idle, false);
    CHECK(plainFixed.heldFrames.empty());
    CHECK(plainFixed.openFrames.empty());
    CHECK(plainBase.openFrames.empty());
    CHECK(plainFixed.entries == 0u);
    CHECK(plainBase.entries == 0u);
}

TEST_CASE("F16 22c C2: before the first serve the gate reads the twin of the load prewarm") {
    SUBCASE("a: the load prewarm names the base: readyFor and prewarm work before the first serve") {
        FakeCache                  cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines      o("Visibility overflow fallback");
        o.setListBits(1u);         // requestTransparentOverflow sets the bits before the request
        o.request(cache, base, true); // the load prewarm: the twin of (1, base), waited for
        REQUIRE(cache.requests == 1u);
        CHECK(lastConstantBits(cache.asked[0]) == 1u);
        CHECK(o.readyFor(cache, 1u));
        CHECK_FALSE(o.readyFor(cache, 3u));
        o.prewarm(cache, 3u);
        REQUIRE(cache.requests == 2u);
        CHECK(lastConstantBits(cache.asked[1]) == 3u);
        // The first serve of the same base finds the twin readyFor checked: served, no request.
        o.setFrame(true, false, true);
        CHECK(o.serve(cache, base) == 1u); // the fake hands out handles in order: base 0, the bits-1 twin 1, the bits-3 twin 2
        CHECK(o.served());
        CHECK(cache.requests == 2u);
        CHECK(o.readyFor(cache, 1u));
    }
    SUBCASE("b: a run-time request names no base (ticket 22's contract)") {
        FakeCache                  cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines      o("Visibility overflow fallback");
        o.request(cache, base, false);
        CHECK_FALSE(o.readyFor(cache, 1u));
        o.prewarm(cache, 3u);
        CHECK(cache.requests == 0u);
    }
    SUBCASE("c: the first serve of another base: the gate waits for that base's twin (an apply would miss)") {
        FakeCache                  cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        pipe::PipelineDesc         featuredDesc = typedBase();
        featuredDesc.constant(23, pipe::ConstantType::UInt, 9);
        const pipe::PipelineHandle featured = cache.addBase(featuredDesc);
        OverflowSkipPipelines      o("Visibility overflow fallback");
        o.setListBits(1u);
        o.request(cache, base, true);
        CHECK(o.readyFor(cache, 1u));
        o.setFrame(false, false, true);
        CHECK(o.serve(cache, featured) == featured);
        REQUIRE(cache.requests == 2u);
        CHECK_FALSE(o.readyFor(cache, 1u));
        cache.waitReady(cache.lastRequested);
        CHECK(o.readyFor(cache, 1u));
    }
    SUBCASE("d: the source") {
        const std::string code = codeOf("src/renderer/overflow_skip.cpp");
        CHECK(loadBaseHolds(code));
        CHECK_FALSE(loadBaseHolds(damage(code, "armed_=true;if(!loading||base==pipe::INVALID_PIPELINE)return;lastBase_=base;",
                                         "armed_=true;lastBase_=base;if(!loading||base==pipe::INVALID_PIPELINE)return;")));
    }
}

TEST_CASE("F16 22c C3: the apply of a sync whose drawable is not acquired is counted; that iteration is not a held frame") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string lane   = codeOf("src/app/engine_f16_oit.cpp");
    const std::string header = codeOf("src/app/engine.h");
    CHECK(unacquiredHolds(engine, lane, header));
    // Canaries: ticket 22's block (no call); the function also counting a held frame.
    CHECK_FALSE(unacquiredHolds(damage(engine, "noteF16UnacquiredSync();pool->release();", "pool->release();"), lane, header));
    std::string heldToo = "transparency_->noteHeldFrame(true);";
    heldToo += kUnacquiredBody22c;
    CHECK_FALSE(unacquiredHolds(engine, damage(lane, kUnacquiredBody22c, heldToo), header));
    // F16 closure (OIT5, third review item 1) canaries: no whole upload requested; the particle step not undone.
    CHECK_FALSE(unacquiredHolds(damage(engine, "if(store_->stats().hasGpuWork())store_->requestFullUpload();", ""), lane, header));
    CHECK_FALSE(unacquiredHolds(damage(engine, "++sceneSamples_.unacquiredFrames;if", "if"), lane, header)); // fourth review item 3
    // Fifth review item 3 canaries: the lost sync's own structure change not counted; counted from stats().structure.
    CHECK_FALSE(unacquiredHolds(damage(engine, "if(store_->stats().ownStructure)++sceneSamples_.structureChanges;", ""), lane, header));
    CHECK_FALSE(unacquiredHolds(damage(engine, "if(store_->stats().ownStructure)++sceneSamples_.structureChanges;",
                                       "if(store_->stats().structure)++sceneSamples_.structureChanges;"), lane, header));
    // Fifth review item 4 canary: the RT proxy transition check not told (a promotion whose deltas were lost would pass).
    CHECK_FALSE(unacquiredHolds(damage(engine, "if(rtProxyTransition_)rtProxyTransition_->noteUnacquired();", ""), lane, header));
    // ... and the store reaches its beforeSync (the edit waits while a forced full is pending).
    CHECK(countOf(engine, "rtProxyTransition_->beforeSync(framesOnBench_,*ecs_,*gpuScene_,*store_)") == 1u);
    // The measured block counts the sync's own structure change (a forced full's override is none).
    CHECK(countOf(engine, "if(st.ownStructure)++ss.structureChanges;") == 1u);
    CHECK(countOf(engine, "if(st.structure)++ss.structureChanges;") == 0u);
    // Fourth review item 2 canaries: the unconditional request (a static hidden scene would force a full and reset histories).
    CHECK_FALSE(unacquiredHolds(damage(engine, "if(store_->stats().hasGpuWork())store_->requestFullUpload();", "store_->requestFullUpload();"),
                                lane, header));
    // The RT proxy rescan reads the sync's own instance/material changes (a forced full alone does not rescan); canary: the old
    // trigger, which a forced full always meets.
    const std::string rescan = "if(rt_&&rt_->geometry().manifestApplied&&store_->stats().instancesOrMaterialsChanged){";
    CHECK(countOf(engine, rescan) == 1u);
    CHECK(countOf(engine, "store_->stats().fullMaterials||store_->stats().fullInstances") == 0u);
    CHECK(countOf(damage(engine, "store_->stats().instancesOrMaterialsChanged){", "store_->stats().fullMaterials||store_->stats().fullInstances){"),
                  rescan) == 0u);
    CHECK_FALSE(unacquiredHolds(engine, damage(lane, kUnacquiredParticles, ""), header));

    // Documentation of the counting rule (not a control): the real store and BlendGateCounters over frame A (held), frame B (not
    // acquired, its sync applies), frame C.
    World w;
    const u32 pane = w.library("pane", false, false);
    w.instance(pane);
    w.sync();
    BlendGateCounters counted; // 22c: every sync is counted
    w.store.setBlendGate(false);
    u32 heldBefore = w.store.heldEditCount();
    u64 appliedBefore = w.store.heldAppliedCount();
    w.edit(pane, MaterialAlphaMode::Blend);
    w.sync();
    CHECK(w.store.heldBlendMaterialCount() == 1u);
    counted.sync(heldBefore, w.store.heldEditCount(), appliedBefore, w.store.heldAppliedCount());
    w.store.setBlendGate(true);
    heldBefore    = w.store.heldEditCount();
    appliedBefore = w.store.heldAppliedCount();
    w.sync(); // frame B: the drawable is not acquired after this sync
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    CHECK(w.store.blendedInstanceCount() == 1u);
    counted.sync(heldBefore, w.store.heldEditCount(), appliedBefore, w.store.heldAppliedCount());
    heldBefore    = w.store.heldEditCount();
    appliedBefore = w.store.heldAppliedCount();
    w.sync();
    counted.sync(heldBefore, w.store.heldEditCount(), appliedBefore, w.store.heldAppliedCount());
    CHECK(counted.applies == 1u);
}

TEST_CASE("F16 22c C4: MeshRenderer remembers every kernel set; the portable header") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    CHECK(kernelSetsHold(code));
    const std::string stash = "tKnown_.remember(tKernelBits_,transparentKernelSet());";
    const std::string loop  = "for(constauto&k:kernels)*k.first=pipelines_.request(transparentCandidateKernelDesc(k.second,listBits),loading);";
    std::string stashAfter  = loop;
    stashAfter += stash; // the INCOMING set would be remembered under the old bits
    CHECK_FALSE(kernelSetsHold(damage(damage(code, stash, ""), loop, stashAfter)));
    CHECK_FALSE(kernelSetsHold(damage(code, "tKnown_.remember(listBits,tPrewarm_);", "")));
    CHECK_FALSE(kernelSetsHold(damage(code, std::string(kKernelsReadyHead) + "if(set==nullptr||!tCandTable_)returnfalse;",
                                      "constTransparentKernelSets::Set*set=&tPrewarm_;if(listBits==0u||listBits!=tPrewarmBits_||!tCandTable_)returnfalse;")));
    // The header: the include (raw text) and the member.
    CHECK(countOf(noWs(repoText("src/platform/metal/mesh_renderer.h")), "#include\"renderer/transparent_kernel_sets.h\"") == 1);
    CHECK(countOf(codeOf("src/platform/metal/mesh_renderer.h"), "TransparentKernelSetstKnown_;") == 1);
    // The portable header includes no Metal or Apple header, and no shader includes it.
    const std::string sets = repoText("src/renderer/transparent_kernel_sets.h");
    CHECK(portableHeader22c(sets));
    std::string withMetal = sets;
    withMetal += "#include <Metal/Metal.hpp>\n";
    CHECK_FALSE(portableHeader22c(withMetal));
    CHECK(shaderIncluders({"transparent_kernel_sets.h"}).empty());
    CHECK_FALSE(shaderIncluders({"transparent_candidates.h"}).empty());
}

// =================================================================================================================================
// F16 closure (OIT5, fifth review item 2, sixth review item 5): a frame whose scene upload took the whole-mirror staging route is
// flagged FrameFullUpload (excluded from the hitch statistics like a switch frame) and listed in scene.full_upload_frames with
// its reasons; the forced full keeps its log line and scene.forced_full_uploads.
TEST_CASE("F16 closure OIT5 sixth review item 5: the whole-upload frame is flagged and recorded with its reasons without allocating") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string log    = "if(store_->stats().forcedFull){if(logOccurrence(++reacquireFulls_,kReacquireFullLogs))LOG_INFO(,presentedFrames_,"
                               "static_cast<unsignedlonglong>(store_->stats().uploadBytes));}"; // paced since the eighth review
    const std::string flag   = "constu32wholeUpload=renderer_->buffers().lastWholeUpload();if(wholeUpload!=WholeUploadNone)frameFlags_|=FrameFullUpload;";
    const std::string record = "if(st.forcedFull)++ss.forcedFullUploads;if(wholeUpload!=WholeUploadNone&&ss.fullUploadFrames.size()<"
                               "ss.fullUploadFrames.capacity())ss.fullUploadFrames.push_back({static_cast<u32>(samples_.size()),wholeUpload});";
    const std::string reserve = "fullUploadFrames.clear();fullUploadFrames.reserve(frames);";
    // The flag is set from this frame's stageFrame (inside prepareFrame), the index taken in the measured block (samples_.size() =
    // this frame's FrameRecord::index, recorded after the frame).
    CHECK(inOrderOnce(engine, {"constboolacquired=!debugDropDrawable()&&context_->beginFrame(frame);", log,
                               "constu64sceneBytes=renderer_->prepareFrame(", flag, record, "voidEngine::SceneSamples::reserve(u32frames){",
                               reserve}));
    CHECK(countOf(engine, "sr.fullUploadFrames=ss.fullUploadFrames;") == 1u);
    CHECK(countOf(engine, "FrameFullUpload") == 1u);
    CHECK(countOf(engine, "FrameForcedFull") == 0u);
    const std::string buffers = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    CHECK(inOrderOnce(buffers, {"u64GpuSceneBuffers::stageFrame(constSceneStore&store){", "lastWholeUpload_=WholeUploadNone;",
                                "constboolreallocated=reserve(store);",
                                "lastWholeUpload_=route;", "context_.waitIdle();constu64whole=loadAll(store);"}));
    const std::string trace = codeOf("src/diagnostics/frame_trace.cpp");
    CHECK(countOf(trace, "if(f.flags&(FrameBenchSwitch|FrameResize|FrameFullUpload)){excludeLeft=config.window;continue;}") == 1u);
    CHECK(countOf(trace, "if((hasNext&&f.index>=nextSwitch)||(f.flags&(FrameBenchSwitch|FrameFullUpload)))break;") == 1u);
    CHECK(countOf(trace, "FrameForcedFull") == 0u);
    CHECK(countOf(codeOf("src/diagnostics/frame_trace.h"), "FrameFullUpload=1u<<6,") == 1u);
    CHECK(countOf(repoText("src/diagnostics/bench_report.cpp"), "\\\"full_upload_frames\\\": \" + fullFrames") == 1u);
    CHECK(countOf(repoText("src/diagnostics/bench_report.cpp"), "forced_full_frames") == 0u);
    // Canaries: the flag not set; the push without the capacity guard (could allocate inside the measured frames).
    CHECK_FALSE(inOrderOnce(damage(engine, "frameFlags_|=FrameFullUpload;", ""), {flag}));
    CHECK_FALSE(inOrderOnce(damage(engine, "&&ss.fullUploadFrames.size()<ss.fullUploadFrames.capacity()", ""), {record}));
}

// =================================================================================================================================
// F16 closure (OIT5, sixth review item 2): every loadAll (bench switch, reallocation of any buffer, forced full) overwrites the GPU
// child world matrices with the CPU placeholders, so the next queue 0 is SceneStore::wholeUploadRoots().  The behaviour is proven by
// the simulated-GPU test in test_scene_store.cpp and the bench 8 --scene-static-hierarchy readback; this pins the host wiring.
TEST_CASE("F16 closure OIT5 sixth review item 2: loadAll arms the whole-mirror roots, prepareFrame consumes them for queue 0") {
    const std::string buffers = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    const std::string renderer = codeOf("src/platform/metal/scene_renderer.cpp");
    const std::string arm = "context_.flushUploads();wholeMirrorPending_=true;wholeGate_.noteLoad(stagedSyncs_);returnbytes;";
    const std::string use = "conststd::span<constu32>roots=buffers_.takeWholeMirrorPending()?store.wholeUploadRoots():store.dirtyRoots();";
    CHECK(inOrderOnce(buffers, {"u64GpuSceneBuffers::loadAll(constSceneStore&store){", arm}));
    CHECK(countOf(buffers, "wholeMirrorPending_=true;") == 1u);
    CHECK(inOrderOnce(renderer, {"u64bytes=buffers_.stageFrame(store);", use}));
    CHECK(countOf(renderer, "store.dirtyRoots()") == 1u); // queue 0 is the only reader
    const std::string header = codeOf("src/platform/metal/gpu_scene_buffers.h");
    CHECK(countOf(header, "[[nodiscard]]booltakeWholeMirrorPending(){constboolpending=wholeMirrorPending_;wholeMirrorPending_=false;returnpending;}") == 1u);
    // Canaries: the arm dropped; queue 0 back to dirtyRoots() alone.
    CHECK_FALSE(inOrderOnce(damage(buffers, "wholeMirrorPending_=true;", ""), {arm}));
    CHECK_FALSE(inOrderOnce(damage(renderer, use, "conststd::span<constu32>roots=store.dirtyRoots();"), {use}));
}

// F16 closure (OIT5, sixth review item 7): the identity list and the queue headers are written once per slot-buffer allocation
// (identitySlots_), the identity straight into the staging chunks, the queues as their seven headers; no CPU vector per loadAll.
TEST_CASE("F16 closure OIT5 sixth review item 7: loadAll writes the identity and the queue headers only for new slot buffers") {
    const std::string buffers = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    const std::string guard = "if(identitySlots_!=slotCap_){identitySlots_=slotCap_;uploadWith(identity_,0,u64(slotCap_)*sizeof(u32),";
    const std::string headers = "GPUQueueHeaderh{};h.capacity=slotCap_;for(u32q=0;q<kQueues;++q)upload(queues_,&h,sizeof(h),u64(q)*queueStride_);}";
    CHECK(inOrderOnce(buffers, {"u64GpuSceneBuffers::loadAll(constSceneStore&store){", guard, headers, "context_.flushUploads();"}));
    CHECK(countOf(buffers, "std::vector<u32>identity(") == 0u);
    CHECK(countOf(buffers, "std::vector<u8>headers(") == 0u);
    CHECK(countOf(buffers, "identitySlots_=0;") == 1u); // releaseAll: new buffers get them again
    CHECK(inOrderOnce(buffers, {"voidGpuSceneBuffers::releaseAll(){", "identitySlots_=0;", "voidGpuSceneBuffers::clear(){"}));
    // Canary: the guard dropped (every loadAll writes them again).
    CHECK_FALSE(inOrderOnce(damage(buffers, "if(identitySlots_!=slotCap_){identitySlots_=slotCap_;", "{"), {guard}));
}

// F16 closure (OIT5, sixth review item 1, seventh review): stageFrame takes the whole-mirror route for a forced full, a
// reallocation, or a sync whose frame-ring bytes exceed a quarter of the ring with no other such sync and no staging-route load
// in the previous 60 syncs (WholeUploadGate, renderer/scene_upload_route.h, unit-tested in test_scene_store.cpp); nothing is
// staged in the frame ring on that route.  loadAll notes every staging-route load (a bench switch's loadScene included).
TEST_CASE("F16 closure OIT5 sixth review item 1: stageFrame routes past-threshold syncs through loadAll") {
    const std::string buffers = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    const std::string decide = "constLinearRing::Statsring=context_.frameUploads().stats();constu32route=wholeGate_.route(++stagedSyncs_,"
                               "st.forcedFull,reallocated,st.uploadBytes,ring.frameBytes,ring.capacity);";
    CHECK(inOrderOnce(buffers, {"constboolreallocated=reserve(store);constSceneSyncStats&st=store.stats();", decide,
                                "if(route!=WholeUploadNone){",
                                "lastWholeUpload_=route;context_.waitIdle();constu64whole=loadAll(store);defaultScatterDestinations();returnwhole;}",
                                "u64bytes=0;constautostage=[&](u32index,"}));
    CHECK(countOf(buffers, "if(reallocated||st.forcedFull)") == 0u);
    CHECK(countOf(buffers, "++stagedSyncs_") == 1u);
    // Every loadAll (stageFrame's route and SceneRenderer::loadScene) restarts the window.
    CHECK(inOrderOnce(buffers, {"u64GpuSceneBuffers::loadAll(constSceneStore&store){", "wholeMirrorPending_=true;"
                                "wholeGate_.noteLoad(stagedSyncs_);", "u64GpuSceneBuffers::stageFrame("}));
    CHECK_FALSE(inOrderOnce(damage(buffers, "wholeGate_.noteLoad(stagedSyncs_);", ""),
                            {"wholeMirrorPending_=true;wholeGate_.noteLoad(stagedSyncs_);"}));
    // Canary: the old condition (a forced full or a reallocation only).
    CHECK_FALSE(inOrderOnce(damage(buffers, decide, "if(reallocated||st.forcedFull){"), {decide}));
}

// F16 closure (OIT5, eighth review): the per-frame lines are paced (logOccurrence, core/log_pacing.h) with their totals at exit,
// a bench switch restarts the upload logs' counts, and the dead forceFull_ flag is gone.
TEST_CASE("F16 closure OIT5 eighth review: paced per-frame logs, counts reset on a switch, no forceFull_") {
    const std::string buffers = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string context = codeOf("src/platform/metal/metal_context.cpp");
    CHECK(countOf(buffers, "forceFull_") == 0u);
    CHECK(countOf(codeOf("src/platform/metal/gpu_scene_buffers.h"), "forceFull_") == 0u);
    CHECK(countOf(buffers, "if(logOccurrence(n,3))") == 1u);
    CHECK(countOf(buffers, "if(route==WholeUploadThreshold&&logOccurrence(++thresholdUploads_,3))") == 1u);
    CHECK(inOrderOnce(buffers, {"voidGpuSceneBuffers::clear(){", "thresholdUploads_=0;wholeGate_.resetFrameRingCandidates();}",
                                "boolGpuSceneBuffers::reserve("}));
    CHECK(inOrderOnce(engine, {"if(store_->stats().forcedFull){", "if(logOccurrence(++reacquireFulls_,kReacquireFullLogs))LOG_INFO("}));
    CHECK(inOrderOnce(engine, {"Engine::~Engine(){", "if(reacquireFulls_>0)LOG_INFO(",
                               "if(context_&&context_->missingDrawables()>0)LOG_INFO(", "if(context_)context_->waitIdle();"}));
    CHECK(inOrderOnce(context, {"if(!offscreen_&&!drawable){", "if(logOccurrence(++missingDrawables_,kMissingDrawableLogs))LOG_WARN(",
                                "returnfalse;}"}));
    // Canary: the reset dropped.
    CHECK_FALSE(inOrderOnce(damage(buffers, "wholeGate_.resetFrameRingCandidates();", ""),
                            {"thresholdUploads_=0;wholeGate_.resetFrameRingCandidates();}"}));
}

// =================================================================================================================================
// F16.46 (WP UNION) review round 3 (LIT): the BLEND gate's pipeline terms (both halves) read the owners' readiness -- final, failed (a
// compile that never becomes final: the gate stops waiting; the frame skips the draw it cannot encode, counted and warned) or usable
// under fallbackOnly (--debug-flexible-pipelines: the flexible object the frame binds; F3 gives the same image).  The device trace
// (flex-csm: --shadows csm with --debug-flexible-pipelines) found the gate closed for the whole run on the coverage-map term, the CSM
// transmittance pipelines flexible and never final there.  The frame's own readiness (passReady, transparentKernelsReady, the
// pyramid's and the depth copy's presence) stays final-only (directive R20).
namespace {

struct GateTerm {
    const char* file;
    const char* head; // whitespace-free head ending in '{'
};

const std::vector<GateTerm>& gateTerms() {
    static const std::vector<GateTerm> terms = {
        {"src/platform/metal/transparency_passes.cpp", "boolTransparencyPasses::passGateReady()const{"},
        {"src/platform/metal/transparency_passes_lit.cpp", "boolTransparencyPasses::litReadyFor(u32featureUnion,u32listBits)const{"},
        {"src/platform/metal/transparency_passes_raster.cpp", "boolTransparencyPasses::rasterTransportReadyFor(u32listBits)const{"},
        {"src/platform/metal/opaque_pyramid.cpp", "boolOpaquePyramid::pipelinesGateReady()const{"},
        {"src/platform/metal/opaque_depth_copy.cpp", "boolOpaqueDepthCopy::pipelinesGateReady()const{"},
        {"src/platform/metal/mesh_renderer_transparent.cpp", "boolMeshRenderer::transparentKernelsReadyFor(u32listBits)const{"},
        {"src/platform/metal/shadow_passes.cpp", "boolShadowPasses::coverageSunPrewarmed()const{"},
        {"src/platform/metal/shadow_passes.cpp", "boolShadowPasses::coverageMapPrewarmed()const{"}};
    return terms;
}

// A gate term: it reads gateReady (or a term that does) and never isFinal.
bool gateTermHolds(const std::string& body) {
    return !body.empty() && countOf(body, "isFinal") == 0 &&
           (countOf(body, "gateReady(") > 0 || countOf(body, "pipelinesGateReady()") > 0);
}

// A frame term: final only, never gateReady.
bool frameTermHolds(const std::string& body) { return !body.empty() && countOf(body, "isFinal(") > 0 && countOf(body, "gateReady") == 0; }

} // namespace

TEST_CASE("F16.46 (WP UNION) review round 3 (LIT): every BLEND-gate pipeline term is final, failed or usable; the frame stays final-only") {
    // The cache's rule is the owners' (renderer/feature_serve.h unionPipelineReady), its truth table driven here.
    const std::string cache = codeOf("src/platform/metal/pipeline_cache.h");
    CHECK(countOf(cache, "[[nodiscard]]boolgateReady(pipe::PipelineHandleh)const{returnh!=pipe::INVALID_PIPELINE&&"
                         "unionPipelineReady(true,isFinal(h),failed(h),fallbackOnlyUsable(h));}") == 1u);
    CHECK(unionPipelineReady(true, true, false, false));
    CHECK(unionPipelineReady(true, false, true, false));
    CHECK(unionPipelineReady(true, false, false, true));
    CHECK_FALSE(unionPipelineReady(true, false, false, false)); // compiling: the gate waits
    CHECK_FALSE(unionPipelineReady(false, true, true, true));   // not requested
    for (const GateTerm& t : gateTerms()) {
        CAPTURE(t.head);
        const std::string code = codeOf(t.file);
        CHECK(gateTermHolds(bodyAfter(code, t.head)));
    }
    // Canary: the lit pair back to final only (0a92459c's rule) fails.
    const std::string lit = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    CHECK_FALSE(gateTermHolds(bodyAfter(damage(lit, "returnpipelines_.gateReady(known.mesh)&&pipelines_.gateReady(known.indexed);",
                                               "returnpipelines_.isFinal(known.mesh)&&pipelines_.isFinal(known.indexed);"),
                                        "boolTransparencyPasses::litReadyFor(u32featureUnion,u32listBits)const{")));
    const std::string shadow = codeOf("src/platform/metal/shadow_passes.cpp");
    CHECK_FALSE(gateTermHolds(bodyAfter(damage(shadow, "impl_->pipelines.gateReady(impl_->transmitMesh)", "impl_->pipelines.isFinal(impl_->transmitMesh)"),
                                        "boolShadowPasses::coverageMapPrewarmed()const{")));
    // The cascaded map's per-frame state (coverageMapReady, read only by the gate) reads the same rule.
    CHECK(countOf(shadow, "coverageMap=!coverageRequested||(pipelines.gateReady(transmitIndexed)&&pipelines.gateReady(transmitMesh));") == 1u);
    CHECK(countOf(shadow, "coverageMapReady()") == 1u); // its definition; the engine's gate term is its only reader
    const std::string lane = codeOf("src/app/engine_f16_oit.cpp");
    CHECK(countOf(lane, "shadows_->coverageMapReady()") == 1u);
    // The pass term of both gates and the routed half's depth-copy term.
    CHECK(countOf(lane, "in.pass=transparency_->passGateReady();") == 1u);
    CHECK(countOf(lane, "passReady()") == 0u);
    CHECK(countOf(lane, "depthCopy_->pipelinesGateReady()") == 1u);
    CHECK(countOf(lane, "pipelinesFinal()") == 0u);
    // The frame keeps final-only readiness.
    const std::string passes = codeOf("src/platform/metal/transparency_passes.cpp");
    CHECK(frameTermHolds(bodyAfter(passes, "boolTransparencyPasses::passReady()const{")));
    CHECK(countOf(bodyAfter(passes, "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){"),
                  "facts.pipelinesFinal=passReady();") == 1u);
    const std::string mesh = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    CHECK(frameTermHolds(bodyAfter(mesh, "boolMeshRenderer::transparentKernelsReady()const{")));
    CHECK(frameTermHolds(bodyAfter(codeOf("src/platform/metal/opaque_pyramid.cpp"), "boolOpaquePyramid::pipelinesFinal()const{")));
    CHECK(frameTermHolds(bodyAfter(codeOf("src/platform/metal/opaque_depth_copy.cpp"), "boolOpaqueDepthCopy::pipelinesFinal()const{")));
    CHECK(countOf(lit, "returnpipelines_.isFinal(pair->mesh)") == 1u); // litReady (the frame's lit pair), final only
    CHECK_FALSE(frameTermHolds(damage(bodyAfter(passes, "boolTransparencyPasses::passReady()const{"), "if(!pipelines_.isFinal(h))returnfalse;",
                                      "if(!pipelines_.gateReady(h))returnfalse;")));
}

TEST_CASE("F16.46 (WP UNION) review round 4 (R4-4): one source for the six transparent kernels") {
    // transparentKernelSet() is the only list of the six handles in the file; the frame's readiness (final only), the BLEND gate's
    // readiness (gateReady), the set a retarget remembers and the threads warning all read it, with one threads rule.
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const auto holds = [](const std::string& c) {
        const std::string list = "kTCandCount_,kTCandScan_,kTCandWrite_,kTOrderSort_,kTOrderPrefix_,kTOrderWrite_";
        const std::string set  = bodyAfter(c, "TransparentKernelSets::SetMeshRenderer::transparentKernelSet()const{");
        const std::string frame = bodyAfter(c, "boolMeshRenderer::transparentKernelsReady()const{");
        const std::string gate  = bodyAfter(c, "boolMeshRenderer::transparentKernelsReadyFor(u32listBits)const{");
        const std::string threads = "u32MeshRenderer::transparentKernelThreads(size_ti){returni<3u?u32{MESHLET_SCAN_GROUP}:u32{TRANSPARENT_ORDER_THREADS};}";
        return countOf(set, "return{" + list + "};") == 1u && countOf(c, list) == 1u && countOf(c, threads) == 1u &&
               countOf(frame, "constTransparentKernelSets::Setset=transparentKernelSet();") == 1u &&
               countOf(frame, "maxTotalThreadsPerThreadgroup()<transparentKernelThreads(i)") == 1u && countOf(frame, "kTCand") == 0u &&
               countOf(frame, "kTOrder") == 0u && countOf(gate, "transparentKernelSet()") == 1u &&
               countOf(gate, "maxTotalThreadsPerThreadgroup()<transparentKernelThreads(i)") == 1u && countOf(gate, "kTCand") == 0u &&
               countOf(gate, "kTOrder") == 0u && countOf(c, "tKnown_.remember(tKernelBits_,transparentKernelSet());") == 1u &&
               countOf(c, "for(pipe::PipelineHandleh:transparentKernelSet())allFinal=") == 1u;
    };
    CHECK(holds(code));
    // Negative controls: a hand-built list back in the frame rule, a reordered set, a second threads rule.
    CHECK_FALSE(holds(damage(code, "constTransparentKernelSets::Setset=transparentKernelSet();",
                             "constTransparentKernelSets::Setset{kTCandCount_,kTCandScan_,kTCandWrite_,kTOrderSort_,kTOrderPrefix_,kTOrderWrite_};")));
    CHECK_FALSE(holds(damage(code, "return{kTCandCount_,kTCandScan_,kTCandWrite_,kTOrderSort_,kTOrderPrefix_,kTOrderWrite_};",
                             "return{kTCandCount_,kTCandScan_,kTCandWrite_,kTOrderPrefix_,kTOrderSort_,kTOrderWrite_};")));
    CHECK_FALSE(holds(damage(code, "if(!state||state->maxTotalThreadsPerThreadgroup()<transparentKernelThreads(i))returnfalse;}returntrue;}voidMeshRenderer::prewarmTransparentKernels",
                             "if(!state||state->maxTotalThreadsPerThreadgroup()<MESHLET_SCAN_GROUP)returnfalse;}returntrue;}voidMeshRenderer::prewarmTransparentKernels")));
}

// The BLEND gate is composeRoutedGate with the current union equal to the target union.  The reference is the gate's rule spelled out:
// every owner at the gate bits and, when a BLEND frame is reachable, at TRANSPARENCY_BLEND.
TEST_CASE("rf.73.same-gate: the BLEND gate is the composition over one union, on every combination of its terms") {
    constexpr u32 gateBits     = TRANSPARENCY_RASTER_TRANSPORT; // any value but TRANSPARENCY_BLEND
    constexpr u32 featureUnion = 5u;
    u32 differences = 0, open = 0;
    for (u32 combination = 0; combination < (1u << 16); ++combination) {
        // Bits 0-9: the five owners' answers at the gate bits and at TRANSPARENCY_BLEND; 10-12: the shared members; 13-15: inputs.
        const auto bit = [combination](u32 i) { return ((combination >> i) & 1u) != 0u; };
        const auto answer = [&](RoutedGateTerm term, bool blend) { return bit(2u * static_cast<u32>(term) + (blend ? 1u : 0u)); };
        const bool blendForms = bit(13), overflowControl = bit(14), noFullTwins = bit(15);

        const auto term = [&](RoutedGateTerm t, bool exempt) {
            return answer(t, false) && (!blendForms || exempt || answer(t, true));
        };
        TransparencyReadiness reference;
        reference.pass              = bit(10);
        reference.lit               = term(RoutedGateTerm::Lit, false);
        reference.kernels           = term(RoutedGateTerm::Kernels, false);
        reference.overflowFallback  = overflowControl || term(RoutedGateTerm::OverflowFallback, noFullTwins);
        reference.overflowReceivers = overflowControl || term(RoutedGateTerm::OverflowReceivers, false);
        reference.overflowMaterials = overflowControl || term(RoutedGateTerm::OverflowMaterials, false);
        reference.coverageSun       = bit(11);
        reference.coverageMap       = bit(12);

        RoutedGateInputs in;
        in.gateBits        = gateBits;
        in.targetUnion     = featureUnion;
        in.currentUnion    = featureUnion;
        in.blendForms      = blendForms;
        in.overflowControl = overflowControl;
        in.noFullTwins     = noFullTwins;
        in.pass            = bit(10);
        in.coverageSun     = bit(11);
        in.coverageMap     = bit(12);
        const RoutedGateComposition c = composeRoutedGate(in, [&](RoutedGateTerm t, u32 u, u32 listBits) {
            return (t != RoutedGateTerm::Lit || u == featureUnion) && answer(t, listBits == TRANSPARENCY_BLEND);
        });

        if (transparencyReady(c.readiness) != transparencyReady(reference)) ++differences;
        if (transparencyReady(reference)) ++open;
    }
    CHECK(differences == 0u);
    CHECK(open > 0u);
    CHECK(open < (1u << 16));
}
