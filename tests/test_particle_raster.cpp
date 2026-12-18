// F16 ticket 33b: the particle raster of the Transparency pass (mesh shaders), on the CPU.
// L1-L5 the portable contract (grid, region offset, pipeline descriptor, view words, constants and the drawn import), S1-S5 the
// presence accounting with the particle term, G1-G4 the graph accesses of the particle draw, C1-C3 the CPU twin of the particle fragment's
// composite, M1-M3 the CPU twin of the mesh stage's count, O1-O2 the unstaging of ticket 32's order, R1-R3 the two rigs, P1-P5 source
// scans of the shader, the host code and the lanes.  Every expected value is typed from the ticket, decisions 02 / 12, ticket 33a's
// contract or the brief (.scratch/f16/briefs/33b.md); none is produced by the code under test.  No GPU, no shader compile.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "renderer/particle_appearance.h"
#include "renderer/particle_draw_layout.h"
#include "renderer/particle_draw_rules.h"
#include "renderer/particle_order_reference.h"
#include "renderer/transparency_bindings.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/particle_validation.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- helpers (copies of tests/test_overflow_indexed.cpp, test_particle_order.cpp and test_oit_rows.cpp) -----------------------------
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

std::string trimmed(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r");
    return line.substr(first, last - first + 1);
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
    using TransparencyPassState::updateDraw;
    using TransparencyPassState::updateParticleDraw;
};

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

// F16 ticket 35a (the G2 fix): the pass that wrote the version of `resource` that `pass` reads, with its type and the stages of that write;
// pass = -1 when `pass` does not read `resource` or no pass wrote that version.
struct Producer {
    int          pass;
    rg::PassType type;
    rg::Stages   stages;
};

Producer producerOf(const rg::RenderGraph& g, int pass, u32 resource) {
    for (const rg::Access& r : g.passes()[static_cast<size_t>(pass)].reads) {
        if (r.resource != resource) continue;
        for (size_t i = 0; i < g.passes().size(); ++i)
            for (const rg::Access& w : g.passes()[i].writes)
                if (w.resource == resource && w.version == r.version) return Producer{static_cast<int>(i), g.passes()[i].type, w.stages};
    }
    return Producer{-1, rg::PassType::Compute, rg::StageNone};
}

// Every resource's producer (of the version `pass` reads) is a compute pass whose write is at Dispatch and at nothing else.
bool producersDispatchOnly(const rg::RenderGraph& g, int pass, const std::vector<u32>& resources) {
    for (const u32 r : resources) {
        const Producer p = producerOf(g, pass, r);
        if (p.pass < 0 || p.type != rg::PassType::Compute || p.stages != rg::StageDispatch) return false;
    }
    return !resources.empty();
}

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

// A Queue barrier at `position` whose producer side includes `after` and whose consumer side includes `before`.
bool hasQueueBarrier(const rg::CompiledGraph& c, u32 position, rg::Stages after, rg::Stages before) {
    const rg::PassBarriers* pb = barriersAt(c, position);
    if (!pb) return false;
    for (const rg::Barrier& b : pb->barriers)
        if (b.scope == rg::BarrierScope::Queue && (b.afterStages & after) != 0 && (b.beforeStages & before) != 0) return true;
    return false;
}

// F16 ticket 35a (the G2 fix): the queue barrier at `pass`'s position lists every resource with a Dispatch producer side and an Object |
// Mesh consumer side (the planner fuses all queue barriers of one position into one record: barrier_plan.cpp, Collector).
bool queueBarrierCovers(const rg::CompiledGraph& c, int pass, const std::vector<u32>& resources) {
    const rg::PassBarriers* here = barriersAt(c, c.positionOfPass[static_cast<size_t>(pass)]);
    if (here == nullptr) return false;
    for (const u32 r : resources) {
        bool found = false;
        for (const rg::Barrier& b : here->barriers)
            found = found || (b.scope == rg::BarrierScope::Queue && (b.afterStages & rg::StageDispatch) != 0 &&
                              (b.beforeStages & (rg::StageObject | rg::StageMesh)) != 0 &&
                              std::find(b.resources.begin(), b.resources.end(), r) != b.resources.end());
        if (!found) return false;
    }
    return !resources.empty();
}

struct World {
    GpuScene scene;
    ECS ecs;
    test::NullTextureManager textures;
};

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

// The needle at the very start of `body`.
bool startsWith(const std::string& body, const std::string& needle) { return body.rfind(needle, 0) == 0; }

// The needle at the very end of `body`.
bool endsWith(const std::string& body, const std::string& needle) {
    return body.size() >= needle.size() && body.compare(body.size() - needle.size(), needle.size(), needle) == 0;
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::vector<std::string> rigBase(const std::string& scene, const std::string& frames, const std::string& warmup, const std::string& n,
                                 bool sortOn) {
    std::vector<std::string> a{"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
                               "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off",
                               "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
                               "--resolution", "1280x720", "--frames", frames, "--warmup", warmup, "--fixed-timestep", "--no-ui",
                               "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096"};
    if (sortOn) {
        a.emplace_back("--particle-sort");
        a.emplace_back("on");
    }
    a.emplace_back("--debug-particles");
    a.push_back(n);
    a.emplace_back("--debug-particles-dump");
    a.emplace_back("/tmp/f16-33b/dump");
    return a;
}

std::vector<std::string> finish(std::vector<std::string> args, const std::vector<std::string>& tokens) {
    args.insert(args.end(), tokens.begin(), tokens.end());
    args.emplace_back("--report");
    args.emplace_back("/tmp/f16-33b/report.json");
    return args;
}

// The fixtures name their seeds; a function parameter keeps the fixed sequence reproducible (as tests/test_oit_rows.cpp).
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// The model of MSL's half(x): round to nearest even, the result as a float.
float toHalf(float x) {
    const u32 bits = std::bit_cast<u32>(x);
    const u32 sign = bits & 0x80000000u;
    const float a  = std::bit_cast<float>(bits & 0x7FFFFFFFu);
    if (!(a < std::numeric_limits<float>::infinity())) return x;
    if (a >= 65520.0f) return std::bit_cast<float>(sign | 0x7F800000u);
    const int e   = a == 0.0f ? -14 : std::max(-14, std::ilogb(a));
    const float q = std::ldexp(1.0f, e - 10);
    const float r = std::nearbyint(a / q) * q;
    return std::bit_cast<float>(sign | std::bit_cast<u32>(r));
}

TransparencyFrameFacts facts(bool effective, u32 blended, bool listRuns, bool final, bool emitters) {
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = blended;
    f.listRuns         = listRuns;
    f.pipelinesFinal   = final;
    f.particleEmitters = emitters;
    return f;
}

std::array<u32, 64> wordsOf(const GPUParticleParams& p) {
    std::array<u32, 64> w{};
    static_assert(sizeof(GPUParticleParams) == sizeof(w), "GPUParticleParams is 64 words");
    std::memcpy(w.data(), &p, sizeof(p));
    return w;
}

GPUParticleParams filled(u8 byte) {
    GPUParticleParams p;
    std::memset(&p, byte, sizeof(p));
    return p;
}

} // namespace

// ===== L: the portable contract ====================================================================================================

namespace {
struct GridCase {
    u32 n;
    u32 x;
    u32 y;
};

void checkGridProperty(u32 n) {
    const ParticleGridArgs g = particleGridArgs(n);
    const u64 groups         = (u64{n} + 31u) / 32u;
    CAPTURE(n);
    CHECK(g.z == 1u);
    CHECK(g.x <= 32768u);
    const u64 covered = u64{g.x} * u64{g.y};
    CHECK(covered >= groups);
    if (groups > 0u) CHECK(covered - groups < u64{g.x});
}
} // namespace

TEST_CASE("F16 33b L1: the 2D mesh grid") {
    const std::vector<GridCase> table{{0u, 0u, 0u},          {1u, 1u, 1u},           {31u, 1u, 1u},          {32u, 1u, 1u},
                                      {33u, 2u, 1u},         {65536u, 2048u, 1u},    {1048575u, 32768u, 1u}, {1048576u, 32768u, 1u},
                                      {1048577u, 32768u, 2u}, {4294967295u, 32768u, 4096u}};
    for (const GridCase& c : table) {
        CAPTURE(c.n);
        const ParticleGridArgs g = particleGridArgs(c.n);
        CHECK(g.x == c.x);
        CHECK(g.y == c.y);
        CHECK(g.z == 1u);
        checkGridProperty(c.n);
    }
    for (u32 n = 0u; n <= 1048576u; n += 97u) checkGridProperty(n);
    // Control: the 1D grid {groups, 1, 1} of n = 1048577 would have 32769 threadgroups in a row; the function keeps the bound.
    CHECK(particleGridArgs(1048577u).x != 32769u);
}

TEST_CASE("F16 33b L2: the offset of Particle draw arguments in Particle order lists") {
    CHECK(particleDrawRegionOffset(4096u, true) == 69888u);
    CHECK(particleDrawRegionOffset(4096u, false) == 16384u);
    CHECK(particleDrawRegionOffset(65536u, true) == 1052928u);
    CHECK(particleDrawRegionOffset(65536u, false) == 262144u);
    CHECK(particleDrawRegionOffset(1048576u, true) == 16781568u);
    CHECK(particleDrawRegionOffset(1048576u, false) == 4194304u);
    for (const u32 capacity : {1u, 255u, 256u, 4096u, 65536u, 1048576u}) {
        for (const bool sorted : {true, false}) {
            const u64 end    = sorted ? particleOrderLayout(capacity).bytes : u64{capacity} * 4u;
            const u64 offset = particleDrawRegionOffset(capacity, sorted);
            CAPTURE(capacity);
            CAPTURE(sorted);
            CHECK(offset % 256u == 0u);
            CHECK(offset >= end);
            CHECK(offset - end < 256u);
        }
    }
}

TEST_CASE("F16 33b L3: the particle draw pipeline descriptor") {
    const pipe::PipelineDesc d = particleDrawMeshDesc();
    CHECK(d.kind == pipe::PipelineKind::Mesh);
    CHECK(d.label == "Particle draw");
    CHECK(d.functions[0].empty());
    CHECK(d.functions[1] == "particle_mesh");
    CHECK(d.functions[2] == "particle_fs");
    const pipe::MeshPipelineLimits wantMesh{0u, 32u, 0u, 0u};
    CHECK(d.mesh == wantMesh);
    REQUIRE(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.imageblockSampleLength == OIT_SAMPLE_BYTES);
    CHECK(d.isGeneric());
    CHECK_FALSE(d.allowsFlexibleFallback(true));
    pipe::PipelineDesc specialised = particleDrawMeshDesc();
    specialised.constant(28, pipe::ConstantType::UInt, 9u);
    CHECK_FALSE(specialised.isGeneric());
}

TEST_CASE("F16 33b L4: the view words of the near cull") {
    std::array<float, 16> view{};
    for (size_t i = 0; i < view.size(); ++i) view[i] = static_cast<float>(i);
    GPUParticleParams viewOnly = filled(0x5A);
    const GPUParticleParams untouched = filled(0x5A);
    fillParticleViewParams(viewOnly, view.data(), 0.25f);
    const std::array<u32, 64> got  = wordsOf(viewOnly);
    const std::array<u32, 64> base = wordsOf(untouched);
    CHECK(std::bit_cast<float>(got[16]) == -2.0f);
    CHECK(std::bit_cast<float>(got[17]) == -6.0f);
    CHECK(std::bit_cast<float>(got[18]) == -10.0f);
    CHECK(std::bit_cast<float>(got[19]) == -14.0f);
    CHECK(std::bit_cast<float>(got[27]) == 0.25f);
    for (size_t w = 0; w < 64; ++w) {
        if (w >= 16 && w <= 19) continue;
        if (w == 27) continue;
        CAPTURE(w);
        CHECK(got[w] == base[w]);
    }
    GPUParticleParams sorted = filled(0x5A);
    fillParticleOrderParams(sorted, view.data(), 0.25f);
    const std::array<u32, 64> order = wordsOf(sorted);
    for (const size_t w : {16u, 17u, 18u, 19u, 27u}) {
        CAPTURE(w);
        CHECK(order[w] == got[w]);
    }
    for (size_t w = 0; w < 64; ++w) {
        CAPTURE(w);
        const bool differs = order[w] != got[w];
        CHECK(differs == (w == 39 || w == 42));
    }
    CHECK(order[39] == (0x5A5A5A5Au | PARTICLE_PARAM_SORT));
    CHECK(order[42] == 1024u);
}

TEST_CASE("F16 33b L5: the layout constants and the drawn import") {
    CHECK(TF_PARTICLE_POOL == 6u);
    CHECK(TF_PARTICLE_LIT == 7u);
    CHECK(TF_PARTICLE_ORDER == 8u);
    CHECK(TF_PARTICLE_PARAMS == 9u);
    CHECK(TF_PARTICLE_EMITTERS == 10u);
    for (const u32 slot : {TF_PARTICLE_POOL, TF_PARTICLE_LIT, TF_PARTICLE_ORDER, TF_PARTICLE_PARAMS, TF_PARTICLE_EMITTERS}) {
        CHECK(slot != TF_PARTICLE_DRAW_RANGE);
        CHECK(slot != TF_PARTICLE_DRAWN);
        CHECK(slot != TF_PARAMS);
    }
    const std::array<u32, 4> pd{PD_STATE, PD_ARGS, PD_RANGE, PD_PARAMS};
    for (size_t i = 0; i < pd.size(); ++i) {
        CHECK(pd[i] < PD_BUFFER_BIND_COUNT);
        for (size_t j = i + 1; j < pd.size(); ++j) CHECK(pd[i] != pd[j]);
    }
    CHECK(PARTICLE_DRAWN_WORDS * 4u == 16u);
    rg::RenderGraph g;
    const rg::BufferRef drawn = importParticleDrawn(g);
    REQUIRE(drawn.valid());
    const rg::ResourceNode& node = g.resources().at(drawn.resource);
    CHECK(node.name == "Particle drawn counter");
    CHECK(node.buffer.size == 16u);
    CHECK(node.importFlags == (rg::ImportPerFrame | rg::ImportOutput));
}

// ===== S: TransparencyPassState with the particle term ================================================================================

TEST_CASE("F16 33b S1: an emitter alone makes the pass present") {
    StateUnderTest state;
    state.update(facts(true, 0u, false, true, true));
    CHECK_FALSE(state.wanted());
    CHECK(state.particlesWanted());
    CHECK(state.present());
    CHECK(state.particlesPresent());
    CHECK(state.version() == 1u);
    CHECK(state.presentFrames() == 1u);
    state.updateDraw(false);
    CHECK_FALSE(state.drawEncoded());
    CHECK(state.skippedDraws() == 0u);
    state.updateParticleDraw(true);
    CHECK(state.particleDrawEncoded());
    CHECK(state.skippedDraws() == 0u);
    state.update(facts(true, 0u, false, true, true));
    state.updateDraw(false);
    state.updateParticleDraw(false);
    CHECK_FALSE(state.particleDrawEncoded());
    CHECK(state.skippedDraws() == 1u);
    TransparencyReport report;
    state.fill(report);
    CHECK(report.deferredDraws == 1u);
    CHECK(report.passPresent);
}

TEST_CASE("F16 33b S2: an emitter waits for the pipelines too") {
    StateUnderTest state;
    state.update(facts(true, 0u, false, false, true));
    state.update(facts(true, 0u, false, false, true));
    CHECK_FALSE(state.present());
    CHECK(state.deferredFrames() == 2u);
    state.updateParticleDraw(true);
    CHECK_FALSE(state.particleDrawEncoded());
    CHECK(state.skippedDraws() == 0u);
}

TEST_CASE("F16 33b S3: the version moves with the particle term") {
    StateUnderTest state;
    state.update(facts(true, 0u, false, true, false));
    CHECK(state.version() == 0u);
    state.update(facts(true, 0u, false, true, true));
    CHECK(state.version() == 1u);
    state.update(facts(true, 4u, true, true, true));
    CHECK(state.version() == 1u);
    state.update(facts(true, 4u, true, true, false));
    CHECK(state.version() == 2u);
    state.update(facts(true, 0u, false, true, false));
    CHECK(state.version() == 3u);
}

TEST_CASE("F16 33b S4: without the particle term the accounting is the base's") {
    struct Frame {
        bool wanted;
        bool final;
    };
    const std::array<Frame, 4> sequence{{{true, true}, {true, false}, {false, true}, {true, true}}};
    const std::array<bool, 4> presentWant{true, false, false, true};
    const std::array<u64, 4> versionWant{1u, 2u, 2u, 3u};
    for (const bool explicitFalse : {false, true}) {
        StateUnderTest state;
        for (size_t i = 0; i < sequence.size(); ++i) {
            TransparencyFrameFacts f = facts(true, sequence[i].wanted ? 4u : 0u, sequence[i].wanted, sequence[i].final, false);
            if (explicitFalse) f.particleEmitters = false;
            state.update(f);
            state.updateDraw(false);
            CAPTURE(i);
            CHECK(state.present() == presentWant[i]);
            CHECK(state.version() == versionWant[i]);
        }
        CHECK(state.deferredFrames() == 1u);
        CHECK(state.skippedDraws() == 2u);
    }
    // Control: the particle term is what makes S1's facts present.
    StateUnderTest control;
    control.update(facts(true, 0u, false, true, false));
    CHECK_FALSE(control.present());
}

TEST_CASE("F16 33b S5: not effective means no particle term") {
    StateUnderTest state;
    state.update(facts(false, 0u, false, true, true));
    CHECK_FALSE(state.particlesWanted());
    CHECK_FALSE(state.present());
}

// ===== G: the graph accesses of the particle draw ======================================================================================

namespace {
struct ParticleGraph {
    rg::BufferRef data, lists, pool, particleLists, drawn;
    rg::TextureRef depth, hiz, hdr;
    TransparencyGraphRefs refs;
};

// F16 ticket 35a (the G2 fix): the producer of the two particle resources -- the base's compute "Particle step" writing them at Dispatch,
// or a negative control: a raster "Particle step" writing both at Fragment, a compute one writing the lists at Fragment.
enum class StepVariant { Compute, Raster, FragmentLists };

ParticleGraph buildParticleGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool particles, StepVariant step = StepVariant::Compute) {
    ParticleGraph s;
    g.addPass("Particle step", step == StepVariant::Raster ? rg::PassType::Raster : rg::PassType::Compute, [&](rg::PassBuilder& b) {
        if (step == StepVariant::Raster)
            (void)b.writeColor(b.createTexture("Particle step target", {rg::Format::RGBA16Float, 64, 64}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        const rg::Stages poolAt  = step == StepVariant::Raster ? rg::StageFragment : rg::StageDispatch;
        const rg::Stages listsAt = step == StepVariant::Compute ? rg::StageDispatch : rg::StageFragment;
        s.pool = b.write(b.createBuffer("Particle pool current", {196608}), rg::Usage::ShaderWrite, poolAt);
        s.particleLists = b.write(b.createBuffer("Particle order lists", {69920}), rg::Usage::ShaderWrite, listsAt);
    }, {});
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Meshlet candidates", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageDispatch);
        s.lists = b.write(b.createBuffer("Meshlet frame lists", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(s.data, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
        b.read(s.lists, rg::Usage::IndirectArgs, rg::StageObject | rg::StageMesh);
    }, {});
    g.addPass("Hi-Z final", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hiz = b.write(b.createTexture("Hi-Z history", {rg::Format::R32Float, 640, 360}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData  = s.data;
    draw.frameLists = s.lists;
    draw.hiz        = s.hiz;
    if (particles) {
        s.drawn            = importParticleDrawn(g);
        draw.particlePool  = s.pool;
        draw.particleLists = s.particleLists;
        draw.particleDrawn = s.drawn;
    }
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

StateUnderTest presentWithEmitter() {
    StateUnderTest state;
    state.update(facts(true, 0u, false, true, true));
    return state;
}
} // namespace

TEST_CASE("F16 33b G1: the particle draw's reads and write") {
    const StateUnderTest state = presentWithEmitter();
    REQUIRE(state.present());
    rg::RenderGraph g;
    const ParticleGraph s = buildParticleGraph(g, state, true);
    const int raster      = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    REQUIRE(t.reads.size() >= 2);
    const rg::Access& lists = t.reads[t.reads.size() - 2];
    const rg::Access& pool  = t.reads[t.reads.size() - 1];
    CHECK(lists.resource == s.particleLists.resource);
    CHECK(lists.version == s.particleLists.version);
    CHECK(lists.usage == rg::Usage::IndirectArgs);
    CHECK(lists.stages == (rg::StageObject | rg::StageMesh));
    CHECK((lists.stages & rg::StageVertex) == 0);
    CHECK(pool.resource == s.pool.resource);
    CHECK(pool.version == s.pool.version);
    CHECK(pool.usage == rg::Usage::ShaderRead);
    CHECK(pool.stages == (rg::StageObject | rg::StageMesh));
    REQUIRE_FALSE(t.writes.empty());
    const rg::Access& written = t.writes.back();
    CHECK(written.resource == s.drawn.resource);
    CHECK(written.usage == rg::Usage::ShaderWrite);
    CHECK(written.stages == rg::StageMesh);
    REQUIRE(s.refs.particleDrawn.valid());
    CHECK(s.refs.particleDrawn.resource == s.drawn.resource);
}

TEST_CASE("F16 33b G2: the compiled barriers of the particle draw") {
    const StateUnderTest state = presentWithEmitter();
    rg::RenderGraph g;
    const ParticleGraph s = buildParticleGraph(g, state, true);
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int raster = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const u32 position = c.positionOfPass[static_cast<size_t>(raster)];
    CHECK(hasQueueBarrier(c, position, rg::StageDispatch, rg::StageObject | rg::StageMesh));
    const rg::PassBarriers* here = barriersAt(c, position);
    REQUIRE(here != nullptr);
    bool listsAndPool = false;
    for (const rg::Barrier& b : here->barriers) {
        if (b.scope != rg::BarrierScope::Queue || (b.afterStages & rg::StageDispatch) == 0 ||
            (b.beforeStages & (rg::StageObject | rg::StageMesh)) == 0)
            continue;
        const bool hasLists = std::find(b.resources.begin(), b.resources.end(), s.particleLists.resource) != b.resources.end();
        const bool hasPool  = std::find(b.resources.begin(), b.resources.end(), s.pool.resource) != b.resources.end();
        if (hasLists && hasPool) listsAndPool = true;
    }
    CHECK(listsAndPool);
    // F16 ticket 35a (the G2 fix): the planner fuses every queue barrier of one position into one record (the depth's Fragment producer
    // shares it), so the rule is checked per resource: the producer of the version the pass reads is a compute pass writing at Dispatch
    // only, and the fused queue barrier lists the resource with a Dispatch producer side and an Object | Mesh consumer side.
    const std::vector<u32> particleResources{s.particleLists.resource, s.pool.resource};
    CHECK(producersDispatchOnly(g, raster, particleResources));
    CHECK(queueBarrierCovers(c, raster, particleResources));
    // Negative control of the coverage: the drawn counter is written at the mesh stage and no barrier lists it (checked below).
    CHECK_FALSE(queueBarrierCovers(c, raster, {s.particleLists.resource, s.pool.resource, s.drawn.resource}));
    // Negative controls: a raster "Particle step" writing both at Fragment; a compute one writing the lists at Fragment.
    for (const StepVariant bad : {StepVariant::Raster, StepVariant::FragmentLists}) {
        rg::RenderGraph h;
        const ParticleGraph t = buildParticleGraph(h, state, true, bad);
        const int hr = passIndex(h, "Transparency");
        REQUIRE(hr >= 0);
        CHECK_FALSE(producersDispatchOnly(h, hr, {t.particleLists.resource, t.pool.resource}));
    }
    for (const rg::PassBarriers& pb : c.barriers)
        for (const rg::Barrier& b : pb.barriers)
            CHECK(std::find(b.resources.begin(), b.resources.end(), s.drawn.resource) == b.resources.end());
}

TEST_CASE("F16 33b G3: without the particle refs the declaration is the base's") {
    const StateUnderTest state = presentWithEmitter();
    rg::RenderGraph full;
    rg::RenderGraph bare;
    const ParticleGraph a = buildParticleGraph(full, state, true);
    const ParticleGraph b = buildParticleGraph(bare, state, false);
    const int ia          = passIndex(full, "Transparency");
    const int ib          = passIndex(bare, "Transparency");
    REQUIRE(ia >= 0);
    REQUIRE(ib >= 0);
    const rg::PassNode& withParticles = full.passes()[static_cast<size_t>(ia)];
    const rg::PassNode& without       = bare.passes()[static_cast<size_t>(ib)];
    REQUIRE(withParticles.reads.size() == without.reads.size() + 2u);
    REQUIRE(withParticles.writes.size() == without.writes.size() + 1u);
    for (size_t i = 0; i < without.reads.size(); ++i) {
        CAPTURE(i);
        CHECK(full.resources().at(withParticles.reads[i].resource).name == bare.resources().at(without.reads[i].resource).name);
        CHECK(withParticles.reads[i].usage == without.reads[i].usage);
        CHECK(withParticles.reads[i].stages == without.reads[i].stages);
    }
    for (size_t i = 0; i < without.writes.size(); ++i) {
        CAPTURE(i);
        CHECK(full.resources().at(withParticles.writes[i].resource).name == bare.resources().at(without.writes[i].resource).name);
        CHECK(withParticles.writes[i].usage == without.writes[i].usage);
        CHECK(withParticles.writes[i].stages == without.writes[i].stages);
    }
    CHECK(a.refs.particleDrawn.valid());
    CHECK_FALSE(b.refs.particleDrawn.valid());
}

TEST_CASE("F16 33b G4: an absent pass adds nothing") {
    StateUnderTest notFinal;
    notFinal.update(facts(true, 0u, false, false, true));
    StateUnderTest notEffective;
    notEffective.update(facts(false, 0u, false, true, true));
    for (const StateUnderTest* state : {&notFinal, &notEffective}) {
        REQUIRE_FALSE(state->present());
        rg::RenderGraph g;
        const ParticleGraph s = buildParticleGraph(g, *state, true);
        CHECK_FALSE(s.refs.particleDrawn.valid());
        CHECK(passIndex(g, "Transparency") == -1);
    }
}

// ===== C: the CPU twin of the particle fragment's composite =============================================================================

namespace {
struct TwinFragment {
    ParticleTint tint;
    float        w;
    u32          flags;
    float        z;
};

struct TwinRowResult {
    bool   has;
    OitRow row;
};

// particle_fs's row for a coverage w already computed: the a == 0 discard, particleRow, half rounding of the colour (oitHalfRange first).
TwinRowResult twinRow(const ParticleTint& tint, float w, u32 flags, float z) {
    if (tint.a * w == 0.0f) return TwinRowResult{false, oitEmptyRow()};
    const ParticleRow r = particleRow(tint, w, flags);
    return TwinRowResult{true, OitRow{toHalf(oitHalfRange(r.r)), toHalf(oitHalfRange(r.g)), toHalf(oitHalfRange(r.b)), toHalf(r.t), z}};
}

OitRow roundedRow(const OitRow& r) {
    return OitRow{toHalf(oitHalfRange(r.r)), toHalf(oitHalfRange(r.g)), toHalf(oitHalfRange(r.b)), toHalf(r.t), r.z};
}

struct TwinResult {
    OitRows               rows;
    std::array<float, 3>  rgb;
};

TwinResult twinComposite(const std::vector<TwinFragment>& fragments, float background) {
    OitRows rows{oitEmptyRow(), oitEmptyRow(), oitEmptyRow(), oitEmptyRow()};
    for (const TwinFragment& f : fragments) {
        const TwinRowResult row = twinRow(f.tint, f.w, f.flags, f.z);
        if (!row.has) continue;
        rows    = oitInsert(rows, row.row);
        rows.r0 = roundedRow(rows.r0); // the write-back of particle_fs: the imageblock holds half
        rows.r1 = roundedRow(rows.r1);
        rows.r2 = roundedRow(rows.r2);
        rows.r3 = roundedRow(rows.r3);
    }
    OitAccum acc = oitResolveBegin();
    for (const OitRow* r : {&rows.r0, &rows.r1, &rows.r2, &rows.r3}) acc = oitResolveStep(acc, r->r, r->g, r->b, r->t);
    return TwinResult{rows, {oitCompositeChannel(background, acc.t, acc.r), oitCompositeChannel(background, acc.t, acc.g),
                             oitCompositeChannel(background, acc.t, acc.b)}};
}

bool sameBits(float a, float b) { return std::bit_cast<u32>(a) == std::bit_cast<u32>(b); }
} // namespace

TEST_CASE("F16 33b C1: the composite of 33a's three fragments does not depend on the submission order") {
    const std::array<TwinFragment, 3> frags{{
        {ParticleTint{0.5f, 3.0f, 0.5f, 0.4f}, 0.25f, 0u, 0.05f / 5.0f},
        {ParticleTint{4.0f, 0.5f, 0.5f, 0.6f}, 1.0f, 0u, 0.05f / 7.0f},
        {ParticleTint{0.4f, 0.6f, 5.0f, 0.8f}, 0.5f, EMITTER_FLAG_ADDITIVE, 0.05f / 6.0f},
    }};
    // The float over-composite back to front by depth (reverse-Z: the smaller z is farther).
    std::array<size_t, 3> byDepth{0, 1, 2};
    std::sort(byDepth.begin(), byDepth.end(), [&](size_t a, size_t b) { return frags[a].z < frags[b].z; });
    std::array<float, 3> over{0.25f, 0.25f, 0.25f};
    for (const size_t k : byDepth) {
        const ParticleRow r = particleRow(frags[k].tint, frags[k].w, frags[k].flags);
        over = {r.r + r.t * over[0], r.g + r.t * over[1], r.b + r.t * over[2]};
    }
    std::array<size_t, 3> order{0, 1, 2};
    std::array<float, 3> first{};
    bool haveFirst = false;
    do {
        const std::vector<TwinFragment> submission{frags[order[0]], frags[order[1]], frags[order[2]]};
        const TwinResult got = twinComposite(submission, 0.25f);
        if (!haveFirst) {
            first     = got.rgb;
            haveFirst = true;
        }
        for (size_t c = 0; c < 3; ++c) {
            CAPTURE(order[0]);
            CAPTURE(order[1]);
            CAPTURE(c);
            CHECK(sameBits(got.rgb[c], first[c]));
            const float bound = 4.0f * std::ldexp(1.0f, -11) * over[c] + 1e-6f;
            CHECK(std::abs(got.rgb[c] - over[c]) <= bound);
        }
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("F16 33b C2: the composite depends on the order once rows merge") {
    const auto frag = [](float r, float g, float b, float z) { return TwinFragment{ParticleTint{r, g, b, 0.5f}, 1.0f, 0u, z}; };
    const TwinFragment d09 = frag(0.25f, 0.25f, 0.25f, 0.9f);
    const TwinFragment d08 = frag(0.25f, 0.25f, 0.25f, 0.8f);
    const TwinFragment d07 = frag(0.25f, 0.25f, 0.25f, 0.7f);
    const TwinFragment d06 = frag(0.0f, 0.0f, 1.0f, 0.6f);
    const TwinFragment d055 = frag(1.0f, 0.0f, 0.0f, 0.55f);
    const TwinFragment d05 = frag(0.0f, 1.0f, 0.0f, 0.5f);
    const TwinResult backToFront = twinComposite({d05, d055, d06, d07, d08, d09}, 0.0f);
    CHECK(backToFront.rgb[0] == 0.25f);
    CHECK(backToFront.rgb[1] == 0.234375f);
    CHECK(backToFront.rgb[2] == 0.28125f);
    const TwinResult late = twinComposite({d05, d06, d07, d08, d09, d055}, 0.0f);
    CHECK(late.rgb[0] == 0.234375f);
    CHECK(late.rgb[1] == 0.25f);
    CHECK(late.rgb[2] == 0.28125f);
}

TEST_CASE("F16 33b C3: the rim and the additive row") {
    CHECK_FALSE(particleCovered(1.0f, 0.0f));
    const ParticleTint tint{1.0f, 1.0f, 1.0f, 0.5f};
    CHECK_FALSE(twinRow(tint, particleCoverage(1.0f, 0.0f), 0u, 0.5f).has);
    CHECK_FALSE(twinRow(ParticleTint{1.0f, 1.0f, 1.0f, 0.0f}, 1.0f, 0u, 0.5f).has);
    const TwinResult none = twinComposite({TwinFragment{tint, particleCoverage(1.0f, 0.0f), 0u, 0.5f},
                                           TwinFragment{ParticleTint{1.0f, 1.0f, 1.0f, 0.0f}, 1.0f, 0u, 0.4f}}, 0.375f);
    for (const OitRow* r : {&none.rows.r0, &none.rows.r1, &none.rows.r2, &none.rows.r3}) {
        CHECK(r->r == oitEmptyRow().r);
        CHECK(r->t == oitEmptyRow().t);
        CHECK(r->z == oitEmptyRow().z);
    }
    for (const float v : none.rgb) CHECK(v == 0.375f);
    const TwinRowResult additive = twinRow(ParticleTint{0.4f, 0.6f, 5.0f, 0.8f}, 0.5f, EMITTER_FLAG_ADDITIVE, 0.5f);
    REQUIRE(additive.has);
    CHECK(additive.row.t == 1.0f);
}

// ===== M: the CPU twin of the mesh stage's count ========================================================================================

namespace {
// particle_mesh's count: every threadgroup (gx, gy) of the grid, g = gy * grid.x + gx, 32 threads, entry = g * 32 + t.
template <typename DrawnAt>
u64 twinDrawn(u32 count, const ParticleGridArgs& grid, bool skipGroup, const DrawnAt& drawnAt) {
    u64 sum = 0;
    for (u32 gy = 0; gy < grid.y; ++gy) {
        for (u32 gx = 0; gx < grid.x; ++gx) {
            const u64 g = u64{gy} * grid.x + gx;
            for (u32 t = 0; t < 32u; ++t) {
                const u64 entry = g * 32u + t;
                const bool valid = !(skipGroup && g == 0u) && entry < count && drawnAt(static_cast<u32>(entry));
                if (valid) ++sum;
            }
        }
    }
    return sum;
}
} // namespace

TEST_CASE("F16 33b M1: a 1D grid truncates, the 2D grid does not") {
    const auto always = [](u32) { return true; };
    CHECK(twinDrawn(1048577u, particleGridArgs(1048577u), false, always) == 1048577u);
    CHECK(twinDrawn(1048577u, ParticleGridArgs{32768u, 1u, 1u}, false, always) == 1048576u);
}

TEST_CASE("F16 33b M2: the drawn count of a pool half behind the camera") {
    std::vector<GPUParticle> pool(100);
    for (size_t i = 0; i < pool.size(); ++i) {
        std::memset(&pool[i], 0, sizeof(GPUParticle));
        pool[i].position[2] = i % 2u == 0u ? -1.0f : 1.0f;
    }
    std::vector<u32> identity(100);
    for (size_t i = 0; i < identity.size(); ++i) identity[i] = static_cast<u32>(i);
    std::vector<u32> shuffled = identity;
    const u32 seed            = 33;
    std::mt19937 rng = seededRng(seed);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    const auto drawnThrough = [&](const std::vector<u32>& order) {
        return [&pool, &order](u32 e) {
            const GPUParticle& q = pool[order[e]];
            return particleDrawn(0.0f, 0.0f, -1.0f, 0.0f, q.position[0], q.position[1], q.position[2], 0.05f);
        };
    };
    const ParticleGridArgs grid = particleGridArgs(100u);
    CHECK(twinDrawn(100u, grid, false, drawnThrough(identity)) == 50u);
    CHECK(twinDrawn(100u, grid, false, drawnThrough(shuffled)) == 50u);
    CHECK(twinDrawn(100u, grid, true, drawnThrough(identity)) == 34u);
    u64 evenInFirst32 = 0;
    for (size_t e = 0; e < 32; ++e)
        if (shuffled[e] % 2u == 0u) ++evenInFirst32;
    CHECK(twinDrawn(100u, grid, true, drawnThrough(shuffled)) == 50u - evenInFirst32);
}

TEST_CASE("F16 33b M3: nothing drawn counts nothing") {
    CHECK(twinDrawn(100u, particleGridArgs(100u), false, [](u32) { return false; }) == 0u);
}

// ===== O: the unstaging of ticket 32's order ============================================================================================

namespace {
bool orderModeBodyOk(const std::string& body) {
    return body == "returno.particleSort?ParticleOrderMode::Sorted:ParticleOrderMode::Identity;";
}
} // namespace

TEST_CASE("F16 33b O1: particleOrderMode has no staging line") {
    const std::string code = codeOf("src/renderer/particle_order_reference.cpp");
    const std::string body = bodyAfter(code, "ParticleOrderModeparticleOrderMode(constLaunchOptions&o){");
    REQUIRE_FALSE(body.empty());
    CHECK(orderModeBodyOk(body));
    CHECK_FALSE(orderModeBodyOk("if(!o.particleSortGiven)returnParticleOrderMode::None;" + body));
    LaunchOptions options;
    std::string   error;
    REQUIRE_MESSAGE(parseArgs(finish(rigBase("particles-pool", "600", "0", "600", false), {}), options, error), error);
    CHECK(particleOrderMode(options) == ParticleOrderMode::Sorted);
    LaunchOptions off;
    REQUIRE_MESSAGE(parseArgs(finish(rigBase("particles-pool", "600", "0", "600", false), {"--particle-sort", "off"}), off, error), error);
    CHECK(particleOrderMode(off) == ParticleOrderMode::Identity);
}

TEST_CASE("F16 33b O2: the particle passes have no side effect") {
    CHECK(countOf(codeOf("src/renderer/particle_order_reference.cpp"), "setSideEffect") == 0u);
    CHECK(countOf(codeOf("src/platform/metal/particle_passes.cpp"), "setSideEffect") == 0u);
    CHECK(countOf(std::string("b.setSideEffect();"), "setSideEffect") == 1u);
}

// ===== R: the rigs ======================================================================================================================

TEST_CASE("F16 33b R1: oit-partial-render/particles=1 parses") {
    CHECK(TransparencyValidation::validScenario("oit-partial-render/particles=1"));
    CHECK(TransparencyValidation::validScenario("oit-partial-render/over=1/particles=1"));
    CHECK_FALSE(TransparencyValidation::validScenario("oit-partial-render/particles=1/particles=1"));
    CHECK_FALSE(TransparencyValidation::validScenario("oit-partial-render/particles=0"));
    CHECK_FALSE(TransparencyValidation::validScenario("oit-partial-render/particles"));
    const TransparencyScenarioSpec s = TransparencyValidation::spec("oit-partial-render/particles=1");
    CHECK(s.partialParticles);
    CHECK(s.partialRender);
    CHECK(s.partialBursts == 4u);
    CHECK(s.partialFar);
    CHECK(s.partialNear);
    CHECK_FALSE(TransparencyValidation::spec("oit-partial-render").partialParticles);
}

TEST_CASE("F16 33b R2: the particles-cap rig creates the budget emitter") {
    {
        World w;
        TransparencyValidation bench("oit-partial-render/bursts=0/particles=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        const ComponentArray<ParticleEmitterComponent>& emitters = cecs.getArray<ParticleEmitterComponent>();
        REQUIRE(emitters.size() == 1u);
        const ParticleEmitterComponent& c = emitters.get(emitters.entities()[0]);
        CHECK(c.shape == 2u);
        CHECK(c.shapeExtent == glm::vec3(4.0f, 2.0f, 2.0f));
        CHECK(c.rate == 32768.0f);
        CHECK(c.lifetimeMin == 2.0f);
        CHECK(c.lifetimeMax == 2.0f);
        CHECK(c.gravityScale == 0.0f);
        CHECK(c.sizeStart == 0.0215f);
        CHECK(c.sizeEnd == 0.0215f);
        CHECK(c.colorStart == glm::vec4(1.0f, 1.0f, 1.0f, 0.3f));
        CHECK(c.seed == 61u);
        CHECK(c.flags == 0u);
        CHECK(cecs.getComponent<TransformComponent>(emitters.entities()[0]).position == glm::vec3(0.0f, 1.5f, -4.0f));
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    World control;
    TransparencyValidation plain("oit-partial-render/bursts=0");
    plain.setup(control.ecs, control.scene, control.textures);
    const ECS& cecs = control.ecs;
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    plain.teardown(control.ecs, control.scene);
}

TEST_CASE("F16 33b R3: the late image rigs") {
    CHECK(ParticleValidation::validScenario("particles-image-sparse/late=1"));
    CHECK(ParticleValidation::validScenario("particles-image-dense/late=1"));
    CHECK_FALSE(ParticleValidation::validScenario("particles-image-sparse/late=2"));
    CHECK_FALSE(ParticleValidation::validScenario("particles-image-sparse/late=1/late=1"));
    CHECK_FALSE(ParticleValidation::validScenario("particles-pool/late=1"));
    CHECK_FALSE(ParticleValidation::validScenario("particles-budget/late=1"));
    const ParticleRigSpec late  = ParticleValidation::spec("particles-image-sparse/late=1");
    const ParticleRigSpec plain = ParticleValidation::spec("particles-image-sparse");
    CHECK(late.createFrame == 60u);
    REQUIRE(late.emitters.size() == 3u);
    REQUIRE(plain.emitters.size() == 3u);
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(std::memcmp(&late.emitters[i].component, &plain.emitters[i].component, sizeof(ParticleEmitterComponent)) == 0);
        CHECK(late.emitters[i].component.seed == 21u + static_cast<u32>(i));
    }
    const ParticleRigRun a = runParticleRig("particles-image-sparse/late=1", 120);
    const ParticleRigRun b = runParticleRig("particles-image-sparse", 120);
    REQUIRE(a.pool.size() == 12u);
    REQUIRE(b.pool.size() == 12u);
    CHECK(std::memcmp(a.pool.data(), b.pool.data(), a.pool.size() * sizeof(GPUParticle)) == 0);
    World w;
    ParticleValidation bench("particles-image-sparse/late=1");
    bench.setup(w.ecs, w.scene, w.textures);
    const ECS& cecs = w.ecs;
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    for (u32 i = 1; i <= 60u; ++i) bench.update(ParticleValidation::Step, w.ecs);
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    bench.update(ParticleValidation::Step, w.ecs);
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 3u);
    bench.teardown(w.ecs, w.scene);
}

// ===== P: source pins ===================================================================================================================

namespace {
bool hasWord(const std::string& code, const char* word) { return code.find(word) != std::string::npos; }

bool rasterShaderOk(const std::string& code) {
    if (!eachOnce(code, {"kernelvoidparticle_draw_args(",
                         "constuintcount=min(alive,p.capacity);",
                         "constParticleGridArgsgrid=particleGridArgs(count);",
                         "range[0]=GPUParticleDrawRange{0u,count,alive,0u};",
                         "usingParticleMesh=metal::mesh<ParticleVertexOut,void,PARTICLE_MESH_VERTICES,PARTICLE_MESH_TRIANGLES,topology::triangle>;",
                         "[[mesh]]voidparticle_mesh(ParticleMeshout,",
                         "constuintgroup=tg.y*grid.x+tg.x;",
                         "constboolskipped=p.corrupt==PARTICLE_CORRUPT_SKIP_GROUP&&group==0u;",
                         "constboolinRange=!skipped&&entry<range.count&&p.emitterCount!=0u;",
                         "constGPUParticleq=inRange?pool[order[range.base+entry]]:GPUParticle{};",
                         "constboolvalid=inRange&&particleDrawn(p.viewRow[0],p.viewRow[1],p.viewRow[2],p.viewRow[3],q.position[0],q.position[1],q.position[2],p.nearPlane);",
                         "if(tid==0u)out.set_primitive_count(skipped||group>=groups?0u:PARTICLE_MESH_TRIANGLES);",
                         "constuintemitted=simd_sum(valid?1u:0u);",
                         "if(tid==0u&&emitted!=0u)atomic_fetch_add_explicit(&drawn[0],emitted,memory_order_relaxed);",
                         "fragmentParticleOitOutparticle_fs(ParticleVertexOutin[[stage_in]],OitBlendingArrayib[[imageblock_data]],texture2d<float,access::read>depthCopy[[texture(8)]]){",
                         "if(!particleCovered(in.uv.x,in.uv.y))discard_fragment();",
                         "if(tint.a*w==0.0f)discard_fragment();",
                         "constParticleRowrow=particleRow(tint,w,in.flags);",
                         "rows=oitInsert(rows,f);"}))
        return false;
    if (countOf(code, "oitHalfRange(") != 15u || countOf(code, "discard_fragment()") != 2u || countOf(code, "for(") != 1u ||
        countOf(code, "atomic_fetch_add_explicit(") != 1u)
        return false;
    // Whitespace is gone from `code`: a loop keyword is found by its token shape (`while` anywhere, `do` followed by a brace).
    return !hasWord(code, "while") && !hasWord(code, "do{") && !hasWord(code, ";do") && !hasWord(code, "threadgroup_barrier") &&
           !hasWord(code, "function_constant");
}

bool rasterShaderRawOk(const std::string& raw) {
    std::istringstream in(raw);
    std::string line;
    std::vector<std::string> includes;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (!t.empty() && t[0] == '#') includes.push_back(t);
    }
    const std::vector<std::string> want{"#include <metal_stdlib>",
                                        "#include \"renderer/gpu_types.h\"",
                                        "#include \"renderer/oit_layout.h\"",
                                        "#include \"renderer/oit_rows.h\"",
                                        "#include \"renderer/particle_appearance.h\"",
                                        "#include \"renderer/particle_draw_layout.h\"",
                                        "#include \"renderer/particle_layout.h\"",
                                        "#include \"renderer/particle_light_math.h\"",
                                        "#include \"renderer/particle_fog_math.h\"",
                                        "#include \"renderer/particle_math.h\"",
                                        "#include \"fog_lookup.h\""};
    return includes == want && raw.find("forward_variants") == std::string::npos;
}
} // namespace

TEST_CASE("F16 33b P1: the particle raster module") {
    const std::string raw  = repoText("shaders/particles_raster.metal");
    const std::string code = codeOf("shaders/particles_raster.metal");
    CHECK(rasterShaderRawOk(raw));
    CHECK(rasterShaderOk(code));
    CHECK_FALSE(rasterShaderOk(damage(code, "constuintgroup=tg.y*grid.x+tg.x;", "constuintgroup=tg.x;")));
    CHECK_FALSE(rasterShaderOk(damage(code, "constboolskipped=p.corrupt==PARTICLE_CORRUPT_SKIP_GROUP&&group==0u;",
                                      "constboolskipped=p.corrupt==PARTICLE_CORRUPT_SKIP_GROUP;")));
    CHECK_FALSE(rasterShaderOk(damage(code, "float(half(oitHalfRange(row.r)))", "float(half(row.r))")));
    CHECK_FALSE(rasterShaderOk(damage(code, "rows=oitInsert(rows,f);", "rows=oitInsert(rows,f);threadgroup_barrier(mem_flags::mem_threadgroup);")));
}

namespace {
bool particlePassesOk(const std::string& code, const std::string& raw) {
    if (countOf(raw, "lighting::kernel(\"particle_draw_args\")") != 1) return false;
    const std::string activate = bodyAfter(code, "voidactivate(){");
    if (!inOrderOnce(activate, {"drawOffset=particleDrawRegionOffset(capacity,orderMode==ParticleOrderMode::Sorted);zeroDrawRegion();",
                                "readiness.push_back(drawArgs);"}))
        return false;
    const std::string prepare = bodyAfter(code, "voidprepareFrame(u32slot,u64frameIndex){");
    if (!inOrderOnce(prepare, {"fillParticleOrderParams(params,orderView.data(),orderNear);",
                               "if(orderMode!=ParticleOrderMode::Sorted)fillParticleViewParams(params,orderView.data(),orderNear);",
                               "frameSource=control.sourcePool();", "drawPool=pools[frameSource^1u]->gpuAddress();",
                               "control.recordSlot(slot);"}))
        return false;
    const std::string graph = bodyAfter(code, "voidaddToGraph(rg::RenderGraph&graph){");
    if (countOf(graph, "if(identityLists.valid())orderRef=b.write(identityLists,Usage::ShaderWrite,StageDispatch);") != 1) return false;
    const std::string bind = bodyAfter(code, "voidbindFrame(MetalGraphExecutor&executor){");
    if (countOf(bind, "if(orderMode!=ParticleOrderMode::None)executor.bindBuffer(orderRef,orderLists);") != 1) return false;
    const std::string encode = bodyAfter(code, "voidencode(rg::PassContext&ctx){");
    if (!endsWith(encode, "if(orderMode==ParticleOrderMode::Identity)encodeDrawArgs(encoder);")) return false;
    const std::string order = bodyAfter(code, "voidencodeOrder(rg::PassContext&ctx){");
    if (!endsWith(order, "encodeDrawArgs(encoder);")) return false;
    const std::string args = bodyAfter(code, "voidencodeDrawArgs(MTL4::ComputeCommandEncoder*encoder){");
    if (!inOrderOnce(args, {"kernelState(drawArgs,1u,", "t->setAddress(state->gpuAddress(),PD_STATE);", "t->setAddress(lists+drawOffset,PD_ARGS);",
                            "t->setAddress(lists+drawOffset+PARTICLE_DRAW_RANGE_OFFSET,PD_RANGE);", "t->setAddress(paramsAddress,PD_PARAMS);",
                            "dispatchBarrier(encoder);", "encoder->setArgumentTable(t);", "encoder->setComputePipelineState(argsState);",
                            "encoder->dispatchThreadgroups(MTL::Size::Make(1,1,1),MTL::Size::Make(1,1,1));"}))
        return false;
    const std::string bindings = bodyAfter(code, "ParticlePasses::DrawBindingsParticlePasses::drawBindings()const{");
    return countOf(bindings, "if(!present()||m.orderLists==nullptr)returnb;") == 1;
}
} // namespace

TEST_CASE("F16 33b P2: the particle module's draw arguments") {
    const std::string raw  = repoText("src/platform/metal/particle_passes.cpp");
    const std::string code = codeOf("src/platform/metal/particle_passes.cpp");
    CHECK(particlePassesOk(code, raw));
    CHECK_FALSE(particlePassesOk(damage(code, "t->setAddress(paramsAddress,PD_PARAMS);dispatchBarrier(encoder);encoder->setArgumentTable(t);",
                                        "t->setAddress(paramsAddress,PD_PARAMS);encoder->setArgumentTable(t);"),
                                 raw));
    CHECK_FALSE(particlePassesOk(damage(code, "if(orderMode==ParticleOrderMode::Identity)encodeDrawArgs(encoder);", ""), raw));
    CHECK_FALSE(particlePassesOk(
        damage(code, "if(orderMode!=ParticleOrderMode::Sorted)fillParticleViewParams(params,orderView.data(),orderNear);", ""), raw));
}

namespace {
bool transparencyPassesOk(const std::string& code) {
    const std::string raster = bodyAfter(code, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
    if (!inOrderOnce(raster, {"if(drawEncoded())encodeTransparentDraws(enc);", "if(particleDrawEncoded())encodeParticleDraw(enc);",
                              "enc->setRenderPipelineState(pipelines_.render(handles_[1]));"}))
        return false;
    const std::string prepare =
        bodyAfter(code, "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){");
    if (!inOrderOnce(prepare, {"updateDraw(drawReady());", "updateParticleDraw(particleDrawReady());", "paramsAddress_=present()?"})) return false;
    const std::string graph = bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                              "rg::TextureRefdepth,constTransparencyDrawRefs&draw){");
    if (!inOrderOnce(graph, {"countersRef_=reads.counters;", "reads.particleDrawn=particlesPresent()?importParticleDrawn(graph):rg::BufferRef{};",
                             "particleDrawnRef_=reads.particleDrawn;", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
        return false;
    const std::string bind = bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){");
    if (!inOrderOnce(bind, {"counted_[slot]=present();", "bindParticleFrame(executor,slot);", "if(!present())return;"})) return false;
    const std::string consume = bodyAfter(code, "voidTransparencyPasses::consume(u32slot){");
    if (!endsWith(consume, "consumeParticle(slot);")) return false;
    const std::string dtor = bodyAfter(code, "TransparencyPasses::~TransparencyPasses(){");
    if (countOf(dtor, "releaseParticles();") != 1) return false;
    return countOf(code, "encodeParticleDraw(") == 1 && countOf(code, "newBuffer(") == 1;
}
} // namespace

TEST_CASE("F16 33b P3: the Transparency module hooks the particle draw") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    CHECK(transparencyPassesOk(code));
    CHECK_FALSE(transparencyPassesOk(damage(code, "if(particleDrawEncoded())encodeParticleDraw(enc);enc->setRenderPipelineState(pipelines_.render(handles_[1]));",
                                            "enc->setRenderPipelineState(pipelines_.render(handles_[1]));if(particleDrawEncoded())encodeParticleDraw(enc);")));
    CHECK_FALSE(transparencyPassesOk(damage(code, "bindParticleFrame(executor,slot);if(!present())return;",
                                            "if(!present())return;bindParticleFrame(executor,slot);")));
    CHECK_FALSE(transparencyPassesOk(damage(code, "updateParticleDraw(particleDrawReady());", "")));
}

namespace {
bool particleDrawFileOk(const std::string& code) {
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeParticleDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(draw, {"rasterTable_->setAddress(litFrameAddress_,MR_FRAME);", "rasterTable_->setAddress(b.pool,TF_PARTICLE_POOL);",
                            "rasterTable_->setAddress(b.order,TF_PARTICLE_ORDER);", "rasterTable_->setAddress(b.params,TF_PARTICLE_PARAMS);",
                            "rasterTable_->setAddress(b.emitters,TF_PARTICLE_EMITTERS);", "rasterTable_->setAddress(b.range,TF_PARTICLE_DRAW_RANGE);",
                            "rasterTable_->setAddress(drawn->gpuAddress(),TF_PARTICLE_DRAWN);", "metal_state::setDepthStencil(enc,depthTest_);",
                            "metal_state::setViewport(enc,MTL::Viewport{0.0,0.0,double(regionWidth_),double(regionHeight_),0.0,1.0});",
                            "enc->setRenderPipelineState(pso);",
                            "enc->setArgumentTable(rasterTable_,MTL::RenderStageObject|MTL::RenderStageMesh|MTL::RenderStageFragment);",
                            "enc->drawMeshThreadgroups(b.args,MTL::Size::Make(0,0,0),MTL::Size::Make(PARTICLE_GROUP,1,1));"}))
        return false;
    if (code.find("setFrontFacingWinding") != std::string::npos || code.find("setCullMode") != std::string::npos) return false;
    const std::string request = bodyAfter(code, "voidTransparencyPasses::requestParticles(boolloading){");
    if (!startsWith(request, "requestAll(loading);") || countOf(request, "particleMesh_=pipelines_.request(particleDrawMeshDesc(),loading);") != 1 ||
        !endsWith(request, "if(loading)pipelines_.waitReady(particleMesh_);"))
        return false;
    const std::string bind = bodyAfter(code, "voidTransparencyPasses::bindParticleFrame(MetalGraphExecutor&executor,u32slot){");
    if (!startsWith(bind, "particleCounted_[slot]=particleDrawEncoded();if(!particlesPresent())return;")) return false;
    const std::string ready = bodyAfter(code, "boolTransparencyPasses::particleDrawReady()const{");
    return countOf(ready, "pipelines_.isFinal(particleMesh_)&&pipelines_.render(particleMesh_)!=nullptr") == 1;
}
} // namespace

TEST_CASE("F16 33b P4: the particle draw's encoding") {
    const std::string code = codeOf("src/platform/metal/transparency_passes_particles.cpp");
    CHECK(particleDrawFileOk(code));
    CHECK_FALSE(particleDrawFileOk(damage(code, "MTL::Size::Make(0,0,0),MTL::Size::Make(PARTICLE_GROUP,1,1)",
                                          "MTL::Size::Make(32,1,1),MTL::Size::Make(PARTICLE_GROUP,1,1)")));
    CHECK_FALSE(particleDrawFileOk(damage(code, "enc->setRenderPipelineState(pso);",
                                          "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);enc->setRenderPipelineState(pso);")));
}

namespace {
bool lanesOk(const std::string& oit, const std::string& particles) {
    const std::string prepare = bodyAfter(oit, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    if (!inOrderOnce(prepare, {"shadows_->prewarmCoverageMap(false);", "if(particles_&&particles_->capacity()!=0u)transparency_->requestParticles(false);",
                               "noteF16ActivationAllocations(allocationsBefore,true);", "facts.forcePresent=",
                               "facts.particleEmitters=particles_&&particles_->present();", "transparency_->prepareFrame(facts,params);"}))
        return false;
    const std::string add = bodyAfter(oit, "voidEngine::addF16TransparencyPasses(){");
    if (!inOrderOnce(add, {"draw.sceneLists=renderer_->frameListsRef();",
                           "if(particles_&&transparency_->particlesPresent()){constParticlePasses::DrawRefsparticle=particles_->drawRefs();",
                           "draw.particlePool=particle.pool;draw.particleLists=particle.lists;}",
                           "visibility_->replaceColor(transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw));"}))
        return false;
    const std::string note = bodyAfter(oit, "voidEngine::noteF16TransparencyFrame(){");
    if (!endsWith(note, "f16Gate_.frame(store_->blendedInstanceCount(),transparency_->present()&&transparency_->wanted(),!shadows_||shadows_->coverageSunReady());") ||
        countOf(oit, "f16Gate_.frame(") != 1)
        return false;
    const std::string init = bodyAfter(particles, "voidEngine::initF16Particles(){");
    if (!endsWith(init, "if(transparency_)transparency_->setParticleSource(particles_.get());")) return false;
    const std::string load = bodyAfter(particles, "voidEngine::loadF16Particles(){");
    if (!inOrderOnce(load, {"if(particles_)particles_->loadScene(*ecs_);",
                            "if(particles_&&mesh_&&particles_->capacity()!=mesh_->particleCapacity())mesh_->setParticleCapacity(particles_->capacity());",
                            "if(particles_&&transparency_&&particles_->capacity()!=0u)transparency_->requestParticles(true);"}))
        return false;
    const std::string sync = bodyAfter(particles, "voidEngine::syncF16Particles(floatdt){");
    if (!endsWith(sync, "if(mesh_&&particles_->capacity()!=mesh_->particleCapacity())mesh_->setParticleCapacity(particles_->capacity());")) return false;
    const std::string report = bodyAfter(particles, "voidEngine::fillF16ParticleReport(ParticlesReport&report)const{");
    if (countOf(report, "if(transparency_)report.drawnLast=transparency_->particleDrawnLast();") != 1) return false;
    return countOf(particles, "setParticleCapacity(") == 2;
}
} // namespace

TEST_CASE("F16 33b P5: the lanes") {
    const std::string oit       = codeOf("src/app/engine_f16_oit.cpp");
    const std::string particles = codeOf("src/app/engine_f16_particles.cpp");
    CHECK(lanesOk(oit, particles));
    CHECK_FALSE(lanesOk(oit, damage(particles, "transparency_->requestParticles(true);", "transparency_->requestParticles(false);")));
    CHECK_FALSE(lanesOk(oit, damage(particles, "if(mesh_&&particles_->capacity()!=mesh_->particleCapacity())mesh_->setParticleCapacity(particles_->capacity());", "")));
    CHECK_FALSE(lanesOk(damage(damage(oit, "facts.particleEmitters=particles_&&particles_->present();", ""), "transparency_->prepareFrame(facts,params);",
                                "transparency_->prepareFrame(facts,params);facts.particleEmitters=particles_&&particles_->present();"),
                        particles));
    CHECK_FALSE(lanesOk(damage(oit, "transparency_->present()&&transparency_->wanted(),", "transparency_->present(),"), particles));
}
