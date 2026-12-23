// F16 ticket 35a: the particle lighting (PAR-5), engine side, on the CPU.
// L1-L6 the portable contract (the model, the slots, the kernel descriptors, the step constants, the lit-scene rule, readiness and key),
// G1-G3 the graph declaration of "Particle lighting" and the Transparency pass's lit read, D1 the lit dump, R1-R5 the lit rigs and the
// launcher, P1-P5 source scans of the shaders, the host code and the lanes.  Every expected value is typed from the ticket, decisions 08 /
// 12 or the brief (.scratch/f16/briefs/35a.md); none is produced by the code under test.  No GPU, no shader compile.
#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_draw_layout.h"
#include "renderer/particle_draw_rules.h"
#include "renderer/particle_light_layout.h"
#include "renderer/particle_light_math.h"
#include "renderer/particle_light_rules.h"
#include "renderer/particle_order_reference.h"
#include "renderer/scene_extract.h"
#include "renderer/transparency_bindings.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/scenario_catalogue.h"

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
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- helpers (copies of tests/test_particle_raster.cpp) --------------------------------------------------------------------------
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

bool hasWord(const std::string& code, const char* word) { return code.find(word) != std::string::npos; }

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The fixtures name their seeds; a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// |a - b| <= rel |b|.
bool relNear(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

// F16 ticket 35a (the G2 fix of 33b): the pass that wrote the version of `resource` that `pass` reads, with its type and the stages of
// that write; pass = -1 when `pass` does not read `resource` or no pass wrote that version.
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

// The queue barrier at `pass`'s position lists every resource with a Dispatch producer side and an Object | Mesh consumer side (the
// planner fuses all queue barriers of one position into one record: barrier_plan.cpp, Collector).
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

struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
    using TransparencyPassState::updateDraw;
    using TransparencyPassState::updateParticleDraw;
};

TransparencyFrameFacts facts(bool effective, u32 blended, bool listRuns, bool final, bool emitters) {
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = blended;
    f.listRuns         = listRuns;
    f.pipelinesFinal   = final;
    f.particleEmitters = emitters;
    return f;
}

StateUnderTest presentWithEmitter() {
    StateUnderTest state;
    state.update(facts(true, 0u, false, true, true));
    return state;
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

TEST_CASE("F16 35a L1: the model") {
    // (a) the unshadowed sun term E / (4 pi) of the ticket (E = 10), the shadowed particle's exact zero, E_sun = 0.
    CHECK(relNear(static_cast<double>(particleLightChannel(10.0f, 1.0f, 0.0f)), 0.7957747154594767, 1e-6));
    CHECK(particleLightChannel(10.0f, 0.0f, 0.0f) == 0.0f);
    CHECK(std::bit_cast<u32>(particleLightChannel(10.0f, 0.0f, 0.0f)) == std::bit_cast<u32>(0.0f));
    CHECK(particleLightChannel(0.0f, 1.0f, 0.5f) == 0.5f);
    // (b) the order-0 radiance of a constant field E = pi L is L.
    const float e = 1.5707964f;
    CHECK(relNear(static_cast<double>(particleAxisMean(e, e, e, e, e, e)), 0.5, 1e-6));
    CHECK(relNear(static_cast<double>(particleAxisMean(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)), 1.1140846016432675, 1e-6));
    // (c) the identity of an unlit emitter: bits of the base colour.
    std::vector<float> values{0.9f, 4.0f, 1e-30f, 0.0f};
    std::mt19937 rng = seededRng(35u);
    std::uniform_real_distribution<float> dist(0.0f, 8.0f);
    values.reserve(values.size() + 4096u);
    for (u32 i = 0; i < 4096u; ++i) values.push_back(dist(rng));
    u32 identical = 0u;
    for (const float c : values) identical += std::bit_cast<u32>(particleShadedColour(c, 0.123f, false, 0.0f)) == std::bit_cast<u32>(c) ? 1u : 0u;
    CHECK(identical == static_cast<u32>(values.size()));
    // (d) the furnace's C = 0.9 x 0.5 and the emissive term.
    CHECK(particleShadedColour(0.9f, 0.5f, true, 0.0f) == 0.45f);
    CHECK(particleShadedColour(0.5f, 0.5f, true, 1.0f) == 0.75f);
    CHECK(particleShadedColour(0.5f, 0.5f, false, 1.0f) == 1.0f);
}

TEST_CASE("F16 35a L2: the layout") {
    CHECK(PL_PARAMS == 0u);
    CHECK(PL_EMITTERS == 1u);
    CHECK(PL_POOL == 2u);
    CHECK(PL_STATE == 3u);
    CHECK(PL_LIT == 4u);
    CHECK(PL_PROBE_GRID == 5u);
    CHECK(PL_PROBE_STATES == 6u);
    CHECK(PL_SLOT_COUNT == 7u);
    CHECK(PL_INSTANCES == 8u);
    CHECK(PL_TLAS == 9u);
    CHECK(PL_IFT == 10u);
    CHECK(PL_BUFFER_BIND_COUNT == 11u);
    CHECK(PL_TEX_IRRADIANCE == 0u);
    CHECK(PL_TEX_MOMENTS == 1u);
    CHECK(PL_TEXTURE_BIND_COUNT == 2u);
    CHECK(PARTICLE_LIGHT_GROUP == 64u);
    CHECK(relNear(static_cast<double>(PARTICLE_INV_FOUR_PI), 0.07957747154594767, 1e-7));
    CHECK(relNear(static_cast<double>(PARTICLE_INV_SIX_PI), 0.05305164769729845, 1e-7));
    CHECK(PARTICLE_SUN_TRACE_DISTANCE == 1.0e6f);
    CHECK(TF_PARTICLE_LIT == 7u);
    CHECK(sizeof(GPUParticleLit) == 16u);
}

TEST_CASE("F16 35a L3: the kernel descriptors") {
    const pipe::PipelineDesc plain = particleLightKernelDesc(false);
    CHECK(plain.kind == pipe::PipelineKind::Compute);
    CHECK(plain.label == "particle_light");
    CHECK(plain.functions[0] == "particle_light");
    CHECK(plain.functions[1].empty());
    CHECK(plain.functions[2].empty());
    CHECK(plain.linkedFunctions.empty());
    CHECK(plain.constantCount == 0u);
    CHECK(plain.colorCount == 0u);
    CHECK(plain.imageblockSampleLength == 0u);
    const pipe::PipelineDesc traced = particleLightKernelDesc(true);
    CHECK(traced.kind == pipe::PipelineKind::Compute);
    CHECK(traced.label == "particle_light_rt");
    CHECK(traced.functions[0] == "particle_light_rt");
    REQUIRE(traced.linkedFunctions.size() == 1u);
    CHECK(traced.linkedFunctions[0] == "rt_alpha_lite");
}

namespace {
GPULight makeLight(u32 type, const std::array<float, 3>& direction, const std::array<float, 3>& colour, float intensity) {
    GPULight l{};
    l.type = type;
    for (size_t i = 0; i < 3; ++i) {
        l.direction[i] = direction[i];
        l.color[i]     = colour[i];
    }
    l.intensity = intensity;
    return l;
}

// normalize(0.2, -1, 0.1) in double, cast to float (the sun of particles-lit-sun).
std::array<float, 3> sunTravelDirection() {
    const double length = std::sqrt(0.2 * 0.2 + 1.0 + 0.1 * 0.1);
    return {static_cast<float>(0.2 / length), static_cast<float>(-1.0 / length), static_cast<float>(0.1 / length)};
}
} // namespace

TEST_CASE("F16 35a L4: the lighting words of the step constants") {
    const std::array<float, 3> env{0.5f, 0.25f, 0.125f};
    const std::vector<GPULight> lights{makeLight(LIGHT_POINT, {0.0f, -1.0f, 0.0f}, {5.0f, 5.0f, 5.0f}, 7.0f),
                                       makeLight(LIGHT_DIRECTIONAL, sunTravelDirection(), {1.0f, 1.0f, 1.0f}, 10.0f),
                                       makeLight(LIGHT_DIRECTIONAL, {0.0f, -1.0f, 0.0f}, {2.0f, 2.0f, 2.0f}, 3.0f)};
    GPUParticleParams p = filled(0xAB);
    fillParticleLightParams(p, lights, env, true, false);
    // sunDirection = minus the travel direction of the FIRST directional light (towards the sun), normalised.
    CHECK(std::fabs(static_cast<double>(p.sunDirection[0]) - -0.19518001458970663) <= 1e-6);
    CHECK(std::fabs(static_cast<double>(p.sunDirection[1]) - 0.9759000729485332) <= 1e-6);
    CHECK(std::fabs(static_cast<double>(p.sunDirection[2]) - -0.09759000729485332) <= 1e-6);
    CHECK(p.sunIrradiance[0] == 10.0f);
    CHECK(p.sunIrradiance[1] == 10.0f);
    CHECK(p.sunIrradiance[2] == 10.0f);
    CHECK(p.environment[0] == 0.5f);
    CHECK(p.environment[1] == 0.25f);
    CHECK(p.environment[2] == 0.125f);
    CHECK(p.flags == 0xABABABAFu);
    const std::array<u32, 64> w = wordsOf(p);
    for (size_t i = 0; i < w.size(); ++i) {
        CAPTURE(i);
        const bool changed = (i >= 24u && i <= 26u) || (i >= 28u && i <= 30u) || (i >= 32u && i <= 34u) || i == 39u;
        if (changed) continue;
        CHECK(w[i] == 0xABABABABu);
    }
    // The flags with each (sunRay, gi) from a zero record.
    GPUParticleParams zero = filled(0x00);
    fillParticleLightParams(zero, lights, env, true, false);
    CHECK(zero.flags == 4u);
    zero = filled(0x00);
    fillParticleLightParams(zero, lights, env, false, true);
    CHECK(zero.flags == 8u);
    zero = filled(0x00);
    fillParticleLightParams(zero, lights, env, true, true);
    CHECK(zero.flags == 12u);
    zero = filled(0x00);
    fillParticleLightParams(zero, lights, env, false, false);
    CHECK(zero.flags == 0u);
    // Without a directional light: no sun, the environment is still written.
    const std::vector<GPULight> pointOnly{lights[0]};
    GPUParticleParams noSun = filled(0xAB);
    fillParticleLightParams(noSun, pointOnly, env, false, false);
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(noSun.sunDirection[i] == 0.0f);
        CHECK(noSun.sunIrradiance[i] == 0.0f);
        CHECK(noSun.environment[i] == env[i]);
    }
    // A zero-direction directional light listed before the real one is the first directional: no sun.
    const std::vector<GPULight> zeroFirst{makeLight(LIGHT_DIRECTIONAL, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 10.0f), lights[1]};
    GPUParticleParams zeroSun = filled(0xAB);
    fillParticleLightParams(zeroSun, zeroFirst, env, false, false);
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(zeroSun.sunDirection[i] == 0.0f);
        CHECK(zeroSun.sunIrradiance[i] == 0.0f);
    }
}

TEST_CASE("F16 35a L5: the lit scene rule") {
    ECS ecs;
    const ECS& cecs = ecs;
    CHECK_FALSE(particleSceneLit(cecs));
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    ParticleEmitterComponent unlit;
    unlit.flags = EMITTER_FLAG_ADDITIVE;
    const EntityID a = ecs.createEntity();
    ecs.addComponent(a, ParticleEmitterComponent(unlit));
    CHECK_FALSE(particleSceneLit(cecs));
    ParticleEmitterComponent lit;
    lit.flags = EMITTER_FLAG_LIT;
    const EntityID b = ecs.createEntity();
    ecs.addComponent(b, ParticleEmitterComponent(lit));
    const size_t before = cecs.getArray<ParticleEmitterComponent>().size();
    CHECK(particleSceneLit(cecs));
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == before);
    ecs.destroyEntity(b);
    CHECK_FALSE(particleSceneLit(cecs));
}

TEST_CASE("F16 35a L6: readiness and key") {
    CHECK(particleLightReady(false, false));
    CHECK_FALSE(particleLightReady(true, false));
    CHECK(particleLightReady(true, true));
    CHECK(particleLightKey(false, true, true) == 0u);
    CHECK(particleLightKey(true, false, false) == 1u);
    CHECK(particleLightKey(true, true, false) == 3u);
    CHECK(particleLightKey(true, false, true) == 5u);
    CHECK(particleLightKey(true, true, true) == 7u);
}

// ===== G: the graph declaration =========================================================================================================

namespace {
struct LightGraph {
    rg::BufferRef  pool, state, tlas, lit, written;
    rg::TextureRef irradiance, moments;
    rg::BufferRef  states;
    u32            traceRuns = 0;
};

enum class WithGi { No, Yes };
enum class WithTrace { No, Yes };

// "Particle step" (pool 196608 B, state 16 B), "DDGI atlases" (states buffer and the two current atlases), "RT build" (a TLAS
// stand-in), then the real declareParticleLightPass.
LightGraph buildLightGraph(rg::RenderGraph& g, WithGi gi, WithTrace trace) {
    LightGraph s;
    g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.pool  = b.write(b.createBuffer("Particle pool current", {196608}), rg::Usage::ShaderWrite, rg::StageDispatch);
        s.state = b.write(b.createBuffer("Particle state", {16}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("DDGI atlases", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.states     = b.write(b.createBuffer("DDGI states", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
        s.irradiance = b.write(b.createTexture("DDGI current irradiance", {rg::Format::RGBA32Float, 64, 64}), rg::Usage::ShaderWrite,
                               rg::StageDispatch);
        s.moments    = b.write(b.createTexture("DDGI current distance", {rg::Format::RG32Float, 64, 64}), rg::Usage::ShaderWrite,
                               rg::StageDispatch);
    }, {});
    g.addPass("RT build", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.tlas = b.write(b.createBuffer("RT TLAS stand-in", {1024}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    s.lit = importParticleLitRecords(g, 65536);
    ParticleLightGraphInputs in;
    in.pool  = s.pool;
    in.state = s.state;
    in.lit   = s.lit;
    if (gi == WithGi::Yes) {
        in.probeStates = s.states;
        in.irradiance  = s.irradiance;
        in.moments     = s.moments;
    }
    if (trace == WithTrace::Yes) {
        in.traceReads = [&s](rg::PassBuilder& b) {
            ++s.traceRuns;
            b.read(s.tlas, rg::Usage::ShaderRead, rg::StageDispatch);
        };
    }
    s.written = declareParticleLightPass(g, in, {});
    return s;
}

bool readsAt(const rg::PassNode& n, u32 resource, rg::Stages stages) {
    for (const rg::Access& r : n.reads)
        if (r.resource == resource) return r.usage == rg::Usage::ShaderRead && r.stages == stages;
    return false;
}
} // namespace

TEST_CASE("F16 35a G1: the pass declaration") {
    {
        rg::RenderGraph g;
        const LightGraph s = buildLightGraph(g, WithGi::No, WithTrace::No);
        const int idx      = passIndex(g, "Particle lighting");
        REQUIRE(idx >= 0);
        const rg::PassNode& n = g.passes()[static_cast<size_t>(idx)];
        CHECK(n.type == rg::PassType::Compute);
        REQUIRE(n.reads.size() == 2u);
        CHECK(readsAt(n, s.pool.resource, rg::StageDispatch));
        CHECK(readsAt(n, s.state.resource, rg::StageDispatch));
        CHECK(n.reads[0].version == s.pool.version);
        CHECK(n.reads[1].version == s.state.version);
        REQUIRE(n.writes.size() == 1u);
        CHECK(n.writes[0].resource == s.lit.resource);
        CHECK(n.writes[0].usage == rg::Usage::ShaderWrite);
        CHECK(n.writes[0].stages == rg::StageDispatch);
        CHECK(n.writes[0].version == 1u);
        CHECK(s.written.resource == s.lit.resource);
        CHECK(s.written.version == 1u);
        CHECK(s.traceRuns == 0u);
        // (d) the import: persistent (ImportOutput, not per frame), 65536 bytes.
        const rg::ResourceNode& imported = g.resources().at(s.lit.resource);
        CHECK(imported.imported);
        CHECK((imported.importFlags & rg::ImportOutput) != 0u);
        CHECK((imported.importFlags & rg::ImportPerFrame) == 0u);
        CHECK(imported.buffer.size == 65536u);
        CHECK(imported.name == "Particle lit records");
    }
    {
        rg::RenderGraph g;
        const LightGraph s = buildLightGraph(g, WithGi::Yes, WithTrace::No);
        const int idx      = passIndex(g, "Particle lighting");
        REQUIRE(idx >= 0);
        const rg::PassNode& n = g.passes()[static_cast<size_t>(idx)];
        CHECK(n.reads.size() == 5u);
        CHECK(readsAt(n, s.pool.resource, rg::StageDispatch));
        CHECK(readsAt(n, s.state.resource, rg::StageDispatch));
        CHECK(readsAt(n, s.states.resource, rg::StageDispatch));
        CHECK(readsAt(n, s.irradiance.resource, rg::StageDispatch));
        CHECK(readsAt(n, s.moments.resource, rg::StageDispatch));
    }
    {
        rg::RenderGraph g;
        const LightGraph s = buildLightGraph(g, WithGi::No, WithTrace::Yes);
        const int idx      = passIndex(g, "Particle lighting");
        REQUIRE(idx >= 0);
        const rg::PassNode& n = g.passes()[static_cast<size_t>(idx)];
        CHECK(readsAt(n, s.tlas.resource, rg::StageDispatch));
        CHECK(s.traceRuns == 1u);
        CHECK(n.reads.size() == 3u);
    }
}

namespace {
enum class LightMode { None, Read, Unread, Raster };

struct LitGraph {
    rg::BufferRef  data, lists, pool, state, order, lit, written, drawn;
    rg::TextureRef depth, hiz, hdr;
    TransparencyGraphRefs refs;
};

// 33b's buildParticleGraph with the real particle declarations: the imports of the module (ImportContentsDefined | ImportOutput), a compute
// "Particle step" writing the pool and the state at Dispatch, the real "Particle order" and (Read / Unread) "Particle lighting".  Raster
// declares the lighting by hand as a raster pass writing the records at Fragment (a control).
LitGraph buildLitGraph(rg::RenderGraph& g, const TransparencyPassState& state, LightMode mode) {
    LitGraph s;
    const rg::BufferRef poolImport  = g.importBuffer("Particle pool current", rg::BufferDesc{196608}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef stateImport = g.importBuffer("Particle state", rg::BufferDesc{16}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef listsImport = g.importBuffer("Particle order lists", rg::BufferDesc{69920}, rg::ImportContentsDefined | rg::ImportOutput);
    if (mode != LightMode::None) s.lit = importParticleLitRecords(g, 65536);
    g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.pool  = b.write(poolImport, rg::Usage::ShaderWrite, rg::StageDispatch);
        s.state = b.write(stateImport, rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    s.order = declareParticleOrderPass(g, s.pool, s.state, listsImport, {});
    if (mode == LightMode::Read || mode == LightMode::Unread) {
        ParticleLightGraphInputs in;
        in.pool   = s.pool;
        in.state  = s.state;
        in.lit    = s.lit;
        s.written = declareParticleLightPass(g, in, {});
    }
    if (mode == LightMode::Raster) {
        g.addPass(std::string(f16::pass::kParticleLighting), rg::PassType::Raster, [&](rg::PassBuilder& b) {
            (void)b.writeColor(b.createTexture("Particle lighting target", {rg::Format::RGBA16Float, 64, 64}), 0, rg::LoadIntent::Clear,
                               rg::ClearValue{});
            s.written = b.write(s.lit, rg::Usage::ShaderWrite, rg::StageFragment);
        }, {});
    }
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
    draw.sceneData     = s.data;
    draw.frameLists    = s.lists;
    draw.hiz           = s.hiz;
    s.drawn            = importParticleDrawn(g);
    draw.particlePool  = s.pool;
    draw.particleLists = s.order;
    draw.particleDrawn = s.drawn;
    if (mode == LightMode::Read || mode == LightMode::Raster) draw.particleLit = s.written;
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

bool stepPinOk(const std::string& code) {
    const std::string graph = bodyAfter(code, "voidaddToGraph(rg::RenderGraph&graph){");
    return inOrderOnce(graph, {"graph.addPass(std::string(f16::pass::kParticleStep),PassType::Compute,",
                               "currentRef=b.write(currentRef,Usage::ShaderWrite,StageDispatch);",
                               "orderRef=declareParticleOrderPass(graph,currentRef,stateRef,lists,"});
}
} // namespace

TEST_CASE("F16 35a G2: the Transparency read of the lit records") {
    const StateUnderTest state = presentWithEmitter();
    REQUIRE(state.present());
    rg::RenderGraph g;
    const LitGraph s = buildLitGraph(g, state, LightMode::Read);
    const int tr     = passIndex(g, "Transparency");
    REQUIRE(tr >= 0);
    // (a) one read of the lit ref, ShaderRead, Object | Mesh only.
    const rg::PassNode& t = g.passes()[static_cast<size_t>(tr)];
    int                 litReads = 0;
    for (const rg::Access& r : t.reads) {
        if (r.resource != s.written.resource) continue;
        ++litReads;
        CHECK(r.version == s.written.version);
        CHECK(r.usage == rg::Usage::ShaderRead);
        CHECK(r.stages == (rg::StageObject | rg::StageMesh));
        CHECK((r.stages & rg::StageVertex) == 0);
    }
    CHECK(litReads == 1);
    // (b) the producers of the three resources are compute passes writing at Dispatch only.
    const std::vector<u32> three{s.order.resource, s.pool.resource, s.written.resource};
    CHECK(producersDispatchOnly(g, tr, three));
    CHECK(producerOf(g, tr, s.order.resource).pass == passIndex(g, "Particle order"));
    CHECK(producerOf(g, tr, s.pool.resource).pass == passIndex(g, "Particle step"));
    CHECK(producerOf(g, tr, s.written.resource).pass == passIndex(g, "Particle lighting"));
    // (c) the fused queue barrier of the compiled graph covers the three.
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    CHECK(queueBarrierCovers(c, tr, three));
    // (d) the hand-declared step mirrors the engine's compute step (the canary makes the pin false).
    const std::string code = codeOf("src/platform/metal/particle_passes.cpp");
    CHECK(stepPinOk(code));
    CHECK_FALSE(stepPinOk(damage(code, "currentRef=b.write(currentRef,Usage::ShaderWrite,StageDispatch);",
                                 "currentRef=b.write(currentRef,Usage::ShaderWrite,StageFragment);")));
    // (e) control: a raster "Particle lighting" writing the records at Fragment.
    rg::RenderGraph h;
    const LitGraph  r = buildLitGraph(h, state, LightMode::Raster);
    const int       hr = passIndex(h, "Transparency");
    REQUIRE(hr >= 0);
    CHECK_FALSE(producersDispatchOnly(h, hr, {r.order.resource, r.pool.resource, r.written.resource}));
    // (f) control of queueBarrierCovers: the lighting pass is declared but the Transparency pass does not read its records.
    rg::RenderGraph u;
    const LitGraph  q  = buildLitGraph(u, state, LightMode::Unread);
    const int       tu = passIndex(u, "Transparency");
    REQUIRE(tu >= 0);
    const rg::CompiledGraph c2 = rg::compile(u);
    REQUIRE(c2.ok);
    CHECK_FALSE(queueBarrierCovers(c2, tu, {q.order.resource, q.pool.resource, q.written.resource}));
    CHECK(queueBarrierCovers(c2, tu, {q.order.resource, q.pool.resource}));
}

TEST_CASE("F16 35a G3: without the lit ref the declaration is the base's") {
    const StateUnderTest state = presentWithEmitter();
    rg::RenderGraph none;
    rg::RenderGraph unread;
    const LitGraph  a = buildLitGraph(none, state, LightMode::None);
    const LitGraph  b = buildLitGraph(unread, state, LightMode::Unread);
    const int       ia = passIndex(none, "Transparency");
    const int       ib = passIndex(unread, "Transparency");
    REQUIRE(ia >= 0);
    REQUIRE(ib >= 0);
    const rg::PassNode& reference = none.passes()[static_cast<size_t>(ia)];
    const rg::PassNode& candidate = unread.passes()[static_cast<size_t>(ib)];
    REQUIRE(candidate.reads.size() == reference.reads.size());
    REQUIRE(candidate.writes.size() == reference.writes.size());
    for (size_t i = 0; i < reference.reads.size(); ++i) {
        CAPTURE(i);
        CHECK(unread.resources().at(candidate.reads[i].resource).name == none.resources().at(reference.reads[i].resource).name);
        CHECK(candidate.reads[i].usage == reference.reads[i].usage);
        CHECK(candidate.reads[i].stages == reference.reads[i].stages);
    }
    for (size_t i = 0; i < reference.writes.size(); ++i) {
        CAPTURE(i);
        CHECK(unread.resources().at(candidate.writes[i].resource).name == none.resources().at(reference.writes[i].resource).name);
        CHECK(candidate.writes[i].usage == reference.writes[i].usage);
        CHECK(candidate.writes[i].stages == reference.writes[i].stages);
    }
    bool litInNone = false;
    for (const rg::ResourceNode& r : none.resources()) litInNone = litInNone || r.name == "Particle lit records";
    CHECK_FALSE(litInNone);
    bool litInUnread = false;
    for (const rg::ResourceNode& r : unread.resources()) litInUnread = litInUnread || r.name == "Particle lit records";
    CHECK(litInUnread);
    CHECK(a.refs.particleDrawn.valid());
    CHECK(b.refs.particleDrawn.valid());
}

// ===== D: the dump ======================================================================================================================

TEST_CASE("F16 35a D1: the lit dump") {
    const std::filesystem::path base =
        std::filesystem::temp_directory_path() / ("phosphor-f16-35a-" + std::to_string(seededRng(35u)()));
    const std::string folder = base.string();
    const std::array<GPUParticleLit, 2> records{GPUParticleLit{{1.0f, 2.0f, 3.0f}, 0.5f}, GPUParticleLit{{0.0f, 0.0f, 0.0f}, 0.0f}};
    std::string error;
    CHECK(writeParticleLitDump(folder, "lit-7", records, error));
    const std::string bytes = readFile(base / "lit-7.bin");
    REQUIRE(bytes.size() == 32u);
    CHECK(std::memcmp(bytes.data(), records.data(), 32u) == 0);
    std::string emptyError;
    CHECK(writeParticleLitDump(folder, "lit-8", std::span<const GPUParticleLit>{}, emptyError));
    CHECK(readFile(base / "lit-8.bin").empty());
    CHECK(std::filesystem::exists(base / "lit-8.bin"));
    // A directory below a regular file cannot be created.
    {
        std::ofstream file(base / "blocker", std::ios::binary);
        file << "x";
    }
    const std::string below = (base / "blocker" / "sub").string();
    std::string failure;
    CHECK_FALSE(writeParticleLitDump(below, "lit-9", records, failure));
    CHECK(failure.find(below) != std::string::npos);
}

// ===== R: the rigs ======================================================================================================================

TEST_CASE("F16 35a R1: the names") {
    const std::span<const std::string_view> lit = ParticleValidation::litScenarios();
    REQUIRE(lit.size() == 2u);
    CHECK(lit[0] == "particles-lit-sun");
    CHECK(lit[1] == "particles-lit-gi");
    CHECK(ParticleValidation::scenarios().size() == 3u);
    for (const char* ok : {"particles-lit-sun", "particles-lit-gi", "particles-lit-sun/late=1", "particles-budget/lit=1",
                           "particles-budget/n=1048576/lit=1", "particles-budget/lit=1/collide=1"}) {
        CAPTURE(ok);
        CHECK(ParticleValidation::validScenario(ok));
    }
    for (const char* bad : {"particles-lit-gi/late=1", "particles-lit-sun/late=2", "particles-lit-sun/late=1/late=1", "particles-lit-sun/lit=1",
                            "particles-budget/lit=0", "particles-budget/lit=1/lit=1", "particles-budget/bg=1/lit=1",
                            "particles-budget/lit=1/bg=1", "particles-image-sparse/lit=1", "particles-lit", "particles-lit-sun/"}) {
        CAPTURE(bad);
        CHECK_FALSE(ParticleValidation::validScenario(bad));
    }
    CHECK(materialScenario("particles-lit-sun").family == ScenarioFamily::Particle);
    CHECK(materialScenario("particles-lit-gi").family == ScenarioFamily::Particle);
}

TEST_CASE("F16 35a R2: the specs") {
    const ParticleRigSpec sun = ParticleValidation::spec("particles-lit-sun");
    CHECK(sun.capacity == 4096u);
    CHECK(sun.litSun);
    CHECK_FALSE(sun.litGi);
    CHECK(sun.environment == 0.0f);
    CHECK(sun.createFrame == 0u);
    CHECK(sun.cameraPosition == glm::vec3(0.0f, 3.5f, 5.0f));
    CHECK(sun.cameraTarget == glm::vec3(0.0f, 1.0f, 0.0f));
    REQUIRE(sun.emitters.size() == 1u);
    const ParticleRigEmitter& e = sun.emitters[0];
    CHECK(e.position == glm::vec3(0.0f, 1.0f, 0.0f));
    CHECK(e.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    const ParticleEmitterComponent& c = e.component;
    CHECK(c.shape == EMITTER_SHAPE_BOX);
    CHECK(c.shapeExtent == glm::vec3(2.0f, 0.0f, 1.0f));
    CHECK(c.rate == 6.0f); // F16 closure attempt 7 (PAR-5 re-fixture): 12 particles at step 120 (the ticket's 12 /s voided gate (b)'s ROI)
    CHECK(c.lifetimeMin == 60.0f);
    CHECK(c.lifetimeMax == 60.0f);
    CHECK(c.velocity == glm::vec3(0.0f));
    CHECK(c.spreadAngle == 0.0f);
    CHECK(c.gravityScale == 0.0f);
    CHECK(c.drag == 0.0f);
    CHECK(c.sizeStart == 0.4f);
    CHECK(c.sizeEnd == 0.4f);
    CHECK(c.speedJitter == 0.0f);
    CHECK(c.sizeJitter == 0.0f);
    CHECK(c.colorStart == glm::vec4(0.9f, 0.9f, 0.9f, 0.8f));
    CHECK(c.colorEnd == glm::vec4(0.9f, 0.9f, 0.9f, 0.8f));
    CHECK(c.emissiveStrength == 0.0f);
    CHECK(c.seed == 51u);
    CHECK(c.flags == EMITTER_FLAG_LIT);
    CHECK(ParticleValidation::spec("particles-lit-sun/late=1").createFrame == 60u);
    CHECK(ParticleValidation::LitLateFrame == 60u);

    const ParticleRigSpec gi = ParticleValidation::spec("particles-lit-gi");
    CHECK(gi.litGi);
    CHECK_FALSE(gi.litSun);
    CHECK(gi.environment == 0.5f);
    CHECK(gi.cameraPosition == glm::vec3(0.0f, 1.8f, 3.0f));
    CHECK(gi.cameraTarget == glm::vec3(0.0f, 1.8f, 0.0f));
    REQUIRE(gi.emitters.size() == 1u);
    CHECK(gi.emitters[0].position == glm::vec3(0.0f, 1.8f, 0.0f));
    const ParticleEmitterComponent& g = gi.emitters[0].component;
    CHECK(g.shapeExtent == glm::vec3(0.9f, 0.45f, 0.3f)); // F16 closure attempt 7 (PAR-5 re-fixture): a depth extent, no coplanar sheet
    CHECK(g.rate == 3.0f);
    CHECK(g.sizeStart == 0.3f);
    CHECK(g.seed == 52u);
    CHECK(g.flags == EMITTER_FLAG_LIT);
    CHECK(g.colorStart == glm::vec4(0.9f, 0.9f, 0.9f, 0.8f));

    // particles-budget/lit=1: the budget emitter with the lit flag, every other field equal.
    const ParticleRigSpec budget    = ParticleValidation::spec("particles-budget");
    const ParticleRigSpec budgetLit = ParticleValidation::spec("particles-budget/lit=1");
    REQUIRE(budget.emitters.size() == 1u);
    REQUIRE(budgetLit.emitters.size() == 1u);
    ParticleEmitterComponent expected = budget.emitters[0].component;
    expected.flags |= EMITTER_FLAG_LIT;
    CHECK(std::memcmp(&expected, &budgetLit.emitters[0].component, sizeof(ParticleEmitterComponent)) == 0);
    CHECK(budget.emitters[0].component.flags == 0u);
    CHECK(budgetLit.capacity == budget.capacity);

    CHECK(ParticleValidation::environmentRadiance("particles-lit-gi") == 0.5f);
    CHECK(ParticleValidation::environmentRadiance("particles-lit-sun") == 0.0f);
    CHECK(ParticleValidation::environmentRadiance("particles-budget") == 0.0f);
    CHECK(ParticleValidation::environmentRadiance("oit-backdrop") == 0.0f);
    CHECK(materialScenario("particles-lit-gi").environment == 0.5f);
}

TEST_CASE("F16 35a R3: the setup") {
    {
        World w;
        ParticleValidation bench("particles-lit-sun");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        REQUIRE(lights.size() == 1u);
        CHECK(lights[0].type == LIGHT_DIRECTIONAL);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[0]) - 0.19518001458970663) <= 1e-6);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[1]) - -0.9759000729485332) <= 1e-6);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[2]) - 0.09759000729485332) <= 1e-6);
        CHECK(lights[0].color[0] == 1.0f);
        CHECK(lights[0].color[1] == 1.0f);
        CHECK(lights[0].color[2] == 1.0f);
        CHECK(lights[0].intensity == 10.0f);
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 2u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 1u);
        bench.teardown(w.ecs, w.scene);
        std::vector<GPULight> after;
        extractLights(w.ecs, after);
        CHECK(after.empty());
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    {
        World w;
        ParticleValidation bench("particles-lit-gi");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        CHECK(lights.empty());
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 2u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 1u);
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    World w;
    ParticleValidation bench("particles-lit-sun/late=1");
    bench.setup(w.ecs, w.scene, w.textures);
    const ECS& cecs = w.ecs;
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    for (u32 i = 1; i <= 60u; ++i) bench.update(ParticleValidation::Step, w.ecs);
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    bench.update(ParticleValidation::Step, w.ecs);
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 1u);
    bench.teardown(w.ecs, w.scene);
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
}

TEST_CASE("F16 35a R4: the CPU runs") {
    // F16 closure attempt 7 (PAR-5 re-fixture): 12 sun particles (the first 12 births of seed 51), the furnace sheet with a depth extent.
    const ParticleRigRun sun = runParticleRig("particles-lit-sun", 120);
    REQUIRE(sun.pool.size() == 12u);
    for (const GPUParticle& q : sun.pool) {
        CHECK(std::fabs(static_cast<double>(q.position[0])) <= 2.0 + 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[1]) - 1.0) <= 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[2])) <= 1.0 + 1e-6);
    }
    // The sun sheet is the 12 /s sheet of the clip cut to its first 12 births: positions bit-equal by birth index (BOX channels 3-5).
    const ParticleRigRun sheet = runParticleRig("particles-lit-sun/clip=1", 120);
    u32 matched = 0;
    for (const GPUParticle& q : sun.pool)
        for (const GPUParticle& r : sheet.pool)
            if ((r.emitter & 0xffffu) == (q.emitter & 0xffffu) && r.birthIndex == q.birthIndex &&
                std::memcmp(r.position, q.position, sizeof(q.position)) == 0)
                ++matched;
    CHECK(matched == 12u);
    const ParticleRigRun gi = runParticleRig("particles-lit-gi", 256);
    REQUIRE(gi.pool.size() == 12u);
    std::vector<double> depths;
    for (const GPUParticle& q : gi.pool) {
        CHECK(std::fabs(static_cast<double>(q.position[0])) <= 0.9 + 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[1]) - 1.8) <= 0.45 + 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[2])) <= 0.3 + 1e-6);
        depths.push_back(static_cast<double>(q.position[2]));
    }
    // No two furnace particles at one view depth (the camera looks along -z): the closest pair is 6.57 mm apart (a depth slice of the
    // 12-particle range is about 0.5 mm), so gate (b)'s depth-tie band is empty.
    std::sort(depths.begin(), depths.end());
    for (std::size_t i = 1; i < depths.size(); ++i) CHECK(depths[i] - depths[i - 1] >= 0.005);
    const ParticleRigRun late = runParticleRig("particles-lit-sun/late=1", 120);
    REQUIRE(late.pool.size() == sun.pool.size());
    CHECK(std::memcmp(late.pool.data(), sun.pool.data(), sun.pool.size() * sizeof(GPUParticle)) == 0);
}

namespace {
// The ticket's sun command (35a "Commands"): `scene` the rig, rt / shadows / lighting / gi tokens, denoise, frames, warmup, check frame.
std::vector<std::string> litCommand(const std::string& scene, const std::vector<std::string>& lightingTokens, const std::string& denoise,
                                    const std::string& frames, const std::string& warmup, const std::string& check,
                                    const std::vector<std::string>& extra) {
    std::vector<std::string> a{"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
                               "--geometry-path", "mesh"};
    a.insert(a.end(), lightingTokens.begin(), lightingTokens.end());
    const std::vector<std::string> rest{"--reflections", "off", "--ao", "off", "--lighting-denoise", denoise, "--post", "--upscaler",
                                        "native", "--resolution", "1280x720", "--frames", frames, "--warmup", warmup, "--fixed-timestep",
                                        "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
                                        "--particle-capacity", "4096", "--lighting-seed", "1", "--debug-particles", check,
                                        "--debug-particles-dump", "/tmp/f16-35a/dump"};
    a.insert(a.end(), rest.begin(), rest.end());
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

std::vector<std::string> sunLighting() { return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off"}; }
std::vector<std::string> giLighting() {
    return {"--rt",   "on",       "--shadows", "off",         "--lighting", "restir",      "--gi",          "ddgi",
            "--gi-grid", "8x4x8", "--gi-rays", "64", "--gi-probe-anchor", "0.3,2.1,0.3", "--gi-spacing", "0.6"};
}
} // namespace

TEST_CASE("F16 35a R5: the launcher") {
    LaunchOptions options;
    std::string   error;
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-sun", sunLighting(), "custom", "120", "0", "120", {}), options, error), error);
    LaunchOptions atmosphere;
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-sun", sunLighting(), "custom", "120", "0", "120", {"--atmosphere", "on"}), atmosphere, error),
                    error);
    LaunchOptions clouds;
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-sun", sunLighting(), "custom", "120", "0", "120", {"--atmosphere", "on", "--clouds", "on"}),
                              clouds, error),
                    error);
    LaunchOptions rtOff;
    const std::vector<std::string> rtOffLighting{"--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off"};
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-sun", rtOffLighting, "custom", "120", "0", "120", {}), rtOff, error), error);
    LaunchOptions furnace;
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-gi", giLighting(), "custom", "256", "0", "256", {}), furnace, error), error);
    LaunchOptions late;
    REQUIRE_MESSAGE(parseArgs(litCommand("particles-lit-sun/late=1", sunLighting(), "custom", "56", "64", "1", {}), late, error), error);
    // Control: the furnace with --lighting-denoise off is refused, naming the rule (the environment hook reaches the launcher).
    LaunchOptions refused;
    std::string   refusal;
    CHECK_FALSE(parseArgs(litCommand("particles-lit-gi", giLighting(), "off", "256", "0", "256", {}), refused, refusal));
    CHECK(refusal.find("--lighting-denoise custom") != std::string::npos);
}

// ===== P: source pins ===================================================================================================================

namespace {
bool lightShaderRawOk(const std::string& raw) {
    std::istringstream       in(raw);
    std::string              line;
    std::vector<std::string> directives;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (!t.empty() && t[0] == '#') directives.push_back(t);
    }
    const std::vector<std::string> want{"#pragma clang diagnostic push",
                                        "#pragma clang diagnostic ignored \"-Wunused-function\"",
                                        "#include \"gi_common.h\"",
                                        "#pragma clang diagnostic pop",
                                        "#include \"renderer/particle_layout.h\"",
                                        "#include \"renderer/particle_light_layout.h\"",
                                        "#include \"renderer/particle_light_math.h\""};
    return directives == want;
}

bool lightShaderOk(const std::string& code) {
    if (!eachOnce(code, {"kernelvoidparticle_light(", "kernelvoidparticle_light_rt(",
                         "giIrradiance(centre,normal,grid,states,irradiance,moments,true)",
                         "rtTrace(ray,tlas,ift,instances,slotCount,payload)", "RtPayloadLitepayload{};", "ray.mask=RT_MASK_SHADOW;",
                         "ray.type=RT_PROBE_SHADOW;", "ray.tmin=0.0f;", "particleLitRecord(sunIrradiance,1.0f,particleAmbient(",
                         "particleLitRecord(sunIrradiance,visibility,particleAmbient("}))
        return false;
    if (countOf(code, "if(tid>=alive||p.emitterCount==0u)return;") != 2u || countOf(code, "for(") != 1u) return false;
    return !hasWord(code, "while") && !hasWord(code, "do{") && !hasWord(code, ";do") && !hasWord(code, "threadgroup_barrier") &&
           !hasWord(code, "function_constant") && !hasWord(code, "atomic_");
}
} // namespace

TEST_CASE("F16 35a P1: the lighting module") {
    const std::string raw  = repoText("shaders/particles_light.metal");
    const std::string code = codeOf("shaders/particles_light.metal");
    CHECK(lightShaderRawOk(raw));
    CHECK(lightShaderOk(code));
    CHECK_FALSE(lightShaderOk(damage(code, "1.0f,particleAmbient(", "0.0f,particleAmbient(")));
    CHECK_FALSE(lightShaderOk(damage(code, "moments,true)", "moments,false)")));
    CHECK_FALSE(lightShaderOk(damage(code, "ray.mask=RT_MASK_SHADOW;", "ray.mask=RT_MASK_SHADOW;while(false){}")));
}

namespace {
bool meshStageOk(const std::string& code) {
    const size_t start = code.find("[[mesh]]voidparticle_mesh(");
    if (start == std::string::npos) return false;
    const size_t end = code.find("constfloat4x4viewProjection=", start);
    if (end == std::string::npos) return false;
    const std::string body = code.substr(start, end - start);
    if (!inOrderOnce(body, {"if(valid){", "constboollighted=(e.flags&EMITTER_FLAG_LIT)!=0u;",
                            "constGPUParticleLitl=lighted?lit[order[range.base+entry]]:GPUParticleLit{{1.0f,1.0f,1.0f},1.0f};",
                            "tint.r=particleShadedColour(tint.r,l.light[0],lighted,e.emissiveStrength);",
                            "tint.g=particleShadedColour(tint.g,l.light[1],lighted,e.emissiveStrength);",
                            "tint.b=particleShadedColour(tint.b,l.light[2],lighted,e.emissiveStrength);"}))
        return false;
    return countOf(code, "constdeviceGPUParticleLit*lit[[buffer(7)]]") == 1u;
}
} // namespace

TEST_CASE("F16 35a P2: the mesh stage") {
    const std::string code = codeOf("shaders/particles_raster.metal");
    CHECK(meshStageOk(code));
    CHECK_FALSE(meshStageOk(damage(code, "lit[order[range.base+entry]]", "lit[entry]")));
    CHECK_FALSE(meshStageOk(damage(code, "l.light[1],lighted", "l.light[0],lighted")));
}

namespace {
bool modulePinsOk(const std::string& code) {
    const std::string ready = bodyAfter(code, "[[nodiscard]]boolready()const{");
    if (countOf(ready, "if(!particleLightReady(lit,lightServedFinal()))returnfalse;") != 1u) return false;
    if (ready.find("if(!particleLightReady(lit,lightServedFinal()))returnfalse;") > ready.find("returntrue;")) return false;
    const std::string prepare = bodyAfter(code, "voidprepareFrame(u32slot,u64frameIndex){");
    if (!inOrderOnce(prepare, {"if(orderMode!=ParticleOrderMode::Sorted)fillParticleViewParams(params,orderView.data(),orderNear);",
                               "if(lit)fillParticleLightParams(params,lightLights,lightEnvironment,lightRtServed,lightGi!=nullptr);",
                               "if(checkEnabled)lastParams=params;", "paramsAddress=lighting::upload(context,params);",
                               "control.recordSlot(slot);", "if(lit)prepareLighting(slot);"}))
        return false;
    const std::string sync = bodyAfter(code, "[[nodiscard]]boolsync(constECS&ecs,floatdt,u32frameIndex){");
    if (!inOrderOnce(sync, {"updateCollision(ecs);", "updateLighting(ecs);", "returncontrol.sync("})) return false;
    const std::string graph = bodyAfter(code, "voidaddToGraph(rg::RenderGraph&graph){");
    if (!inOrderOnce(graph, {"orderRef=declareParticleOrderPass(", "graphLit=lit&&litAllocated;",
                             "litRef=declareParticleLightPass(graph,in,[this](PassContext&ctx){encodeLight(ctx);});"}))
        return false;
    const std::string bind = bodyAfter(code, "voidbindFrame(MetalGraphExecutor&executor){");
    if (countOf(bind, "if(graphLit)executor.bindBuffer(litRef,litRecords);") != 1u) return false;
    const std::string encode = bodyAfter(code, "voidencodeLight(rg::PassContext&ctx){");
    if (!inOrderOnce(encode, {"t->setAddress(paramsAddress,PL_PARAMS);", "t->setAddress(emittersAddress,PL_EMITTERS);",
                              "t->setAddress(pools[frameSource^1u]->gpuAddress(),PL_POOL);", "t->setAddress(state->gpuAddress(),PL_STATE);",
                              "t->setAddress(litRecords->gpuAddress(),PL_LIT);", "lightConsumer->bind(t,PL_TLAS,PL_IFT);",
                              "encoder->setArgumentTable(t);", "encoder->setComputePipelineState(lightState);",
                              "encoder->dispatchThreadgroups(MTL::Size::Make((capacity+PARTICLE_LIGHT_GROUP-1u)/PARTICLE_LIGHT_GROUP,1,1),MTL::Size::Make(PARTICLE_LIGHT_GROUP,1,1));"}))
        return false;
    return eachOnce(code, {"lightPlain=pipelines.request(particleLightKernelDesc(false));",
                           "lightTraced=pipelines.request(particleLightKernelDesc(true));",
                           "returnimpl_->control.version()+impl_->collideVersion+impl_->lightVersion+impl_->softVersion;",
                           "returnDrawRefs{impl_->currentRef,impl_->orderRef,impl_->graphLit?impl_->litRef:rg::BufferRef{}};",
                           "b.lit=m.graphLit&&m.litRecords?m.litRecords->gpuAddress():0;",
                           "if(graphLit&&checkLit)encoder->copyFromBuffer(litRecords,0,checkLit,0,static_cast<u64>(copied)*sizeof(GPUParticleLit));",
                           "(void)writeParticleLitDump(dumpDirectory,",
                           "voidParticlePasses::setLightingFrame(std::span<constGPULight>lights,conststd::array<float,3>&environment,u32slotCapacity){if(!impl_->lit)return;impl_->lightLights.assign(lights.begin(),lights.end());"});
}
} // namespace

TEST_CASE("F16 35a P3: the particle module") {
    const std::string code = codeOf("src/platform/metal/particle_passes.cpp");
    CHECK(modulePinsOk(code));
    CHECK_FALSE(modulePinsOk(damage(code, "if(!particleLightReady(lit,lightServedFinal()))returnfalse;", "")));
    const std::string fill = "if(lit)fillParticleLightParams(params,lightLights,lightEnvironment,lightRtServed,lightGi!=nullptr);";
    const std::string upload = "paramsAddress=lighting::upload(context,params);";
    CHECK_FALSE(modulePinsOk(damage(damage(code, fill, ""), upload, upload + fill)));
    CHECK_FALSE(modulePinsOk(damage(code, "if(graphLit)executor.bindBuffer(litRef,litRecords);", "")));
    CHECK_FALSE(modulePinsOk(damage(code, "+impl_->lightVersion", "")));
    CHECK_FALSE(modulePinsOk(damage(code, "if(!impl_->lit)return;impl_->lightLights", "impl_->lightLights")));
}

namespace {
bool drawBindingOk(const std::string& code) {
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeParticleDraw(MTL4::RenderCommandEncoder*enc)const{");
    return inOrderOnce(draw, {"rasterTable_->setAddress(b.pool,TF_PARTICLE_POOL);", "rasterTable_->setAddress(b.lit!=0?b.lit:b.pool,TF_PARTICLE_LIT);",
                              "rasterTable_->setAddress(b.order,TF_PARTICLE_ORDER);", "enc->drawMeshThreadgroups("});
}
} // namespace

TEST_CASE("F16 35a P4: the draw's binding") {
    const std::string code = codeOf("src/platform/metal/transparency_passes_particles.cpp");
    CHECK(drawBindingOk(code));
    const std::string lit  = "rasterTable_->setAddress(b.lit!=0?b.lit:b.pool,TF_PARTICLE_LIT);";
    const std::string draw = "enc->drawMeshThreadgroups(b.args,MTL::Size::Make(0,0,0),MTL::Size::Make(PARTICLE_GROUP,1,1));";
    CHECK_FALSE(drawBindingOk(damage(damage(code, lit, ""), draw, draw + lit)));
}

namespace {
bool lanes35Ok(const std::string& oit, const std::string& particles, const std::string& engine) {
    const std::string init = bodyAfter(particles, "voidEngine::initF16Particles(){");
    if (!inOrderOnce(init, {"particles_=std::make_unique<ParticlePasses>(*context_,*pipelines_,options_);",
                            "particles_->setLightingSources(rt_.get(),gi_.get());",
                            "if(transparency_)transparency_->setParticleSource(particles_.get());"}))
        return false;
    const std::string lighting = bodyAfter(particles, "voidEngine::prepareF16ParticleLighting(constGiEnvironment&environment){");
    if (lighting != "if(particles_)particles_->setLightingFrame(lights_,environment.skyRadiance,store_->slotCapacity());") return false;
    if (countOf(engine, "prepareF16ParticleLighting(declaredEnvironment(atmosphere_.get(),options_));prepareF16Particles(frame.slot,frame.index);") != 1u)
        return false;
    const std::string add = bodyAfter(oit, "voidEngine::addF16TransparencyPasses(){");
    return inOrderOnce(add, {"constParticlePasses::DrawRefsparticle=particles_->drawRefs();", "draw.particleLit=particle.lit;",
                             "draw.particlePool=particle.pool;draw.particleLists=particle.lists;}"});
}
} // namespace

TEST_CASE("F16 35a P5: the lanes") {
    const std::string oit       = codeOf("src/app/engine_f16_oit.cpp");
    const std::string particles = codeOf("src/app/engine_f16_particles.cpp");
    const std::string engine    = codeOf("src/app/engine.cpp");
    CHECK(lanes35Ok(oit, particles, engine));
    const std::string first  = "prepareF16ParticleLighting(declaredEnvironment(atmosphere_.get(),options_));";
    const std::string second = "prepareF16Particles(frame.slot,frame.index);";
    CHECK_FALSE(lanes35Ok(oit, particles, damage(engine, first + second, second + first)));
    CHECK_FALSE(lanes35Ok(damage(oit, "draw.particleLit=particle.lit;", ""), particles, engine));
}
