// F16 ticket 35b: the particle fog and soft fade (PAR-6, PAR-7), engine side, on the CPU.
// M1-M3 the model (renderer/particle_fog_math.h), S1 the reseed position, R1 the soft rule, G1 the Transparency pass reads, R2-R6 the rigs,
// the CPU runs and the launcher commands frozen for brief 35b1, P1-P4 source scans of the shader, the host code and the lanes.  Every
// expected value is typed from the ticket, decisions 05 / 08 / 12 or the brief (.scratch/f16/briefs/35b.md); none is produced by the code
// under test.  No GPU, no shader compile.
#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/particle_draw_rules.h"
#include "renderer/particle_fog_math.h"
#include "renderer/particle_fog_rules.h"
#include "renderer/particle_math.h"
#include "renderer/particle_order_reference.h"
#include "renderer/scene_extract.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/particle_validation.h"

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
#include <numbers>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- helpers (copies of tests/test_particle_light.cpp) ---------------------------------------------------------------------------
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

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The fixtures name their seeds; a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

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

// The pass that wrote the version of `resource` that `pass` reads, with its type and the stages of that write; pass = -1 when `pass`
// does not read `resource` or no pass wrote that version.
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

// The queue barrier at `pass`'s position lists every resource with a Dispatch producer side and a consumer side that includes `consumer`
// (the planner fuses all queue barriers of one position into one record: barrier_plan.cpp, Collector).
bool queueBarrierCoversAt(const rg::CompiledGraph& c, int pass, const std::vector<u32>& resources, rg::Stages consumer) {
    const rg::PassBarriers* here = barriersAt(c, c.positionOfPass[static_cast<size_t>(pass)]);
    if (here == nullptr) return false;
    for (const u32 r : resources) {
        bool found = false;
        for (const rg::Barrier& b : here->barriers)
            found = found || (b.scope == rg::BarrierScope::Queue && (b.afterStages & rg::StageDispatch) != 0 &&
                              (b.beforeStages & consumer) != 0 && std::find(b.resources.begin(), b.resources.end(), r) != b.resources.end());
        if (!found) return false;
    }
    return !resources.empty();
}

// The mesh-stage form (Dispatch producer side, Object | Mesh consumer side), as 33b / 35a pin the particle inputs.
bool queueBarrierCovers(const rg::CompiledGraph& c, int pass, const std::vector<u32>& resources) {
    return queueBarrierCoversAt(c, pass, resources, rg::StageObject | rg::StageMesh);
}

// The FIRST read of `resource` by the pass is a ShaderRead at exactly `stages`.
bool readsAt(const rg::PassNode& n, u32 resource, rg::Stages stages) {
    for (const rg::Access& r : n.reads)
        if (r.resource == resource) return r.usage == rg::Usage::ShaderRead && r.stages == stages;
    return false;
}

// How many reads of `resource` the pass declares at exactly `stages` (ShaderRead).
size_t readCount(const rg::PassNode& n, u32 resource, rg::Stages stages) {
    size_t count = 0;
    for (const rg::Access& r : n.reads)
        if (r.resource == resource && r.usage == rg::Usage::ShaderRead && r.stages == stages) ++count;
    return count;
}

// The pass reads a resource of this name.
bool readsNamed(const rg::RenderGraph& g, const rg::PassNode& n, const std::string& name) {
    for (const rg::Access& r : n.reads)
        if (g.resources().at(r.resource).name == name) return true;
    return false;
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

} // namespace

// ===== M: the model ====================================================================================================================

TEST_CASE("F16 35b M1: the fogged colour") {
    // C T + I for an alpha emitter, C T for an additive one (decision 05: no in-scatter term, support id additive_particles_add_no_in_scatter).
    CHECK(particleFogColour(0.5f, 0.75f, 0.25f, false) == 0.625f);
    CHECK(particleFogColour(0.5f, 0.75f, 0.25f, true) == 0.375f);
    // Zero extinction (T = 1, I = 0): the fogged colour is the unfogged one, bit for bit (the ticket's independent validation).
    std::mt19937                          rng = seededRng(35u);
    std::uniform_real_distribution<float> uniform(0.0f, 8.0f);
    std::vector<float>                    values;
    values.reserve(4100u);
    for (u32 i = 0; i < 4096u; ++i) values.push_back(uniform(rng));
    for (const float typed : {0.9f, 4.0f, 1e-30f, 0.0f}) values.push_back(typed);
    for (const float c : values) {
        CAPTURE(c);
        CHECK(std::bit_cast<u32>(particleFogColour(c, 1.0f, 0.0f, false)) == std::bit_cast<u32>(c));
        CHECK(std::bit_cast<u32>(particleFogColour(c, 1.0f, 0.0f, true)) == std::bit_cast<u32>(c));
    }
}

TEST_CASE("F16 35b M2: the fog pixel") {
    CHECK(particleFogPixel(0.0f, 1.0f, 1.0f, 1280u) == 640u);
    CHECK(particleFogPixel(0.0f, 1.0f, -1.0f, 720u) == 360u);
    CHECK(particleFogPixel(0.5f, 1.0f, 1.0f, 1280u) == 960u);
    CHECK(particleFogPixel(0.5f, 1.0f, -1.0f, 720u) == 180u);
    CHECK(particleFogPixel(3.0f, 6.0f, 1.0f, 1280u) == 960u); // NDC 0.5 through the division by w
    CHECK(particleFogPixel(1.0f, 1.0f, 1.0f, 1280u) == 1279u); // x = 1280, clamped
    CHECK(particleFogPixel(-1.0f, 1.0f, 1.0f, 1280u) == 0u);
    CHECK(particleFogPixel(3.0f, 1.0f, 1.0f, 1280u) == 1279u);
    CHECK(particleFogPixel(-3.0f, 1.0f, 1.0f, 1280u) == 0u);
    CHECK(particleFogPixel(0.9999f, 1.0f, 1.0f, 4u) == 3u);
    CHECK(particleFogPixel(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f, 1280u) == 0u);
    CHECK(particleFogPixel(0.5f, 1.0f, 1.0f, 0u) == 0u);
}

TEST_CASE("F16 35b M3: the soft fade") {
    CHECK(particleSoftFade(0.0f, 0.5f, 0.25f, 0.5f) == 1.0f);      // no surface (z = 0)
    CHECK(particleSoftFade(0.125f, 0.5f, 0.25f, 0.0f) == 1.0f);    // no soft fade
    CHECK(particleSoftFade(0.125f, 0.5f, 0.25f, 0.5f) == 0.0f);    // the fragment ON the surface: d_scene = d_fragment = 4
    CHECK(particleSoftFade(0.125f, 0.5f, 0.5f, 4.0f) == 0.5f);     // (4 - 2) / 4
    CHECK(particleSoftFade(0.125f, 0.5f, 0.5f, 2.0f) == 1.0f);
    CHECK(particleSoftFade(0.125f, 0.5f, 0.5f, 1.0f) == 1.0f);     // saturated
    CHECK(particleSoftFade(0.125f, 0.5f, 0.125f, 0.5f) == 0.0f);   // behind the surface
    CHECK(particleSoftFade(std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.25f, 0.5f) == 1.0f);
    // The ticket's floor check with the engine's numbers: near 0.1, a floor at view depth 6, softDistance 0.5.
    const float z = 0.1f / 6.0f;
    CHECK(std::fabs(particleSoftFade(z, 0.1f, 1.0f / 6.0f, 0.5f) - 0.0f) <= 1e-5f);
    CHECK(std::fabs(particleSoftFade(z, 0.1f, 1.0f / 5.5f, 0.5f) - 1.0f) <= 1e-5f);
}

// ===== S: the reseed position ===========================================================================================================

namespace {
// An emitter of `shape` (extent (0.7, 0.4, 0.3)), localToWorld = a rotation of 30 degrees about (0, 1, 0) and the translation
// (1.5, -2, 0.25), column-major, built in double and cast; seed 77, sinSpread 0.3.
GPUEmitter rotatedEmitter(u32 shape) {
    GPUEmitter    e{};
    const double  angle = 30.0 * std::numbers::pi / 180.0;
    const double  c     = std::cos(angle);
    const double  s     = std::sin(angle);
    const std::array<double, 16> m{c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 1.5, -2.0, 0.25, 1.0};
    for (size_t i = 0; i < m.size(); ++i) e.localToWorld[i] = static_cast<float>(m[i]);
    e.shapeExtent[0] = 0.7f;
    e.shapeExtent[1] = 0.4f;
    e.shapeExtent[2] = 0.3f;
    e.shape          = shape;
    e.seed           = 77u;
    e.sinSpread      = 0.3f;
    return e;
}

bool sameBits(const std::array<float, 3>& a, const float* b) {
    for (size_t i = 0; i < 3; ++i)
        if (std::bit_cast<u32>(a[i]) != std::bit_cast<u32>(b[i])) return false;
    return true;
}
} // namespace

TEST_CASE("F16 35b S1: the reseed position is step rule 4's position") {
    for (const u32 shape : {EMITTER_SHAPE_POINT, EMITTER_SHAPE_SPHERE, EMITTER_SHAPE_BOX, EMITTER_SHAPE_DISC}) {
        CAPTURE(shape);
        const GPUEmitter e = rotatedEmitter(shape);
        GPUEmitter       other = e;
        other.seed             = 1234u;
        u32 sameSeed           = 0;
        u32 otherSeed          = 0;
        for (u32 b = 0; b < 64u; ++b) {
            GPUParticle p{};
            particleSpawn(e, 3u, b, p);
            std::array<float, 3> position{};
            particleSpawnPosition(e, e.seed, b, position.data());
            if (sameBits(position, p.position)) ++sameSeed;
            GPUParticle q{};
            particleSpawn(other, 3u, b, q);
            std::array<float, 3> reseeded{};
            particleSpawnPosition(e, 1234u, b, reseeded.data());
            if (sameBits(reseeded, q.position)) ++otherSeed;
        }
        CHECK(sameSeed == 64u);  // with seed == e.seed it is particleSpawn's position, bit for bit
        CHECK(otherSeed == 64u); // with seed 1234 it is particleSpawn's position of a copy of the emitter whose seed is 1234
    }
    // Control: the seed is used -- for the BOX emitter seed 77 ^ 1 moves the position at (almost) every birth index.
    const GPUEmitter box = rotatedEmitter(EMITTER_SHAPE_BOX);
    u32              moved = 0;
    for (u32 b = 0; b < 64u; ++b) {
        std::array<float, 3> a{};
        std::array<float, 3> c{};
        particleSpawnPosition(box, 77u, b, a.data());
        particleSpawnPosition(box, 77u ^ 1u, b, c.data());
        if (!sameBits(a, c.data())) ++moved;
    }
    CHECK(moved >= 60u);
}

// ===== R1: the soft rule ===============================================================================================================

TEST_CASE("F16 35b R1: the soft rule") {
    ECS ecs;
    CHECK_FALSE(particleSceneSoft(ecs)); // no emitter
    const EntityID            hard = ecs.createEntity();
    ParticleEmitterComponent  hardEmitter;
    hardEmitter.softDistance = 0.0f;
    ecs.addComponent(hard, ParticleEmitterComponent(hardEmitter));
    CHECK_FALSE(particleSceneSoft(ecs));
    const EntityID            soft = ecs.createEntity();
    ParticleEmitterComponent  softEmitter;
    softEmitter.softDistance = 0.5f;
    ecs.addComponent(soft, ParticleEmitterComponent(softEmitter));
    CHECK(particleSceneSoft(ecs));
    ecs.destroyEntity(soft);
    CHECK_FALSE(particleSceneSoft(ecs));

    // Const access registers nothing and marks nothing (ticket 34's pattern): with a soft emitter alive, after endFrame, the call leaves the
    // array and its change lists as they were.
    const EntityID again = ecs.createEntity();
    ecs.addComponent(again, ParticleEmitterComponent(softEmitter));
    ecs.endFrame();
    const ECS& view       = ecs;
    const u32  sizeBefore = view.getArray<ParticleEmitterComponent>().size();
    CHECK(particleSceneSoft(std::as_const(ecs)));
    CHECK(view.getArray<ParticleEmitterComponent>().size() == sizeBefore);
    CHECK(view.getArray<ParticleEmitterComponent>().changes().empty());
    // Control (the probe sees a write): the mutable bulk span marks the whole array changed.
    ecs.endFrame();
    CHECK(particleSceneSoft(ecs));
    const std::span<ParticleEmitterComponent> bulk = ecs.getArray<ParticleEmitterComponent>().data();
    CHECK(bulk.size() == sizeBefore);
    CHECK_FALSE(view.getArray<ParticleEmitterComponent>().changes().empty());

    // The readiness term (directive R20).
    CHECK(particleSoftReady(false, false));
    CHECK_FALSE(particleSoftReady(true, false));
    CHECK(particleSoftReady(true, true));
    CHECK(particleSoftReady(false, true));
}

// ===== G1: the Transparency pass reads =================================================================================================

namespace {
enum class MediaMode { None, Fog, Soft, Both, FogNoDraw, SoftUnread, SoftRaster };

// The real "Opaque depth copy" declaration of ticket 23b with the SoftParticles consumer bit present (the state's update is protected).
struct CopyState : OpaqueDepthCopyState {
    void presentSoft() { update(OpaqueDepthCopyState::SoftParticles, true, false, 1280, 720); }
};

struct MediaGraph {
    rg::BufferRef  data, lists, pool, state, order, drawn, cells, integrated;
    rg::TextureRef depth, hiz, hdr, copy;
    TransparencyGraphRefs refs;
};

// 35a's buildLitGraph (no lighting) with the producers of the fog and of the soft fade: Fog / Both / FogNoDraw add the two froxel compute
// passes (writing at Dispatch) and hand their buffers over as draw.fog; Soft / Both / SoftUnread declare the real copy and (except
// SoftUnread) hand it over as draw.particleDepth; SoftRaster declares the copy by hand as a raster pass writing at Fragment (a control).
MediaGraph buildMediaGraph(rg::RenderGraph& g, const TransparencyPassState& state, MediaMode mode) {
    MediaGraph s;
    const bool fog        = mode == MediaMode::Fog || mode == MediaMode::Both || mode == MediaMode::FogNoDraw;
    const bool copyPasses = mode == MediaMode::Soft || mode == MediaMode::Both || mode == MediaMode::SoftUnread;
    const rg::BufferRef poolImport  = g.importBuffer("Particle pool current", rg::BufferDesc{196608}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef stateImport = g.importBuffer("Particle state", rg::BufferDesc{16}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef listsImport = g.importBuffer("Particle order lists", rg::BufferDesc{69920}, rg::ImportContentsDefined | rg::ImportOutput);
    g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.pool  = b.write(poolImport, rg::Usage::ShaderWrite, rg::StageDispatch);
        s.state = b.write(stateImport, rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    s.order = declareParticleOrderPass(g, s.pool, s.state, listsImport, {});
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
    if (fog) {
        g.addPass("Froxel temporal source", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            s.cells = b.write(b.createBuffer("Filtered froxel injection", {36864}), rg::Usage::ShaderWrite, rg::StageDispatch);
        }, {});
        g.addPass("Froxel exponential front-to-back integration", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            s.integrated = b.write(b.createBuffer("Integrated froxel volume", {12288}), rg::Usage::ShaderWrite, rg::StageDispatch);
        }, {});
    }
    if (copyPasses) {
        CopyState copy;
        copy.presentSoft();
        s.copy = addOpaqueDepthCopyPasses(g, copy, s.depth, s.depth, {}, {});
    }
    if (mode == MediaMode::SoftRaster) {
        g.addPass("Opaque depth copy", rg::PassType::Raster, [&](rg::PassBuilder& b) {
            (void)b.writeColor(b.createTexture("Opaque depth copy target", {rg::Format::RGBA16Float, 64, 64}), 0, rg::LoadIntent::Clear,
                               rg::ClearValue{});
            s.copy = b.write(b.createTexture("Opaque depth copy", {rg::Format::R32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageFragment);
        }, {});
    }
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
    draw.particleLists = mode == MediaMode::FogNoDraw ? rg::BufferRef{} : s.order;
    draw.particleDrawn = s.drawn;
    if (fog) draw.fog = TransparencyFogRefs{s.integrated, s.cells, {}};
    if (mode == MediaMode::Soft || mode == MediaMode::Both || mode == MediaMode::SoftRaster) draw.particleDepth = s.copy;
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}
} // namespace

TEST_CASE("F16 35b G1: the Transparency pass reads the froxel buffers at Object|Mesh and the copy at Fragment") {
    const StateUnderTest state = presentWithEmitter();
    REQUIRE(state.present());
    const rg::Stages meshStages = rg::StageObject | rg::StageMesh;
    {
        // (a) fog and soft fade: the copy once at exactly Fragment, the froxel buffers once each at exactly Object | Mesh (17's own Fragment
        // reads of the same buffers are present too).
        rg::RenderGraph g;
        const MediaGraph s  = buildMediaGraph(g, state, MediaMode::Both);
        const int        tr = passIndex(g, "Transparency");
        REQUIRE(tr >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(tr)];
        int                 copyReads = 0;
        for (const rg::Access& r : t.reads) {
            if (r.resource != s.copy.resource) continue;
            ++copyReads;
            CHECK(r.version == s.copy.version);
            CHECK(r.usage == rg::Usage::ShaderRead);
            CHECK(r.stages == rg::StageFragment);
        }
        CHECK(copyReads == 1);
        CHECK(readsAt(t, s.copy.resource, rg::StageFragment));
        CHECK(readCount(t, s.integrated.resource, meshStages) == 1u);
        CHECK(readCount(t, s.cells.resource, meshStages) == 1u);
        CHECK(readsAt(t, s.integrated.resource, meshStages));
        CHECK(readsAt(t, s.cells.resource, meshStages));
        CHECK(readCount(t, s.integrated.resource, rg::StageFragment) == 1u);
        CHECK(readCount(t, s.cells.resource, rg::StageFragment) == 1u);
        // The name probe sees these reads (the control of case (d)).
        CHECK(readsNamed(g, t, "Opaque depth copy"));
        CHECK(readsNamed(g, t, "Integrated froxel volume"));
        CHECK(readsNamed(g, t, "Filtered froxel injection"));
        // (b) the producers are compute passes writing at Dispatch only, and the compiled graph's fused queue barrier covers the buffers
        // (Dispatch -> Object | Mesh) and the copy (Dispatch -> Fragment).
        CHECK(producersDispatchOnly(g, tr, {s.copy.resource, s.integrated.resource, s.cells.resource}));
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        CHECK(queueBarrierCovers(c, tr, {s.integrated.resource, s.cells.resource}));
        CHECK(queueBarrierCoversAt(c, tr, {s.copy.resource}, rg::StageFragment));
    }
    {
        // (c) fog without the particle draw (draw.particleLists invalid): no Object | Mesh read of either froxel buffer.
        rg::RenderGraph g;
        const MediaGraph s  = buildMediaGraph(g, state, MediaMode::FogNoDraw);
        const int        tr = passIndex(g, "Transparency");
        REQUIRE(tr >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(tr)];
        CHECK(readCount(t, s.integrated.resource, meshStages) == 0u);
        CHECK(readCount(t, s.cells.resource, meshStages) == 0u);
        CHECK(readCount(t, s.integrated.resource, rg::StageFragment) == 1u); // 17's reads: the refs did reach the pass
        CHECK(readCount(t, s.cells.resource, rg::StageFragment) == 1u);
    }
    {
        // Soft fade alone: the copy at Fragment, no froxel resource in the graph.
        rg::RenderGraph g;
        const MediaGraph s  = buildMediaGraph(g, state, MediaMode::Soft);
        const int        tr = passIndex(g, "Transparency");
        REQUIRE(tr >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(tr)];
        CHECK(readsAt(t, s.copy.resource, rg::StageFragment));
        CHECK_FALSE(readsNamed(g, t, "Integrated froxel volume"));
        CHECK_FALSE(readsNamed(g, t, "Filtered froxel injection"));
    }
    {
        // (d) neither: no read of the copy or of the froxel buffers (the base declaration).
        rg::RenderGraph g;
        const MediaGraph s  = buildMediaGraph(g, state, MediaMode::None);
        const int        tr = passIndex(g, "Transparency");
        REQUIRE(tr >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(tr)];
        CHECK_FALSE(readsNamed(g, t, "Opaque depth copy"));
        CHECK_FALSE(readsNamed(g, t, "Integrated froxel volume"));
        CHECK_FALSE(readsNamed(g, t, "Filtered froxel injection"));
        CHECK(readCount(t, s.pool.resource, meshStages) == 1u); // the pass does read the particle inputs
    }
    {
        // (e) control: a raster "Opaque depth copy" writing at Fragment is no compute producer.
        rg::RenderGraph h;
        const MediaGraph r  = buildMediaGraph(h, state, MediaMode::SoftRaster);
        const int        hr = passIndex(h, "Transparency");
        REQUIRE(hr >= 0);
        CHECK(readsAt(h.passes()[static_cast<size_t>(hr)], r.copy.resource, rg::StageFragment));
        CHECK_FALSE(producersDispatchOnly(h, hr, {r.copy.resource}));
    }
    {
        // (f) control of the barrier probes: the copy is declared (it has a side effect) but the Transparency pass does not read it.
        rg::RenderGraph u;
        const MediaGraph q  = buildMediaGraph(u, state, MediaMode::SoftUnread);
        const int        tu = passIndex(u, "Transparency");
        REQUIRE(tu >= 0);
        const rg::CompiledGraph c2 = rg::compile(u);
        REQUIRE(c2.ok);
        CHECK_FALSE(queueBarrierCoversAt(c2, tu, {q.copy.resource}, rg::StageFragment));
        CHECK(queueBarrierCovers(c2, tu, {q.order.resource, q.pool.resource}));
    }
}

// ===== R2-R5: the rigs ==================================================================================================================

TEST_CASE("F16 35b R2: the names") {
    const std::span<const std::string_view> media = ParticleValidation::mediaScenarios();
    REQUIRE(media.size() == 2u);
    CHECK(media[0] == "particles-fog");
    CHECK(media[1] == "particles-soft");
    CHECK(ParticleValidation::scenarios().size() == 3u);
    CHECK(ParticleValidation::imageScenarios().size() == 2u);
    CHECK(ParticleValidation::litScenarios().size() == 2u);
    for (const char* ok : {"particles-fog", "particles-soft", "particles-soft/late=1", "particles-lit-sun/clip=1"}) {
        CAPTURE(ok);
        CHECK(ParticleValidation::validScenario(ok));
    }
    for (const char* bad : {"particles-fog/late=1", "particles-soft/late=2", "particles-soft/late=1/late=1", "particles-lit-sun/clip=0",
                            "particles-lit-sun/clip=1/clip=1", "particles-lit-sun/clip=1/late=1", "particles-lit-sun/late=1/clip=1",
                            "particles-lit-gi/clip=1", "particles-image-sparse/clip=1", "particles-soft/clip=1", "particles-fo"}) {
        CAPTURE(bad);
        CHECK_FALSE(ParticleValidation::validScenario(bad));
    }
}

namespace {
bool sameEmitter(const ParticleRigEmitter& a, const ParticleRigEmitter& b) {
    return a.position == b.position && a.rotation == b.rotation &&
           std::memcmp(&a.component, &b.component, sizeof(ParticleEmitterComponent)) == 0;
}

// One emitter of particles-soft: 33a's sparse emitter `colour` / `seed` / `flags` at the box centre (0, 0.3, 0), half extent (2.5, 0.3, 1),
// softDistance 0.5 m.
void checkSoftEmitter(const ParticleRigEmitter& r, const glm::vec4& colour, u32 seed, u32 flags) {
    CAPTURE(seed);
    CHECK(r.position == glm::vec3(0.0f, 0.3f, 0.0f));
    const ParticleEmitterComponent& c = r.component;
    CHECK(c.shape == EMITTER_SHAPE_BOX);
    CHECK(c.shapeExtent == glm::vec3(2.5f, 0.3f, 1.0f));
    CHECK(c.softDistance == 0.5f);
    CHECK(c.colorStart == colour);
    CHECK(c.colorEnd == colour);
    CHECK(c.sizeStart == 0.5f);
    CHECK(c.sizeEnd == 0.5f);
    CHECK(c.rate == 2.0f);
    CHECK(c.lifetimeMin == 60.0f);
    CHECK(c.lifetimeMax == 60.0f);
    CHECK(c.seed == seed);
    CHECK(c.flags == flags);
}

bool directionNear(const GPULight& light, const glm::vec3& want, double tolerance) {
    for (size_t i = 0; i < 3; ++i)
        if (std::fabs(static_cast<double>(light.direction[i]) - static_cast<double>(want[static_cast<glm::length_t>(i)])) > tolerance) return false;
    return true;
}

bool directionNearTyped(const glm::vec3& got, double x, double y, double z, double tolerance) {
    return std::fabs(static_cast<double>(got.x) - x) <= tolerance && std::fabs(static_cast<double>(got.y) - y) <= tolerance &&
           std::fabs(static_cast<double>(got.z) - z) <= tolerance;
}
} // namespace

TEST_CASE("F16 35b R3: the specs") {
    const ParticleRigSpec sparse = ParticleValidation::spec("particles-image-sparse");
    const ParticleRigSpec fog    = ParticleValidation::spec("particles-fog");
    CHECK(fog.capacity == 4096u);
    REQUIRE(fog.emitters.size() == 3u);
    REQUIRE(sparse.emitters.size() == 3u);
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(sameEmitter(fog.emitters[i], sparse.emitters[i]));
    }
    CHECK(fog.cameraPosition == glm::vec3(0.0f, 1.5f, 6.0f));
    CHECK(fog.cameraTarget == glm::vec3(0.0f, 1.5f, 0.0f));
    CHECK(fog.fogBackdrop);
    CHECK_FALSE(fog.backdrop);
    CHECK_FALSE(fog.softFloor);
    CHECK_FALSE(fog.clipLight);
    CHECK(fog.createFrame == 0u);

    const ParticleRigSpec soft = ParticleValidation::spec("particles-soft");
    CHECK(soft.capacity == 4096u);
    REQUIRE(soft.emitters.size() == 3u);
    checkSoftEmitter(soft.emitters[0], glm::vec4(4.0f, 0.5f, 0.5f, 0.6f), 21u, 0u);
    checkSoftEmitter(soft.emitters[1], glm::vec4(0.5f, 3.0f, 0.5f, 0.4f), 22u, 0u);
    checkSoftEmitter(soft.emitters[2], glm::vec4(0.4f, 0.6f, 5.0f, 0.8f), 23u, EMITTER_FLAG_ADDITIVE);
    CHECK(soft.cameraPosition == glm::vec3(0.0f, 6.0f, 2.0f));
    CHECK(soft.cameraTarget == glm::vec3(0.0f, 0.0f, 0.0f));
    CHECK(soft.softFloor);
    CHECK_FALSE(soft.fogBackdrop);
    CHECK_FALSE(soft.clipLight);
    CHECK(soft.createFrame == 0u);
    CHECK(ParticleValidation::spec("particles-soft/late=1").createFrame == 60u);
    CHECK(ParticleValidation::SoftLateFrame == 60u);
    // The image and lit rigs keep softDistance 0 on every emitter.
    for (const char* hard : {"particles-image-sparse", "particles-image-dense", "particles-lit-sun", "particles-lit-gi"}) {
        CAPTURE(hard);
        for (const ParticleRigEmitter& r : ParticleValidation::spec(hard).emitters) CHECK(r.component.softDistance == 0.0f);
    }

    const ParticleRigSpec sun  = ParticleValidation::spec("particles-lit-sun");
    const ParticleRigSpec clip = ParticleValidation::spec("particles-lit-sun/clip=1");
    CHECK(clip.capacity == 30u);
    CHECK(clip.clipLight);
    CHECK_FALSE(sun.clipLight);
    REQUIRE(sun.emitters.size() == 1u);
    REQUIRE(clip.emitters.size() == 2u);
    // F16 closure attempt 7 (PAR-5 re-fixture of particles-lit-sun to 6 /s): the clip's lit sheet is the sun sheet at the ticket's 12 /s.
    ParticleRigEmitter clipSheet = sun.emitters[0];
    clipSheet.component.rate     = 12.0f;
    CHECK(sun.emitters[0].component.rate == 6.0f);
    CHECK(sameEmitter(clip.emitters[0], clipSheet));
    const ParticleRigEmitter&       added = clip.emitters[1];
    const ParticleEmitterComponent& a     = added.component;
    CHECK(added.position == glm::vec3(1.2f, 1.6f, 0.5f));
    CHECK(a.shape == EMITTER_SHAPE_BOX);
    CHECK(a.shapeExtent == glm::vec3(0.4f, 0.2f, 0.0f));
    CHECK(a.rate == 3.0f);
    CHECK(a.sizeStart == 0.25f);
    CHECK(a.sizeEnd == 0.25f);
    CHECK(a.lifetimeMin == 60.0f);
    CHECK(a.lifetimeMax == 60.0f);
    CHECK(a.colorStart == glm::vec4(0.6f, 0.8f, 1.0f, 0.5f));
    CHECK(a.colorEnd == glm::vec4(0.6f, 0.8f, 1.0f, 0.5f));
    CHECK(a.seed == 53u);
    CHECK(a.flags == EMITTER_FLAG_ADDITIVE);
    CHECK(a.emissiveStrength == 0.0f);
    CHECK(clip.cameraPosition == glm::vec3(0.0f, 3.5f, 5.0f));
    CHECK(clip.cameraTarget == glm::vec3(0.0f, 1.0f, 0.0f));

    // The sun's travel direction (the ticket's formula evaluated in float64, typed).
    CHECK(directionNearTyped(ParticleValidation::clipLightDirection(120), 0.19518001458970663, -0.9759000729485331, 0.09759000729485331, 1e-6));
    CHECK(directionNearTyped(ParticleValidation::clipLightDirection(180), 0.6227991553292184, -0.778498944161523, 0.0778498944161523, 1e-6));
    CHECK(directionNearTyped(ParticleValidation::clipLightDirection(300), -0.36980013081681945, -0.9245003270420487, 0.09245003270420488, 1e-6));
    CHECK(ParticleValidation::ClipFirstStep == 120u);
    CHECK(ParticleValidation::ClipPeriod == 240u);
    for (const char* name : {"particles-fog", "particles-soft", "particles-soft/late=1", "particles-lit-sun/clip=1"}) {
        CAPTURE(name);
        CHECK(ParticleValidation::environmentRadiance(name) == 0.0f);
    }
}

TEST_CASE("F16 35b R4: the setup") {
    {
        World w;
        ParticleValidation bench("particles-fog");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        CHECK(lights.empty());
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 1u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 3u);
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    {
        World w;
        ParticleValidation bench("particles-soft");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        CHECK(lights.empty());
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 1u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 3u);
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    {
        World w;
        ParticleValidation bench("particles-soft/late=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
        for (u32 i = 1; i <= 60u; ++i) bench.update(ParticleValidation::Step, w.ecs);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
        bench.update(ParticleValidation::Step, w.ecs);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 3u);
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
    }
    {
        // The clip: two instances (floor, blocker), two emitters, one sun that follows clipLightDirection(step).
        World w;
        ParticleValidation bench("particles-lit-sun/clip=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const ECS& cecs = w.ecs;
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        REQUIRE(lights.size() == 1u);
        CHECK(lights[0].type == LIGHT_DIRECTIONAL);
        CHECK(directionNear(lights[0], ParticleValidation::clipLightDirection(0), 1e-6));
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 2u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 2u);
        bench.setSimulationStep(180);
        bench.update(ParticleValidation::Step, w.ecs);
        std::vector<GPULight> moved;
        extractLights(w.ecs, moved);
        REQUIRE(moved.size() == 1u);
        CHECK(directionNear(moved[0], ParticleValidation::clipLightDirection(180), 1e-6));
        CHECK(std::fabs(static_cast<double>(moved[0].direction[0]) - 0.6227991553292184) <= 1e-6); // the typed n = 180 value
        bench.teardown(w.ecs, w.scene);
        std::vector<GPULight> after;
        extractLights(w.ecs, after);
        CHECK(after.empty());
        CHECK(cecs.getArray<MeshInstanceComponent>().size() == 0u);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
        // A second setup on a fresh ECS works.
        World again;
        ParticleValidation second("particles-lit-sun/clip=1");
        second.setup(again.ecs, again.scene, again.textures);
        std::vector<GPULight> secondLights;
        extractLights(again.ecs, secondLights);
        CHECK(secondLights.size() == 1u);
        second.teardown(again.ecs, again.scene);
    }
    {
        // 35a's sun does not move.
        World w;
        ParticleValidation bench("particles-lit-sun");
        bench.setup(w.ecs, w.scene, w.textures);
        bench.setSimulationStep(180);
        bench.update(ParticleValidation::Step, w.ecs);
        std::vector<GPULight> lights;
        extractLights(w.ecs, lights);
        REQUIRE(lights.size() == 1u);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[0]) - 0.19518001458970663) <= 1e-6);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[1]) - -0.9759000729485332) <= 1e-6);
        CHECK(std::fabs(static_cast<double>(lights[0].direction[2]) - 0.09759000729485332) <= 1e-6);
        bench.teardown(w.ecs, w.scene);
    }
}

TEST_CASE("F16 35b R5: the CPU runs") {
    const ParticleRigRun fog = runParticleRig("particles-fog", 120);
    CHECK(fog.pool.size() == 12u);
    const ParticleRigRun soft = runParticleRig("particles-soft", 120);
    REQUIRE(soft.pool.size() == 12u);
    for (const GPUParticle& q : soft.pool) {
        CHECK(std::fabs(static_cast<double>(q.position[0])) <= 2.5 + 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[1]) - 0.3) <= 0.3 + 1e-6);
        CHECK(std::fabs(static_cast<double>(q.position[2])) <= 1.0 + 1e-6);
    }
    const ParticleRigRun before = runParticleRig("particles-lit-sun/clip=1", 119);
    CHECK(before.alive == 28u);
    const ParticleRigRun full = runParticleRig("particles-lit-sun/clip=1", 120);
    CHECK(full.alive == 30u);
    CHECK(full.spawned == 30u);
    CHECK(full.dropped == 0u);
    const ParticleRigRun later = runParticleRig("particles-lit-sun/clip=1", 360);
    CHECK(later.alive == 30u);
    CHECK(later.spawned == 90u);
    CHECK(later.dropped == 60u);
    CHECK(later.died == 0u);
}

// ===== R6: the launcher ================================================================================================================

namespace {
using Command = std::vector<std::string>;

struct OptionGroup {
    std::string option;
    Command     values;
};

// tools/f16_check.py option_groups: a token starting with "--" opens a group, the others are its values.
std::vector<OptionGroup> optionGroups(const Command& tokens) {
    std::vector<OptionGroup> groups;
    for (const std::string& token : tokens) {
        if (token.starts_with("--")) {
            groups.push_back(OptionGroup{token, {}});
        } else {
            REQUIRE(!groups.empty());
            groups.back().values.push_back(token);
        }
    }
    return groups;
}

// tools/f16_check.py replace_options: an option of `tokens` already in `command` has its values replaced in place (no duplicate); a new
// one goes right before --capture-linear (at the end without it).
Command replaceOptions(Command command, const Command& tokens) {
    for (const OptionGroup& group : optionGroups(tokens)) {
        const auto at = std::find(command.begin(), command.end(), group.option);
        if (at != command.end()) {
            const size_t start = static_cast<size_t>(at - command.begin());
            size_t       stop  = start + 1;
            while (stop < command.size() && !command[stop].starts_with("--")) ++stop;
            command.erase(command.begin() + static_cast<std::ptrdiff_t>(start + 1), command.begin() + static_cast<std::ptrdiff_t>(stop));
            command.insert(command.begin() + static_cast<std::ptrdiff_t>(start + 1), group.values.begin(), group.values.end());
        } else {
            Command added{group.option};
            added.insert(added.end(), group.values.begin(), group.values.end());
            command.insert(std::find(command.begin(), command.end(), "--capture-linear"), added.begin(), added.end());
        }
    }
    return command;
}

// The options of `options` dropped with their values.
Command dropOptions(const Command& command, const Command& options) {
    Command out;
    bool    dropping = false;
    for (const std::string& token : command) {
        if (token.starts_with("--")) dropping = std::find(options.begin(), options.end(), token) != options.end();
        if (!dropping) out.push_back(token);
    }
    return out;
}

// MEDIA(SCENE, F, C) of "Frozen for brief 35b1": 33a1's image_command with the rig's scene, frames and frame; `o` = the key's folder.
Command mediaCommand(const std::string& scene, const std::string& frames, const std::string& frame, const std::string& o) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", frames, "--warmup", "0",
            "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", frames, "--debug-particles-dump", o + "/dump",
            "--capture-linear", o + "/engine.pfm", "--capture-linear-frame", frame, "--capture-linear-signal", "hdr",
            "--export-reference", o + "/snapshot", "--export-reference-frame", frame, "--report", o + "/report.json"};
}

// FOG of "Frozen for brief 35b1".
Command fogTokens(const std::string& o) {
    return {"--rt", "on", "--shadows", "rt", "--lighting", "brute", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog",
            "on", "--clouds", "off", "--fog-homogeneous", "--volume-oracle", o + "/oracle", "--debug-lighting", "1", "--export-fog", o + "/fog"};
}

struct RigDef {
    std::string scene, frames, frame;
    Command     tokens, removed;
};

RigDef softRig(Command tokens = {}, Command removed = {}) {
    return RigDef{"particles-soft", "121", "120", std::move(tokens), std::move(removed)};
}

// The rigs of "Frozen for brief 35b1": (SCENE, F, C; tokens; removed).
RigDef rigDef(const std::string& name, const std::string& o) {
    const Command apple9{"--force-family", "apple9"};
    Command       fog = fogTokens(o);
    if (name == "fog") return RigDef{"particles-fog", "120", "119", fog, {}};
    if (name == "fog-apple9") {
        fog.insert(fog.end(), apple9.begin(), apple9.end());
        return RigDef{"particles-fog", "120", "119", fog, {}};
    }
    if (name == "fog-rt-off") { // `--rt off --shadows off --lighting legacy` in FOG's first six tokens
        fog[1] = "off";
        fog[3] = "off";
        fog[5] = "legacy";
        return RigDef{"particles-fog", "120", "119", fog, {}};
    }
    if (name == "soft") return softRig();
    if (name == "soft-overflow") return softRig({"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"});
    if (name == "soft-apple9") return softRig(apple9);
    if (name == "soft-temporal") return softRig({"--upscaler", "temporal"});
    if (name == "soft-async") return softRig({"--debug-async-compute"});
    if (name == "soft-transients") return softRig({"--debug-graph-transients"});
    if (name == "soft-transparency-off") return softRig({"--transparency", "off"}, {"--debug-particles", "--debug-particles-dump"});
    if (name == "soft-late") return RigDef{"particles-soft/late=1", "56", "119", {"--warmup", "64", "--debug-particles", "1"}, {}};
    if (name == "soft-late-async")
        return RigDef{"particles-soft/late=1", "472", "599", {"--warmup", "128", "--debug-particles", "1"}, {"--pipeline-sync"}};
    Command lit{"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--lighting-denoise", "custom", "--lighting-seed", "1"};
    if (name == "lit-reseed") {
        lit.push_back("--debug-particles-corrupt");
        lit.push_back("reseed");
        return RigDef{"particles-lit-sun", "120", "119", lit, {}};
    }
    if (name == "lit-twin") return RigDef{"particles-lit-sun", "120", "119", lit, {}};
    FAIL("unknown rig " << name);
    return RigDef{};
}

Command rigCommand(const std::string& name, const std::string& o) {
    const RigDef d = rigDef(name, o);
    return dropOptions(replaceOptions(mediaCommand(d.scene, d.frames, d.frame, o), d.tokens), d.removed);
}

// The background of a rig: its command under `<o>/background` without the options that are refused with --particles off or useless there,
// and `--particles off` right before --capture-linear.
Command backgroundCommand(const std::string& name, const std::string& o) {
    std::string folder = o;
    folder += "/background";
    const Command removed{"--particle-capacity", "--particle-sort",           "--debug-particles",      "--debug-particles-dump",
                          "--debug-particles-corrupt", "--export-reference", "--export-reference-frame"};
    return replaceOptions(dropOptions(rigCommand(name, folder), removed), Command{"--particles", "off"});
}

// The clip of "Frozen for brief 35b1": `seed` = the --lighting-seed, `o` = the case folder; the reseed control goes right before --offscreen.
Command clipCommand(const std::string& seed, const std::string& o, bool reseed) {
    Command c{"--scene", "procedural", "--bench", "2", "--material-scenario", "particles-lit-sun/clip=1", "--render-path", "visibility",
              "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off",
              "--ao", "off", "--lighting-denoise", "custom", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "360",
              "--warmup", "0", "--fixed-timestep", "--lighting-seed", seed, "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync",
              "--transparency", "on", "--particle-capacity", "30", "--capture-linear-sequence", o + "/linear", "--capture-linear-signal",
              "hdr", "--report", o + "/report.json"};
    if (reseed) {
        c.emplace_back("--debug-particles-corrupt");
        c.emplace_back("reseed");
    }
    c.emplace_back("--offscreen");
    return c;
}

std::string outFolder(const std::string& rig) {
    std::string folder = "/tmp/f16-35b/";
    folder += rig;
    return folder;
}
} // namespace

TEST_CASE("F16 35b R6: the launcher") {
    const std::vector<std::string> rigs{"fog",           "fog-apple9",      "fog-rt-off",      "soft",       "soft-overflow",
                                        "soft-apple9",   "soft-temporal",   "soft-async",      "soft-transients",
                                        "soft-transparency-off", "soft-late", "soft-late-async", "lit-reseed"};
    for (const std::string& name : rigs) {
        CAPTURE(name);
        const std::string folder = outFolder(name);
        LaunchOptions     options;
        std::string       error;
        CHECK_MESSAGE(parseArgs(rigCommand(name, folder), options, error), error);
        LaunchOptions background;
        std::string   backgroundError;
        CHECK_MESSAGE(parseArgs(backgroundCommand(name, folder), background, backgroundError), backgroundError);
    }
    {
        // The twin of lit-reseed (the same without the corrupt switch, in the key folder's twin/).
        std::string twinFolder = outFolder("lit-reseed");
        twinFolder += "/twin";
        LaunchOptions twin;
        std::string   error;
        CHECK_MESSAGE(parseArgs(rigCommand("lit-twin", twinFolder), twin, error), error);
    }
    {
        // The clip: the candidate (seed 1), a control seed (1003) and the reseed control.
        LaunchOptions candidate;
        std::string   error;
        CHECK_MESSAGE(parseArgs(clipCommand("1", "/tmp/f16-35b/clip", false), candidate, error), error);
        LaunchOptions control;
        std::string   controlError;
        CHECK_MESSAGE(parseArgs(clipCommand("1003", "/tmp/f16-35b/clip-control", false), control, controlError), controlError);
        LaunchOptions reseed;
        std::string   reseedError;
        CHECK_MESSAGE(parseArgs(clipCommand("1", "/tmp/f16-35b/clip-reseed", true), reseed, reseedError), reseedError);
    }
    {
        // The helper cannot hide a slip: `fog` and `soft-late-async` against two fully typed vectors.
        const Command fog{"--scene", "procedural", "--bench", "2", "--material-scenario", "particles-fog", "--render-path", "visibility",
                          "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--reflections",
                          "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
                          "--frames", "120", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
                          "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096", "--particle-sort", "on",
                          "--debug-particles", "120", "--debug-particles-dump", "/tmp/f16-35b/fog/dump", "--atmosphere", "on",
                          "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
                          "--volume-oracle", "/tmp/f16-35b/fog/oracle", "--debug-lighting", "1", "--export-fog", "/tmp/f16-35b/fog/fog",
                          "--capture-linear", "/tmp/f16-35b/fog/engine.pfm", "--capture-linear-frame", "119", "--capture-linear-signal",
                          "hdr", "--export-reference", "/tmp/f16-35b/fog/snapshot", "--export-reference-frame", "119", "--report",
                          "/tmp/f16-35b/fog/report.json"};
        CHECK(rigCommand("fog", "/tmp/f16-35b/fog") == fog);
        const Command late{"--scene", "procedural", "--bench", "2", "--material-scenario", "particles-soft/late=1", "--render-path",
                           "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off",
                           "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
                           "--resolution", "1280x720", "--frames", "472", "--warmup", "128", "--fixed-timestep", "--no-ui", "--no-vsync",
                           "--no-gpu-timing", "--transparency", "on", "--particle-capacity", "4096", "--particle-sort", "on",
                           "--debug-particles", "1", "--debug-particles-dump", "/tmp/f16-35b/soft-late-async/dump", "--capture-linear",
                           "/tmp/f16-35b/soft-late-async/engine.pfm", "--capture-linear-frame", "599", "--capture-linear-signal", "hdr",
                           "--export-reference", "/tmp/f16-35b/soft-late-async/snapshot", "--export-reference-frame", "599", "--report",
                           "/tmp/f16-35b/soft-late-async/report.json"};
        CHECK(rigCommand("soft-late-async", "/tmp/f16-35b/soft-late-async") == late);
    }
    // Refusals, each a frozen form plus one change.
    {
        const std::string folder = outFolder("fog");
        LaunchOptions     temporal;
        std::string       error;
        CHECK_FALSE(parseArgs(replaceOptions(rigCommand("fog", folder), Command{"--upscaler", "temporal"}), temporal, error));
        CHECK(error.find("Physical Float32 lighting HDR requires native") != std::string::npos);
        LaunchOptions noOracle;
        std::string   oracleError;
        CHECK_FALSE(parseArgs(dropOptions(rigCommand("fog", folder), Command{"--volume-oracle"}), noOracle, oracleError));
        CHECK(oracleError.find("Homogeneous fog requires --fog on and --volume-oracle") != std::string::npos);
        const std::string softFolder = outFolder("soft");
        LaunchOptions     reseed;
        std::string       reseedError;
        CHECK_FALSE(parseArgs(replaceOptions(backgroundCommand("soft", softFolder), Command{"--debug-particles-corrupt", "reseed"}), reseed,
                              reseedError));
        CHECK(reseedError.find("--debug-particles-corrupt skip-group|reseed is refused with --particles off") != std::string::npos);
    }
}

// ===== P: source pins ===================================================================================================================

namespace {
bool fogShaderRawOk(const std::string& raw) {
    std::istringstream       in(raw);
    std::string              line;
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
    return includes == want;
}

bool fogShaderOk(const std::string& code) {
    if (!eachOnce(code, {"float2soft[[flat]];", "constantGPUTransparencyParams&tp[[buffer(17)]]", "constantGPUFogParams&fog[[buffer(23)]]",
                         "constdeviceGPUFogIntegrated*fogIntegrated[[buffer(24)]]", "constdeviceGPUFogCell*fogCells[[buffer(25)]]",
                         "texture2d<float,access::read>depthCopy[[texture(8)]]"}))
        return false;
    const std::string mesh = bodyAfter(code, "constdeviceGPUFogCell*fogCells[[buffer(25)]]){");
    if (!inOrderOnce(mesh, {"float3centre=float3(q.position[0],q.position[1],q.position[2]);",
                            "float2soft=float2(0.0f,0.0f);",
                            "if(valid){constdeviceGPUEmitter&e=",
                            "if(p.corrupt==PARTICLE_CORRUPT_RESEED){",
                            "particleSpawnPosition(e,e.seed^p.frameIndex,q.birthIndex,spawned);",
                            "centre=float3(spawned[0],spawned[1],spawned[2]);",
                            "soft=float2(e.softDistance,p.nearPlane);",
                            "constfloat4x4viewProjection=",
                            "if(valid&&(tp.flags&TRANSPARENCY_PARAM_FOG)!=0u){",
                            "constfloat4clip=viewProjection*float4(centre,1.0f);",
                            "particleFogPixel(clip.x,clip.w,1.0f,fog.outputWidth)",
                            "particleFogPixel(clip.y,clip.w,-1.0f,fog.outputHeight)",
                            "constfloat4fogLT=fogLookup(pixel,min(fog.farDistance,clip.w),fog,fogIntegrated,fogCells);",
                            "constbooladditive=(flags&EMITTER_FLAG_ADDITIVE)!=0u;",
                            "tint.r=particleFogColour(tint.r,fogLT.w,fogLT.x,additive);",
                            "tint.g=particleFogColour(tint.g,fogLT.w,fogLT.y,additive);",
                            "tint.b=particleFogColour(tint.b,fogLT.w,fogLT.z,additive);",
                            "for(uintc=0u;c<PARTICLE_QUAD_CORNERS;++c){",
                            "particleCornerAxis(centre.x,radius,",
                            "particleCornerAxis(centre.y,radius,",
                            "particleCornerAxis(centre.z,radius,",
                            "o.soft=soft;"}))
        return false;
    const std::string fragment = bodyAfter(code, "texture2d<float,access::read>depthCopy[[texture(8)]]){");
    const std::string fade     = "constfloatw=in.soft.x>0.0f?coverage*particleSoftFade(depthCopy.read(uint2(in.position.xy)).x,in.soft.y,in.position.w,in.soft.x):coverage;";
    if (!inOrderOnce(fragment, {fade, "if(tint.a*w==0.0f)discard_fragment();"})) return false;
    return countOf(code, "q.position[0]") == 2u; // the cull and the centre copy: no corner reads the pool any more
}
} // namespace

TEST_CASE("F16 35b P1: the particle shader") {
    const std::string raw  = repoText("shaders/particles_raster.metal");
    const std::string code = codeOf("shaders/particles_raster.metal");
    CHECK(fogShaderRawOk(raw));
    CHECK(fogShaderOk(code));
    CHECK_FALSE(fogShaderOk(damage(code, "min(fog.farDistance,clip.w)", "clip.w")));
    CHECK_FALSE(fogShaderOk(damage(code, "e.seed^p.frameIndex", "e.seed")));
    CHECK_FALSE(fogShaderOk(damage(code, "in.position.w,in.soft.x", "in.position.z,in.soft.x")));
    CHECK_FALSE(fogShaderOk(damage(code, "particleCornerAxis(centre.x,radius,", "particleCornerAxis(q.position[0],radius,")));
    CHECK_FALSE(fogShaderOk(damage(code, "fogLT.w,fogLT.y,additive", "fogLT.w,fogLT.x,additive")));
}

namespace {
const char* const kSoftReadyLine = "if(!particleSoftReady(soft,depthCopyReady))returnfalse;";
const char* const kRtPrepareBind = "if(graphLightRt)lightConsumer->prepare(frameSlot,lightTraced);";
const char* const kRtPrepareOld  = "lightConsumer->prepare(slot,lightTraced);";

bool moduleOk(const std::string& code) {
    const std::string ready = bodyAfter(code, "[[nodiscard]]boolready()const{");
    if (countOf(ready, kSoftReadyLine) != 1u || ready.find(kSoftReadyLine) > ready.find("returntrue;")) return false;
    const std::string sync = bodyAfter(code, "[[nodiscard]]boolsync(constECS&ecs,floatdt,u32frameIndex){");
    if (!inOrderOnce(sync, {"updateLighting(ecs);", "updateSoft(ecs);", "returncontrol.sync("})) return false;
    const std::string graph = bodyAfter(code, "voidaddToGraph(rg::RenderGraph&graph){");
    if (!inOrderOnce(graph, {"litRef=declareParticleLightPass(", "graphSoft=soft;"})) return false;
    const std::string bind = bodyAfter(code, "voidbindFrame(MetalGraphExecutor&executor){");
    if (!inOrderOnce(bind, {"if(graphLit)executor.bindBuffer(litRef,litRecords);", kRtPrepareBind})) return false;
    const std::string prepare = bodyAfter(code, "voidprepareLighting(u32slot){");
    if (prepare.empty() || prepare.find("lightConsumer->prepare(") != std::string::npos) return false;
    if (countOf(code, "lightConsumer->prepare(") != 1u) return false;
    return eachOnce(code, {"returnimpl_->control.version()+impl_->collideVersion+impl_->lightVersion+impl_->softVersion;",
                           "boolParticlePasses::litScene()const{returnimpl_->lit;}",
                           "boolParticlePasses::softFade()const{returnimpl_->soft;}",
                           "rg::TextureRefParticlePasses::softDepthRef()const{returnimpl_->graphSoft?impl_->depthCopyRef:rg::TextureRef{};}"});
}
} // namespace

TEST_CASE("F16 35b P2: the particle module") {
    const std::string code = codeOf("src/platform/metal/particle_passes.cpp");
    CHECK(moduleOk(code));
    CHECK_FALSE(moduleOk(damage(code, kSoftReadyLine, "")));
    // The 35a review's item 1 undone: the prepare back in prepareLighting, out of bindFrame.
    const std::string slotCount = "slotCountAddress=lighting::upload(context,lightSlotCount);";
    CHECK_FALSE(moduleOk(damage(damage(code, kRtPrepareBind, ""), slotCount, slotCount + kRtPrepareOld)));
    CHECK_FALSE(moduleOk(damage(code, "+impl_->softVersion", "")));
}

namespace {
bool drawFileOk(const std::string& code) {
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeParticleDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(draw, {"rasterTable_->setAddress(drawn->gpuAddress(),TF_PARTICLE_DRAWN);", "rasterTable_->setAddress(fogParams_,TF_FOG_PARAMS);",
                            "rasterTable_->setAddress(fogIntegrated_,TF_FOG_INTEGRATED);", "rasterTable_->setAddress(fogCells_,TF_FOG_CELLS);",
                            "rasterTable_->setTexture(softDepth->gpuResourceID(),TF_TEX_OPAQUE_DEPTH);", "metal_state::setDepthStencil(enc,depthTest_);",
                            "enc->drawMeshThreadgroups("}))
        return false;
    const std::string ready = bodyAfter(code, "boolTransparencyPasses::particleDrawReady()const{");
    if (countOf(ready, "if(!particleSoftReady(particleSource_->softFade(),particleDepthPresent_))returnfalse;") != 1u) return false;
    const std::string request = bodyAfter(code, "voidTransparencyPasses::requestParticles(boolloading){");
    if (!inOrderOnce(request, {"particleDepthStandIn_=context_.memory().newTexture(d,MemoryCategory::Other,);",
                               "particleMesh_=pipelines_.request(particleDrawMeshDesc(),loading);"}))
        return false;
    const std::string frame = bodyAfter(code, "voidTransparencyPasses::bindParticleFrame(MetalGraphExecutor&executor,u32slot){");
    return inOrderOnce(frame, {"if(!particlesPresent())return;", "particleDepth_=nullptr;", "particleDepth_=executor.texture(softDepth.resource);"});
}
} // namespace

TEST_CASE("F16 35b P3: the particle draw") {
    const std::string code = codeOf("src/platform/metal/transparency_passes_particles.cpp");
    CHECK(drawFileOk(code));
    CHECK_FALSE(drawFileOk(damage(code, "if(!particleSoftReady(particleSource_->softFade(),particleDepthPresent_))returnfalse;", "")));
    const std::string texture = "rasterTable_->setTexture(softDepth->gpuResourceID(),TF_TEX_OPAQUE_DEPTH);";
    const std::string draw    = "enc->drawMeshThreadgroups(b.args,MTL::Size::Make(0,0,0),MTL::Size::Make(PARTICLE_GROUP,1,1));";
    CHECK_FALSE(drawFileOk(damage(damage(code, texture, ""), draw, draw + texture)));
}

namespace {
const char* const kCopyHandOver = "if(transparency_)transparency_->setParticleDepthCopy(depthCopy_->present());";
const char* const kConsumersSet = "depthCopy_->setConsumers(consumers);";

bool lanes35bOk(const std::string& glass, const std::string& oit, const std::string& particles, const std::string& engine) {
    const std::string lane = bodyAfter(glass, "voidEngine::prepareF16Glass(u32renderWidth,u32renderHeight){");
    if (!inOrderOnce(lane, {"if(particles_&&particles_->collidesWithDepth())consumers|=OpaqueDepthCopy::ParticleCollision;",
                            "if(particles_&&particles_->softFade())consumers|=OpaqueDepthCopy::SoftParticles;", kConsumersSet, "depthCopy_->prepareFrame(",
                            kCopyHandOver}))
        return false;
    const std::string add = bodyAfter(oit, "voidEngine::addF16TransparencyPasses(){");
    if (!inOrderOnce(add, {"draw.particleLit=particle.lit;", "draw.particleDepth=particles_->softDepthRef();",
                           "draw.particlePool=particle.pool;draw.particleLists=particle.lists;}"}))
        return false;
    if (bodyAfter(particles, "boolEngine::f16ParticleLightingWanted()const{") != "returnparticles_&&particles_->litScene();") return false;
    return countOf(engine, "if(f16ParticleLightingWanted())prepareF16ParticleLighting(declaredEnvironment(atmosphere_.get(),options_));prepareF16Particles(frame.slot,frame.index);") == 1u;
}
} // namespace

TEST_CASE("F16 35b P4: the lanes") {
    const std::string glass     = codeOf("src/app/engine_f16_glass.cpp");
    const std::string oit       = codeOf("src/app/engine_f16_oit.cpp");
    const std::string particles = codeOf("src/app/engine_f16_particles.cpp");
    const std::string engine    = codeOf("src/app/engine.cpp");
    CHECK(lanes35bOk(glass, oit, particles, engine));
    CHECK_FALSE(lanes35bOk(damage(damage(glass, kCopyHandOver, ""), kConsumersSet, std::string(kCopyHandOver) + kConsumersSet), oit, particles, engine));
    CHECK_FALSE(lanes35bOk(glass, oit, particles, damage(engine, "if(f16ParticleLightingWanted())prepareF16ParticleLighting(", "prepareF16ParticleLighting(")));
}
