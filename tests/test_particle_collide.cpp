// F16 ticket 34 (engine side): the depth-collision maths (rules 2-5), the analytic plane of ParticleResim, the portable rules of the
// module, the bounce rigs, the kernel text and the launcher's acceptance of the rig commands.  Every literal is typed from the ticket
// or from brief 34, never produced by the code under test.  Portable doctests, no GPU.
#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "renderer/emitter_table.h"
#include "renderer/gpu_scene.h"
#include "renderer/particle_collide.h"
#include "renderer/particle_collision_rules.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"
#include "renderer/particle_resim.h"
#include "renderer/particle_step_control.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/testbench.h"
#include "testbench/scenario_catalogue.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

constexpr float kDt = 1.0f / 60.0f;
constexpr float kRadius = 0.025f;
constexpr float kRestitution = 0.5f;
constexpr float kThickness = 0.25f;

using V3 = std::array<float, 3>;

bool collideOnPlane(const V3& p0, V3& p1, V3& v, float e = kRestitution) {
    const V3 S{0.0f, 0.0f, 0.0f};
    const V3 n{0.0f, 1.0f, 0.0f};
    return particleCollide(p0.data(), p1.data(), v.data(), kRadius, S.data(), n.data(), e, kThickness, kDt);
}

bool sameBits(const V3& a, const V3& b) { return std::memcmp(a.data(), b.data(), sizeof(V3)) == 0; }

// ---- source text helpers (local copies of 31b's) -----------------------------------------------------------------------------------

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes comments, string and character literals and preprocessor lines.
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

// Whitespace runs collapsed to one space, lines joined by one space.
std::string normalise(const std::string& text) {
    std::istringstream lines(text);
    std::string line;
    std::string out;
    while (std::getline(lines, line)) {
        std::istringstream words(line);
        std::string word;
        std::string trimmed;
        while (words >> word) trimmed += (trimmed.empty() ? "" : " ") + word;
        if (trimmed.empty()) continue;
        out += (out.empty() ? "" : " ") + trimmed;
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

struct KernelParts {
    bool        found = false;
    std::string signature, body; // normalised
};

KernelParts partsOf(const std::string& source, const std::string& name) {
    KernelParts parts;
    const std::string code = stripNonCode(source);
    std::smatch m;
    if (!std::regex_search(code, m, std::regex("kernel[ \\t\\r\\n]+void[ \\t\\r\\n]+" + name + "[ \\t\\r\\n]*\\("))) return parts;
    const size_t open = static_cast<size_t>(m.position(0) + m.length(0)) - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return parts;
    const size_t bodyOpen = code.find('{', close);
    if (bodyOpen == std::string::npos) return parts;
    const size_t bodyClose = matching(code, bodyOpen);
    if (bodyClose == std::string::npos) return parts;
    parts.signature = normalise(code.substr(open + 1, close - open - 1));
    parts.body = normalise(code.substr(bodyOpen + 1, bodyClose - bodyOpen - 1));
    parts.found = true;
    return parts;
}

size_t occurrences(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

std::string replaceOnce(std::string text, const std::string& from, const std::string& to) {
    REQUIRE(occurrences(text, from) == 1u);
    return text.replace(text.find(from), from.size(), to);
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// ---- the engine's camera and a stand-in for the depth copy -------------------------------------------------------------------------

// The matrix of the engine for the bounce rigs: Camera(60 deg, 1280 / 720, 0.05, 1000) aimed from (0, 6, 8) at (0, 0.5, 0) as
// Engine::aimCamera aims a non-orbit setup.
std::array<float, 16> engineVP() {
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    const glm::vec3 dir = glm::normalize(glm::vec3(0.0f, 0.5f, 0.0f) - glm::vec3(0.0f, 6.0f, 8.0f));
    camera.setPosition(glm::vec3(0.0f, 6.0f, 8.0f));
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
    const glm::mat4 vp = camera.getProjection() * camera.getView();
    std::array<float, 16> out{};
    std::memcpy(out.data(), glm::value_ptr(vp), sizeof(out));
    return out;
}

struct Eye {
    GPUParticleParams     params{};
    std::array<float, 16> vp{};
    glm::dmat4            vpd{1.0};
    glm::dmat4            inverse{1.0};
};

Eye makeEye() {
    Eye e;
    e.vp = engineVP();
    std::memset(&e.params, 0, sizeof(e.params));
    e.params.gravity[1] = -9.81f;
    e.params.dt = kDt;
    fillParticleCollisionParams(e.params, e.vp.data(), 1280, 720, false);
    e.vpd = glm::dmat4(glm::make_mat4(e.vp.data()));
    e.inverse = glm::inverse(e.vpd);
    return e;
}

// The hit of the pixel-centre ray with the plane y = 0 (the square |x|, |z| <= side / 2), in double.
bool planeHit(const Eye& eye, u32 px, u32 py, double side, glm::dvec3& hit) {
    const double nx = (2.0 * px + 1.0) / 1280.0 - 1.0;
    const double ny = 1.0 - (2.0 * py + 1.0) / 720.0;
    const glm::dvec4 a = eye.inverse * glm::dvec4(nx, ny, 1.0, 1.0);
    const glm::dvec4 b = eye.inverse * glm::dvec4(nx, ny, 0.5, 1.0);
    const glm::dvec3 pa = glm::dvec3(a) / a.w;
    const glm::dvec3 pb = glm::dvec3(b) / b.w;
    const glm::dvec3 d = pb - pa;
    if (d.y == 0.0) return false;
    const double t = -pa.y / d.y;
    if (t <= 0.0) return false;
    hit = pa + t * d;
    return std::fabs(hit.x) <= side / 2.0 && std::fabs(hit.z) <= side / 2.0;
}

// The reverse-Z depth of the plane y = 0 at the pixel centre (0 when the ray misses the square).
float planeDepth(const Eye& eye, u32 px, u32 py, double side) {
    glm::dvec3 hit(0.0);
    if (!planeHit(eye, px, py, side, hit)) return 0.0f;
    const glm::dvec4 clip = eye.vpd * glm::dvec4(hit, 1.0);
    return static_cast<float>(clip.z / clip.w);
}

// particle_update_depth's collision (shaders/particles_collide.metal, particleDepthCollide) in CPU form: `planeDepth` replaces the
// depth texture and there is no guide.
bool depthCollide(const Eye& eye, double side, const GPUEmitter& e, GPUParticle& q, const float* p0) {
    const GPUParticleParams& p = eye.params;
    float p1[3] = {q.position[0], q.position[1], q.position[2]};
    float v[3] = {q.velocity[0], q.velocity[1], q.velocity[2]};
    u32 px = 0u;
    u32 py = 0u;
    if (!particleCollidePixel(p, p1, px, py)) return false;
    float S[3] = {0.0f, 0.0f, 0.0f};
    if (!particleCollideSurface(p, px, py, planeDepth(eye, px, py, side), S)) return false;
    float n[3] = {0.0f, 0.0f, 0.0f};
    const u32 qx = px + PARTICLE_COLLIDE_TAP < p.depthWidth ? px + PARTICLE_COLLIDE_TAP : px - PARTICLE_COLLIDE_TAP;
    const u32 qy = py + PARTICLE_COLLIDE_TAP < p.depthHeight ? py + PARTICLE_COLLIDE_TAP : py - PARTICLE_COLLIDE_TAP;
    float Sx[3] = {0.0f, 0.0f, 0.0f};
    float Sy[3] = {0.0f, 0.0f, 0.0f};
    if (!particleCollideSurface(p, qx, py, planeDepth(eye, qx, py, side), Sx)) return false;
    if (!particleCollideSurface(p, px, qy, planeDepth(eye, px, qy, side), Sy)) return false;
    if (!particleCollideTapNormal(S, Sx, Sy, n)) return false;
    particleCollideOrient(p, px, py, S, n);
    if (!particleCollide(p0, p1, v, q.size, S, n, e.restitution, e.collisionThickness, p.dt)) return false;
    for (int i = 0; i < 3; ++i) {
        q.position[i] = p1[i];
        q.velocity[i] = v[i];
    }
    q.flags |= PARTICLE_FLAG_BOUNCED;
    return true;
}

// particle_update_depth over a pool: particleIntegrate, then the collision of the survivors of colliding emitters, 31b's stand-in
// compaction and spawn (renderer/particle_resim.cpp).
class DepthStandIn {
public:
    DepthStandIn(u32 capacity, Eye eye, double side) : pool_(capacity), eye_(eye), side_(side) {}

    void step(std::span<const GPUEmitter> emitters) {
        static const GPUEmitter kNone{};
        u32 write = 0;
        for (u32 i = 0; i < alive_; ++i) {
            GPUParticle p = pool_[i];
            const float p0[3] = {p.position[0], p.position[1], p.position[2]};
            const u32 slot = particleEmitterSlot(p.emitter);
            const GPUEmitter& e = slot < emitters.size() ? emitters[slot] : kNone;
            if (particleIntegrate(p, e, eye_.params.gravity[0], eye_.params.gravity[1], eye_.params.gravity[2], eye_.params.dt)) {
                if ((e.flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) (void)depthCollide(eye_, side_, e, p, p0);
                pool_[write++] = p;
            }
        }
        const u64 cap = pool_.size();
        u64 total = 0;
        for (u32 slot = 0; slot < emitters.size(); ++slot) {
            const GPUEmitter& e = emitters[slot];
            const u64 count = e.spawnCount;
            if (count == 0) continue;
            const u64 first = static_cast<u64>(write) + e.spawnFirst;
            const u64 valid = first < cap ? std::min(count, cap - first) : 0;
            for (u64 j = 0; j < valid; ++j)
                particleSpawn(e, slot, e.firstBirthIndex + static_cast<u32>(j), pool_[static_cast<size_t>(first + j)]);
            total += count;
        }
        alive_ = static_cast<u32>(std::min<u64>(cap, write + total));
    }

    [[nodiscard]] std::span<const GPUParticle> pool() const { return {pool_.data(), alive_}; }

private:
    std::vector<GPUParticle> pool_;
    u32                      alive_ = 0;
    Eye                      eye_;
    double                   side_ = 0.0;
};

// ---- a hand-made resting particle ----------------------------------------------------------------------------------------------------

GPUEmitter restEmitter() {
    GPUEmitter e;
    std::memset(&e, 0, sizeof(e));
    e.flags = EMITTER_FLAG_VALID | EMITTER_FLAG_COLLIDE_DEPTH;
    e.shape = EMITTER_SHAPE_POINT;
    e.localToWorld[0] = 1.0f;
    e.localToWorld[5] = 1.0f;
    e.localToWorld[10] = 1.0f;
    e.localToWorld[15] = 1.0f;
    e.localToWorld[13] = 0.025f;
    e.lifetimeMin = 1.0e6f;
    e.lifetimeMax = 1.0e6f;
    e.gravityScale = 1.0f;
    e.sizeStart = 0.025f;
    e.sizeEnd = 0.025f;
    e.restitution = 0.5f;
    e.collisionThickness = 0.25f;
    e.seed = 1;
    e.spawnCount = 1;
    return e;
}

// Rule 4 of the round-0 contract: d0 >= 0, no lift and no clamp (the control `rest-strict`), on the plane y = 0.
bool strictCollide(const V3& p0, V3& p1, V3& v, float e) {
    const float d0 = p0[1] - kRadius;
    const float d1 = p1[1] - kRadius;
    const float vn = v[1];
    if (!(d1 < 0.0f && d1 > -kThickness && d0 >= 0.0f && vn < 0.0f)) return false;
    const float f = d0 > 0.0f ? d0 / (d0 - d1) : 0.0f;
    const float hy = p0[1] + f * (p1[1] - p0[1]);
    v[1] = v[1] - (1.0f + e) * vn;
    p1[1] = hy + v[1] * ((1.0f - f) * kDt);
    return true;
}

// One particle placed `below` metres under its resting height (y - r = -below), `steps` steps of gravity and the contract; the lowest
// y over the run.
float lowestOfRestingRun(bool strict, float below, u32 steps) {
    GPUEmitter e = restEmitter();
    e.spawnCount = 0;
    GPUParticle q;
    std::memset(&q, 0, sizeof(q));
    q.position[1] = kRadius - below;
    q.lifetime = 1.0e6f;
    q.size = kRadius;
    q.emitter = particleEmitterWord(0, 0);
    float lowest = std::numeric_limits<float>::max(); // the placement itself is not a step result
    for (u32 n = 0; n < steps; ++n) {
        const V3 p0{q.position[0], q.position[1], q.position[2]};
        if (!particleIntegrate(q, e, 0.0f, -9.81f, 0.0f, kDt)) break;
        V3 p1{q.position[0], q.position[1], q.position[2]};
        V3 v{q.velocity[0], q.velocity[1], q.velocity[2]};
        const bool hit = strict ? strictCollide(p0, p1, v, kRestitution)
                                : particleCollidePlane(p0.data(), p1.data(), v.data(), q.size, 0.0f, kRestitution, kThickness, kDt);
        if (hit) {
            for (size_t i = 0; i < 3; ++i) {
                q.position[i] = p1[i];
                q.velocity[i] = v[i];
            }
        }
        lowest = std::min(lowest, q.position[1]);
    }
    return lowest;
}

// ---- the bounce rig on the CPU --------------------------------------------------------------------------------------------------------

struct Track {
    std::vector<float> x, y, vy;
    std::vector<u32>   flags;
};

// Birth index 0 of the bounce rig at the end of every step n (the vectors are indexed by n).
Track trackBirthZero(const ParticleRigRunOptions& options, u64 steps) {
    Track t;
    t.x.assign(static_cast<size_t>(steps), std::numeric_limits<float>::quiet_NaN());
    t.y = t.x;
    t.vy = t.x;
    t.flags.assign(static_cast<size_t>(steps), 0u);
    (void)runParticleRigWith("particles-bounce", steps, options, [&](u64 n, const ParticleResim& sim) {
        const std::span<const GPUParticle> pool = sim.pool();
        for (const GPUParticle& p : pool) {
            if (p.birthIndex != 0u) continue;
            t.x[static_cast<size_t>(n)] = p.position[0];
            t.y[static_cast<size_t>(n)] = p.position[1];
            t.vy[static_cast<size_t>(n)] = p.velocity[1];
            t.flags[static_cast<size_t>(n)] = p.flags;
        }
    });
    return t;
}

size_t firstBounced(const Track& t) {
    for (size_t n = 0; n < t.flags.size(); ++n)
        if ((t.flags[n] & PARTICLE_FLAG_BOUNCED) != 0u) return n;
    return t.flags.size();
}

ParticleRigRunOptions optionsWith(const PlaneCollider* collider, float restitution = -1.0f, u32 seedOffset = 0) {
    ParticleRigRunOptions o;
    o.seedOffset = seedOffset;
    o.collider = collider;
    o.restitution = restitution;
    return o;
}

bool sameRun(const ParticleRigRun& a, const ParticleRigRun& b) {
    if (a.capacity != b.capacity || a.steps != b.steps || a.alive != b.alive || a.spawned != b.spawned || a.dropped != b.dropped ||
        a.died != b.died || a.counters.size() != b.counters.size() || a.pool.size() != b.pool.size())
        return false;
    for (size_t i = 0; i < a.counters.size(); ++i)
        if (a.counters[i].spawned != b.counters[i].spawned || a.counters[i].dropped != b.counters[i].dropped ||
            a.counters[i].died != b.counters[i].died)
            return false;
    return a.pool.empty() || std::memcmp(a.pool.data(), b.pool.data(), a.pool.size() * sizeof(GPUParticle)) == 0;
}

} // namespace

// ---- a: rules 4-5 -------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 a: rules 4-5 on the plane y = 0") {
    {
        // Impact: d0 = 0.025, d1 = -0.075, f = 0.25, v' = (0, 3, 0), p1' = 0.025 + 3 (0.75 / 60) = 0.0625.
        const V3 p0{0.0f, 0.05f, 0.0f};
        V3 p1{0.0f, -0.05f, 0.0f};
        V3 v{0.0f, -6.0f, 0.0f};
        CHECK(collideOnPlane(p0, p1, v));
        CHECK(v[0] == 0.0f);
        CHECK(v[1] == 3.0f);
        CHECK(v[2] == 0.0f);
        CHECK(std::fabs(p1[1] - 0.0625f) < 1e-6f);
        CHECK(p1[0] == 0.0f);
        CHECK(p1[2] == 0.0f);
    }
    {
        // No penetration: nothing changes.
        const V3 p0{0.0f, 0.05f, 0.0f};
        V3 p1{0.0f, 0.03f, 0.0f};
        V3 v{0.0f, -6.0f, 0.0f};
        const V3 p1Before = p1;
        const V3 vBefore = v;
        CHECK_FALSE(collideOnPlane(p0, p1, v));
        CHECK(sameBits(p1, p1Before));
        CHECK(sameBits(v, vBefore));
    }
    {
        // Tunnelling control: crossing more than tau in one step does not collide.
        const V3 p0{0.0f, 0.05f, 0.0f};
        V3 p1{0.0f, -0.3f, 0.0f};
        V3 v{0.0f, -6.0f, 0.0f};
        CHECK_FALSE(collideOnPlane(p0, p1, v));
    }
    {
        // Behind the surface by more than the resting tolerance (d0 = -0.002).
        const V3 p0{0.0f, 0.023f, 0.0f};
        V3 p1{0.0f, 0.0f, 0.0f};
        V3 v{0.0f, -6.0f, 0.0f};
        CHECK_FALSE(collideOnPlane(p0, p1, v));
    }
    {
        // Moving away.
        const V3 p0{0.0f, 0.05f, 0.0f};
        V3 p1{0.0f, -0.05f, 0.0f};
        V3 v{0.0f, 1.0f, 0.0f};
        CHECK_FALSE(collideOnPlane(p0, p1, v));
    }
    {
        // Resting contact: d0 = 0, the particle stays on the plane.
        const V3 p0{0.0f, 0.025f, 0.0f};
        V3 v{0.0f, -0.1635f, 0.0f};
        V3 p1{0.0f, 0.025f - 0.1635f / 60.0f, 0.0f};
        CHECK(collideOnPlane(p0, p1, v));
        CHECK(p1[1] >= 0.025f - 1e-7f);
    }
    {
        // Lifted: 0.5 mm behind the plane (inside the tolerance) is put back on it.
        const V3 p0{0.0f, 0.0245f, 0.0f};
        V3 v{0.0f, -1.0f, 0.0f};
        V3 p1{p0[0], p0[1] - 1.0f / 60.0f, p0[2]};
        CHECK(collideOnPlane(p0, p1, v));
        CHECK(p1[1] - kRadius >= -1e-7f);
    }
    {
        // The analytic plane is the general rule with S = (p1.x, 0, p1.z).
        const V3 p0{0.3f, 0.05f, -0.2f};
        V3 a1{0.31f, -0.05f, -0.21f};
        V3 b1 = a1;
        V3 va{0.6f, -6.0f, -0.6f};
        V3 vb = va;
        const V3 S{a1[0], 0.0f, a1[2]};
        const V3 n{0.0f, 1.0f, 0.0f};
        const bool general = particleCollide(p0.data(), a1.data(), va.data(), kRadius, S.data(), n.data(), kRestitution, kThickness, kDt);
        const bool plane = particleCollidePlane(p0.data(), b1.data(), vb.data(), kRadius, 0.0f, kRestitution, kThickness, kDt);
        CHECK(general);
        CHECK(plane == general);
        CHECK(sameBits(a1, b1));
        CHECK(sameBits(va, vb));
    }
}

// ---- b: the bounce rig on the CPU ---------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 b: particles-bounce against the analytic plane") {
    const PlaneCollider plane{0.0f};
    const Track t = trackBirthZero(optionsWith(&plane), 248);
    REQUIRE(t.y.size() == 248u);
    // Birth index 0 is spawned after the update of step 0; the 54th step after it is the first impact.
    CHECK(firstBounced(t) == 54u);
    CHECK(std::fabs(t.vy[53]) >= 8.6f);
    CHECK(std::fabs(t.vy[53]) <= 8.7f);
    const float impact = std::fabs(t.vy[53]) + 9.81f / 60.0f;
    CHECK(impact >= 8.8f);
    CHECK(impact <= 8.9f);
    // PAR-2 between impacts: y_n = 4 - g t^2 / 2 - g t dt / 2, x_n = 0.5 t.
    for (u32 n = 1; n <= 53; ++n) {
        const double tn = n * static_cast<double>(kDt);
        CAPTURE(n);
        CHECK(std::fabs(std::fabs(t.y[n] - (4.0 - 9.81 * tn * tn / 2.0)) - 9.81 * tn * kDt / 2.0) < 1e-4);
        CHECK(std::fabs(t.x[n] - 0.5 * tn) < 1e-5);
    }
    // Control restitution-1: the height at step 90 after birth differs from the e = 0.5 run by more than 1 m.
    const Track one = trackBirthZero(optionsWith(&plane, 1.0f), 248);
    CHECK(std::fabs(one.y[90] - t.y[90]) > 1.0f);
    // Resting contact: no particle is ever more than PARTICLE_REST_TOLERANCE below y = r.
    float lowest = std::numeric_limits<float>::max();
    (void)runParticleRigWith("particles-bounce", 248, optionsWith(&plane), [&](u64, const ParticleResim& sim) {
        const std::span<const GPUParticle> pool = sim.pool();
        for (const GPUParticle& p : pool) lowest = std::min(lowest, p.position[1] - p.size);
    });
    CHECK(lowest >= -PARTICLE_REST_TOLERANCE);
}

// ---- c: resting contact --------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 c: a particle at rest never falls through the plane (N14)") {
    {
        PlaneCollider plane{0.0f};
        ParticleResim sim(16);
        ParticleResim::Params params;
        params.dt = kDt;
        params.collider = &plane;
        std::array<GPUEmitter, 1> e{restEmitter()};
        float lowest = std::numeric_limits<float>::max();
        u32 bounced = 0;
        for (u32 n = 0; n < 10000; ++n) {
            sim.step(std::span<const GPUEmitter>(e), params);
            e[0].spawnCount = 0;
            if (n == 0) continue;
            REQUIRE(sim.alive() == 1u);
            const GPUParticle& p = sim.pool()[0];
            lowest = std::min(lowest, p.position[1] - p.size);
            if ((p.flags & PARTICLE_FLAG_BOUNCED) != 0u) ++bounced;
        }
        CHECK(lowest >= -1e-6f);
        CHECK(bounced > 0u);
    }
    {
        // The plane alternates between 0 and -5e-4 (a reconstruction error inside the tolerance) at every step.
        PlaneCollider plane{0.0f};
        ParticleResim sim(16);
        ParticleResim::Params params;
        params.dt = kDt;
        params.collider = &plane;
        std::array<GPUEmitter, 1> e{restEmitter()};
        float lowest = std::numeric_limits<float>::max();
        for (u32 n = 0; n < 10000; ++n) {
            plane.height = n % 2 == 0 ? 0.0f : -5e-4f;
            sim.step(std::span<const GPUEmitter>(e), params);
            e[0].spawnCount = 0;
            if (n == 0) continue;
            REQUIRE(sim.alive() == 1u);
            const GPUParticle& p = sim.pool()[0];
            lowest = std::min(lowest, p.position[1] - p.size);
        }
        CHECK(lowest >= -5e-4f - 1e-6f);
    }
    {
        // Control `rest-strict`: the particle placed 5e-4 below the plane falls through under the round-0 rule and stays on the plane
        // under the contract.
        CHECK(lowestOfRestingRun(true, 5e-4f, 30) < -0.1f);
        CHECK(lowestOfRestingRun(false, 5e-4f, 30) - kRadius >= -1e-6f);
    }
}

// ---- d: restitution 1 (R16) ---------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 d: restitution 1, the apex moves by |v| dt (1 - 2 f) per bounce") {
    struct Case {
        float height;
        float f;
    };
    for (const Case c : {Case{0.0f, 0.513f}, Case{0.06f, 0.106f}, Case{-0.06f, 0.921f}}) {
        CAPTURE(c.height);
        const PlaneCollider plane{c.height};
        const Track t = trackBirthZero(optionsWith(&plane, 1.0f), 248);
        REQUIRE(firstBounced(t) == 54u);
        const float v = t.vy[53] + (-9.81f) * kDt;
        const float y1 = t.y[53] + v * kDt;
        const float d0 = t.y[53] - c.height - kRadius;
        const float d1 = y1 - c.height - kRadius;
        const float f = d0 / (d0 - d1);
        CHECK(std::fabs(f - c.f) < 0.01f);
        // The second impact: the velocity turns from down to up again.
        size_t second = t.vy.size();
        for (size_t n = 55; n < t.vy.size(); ++n)
            if (t.vy[n - 1] < 0.0f && t.vy[n] > 0.0f) {
                second = n;
                break;
            }
        REQUIRE(second < t.vy.size());
        float apex = -std::numeric_limits<float>::max();
        for (size_t n = 54; n < second; ++n) apex = std::max(apex, t.y[n]);
        const double predicted = 4.0 + static_cast<double>(std::fabs(v)) * kDt * (1.0 - 2.0 * static_cast<double>(f));
        const double diff = static_cast<double>(apex) - predicted;
        MESSAGE("F16 34 d: plane " << c.height << " f " << f << " apex " << apex << " second impact at step " << second);
        CHECK(diff >= -2e-5);
        CHECK(diff <= 9.81 * kDt * kDt / 8.0 + 2e-5);
    }
}

// ---- e: the depth path -------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 e: the depth path reconstructs the plane, its normal and its response") {
    const Eye eye = makeEye();
    const GPUParticleParams& params = eye.params;
    for (const float x : {-2.0f, 0.0f, 3.0f}) {
        for (const float z : {-3.0f, 0.0f, 2.0f}) {
            CAPTURE(x);
            CAPTURE(z);
            const V3 point{x, 0.01f, z};
            u32 px = 0;
            u32 py = 0;
            REQUIRE(particleCollidePixel(params, point.data(), px, py));
            glm::dvec3 hit(0.0);
            REQUIRE(planeHit(eye, px, py, 20.0, hit));
            V3 S{};
            REQUIRE(particleCollideSurface(params, px, py, planeDepth(eye, px, py, 20.0), S.data()));
            CHECK(std::fabs(S[1]) <= 1e-4f);
            CHECK(std::fabs(S[0] - hit.x) <= 1e-3);
            CHECK(std::fabs(S[2] - hit.z) <= 1e-3);
            V3 Sx{};
            V3 Sy{};
            REQUIRE(particleCollideSurface(params, px + 2, py, planeDepth(eye, px + 2, py, 20.0), Sx.data()));
            REQUIRE(particleCollideSurface(params, px, py + 2, planeDepth(eye, px, py + 2, 20.0), Sy.data()));
            V3 n{};
            REQUIRE(particleCollideTapNormal(S.data(), Sx.data(), Sy.data(), n.data()));
            particleCollideOrient(params, px, py, S.data(), n.data());
            CHECK(std::fabs(n[0]) <= 2e-3f);
            CHECK(std::fabs(n[1] - 1.0f) <= 2e-3f);
            CHECK(std::fabs(n[2]) <= 2e-3f);
        }
    }
    {
        // The orientation at the pixel of (0, 0.01, 0): the normal faces the camera.
        const V3 point{0.0f, 0.01f, 0.0f};
        u32 px = 0;
        u32 py = 0;
        REQUIRE(particleCollidePixel(params, point.data(), px, py));
        V3 S{};
        REQUIRE(particleCollideSurface(params, px, py, planeDepth(eye, px, py, 20.0), S.data()));
        V3 down{0.0f, -1.0f, 0.0f};
        particleCollideOrient(params, px, py, S.data(), down.data());
        CHECK(down[1] == 1.0f);
        V3 up{0.0f, 1.0f, 0.0f};
        particleCollideOrient(params, px, py, S.data(), up.data());
        CHECK(up[1] == 1.0f);
    }
    {
        // Behind the camera and outside the frustum: no pixel.
        u32 px = 0;
        u32 py = 0;
        const V3 behind{0.0f, 6.0f, 20.0f};
        const V3 outside{30.0f, 2.0f, 0.0f};
        CHECK_FALSE(particleCollidePixel(params, behind.data(), px, py));
        CHECK_FALSE(particleCollidePixel(params, outside.data(), px, py));
    }
    {
        // A pixel of the top row sees the sky: depth 0, no surface.
        CHECK(planeDepth(eye, 640, 0, 20.0) == 0.0f);
        V3 S{};
        CHECK_FALSE(particleCollideSurface(params, 640, 0, planeDepth(eye, 640, 0, 20.0), S.data()));
    }
    {
        // Two taps on one point: a degenerate cross product.
        const V3 S{1.0f, 2.0f, 3.0f};
        V3 n{};
        CHECK_FALSE(particleCollideTapNormal(S.data(), S.data(), S.data(), n.data()));
    }
    {
        // The response with the reconstructed (S, n) equals the response with the analytic plane.
        const V3 p0{0.0f, 0.05f, 0.0f};
        V3 p1{0.0f, -0.05f, 0.0f};
        V3 v{0.0f, -6.0f, 0.0f};
        u32 px = 0;
        u32 py = 0;
        REQUIRE(particleCollidePixel(params, p1.data(), px, py));
        V3 S{};
        V3 Sx{};
        V3 Sy{};
        REQUIRE(particleCollideSurface(params, px, py, planeDepth(eye, px, py, 20.0), S.data()));
        REQUIRE(particleCollideSurface(params, px + 2, py, planeDepth(eye, px + 2, py, 20.0), Sx.data()));
        REQUIRE(particleCollideSurface(params, px, py + 2, planeDepth(eye, px, py + 2, 20.0), Sy.data()));
        V3 n{};
        REQUIRE(particleCollideTapNormal(S.data(), Sx.data(), Sy.data(), n.data()));
        particleCollideOrient(params, px, py, S.data(), n.data());
        V3 q1 = p1;
        V3 qv = v;
        CHECK(particleCollide(p0.data(), p1.data(), v.data(), kRadius, S.data(), n.data(), kRestitution, kThickness, kDt));
        CHECK(particleCollidePlane(p0.data(), q1.data(), qv.data(), kRadius, 0.0f, kRestitution, kThickness, kDt));
        for (size_t i = 0; i < 3; ++i) CHECK(std::fabs(p1[i] - q1[i]) <= 1e-3f);
    }
}

// ---- f: the step constants -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 f: fillParticleCollisionParams writes the camera words and the collide flags only") {
    const std::array<float, 16> vp = engineVP();
    ParticleStepControl control(3);
    const GPUParticleParams base = control.params(4096, 5);
    for (const bool guide : {false, true}) {
        CAPTURE(guide);
        GPUParticleParams out = base;
        fillParticleCollisionParams(out, vp.data(), 1280, 720, guide);
        for (size_t i = 0; i < 16; ++i) CHECK(out.viewProjection[i] == vp[i]);
        CHECK(out.depthWidth == 1280u);
        CHECK(out.depthHeight == 720u);
        CHECK(out.flags == (guide ? 18u : 2u));
        // viewProjection * inverseViewProjection = identity (column-major: row i, column j at [4 j + i]).
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                float sum = 0.0f;
                for (size_t k = 0; k < 4; ++k) sum += out.viewProjection[4 * k + i] * out.inverseViewProjection[4 * j + k];
                CAPTURE(i);
                CAPTURE(j);
                CHECK(std::fabs(sum - (i == j ? 1.0f : 0.0f)) < 1e-4f);
            }
        }
        // Every other byte equals the input's.
        GPUParticleParams expected = base;
        std::memcpy(expected.viewProjection, out.viewProjection, sizeof(expected.viewProjection));
        std::memcpy(expected.inverseViewProjection, out.inverseViewProjection, sizeof(expected.inverseViewProjection));
        expected.depthWidth = 1280;
        expected.depthHeight = 720;
        expected.flags = out.flags;
        CHECK(std::memcmp(&expected, &out, sizeof(out)) == 0);
    }
    // A flag already set stays set.
    GPUParticleParams withFlag = base;
    withFlag.flags = PARTICLE_PARAM_SORT;
    fillParticleCollisionParams(withFlag, vp.data(), 1280, 720, true);
    CHECK(withFlag.flags == (1u | 2u | 16u));
}

// ---- g: the rules --------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 g: particleSceneCollides and particleCollisionReady") {
    ECS ecs;
    const ECS& view = ecs;
    CHECK_FALSE(particleSceneCollides(view));
    const EntityID plain = ecs.createEntity();
    ParticleEmitterComponent emitter;
    emitter.flags = EMITTER_FLAG_ADDITIVE;
    ecs.addComponent(plain, ParticleEmitterComponent(emitter));
    CHECK_FALSE(particleSceneCollides(view));
    const EntityID colliding = ecs.createEntity();
    emitter.flags = EMITTER_FLAG_COLLIDE_DEPTH;
    ecs.addComponent(colliding, ParticleEmitterComponent(emitter));
    CHECK(particleSceneCollides(view));
    ecs.destroyEntity(colliding);
    CHECK_FALSE(particleSceneCollides(view));

    for (const bool collides : {false, true})
        for (const bool pipelineFinal : {false, true})
            for (const bool copyReady : {false, true}) {
                CAPTURE(collides);
                CAPTURE(pipelineFinal);
                CAPTURE(copyReady);
                CHECK(particleCollisionReady(collides, pipelineFinal, copyReady) == (!collides || (pipelineFinal && copyReady)));
            }
}

// ---- h: the graph reads --------------------------------------------------------------------------------------------------------------

namespace {

const rg::PassNode* passNamed(const rg::RenderGraph& g, const std::string& name) {
    for (const rg::PassNode& p : g.passes())
        if (p.name == name) return &p;
    return nullptr;
}

int passIndexOf(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

} // namespace

TEST_CASE("F16 34 h: Particle step reads the copy and the guide with generated barriers") {
    for (const bool withGuide : {true, false}) {
        CAPTURE(withGuide);
        rg::RenderGraph g;
        rg::TextureRef copy;
        rg::TextureRef guide;
        rg::TextureRef point;
        g.addPass("copy", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            copy = b.createTexture("copy", {rg::Format::R32Float, 1280, 720});
            copy = b.write(copy, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setSideEffect();
        }, {});
        g.addPass("guides", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            guide = b.createTexture("guide", {rg::Format::RGBA16Float, 1280, 720});
            guide = b.write(guide, rg::Usage::ShaderWrite, rg::StageDispatch);
            point = b.createTexture("point", {rg::Format::RGBA16Float, 1280, 720});
            point = b.write(point, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setSideEffect();
        }, {});
        g.addPass("overflow", rg::PassType::Raster, [&](rg::PassBuilder& b) {
            point = b.writeColor(point, 0, rg::LoadIntent::Preserve);
            guide = b.writeColor(guide, 1, rg::LoadIntent::Preserve);
            b.setSideEffect();
        }, {});
        g.addPass("pack", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            guide = b.write(guide, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setSideEffect();
        }, {});
        g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            declareParticleCollisionReads(b, copy, withGuide ? guide : rg::TextureRef{});
            b.setSideEffect();
        }, {});

        const rg::PassNode* step = passNamed(g, "Particle step");
        REQUIRE(step != nullptr);
        REQUIRE(step->reads.size() == (withGuide ? 2u : 1u));
        for (const auto& read : step->reads) {
            CHECK(read.usage == rg::Usage::ShaderRead);
            CHECK(read.stages == rg::StageDispatch);
        }
        CHECK(step->reads[0].resource == copy.resource);
        if (withGuide) CHECK(step->reads[1].resource == guide.resource);

        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int index = passIndexOf(g, "Particle step");
        REQUIRE(index >= 0);
        const u32 position = c.position(static_cast<u32>(index));
        REQUIRE(position != ~0u);
        u32 before = 0;
        u32 after = 0;
        bool any = false;
        for (const rg::PassBarriers& pb : c.barriers) {
            if (pb.position != position) continue;
            for (const rg::Barrier& barrier : pb.barriers) {
                before |= static_cast<u32>(barrier.beforeStages);
                after |= static_cast<u32>(barrier.afterStages);
                any = true;
            }
        }
        REQUIRE(any);
        CHECK(before == static_cast<u32>(rg::StageDispatch));
        CHECK((after & static_cast<u32>(rg::StageDispatch)) != 0u);
    }
}

// ---- i: the collided counter -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 i: consume accumulates counter word 6 and only for consistent words") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ParticleEmitterComponent emitter;
    emitter.rate = 60.0f;
    ecs.addComponent(e, ParticleEmitterComponent(emitter));
    ParticleStepControl control(3);
    std::vector<u32> words(PARTICLE_COUNTER_WORDS, 0u);

    REQUIRE(control.sync(ecs, true, true, kDt, 0));
    control.recordSlot(0);
    words[PARTICLE_COUNTER_WRITTEN] = 1u;
    words[6] = 5u;
    CHECK(control.consume(0, words));
    CHECK(control.totals().collidedTotal == 5u);

    // Not written: inconsistent, adds nothing.
    REQUIRE(control.sync(ecs, true, true, kDt, 1));
    control.recordSlot(0);
    words[PARTICLE_COUNTER_WRITTEN] = 0u;
    CHECK_FALSE(control.consume(0, words));
    CHECK(control.totals().collidedTotal == 5u);

    // DROPPED differs from the sum of dropped[e]: inconsistent, adds nothing.
    REQUIRE(control.sync(ecs, true, true, kDt, 2));
    control.recordSlot(0);
    words[PARTICLE_COUNTER_WRITTEN] = 1u;
    words[PARTICLE_COUNTER_DROPPED] = 3u;
    CHECK_FALSE(control.consume(0, words));
    CHECK(control.totals().collidedTotal == 5u);

    // Consistent again: 5 + 2.
    REQUIRE(control.sync(ecs, true, true, kDt, 3));
    control.recordSlot(0);
    words[PARTICLE_COUNTER_DROPPED] = 0u;
    words[6] = 2u;
    CHECK(control.consume(0, words));
    CHECK(control.totals().collidedTotal == 7u);
}

// ---- j: the kernel text --------------------------------------------------------------------------------------------------------------

namespace {

const char* const kBlock = R"MSL(
static uint particleDepthCollide(constant GPUParticleParams& p, const device GPUEmitter& e, device GPUParticle& q,
                                 thread const float* p0, texture2d<float, access::read> depth,
                                 texture2d<float, access::read> guide) {
    float p1[3] = {q.position[0], q.position[1], q.position[2]};
    float v[3]  = {q.velocity[0], q.velocity[1], q.velocity[2]};
    uint px = 0u;
    uint py = 0u;
    if (!particleCollidePixel(p, p1, px, py)) return 0u;
    float S[3] = {0.0f, 0.0f, 0.0f};
    if (!particleCollideSurface(p, px, py, depth.read(uint2(px, py)).x, S)) return 0u;
    float n[3]  = {0.0f, 0.0f, 0.0f};
    bool guided = false;
    if ((p.flags & PARTICLE_PARAM_COLLIDE_GUIDE) != 0u) {
        const float4 g = guide.read(uint2(px, py));
        guided         = g.w > 0.5f && particleCollideUnit(g.x, g.y, g.z, n);
    }
    if (!guided) {
        const uint qx = px + PARTICLE_COLLIDE_TAP < p.depthWidth ? px + PARTICLE_COLLIDE_TAP : px - PARTICLE_COLLIDE_TAP;
        const uint qy = py + PARTICLE_COLLIDE_TAP < p.depthHeight ? py + PARTICLE_COLLIDE_TAP : py - PARTICLE_COLLIDE_TAP;
        float Sx[3] = {0.0f, 0.0f, 0.0f};
        float Sy[3] = {0.0f, 0.0f, 0.0f};
        if (!particleCollideSurface(p, qx, py, depth.read(uint2(qx, py)).x, Sx)) return 0u;
        if (!particleCollideSurface(p, px, qy, depth.read(uint2(px, qy)).x, Sy)) return 0u;
        if (!particleCollideTapNormal(S, Sx, Sy, n)) return 0u;
    }
    particleCollideOrient(p, px, py, S, n);
    if (!particleCollide(p0, p1, v, q.size, S, n, e.restitution, e.collisionThickness, p.dt)) return 0u;
    q.position[0] = p1[0];
    q.position[1] = p1[1];
    q.position[2] = p1[2];
    q.velocity[0] = v[0];
    q.velocity[1] = v[1];
    q.velocity[2] = v[2];
    q.flags |= PARTICLE_FLAG_BOUNCED;
    return 1u;
}
)MSL";

// The kernel of `copy` is the base kernel with the three appended parameters and the four insertions of brief 34.
bool kernelMatches(const std::string& baseSource, const std::string& copySource) {
    const KernelParts base = partsOf(baseSource, "particle_update");
    const KernelParts copy = partsOf(copySource, "particle_update_depth");
    REQUIRE(base.found);
    if (!copy.found) return false;
    const std::string signature =
        base.signature + ", device atomic_uint* counters [[buffer(7)]], texture2d<float, access::read> depth [[texture(0)]], "
                         "texture2d<float, access::read> guide [[texture(1)]]";
    if (copy.signature != signature) return false;
    std::string expected = replaceOnce(base.body, "bool survive = false;", "bool survive = false; uint collided = 0u;");
    expected = replaceOnce(expected, "const uint slot = particleEmitterSlot(q.emitter);",
                           "const uint slot = particleEmitterSlot(q.emitter); const float p0[3] = {q.position[0], q.position[1], q.position[2]};");
    expected = replaceOnce(expected, "p.gravity[2], p.dt);",
                           "p.gravity[2], p.dt); if (survive && (emitters[slot].flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) collided = "
                           "particleDepthCollide(p, emitters[slot], q, p0, depth, guide);");
    expected = replaceOnce(expected, "if (lane == 0u) groups[gid] = t; }",
                           "if (lane == 0u) groups[gid] = t; } const uint c = simd_sum(collided); if (lane == 0u && c != 0u) "
                           "atomic_fetch_add_explicit(&counters[PARTICLE_COUNTER_COLLIDED], c, memory_order_relaxed);");
    return copy.body == expected;
}

// The normalised text of particleDepthCollide, from `static uint particleDepthCollide(` to its closing brace.
std::string blockOf(const std::string& source) {
    const std::string code = stripNonCode(source);
    const std::string head = "static uint particleDepthCollide(";
    const size_t start = code.find(head);
    if (start == std::string::npos) return {};
    const size_t open = start + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    const size_t bodyOpen = code.find('{', close);
    if (bodyOpen == std::string::npos) return {};
    const size_t bodyClose = matching(code, bodyOpen);
    if (bodyClose == std::string::npos) return {};
    return normalise(code.substr(start, bodyClose - start + 1));
}

} // namespace

TEST_CASE("F16 34 j: particle_update_depth is the base kernel plus the stated insertions") {
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    const std::string base = readFile(root / "shaders/particles.metal");
    const std::string copy = readFile(root / "shaders/particles_collide.metal");
    REQUIRE_FALSE(base.empty());
    REQUIRE_FALSE(copy.empty());

    // Exactly one kernel, by name; no division in the file.
    const std::string code = stripNonCode(copy);
    std::vector<std::string> names;
    const std::regex declaration("kernel[ \\t\\r\\n]+void[ \\t\\r\\n]+([A-Za-z0-9_]+)");
    for (auto it = std::sregex_iterator(code.begin(), code.end(), declaration); it != std::sregex_iterator(); ++it) names.push_back((*it)[1]);
    CHECK(names == std::vector<std::string>{"particle_update_depth"});
    CHECK(code.find('/') == std::string::npos);

    CHECK(kernelMatches(base, copy));
    CHECK(blockOf(copy) == normalise(kBlock));

    // Canaries: one more changed token is flagged.
    CHECK_FALSE(kernelMatches(base, replaceOnce(copy, "uint collided    = 0u;", "uint collided    = 1u;")));
    CHECK_FALSE(blockOf(replaceOnce(copy, "uint2(qx, py)).x, Sx", "uint2(px, qy)).x, Sx")) == normalise(kBlock));
}

// ---- k: the rigs ---------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 k: the bounce rig names and fields") {
    const std::span<const std::string_view> names = ParticleValidation::collisionScenarios();
    REQUIRE(names.size() == 4u);
    CHECK(names[0] == "particles-bounce");
    CHECK(names[1] == "particles-bounce-lit");
    CHECK(names[2] == "particles-bounce-offscreen");
    CHECK(names[3] == "particles-bounce-late");
    const std::span<const std::string_view> base = ParticleValidation::scenarios();
    REQUIRE(base.size() == 3u);
    CHECK(base[0] == "particles-pool");
    CHECK(base[1] == "particles-pool-late");
    CHECK(base[2] == "particles-budget");

    for (const char* good : {"particles-bounce", "particles-bounce/mirror=1", "particles-bounce-lit", "particles-bounce-offscreen",
                             "particles-bounce-offscreen/onscreen=1", "particles-bounce-late", "particles-budget/collide=1",
                             "particles-budget/n=1048576/collide=1"}) {
        CAPTURE(good);
        CHECK(ParticleValidation::validScenario(good));
    }
    for (const char* bad : {"particles-bounce/mirror=0", "particles-bounce-lit/mirror=1", "particles-bounce/onscreen=1",
                            "particles-budget/collide=1/bg=1", "particles-budget/bg=1/collide=1", "particles-budget/collide=1/collide=1",
                            "particles-pool/collide=1", "particles-bounce/x=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(ParticleValidation::validScenario(bad));
    }
    for (const char* name : {"particles-bounce", "particles-bounce-lit", "particles-bounce-offscreen", "particles-bounce-late",
                             "particles-budget/collide=1"}) {
        CAPTURE(name);
        CHECK(materialScenario(name).environment == 0.0f);
    }
}

TEST_CASE("F16 34 k: the spec of the bounce rigs, field by field") {
    struct Expect {
        const char* name;
        float       x, floor;
        bool        mirror, lit;
        u32         create;
    };
    for (const Expect& x : {Expect{"particles-bounce", 0.0f, 20.0f, false, false, 0}, Expect{"particles-bounce/mirror=1", 0.0f, 20.0f, true, false, 0},
                            Expect{"particles-bounce-lit", 0.0f, 20.0f, false, true, 0},
                            Expect{"particles-bounce-offscreen", 30.0f, 100.0f, false, false, 0},
                            Expect{"particles-bounce-offscreen/onscreen=1", 0.0f, 100.0f, false, false, 0},
                            Expect{"particles-bounce-late", 0.0f, 20.0f, false, false, 60}}) {
        CAPTURE(x.name);
        const ParticleRigSpec s = ParticleValidation::spec(x.name);
        CHECK(s.capacity == 4096u);
        CHECK(s.bounceFloor == x.floor);
        CHECK(s.bounceMirror == x.mirror);
        CHECK(s.bounceLit == x.lit);
        CHECK(s.createFrame == x.create);
        CHECK_FALSE(s.late);
        CHECK_FALSE(s.script);
        CHECK_FALSE(s.floor);
        CHECK_FALSE(s.backdrop);
        CHECK(s.cameraPosition == glm::vec3(0.0f, 6.0f, 8.0f));
        CHECK(s.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
        REQUIRE(s.emitters.size() == 1u);
        const ParticleRigEmitter& r = s.emitters[0];
        CHECK(r.position == glm::vec3(x.x, 4.0f, 0.0f));
        CHECK(r.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        const ParticleEmitterComponent& c = r.component;
        CHECK(c.shape == EMITTER_SHAPE_POINT);
        CHECK(c.rate == 60.0f);
        CHECK(c.lifetimeMin == 4.0f);
        CHECK(c.lifetimeMax == 4.0f);
        CHECK(c.velocity == glm::vec3(0.5f, 0.0f, 0.0f));
        CHECK(c.spreadAngle == 0.0f);
        CHECK(c.speedJitter == 0.0f);
        CHECK(c.sizeJitter == 0.0f);
        CHECK(c.gravityScale == 1.0f);
        CHECK(c.drag == 0.0f);
        CHECK(c.sizeStart == 0.025f);
        CHECK(c.sizeEnd == 0.025f);
        CHECK(c.restitution == 0.5f);
        CHECK(c.collisionThickness == 0.25f);
        CHECK(c.seed == 41u);
        CHECK(c.flags == EMITTER_FLAG_COLLIDE_DEPTH);
    }
    CHECK(ParticleValidation::BounceLateFrame == 60u);

    // particles-budget/collide=1: the budget emitter with the collision fields, every other field the budget's.
    const ParticleRigSpec budget = ParticleValidation::spec("particles-budget");
    const ParticleRigSpec collide = ParticleValidation::spec("particles-budget/collide=1");
    CHECK(collide.collide);
    CHECK_FALSE(budget.collide);
    CHECK(collide.capacity == budget.capacity);
    CHECK(collide.backdrop == budget.backdrop);
    CHECK(collide.cameraPosition == budget.cameraPosition);
    REQUIRE(collide.emitters.size() == 1u);
    REQUIRE(budget.emitters.size() == 1u);
    ParticleEmitterComponent expected = budget.emitters[0].component;
    CHECK(collide.emitters[0].component.flags == EMITTER_FLAG_COLLIDE_DEPTH);
    CHECK(collide.emitters[0].component.collisionThickness == 0.25f);
    CHECK(collide.emitters[0].component.restitution == 0.5f);
    expected.flags = EMITTER_FLAG_COLLIDE_DEPTH;
    expected.collisionThickness = 0.25f;
    expected.restitution = 0.5f;
    CHECK(std::memcmp(&expected, &collide.emitters[0].component, sizeof(expected)) == 0);
    CHECK(ParticleValidation::spec("particles-budget/n=1048576/collide=1").capacity == 1048576u);
}

TEST_CASE("F16 34 k: the late bounce rig creates its emitter at its 61st update") {
    ParticleValidation bench("particles-bounce-late");
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    bench.setup(ecs, scene, textures);
    CHECK_FALSE(bench.script().created());
    for (u32 i = 1; i <= 61; ++i) {
        bench.update(kDt, ecs);
        CAPTURE(i);
        CHECK(bench.script().created() == (i >= 61));
    }
    bench.teardown(ecs, scene);
}

TEST_CASE("F16 34 k: the off-screen rig really is off screen, the on-screen path is on screen") {
    const Eye eye = makeEye();
    u32 px = 0;
    u32 py = 0;
    for (const float x : {30.0f, 31.0f, 32.0f})
        for (const float y : {0.0f, 2.0f, 4.0f}) {
            const V3 point{x, y, 0.0f};
            CAPTURE(x);
            CAPTURE(y);
            CHECK_FALSE(particleCollidePixel(eye.params, point.data(), px, py));
        }
    const V3 top{0.0f, 4.0f, 0.0f};
    const V3 bottom{0.0f, 0.03f, 0.0f};
    CHECK(particleCollidePixel(eye.params, top.data(), px, py));
    CHECK(particleCollidePixel(eye.params, bottom.data(), px, py));
}

// ---- l: identity ---------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 l: runParticleRigWith without options is runParticleRig (particles-pool)") {
    for (const u32 k : {0u, 1u}) {
        CAPTURE(k);
        CHECK(sameRun(runParticleRigWith("particles-pool", 600, optionsWith(nullptr, -1.0f, k)), runParticleRig("particles-pool", 600, k)));
    }
}

TEST_CASE("F16 34 l: runParticleRigWith without options is runParticleRig (particles-bounce), and nothing bounces without a collider") {
    CHECK(sameRun(runParticleRigWith("particles-bounce", 248, optionsWith(nullptr)), runParticleRig("particles-bounce", 248, 0)));
    u32 bounced = 0;
    (void)runParticleRigWith("particles-bounce", 248, optionsWith(nullptr), [&](u64, const ParticleResim& sim) {
        const std::span<const GPUParticle> pool = sim.pool();
        for (const GPUParticle& p : pool) bounced += (p.flags & PARTICLE_FLAG_BOUNCED) != 0u ? 1u : 0u;
    });
    CHECK(bounced == 0u);
}

// ---- m: a CPU preview of PAR-3 ------------------------------------------------------------------------------------------------------

TEST_CASE("F16 34 m: the kernel stand-in on the 20 m floor stays within 1 % of the fall height of the analytic plane") {
    const Eye eye = makeEye();
    ParticleRigScript script(ParticleValidation::spec("particles-bounce"));
    ECS ecs;
    EmitterTable table;
    DepthStandIn stand(script.spec().capacity, eye, 20.0);
    script.createEmitters(ecs);

    std::vector<std::vector<GPUParticle>> standSteps;
    for (u64 n = 0; n < 248; ++n) {
        script.beforeStep(ecs, n);
        table.sync(ecs, ParticleValidation::Step);
        ecs.endFrame();
        stand.step(table.emitters());
        standSteps.emplace_back(stand.pool().begin(), stand.pool().end());
    }

    const PlaneCollider plane{0.0f};
    double maxError = 0.0;
    bool sameSet = true;
    (void)runParticleRigWith("particles-bounce", 248, optionsWith(&plane), [&](u64 n, const ParticleResim& sim) {
        const std::span<const GPUParticle> reference = sim.pool();
        const std::vector<GPUParticle>& other = standSteps[static_cast<size_t>(n)];
        if (reference.size() != other.size()) {
            sameSet = false;
            return;
        }
        for (size_t i = 0; i < reference.size(); ++i) {
            if (reference[i].birthIndex != other[i].birthIndex) {
                sameSet = false;
                continue;
            }
            if (reference[i].birthIndex >= 8u) continue;
            for (size_t k = 0; k < 3; ++k)
                maxError = std::max(maxError, static_cast<double>(std::fabs(reference[i].position[k] - other[i].position[k])));
        }
    });
    MESSAGE("F16 34 m: the maximum position error over the first 8 particles and 248 steps: " << maxError << " m (bound " << 0.01 * 3.975 << ")");
    CHECK(sameSet);
    CHECK(maxError <= 0.01 * 3.975);
}

// ---- n: the launcher -----------------------------------------------------------------------------------------------------------------

namespace {

using Args = std::vector<std::string>;

// An option already present has its value replaced in place, a new one is appended.
void setOption(Args& args, const std::string& flag, const std::string& value) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) {
        args.push_back(flag);
        args.push_back(value);
    } else {
        REQUIRE(it + 1 != args.end());
        *(it + 1) = value;
    }
}

// "Removed" drops the option with its value (or the bare flag).
void removeOption(Args& args, const std::string& flag, bool withValue) {
    const auto it = std::find(args.begin(), args.end(), flag);
    REQUIRE(it != args.end());
    args.erase(it, it + (withValue ? 2 : 1));
}

Args bounceCommand(const std::string& scene, const std::string& frames, const std::string& warmup) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", frames, "--warmup",
            warmup, "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--particle-capacity", "4096", "--debug-particles", "1", "--debug-particles-dump", "/tmp/f16-34/dump"};
}

void makeLit(Args& a) {
    setOption(a, "--rt", "on");
    setOption(a, "--shadows", "rt");
    setOption(a, "--lighting", "restir");
    setOption(a, "--lighting-denoise", "custom");
}

} // namespace

TEST_CASE("F16 34 n: the launcher accepts every rig command of brief 34") {
    struct Rig {
        std::string name;
        Args        args;
    };
    std::vector<Rig> rigs;
    rigs.push_back({"bounce", bounceCommand("particles-bounce", "256", "0")});
    {
        Args a = bounceCommand("particles-bounce-lit", "256", "0");
        makeLit(a);
        rigs.push_back({"lit", a});
        Args fog = a;
        setOption(fog, "--fog", "on");
        rigs.push_back({"lit-fog", fog});
        Args async = a;
        async.push_back("--debug-async-compute");
        rigs.push_back({"lit-async", async});
        Args transients = a;
        transients.push_back("--debug-graph-transients");
        rigs.push_back({"lit-transients", transients});
    }
    rigs.push_back({"offscreen", bounceCommand("particles-bounce-offscreen", "256", "0")});
    rigs.push_back({"onscreen", bounceCommand("particles-bounce-offscreen/onscreen=1", "256", "0")});
    {
        Args a = bounceCommand("particles-bounce", "256", "0");
        a.insert(a.end(), {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"});
        rigs.push_back({"overflow", a});
        Args apple9 = bounceCommand("particles-bounce", "256", "0");
        apple9.insert(apple9.end(), {"--force-family", "apple9"});
        rigs.push_back({"apple9", apple9});
        Args frustum = bounceCommand("particles-bounce", "256", "0");
        frustum.insert(frustum.end(), {"--meshlet-cull", "frustum"});
        rigs.push_back({"frustum", frustum});
        Args temporal = bounceCommand("particles-bounce", "256", "0");
        setOption(temporal, "--upscaler", "temporal");
        rigs.push_back({"temporal", temporal});
        Args off = bounceCommand("particles-bounce", "256", "0");
        setOption(off, "--transparency", "off");
        removeOption(off, "--debug-particles", true);
        removeOption(off, "--debug-particles-dump", true);
        off.insert(off.end(), {"--dump-graph", "/tmp/f16-34/graph.dot"});
        rigs.push_back({"transparency-off", off});
    }
    rigs.push_back({"mirrored", bounceCommand("particles-bounce/mirror=1", "256", "0")});
    rigs.push_back({"late", bounceCommand("particles-bounce-late", "256", "64")});
    {
        Args a = bounceCommand("particles-bounce-late", "472", "128");
        removeOption(a, "--pipeline-sync", false);
        rigs.push_back({"late-async", a});
    }
    for (Rig& rig : rigs) {
        rig.args.push_back("--report");
        rig.args.push_back("/tmp/f16-34/report.json");
        CAPTURE(rig.name);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs(rig.args, options, error);
        CHECK_MESSAGE(ok, error);
    }
}
