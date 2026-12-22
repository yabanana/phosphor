// F16 ticket 30: the shared particle maths (renderer/particle_math.h) -- source-text rules first.
//
// The step contract restricts particle arithmetic to + - *, comparisons, integer operations, exact u32 -> float
// conversion and the correctly rounded square root, and every function of the header must switch floating-point
// contraction off (PHOSPHOR_FP_STRICT is the first statement of its body): on one build two runs are byte-identical even
// with FMA contraction, so only this text check and the MSL compile keep the CPU path strict.

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace std::string_literals;

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash
// continuations).  Newlines are kept, so the code that remains has its original line structure.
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

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// The forbidden tokens of the particle path in the CODE of `source`: a `/` operator, and the identifiers exp, pow,
// sin, cos, normalize, length followed by `(`.
std::vector<std::string> forbiddenTokens(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    for (size_t i = 0; i < code.size(); ++i)
        if (code[i] == '/') found.push_back("operator /");
    for (const char* name : {"exp", "pow", "sin", "cos", "normalize", "length"}) {
        const std::string id = name;
        for (size_t at = code.find(id); at != std::string::npos; at = code.find(id, at + 1)) {
            if (at > 0 && isIdentChar(code[at - 1])) continue;
            size_t end = at + id.size();
            if (end < code.size() && isIdentChar(code[end])) continue;
            while (end < code.size() && std::isspace(static_cast<unsigned char>(code[end]))) ++end;
            if (end < code.size() && code[end] == '(') found.push_back(id + "(");
        }
    }
    return found;
}

// Function bodies of `source` (a `{` after a `)` outside any function body) whose first statement is not
// PHOSPHOR_FP_STRICT; `bodies` counts the bodies found.
std::vector<std::string> bodiesWithoutStrict(const std::string& source, size_t& bodies) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> bad;
    bodies = 0;
    int depth = 0;       // braces open inside the current function body (0 = outside any function)
    for (size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '{') {
            if (depth > 0) {
                ++depth;
                continue;
            }
            size_t p = i;
            while (p > 0 && std::isspace(static_cast<unsigned char>(code[p - 1]))) --p;
            if (p == 0 || code[p - 1] != ')') continue; // namespace, struct, initialiser
            ++bodies;
            depth = 1;
            size_t q = i + 1;
            while (q < code.size() && std::isspace(static_cast<unsigned char>(code[q]))) ++q;
            if (code.compare(q, 18, "PHOSPHOR_FP_STRICT") != 0 || (q + 18 < code.size() && isIdentChar(code[q + 18]))) {
                size_t nameEnd = p - 1, open = 1;
                while (nameEnd > 0 && open > 0) {
                    --nameEnd;
                    if (code[nameEnd] == ')') ++open;
                    if (code[nameEnd] == '(') --open;
                }
                size_t nameStart = nameEnd;
                while (nameStart > 0 && isIdentChar(code[nameStart - 1])) --nameStart;
                bad.push_back(code.substr(nameStart, nameEnd - nameStart));
            }
        } else if (code[i] == '}' && depth > 0) {
            --depth;
        }
    }
    return bad;
}

} // namespace

TEST_CASE("F16.3 particle_math.h has no division, exp, pow, sin, cos, normalize or length in its code") {
    // The scanner itself, on test-local strings (the ticket's division-canary, asserted here, not only recorded).
    CHECK_FALSE(forbiddenTokens("float f(float x) { x = x / 2.0f; return x; }").empty());
    CHECK(forbiddenTokens("float f(float x) { // a/b and sin(x) in a comment\n return x; }").empty());
    CHECK(forbiddenTokens("/* a/b, exp(1), pow(2, 3) */ float f(float x) { return x; }").empty());
    CHECK(forbiddenTokens("#include \"renderer/cull_math.h\"\nfloat f(float x) { return x; }").empty());
    CHECK(forbiddenTokens("const char* s = \"a/b\"; float sinSpread(float x) { return x; }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return std::sqrt(x) + sin (x); }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return normalize(x); }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return std::pow(x, 2.0f); }").empty());

    const auto found = forbiddenTokens(readSource("src/renderer/particle_math.h"));
    CHECK(found.empty());
    for (const auto& token : found) MESSAGE("forbidden token in particle_math.h: " << token);
}

TEST_CASE("F16.3 every function body of particle_math.h starts with PHOSPHOR_FP_STRICT") {
    size_t bodies = 0;
    CHECK(bodiesWithoutStrict("inline float f(float x) { return x * x; }", bodies).size() == 1);
    CHECK(bodies == 1);
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT\n return x * x; }", bodies).empty());
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT_OFF\n return x; }", bodies).size() == 1);
    CHECK(bodiesWithoutStrict("struct S { float a; }; inline float f(float x) { PHOSPHOR_FP_STRICT\n if (x > 0.0f) { x = x * 2.0f; }\n return x; }", bodies).empty());
    CHECK(bodies == 1);
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT\n return x; }\ninline float g(float x) { return x; }", bodies) ==
          std::vector<std::string>{"g"});
    CHECK(bodies == 2);

    const auto bad = bodiesWithoutStrict(readSource("src/renderer/particle_math.h"), bodies);
    CHECK(bodies >= 6);
    CHECK(bad.empty());
    for (const auto& name : bad) MESSAGE("function without PHOSPHOR_FP_STRICT in particle_math.h: " << name);
}

// ---------------------------------------------------------------------------
// Behaviour of the shared maths (compiled as C++; the GPU compiles the same header).
// ---------------------------------------------------------------------------

#include "renderer/particle_math.h"

#include <array>
#include <cmath>
#include <cstring>

using namespace phosphor;

namespace {

GPUEmitter baseEmitter() {
    GPUEmitter e{};
    e.localToWorld[0] = e.localToWorld[5] = e.localToWorld[10] = e.localToWorld[15] = 1.0f;
    e.shapeExtent[0] = e.shapeExtent[1] = e.shapeExtent[2] = 1.0f;
    e.velocity[2]  = 2.0f;
    e.lifetimeMin  = 1.0f;
    e.lifetimeMax  = 2.0f;
    e.sizeStart    = 0.1f;
    e.seed         = 7;
    e.generation   = 3;
    e.flags        = EMITTER_FLAG_VALID;
    return e;
}

} // namespace

TEST_CASE("F16.3 particleHash: deterministic, every input matters") {
    CHECK(particleHash(1, 2, 3) == particleHash(1, 2, 3));
    CHECK(particleHash(1, 2, 3) != particleHash(2, 2, 3));
    CHECK(particleHash(1, 2, 3) != particleHash(1, 3, 3));
    CHECK(particleHash(1, 2, 3) != particleHash(1, 2, 4));
    // The unit value is a multiple of 2^-24 in [0, 1).
    for (u32 i = 0; i < 1000; ++i) {
        const float u = particleUnit(5, i, i & 7u);
        CHECK(u >= 0.0f);
        CHECK(u < 1.0f);
        CHECK(std::ldexp(static_cast<double>(u), 24) == std::floor(std::ldexp(static_cast<double>(u), 24)));
    }
}

TEST_CASE("F16.3 particleUnit: 2^16 births x 8 channels fall in 16 bins within 3 sigma") {
    constexpr u32 births = 1u << 16;
    const double expected = births / 16.0;
    const double sigma    = std::sqrt(births * (1.0 / 16.0) * (15.0 / 16.0));
    double worst = 0.0;
    for (u32 channel = 0; channel < 8; ++channel) {
        std::array<u32, 16> bins{};
        for (u32 b = 0; b < births; ++b) ++bins[static_cast<size_t>(particleUnit(0x1234u, b, channel) * 16.0f)];
        for (u32 k = 0; k < 16; ++k) {
            const double z = std::fabs(bins[k] - expected) / sigma;
            worst = std::max(worst, z);
            CHECK(z <= 3.0);
        }
    }
    MESSAGE("largest bin deviation " << worst << " sigma (bound 3)");
}

TEST_CASE("F16.3 emitter word: slot in bits 0-15, generation low 16 bits in bits 16-31") {
    CHECK(particleEmitterWord(5, 7) == 0x00070005u);
    CHECK(particleEmitterWord(65535, 65536 + 9) == 0x0009ffffu);
    CHECK(particleEmitterSlot(0x00070005u) == 5u);
    CHECK(particleEmitterGeneration(0x00070005u) == 7u);
    GPUEmitter e = baseEmitter();
    e.generation = 65536 + 3;
    CHECK_FALSE(particleOrphan(particleEmitterWord(0, 3), e));
    e.generation = 4;
    CHECK(particleOrphan(particleEmitterWord(0, 3), e));
    e.generation = 3;
    e.flags      = 0;
    CHECK(particleOrphan(particleEmitterWord(0, 3), e));
}

TEST_CASE("F16.3 sampling: velocity directions are inside their cone and unit length") {
    double worstNorm = 0.0;
    double worstCone = 0.0; // most negative d.z - (cos(angle) - 1e-6)
    for (float angle : {0.0f, 0.35f, 0.6f, 1.2f, 1.5707964f}) {
        GPUEmitter e = baseEmitter();
        e.spreadAngle = angle;
        e.sinSpread   = std::sin(angle);
        const double cosAngle = std::cos(static_cast<double>(angle));
        for (u32 b = 0; b < 40000; ++b) {
            float d[3];
            particleSampleCone(e, b, d);
            const double norm = static_cast<double>(d[0]) * d[0] + static_cast<double>(d[1]) * d[1] + static_cast<double>(d[2]) * d[2];
            worstNorm = std::max(worstNorm, std::fabs(norm - 1.0));
            worstCone = std::min(worstCone, static_cast<double>(d[2]) - (cosAngle - 1e-6));
            CHECK(static_cast<double>(d[2]) >= cosAngle - 1e-6);
            CHECK(std::fabs(norm - 1.0) <= 4e-7);
        }
    }
    MESSAGE("max | dot(d,d) - 1 | = " << worstNorm << " (bound 4e-7); min margin to the cone = " << worstCone + 0.0 << " (>= 0 inside)");
}

TEST_CASE("F16.3 sampling: positions of every shape stay inside their extent") {
    GPUEmitter sphere = baseEmitter();
    sphere.shape = EMITTER_SHAPE_SPHERE;
    sphere.shapeExtent[0] = 0.3f;
    GPUEmitter disc = baseEmitter();
    disc.shape = EMITTER_SHAPE_DISC;
    disc.shapeExtent[0] = 0.5f;
    GPUEmitter box = baseEmitter();
    box.shape = EMITTER_SHAPE_BOX;
    box.shapeExtent[0] = 0.5f;
    box.shapeExtent[1] = 0.25f;
    box.shapeExtent[2] = 0.1f;
    GPUEmitter point = baseEmitter();
    u32 originSphere = 0;
    for (u32 b = 0; b < 20000; ++b) {
        float p[3];
        particleSamplePosition(sphere, sphere.seed, b, p);
        const double r2 = static_cast<double>(p[0]) * p[0] + static_cast<double>(p[1]) * p[1] + static_cast<double>(p[2]) * p[2];
        CHECK(r2 <= 0.3 * 0.3 * (1.0 + 1e-6));
        if (p[0] == 0.0f && p[1] == 0.0f && p[2] == 0.0f) ++originSphere;
        particleSamplePosition(disc, disc.seed, b, p);
        CHECK(static_cast<double>(p[0]) * p[0] + static_cast<double>(p[1]) * p[1] <= 0.5 * 0.5 * (1.0 + 1e-6));
        CHECK(p[2] == 0.0f);
        particleSamplePosition(box, box.seed, b, p);
        CHECK(std::fabs(p[0]) <= 0.5f);
        CHECK(std::fabs(p[1]) <= 0.25f);
        CHECK(std::fabs(p[2]) <= 0.1f);
        particleSamplePosition(point, point.seed, b, p);
        CHECK((p[0] == 0.0f && p[1] == 0.0f && p[2] == 0.0f));
    }
    // All 8 tries rejected: (1 - pi/6)^8 = 0.28 % of the births land on the origin.
    CHECK(originSphere < 20000u * 8u / 1000u);
}

TEST_CASE("F16.3 particleSpawn: a newborn is age 0, unflagged, tagged with slot and generation") {
    GPUEmitter e = baseEmitter();
    e.shape = EMITTER_SHAPE_BOX;
    GPUParticle p{};
    particleSpawn(e, 9, 1234, p);
    CHECK(p.age == 0.0f);
    CHECK(p.flags == 0u);
    CHECK(p.birthIndex == 1234u);
    CHECK(p.emitter == particleEmitterWord(9, 3));
    CHECK(p.lifetime >= 1.0f);
    CHECK(p.lifetime <= 2.0f);
    CHECK(p.size == doctest::Approx(0.1f));
    // Deterministic: the same inputs give the same 48 bytes.
    GPUParticle q{};
    particleSpawn(e, 9, 1234, q);
    CHECK(std::memcmp(&p, &q, sizeof(p)) == 0);
}

// The hash pins the bits of the birth values: the sampler and the position rows are shared by particleSpawn and
// particleSpawnPosition, so comparing the two cannot see a change common to both.
TEST_CASE("rf.86.spawn-bits") {
    u32 hash = 2166136261u;
    const auto mix = [&hash](const void* data, size_t words) {
        for (size_t i = 0; i < words; ++i) {
            u32 word = 0;
            std::memcpy(&word, static_cast<const char*>(data) + 4 * i, 4);
            for (u32 byte = 0; byte < 4; ++byte) hash = (hash ^ ((word >> (8 * byte)) & 0xffu)) * 16777619u;
        }
    };
    const float localToWorld[16] = {0.36f, 0.48f, -0.8f, 0, -0.8f, 0.6f, 0, 0, 0.48f, 0.64f, 0.6f, 0, 10.1f, -3.3f, 0.7f, 1};
    for (u32 shape = 0; shape < 4; ++shape) {
        for (const u32 seed : {77u, 1234u, 0u, 0xffffffffu}) {
            GPUEmitter e{};
            std::memcpy(e.localToWorld, localToWorld, sizeof(localToWorld));
            e.shape          = shape;
            e.seed           = seed;
            e.generation     = 3;
            e.shapeExtent[0] = 1.5f;
            e.shapeExtent[1] = 0.25f;
            e.shapeExtent[2] = 3.0f;
            e.velocity[0]    = 0.3f;
            e.velocity[1]    = -0.2f;
            e.velocity[2]    = 4.0f;
            e.speedJitter    = 0.3f;
            e.sinSpread      = 0.4f;
            e.lifetimeMin    = 1.0f;
            e.lifetimeMax    = 2.5f;
            e.sizeStart      = 0.1f;
            e.sizeJitter     = 0.2f;
            for (u32 birth = 0; birth < 4096; ++birth) {
                GPUParticle p{};
                particleSpawn(e, 5, birth, p);
                mix(&p, sizeof(p) / 4);
                float position[3];
                particleSpawnPosition(e, seed ^ 9u, birth, position);
                mix(position, 3);
            }
        }
    }
    CHECK(hash == 0x77dee69du);
}

TEST_CASE("F16.3 particleIntegrate: semi-implicit Euler with drag, orphan kill and death") {
    GPUEmitter e = baseEmitter();
    e.gravityScale = 1.0f;
    GPUParticle p{};
    p.velocity[0] = 1.0f;
    p.lifetime    = 0.03f;
    p.emitter     = particleEmitterWord(0, 3);
    const float dt = 1.0f / 60.0f;
    CHECK(particleIntegrate(p, e, 0.0f, -9.81f, 0.0f, dt));
    CHECK(p.velocity[1] == (0.0f + -9.81f * 1.0f * dt) * 1.0f);
    CHECK(p.position[1] == 0.0f + p.velocity[1] * dt);
    CHECK(p.age == dt);
    CHECK_FALSE(particleIntegrate(p, e, 0.0f, -9.81f, 0.0f, dt)); // age 2 dt = 0.0333 >= 0.03
    CHECK((p.flags & PARTICLE_FLAG_DEAD) != 0u);

    GPUParticle orphan{};
    orphan.lifetime = 10.0f;
    orphan.emitter  = particleEmitterWord(0, 99);
    const GPUParticle before = orphan;
    CHECK_FALSE(particleIntegrate(orphan, e, 0.0f, -9.81f, 0.0f, dt));
    CHECK((orphan.flags & PARTICLE_FLAG_DEAD) != 0u);
    CHECK(orphan.position[1] == before.position[1]); // no arithmetic on an orphan
    CHECK(orphan.age == before.age);

    // Drag: k = max(0, 1 - drag dt); a drag of 1 / dt stops the particle.
    GPUEmitter stop = baseEmitter();
    stop.drag = 120.0f;
    GPUParticle s{};
    s.velocity[0] = 3.0f;
    s.lifetime    = 10.0f;
    s.emitter     = particleEmitterWord(0, 3);
    CHECK(particleIntegrate(s, stop, 0.0f, 0.0f, 0.0f, dt));
    CHECK(s.velocity[0] == 0.0f);
    CHECK(s.position[0] == 0.0f);
}
