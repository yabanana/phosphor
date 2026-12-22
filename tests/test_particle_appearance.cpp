// F16 ticket 33a: the particle appearance contract (renderer/particle_appearance.h), the two image rigs of PAR-4, the CPU export of
// engine-form dumps for tools/f16_particles_reference.py and the launcher commands of the image and count runs (portable doctests, no
// GPU).  Every literal is typed from the ticket or from brief 33a, never produced by the code under test.

#include <doctest/doctest.h>

#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/emitter_table.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/offline_reference.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_rows.h"
#include "renderer/particle_appearance.h"
#include "renderer/particle_check.h"
#include "renderer/particle_math.h"
#include "renderer/particle_order_reference.h"
#include "renderer/particle_resim.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"
#include "scene/ecs.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/scenario_catalogue.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

using namespace phosphor;
namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::string readFile(const fs::path& path) {
    std::ifstream      in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Local copy of 31a's stripper (tests/test_particle_step.cpp): removes comments, string and character literals and preprocessor lines.
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool   lineStart = true;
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

// Function bodies of `source` (a `{` after a `)` outside any function body) whose first statement is not PHOSPHOR_FP_STRICT; `bodies`
// counts the bodies found (31a's rule, tests/test_particle_math.cpp).
std::vector<std::string> bodiesWithoutStrict(const std::string& source, size_t& bodies) {
    const std::string        code = stripNonCode(source);
    std::vector<std::string> bad;
    bodies = 0;
    int depth = 0; // braces open inside the current function body (0 = outside any function)
    for (size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '{') {
            if (depth > 0) {
                ++depth;
                continue;
            }
            size_t p = i;
            while (p > 0 && std::isspace(static_cast<unsigned char>(code[p - 1])) != 0) --p;
            if (p == 0 || code[p - 1] != ')') continue; // namespace, struct, initialiser
            ++bodies;
            depth = 1;
            size_t q = i + 1;
            while (q < code.size() && std::isspace(static_cast<unsigned char>(code[q])) != 0) ++q;
            if (code.compare(q, 18, "PHOSPHOR_FP_STRICT") != 0 || (q + 18 < code.size() && isIdentChar(code[q + 18]))) {
                size_t nameEnd = p - 1;
                size_t open = 1;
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

// The number of `/` characters in the code of `source`.
size_t slashCount(const std::string& source) {
    const std::string code = stripNonCode(source);
    return static_cast<size_t>(std::count(code.begin(), code.end(), '/'));
}

// The forbidden library identifiers followed by `(` in the code of `source`.
std::vector<std::string> forbiddenCalls(const std::string& source) {
    const std::string        code = stripNonCode(source);
    std::vector<std::string> found;
    for (const char* name : {"exp", "pow", "sin", "cos", "tan", "sqrt", "normalize", "length", "max", "min", "clamp", "mix", "abs", "fabs",
                             "saturate"}) {
        const std::string id = name;
        for (size_t at = code.find(id); at != std::string::npos; at = code.find(id, at + 1)) {
            if (at > 0 && isIdentChar(code[at - 1])) continue;
            size_t end = at + id.size();
            if (end < code.size() && isIdentChar(code[end])) continue;
            while (end < code.size() && std::isspace(static_cast<unsigned char>(code[end])) != 0) ++end;
            if (end < code.size() && code[end] == '(') found.push_back(id + "(");
        }
    }
    return found;
}

// Every line whose first non-blank character is `#`, trimmed.
std::vector<std::string> preprocessorLines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream       in(text);
    std::string              line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] != '#') continue;
        const size_t last = line.find_last_not_of(" \t\r");
        lines.push_back(line.substr(first, last - first + 1));
    }
    return lines;
}

// The camera of the image rigs, aimed as Engine::aimCamera aims a non-orbit setup (the two lines below), aspect = width / height.
Camera viewFrom(const glm::vec3& position, const glm::vec3& target, float width, float height) {
    Camera          camera(glm::radians(60.0f), width / height, 0.05f, 1000.0f);
    const glm::vec3 dir = glm::normalize(target - position);
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
    return camera;
}

std::array<float, 16> viewArray(const Camera& camera) {
    std::array<float, 16> view{};
    std::memcpy(view.data(), &camera.getView()[0][0], sizeof(float) * 16);
    return view;
}

// ---- the table run (runParticleRig's body, keeping the emitter table) -------------------------------------------------------------

struct TableRun {
    u32                      capacity = 0;
    std::vector<GPUParticle> pool;
    std::vector<GPUEmitter>  emitters;
    std::vector<u64>         spawned, dropped;
    std::vector<i64>         died;
};

TableRun runWithTable(std::string_view rig, u64 steps) {
    ParticleRigScript script(ParticleValidation::spec(rig), 0);
    ECS               ecs;
    EmitterTable      table;
    ParticleResim     sim(script.spec().capacity);
    script.createEmitters(ecs);
    ParticleResim::Params params;
    params.dt = ParticleValidation::Step;
    for (u64 n = 0; n < steps; ++n) {
        script.beforeStep(ecs, n);
        table.sync(ecs, ParticleValidation::Step);
        ecs.endFrame();
        sim.step(table, params);
    }
    TableRun run;
    run.capacity = sim.capacity();
    run.pool.assign(sim.pool().begin(), sim.pool().end());
    run.emitters.assign(table.emitters().begin(), table.emitters().end());
    run.spawned = particleSlotSpawns(sim);
    run.dropped = particleSlotDrops(sim);
    run.died = particleDiedBySlot(run.spawned, run.dropped, run.pool);
    return run;
}

// ---- the screen footprint of a particle from the header's corners 0 and 2 ---------------------------------------------------------

struct Screen {
    float cx = 0.0f, cy = 0.0f;
    float radiusX = 0.0f, radiusY = 0.0f;
};

Screen projectParticle(const Camera& camera, const GPUParticle& p, float radius, float width, float height) {
    const std::array<float, 16> v = viewArray(camera);
    const glm::mat4             vp = camera.getProjection() * camera.getView();
    const std::array<float, 3>  right{v[0], v[4], v[8]};
    const std::array<float, 3>  up{v[1], v[5], v[9]};
    auto project = [&](const glm::vec3& world) {
        const glm::vec4 clip = vp * glm::vec4(world, 1.0f);
        const float     nx = clip.x / clip.w;
        const float     ny = clip.y / clip.w;
        return glm::vec2((nx * 0.5f + 0.5f) * width, (0.5f - ny * 0.5f) * height);
    };
    auto corner = [&](u32 c) {
        glm::vec3 world(0.0f);
        for (size_t k = 0; k < 3; ++k)
            world[static_cast<glm::length_t>(k)] =
                particleCornerAxis(p.position[k], radius, right[k], up[k], particleCornerU(c), particleCornerV(c));
        return project(world);
    };
    const glm::vec2 c0 = corner(0);
    const glm::vec2 c2 = corner(2);
    const glm::vec2 centre = project(glm::vec3(p.position[0], p.position[1], p.position[2]));
    Screen          s;
    s.cx = centre.x;
    s.cy = centre.y;
    s.radiusX = (c2.x - c0.x) * 0.5f;
    s.radiusY = (c0.y - c2.y) * 0.5f;
    return s;
}

} // namespace

// ---- a: the contract maths ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 33a a: the contract maths") {
    CHECK(particleLifeFraction(1.5f, 60.0f) == 0.025f);
    CHECK(particleLifeFraction(0.0f, 0.0f) == 1.0f);
    CHECK(particleLifeFraction(2.0f, 2.0f) == 1.0f);
    CHECK(particleLifeFraction(3.0f, 2.0f) == 1.0f);
    CHECK(particleLifeFraction(0.0f, 4.0f) == 0.0f);

    CHECK(particleMix(2.0f, 6.0f, 0.25f) == 3.0f);
    CHECK(particleMix(0.3f, 0.3f, 0.7f) == 0.3f);

    CHECK(particleRadius(0.5f, 0.5f, 0.5f, 0.3f) == 0.5f);
    CHECK(particleRadius(1.0f, 2.0f, 4.0f, 0.5f) == 1.5f);
    CHECK(particleRadius(0.3f, 0.0f, 1.0f, 0.5f) == 0.3f);
    CHECK(particleRadius(0.5f, 0.5f, 0.25f, 1.0f) == 0.25f);

    GPUEmitter e{};
    e.colorStart[0] = 1.0f;
    e.colorStart[1] = 0.0f;
    e.colorStart[2] = 0.0f;
    e.colorStart[3] = 1.0f;
    e.colorEnd[0] = 0.0f;
    e.colorEnd[1] = 1.0f;
    e.colorEnd[2] = 0.0f;
    e.colorEnd[3] = 0.0f;
    const ParticleTint tint = particleTint(e, 0.25f);
    CHECK(tint.r == 0.75f);
    CHECK(tint.g == 0.25f);
    CHECK(tint.b == 0.0f);
    CHECK(tint.a == 0.75f);

    CHECK(particleDrawn(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 7.5f, 0.05f));
    CHECK_FALSE(particleDrawn(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 8.0f, 0.05f));
    CHECK_FALSE(particleDrawn(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 9.0f, 0.05f));
    CHECK(particleDrawn(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 7.5f, 0.5f)); // equal is drawn

    CHECK(PARTICLE_QUAD_CORNERS == 4u);
    CHECK(particleCornerU(0) == -1.0f);
    CHECK(particleCornerV(0) == -1.0f);
    CHECK(particleCornerU(1) == 1.0f);
    CHECK(particleCornerV(1) == -1.0f);
    CHECK(particleCornerU(2) == 1.0f);
    CHECK(particleCornerV(2) == 1.0f);
    CHECK(particleCornerU(3) == -1.0f);
    CHECK(particleCornerV(3) == 1.0f);

    CHECK(particleCornerAxis(1.0f, 0.5f, 1.0f, 0.0f, 1.0f, 1.0f) == 1.5f);
    CHECK(particleCornerAxis(2.0f, 0.5f, 0.0f, 1.0f, 1.0f, 1.0f) == 2.5f);
    CHECK(particleCornerAxis(3.0f, 0.5f, 0.0f, 0.0f, 1.0f, 1.0f) == 3.0f);

    CHECK(particleCoverage(0.0f, 0.0f) == 1.0f);
    CHECK(particleCoverage(0.5f, 0.5f) == 0.25f);
    CHECK(particleCoverage(0.75f, 0.0f) == 0.19140625f);
    CHECK(particleCoverage(1.0f, 0.0f) == 0.0f);
    CHECK(particleCovered(0.5f, 0.5f));
    CHECK_FALSE(particleCovered(1.0f, 0.0f));
    CHECK_FALSE(particleCovered(0.6f, 0.8f)); // r2 rounds to exactly 1.0f: not < 1

    const ParticleRow alpha = particleRow(ParticleTint{4.0f, 0.5f, 0.5f, 0.5f}, 0.5f, 0u);
    CHECK(alpha.r == 1.0f);
    CHECK(alpha.g == 0.125f);
    CHECK(alpha.b == 0.125f);
    CHECK(alpha.t == 0.75f);
    const ParticleRow additive = particleRow(ParticleTint{4.0f, 0.5f, 0.5f, 0.5f}, 0.5f, EMITTER_FLAG_ADDITIVE);
    CHECK(additive.r == 1.0f);
    CHECK(additive.g == 0.125f);
    CHECK(additive.b == 0.125f);
    CHECK(additive.t == 1.0f);
}

// ---- b: the soft disc against its closed form and the lattice bound --------------------------------------------------------------------

namespace {

struct Lattice {
    double sum = 0.0;
    u64    count = 0;
};

// The pixel centres (i + 0.5, j + 0.5) of a box around (cx, cy); u and v in double, then float (the value the shader sees).
Lattice latticeOf(double radius, double cx, double cy) {
    Lattice    out;
    const int  i0 = static_cast<int>(std::floor(cx - radius - 2.0));
    const int  i1 = static_cast<int>(std::ceil(cx + radius + 2.0));
    const int  j0 = static_cast<int>(std::floor(cy - radius - 2.0));
    const int  j1 = static_cast<int>(std::ceil(cy + radius + 2.0));
    for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
            const float u = static_cast<float>((static_cast<double>(i) + 0.5 - cx) / radius);
            const float v = static_cast<float>((static_cast<double>(j) + 0.5 - cy) / radius);
            out.sum += static_cast<double>(particleCoverage(u, v));
            if (particleCovered(u, v)) ++out.count;
        }
    }
    return out;
}

} // namespace

TEST_CASE("F16 33a b: the soft disc against its closed form and the lattice bound") {
    const double radius = 52.0;
    const double closed = kPi * radius * radius / 3.0;
    const double area = kPi * radius * radius;
    const double perimeter = 2.0 * kPi * radius;
    const double low = area - perimeter / 2.0 - 1.0;  // 8330.50
    const double high = area + perimeter / 2.0 + 1.0; // 8659.23
    CHECK(low == doctest::Approx(8330.50).epsilon(1e-4));
    CHECK(high == doctest::Approx(8659.23).epsilon(1e-4));
    const std::array<std::array<double, 2>, 3> centres{{{640.5, 360.5}, {640.0, 360.0}, {640.37, 360.81}}};
    for (const std::array<double, 2>& c : centres) {
        const Lattice l = latticeOf(radius, c[0], c[1]);
        INFO("centre " << c[0] << ", " << c[1] << ": S " << l.sum << ", N " << l.count);
        CHECK(std::abs(l.sum - closed) / closed <= 1e-5);
        CHECK(static_cast<double>(l.count) >= low);
        CHECK(static_cast<double>(l.count) <= high);
        std::cout << "33a b: centre (" << c[0] << ", " << c[1] << ") relative sum error " << std::abs(l.sum - closed) / closed << ", N "
                  << l.count << " in [" << low << ", " << high << "]\n";
    }
    // The control: a radius 5 % larger leaves the bound and the closed form of R = 52 (the same loop).
    const Lattice big = latticeOf(1.05 * radius, 640.37, 360.81);
    CHECK(static_cast<double>(big.count) > high);
    CHECK(std::abs(big.sum - closed) / closed > 1e-5);
    std::cout << "33a b: control N' " << big.count << ", relative distance " << std::abs(big.sum - closed) / closed << "\n";
}

// ---- c: the rigs ------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 33a c: the image rigs") {
    const auto images = ParticleValidation::imageScenarios();
    REQUIRE(images.size() == 2);
    CHECK(images[0] == "particles-image-sparse");
    CHECK(images[1] == "particles-image-dense");

    const auto three = ParticleValidation::scenarios();
    REQUIRE(three.size() == 3);
    CHECK(three[0] == "particles-pool");
    CHECK(three[1] == "particles-pool-late");
    CHECK(three[2] == "particles-budget");
    const auto four = ParticleValidation::collisionScenarios();
    REQUIRE(four.size() == 4);
    CHECK(four[0] == "particles-bounce");
    CHECK(four[1] == "particles-bounce-lit");
    CHECK(four[2] == "particles-bounce-offscreen");
    CHECK(four[3] == "particles-bounce-late");

    for (const char* good : {"particles-image-sparse", "particles-image-dense"}) {
        CAPTURE(good);
        CHECK(ParticleValidation::validScenario(good));
        CHECK(materialScenario(good).family == ScenarioFamily::Particle);
    }
    for (const char* bad :
         {"particles-image", "particles-image-sparse/", "particles-image-sparse/bg=1", "particles-image-dense/n=1048576",
          "particles-image-sparse/pause=1", "particles-image-sparse/orbit=1", "particles-image-dense/collide=1",
          "particles-image-sparse/mirror=1", "particles-image-sparse/x=1", "particles-image-medium"}) {
        CAPTURE(bad);
        CHECK_FALSE(ParticleValidation::validScenario(bad));
        CHECK_FALSE(materialScenario(bad).family == ScenarioFamily::Particle);
    }
    CHECK_THROWS_AS(static_cast<void>(ParticleValidation::spec("particles-image-sparse/bg=1")), std::invalid_argument);

    struct Expect {
        const char*                     name;
        size_t                          emitters;
        glm::vec3                       extent;
        float                           size;
        std::array<std::array<float, 4>, 4> colours;
        u32                             seedFirst;
    };
    const std::array<Expect, 2> expected{{
        {"particles-image-sparse", 3, glm::vec3(2.5f, 1.2f, 1.0f), 0.5f,
         {{{4.0f, 0.5f, 0.5f, 0.6f}, {0.5f, 3.0f, 0.5f, 0.4f}, {0.4f, 0.6f, 5.0f, 0.8f}, {0.0f, 0.0f, 0.0f, 0.0f}}}, 21u},
        {"particles-image-dense", 4, glm::vec3(2.0f, 1.0f, 1.0f), 1.6f,
         {{{3.0f, 1.0f, 0.5f, 0.35f}, {0.5f, 2.0f, 1.0f, 0.35f}, {1.0f, 0.5f, 4.0f, 0.35f}, {2.0f, 2.0f, 2.0f, 0.35f}}}, 31u},
    }};
    for (const Expect& x : expected) {
        CAPTURE(x.name);
        const ParticleRigSpec s = ParticleValidation::spec(x.name);
        CHECK(s.capacity == 4096u);
        CHECK(s.backdrop);
        CHECK_FALSE(s.floor);
        CHECK_FALSE(s.script);
        CHECK_FALSE(s.late);
        CHECK_FALSE(s.pause);
        CHECK_FALSE(s.orbit);
        CHECK_FALSE(s.bg);
        CHECK_FALSE(s.bigPool);
        CHECK_FALSE(s.collide);
        CHECK_FALSE(s.bounceMirror);
        CHECK_FALSE(s.bounceLit);
        CHECK(s.bounceFloor == 0.0f);
        CHECK(s.createFrame == 0u);
        CHECK(s.cameraPosition == glm::vec3(0.0f, 1.5f, 6.0f));
        CHECK(s.cameraTarget == glm::vec3(0.0f, 1.5f, 0.0f));
        REQUIRE(s.emitters.size() == x.emitters);
        for (size_t i = 0; i < x.emitters; ++i) {
            CAPTURE(i);
            const ParticleRigEmitter&      r = s.emitters[i];
            const ParticleEmitterComponent& c = r.component;
            CHECK(r.position == glm::vec3(0.0f, 1.5f, 0.0f));
            CHECK(r.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
            CHECK(c.shape == EMITTER_SHAPE_BOX);
            CHECK(c.shapeExtent == x.extent);
            CHECK(c.velocity == glm::vec3(0.0f));
            CHECK(c.spreadAngle == 0.0f);
            CHECK(c.rate == 2.0f);
            CHECK(c.lifetimeMin == 60.0f);
            CHECK(c.lifetimeMax == 60.0f);
            CHECK(c.gravityScale == 0.0f);
            CHECK(c.drag == 0.0f);
            CHECK(c.sizeStart == x.size);
            CHECK(c.sizeEnd == x.size);
            for (size_t k = 0; k < 4; ++k) {
                CHECK(c.colorStart[static_cast<glm::length_t>(k)] == x.colours[i][k]);
                CHECK(c.colorEnd[static_cast<glm::length_t>(k)] == x.colours[i][k]);
            }
            CHECK(c.emissiveStrength == 0.0f);
            CHECK(c.softDistance == 0.0f);
            CHECK(c.restitution == 0.0f);
            CHECK(c.collisionThickness == 0.0f);
            CHECK(c.speedJitter == 0.0f);
            CHECK(c.sizeJitter == 0.0f);
            CHECK(c.seed == x.seedFirst + static_cast<u32>(i));
            const bool additive = std::string_view(x.name) == "particles-image-sparse" && i == 2;
            CHECK(c.flags == (additive ? EMITTER_FLAG_ADDITIVE : 0u));
        }
        CHECK(materialScenario(x.name).environment == 0.0f);
        ParticleValidation bench(x.name);
        const CameraSetup  camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.5f, 6.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.5f, 0.0f));
        glm::vec3 position(0.0f);
        glm::vec3 target(0.0f);
        bool      cut = false;
        CHECK_FALSE(bench.scriptedCamera(0.0, position, target, cut));
        CHECK_FALSE(bench.particlesPaused());
    }
}

// ---- d: the CPU run at step 120 -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 33a d: the CPU run at step 120") {
    struct Expect {
        const char* name;
        u32         emitters;
        float       size;
        float       halfX, halfY, halfZ;
        float       first[3];
    };
    const std::array<Expect, 2> expected{{
        {"particles-image-sparse", 3, 0.5f, 2.5f, 1.2f, 1.0f, {2.115417f, 2.6688197f, 0.5194278f}},
        {"particles-image-dense", 4, 1.6f, 2.0f, 1.0f, 1.0f, {0.6145389f, 1.3208822f, -0.1139604f}},
    }};
    const std::array<float, 4> ages{1.4999993f, 0.9999997f, 0.5000002f, 0.0f};
    for (const Expect& x : expected) {
        CAPTURE(x.name);
        const ParticleRigRun run = runParticleRig(x.name, 120);
        REQUIRE(run.alive == x.emitters * 4u);
        REQUIRE(run.pool.size() == x.emitters * 4u);
        for (size_t i = 0; i < run.pool.size(); ++i) {
            CAPTURE(i);
            const GPUParticle& p = run.pool[i];
            CHECK(particleEmitterSlot(p.emitter) == static_cast<u32>(i % x.emitters));
            CHECK(p.birthIndex == static_cast<u32>(i / x.emitters));
            CHECK(std::abs(p.age - ages[i / x.emitters]) <= 1e-6f);
            CHECK(p.lifetime == 60.0f);
            CHECK(p.size == x.size);
            CHECK(p.velocity[0] == 0.0f);
            CHECK(p.velocity[1] == 0.0f);
            CHECK(p.velocity[2] == 0.0f);
            CHECK(std::abs(p.position[0]) <= x.halfX);
            CHECK(std::abs(p.position[1] - 1.5f) <= x.halfY);
            CHECK(std::abs(p.position[2]) <= x.halfZ);
        }
        for (size_t k = 0; k < 3; ++k) CHECK(std::abs(run.pool[0].position[k] - x.first[k]) <= 1e-6f);
    }
}

// ---- e: the order and the screen radii under the engine camera -------------------------------------------------------------------------

TEST_CASE("F16 33a e: the order and the screen radii under the engine camera") {
    struct Expect {
        const char*      name;
        std::vector<u32> order;
        u32              slices;
        float            minPx, maxPx;
    };
    const std::array<Expect, 2> expected{{
        {"particles-image-sparse", {11, 4, 9, 1, 8, 5, 0, 2, 10, 6, 3, 7}, 12, 45.928f, 61.924f},
        {"particles-image-dense", {15, 9, 5, 6, 12, 4, 10, 0, 2, 14, 1, 11, 13, 3, 8, 7}, 16, 149.951f, 191.600f},
    }};
    const Camera                camera = viewFrom(glm::vec3(0.0f, 1.5f, 6.0f), glm::vec3(0.0f, 1.5f, 0.0f), 1280.0f, 720.0f);
    const std::array<float, 16> view = viewArray(camera);
    for (const Expect& x : expected) {
        CAPTURE(x.name);
        const TableRun run = runWithTable(x.name, 120);
        GPUParticleParams params{};
        params.capacity = run.capacity;
        fillParticleOrderParams(params, view.data(), 0.05f);
        const ParticleOrderReference reference = particleOrderReference(run.pool, params);
        CHECK(reference.order == x.order);
        CHECK(reference.shift == 12u);
        CHECK(reference.slices == x.slices); // no two particles share a slice: same_slice_pairs 0
        float minPx = 1.0e30f;
        float maxPx = 0.0f;
        for (size_t i = 0; i < run.pool.size(); ++i) {
            CAPTURE(i);
            const GPUParticle& p = run.pool[i];
            CHECK(particleDrawn(params.viewRow[0], params.viewRow[1], params.viewRow[2], params.viewRow[3], p.position[0], p.position[1],
                                p.position[2], params.nearPlane));
            const float depth =
                ((params.viewRow[0] * p.position[0] + params.viewRow[1] * p.position[1]) + params.viewRow[2] * p.position[2]) +
                params.viewRow[3];
            CHECK(depth >= 5.0f);
            CHECK(depth <= 7.0f);
            const GPUEmitter& e = run.emitters[particleEmitterSlot(p.emitter)];
            const float       f = particleLifeFraction(p.age, p.lifetime);
            const float       radius = particleRadius(p.size, e.sizeStart, e.sizeEnd, f);
            const Screen      s = projectParticle(camera, p, radius, 1280.0f, 720.0f);
            minPx = std::min(minPx, s.radiusX);
            maxPx = std::max(maxPx, s.radiusX);
        }
        std::cout << "33a e: " << x.name << " radius px min " << minPx << " max " << maxPx << "\n";
        CHECK(std::abs(minPx - x.minPx) <= 0.01f);
        CHECK(std::abs(maxPx - x.maxPx) <= 0.01f);
        CHECK(minPx >= 32.0f);
    }
}

// ---- f: the launcher ------------------------------------------------------------------------------------------------------------------

namespace {

std::vector<std::string> imageRunBase(const std::string& scene, const std::string& resolution, const std::string& frames) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", resolution, "--frames", frames, "--warmup", "0",
            "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on"};
}

void append(std::vector<std::string>& args, std::initializer_list<const char*> tokens) {
    for (const char* t : tokens) args.emplace_back(t);
}

std::vector<std::string> imageRun(const std::string& scene) {
    std::vector<std::string> a = imageRunBase(scene, "1280x720", "120");
    append(a, {"--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", "120", "--debug-particles-dump",
               "/tmp/f16-33a/dump", "--capture-linear", "/tmp/f16-33a/engine.pfm", "--capture-linear-frame", "119",
               "--capture-linear-signal", "hdr", "--export-reference", "/tmp/f16-33a/snapshot", "--export-reference-frame", "119",
               "--report", "/tmp/f16-33a/report.json"});
    return a;
}

std::vector<std::string> backgroundRun(const std::string& scene) {
    std::vector<std::string> a = imageRunBase(scene, "1280x720", "120");
    append(a, {"--particles", "off", "--capture-linear", "/tmp/f16-33a/background.pfm", "--capture-linear-frame", "119",
               "--capture-linear-signal", "hdr", "--report", "/tmp/f16-33a/report-bg.json"});
    return a;
}

std::vector<std::string> countRun(bool control) {
    std::vector<std::string> a = imageRunBase("particles-budget", "1920x1080", "300");
    append(a, {"--particle-capacity", "65536", "--particle-sort", "on", "--debug-particles", "300", "--debug-particles-dump",
               "/tmp/f16-33a/count"});
    if (control) append(a, {"--debug-particles-corrupt", "skip-group"});
    append(a, {"--report", "/tmp/f16-33a/report-count.json"});
    return a;
}

} // namespace

TEST_CASE("F16 33a f: the launcher accepts the image and count runs") {
    for (const char* scene : {"particles-image-sparse", "particles-image-dense"}) {
        CAPTURE(scene);
        LaunchOptions options;
        std::string   error;
        const bool    ok = parseArgs(imageRun(scene), options, error);
        CHECK_MESSAGE(ok, error);
        if (ok) {
            CHECK(particleOrderMode(options.particleSort) == ParticleOrderMode::Sorted);
            CHECK(options.particles);
        }
        LaunchOptions background;
        const bool    bgOk = parseArgs(backgroundRun(scene), background, error);
        CHECK_MESSAGE(bgOk, error);
        if (bgOk) CHECK_FALSE(background.particles);
    }
    for (const bool control : {false, true}) {
        CAPTURE(control);
        LaunchOptions options;
        std::string   error;
        const bool    ok = parseArgs(countRun(control), options, error);
        CHECK_MESSAGE(ok, error);
        if (ok) CHECK(particleOrderMode(options.particleSort) == ParticleOrderMode::Sorted);
    }
    // The control: the background run keeps no particle option (--particle-sort is refused with --particles off, directive R13).
    std::vector<std::string> refused = backgroundRun("particles-image-sparse");
    refused.emplace_back("--particle-sort");
    refused.emplace_back("on");
    LaunchOptions options;
    std::string   error;
    CHECK_FALSE(parseArgs(refused, options, error));
}

// ---- g: the header text ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 33a g: the header text") {
    const std::string text = readFile(fs::path(PHOSPHOR_SOURCE_DIR) / "src/renderer/particle_appearance.h");
    REQUIRE_FALSE(text.empty());
    size_t                         bodies = 0;
    const std::vector<std::string> bad = bodiesWithoutStrict(text, bodies);
    CHECK(bodies == 11u);
    CHECK(bad.empty());
    CHECK(slashCount(text) == 2u);
    CHECK(forbiddenCalls(text).empty());

    const std::vector<std::string> expected{"#pragma once",
                                            "#include \"renderer/fp_strict.h\"",
                                            "#include \"renderer/gpu_types.h\"",
                                            "#ifdef __METAL_VERSION__",
                                            "#define PARTICLE_LOOK_FN static __attribute__((unused))",
                                            "#define PARTICLE_LOOK_DEV device",
                                            "#else",
                                            "#define PARTICLE_LOOK_FN inline",
                                            "#define PARTICLE_LOOK_DEV",
                                            "#endif",
                                            "#undef PARTICLE_LOOK_FN",
                                            "#undef PARTICLE_LOOK_DEV"};
    CHECK(preprocessorLines(text) == expected);

    // The canaries, on copies of the text: each must be seen.
    std::string removed = text;
    const std::string anchor = "    PHOSPHOR_FP_STRICT\n    return age < lifetime";
    const size_t      at = removed.find(anchor);
    REQUIRE(at != std::string::npos);
    removed.erase(at, std::string("    PHOSPHOR_FP_STRICT\n").size());
    size_t                         canaryBodies = 0;
    const std::vector<std::string> flagged = bodiesWithoutStrict(removed, canaryBodies);
    CHECK(canaryBodies == 11u);
    REQUIRE(flagged.size() == 1u);
    CHECK(flagged[0] == "particleLifeFraction");

    std::string       divided = text;
    const std::string mixLine = "return a + (b - a) * f;";
    const size_t      mixAt = divided.find(mixLine);
    REQUIRE(mixAt != std::string::npos);
    divided.insert(mixAt + mixLine.size() - 1, " / 2.0f");
    CHECK(slashCount(divided) == 3u);

    const std::string disabled = "#if 0\n" + text;
    CHECK(preprocessorLines(disabled).size() == 13u);
    CHECK(preprocessorLines(disabled) != expected);
}

// ---- h: the export for tools/test_f16_particles_reference.py -------------------------------------------------------------------------

namespace {

struct ExportRow {
    const char* folder;
    const char* rig;
    u64         steps;
    bool        orbit;
    float       width, height;
    bool        image; // snapshot and per-particle list
};

void writeText(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out << text;
    REQUIRE(out.good());
}

} // namespace

TEST_CASE("F16 33a h: the export of engine-form dumps") {
    const char*    exportDir = std::getenv("F16_33A_EXPORT_DIR");
    const fs::path root = exportDir != nullptr ? fs::path(exportDir)
                                               : fs::temp_directory_path() / ("phosphor_f16_33a_export_" + std::to_string(::getpid()));
    std::error_code ec;
    if (exportDir == nullptr) fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    const std::array<ExportRow, 4> rows{{
        {"particles-image-sparse", "particles-image-sparse", 120, false, 1280.0f, 720.0f, true},
        {"particles-image-dense", "particles-image-dense", 120, false, 1280.0f, 720.0f, true},
        {"particles-pool-orbit", "particles-pool/orbit=1", 600, true, 1280.0f, 720.0f, false},
        {"particles-budget", "particles-budget", 300, false, 1920.0f, 1080.0f, false},
    }};
    for (const ExportRow& row : rows) {
        CAPTURE(row.folder);
        const fs::path folder = root / row.folder;
        fs::create_directories(folder, ec);
        const u64 frame = row.steps - 1;

        const TableRun run = runWithTable(row.rig, row.steps);
        const ParticleRigRun cli = runParticleRig(row.rig, row.steps);
        REQUIRE(cli.pool.size() == run.pool.size());
        if (!run.pool.empty()) CHECK(std::memcmp(cli.pool.data(), run.pool.data(), run.pool.size() * sizeof(GPUParticle)) == 0);

        glm::vec3 position(0.0f, 1.5f, 6.0f);
        glm::vec3 target(0.0f, 1.5f, 0.0f);
        if (row.orbit) ParticleValidation::orbitCamera(static_cast<u32>(frame), false, position, target);
        const Camera                camera = viewFrom(position, target, row.width, row.height);
        const std::array<float, 16> view = viewArray(camera);

        GPUParticleParams params{};
        params.capacity = run.capacity;
        params.dt = ParticleValidation::Step;
        params.emitterCount = static_cast<u32>(run.emitters.size());
        params.frameIndex = static_cast<u32>(frame);
        fillParticleOrderParams(params, view.data(), camera.getNear());

        ParticleDumpInfo info;
        info.step = row.steps;
        info.alive = static_cast<u32>(run.pool.size());
        info.capacity = run.capacity;
        info.spawned = run.spawned;
        info.dropped = run.dropped;
        info.died = run.died;
        info.engine = true;
        info.frame = frame;
        info.emitters = run.emitters;
        info.params = params;
        std::string error;
        REQUIRE_MESSAGE(writeParticleDump(folder.string(), "pool-" + std::to_string(frame), run.pool, info, error), error);

        const ParticleOrderReference order = particleOrderReference(run.pool, params);
        REQUIRE_MESSAGE(writeParticleOrderDump(folder.string(), "order-" + std::to_string(frame), order.order, error), error);

        u64 drawn = 0;
        for (const GPUParticle& p : run.pool)
            if (particleDrawn(params.viewRow[0], params.viewRow[1], params.viewRow[2], params.viewRow[3], p.position[0], p.position[1],
                              p.position[2], params.nearPlane))
                ++drawn;

        std::ostringstream json;
        json << std::setprecision(9);
        json << "{\"frame\": " << frame << ", \"step\": " << row.steps << ", \"alive\": " << run.pool.size() << ", \"drawn\": " << drawn;
        if (row.image) {
            json << ", \"width\": " << static_cast<u32>(row.width) << ", \"height\": " << static_cast<u32>(row.height)
                 << ", \"particles\": [";
            for (size_t i = 0; i < run.pool.size(); ++i) {
                const GPUParticle& p = run.pool[i];
                const GPUEmitter&  e = run.emitters[particleEmitterSlot(p.emitter)];
                const float        f = particleLifeFraction(p.age, p.lifetime);
                const float        radius = particleRadius(p.size, e.sizeStart, e.sizeEnd, f);
                const ParticleTint tint = particleTint(e, f);
                const bool         isDrawn = particleDrawn(params.viewRow[0], params.viewRow[1], params.viewRow[2], params.viewRow[3],
                                                           p.position[0], p.position[1], p.position[2], params.nearPlane);
                const Screen       s = projectParticle(camera, p, radius, row.width, row.height);
                if (i != 0) json << ", ";
                json << "{\"index\": " << i << ", \"f\": " << f << ", \"radius\": " << radius << ", \"tint\": [" << tint.r << ", "
                     << tint.g << ", " << tint.b << ", " << tint.a << "], \"additive\": "
                     << ((e.flags & EMITTER_FLAG_ADDITIVE) != 0u ? "true" : "false") << ", \"drawn\": " << (isDrawn ? "true" : "false")
                     << ", \"centre_px\": [" << s.cx << ", " << s.cy << "], \"radius_px\": " << s.radiusX
                     << ", \"radius_px_y\": " << s.radiusY << "}";
            }
            json << "]";
        }
        json << "}\n";
        writeText(folder / "contract.json", json.str());

        if (row.image) {
            GpuScene                 scene;
            ECS                      ecs;
            SceneStore               store;
            test::NullTextureManager textures;
            ParticleValidation       bench(row.rig);
            bench.setup(ecs, scene, textures);
            store.sync(ecs, scene);

            OfflineReferenceScene snapshot;
            snapshot.vertices = scene.vertices();
            snapshot.indices = scene.indices();
            snapshot.meshes = scene.meshInfos();
            snapshot.worldInstances = store.instances();
            snapshot.materials = store.materials();
            snapshot.materialExtensions = store.extensions();
            const glm::vec3 cp = camera.getPosition();
            const glm::vec3 cf = camera.getFront();
            const glm::vec3 cu = camera.getUp();
            for (glm::length_t k = 0; k < 3; ++k) {
                snapshot.camera.position[k] = cp[k];
                snapshot.camera.direction[k] = cf[k];
                snapshot.camera.up[k] = cu[k];
            }
            snapshot.camera.fovYRadians = camera.getFovY();
            snapshot.camera.nearPlane = camera.getNear();
            snapshot.camera.farPlane = 0.0f;
            snapshot.camera.width = static_cast<u32>(row.width);
            snapshot.camera.height = static_cast<u32>(row.height);
            snapshot.frame = static_cast<u32>(frame);

            // exportOfflineReference refuses an existing destination or staging folder: clear them right before the export only.
            const fs::path destination = folder / "snapshot";
            fs::remove_all(destination, ec);
            fs::remove_all(fs::path(destination.string() + ".partial"), ec);
            const ReferenceExportResult result = exportOfflineReference(snapshot, destination);
            REQUIRE_MESSAGE(result.ok, result.error);
        }

        // The sizes the Python reader checks.
        const fs::path poolBin = folder / ("pool-" + std::to_string(frame) + ".bin");
        const fs::path orderBin = folder / ("order-" + std::to_string(frame) + ".bin");
        CHECK(fs::file_size(poolBin) == run.pool.size() * 48u);
        CHECK(fs::file_size(orderBin) == run.pool.size() * 4u);
        std::cout << "33a h: " << row.folder << " alive " << run.pool.size() << " drawn " << drawn << "\n";
    }
    if (exportDir == nullptr) fs::remove_all(root, ec);
}

// ---- i: the rows ------------------------------------------------------------------------------------------------------------------------

namespace {

struct Frag {
    ParticleTint tint;
    float        w;
    u32          flags;
    float        z;
};

struct Rgb {
    float r, g, b;
};

Rgb composite(const std::array<Frag, 3>& frags, const std::array<size_t, 3>& order) {
    OitRows rows{oitEmptyRow(), oitEmptyRow(), oitEmptyRow(), oitEmptyRow()};
    for (const size_t k : order) {
        const Frag&       f = frags[k];
        const ParticleRow row = particleRow(f.tint, f.w, f.flags);
        rows = oitInsert(rows, OitRow{row.r, row.g, row.b, row.t, f.z});
    }
    OitAccum acc = oitResolveBegin();
    for (const OitRow* r : {&rows.r0, &rows.r1, &rows.r2, &rows.r3}) acc = oitResolveStep(acc, r->r, r->g, r->b, r->t);
    return Rgb{oitCompositeChannel(0.25f, acc.t, acc.r), oitCompositeChannel(0.25f, acc.t, acc.g), oitCompositeChannel(0.25f, acc.t, acc.b)};
}

// The test-local "over" in the given order from 0.25: out = r + t out.
Rgb overIn(const std::array<Frag, 3>& frags, const std::array<size_t, 3>& order) {
    Rgb out{0.25f, 0.25f, 0.25f};
    for (const size_t k : order) {
        const Frag&       f = frags[k];
        const ParticleRow row = particleRow(f.tint, f.w, f.flags);
        out = Rgb{row.r + row.t * out.r, row.g + row.t * out.g, row.b + row.t * out.b};
    }
    return out;
}

} // namespace

TEST_CASE("F16 33a i: the rows sort by depth and the composite depends on the order") {
    const std::array<Frag, 3> frags{{
        {ParticleTint{0.5f, 3.0f, 0.5f, 0.4f}, 0.25f, 0u, 0.05f / 5.0f},
        {ParticleTint{4.0f, 0.5f, 0.5f, 0.6f}, 1.0f, 0u, 0.05f / 7.0f},
        {ParticleTint{0.4f, 0.6f, 5.0f, 0.8f}, 0.5f, EMITTER_FLAG_ADDITIVE, 0.05f / 6.0f},
    }};
    const Rgb drawOrder = composite(frags, {1, 2, 0});
    const Rgb poolOrder = composite(frags, {0, 1, 2});
    std::cout << "33a i: rows " << drawOrder.r << " " << drawOrder.g << " " << drawOrder.b << " | " << poolOrder.r << " " << poolOrder.g
              << " " << poolOrder.b << "\n";
    for (const Rgb& c : {drawOrder, poolOrder}) {
        CHECK(std::abs(c.r - 2.444f) <= 1e-5f);
        CHECK(std::abs(c.g - 0.876f) <= 1e-5f);
        CHECK(std::abs(c.b - 2.21f) <= 1e-5f);
    }
    const Rgb viaDraw = overIn(frags, {1, 2, 0});
    CHECK(std::abs(viaDraw.r - 2.444f) <= 1e-5f);
    CHECK(std::abs(viaDraw.g - 0.876f) <= 1e-5f);
    CHECK(std::abs(viaDraw.b - 2.21f) <= 1e-5f);
    const Rgb viaPool = overIn(frags, {0, 1, 2});
    CHECK(std::abs(viaPool.r - 2.67f) <= 1e-5f);
    CHECK(std::abs(viaPool.g - 0.75f) <= 1e-5f);
    CHECK(std::abs(viaPool.b - 2.41f) <= 1e-5f);
}
