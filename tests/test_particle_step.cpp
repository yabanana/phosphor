// F16 ticket 31a: particle pool kernels, step control, particle rigs and the CLI (portable doctests, no GPU).

#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "renderer/emitter_table.h"
#include "renderer/gpu_scene.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"
#include "renderer/particle_resim.h"
#include "renderer/particle_step_control.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/particle_validation.h"
#include "testbench/testbench.h"

#include "null_texture_manager.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Whether `text` defines the macro `name` (`#define NAME`, any spacing).
bool definesMacro(const std::string& text, const std::string& name) {
    const std::regex pattern("^[ \\t]*#[ \\t]*define[ \\t]+" + name + "\\b");
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line))
        if (std::regex_search(line, pattern)) return true;
    return false;
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash continuations);
// the stripper of tests/test_particle_math.cpp.  Newlines are kept.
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

// The identifiers of `code`, in order.
std::vector<std::string> identifiers(const std::string& code) {
    std::vector<std::string> ids;
    std::string current;
    for (const char c : code) {
        if (isIdentChar(c)) {
            current += c;
        } else if (!current.empty()) {
            ids.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) ids.push_back(current);
    return ids;
}

// What the particle pool kernels must not contain after stripping comments, strings and preprocessor lines (ticket 31a item 4): a floating
// type, a library call, a division, any access to a simulated field of a particle or an emitter (that arithmetic lives in
// renderer/particle_math.h), more than one loop, a while / do loop.  Each finding is a short text.
std::vector<std::string> kernelViolations(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    if (code.find('/') != std::string::npos) found.push_back("operator /");
    const std::vector<std::string> ids = identifiers(code);
    for (const char* word : {"float", "half", "double", "fma", "sqrt", "precise", "fast", "exp", "log", "pow", "sin", "cos", "floor", "ceil",
                             "round", "fract", "mix", "normalize", "length", "dot", "while", "do"})
        if (std::find(ids.begin(), ids.end(), word) != ids.end()) found.push_back(std::string("word ") + word);
    for (const char* field : {"position", "velocity", "age", "lifetime", "size", "birthIndex", "localToWorld", "shapeExtent", "seed", "sinSpread",
                              "drag", "gravityScale", "speedJitter", "sizeJitter"}) {
        const std::regex access(std::string("\\.[ \\t\\r\\n]*") + field + "\\b");
        if (std::regex_search(code, access)) found.push_back(std::string("field .") + field);
    }
    if (std::count(ids.begin(), ids.end(), "for") != 1) found.push_back("the number of for loops is not 1");
    return found;
}

// Files of src/ and shaders/ (headers, sources, shaders) that define `name`, as paths relative to the source directory.
std::vector<std::string> definitionSites(const std::string& name) {
    std::vector<std::string> sites;
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    for (const char* dir : {"src", "shaders"}) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root / dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string ext = entry.path().extension().string();
            if (ext != ".h" && ext != ".hpp" && ext != ".inc" && ext != ".cpp" && ext != ".mm" && ext != ".metal") continue;
            if (definesMacro(readFile(entry.path()), name)) sites.push_back(std::filesystem::relative(entry.path(), root).generic_string());
        }
    }
    std::sort(sites.begin(), sites.end());
    return sites;
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

} // namespace

TEST_CASE("F31a W4-R4: PHOSPHOR_FP_STRICT and PHOSPHOR_FP_CONTRACT_OFF are defined in renderer/fp_strict.h only") {
    // The scanner can fail: a canary definition is found, a mention in a comment or a use is not.
    CHECK(definesMacro("#define PHOSPHOR_FP_STRICT _Pragma(\"x\")\n", "PHOSPHOR_FP_STRICT"));
    CHECK(definesMacro("  #  define PHOSPHOR_FP_CONTRACT_OFF\n", "PHOSPHOR_FP_CONTRACT_OFF"));
    CHECK_FALSE(definesMacro("// #define PHOSPHOR_FP_STRICT\n    PHOSPHOR_FP_STRICT\n", "PHOSPHOR_FP_STRICT"));
    CHECK_FALSE(definesMacro("#define PHOSPHOR_FP_STRICT_OFF 1\n", "PHOSPHOR_FP_STRICT"));

    CHECK(definitionSites("PHOSPHOR_FP_STRICT") == std::vector<std::string>{"src/renderer/fp_strict.h"});
    CHECK(definitionSites("PHOSPHOR_FP_CONTRACT_OFF") == std::vector<std::string>{"src/renderer/fp_strict.h"});

    // transform_math.h uses the contraction-only macro (the pragma it has had since F5) and never names the strict one.
    const std::string transform = readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "src/renderer/transform_math.h");
    REQUIRE_FALSE(transform.empty());
    CHECK(transform.find("PHOSPHOR_FP_STRICT") == std::string::npos);
    CHECK(transform.find("PHOSPHOR_FP_CONTRACT_OFF") != std::string::npos);
    CHECK(transform.find("renderer/fp_strict.h") != std::string::npos);
}

TEST_CASE("F31a kernels: the particle pool kernels touch simulated quantities only through particle_math.h") {
    // The scanner can fail: canaries (item 12 b).
    CHECK_FALSE(kernelViolations("kernel void k() { x = x / 2.0f; for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k() { float y = 0.0f; for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k(device GPUParticle* q) { q.velocity[0] = 0u; for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k() { sqrt(1u); for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k() { while (true) {} for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k() { for (;;) {} for (;;) {} }").empty());
    CHECK_FALSE(kernelViolations("kernel void k() { q . position; for (;;) {} }").empty());
    // ... and a comment, a string and a preprocessor line do not count; the code of a legal kernel is clean.
    CHECK(kernelViolations("#include \"a/b.h\"\n// float x / 2.0f q.velocity\nkernel void k() { const char* s = \"a/b float\"; for (;;) {} }").empty());
    CHECK(kernelViolations("kernel void k() { q.emitter = 0u; q.birthIndex2 = 1u; sizeof(int); for (;;) {} }").empty());

    // One program: the shared bodies and the entries that instantiate them (one loop among them all).
    std::string source;
    for (const char* file : {"particle_step_body.h", "particles.metal", "particles_corrupt.metal"}) {
        const std::string text = readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders" / file);
        REQUIRE_FALSE(text.empty());
        source += text;
    }
    const std::vector<std::string> found = kernelViolations(source);
    for (const std::string& violation : found) MESSAGE("particle kernels: " << violation);
    CHECK(found.empty());

    const std::string code = stripNonCode(source);
    for (const char* kernel : {"particle_update", "particle_compact_scan", "particle_compact_write", "particle_spawn"}) {
        CAPTURE(kernel);
        CHECK(std::regex_search(code, std::regex(std::string("kernel[ \\t\\r\\n]+void[ \\t\\r\\n]+") + kernel + "[ \\t\\r\\n]*\\(")));
    }
    // The raw file (the asserts' strings are stripped above) pins the struct sizes, the group size and the slots.
    for (const char* assertion : {"static_assert(sizeof(GPUParticle) == 48", "static_assert(sizeof(GPUEmitter) == 208",
                                  "static_assert(sizeof(GPUParticleParams) == 256", "PARTICLE_MAX_GROUPS <= PARTICLE_STEP_GROUP",
                                  "PARTICLE_STEP_GROUP == 1024"}) {
        CAPTURE(assertion);
        CHECK(source.find(assertion) != std::string::npos);
    }
    CHECK(source.find("PS_PARAMS == 0 && PS_EMITTERS == 1 && PS_SOURCE == 2 && PS_DEST == 3 && PS_FLAGS == 4 && PS_GROUPS == 5 &&") != std::string::npos);
    CHECK(source.find("PS_STATE == 6 && PS_COUNTERS == 7") != std::string::npos);
    // The kernel's attribute slots are the layout header's (literals: an attribute needs a constant expression).
    CHECK(PS_PARAMS == 0u);
    CHECK(PS_EMITTERS == 1u);
    CHECK(PS_SOURCE == 2u);
    CHECK(PS_DEST == 3u);
    CHECK(PS_FLAGS == 4u);
    CHECK(PS_GROUPS == 5u);
    CHECK(PS_STATE == 6u);
    CHECK(PS_COUNTERS == 7u);
    CHECK(PS_BUFFER_BIND_COUNT == 8u);
    CHECK(PARTICLE_STEP_GROUP == 1024u);
    CHECK(PARTICLE_MAX_GROUPS == 1024u);
    CHECK(PARTICLE_COUNTER_WORDS == 8u + 65536u);
}

TEST_CASE("F31a the launcher accepts the particle rigs") {
    for (const char* rig : {"particles-pool", "particles-pool-late", "particles-budget/n=1048576"}) {
        CAPTURE(rig);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", rig, "--render-path", "visibility",
                                   "--geometry-path", "mesh", "--frames", "8"},
                                  options, error);
        CHECK_MESSAGE(ok, error);
    }
}

// ---- ParticleStepControl -------------------------------------------------------------------------------------------------------

namespace {

constexpr float kDt = 1.0f / 60.0f;

ParticleEmitterComponent plainSpec(float rate = 60.0f, u32 seed = 1) {
    ParticleEmitterComponent c;
    c.rate = rate;
    c.seed = seed;
    return c;
}

EntityID addPlain(ECS& ecs, const ParticleEmitterComponent& c) {
    const EntityID e = ecs.createEntity();
    TransformComponent t;
    t.updateMatrix();
    ecs.addComponent(e, TransformComponent(t));
    ecs.addComponent(e, ParticleEmitterComponent(c));
    return e;
}

// The words of one slot's counters as the kernels leave them (typed from renderer/particle_layout.h).
std::vector<u32> counterWords(u32 alive, u32 spawned, std::vector<u32> dropped, u32 written = 1u) {
    std::vector<u32> words(PARTICLE_COUNTER_WORDS, 0u);
    words[PARTICLE_COUNTER_ALIVE] = alive;
    words[PARTICLE_COUNTER_SPAWNED] = spawned;
    words[PARTICLE_COUNTER_WRITTEN] = written;
    u32 sum = 0;
    for (size_t e = 0; e < dropped.size(); ++e) {
        words[PARTICLE_COUNTER_HEADER + e] = dropped[e];
        sum += dropped[e];
    }
    words[PARTICLE_COUNTER_DROPPED] = sum;
    return words;
}

} // namespace

TEST_CASE("F31a step control: no emitter, nothing is activated, held or stepped") {
    const ECS empty; // const: wantsActivation reads through the const array view, which registers nothing
    CHECK_FALSE(ParticleStepControl::wantsActivation(empty));
    ParticleStepControl control(3);
    CHECK(control.sync(empty, false, true, kDt, 0));
    CHECK_FALSE(control.present());
    CHECK(control.stepIndex() == 0u);
    CHECK(control.stepDt() == 0.0f);
    CHECK(control.version() == 0u);
    CHECK(control.totals().deferredFramesTotal == 0u);
    CHECK(control.totals().stepsTotal == 0u);
    // Active with an empty scene (the last emitter was destroyed): present stays false, nothing is held.
    CHECK(control.sync(empty, true, true, kDt, 1));
    CHECK(control.sync(empty, true, false, kDt, 2));
    CHECK_FALSE(control.present());
    CHECK(control.totals().deferredFramesTotal == 0u);
    ECS ecs;
    addPlain(ecs, plainSpec());
    CHECK(ParticleStepControl::wantsActivation(ecs));
}

TEST_CASE("F31a step control: held frames are counted and keep the spawn phases and the step index; the flip bumps the version once") {
    ECS ecs;
    addPlain(ecs, plainSpec());
    ParticleStepControl control(3);
    control.noteActivated();
    CHECK(control.version() == 1u);
    for (u32 f = 0; f < 7; ++f) {
        CHECK(control.sync(ecs, true, false, kDt, f));
        ecs.endFrame();
        CHECK_FALSE(control.present());
        CHECK(control.stepDt() == 0.0f);
        CHECK(control.stepIndex() == 0u);
    }
    CHECK(control.totals().deferredFramesTotal == 7u);
    CHECK(control.totals().stepsTotal == 0u);
    CHECK(control.table().emitPhase(0) == 0.0);
    CHECK(control.table().emitted(0) == 0u);
    CHECK(control.version() == 1u);

    CHECK(control.sync(ecs, true, true, kDt, 7)); // the pipelines are final: the first step
    ecs.endFrame();
    CHECK(control.present());
    CHECK(control.version() == 2u);
    CHECK(control.stepDt() == kDt);
    CHECK(control.stepIndex() == 1u);
    CHECK(control.totals().stepsTotal == 1u);
    CHECK(control.totals().firstStepFrame == 7u);
    CHECK(control.table().emitPhase(0) >= 0.0);
    CHECK(control.table().emitPhase(0) < 1.0);
    control.recordSlot(7 % 3);
    CHECK(control.sync(ecs, true, true, kDt, 8));
    ecs.endFrame();
    control.recordSlot(8 % 3);
    CHECK(control.version() == 2u); // bumped once
    CHECK(control.stepIndex() == 2u);
    CHECK(control.totals().firstStepFrame == 7u);
    CHECK(control.totals().deferredFramesTotal == 7u);
}

TEST_CASE("F31a step control: the source pool flips on recorded frames only") {
    ECS ecs;
    addPlain(ecs, plainSpec());
    ParticleStepControl control(3);
    control.noteActivated();
    CHECK(control.sourcePool() == 0u);
    CHECK(control.sync(ecs, true, false, kDt, 0)); // held
    ecs.endFrame();
    CHECK(control.sourcePool() == 0u);
    CHECK(control.sync(ecs, true, true, kDt, 1));
    ecs.endFrame();
    CHECK(control.sourcePool() == 0u); // sync does not flip
    control.recordSlot(1);
    CHECK(control.sourcePool() == 1u);
    CHECK(control.sync(ecs, true, true, kDt, 2));
    ecs.endFrame();
    control.recordSlot(2);
    CHECK(control.sourcePool() == 0u);
    CHECK(control.sync(ecs, true, true, 0.0f, 3)); // a dt = 0 frame encodes the same pass and flips as well
    ecs.endFrame();
    CHECK(control.sourcePool() == 0u);
    control.recordSlot(0);
    CHECK(control.sourcePool() == 1u);
    CHECK(control.stepIndex() == 2u); // the dt = 0 frame kept the step index
    CHECK(control.stepDt() == 0.0f);
    CHECK(control.present());
}

TEST_CASE("F31a step control: a stepping sync that is never recorded is a lost step") {
    ECS ecs;
    addPlain(ecs, plainSpec());
    ParticleStepControl control(3);
    control.noteActivated();
    CHECK(control.sync(ecs, true, true, kDt, 0)); // steps
    ecs.endFrame();
    CHECK_FALSE(control.sync(ecs, true, true, kDt, 1)); // no recordSlot between: the frame never reached the GPU
    ecs.endFrame();
    // Control: with recordSlot in between every sync is fine.
    ParticleStepControl recorded(3);
    recorded.noteActivated();
    ECS other;
    addPlain(other, plainSpec());
    for (u32 f = 0; f < 4; ++f) {
        CHECK(recorded.sync(other, true, true, kDt, f));
        other.endFrame();
        recorded.recordSlot(f % 3);
    }
    // A present dt = 0 frame without recordSlot is not a lost step.
    ParticleStepControl paused(3);
    paused.noteActivated();
    ECS third;
    addPlain(third, plainSpec());
    CHECK(paused.sync(third, true, true, kDt, 0));
    third.endFrame();
    paused.recordSlot(0);
    CHECK(paused.sync(third, true, true, 0.0f, 1));
    third.endFrame();
    CHECK(paused.sync(third, true, true, kDt, 2));
    third.endFrame();
}

TEST_CASE("F16 closure OIT5: an unsubmitted sync is undone -- the next sync is not lost and matches a run without that iteration") {
    // Engine::frame without a drawable (third review item 1): the iteration's step never reached the GPU.
    ECS ecs, ref;
    addPlain(ecs, plainSpec());
    addPlain(ref, plainSpec());
    ParticleStepControl control(3), reference(3);
    control.noteActivated();
    reference.noteActivated();
    for (u32 f = 0; f < 3; ++f) { // three produced frames on both
        CHECK(control.sync(ecs, true, true, kDt, f));
        CHECK(reference.sync(ref, true, true, kDt, f));
        ecs.endFrame();
        ref.endFrame();
        control.recordSlot(f % 3);
        reference.recordSlot(f % 3);
    }
    // The unacquired iteration: it steps, then is dropped.
    CHECK(control.sync(ecs, true, true, kDt, 3));
    ecs.endFrame();
    CHECK(control.stepIndex() == 4u);
    control.dropUnsubmittedSync();
    CHECK(control.stepIndex() == 3u);
    CHECK(control.stepDt() == 0.0f);
    CHECK(control.table().totalSpawn() == 0u);
    CHECK(control.table().emitPhase(0) == reference.table().emitPhase(0));
    CHECK(control.table().emitted(0) == reference.table().emitted(0));
    // The next produced frame: not a lost step, the same table, step index and totals as the run that never had the iteration.
    CHECK(control.sync(ecs, true, true, kDt, 3));
    CHECK(reference.sync(ref, true, true, kDt, 3));
    ecs.endFrame();
    ref.endFrame();
    REQUIRE(control.table().emitters().size() == reference.table().emitters().size());
    CHECK(std::memcmp(control.table().emitters().data(), reference.table().emitters().data(),
                      control.table().emitters().size() * sizeof(GPUEmitter)) == 0);
    CHECK(control.table().totalSpawn() == reference.table().totalSpawn());
    CHECK(control.stepIndex() == reference.stepIndex());
    CHECK(control.totals().stepsTotal == reference.totals().stepsTotal);
    CHECK(control.totals().firstStepFrame == reference.totals().firstStepFrame);
    // Control: without the drop the same sequence is a lost step.
    ParticleStepControl undropped(3);
    undropped.noteActivated();
    ECS third;
    addPlain(third, plainSpec());
    CHECK(undropped.sync(third, true, true, kDt, 0));
    third.endFrame();
    CHECK_FALSE(undropped.sync(third, true, true, kDt, 1));
    // A held sync that is dropped is not a held frame (it produced no frame); a drop after a recorded frame changes nothing.
    ParticleStepControl held(3);
    held.noteActivated();
    ECS fourth;
    addPlain(fourth, plainSpec());
    CHECK(held.sync(fourth, true, false, kDt, 0));
    fourth.endFrame();
    CHECK(held.totals().deferredFramesTotal == 1u);
    held.dropUnsubmittedSync();
    CHECK(held.totals().deferredFramesTotal == 0u);
    CHECK(held.sync(fourth, true, true, kDt, 0));
    fourth.endFrame();
    held.recordSlot(0);
    held.dropUnsubmittedSync(); // nothing pending: no change
    CHECK(held.stepIndex() == 1u);
    CHECK(held.totals().stepsTotal == 1u);
}

TEST_CASE("F31a step control: params() field by field, every other byte zero") {
    ECS ecs;
    addPlain(ecs, plainSpec(600.0f));
    addPlain(ecs, plainSpec(1200.0f, 2));
    ParticleStepControl control(3);
    control.noteActivated();
    CHECK(control.sync(ecs, true, true, kDt, 5));
    const GPUParticleParams p = control.params(4096, 77);
    GPUParticleParams expected;
    std::memset(&expected, 0, sizeof(expected));
    expected.gravity[1] = -9.81f; // typed from ticket 30: gravity (0, -9.81, 0)
    expected.dt = kDt;
    expected.capacity = 4096;
    expected.emitterCount = 2;
    expected.totalSpawn = control.table().totalSpawn();
    expected.aliveSource = 0;
    expected.frameIndex = 77;
    CHECK(std::memcmp(&p, &expected, sizeof(p)) == 0);
    CHECK(p.totalSpawn > 0u);
    CHECK(p.gravity[0] == ParticleResim::Params{}.gravity[0]);
    CHECK(p.gravity[1] == ParticleResim::Params{}.gravity[1]);
    CHECK(p.gravity[2] == ParticleResim::Params{}.gravity[2]);
    control.recordSlot(0);
    CHECK(control.params(4096, 78).aliveSource == 1u);
    // Not present (held): no births, no dt.
    ParticleStepControl held(3);
    ECS other;
    addPlain(other, plainSpec(600.0f));
    CHECK(held.sync(other, true, false, kDt, 0));
    const GPUParticleParams h = held.params(4096, 0);
    CHECK(h.dt == 0.0f);
    CHECK(h.totalSpawn == 0u);
    CHECK(h.emitterCount == 1u);
}

TEST_CASE("F31a step control: consume accumulates, refuses an unwritten step or a dropped sum that is not the sum, ignores an unrecorded slot") {
    ECS ecs;
    addPlain(ecs, plainSpec());
    addPlain(ecs, plainSpec(60.0f, 2));
    ParticleStepControl control(3);
    control.noteActivated();
    auto record = [&](u32 f) {
        CHECK(control.sync(ecs, true, true, kDt, f));
        ecs.endFrame();
        control.recordSlot(f % 3);
    };
    // an unrecorded slot: true, nothing changes
    CHECK(control.consume(1, counterWords(9, 9, {1, 1})));
    CHECK(control.totals().spawnedTotal == 0u);

    record(0);
    CHECK(control.consume(0, counterWords(100, 10, {3, 4})));
    CHECK(control.totals().aliveLast == 100u);
    CHECK(control.totals().spawnedTotal == 10u);
    CHECK(control.totals().droppedTotal == 7u);
    // The record is forgotten: the same slot again changes nothing.
    CHECK(control.consume(0, counterWords(5, 5, {5, 0})));
    CHECK(control.totals().spawnedTotal == 10u);

    record(1);
    CHECK(control.consume(1, counterWords(120, 12, {0, 2})));
    CHECK(control.totals().aliveLast == 120u);
    CHECK(control.totals().spawnedTotal == 22u);
    CHECK(control.totals().droppedTotal == 9u);

    record(2);
    CHECK_FALSE(control.consume(2, counterWords(130, 13, {1, 1}, 0u))); // WRITTEN = 0: the GPU did not write the step
    CHECK(control.totals().spawnedTotal == 22u);
    record(3);
    std::vector<u32> bad = counterWords(130, 13, {1, 1});
    bad[PARTICLE_COUNTER_DROPPED] = 3; // not the sum of dropped[e]
    CHECK_FALSE(control.consume(0, bad));
    CHECK(control.totals().aliveLast == 120u);
    CHECK(control.totals().droppedTotal == 9u);
}

TEST_CASE("F31a step control: reset restarts the scene and keeps the run totals") {
    ECS ecs;
    addPlain(ecs, plainSpec());
    ParticleStepControl control(3);
    control.noteActivated();
    for (u32 f = 0; f < 3; ++f) {
        CHECK(control.sync(ecs, true, true, kDt, f));
        ecs.endFrame();
        control.recordSlot(f % 3);
    }
    CHECK(control.consume(0, counterWords(4, 4, {0})));
    const u64 version = control.version();
    control.reset();
    CHECK_FALSE(control.present());
    CHECK(control.version() == version + 1u); // present() was true
    CHECK(control.stepIndex() == 0u);
    CHECK(control.sourcePool() == 0u);
    CHECK(control.table().emitters().empty());
    CHECK(control.totals().spawnedTotal == 4u);
    CHECK(control.totals().stepsTotal == 3u);
    control.reset();
    CHECK(control.version() == version + 1u); // already not present: no bump
    // The records are gone: the slots 1 and 2 of the first life are ignored.
    CHECK(control.consume(1, counterWords(1, 1, {0})));
    CHECK(control.totals().spawnedTotal == 4u);
}

// ---- the rigs ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F31a rigs: the scenario names and the truth table of validScenario") {
    const auto names = ParticleValidation::scenarios();
    REQUIRE(names.size() == 3);
    CHECK(names[0] == "particles-pool");
    CHECK(names[1] == "particles-pool-late");
    CHECK(names[2] == "particles-budget");
    for (const char* valid : {"particles-pool", "particles-pool-late", "particles-budget", "particles-budget/bg=1", "particles-budget/n=1048576"}) {
        CAPTURE(valid);
        CHECK(ParticleValidation::validScenario(valid));
        CHECK(isParticleBenchScenario(valid));
    }
    for (const char* invalid : {"", "particles", "particles-pool/bg=1", "particles-pool/n=1048576", "particles-pool-late/bg=1",
                                "particles-budget/", "particles-budget/bg=1/n=1048576", "particles-budget/n=1048576/bg=1",
                                "particles-budget/bg=1/bg=1", "particles-budget/n=1048576/n=1048576", "particles-budget/bg=0",
                                "particles-budget/n=2", "particles-budget/x=1", "particles-budget/bg", "oit-backdrop", "particles-pool-late/x"}) {
        CAPTURE(invalid);
        CHECK_FALSE(ParticleValidation::validScenario(invalid));
        CHECK_FALSE(isParticleBenchScenario(invalid));
    }
    CHECK_THROWS_AS((void)ParticleValidation::spec("particles-pool/bg=1"), std::invalid_argument);
    CHECK_THROWS_AS(ParticleValidation("particles-budget/bg=1/n=1048576"), std::invalid_argument);
    CHECK_NOTHROW(ParticleValidation("particles-pool"));
}

TEST_CASE("F31a rigs: the pool rig is ticket 30's fixture, typed from the tickets") {
    const glm::quat minus90 = glm::angleAxis(glm::radians(-90.0f), glm::vec3{1.0f, 0.0f, 0.0f});
    for (const char* name : {"particles-pool", "particles-pool-late"}) {
        CAPTURE(name);
        const ParticleRigSpec s = ParticleValidation::spec(name);
        CHECK(s.capacity == 4096u);
        CHECK(s.script);
        CHECK(s.late == (std::string(name) == "particles-pool-late"));
        CHECK(s.floor);
        CHECK_FALSE(s.backdrop);
        CHECK(s.cameraPosition == glm::vec3{0.0f, 2.0f, 8.0f});
        CHECK(s.cameraTarget == glm::vec3{0.0f, 1.0f, 0.0f});
        REQUIRE(s.emitters.size() == 3);
        for (const ParticleRigEmitter& e : s.emitters) {
            CHECK(e.rotation == minus90);
            // local +Z is world up
            const glm::vec3 up = e.rotation * glm::vec3{0.0f, 0.0f, 1.0f};
            CHECK(up.x == doctest::Approx(0.0f).epsilon(1e-6));
            CHECK(up.y == doctest::Approx(1.0f));
            CHECK(up.z == doctest::Approx(0.0f).epsilon(1e-6));
        }
        const ParticleEmitterComponent defaults;
        const ParticleEmitterComponent& e0 = s.emitters[0].component;
        CHECK(s.emitters[0].position == glm::vec3{-2.0f, 1.0f, 0.0f});
        CHECK(e0.shape == EMITTER_SHAPE_BOX);
        CHECK(e0.shapeExtent == glm::vec3{0.5f, 0.5f, 0.1f});
        CHECK(e0.rate == 600.0f);
        CHECK(e0.lifetimeMin == 1.0f);
        CHECK(e0.lifetimeMax == 2.0f);
        CHECK(e0.velocity == glm::vec3{0.0f, 0.0f, 3.0f});
        CHECK(e0.spreadAngle == 0.35f);
        CHECK(e0.speedJitter == 0.2f);
        CHECK(e0.sizeStart == 0.05f);
        CHECK(e0.sizeJitter == 0.5f);
        CHECK(e0.seed == 11u);
        CHECK(e0.drag == defaults.drag);
        CHECK(e0.gravityScale == defaults.gravityScale);
        const ParticleEmitterComponent& e1 = s.emitters[1].component;
        CHECK(s.emitters[1].position == glm::vec3{0.0f, 1.0f, 0.0f});
        CHECK(e1.shape == EMITTER_SHAPE_SPHERE);
        CHECK(e1.shapeExtent == glm::vec3{0.3f, 0.3f, 0.3f});
        CHECK(e1.rate == 1200.0f);
        CHECK(e1.lifetimeMin == 0.5f);
        CHECK(e1.lifetimeMax == 3.0f);
        CHECK(e1.velocity == glm::vec3{1.0f, 0.0f, 2.0f});
        CHECK(e1.spreadAngle == 0.6f);
        CHECK(e1.drag == 0.5f);
        CHECK(e1.seed == 12u);
        const ParticleEmitterComponent& e2 = s.emitters[2].component;
        CHECK(s.emitters[2].position == glm::vec3{2.0f, 1.0f, 0.0f});
        CHECK(e2.shape == EMITTER_SHAPE_DISC);
        CHECK(e2.shapeExtent == glm::vec3{0.5f, 0.5f, 0.5f});
        CHECK(e2.rate == 900.0f);
        CHECK(e2.lifetimeMin == 1.0f);
        CHECK(e2.lifetimeMax == 3.0f);
        CHECK(e2.velocity == glm::vec3{0.0f, 0.0f, 0.5f});
        CHECK(e2.spreadAngle == 1.2f);
        CHECK(e2.gravityScale == 0.2f);
        CHECK(e2.seed == 13u);
    }
}

TEST_CASE("F31a rigs: the budget rig and its two variants, typed from the ticket") {
    const ParticleRigSpec s = ParticleValidation::spec("particles-budget");
    CHECK(s.capacity == 65536u);
    CHECK_FALSE(s.late);
    CHECK_FALSE(s.script);
    CHECK_FALSE(s.floor);
    CHECK(s.backdrop);
    CHECK(s.cameraPosition == glm::vec3{0.0f, 1.5f, 6.0f});
    CHECK(s.cameraTarget == glm::vec3{0.0f, 1.5f, 0.0f});
    REQUIRE(s.emitters.size() == 1);
    const ParticleRigEmitter& e = s.emitters[0];
    CHECK(e.position == glm::vec3{0.0f, 1.5f, -4.0f});
    CHECK(e.rotation == glm::quat{1.0f, 0.0f, 0.0f, 0.0f});
    CHECK(e.component.shape == EMITTER_SHAPE_BOX);
    CHECK(e.component.shapeExtent == glm::vec3{4.0f, 2.0f, 2.0f});
    CHECK(e.component.rate == 32768.0f);
    CHECK(e.component.lifetimeMin == 2.0f);
    CHECK(e.component.lifetimeMax == 2.0f);
    CHECK(e.component.sizeStart == 0.0215f);
    CHECK(e.component.sizeEnd == e.component.sizeStart);
    CHECK(e.component.colorStart == glm::vec4{1.0f, 1.0f, 1.0f, 0.3f});
    CHECK(e.component.colorEnd == e.component.colorStart);
    CHECK(e.component.flags == 0u); // not additive, not lit, no collision
    CHECK(e.component.velocity == glm::vec3{0.0f, 0.0f, 0.2f});
    CHECK(e.component.spreadAngle == 1.0f);
    CHECK(e.component.gravityScale == 0.0f);
    CHECK(e.component.seed == 61u);

    const ParticleRigSpec bg = ParticleValidation::spec("particles-budget/bg=1");
    CHECK(bg.bg);
    CHECK(bg.emitters.empty());
    CHECK(bg.capacity == 65536u);
    CHECK(bg.backdrop);

    const ParticleRigSpec big = ParticleValidation::spec("particles-budget/n=1048576");
    CHECK(big.bigPool);
    CHECK(big.capacity == 1048576u);
    REQUIRE(big.emitters.size() == 1);
    CHECK(big.emitters[0].component.rate == 524288.0f);
    CHECK(big.emitters[0].component.seed == 61u);
}

TEST_CASE("F31a rigs: the bench has the camera of its spec and a seed offset changes emitter 0 only") {
    ParticleValidation bench("particles-pool");
    const CameraSetup camera = bench.getDefaultCamera();
    CHECK(camera.position == glm::vec3{0.0f, 2.0f, 8.0f});
    CHECK(camera.target == glm::vec3{0.0f, 1.0f, 0.0f});
    ParticleRigScript offset(ParticleValidation::spec("particles-pool"), 1u);
    CHECK(offset.spec().emitters[0].component.seed == 12u);
    CHECK(offset.spec().emitters[1].component.seed == 12u);
    CHECK(offset.spec().emitters[2].component.seed == 13u);
}

TEST_CASE("F31a rigs: the pool script applies each action once even when the step repeats") {
    ECS ecs;
    ParticleRigScript script(ParticleValidation::spec("particles-pool"));
    script.createEmitters(ecs);
    auto emitters = [&] { return ecs.getArray<ParticleEmitterComponent>().size(); };
    CHECK(emitters() == 3u);
    script.beforeStep(ecs, 299);
    CHECK(emitters() == 3u);
    script.beforeStep(ecs, 300);
    CHECK(emitters() == 2u);
    script.beforeStep(ecs, 300); // a held frame: the same step index again
    CHECK(emitters() == 2u);
    script.beforeStep(ecs, 301);
    CHECK(emitters() == 3u);
    script.beforeStep(ecs, 301);
    CHECK(emitters() == 3u);
    script.beforeStep(ecs, 302);
    CHECK(emitters() == 3u);
    script.destroyEmitters(ecs);
    CHECK(emitters() == 0u);
}

// ---- the CPU run ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F31a runParticleRig: the pool rig reproduces ticket 30's measured drops, two runs are identical, the seed matters") {
    u64 firstDrop = ~0ull;
    u32 maxAlive = 0;
    const ParticleRigRun a = runParticleRig("particles-pool", 600, 0, [&](u64 n, const ParticleResim& sim) {
        u64 dropped = 0;
        for (u32 s = 0; s < sim.counterSlots(); ++s) dropped += sim.dropped(s);
        if (dropped > 0 && firstDrop == ~0ull) firstDrop = n;
        maxAlive = std::max(maxAlive, sim.alive());
    });
    CHECK(a.capacity == 4096u);
    CHECK(a.steps == 600u);
    REQUIRE(a.counters.size() == 3);
    // Typed from .scratch/f16/briefs/30-report.md: dropped E0 / E1 / E2 = 0 / 205 / 2793, first drop at step 103, max alive 4096.
    CHECK(a.counters[0].dropped == 0u);
    CHECK(a.counters[1].dropped == 205u);
    CHECK(a.counters[2].dropped == 2793u);
    CHECK(a.dropped == 2998u);
    CHECK(firstDrop == 103u);
    CHECK(maxAlive == 4096u);
    CHECK(a.spawned > a.dropped);

    const ParticleRigRun b = runParticleRig("particles-pool", 600);
    CHECK(a.alive == b.alive);
    CHECK(a.spawned == b.spawned);
    CHECK(a.dropped == b.dropped);
    CHECK(a.died == b.died);
    REQUIRE(a.pool.size() == b.pool.size());
    CHECK(std::memcmp(a.pool.data(), b.pool.data(), a.pool.size() * sizeof(GPUParticle)) == 0);

    // Negative control: the seed of emitter 0 + 1 gives another pool (the count keys can fail).
    const ParticleRigRun c = runParticleRig("particles-pool", 600, 1);
    CHECK((c.alive != a.alive || c.dropped != a.dropped));
}

TEST_CASE("F31a runParticleRig: the late rig has the same emitters from step 0 and an unknown scenario throws") {
    const ParticleRigRun late = runParticleRig("particles-pool-late", 600);
    const ParticleRigRun pool = runParticleRig("particles-pool", 600);
    CHECK(late.alive == pool.alive);
    CHECK(late.dropped == pool.dropped);
    CHECK_THROWS_AS((void)runParticleRig("particles-nope", 1), std::invalid_argument);
}

// ---- R13 end to end through the real bench object ---------------------------------------------------------------------------

namespace {

struct EngineOrderResult {
    std::vector<GPUParticle> pool;
    u32 alive = 0;
    u64 stepIndex = 0;
    ParticleStepControl::Totals totals;
    u32 lostSteps = 0;
};

// The engine's per-frame order with a CPU stand-in for the GPU: setSimulationStep, bench update, activation, sync, endFrame, then a
// ParticleResim stepped with stepDt() and recordSlot(frame % 3) whenever present().  `finalFrame`: the first frame whose pipelines
// are final.  `skipStandIn(frame)` makes the stand-in skip its step (the negative control `step-on-held`).
template <class Skip>
EngineOrderResult runEngineOrder(const char* scenario, u32 frames, u32 finalFrame, Skip skipStandIn) {
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    std::unique_ptr<TestBench> bench = std::make_unique<ParticleValidation>(scenario);
    bench->setup(ecs, scene, textures);
    ecs.endFrame();
    ParticleStepControl control(3);
    ParticleResim sim(ParticleValidation::spec(scenario).capacity);
    bool active = false;
    EngineOrderResult out;
    for (u32 f = 0; f < frames; ++f) {
        bench->setSimulationStep(control.stepIndex());
        bench->update(kDt, ecs);
        if (!active && ParticleStepControl::wantsActivation(ecs)) {
            active = true;
            control.noteActivated();
        }
        if (!control.sync(ecs, active, f >= finalFrame, kDt, f)) ++out.lostSteps;
        ecs.endFrame();
        if (control.present()) {
            if (!skipStandIn(f)) {
                ParticleResim::Params params;
                params.dt = control.stepDt();
                sim.step(control.table(), params);
            }
            control.recordSlot(f % 3);
        }
    }
    out.pool.assign(sim.pool().begin(), sim.pool().end());
    out.alive = sim.alive();
    out.stepIndex = control.stepIndex();
    out.totals = control.totals();
    return out;
}

bool samePool(const EngineOrderResult& a, const ParticleRigRun& b) {
    return a.alive == b.alive && a.pool.size() == b.pool.size() &&
           (a.pool.empty() || std::memcmp(a.pool.data(), b.pool.data(), a.pool.size() * sizeof(GPUParticle)) == 0);
}

} // namespace

TEST_CASE("F31a R13: the engine order on the pool rig ends byte-identical to the CPU run at the same step index") {
    const EngineOrderResult r = runEngineOrder("particles-pool", 600, 0, [](u32) { return false; });
    CHECK(r.lostSteps == 0u);
    CHECK(r.stepIndex == 600u);
    CHECK(r.totals.stepsTotal == 600u);
    CHECK(r.totals.firstStepFrame == 0u);
    CHECK(r.totals.deferredFramesTotal == 0u);
    const ParticleRigRun run = runParticleRig("particles-pool", r.stepIndex);
    CHECK(samePool(r, run));
    CHECK(r.alive > 0u);
}

TEST_CASE("F31a R13: the late rig with 7 held frames ends byte-identical to the CPU run at the same step index") {
    // Emitters at frame 120 (the 121st update); the pipelines become final at frame 127: frames 120-126 are held frames.
    const EngineOrderResult r = runEngineOrder("particles-pool-late", 600, 127, [](u32) { return false; });
    CHECK(r.lostSteps == 0u);
    CHECK(r.totals.deferredFramesTotal == 7u);
    CHECK(r.totals.firstStepFrame == 127u);
    CHECK(r.stepIndex == 600u - 127u);
    CHECK(r.totals.stepsTotal == r.stepIndex);
    const ParticleRigRun run = runParticleRig("particles-pool-late", r.stepIndex);
    CHECK(samePool(r, run));

    // Control `step-on-held`: the pipelines are final from frame 120 but the stand-in skips frames 120-126 (as if the spawn phases
    // advanced during held frames): at the same step index the pools differ.
    const EngineOrderResult wrong = runEngineOrder("particles-pool-late", 600, 120, [](u32 f) { return f >= 120 && f <= 126; });
    CHECK(wrong.totals.deferredFramesTotal == 0u);
    const ParticleRigRun wrongRun = runParticleRig("particles-pool-late", wrong.stepIndex);
    CHECK_FALSE(samePool(wrong, wrongRun));
}

// ---- the launcher accepts the capture commands ------------------------------------------------------------------------------------

namespace {

using Group = std::pair<std::string, std::vector<std::string>>;

// The capture command of the ticket (Fixtures) typed again: the groups of tools/f16_check.py's capture_command for a bench-2 scene.
std::vector<Group> baseCapture(const std::string& scene) {
    return {{"--scene", {"procedural"}}, {"--bench", {"2"}}, {"--material-scenario", {scene}}, {"--render-path", {"visibility"}},
            {"--geometry-path", {"mesh"}}, {"--rt", {"off"}}, {"--shadows", {"off"}}, {"--lighting", {"legacy"}}, {"--gi", {"off"}},
            {"--reflections", {"off"}}, {"--ao", {"off"}}, {"--lighting-denoise", {"off"}}, {"--post", {}}, {"--upscaler", {"native"}},
            {"--resolution", {"1280x720"}}, {"--frames", {"8"}}, {"--warmup", {"0"}}, {"--fixed-timestep", {}}, {"--no-ui", {}},
            {"--no-vsync", {}}, {"--no-gpu-timing", {}}, {"--pipeline-sync", {}}, {"--transparency", {"on"}},
            {"--capture-linear", {"out/engine.pfm"}}, {"--capture-linear-frame", {"7"}}, {"--capture-linear-signal", {"hdr"}},
            {"--export-reference", {"out/snapshot"}}, {"--export-reference-frame", {"7"}}, {"--report", {"out/report.json"}}};
}

// An option of `extra` already present has its values replaced, a new one goes before --capture-linear; `omit` names are removed.
std::vector<std::string> captureArgv(const std::string& scene, const std::vector<Group>& extra, const std::vector<std::string>& omit = {}) {
    std::vector<Group> groups = baseCapture(scene);
    for (const Group& e : extra) {
        const auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& g) { return g.first == e.first; });
        if (it != groups.end()) {
            it->second = e.second;
        } else {
            const auto at = std::find_if(groups.begin(), groups.end(), [](const Group& g) { return g.first == "--capture-linear"; });
            groups.insert(at, e);
        }
    }
    std::vector<std::string> argv;
    for (const Group& g : groups) {
        if (std::find(omit.begin(), omit.end(), g.first) != omit.end()) continue;
        argv.push_back(g.first);
        argv.insert(argv.end(), g.second.begin(), g.second.end());
    }
    return argv;
}

struct KeyCommand {
    const char*              name;
    const char*              scene;
    std::vector<Group>       extra;
    std::vector<std::string> omit;
};

std::vector<KeyCommand> keyCommands() {
    const std::vector<Group> poolCounts = {{"--frames", {"600"}}, {"--particle-capacity", {"4096"}}};
    auto with = [](std::vector<Group> groups, Group more) {
        groups.push_back(std::move(more));
        return groups;
    };
    const std::vector<Group> lateCounts = {{"--warmup", {"128"}}, {"--frames", {"472"}}, {"--particle-capacity", {"4096"}}};
    const std::vector<Group> budget = {{"--resolution", {"1920x1080"}}};
    return {{"particles-pool@counts", "particles-pool", poolCounts, {}},
            {"particles-pool@counts-rt", "particles-pool", with(poolCounts, {"--rt", {"on"}}), {}},
            {"particles-pool@counts-async", "particles-pool", with(poolCounts, {"--debug-async-compute", {}}), {}},
            {"particles-pool@counts-transients", "particles-pool", with(poolCounts, {"--debug-graph-transients", {}}), {}},
            {"particles-pool-late@counts", "particles-pool-late", lateCounts, {}},
            {"particles-pool-late@async-compile", "particles-pool-late", lateCounts, {"--pipeline-sync"}},
            {"particles-budget", "particles-budget", budget, {}},
            {"particles-budget/bg=1", "particles-budget/bg=1", budget, {}},
            {"particles-budget/n=1048576", "particles-budget/n=1048576", with(budget, {"--particle-capacity", {"1048576"}}), {}}};
}

} // namespace

TEST_CASE("F31a every count and support key's capture command is accepted by the launcher") {
    for (const KeyCommand& key : keyCommands()) {
        CAPTURE(key.name);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs(captureArgv(key.scene, key.extra, key.omit), options, error);
        CHECK_MESSAGE(ok, error);
        // 04's global switches on the base key: --variant overflow and --family apple9 (the command of the key + their arguments).
        if (std::string(key.name) == "particles-pool@counts") {
            std::vector<std::string> overflow = captureArgv(key.scene, key.extra, key.omit);
            for (const char* s : {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}) overflow.push_back(s);
            LaunchOptions o2;
            std::string e2;
            CHECK_MESSAGE(parseArgs(overflow, o2, e2), e2);
            std::vector<std::string> apple = captureArgv(key.scene, key.extra, key.omit);
            for (const char* s : {"--force-family", "apple9"}) apple.push_back(s);
            LaunchOptions o3;
            std::string e3;
            CHECK_MESSAGE(parseArgs(apple, o3, e3), e3);
        }
    }
    // The late async-compile command is the late count command without --pipeline-sync.
    const std::vector<KeyCommand> keys = keyCommands();
    const auto late = captureArgv(keys[4].scene, keys[4].extra, keys[4].omit);
    const auto async = captureArgv(keys[5].scene, keys[5].extra, keys[5].omit);
    CHECK(std::find(late.begin(), late.end(), "--pipeline-sync") != late.end());
    CHECK(std::find(async.begin(), async.end(), "--pipeline-sync") == async.end());
}

TEST_CASE("F31a options: --transparency off is accepted with the pool rig, the OIT order switch is refused, bad scenario forms are unknown") {
    LaunchOptions off;
    std::string error;
    CHECK_MESSAGE(parseArgs(captureArgv("particles-pool", {{"--transparency", {"off"}}}), off, error), error);
    CHECK_FALSE(off.transparency);

    LaunchOptions reversed;
    error.clear();
    CHECK_FALSE(parseArgs(captureArgv("particles-pool", {{"--debug-oit-order", {"reversed"}}}), reversed, error));
    CHECK(error.find("--debug-oit-order") != std::string::npos);

    for (const char* unknown : {"particles-pool/bg=1", "particles-budget/bg=1/n=1048576"}) {
        CAPTURE(unknown);
        LaunchOptions o;
        error.clear();
        CHECK_FALSE(parseArgs(captureArgv(unknown, {}), o, error));
        CHECK(error.find("--material-scenario") != std::string::npos);
    }
}
