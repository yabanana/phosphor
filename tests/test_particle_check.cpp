// F16 ticket 31b: the particle readback check, the pool dump, the corruption switches and the pause rig (portable doctests, no GPU).
// Every literal is typed from the tickets or from 31a's report (`TOTALS steps 600 capacity 4096 alive 4096 spawned 26980 dropped
// 2998 died 19886`, per slot `0:6000/0/5103 1:11980/205/9686 2:9000/2793/5097`), never produced by the code under test.

#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/emitter_table.h"
#include "renderer/gpu_scene.h"
#include "renderer/particle_check.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"
#include "renderer/particle_resim.h"
#include "renderer/particle_step_control.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/particle_validation.h"
#include "testbench/testbench.h"

#include "null_texture_manager.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

constexpr float kStep = 1.0f / 60.0f;

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Local copy of 31a's stripper (tests/test_particle_step.cpp): removes comments, string and character literals and preprocessor lines.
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

// 31a's rules for a particle kernel file (see tests/test_particle_step.cpp).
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

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// ---- hand-made pools -----------------------------------------------------------------------------------------------------------

GPUParticle record(u32 slot, u32 birth, float x) {
    GPUParticle p;
    std::memset(&p, 0, sizeof(p));
    p.position[0] = x;
    p.position[1] = 1.0f;
    p.position[2] = 2.0f;
    p.velocity[0] = 0.5f;
    p.velocity[1] = 0.25f;
    p.velocity[2] = 0.125f;
    p.age = 0.1f;
    p.lifetime = 2.0f;
    p.birthIndex = birth;
    p.emitter = particleEmitterWord(slot, 0);
    p.size = 0.05f;
    return p;
}

std::vector<GPUEmitter> twoEmitters() {
    std::vector<GPUEmitter> e(2);
    std::memset(e.data(), 0, e.size() * sizeof(GPUEmitter));
    for (GPUEmitter& x : e) x.flags = EMITTER_FLAG_VALID;
    return e;
}

// Slots 0, 1, 0 (positions 0, 1, 2).
std::vector<GPUParticle> threeRecords() { return {record(0, 0, 1.0f), record(1, 0, 2.0f), record(0, 1, 3.0f)}; }

ParticleCheckResult compare(const std::vector<GPUParticle>& gpu, const std::vector<GPUParticle>& cpu, const std::vector<u64>& gpuDrops,
                            const std::vector<u64>& cpuDrops, const std::vector<GPUEmitter>& emitters, u32 gpuAlive) {
    ParticleCheckInput in;
    in.frame = 599;
    in.step = 600;
    in.gpuAlive = gpuAlive;
    in.gpuPool = gpu;
    in.gpuDropped = gpuDrops;
    in.emitters = emitters;
    return compareParticlePool(in, cpu, cpuDrops);
}

std::string lineOf(const std::vector<GPUParticle>& gpu, const std::vector<GPUParticle>& cpu, const std::vector<u64>& gpuDrops = {0, 5},
                   const std::vector<u64>& cpuDrops = {0, 5}, const std::vector<GPUEmitter>& emitters = twoEmitters()) {
    return formatParticleCheck(compare(gpu, cpu, gpuDrops, cpuDrops, emitters, static_cast<u32>(gpu.size())));
}

// ---- the CPU form of the four kernels of shaders/particles.metal ---------------------------------------------------------------

struct GpuStandIn {
    std::vector<GPUParticle> source, dest;
    u32                      alive = 0;
    std::vector<u64>         dropped;     // per slot, cumulative
    std::vector<u64>         stepDropped; // per slot, last step

    explicit GpuStandIn(u32 capacity) : source(capacity), dest(capacity) {}

    void step(std::span<const GPUEmitter> emitters, float dt, bool reverse, bool countNoDrop) {
        const u32 capacity = static_cast<u32>(source.size());
        const ParticleResim::Params gravity{};
        std::vector<u8> flags(capacity, 0);
        for (u32 i = 0; i < alive; ++i) {
            if (dt > 0.0f) {
                const u32 slot = particleEmitterSlot(source[i].emitter);
                const bool survive = slot < emitters.size() && particleIntegrate(source[i], emitters[slot], gravity.gravity[0], gravity.gravity[1],
                                                                                  gravity.gravity[2], dt);
                flags[i] = survive ? 1 : 0;
            } else {
                flags[i] = 1;
            }
        }
        u32 out = 0;
        for (u32 base = 0; base < capacity; base += 32) {
            const u32 hi = std::min(base + 32u, capacity);
            std::array<u32, 32> idx{};
            u32 n = 0;
            for (u32 i = base; i < hi; ++i)
                if (flags[i]) idx[n++] = i;
            for (u32 k = 0; k < n; ++k) dest[out + k] = source[idx[reverse ? n - 1u - k : k]];
            out += n;
        }
        const u32 survivors = out;
        stepDropped.assign(emitters.size(), 0);
        if (dropped.size() < emitters.size()) dropped.resize(emitters.size(), 0);
        u64 total = 0;
        for (u32 slot = 0; slot < emitters.size(); ++slot) {
            const GPUEmitter& e = emitters[slot];
            const u64 count = e.spawnCount;
            if (count == 0) continue;
            const u64 first = static_cast<u64>(survivors) + e.spawnFirst;
            const u64 valid = first < capacity ? std::min<u64>(count, capacity - first) : 0;
            for (u64 j = 0; j < valid; ++j) particleSpawn(e, slot, e.firstBirthIndex + static_cast<u32>(j), dest[static_cast<size_t>(first + j)]);
            stepDropped[slot] = countNoDrop ? 0 : count - valid;
            dropped[slot] += stepDropped[slot];
            total += count;
        }
        alive = static_cast<u32>(std::min<u64>(capacity, survivors + total));
        std::swap(source, dest);
    }

    [[nodiscard]] std::span<const GPUParticle> pool() const { return {source.data(), std::min<size_t>(alive, source.size())}; }
};

using StandInDt = std::function<float(u32 frame, float stepDt)>;

struct EngineRun {
    std::vector<ParticleCheckResult>        checks;
    std::vector<u32>                        checkFrames;
    u32                                     consumeFalse = 0;
    std::vector<GPUParticle>                twinPool;
    u32                                     twinAlive = 0;
    std::map<u32, std::vector<GPUParticle>> kept; // stand-in pools of [keepFirst, keepLast]
};

// 31a's runEngineOrder with the twin, the counters and the check (the order of Engine::frame / syncF16Particles / checkF16Particles).
EngineRun runEngine(const char* scenario, u32 frames, u32 finalFrame, u32 period, u32 corrupt = PARTICLE_CORRUPT_NONE,
                    const StandInDt& standInDt = {}, u32 keepFirst = 1, u32 keepLast = 0) {
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    std::unique_ptr<TestBench> bench = std::make_unique<ParticleValidation>(scenario);
    bench->setup(ecs, scene, textures);
    ecs.endFrame();
    const u32 capacity = ParticleValidation::spec(scenario).capacity;
    ParticleStepControl control(3);
    control.enableTwin(capacity);
    REQUIRE(control.twin() != nullptr);
    GpuStandIn gpu(capacity);
    std::array<std::vector<u32>, 3> words;
    for (std::vector<u32>& w : words) w.assign(PARTICLE_COUNTER_WORDS, 0u);
    const bool reverse = std::string_view(particleKernelName("particle_compact_write", corrupt)) == "particle_compact_write_reversed";
    const bool uncounted = std::string_view(particleKernelName("particle_spawn", corrupt)) == "particle_spawn_uncounted";
    bool active = false;
    EngineRun out;
    for (u32 f = 0; f < frames; ++f) {
        const u32 slot = f % 3;
        if (!control.consume(slot, words[slot])) ++out.consumeFalse;
        bench->setSimulationStep(control.stepIndex());
        bench->update(kStep, ecs);
        if (!active && ParticleStepControl::wantsActivation(ecs)) {
            active = true;
            control.noteActivated();
        }
        const float dt = bench->particlesPaused() ? 0.0f : ParticleValidation::Step;
        if (!control.sync(ecs, active, f >= finalFrame, dt, f)) FAIL("a lost step at frame " << f);
        ecs.endFrame();
        if (!control.present()) continue;

        std::vector<GPUEmitter> table(control.table().emitters().begin(), control.table().emitters().end());
        if (corrupt == PARTICLE_CORRUPT_SEED) corruptParticleSeeds(table);
        const float gpuDt = standInDt ? standInDt(f, control.stepDt()) : control.stepDt();
        gpu.step(table, gpuDt, reverse, uncounted);
        std::vector<u32>& w = words[slot];
        std::fill(w.begin(), w.begin() + PARTICLE_COUNTER_HEADER, 0u);
        w[PARTICLE_COUNTER_ALIVE] = gpu.alive;
        w[PARTICLE_COUNTER_SPAWNED] = control.table().totalSpawn();
        u64 stepDrops = 0;
        for (size_t e = 0; e < table.size(); ++e) {
            w[PARTICLE_COUNTER_HEADER + e] = static_cast<u32>(gpu.stepDropped[e]);
            stepDrops += gpu.stepDropped[e];
        }
        w[PARTICLE_COUNTER_DROPPED] = static_cast<u32>(stepDrops);
        w[PARTICLE_COUNTER_WRITTEN] = 1u;
        control.recordSlot(slot);
        if (f >= keepFirst && f <= keepLast) out.kept[f].assign(gpu.pool().begin(), gpu.pool().end());

        if ((f + 1) % period == 0) {
            const std::array<std::span<const u32>, 3> view{words[0], words[1], words[2]};
            const std::vector<u64> gpuDrops = control.droppedBySlot(view);
            const ParticleResim& twin = *control.twin();
            ParticleCheckInput in;
            in.frame = f;
            in.step = control.stepIndex();
            in.gpuAlive = gpu.alive;
            in.gpuPool = gpu.pool();
            in.gpuDropped = gpuDrops;
            in.emitters = control.table().emitters();
            out.checks.push_back(compareParticlePool(in, twin.pool(), particleSlotDrops(twin)));
            out.checkFrames.push_back(f);
        }
    }
    out.twinPool.assign(control.twin()->pool().begin(), control.twin()->pool().end());
    out.twinAlive = control.twin()->alive();
    return out;
}

bool samePoolBytes(std::span<const GPUParticle> a, std::span<const GPUParticle> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(GPUParticle)) == 0);
}

// ---- kernel text -------------------------------------------------------------------------------------------------------------------

std::string normalise(const std::string& text) {
    std::istringstream lines(text);
    std::string line, out;
    while (std::getline(lines, line)) {
        std::istringstream words(line);
        std::string word, trimmed;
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

bool reversedMatches(const std::string& baseSource, const std::string& copySource) {
    const KernelParts base = partsOf(baseSource, "particle_compact_write");
    const KernelParts copy = partsOf(copySource, "particle_compact_write_reversed");
    REQUIRE(base.found);
    if (!copy.found || copy.signature != base.signature) return false;
    std::string expected = replaceOnce(base.body, "const uint excl = simd_prefix_exclusive_sum(f);",
                                       "const uint excl = simd_prefix_exclusive_sum(f); const uint n = simd_sum(f);");
    expected = replaceOnce(expected, "if (f != 0u) dest[groups[gid] + sums[sg] + excl] = source[tid];",
                           "if (f != 0u) dest[groups[gid] + sums[sg] + (n - 1u - excl)] = source[tid];");
    return copy.body == expected;
}

bool uncountedMatches(const std::string& baseSource, const std::string& copySource) {
    const KernelParts base = partsOf(baseSource, "particle_spawn");
    const KernelParts copy = partsOf(copySource, "particle_spawn_uncounted");
    REQUIRE(base.found);
    if (!copy.found || copy.signature != base.signature) return false;
    const std::string anchor = "if (tid < p.emitterCount) {";
    REQUIRE(occurrences(base.body, anchor) == 1u);
    const size_t start = base.body.find(anchor);
    const size_t end = matching(base.body, start + anchor.size() - 1);
    REQUIRE(end != std::string::npos);
    const std::string expected =
        base.body.substr(0, start) +
        "if (tid < p.emitterCount) atomic_store_explicit(&counters[PARTICLE_COUNTER_HEADER + tid], 0u, memory_order_relaxed);" +
        base.body.substr(end + 1);
    // Both sides are normalised to one line: the join of the replaced text and the following text uses one space.
    return normalise(copy.body) == normalise(expected);
}

} // namespace

// ---- a: line format ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the check line, field by field") {
    const std::vector<GPUParticle> pool = threeRecords();
    CHECK(lineOf(pool, pool) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS");

    // count: two GPU records against three CPU ones.
    const std::vector<GPUParticle> two{pool[0], pool[1]};
    CHECK(lineOf(two, pool) == "PARTICLES frame 599 step 600 | count FAIL (gpu 2 cpu 3) | order ok | drops ok | state ok | FAIL");

    // order and state: records 1 and 2 swapped.
    const std::vector<GPUParticle> swapped{pool[0], pool[2], pool[1]};
    const ParticleCheckResult s = compare(swapped, pool, {0, 5}, {0, 5}, twoEmitters(), 3);
    CHECK(s.countOk());
    CHECK(s.dropsOk());
    CHECK_FALSE(s.orderOk());
    CHECK_FALSE(s.stateOk());
    CHECK(formatParticleCheck(s) ==
          "PARTICLES frame 599 step 600 | count ok | order FAIL (2 of 3, first 1) | drops ok | state FAIL (2 of 3, first 1) | FAIL");

    // drops.
    CHECK(lineOf(pool, pool, {0, 4}, {0, 5}) ==
          "PARTICLES frame 599 step 600 | count ok | order ok | drops FAIL (slot 1: gpu 4 cpu 5) | state ok | FAIL");
    CHECK(lineOf(pool, pool, {0, 5, 0}, {0, 5}) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS");
    CHECK(lineOf(pool, pool, {0, 5, 1}, {0, 5}) ==
          "PARTICLES frame 599 step 600 | count ok | order ok | drops FAIL (slot 2: gpu 1 cpu 0) | state ok | FAIL");

    // state: the lowest bit of one velocity word of record 2, order unchanged.
    std::vector<GPUParticle> bit = pool;
    u32 word = 0;
    std::memcpy(&word, &bit[2].velocity[0], sizeof(word));
    word ^= 1u;
    std::memcpy(&bit[2].velocity[0], &word, sizeof(word));
    const ParticleCheckResult b = compare(bit, pool, {0, 5}, {0, 5}, twoEmitters(), 3);
    CHECK(b.orderOk());
    CHECK(formatParticleCheck(b) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state FAIL (1 of 3, first 2) | FAIL");

    // bit patterns: +0.0 against -0.0 differs, equal NaN words agree.
    std::vector<GPUParticle> zeroA = pool, zeroB = pool;
    zeroA[0].position[0] = 0.0f;
    zeroB[0].position[0] = -0.0f;
    CHECK_FALSE(compare(zeroB, zeroA, {0, 5}, {0, 5}, twoEmitters(), 3).stateOk());
    std::vector<GPUParticle> nanA = pool, nanB = pool;
    const u32 nanWord = 0x7fc00001u;
    std::memcpy(&nanA[1].age, &nanWord, sizeof(nanWord));
    std::memcpy(&nanB[1].age, &nanWord, sizeof(nanWord));
    CHECK(compare(nanB, nanA, {0, 5}, {0, 5}, twoEmitters(), 3).pass());

    // depth collision: slot 1 (record 1) is not compared, even with its record changed.
    std::vector<GPUEmitter> collide = twoEmitters();
    collide[1].flags |= EMITTER_FLAG_COLLIDE_DEPTH;
    std::vector<GPUParticle> changed = pool;
    changed[1].velocity[0] = 9.0f;
    CHECK(lineOf(changed, pool, {0, 5}, {0, 5}, collide) ==
          "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok (1 skipped: depth collision) | PASS");
    changed[0].velocity[0] = 9.0f;
    CHECK(lineOf(changed, pool, {0, 5}, {0, 5}, collide) ==
          "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state FAIL (1 of 3, first 0; 1 skipped: depth collision) | FAIL");
    // The same change without the flag: state fails at position 0 (the control of the skip).
    CHECK_FALSE(compare(changed, pool, {0, 5}, {0, 5}, twoEmitters(), 3).stateOk());

    CHECK(formatParticleSummary(1, 0) == "PARTICLES checks 1 | failures 0 | PASS");
    CHECK(formatParticleSummary(630, 2) == "PARTICLES checks 630 | failures 2 | FAIL");
}

// ---- b: rules --------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the corruption rules, the kernel names and the seed switch") {
    const std::array<u32, 6> expectStep{0, 1, 2, 3, 0, 0};
    for (u32 option = 0; option < 6; ++option) {
        CAPTURE(option);
        CHECK(particleStepCorrupt(option) == expectStep[option]);
    }
    for (const char* kernel : {"particle_update", "particle_compact_scan", "particle_compact_write", "particle_spawn"}) {
        for (u32 corrupt = 0; corrupt < 6; ++corrupt) {
            CAPTURE(kernel);
            CAPTURE(corrupt);
            std::string expected = kernel;
            if (std::string_view(kernel) == "particle_compact_write" && corrupt == 1) expected = "particle_compact_write_reversed";
            if (std::string_view(kernel) == "particle_spawn" && corrupt == 3) expected = "particle_spawn_uncounted";
            CHECK(std::string(particleKernelName(kernel, corrupt)) == expected);
        }
    }

    // A descriptor as lighting_dispatch.h:12-16 builds it: another name is another pipeline.
    const auto descriptor = [](const char* name) {
        pipe::PipelineDesc d;
        d.kind = pipe::PipelineKind::Compute;
        d.label = name;
        d.functions = {name, "", ""};
        return d;
    };
    CHECK(pipe::canonicalString(descriptor(particleKernelName("particle_compact_write", 0))) == "C|particle_compact_write|||");
    CHECK(pipe::canonicalString(descriptor(particleKernelName("particle_compact_write", 1))) == "C|particle_compact_write_reversed|||");
    CHECK(pipe::pipelineKey(descriptor("particle_compact_write")) != pipe::pipelineKey(descriptor("particle_compact_write_reversed")));

    // seed + 1 on every record, every other byte untouched (0xffffffff wraps to 0).
    std::vector<GPUEmitter> table(3);
    std::memset(table.data(), 0x5a, table.size() * sizeof(GPUEmitter));
    table[0].seed = 0;
    table[1].seed = 5;
    table[2].seed = 0xffffffffu;
    const std::vector<GPUEmitter> before = table;
    corruptParticleSeeds(table);
    CHECK(table[0].seed == 1u);
    CHECK(table[1].seed == 6u);
    CHECK(table[2].seed == 0u);
    for (size_t i = 0; i < table.size(); ++i) {
        GPUEmitter restored = table[i];
        restored.seed = before[i].seed;
        CHECK(std::memcmp(&restored, &before[i], sizeof(GPUEmitter)) == 0);
    }
}

// ---- c: kernels -------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the corrupt kernels are the base kernels with one change each") {
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    const std::string base = readFile(root / "shaders/particles.metal");
    const std::string copy = readFile(root / "shaders/particles_corrupt.metal");
    REQUIRE_FALSE(base.empty());
    REQUIRE_FALSE(copy.empty());

    // Exactly two kernel declarations, by name.
    const std::string code = stripNonCode(copy);
    std::vector<std::string> names;
    const std::regex declaration("kernel[ \\t\\r\\n]+void[ \\t\\r\\n]+([A-Za-z0-9_]+)");
    for (auto it = std::sregex_iterator(code.begin(), code.end(), declaration); it != std::sregex_iterator(); ++it) names.push_back((*it)[1]);
    CHECK(names == std::vector<std::string>{"particle_compact_write_reversed", "particle_spawn_uncounted"});

    // 31a's rules hold for the file.
    const std::vector<std::string> found = kernelViolations(copy);
    for (const std::string& violation : found) MESSAGE("shaders/particles_corrupt.metal: " << violation);
    CHECK(found.empty());

    CHECK(reversedMatches(base, copy));
    CHECK(uncountedMatches(base, copy));

    // Canaries: one more changed line in either copy is flagged.
    CHECK_FALSE(reversedMatches(base, replaceOnce(copy, "threadgroup uint sums[32];\n    const uint f ", "threadgroup uint sums[33];\n    const uint f ")));
    CHECK_FALSE(uncountedMatches(base, replaceOnce(copy, "const uint room      = p.capacity - survivors;\n    if (tid < p.totalSpawn && tid < room) {\n        uint lo = 0u;\n        for (uint step = 32768u;",
                                                         "const uint room      = p.capacity - survivors;\n    if (tid < p.totalSpawn && tid < room) {\n        uint lo = 1u;\n        for (uint step = 32768u;")));
}

// ---- d: the stand-in is the re-simulation -------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the kernel stand-in without corruption equals ParticleResim after 600 steps of the pool script") {
    ParticleRigScript script(ParticleValidation::spec("particles-pool"));
    ECS ecs;
    EmitterTable table;
    ParticleResim sim(4096);
    GpuStandIn gpu(4096);
    script.createEmitters(ecs);
    ParticleResim::Params params;
    params.dt = ParticleValidation::Step;
    for (u64 n = 0; n < 600; ++n) {
        script.beforeStep(ecs, n);
        table.sync(ecs, ParticleValidation::Step);
        ecs.endFrame();
        gpu.step(table.emitters(), ParticleValidation::Step, false, false);
        sim.step(table, params);
    }
    CHECK(gpu.alive == 4096u);
    CHECK(sim.alive() == 4096u);
    CHECK(samePoolBytes(gpu.pool(), sim.pool()));
    REQUIRE(gpu.dropped.size() == 3u);
    CHECK(gpu.dropped[0] == 0u);
    CHECK(gpu.dropped[1] == 205u);
    CHECK(gpu.dropped[2] == 2793u);
    CHECK(particleSlotDrops(sim) == std::vector<u64>{0, 205, 2793});
}

// ---- e: the three controls ----------------------------------------------------------------------------------------------------

TEST_CASE("F16 31b: each control fails its field on the pool rig") {
    const EngineRun none = runEngine("particles-pool", 600, 0, 600);
    REQUIRE(none.checks.size() == 1u);
    CHECK(none.consumeFalse == 0u);
    CHECK(none.checkFrames[0] == 599u);
    CHECK(none.checks[0].step == 600u);
    CHECK(none.checks[0].pass());
    CHECK(formatParticleCheck(none.checks[0]) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS");

    const EngineRun order = runEngine("particles-pool", 600, 0, 600, PARTICLE_CORRUPT_ORDER);
    REQUIRE(order.checks.size() == 1u);
    CHECK(order.consumeFalse == 0u);
    CHECK(order.checks[0].countOk());
    CHECK(order.checks[0].dropsOk());
    CHECK_FALSE(order.checks[0].orderOk());
    CHECK_FALSE(order.checks[0].stateOk());
    CHECK_FALSE(order.checks[0].pass());

    const EngineRun seed = runEngine("particles-pool", 600, 0, 600, PARTICLE_CORRUPT_SEED);
    REQUIRE(seed.checks.size() == 1u);
    CHECK(seed.consumeFalse == 0u);
    CHECK_FALSE(seed.checks[0].stateOk());
    CHECK_FALSE(seed.checks[0].pass());

    const EngineRun drop = runEngine("particles-pool", 600, 0, 600, PARTICLE_CORRUPT_DROP);
    REQUIRE(drop.checks.size() == 1u);
    CHECK(drop.consumeFalse == 0u);
    CHECK(drop.checks[0].countOk());
    CHECK(drop.checks[0].orderOk());
    CHECK(drop.checks[0].stateOk());
    CHECK(formatParticleCheck(drop.checks[0]) ==
          "PARTICLES frame 599 step 600 | count ok | order ok | drops FAIL (slot 1: gpu 0 cpu 205) | state ok | FAIL");
}

// ---- f: the twin in ParticleStepControl --------------------------------------------------------------------------------------------

namespace {

EntityID addPlain(ECS& ecs, float rate, u32 seed) {
    const EntityID e = ecs.createEntity();
    TransformComponent t;
    t.updateMatrix();
    ecs.addComponent(e, TransformComponent(t));
    ParticleEmitterComponent c;
    c.rate = rate;
    c.seed = seed;
    ecs.addComponent(e, ParticleEmitterComponent(c));
    return e;
}

std::vector<u32> counterWords(u32 alive, u32 spawned, const std::vector<u32>& dropped, u32 written = 1u, i32 dropDelta = 0) {
    std::vector<u32> words(PARTICLE_COUNTER_WORDS, 0u);
    words[PARTICLE_COUNTER_ALIVE] = alive;
    words[PARTICLE_COUNTER_SPAWNED] = spawned;
    words[PARTICLE_COUNTER_WRITTEN] = written;
    u32 sum = 0;
    for (size_t e = 0; e < dropped.size(); ++e) {
        words[PARTICLE_COUNTER_HEADER + e] = dropped[e];
        sum += dropped[e];
    }
    words[PARTICLE_COUNTER_DROPPED] = static_cast<u32>(static_cast<i64>(sum) + dropDelta);
    return words;
}

} // namespace

TEST_CASE("F16 31b: the twin is off by default and consume is unchanged") {
    ECS ecs;
    addPlain(ecs, 60.0f, 1);
    ParticleStepControl control(3);
    control.noteActivated();
    CHECK(control.twin() == nullptr);
    const std::vector<u32> empty;
    const std::array<std::span<const u32>, 3> view{empty, empty, empty};
    CHECK(control.droppedBySlot(view).empty());
    CHECK(control.sync(ecs, true, true, kStep, 0));
    ecs.endFrame();
    control.recordSlot(0);
    CHECK(control.twin() == nullptr);
    const std::vector<u32> ok = counterWords(5, 1, {2});
    CHECK(control.consume(0, ok));
    CHECK(control.totals().droppedTotal == 2u);
    CHECK(control.droppedBySlot(view).empty());
}

TEST_CASE("F16 31b: the twin steps in recordSlot with the table and the step dt") {
    ECS ecs;
    addPlain(ecs, 600.0f, 7);
    ParticleStepControl control(3);
    control.noteActivated();
    control.enableTwin(64);
    REQUIRE(control.twin() != nullptr);
    ParticleResim reference(64);
    for (u32 f = 0; f < 20; ++f) {
        REQUIRE(control.sync(ecs, true, true, kStep, f));
        ecs.endFrame();
        ParticleResim::Params params;
        params.dt = control.stepDt();
        reference.step(control.table(), params);
        control.recordSlot(f % 3);
        CHECK(control.twin()->alive() == reference.alive());
        CHECK(control.twin()->stepIndex() == reference.stepIndex());
        CHECK(samePoolBytes(control.twin()->pool(), reference.pool()));
    }
    REQUIRE(control.twin()->alive() != 0u);
    const u32 alive = control.twin()->alive();
    const u64 steps = control.twin()->stepIndex();
    CHECK(steps == 20u);
    const std::vector<GPUParticle> frozen(control.twin()->pool().begin(), control.twin()->pool().end());

    // A dt = 0 frame records and steps nothing.
    REQUIRE(control.sync(ecs, true, true, 0.0f, 20));
    ecs.endFrame();
    control.recordSlot(20 % 3);
    CHECK(control.twin()->alive() == alive);
    CHECK(control.twin()->stepIndex() == steps);
    CHECK(samePoolBytes(control.twin()->pool(), frozen));
    // A held frame never records.
    REQUIRE(control.sync(ecs, true, false, kStep, 21));
    ecs.endFrame();
    CHECK(control.twin()->stepIndex() == steps);
    CHECK(samePoolBytes(control.twin()->pool(), frozen));

    // reset() empties the twin and keeps it enabled.
    control.reset();
    REQUIRE(control.twin() != nullptr);
    CHECK(control.twin()->alive() == 0u);
    CHECK(control.twin()->stepIndex() == 0u);
}

TEST_CASE("F16 31b: per-slot GPU drops, consumed and pending") {
    ECS ecs;
    addPlain(ecs, 60.0f, 1);
    addPlain(ecs, 60.0f, 2);
    ParticleStepControl control(3);
    control.noteActivated();
    control.enableTwin(64);
    REQUIRE(control.twin() != nullptr);
    u32 frame = 0;
    const auto record = [&](u32 slot) {
        REQUIRE(control.sync(ecs, true, true, kStep, frame++));
        ecs.endFrame();
        control.recordSlot(slot);
    };
    // Consumed: only consistent words accumulate.
    record(0);
    record(1);
    record(2);
    CHECK(control.consume(0, counterWords(5, 7, {3, 4})));
    CHECK_FALSE(control.consume(1, counterWords(5, 7, {7, 7}, 0u)));      // WRITTEN == 0
    CHECK_FALSE(control.consume(2, counterWords(5, 7, {8, 8}, 1u, 1)));   // DROPPED != sum
    const std::vector<u32> junk = counterWords(5, 7, {9, 9});
    const std::array<std::span<const u32>, 3> unrecorded{junk, junk, junk};
    CHECK(control.droppedBySlot(unrecorded) == std::vector<u64>{3, 4}); // the records are gone: the words are ignored

    // Pending: recorded and not consumed.
    record(0);
    record(1);
    record(2);
    const std::vector<u32> w0 = counterWords(5, 7, {1, 2});
    const std::vector<u32> w1 = counterWords(5, 7, {7, 7}, 0u);
    const std::vector<u32> w2 = counterWords(5, 7, {8, 8}, 1u, 1);
    const std::array<std::span<const u32>, 3> pending{w0, w1, w2};
    CHECK(control.droppedBySlot(pending) == std::vector<u64>{4, 6});
    // A slot whose words are shorter than the header plus the emitters is skipped as well.
    const std::vector<u32> shortWords(PARTICLE_COUNTER_HEADER, 0u);
    const std::array<std::span<const u32>, 3> shorter{w0, shortWords, w2};
    CHECK(control.droppedBySlot(shorter) == std::vector<u64>{4, 6});
}

// ---- g, h, i: the engine order with the check ---------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the pool rig passes one check at frame 599, step 600") {
    const EngineRun run = runEngine("particles-pool", 600, 0, 600);
    REQUIRE(run.checks.size() == 1u);
    CHECK(run.consumeFalse == 0u);
    CHECK(run.checkFrames[0] == 599u);
    CHECK(run.checks[0].step == 600u);
    CHECK(run.checks[0].pass());
    const ParticleRigRun cpu = runParticleRig("particles-pool", 600);
    CHECK(samePoolBytes(run.twinPool, cpu.pool));
    CHECK(run.twinAlive == cpu.alive);
}

TEST_CASE("F16 31b: the late rig checks at the run's own step count") {
    const EngineRun run = runEngine("particles-pool-late", 600, 120, 600);
    REQUIRE(run.checks.size() == 1u);
    CHECK(run.consumeFalse == 0u);
    CHECK(run.checkFrames[0] == 599u);
    CHECK(run.checks[0].step == 480u);
    CHECK(run.checks[0].pass());
    const ParticleRigRun cpu = runParticleRig("particles-pool-late", 480);
    CHECK(samePoolBytes(run.twinPool, cpu.pool));
}

TEST_CASE("F16 31b: the pause rig passes on every frame and holds the pool at step 400") {
    const EngineRun run = runEngine("particles-pool/pause=1", 630, 0, 1, PARTICLE_CORRUPT_NONE, {}, 399, 429);
    REQUIRE(run.checks.size() == 630u);
    CHECK(run.consumeFalse == 0u);
    for (u32 f = 0; f < 630; ++f) {
        CAPTURE(f);
        CHECK(run.checkFrames[f] == f);
        const u64 expectedStep = f < 400 ? f + 1u : (f < 430 ? 400u : f - 29u);
        CHECK(run.checks[f].step == expectedStep);
        CHECK(run.checks[f].pass());
    }
    // Frames 399-429: the frame before the pause and the 30 paused frames hold the same bytes.
    REQUIRE(run.kept.size() == 31u);
    for (u32 f = 400; f <= 429; ++f) {
        CAPTURE(f);
        CHECK(samePoolBytes(run.kept.at(f), run.kept.at(399)));
    }
    CHECK_FALSE(run.kept.at(399).empty());
    // The final pool is the un-paused pool at step 600.
    const ParticleRigRun cpu = runParticleRig("particles-pool", 600);
    CHECK(samePoolBytes(run.twinPool, cpu.pool));

    // Control `pause-steps`: the GPU stand-in steps with dt = 1/60 on frames 400-429, the twin does not: the check of frame 400 fails.
    const StandInDt steps = [](u32 f, float stepDt) { return f >= 400 && f <= 429 ? ParticleValidation::Step : stepDt; };
    const EngineRun wrong = runEngine("particles-pool/pause=1", 431, 0, 1, PARTICLE_CORRUPT_NONE, steps);
    REQUIRE(wrong.checks.size() == 431u);
    CHECK(wrong.checks[399].pass());
    CHECK_FALSE(wrong.checks[400].pass());
}

// ---- j: the rig field -----------------------------------------------------------------------------------------------------------------

namespace {

struct DefaultBench final : TestBench {
    void setup(ECS&, GpuScene&, TextureManager&) override {}
    void update(float, ECS&) override {}
    void teardown(ECS&, GpuScene&) override {}
    [[nodiscard]] const char* getName() const override { return "default"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override { return {}; }
};

std::vector<u32> pausedFrames(const char* scenario) {
    ParticleValidation bench(scenario);
    ECS ecs;
    std::vector<u32> frames;
    for (u32 f = 0; f < 630; ++f) {
        bench.update(kStep, ecs);
        if (bench.particlesPaused()) frames.push_back(f);
    }
    return frames;
}

} // namespace

TEST_CASE("F16 31b: the /pause=1 field of particles-pool") {
    CHECK(ParticleValidation::validScenario("particles-pool/pause=1"));
    for (const char* bad : {"particles-pool/pause=0", "particles-pool/pause", "particles-pool/pause=1/pause=1", "particles-pool-late/pause=1",
                            "particles-budget/pause=1", "particles-pool/pause=1/bg=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(ParticleValidation::validScenario(bad));
    }
    std::vector<u32> expected;
    for (u32 f = 400; f < 430; ++f) expected.push_back(f);
    CHECK(pausedFrames("particles-pool/pause=1") == expected);
    CHECK(pausedFrames("particles-pool").empty());
    CHECK(pausedFrames("particles-pool-late").empty());
    DefaultBench bench;
    CHECK_FALSE(bench.particlesPaused());
    // The CPU run accepts the field and ignores it.
    const ParticleRigRun paused = runParticleRig("particles-pool/pause=1", 600);
    const ParticleRigRun plain = runParticleRig("particles-pool", 600);
    CHECK(samePoolBytes(paused.pool, plain.pool));
}

// ---- k: the dump --------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 31b: the pool dump") {
    ParticleDumpInfo cli;
    cli.step = 600;
    cli.alive = 4096;
    cli.capacity = 4096;
    cli.spawned = {6000, 11980, 9000};
    cli.dropped = {0, 205, 2793};
    cli.died = {5103, 9686, 5097};
    const std::string base =
        "{\"step\": 600, \"alive\": 4096, \"capacity\": 4096, \"spawned\": [6000, 11980, 9000], \"dropped\": [0, 205, 2793], \"died\": [5103, 9686, 5097]}\n";
    CHECK(particleDumpJson(cli) == base);

    const ParticleRigRun run = runParticleRig("particles-pool", 600);
    namespace fs = std::filesystem;
    const fs::path folder = fs::temp_directory_path() / "f16-31b-dump-test";
    fs::remove_all(folder);
    std::string error;
    REQUIRE(writeParticleDump(folder.string(), "pool-s600", run.pool, cli, error));
    CHECK(error.empty());
    const std::string bin = readFile(folder / "pool-s600.bin");
    REQUIRE(bin.size() == 196608u);
    CHECK(std::memcmp(bin.data(), run.pool.data(), bin.size()) == 0);
    CHECK(readFile(folder / "pool-s600.json") == base);
    // Control (the code under test): the dump of a pool with one changed byte, read back, differs from the dump of the unchanged
    // pool at exactly that byte offset and nowhere else.
    std::vector<GPUParticle> mutated = run.pool;
    auto* mutatedBytes = reinterpret_cast<unsigned char*>(mutated.data());
    mutatedBytes[100] ^= 1u;
    std::string mutatedError;
    REQUIRE(writeParticleDump(folder.string(), "pool-mutated", mutated, cli, mutatedError));
    const std::string binMutated = readFile(folder / "pool-mutated.bin");
    REQUIRE(binMutated.size() == bin.size());
    std::vector<size_t> differing;
    for (size_t i = 0; i < bin.size(); ++i)
        if (bin[i] != binMutated[i]) differing.push_back(i);
    CHECK(differing == std::vector<size_t>{100});

    // An empty pool writes an empty .bin.
    std::string emptyError;
    REQUIRE(writeParticleDump(folder.string(), "pool-empty", {}, cli, emptyError));
    CHECK(fs::exists(folder / "pool-empty.bin"));
    CHECK(fs::file_size(folder / "pool-empty.bin") == 0u);

    // The engine's dump: the table and the constants as u32 words.
    ParticleRigScript script(ParticleValidation::spec("particles-pool"));
    ECS ecs;
    EmitterTable table;
    script.createEmitters(ecs);
    table.sync(ecs, ParticleValidation::Step);
    REQUIRE(table.emitters().size() == 3u);
    GPUParticleParams params;
    std::memset(&params, 0, sizeof(params));
    params.dt = 0.25f;
    params.capacity = 4096;
    params.corrupt = 2;
    params.frameIndex = 599;
    ParticleDumpInfo engine = cli;
    engine.engine = true;
    engine.frame = 599;
    engine.emitters = table.emitters();
    engine.params = params;
    const std::string json = particleDumpJson(engine);
    REQUIRE(json.size() > base.size());
    CHECK(json.substr(0, base.size() - 2) == base.substr(0, base.size() - 2)); // up to the closing bracket of "died"
    const std::string tail = ", \"frame\": 599, \"emitter_words\": [[";
    CHECK(json.compare(base.size() - 2, tail.size(), tail) == 0);
    CHECK(json.back() == '\n');
    CHECK(json.substr(json.size() - 3) == "]}\n");
    const size_t paramsAt = json.find(", \"params_words\": [");
    REQUIRE(paramsAt != std::string::npos);
    const auto numbers = [](const std::string& text) {
        std::vector<u32> out;
        const std::regex digits("[0-9]+");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), digits); it != std::sregex_iterator(); ++it)
            out.push_back(static_cast<u32>(std::stoul((*it).str())));
        return out;
    };
    const size_t emittersAt = json.find("\"emitter_words\": ");
    const std::string emitterText = json.substr(emittersAt + 17, paramsAt - emittersAt - 17);
    const std::vector<u32> paramWords = numbers(json.substr(paramsAt + 19));
    REQUIRE(paramWords.size() == 64u);
    std::vector<u32> expectedParams(64);
    std::memcpy(expectedParams.data(), &params, sizeof(params));
    // The grouping: one inner array per emitter, exactly 52 numbers each, equal word for word to the rig's uploaded GPUEmitter of
    // that slot (33a, 34 and 31c index emitter_words[e][w]).  The same helper must reject a 104 + 52 split.
    const auto groups = [](const std::string& text) {
        std::vector<std::vector<u32>> out;
        const std::regex inner("\\[([0-9, ]*)\\]");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), inner); it != std::sregex_iterator(); ++it) {
            std::vector<u32> words;
            const std::regex digits("[0-9]+");
            const std::string body = (*it)[1].str();
            for (auto d = std::sregex_iterator(body.begin(), body.end(), digits); d != std::sregex_iterator(); ++d)
                words.push_back(static_cast<u32>(std::stoul((*d).str())));
            out.push_back(words);
        }
        return out;
    };
    const auto groupingMatches = [&](const std::string& text, std::span<const GPUEmitter> emitters) {
        const std::vector<std::vector<u32>> g = groups(text);
        if (g.size() != emitters.size()) return false;
        for (size_t e = 0; e < emitters.size(); ++e) {
            std::vector<u32> expected(sizeof(GPUEmitter) / sizeof(u32));
            std::memcpy(expected.data(), &emitters[e], sizeof(GPUEmitter));
            if (expected.size() != 52u || g[e] != expected) return false;
        }
        return true;
    };
    CHECK(groupingMatches(emitterText, table.emitters()));
    // Control: the same 156 numbers split 104 + 52 are rejected.
    std::vector<u32> flat;
    for (const std::vector<u32>& g : groups(emitterText)) flat.insert(flat.end(), g.begin(), g.end());
    REQUIRE(flat.size() == 156u);
    std::string split = "[[";
    for (size_t i = 0; i < flat.size(); ++i) split += (i == 0 ? "" : (i == 104 ? "], [" : ", ")) + std::to_string(flat[i]);
    split += "]]";
    CHECK_FALSE(groupingMatches(split, table.emitters()));
    // The flat numbers still equal the table (the 104 + 52 text differs from the dump only in its grouping).
    std::vector<u32> expectedEmitters(flat.size());
    std::memcpy(expectedEmitters.data(), table.emitters().data(), 3u * sizeof(GPUEmitter));
    CHECK(flat == expectedEmitters);
    CHECK(paramWords == expectedParams);
    CHECK(paramWords[43] == 2u); // GPUParticleParams::corrupt, offset 172

    // died per slot of the CLI's run.
    std::vector<u64> spawns, drops;
    for (const ParticleResim::Counters& c : run.counters) {
        spawns.push_back(c.spawned);
        drops.push_back(c.dropped);
    }
    CHECK(particleDiedBySlot(spawns, drops, run.pool) == std::vector<i64>{5103, 9686, 5097});

    fs::remove_all(folder);
}

// ---- l: the launcher ----------------------------------------------------------------------------------------------------------------------

namespace {

std::vector<std::string> rigCommand(const std::string& scene, const std::string& frames, const std::string& warmup, const std::string& n,
                                    const std::vector<std::string>& extra = {}) {
    std::vector<std::string> a{"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
                               "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off",
                               "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
                               "--resolution", "1280x720", "--frames", frames, "--warmup", warmup, "--fixed-timestep", "--no-ui",
                               "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096",
                               "--debug-particles", n, "--debug-particles-dump", "/tmp/f16-31b/dump"};
    a.insert(a.end(), extra.begin(), extra.end());
    a.push_back("--report");
    a.push_back("/tmp/f16-31b/report.json");
    return a;
}

void replaceValue(std::vector<std::string>& args, const std::string& flag, const std::string& value) {
    const auto it = std::find(args.begin(), args.end(), flag);
    REQUIRE(it != args.end());
    *(it + 1) = value;
}

} // namespace

TEST_CASE("F16 31b: the launcher accepts the check rigs and the controls") {
    struct Rig {
        const char*              name;
        std::vector<std::string> args;
    };
    std::vector<Rig> rigs;
    rigs.push_back({"pool", rigCommand("particles-pool", "600", "0", "600")});
    rigs.push_back({"late", rigCommand("particles-pool-late", "472", "128", "600")});
    rigs.push_back({"pause", rigCommand("particles-pool/pause=1", "630", "0", "1")});
    rigs.push_back({"overflow", rigCommand("particles-pool", "600", "0", "600", {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"})});
    rigs.push_back({"apple9", rigCommand("particles-pool", "600", "0", "600", {"--force-family", "apple9"})});
    {
        std::vector<std::string> rt = rigCommand("particles-pool", "600", "0", "600");
        replaceValue(rt, "--rt", "on");
        rigs.push_back({"rt", rt});
    }
    rigs.push_back({"async", rigCommand("particles-pool", "600", "0", "600", {"--debug-async-compute"})});
    rigs.push_back({"transients", rigCommand("particles-pool", "600", "0", "600", {"--debug-graph-transients"})});
    rigs.push_back({"no-emitter", rigCommand("particles-budget/bg=1", "8", "0", "4")});
    for (const char* control : {"order", "seed", "drop"})
        rigs.push_back({control, rigCommand("particles-pool", "600", "0", "600", {"--debug-particles-corrupt", control})});
    for (const Rig& rig : rigs) {
        CAPTURE(rig.name);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs(rig.args, options, error);
        CHECK_MESSAGE(ok, error);
        if (ok) {
            CHECK(options.debugParticles != 0u);
            CHECK(options.debugParticlesDump == "/tmp/f16-31b/dump");
        }
    }

    // Refused: --transparency off, and a switch without the check.
    {
        std::vector<std::string> args = rigCommand("particles-pool", "600", "0", "600");
        replaceValue(args, "--transparency", "off");
        LaunchOptions options;
        std::string error;
        CHECK_FALSE(parseArgs(args, options, error));
    }
    {
        std::vector<std::string> args{"--scene", "procedural", "--bench", "2", "--material-scenario", "particles-pool", "--render-path", "visibility",
                                      "--geometry-path", "mesh", "--frames", "8", "--debug-particles-corrupt", "order"};
        LaunchOptions options;
        std::string error;
        CHECK_FALSE(parseArgs(args, options, error));
    }
}
