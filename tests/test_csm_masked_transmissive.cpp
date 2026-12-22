// F16 ticket 44a (inherited defect D01): the CSM rule of transmissive AND alpha-masked casters.  Portable doctests (no GPU): the portable
// predicate of renderer/shadow_math.h over its whole domain, the transmissive-shadow rig through the real store, and the source scans of the
// shader and header edits.  Every literal is typed from the ticket or the brief, never produced by the code under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/shadow_math.h"
#include "scene/components.h"
#include "testbench/glass_receiver_validation.h"
#include "testbench/transmissive_shadow_validation.h"

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 kTransmission = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;
constexpr u32 kVolume       = MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT;

// The rule at the base (typed): a transmissive material with a valid extension group and no cutoff.
bool baseRule(u32 flags, u32 ext, float cutoff) {
    return (flags & kTransmission) != 0u && ext != MATERIAL_EXTENSION_INVALID && !(cutoff > 0.0f);
}

// The class the fix moves: a transmissive material with a valid extension group and a cutoff > 0.
bool maskedRule(u32 flags, u32 ext, float cutoff) {
    return (flags & kTransmission) != 0u && ext != MATERIAL_EXTENSION_INVALID && cutoff > 0.0f;
}

} // namespace

// ---- T1 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 44a: shadowCasterTransmissive holds for a transmissive alpha-masked material") {
    CHECK(shadowCasterTransmissive(kTransmission, 0u, 0.5f));
    CHECK(shadowCasterTransmissive(kTransmission, 0u, 1.0f));
    CHECK(shadowCasterTransmissive(kTransmission | MATERIAL_FLAG_DOUBLE_SIDED, 3u, 0.5f));
    CHECK(shadowCasterTransmissive(kTransmission | kVolume, 4u, 0.25f));
    CHECK(shadowCasterTransmissive(kTransmission, 0u, std::numeric_limits<float>::infinity()));
    // A masked material without transmission stays out (the ticket's :317 intent), as does a volume without transmission and a missing group.
    CHECK_FALSE(shadowCasterTransmissive(0u, 0u, 0.5f));
    CHECK_FALSE(shadowCasterTransmissive(MATERIAL_FLAG_DOUBLE_SIDED, 0u, 0.5f));
    CHECK_FALSE(shadowCasterTransmissive(kVolume, 0u, 0.5f));
    CHECK_FALSE(shadowCasterTransmissive(kTransmission, MATERIAL_EXTENSION_INVALID, 0.5f));
}

// ---- T2 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 44a: the predicate differs from the base expression only on transmissive materials with a cutoff above zero") {
    const std::array<u32, 8> flagValues{0u,
                                        kTransmission,
                                        kTransmission | MATERIAL_FLAG_DOUBLE_SIDED,
                                        kVolume,
                                        kTransmission | kVolume,
                                        MATERIAL_FLAG_BLEND | kTransmission,
                                        0xFFFFFFFFu,
                                        0xFFFFFFFFu & ~kTransmission};
    const std::array<u32, 3> extValues{0u, 7u, MATERIAL_EXTENSION_INVALID};
    const std::array<float, 9> cutoffs{0.0f,
                                       -0.0f,
                                       -0.5f,
                                       -std::numeric_limits<float>::infinity(),
                                       std::numeric_limits<float>::quiet_NaN(),
                                       0.25f,
                                       0.5f,
                                       1.0f,
                                       std::numeric_limits<float>::infinity()};
    u32 differing = 0u;
    for (const u32 flags : flagValues) {
        for (const u32 ext : extValues) {
            for (const float cutoff : cutoffs) {
                CAPTURE(flags);
                CAPTURE(ext);
                CAPTURE(cutoff);
                const bool base   = baseRule(flags, ext, cutoff);
                const bool masked = maskedRule(flags, ext, cutoff);
                const bool actual = shadowCasterTransmissive(flags, ext, cutoff);
                CHECK(actual == (base || masked));
                if (!masked) CHECK(actual == base);
                if (actual != base) ++differing;
            }
        }
    }
    // 5 flag values with the transmission bit x 2 valid groups x 4 cutoffs above zero (0.25, 0.5, 1, +inf; NaN is not > 0).
    CHECK(differing == 40u);
}

// ---- T3 ---------------------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene and synced into a store, as the engine does.
template <class Bench>
struct Rig {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    Bench bench;
    explicit Rig(const std::string& name) : bench(name) {
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
    }
    [[nodiscard]] std::vector<u32> validSlots() const {
        std::vector<u32> slots;
        const auto instances = store.instances();
        for (u32 i = 0; i < instances.size(); ++i)
            if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) slots.push_back(i);
        return slots;
    }
    // The scan of shadow_passes.cpp (fullCasterBounds): valid slots whose instance casts (flags & 2u) and whose mirror material satisfies the
    // rule (useBase: the typed base expression, the control).
    [[nodiscard]] u32 castScan(bool useBase) const {
        u32 n = 0;
        const auto instances = store.instances();
        const auto materials = store.materials();
        for (const u32 slot : validSlots()) {
            const GPUInstance& i = instances[slot];
            if ((i.flags & 2u) == 0u || i.materialIndex >= materials.size()) continue;
            const GPUMaterial& m = materials[i.materialIndex];
            const bool hit = useBase ? baseRule(m.flags, m.extensionIndex, m.alphaCutoff)
                                     : shadowCasterTransmissive(m.flags, m.extensionIndex, m.alphaCutoff);
            if (hit) ++n;
        }
        return n;
    }
    // The mirror materials with the transmission bit, a valid extension group and a cutoff of exactly `cutoff`.
    [[nodiscard]] u32 maskedMirrorMaterials(float cutoff) const {
        u32 n = 0;
        for (const GPUMaterial& m : store.materials())
            if ((m.flags & kTransmission) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID && m.alphaCutoff == cutoff) ++n;
        return n;
    }
    // Over every valid slot, casting or not (the receiver-own term reads the material of any visible receiver): the number of slots whose
    // material is transmissive (bit and valid group) with a cutoff above zero.
    [[nodiscard]] u32 maskedTransmissiveSlots() const {
        u32 n = 0;
        const auto instances = store.instances();
        const auto materials = store.materials();
        for (const u32 slot : validSlots()) {
            const u32 index = instances[slot].materialIndex;
            if (index >= materials.size()) continue;
            const GPUMaterial& m = materials[index];
            if ((m.flags & kTransmission) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID && m.alphaCutoff > 0.0f) ++n;
        }
        return n;
    }
    // Over every valid slot: the number whose predicate value differs from the typed base expression.
    [[nodiscard]] u32 differingSlots() const {
        u32 n = 0;
        const auto instances = store.instances();
        const auto materials = store.materials();
        for (const u32 slot : validSlots()) {
            const u32 index = instances[slot].materialIndex;
            if (index >= materials.size()) continue;
            const GPUMaterial& m = materials[index];
            if (shadowCasterTransmissive(m.flags, m.extensionIndex, m.alphaCutoff) != baseRule(m.flags, m.extensionIndex, m.alphaCutoff)) ++n;
        }
        return n;
    }
};

} // namespace

TEST_CASE("F16 44a: the defect through the real store, a masked glass pane is a transmittance caster") {
    Rig<TransmissiveShadowValidation> rig("transmissive-shadow-pane-sun");
    // Before any edit: the two thin panes and the glass slab (the opaque slab and the floor are opaque).
    CHECK(rig.castScan(false) == 3u);
    CHECK(rig.castScan(true) == 3u);

    rig.ecs.endFrame();
    const std::span<const EntityID> listed = std::as_const(rig.ecs).getArray<MaterialComponent>().entities();
    const std::vector<EntityID> entities(listed.begin(), listed.end());
    u32 edited = 0u;
    for (const EntityID e : entities) {
        const MaterialComponent& c = std::as_const(rig.ecs).getComponent<MaterialComponent>(e);
        if (c.extension != nullptr && c.extension->transmission.has_value()) {
            rig.ecs.getComponent<MaterialComponent>(e).alphaCutoff = 0.5f;
            ++edited;
        }
    }
    CHECK(edited == 3u);
    rig.store.sync(rig.ecs, rig.scene);
    REQUIRE(rig.maskedMirrorMaterials(0.5f) == 3u);

    // At the base the masked panes left the map (scan count 0: the defect); now they stay in it.
    CHECK(rig.castScan(false) == 3u);
    // Control, the defect's witness: the base expression sees none of them after the edit.
    CHECK(rig.castScan(true) == 0u);
}

// ---- T5 ---------------------------------------------------------------------------------------------------------------------------

namespace {

template <class Bench>
void expectIdentityClass(const std::span<const std::string_view>& names) {
    for (const std::string_view name : names) {
        CAPTURE(name);
        const Rig<Bench> rig{std::string(name)};
        CHECK(rig.maskedTransmissiveSlots() == 0u);
        CHECK(rig.differingSlots() == 0u);
        CHECK(rig.castScan(false) == rig.castScan(true));
    }
}

} // namespace

TEST_CASE("F16 44a: the F15 transmissive-shadow and glass-receiver rigs have no masked transmissive slot") {
    expectIdentityClass<TransmissiveShadowValidation>(TransmissiveShadowValidation::scenarios());
    expectIdentityClass<TransmissiveShadowValidation>(TransmissiveShadowValidation::indirectScenarios());
    expectIdentityClass<TransmissiveShadowValidation>(TransmissiveShadowValidation::blendedScenarios());
    expectIdentityClass<TransmissiveShadowValidation>(TransmissiveShadowValidation::openGhostScenarios()); // F16 closure (D12): the open-ghost pair
    expectIdentityClass<GlassReceiverValidation>(GlassReceiverValidation::scenarios());
}

// ---- T4 ---------------------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

using Args = std::vector<std::string>;

void append(Args& a, const Args& more) { a.insert(a.end(), more.begin(), more.end()); }

// Appends the extras; an option already present has its value replaced (a flag without a value is appended once).
void apply(Args& a, const Args& extra) {
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2u : 1u;
    }
}

// The csm capture command of the fixture (tools/f15_transport_check.py, arm csm, masked pane), typed in full without the binary.
Args csmCommand() {
    return {"--bench", "4", "--scene", "SCENE/scene.gltf", "--corpus-rig", "0,0", "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "on", "--shadows", "csm", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
            "custom", "--post", "--tonemap", "aces", "--upscaler", "native", "--resolution", "1024x768", "--warmup", "48", "--frames", "64",
            "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--capture", "OUT/engine.png", "--report",
            "OUT/report.json", "--capture-linear", "OUT/engine.pfm", "--capture-linear-frame", "63", "--capture-linear-accumulate", "16",
            "--capture-linear-signal", "hdr", "--shadow-map-size", "8192"};
}

Args rtCommand() {
    Args a = csmCommand();
    a.resize(a.size() - 2u); // without the trailing --shadow-map-size 8192
    apply(a, {"--shadows", "rt"});
    return a;
}

void expectAccepted(const Args& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

void expectRefused(const Args& command, const std::string& label, const std::string& fragment) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK_FALSE(ok);
    CHECK(error.find(fragment) != std::string::npos);
}

} // namespace

TEST_CASE("F16 44a: the launcher accepts every capture command of the CSM arms and refuses the declared ones") {
    expectAccepted(csmCommand(), "csm");
    expectAccepted(rtCommand(), "rt");
    const std::array<Args, 4> extras{Args{"--shadow-cache", "on"}, Args{"--force-family", "apple9"}, Args{"--debug-async-compute"},
                                     Args{"--debug-graph-transients"}};
    for (const Args& extra : extras) {
        Args command = csmCommand();
        append(command, extra);
        expectAccepted(command, extra.front());
    }
    Args legacy = csmCommand();
    apply(legacy, {"--rt", "off", "--lighting", "legacy"});
    expectAccepted(legacy, "csm-legacy");

    // Refusals: each differs from an accepted command by the named options only.
    Args restored = legacy;
    apply(restored, {"--lighting", "restir"});
    expectRefused(restored, "csm-legacy with restir", "RT sun, local visibility and GI require --rt on");
    Args cacheOnRt = rtCommand();
    append(cacheOnRt, {"--shadow-cache", "on"});
    expectRefused(cacheOnRt, "rt with the shadow cache", "--shadow-cache on requires --shadows csm");
}

// ---- T6 source scans --------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.replace(at, from.size(), to);
    return out;
}

std::string stripLineComments(const std::string& text) {
    std::string out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(start, end - start);
        const size_t comment = line.find("//");
        if (comment != std::string::npos) line.erase(comment);
        out += line;
        out += '\n';
        start = end + 1;
    }
    return out;
}

// From the first occurrence of `signature` to the next closing brace at column 0 (the whole function text); empty when absent.
std::string functionText(const std::string& text, const std::string& signature) {
    const size_t at = text.find(signature);
    if (at == std::string::npos) return {};
    const size_t close = text.find("\n}\n", at);
    if (close == std::string::npos) return {};
    return text.substr(at, close + 3 - at);
}

std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t") + 1 - a);
}

size_t lineCount(const std::string& text, const std::string& line) {
    size_t n = 0;
    for (const std::string& l : linesOf(text))
        if (l == line) ++n;
    return n;
}

// Removes the first line equal to `line` at or after `signature`.
std::string eraseLine(const std::string& text, const std::string& signature, const std::string& line) {
    const size_t sig = text.find(signature);
    REQUIRE(sig != std::string::npos);
    const std::string needle = "\n" + line + "\n";
    const size_t at = text.find(needle, sig);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.erase(at, needle.size() - 1u);
    return out;
}

// Inserts `line` as its own line right before (or after) the first line equal to `anchor` at or after `signature`.
std::string insertLine(const std::string& text, const std::string& signature, const std::string& anchor, const std::string& line, bool after) {
    const size_t sig = text.find(signature);
    REQUIRE(sig != std::string::npos);
    const std::string needle = "\n" + anchor + "\n";
    const size_t at = text.find(needle, sig);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.insert(after ? at + needle.size() : at + 1u, line + "\n");
    return out;
}

// The index of the single line equal to `line` in `lines`; `lines.size()` when it is absent or occurs more than once.
size_t singleIndexOf(const std::vector<std::string>& lines, const std::string& line) {
    size_t found = 0, index = lines.size();
    for (size_t k = 0; k < lines.size(); ++k)
        if (lines[k] == line) {
            ++found;
            index = k;
        }
    return found == 1u ? index : lines.size();
}

const char* const kCutOutLine = "    if(m.alphaCutoff>0 && shadowTransmitCutOut(m,materials,textures,extensions,in)) discard_fragment(); // 44A-BRANCH";
const char* const kCoverageLine =
    "    if(p.corruption!=SHADOW_CORRUPT_BLEND_DEPTH && shadowCasterCoverage(m.flags)) return shadowCoverageLn(m,materials,textures,extensions,in); // 18B-BRANCH";
const char* const kDerivativeLine = "    float3 n=cross(dfdx(in.world),dfdy(in.world));";
const char* const kNormalizeLine  = "    n*=rsqrt(len2);";
const char* const kCosineLine     = "    const float cosine=abs(dot(n,light));";

bool cutOutHolds(const std::string& raw) {
    if (countOf(raw, "// 44A-BRANCH") != 1u || countOf(raw, "44A-BRANCH") != 2u) return false;
    if (lineCount(raw, kCutOutLine) != 1u) return false;
    const std::string fn = functionText(raw, "fragment float4 shadow_transmit_fragment(");
    if (fn.empty()) return false;
    const std::vector<std::string> lines = linesOf(fn);
    const size_t marked = singleIndexOf(lines, kCutOutLine);
    const size_t derivative = singleIndexOf(lines, kDerivativeLine);
    const size_t cosine = singleIndexOf(lines, kCosineLine);
    const size_t coverage = singleIndexOf(lines, kCoverageLine);
    if (marked == lines.size() || derivative == lines.size() || cosine == lines.size() || coverage == lines.size()) return false;
    if (marked == 0u || lines[marked - 1u] != kNormalizeLine) return false;
    if (marked <= derivative || marked >= cosine) return false;
    if (coverage + 1u >= lines.size() || lines[coverage + 1u] != kDerivativeLine) return false;
    if (countOf(fn, "discard_fragment()") != 1u) return false;
    if (countOf(stripLineComments(raw), "shadowTransmitCutOut(") != 2u) return false;
    // The drift scan: the three alpha statements of the helper are those of the cut-out test of shadow_depth_fragment.
    const std::vector<std::string> helper = linesOf(functionText(raw, "static bool shadowTransmitCutOut("));
    const std::vector<std::string> depth = linesOf(functionText(raw, "fragment void shadow_depth_fragment("));
    if (helper.size() < 6u) return false;
    size_t cutoff = depth.size();
    for (size_t k = 0; k < depth.size(); ++k)
        if (depth[k] == "    if(m.alphaCutoff>0) {") {
            cutoff = k;
            break;
        }
    if (cutoff + 3u >= depth.size()) return false;
    for (size_t k = 0; k < 3u; ++k)
        if (trimmed(helper[2u + k]) != trimmed(depth[cutoff + 1u + k])) return false;
    return helper[5] == "    return alpha<m.alphaCutoff;";
}

bool mathRuleHolds(const std::string& text) {
    if (lineCount(text, "           extensionIndex != MATERIAL_EXTENSION_INVALID;") != 1u) return false;
    return text.find("!(alphaCutoff > 0.0f)") == std::string::npos && text.find("treats a masked one as an opaque-masked caster") == std::string::npos;
}

} // namespace

TEST_CASE("F16 44a: the transmit fragment carries the marked cut-out line in the prescribed place") {
    const std::string raw = readSource("shaders/shadows.metal");
    REQUIRE_FALSE(raw.empty());
    CHECK(cutOutHolds(raw));
    const std::string sig = "fragment float4 shadow_transmit_fragment(";
    // Canary: the marked line moved before the derivatives (a discard before dfdx / dfdy).
    CHECK_FALSE(cutOutHolds(insertLine(eraseLine(raw, sig, kCutOutLine), sig, kDerivativeLine, kCutOutLine, false)));
    // Canary: the marked line lost its marker.
    CHECK_FALSE(cutOutHolds(replaceOnce(raw, " // 44A-BRANCH", "")));
    // Canary: the helper's texture line reads level(1).
    {
        const size_t fn = raw.find("static bool shadowTransmitCutOut(");
        REQUIRE(fn != std::string::npos);
        const size_t level = raw.find("level(0)", fn);
        REQUIRE(level != std::string::npos);
        std::string drifted = raw;
        drifted.replace(level, 8u, "level(1)");
        CHECK_FALSE(cutOutHolds(drifted));
    }
    // Canary: the helper returns alpha<=cutoff.
    CHECK_FALSE(cutOutHolds(replaceOnce(raw, "    return alpha<m.alphaCutoff;", "    return alpha<=m.alphaCutoff;")));

    const std::string math = readSource("src/renderer/shadow_math.h");
    REQUIRE_FALSE(math.empty());
    CHECK(mathRuleHolds(math));
    CHECK_FALSE(mathRuleHolds(replaceOnce(math, "extensionIndex != MATERIAL_EXTENSION_INVALID;", "extensionIndex != MATERIAL_EXTENSION_INVALID && !(alphaCutoff > 0.0f);")));
}
