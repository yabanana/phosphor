// F16 ticket 42: the decal temporal probe, engine side.  Portable doctests (no GPU): the decal history key maths and its loop
// (renderer/decal_apply.h), the stale-table copy and the switch rules (renderer/decal_probe.h), the frame flag, the `decal-clip` rig and
// the source scans of the identity-by-construction edits.  Every literal is typed from the ticket or the brief, never produced by the
// code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_probe.h"
#include "renderer/gpu_types.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// Row A of the brief (C1): the free row of decal-clip's decal, field by field.
GPUDecal rowA() {
    GPUDecal d{};
    d.worldToDecal[0] = 1.0f;
    d.worldToDecal[5] = 1.0f;
    d.worldToDecal[10] = 1.0f;
    d.baseColor[0] = 0.9f;
    d.baseColor[1] = 0.1f;
    d.baseColor[2] = 0.1f;
    d.baseColor[3] = 1.0f;
    d.opacity = 1.0f;
    d.normalScale = 1.0f;
    d.roughness = 0.2f;
    d.occlusion = 1.0f;
    d.baseColorTex = 0xFFFFFFFFu;
    d.normalTex = 0xFFFFFFFFu;
    d.ormTex = 0xFFFFFFFFu;
    d.emissiveTex = 0xFFFFFFFFu;
    d.flags = 5u;
    d.instanceSlot = 0xFFFFFFFFu;
    return d;
}

// Row A with word `index` (0 ... 31, declaration order) XOR 1 (a float word: its bit pattern XOR 1).
GPUDecal withWordFlipped(const GPUDecal& row, u32 index) {
    std::array<u32, 32> words{};
    static_assert(sizeof(GPUDecal) == sizeof(words), "32 words");
    std::memcpy(words.data(), &row, sizeof(GPUDecal));
    words[index] ^= 1u;
    GPUDecal out{};
    std::memcpy(&out, words.data(), sizeof(GPUDecal));
    return out;
}

// A decal row with the identity box (decal space = world space, the box is [-0.5, 0.5]^3), one colour, flags 5 (colour | roughness).
GPUDecal identityRow(float r, float g, float b) {
    GPUDecal d{};
    d.worldToDecal[0] = 1.0f;
    d.worldToDecal[5] = 1.0f;
    d.worldToDecal[10] = 1.0f;
    d.baseColor[0] = r;
    d.baseColor[1] = g;
    d.baseColor[2] = b;
    d.baseColor[3] = 1.0f;
    d.roughness = 0.5f;
    d.opacity = 1.0f;
    d.flags = 5u;
    d.instanceSlot = 0xFFFFFFFFu;
    return d;
}

DecalMaskPair maskOf(u32 lo, u32 hi) {
    DecalMaskPair m;
    m.lo = lo;
    m.hi = hi;
    return m;
}

DecalVec3 pointAt(float x, float y, float z) {
    DecalVec3 p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

bool sameSurface(const DecalSurface& a, const DecalSurface& b) { return std::memcmp(&a, &b, sizeof(DecalSurface)) == 0; }

const DecalSurface kStageGrey{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};

} // namespace

// ---- C1: the key maths on literals ------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: the key maths, on literals") {
    CHECK(DECAL_KEY_BASIS == 2166136261u);
    CHECK(DECAL_KEY_PRIME == 16777619u);
    CHECK(decalKeyStep(DECAL_KEY_BASIS, 0u) == 0x050C5D1Fu);
    CHECK(decalKeyFinal(0u) == 0u);
    CHECK(decalKeyFinal(1u) == 0x514E28B7u);
    CHECK(decalKeyFinal(0x12345678u) == 0xE37CD1BCu);

    const GPUDecal a = rowA();
    CHECK(decalRowKey(a, 0u) == 0x56674E24u);
    CHECK(decalRowKey(a, 3u) == 0x360787C2u);

    GPUDecal attached = a;
    attached.flags = 261u; // 5 | DECAL_FLAG_ATTACHED
    attached.instanceSlot = 7u;
    CHECK(decalRowKey(attached, 0u) == 0x2A36961Cu);
    GPUDecal moved = attached;
    moved.worldToDecal[0] = 2.0f;
    CHECK(decalRowKey(moved, 0u) == 0x2A36961Cu);

    CHECK(decalKeyCombine(0u, 0x56674E24u) == 0x500BA7C7u);
    CHECK(decalKeyCombine(0x500BA7C7u, 0x360787C2u) == 0xC0058BAFu);
    CHECK(decalKeyCombine(decalKeyCombine(0u, 0x360787C2u), 0x56674E24u) == 0x98AF139Du);
    CHECK(decalMaterialRevision(5u, 0u) == 5u);
    CHECK(decalMaterialRevision(5u, 0x500BA7C7u) == 0x500BA7C2u);
}

TEST_CASE("F16 42: every word of a row changes its key (the matrix words of an attached row do not)") {
    const GPUDecal a = rowA();
    const u32 base = decalRowKey(a, 0u);
    for (u32 word = 0; word < 32u; ++word) {
        CAPTURE(word);
        CHECK(decalRowKey(withWordFlipped(a, word), 0u) != base);
    }
    GPUDecal attached = a;
    attached.flags = 261u;
    const u32 attachedBase = decalRowKey(attached, 0u);
    for (u32 word = 0; word < 32u; ++word) {
        CAPTURE(word);
        const u32 key = decalRowKey(withWordFlipped(attached, word), 0u);
        CHECK((key == attachedBase) == (word < 12u)); // the 12 matrix words are skipped, the 20 others count
    }
    std::vector<u32> keys;
    for (u32 i = 0; i < 64u; ++i) keys.push_back(decalRowKey(a, i));
    for (size_t i = 0; i < keys.size(); ++i)
        for (size_t j = i + 1; j < keys.size(); ++j) CHECK(keys[i] != keys[j]);
    const std::array<u32, 7> grid{0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x56674E24u, 0x360787C2u};
    for (const u32 k : grid)
        for (const u32 r : grid) CHECK((decalKeyCombine(k, r) & 1u) == 1u);
}

// ---- C2: the loop -----------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: decalApplyConstant folds the keys of the covering colour rows in visit order") {
    const GPUDecal row = identityRow(0.9f, 0.1f, 0.1f);
    const DecalMaskPair mask = maskOf(1u, 0u);
    const DecalVec3 inside = pointAt(0.0f, 0.0f, 0.0f);
    const DecalApplyResult keyed = decalApplyConstant(&row, 1u, mask, inside, kStageGrey, true);
    CHECK(keyed.applied == 1u);
    CHECK(keyed.key == decalKeyCombine(0u, decalRowKey(row, 0u)));
    CHECK(keyed.key != 0u);
    const DecalApplyResult plain = decalApplyConstant(&row, 1u, mask, inside, kStageGrey);
    CHECK(plain.key == 0u);
    CHECK(plain.applied == keyed.applied);
    CHECK(sameSurface(plain.surface, keyed.surface));

    GPUDecal clear = row;
    clear.opacity = 0.0f;
    const DecalApplyResult noOpacity = decalApplyConstant(&clear, 1u, mask, inside, kStageGrey, true);
    CHECK(noOpacity.applied == 1u);
    CHECK(noOpacity.key == 0u);
    GPUDecal transparent = row;
    transparent.baseColor[3] = 0.0f;
    const DecalApplyResult noAlpha = decalApplyConstant(&transparent, 1u, mask, inside, kStageGrey, true);
    CHECK(noAlpha.applied == 1u);
    CHECK(noAlpha.key == 0u);

    GPUDecal normalOnly = row;
    normalOnly.flags = DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_EMISSION;
    const DecalApplyResult skipped = decalApplyConstant(&normalOnly, 1u, mask, inside, kStageGrey, true);
    CHECK(skipped.applied == 0u);
    CHECK(skipped.key == 0u);

    const DecalApplyResult outside = decalApplyConstant(&row, 1u, mask, pointAt(2.0f, 0.0f, 0.0f), kStageGrey, true);
    CHECK(outside.key == 0u);

    std::array<GPUDecal, 6> rows{};
    rows[0] = identityRow(0.9f, 0.1f, 0.1f);
    rows[5] = identityRow(0.1f, 0.9f, 0.1f);
    const DecalMaskPair both = maskOf((1u << 0) | (1u << 5), 0u);
    const DecalApplyResult two = decalApplyConstant(rows.data(), 6u, both, inside, kStageGrey, true);
    CHECK(two.applied == 2u);
    CHECK(two.key == decalKeyCombine(decalKeyCombine(0u, decalRowKey(rows[0], 0u)), decalRowKey(rows[5], 5u)));
    std::array<GPUDecal, 6> swapped = rows;
    swapped[0] = rows[5];
    swapped[5] = rows[0];
    const DecalApplyResult other = decalApplyConstant(swapped.data(), 6u, both, inside, kStageGrey, true);
    CHECK(other.key != two.key);

    // A set bit at an index >= count adds nothing: bits 0 and 5, count 3 -> the row-0 key.
    const DecalApplyResult bounded = decalApplyConstant(rows.data(), 3u, both, inside, kStageGrey, true);
    CHECK(bounded.applied == 1u);
    CHECK(bounded.key == decalKeyCombine(0u, decalRowKey(rows[0], 0u)));
}

// ---- C3: the stale copy -----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: DecalStaleRows keeps the previous table in fixed storage") {
    DecalStaleRows stale;
    CHECK(stale.rows().empty());
    std::vector<GPUDecal> three(3, rowA());
    three[1].roughness = 0.5f;
    three[2].flags = 1u;
    const GPUDecal* const storage = stale.rows().data();
    stale.remember(three);
    REQUIRE(stale.rows().size() == 3);
    CHECK(std::memcmp(stale.rows().data(), three.data(), 3 * sizeof(GPUDecal)) == 0);
    const std::vector<GPUDecal> one(1, rowA());
    stale.remember(one);
    REQUIRE(stale.rows().size() == 1);
    CHECK(std::memcmp(stale.rows().data(), one.data(), sizeof(GPUDecal)) == 0);
    std::vector<GPUDecal> seventy(70, rowA());
    for (u32 i = 0; i < 70u; ++i) seventy[i].instanceSlot = i;
    stale.remember(seventy);
    REQUIRE(stale.rows().size() == 64);
    CHECK(std::memcmp(stale.rows().data(), seventy.data(), 64 * sizeof(GPUDecal)) == 0);
    stale.remember(std::span<const GPUDecal>{});
    CHECK(stale.rows().empty());
    stale.remember(three);
    stale.reset();
    CHECK(stale.rows().empty());
    stale.remember(one);
    CHECK(stale.rows().data() == storage); // fixed storage: no allocation per frame
}

// ---- C4: the switch -------------------------------------------------------------------------------------------------------------------

namespace {

// The frozen command of brief 42 (section "Frozen for brief 42b") with the scenario substituted.
std::vector<std::string> clipCommand(const std::string& scenario, const std::string& denoise, const std::string& seed,
                                     const std::vector<std::string>& extra) {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
                                  "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--reflections", "rt", "--ao", "rtao",
                                  "--lighting-denoise", denoise, "--atmosphere", "on", "--fog", "on", "--clouds", "on", "--post", "--upscaler", "native",
                                  "--resolution", "1280x720", "--frames", "240", "--warmup", "0", "--fixed-timestep", "--lighting-seed", seed, "--no-ui",
                                  "--no-vsync", "--no-gpu-timing", "--debug-lighting", "1", "--pipeline-sync", "--capture-linear-sequence", "out/linear",
                                  "--capture-linear-signal", "hdr", "--report", "out/report.json"};
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

std::vector<std::string> unlitTemporalCommand(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off",
            "--post", "--upscaler", "temporal", "--resolution", "1280x720", "--frames", "240", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1",
            "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--capture-linear-sequence", "out/linear", "--capture-linear-signal", "hdr",
            "--report", "out/report.json"};
}

LaunchOptions parsedOrFail(const std::vector<std::string>& command) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    INFO(error);
    REQUIRE(ok);
    return o;
}

// Whether `decalHistoryKeyDiagnostic(value, o)` throws an invalid_argument naming the variable and containing `text`.
bool refusedWith(const char* value, const LaunchOptions& o, const std::string& text) {
    try {
        (void)decalHistoryKeyDiagnostic(value, o);
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        return what.find("PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY") != std::string::npos && what.find(text) != std::string::npos;
    }
    return false;
}

} // namespace

TEST_CASE("F16 42: PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY is accepted where it acts and refused where it cannot") {
    const LaunchOptions ok = parsedOrFail(clipCommand("decal-appear", "custom", "1", {}));
    const LaunchOptions raw = parsedOrFail(clipCommand("decal-appear", "off", "1", {}));
    const LaunchOptions stale = parsedOrFail(clipCommand("decal-appear", "custom", "1", {"--debug-decals-corrupt", "stale"}));
    const LaunchOptions unlit = parsedOrFail(unlitTemporalCommand("decal-appear"));
    const LaunchOptions afterGuides = parsedOrFail(clipCommand("decal-appear", "custom", "1", {"--debug-decals-corrupt", "after-guides"}));

    CHECK_FALSE(decalHistoryKeyDiagnostic(nullptr, ok));
    CHECK_FALSE(decalHistoryKeyDiagnostic("", ok));
    CHECK_FALSE(decalHistoryKeyDiagnostic(nullptr, unlit));
    CHECK_FALSE(decalHistoryKeyDiagnostic("", afterGuides));
    CHECK(decalHistoryKeyDiagnostic("1", ok));
    CHECK(decalHistoryKeyDiagnostic("1", raw));
    CHECK(decalHistoryKeyDiagnostic("1", stale));

    CHECK(refusedWith("0", ok, "must be 1"));
    CHECK(refusedWith("yes", ok, "must be 1"));
    LaunchOptions flip = ok;
    flip.visibility = false;
    CHECK(refusedWith("1", flip, "decal module"));
    CHECK_FALSE(decalHistoryKeyDiagnostic("", flip));
    flip = ok;
    flip.decals = false;
    CHECK(refusedWith("1", flip, "decal module"));
    flip = ok;
    flip.tileResolve = true;
    CHECK(refusedWith("1", flip, "decal module"));
    flip = ok;
    flip.adaptiveShading = true;
    CHECK(refusedWith("1", flip, "decal module"));
    flip = ok;
    flip.graphScenario = 0u;
    CHECK(refusedWith("1", flip, "decal module"));
    CHECK(refusedWith("1", unlit, "direct-lighting module"));
    CHECK(refusedWith("1", afterGuides, "after-guides"));

    // Control: one predicate decides the direct-lighting rule; `ok` is accepted, each flip below makes it refused.
    CHECK(decalHistoryKeyDiagnostic("1", ok));
    LaunchOptions bare = ok;
    bare.lightingDenoise = LightingDenoiseMode::Off;
    bare.reflections = ReflectionMode::Off;
    bare.ao = AoMode::Off;
    bare.gi = GiMode::Off;
    bare.directLighting = DirectLightingMode::Legacy;
    bare.fog = false;
    CHECK(refusedWith("1", bare, "direct-lighting module"));
}

// ---- C5: the frame block ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: decalFrameBlock sets bit 1 for the history key") {
    DecalFrameInputs in;
    in.rowsAddress = 0x1000;
    in.masksAddress = 0x2000;
    in.count = 1;
    in.width = 1280;
    in.height = 720;
    in.viewProjection = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(decalFrameBlock(in).flags == 0u);
    in.historyKey = true;
    CHECK(decalFrameBlock(in).flags == 2u);
    in.corruptMask = true;
    CHECK(decalFrameBlock(in).flags == 3u);
    in.historyKey = false;
    CHECK(decalFrameBlock(in).flags == 1u);
    CHECK(DECAL_FRAME_FLAG_HISTORY_KEY == 2u);
}

// ---- C6 (red part): the bench names -----------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: the decal bench lists decal-clip last") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 27);
    CHECK(names[26] == "decal-clip");
    CHECK(DecalValidation::validScenario("decal-clip"));
    CHECK(isDecalBenchScenario("decal-clip"));
}
