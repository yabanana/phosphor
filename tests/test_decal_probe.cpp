// F16 ticket 42: the decal temporal probe, engine side.  Portable doctests (no GPU): the decal history key maths and its loop
// (renderer/decal_apply.h), the stale-table copy and the switch rules (renderer/decal_probe.h), the frame flag, the `decal-clip` rig and
// the source scans of the identity-by-construction edits.  Every literal is typed from the ticket or the brief, never produced by the
// code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "renderer/capture_slot_rules.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_probe.h"
#include "renderer/decal_scene.h"
#include "renderer/denoise_settings.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/reservoir.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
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
    std::array<u32, 64> keys{};
    for (u32 i = 0; i < 64u; ++i) keys[i] = decalRowKey(a, i);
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

TEST_CASE("F16 42: the decal bench lists decal-clip at position 26") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 38c / 39 / 41: 38c's two rigs, 39's seven and 41's eighteen follow decal-clip; 40's twelve follow
    CHECK(names[26] == "decal-clip");
    CHECK(DecalValidation::validScenario("decal-clip"));
    CHECK(isDecalBenchScenario("decal-clip"));
}

// ---- rigs, cameras and rays (local copies of the helpers of tests/test_decal_apply.cpp) ------------------------------------------

namespace {

// The engine's camera (Camera(radians(60), aspect, 0.05, 1000)), aimed as Engine::aimCamera.
void aim(Camera& camera, glm::vec3 position, glm::vec3 dir) {
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
}

std::array<float, 16> floatsOf(const glm::mat4& m) {
    std::array<float, 16> out{};
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) out[c * 4 + r] = m[static_cast<int>(c)][static_cast<int>(r)];
    return out;
}

// A bench set up on a CPU scene, its decal table extracted as the engine does.
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name, u32 toggleEvery = 0) : bench(name, toggleEvery) {
        bench.setup(ecs, scene, textures);
        resync();
    }
    [[nodiscard]] size_t decalComponents() const { return ecs.getArray<DecalComponent>().entities().size(); }
    void resync() {
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
    void update(int calls) {
        for (int i = 0; i < calls; ++i) {
            bench.update(1.0f / 60.0f, ecs);
            resync();
        }
    }
};

struct StandIn {
    std::array<DecalTileRect, DECAL_MAX> rects{};
    std::vector<u32>                     masks;
    u32                                  counter = 0;
};

struct View {
    std::array<float, 16> viewProjection{};
    glm::dmat4            inverseViewProjection{1.0};
    glm::dvec3            eye{0.0};
    float                 nearPlane = 0.0f;
    u32                   width = 0, height = 0;
};

View viewOf(const DecalValidation& bench, u32 width, u32 height) {
    const CameraSetup setup = bench.getDefaultCamera();
    Camera camera(glm::radians(60.0f), static_cast<float>(width) / static_cast<float>(height), 0.05f, 1000.0f);
    aim(camera, setup.position, glm::normalize(setup.target - setup.position));
    View v;
    v.viewProjection = floatsOf(camera.getProjection() * camera.getView());
    v.inverseViewProjection = glm::inverse(glm::dmat4(camera.getProjection() * camera.getView()));
    v.eye = glm::dvec3(camera.getPosition());
    v.nearPlane = camera.getNear();
    v.width = width;
    v.height = height;
    return v;
}

StandIn standIn(const std::vector<GPUDecal>& rows, const View& v) {
    StandIn s;
    s.masks.assign(decalMaskWords(v.width, v.height), 0u);
    decalMasksOnCpu(rows, v.viewProjection, v.width, v.height, false, s.rects, s.masks, s.counter);
    return s;
}

constexpr u32 kTilesX = 80; // 1280 / 16
constexpr u32 kTilesY = 45; // 720 / 16

struct Ray {
    glm::dvec3 origin, dir;
};

// The ray through the centre of pixel (x, y), double precision (the parameter t = 1 is the near plane, t > 1 lies beyond it).
Ray pixelRay(const View& v, u32 x, u32 y) {
    const double xNdc = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(v.width) - 1.0;
    const double yNdc = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(v.height);
    const glm::dvec4 q = v.inverseViewProjection * glm::dvec4(xNdc, yNdc, 1.0, 1.0);
    const glm::dvec3 world = glm::dvec3(q) / q.w;
    return {v.eye, world - v.eye};
}

// The stage planes: floor y = 0 (|x|, |z| <= 4) and wall z = -2 (|x| <= 4, 0 <= y <= 4).  plane 1 = floor, 2 = wall, 0 = none.
struct PlaneHit {
    u8         plane = 0;
    double     t = 0.0;
    glm::dvec3 point{0.0};
};

PlaneHit nearestPlane(const Ray& r) {
    PlaneHit best;
    if (r.dir.y != 0.0) {
        const double t = -r.origin.y / r.dir.y;
        const glm::dvec3 p = r.origin + t * r.dir;
        if (t > 1.0 && std::abs(p.x) <= 4.0 && std::abs(p.z) <= 4.0) {
            best.plane = 1;
            best.t = t;
            best.point = p;
        }
    }
    if (r.dir.z != 0.0) {
        const double t = (-2.0 - r.origin.z) / r.dir.z;
        const glm::dvec3 p = r.origin + t * r.dir;
        const bool onWall = t > 1.0 && std::abs(p.x) <= 4.0 && p.y >= 0.0 && p.y <= 4.0;
        if (onWall && (best.plane == 0 || t < best.t)) {
            best.plane = 2;
            best.t = t;
            best.point = p;
        }
    }
    return best;
}

// The analytic sphere of decal-clip: centre (-2.0, 0.5, -0.5), radius 0.5.  The nearest hit beyond the near plane.
bool hitSphere(const Ray& r, double& t) {
    const glm::dvec3 centre(-2.0, 0.5, -0.5);
    const double radius = 0.5;
    const glm::dvec3 oc = r.origin - centre;
    const double a = glm::dot(r.dir, r.dir);
    const double b = 2.0 * glm::dot(r.dir, oc);
    const double c = glm::dot(oc, oc) - radius * radius;
    const double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return false;
    t = (-b - std::sqrt(disc)) / (2.0 * a);
    return t > 1.0;
}

DecalVec3 floatPoint(const glm::dvec3& p) {
    DecalVec3 out;
    out.x = static_cast<float>(p.x);
    out.y = static_cast<float>(p.y);
    out.z = static_cast<float>(p.z);
    return out;
}

// What shadeSurface derives from a featureless material record without textures: factor x texel 1.0, clamp, saturate and
// mix(1, texel 1, occlusionStrength).
DecalSurface shaderBase(const GPUMaterial& m) {
    DecalSurface s;
    s.r = m.baseColor[0] * 1.0f;
    s.g = m.baseColor[1] * 1.0f;
    s.b = m.baseColor[2] * 1.0f;
    s.roughness = std::fmin(std::fmax(m.roughness * 1.0f, 0.04f), 1.0f);
    s.metallic = std::fmin(std::fmax(m.metallic * 1.0f, 0.0f), 1.0f);
    const float one = 1.0f, texel = 1.0f;
    s.occlusion = one + (texel - one) * m.occlusionStrength; // mix(1, texel, strength)
    return s;
}

GPUMaterial recordOf(const Rig& rig, const std::string& name) {
    const std::optional<u32> index = rig.scene.findMaterial(name);
    if (!index) throw std::logic_error("material not found in the rig: " + name);
    return rig.store.materials()[*index];
}

u32 validInstances(const SceneStore& store) {
    u32 n = 0;
    for (const GPUInstance& i : store.instances()) n += (i.flags & INSTANCE_FLAG_VALID) != 0u ? 1u : 0u;
    return n;
}

} // namespace

// ---- C6: the rig ------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: decal-clip declares the stage, the sphere, the point light and one scripted decal") {
    CHECK_NOTHROW((void)DecalValidation("decal-clip"));
    CHECK(DecalValidation::environmentRadiance("decal-clip") == 0.0f);
    const DecalScenarioSpec s = DecalValidation::spec("decal-clip");
    CHECK(s.stage);
    CHECK(s.sphere);
    CHECK(s.pointLight);
    CHECK(s.clipScript);
    CHECK_FALSE(s.sphereDecalParameters);
    CHECK_FALSE(s.sphereClearcoat);
    CHECK_FALSE(s.mirroredFloor);
    CHECK(s.sphereCentre == glm::vec3(-2.0f, 0.5f, -0.5f));
    CHECK(s.appearAtUpdate == 60);
    CHECK(s.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
    CHECK(s.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
    CHECK(s.environment == 0.0f);
    REQUIRE(s.decals.size() == 1);
    const DecalRigDecal& d = s.decals[0];
    CHECK(d.centre == glm::vec3(-1.0f, 0.0f, 0.6f));
    CHECK(d.size == glm::vec3(1.0f, 1.0f, 0.6f));
    const glm::quat expected = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    CHECK(d.rotation.w == expected.w);
    CHECK(d.rotation.x == expected.x);
    CHECK(d.rotation.y == expected.y);
    CHECK(d.rotation.z == expected.z);
    CHECK(d.component.baseColorFactor == glm::vec4(0.9f, 0.1f, 0.1f, 1.0f));
    CHECK(d.component.roughness == 0.2f);
    CHECK(d.component.metallic == 0.0f);
    CHECK(d.component.channels == 5u);
    CHECK(d.component.opacity == 1.0f);

    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 38c / 39 / 41: 38c's two rigs, 39's seven and 41's eighteen follow decal-clip; 40's twelve follow
    for (size_t i = 0; i < 26; ++i) {
        const std::string name(names[i]);
        CAPTURE(name);
        const DecalScenarioSpec other = DecalValidation::spec(name);
        CHECK_FALSE(other.clipScript);
        CHECK(other.sphereCentre == glm::vec3(0.0f, 1.2f, 0.0f));
    }
    CHECK(DecalValidation::clipCentreX(60) == -1.0f);
    CHECK(DecalValidation::clipCentreX(120) == 0.0f);
    CHECK(DecalValidation::ClipDestroyUpdate == 180);
}

TEST_CASE("F16 42: decal-clip through the real store: three instances, the sun and the point light") {
    Rig rig("decal-clip");
    CHECK(validInstances(rig.store) == 3u);
    u32 sphereInstances = 0;
    for (const GPUInstance& i : rig.store.instances()) {
        if ((i.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        if (i.modelMatrix[12] == -2.0f && i.modelMatrix[13] == 0.5f && i.modelMatrix[14] == -0.5f) ++sphereInstances;
    }
    CHECK(sphereInstances == 1u);
    std::vector<GPULight> lights;
    extractLights(rig.ecs, lights);
    u32 directional = 0, points = 0;
    for (const GPULight& l : lights) {
        directional += l.type == 0u ? 1u : 0u;
        points += l.type == 1u ? 1u : 0u;
        if (l.type == 0u) {
            const glm::vec3 expected = glm::normalize(glm::vec3(-0.4f, -1.0f, -0.3f));
            CHECK(std::abs(l.direction[0] - expected.x) <= 1e-6f);
            CHECK(std::abs(l.direction[1] - expected.y) <= 1e-6f);
            CHECK(std::abs(l.direction[2] - expected.z) <= 1e-6f);
            CHECK(l.intensity == 3.0f);
        } else {
            CHECK(l.position[0] == 1.5f);
            CHECK(l.position[1] == 2.0f);
            CHECK(l.position[2] == 1.0f);
            CHECK(l.intensity == 20.0f);
            CHECK(l.range == 10.0f);
        }
    }
    CHECK(directional == 1);
    CHECK(points == 1);
    CHECK(rig.store.featureUnion() == 0u);
    const GPUMaterial grey = recordOf(rig, "decal-sphere");
    CHECK(grey.baseColor[0] == 0.5f);
    CHECK(grey.baseColor[1] == 0.5f);
    CHECK(grey.baseColor[2] == 0.5f);
    CHECK(grey.baseColor[3] == 1.0f);
    CHECK(grey.roughness == 0.8f);
}

namespace {

// Whether `p` (world) is inside the box of `row`.
bool insideBox(const GPUDecal& row, float x, float y, float z) { return decalInside(decalLocal(row, pointAt(x, y, z))); }

// The box of the decal at centre x `cx`: inside and outside points typed as offsets from the centre (cx, 0, 0.6): x half extent 0.5, world z
// in [0.1, 1.1], world y in [-0.3, 0.3] (R_x(-90 deg) maps local y to world -z and local z to world y).
void checkClipBox(const GPUDecal& row, float cx) {
    CAPTURE(cx);
    CHECK(insideBox(row, cx, 0.0f, 0.6f));
    CHECK(insideBox(row, cx + 0.49f, 0.0f, 0.6f));
    CHECK(insideBox(row, cx - 0.49f, 0.0f, 0.6f));
    CHECK(insideBox(row, cx, 0.0f, 1.09f));
    CHECK(insideBox(row, cx, 0.0f, 0.11f));
    CHECK(insideBox(row, cx, 0.29f, 0.6f));
    CHECK_FALSE(insideBox(row, cx + 0.51f, 0.0f, 0.6f));
    CHECK_FALSE(insideBox(row, cx - 0.51f, 0.0f, 0.6f));
    CHECK_FALSE(insideBox(row, cx, 0.0f, 1.11f));
    CHECK_FALSE(insideBox(row, cx, 0.0f, 0.09f));
    CHECK_FALSE(insideBox(row, cx, 0.31f, 0.6f));
}

} // namespace

TEST_CASE("F16 42: the decal-clip script creates, moves and destroys the decal on frame-keyed updates") {
    Rig rig("decal-clip");
    CHECK(rig.table.rows.empty());
    rig.update(60);
    CHECK(rig.table.rows.empty());
    rig.update(1); // 61 updates: frame 60
    REQUIRE(rig.table.rows.size() == 1);
    const GPUDecal first = rig.table.rows[0];
    CHECK(first.flags == 5u);
    CHECK(first.baseColor[0] == 0.9f);
    CHECK(first.baseColor[1] == 0.1f);
    CHECK(first.baseColor[2] == 0.1f);
    CHECK(first.baseColor[3] == 1.0f);
    CHECK(first.roughness == 0.2f);
    CHECK(first.opacity == 1.0f);
    CHECK(first.instanceSlot == 0xFFFFFFFFu);
    checkClipBox(first, -1.0f);
    rig.update(1); // 62 updates: frame 61
    REQUIRE(rig.bench.decals().size() == 1);
    CHECK(rig.ecs.getComponent<TransformComponent>(rig.bench.decals()[0]).position.x == DecalValidation::clipCentreX(61));
    REQUIRE(rig.table.rows.size() == 1);
    checkClipBox(rig.table.rows[0], DecalValidation::clipCentreX(61));
    // Control: a point inside the box at frame 60 is outside the moved box (the motion is real).
    CHECK(insideBox(first, -1.0f - 0.49f, 0.0f, 0.6f));
    CHECK_FALSE(insideBox(rig.table.rows[0], -1.0f - 0.49f, 0.0f, 0.6f));
    rig.update(118); // 180 updates: frame 179
    REQUIRE(rig.table.rows.size() == 1);
    checkClipBox(rig.table.rows[0], DecalValidation::clipCentreX(179));
    rig.update(1); // 181 updates
    CHECK(rig.table.rows.empty());
    CHECK(rig.bench.decals().empty());
    rig.update(59); // 240 updates
    CHECK(rig.table.rows.empty());
}

// ---- C7: the key per pixel on the CPU ---------------------------------------------------------------------------------------------------

namespace {

constexpr u8 KindNone = 0;
constexpr u8 KindWall = 1;
constexpr u8 KindSphere = 2;
constexpr u8 KindFloorOutside = 3;
constexpr u8 KindFloorInside = 4;

struct ClipFrame {
    std::vector<u32> keys;        // the keyed key of each pixel (0 where nothing keyed)
    std::vector<u8>  solidInside; // non-band floor pixels inside the decal footprint
    GPUDecal         row{};
    u64              inside = 0, sphere = 0;
    u64              insideBad = 0, outsideBad = 0, otherBad = 0, plainBad = 0;
};

// A pixel is BAND when any of its 8 neighbours shows another class.
bool isBand(const std::vector<u8>& kind, const View& v, u32 x, u32 y) {
    const size_t index = static_cast<size_t>(y) * v.width + x;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = static_cast<int>(x) + dx, ny = static_cast<int>(y) + dy;
            if (nx < 0 || ny < 0 || nx >= static_cast<int>(v.width) || ny >= static_cast<int>(v.height)) continue;
            const size_t other = static_cast<size_t>(ny) * v.width + static_cast<size_t>(nx);
            if (kind[other] != kind[index]) return true;
        }
    }
    return false;
}

// `frame` is the frame index (the table of the rig is that of frame `frame`).
ClipFrame analyseClip(const Rig& rig, const View& v, u32 frame) {
    ClipFrame out;
    REQUIRE(rig.table.rows.size() == 1);
    out.row = rig.table.rows[0];
    const size_t count = static_cast<size_t>(v.width) * v.height;
    out.keys.assign(count, 0u);
    out.solidInside.assign(count, 0);
    std::vector<u8> kind(count, KindNone);
    std::vector<DecalVec3> points(count);
    const double cx = -1.0 + static_cast<double>(frame - 60u) / 60.0;
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            const Ray ray = pixelRay(v, x, y);
            double ts = 0.0;
            const bool onSphere = hitSphere(ray, ts);
            const PlaneHit plane = nearestPlane(ray);
            if (onSphere && (plane.plane == 0 || ts < plane.t)) {
                kind[index] = KindSphere;
                points[index] = floatPoint(ray.origin + ts * ray.dir);
            } else if (plane.plane == 2) {
                kind[index] = KindWall;
                points[index] = floatPoint(plane.point);
            } else if (plane.plane == 1) {
                const bool in = std::abs(plane.point.x - cx) <= 0.5 && plane.point.z >= 0.1 && plane.point.z <= 1.1;
                kind[index] = in ? KindFloorInside : KindFloorOutside;
                points[index] = floatPoint(plane.point);
            }
        }
    }
    const StandIn s = standIn(rig.table.rows, v);
    const DecalSurface base = shaderBase(recordOf(rig, "decal-stage"));
    const u32 rowCount = static_cast<u32>(rig.table.rows.size());
    const u32 expectedKey = decalKeyCombine(0u, decalRowKey(out.row, 0u));
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            if (kind[index] == KindNone) continue;
            const DecalMaskPair mask = decalMaskAt(s.masks.data(), kTilesX, kTilesY, x, y);
            const DecalApplyResult keyed = decalApplyConstant(rig.table.rows.data(), rowCount, mask, points[index], base, true);
            const DecalApplyResult plain = decalApplyConstant(rig.table.rows.data(), rowCount, mask, points[index], base);
            out.plainBad += (plain.key != 0u || plain.applied != keyed.applied || !sameSurface(plain.surface, keyed.surface)) ? 1u : 0u;
            out.keys[index] = keyed.key;
            if (kind[index] == KindSphere || kind[index] == KindWall) {
                out.sphere += kind[index] == KindSphere ? 1u : 0u;
                out.otherBad += (keyed.applied != 0u || keyed.key != 0u) ? 1u : 0u;
                continue;
            }
            if (isBand(kind, v, x, y)) continue;
            if (kind[index] == KindFloorOutside) {
                out.outsideBad += (keyed.applied != 0u || keyed.key != 0u) ? 1u : 0u;
                continue;
            }
            ++out.inside;
            out.solidInside[index] = 1;
            const bool colourOk = std::bit_cast<u32>(keyed.surface.r) == std::bit_cast<u32>(0.9f) &&
                                  std::bit_cast<u32>(keyed.surface.g) == std::bit_cast<u32>(0.1f) &&
                                  std::bit_cast<u32>(keyed.surface.b) == std::bit_cast<u32>(0.1f) &&
                                  std::bit_cast<u32>(keyed.surface.roughness) == std::bit_cast<u32>(0.2f);
            const bool restOk = std::bit_cast<u32>(keyed.surface.metallic) == std::bit_cast<u32>(base.metallic) &&
                                std::bit_cast<u32>(keyed.surface.occlusion) == std::bit_cast<u32>(base.occlusion);
            out.insideBad += (keyed.applied != 1u || keyed.key != expectedKey || keyed.key == 0u || !colourOk || !restOk) ? 1u : 0u;
        }
    }
    return out;
}

constexpr std::array<u32, 4> kClipFrames{60u, 61u, 120u, 179u};

// Frames 60, 61, 120 and 179 of decal-clip at 1280x720 with the engine camera (61, 62, 121 and 180 update calls), once.
const std::array<ClipFrame, 4>& clipFrames() {
    static const std::array<ClipFrame, 4> frames = [] {
        Rig rig("decal-clip");
        const View v = viewOf(rig.bench, 1280, 720);
        std::array<ClipFrame, 4> out;
        rig.update(61);
        out[0] = analyseClip(rig, v, kClipFrames[0]);
        rig.update(1);
        out[1] = analyseClip(rig, v, kClipFrames[1]);
        rig.update(59);
        out[2] = analyseClip(rig, v, kClipFrames[2]);
        rig.update(59);
        out[3] = analyseClip(rig, v, kClipFrames[3]);
        return out;
    }();
    return frames;
}

} // namespace

TEST_CASE("F16 42: the decal key per pixel of decal-clip on the CPU") {
    const std::array<ClipFrame, 4>& frames = clipFrames();
    for (size_t i = 0; i < frames.size(); ++i) {
        const ClipFrame& f = frames[i];
        CAPTURE(kClipFrames[i]);
        MESSAGE("decal-clip frame " << kClipFrames[i] << ": " << f.inside << " non-band inside pixels, " << f.sphere << " sphere pixels");
        CHECK(f.inside > 0);
        CHECK(f.sphere > 0);
        CHECK(f.insideBad == 0);
        CHECK(f.outsideBad == 0);
        CHECK(f.otherBad == 0);
        CHECK(f.plainBad == 0);
    }
    // Frames 60 -> 61: every pixel non-band inside at both has different keys (the full-footprint reset of a moving free decal).
    u64 common = 0, same = 0;
    for (size_t i = 0; i < frames[0].keys.size(); ++i) {
        if (frames[0].solidInside[i] == 0 || frames[1].solidInside[i] == 0) continue;
        ++common;
        same += frames[0].keys[i] == frames[1].keys[i] ? 1u : 0u;
    }
    MESSAGE("decal-clip frames 60 / 61: " << common << " non-band inside pixels at both");
    CHECK(common > 0);
    CHECK(same == 0);
    // Control: the key of a frame is not the key of its neighbour at a pixel inside both.
    CHECK(frames[0].keys != frames[1].keys);
}

// ---- C8: the history tests through the real CPU twins -----------------------------------------------------------------------------------

namespace {

GPUDISurface equalGeometry(u32 revision) {
    GPUDISurface s{};
    s.valid = 1;
    s.depth = 3.0f;
    s.geometricNormal[1] = 1.0f;
    s.shadingNormal[1] = 1.0f;
    s.viewDirection[1] = 1.0f;
    s.instanceSlot = 7;
    s.instanceGeneration = 3;
    s.roughness = 0.2f;
    s.materialRevision = revision;
    return s;
}

size_t firstInside(const ClipFrame& f) {
    for (size_t i = 0; i < f.solidInside.size(); ++i)
        if (f.solidInside[i] != 0) return i;
    return f.solidInside.size();
}

DenoiseHistory historyOf(const GPUDISurface& s, const GPUDenoiseParams& p) {
    const DenoiseHistory h = denoiseTemporal(s, glm::vec3(2.0f), {}, p, {}, {});
    REQUIRE(h.valid);
    return h;
}

constexpr float kDepthThreshold = 0.02f;
constexpr float kNormalThreshold = 0.9f;

} // namespace

TEST_CASE("F16 42: the history twins reject a moving or appearing decal only with the key") {
    const std::array<ClipFrame, 4>& frames = clipFrames();
    const size_t i60 = firstInside(frames[0]);
    const size_t i61 = firstInside(frames[1]);
    REQUIRE(i60 < frames[0].keys.size());
    REQUIRE(i61 < frames[1].keys.size());
    const u32 key60 = frames[0].keys[i60];
    const u32 key61 = frames[1].keys[i61];
    REQUIRE(key60 != 0u);
    REQUIRE(key61 != 0u);
    const GPUDenoiseParams p = denoiseParameters(DenoiseSettings{}, 4, 4, DENOISE_SIGNAL_DI, 1, 2, 3, false);

    // The B arm: the guide's word carries the key; frame 59 has no row (key 0).
    const GPUDISurface b59 = equalGeometry(decalMaterialRevision(2u, 0u));
    const GPUDISurface b60 = equalGeometry(decalMaterialRevision(2u, key60));
    const GPUDISurface b61 = equalGeometry(decalMaterialRevision(2u, key61));
    CHECK_FALSE(denoiseCompatible(b61, historyOf(b60, p), p)); // motion
    CHECK_FALSE(denoiseCompatible(b60, historyOf(b59, p), p)); // appearance
    CHECK_FALSE(di::compatible(b60, b61, kDepthThreshold, kNormalThreshold, true));
    CHECK_FALSE(di::compatible(b59, b60, kDepthThreshold, kNormalThreshold, true));
    // Control: the key acts on temporal reuse only.
    CHECK(di::compatible(b60, b61, kDepthThreshold, kNormalThreshold, false));
    CHECK(di::compatible(b59, b60, kDepthThreshold, kNormalThreshold, false));

    // The A arm: the word is the epoch; both tests accept (what outcome A keeps, the probe's subject).
    const GPUDISurface a59 = equalGeometry(decalMaterialRevision(2u, 0u));
    const GPUDISurface a60 = equalGeometry(decalMaterialRevision(2u, 0u));
    const GPUDISurface a61 = equalGeometry(decalMaterialRevision(2u, 0u));
    CHECK(denoiseCompatible(a61, historyOf(a60, p), p));
    CHECK(denoiseCompatible(a60, historyOf(a59, p), p));
    CHECK(di::compatible(a60, a61, kDepthThreshold, kNormalThreshold, true));
    CHECK(di::compatible(a59, a60, kDepthThreshold, kNormalThreshold, true));
}

TEST_CASE("F16 42: a static decal keeps its key across frames (decal-appear, frames 61 and 62)") {
    Rig rig("decal-appear");
    rig.update(62); // frame 61
    REQUIRE(rig.table.rows.size() == 3);
    const std::vector<GPUDecal> rows61 = rig.table.rows;
    rig.update(1); // frame 62
    REQUIRE(rig.table.rows.size() == 3);
    const std::vector<GPUDecal> rows62 = rig.table.rows;
    CHECK(std::memcmp(rows61.data(), rows62.data(), 3 * sizeof(GPUDecal)) == 0);
    const DecalVec3 d1 = pointAt(0.3f, 0.0f, 0.4f);
    const DecalMaskPair mask = maskOf(7u, 0u);
    const DecalApplyResult k61 = decalApplyConstant(rows61.data(), 3u, mask, d1, kStageGrey, true);
    const DecalApplyResult k62 = decalApplyConstant(rows62.data(), 3u, mask, d1, kStageGrey, true);
    CHECK(k61.key != 0u);
    CHECK(k62.key == k61.key);
    const GPUDenoiseParams p = denoiseParameters(DenoiseSettings{}, 4, 4, DENOISE_SIGNAL_DI, 1, 2, 3, false);
    const GPUDISurface s61 = equalGeometry(decalMaterialRevision(2u, k61.key));
    const GPUDISurface s62 = equalGeometry(decalMaterialRevision(2u, k62.key));
    CHECK(denoiseCompatible(s62, historyOf(s61, p), p));
    CHECK(di::compatible(s61, s62, kDepthThreshold, kNormalThreshold, true));
}

// ---- C9: the stale copy through the rig -------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: the stale table of decal-clip lags the current one by one frame") {
    Rig rig("decal-clip");
    DecalStaleRows stale;
    std::vector<std::vector<GPUDecal>> table, uploaded;
    for (int frame = 0; frame <= 180; ++frame) {
        rig.bench.update(1.0f / 60.0f, rig.ecs);
        stale.remember(rig.table.rows); // the table of the previous frame, before it is rebuilt (DecalPasses::sync)
        rig.resync();
        table.push_back(rig.table.rows);
        const std::span<const GPUDecal> rows = stale.rows();
        uploaded.emplace_back(rows.begin(), rows.end());
    }
    const auto same = [](const std::vector<GPUDecal>& a, const std::vector<GPUDecal>& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(GPUDecal)) == 0);
    };
    CHECK(table[60].size() == 1);
    CHECK(uploaded[60].empty());
    REQUIRE(uploaded[61].size() == 1);
    CHECK(same(uploaded[61], table[60]));
    CHECK_FALSE(same(uploaded[61], table[61])); // control: the stale row differs from the current one
    CHECK(same(uploaded[120], table[119]));
    CHECK(same(uploaded[179], table[178]));
    CHECK(table[180].empty()); // presence: no pass, the stale decal is not shown
    CHECK(same(uploaded[180], table[179]));
}

// ---- C10: the launcher accepts the frozen commands --------------------------------------------------------------------------------------

namespace {

void expectAccepted(std::vector<std::string> command, const std::string& label, u32 corrupt) {
    command.emplace_back("--offscreen");
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
    CHECK(o.materialScene == "decal-clip");
    CHECK(o.debugDecalsCorrupt == corrupt);
}

} // namespace

TEST_CASE("F16 42: the launcher accepts every frozen command of the decal clip") {
    const std::string clip = "decal-clip";
    expectAccepted(clipCommand(clip, "custom", "1", {}), "decal-custom", DECAL_CORRUPT_NONE);
    expectAccepted(clipCommand(clip, "off", "1", {}), "decal-raw", DECAL_CORRUPT_NONE);
    expectAccepted(clipCommand(clip, "custom", "1", {"--debug-decals-corrupt", "stale"}), "decal-stale", DECAL_CORRUPT_STALE);
    expectAccepted(clipCommand(clip, "custom", "1", {"--debug-decals-corrupt", "after-guides"}), "decal-after-guides", DECAL_CORRUPT_AFTER_GUIDES);
    for (const u32 k : {0u, 15u, 63u})
        expectAccepted(clipCommand(clip, "off", std::to_string(1000u + k), {"--reflection-samples", "8"}), "decal-control", DECAL_CORRUPT_NONE);
    expectAccepted(unlitTemporalCommand(clip), "decal-clip-unlit-temporal", DECAL_CORRUPT_NONE);

    // Control: 03's rule refuses stale with --decals off.
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs(clipCommand(clip, "custom", "1", {"--debug-decals-corrupt", "stale", "--decals", "off"}), o, error));
}

// ---- C11: source scans ------------------------------------------------------------------------------------------------------------------
// Each scanner runs on the file AND on canaries that it must flag.  The scanners keep preprocessor lines.  A body is the [open, close)
// range of RAW offsets found by brace-depth counting from the first `{` after a signature, skipping comments and string / char literals;
// host lines are matched on the body with comments and string-literal contents removed and spaces and tabs squashed on both sides.

namespace {

constexpr size_t kMissing = std::string::npos;

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// The index after the comment or literal that starts at `i`, or `i` when none starts there.
size_t skipNonCode(const std::string& s, size_t i) {
    const char c = s[i];
    const bool more = i + 1 < s.size();
    if (c == '/' && more && s[i + 1] == '/') {
        while (i < s.size() && s[i] != '\n') ++i;
        return i;
    }
    if (c == '/' && more && s[i + 1] == '*') {
        i += 2;
        while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) ++i;
        return std::min(i + 2, s.size());
    }
    if (c == '"' || c == '\'') {
        ++i;
        while (i < s.size() && s[i] != c) {
            if (s[i] == '\\') ++i;
            ++i;
        }
        return std::min(i + 1, s.size());
    }
    return i;
}

struct Range {
    size_t begin = 0, end = 0;
    bool   found = false;
};

// [first `{` after the first occurrence of `signature`, its matching `}`] by brace-depth counting.
Range bodyOf(const std::string& text, std::string_view signature) {
    Range r;
    const size_t sig = text.find(signature);
    if (sig == std::string::npos) return r;
    int depth = 0;
    size_t open = 0;
    size_t i = sig + signature.size();
    while (i < text.size()) {
        const size_t next = skipNonCode(text, i);
        if (next != i) {
            i = next;
            continue;
        }
        if (text[i] == '{') {
            if (depth == 0) open = i;
            ++depth;
        } else if (text[i] == '}' && depth > 0) {
            --depth;
            if (depth == 0) {
                r.begin = open;
                r.end = i + 1;
                r.found = true;
                return r;
            }
        }
        ++i;
    }
    return r;
}

std::string squashed(std::string_view s) {
    std::string out;
    for (const char c : s)
        if (c != ' ' && c != '\t' && c != '\r') out += c;
    return out;
}

// The lines of the body with comments and string-literal contents removed, spaces and tabs squashed, empty lines dropped.
std::vector<std::string> hostLines(const std::string& text, const Range& r) {
    std::vector<std::string> lines;
    if (!r.found) return lines;
    const std::string body = text.substr(r.begin, r.end - r.begin);
    std::string line;
    const auto flush = [&] {
        if (!line.empty()) lines.push_back(line);
        line.clear();
    };
    size_t i = 0;
    while (i < body.size()) {
        const char c = body[i];
        if (c == '\n') {
            flush();
            ++i;
            continue;
        }
        const size_t next = skipNonCode(body, i);
        if (next != i) {
            if (c == '"' || c == '\'') {
                line += c;
                line += c; // the contents are dropped
            } else {
                for (size_t k = i; k < next; ++k)
                    if (body[k] == '\n') flush();
            }
            i = next;
            continue;
        }
        if (c != ' ' && c != '\t' && c != '\r') line += c;
        ++i;
    }
    flush();
    return lines;
}

size_t countLine(const std::vector<std::string>& lines, std::string_view expected) {
    return static_cast<size_t>(std::count(lines.begin(), lines.end(), squashed(expected)));
}

size_t firstLine(const std::vector<std::string>& lines, std::string_view expected) {
    const auto it = std::find(lines.begin(), lines.end(), squashed(expected));
    return it == lines.end() ? kMissing : static_cast<size_t>(it - lines.begin());
}

size_t firstPrefix(const std::vector<std::string>& lines, std::string_view prefix) {
    const std::string wanted = squashed(prefix);
    for (size_t i = 0; i < lines.size(); ++i)
        if (lines[i].rfind(wanted, 0) == 0) return i;
    return kMissing;
}

bool anyLineContains(const std::vector<std::string>& lines, std::string_view part) {
    return std::any_of(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(squashed(part)) != std::string::npos; });
}

// The text with the first `from` replaced by `to`.
std::string replaced(const std::string& text, std::string_view from, std::string_view to) {
    std::string out = text;
    const size_t at = out.find(from);
    REQUIRE(at != std::string::npos);
    out.replace(at, from.size(), to);
    return out;
}

// (d) decal_passes.cpp.  `withKey`: the step-5 line `in.historyKey = config_.historyKey;` is required.
std::vector<std::string> passesProblems(const std::string& text, bool withKey) {
    std::vector<std::string> problems;
    const std::vector<std::string> load = hostLines(text, bodyOf(text, "void DecalPasses::loadScene("));
    const size_t reset = firstLine(load, "stale_.reset();");
    const size_t loadExtract = firstPrefix(load, "extractDecals(");
    if (countLine(load, "stale_.reset();") != 1 || loadExtract == kMissing || reset > loadExtract) problems.emplace_back("loadScene: reset before extract");
    const size_t excess = firstLine(load, "table_.dropped = 0;");
    if (excess == kMissing || excess > loadExtract) problems.emplace_back("loadScene: excess count restarted before extract");

    const std::vector<std::string> sync = hostLines(text, bodyOf(text, "void DecalPasses::sync("));
    const std::string remember = "if (config_.stale) stale_.remember(table_.rows);";
    const size_t at = firstLine(sync, remember);
    const size_t extract = firstLine(sync, "extractDecals(ecs, store, table_);");
    if (countLine(sync, remember) != 1) problems.emplace_back("sync: remember count");
    if (at == kMissing || extract == kMissing || at > extract) problems.emplace_back("sync: remember before extract");

    const std::vector<std::string> prepare = hostLines(text, bodyOf(text, "void DecalPasses::prepareFrame("));
    if (countLine(prepare, "const std::span<const GPUDecal> rows = uploadedRows();") != 1) problems.emplace_back("prepareFrame: rows");
    if (countLine(prepare, "in.count = static_cast<u32>(rows.size());") != 1) problems.emplace_back("prepareFrame: count");
    if (anyLineContains(prepare, "table_.rows.data()")) problems.emplace_back("prepareFrame: table_.rows.data()");
    if (withKey && countLine(prepare, "in.historyKey = config_.historyKey;") != 1) problems.emplace_back("prepareFrame: historyKey");

    const std::vector<std::string> check = hostLines(text, bodyOf(text, "DecalCheckResult DecalPasses::check("));
    if (countLine(check, "in.rows = uploadedRows();") != 1) problems.emplace_back("check: rows");
    return problems;
}

// (e) engine_f16_decals.cpp.
std::vector<std::string> laneProblems(const std::string& text, bool withKey) {
    std::vector<std::string> problems;
    const std::vector<std::string> lines = hostLines(text, bodyOf(text, "void Engine::initF16Decals("));
    const size_t stale = firstLine(lines, "config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;");
    const size_t make = firstLine(lines, "decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);");
    if (stale == kMissing || make == kMissing || stale > make) problems.emplace_back("stale before make_unique");
    if (withKey) {
        const size_t key = firstLine(lines, "const bool historyKey = decalHistoryKeyDiagnostic(std::getenv(kDecalHistoryKeyDiagnostic), options_);");
        const size_t early = firstPrefix(lines, "if (!visibility_ ||");
        const size_t config = firstLine(lines, "config.historyKey = historyKey;");
        if (key == kMissing || early == kMissing || key > early) problems.emplace_back("historyKey statement before the early return");
        if (config == kMissing || make == kMissing || config > make) problems.emplace_back("config.historyKey before make_unique");
    }
    return problems;
}

// The text of the pieces, joined (no operator+ chains: performance-inefficient-string-concatenation).
std::string cat(std::initializer_list<std::string_view> parts) {
    std::string out;
    for (const std::string_view part : parts) out.append(part);
    return out;
}

std::string passesGood() {
    return "void DecalPasses::loadScene(const ECS& ecs) {\n    stale_.reset();\n    state_.reset();\n    table_.dropped = 0;\n    extractDecals(ecs, store, table_);\n}\n"
    "void DecalPasses::sync(const ECS& ecs) {\n    if (config_.stale) stale_.remember(table_.rows); // c\n    extractDecals(ecs, store, table_);\n}\n"
    "void DecalPasses::prepareFrame(u32 slot) {\n    if (a) {\n        b = 1;\n    }\n    const std::span<const GPUDecal> rows = uploadedRows();\n"
    "    in.count        = static_cast<u32>(rows.size());\n    in.historyKey   = config_.historyKey; // c\n}\n"
    "DecalCheckResult DecalPasses::check(u32 slot) {\n    in.rows           = uploadedRows(); // c\n}\n";
}

std::string laneGood() {
    return "void Engine::initF16Decals() {\n    const bool historyKey = decalHistoryKeyDiagnostic(std::getenv(kDecalHistoryKeyDiagnostic), options_); // c\n"
    "    if (!visibility_ || scenario_) return;\n    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n"
    "    config.historyKey = historyKey;\n    decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);\n}\n";
}

} // namespace

TEST_CASE("F16 42: the scanner finds a body by brace depth, skipping comments and literals") {
    const std::string text = "void f(int a) {\n  if (a) { b(); }\n  // } not the end\n  const char* s = \"}\"; /* } */\n  c();\n}\nvoid g() { d(); }\n";
    const std::vector<std::string> lines = hostLines(text, bodyOf(text, "void f("));
    CHECK(countLine(lines, "c();") == 1);
    CHECK(countLine(lines, "d();") == 0);
    CHECK(countLine(lines, "if (a) { b(); }") == 1);
    CHECK(anyLineContains(lines, "constchar*s=\"\";"));
    CHECK_FALSE(bodyOf(text, "void h(").found);
}

TEST_CASE("F16 42: decal_passes.cpp keeps the stale copy before the rebuild and uploads the chosen rows (C11 d)") {
    const std::string kPassesGood = passesGood();
    CHECK(passesProblems(kPassesGood, true).empty());
    const std::vector<std::string> real = passesProblems(readSource("src/platform/metal/decal_passes.cpp"), true);
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    // Canaries.
    const std::string lateRemember = replaced(replaced(kPassesGood, "    if (config_.stale) stale_.remember(table_.rows); // c\n", ""), "    extractDecals(ecs, store, table_);\n}\nvoid DecalPasses::prepareFrame",
                                              "    extractDecals(ecs, store, table_);\n    if (config_.stale) stale_.remember(table_.rows);\n}\nvoid DecalPasses::prepareFrame");
    CHECK_FALSE(passesProblems(lateRemember, true).empty());
    const std::string tableData = replaced(kPassesGood, "        b = 1;\n", "        std::memcpy(s, table_.rows.data(), n);\n");
    CHECK_FALSE(passesProblems(tableData, true).empty());
    const std::string inString = replaced(kPassesGood, "    if (config_.stale) stale_.remember(table_.rows); // c\n", "    log(\"if (config_.stale) stale_.remember(table_.rows);\");\n");
    CHECK_FALSE(passesProblems(inString, true).empty());
    const std::string noReset = replaced(kPassesGood, "    stale_.reset();\n", "");
    CHECK_FALSE(passesProblems(noReset, true).empty());
    const std::string keptExcess = replaced(kPassesGood, "    table_.dropped = 0;\n", "");
    CHECK_FALSE(passesProblems(keptExcess, true).empty());
    const std::string noKey = replaced(kPassesGood, "    in.historyKey   = config_.historyKey; // c\n", "");
    CHECK_FALSE(passesProblems(noKey, true).empty());
    CHECK(passesProblems(noKey, false).empty());
}

TEST_CASE("F16 42: engine_f16_decals.cpp sets the stale flag before the pass is built (C11 e)") {
    const std::string kLaneGood = laneGood();
    CHECK(laneProblems(kLaneGood, true).empty());
    const std::vector<std::string> real = laneProblems(readSource("src/app/engine_f16_decals.cpp"), true);
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    // Canary: the historyKey statement after the early return.
    const std::string statement = "    const bool historyKey = decalHistoryKeyDiagnostic(std::getenv(kDecalHistoryKeyDiagnostic), options_); // c\n";
    const std::string late = replaced(replaced(kLaneGood, statement, ""), "    config.stale", cat({"    if (!visibility_ || scenario_) return;\n", statement, "    config.stale"}));
    CHECK_FALSE(laneProblems(late, true).empty());
    const std::string lateStale = replaced(replaced(kLaneGood, "    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n", ""),
                                           "config);\n}\n", "config);\n    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n}\n");
    CHECK_FALSE(laneProblems(lateStale, true).empty());
}

// ---- C11 (a)-(c): the shader edits ------------------------------------------------------------------------------------------------------

namespace {

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else {
            line += c;
        }
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

std::string trimRight(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}

std::string trimLeft(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : s.substr(first);
}

bool startsWith(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// A whole-word occurrence count.
size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

size_t countOf(const std::string& text, std::string_view part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed.
std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    size_t i = 0;
    while (i < text.size()) {
        const size_t next = skipNonCode(text, i);
        if (next == i) {
            stripped += text[i];
            ++i;
        } else if (text[i] == '"' || text[i] == '\'') {
            stripped.append(text, i, next - i); // literals stay
            i = next;
        } else {
            stripped += ' ';
            i = next;
        }
    }
    std::vector<std::string> out;
    for (const std::string& line : splitLines(stripped)) {
        const std::string t = trimRight(trimLeft(line));
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

// A block runs from an `#ifdef PHOSPHOR_DECAL_MODULE` line to its `#endif` (an `#else` inside belongs to it, a nested #if is counted).
struct DecalBlocks {
    std::vector<std::string> blocks;  // the lines of each block joined by '\n'
    std::vector<std::string> outside; // every line outside the blocks
    bool                     balanced = true;
};

DecalBlocks scanDecalBlocks(const std::string& text) {
    DecalBlocks out;
    std::string current;
    int depth = 0;
    bool inside = false;
    for (const std::string& raw : splitLines(text)) {
        const std::string line = trimRight(raw);
        const std::string t = trimLeft(line);
        if (!inside) {
            if (startsWith(t, "#ifdef PHOSPHOR_DECAL_MODULE")) {
                inside = true;
                depth = 1;
                current = line;
            } else {
                out.outside.push_back(line);
            }
            continue;
        }
        current += '\n';
        current += line;
        if (startsWith(t, "#if")) {
            ++depth;
        } else if (startsWith(t, "#endif")) {
            --depth;
            if (depth == 0) {
                out.blocks.push_back(current);
                inside = false;
            }
        }
    }
    out.balanced = !inside;
    return out;
}

// The code lines (comments removed, preprocessor lines kept) outside every block.
std::vector<std::string> outsideCode(const DecalBlocks& scan) {
    std::string joined;
    for (const std::string& line : scan.outside) {
        joined += line;
        joined += '\n';
    }
    return codeLines(joined);
}

bool outsideNames(const DecalBlocks& scan, const std::vector<std::string>& words) {
    for (const std::string& line : outsideCode(scan))
        for (const std::string& word : words)
            if (wordCount(line, word) != 0) return true;
    return false;
}

size_t blockCount(const DecalBlocks& scan, std::string_view text) {
    return static_cast<size_t>(std::count_if(scan.blocks.begin(), scan.blocks.end(), [&](const std::string& block) { return std::string_view(block) == text; }));
}

// The base guide line of visibility_resolve.metal, the full line.
constexpr std::string_view kBaseGuideLine =
    "    guide.materialRevision=di.historyEpoch;guide.instanceSlot=candidate.slot;guide.instanceGeneration=instance.generation;"
    "guide.valid=1;guide.pad[0]=as_type<uint>(value.occlusion);";
// Item 7 (c)'s block, exactly.
constexpr std::string_view kGuideBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 42: the guide's material revision carries the decal key (decal module only)\n"
    "    guide.materialRevision=decalMaterialRevision(di.historyEpoch,value.decalKey);guide.instanceSlot=candidate.slot;"
    "guide.instanceGeneration=instance.generation;guide.valid=1;guide.pad[0]=as_type<uint>(value.occlusion);\n"
    "#else\n"
    "    guide.materialRevision=di.historyEpoch;guide.instanceSlot=candidate.slot;guide.instanceGeneration=instance.generation;"
    "guide.valid=1;guide.pad[0]=as_type<uint>(value.occlusion);\n"
    "#endif";
// Item 7 (a)'s block and item 7 (b)'s block, exactly.
constexpr std::string_view kMemberBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 42: the decal history key of the pixel (decal module only; 0 without a keyed row)\n"
    "    uint decalKey = 0u;\n"
    "#endif";
constexpr std::string_view kCallBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: constant decals change the base parameters (decal module only)\n"
    "    DecalShade decalShade = decalNoShade(); // F16 ticket 40: the decals' normal gradient and emission sums (zero without such a row)\n"
    "    if (kDecals != 0u && in.instanceSlot != ~0u) out.decalKey = applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);\n"
    "#endif";

bool offsetInBody(const std::string& text, const Range& body, std::string_view part) {
    const size_t at = text.find(part);
    return body.found && at != std::string::npos && at > body.begin && at < body.end;
}

// (a) a visibility_resolve.metal text; empty = fine.
std::vector<std::string> guideProblems(const std::string& text) {
    std::vector<std::string> found;
    const DecalBlocks scan = scanDecalBlocks(text);
    if (!scan.balanced) found.emplace_back("a block has no #endif");
    if (blockCount(scan, kGuideBlock) != 1) found.emplace_back("the guide block is not found exactly once");
    const std::vector<std::string> lines = splitLines(std::string(kGuideBlock));
    if (lines.size() != 5 || trimRight(lines[3]) != kBaseGuideLine) found.emplace_back("the #else line is not the base line");
    if (countOf(text, kBaseGuideLine) != 1) found.emplace_back("the base line does not occur exactly once");
    if (!offsetInBody(text, bodyOf(text, "kernel void material_lighting_guides("), kGuideBlock)) found.emplace_back("the block is outside material_lighting_guides");
    if (outsideNames(scan, {"decalKey", "decalMaterialRevision"})) found.emplace_back("a key name outside the blocks");
    return found;
}

// (b) a material_shading.h text.
std::vector<std::string> shadingKeyProblems(const std::string& text) {
    std::vector<std::string> found;
    const DecalBlocks scan = scanDecalBlocks(text);
    if (!scan.balanced) found.emplace_back("a block has no #endif");
    if (countOf(text, kMemberBlock) != 1 || blockCount(scan, kMemberBlock) != 1) found.emplace_back("the member block is not found exactly once");
    if (!offsetInBody(text, bodyOf(text, "struct ShadingResult"), kMemberBlock)) found.emplace_back("the member block is outside struct ShadingResult");
    if (blockCount(scan, kCallBlock) != 1) found.emplace_back("block 3 is not item 7 (b)'s statement");
    if (outsideNames(scan, {"decalKey"})) found.emplace_back("decalKey outside the blocks");
    return found;
}

// (c) a decal_hook.h text.
std::vector<std::string> hookKeyProblems(const std::string& text) {
    std::vector<std::string> found;
    if (countOf(text, "static uint applyDecalParameters(") != 1) found.emplace_back("the signature");
    const std::vector<std::string> body = hostLines(text, bodyOf(text, "static uint applyDecalParameters("));
    if (countLine(body, "return r.key;") != 1) found.emplace_back("return r.key;");
    // A bare `return;` on a line of its own or as the body of an `if (...)` on one line (squashed: `...)return;`).
    const size_t bare = static_cast<size_t>(std::count_if(body.begin(), body.end(), [](const std::string& l) {
        return l == "return;" || (l.size() > 8 && l.compare(l.size() - 8, 8, ")return;") == 0);
    }));
    if (bare != 0) found.emplace_back("a bare return;");
    const std::string call = squashed("decalApply(f.decals, f.count, mask, p, s, keyed, g, f.mipScale, fetch)");
    const size_t calls = static_cast<size_t>(std::count_if(body.begin(), body.end(), [&](const std::string& l) { return l.find(call) != std::string::npos; }));
    if (calls != 1) found.emplace_back("the keyed call");
    const std::string flag = "DECAL_FRAME_FLAG_HISTORY_KEY";
    const size_t flags = static_cast<size_t>(std::count_if(body.begin(), body.end(), [&](const std::string& l) { return l.find(flag) != std::string::npos; }));
    if (flags != 1) found.emplace_back("the frame flag");
    return found;
}

std::string guideFile(std::string_view block, std::string_view other) {
    return cat({"kernel void material_lighting_guides(constant int& a [[buffer(0)]]) {\n    int x = 0;\n", block, "\n    output[index] = guide;\n}\n",
                "kernel void other(int b) {\n", other, "\n}\n"});
}

} // namespace

TEST_CASE("F16 42: visibility_resolve.metal has the guide block, and the base line stays once (C11 a)") {
    const std::vector<std::string> real = guideProblems(readSource("shaders/visibility_resolve.metal"));
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    CHECK(guideProblems(guideFile(kGuideBlock, "")).empty());
    // Canaries.
    const std::string epochXor = replaced(std::string(kGuideBlock), "#else\n    guide.materialRevision=di.historyEpoch;", "#else\n    guide.materialRevision=di.historyEpoch^1u;");
    CHECK_FALSE(guideProblems(guideFile(epochXor, "")).empty());
    const std::string keyedOutside = "    guide.materialRevision=decalMaterialRevision(di.historyEpoch,value.decalKey);guide.instanceSlot=candidate.slot;";
    CHECK_FALSE(guideProblems(guideFile(keyedOutside, "")).empty());
    const std::string unterminated = replaced(std::string(kGuideBlock), "\n#endif", "");
    CHECK_FALSE(guideProblems(guideFile(unterminated, "")).empty());
    CHECK_FALSE(guideProblems(guideFile(kGuideBlock, kBaseGuideLine)).empty()); // the base line duplicated after the block
    CHECK_FALSE(guideProblems(guideFile("", kGuideBlock)).empty());            // the block moved into another function body
}

TEST_CASE("F16 42: material_shading.h has the ShadingResult member block and block 3's statement (C11 b)") {
    const std::vector<std::string> real = shadingKeyProblems(readSource("shaders/material_shading.h"));
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    const std::string good = cat({"struct ShadingResult {\n    float a;\n", kMemberBlock, "\n};\nvoid f() {\n", kCallBlock, "\n}\n"});
    CHECK(shadingKeyProblems(good).empty());
    // Canaries: a nested struct before the block is still found; the block after the struct's `};`; the member without its #ifdef.
    const std::string nested = cat({"struct ShadingResult {\n    struct Inner { uint x; };\n    Inner i;\n", kMemberBlock, "\n};\nvoid f() {\n", kCallBlock, "\n}\n"});
    CHECK(shadingKeyProblems(nested).empty());
    const std::string after = cat({"struct ShadingResult {\n    float a;\n};\n", kMemberBlock, "\nvoid f() {\n", kCallBlock, "\n}\n"});
    CHECK_FALSE(shadingKeyProblems(after).empty());
    const std::string bare = cat({"struct ShadingResult {\n    float a;\n    uint decalKey = 0u;\n};\nvoid f() {\n", kCallBlock, "\n}\n"});
    CHECK_FALSE(shadingKeyProblems(bare).empty());
}

TEST_CASE("F16 42: decal_hook.h returns the key through the keyed call (C11 c)") {
    const std::vector<std::string> real = hookKeyProblems(readSource("shaders/decal_hook.h"));
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    const std::string good = "static uint applyDecalParameters(int a) {\n    if (a) return 0u;\n    const bool keyed = (f.flags & DECAL_FRAME_FLAG_HISTORY_KEY) != 0u;\n"
                             "    const DecalApplyResult r = decalApply(f.decals, f.count, mask, p, s, keyed, g, f.mipScale, fetch);\n    return r.key;\n}\n";
    CHECK(hookKeyProblems(good).empty());
    CHECK_FALSE(hookKeyProblems(replaced(good, "return 0u;", "return;")).empty());
    CHECK_FALSE(hookKeyProblems(replaced(good, "s, keyed, g,", "s, g,")).empty());
}

// F16 closure (rule O7): the benches that create their decals after setup take the decal module's buffers at scene load (the engine reads
// TestBench::createsDecalsLate in loadF16Decals); every other rig keeps the activation at its first row.  The flag is checked against what
// the rig really does: it holds exactly when the rig has no DecalComponent after setup and gets one by updating.
TEST_CASE("F16 closure O7: createsDecalsLate holds exactly for the rigs that have no decal after setup and create one later") {
    int late = 0, immediate = 0;
    for (const std::string_view name : DecalValidation::scenarios()) {
        const std::string scenario(name);
        if (scenario == "decal-toggle") continue; // its period decides, below
        Rig rig(scenario);
        const bool noneAfterSetup = rig.decalComponents() == 0;
        CHECK_MESSAGE(rig.bench.createsDecalsLate() == noneAfterSetup, scenario);
        if (noneAfterSetup) {
            ++late;
            rig.update(DecalValidation::AppearUpdate + 1);
            CHECK_MESSAGE(rig.decalComponents() > 0, scenario << ": a late rig creates its decals by the update " << DecalValidation::AppearUpdate);
        } else {
            ++immediate;
        }
    }
    CHECK(late == 3); // decal-mask-appear, decal-appear, decal-clip
    CHECK(immediate > 50);
}

TEST_CASE("F16 closure O7: decal-toggle creates its decals late only with a toggle period") {
    Rig still("decal-toggle");
    CHECK(still.decalComponents() == 0);
    CHECK_FALSE(still.bench.createsDecalsLate());
    still.update(2 * DecalValidation::AppearUpdate);
    CHECK(still.decalComponents() == 0); // without --material-toggle-every the rig never has a decal: nothing to reserve for

    Rig toggling("decal-toggle", 20);
    CHECK(toggling.decalComponents() == 0);
    CHECK(toggling.bench.createsDecalsLate());
    toggling.update(19);
    CHECK(toggling.decalComponents() == 0);
    toggling.update(1); // the 20th update toggles the decals on
    CHECK(toggling.decalComponents() > 0);
}

// F16 closure (rule O7): LinearCapture::reserve (scene load) sizes only the slots the capture records in, and prepareFrame's pre-window growth
// asks the same functions.  Frame f records in slot f % N: the rules are compared with an enumeration of the frames.
TEST_CASE("F16 closure O7: the capture slot rules name exactly the slots of the captured frames") {
    for (const u32 slots : {1u, 2u, 3u, 4u}) {
        for (const u64 frame : {0ull, 1ull, 2ull, 3ull, 5ull, 59ull, 119ull, 127ull}) {
            for (const u32 accumulate : {0u, 1u, 2u, 3u, 4u, 8u}) {
                if (accumulate > frame + 1) continue; // the options validate N <= frame + 1
                std::vector<bool> expected(slots, false);
                for (u64 f = captureWindowStart(frame, accumulate); f <= frame; ++f) expected[f % slots] = true;
                for (u32 slot = 0; slot < slots; ++slot)
                    CHECK_MESSAGE(captureWindowUsesSlot(slot, slots, frame, accumulate) == expected[slot],
                                  "slots " << slots << " frame " << frame << " accumulate " << accumulate << " slot " << slot);
            }
        }
        for (u32 every = 1; every <= 13; ++every) {
            std::vector<bool> expected(slots, false);
            for (u64 f = 0; f < 4ull * slots * every; f += every) expected[f % slots] = true;
            for (u32 slot = 0; slot < slots; ++slot)
                CHECK_MESSAGE(captureSequenceUsesSlot(slot, slots, every) == expected[slot], "slots " << slots << " every " << every << " slot " << slot);
        }
    }
    // The cases the review named, with three frame slots: a single capture uses one slot, a sequence of every third frame only slot 0.
    for (u32 slot = 0; slot < 3; ++slot) {
        CHECK(captureWindowUsesSlot(slot, 3, 127, 0) == (slot == 127 % 3));
        CHECK(captureSequenceUsesSlot(slot, 3, 3) == (slot == 0));
        CHECK(captureSequenceUsesSlot(slot, 3, 6) == (slot == 0));
        CHECK(captureSequenceUsesSlot(slot, 3, 1));
        CHECK(captureSequenceUsesSlot(slot, 3, 2));
    }
    CHECK(captureSequenceUsesSlot(2, 3, 0)); // every 0 is read as 1
}
