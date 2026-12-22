// The decal temporal probe, engine side.  Portable doctests (no GPU): the stale-table copy (renderer/decal_probe.h), the frame flags, the
// `decal-clip` rig and source scans of the pass and the lane.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/capture_slot_rules.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_probe.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"
#include "support/decal_constant_path.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <bit>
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

DecalVec3 pointAt(float x, float y, float z) {
    DecalVec3 p;
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

} // namespace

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

} // namespace

// ---- C5: the frame block ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: decalFrameBlock sets the corrupt-mask and slot-test bits") {
    DecalFrameInputs in;
    in.rowsAddress = 0x1000;
    in.masksAddress = 0x2000;
    in.count = 1;
    in.width = 1280;
    in.height = 720;
    in.viewProjection = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(decalFrameBlock(in).flags == 0u);
    in.corruptMask = true;
    CHECK(decalFrameBlock(in).flags == 1u);
    in.slotTest = true;
    CHECK(decalFrameBlock(in).flags == 5u);
    in.corruptMask = false;
    CHECK(decalFrameBlock(in).flags == 4u);
}

// ---- C6 (red part): the bench names -----------------------------------------------------------------------------------------------------

TEST_CASE("F16 42: the decal bench lists decal-clip at position 26") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 38c / 39 / 41: 38c's two rigs, 39's seven and 41's eighteen follow decal-clip; 40's twelve follow
    CHECK(names[26] == "decal-clip");
    CHECK(DecalValidation::validScenario("decal-clip"));
    CHECK(materialScenario("decal-clip").family == ScenarioFamily::Decal);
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
    CHECK(rig.ecs.getComponent<TransformComponent>(rig.bench.decals()[0]).worldMatrix[3].x == DecalValidation::clipCentreX(61));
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

// ---- C7: the decal per pixel on the CPU ---------------------------------------------------------------------------------------------------

namespace {

constexpr u8 KindNone = 0;
constexpr u8 KindWall = 1;
constexpr u8 KindSphere = 2;
constexpr u8 KindFloorOutside = 3;
constexpr u8 KindFloorInside = 4;

struct ClipFrame {
    u64 inside = 0, sphere = 0;
    u64 insideBad = 0, outsideBad = 0, otherBad = 0;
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
    const size_t count = static_cast<size_t>(v.width) * v.height;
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
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            if (kind[index] == KindNone) continue;
            const DecalMaskPair mask = decalMaskAt(s.masks.data(), kTilesX, kTilesY, x, y);
            const DecalApplyResult applied = decalApplyConstant(rig.table.rows.data(), rowCount, mask, points[index], base);
            if (kind[index] == KindSphere || kind[index] == KindWall) {
                out.sphere += kind[index] == KindSphere ? 1u : 0u;
                out.otherBad += applied.applied != 0u ? 1u : 0u;
                continue;
            }
            if (isBand(kind, v, x, y)) continue;
            if (kind[index] == KindFloorOutside) {
                out.outsideBad += applied.applied != 0u ? 1u : 0u;
                continue;
            }
            ++out.inside;
            const bool colourOk = std::bit_cast<u32>(applied.surface.r) == std::bit_cast<u32>(0.9f) &&
                                  std::bit_cast<u32>(applied.surface.g) == std::bit_cast<u32>(0.1f) &&
                                  std::bit_cast<u32>(applied.surface.b) == std::bit_cast<u32>(0.1f) &&
                                  std::bit_cast<u32>(applied.surface.roughness) == std::bit_cast<u32>(0.2f);
            const bool restOk = std::bit_cast<u32>(applied.surface.metallic) == std::bit_cast<u32>(base.metallic) &&
                                std::bit_cast<u32>(applied.surface.occlusion) == std::bit_cast<u32>(base.occlusion);
            out.insideBad += (applied.applied != 1u || !colourOk || !restOk) ? 1u : 0u;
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

TEST_CASE("F16 42: decal-clip decorates exactly its footprint, per pixel on the CPU") {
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
    }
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

// (d) decal_passes.cpp.
std::vector<std::string> passesProblems(const std::string& text) {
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

    const std::vector<std::string> check = hostLines(text, bodyOf(text, "DecalCheckResult DecalPasses::check("));
    if (countLine(check, "in.rows = uploadedRows();") != 1) problems.emplace_back("check: rows");
    return problems;
}

// (e) engine_f16_decals.cpp.
std::vector<std::string> laneProblems(const std::string& text) {
    std::vector<std::string> problems;
    const std::vector<std::string> lines = hostLines(text, bodyOf(text, "void Engine::initF16Decals("));
    const size_t stale = firstLine(lines, "config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;");
    const size_t make = firstLine(lines, "decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);");
    if (stale == kMissing || make == kMissing || stale > make) problems.emplace_back("stale before make_unique");
    return problems;
}

std::string passesGood() {
    return "void DecalPasses::loadScene(const ECS& ecs) {\n    stale_.reset();\n    state_.reset();\n    table_.dropped = 0;\n    extractDecals(ecs, store, table_);\n}\n"
    "void DecalPasses::sync(const ECS& ecs) {\n    if (config_.stale) stale_.remember(table_.rows); // c\n    extractDecals(ecs, store, table_);\n}\n"
    "void DecalPasses::prepareFrame(u32 slot) {\n    if (a) {\n        b = 1;\n    }\n    const std::span<const GPUDecal> rows = uploadedRows();\n"
    "    in.count        = static_cast<u32>(rows.size());\n}\n"
    "DecalCheckResult DecalPasses::check(u32 slot) {\n    in.rows           = uploadedRows(); // c\n}\n";
}

std::string laneGood() {
    return "void Engine::initF16Decals() {\n    if (!visibility_ || scenario_) return;\n    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n"
    "    decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);\n}\n";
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
    CHECK(passesProblems(kPassesGood).empty());
    const std::vector<std::string> real = passesProblems(readSource("src/platform/metal/decal_passes.cpp"));
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    // Canaries.
    const std::string lateRemember = replaced(replaced(kPassesGood, "    if (config_.stale) stale_.remember(table_.rows); // c\n", ""), "    extractDecals(ecs, store, table_);\n}\nvoid DecalPasses::prepareFrame",
                                              "    extractDecals(ecs, store, table_);\n    if (config_.stale) stale_.remember(table_.rows);\n}\nvoid DecalPasses::prepareFrame");
    CHECK_FALSE(passesProblems(lateRemember).empty());
    const std::string tableData = replaced(kPassesGood, "        b = 1;\n", "        std::memcpy(s, table_.rows.data(), n);\n");
    CHECK_FALSE(passesProblems(tableData).empty());
    const std::string inString = replaced(kPassesGood, "    if (config_.stale) stale_.remember(table_.rows); // c\n", "    log(\"if (config_.stale) stale_.remember(table_.rows);\");\n");
    CHECK_FALSE(passesProblems(inString).empty());
    const std::string noReset = replaced(kPassesGood, "    stale_.reset();\n", "");
    CHECK_FALSE(passesProblems(noReset).empty());
    const std::string keptExcess = replaced(kPassesGood, "    table_.dropped = 0;\n", "");
    CHECK_FALSE(passesProblems(keptExcess).empty());
}

TEST_CASE("F16 42: engine_f16_decals.cpp sets the stale flag before the pass is built (C11 e)") {
    const std::string kLaneGood = laneGood();
    CHECK(laneProblems(kLaneGood).empty());
    const std::vector<std::string> real = laneProblems(readSource("src/app/engine_f16_decals.cpp"));
    CHECK(real.empty());
    for (const std::string& p : real) MESSAGE(p);
    const std::string lateStale = replaced(replaced(kLaneGood, "    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n", ""),
                                           "config);\n}\n", "config);\n    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE;\n}\n");
    CHECK_FALSE(laneProblems(lateStale).empty());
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
