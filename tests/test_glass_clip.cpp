// F16 ticket 26b (brief 26b): the bench rig clip-glass-orbit -- G1 the scenario, G2 the room, the checker wall and pane G through a real
// ECS and GpuScene, G3 the orbit at frames 0, 30 and 60 and the default camera, G4 the clip's command lines through the launcher.  Every
// expected value is typed from the ticket or from brief 26b, none is produced by the code under test.  No GPU.

#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/scene_extract.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

struct World26b {
    GpuScene                 scene;
    ECS                      ecs;
    test::NullTextureManager textures;
};

const TransformComponent& transformOf(const World26b& w, EntityID e) { return w.ecs.getComponent<TransformComponent>(e); }
u32 materialIndexOf(const World26b& w, EntityID e) { return w.ecs.getComponent<MeshInstanceComponent>(e).materialIndex; }
u32 namedMaterial(const World26b& w, const char* name) {
    const std::optional<u32> index = w.scene.findMaterial(name);
    REQUIRE_MESSAGE(index.has_value(), name);
    return index.value_or(0u);
}
bool sameVec(const glm::vec3& a, const glm::vec3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
bool nearVec(const glm::vec3& a, const glm::vec3& b, float tolerance) {
    return std::fabs(a.x - b.x) <= tolerance && std::fabs(a.y - b.y) <= tolerance && std::fabs(a.z - b.z) <= tolerance;
}

// The mesh instance whose transform position equals `at` exactly, or INVALID_ENTITY (as tests/test_transparency_validation.cpp's instanceAt).
EntityID instanceAt(const World26b& w, glm::vec3 at) {
    const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
    for (u32 i = 0; i < instances.size(); ++i) {
        const EntityID e = instances.entities()[i];
        if (std::as_const(w.ecs).getComponent<TransformComponent>(e).position == at) return e;
    }
    return INVALID_ENTITY;
}

bool parseGlass(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The candidate command of tools/f16_clip_check.py's group `glass` without the binary and before `--offscreen` (brief 26b item C);
// `transparency` is the value of --transparency ("on" in the clip, "off" in the control).
std::vector<std::string> glassClip(const char* transparency) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", "clip-glass-orbit", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16",
            "--gi-rays", "64", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise", "custom", "--post", "--upscaler", "native",
            "--transparency", transparency, "--resolution", "1280x720", "--frames", "240", "--warmup", "0", "--fixed-timestep", "--lighting-seed",
            "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--capture-linear-sequence", "/tmp/glass/linear",
            "--capture-linear-signal", "hdr", "--report", "/tmp/glass/report.json", "--transmission", "raster"};
}

} // namespace

TEST_CASE("F16 26b G1: clip-glass-orbit is a bench scene outside every rig list") {
    CHECK(TransparencyValidation::validScenario("clip-glass-orbit"));
    CHECK_FALSE(TransparencyValidation::validScenario("clip-glass-orbit/bg=1"));
    const TransparencyScenarioSpec glass = TransparencyValidation::spec("clip-glass-orbit");
    CHECK(glass.clipGlass);
    CHECK(glass.clipOrbit);
    CHECK(glass.paneRoom);
    CHECK_FALSE(glass.bg);
    CHECK(glass.base == "clip-glass-orbit");
    CHECK(glass.environment == 0.0f);
    CHECK(TransparencyValidation::environmentRadiance("clip-glass-orbit") == 0.0f);
    CHECK_FALSE(TransparencyValidation::spec("clip-blend-orbit").clipGlass);
    CHECK_FALSE(TransparencyValidation::spec("pane-room").clipGlass);
    const std::array<std::span<const std::string_view>, 7> lists{
        TransparencyValidation::scenarios(),          TransparencyValidation::litScenarios(),   TransparencyValidation::litVariantScenarios(),
        TransparencyValidation::litShadowScenarios(), TransparencyValidation::giRoomScenarios(), TransparencyValidation::costScenarios(),
        TransparencyValidation::rasterScenarios()};
    for (const std::span<const std::string_view>& list : lists)
        for (const std::string_view name : list) CHECK(name != "clip-glass-orbit");
}

TEST_CASE("F16 26b G2: clip-glass-orbit builds the room, the checker wall and pane G of textured raster glass") {
    REQUIRE(TransparencyValidation::validScenario("clip-glass-orbit"));
    World26b w;
    TransparencyValidation bench("clip-glass-orbit");
    bench.setup(w.ecs, w.scene, w.textures);
    CHECK(std::as_const(w.ecs).getArray<MeshInstanceComponent>().size() == 1793u);
    CHECK(bench.blended().empty());
    REQUIRE(bench.backdrop().size() == 1792u);
    std::vector<GPULight> lights;
    extractLights(w.ecs, lights);
    CHECK(lights.size() == 2u);

    const u32 dark = namedMaterial(w, "pane-room-check-dark"), bright = namedMaterial(w, "pane-room-check-bright");
    const u32 wall = namedMaterial(w, "pane-room-wall");
    struct Cell {
        size_t index;
        float  x, y;
        u32    material;
    };
    const std::array<Cell, 4> cells{Cell{256, -7.875f, 0.125f, dark}, Cell{257, -7.625f, 0.125f, bright},
                                    Cell{320, -7.875f, 0.375f, bright}, Cell{1791, 7.875f, 5.875f, dark}};
    for (const Cell& c : cells) {
        CAPTURE(c.index);
        const EntityID e = bench.backdrop()[c.index];
        CHECK(sameVec(transformOf(w, e).position, glm::vec3(c.x, c.y, -3.0f)));
        CHECK(sameVec(transformOf(w, e).scale, glm::vec3(0.25f, 0.25f, 1.0f)));
        CHECK(materialIndexOf(w, e) == c.material);
    }
    size_t onWall = 0;
    const std::span<const EntityID> backdrop = bench.backdrop();
    for (const EntityID e : backdrop)
        if (materialIndexOf(w, e) == wall) ++onWall;
    CHECK(onWall == 0u);

    const EntityID pane = instanceAt(w, glm::vec3(0.0f, 1.2f, 0.0f));
    REQUIRE(pane != INVALID_ENTITY);
    CHECK(sameVec(transformOf(w, pane).scale, glm::vec3(2.0f, 1.5f, 1.0f)));
    CHECK(transformOf(w, pane).rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    const u32 glassIndex = namedMaterial(w, "clip-glass-orbit-pane-g");
    CHECK(materialIndexOf(w, pane) == glassIndex);
    const MaterialDescription& d = w.scene.materialDescriptions()[glassIndex];
    CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
    CHECK(d.base.metallic == 0.0f);
    CHECK(d.base.roughness == 0.2f);
    CHECK(d.base.doubleSided);
    CHECK_FALSE(d.base.unlit);
    CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
    REQUIRE(d.transmission.has_value());
    CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
    REQUIRE(d.specular.has_value());
    CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
    CHECK_FALSE(d.volume.has_value());
    const GPUMaterial& gpu = w.scene.materials()[glassIndex];
    CHECK((gpu.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    CHECK((gpu.flags & MATERIAL_FLAG_BLEND) == 0u);
    CHECK((gpu.flags & MATERIAL_FLAG_UNLIT) == 0u);
    REQUIRE_FALSE(w.textures.uploads.empty());
    CHECK(d.base.baseColorTexture.index == static_cast<u32>(w.textures.uploads.size() - 1u));
    const test::NullTextureManager::Upload& upload = w.textures.uploads.back();
    CHECK(upload.width == 256u);
    CHECK(upload.height == 192u);
    CHECK_FALSE(upload.sRGB);
    CHECK(upload.rgba == TransparencyValidation::clipChecker());
    CHECK_FALSE(w.scene.findMaterial("clip-blend-orbit-pane-a").has_value());
    CHECK_FALSE(w.scene.findMaterial("pane-room-pane-a").has_value());

    // Control: clip-blend-orbit in a fresh world keeps 20b's room (the uniform wall, two lit panes) and has no glass.
    World26b v;
    TransparencyValidation blend("clip-blend-orbit");
    blend.setup(v.ecs, v.scene, v.textures);
    CHECK(std::as_const(v.ecs).getArray<MeshInstanceComponent>().size() == 259u);
    REQUIRE(blend.backdrop().size() == 257u);
    CHECK(materialIndexOf(v, blend.backdrop()[256]) == namedMaterial(v, "pane-room-wall"));
    CHECK_FALSE(v.scene.findMaterial("clip-glass-orbit-pane-g").has_value());
}

TEST_CASE("F16 26b G3: the orbit at frames 0, 30 and 60 and the default camera") {
    const TransparencyValidation bench("clip-glass-orbit");
    struct Pose {
        double    t;
        glm::vec3 position;
    };
    // frame n is drawn at scene time (n + 1) / 60 (src/app/engine.cpp:1531, :673)
    const std::array<Pose, 3> poses{Pose{1.0 / 60.0, {0.08220748f, 1.6f, 4.4995494f}}, Pose{31.0 / 60.0, {1.5572319f, 1.6f, 4.336554f}},
                                    Pose{61.0 / 60.0, {-0.08220748f, 1.6f, 4.4995494f}}};
    for (const Pose& pose : poses) {
        CAPTURE(pose.t);
        bool      cut = true;
        glm::vec3 position{0.0f, 0.0f, 0.0f};
        glm::vec3 target{0.0f, 0.0f, 0.0f};
        CHECK(bench.scriptedCamera(pose.t, position, target, cut));
        CHECK_FALSE(cut);
        CHECK(nearVec(position, pose.position, 1e-5f));
        CHECK(sameVec(target, glm::vec3(0.0f, 1.2f, -3.0f)));
    }
    const CameraSetup camera = bench.getDefaultCamera();
    CHECK(sameVec(camera.position, glm::vec3(0.0f, 1.6f, 4.5f)));
    CHECK(sameVec(camera.target, glm::vec3(0.0f, 1.2f, -3.0f)));
    CHECK(camera.distance == 7.511f);
    CHECK_FALSE(camera.orbit);
    // Control: a raster rig scripts no camera.
    bool      cut = true;
    glm::vec3 position{0.0f, 0.0f, 0.0f};
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    CHECK_FALSE(TransparencyValidation("ras-thin-smooth").scriptedCamera(0.5, position, target, cut));
}

TEST_CASE("F16 26b G4: the glass clip's command lines parse") {
    std::string error;
    CAPTURE(error);
    {
        LaunchOptions o;
        std::vector<std::string> args = glassClip("on");
        args.emplace_back("--offscreen");
        CHECK(parseGlass(args, o, error));
        CHECK(o.transmission == TransmissionTransport::Raster);
        CHECK(o.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_NONE);
    }
    {
        LaunchOptions o;
        std::vector<std::string> args = glassClip("on");
        const std::array<const char*, 3> lagTokens{"--debug-transparency-corrupt", "lag", "--offscreen"};
        for (const char* token : lagTokens) args.emplace_back(token);
        error.clear();
        CHECK(parseGlass(args, o, error));
        CHECK(o.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_LAG);
    }
    {
        // F16 closure (ticket 20b, residue W10-R10): one lag target serves one view, so several temporal views are refused with the
        // switch; one view (spelled out) is accepted.
        LaunchOptions o;
        std::vector<std::string> args = glassClip("on");
        const std::array<const char*, 5> viewTokens{"--debug-transparency-corrupt", "lag", "--temporal-views", "2", "--offscreen"};
        for (const char* token : viewTokens) args.emplace_back(token);
        error.clear();
        CHECK_FALSE(parseGlass(args, o, error));
        CHECK(error.find("--debug-transparency-corrupt lag requires --temporal-views 1") != std::string::npos);
        LaunchOptions single;
        std::vector<std::string> one = glassClip("on");
        const std::array<const char*, 5> oneTokens{"--debug-transparency-corrupt", "lag", "--temporal-views", "1", "--offscreen"};
        for (const char* token : oneTokens) one.emplace_back(token);
        error.clear();
        CHECK(parseGlass(one, single, error));
        CHECK(single.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_LAG);
        // F16 closure (20b review): the control with the reset rule disabled shares the rule, under its own name.
        LaunchOptions noReset;
        std::vector<std::string> bad = glassClip("on");
        const std::array<const char*, 5> noResetTokens{"--debug-transparency-corrupt", "lag-no-reset", "--temporal-views", "2", "--offscreen"};
        for (const char* token : noResetTokens) bad.emplace_back(token);
        error.clear();
        CHECK_FALSE(parseGlass(bad, noReset, error));
        CHECK(error.find("--debug-transparency-corrupt lag-no-reset requires --temporal-views 1") != std::string::npos);
        LaunchOptions noResetOne;
        std::vector<std::string> okArgs = glassClip("on");
        const std::array<const char*, 5> noResetOk{"--debug-transparency-corrupt", "lag-no-reset", "--temporal-views", "1", "--offscreen"};
        for (const char* token : noResetOk) okArgs.emplace_back(token);
        error.clear();
        CHECK(parseGlass(okArgs, noResetOne, error));
        CHECK(noResetOne.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_LAG_NO_RESET);
        // Control: another switch is not refused by the view count.
        LaunchOptions other;
        std::vector<std::string> unsorted = glassClip("on");
        const std::array<const char*, 5> otherTokens{"--debug-transparency-corrupt", "unsorted", "--temporal-views", "2", "--offscreen"};
        for (const char* token : otherTokens) unsorted.emplace_back(token);
        error.clear();
        parseGlass(unsorted, other, error);
        CHECK(error.find("requires --temporal-views 1") == std::string::npos);
    }
    {
        LaunchOptions o;
        std::vector<std::string> args = glassClip("on");
        const std::array<const char*, 8> fogTokens{"--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off",
                                                   "--offscreen"};
        for (const char* token : fogTokens) args.emplace_back(token);
        error.clear();
        CHECK(parseGlass(args, o, error));
    }
    {
        // Control: the same clip with the transparency module off is refused by the raster rule.
        LaunchOptions o;
        std::vector<std::string> args = glassClip("off");
        args.emplace_back("--offscreen");
        error.clear();
        CHECK_FALSE(parseGlass(args, o, error));
        CHECK(error.find("--transmission raster is refused with --transparency off") != std::string::npos);
    }
}
