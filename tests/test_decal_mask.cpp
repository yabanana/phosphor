// F16 ticket 37: the decal tile mask pass.  Portable doctests (no GPU): the launcher accepts the rig commands, the maths
// additions of decal_math.h, the portable side of the pass (renderer/decal_mask.*), the exact coverage check
// (renderer/decal_coverage.*) and the decal bench.  Every literal is typed from the ticket or the brief, never produced by the
// code under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/decal_coverage.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/material_validation.h"
#include "testbench/scenario_catalogue.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The common head of the rig commands (brief 37, item 13 j): the `mask-64` command.
std::vector<std::string> baseArgs() {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-mask-64", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--resolution", "1280x720", "--warmup", "32", "--frames", "32",
            "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-decals", "1"};
}

// The cost command of the ticket (Commands, budget) with the scenario of the arm and the report appended.
std::vector<std::string> costArgs(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
            "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
            "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync",
            "--material-scenario", scenario, "--report", "out/report.json"};
}

std::vector<std::string> withScenario(const std::string& scenario) {
    std::vector<std::string> a = baseArgs();
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == "--material-scenario") a[i + 1] = scenario;
    a.push_back("--report");
    a.push_back("out/report.json");
    return a;
}

// --- cameras (the engine's: Camera(radians(60), aspect, 0.05, 1000), aimed as Engine::aimCamera) -----------------------------

void aim(Camera& camera, glm::vec3 position, glm::vec3 dir) {
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
}

glm::dmat4 viewProjectionOf(const Camera& camera) { return glm::dmat4(camera.getProjection() * camera.getView()); }

std::array<float, 16> floatsOf(const glm::mat4& m) {
    std::array<float, 16> out{};
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) out[c * 4 + r] = m[static_cast<int>(c)][static_cast<int>(r)];
    return out;
}

glm::dvec2 projectToPixels(const glm::dmat4& viewProjection, const glm::dvec3& p, u32 width, u32 height) {
    const glm::dvec4 clip = viewProjection * glm::dvec4(p, 1.0);
    const double x = clip.x / clip.w, y = clip.y / clip.w;
    return {(x * 0.5 + 0.5) * static_cast<double>(width), (0.5 - y * 0.5) * static_cast<double>(height)};
}

glm::dvec3 rayOf(const DecalRayBasis& b, double x, double y) {
    return glm::dvec3(b.ray00[0], b.ray00[1], b.ray00[2]) + x * glm::dvec3(b.rayDx[0], b.rayDx[1], b.rayDx[2]) +
           y * glm::dvec3(b.rayDy[0], b.rayDy[1], b.rayDy[2]);
}

// --- graph helpers ---------------------------------------------------------------------------------------------------------------

size_t passesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::PassNode& p : g.passes()) n += p.name == name ? 1 : 0;
    return n;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

DecalGraphShape presentShape(bool snapshot) {
    DecalGraphShape shape;
    shape.present = true;
    shape.snapshot = snapshot;
    shape.maskBytes = u64{7200} * u64{4};
    shape.rectBytes = u64{64} * u64{16};
    shape.counterBytes = 16;
    shape.readbackBytes = snapshot ? 66320u : 0u;
    return shape;
}

} // namespace

// ---- launcher (red) -------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 37: the mask-64, near, behind and appear rig commands are accepted") {
    for (const char* rig : {"decal-mask-64", "decal-mask-near", "decal-mask-behind", "decal-mask-appear"}) {
        CAPTURE(rig);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(withScenario(rig), o, error);
        CAPTURE(error);
        CHECK(ok);
        if (ok) CHECK(o.materialScene == rig);
    }
}

TEST_CASE("F16 37: the cost command with cost-decals is accepted") {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(costArgs("cost-decals"), o, error);
    CAPTURE(error);
    CHECK(ok);
}

TEST_CASE("F16 37: cost-decals declares the environment 0.5") {
    CHECK(materialScenario("cost-decals").environment == 0.5f);
    CHECK(materialScenario("decal-mask-64").environment == 0.0f);
}

TEST_CASE("F16 37: the pass names include the snapshot") {
    const auto& names = f16::kPassNames;
    CHECK(std::find(names.begin(), names.end(), std::string_view("Decal mask snapshot")) != names.end());
    CHECK(std::find(names.begin(), names.end(), std::string_view("Decal tile mask")) != names.end());
    CHECK(std::string(f16::pass::kDecalMaskSnapshot) == "Decal mask snapshot");
}

// ---- 13 b: the ray basis ---------------------------------------------------------------------------------------------------------

namespace {

// 1000 random pixels of 1280x720 for `pose` count: the point eye + 3 ray projects to the pixel centre and the view-axis component of
// the ray is 1.
void checkRayBasis(Camera& camera, std::mt19937& rng, u32 pose) {
    const glm::dmat4 vp = viewProjectionOf(camera);
    const DecalRayBasis basis = decalRayBasis(glm::inverse(vp), 1280, 720);
    const glm::dvec3 eye(camera.getPosition());
    const glm::dvec3 front(camera.getFront());
    std::uniform_int_distribution<int> px(0, 1279), py(0, 719);
    double worstPixels = 0.0, worstAxis = 0.0;
    for (int n = 0; n < 1000; ++n) {
        const int x = px(rng), y = py(rng);
        const glm::dvec3 ray = rayOf(basis, x, y);
        const glm::dvec2 hit = projectToPixels(vp, eye + 3.0 * ray, 1280, 720);
        worstPixels = std::max({worstPixels, std::abs(hit.x - (x + 0.5)), std::abs(hit.y - (y + 0.5))});
        worstAxis = std::max(worstAxis, std::abs(glm::dot(ray, front) - 1.0));
    }
    CAPTURE(pose);
    CHECK(worstPixels < 1e-3);
    CHECK(worstAxis < 1e-5);
}

} // namespace

TEST_CASE("F16 37: decalRayBasis, pixel centres, view-axis component 1, with and without jitter") {
    std::mt19937 rng = seededRng(37);
    std::uniform_real_distribution<float> position(-5.0f, 5.0f), yaw(-180.0f, 180.0f), pitch(-60.0f, 60.0f);
    for (u32 pose = 0; pose < 5; ++pose) {
        Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
        const float y = glm::radians(yaw(rng)), p = glm::radians(pitch(rng));
        aim(camera, {position(rng), position(rng), position(rng)}, {std::cos(p) * std::cos(y), std::sin(p), std::cos(p) * std::sin(y)});
        checkRayBasis(camera, rng, pose);
        // The jitter of camera.cpp:117-119 (clip space, a sub-pixel offset): the basis is built from the jittered matrix.
        camera.setJitter({0.37f / 640.0f, -0.21f / 360.0f});
        camera.updateMatrices();
        checkRayBasis(camera, rng, pose);
    }
}

TEST_CASE("F16 37: decalRayBasis, the pixel (17, 9) of a camera at the origin looking down -Z") {
    Camera camera(glm::radians(60.0f), 16.0f / 9.0f, 0.05f, 1000.0f);
    aim(camera, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f});
    const DecalRayBasis basis = decalRayBasis(glm::inverse(viewProjectionOf(camera)), 1280, 720);
    const double tanHalf = std::tan(glm::radians(60.0) * 0.5);
    const double xNdc = 2.0 * 17.5 / 1280.0 - 1.0, yNdc = 1.0 - 2.0 * 9.5 / 720.0;
    const glm::dvec3 expected(xNdc * (16.0 / 9.0) * tanHalf, yNdc * tanHalf, -1.0);
    const glm::dvec3 ray = rayOf(basis, 17.0, 9.0);
    CHECK(std::abs(ray.x - expected.x) < 1e-5);
    CHECK(std::abs(ray.y - expected.y) < 1e-5);
    CHECK(std::abs(ray.z - expected.z) < 1e-5);
}

TEST_CASE("F16 37: decalRayBasis, control: a basis built at the pixel corners misses by more than 0.4 px") {
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aim(camera, {1.0f, 2.0f, 3.0f}, glm::normalize(glm::vec3(0.3f, -0.2f, -1.0f)));
    const glm::dmat4 vp = viewProjectionOf(camera);
    const glm::dmat4 inverse = glm::inverse(vp);
    const auto corner = [&](double x, double y) {
        const glm::dvec4 h = inverse * glm::dvec4(2.0 * x / 1280.0 - 1.0, 1.0 - 2.0 * y / 720.0, 0.0, 1.0);
        return glm::dvec3(h.x, h.y, h.z);
    };
    const glm::dvec3 eye(camera.getPosition());
    const glm::dvec2 hit = projectToPixels(vp, eye + 3.0 * corner(100.0, 200.0), 1280, 720);
    const double miss = std::max(std::abs(hit.x - 100.5), std::abs(hit.y - 200.5));
    CHECK(miss > 0.4);
}

// ---- 13 c: the maths additions -----------------------------------------------------------------------------------------------

TEST_CASE("F16 37: decalBoxToWorld reproduces the entity's world matrix over the random domain of ticket 36") {
    std::mt19937 rng = seededRng(37);
    std::uniform_real_distribution<float> scale(0.05f, 5.0f), position(-10.0f, 10.0f), unit(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    u32 boxes = 0, mirrored = 0;
    double worst = 0.0;
    for (u32 chunk = 0; chunk < 32; ++chunk) {
        ECS ecs;
        std::vector<EntityID> entities;
        const u32 count = chunk == 31 ? 2000u - 31u * 64u : 64u;
        for (u32 i = 0; i < count; ++i) {
            const EntityID e = ecs.createEntity();
            TransformComponent t;
            t.position = {position(rng), position(rng), position(rng)};
            t.rotation = glm::normalize(glm::quat(gauss(rng), gauss(rng), gauss(rng), gauss(rng)));
            t.scale = {scale(rng), scale(rng), scale(rng)};
            if (unit(rng) < 0.1f) {
                t.scale.x = -t.scale.x;
                ++mirrored;
            }
            t.updateMatrix();
            ecs.addComponent(e, TransformComponent(t));
            DecalComponent d;
            d.sortOrder = static_cast<i32>(i);
            ecs.addComponent(e, DecalComponent(d));
            entities.push_back(e);
        }
        SceneStore store;
        DecalTable table;
        extractDecals(ecs, store, table);
        REQUIRE(table.rows.size() == count);
        for (u32 i = 0; i < count; ++i) {
            const glm::mat4& world = ecs.getComponent<TransformComponent>(entities[i]).worldMatrix;
            const DecalMat4 box = decalBoxToWorld(table.rows[i]);
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    const double expected = world[c][r];
                    const double got = box.m[c * 4 + r];
                    worst = std::max(worst, std::abs(got - expected) / (1.0 + std::abs(expected)));
                }
            }
            ++boxes;
        }
    }
    CHECK(boxes == 2000);
    CHECK(mirrored > 0);
    CHECK(worst <= 1e-4);
}

TEST_CASE("F16 37: decalTileMaskOf against a brute-force loop, and only 64 rows are read") {
    std::mt19937 rng = seededRng(37);
    std::uniform_int_distribution<u32> coord(0, 100), length(0, 40);
    for (const u32 count : {0u, 1u, 31u, 32u, 33u, 64u, 70u}) {
        CAPTURE(count);
        std::array<DecalTileRect, 70> rects{};
        for (DecalTileRect& r : rects) {
            r.x0 = coord(rng);
            r.y0 = coord(rng);
            r.x1 = r.x0 + length(rng); // a length of 0 gives an empty rectangle
            r.y1 = r.y0 + length(rng);
        }
        for (u32 i = 64; i < 70; ++i) rects[i] = {0, 0, 1000, 1000}; // covers every probe: must never be read
        for (u32 n = 0; n < 2000; ++n) {
            const u32 tx = coord(rng) + length(rng) / 2, ty = coord(rng) + length(rng) / 2;
            u32 lo = 0, hi = 0;
            for (u32 i = 0; i < std::min(count, 64u); ++i) {
                const bool in = tx >= rects[i].x0 && tx < rects[i].x1 && ty >= rects[i].y0 && ty < rects[i].y1;
                if (!in) continue;
                if (i < 32) lo |= 1u << i;
                else hi |= 1u << (i - 32);
            }
            const DecalMaskPair m = decalTileMaskOf(rects.data(), count, tx, ty);
            CHECK(m.lo == lo);
            CHECK(m.hi == hi);
        }
    }
}

TEST_CASE("F16 37: decalCorruptMask truth table") {
    DecalMaskPair m = decalCorruptMask(0, {0b1100u, 0u});
    CHECK(m.lo == 0b1000u);
    CHECK(m.hi == 0u);
    m = decalCorruptMask(7, {0u, 0b10u});
    CHECK(m.lo == 0u);
    CHECK(m.hi == 0u);
    m = decalCorruptMask(14, {0u, 0u});
    CHECK(m.lo == 0u);
    CHECK(m.hi == 0u);
    m = decalCorruptMask(1, {0b1100u, 0u});
    CHECK(m.lo == 0b1100u);
    CHECK(m.hi == 0u);
    m = decalCorruptMask(21, {0b1u, 0b1u}); // the low word first
    CHECK(m.lo == 0u);
    CHECK(m.hi == 1u);
    CHECK(DECAL_CORRUPT_TILE_STRIDE == 7u);
}

// ---- 13 e: state, frame block, readback layout -----------------------------------------------------------------------------------

TEST_CASE("F16 37: DecalPassState sequences") {
    DecalPassState s;
    s.update(0, true);
    s.update(0, false);
    CHECK_FALSE(s.present());
    CHECK(s.version() == 0);
    CHECK(s.deferredFramesTotal() == 0);
    // Rows with the pipelines not final: a deferred frame each, no presence, no flip.
    s.update(3, false);
    s.update(3, false);
    CHECK_FALSE(s.present());
    CHECK(s.version() == 0);
    CHECK(s.deferredFramesTotal() == 2);
    // Final: one flip.
    s.update(3, true);
    CHECK(s.present());
    CHECK(s.version() == 1);
    s.update(3, true);
    s.update(64, true);
    CHECK(s.version() == 1);
    CHECK(s.deferredFramesTotal() == 2);
    // Rows back to 0: absent, one flip.
    s.update(0, true);
    CHECK_FALSE(s.present());
    CHECK(s.version() == 2);
    // The capacity: the same value no bump, a larger one +1.
    s.setCapacity(7200);
    CHECK(s.version() == 3);
    CHECK(s.capacityWords() == 7200);
    s.setCapacity(7200);
    CHECK(s.version() == 3);
    s.setCapacity(16320);
    CHECK(s.version() == 4);
    // A scene load while present.
    s.update(2, true);
    CHECK(s.version() == 5);
    s.reset();
    CHECK_FALSE(s.present());
    CHECK(s.version() == 6);
    CHECK(s.capacityWords() == 16320);
    CHECK(s.deferredFramesTotal() == 2);
    s.reset();
    CHECK(s.version() == 6);
}

TEST_CASE("F16 37: decalFrameBlock, field by field") {
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aim(camera, {0.0f, 2.5f, 4.0f}, glm::normalize(glm::vec3(0.0f, -2.5f, -4.0f)));
    DecalFrameInputs in;
    in.rowsAddress = 0x1000;
    in.masksAddress = 0x2000;
    in.count = 64;
    in.width = 1280;
    in.height = 720;
    in.mipBias = 0.0f;
    in.viewProjection = floatsOf(camera.getProjection() * camera.getView());
    GPUDecalFrame b = decalFrameBlock(in);
    CHECK(b.decals == 0x1000);
    CHECK(b.tileMasks == 0x2000);
    CHECK(b.count == 64);
    CHECK(b.tilesX == 80);
    CHECK(b.tilesY == 45);
    CHECK(b.flags == 0);
    CHECK(b.width == 1280);
    CHECK(b.height == 720);
    CHECK(b.mipScale == 1.0f);

    glm::dmat4 vp(1.0);
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) vp[static_cast<int>(c)][static_cast<int>(r)] = in.viewProjection[c * 4 + r];
    const DecalRayBasis basis = decalRayBasis(glm::inverse(vp), 1280, 720);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(b.ray00[i] == basis.ray00[i]);
        CHECK(b.rayDx[i] == basis.rayDx[i]);
        CHECK(b.rayDy[i] == basis.rayDy[i]);
    }

    in.corruptMask = true;
    in.width = 960;
    in.height = 540;
    in.mipBias = std::log2(0.75f);
    b = decalFrameBlock(in);
    CHECK(b.flags == 1);
    CHECK(b.tilesX == 60);
    CHECK(b.tilesY == 34);
    CHECK(std::abs(b.mipScale - 0.75f) < 1e-6f);
    CHECK(b.width == 960);
    CHECK(b.height == 540);
}

TEST_CASE("F16 37: decalReadbackLayout") {
    const DecalReadbackLayout l = decalReadbackLayout(16320);
    CHECK(l.masksOffset == 0);
    CHECK(l.rectsOffset == 65280);
    CHECK(l.counterOffset == 66304);
    CHECK(l.bytes == 66320);
}

// ---- 13 f: the graph ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 37: graph, an absent pass adds nothing") {
    rg::RenderGraph g;
    const DecalGraphShape none;
    const DecalGraphRefs refs = addDecalMaskPasses(g, none, {}, {});
    CHECK(g.passes().empty());
    CHECK(g.resources().empty());
    CHECK_FALSE(refs.masks.valid());
    CHECK_FALSE(refs.rects.valid());
    CHECK_FALSE(refs.counters.valid());
    CHECK_FALSE(refs.readback.valid());
    // A snapshot request without presence is still nothing.
    DecalGraphShape snapshotOnly;
    snapshotOnly.snapshot = true;
    (void)addDecalMaskPasses(g, snapshotOnly, {}, {});
    CHECK(g.passes().empty());
}

TEST_CASE("F16 37: graph, present: one compute pass with exact accesses, kept live by the counters") {
    rg::RenderGraph g;
    const DecalGraphRefs refs = addDecalMaskPasses(g, presentShape(false), {}, {});
    REQUIRE(g.passes().size() == 1);
    CHECK(refs.masks.valid());
    CHECK(refs.counters.valid());
    CHECK_FALSE(refs.readback.valid());
    CHECK(passesNamed(g, "Decal tile mask") == 1);
    CHECK(passesNamed(g, std::string(f16::pass::kDecalTileMask)) == 1);
    CHECK(passesNamed(g, "Decal mask snapshot") == 0);
    const rg::PassNode& p = g.passes()[0];
    CHECK(p.type == rg::PassType::Compute);
    CHECK_FALSE(p.sideEffect);
    CHECK(p.reads.empty());
    REQUIRE(p.writes.size() == 3);
    for (const rg::Access& a : p.writes) {
        CHECK(a.usage == rg::Usage::ShaderWrite);
        CHECK(a.stages == rg::StageDispatch);
    }
    // The three imports: per-frame, and only the counters are an output.
    const rg::ResourceNode& rects = g.resources()[p.writes[0].resource];
    const rg::ResourceNode& masks = g.resources()[p.writes[1].resource];
    const rg::ResourceNode& counters = g.resources()[p.writes[2].resource];
    CHECK(rects.name == "Decal tile rects");
    CHECK(masks.name == "Decal tile masks");
    CHECK(counters.name == "Decal counters");
    CHECK(rects.importFlags == rg::ImportPerFrame);
    CHECK(masks.importFlags == rg::ImportPerFrame);
    CHECK(counters.importFlags == (rg::ImportPerFrame | rg::ImportOutput));
    CHECK(masks.buffer.size == 28800);
    CHECK(rects.buffer.size == 1024);
    CHECK(counters.buffer.size == 16);

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.culled.size() == 1);
    CHECK_FALSE(c.culled[0]);
    CHECK(c.position(0) != ~0u);
}

TEST_CASE("F16 37: graph, control: the same declaration with the counters not an output is culled") {
    rg::RenderGraph g;
    rg::BufferRef masks = g.importBuffer("Decal tile masks", {28800}, rg::ImportPerFrame);
    rg::BufferRef rects = g.importBuffer("Decal tile rects", {1024}, rg::ImportPerFrame);
    rg::BufferRef counters = g.importBuffer("Decal counters", {16}, rg::ImportPerFrame);
    g.addPass(std::string(f16::pass::kDecalTileMask), rg::PassType::Compute, [&](rg::PassBuilder& b) {
        rects = b.write(rects, rg::Usage::ShaderWrite, rg::StageDispatch);
        masks = b.write(masks, rg::Usage::ShaderWrite, rg::StageDispatch);
        counters = b.write(counters, rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    REQUIRE(c.culled.size() == 1);
    CHECK(c.culled[0]);
    CHECK(c.position(0) == ~0u);
}

TEST_CASE("F16 37: graph, snapshot: a blit pass right after the mask pass reads the three resources and writes the readback") {
    rg::RenderGraph g;
    const DecalGraphRefs refs = addDecalMaskPasses(g, presentShape(true), {}, {});
    REQUIRE(g.passes().size() == 2);
    CHECK(refs.readback.valid());
    const int maskIndex = passIndex(g, "Decal tile mask");
    const int snapshotIndex = passIndex(g, "Decal mask snapshot");
    REQUIRE(maskIndex >= 0);
    REQUIRE(snapshotIndex >= 0);
    CHECK(snapshotIndex == maskIndex + 1);
    CHECK(std::string(f16::pass::kDecalMaskSnapshot) == "Decal mask snapshot");
    const rg::PassNode& p = g.passes()[static_cast<size_t>(snapshotIndex)];
    CHECK(p.type == rg::PassType::Blit);
    REQUIRE(p.reads.size() == 3);
    for (const rg::Access& a : p.reads) {
        CHECK(a.usage == rg::Usage::CopySrc);
        CHECK(a.stages == rg::StageBlit);
    }
    REQUIRE(p.writes.size() == 1);
    CHECK(p.writes[0].usage == rg::Usage::CopyDst);
    CHECK(p.writes[0].stages == rg::StageBlit);
    const rg::ResourceNode& readback = g.resources()[p.writes[0].resource];
    CHECK(readback.name == "Decal mask readback");
    CHECK(readback.importFlags == (rg::ImportPerFrame | rg::ImportOutput));
    CHECK(readback.buffer.size == 66320);

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 maskPosition = c.position(static_cast<u32>(maskIndex));
    const u32 snapshotPosition = c.position(static_cast<u32>(snapshotIndex));
    REQUIRE(maskPosition != ~0u);
    REQUIRE(snapshotPosition != ~0u);
    CHECK(maskPosition < snapshotPosition);
    const rg::PassBarriers* pb = barriersAt(c, snapshotPosition);
    REQUIRE(pb != nullptr);
    bool found = false;
    for (const rg::Barrier& b : pb->barriers)
        if ((b.afterStages & rg::StageDispatch) != 0 && (b.beforeStages & rg::StageBlit) != 0) found = true;
    CHECK(found);
}

// ---- 13 g: the margin band -----------------------------------------------------------------------------------------------------

TEST_CASE("F16 37: decalBandContains truth table") {
    const DecalTileRect r{2, 3, 8, 9}; // [2, 8) x [3, 9)
    const bool expected[10] = {false, true, true, true, false, false, true, true, true, false}; // x = 0 .. 9 at y = 5
    for (u32 x = 0; x < 10; ++x) {
        CAPTURE(x);
        CHECK(decalBandContains(r, x, 5) == expected[x]);
    }
    // An empty rectangle: never.
    const DecalTileRect empty{4, 4, 4, 9};
    const DecalTileRect emptyY{4, 4, 9, 4};
    for (u32 y = 0; y < 12; ++y) {
        for (u32 x = 0; x < 12; ++x) {
            CHECK_FALSE(decalBandContains(empty, x, y));
            CHECK_FALSE(decalBandContains(emptyY, x, y));
        }
    }
    // A 2-wide rectangle: its whole grown box.
    const DecalTileRect thin{2, 3, 4, 9};
    for (u32 y = 0; y < 12; ++y) {
        for (u32 x = 0; x < 8; ++x) {
            CAPTURE(x);
            CAPTURE(y);
            const bool inBox = x >= 1 && x < 5 && y >= 2 && y < 10;
            CHECK(decalBandContains(thin, x, y) == inBox);
        }
    }
}

// ---- 13 h: the exact coverage ------------------------------------------------------------------------------------------------------

namespace {

// Camera at the origin looking down -Z, fov 90 degrees, aspect 1, near 0.05 (camera.cpp: reverse-Z infinite projection, f = 1).
DecalCoverageView originView(double nearPlane) {
    DecalCoverageView view;
    glm::dmat4 projection(0.0);
    projection[0][0] = 1.0;
    projection[1][1] = 1.0;
    projection[2][3] = -1.0;
    projection[3][2] = 0.05;
    view.viewProjection = projection;
    view.eye = glm::dvec3(0.0);
    view.nearPlane = nearPlane;
    view.width = 64;
    view.height = 64;
    return view;
}

GPUDecal rowOfBox(glm::dvec3 centre, glm::dvec3 size) {
    const glm::dmat4 m = glm::translate(glm::dmat4(1.0), centre) * glm::scale(glm::dmat4(1.0), size);
    DecalMat4 box{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) box.m[c * 4 + r] = static_cast<float>(m[c][r]);
    const DecalRows rows = decalWorldToLocalRows(box);
    GPUDecal g{};
    std::memcpy(g.worldToDecal, rows.rows, sizeof(g.worldToDecal));
    return g;
}

} // namespace

TEST_CASE("F16 37: decalCoverage on hand cases") {
    std::vector<u8> tiles(16);
    const auto run = [&](const GPUDecal& row, double nearPlane) {
        std::fill(tiles.begin(), tiles.end(), static_cast<u8>(0));
        return decalCoverage(row, originView(nearPlane), tiles);
    };
    // The near face of x, y in [-1, 1], z in [-3, -2] is 32 x 32 pixels (columns and rows 16-47: the face edges fall between pixel
    // centres) and the whole footprint (the sides project inside it).
    CHECK(run(rowOfBox({0, 0, -2.5}, {2, 2, 1}), 0.05) == 1024);
    for (u32 ty = 0; ty < 4; ++ty)
        for (u32 tx = 0; tx < 4; ++tx) {
            CAPTURE(tx);
            CAPTURE(ty);
            CHECK((tiles[ty * 4 + tx] != 0) == (tx >= 1 && tx <= 2 && ty >= 1 && ty <= 2));
        }
    // The eye inside a box of half size 2: every pixel.
    CHECK(run(rowOfBox({0, 0, 0}, {4, 4, 4}), 0.05) == 4096);
    // Behind the eye.
    CHECK(run(rowOfBox({0, 0, 2.5}, {2, 2, 1}), 0.05) == 0);
    // A box that ends before the near plane: nothing; the control with the near plane at 0 covers pixels.
    const GPUDecal tiny = rowOfBox({0, 0, -0.025}, {0.02, 0.02, 0.01});
    CHECK(run(tiny, 0.05) == 0);
    CHECK(run(tiny, 0.0) > 0);
    // The tile array must match the render size.
    std::vector<u8> wrong(15);
    CHECK_THROWS_AS((void)decalCoverage(tiny, originView(0.05), wrong), std::invalid_argument);
}

// ---- 13 i: end to end on the real bench, the CPU twin as the GPU's stand-in ----------------------------------------------------------

namespace {

// A bench set up on a CPU scene, its decal table extracted as the engine does.
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name) {
        bench.setup(ecs, scene, textures);
        resync();
    }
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
    std::array<float, 3>  eye{};
    float                 nearPlane = 0.0f;
    u32                   width = 0, height = 0;
};

View viewOf(const DecalValidation& bench, u32 width, u32 height) {
    const CameraSetup setup = bench.getDefaultCamera();
    Camera camera(glm::radians(60.0f), static_cast<float>(width) / static_cast<float>(height), 0.05f, 1000.0f);
    aim(camera, setup.position, glm::normalize(setup.target - setup.position));
    View v;
    v.viewProjection = floatsOf(camera.getProjection() * camera.getView());
    v.eye = {camera.getPosition().x, camera.getPosition().y, camera.getPosition().z};
    v.nearPlane = camera.getNear();
    v.width = width;
    v.height = height;
    return v;
}

StandIn standIn(const std::vector<GPUDecal>& rows, const View& v, bool corrupt) {
    StandIn s;
    s.masks.assign(decalMaskWords(v.width, v.height), 0u);
    decalMasksOnCpu(rows, v.viewProjection, v.width, v.height, corrupt, s.rects, s.masks, s.counter);
    return s;
}

DecalCheckResult checkOf(const std::vector<GPUDecal>& rows, const View& v, const std::vector<u32>& masks, u32 counter) {
    DecalCheckInput in;
    in.rows = rows;
    in.viewProjection = v.viewProjection;
    in.eye = v.eye;
    in.nearPlane = v.nearPlane;
    in.width = v.width;
    in.height = v.height;
    in.masks = masks;
    in.counter = counter;
    return checkDecalMasks(in);
}

// Masks and counter rebuilt from (modified) rectangles with the shared integer function.
StandIn rebuilt(const std::array<DecalTileRect, DECAL_MAX>& rects, u32 count, const View& v) {
    StandIn s;
    s.rects = rects;
    s.masks.assign(decalMaskWords(v.width, v.height), 0u);
    const u32 tilesX = (v.width + 15) / 16, tilesY = (v.height + 15) / 16;
    for (u32 ty = 0; ty < tilesY; ++ty)
        for (u32 tx = 0; tx < tilesX; ++tx) {
            const DecalMaskPair m = decalTileMaskOf(s.rects.data(), count, tx, ty);
            const u32 index = ty * tilesX + tx;
            const size_t word = size_t{2} * static_cast<size_t>(index);
            s.masks[word] = m.lo;
            s.masks[word + 1] = m.hi;
            if ((m.lo | m.hi) != 0u) ++s.counter;
        }
    return s;
}

} // namespace

TEST_CASE("F16 37: decal-mask-64 passes the three tests at three sizes, the corrupt control fails") {
    Rig rig("decal-mask-64");
    REQUIRE(rig.table.rows.size() == 64);
    const u32 sizes[3][2] = {{1280, 720}, {1920, 1080}, {960, 540}};
    for (const auto& size : sizes) {
        const u32 w = size[0], h = size[1];
        CAPTURE(w);
        const View v = viewOf(rig.bench, w, h);
        const StandIn good = standIn(rig.table.rows, v, false);
        const DecalCheckResult pass = checkOf(rig.table.rows, v, good.masks, good.counter);
        CHECK(pass.missing == 0);
        CHECK(pass.outsideBand == 0);
        CHECK(pass.band == 0);
        CHECK(pass.pass());
        CHECK(pass.nonZeroTiles > 0);

        const StandIn bad = standIn(rig.table.rows, v, true);
        const DecalCheckResult fail = checkOf(rig.table.rows, v, bad.masks, bad.counter);
        MESSAGE("decal-mask-64 corrupt " << w << "x" << h << ": missing " << fail.missing << " outside-band " << fail.outsideBand << " band "
                                         << fail.band << " nonzero " << fail.nonZeroTiles << " counter " << fail.counter);
        CHECK_FALSE(fail.pass());
        if (w != 960) CHECK(fail.outsideBand > 0); // 1280x720 and 1920x1080; 960x540 is printed only
        CHECK(fail.counter == fail.nonZeroTiles);  // the counter counts the stored masks: the control fails by outside-band alone
    }
}

TEST_CASE("F16 37: decal-mask-64, band robustness of the check (1280x720)") {
    Rig rig("decal-mask-64");
    REQUIRE(rig.table.rows.size() == 64);
    const View v = viewOf(rig.bench, 1280, 720);
    const u32 tilesX = 80;
    const StandIn base = standIn(rig.table.rows, v, false);
    const auto nonEmpty = [](const DecalTileRect& r) { return r.x1 > r.x0 && r.y1 > r.y0; };
    u32 populated = 0;
    for (const DecalTileRect& r : base.rects) populated += nonEmpty(r) ? 1u : 0u;
    // 62 of the 64 table rows have a non-empty rectangle: two boxes of the 8 x 8 grid project outside the frustum at 1280x720 (the
    // brief review's independent double-precision estimate, reproduced by this stand-in).  The outermost boxes i = 0 and i = 7 of the
    // row nearest the camera (j = 7) are k = 56 and k = 63.
    CHECK(populated == 62);
    std::vector<u32> emptyRows;
    for (u32 k = 0; k < DECAL_MAX; ++k)
        if (!nonEmpty(base.rects[k])) emptyRows.push_back(k);
    MESSAGE("decal-mask-64 empty rectangles at 1280x720: " << (emptyRows.empty() ? 0u : emptyRows.front()) << " .. "
                                                           << (emptyRows.empty() ? 0u : emptyRows.back()));
    REQUIRE(emptyRows.size() == 2);
    CHECK(emptyRows[0] == 56);
    CHECK(emptyRows[1] == 63);

    // x1 grown by one tile: a superset, inside the band.
    {
        std::array<DecalTileRect, DECAL_MAX> rects = base.rects;
        for (DecalTileRect& r : rects)
            if (nonEmpty(r) && r.x1 < tilesX) ++r.x1;
        const StandIn s = rebuilt(rects, 64, v);
        const DecalCheckResult r = checkOf(rig.table.rows, v, s.masks, s.counter);
        CHECK(r.pass());
        CHECK(r.missing == 0);
        CHECK(r.band > 0);
    }
    // x1 shrunk by one tile, and by two: only band tiles differ (missing bits may appear: not asserted).
    for (u32 shrink : {1u, 2u}) {
        CAPTURE(shrink);
        std::array<DecalTileRect, DECAL_MAX> rects = base.rects;
        for (DecalTileRect& r : rects)
            if (nonEmpty(r)) r.x1 = r.x1 >= r.x0 + shrink ? r.x1 - shrink : r.x0;
        const StandIn s = rebuilt(rects, 64, v);
        const DecalCheckResult r = checkOf(rig.table.rows, v, s.masks, s.counter);
        CHECK(r.outsideBand == 0);
    }
    // x1 shrunk by three on every rectangle at least 5 tiles wide and tall: an inner tile loses its bit.
    {
        std::array<DecalTileRect, DECAL_MAX> rects = base.rects;
        u32 shrunk = 0;
        for (DecalTileRect& r : rects)
            if (r.x1 >= r.x0 + 5 && r.y1 >= r.y0 + 5) {
                r.x1 -= 3;
                ++shrunk;
            }
        MESSAGE("decal-mask-64 shrink-by-three rectangles: " << shrunk);
        CHECK(shrunk > 0);
        const StandIn s = rebuilt(rects, 64, v);
        const DecalCheckResult r = checkOf(rig.table.rows, v, s.masks, s.counter);
        CHECK(r.outsideBand > 0);
    }
    // A counter off by one: a failure with nothing else wrong.
    {
        const DecalCheckResult r = checkOf(rig.table.rows, v, base.masks, base.counter + 1);
        CHECK_FALSE(r.pass());
        CHECK(r.missing == 0);
        CHECK(r.outsideBand == 0);
    }
}

TEST_CASE("F16 37: decal-mask-near, behind and appear") {
    {
        Rig rig("decal-mask-near");
        REQUIRE(rig.table.rows.size() == 1);
        const View v = viewOf(rig.bench, 1280, 720);
        const StandIn s = standIn(rig.table.rows, v, false);
        const DecalCheckResult r = checkOf(rig.table.rows, v, s.masks, s.counter);
        CHECK(r.pass());
        CHECK(r.nonZeroTiles == 3600);
        CHECK(s.counter == 3600);
    }
    {
        Rig rig("decal-mask-behind");
        REQUIRE(rig.table.rows.size() == 1);
        const View v = viewOf(rig.bench, 1280, 720);
        const StandIn s = standIn(rig.table.rows, v, false);
        const DecalCheckResult r = checkOf(rig.table.rows, v, s.masks, s.counter);
        CHECK(r.pass());
        CHECK(r.nonZeroTiles == 0);
        CHECK(s.counter == 0);
    }
    {
        Rig appear("decal-mask-appear");
        CHECK(appear.table.rows.empty());
        appear.update(60);
        CHECK(appear.table.rows.empty());
        appear.update(1);
        REQUIRE(appear.table.rows.size() == 1);
        Rig sixtyFour("decal-mask-64");
        REQUIRE(sixtyFour.table.rows.size() == 64);
        CHECK(std::memcmp(&appear.table.rows[0], &sixtyFour.table.rows[0], sizeof(GPUDecal)) == 0);
        appear.update(39);
        CHECK(appear.table.rows.size() == 1);
        CHECK(appear.bench.decals().size() == 1);
    }
}

namespace {

// The EXPECTED geometry of the cost rig (the ticket's literals, typed here) compared with the rig: for every k = 8 j + i the box derived
// from the table row (centre, half extents of its axis-aligned box) equals the literal rectangle within 1e-5 m, and the default camera
// is exactly (0, 1, 5) -> (0, 1, 0).  `ySpacing` is the literal vertical centre spacing (0.6415); the control passes another value.
// Returns the number of mismatching rows plus one for a wrong camera.
u32 costRigMismatches(const Rig& rig, double ySpacing) {
    u32 bad = 0;
    const CameraSetup camera = rig.bench.getDefaultCamera();
    if (camera.position != glm::vec3(0.0f, 1.0f, 5.0f) || camera.target != glm::vec3(0.0f, 1.0f, 0.0f)) ++bad;
    if (rig.table.rows.size() != 64) return bad + 64;
    for (u32 j = 0; j < 8; ++j) {
        for (u32 i = 0; i < 8; ++i) {
            const DecalMat4 box = decalBoxToWorld(rig.table.rows[j * 8 + i]);
            const double centre[3] = {box.m[12], box.m[13], box.m[14]};
            const double expectedCentre[3] = {(static_cast<double>(i) - 3.5) * 1.2830, 2.81 + (static_cast<double>(j) - 3.5) * ySpacing, -3.0};
            const double expectedHalf[3] = {0.5132, 0.288675, 0.25};
            bool ok = true;
            for (size_t a = 0; a < 3; ++a) {
                const double half = 0.5 * std::sqrt(static_cast<double>(box.m[4 * a]) * box.m[4 * a] + static_cast<double>(box.m[4 * a + 1]) * box.m[4 * a + 1] +
                                                    static_cast<double>(box.m[4 * a + 2]) * box.m[4 * a + 2]);
                ok = ok && std::abs(centre[a] - expectedCentre[a]) <= 1e-5 && std::abs(half - expectedHalf[a]) <= 1e-5;
            }
            if (!ok) ++bad;
        }
    }
    return bad;
}

} // namespace

TEST_CASE("F16 37: cost-decals covers 25 % of a 1920x1080 frame with 64 decals of 8100 pixels") {
    Rig rig("cost-decals");
    REQUIRE(rig.table.rows.size() == 64);
    for (const GPUDecal& row : rig.table.rows) CHECK(row.flags == 63);
    // The rig is the expected geometry; the control: a copy of the expected table with one centre spacing changed (0.6415 -> 0.6145)
    // must be seen as a mismatch (it failed with 64 mismatching rows when first run as the real comparison).
    CHECK(costRigMismatches(rig, 0.6415) == 0);
    CHECK(costRigMismatches(rig, 0.6145) > 0);

    Camera camera(glm::radians(60.0f), 1920.0f / 1080.0f, 0.05f, 1000.0f);
    aim(camera, {0.0f, 1.0f, 5.0f}, {0.0f, 0.0f, -1.0f});
    const DecalRayBasis basis = decalRayBasis(glm::inverse(viewProjectionOf(camera)), 1920, 1080);
    const glm::dvec3 eye(camera.getPosition());
    std::array<u32, 64> counts{};
    u64 total = 0;
    for (u32 y = 0; y < 1080; ++y) {
        for (u32 x = 0; x < 1920; ++x) {
            const glm::dvec3 ray = rayOf(basis, x, y);
            if (!(ray.z < 0.0)) continue;
            const double t = (-3.0 - eye.z) / ray.z;
            const double hx = eye.x + t * ray.x, hy = eye.y + t * ray.y;
            const int i = static_cast<int>(std::lround(hx / 1.2830 + 3.5));
            const int j = static_cast<int>(std::lround((hy - 2.81) / 0.6415 + 3.5));
            if (i < 0 || i > 7 || j < 0 || j > 7) continue;
            const double cx = (i - 3.5) * 1.2830, cy = 2.81 + (j - 3.5) * 0.6415;
            if (std::abs(hx - cx) > 0.5132 || std::abs(hy - cy) > 0.288675) continue;
            ++counts[static_cast<size_t>(j) * 8u + static_cast<size_t>(i)];
            ++total;
        }
    }
    for (u32 k = 0; k < 64; ++k) {
        CAPTURE(k);
        CHECK(counts[k] >= 7973);
        CHECK(counts[k] <= 8228);
    }
    CHECK(std::abs(static_cast<double>(total) - 518400.0) <= 5184.0);

    Rig background("cost-decals/bg=1");
    CHECK(background.table.rows.empty());
}

TEST_CASE("F16 37: the decal bench names, the declared environment and the unknown forms") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 38b1 / 38b2 / 42 / 38c / 39 / 41: 37's five, 38b1's seventeen, 38b2's four, 42's decal-clip, 38c's two, 39's seven, 41's eighteen; 40's twelve follow
    CHECK(names[0] == "decal-mask-64");
    CHECK(names[1] == "decal-mask-near");
    CHECK(names[2] == "decal-mask-behind");
    CHECK(names[3] == "decal-mask-appear");
    CHECK(names[4] == "cost-decals");
    for (const char* valid : {"decal-mask-64", "decal-mask-near", "decal-mask-behind", "decal-mask-appear", "cost-decals", "cost-decals/bg=1"}) {
        CAPTURE(valid);
        CHECK(DecalValidation::validScenario(valid));
        CHECK(materialScenario(valid).family == ScenarioFamily::Decal);
        CHECK_NOTHROW((void)DecalValidation(std::string(valid)));
    }
    for (const char* invalid : {"", "decal-mask", "decal-mask-64/bg=1", "decal-mask-64-1080", "cost-decals/bg=2", "cost-decals/bg", "cost-decals/x=1",
                                "cost-decals/bg=1/bg=1", "oit-backdrop", "particles-pool"}) {
        CAPTURE(invalid);
        CHECK_FALSE(DecalValidation::validScenario(invalid));
        CHECK_FALSE(materialScenario(invalid).family == ScenarioFamily::Decal);
    }
    CHECK_THROWS_AS((void)DecalValidation::spec("decal-mask-64/bg=1"), std::invalid_argument);
    CHECK(DecalValidation::environmentRadiance("cost-decals") == 0.5f);
    CHECK(DecalValidation::environmentRadiance("cost-decals/bg=1") == 0.5f);
    CHECK(DecalValidation::environmentRadiance("decal-mask-64") == 0.0f);
    CHECK(DecalValidation::environmentRadiance("unknown") == 0.0f);
    CHECK(materialScenario("cost-decals").environment == 0.5f);
    CHECK(materialScenario("cost-decals/bg=1").environment == 0.5f);
    CHECK(DecalValidation("decal-mask-64").assetSource() == std::string("procedural-decal-validation-v1"));
    CHECK(std::string(DecalValidation("decal-mask-near").getName()) == "Decal validation: decal-mask-near");
}

// ---- 13 d: the kernels' source -----------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash continuations).
// Newlines are kept.  (The stripper of tests/test_particle_math.cpp.)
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

// What the kernels' code must not contain: a floating-point type or library call, a division, an unbounded loop, more than the one
// `for` of the matrix copy.  Every floating-point operation of the pass is a call of decal_math.h.
std::vector<std::string> shaderViolations(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    if (code.find('/') != std::string::npos) found.push_back("operator /");
    for (const char* word : {"float", "half", "double", "fma", "sqrt", "precise", "fast", "exp", "exp2", "log", "pow", "sin", "cos", "floor",
                             "ceil", "round", "fract", "mix", "normalize", "length", "dot", "abs", "fabs", "while", "do"})
        if (wordCount(code, word) != 0) found.push_back(word);
    if (wordCount(code, "for") != 1) found.push_back("for count");
    return found;
}

} // namespace

TEST_CASE("F16 37: the decal kernels contain no floating-point type, no division, no library call and one bounded loop") {
    const std::string source = readSource("shaders/decals.metal");
    const std::string code = stripNonCode(source);
    CHECK(wordCount(code, "kernel") == 3); // F16 ticket 41: decal_rows_resolve
    CHECK(code.find("kernel void decal_rects(") != std::string::npos);
    CHECK(code.find("kernel void decal_tile_mask(") != std::string::npos);
    CHECK(shaderViolations(source).empty());
    CHECK(source.find("static_assert(sizeof(GPUDecal) == 128") != std::string::npos);
    CHECK(source.find("static_assert(sizeof(GPUDecalFrame) == 80") != std::string::npos);
    CHECK(source.find("static_assert(sizeof(DecalTileRect) == 16") != std::string::npos);
}

TEST_CASE("F16 37: the kernel scan flags its canaries") {
    CHECK_FALSE(shaderViolations("void f() { for (;;) {} int a = x / 2; }").empty());
    CHECK_FALSE(shaderViolations("void f() { for (;;) {} float y = 0; }").empty());
    CHECK_FALSE(shaderViolations("void f() { for (;;) {} while (true) {} }").empty());
    CHECK_FALSE(shaderViolations("void f() { int a = 1; }").empty()); // no `for` at all
    CHECK_FALSE(shaderViolations("void f() { for (;;) {} for (;;) {} }").empty());
    CHECK(shaderViolations("void f() { for (;;) {} } // float / while (").empty()); // a comment is not code
}

// ---- 13 j: the launcher ------------------------------------------------------------------------------------------------------------

namespace {

// An option of a rig line replaces the same option of BASE in place, a new one is appended (the rule frozen by the brief).
std::vector<std::string> applyOverride(std::vector<std::string> args, const std::vector<std::string>& override) {
    for (size_t i = 0; i < override.size();) {
        const std::string& option = override[i];
        const bool hasValue = i + 1 < override.size() && override[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(args.begin(), args.end(), option);
        if (at == args.end()) {
            args.push_back(option);
            if (hasValue) args.push_back(override[i + 1]);
        } else if (hasValue) {
            *(at + 1) = override[i + 1];
        }
        i += hasValue ? 2 : 1;
    }
    return args;
}

std::vector<std::string> rigCommand(const std::vector<std::string>& override) {
    std::vector<std::string> a = applyOverride(baseArgs(), override);
    a.push_back("--report");
    a.push_back("out/report.json");
    return a;
}

} // namespace

TEST_CASE("F16 37: the twelve rig commands and the control are accepted") {
    struct Rig12 {
        const char*              key;
        std::vector<std::string> override;
    };
    const std::vector<Rig12> rigs = {
        {"mask-64", {}},
        {"mask-64-1080", {"--resolution", "1920x1080"}},
        {"near", {"--material-scenario", "decal-mask-near"}},
        {"behind", {"--material-scenario", "decal-mask-behind"}},
        {"appear", {"--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "64"}},
        {"apple9", {"--force-family", "apple9"}},
        {"async", {"--debug-async-compute"}},
        {"transients", {"--debug-graph-transients"}},
        {"temporal", {"--post", "--upscaler", "temporal"}},
        {"resize", {"--resize-every", "20"}},
        {"scale", {"--post", "--upscaler", "native", "--render-scale", "0.75"}},
        {"control mask", {"--debug-decals-corrupt", "mask"}},
    };
    for (const Rig12& rig : rigs) {
        CAPTURE(rig.key);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(rigCommand(rig.override), o, error);
        CAPTURE(error);
        CHECK(ok);
        if (ok) CHECK(o.debugDecals == 1);
    }
    // appear-nosync: the token --pipeline-sync REMOVED, --no-pipeline-archive appended.
    {
        std::vector<std::string> a = rigCommand({"--material-scenario", "decal-mask-appear", "--warmup", "64", "--frames", "64", "--no-pipeline-archive"});
        a.erase(std::remove(a.begin(), a.end(), std::string("--pipeline-sync")), a.end());
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(a, o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    // The control mask rig carries the corrupt kind.
    {
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs(rigCommand({"--debug-decals-corrupt", "mask"}), o, error));
        CHECK(o.debugDecalsCorrupt == DECAL_CORRUPT_MASK);
    }
}

TEST_CASE("F16 37: the cost arms are accepted, the declared environment needs --lighting-denoise custom, unknown forms are refused") {
    for (const char* scenario : {"cost-decals", "cost-decals/bg=1"}) {
        CAPTURE(scenario);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(costArgs(scenario), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    // Mode U (--lighting-denoise off, --reflections off) with the 0.5 environment of cost-decals: refused, and the message names the fix.
    {
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(withScenario("cost-decals"), o, error));
        CHECK(error.find("--lighting-denoise custom") != std::string::npos);
    }
    // Control: the same command with a scenario that declares environment 0 is accepted.
    {
        LaunchOptions o;
        std::string error;
        CHECK(parseArgs(withScenario("decal-mask-64"), o, error));
    }
    for (const char* scenario : {"decal-mask-64/bg=1", "cost-decals/bg=2", "decal-mask-64-1080"}) {
        CAPTURE(scenario);
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(withScenario(scenario), o, error));
        CHECK(error.find("unknown scenario") != std::string::npos);
    }
}
