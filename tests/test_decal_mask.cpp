// F16 ticket 37: the decal tile mask pass.  Portable doctests (no GPU): the launcher accepts the rig commands, the maths
// additions of decal_math.h, the portable side of the pass (renderer/decal_mask.*), the exact coverage check
// (renderer/decal_coverage.*) and the decal bench.  Every literal is typed from the ticket or the brief, never produced by the
// code under test.
#include "core/launch_options.h"
#include "renderer/decal_coverage.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/f16_names.h"
#include "renderer/scene_store.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/material_validation.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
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

std::vector<std::string> withScenario(std::string scenario) {
    std::vector<std::string> a = baseArgs();
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == "--material-scenario") a[i + 1] = std::move(scenario);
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
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) out[static_cast<size_t>(c * 4 + r)] = m[c][r];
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
    shape.maskBytes = 7200u * 4u;
    shape.rectBytes = 64u * 16u;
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
    CHECK(MaterialValidation::environmentRadiance("cost-decals") == 0.5f);
    CHECK(MaterialValidation::environmentRadiance("decal-mask-64") == 0.0f);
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
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) vp[c][r] = in.viewProjection[static_cast<size_t>(c * 4 + r)];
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
