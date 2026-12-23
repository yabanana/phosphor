#include <doctest/doctest.h>
#include "testbench/material_validation.h"
#include "testbench/transmission_validation.h"
#include "testbench/scenario_catalogue.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "null_texture_manager.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <utility>
using namespace phosphor;

namespace {
std::vector<std::string> runnerKeys() {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/tools/f15_check.py");
    std::stringstream text;
    text << in.rdbuf();
    const std::string source = text.str();
    const size_t start = source.find("SCENARIOS = {"), end = source.find("\nGPU_PROCESS", start);
    std::vector<std::string> keys;
    if (start == std::string::npos || end == std::string::npos) return keys;
    const std::string block = source.substr(start, end - start);
    const std::regex key(R"re(\n    "(transmission-[a-z0-9-]+(@[a-z]+)?)": \{)re");
    for (std::sregex_iterator it(block.begin(), block.end(), key), last; it != last; ++it) keys.push_back((*it)[1]);
    return keys;
}
} // namespace

TEST_CASE("F15.3 ticket 13: the transmission scenarios are exactly the declared names (eight, ticket 19 adds the combinations)") {
    const auto names = TransmissionValidation::scenarios();
    CHECK(names.size() == 11);
    for (auto name : {"transmission-roughness-ior", "transmission-attenuation", "transmission-factor-tint", "transmission-thin-volume",
                      "transmission-single-sided", "transmission-glass-behind-glass", "transmission-emissive-panel", "transmission-rtoff",
                      "transmission-rtoff-combinations", "transmission-tinted-bodies", "transmission-thin-rough"}) {
        CHECK(TransmissionValidation::validScenario(name));
        CHECK_FALSE(MaterialValidation::validScenario(name)); // a separate bench class, not a grid scenario
    }
    CHECK_FALSE(TransmissionValidation::validScenario("base-grid-sun"));
    CHECK_THROWS(TransmissionValidation{"unknown"});
    // The declared environment is reachable through the shared --material-scenario helper.
    for (auto name : names) CHECK(materialScenario(name).environment == 0.5f);
}

TEST_CASE("F15.3 ticket 13: the bench and the runner (tools/f15_check.py) list the same transmission scenarios") {
    const auto keys = runnerKeys();
    REQUIRE_FALSE(keys.empty());
    std::set<std::string> runner;
    for (const auto& key : keys) runner.insert(key.substr(0, key.find('@')));
    std::set<std::string> bench;
    for (auto name : TransmissionValidation::scenarios()) bench.insert(std::string(name));
    CHECK(runner == bench);
}

TEST_CASE("F15.3 ticket 13: glass objects carry exact factors, the transmission/volume/ior blocks and no textures") {
    for (auto name : TransmissionValidation::scenarios()) {
        ECS ecs;
        GpuScene scene;
        test::NullTextureManager textures;
        TransmissionValidation f{std::string(name)};
        f.setup(ecs, scene, textures);
        const auto& s = TransmissionValidation::spec(name);
        REQUIRE(f.glass().size() == s.glass.size());
        CHECK_FALSE(s.glass.empty());
        for (size_t k = 0; k < s.glass.size(); ++k) {
            const GlassObject& g = s.glass[k];
            const auto& m = std::as_const(ecs).getComponent<MaterialComponent>(f.glass()[k]);
            REQUIRE(m.extension);
            REQUIRE(m.extension->transmission);
            REQUIRE(m.extension->volume);
            REQUIRE(m.extension->specular);
            CHECK(m.extension->transmission->factor == g.transmission);
            CHECK(m.extension->specular->ior == g.ior);
            CHECK(m.extension->volume->thickness == g.thickness);
            CHECK(m.extension->volume->attenuationDistance == g.attenuationDistance);
            for (int c = 0; c < 3; ++c) CHECK(m.extension->volume->attenuationColor[c] == g.attenuationColor[c]);
            // transmission > 0 is the Transmission bit, thickness > 0 the Volume bit (thin-walled = no Volume bit).
            const u32 mask = featureMask(*m.extension);
            CHECK(((mask & featureBit(MaterialFeature::Transmission)) != 0) == (g.transmission > 0.0f));
            CHECK(((mask & featureBit(MaterialFeature::Volume)) != 0) == (g.thickness > 0.0f));
            CHECK(m.baseColorFactor == glm::vec4(g.baseColor, 1.0f));
            CHECK(m.metallicFactor == 0.0f);
            CHECK(m.roughnessFactor == g.roughness);
            CHECK(m.doubleSided == g.doubleSided);
            CHECK(m.baseColorTexIndex == INVALID_TEXTURE_INDEX);
            CHECK(m.normalTexIndex == INVALID_TEXTURE_INDEX);
            CHECK(m.metallicRoughnessTexIndex == INVALID_TEXTURE_INDEX);
            CHECK(m.emissiveFactor == glm::vec3(0.0f));
            // Spec ranges of KHR_materials_transmission/volume/ior.
            CHECK(g.transmission >= 0.0f);
            CHECK(g.transmission <= 1.0f);
            CHECK(g.ior >= 1.0f);
            for (int c = 0; c < 3; ++c) {
                CHECK(g.attenuationColor[c] > 0.0f); // a zero channel would be an infinite absorption coefficient
                CHECK(g.attenuationColor[c] <= 1.0f);
            }
        }
        f.teardown(ecs, scene);
        CHECK(f.glass().empty());
    }
}

TEST_CASE("F15.3 ticket 13: nothing diffuse sits behind the glass (gating policy: emitters and the environment only)") {
    for (auto name : TransmissionValidation::scenarios()) {
        ECS ecs;
        GpuScene scene;
        test::NullTextureManager textures;
        TransmissionValidation f{std::string(name)};
        f.setup(ecs, scene, textures);
        const auto& s = TransmissionValidation::spec(name);
        size_t expected = 0;
        if (s.backdrop == TransmissionScenarioSpec::Backdrop::Checker)
            expected = size_t(TransmissionValidation::CheckerColumns * TransmissionValidation::CheckerRows / 2);
        if (s.backdrop == TransmissionScenarioSpec::Backdrop::Panels) expected = s.panels.size();
        CHECK(f.emitters().size() == expected);
        for (EntityID e : f.emitters()) {
            const auto& m = std::as_const(ecs).getComponent<MaterialComponent>(e);
            CHECK(m.baseColorFactor == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)); // no diffuse base to light through the glass
            CHECK(m.emissiveFactor == glm::vec3(s.emission));
            CHECK_FALSE(m.extension);
            CHECK(m.emissiveTexIndex == INVALID_TEXTURE_INDEX);
            // The emitters sit behind every glass object (the camera looks down -Z).
            const auto& t = std::as_const(ecs).getComponent<TransformComponent>(e);
            for (const GlassObject& g : s.glass) CHECK(t.worldMatrix[3].z < g.center.z - 0.3f);
        }
        if (s.backdrop == TransmissionScenarioSpec::Backdrop::None) CHECK(f.emitters().empty());
        CHECK(s.environment == 0.5f);
        f.teardown(ecs, scene);
    }
}

TEST_CASE("F15.3 ticket 13: declared fixture numbers are pinned (tools/test_f15_check.py and the reference tests mirror them)") {
    const auto& grid = TransmissionValidation::spec("transmission-roughness-ior");
    REQUIRE(grid.glass.size() == 12);
    std::set<float> roughness, ior;
    for (const auto& g : grid.glass) {
        roughness.insert(g.roughness);
        ior.insert(g.ior);
        CHECK(g.thickness > 0.0f);
        CHECK(g.transmission == 1.0f);
        CHECK(g.baseColor == glm::vec3(1.0f));
        CHECK(std::isinf(g.attenuationDistance)); // no absorption: a pure refracting volume
    }
    CHECK(roughness == std::set<float>{0.0f, 0.1f, 0.3f, 0.6f});
    CHECK(ior == std::set<float>{1.33f, 1.5f, 2.0f});
    const auto& atten = TransmissionValidation::spec("transmission-attenuation");
    CHECK(atten.glass.size() == 6);
    std::set<float> distances;
    for (const auto& g : atten.glass) distances.insert(g.attenuationDistance);
    CHECK(distances == std::set<float>{0.6f, 1.2f, 3.0f});
    // Factor x tint: factors 1 and 0.5 on panes (thin) and slabs (volume), a tinted base on the panes only.
    const auto& factor = TransmissionValidation::spec("transmission-factor-tint");
    CHECK(factor.glass.size() == 8);
    int tinted = 0, half = 0;
    for (const auto& g : factor.glass) {
        if (g.shape == GlassObject::Shape::Pane) {
            CHECK(g.thickness == 0.0f); // thin-walled, one crossing
            tinted += g.baseColor != glm::vec3(1.0f);
        } else {
            CHECK(g.shape == GlassObject::Shape::Cube);
            CHECK(g.thickness > 0.0f);
            CHECK(g.baseColor == glm::vec3(1.0f)); // the tint of a two-crossing volume is ambiguous: not gated
        }
        half += g.transmission == 0.5f;
    }
    CHECK(tinted == 2);
    CHECK(half == 4);
    // Single-sided closed meshes: no double-sided material, a closed volume each.
    for (const auto& g : TransmissionValidation::spec("transmission-single-sided").glass) {
        CHECK_FALSE(g.doubleSided);
        CHECK(g.thickness > 0.0f);
        CHECK(g.shape != GlassObject::Shape::Pane);
    }
    // Thin vs volume: exactly one thin-walled sphere.
    int thin = 0;
    for (const auto& g : TransmissionValidation::spec("transmission-thin-volume").glass) thin += g.thickness == 0.0f;
    CHECK(thin == 1);
    // Glass behind glass: some pair of objects overlaps on the screen with one behind the other.
    const auto& gbg = TransmissionValidation::spec("transmission-glass-behind-glass");
    bool overlap = false;
    for (size_t a = 0; a < gbg.glass.size(); ++a)
        for (size_t b = 0; b < gbg.glass.size(); ++b)
            if (a != b && gbg.glass[a].center.z > gbg.glass[b].center.z + 0.5f &&
                std::abs(gbg.glass[a].center.x - gbg.glass[b].center.x) < 1.0f && std::abs(gbg.glass[a].center.y - gbg.glass[b].center.y) < 1.0f)
                overlap = true;
    CHECK(overlap);
    // Emissive panels: smaller than their pane so both the panel and the environment are seen through the glass.
    const auto& panel = TransmissionValidation::spec("transmission-emissive-panel");
    REQUIRE(panel.panels.size() == panel.glass.size());
    for (size_t k = 0; k < panel.glass.size(); ++k) {
        CHECK(panel.glass[k].thickness == 0.0f);
        // On the screen: the panel (half width .z, farther from the camera) is narrower than the pane's half width.
        const float paneDepth = panel.cameraDistance - panel.glass[k].center.z, panelDepth = panel.cameraDistance - TransmissionValidation::PanelZ;
        CHECK(panel.panels[k].z * paneDepth / panelDepth < 0.5f * panel.glass[k].scale.x);
        CHECK(panel.panels[k].x == panel.glass[k].center.x);
    }
    CHECK(panel.emission == 3.0f);
    // --rt off: no backdrop, rows factor 1 and 0.5.
    const auto& off = TransmissionValidation::spec("transmission-rtoff");
    CHECK(off.backdrop == TransmissionScenarioSpec::Backdrop::None);
    CHECK(off.glass.size() == 8);
}

TEST_CASE("F15 closure ticket 13: the tinted-bodies and thin-rough fixtures pin their numbers") {
    const auto& bodies = TransmissionValidation::spec("transmission-tinted-bodies");
    REQUIRE(bodies.glass.size() == 6);
    int thin = 0, solids = 0;
    for (const GlassObject& g : bodies.glass) {
        // every body carries the tint (the tint rule matters only for tinted solids); the thin-walled sphere (two walls) a lighter one
        CHECK(g.baseColor == (g.thickness > 0.0f ? glm::vec3(0.9f, 0.55f, 0.25f) : glm::vec3(0.95f, 0.8f, 0.6f)));
        CHECK(g.transmission == 1.0f);
        (g.thickness > 0.0f ? solids : thin)++;
    }
    CHECK(solids == 5);
    CHECK(thin == 1);
    CHECK(bodies.glass[1].roughness == 0.3f); // the rough solid
    const auto& rough = TransmissionValidation::spec("transmission-thin-rough");
    REQUIRE(rough.glass.size() == 9);
    for (const GlassObject& g : rough.glass) {
        CHECK(g.thickness == 0.0f); // every object is thin-walled
        CHECK(g.roughness >= 0.1f);
    }
    CHECK(rough.glass[8].transmission == 0.5f);
}

TEST_CASE("F15.3 ticket 13: the camera frames every glass object and the backdrop covers what is seen through it") {
    for (auto name : TransmissionValidation::scenarios()) {
        const auto& s = TransmissionValidation::spec(name);
        TransmissionValidation f{std::string(name)};
        const auto camera = f.getDefaultCamera();
        CHECK(camera.position == glm::vec3(s.cameraTarget.x, s.cameraTarget.y, s.cameraTarget.z + s.cameraDistance));
        CHECK_FALSE(camera.orbit);
        const float halfV = std::tan(glm::radians(30.0f)), halfH = halfV * 16.0f / 9.0f;
        for (const auto& g : s.glass) {
            const float depth = camera.position.z - g.center.z;
            const float extent = 0.5f * std::max({g.scale.x, g.scale.y, g.scale.z}) * 1.8f; // cube/pane diagonal bound
            const float radius = g.shape == GlassObject::Shape::Sphere ? TransmissionValidation::SphereRadius : extent;
            CHECK(std::abs(g.center.x - camera.target.x) + radius < halfH * depth);
            CHECK(std::abs(g.center.y - camera.target.y) + radius < halfV * depth);
        }
        // The checkerboard spans the screen region behind the glass at its plane.
        if (s.backdrop == TransmissionScenarioSpec::Backdrop::Checker) {
            const float x0 = TransmissionValidation::CheckerOriginX, x1 = x0 + TransmissionValidation::CheckerColumns * TransmissionValidation::CellSize;
            const float y0 = TransmissionValidation::CheckerOriginY, y1 = y0 + TransmissionValidation::CheckerRows * TransmissionValidation::CellSize;
            for (const auto& g : s.glass) {
                CHECK(g.center.x > x0);
                CHECK(g.center.x < x1);
                CHECK(g.center.y - 0.5f > y0);
                CHECK(g.center.y + 0.5f < y1);
            }
        }
    }
}


TEST_CASE("F15.3 ticket 19: transmission-rtoff-combinations carries iridescence and diffuse transmission next to the transmission") {
    const auto& s = TransmissionValidation::spec("transmission-rtoff-combinations");
    CHECK(s.backdrop == TransmissionScenarioSpec::Backdrop::None);
    REQUIRE(s.glass.size() == 8);  // rows: factor 1, 0.5; columns: film thin, film + volume, diffuse transmission thin, all three
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    TransmissionValidation f{"transmission-rtoff-combinations"};
    f.setup(ecs, scene, textures);
    for (size_t k = 0; k < s.glass.size(); ++k) {
        const GlassObject& g = s.glass[k];
        const size_t row = k / 4, column = k % 4;
        CHECK(g.transmission == (row == 0 ? 1.0f : 0.5f));
        CHECK(g.baseColor == glm::vec3(0.9f, 0.55f, 0.25f));
        CHECK(g.roughness == 0.1f);
        CHECK((g.thickness > 0.0f) == (column == 1 || column == 3));
        CHECK((g.iridescenceFactor > 0.0f) == (column != 2));
        CHECK((g.diffuseTransmission > 0.0f) == (column >= 2));
        const auto& m = std::as_const(ecs).getComponent<MaterialComponent>(f.glass()[k]);
        REQUIRE(m.extension);
        CHECK(bool(m.extension->iridescence) == (g.iridescenceFactor > 0.0f));
        CHECK(bool(m.extension->subsurface) == (g.diffuseTransmission > 0.0f));
        const u32 mask = featureMask(*m.extension);
        CHECK(((mask & featureBit(MaterialFeature::Iridescence)) != 0) == (g.iridescenceFactor > 0.0f));
        CHECK(((mask & featureBit(MaterialFeature::Subsurface)) != 0) == (g.diffuseTransmission > 0.0f));
        CHECK((mask & featureBit(MaterialFeature::Transmission)) != 0);
        if (m.extension->subsurface) {
            CHECK(m.extension->subsurface->mode == SubsurfaceMode::Thin);
            CHECK(m.extension->subsurface->weight == g.diffuseTransmission);
        }
        if (m.extension->iridescence) {
            CHECK(m.extension->iridescence->factor == 1.0f);
            CHECK(m.extension->iridescence->thicknessMax > 0.0f);
        }
    }
    f.teardown(ecs, scene);
}

TEST_CASE("RF 28 fixture: transmission-rtoff-layered is a white furnace of coat, sheen, both and thin subsurface on thin and closed glass") {
    const std::string name = "transmission-rtoff-layered";
    REQUIRE(TransmissionValidation::validScenario(name));
    CHECK(materialScenario(name).environment == 1.0f);
    const auto& s = TransmissionValidation::spec(name);
    CHECK(s.backdrop == TransmissionScenarioSpec::Backdrop::None);
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    TransmissionValidation f{name};
    f.setup(ecs, scene, textures);
    REQUIRE(f.glass().size() == 8);
    for (size_t k = 0; k < 8; ++k) {
        CAPTURE(k);
        const size_t column = k % 4;
        const auto& material = std::as_const(ecs).getComponent<MaterialComponent>(f.glass()[k]);
        CHECK(material.baseColorFactor == glm::vec4(1.0f));
        REQUIRE(material.extension);
        const MaterialDescription& m = *material.extension;
        CHECK((m.volume->thickness > 0.0f) == (k >= 4));
        CHECK(m.transmission->factor == (column == 3 ? 0.5f : 1.0f));
        REQUIRE(bool(m.clearcoat) == (column == 0 || column == 2));
        if (m.clearcoat) CHECK(m.clearcoat->factor == 1.0f);
        REQUIRE(bool(m.sheen) == (column == 1 || column == 2));
        if (m.sheen) CHECK(m.sheen->color == std::array<float, 3>{1.0f, 1.0f, 1.0f});
        REQUIRE(bool(m.subsurface) == (column == 3));
        if (m.subsurface) CHECK(m.subsurface->weight == 1.0f);
    }
    f.teardown(ecs, scene);
}

TEST_CASE("F15.1 ticket 13: --transmission-motion is a deterministic camera orbit plus a moving emissive panel; off = the static fixture") {
    const std::string name = "transmission-roughness-ior";
    const auto& s = TransmissionValidation::spec(name);
    {   // Off: nothing moves, no scripted camera, no extra entity (the gated static fixtures are untouched).
        ECS ecs;
        GpuScene scene;
        test::NullTextureManager textures;
        TransmissionValidation f{name};
        f.setup(ecs, scene, textures);
        glm::vec3 p, t;
        bool cut = true;
        CHECK_FALSE(f.scriptedCamera(1.0, p, t, cut));
        CHECK_FALSE(cut);
        CHECK(f.movingPanel() == INVALID_ENTITY);
        f.update(1.0f, ecs);
        f.teardown(ecs, scene);
    }
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    TransmissionValidation f{name, true};
    f.setup(ecs, scene, textures);
    REQUIRE(f.movingPanel() != INVALID_ENTITY);
    CHECK(f.emitters().size() == size_t(TransmissionValidation::CheckerColumns * TransmissionValidation::CheckerRows / 2)); // backdrop unchanged
    // The panel: purely emissive, dynamic, behind every glass object, in front of the checkerboard.
    const auto& material = std::as_const(ecs).getComponent<MaterialComponent>(f.movingPanel());
    CHECK(material.baseColorFactor == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    CHECK(material.emissiveFactor == glm::vec3(s.emission * TransmissionValidation::PanelEmissionScale));
    CHECK_FALSE(std::as_const(ecs).getComponent<MeshInstanceComponent>(f.movingPanel()).isStatic());
    for (double time : {0.0, 0.7, 1.9, 2.7}) {
        const glm::vec3 c = TransmissionValidation::movingPanelCenter(time);
        for (const auto& g : s.glass) CHECK(c.z < g.center.z - 0.3f);
        CHECK(c.z > TransmissionValidation::BackdropZ + 0.3f);
        CHECK(std::abs(c.x) <= TransmissionValidation::PanelAmplitude + 1e-6f);
    }
    // The camera: a horizontal arc about the target at the default distance, never a cut, starting at the default pose.
    glm::vec3 p, t;
    bool cut = true;
    REQUIRE(f.scriptedCamera(0.0, p, t, cut));
    CHECK_FALSE(cut);
    CHECK(t == s.cameraTarget);
    CHECK(glm::length(p - f.getDefaultCamera().position) < 1e-5f);
    float maxStep = 0.0f, maxYaw = 0.0f;
    glm::vec3 previous = p;
    for (int frame = 1; frame <= 160; ++frame) {
        glm::vec3 q, tt;
        REQUIRE(f.scriptedCamera(double(frame) / 60.0, q, tt, cut));
        CHECK_FALSE(cut);
        CHECK(glm::length(q - s.cameraTarget) == doctest::Approx(s.cameraDistance).epsilon(1e-5));
        CHECK(q.y == doctest::Approx(s.cameraTarget.y));
        maxStep = std::max(maxStep, std::acos(std::clamp(glm::dot(glm::normalize(previous - s.cameraTarget), glm::normalize(q - s.cameraTarget)), -1.0f, 1.0f)));
        maxYaw = std::max(maxYaw, std::abs(TransmissionValidation::orbitYawRadians(double(frame) / 60.0)));
        previous = q;
    }
    CHECK(glm::degrees(maxStep) < 0.25f); // at most 0.2 degrees per frame at 60 fps
    CHECK(glm::degrees(maxYaw) < 12.0f + 1e-3f);
    CHECK(glm::degrees(maxYaw) > 4.0f); // the 160-frame clip really moves the camera
    // update(): the panel follows the script (dt = 0 changes nothing, a negative dt is refused).
    const float x0 = std::as_const(ecs).getComponent<TransformComponent>(f.movingPanel()).worldMatrix[3].x;
    f.update(0.0f, ecs);
    CHECK(std::as_const(ecs).getComponent<TransformComponent>(f.movingPanel()).worldMatrix[3].x == x0);
    for (int frame = 0; frame < 30; ++frame) f.update(1.0f / 60.0f, ecs);
    CHECK(std::as_const(ecs).getComponent<TransformComponent>(f.movingPanel()).worldMatrix[3].x ==
          doctest::Approx(TransmissionValidation::movingPanelCenter(30.0 * double(1.0f / 60.0f)).x).epsilon(1e-4));
    CHECK_THROWS(f.update(-1.0f, ecs));
    f.teardown(ecs, scene);
    CHECK(f.movingPanel() == INVALID_ENTITY);
}
