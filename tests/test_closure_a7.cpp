// F16 closure round (attempt 7, writer TESTS): CPU pins of the new device checks.  Portable doctests, no GPU.
//   FP: the legacy forward-path command of tools/f16_forward_path_check.py (ticket 28.j3 / R11) is accepted by the launcher and its report
//       says "forward path" -- the argv is typed here from the ticket text, not read from the tool.
//   OG: the open ghost rig of decision D12 (blend-ghost-open, blend-ghost-open-none): the scenes and the F14-on CSM command of the key
//       `blend-ghost@csm-fog` (tools/f16_keys/18c.py) -- typed here from the decision text.
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "options/launch_options.h"
#include "testbench/transmissive_shadow_validation.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <cmath>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

bool parseCommand(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), out, error);
}

// tools/f16_forward_path_check.py command(): the scenario on the given render path, API + shader validation friendly flags; --legacy-environment
// because a material scenario with its environment needs either the lit resolve (--lighting-denoise custom) or the legacy environment.
std::vector<std::string> forwardCommand(const std::vector<std::string>& path, const std::string& transparency = "on") {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "ras-liquid-flat-bed"};
    a.insert(a.end(), path.begin(), path.end());
    const std::vector<std::string> rest = {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                                           "--lighting-denoise", "off", "--legacy-environment", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep",
                                           "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--no-pipeline-archive",
                                           "--transparency", transparency, "--report", "out/report.json"};
    a.insert(a.end(), rest.begin(), rest.end());
    return a;
}

nlohmann::json reportOf(const LaunchOptions& o) {
    BenchReport report;
    fillF16ReportState(o, {}, report); // --rt off, nothing blended
    return nlohmann::json::parse(reportToJson(report)).at("transparency");
}

} // namespace

TEST_CASE("F16 28.j4 FP1: the legacy forward path runs ras-liquid-flat-bed and reports the forward path") {
    LaunchOptions o;
    std::string error;
    REQUIRE_MESSAGE(parseCommand(forwardCommand({"--render-path", "forward"}), o, error), error);
    CHECK_FALSE(o.visibility);
    CHECK(o.transparency); // the option is on: the reason is the path's, not "off"
    const nlohmann::json t = reportOf(o);
    CHECK(t.at("requested") == true);
    CHECK(t.at("effective") == false);
    CHECK(t.at("reason") == "forward path");
}

TEST_CASE("F16 28.j4 FP2: the visibility path of the same scenario is effective (the control of the key)") {
    LaunchOptions o;
    std::string error;
    REQUIRE_MESSAGE(parseCommand(forwardCommand({"--render-path", "visibility", "--geometry-path", "mesh"}), o, error), error);
    CHECK(o.visibility);
    const nlohmann::json t = reportOf(o);
    CHECK(t.at("requested") == true);
    CHECK(t.at("effective") == true);
    CHECK(t.at("reason") == "");
}

TEST_CASE("F16 28.j4 FP3: the option wins the reason (forward path with --transparency off reports off), and the forward path takes no linear capture") {
    LaunchOptions o;
    std::string error;
    REQUIRE_MESSAGE(parseCommand(forwardCommand({"--render-path", "forward"}, "off"), o, error), error);
    const nlohmann::json t = reportOf(o);
    CHECK(t.at("requested") == false);
    CHECK(t.at("reason") == "off");
    // The reason the forward-path half has no capture key: the launcher refuses --capture-linear without --render-path visibility.
    LaunchOptions captured;
    std::vector<std::string> withCapture = forwardCommand({"--render-path", "forward"});
    withCapture.insert(withCapture.end(), {"--capture-linear", "out/c.pfm", "--capture-linear-frame", "7"});
    std::string refusal;
    CHECK_FALSE(parseCommand(withCapture, captured, refusal));
    CHECK(refusal.find("Linear capture requires --render-path visibility") != std::string::npos);
}

// --- OG: the open ghost rig (decision D12) -----------------------------------------------------------------------------------------------

namespace {
std::vector<std::string> openGhostCommand(const std::string& scenario, const std::vector<std::string>& extra = {}) {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility",
                                  "--geometry-path", "mesh", "--resolution", "1280x720", "--frames", "64", "--warmup", "0", "--fixed-timestep",
                                  "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
    const std::vector<std::string> mode = {"--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                                           "--lighting-denoise", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off"};
    a.insert(a.end(), mode.begin(), mode.end());
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}
} // namespace

TEST_CASE("F16 18c OG1: the open ghost scenes are the ghost rig without the room, the pane above the camera's near field") {
    using Bench = TransmissiveShadowValidation;
    REQUIRE(Bench::scenarios(ShadowSuite::OpenGhost).size() == 2u);
    CHECK(Bench::scenarios(ShadowSuite::OpenGhost)[0] == "blend-ghost-open");
    CHECK(Bench::scenarios(ShadowSuite::OpenGhost)[1] == "blend-ghost-open-none");
    for (const std::string_view name : Bench::scenarios(ShadowSuite::OpenGhost)) {
        CHECK(Bench::validScenario(name));
        for (const std::string_view other : Bench::scenarios(ShadowSuite::Blended)) CHECK(name != other);
        for (const std::string_view other : Bench::scenarios()) CHECK(name != other);
    }
    // The earlier lists are untouched (the pinned sizes of tests/test_rt_blend.cpp and the planar keys' five names).
    CHECK(Bench::scenarios(ShadowSuite::Blended).size() == 4u);
    CHECK(Bench::scenarios().size() == 5u);
    const ShadowScenarioSpec& pane = Bench::spec("blend-ghost-open");
    const ShadowScenarioSpec& none = Bench::spec("blend-ghost-open-none");
    CHECK(pane.floorPlane);  // the 16 m floor plane, not the room's boxes
    CHECK(none.floorPlane);
    REQUIRE(none.casters.size() == 1u);          // the opaque sphere
    REQUIRE(pane.casters.size() == 2u);          // the sphere and, last, the pane
    // None is the pane scene without its last caster: the sphere is the same caster, field by field that matters.
    CHECK(pane.casters[0].glass.center == none.casters[0].glass.center);
    CHECK(pane.casters[0].glass.scale == none.casters[0].glass.scale);
    CHECK(pane.casters[0].opaque == none.casters[0].opaque);
    CHECK(pane.cameraTarget == none.cameraTarget);
    CHECK(pane.cameraDistance == none.cameraDistance);
    CHECK(pane.cameraElevationDegrees == none.cameraElevationDegrees);
    CHECK(pane.towardSun == none.towardSun);
    const ShadowCaster& ghost = pane.casters[1];
    CHECK(ghost.blend);
    CHECK(ghost.alpha == 0.0f);                   // invisible: base alpha 0, so it activates no transmittance map (shadowCoverageActivates)
    CHECK(ghost.emissive == glm::vec3(2.0f));
    // The geometry the rig is made for: a vertical pane facing +Z (local +Y -> +Z), 4 m x 4 m, centre (0, 5.7, 0.5): y in [3.7, 7.7].
    const glm::vec3 normal = ghost.rotation * glm::vec3(0.0f, 1.0f, 0.0f);
    CHECK(normal.z == doctest::Approx(1.0f).epsilon(1e-5));
    CHECK(std::abs(normal.x) < 1e-5f);
    CHECK(std::abs(normal.y) < 1e-5f);
    const glm::vec3 down = ghost.rotation * glm::vec3(0.0f, 0.0f, 1.0f); // local Z, scaled by the pane's side, runs along world -Y
    CHECK(down.y == doctest::Approx(-1.0f).epsilon(1e-5));
    CHECK(ghost.glass.scale.x == 4.0f);
    CHECK(ghost.glass.scale.z == 4.0f);
    CHECK(ghost.glass.center == glm::vec3(0.0f, 5.7f, 0.5f));
    // The reason of the rig (D12): at the frozen clock sun (45 degrees, towards -Z) the pane's sun-shadow volume holds the points with
    // y + z in [4.2, 8.2], and the floor shadow falls at z in [4.2, 8.2]; the camera (target distance 4 at 6 degrees above the target) sits at
    // z = 4 cos 6 = 3.98: its near field is cut by the volume while the floor shadow is behind it.
    const float cameraY = pane.cameraTarget.y + pane.cameraDistance * std::sin(glm::radians(pane.cameraElevationDegrees));
    const float cameraZ = pane.cameraTarget.z + pane.cameraDistance * std::cos(glm::radians(pane.cameraElevationDegrees));
    CHECK(cameraZ == doctest::Approx(3.98f).epsilon(0.001));
    CHECK(cameraY + cameraZ > 4.2f);   // the camera itself sits above the lower edge of the volume's slab ...
    CHECK(cameraY + cameraZ < 8.2f);   // ... and below its upper edge: lines of sight from it start inside or cross the volume
    // Review of the closure round: NO part of the pane is in the camera's direct view.  The camera looks at its target (6 degrees down) with a 60-degree
    // vertical field of view (Engine: Camera(glm::radians(60.0f), ...)), so it sees up to pitch + 30 degrees above the horizon; the pane's lower edge, seen from
    // the eye, must stand above that with a margin of five degrees (a pane edge at the frustum's top plane would be drawn at the image's top rows).
    const float paneLowerY   = ghost.glass.center.y - 0.5f * ghost.glass.scale.z;
    const float pitchDegrees = glm::degrees(std::atan2(cameraY - pane.cameraTarget.y, cameraZ - pane.cameraTarget.z)); // the downward pitch
    const float topOfView    = 30.0f - pitchDegrees;                                                                      // degrees above the horizon
    const float lowerEdge    = glm::degrees(std::atan2(paneLowerY - cameraY, cameraZ - ghost.glass.center.z));
    CHECK(paneLowerY == doctest::Approx(3.7f).epsilon(1e-5));
    CHECK(topOfView == doctest::Approx(24.0f).epsilon(0.01));
    CHECK(lowerEdge > topOfView + 5.0f);
    // The control of that arithmetic: the first placement (lower edge y = 3) was in view, and the room rig's pane (y in [0.5, 2.5]) is in plain view.
    CHECK(glm::degrees(std::atan2(3.0f - cameraY, cameraZ - ghost.glass.center.z)) < topOfView);
    CHECK(glm::degrees(std::atan2(2.5f - cameraY, cameraZ - 0.5f)) < topOfView);
    // The control of the geometry check: the existing room rig's pane lies at y in [0.5, 2.5], where its volume reaches the floor in the view.
    const ShadowScenarioSpec& room = Bench::spec("blend-ghost");
    CHECK_FALSE(room.floorPlane);
    CHECK(room.casters.size() == 7u); // five room boxes, the sphere and the pane
}

TEST_CASE("F16 18c OG2: the launcher accepts the F14-on CSM command of the open ghost key and its control") {
    for (const char* scenario : {"blend-ghost-open", "blend-ghost-open-none"}) {
        LaunchOptions o;
        std::string error;
        CAPTURE(scenario);
        REQUIRE_MESSAGE(parseCommand(openGhostCommand(scenario), o, error), error);
        CHECK(o.materialScene == scenario);
        CHECK(o.atmosphere);
        CHECK(o.fog);
        CHECK_FALSE(o.clouds);
    }
    LaunchOptions control;
    std::string error;
    REQUIRE_MESSAGE(parseCommand(openGhostCommand("blend-ghost-open", {"--debug-transparency-corrupt", "caster-opaque"}), control, error), error);
    // The scenes of the earlier rig and a name that is no scene: the launcher stays strict.
    LaunchOptions bad;
    std::string refusal;
    CHECK_FALSE(parseCommand(openGhostCommand("blend-ghost-open-nope"), bad, refusal));
}
