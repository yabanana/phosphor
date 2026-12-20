// F17 ticket 03b: report schema 14 and its `post` object.  Key lists and defaults are typed from the ticket's table, never read
// from the code under test.
#include "core/launch_options.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f17_report_state.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <set>
#include <string>
#include <vector>

using namespace phosphor;
using Json = nlohmann::json;

namespace {

bool parseArgs(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

/// Parses `args`, fills `report.post` from them.
BenchReport reportFor(std::vector<const char*> args) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(std::move(args), o, error);
    CAPTURE(error);
    REQUIRE(ok);
    BenchReport report;
    fillF17ReportState(o, report.post);
    return report;
}

Json parsed(const BenchReport& report) {
    const std::string text = reportToJson(report);
    REQUIRE(Json::accept(text));
    return Json::parse(text);
}

std::set<std::string> keysOf(const Json& object) {
    std::set<std::string> keys;
    for (auto it = object.begin(); it != object.end(); ++it) keys.insert(it.key());
    return keys;
}

constexpr double TOL = 1e-4;

} // namespace

TEST_CASE("F17 03b: the report schema is 14") {
    CHECK(BENCH_REPORT_SCHEMA_VERSION == 14);
    const Json doc = parsed(BenchReport{});
    CHECK(doc.at("schema_version") == 14);
}

TEST_CASE("F17 03b: the post object carries exactly the keys of the table") {
    const Json doc = parsed(reportFor({}));
    REQUIRE(doc.contains("post"));
    const Json& post = doc.at("post");
    CHECK(keysOf(post) == std::set<std::string>{"present", "chain", "fixture", "fixture_present", "scene", "reference",
                                                "reference_samples", "passes", "pre_exposed", "bloom", "dof", "motion_blur",
                                                "display", "lens", "debug_view", "debug_corrupt"});
    CHECK(post.at("present") == true);
    CHECK(keysOf(post.at("bloom")) == std::set<std::string>{"requested", "present", "strength", "levels", "dirt", "dirt_intensity"});
    CHECK(keysOf(post.at("dof")) == std::set<std::string>{"requested", "present", "max_radius_px"});
    CHECK(keysOf(post.at("motion_blur")) ==
          std::set<std::string>{"requested", "present", "shutter", "max_radius_px", "samples"});
    CHECK(keysOf(post.at("display")) == std::set<std::string>{"present", "grade_lut", "ev_min", "ev_max", "chromatic_aberration",
                                                              "vignette", "grain", "grain_seed"});
    CHECK(keysOf(post.at("lens")) == std::set<std::string>{"fov_y_degrees", "sensor_height_mm", "f_number", "focus_distance_m",
                                                           "blades", "blade_rotation_degrees"});
}

TEST_CASE("F17 03b: defaults report every effect off") {
    const Json post = parsed(reportFor({})).at("post");
    CHECK(post.at("chain") == "explicit");
    CHECK(post.at("fixture") == "none");
    CHECK(post.at("fixture_present") == false);
    CHECK(post.at("scene") == "");
    CHECK(post.at("reference") == "none");
    CHECK(post.at("reference_samples") == 0);
    CHECK(post.at("passes") == 0);
    CHECK(post.at("pre_exposed") == false);
    CHECK(post.at("debug_view") == "none");
    CHECK(post.at("debug_corrupt") == "");
    const Json& bloom = post.at("bloom");
    CHECK(bloom.at("requested") == false);
    CHECK(bloom.at("present") == false);
    CHECK(bloom.at("strength").get<double>() == doctest::Approx(0.04).epsilon(TOL));
    CHECK(bloom.at("levels") == 6);
    CHECK(bloom.at("dirt") == "");
    CHECK(bloom.at("dirt_intensity").get<double>() == doctest::Approx(0.0).epsilon(TOL));
    const Json& dof = post.at("dof");
    CHECK(dof.at("requested") == false);
    CHECK(dof.at("present") == false);
    CHECK(dof.at("max_radius_px").get<double>() == doctest::Approx(32.0).epsilon(TOL));
    const Json& mb = post.at("motion_blur");
    CHECK(mb.at("requested") == false);
    CHECK(mb.at("present") == false);
    CHECK(mb.at("shutter").get<double>() == doctest::Approx(0.5).epsilon(TOL));
    CHECK(mb.at("max_radius_px").get<double>() == doctest::Approx(32.0).epsilon(TOL));
    CHECK(mb.at("samples") == 12);
    const Json& display = post.at("display");
    CHECK(display.at("present") == false);
    CHECK(display.at("grade_lut") == "");
    CHECK(display.at("ev_min").get<double>() == doctest::Approx(-12.0).epsilon(TOL));
    CHECK(display.at("ev_max").get<double>() == doctest::Approx(12.0).epsilon(TOL));
    CHECK(display.at("chromatic_aberration").get<double>() == doctest::Approx(0.0).epsilon(TOL));
    CHECK(display.at("vignette").get<double>() == doctest::Approx(0.0).epsilon(TOL));
    CHECK(display.at("grain").get<double>() == doctest::Approx(0.0).epsilon(TOL));
    CHECK(display.at("grain_seed") == 0);
    const Json& lens = post.at("lens");
    CHECK(lens.at("fov_y_degrees").get<double>() == doctest::Approx(60.0).epsilon(TOL));
    CHECK(lens.at("sensor_height_mm").get<double>() == doctest::Approx(24.0).epsilon(TOL));
    CHECK(lens.at("f_number").get<double>() == doctest::Approx(2.8).epsilon(TOL));
    CHECK(lens.at("focus_distance_m").get<double>() == doctest::Approx(3.0).epsilon(TOL));
    CHECK(lens.at("blades") == 0);
    CHECK(lens.at("blade_rotation_degrees").get<double>() == doctest::Approx(0.0).epsilon(TOL));
}

TEST_CASE("F17 03b: each option reaches its field in its unit") {
    {
        const Json post = parsed(reportFor({"--bloom", "on", "--bloom-strength", "0.1", "--bloom-levels", "4", "--dof", "on",
                                            "--dof-max-radius", "16", "--motion-blur", "on", "--motion-blur-shutter", "0.25",
                                            "--motion-blur-samples", "8", "--grade-lut", "look.cube", "--vignette", "0.5",
                                            "--chromatic-aberration", "0.25", "--grain", "0.125", "--grain-seed", "7",
                                            "--post-chain", "fused", "--post-fixture", "edge", "--fov-y", "45",
                                            "--lens-f-number", "4", "--lens-focus-distance", "5", "--lens-blades", "6",
                                            "--lens-blade-rotation", "30", "--lens-sensor-height", "36",
                                            "--debug-post-view", "bloom-level:2"}))
                               .at("post");
        CHECK(post.at("chain") == "fused");
        CHECK(post.at("fixture") == "edge");
        CHECK(post.at("bloom").at("requested") == true);
        CHECK(post.at("bloom").at("present") == false);
        CHECK(post.at("bloom").at("strength").get<double>() == doctest::Approx(0.1).epsilon(TOL));
        CHECK(post.at("bloom").at("levels") == 4);
        CHECK(post.at("bloom").at("dirt") == "");
        CHECK(post.at("bloom").at("dirt_intensity").get<double>() == doctest::Approx(0.0).epsilon(TOL));
        CHECK(post.at("dof").at("requested") == true);
        CHECK(post.at("dof").at("present") == false);
        CHECK(post.at("dof").at("max_radius_px").get<double>() == doctest::Approx(16.0).epsilon(TOL));
        const Json& mb = post.at("motion_blur");
        CHECK(mb.at("requested") == true);
        CHECK(mb.at("present") == false);
        CHECK(mb.at("shutter").get<double>() == doctest::Approx(0.25).epsilon(TOL));
        CHECK(mb.at("max_radius_px").get<double>() == doctest::Approx(32.0).epsilon(TOL));
        CHECK(mb.at("samples") == 8);
        const Json& display = post.at("display");
        CHECK(display.at("present") == false);
        CHECK(display.at("grade_lut") == "look.cube");
        CHECK(display.at("ev_min").get<double>() == doctest::Approx(-12.0).epsilon(TOL));
        CHECK(display.at("ev_max").get<double>() == doctest::Approx(12.0).epsilon(TOL));
        CHECK(display.at("chromatic_aberration").get<double>() == doctest::Approx(0.25).epsilon(TOL));
        CHECK(display.at("vignette").get<double>() == doctest::Approx(0.5).epsilon(TOL));
        CHECK(display.at("grain").get<double>() == doctest::Approx(0.125).epsilon(TOL));
        CHECK(display.at("grain_seed") == 7);
        const Json& lens = post.at("lens");
        CHECK(lens.at("fov_y_degrees").get<double>() == doctest::Approx(45.0).epsilon(TOL));
        CHECK(lens.at("sensor_height_mm").get<double>() == doctest::Approx(36.0).epsilon(TOL));
        CHECK(lens.at("f_number").get<double>() == doctest::Approx(4.0).epsilon(TOL));
        CHECK(lens.at("focus_distance_m").get<double>() == doctest::Approx(5.0).epsilon(TOL));
        CHECK(lens.at("blades") == 6);
        CHECK(lens.at("blade_rotation_degrees").get<double>() == doctest::Approx(30.0).epsilon(TOL));
        CHECK(post.at("debug_view") == "bloom-level:2");
    }
    {
        const Json post = parsed(reportFor({"--bench", "2", "--post-scene", "dof-pane", "--post", "--bloom", "on", "--bloom-dirt",
                                            "dirt.png", "--lens-focus-script", "2:6:5", "--fixed-timestep", "--frames", "8"}))
                              .at("post");
        CHECK(post.at("scene") == "dof-pane");
        CHECK(post.at("bloom").at("dirt") == "dirt.png");
        CHECK(post.at("lens").at("focus_distance_m").get<double>() == doctest::Approx(2.0).epsilon(TOL));
    }
    {
        const Json post =
            parsed(reportFor({"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0", "--frames", "8"})).at("post");
        CHECK(post.at("reference") == "lens");
        CHECK(post.at("reference_samples") == 4);
    }
}

TEST_CASE("F17 03b: the object is absent unless present") {
    BenchReport report;
    {
        const std::string text = reportToJson(report);
        REQUIRE(Json::accept(text));
        CHECK_FALSE(Json::parse(text).contains("post"));
    }
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({}, o, error));
    fillF17ReportState(o, report.post);
    REQUIRE(parsed(report).contains("post"));
    report.post.present = false;
    CHECK_FALSE(parsed(report).contains("post"));
}

TEST_CASE("F17 03b: runtime fields are written as given") {
    BenchReport report = reportFor({});
    report.post.passes = 3;
    report.post.preExposed = true;
    report.post.fixturePresent = true;
    report.post.bloomPresent = true;
    report.post.dofPresent = true;
    report.post.motionBlurPresent = true;
    report.post.displayPresent = true;
    const Json post = parsed(report).at("post");
    CHECK(post.at("passes") == 3);
    CHECK(post.at("pre_exposed") == true);
    CHECK(post.at("fixture_present") == true);
    CHECK(post.at("bloom").at("present") == true);
    CHECK(post.at("dof").at("present") == true);
    CHECK(post.at("motion_blur").at("present") == true);
    CHECK(post.at("display").at("present") == true);
}
