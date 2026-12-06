// F16 closure round (attempt 7, writer TESTS): CPU pins of the new device checks.  Portable doctests, no GPU.
//   FP: the legacy forward-path command of tools/f16_forward_path_check.py (ticket 28.j3 / R11) is accepted by the launcher and its report
//       says "forward path" -- the argv is typed here from the ticket text, not read from the tool.
#include "core/launch_options.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <string>
#include <vector>

using namespace phosphor;

namespace {

bool parseCommand(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// tools/f16_forward_path_check.py command(): the scenario on the given render path, API + shader validation friendly flags.
std::vector<std::string> forwardCommand(const std::vector<std::string>& path, const std::string& transparency = "on") {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "ras-liquid-flat-bed"};
    a.insert(a.end(), path.begin(), path.end());
    const std::vector<std::string> rest = {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                                           "--lighting-denoise", "off", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep",
                                           "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--no-pipeline-archive",
                                           "--transparency", transparency, "--report", "out/report.json"};
    a.insert(a.end(), rest.begin(), rest.end());
    return a;
}

nlohmann::json reportOf(const LaunchOptions& o) {
    BenchReport report;
    fillF16ReportState(o, f16FactsFromOptions(o), report);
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
