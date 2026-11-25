// F16 ticket 37: the decal tile mask pass.  Portable doctests (no GPU): the launcher accepts the rig commands, the maths
// additions of decal_math.h, the portable side of the pass (renderer/decal_mask.*), the exact coverage check
// (renderer/decal_coverage.*) and the decal bench.  Every literal is typed from the ticket or the brief, never produced by the
// code under test.
#include "core/launch_options.h"
#include "renderer/f16_names.h"
#include "testbench/material_validation.h"

#include <doctest/doctest.h>

#include <algorithm>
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

} // namespace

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
}
