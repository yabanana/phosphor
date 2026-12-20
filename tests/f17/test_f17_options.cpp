// F17 ticket 03a: the command-line surface of F17 (options, values, refusals, implications, help). The tables are typed from the
// ticket, never generated from the code under test.
#include "core/launch_options_f17.h"

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

using Args = std::vector<const char *>;

bool parseArgs(Args args, LaunchOptions &out, std::string &error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

Args cat(std::initializer_list<Args> parts) {
    Args all;
    for (const Args &p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
}

struct AcceptRow {
    const char *label;
    Args args;
    std::function<void(const LaunchOptions &)> check;
};

struct RefuseRow {
    Args args;
    std::vector<const char *> named;
};

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

void checkRefused(const RefuseRow &row) {
    LaunchOptions o;
    std::string error;
    std::string joined;
    for (const char *a : row.args) joined += std::string(a) + " ";
    CAPTURE(joined);
    CHECK(!parseArgs(row.args, o, error));
    CAPTURE(error);
    for (const char *text : row.named) {
        CAPTURE(text);
        CHECK(error.find(text) != std::string::npos);
    }
    CHECK(error.find("unknown option") == std::string::npos);
}

const Args kR = {"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0", "--frames", "8"};
const Args kS = {"--fixed-timestep", "--frames", "8"};
const Args kC = {"--capture-linear", "c.pfm", "--frames", "4", "--post"};

std::string readHelpBlock() {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/src/core/launch_options.h");
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    const size_t first = text.find("// LaunchOptions -- command-line switches of the app.");
    const size_t last = text.find("// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).");
    REQUIRE(first != std::string::npos);
    REQUIRE(last != std::string::npos);
    REQUIRE(first < last);
    return text.substr(first, last - first);
}

} // namespace

TEST_CASE("F17 03a: every option of the table is accepted and stored") {
    const std::vector<AcceptRow> table = {
        {"post-chain fused", {"--post-chain", "fused"}, [](const LaunchOptions &o) { CHECK(o.postSettings.fused); }},
        {"post-chain explicit", {"--post-chain", "explicit"}, [](const LaunchOptions &o) { CHECK(!o.postSettings.fused); }},
        {"fixture focus-chart", {"--post-fixture", "focus-chart"}, [](const LaunchOptions &o) { CHECK(o.postFixture == PostFixture::FocusChart); }},
        {"fixture impulse-sweep", {"--post-fixture", "impulse-sweep"}, [](const LaunchOptions &o) { CHECK(o.postFixture == PostFixture::ImpulseSweep); }},
        {"post-scene", {"--bench", "2", "--post-scene", "dof-pane"}, [](const LaunchOptions &o) { CHECK(o.postScene == "dof-pane"); }},
        {"fov-y 45", {"--fov-y", "45"}, [](const LaunchOptions &o) { CHECK(o.fovYDegrees == 45.0f); CHECK(o.fovYGiven); }},
        {"fov-y 1.5", {"--fov-y", "1.5"}, [](const LaunchOptions &o) { CHECK(o.fovYDegrees == 1.5f); }},
        {"fov-y 149", {"--fov-y", "149"}, [](const LaunchOptions &o) { CHECK(o.fovYDegrees == 149.0f); }},
        {"sensor 36", {"--lens-sensor-height", "36"}, [](const LaunchOptions &o) { CHECK(near(o.postSettings.lens.sensorHeight, 0.036f, 1e-7f)); }},
        {"sensor 100", {"--lens-sensor-height", "100"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.sensorHeight == 0.1f); }},
        {"f-number 0.5", {"--lens-f-number", "0.5"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.fNumber == 0.5f); }},
        {"f-number 64", {"--lens-f-number", "64"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.fNumber == 64.0f); }},
        {"focus distance", {"--lens-focus-distance", "10"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.focusDistance == 10.0f); CHECK(o.lensFocusGiven); }},
        {"focus script", {"--lens-focus-script", "2:6:5", "--fixed-timestep", "--frames", "8"},
         [](const LaunchOptions &o) {
             CHECK(o.lensFocusScriptStart == 2.0f);
             CHECK(o.lensFocusScriptEnd == 6.0f);
             CHECK(o.lensFocusScriptFrames == 5);
         }},
        {"blades 0", {"--lens-blades", "0"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.bladeCount == 0); }},
        {"blades 3", {"--lens-blades", "3"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.bladeCount == 3); }},
        {"blades 16", {"--lens-blades", "16"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lens.bladeCount == 16); }},
        {"blade rotation 90", {"--lens-blade-rotation", "90"}, [](const LaunchOptions &o) { CHECK(near(o.postSettings.lens.bladeRotation, 1.5707964f, 1e-6f)); }},
        {"bloom on", {"--bloom", "on"}, [](const LaunchOptions &o) { CHECK(o.postSettings.bloom.enabled); }},
        {"bloom-strength 1", {"--bloom-strength", "1"}, [](const LaunchOptions &o) { CHECK(o.postSettings.bloom.strength == 1.0f); }},
        {"bloom-levels 1", {"--bloom-levels", "1"}, [](const LaunchOptions &o) { CHECK(o.postSettings.bloom.levels == 1); }},
        {"bloom-levels 8", {"--bloom-levels", "8"}, [](const LaunchOptions &o) { CHECK(o.postSettings.bloom.levels == 8); }},
        {"bloom dirt", {"--bloom", "on", "--bloom-dirt", "dirt.png", "--bloom-dirt-intensity", "16"},
         [](const LaunchOptions &o) {
             CHECK(o.postSettings.bloom.dirtPath == "dirt.png");
             CHECK(o.postSettings.bloom.dirtIntensity == 16.0f);
         }},
        {"dof on", {"--dof", "on"}, [](const LaunchOptions &o) { CHECK(o.postSettings.dof.enabled); }},
        {"dof-max-radius 1", {"--dof-max-radius", "1"}, [](const LaunchOptions &o) { CHECK(o.postSettings.dof.maxRadiusPx == 1.0f); }},
        {"dof-max-radius 64", {"--dof-max-radius", "64"}, [](const LaunchOptions &o) { CHECK(o.postSettings.dof.maxRadiusPx == 64.0f); }},
        {"motion-blur on", {"--motion-blur", "on"}, [](const LaunchOptions &o) { CHECK(o.postSettings.motionBlur.enabled); }},
        {"shutter 1", {"--motion-blur-shutter", "1"}, [](const LaunchOptions &o) { CHECK(o.postSettings.motionBlur.shutterFraction == 1.0f); }},
        {"mb radius 64", {"--motion-blur-max-radius", "64"}, [](const LaunchOptions &o) { CHECK(o.postSettings.motionBlur.maxRadiusPx == 64.0f); }},
        {"mb samples 4", {"--motion-blur-samples", "4"}, [](const LaunchOptions &o) { CHECK(o.postSettings.motionBlur.samples == 4); }},
        {"mb samples 32", {"--motion-blur-samples", "32"}, [](const LaunchOptions &o) { CHECK(o.postSettings.motionBlur.samples == 32); }},
        {"grade-lut", {"--grade-lut", "look.cube"}, [](const LaunchOptions &o) { CHECK(o.postSettings.grade.lutPath == "look.cube"); }},
        {"grade ev", {"--grade-ev-min", "-8", "--grade-ev-max", "8"},
         [](const LaunchOptions &o) {
             CHECK(o.postSettings.grade.evMin == -8.0f);
             CHECK(o.postSettings.grade.evMax == 8.0f);
         }},
        {"chromatic 1", {"--chromatic-aberration", "1"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lensEffects.chromaticStrength == 1.0f); }},
        {"vignette", {"--vignette", "0.5"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lensEffects.vignetteStrength == 0.5f); }},
        {"grain", {"--grain", "0.25"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lensEffects.grainStrength == 0.25f); }},
        {"grain-seed", {"--grain-seed", "7"}, [](const LaunchOptions &o) { CHECK(o.postSettings.lensEffects.grainSeed == 7); }},
        {"debug view coc", {"--dof", "on", "--debug-post-view", "coc"}, [](const LaunchOptions &o) { CHECK(o.debugPostView == PostDebugView::Coc); }},
        {"debug view bloom-level", {"--bloom", "on", "--debug-post-view", "bloom-level:5"},
         [](const LaunchOptions &o) {
             CHECK(o.debugPostView == PostDebugView::BloomLevel);
             CHECK(o.debugPostViewLevel == 5);
         }},
        {"corrupt identity-offset", {"--debug-post-corrupt", "identity-offset"}, [](const LaunchOptions &o) { CHECK(o.debugPostCorrupt == "identity-offset"); }},
        {"reference lens", {"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0", "--frames", "8"},
         [](const LaunchOptions &o) {
             CHECK(o.postReference == PostReference::Lens);
             CHECK(o.postReferenceSamples == 4);
         }},
        {"reference shutter", {"--post-reference", "shutter:1024", "--fixed-timestep", "--warmup", "0", "--frames", "1024"},
         [](const LaunchOptions &o) {
             CHECK(o.postReference == PostReference::Shutter);
             CHECK(o.postReferenceSamples == 1024);
         }},
    };
    for (const AcceptRow &row : table) {
        CAPTURE(row.label);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(row.args, o, error);
        CAPTURE(error);
        REQUIRE(ok);
        row.check(o);
    }
}

TEST_CASE("F17 03a: every range of the table is refused with the option name") {
    const std::vector<RefuseRow> table = {
        {{"--post-chain", "bogus"}, {"--post-chain"}},
        {{"--post-fixture", "bogus"}, {"--post-fixture"}},
        {{"--bench", "2", "--post-scene", "bogus"}, {"--post-scene", "bogus"}},
        {{"--post-reference", "lens"}, {"--post-reference"}},
        {{"--post-reference", "lens:1"}, {"--post-reference"}},
        {{"--post-reference", "lens:1025"}, {"--post-reference"}},
        {{"--post-reference", "orbit:4"}, {"--post-reference"}},
        {{"--post-reference", "lens:4x"}, {"--post-reference"}},
        {{"--post-reference", "none:4"}, {"--post-reference"}},
        {{"--fov-y", "1"}, {"--fov-y"}},
        {{"--fov-y", "150"}, {"--fov-y"}},
        {{"--fov-y", "wide"}, {"--fov-y"}},
        {{"--lens-sensor-height", "0"}, {"--lens-sensor-height"}},
        {{"--lens-sensor-height", "100.5"}, {"--lens-sensor-height"}},
        {{"--lens-f-number", "0.4"}, {"--lens-f-number"}},
        {{"--lens-f-number", "65"}, {"--lens-f-number"}},
        {{"--lens-focus-distance", "0"}, {"--lens-focus-distance"}},
        {{"--lens-focus-script", "2:6"}, {"--lens-focus-script"}},
        {{"--lens-focus-script", "2:6:1"}, {"--lens-focus-script"}},
        {{"--lens-focus-script", "0:6:5"}, {"--lens-focus-script"}},
        {{"--lens-focus-script", "2:6:5:1"}, {"--lens-focus-script"}},
        {{"--lens-focus-script", "a:6:5"}, {"--lens-focus-script"}},
        {{"--lens-blades", "1"}, {"--lens-blades"}},
        {{"--lens-blades", "2"}, {"--lens-blades"}},
        {{"--lens-blades", "17"}, {"--lens-blades"}},
        {{"--lens-blade-rotation", "quarter"}, {"--lens-blade-rotation"}},
        {{"--bloom", "maybe"}, {"--bloom"}},
        {{"--bloom-strength", "-0.1"}, {"--bloom-strength"}},
        {{"--bloom-strength", "1.5"}, {"--bloom-strength"}},
        {{"--bloom-levels", "0"}, {"--bloom-levels"}},
        {{"--bloom-levels", "9"}, {"--bloom-levels"}},
        {{"--bloom-dirt"}, {"--bloom-dirt"}},
        {{"--bloom", "on", "--bloom-dirt", "--dof"}, {"--bloom-dirt"}},
        {{"--bloom", "on", "--bloom-dirt", "dirt.png", "--bloom-dirt-intensity", "16.5"}, {"--bloom-dirt-intensity"}},
        {{"--dof", "maybe"}, {"--dof"}},
        {{"--dof-max-radius", "0.5"}, {"--dof-max-radius"}},
        {{"--dof-max-radius", "65"}, {"--dof-max-radius"}},
        {{"--motion-blur", "maybe"}, {"--motion-blur"}},
        {{"--motion-blur-shutter", "0"}, {"--motion-blur-shutter"}},
        {{"--motion-blur-shutter", "1.5"}, {"--motion-blur-shutter"}},
        {{"--motion-blur-max-radius", "65"}, {"--motion-blur-max-radius"}},
        {{"--motion-blur-samples", "3"}, {"--motion-blur-samples"}},
        {{"--motion-blur-samples", "33"}, {"--motion-blur-samples"}},
        {{"--grade-lut"}, {"--grade-lut"}},
        {{"--grade-lut", "--dof"}, {"--grade-lut"}},
        {{"--chromatic-aberration", "1.1"}, {"--chromatic-aberration"}},
        {{"--vignette", "-0.1"}, {"--vignette"}},
        {{"--grain", "1.1"}, {"--grain"}},
        {{"--grain-seed", "-1"}, {"--grain-seed"}},
        {{"--debug-post-view", "bogus"}, {"--debug-post-view"}},
        {{"--debug-post-view", "bloom-level:8"}, {"--debug-post-view"}},
        {{"--bloom", "on", "--debug-post-view", "bloom-level"}, {"--debug-post-view"}},
        {{"--debug-post-corrupt", "Identity"}, {"--debug-post-corrupt", "Identity"}},
    };
    for (const RefuseRow &row : table) checkRefused(row);
}

TEST_CASE("F17 03a: an option that turns something on implies post and the visibility path") {
    const std::vector<Args> on = {
        {"--bloom", "on"},
        {"--dof", "on"},
        {"--motion-blur", "on"},
        {"--grade-lut", "look.cube"},
        {"--chromatic-aberration", "0.5"},
        {"--vignette", "0.5"},
        {"--grain", "0.5"},
        {"--post-fixture", "impulse"},
        {"--debug-post-corrupt", "identity-offset"},
    };
    for (const Args &args : on) {
        LaunchOptions o;
        std::string error;
        CAPTURE(args[0]);
        REQUIRE(parseArgs(args, o, error));
        CHECK(o.post);
        CHECK(o.visibility);
    }
    const std::vector<Args> off = {
        {"--bloom", "off"},
        {"--bloom-strength", "0.5"},
        {"--post-chain", "fused"},
        {"--fov-y", "45"},
        {"--chromatic-aberration", "0"},
        {"--post-fixture", "none"},
        {"--bench", "2", "--post-scene", "dof-pane"},
    };
    for (const Args &args : off) {
        LaunchOptions o;
        std::string error;
        CAPTURE(args[0]);
        REQUIRE(parseArgs(args, o, error));
        CHECK(!o.post);
    }
}

TEST_CASE("F17 03a: defaults mean no effect") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({}, o, error));
    CHECK(!o.post);
    CHECK(!anyEffect(o.postSettings));
    CHECK(!f17ChainRequested(o));
    CHECK(o.postFixture == PostFixture::None);
    CHECK(o.postScene.empty());
    CHECK(o.postReference == PostReference::None);
    CHECK(o.postReferenceSamples == 0);
    CHECK(o.fovYDegrees == 60.0f);
    CHECK(!o.fovYGiven);
    CHECK(!o.lensFocusGiven);
    CHECK(o.lensFocusScriptFrames == 0);
    CHECK(o.debugPostView == PostDebugView::None);
    CHECK(o.debugPostCorrupt.empty());
    CHECK(o.postSettings.bloom.dirtPath.empty());
    CHECK(o.postSettings.grade.lutPath.empty());
    CHECK(!o.postSettings.fused);
    CHECK(o.captureLinearSignal == 0);
}

TEST_CASE("F17 03a: combinations are refused with every option of the row") {
    const std::vector<RefuseRow> table = {
        {{"--lens-focus-distance", "0.02"}, {"--lens-focus-distance", "--fov-y", "--lens-sensor-height"}}, // 1
        {cat({{"--lens-focus-script", "0.02:6:5"}, kS}), {"--lens-focus-script", "--fov-y", "--lens-sensor-height"}}, // 2
        {cat({{"--lens-focus-script", "2:6:5", "--lens-focus-distance", "3"}, kS}), {"--lens-focus-script", "--lens-focus-distance"}}, // 3
        {{"--lens-focus-script", "2:6:5", "--frames", "8"}, {"--lens-focus-script", "--fixed-timestep", "--frames"}}, // 4
        {{"--grade-ev-min", "13"}, {"--grade-ev-min", "--grade-ev-max"}}, // 5
        {{"--fov-y", "45", "--bench", "4", "--scene", "a.gltf", "--corpus-rig", "30,10"}, {"--fov-y", "--corpus-rig"}}, // 6
        {{"--bloom", "on", "--bloom-dirt-intensity", "1"}, {"--bloom-dirt-intensity", "--bloom-dirt"}}, // 7
        {{"--bloom-dirt", "dirt.png"}, {"--bloom-dirt", "--bloom"}}, // 8
        {{"--post-scene", "dof-pane"}, {"--post-scene", "--bench 2"}}, // 9
        {{"--bench", "3", "--post-scene", "dof-pane"}, {"--post-scene", "--bench 2"}}, // 9
        {{"--bench", "2", "--post-scene", "dof-pane", "--post-fixture", "impulse"}, {"--post-scene", "--post-fixture"}}, // 10
        {cat({kR, {"--post-fixture", "impulse"}}), {"--post-fixture", "--post-reference"}}, // 11
        {cat({kR, {"--upscaler", "temporal"}}), {"--post-reference", "--upscaler"}}, // 12
        {cat({kR, {"--lighting-denoise", "metalfx"}}), {"--post-reference", "--lighting-denoise"}}, // 13
        {{"--post-reference", "lens:4", "--warmup", "0", "--frames", "8"}, {"--post-reference", "--fixed-timestep"}}, // 14
        {{"--post-reference", "lens:4", "--fixed-timestep", "--frames", "8"}, {"--post-reference", "--warmup"}}, // 15
        {{"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0"}, {"--post-reference", "--frames"}}, // 16
        {cat({kR, {"--temporal-views", "2"}}), {"--post-reference", "--temporal-views"}}, // 17
        {cat({kR, {"--dynamic-resolution"}}), {"--post-reference", "--dynamic-resolution", "--resolution-script"}}, // 18
        {cat({kR, {"--auto-exposure"}}), {"--post-reference", "--auto-exposure"}}, // 19
        {cat({kR, {"--dof", "on"}}), {"--post-reference", "--dof"}}, // 20
        {{"--post-reference", "shutter:4", "--fixed-timestep", "--warmup", "0", "--frames", "8", "--motion-blur", "on"}, {"--post-reference", "--motion-blur"}}, // 21
        {cat({kR, {"--settled-reference", "16"}}), {"Settled reference requires"}}, // 22 (vacant: refused by the existing rule)
        {cat({kR, {"--upscaler", "temporal", "--settled-reference", "16"}}), {"--post-reference", "--upscaler"}}, // 22
        {{"--post-reference", "lens:4", "--fixed-timestep", "--warmup", "0", "--frames", "6"}, {"--post-reference", "--frames"}}, // 23
        {{"--debug-post-view", "coc"}, {"--debug-post-view", "--dof"}}, // 24
        {{"--debug-post-view", "blur-tiles"}, {"--debug-post-view", "--motion-blur"}}, // 25
        {{"--bloom", "on", "--bloom-levels", "4", "--debug-post-view", "bloom-level:4"}, {"--debug-post-view", "--bloom", "--bloom-levels"}}, // 26
        {{"--post", "--debug-display-headroom", "4"}, {"--debug-display-headroom", "--output"}}, // 35
        {{"--output", "edr", "--debug-display-headroom", "0.5"}, {"--debug-display-headroom"}},
        {{"--output", "edr", "--debug-display-headroom", "17"}, {"--debug-display-headroom"}},
    };
    for (const RefuseRow &row : table) checkRefused(row);

    // Row 22 is vacant: the pair is refused elsewhere, never by a row of validateF17Options.
    // Accepted on purpose.
    {
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs({"--post-reference", "shutter:4", "--fixed-timestep", "--warmup", "0", "--frames", "8", "--motion-blur-shutter", "0.25"}, o, error));
        CHECK(o.postSettings.motionBlur.shutterFraction == 0.25f);
        CHECK(!o.postSettings.motionBlur.enabled);
    }
    {
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs({"--bench", "2", "--post-scene", "mb-paused", "--post", "--upscaler", "temporal", "--settled-reference", "16", "--fixed-timestep",
                           "--warmup", "0", "--frames", "32", "--resolution", "3840x2160"},
                          o, error));
        CHECK(o.postScene == "mb-paused");
        CHECK(o.resolutionWidth == 3840);
    }
    {
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs({"--output", "edr", "--debug-display-headroom", "4"}, o, error));
        CHECK(o.debugDisplayHeadroom == 4.0f);
        CHECK(o.post);
    }
}

TEST_CASE("F17 03a: a capture signal or a corruption whose stage is off is refused") {
    const std::vector<RefuseRow> table = {
        {cat({kC, {"--capture-linear-signal", "post-input"}}), {"--capture-linear-signal", "post-input"}}, // 27
        {cat({kC, {"--capture-linear-signal", "post-coc"}}), {"--capture-linear-signal", "--dof"}}, // 28
        {cat({kC, {"--capture-linear-signal", "post-dof"}}), {"--capture-linear-signal", "--dof"}}, // 28
        {cat({kC, {"--capture-linear-signal", "post-blur-tiles"}}), {"--capture-linear-signal", "--motion-blur"}}, // 29
        {cat({kC, {"--capture-linear-signal", "post-motion-blur"}}), {"--capture-linear-signal", "--motion-blur"}}, // 29
        {cat({kC, {"--capture-linear-signal", "post-bloom"}}), {"--capture-linear-signal", "--bloom"}}, // 30
        {cat({kC, {"--capture-linear-signal", "post-display"}}),
         {"--capture-linear-signal", "--grade-lut", "--chromatic-aberration", "--vignette"}}, // 31
        {cat({kC, {"--dof", "on", "--capture-linear-signal", "post-coc", "--debug-post-view", "dof-near"}}), {"--capture-linear-signal", "--debug-post-view"}}, // 32
        {cat({kC, {"--capture-linear-signal", "post-before-bloom"}}), {"--capture-linear-signal", "--bloom"}}, // 33
        {{"--debug-post-corrupt", "bloom-phase"}, {"--debug-post-corrupt", "bloom-phase", "--bloom"}}, // 34
        {{"--debug-post-corrupt", "fixture-shift"}, {"--debug-post-corrupt", "fixture-shift", "--post-fixture"}},
        {{"--bloom", "on", "--debug-post-corrupt", "fused-order"}, {"--debug-post-corrupt", "fused-order", "--post-chain"}},
        {{"--debug-post-corrupt", "lut-shift"}, {"--debug-post-corrupt", "lut-shift", "--grade-lut"}},
    };
    for (const RefuseRow &row : table) checkRefused(row);

    struct Accept {
        Args args;
        u32 id;
    };
    const std::vector<Accept> accepted = {
        {cat({kC, {"--bloom", "on", "--capture-linear-signal", "post-bloom"}}), 24},
        {cat({kC, {"--bloom", "on", "--capture-linear-signal", "post-before-bloom"}}), 21},
        {cat({kC, {"--bloom", "on", "--motion-blur", "on", "--capture-linear-signal", "post-before-bloom"}}), 23},
        {cat({kC, {"--dof", "on", "--capture-linear-signal", "post-coc", "--debug-post-view", "coc"}}), 25},
        {cat({kC, {"--capture-linear-signal", "post-before-bloom", "--capture-linear-signal", "hdr"}}), 0},
    };
    for (const Accept &row : accepted) {
        LaunchOptions o;
        std::string error;
        CAPTURE(row.id);
        const bool ok = parseArgs(row.args, o, error);
        CAPTURE(error);
        REQUIRE(ok);
        CHECK(o.captureLinearSignal == row.id);
    }
}

TEST_CASE("F17 03a: every option is in the help block") {
    const std::string help = readHelpBlock();
    const char *options[] = {
        "--post-chain",           "--post-fixture",         "--post-scene",           "--post-reference",
        "--fov-y",                "--lens-sensor-height",   "--lens-f-number",        "--lens-focus-distance",
        "--lens-focus-script",    "--lens-blades",          "--lens-blade-rotation",  "--bloom",
        "--bloom-strength",       "--bloom-levels",         "--bloom-dirt",           "--bloom-dirt-intensity",
        "--dof",                  "--dof-max-radius",       "--motion-blur",          "--motion-blur-shutter",
        "--motion-blur-max-radius", "--motion-blur-samples", "--grade-lut",           "--grade-ev-min",
        "--grade-ev-max",         "--chromatic-aberration", "--vignette",             "--grain",
        "--grain-seed",           "--debug-post-view",      "--debug-post-corrupt",   "--debug-display-headroom",
    };
    CHECK(sizeof(options) / sizeof(options[0]) == 32);
    for (const char *option : options) {
        CAPTURE(option);
        CHECK(help.find(std::string(option) + " ") != std::string::npos);
    }
    for (const char *word : {"post-input", "post-dof", "post-motion-blur", "post-bloom", "post-coc", "post-blur-vector", "post-blur-tiles",
                             "post-display", "post-before-dof", "post-before-motion-blur", "post-before-bloom", "post-before-display"}) {
        CAPTURE(word);
        CHECK(help.find(word) != std::string::npos);
    }
}
