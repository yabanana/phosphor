// F16 ticket 04: the launcher accepts the transparency bench.  The capture command of the ticket is typed here as a literal and
// fed to parseLaunchOptions for every OIT rig (wave-5 pre-mortem item 1: the runner's own copy is asserted by
// tools/test_f16_check.py against the same literal).  Portable doctests, no GPU.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/oit_order.h"

#include <doctest/doctest.h>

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

// The capture command of the ticket (Fixtures, "Capture"), with the rig and the optional trailing groups as parameters.
// `lighting` selects the per-key lighting fields of the lit variant (`--rt on --shadows rt --lighting clustered`) in place of the
// default (`--rt off --shadows off --lighting legacy`).
std::vector<std::string> captureArgv(const std::string& rig, const std::vector<std::string>& orderArgs = {}, bool lit = false,
                                     const std::string& transparency = "on", bool withBench = true) {
    std::vector<std::string> a = {"--scene", "procedural"};
    if (withBench) {
        a.push_back("--bench");
        a.push_back("2");
    }
    for (const char* s : {"--material-scenario"}) a.push_back(s);
    a.push_back(rig);
    for (const char* s : {"--render-path", "visibility", "--geometry-path", "mesh"}) a.push_back(s);
    if (lit) {
        for (const char* s : {"--rt", "on", "--shadows", "rt", "--lighting", "clustered"}) a.push_back(s);
    } else {
        for (const char* s : {"--rt", "off", "--shadows", "off", "--lighting", "legacy"}) a.push_back(s);
    }
    for (const char* s : {"--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
                          "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync",
                          "--no-gpu-timing", "--pipeline-sync", "--transparency"})
        a.push_back(s);
    a.push_back(transparency);
    for (const std::string& s : orderArgs) a.push_back(s);
    for (const char* s : {"--capture-linear", "out/engine.pfm", "--capture-linear-frame", "7", "--capture-linear-signal", "hdr",
                          "--export-reference", "out/snapshot", "--export-reference-frame", "7", "--report", "out/report.json"})
        a.push_back(s);
    return a;
}

const std::vector<std::string>& rigs() {
    static const std::vector<std::string> names = {
        "oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-planes-6", "oit-planes-8",
        "oit-quads", "oit-absorbers", "oit-occluded",
        "oit-quads/order=sorted", "oit-absorbers/order=sorted", "oit-absorbers/order=front",
        "oit-occluded/bg=1", "oit-planes-4/dup=1", "oit-backdrop/bg=1"};
    return names;
}

} // namespace

TEST_CASE("F16 04: --bench 2 --material-scenario oit-planes-4 is accepted") {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs({"--bench", "2", "--material-scenario", "oit-planes-4"}, o, error);
    CAPTURE(error);
    CHECK(ok);
    CHECK(o.materialScene == "oit-planes-4");
}

TEST_CASE("F16 04: --debug-oit-order reversed is accepted with a transparency bench scenario") {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs({"--bench", "2", "--material-scenario", "oit-planes-4", "--debug-oit-order", "reversed"}, o, error);
    CAPTURE(error);
    CHECK(ok);
    CHECK(o.debugOitOrder.kind == OitOrderKind::Reversed);
}

TEST_CASE("F16 04: the ticket's capture command and its variants are accepted for every OIT rig") {
    for (const std::string& rig : rigs()) {
        CAPTURE(rig);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(captureArgv(rig), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    // Every --debug-oit-order value, --transparency off, the lit field set and --variant overflow's two appended options.
    for (const char* order : {"forward", "reversed", "shuffle:1", "shuffle:2", "shuffle:3", "shuffle:4", "shuffle:5"}) {
        CAPTURE(order);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(captureArgv("oit-planes-4", {"--debug-oit-order", order}), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    {
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(captureArgv("oit-planes-4", {}, false, "off"), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    for (const char* rig : {"oit-planes-1/light=1", "oit-planes-4/light=1", "oit-planes-4/light=1/bg=1"}) {
        CAPTURE(rig);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(captureArgv(rig, {}, true), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    {
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(captureArgv("oit-backdrop", {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}), o, error);
        CAPTURE(error);
        CHECK(ok);
    }
}

TEST_CASE("F16 04: control, the capture command without --bench 2 is refused") {
    for (const std::string& rig : rigs()) {
        CAPTURE(rig);
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(captureArgv(rig, {}, false, "on", false), o, error));
        CAPTURE(error);
        CHECK(error.find("--material-scenario") != std::string::npos);
    }
}

TEST_CASE("F16 04: transparencyToggleAccepted is true only for the four toggle rigs with a declared target") {
    for (const char* rig : {"activation-toggle", "route-toggle", "ras-volume-toggle", "decal-toggle"}) {
        CAPTURE(rig);
        CHECK(transparencyToggleAccepted(rig, true));
        CHECK_FALSE(transparencyToggleAccepted(rig, false));
    }
    for (const char* other : {"oit-planes-4", "oit-backdrop", "specular-grid-env", "", "activation-toggle2/bg=1", "decal-toggle2"}) {
        CAPTURE(other);
        CHECK_FALSE(transparencyToggleAccepted(other, true));
        CHECK_FALSE(transparencyToggleAccepted(other, false));
    }
}

TEST_CASE("F16 04: --material-toggle-every is refused for a rig without a toggle target and still accepted for the specular grids") {
    for (const char* rig : {"oit-planes-4", "oit-backdrop", "oit-quads", "oit-planes-4/dup=1"}) {
        CAPTURE(rig);
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs({"--bench", "2", "--material-toggle-every", "20", "--material-scenario", rig}, o, error));
        CHECK(error.find("--material-toggle-every") != std::string::npos);
        CHECK(error.find("--material-scenario") != std::string::npos);
    }
    {   // The toggle rigs are added by 22, 24, 27b and 38c: until then the scenario is unknown.
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs({"--bench", "2", "--material-toggle-every", "20", "--material-scenario", "activation-toggle"}, o, error));
        CHECK(error.find("--material-scenario: unknown scenario") != std::string::npos);
    }
    {   // The specular-grid acceptance is unchanged.
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", "specular-grid-env", "--material-toggle-every", "20",
                                   "--render-path", "visibility", "--rt", "on", "--lighting", "clustered", "--reflections", "ssr", "--lighting-denoise", "custom"},
                                  o, error);
        CAPTURE(error);
        CHECK(ok);
        CHECK(o.materialToggleEvery == 20);
    }
    {   // A material scenario that is not a specular grid is still refused.
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs({"--bench", "2", "--material-toggle-every", "20", "--material-scenario", "base-grid-sun"}, o, error));
    }
}
