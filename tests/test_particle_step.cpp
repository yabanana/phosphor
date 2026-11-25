// F16 ticket 31a: particle pool kernels, step control, particle rigs and the CLI (portable doctests, no GPU).

#include <doctest/doctest.h>

#include "core/launch_options.h"

#include <string>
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

} // namespace

TEST_CASE("F31a the launcher accepts the particle rigs") {
    for (const char* rig : {"particles-pool", "particles-pool-late", "particles-budget/n=1048576"}) {
        CAPTURE(rig);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", rig, "--render-path", "visibility",
                                   "--geometry-path", "mesh", "--frames", "8"},
                                  options, error);
        CHECK_MESSAGE(ok, error);
    }
}
