// F16 ticket 03: the command-line surface of F16 (options, values, refusals).  The tables below are typed from the
// ticket's option table (.scratch/f16/issues/03-options-report-support-table.md), never generated from the code under test.
#include "core/launch_options.h"
#include "diagnostics/bench_report.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace phosphor;

namespace {

bool parseArgs(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
}

struct AcceptCase {
    const char* label;
    std::vector<const char*> args; // legal value plus the prerequisites that make the whole command line launchable
};

struct RefuseCase {
    const char* label;
    std::vector<const char*> args;
    std::vector<const char*> named; // every option the message must name
};

// One entry per option and legal value of the ticket's table (the whole command line is launchable on the base).
const std::vector<AcceptCase>& acceptTable() {
    static const std::vector<AcceptCase> table = {
        {"transparency on", {"--transparency", "on"}},
        {"transparency off", {"--transparency", "off"}},
        {"transmission auto", {"--transmission", "auto"}},
        {"transmission probes", {"--transmission", "probes"}},
        {"transmission rt", {"--transmission", "rt", "--rt", "on"}},
        {"transmission raster", {"--transmission", "raster", "--render-path", "visibility"}},
        {"particles on", {"--particles", "on"}},
        {"particles off", {"--particles", "off"}},
        {"particle-capacity min", {"--particle-capacity", "1"}},
        {"particle-capacity max", {"--particle-capacity", "1048576"}},
        {"particle-sort off", {"--particle-sort", "off"}},
        {"decals on", {"--decals", "on"}},
        {"decals off", {"--decals", "off"}},
        {"oit-debug rows", {"--oit-debug", "rows", "--render-path", "visibility"}},
        {"oit-debug overflow", {"--oit-debug", "overflow", "--render-path", "visibility"}},
        {"debug-oit-order forward", {"--debug-oit-order", "forward"}},
        {"debug-oit-skew min", {"--debug-oit-skew", "1", "--render-path", "visibility"}},
        {"debug-oit-skew max", {"--debug-oit-skew", "100000", "--render-path", "visibility"}},
        {"debug-oit-burst", {"--debug-oit-burst", "--render-path", "visibility"}},
        {"debug-imageblock min", {"--debug-imageblock", "4", "--render-path", "visibility", "--frames", "4"}},
        {"debug-imageblock max", {"--debug-imageblock", "128", "--render-path", "visibility", "--frames", "4"}},
        {"export-fog", {"--export-fog", "fogdir", "--fog", "on", "--frames", "4"}},
        {"debug-transparency-corrupt unsorted", {"--debug-transparency-corrupt", "unsorted", "--render-path", "visibility"}},
        {"debug-transparency-indexed", {"--debug-transparency-indexed", "--render-path", "visibility"}},
        {"debug-meshlets-corrupt tcount", {"--debug-meshlets-corrupt", "tcount", "--render-path", "visibility"}},
        {"debug-particles", {"--debug-particles", "8", "--frames", "8", "--fixed-timestep"}},
        {"debug-particles-corrupt skip-group", {"--debug-particles-corrupt", "skip-group"}},
        {"debug-particles-dump", {"--debug-particles-dump", "dumpdir", "--debug-particles", "8", "--frames", "8", "--fixed-timestep"}},
        {"debug-decals", {"--debug-decals", "8"}},
        {"debug-decals-corrupt stale", {"--debug-decals-corrupt", "stale"}},
        {"debug-opaque-pyramid", {"--debug-opaque-pyramid", "--render-path", "visibility"}},
        {"debug-opaque-pyramid-corrupt box", {"--debug-opaque-pyramid-corrupt", "box"}},
        {"debug-opaque-depth", {"--debug-opaque-depth", "8", "--render-path", "visibility"}},
        {"debug-opaque-depth-corrupt meshlet-depth", {"--debug-opaque-depth-corrupt", "meshlet-depth", "--debug-opaque-depth", "8", "--render-path", "visibility"}},
        {"capture-linear-level",
         {"--capture-linear-level", "2", "--capture-linear-signal", "opaque-pyramid", "--capture-linear", "cap.pfm", "--render-path", "visibility", "--frames", "4"}},
        {"debug-transmission-route off", {"--debug-transmission-route", "off", "--transmission", "raster", "--render-path", "visibility"}},
    };
    return table;
}

// The four negative controls of the ticket's gate 2: each is refused by a message that names both options.
const std::vector<RefuseCase>& refuseTable() {
    static const std::vector<RefuseCase> table = {
        {"raster-without-transparency", {"--transmission", "raster", "--transparency", "off"}, {"--transmission", "--transparency"}},
        {"raster-with-metalfx", {"--transmission", "raster", "--lighting-denoise", "metalfx"}, {"--transmission", "--lighting-denoise"}},
        {"probes-with-rt", {"--transmission", "probes", "--rt", "on"}, {"--transmission", "--rt"}},
        {"particles-check-without-transparency",
         {"--debug-particles", "8", "--transparency", "off", "--frames", "8", "--fixed-timestep"},
         {"--debug-particles", "--transparency"}},
    };
    return table;
}

} // namespace

TEST_CASE("F16 03: the report schema is 13") {
    CHECK(BENCH_REPORT_SCHEMA_VERSION == 13);
}

TEST_CASE("F16 03: every option of the ticket table is accepted with its prerequisites") {
    for (const AcceptCase& c : acceptTable()) {
        CAPTURE(c.label);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(c.args, o, error);
        CAPTURE(error);
        CHECK(ok);
    }
}

TEST_CASE("F16 03: the four refusal controls refuse with both option names") {
    for (const RefuseCase& c : refuseTable()) {
        CAPTURE(c.label);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(c.args, o, error);
        CHECK_FALSE(ok);
        for (const char* option : c.named) {
            CAPTURE(option);
            CAPTURE(error);
            CHECK(error.find(option) != std::string::npos);
        }
    }
}
