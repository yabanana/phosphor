// F16 ticket 03: the command-line surface of F16 (options, values, refusals).  The tables below are typed from the
// ticket's option table (.scratch/f16/issues/03-options-report-support-table.md), never generated from the code under test.
#include "core/capture_signals.h"
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/oit_order.h"
#include "diagnostics/bench_report.h"
#include "renderer/gpu_types.h"

#include <doctest/doctest.h>

#include <charconv>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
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
        // F16.43 decision C: the engine default is legacy lighting, where footprint-lit forces the explicit form
        {"debug-transparency-corrupt footprint-lit", {"--debug-transparency-corrupt", "footprint-lit", "--render-path", "visibility"}},
        // F16.43 (G43b review item 1): stack-raster needs a lighting receiver (the explicit form it reverts)
        {"debug-transparency-corrupt stack-raster", {"--debug-transparency-corrupt", "stack-raster", "--render-path", "visibility", "--ao", "gtao"}},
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
    // F17 ticket 03b: schema 14 since F17
    CHECK(BENCH_REPORT_SCHEMA_VERSION == 14);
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

// ---------------------------------------------------------------------------------------------------------------------------
// The sections below name symbols that arrive with the code of the ticket.
// ---------------------------------------------------------------------------------------------------------------------------

namespace {

/// Runs one F16 option through the lane parser alone (no launcher implications, no validation) with the launcher's own error texts.
F16ParseResult parseDirect(const std::string& option, std::vector<std::string> values, LaunchOptions& o, std::string& error) {
    size_t pos = 0;
    auto next = [&]() -> std::optional<std::string_view> {
        if (pos >= values.size()) {
            error = option + " requires a value";
            return std::nullopt;
        }
        return std::string_view(values[pos++]);
    };
    F16ArgReader reader;
    reader.value = next;
    reader.count = [&](u32& target) {
        const auto value = next();
        if (!value) return false;
        u32 parsed = 0;
        const std::string copy(*value);
        const char* end = copy.data() + copy.size();
        const auto [ptr, ec] = std::from_chars(copy.data(), end, parsed);
        if (ec != std::errc{} || ptr != end || copy.empty()) {
            error = option + ": expected a non-negative integer, got '" + std::string(*value) + "'";
            return false;
        }
        target = parsed;
        return true;
    };
    return parseF16Option(option, reader, o, error);
}

struct OptionRow {
    const char* option;
    const char* legal;        // the legal values, as the ticket table lists them
    const char* defaultValue; // the default, as the ticket table lists it
};

// The ticket's option table, typed (the existing options `--debug-meshlets-corrupt` and `--material-toggle-every` have their own cases).
const std::vector<OptionRow>& optionTable() {
    static const std::vector<OptionRow> table = {
        {"--transparency", "on|off", "on"},
        {"--transmission", "rt|probes|raster|auto", "auto"},
        {"--particles", "on|off", "on"},
        {"--particle-capacity", "1 ... 1048576", "65536"},
        {"--particle-sort", "on|off", "on"},
        {"--decals", "on|off", "on"},
        {"--oit-debug", "rows|overflow", "(absent)"},
        {"--debug-oit-order", "forward|reversed|shuffle:N", "forward"},
        {"--debug-oit-skew", "1 ... 100000", "0"},
        {"--debug-oit-burst", "flag", "off"},
        {"--debug-imageblock", "4 ... 128, multiple of 4", "0"},
        {"--export-fog", "DIR", "(absent)"},
        {"--debug-transparency-corrupt", "names", "(absent)"},
        {"--debug-transparency-indexed", "flag", "off"},
        {"--debug-particles", "N frames", "0"},
        {"--debug-particles-corrupt", "names", "(absent)"},
        {"--debug-particles-dump", "DIR", "(absent)"},
        {"--debug-decals", "N frames", "0"},
        {"--debug-decals-corrupt", "names", "(absent)"},
        {"--debug-opaque-pyramid", "flag", "off"},
        {"--debug-opaque-pyramid-corrupt", "box", "(absent)"},
        {"--debug-opaque-depth", "N frames", "0"},
        {"--debug-opaque-depth-corrupt", "meshlet-depth", "(absent)"},
        {"--capture-linear-level", "N mip level", "0"},
        {"--debug-transmission-route", "on|off", "on"},
    };
    return table;
}

struct CorruptName {
    const char* name;
    u32         index; // typed from the ticket (02's TRANSPARENCY_CORRUPT_* / PARTICLE_CORRUPT_*; 03's host-side decal indices)
};

const std::vector<CorruptName>& transparencyCorrupt() {
    static const std::vector<CorruptName> table = {
        {"unsorted", 1}, {"overflow-opaque", 2}, {"sun", 3}, {"visibility", 4}, {"gi-normal", 5}, {"fog-opaque-depth", 6}, {"caster-opaque", 7},
        {"tlas-opaque", 8}, {"cull-mirrored", 9}, {"lag", 10}, {"reactive-off", 11}, {"reactive-limit-1", 12}, {"always-present", 13},
        {"blend-gate-off", 14},
        {"tt-gradient", 15}, {"lag-no-reset", 16},
        {"footprint-lit", 17}, // F16.43 decision C: the legacy variant of gate 43's control
        {"stack-raster", 18},  // F16.43 (G43b review item 1): the lit stack column's control
        {"no-full-twins", 19}, // F16 R7 closing review: the control of the visibility full-union overflow prewarm
        {"drawn-held", 20},    // F16 R7 residual review 2: the control of "nothing drawn routed is re-held"
        {"held-unroute", 21},  // F16 R7 residual review N1: the control of "a held BLEND add keeps a routed drawn record whole"
        {"rebuild-unroute", 22}, // F16 R7 final review 2: the control of "a run-time rebuild keeps N1's whole hold"
        {"union-unwaited", 23},  // F16.46 (WP UNION): the control of "a union-moving held delta waits for the union-keyed owners"
    };
    return table;
}
const std::vector<CorruptName>& particleCorrupt() {
    static const std::vector<CorruptName> table = {{"order", 1}, {"seed", 2}, {"drop", 3}, {"skip-group", 4}, {"reseed", 5}};
    return table;
}
const std::vector<CorruptName>& decalCorrupt() {
    static const std::vector<CorruptName> table = {{"mask", 1},  {"after-guides", 2}, {"no-overflow", 3}, {"quad-derivatives", 4}, {"normal-lerp", 5},
                                                   {"emission-guide", 6}, {"order", 7}, {"attach", 8}, {"stale", 9}};
    return table;
}

struct CaptureSignalRow {
    const char* name;
    u32         id;
    bool        scalar;
};
const std::vector<CaptureSignalRow>& captureSignals() {
    static const std::vector<CaptureSignalRow> table = {
        {"opaque", 13, false},        {"opaque-pyramid", 14, false}, {"opaque-depth", 15, true},   {"guide-albedo", 16, false},
        {"guide-normal", 17, false},  {"guide-material", 18, false}, {"guide-emission", 19, false}, {"resolve-normal", 20, false},
    };
    return table;
}

std::string readHelpBlock() {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/src/core/launch_options.h");
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    // The documentation comment runs from its title line to the last line before the first declaration (located by text, not by number).
    const size_t first = text.find("// LaunchOptions -- command-line switches of the app.");
    const size_t last = text.find("// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).");
    REQUIRE(first != std::string::npos);
    REQUIRE(last != std::string::npos);
    REQUIRE(first < last);
    return text.substr(first, last - first);
}

const char* const kGuideText = "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, --ao, "
                               "--lighting-denoise or --fog)";

} // namespace

TEST_CASE("F16 03: every option of the table is an F16 option of the lane parser and is in the --help block") {
    const std::string help = readHelpBlock();
    for (const OptionRow& row : optionTable()) {
        CAPTURE(row.option);
        CHECK(help.find(row.option) != std::string::npos);
        LaunchOptions o;
        std::string error;
        // A bogus value: the option is recognised (never NotMine) and its value is judged.
        const F16ParseResult result = parseDirect(row.option, {"1"}, o, error);
        CHECK(result != F16ParseResult::NotMine);
    }
    // The existing options of the table's neighbourhood and the F16 value of an existing one.
    CHECK(help.find("tcount") != std::string::npos);
    for (const CaptureSignalRow& s : captureSignals()) CHECK(help.find(s.name) != std::string::npos);
    LaunchOptions o;
    std::string error;
    CHECK(parseDirect("--specular-ms", {"on"}, o, error) == F16ParseResult::NotMine); // negative control: not an F16 option
    CHECK(parseDirect("--debug-meshlets-corrupt", {"tcount"}, o, error) == F16ParseResult::NotMine); // the launcher's own branch
}

TEST_CASE("F16 03: defaults are the owner's (batch 2026-11-19)") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({}, o, error));
    CHECK(o.transparency);
    CHECK(o.transmission == TransmissionTransport::Auto);
    CHECK(o.particles);
    CHECK(o.particleCapacity == 65536);
    CHECK(o.particleCapacity == PARTICLE_CAPACITY_DEFAULT);
    CHECK_FALSE(o.particleCapacityGiven);
    CHECK(o.particleSort);
    CHECK_FALSE(o.particleSortGiven);
    CHECK(o.decals);
    CHECK(o.oitDebug == OitDebug::Off);
    CHECK(o.debugOitOrder.kind == OitOrderKind::Forward);
    CHECK(o.debugOitOrder.seed == 0);
    CHECK(o.debugOitSkew == 0);
    CHECK_FALSE(o.debugOitBurst);
    CHECK(o.debugImageblock == 0);
    CHECK(o.exportFog.empty());
    CHECK(o.debugTransparencyCorrupt == 0);
    CHECK_FALSE(o.debugTransparencyIndexed);
    CHECK(o.debugParticles == 0);
    CHECK(o.debugParticlesCorrupt == 0);
    CHECK(o.debugParticlesDump.empty());
    CHECK(o.debugDecals == 0);
    CHECK(o.debugDecalsCorrupt == 0);
    CHECK_FALSE(o.debugOpaquePyramid);
    CHECK(o.debugOpaquePyramidCorrupt == 0);
    CHECK(o.debugOpaqueDepth == 0);
    CHECK(o.debugOpaqueDepthCorrupt == 0);
    CHECK(o.captureLinearLevel == 0);
    CHECK(o.debugTransmissionRoute);
    CHECK(o.debugMeshletsCorrupt == MeshletCorruption::None);
}

TEST_CASE("F16 03: every legal value parses and is stored") {
    LaunchOptions o;
    std::string error;
    for (const char* v : {"on", "off"}) {
        o = LaunchOptions{};
        REQUIRE(parseDirect("--transparency", {v}, o, error) == F16ParseResult::Parsed);
        CHECK(o.transparency == (std::string(v) == "on"));
        REQUIRE(parseDirect("--particles", {v}, o, error) == F16ParseResult::Parsed);
        CHECK(o.particles == (std::string(v) == "on"));
        REQUIRE(parseDirect("--decals", {v}, o, error) == F16ParseResult::Parsed);
        CHECK(o.decals == (std::string(v) == "on"));
        REQUIRE(parseDirect("--particle-sort", {v}, o, error) == F16ParseResult::Parsed);
        CHECK(o.particleSort == (std::string(v) == "on"));
        CHECK(o.particleSortGiven);
        REQUIRE(parseDirect("--debug-transmission-route", {v}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugTransmissionRoute == (std::string(v) == "on"));
    }
    const std::vector<std::pair<const char*, TransmissionTransport>> transports = {
        {"rt", TransmissionTransport::Rt}, {"probes", TransmissionTransport::Probes}, {"raster", TransmissionTransport::Raster},
        {"auto", TransmissionTransport::Auto}};
    for (const auto& [name, value] : transports) {
        o = LaunchOptions{};
        REQUIRE(parseDirect("--transmission", {name}, o, error) == F16ParseResult::Parsed);
        CHECK(o.transmission == value);
    }
    o = LaunchOptions{};
    REQUIRE(parseDirect("--oit-debug", {"rows"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.oitDebug == OitDebug::Rows);
    REQUIRE(parseDirect("--oit-debug", {"overflow"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.oitDebug == OitDebug::Overflow);
    for (const u32 n : {1u, 65536u, 1048576u}) {
        o = LaunchOptions{};
        REQUIRE(parseDirect("--particle-capacity", {std::to_string(n)}, o, error) == F16ParseResult::Parsed);
        CHECK(o.particleCapacity == n);
        CHECK(o.particleCapacityGiven);
    }
    REQUIRE(parseDirect("--debug-oit-order", {"forward"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOitOrder == OitOrder{OitOrderKind::Forward, 0});
    REQUIRE(parseDirect("--debug-oit-order", {"reversed"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOitOrder == OitOrder{OitOrderKind::Reversed, 0});
    REQUIRE(parseDirect("--debug-oit-order", {"shuffle:1"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOitOrder == OitOrder{OitOrderKind::Shuffle, 1});
    REQUIRE(parseDirect("--debug-oit-order", {"shuffle:4294967295"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOitOrder == OitOrder{OitOrderKind::Shuffle, 4294967295u});
    for (const u32 n : {1u, 100000u}) {
        REQUIRE(parseDirect("--debug-oit-skew", {std::to_string(n)}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugOitSkew == n);
    }
    for (const u32 n : {4u, 8u, 64u, 128u}) {
        REQUIRE(parseDirect("--debug-imageblock", {std::to_string(n)}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugImageblock == n);
    }
    REQUIRE(parseDirect("--debug-oit-burst", {}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOitBurst);
    REQUIRE(parseDirect("--debug-transparency-indexed", {}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugTransparencyIndexed);
    REQUIRE(parseDirect("--debug-opaque-pyramid", {}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOpaquePyramid);
    REQUIRE(parseDirect("--export-fog", {"fogdir"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.exportFog == "fogdir");
    REQUIRE(parseDirect("--debug-particles-dump", {"pdir"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugParticlesDump == "pdir");
    REQUIRE(parseDirect("--debug-particles", {"8"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugParticles == 8);
    REQUIRE(parseDirect("--debug-decals", {"4"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugDecals == 4);
    REQUIRE(parseDirect("--debug-opaque-depth", {"3"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOpaqueDepth == 3);
    REQUIRE(parseDirect("--capture-linear-level", {"5"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.captureLinearLevel == 5);
}

TEST_CASE("F16 03: an illegal value returns the error text with the value (negative controls)") {
    struct Bad {
        const char*              option;
        std::vector<std::string> values;
        const char*              mustContain; // the value the text must quote
    };
    const std::vector<Bad> bad = {
        {"--transparency", {"maybe"}, "maybe"},
        {"--transmission", {"fast"}, "fast"},
        {"--particles", {"2"}, "2"},
        {"--particle-sort", {"x"}, "x"},
        {"--decals", {"yes"}, "yes"},
        {"--oit-debug", {"columns"}, "columns"},
        {"--debug-oit-order", {"sideways"}, "sideways"},
        {"--debug-oit-order", {"shuffle:0"}, "shuffle:0"},
        {"--debug-oit-order", {"shuffle:4294967296"}, "shuffle:4294967296"},
        {"--debug-oit-order", {"shuffle:abc"}, "shuffle:abc"},
        {"--debug-oit-order", {"shuffle:"}, "shuffle:"},
        {"--debug-transparency-corrupt", {"bogus"}, "bogus"},
        {"--debug-particles-corrupt", {"bogus"}, "bogus"},
        {"--debug-decals-corrupt", {"bogus"}, "bogus"},
        {"--debug-opaque-pyramid-corrupt", {"triangle"}, "triangle"},
        {"--debug-opaque-depth-corrupt", {"depth"}, "depth"},
        {"--debug-transmission-route", {"never"}, "never"},
        {"--particle-capacity", {"0"}, "0"},
        {"--particle-capacity", {"1048577"}, "1048577"},
        {"--particle-capacity", {"many"}, "many"},
        {"--debug-oit-skew", {"0"}, "0"},
        {"--debug-oit-skew", {"100001"}, "100001"},
        {"--debug-imageblock", {"3"}, "3"},
        {"--debug-imageblock", {"6"}, "6"},
        {"--debug-imageblock", {"132"}, "132"},
        {"--debug-imageblock", {"0"}, "0"},
        {"--export-fog", {"--fog"}, "directory"},
        {"--debug-particles-dump", {""}, "directory"},
        {"--debug-particles", {"-1"}, "-1"},
    };
    for (const Bad& b : bad) {
        CAPTURE(b.option);
        CAPTURE(b.values.front());
        LaunchOptions o;
        std::string error;
        CHECK(parseDirect(b.option, b.values, o, error) == F16ParseResult::Failed);
        CHECK(error.find(b.option) != std::string::npos);
        CHECK(error.find(b.mustContain) != std::string::npos);
    }
    LaunchOptions o;
    std::string error;
    CHECK(parseDirect("--transparency", {}, o, error) == F16ParseResult::Failed); // a missing value
    CHECK(error.find("requires a value") != std::string::npos);
    // Through the launcher: the same texts.
    CHECK_FALSE(parseArgs({"--transparency", "maybe"}, o, error));
    CHECK(error.find("--transparency") != std::string::npos);
    CHECK_FALSE(parseArgs({"--transparency"}, o, error));
}

TEST_CASE("F16 03: each corruption value parses to the index constant (shared parser-index doctest with ticket 02)") {
    // The names and numbers are typed above from the ticket; the constants are 02's (gpu_types.h) and 03's host-side ones.
    const std::vector<u32> transparencyConstants = {
        TRANSPARENCY_CORRUPT_UNSORTED,     TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE, TRANSPARENCY_CORRUPT_SUN,
        TRANSPARENCY_CORRUPT_VISIBILITY,   TRANSPARENCY_CORRUPT_GI_NORMAL,       TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH,
        TRANSPARENCY_CORRUPT_CASTER_OPAQUE, TRANSPARENCY_CORRUPT_TLAS_OPAQUE,    TRANSPARENCY_CORRUPT_CULL_MIRRORED,
        TRANSPARENCY_CORRUPT_LAG,          TRANSPARENCY_CORRUPT_REACTIVE_OFF,    TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1,
        TRANSPARENCY_CORRUPT_ALWAYS_PRESENT, TRANSPARENCY_CORRUPT_BLEND_GATE_OFF, TRANSPARENCY_CORRUPT_TT_GRADIENT,
        TRANSPARENCY_CORRUPT_LAG_NO_RESET, TRANSPARENCY_CORRUPT_FOOTPRINT_LIT, TRANSPARENCY_CORRUPT_STACK_RASTER,
        TRANSPARENCY_CORRUPT_NO_FULL_TWINS, TRANSPARENCY_CORRUPT_DRAWN_HELD, TRANSPARENCY_CORRUPT_HELD_UNROUTE,
        TRANSPARENCY_CORRUPT_REBUILD_UNROUTE, TRANSPARENCY_CORRUPT_UNION_UNWAITED};
    REQUIRE(transparencyConstants.size() == transparencyCorrupt().size());
    for (size_t i = 0; i < transparencyCorrupt().size(); ++i) {
        const CorruptName& c = transparencyCorrupt()[i];
        CAPTURE(c.name);
        LaunchOptions o;
        std::string error;
        REQUIRE(parseDirect("--debug-transparency-corrupt", {c.name}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugTransparencyCorrupt == c.index);
        CHECK(c.index == transparencyConstants[i]);
    }
    const std::vector<u32> particleConstants = {PARTICLE_CORRUPT_ORDER, PARTICLE_CORRUPT_SEED, PARTICLE_CORRUPT_DROP, PARTICLE_CORRUPT_SKIP_GROUP,
                                                PARTICLE_CORRUPT_RESEED};
    REQUIRE(particleConstants.size() == particleCorrupt().size());
    for (size_t i = 0; i < particleCorrupt().size(); ++i) {
        const CorruptName& c = particleCorrupt()[i];
        CAPTURE(c.name);
        LaunchOptions o;
        std::string error;
        REQUIRE(parseDirect("--debug-particles-corrupt", {c.name}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugParticlesCorrupt == c.index);
        CHECK(c.index == particleConstants[i]);
    }
    const std::vector<u32> decalConstants = {DECAL_CORRUPT_MASK,   DECAL_CORRUPT_AFTER_GUIDES,   DECAL_CORRUPT_NO_OVERFLOW,
                                             DECAL_CORRUPT_QUAD_DERIVATIVES, DECAL_CORRUPT_NORMAL_LERP, DECAL_CORRUPT_EMISSION_GUIDE,
                                             DECAL_CORRUPT_ORDER,  DECAL_CORRUPT_ATTACH,         DECAL_CORRUPT_STALE};
    REQUIRE(decalConstants.size() == decalCorrupt().size());
    CHECK(DECAL_CORRUPT_NONE == 0);
    for (size_t i = 0; i < decalCorrupt().size(); ++i) {
        const CorruptName& c = decalCorrupt()[i];
        CAPTURE(c.name);
        LaunchOptions o;
        std::string error;
        REQUIRE(parseDirect("--debug-decals-corrupt", {c.name}, o, error) == F16ParseResult::Parsed);
        CHECK(o.debugDecalsCorrupt == c.index);
        CHECK(c.index == decalConstants[i]);
    }
    LaunchOptions o;
    std::string error;
    REQUIRE(parseDirect("--debug-opaque-pyramid-corrupt", {"box"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOpaquePyramidCorrupt == OPAQUE_PYRAMID_CORRUPT_BOX);
    CHECK(OPAQUE_PYRAMID_CORRUPT_BOX == 1);
    REQUIRE(parseDirect("--debug-opaque-depth-corrupt", {"meshlet-depth"}, o, error) == F16ParseResult::Parsed);
    CHECK(o.debugOpaqueDepthCorrupt == OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH);
    CHECK(OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH == 1);
    // tcount: the existing option's new value, stored in the enum appended at the end.
    REQUIRE(parseArgs({"--debug-meshlets-corrupt", "tcount", "--render-path", "visibility"}, o, error));
    CHECK(o.debugMeshletsCorrupt == MeshletCorruption::TCount);
    CHECK(static_cast<u32>(MeshletCorruption::TCount) == 4);
    CHECK_FALSE(parseArgs({"--debug-meshlets-corrupt", "bogus"}, o, error)); // negative control
    CHECK(error.find("tcount") != std::string::npos);
    // ocount (F16 closure, OIT5 review R1): the order ICB guard's negative control, appended after tcount.
    CHECK(error.find("ocount") != std::string::npos);
    REQUIRE(parseArgs({"--debug-meshlets-corrupt", "ocount", "--geometry-path", "mesh"}, o, error));
    CHECK(o.debugMeshletsCorrupt == MeshletCorruption::OCount);
    CHECK(static_cast<u32>(MeshletCorruption::OCount) == 5);
    CHECK_FALSE(parseArgs({"--debug-meshlets-corrupt", "ocount"}, o, error)); // needs the mesh path, as every value
}

TEST_CASE("F16 03: capture-signal ids 13-20 by name, scalar flag, error text") {
    for (const CaptureSignalRow& s : captureSignals()) {
        CAPTURE(s.name);
        const auto id = f16CaptureSignalId(s.name);
        REQUIRE(id.has_value());
        CHECK(id.value_or(0) == s.id);
        REQUIRE(f16CaptureSignalName(s.id) != nullptr);
        CHECK(std::string(f16CaptureSignalName(s.id)) == s.name);
        CHECK(captureSignalIsScalarF16(s.id) == s.scalar);
    }
    CHECK_FALSE(f16CaptureSignalId("hdr").has_value()); // ids 0-12 stay the launcher's
    CHECK_FALSE(f16CaptureSignalId("bogus").has_value());
    CHECK(f16CaptureSignalName(12) == nullptr);
    CHECK(f16CaptureSignalName(21) == nullptr);
    CHECK(CAPTURE_SIGNAL_OPAQUE == 13);
    CHECK(CAPTURE_SIGNAL_RESOLVE_NORMAL == 20);
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs({"--capture-linear-signal", "bogus"}, o, error));
    for (const CaptureSignalRow& s : captureSignals()) CHECK(error.find(s.name) != std::string::npos); // the text lists the eight names
    // Existing ids are unchanged.
    REQUIRE(parseArgs({"--capture-linear-signal", "reactive"}, o, error));
    CHECK(o.captureLinearSignal == 12);
    REQUIRE(parseArgs({"--capture-linear-signal", "hdr"}, o, error));
    CHECK(o.captureLinearSignal == 0);
    // Each new name parses through the launcher (unlit-visibility command line: ids 13-15 and 20 need nothing else).
    for (const CaptureSignalRow& s : captureSignals()) {
        CAPTURE(s.name);
        if (s.id >= 16 && s.id <= 19) {
            // Ids 16-19 need a DirectLightingPasses producer (here --ao gtao).
            REQUIRE(parseArgs({"--capture-linear-signal", s.name, "--ao", "gtao", "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4"},
                              o, error));
        } else {
            REQUIRE(parseArgs({"--capture-linear-signal", s.name, "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4"}, o, error));
        }
        CHECK(o.captureLinearSignal == s.id);
    }
}

namespace {

struct RefuseRow {
    const char*              label;
    std::vector<const char*> args;
    std::vector<const char*> named; // every option the message must name
};

// Every "refused when" row of the ticket's option table (message names both options), typed from the table.
const std::vector<RefuseRow>& refusals() {
    static const std::vector<RefuseRow> table = {
        {"transmission rt without rt", {"--transmission", "rt"}, {"--transmission", "--rt"}},
        {"transmission probes with rt", {"--transmission", "probes", "--rt", "on"}, {"--transmission", "--rt"}},
        {"transmission raster with transparency off", {"--transmission", "raster", "--transparency", "off", "--render-path", "visibility"},
         {"--transmission", "--transparency"}},
        {"transmission raster without visibility", {"--transmission", "raster"}, {"--transmission", "--render-path"}},
        {"transmission raster with metalfx denoise", {"--transmission", "raster", "--lighting-denoise", "metalfx", "--render-path", "visibility"},
         {"--transmission", "--lighting-denoise"}},
        {"particle-capacity with particles off", {"--particles", "off", "--particle-capacity", "16"}, {"--particle-capacity", "--particles"}},
        {"particle-sort off with particles off", {"--particles", "off", "--particle-sort", "off"}, {"--particle-sort", "--particles"}},
        {"particle-sort on with particles off", {"--particles", "off", "--particle-sort", "on"}, {"--particle-sort", "--particles"}},
        {"oit-debug without visibility", {"--oit-debug", "rows"}, {"--oit-debug", "--render-path"}},
        {"oit-debug with transparency off", {"--oit-debug", "overflow", "--render-path", "visibility", "--transparency", "off"},
         {"--oit-debug", "--transparency"}},
        {"debug-oit-order reversed without a transparency bench scenario", {"--debug-oit-order", "reversed"},
         {"--debug-oit-order", "--material-scenario"}},
        {"debug-oit-order shuffle without a transparency bench scenario", {"--debug-oit-order", "shuffle:7"},
         {"--debug-oit-order", "--material-scenario"}},
        {"debug-oit-skew with transparency off", {"--debug-oit-skew", "4", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-oit-skew", "--transparency"}},
        {"debug-oit-skew without visibility", {"--debug-oit-skew", "4"}, {"--debug-oit-skew", "--render-path"}},
        {"debug-oit-burst with transparency off", {"--debug-oit-burst", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-oit-burst", "--transparency"}},
        {"debug-oit-burst without visibility", {"--debug-oit-burst"}, {"--debug-oit-burst", "--render-path"}},
        {"debug-imageblock without visibility", {"--debug-imageblock", "16", "--frames", "4"}, {"--debug-imageblock", "--render-path"}},
        {"debug-imageblock without frames", {"--debug-imageblock", "16", "--render-path", "visibility"}, {"--debug-imageblock", "--frames"}},
        {"export-fog without fog", {"--export-fog", "d", "--frames", "4"}, {"--export-fog", "--fog"}},
        {"export-fog without frames", {"--export-fog", "d", "--fog", "on"}, {"--export-fog", "--frames"}},
        {"debug-transparency-corrupt with transparency off",
         {"--debug-transparency-corrupt", "unsorted", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-transparency-corrupt", "--transparency"}},
        {"debug-transparency-corrupt without visibility", {"--debug-transparency-corrupt", "unsorted"},
         {"--debug-transparency-corrupt", "--render-path"}},
        {"debug-transparency-corrupt visibility without shadows", {"--debug-transparency-corrupt", "visibility", "--render-path", "visibility"},
         {"--debug-transparency-corrupt", "--shadows"}},
        {"debug-transparency-corrupt gi-normal without gi", {"--debug-transparency-corrupt", "gi-normal", "--render-path", "visibility"},
         {"--debug-transparency-corrupt", "--gi"}},
        {"debug-transparency-corrupt fog-opaque-depth without fog", {"--debug-transparency-corrupt", "fog-opaque-depth", "--render-path", "visibility"},
         {"--debug-transparency-corrupt", "--fog"}},
        {"debug-transparency-corrupt caster-opaque without shadows", {"--debug-transparency-corrupt", "caster-opaque", "--render-path", "visibility"},
         {"--debug-transparency-corrupt", "--shadows"}},
        {"debug-transparency-corrupt tlas-opaque without rt", {"--debug-transparency-corrupt", "tlas-opaque", "--render-path", "visibility"},
         {"--debug-transparency-corrupt", "--rt"}},
        {"debug-transparency-corrupt reactive-off without temporal or metalfx",
         {"--debug-transparency-corrupt", "reactive-off", "--render-path", "visibility", "--lighting-denoise", "off"},
         {"--debug-transparency-corrupt", "--upscaler"}},
        {"debug-transparency-corrupt reactive-limit-1 without temporal",
         {"--debug-transparency-corrupt", "reactive-limit-1", "--render-path", "visibility"}, {"--debug-transparency-corrupt", "--upscaler"}},
        // F16.43 decision C: with a lighting receiver the transparency fragments already take the explicit form (a no-op control)
        {"debug-transparency-corrupt footprint-lit with a lighting receiver",
         {"--debug-transparency-corrupt", "footprint-lit", "--render-path", "visibility", "--ao", "gtao"}, {"--debug-transparency-corrupt", "--lighting"}},
        // F16.43 (G43b review item 1): under legacy lighting the lit fragments take the implicit coverage (a no-op control)
        {"debug-transparency-corrupt stack-raster under legacy lighting",
         {"--debug-transparency-corrupt", "stack-raster", "--render-path", "visibility"}, {"--debug-transparency-corrupt stack-raster", "--lighting"}},
        {"debug-transparency-indexed with transparency off", {"--debug-transparency-indexed", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-transparency-indexed", "--transparency"}},
        {"debug-transparency-indexed without visibility", {"--debug-transparency-indexed"}, {"--debug-transparency-indexed", "--render-path"}},
        {"debug-particles with particles off", {"--debug-particles", "8", "--particles", "off", "--frames", "8", "--fixed-timestep"},
         {"--debug-particles", "--particles"}},
        {"debug-particles without frames", {"--debug-particles", "8", "--fixed-timestep"}, {"--debug-particles", "--frames"}},
        {"debug-particles without fixed-timestep", {"--debug-particles", "8", "--frames", "8"}, {"--debug-particles", "--fixed-timestep"}},
        {"debug-particles-corrupt order without debug-particles", {"--debug-particles-corrupt", "order"},
         {"--debug-particles-corrupt", "--debug-particles"}},
        {"debug-particles-corrupt seed without debug-particles", {"--debug-particles-corrupt", "seed"},
         {"--debug-particles-corrupt", "--debug-particles"}},
        {"debug-particles-corrupt drop without debug-particles", {"--debug-particles-corrupt", "drop"},
         {"--debug-particles-corrupt", "--debug-particles"}},
        {"debug-particles-corrupt skip-group with particles off", {"--debug-particles-corrupt", "skip-group", "--particles", "off"},
         {"--debug-particles-corrupt", "--particles"}},
        {"debug-particles-corrupt reseed with transparency off", {"--debug-particles-corrupt", "reseed", "--transparency", "off"},
         {"--debug-particles-corrupt", "--transparency"}},
        {"debug-particles-dump without debug-particles", {"--debug-particles-dump", "d"}, {"--debug-particles-dump", "--debug-particles"}},
        {"debug-particles-dump with transparency off", {"--debug-particles-dump", "d", "--transparency", "off"},
         {"--debug-particles-dump", "--debug-particles"}},
        {"debug-decals with decals off", {"--debug-decals", "8", "--decals", "off"}, {"--debug-decals", "--decals"}},
        {"debug-decals-corrupt with decals off", {"--debug-decals-corrupt", "stale", "--decals", "off"}, {"--debug-decals-corrupt", "--decals"}},
        {"debug-decals-corrupt mask without debug-decals", {"--debug-decals-corrupt", "mask"}, {"--debug-decals-corrupt", "--debug-decals"}},
        {"debug-opaque-pyramid with transparency off", {"--debug-opaque-pyramid", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-opaque-pyramid", "--transparency"}},
        {"debug-opaque-pyramid without visibility", {"--debug-opaque-pyramid"}, {"--debug-opaque-pyramid", "--render-path"}},
        {"debug-opaque-pyramid with metalfx denoise", {"--debug-opaque-pyramid", "--lighting-denoise", "metalfx", "--render-path", "visibility"},
         {"--debug-opaque-pyramid", "--lighting-denoise"}},
        {"debug-opaque-pyramid-corrupt with transparency off", {"--debug-opaque-pyramid-corrupt", "box", "--transparency", "off"},
         {"--debug-opaque-pyramid-corrupt", "--transparency"}},
        {"debug-opaque-depth without visibility", {"--debug-opaque-depth", "4"}, {"--debug-opaque-depth", "--render-path"}},
        {"debug-opaque-depth with transparency off", {"--debug-opaque-depth", "4", "--render-path", "visibility", "--transparency", "off"},
         {"--debug-opaque-depth", "--transparency"}},
        {"debug-opaque-depth-corrupt without debug-opaque-depth", {"--debug-opaque-depth-corrupt", "meshlet-depth"},
         {"--debug-opaque-depth-corrupt", "--debug-opaque-depth"}},
        {"capture-linear-level without opaque-pyramid", {"--capture-linear-level", "2"}, {"--capture-linear-level", "--capture-linear-signal"}},
        {"capture-linear-level with another signal", {"--capture-linear-level", "2", "--capture-linear-signal", "opaque", "--capture-linear", "c.pfm",
                                                      "--render-path", "visibility", "--frames", "4"},
         {"--capture-linear-level", "--capture-linear-signal"}},
        {"debug-transmission-route off without raster", {"--debug-transmission-route", "off"}, {"--debug-transmission-route", "--transmission"}},
        {"debug-meshlets-corrupt tcount without the mesh path", {"--debug-meshlets-corrupt", "tcount"}, {"--debug-meshlets-corrupt", "--geometry-path"}},
        {"capture opaque with transparency off",
         {"--capture-linear-signal", "opaque", "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4", "--transparency", "off"},
         {"--capture-linear-signal", "--transparency"}},
        {"capture opaque-pyramid with transparency off",
         {"--capture-linear-signal", "opaque-pyramid", "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4", "--transparency", "off"},
         {"--capture-linear-signal", "--transparency"}},
        {"capture opaque-depth with transparency off",
         {"--capture-linear-signal", "opaque-depth", "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4", "--transparency", "off"},
         {"--capture-linear-signal", "--transparency"}},
        // Ids 13-15 without --render-path visibility hit the launcher's linear-capture rule: a refusal, not an F16 message.
        {"capture opaque without visibility", {"--capture-linear-signal", "opaque", "--capture-linear", "c.pfm", "--frames", "4"}, {}},
        {"capture opaque-depth without visibility", {"--capture-linear-signal", "opaque-depth", "--capture-linear", "c.pfm", "--frames", "4"}, {}},
        // The material-toggle rule (ticket 04): a transparency-bench scenario without a toggle target (oit-planes-4) is refused, the
        // message names both options; the toggle rigs (activation-toggle, ...) take the option only with a toggle target, so a static
        // reference such as activation-toggle/state=opaque is refused the same way.
        {"material-toggle-every with a rig that has no toggle target", {"--bench", "2", "--material-toggle-every", "20", "--material-scenario", "oit-planes-4"},
         {"--material-toggle-every", "--material-scenario"}},
        {"material-toggle-every with activation-toggle/state=opaque (a static reference, no toggle target)",
         {"--bench", "2", "--material-toggle-every", "20", "--material-scenario", "activation-toggle/state=opaque"}, {"--material-toggle-every", "--material-scenario"}},
    };
    return table;
}

} // namespace

TEST_CASE("F16 03: every row of 'refused when' is refused with a message naming both options") {
    for (const RefuseRow& row : refusals()) {
        CAPTURE(row.label);
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(row.args, o, error);
        CAPTURE(error);
        CHECK_FALSE(ok);
        for (const char* option : row.named) {
            CAPTURE(option);
            CHECK(error.find(option) != std::string::npos);
        }
    }
}

TEST_CASE("F16 03: ids 16-19 are refused without a DirectLightingPasses producer, with 38a's text verbatim") {
    for (const char* name : {"guide-albedo", "guide-normal", "guide-material", "guide-emission"}) {
        CAPTURE(name);
        const std::vector<const char*> base = {"--capture-linear-signal", name, "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4"};
        LaunchOptions o;
        std::string error;
        // The ticket's negative control: --shadows csm alone is no producer.
        auto withShadows = base;
        for (const char* extra : {"--shadows", "csm", "--rt", "off"}) withShadows.push_back(extra);
        CHECK_FALSE(parseArgs(withShadows, o, error));
        CHECK(error == kGuideText);
        // Neither is the atmosphere or the clouds alone; the plain unlit visibility path is refused too.
        auto withAtmosphere = base;
        for (const char* extra : {"--atmosphere", "on"}) withAtmosphere.push_back(extra);
        CHECK_FALSE(parseArgs(withAtmosphere, o, error));
        CHECK(error == kGuideText);
        CHECK_FALSE(parseArgs(base, o, error));
        CHECK(error == kGuideText);
        // Every producer of the condition accepts the id.
        for (const std::vector<const char*>& producer : std::vector<std::vector<const char*>>{
                 {"--ao", "gtao"}, {"--reflections", "ssr"}, {"--fog", "on"}, {"--lighting-denoise", "custom", "--ao", "gtao"}}) {
            auto accepted = base;
            for (const char* extra : producer) accepted.push_back(extra);
            const bool ok = parseArgs(accepted, o, error);
            CAPTURE(producer.front());
            CAPTURE(error);
            CHECK(ok);
            CHECK(o.captureLinearSignal >= 16);
        }
    }
}

TEST_CASE("F16 03: id 20 (resolve-normal) is accepted on the unlit visibility path, and the control can fail") {
    const auto refusedWithoutLighting = [](const char* signal) {
        LaunchOptions o;
        std::string error;
        return !parseArgs({"--capture-linear-signal", signal, "--capture-linear", "c.pfm", "--render-path", "visibility", "--frames", "4"}, o, error);
    };
    CHECK_FALSE(refusedWithoutLighting("resolve-normal")); // only the linear-capture rule applies
    CHECK(refusedWithoutLighting("guide-albedo"));          // the control: the same helper reports a refusal when there is one
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs({"--capture-linear-signal", "resolve-normal", "--capture-linear", "c.pfm", "--frames", "4"}, o, error)); // no visibility
}

TEST_CASE("F16 03: reactive-off parses with a denoised gate (OIT review M2) and is refused otherwise") {
    LaunchOptions o;
    std::string error;
    const bool denoised = parseArgs({"--debug-transparency-corrupt", "reactive-off", "--upscaler", "native", "--lighting-denoise", "metalfx",
                                     "--render-path", "visibility"}, o, error);
    CAPTURE(error);
    CHECK(denoised);
    CHECK(o.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_REACTIVE_OFF);
    const bool temporal = parseArgs({"--debug-transparency-corrupt", "reactive-off", "--upscaler", "temporal", "--render-path", "visibility"}, o, error);
    CAPTURE(error);
    CHECK(temporal);
    // The negative control: no temporal upscaler and no denoised reconstruction.
    CHECK_FALSE(parseArgs({"--debug-transparency-corrupt", "reactive-off", "--upscaler", "native", "--lighting-denoise", "off", "--render-path", "visibility"}, o, error));
    CHECK(error.find("--debug-transparency-corrupt") != std::string::npos);
    CHECK(error.find("--upscaler") != std::string::npos);
}

TEST_CASE("F16 03: --decals on parses with --tile-resolve and --adaptive-shading (directive N3)") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({"--decals", "on", "--tile-resolve"}, o, error));
    CHECK(o.decals);
    CHECK(o.tileResolve);
    REQUIRE(parseArgs({"--decals", "on", "--adaptive-shading"}, o, error));
    CHECK(o.decals);
    CHECK(o.adaptiveShading);
    // The negative control: the refusal path of the same helper does report a refusal when the line really is illegal.
    CHECK_FALSE(parseArgs({"--decals", "maybe", "--tile-resolve"}, o, error));
    CHECK(error.find("--decals") != std::string::npos);
}

TEST_CASE("F16 03: the values given are recorded (particle capacity and sort 'given' flags, forced Apple9 path)") {
    LaunchOptions plain, apple9;
    std::string error;
    for (const AcceptCase& c : acceptTable()) {
        CAPTURE(c.label);
        plain = LaunchOptions{};
        apple9 = LaunchOptions{};
        REQUIRE(parseArgs(c.args, plain, error));
        auto withFamily = c.args;
        withFamily.push_back("--force-family");
        withFamily.push_back("apple9");
        const bool ok = parseArgs(withFamily, apple9, error);
        CAPTURE(error);
        REQUIRE(ok);
        CHECK(apple9.forceApple9);
        // Same requested values with the effective capabilities reduced.
        CHECK(apple9.transparency == plain.transparency);
        CHECK(apple9.transmission == plain.transmission);
        CHECK(apple9.particles == plain.particles);
        CHECK(apple9.particleCapacity == plain.particleCapacity);
        CHECK(apple9.particleSort == plain.particleSort);
        CHECK(apple9.decals == plain.decals);
        CHECK(apple9.oitDebug == plain.oitDebug);
        CHECK(apple9.debugOitOrder == plain.debugOitOrder);
        CHECK(apple9.debugOitSkew == plain.debugOitSkew);
        CHECK(apple9.debugImageblock == plain.debugImageblock);
        CHECK(apple9.debugTransparencyCorrupt == plain.debugTransparencyCorrupt);
        CHECK(apple9.debugParticlesCorrupt == plain.debugParticlesCorrupt);
        CHECK(apple9.debugDecalsCorrupt == plain.debugDecalsCorrupt);
        CHECK(apple9.debugOpaqueDepth == plain.debugOpaqueDepth);
        CHECK(apple9.debugTransmissionRoute == plain.debugTransmissionRoute);
        CHECK(apple9.captureLinearLevel == plain.captureLinearLevel);
    }
    REQUIRE(parseArgs({"--particle-capacity", "65536", "--particle-sort", "on"}, plain, error));
    CHECK(plain.particleCapacityGiven);
    CHECK(plain.particleSortGiven);
}

TEST_CASE("F16 03: effectiveTransmission serves auto from the RT state and keeps an explicit request") {
    CHECK(effectiveTransmission(TransmissionTransport::Auto, true) == TransmissionTransport::Rt);
    CHECK(effectiveTransmission(TransmissionTransport::Auto, false) == TransmissionTransport::Probes);
    CHECK(effectiveTransmission(TransmissionTransport::Rt, false) == TransmissionTransport::Rt);
    CHECK(effectiveTransmission(TransmissionTransport::Probes, true) == TransmissionTransport::Probes);
    CHECK(effectiveTransmission(TransmissionTransport::Raster, true) == TransmissionTransport::Raster);
    CHECK(std::string(transmissionTransportName(TransmissionTransport::Auto)) == "auto");
    CHECK(std::string(transmissionTransportName(TransmissionTransport::Raster)) == "raster");
}
