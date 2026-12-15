// F16 ticket 03: parsing and validation of the F16 command-line surface, one section per lane.
// A lane section holds its parse helper, its validation helper and the names it owns, between the paired
// `// F16 section: <lane> begin|end` lines (the format `tools/f16_ticket_ready.py` reads for `allow_section`), so that a later
// ticket of the lane can be given exactly its section.  The two public functions at the end only dispatch.
// Parsing and refusals only: no rendering code reads these fields in this ticket.

#include "core/launch_options_f16.h"
#include "testbench/decal_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/transparency_validation.h"

#include <array>
#include <charconv>
#include <string_view>
#include <utility>

namespace phosphor {

namespace {

bool parseUnsigned(std::string_view text, u32& value) {
    const std::string copy(text); // from_chars reads a bounded range of a std::string, never the data() of a view
    const char* end = copy.data() + copy.size();
    const auto [ptr, ec] = std::from_chars(copy.data(), end, value);
    return ec == std::errc{} && ptr == end && !copy.empty();
}

bool refuse(std::string& error, std::string message) {
    error = std::move(message);
    return false;
}

F16ParseResult done(bool ok) { return ok ? F16ParseResult::Parsed : F16ParseResult::Failed; }

struct NamedValue {
    std::string_view name;
    u32              value;
};

/// "a, b or c" for the error text of an enumerated option.
template <size_t N>
std::string listNames(const std::array<NamedValue, N>& table) {
    std::string out;
    for (size_t i = 0; i < N; ++i) {
        if (i != 0) out += i + 1 == N ? " or " : ", ";
        out += std::string(table[i].name);
    }
    return out;
}

template <size_t N>
bool parseNamed(std::string_view arg, F16ArgReader& reader, const std::array<NamedValue, N>& table, u32& target, std::string& error) {
    const auto value = reader.value();
    if (!value) return false;
    for (const NamedValue& entry : table) {
        if (*value == entry.name) {
            target = entry.value;
            return true;
        }
    }
    return refuse(error, std::string(arg) + ": expected " + listNames(table) + ", got '" + std::string(*value) + "'");
}

bool parseOnOff(std::string_view arg, F16ArgReader& reader, bool& target, std::string& error) {
    const auto value = reader.value();
    if (!value) return false;
    if (*value == "on") target = true;
    else if (*value == "off") target = false;
    else return refuse(error, std::string(arg) + ": expected on or off, got '" + std::string(*value) + "'");
    return true;
}

/// An integer in [lo, hi] (the launcher's `needCount` reads it; the range error names the value).
bool parseRange(std::string_view arg, F16ArgReader& reader, u32 lo, u32 hi, u32& target, std::string& error) {
    u32 value = 0;
    if (!reader.count(value)) return false;
    if (value < lo || value > hi)
        return refuse(error, std::string(arg) + ": expected an integer in " + std::to_string(lo) + " ... " + std::to_string(hi) + ", got " +
                                 std::to_string(value));
    target = value;
    return true;
}

bool parseDirectory(std::string_view arg, F16ArgReader& reader, std::string& target, std::string& error) {
    const auto value = reader.value();
    if (!value) return false;
    if (value->empty() || value->starts_with("--")) return refuse(error, std::string(arg) + ": expected a directory");
    target = std::string(*value);
    return true;
}

} // namespace

// ---- F16 section: transparency begin ---------------------------------------------------------------------------------------
// --transparency, --transmission, --oit-debug, --debug-oit-*, --debug-imageblock, --debug-transparency-*, --debug-opaque-*,
// --debug-transmission-route; the transparency-bench predicate.

// 02's TRANSPARENCY_CORRUPT_* indices in the ticket's order (the parser-index doctest pins every name and number).
constexpr std::array<NamedValue, 23> kTransparencyCorrupt{{
    {"unsorted", TRANSPARENCY_CORRUPT_UNSORTED},
    {"overflow-opaque", TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE},
    {"sun", TRANSPARENCY_CORRUPT_SUN},
    {"visibility", TRANSPARENCY_CORRUPT_VISIBILITY},
    {"gi-normal", TRANSPARENCY_CORRUPT_GI_NORMAL},
    {"fog-opaque-depth", TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH},
    {"caster-opaque", TRANSPARENCY_CORRUPT_CASTER_OPAQUE},
    {"tlas-opaque", TRANSPARENCY_CORRUPT_TLAS_OPAQUE},
    {"cull-mirrored", TRANSPARENCY_CORRUPT_CULL_MIRRORED},
    {"lag", TRANSPARENCY_CORRUPT_LAG},
    {"reactive-off", TRANSPARENCY_CORRUPT_REACTIVE_OFF},
    {"reactive-limit-1", TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1},
    {"always-present", TRANSPARENCY_CORRUPT_ALWAYS_PRESENT},
    {"blend-gate-off", TRANSPARENCY_CORRUPT_BLEND_GATE_OFF},
    {"tt-gradient", TRANSPARENCY_CORRUPT_TT_GRADIENT},
    {"lag-no-reset", TRANSPARENCY_CORRUPT_LAG_NO_RESET},
    {"footprint-lit", TRANSPARENCY_CORRUPT_FOOTPRINT_LIT}, // F16.43 decision C
    {"stack-raster", TRANSPARENCY_CORRUPT_STACK_RASTER},   // F16.43 (G43b review item 1)
    {"no-full-twins", TRANSPARENCY_CORRUPT_NO_FULL_TWINS}, // F16 R7 closing review: test only (19, after G43b's 17 and 18)
    {"drawn-held", TRANSPARENCY_CORRUPT_DRAWN_HELD},       // F16 R7 residual review 2: test only (20)
    {"held-unroute", TRANSPARENCY_CORRUPT_HELD_UNROUTE},   // F16 R7 residual review N1: test only (21)
    {"rebuild-unroute", TRANSPARENCY_CORRUPT_REBUILD_UNROUTE}, // F16 R7 final review 2: test only (22)
    {"union-unwaited", TRANSPARENCY_CORRUPT_UNION_UNWAITED},   // F16.46 (WP UNION): test only (23)
}};

constexpr std::array<NamedValue, 4> kTransmission{{
    {"rt", static_cast<u32>(TransmissionTransport::Rt)},
    {"probes", static_cast<u32>(TransmissionTransport::Probes)},
    {"raster", static_cast<u32>(TransmissionTransport::Raster)},
    {"auto", static_cast<u32>(TransmissionTransport::Auto)},
}};

constexpr std::array<NamedValue, 2> kOitDebug{{
    {"rows", static_cast<u32>(OitDebug::Rows)},
    {"overflow", static_cast<u32>(OitDebug::Overflow)},
}};

static bool parseOitOrder(std::string_view arg, F16ArgReader& reader, OitOrder& target, std::string& error) {
    const auto value = reader.value();
    if (!value) return false;
    if (*value == "forward") {
        target = OitOrder{OitOrderKind::Forward, 0};
    } else if (*value == "reversed") {
        target = OitOrder{OitOrderKind::Reversed, 0};
    } else if (value->starts_with("shuffle:")) {
        u32 seed = 0;
        if (!parseUnsigned(value->substr(8), seed) || seed == 0)
            return refuse(error, std::string(arg) + ": shuffle needs a seed in 1 ... 4294967295 (shuffle:N), got '" + std::string(*value) + "'");
        target = OitOrder{OitOrderKind::Shuffle, seed};
    } else {
        return refuse(error, std::string(arg) + ": expected forward, reversed or shuffle:N, got '" + std::string(*value) + "'");
    }
    return true;
}

static F16ParseResult parseTransparencyLane(std::string_view arg, F16ArgReader& reader, LaunchOptions& o, std::string& error) {
    u32 index = 0;
    if (arg == "--transparency") return done(parseOnOff(arg, reader, o.transparency, error));
    if (arg == "--transmission") {
        if (!parseNamed(arg, reader, kTransmission, index, error)) return F16ParseResult::Failed;
        o.transmission = static_cast<TransmissionTransport>(index);
        return F16ParseResult::Parsed;
    }
    if (arg == "--oit-debug") {
        if (!parseNamed(arg, reader, kOitDebug, index, error)) return F16ParseResult::Failed;
        o.oitDebug = static_cast<OitDebug>(index);
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-oit-order") return done(parseOitOrder(arg, reader, o.debugOitOrder, error));
    if (arg == "--debug-oit-skew") return done(parseRange(arg, reader, 1, 100000, o.debugOitSkew, error));
    if (arg == "--debug-oit-burst") {
        o.debugOitBurst = true;
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-imageblock") {
        if (!parseRange(arg, reader, 4, 128, o.debugImageblock, error)) return F16ParseResult::Failed;
        if (o.debugImageblock % 4 != 0)
            return done(refuse(error, std::string(arg) + ": expected a multiple of 4 bytes, got " + std::to_string(o.debugImageblock)));
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-transparency-corrupt") return done(parseNamed(arg, reader, kTransparencyCorrupt, o.debugTransparencyCorrupt, error));
    if (arg == "--debug-transparency-indexed") {
        o.debugTransparencyIndexed = true;
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-opaque-pyramid") {
        o.debugOpaquePyramid = true;
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-opaque-pyramid-corrupt") {
        static constexpr std::array<NamedValue, 1> table{{{"box", OPAQUE_PYRAMID_CORRUPT_BOX}}};
        return done(parseNamed(arg, reader, table, o.debugOpaquePyramidCorrupt, error));
    }
    if (arg == "--debug-opaque-depth") return done(reader.count(o.debugOpaqueDepth));
    if (arg == "--debug-opaque-depth-corrupt") {
        static constexpr std::array<NamedValue, 1> table{{{"meshlet-depth", OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH}}};
        return done(parseNamed(arg, reader, table, o.debugOpaqueDepthCorrupt, error));
    }
    if (arg == "--debug-transmission-route") return done(parseOnOff(arg, reader, o.debugTransmissionRoute, error));
    return F16ParseResult::NotMine;
}

static bool validateTransparencyLane(const LaunchOptions& o, std::string& error) {
    const bool off = !o.transparency;
    // A debug option that exists only in the visibility path's transparency module.
    const auto needsModule = [&](bool given, const char* option) {
        if (!given) return true;
        if (off) return refuse(error, std::string(option) + " is refused with --transparency off");
        if (!o.visibility) return refuse(error, std::string(option) + " requires --render-path visibility");
        return true;
    };

    if (o.transmission == TransmissionTransport::Rt && !o.rtEnabled) return refuse(error, "--transmission rt requires --rt on");
    if (o.transmission == TransmissionTransport::Probes && o.rtEnabled)
        return refuse(error, "--transmission probes is refused with --rt on (the RT transport serves: use rt or auto)");
    if (o.transmission == TransmissionTransport::Raster) {
        if (off) return refuse(error, "--transmission raster is refused with --transparency off");
        if (o.lightingDenoise == LightingDenoiseMode::MetalFX)
            return refuse(error, "--transmission raster is refused with --lighting-denoise metalfx (the raster transport is not validated under the denoised reconstruction)");
        if (!o.visibility) return refuse(error, "--transmission raster requires --render-path visibility");
    }
    if (!o.debugTransmissionRoute && o.transmission != TransmissionTransport::Raster)
        return refuse(error, "--debug-transmission-route off requires --transmission raster");

    if (!needsModule(o.oitDebug != OitDebug::Off, "--oit-debug")) return false;
    if (o.debugOitOrder.kind != OitOrderKind::Forward && !isTransparencyBenchScenario(o.materialScene))
        return refuse(error, "--debug-oit-order requires a --material-scenario of the transparency bench");
    if (!needsModule(o.debugOitSkew != 0, "--debug-oit-skew")) return false;
    if (!needsModule(o.debugOitBurst, "--debug-oit-burst")) return false;
    if (o.debugImageblock != 0) {
        if (!o.visibility) return refuse(error, "--debug-imageblock requires --render-path visibility");
        if (!o.benchmark()) return refuse(error, "--debug-imageblock requires --frames");
    }
    if (!needsModule(o.debugTransparencyIndexed, "--debug-transparency-indexed")) return false;

    if (o.debugTransparencyCorrupt != TRANSPARENCY_CORRUPT_NONE) {
        if (!needsModule(true, "--debug-transparency-corrupt")) return false;
        const bool shadows = o.shadows != ShadowMode::Off;
        switch (o.debugTransparencyCorrupt) {
        case TRANSPARENCY_CORRUPT_VISIBILITY:
            if (!shadows) return refuse(error, "--debug-transparency-corrupt visibility requires --shadows rt|csm");
            break;
        case TRANSPARENCY_CORRUPT_GI_NORMAL:
            if (o.gi == GiMode::Off) return refuse(error, "--debug-transparency-corrupt gi-normal requires --gi");
            break;
        case TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH:
            if (!o.fog) return refuse(error, "--debug-transparency-corrupt fog-opaque-depth requires --fog on");
            break;
        case TRANSPARENCY_CORRUPT_CASTER_OPAQUE:
            if (!shadows) return refuse(error, "--debug-transparency-corrupt caster-opaque requires --shadows rt|csm");
            break;
        case TRANSPARENCY_CORRUPT_TLAS_OPAQUE:
            if (!o.rtEnabled) return refuse(error, "--debug-transparency-corrupt tlas-opaque requires --rt on");
            break;
        case TRANSPARENCY_CORRUPT_LAG:
        case TRANSPARENCY_CORRUPT_LAG_NO_RESET:
            // F16 closure (ticket 20b, residue W10-R10): one lag target serves one view; with --temporal-views N > 1 the frames
            // alternate between views, so the "previous frame" would belong to another view.
            if (o.temporalViews != 1)
                return refuse(error, std::string("--debug-transparency-corrupt ") + (o.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_LAG ? "lag" : "lag-no-reset") +
                                         " requires --temporal-views 1 (one lag target serves one view)");
            break;
        case TRANSPARENCY_CORRUPT_REACTIVE_OFF:
            // 20a's denoised gate runs --lighting-denoise metalfx (OIT review M2).
            if (!o.temporalUpscale && o.lightingDenoise != LightingDenoiseMode::MetalFX)
                return refuse(error, "--debug-transparency-corrupt reactive-off requires --upscaler temporal or --lighting-denoise metalfx");
            break;
        case TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1:
            if (!o.temporalUpscale) return refuse(error, "--debug-transparency-corrupt reactive-limit-1 requires --upscaler temporal");
            break;
        case TRANSPARENCY_CORRUPT_FOOTPRINT_LIT:
            // F16.43 decision C: under lighting receivers the transparency fragments already take the explicit form (no-op control).
            if (opaqueLightingReceivers(o))
                return refuse(error, "--debug-transparency-corrupt footprint-lit requires legacy lighting (no shadows, GI, reflections, AO, "
                                     "lighting denoiser, atmosphere, fog or clouds; --lighting legacy)");
            break;
        case TRANSPARENCY_CORRUPT_STACK_RASTER:
            // F16.43 (G43b review item 1): under legacy lighting the lit fragments take the implicit coverage (no-op control).
            if (!opaqueLightingReceivers(o))
                return refuse(error, "--debug-transparency-corrupt stack-raster requires a lighting receiver (shadows, GI, reflections, AO, "
                                     "the lighting denoiser, atmosphere, fog, clouds or --lighting other than legacy)");
            break;
        default: break;
        }
    }

    if (o.debugOpaquePyramid) {
        if (!needsModule(true, "--debug-opaque-pyramid")) return false;
        if (o.lightingDenoise == LightingDenoiseMode::MetalFX)
            return refuse(error, "--debug-opaque-pyramid is refused with --lighting-denoise metalfx (the raster transport is refused there)");
    }
    if (o.debugOpaquePyramidCorrupt != OPAQUE_PYRAMID_CORRUPT_NONE && off)
        return refuse(error, "--debug-opaque-pyramid-corrupt is refused with --transparency off");
    if (!needsModule(o.debugOpaqueDepth != 0, "--debug-opaque-depth")) return false;
    if (o.debugOpaqueDepthCorrupt != OPAQUE_DEPTH_CORRUPT_NONE && o.debugOpaqueDepth == 0)
        return refuse(error, "--debug-opaque-depth-corrupt requires --debug-opaque-depth N");
    return true;
}

const char* transmissionTransportName(TransmissionTransport transport) {
    switch (transport) {
    case TransmissionTransport::Rt: return "rt";
    case TransmissionTransport::Probes: return "probes";
    case TransmissionTransport::Raster: return "raster";
    case TransmissionTransport::Auto: break;
    }
    return "auto";
}

bool isTransparencyBenchScenario(std::string_view scenario) { return TransparencyValidation::validScenario(scenario); }

bool transparencyToggleAccepted(std::string_view scenario, bool hasToggleTarget) {
    // The four toggle rigs of the F16 option table (ticket 03), compared by base name (ticket 22: activation-toggle/declared=1 toggles
    // too); 22, 24, 27b and 38c add them to the bench with their targets, and the target decides (a static reference has none).
    constexpr std::array<std::string_view, 4> kToggleRigs{"activation-toggle", "route-toggle", "ras-volume-toggle", "decal-toggle"};
    const std::string_view base = scenario.substr(0, scenario.find('/'));
    for (const std::string_view rig : kToggleRigs)
        if (base == rig) return hasToggleTarget;
    return false;
}
// ---- F16 section: transparency end -----------------------------------------------------------------------------------------

// ---- F16 section: particles begin ------------------------------------------------------------------------------------------
// --particles, --particle-capacity, --particle-sort, --debug-particles, --debug-particles-corrupt, --debug-particles-dump.

bool isParticleBenchScenario(std::string_view scenario) { return ParticleValidation::validScenario(scenario); }

constexpr std::array<NamedValue, 5> kParticleCorrupt{{
    {"order", PARTICLE_CORRUPT_ORDER},
    {"seed", PARTICLE_CORRUPT_SEED},
    {"drop", PARTICLE_CORRUPT_DROP},
    {"skip-group", PARTICLE_CORRUPT_SKIP_GROUP},
    {"reseed", PARTICLE_CORRUPT_RESEED},
}};

static F16ParseResult parseParticlesLane(std::string_view arg, F16ArgReader& reader, LaunchOptions& o, std::string& error) {
    if (arg == "--particles") return done(parseOnOff(arg, reader, o.particles, error));
    if (arg == "--particle-capacity") {
        if (!parseRange(arg, reader, 1, PARTICLE_CAPACITY_MAX, o.particleCapacity, error)) return F16ParseResult::Failed;
        o.particleCapacityGiven = true;
        return F16ParseResult::Parsed;
    }
    if (arg == "--particle-sort") {
        if (!parseOnOff(arg, reader, o.particleSort, error)) return F16ParseResult::Failed;
        o.particleSortGiven = true;
        return F16ParseResult::Parsed;
    }
    if (arg == "--debug-particles") return done(reader.count(o.debugParticles));
    if (arg == "--debug-particles-corrupt") return done(parseNamed(arg, reader, kParticleCorrupt, o.debugParticlesCorrupt, error));
    if (arg == "--debug-particles-dump") return done(parseDirectory(arg, reader, o.debugParticlesDump, error));
    return F16ParseResult::NotMine;
}

static bool validateParticlesLane(const LaunchOptions& o, std::string& error) {
    if (o.particleCapacityGiven && !o.particles) return refuse(error, "--particle-capacity is refused with --particles off");
    if (o.particleSortGiven && !o.particles) return refuse(error, "--particle-sort is refused with --particles off");
    if (o.debugParticles != 0) {
        // With --transparency off no particles exist (glass review m10): the self-check has nothing to check.
        if (!o.particles) return refuse(error, "--debug-particles is refused with --particles off");
        if (!o.transparency) return refuse(error, "--debug-particles is refused with --transparency off (no particles exist then)");
        if (!o.benchmark() || !o.fixedTimestep) return refuse(error, "--debug-particles requires --frames and --fixed-timestep");
    }
    switch (o.debugParticlesCorrupt) {
    case PARTICLE_CORRUPT_ORDER:
    case PARTICLE_CORRUPT_SEED:
    case PARTICLE_CORRUPT_DROP:
        if (o.debugParticles == 0) return refuse(error, "--debug-particles-corrupt order|seed|drop requires --debug-particles N");
        break;
    case PARTICLE_CORRUPT_SKIP_GROUP:
    case PARTICLE_CORRUPT_RESEED:
        if (!o.particles) return refuse(error, "--debug-particles-corrupt skip-group|reseed is refused with --particles off");
        if (!o.transparency) return refuse(error, "--debug-particles-corrupt skip-group|reseed is refused with --transparency off");
        break;
    default: break;
    }
    if (!o.debugParticlesDump.empty() && o.debugParticles == 0) return refuse(error, "--debug-particles-dump requires --debug-particles N");
    return true;
}
// ---- F16 section: particles end --------------------------------------------------------------------------------------------

// ---- F16 section: decals begin ---------------------------------------------------------------------------------------------
// --decals, --debug-decals, --debug-decals-corrupt.  (`--decals on` with --tile-resolve or --adaptive-shading parses: the
// report says why decals are inactive, directive N3.)

bool isDecalBenchScenario(std::string_view scenario) { return DecalValidation::validScenario(scenario); }

constexpr std::array<NamedValue, 9> kDecalCorrupt{{
    {"mask", DECAL_CORRUPT_MASK},
    {"after-guides", DECAL_CORRUPT_AFTER_GUIDES},
    {"no-overflow", DECAL_CORRUPT_NO_OVERFLOW},
    {"quad-derivatives", DECAL_CORRUPT_QUAD_DERIVATIVES},
    {"normal-lerp", DECAL_CORRUPT_NORMAL_LERP},
    {"emission-guide", DECAL_CORRUPT_EMISSION_GUIDE},
    {"order", DECAL_CORRUPT_ORDER},
    {"attach", DECAL_CORRUPT_ATTACH},
    {"stale", DECAL_CORRUPT_STALE},
}};

static F16ParseResult parseDecalsLane(std::string_view arg, F16ArgReader& reader, LaunchOptions& o, std::string& error) {
    if (arg == "--decals") return done(parseOnOff(arg, reader, o.decals, error));
    if (arg == "--debug-decals") return done(reader.count(o.debugDecals));
    if (arg == "--debug-decals-corrupt") return done(parseNamed(arg, reader, kDecalCorrupt, o.debugDecalsCorrupt, error));
    return F16ParseResult::NotMine;
}

static bool validateDecalsLane(const LaunchOptions& o, std::string& error) {
    if (o.debugDecals != 0 && !o.decals) return refuse(error, "--debug-decals is refused with --decals off");
    if (o.debugDecalsCorrupt != DECAL_CORRUPT_NONE && !o.decals) return refuse(error, "--debug-decals-corrupt is refused with --decals off");
    if (o.debugDecalsCorrupt == DECAL_CORRUPT_MASK && o.debugDecals == 0)
        return refuse(error, "--debug-decals-corrupt mask requires --debug-decals N");
    return true;
}
// ---- F16 section: decals end -----------------------------------------------------------------------------------------------

// ---- F16 section: capture begin --------------------------------------------------------------------------------------------
// --capture-linear-level and the capture-signal ids 13-20 (names, refusals).

struct CaptureSignalName {
    u32              id;
    std::string_view name;
};

constexpr std::array<CaptureSignalName, 8> kCaptureSignals{{
    {CAPTURE_SIGNAL_OPAQUE, "opaque"},
    {CAPTURE_SIGNAL_OPAQUE_PYRAMID, "opaque-pyramid"},
    {CAPTURE_SIGNAL_OPAQUE_DEPTH, "opaque-depth"},
    {CAPTURE_SIGNAL_GUIDE_ALBEDO, "guide-albedo"},
    {CAPTURE_SIGNAL_GUIDE_NORMAL, "guide-normal"},
    {CAPTURE_SIGNAL_GUIDE_MATERIAL, "guide-material"},
    {CAPTURE_SIGNAL_GUIDE_EMISSION, "guide-emission"},
    {CAPTURE_SIGNAL_RESOLVE_NORMAL, "resolve-normal"},
}};

static F16ParseResult parseCaptureLane(std::string_view arg, F16ArgReader& reader, LaunchOptions& o, std::string&) {
    if (arg == "--capture-linear-level") return done(reader.count(o.captureLinearLevel));
    return F16ParseResult::NotMine;
}

static bool validateCaptureLane(const LaunchOptions& o, std::string& error) {
    const u32 id = o.captureLinearSignal;
    if (o.captureLinearLevel != 0 && id != CAPTURE_SIGNAL_OPAQUE_PYRAMID)
        return refuse(error, "--capture-linear-level requires --capture-linear-signal opaque-pyramid");
    const char* name = f16CaptureSignalName(id);
    if (!name) return true;
    if (id >= CAPTURE_SIGNAL_OPAQUE && id <= CAPTURE_SIGNAL_OPAQUE_DEPTH) {
        // The opaque colour pyramid and depth copy belong to the transparency module of the visibility path.
        if (!o.visibility) return refuse(error, std::string("--capture-linear-signal ") + name + " requires --render-path visibility");
        if (!o.transparency) return refuse(error, std::string("--capture-linear-signal ") + name + " is refused with --transparency off");
    }
    if (id >= CAPTURE_SIGNAL_GUIDE_ALBEDO && id <= CAPTURE_SIGNAL_GUIDE_EMISSION) {
        // The module that creates DirectLightingPasses (the condition of src/app/engine.cpp); 38a's text, verbatim.
        const bool producer = o.directLighting != DirectLightingMode::Legacy || o.gi != GiMode::Off || o.reflections != ReflectionMode::Off ||
                              o.ao != AoMode::Off || o.lightingDenoise != LightingDenoiseMode::Off || o.fog;
        if (!producer)
            return refuse(error, "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, --ao, "
                                 "--lighting-denoise or --fog)");
    }
    // resolve-normal (20): only the linear-capture rule of the launcher (it exists in the unlit visibility mode too).
    return true;
}

std::optional<u32> f16CaptureSignalId(std::string_view name) {
    for (const CaptureSignalName& entry : kCaptureSignals)
        if (entry.name == name) return entry.id;
    return std::nullopt;
}

const char* f16CaptureSignalName(u32 id) {
    // The table's names are string literals: the data pointer is NUL terminated.
    for (const CaptureSignalName& entry : kCaptureSignals)
        if (entry.id == id) return entry.name.data();
    return nullptr;
}

bool f16CaptureSignalHasProducer(u32 id) {
    return id >= CAPTURE_SIGNAL_OPAQUE && id <= CAPTURE_SIGNAL_RESOLVE_NORMAL; // 23: 13, 14; 23b: 15; 38a: 16-20
}
// ---- F16 section: capture end ----------------------------------------------------------------------------------------------

// ---- F16 section: export begin ---------------------------------------------------------------------------------------------
// --export-fog.

static F16ParseResult parseExportLane(std::string_view arg, F16ArgReader& reader, LaunchOptions& o, std::string& error) {
    if (arg == "--export-fog") return done(parseDirectory(arg, reader, o.exportFog, error));
    return F16ParseResult::NotMine;
}

static bool validateExportLane(const LaunchOptions& o, std::string& error) {
    if (o.exportFog.empty()) return true;
    if (!o.fog) return refuse(error, "--export-fog requires --fog on");
    if (!o.benchmark()) return refuse(error, "--export-fog requires --frames");
    return true;
}
// ---- F16 section: export end -----------------------------------------------------------------------------------------------


F16ParseResult parseF16Option(std::string_view arg, F16ArgReader& reader, LaunchOptions& out, std::string& error) {
    using Parser = F16ParseResult (*)(std::string_view, F16ArgReader&, LaunchOptions&, std::string&);
    constexpr std::array<Parser, 5> lanes{parseTransparencyLane, parseParticlesLane, parseDecalsLane, parseCaptureLane, parseExportLane};
    for (const Parser lane : lanes) {
        const F16ParseResult result = lane(arg, reader, out, error);
        if (result != F16ParseResult::NotMine) return result;
    }
    return F16ParseResult::NotMine;
}

bool validateF16Options(const LaunchOptions& o, std::string& error) {
    using Validator = bool (*)(const LaunchOptions&, std::string&);
    constexpr std::array<Validator, 5> lanes{validateTransparencyLane, validateParticlesLane, validateDecalsLane, validateCaptureLane,
                                             validateExportLane};
    for (const Validator lane : lanes)
        if (!lane(o, error)) return false;
    return true;
}

} // namespace phosphor
