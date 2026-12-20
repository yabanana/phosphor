// F16 ticket 03: report schema 13 (the `transparency`, `particles`, `decals` and `memory` objects) and their requested / effective
// state.  The key lists are typed from the ticket's report table, never read from the code under test.
#include "core/launch_options.h"
#include "diagnostics/bench_report.h"
#include "renderer/scene_upload_route.h"
#include "diagnostics/f16_report_state.h"
#include "renderer/material_support.h"
#include "renderer/overflow_skip.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <algorithm>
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

/// The report the engine builds for `args`: state from the options, facts derived the way an options-only caller can.
BenchReport reportFor(std::vector<const char*> args, F16SceneFacts* factsOut = nullptr) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(std::move(args), o, error);
    CAPTURE(error);
    REQUIRE(ok);
    F16SceneFacts facts = f16FactsFromOptions(o);
    if (factsOut) facts = *factsOut;
    BenchReport report;
    fillF16ReportState(o, facts, report);
    return report;
}

std::set<std::string> keysOf(const Json& object) {
    std::set<std::string> keys;
    for (const auto& item : object.items()) keys.insert(item.key());
    return keys;
}

const std::vector<std::string>& transparencyKeys() {
    static const std::vector<std::string> keys = {
        "present", "requested", "effective", "reason", "transmission_requested", "transmission_effective", "pass_present", "rows", "tile_width",
        "tile_height", "blended_instances_last", "held_blend_materials_last", "deferred_frames_total", "covered_pixels_last", "overflow_pixels_last",
        "overflow_pixels_max", "triangles_last", "capped_triangles", "capped_instances", "capped_frames_total", "unsorted_frames_total",
        "deferred_draws", "pyramid_levels", "pyramid_width", "pyramid_height", "pyramid_bytes", "pyramid_deferred_frames_total", "opaque_depth_bytes",
        "opaque_depth_deferred_frames_total", "raster_transport_materials", "raster_transport_instances", "lag_resets", "lag_reset_count",
        // F16 closure (OIT5, second review: guard = detection, bound proven): additive keys of schema 13 (readers use .get()).
        "order_shortfall_frames", "order_shortfall_first_frame"};
    return keys;
}
const std::vector<std::string>& particlesKeys() {
    static const std::vector<std::string> keys = {
        "present", "requested", "effective", "reason", "sort", "capacity", "support", "approximation", "alive_last", "spawned_total", "dropped_total",
        "steps_total", "first_step_frame", "deferred_frames_total", "checks", "check_failures", "sorted", "slices", "drawn_last", "collided_total"};
    return keys;
}
const std::vector<std::string>& decalsKeys() {
    static const std::vector<std::string> keys = {
        "present", "requested", "effective", "inactive_reason", "support", "approximation", "count_last", "tiles_touched_last", "dropped_last",
        "rejected_last", "deferred_frames_total", "unapplied_overflow_frames_total", "checks", "check_failures"};
    return keys;
}
// The ticket's spelling, in MemoryCategory order (Geometry, Textures, Upload, Transient, RenderTargets, Scene, RayTracing, Other).
const std::vector<std::string>& memoryCategoryKeys() {
    static const std::vector<std::string> keys = {"Geometry", "Textures", "Upload", "Transient", "RenderTargets", "Scene", "RayTracing", "Other"};
    return keys;
}

} // namespace

TEST_CASE("F16 03 report: schema 13 objects carry exactly the keys of the report table when present") {
    // F17 ticket 03b: schema 14 since F17
    CHECK(BENCH_REPORT_SCHEMA_VERSION == 14);
    BenchReport report = reportFor({"--render-path", "visibility"});
    const Json doc = Json::parse(reportToJson(report));
    // F17 ticket 03b: schema 14 since F17
    CHECK(doc.at("schema_version") == 14);
    const std::vector<std::pair<std::string, const std::vector<std::string>*>> objects = {
        {"transparency", &transparencyKeys()}, {"particles", &particlesKeys()}, {"decals", &decalsKeys()}};
    for (const auto& [name, expected] : objects) {
        CAPTURE(name);
        REQUIRE(doc.contains(name));
        const std::set<std::string> want(expected->begin(), expected->end());
        CHECK(keysOf(doc.at(name)) == want);
    }
    // Zero until the ticket that owns each counter fills it.
    const Json& t = doc.at("transparency");
    CHECK(t.at("pass_present") == false);
    CHECK(t.at("rows") == 0);
    CHECK(t.at("deferred_draws") == 0);
    CHECK(doc.at("particles").at("alive_last") == 0);
    CHECK(doc.at("decals").at("count_last") == 0);
}

TEST_CASE("F16 03 report: the objects are absent unless present, memory is in every report (negative control)") {
    BenchReport empty; // a default report: present = false everywhere
    const Json plain = Json::parse(reportToJson(empty));
    CHECK_FALSE(plain.contains("transparency"));
    CHECK_FALSE(plain.contains("particles"));
    CHECK_FALSE(plain.contains("decals"));
    REQUIRE(plain.contains("memory"));
    CHECK(keysOf(plain.at("memory").at("categories")) == std::set<std::string>(memoryCategoryKeys().begin(), memoryCategoryKeys().end()));

    // The control: a filled report whose `present` is cleared again must not contain the key.
    BenchReport report = reportFor({"--render-path", "visibility"});
    CHECK(Json::parse(reportToJson(report)).contains("transparency"));
    report.transparency.present = false;
    CHECK_FALSE(Json::parse(reportToJson(report)).contains("transparency"));
    report.particles.present = false;
    report.decals.present = false;
    const Json cleared = Json::parse(reportToJson(report));
    CHECK_FALSE(cleared.contains("particles"));
    CHECK_FALSE(cleared.contains("decals"));
}

TEST_CASE("F16 closure OIT5 report: the order ICB's short frames and the first one (null when none) are in every transparency object") {
    BenchReport report = reportFor({"--render-path", "visibility"});
    Json t = Json::parse(reportToJson(report)).at("transparency");
    CHECK(t.at("order_shortfall_frames") == 0);
    CHECK(t.at("order_shortfall_first_frame").is_null());
    report.transparency.orderShortfallFrames     = 3;
    report.transparency.orderShortfallFirstFrame = 17;
    t = Json::parse(reportToJson(report)).at("transparency");
    CHECK(t.at("order_shortfall_frames") == 3);
    CHECK(t.at("order_shortfall_first_frame") == 17);
    // Control: frame 0 is a real first frame, not "none".
    report.transparency.orderShortfallFirstFrame = 0;
    CHECK(Json::parse(reportToJson(report)).at("transparency").at("order_shortfall_first_frame") == 0);
}

TEST_CASE("F16 closure OIT5 fourth-sixth review: the scene object carries exactly its keys, with the unacquired / forced / whole-upload frames") {
    // The F5 scene table (schema 5) plus the additive keys of schema 13: the unacquired iterations, the forced full uploads and
    // (sixth review item 5, replacing forced_full_frames) every frame of the whole-mirror staging route with its reasons, the
    // frames flagged FrameFullUpload.  A forced full is no structure change by itself (fifth review item 3).
    static const std::vector<std::string> sceneKeys = {
        "mode", "instances", "slots", "buckets", "materials", "commands", "structure_changes", "queue_overflow", "upload_bytes",
        "delta_records", "visible", "culled_frustum", "culled_distance", "culled_size", "draw_commands", "cpu_commands",
        "unacquired_frames", "forced_full_uploads", "full_upload_frames"};
    BenchReport report;
    report.scene.present = true;
    report.scene.mode = "on";
    Json scene = Json::parse(reportToJson(report)).at("scene");
    CHECK(keysOf(scene) == std::set<std::string>(sceneKeys.begin(), sceneKeys.end()));
    CHECK(scene.at("unacquired_frames") == 0);
    CHECK(scene.at("forced_full_uploads") == 0);
    CHECK(scene.at("full_upload_frames").is_array());
    CHECK(scene.at("full_upload_frames").empty());
    report.scene.structureChanges  = 7;
    report.scene.unacquiredFrames  = 5;
    report.scene.forcedFullUploads = 4;
    report.scene.fullUploadFrames  = {{0, WholeUploadForced}, {9, WholeUploadForced | WholeUploadRealloc}, {39, WholeUploadRealloc},
                                      {79, WholeUploadForced}};
    scene = Json::parse(reportToJson(report)).at("scene");
    CHECK(scene.at("structure_changes") == 7);
    CHECK(scene.at("unacquired_frames") == 5);
    CHECK(scene.at("forced_full_uploads") == 4);
    const Json& full = scene.at("full_upload_frames");
    REQUIRE(full.size() == 4u);
    for (const Json& entry : full) CHECK(keysOf(entry) == std::set<std::string>{"frame", "reason"});
    CHECK(full.at(0).at("frame") == 0); // frame 0 is a real index
    CHECK(full.at(0).at("reason") == "forced");
    CHECK(full.at(1).at("frame") == 9);
    CHECK(full.at(1).at("reason") == "forced+realloc");
    CHECK(full.at(2).at("frame") == 39);
    CHECK(full.at(2).at("reason") == "realloc");
    CHECK(full.at(3).at("frame") == 79);
    CHECK(wholeUploadReasonName(WholeUploadNone) == "none");
    // Control: the keys are absent with the scene object.
    report.scene.present = false;
    CHECK_FALSE(Json::parse(reportToJson(report)).contains("scene"));
}

TEST_CASE("F16 03 report: every key of schema 12 is still there") {
    BenchReport report;
    report.rt.present = true;
    report.lighting.present = true;
    report.scene.present = true;
    report.materialsJson = R"({"schema":"phosphor.materials.v3","count":0})";
    report.subsurfaceJson = R"({"requested":"diffusion"})";
    // F16 R7 (closing reviews): the visibility path's overflow_skip object (Engine::finishBenchmark), with a forced-overflow verdict.
    std::array<OverflowSkipCounters, 3> start{}, now{};
    now[1].neutralHolds = 2u;
    report.overflowSkipJson = overflowSkipJson(overflowSkipReport(now, start, true, false));
    const Json doc = Json::parse(reportToJson(report));
    for (const char* key : {"schema_version", "bench", "device", "width", "height", "vsync", "ui", "frames", "fps", "gpu_allocations",
                            "cpu_heap_blocks_delta", "cpu_heap_bytes_delta", "frame_ms", "cpu_ms", "gpu_ms", "wait_ms", "gpu_timing",
                            "gpu_timing_unfused", "scene", "rt", "lighting", "materials", "subsurface", "overflow_skip"}) {
        CAPTURE(key);
        CHECK(doc.contains(key));
    }
    const Json& skip = doc.at("overflow_skip");
    CHECK(keysOf(skip) == std::set<std::string>{"visibility", "shadows", "direct", "misses", "holds", "neutral_holds", "fallbacks", "verdict"});
    for (const char* owner : {"visibility", "shadows", "direct"}) {
        CAPTURE(owner);
        CHECK(keysOf(skip.at(owner)) == std::set<std::string>{"misses", "holds", "neutral_holds", "fallbacks", "measured_misses", "measured_holds",
                                                              "measured_neutral_holds", "measured_fallbacks"});
    }
    CHECK(skip.at("shadows").at("neutral_holds") == 2);
    CHECK(skip.at("neutral_holds") == 2);
    CHECK(skip.at("holds") == 0);
    CHECK(skip.at("verdict") == "PASS");
    // Control: without the object (forward path, no visibility renderer) the key is omitted.
    report.overflowSkipJson.clear();
    CHECK_FALSE(Json::parse(reportToJson(report)).contains("overflow_skip"));
}

TEST_CASE("F16 03 report: the forward path reports effective false with reason 'forward path' on all three objects") {
    const Json doc = Json::parse(reportToJson(reportFor({})));
    CHECK(doc.at("transparency").at("present") == true);
    CHECK(doc.at("transparency").at("requested") == true);
    CHECK(doc.at("transparency").at("effective") == false);
    CHECK(doc.at("transparency").at("reason") == "forward path");
    CHECK(doc.at("transparency").at("pass_present") == false);
    CHECK(doc.at("particles").at("effective") == false);
    CHECK(doc.at("particles").at("reason") == "forward path");
    CHECK(doc.at("decals").at("effective") == false);
    CHECK(doc.at("decals").at("inactive_reason") == "forward path");
    CHECK(doc.at("particles").at("sort") == true);
    CHECK(doc.at("particles").at("capacity") == 65536);
}

TEST_CASE("F16 03 report: the visibility path is effective with an empty reason") {
    const Json doc = Json::parse(reportToJson(reportFor({"--render-path", "visibility"})));
    CHECK(doc.at("transparency").at("effective") == true);
    CHECK(doc.at("transparency").at("reason") == "");
    CHECK(doc.at("particles").at("effective") == true);
    CHECK(doc.at("particles").at("reason") == "");
    CHECK(doc.at("decals").at("effective") == true);
    CHECK(doc.at("decals").at("inactive_reason") == "");
}

TEST_CASE("F16 03 report: options off are reported as such") {
    const Json off = Json::parse(reportToJson(reportFor({"--render-path", "visibility", "--transparency", "off", "--decals", "off",
                                                         "--particle-capacity", "16", "--particle-sort", "off"})));
    // The option off is the most specific reason (it holds on every path).
    CHECK(off.at("transparency").at("requested") == false);
    CHECK(off.at("transparency").at("effective") == false);
    CHECK(off.at("transparency").at("reason") == "off");
    CHECK(off.at("decals").at("requested") == false);
    CHECK(off.at("decals").at("inactive_reason") == "off");
    // The requested values are echoed; particles stay requested, silenced by --transparency off.
    CHECK(off.at("particles").at("requested") == true);
    CHECK(off.at("particles").at("reason") == "transparency off");
    CHECK(off.at("particles").at("capacity") == 16);
    CHECK(off.at("particles").at("sort") == false);
    const Json particlesOff = Json::parse(reportToJson(reportFor({"--render-path", "visibility", "--particles", "off"})));
    CHECK(particlesOff.at("particles").at("requested") == false);
    CHECK(particlesOff.at("particles").at("effective") == false);
    CHECK(particlesOff.at("particles").at("reason") == "off");
}

TEST_CASE("F16 03 report: --transparency off silences particles (glass review m10), the control without the rule reports effective") {
    F16SceneFacts emitters;
    emitters.visibilityPath = true;
    emitters.emittersPresent = true; // an emitter scene state
    const BenchReport off = reportFor({"--render-path", "visibility", "--transparency", "off"}, &emitters);
    CHECK(off.particles.effective == false);
    CHECK(off.particles.reason == "transparency off");
    CHECK(off.particles.requested == true); // --particles itself is on
    const BenchReport on = reportFor({"--render-path", "visibility"}, &emitters);
    CHECK(on.particles.effective == true);
    CHECK(on.particles.reason.empty());

    // The negative control: a test-local copy of fillF16ReportState's particle rule with the m10 line ("transparency off") removed
    // reports effective for the same options.
    LaunchOptions o;
    std::string error;
    REQUIRE(parseArgs({"--render-path", "visibility", "--transparency", "off"}, o, error));
    const auto particleRuleWithoutM10 = [](const LaunchOptions& options, const F16SceneFacts& facts) {
        ParticlesReport p;
        p.reason = !options.particles ? "off" : !facts.visibilityPath ? "forward path" : ""; // the m10 branch is gone
        p.effective = p.reason.empty();
        return p;
    };
    const ParticlesReport control = particleRuleWithoutM10(o, emitters);
    CHECK(control.effective == true);
    CHECK(control.reason.empty());
    CHECK(control.effective != off.particles.effective);
}

TEST_CASE("F16 03 report: decals report why they are inactive (directive N3)") {
    const BenchReport tile = reportFor({"--decals", "on", "--tile-resolve"});
    CHECK(tile.decals.requested == true);
    CHECK(tile.decals.effective == false);
    CHECK(tile.decals.inactiveReason == "tile resolve");
    const BenchReport adaptive = reportFor({"--decals", "on", "--adaptive-shading"});
    CHECK(adaptive.decals.effective == false);
    CHECK(adaptive.decals.inactiveReason == "adaptive shading");
    // The control: the plain visibility path keeps decals on, the doctest that expects "tile resolve" there must fail.
    const BenchReport plain = reportFor({"--decals", "on", "--render-path", "visibility"});
    CHECK(plain.decals.effective == true);
    CHECK(plain.decals.inactiveReason != "tile resolve");
}

TEST_CASE("F16 03 report: transmission requested and effective") {
    CHECK(reportFor({}).transparency.transmissionRequested == "auto");
    CHECK(reportFor({}).transparency.transmissionEffective == "probes");
    CHECK(reportFor({"--rt", "on"}).transparency.transmissionEffective == "rt");
    CHECK(reportFor({"--rt", "on"}).transparency.transmissionRequested == "auto");
    const BenchReport rt = reportFor({"--transmission", "rt", "--rt", "on"});
    CHECK(rt.transparency.transmissionRequested == "rt");
    CHECK(rt.transparency.transmissionEffective == "rt");
    const BenchReport raster = reportFor({"--transmission", "raster", "--render-path", "visibility"});
    CHECK(raster.transparency.transmissionRequested == "raster");
    CHECK(raster.transparency.transmissionEffective == "raster");
    // RT requested but not serving the frame: auto falls back to the probes (the engine passes the real state).
    F16SceneFacts noRt;
    noRt.visibilityPath = true;
    noRt.rtActive = false;
    CHECK(reportFor({"--rt", "on", "--render-path", "visibility"}, &noRt).transparency.transmissionEffective == "probes");
}

TEST_CASE("F16 03 report: the particles and decals objects repeat the support-table entries") {
    const BenchReport report = reportFor({"--render-path", "visibility"});
    const MaterialSupportTable& table = currentSupportTable();
    CHECK(report.particles.support == "approximated"); // supportLevelName, as in the materials JSON systems[].support
    CHECK(report.decals.support == "approximated");
    CHECK(report.particles.approximation == std::string(table.systems.particles.approximation));
    CHECK(report.decals.approximation == std::string(table.systems.decals.approximation));
    CHECK(report.particles.approximation.find("no_shadows_cast") != std::string::npos);
    CHECK(report.decals.approximation.find("opaque_and_alpha_tested_receivers_only") != std::string::npos);
    CHECK(report.particles.approximation.find(';') != std::string::npos);
}

TEST_CASE("F16 03 report: --force-family apple9 reports the same requested and effective state") {
    const std::vector<std::vector<const char*>> lines = {
        {"--render-path", "visibility"},
        {},
        {"--render-path", "visibility", "--transparency", "off"},
        {"--decals", "on", "--tile-resolve"},
        {"--transmission", "raster", "--render-path", "visibility"},
        {"--particles", "off"},
    };
    for (const auto& line : lines) {
        const Json plain = Json::parse(reportToJson(reportFor(line)));
        auto family = line;
        family.push_back("--force-family");
        family.push_back("apple9");
        const Json apple9 = Json::parse(reportToJson(reportFor(family)));
        for (const char* object : {"transparency", "particles", "decals"}) {
            CAPTURE(object);
            CHECK(plain.at(object) == apple9.at(object));
        }
    }
}

TEST_CASE("F16 03 report: memory keys follow MemoryCategory order and the accumulator keeps last and maximum") {
    REQUIRE(memoryCategoryKeys().size() == MEMORY_CATEGORY_COUNT);
    for (u32 i = 0; i < MEMORY_CATEGORY_COUNT; ++i) {
        CAPTURE(i);
        CHECK(memoryCategoryKeys()[i] == f16MemoryCategoryKey(static_cast<MemoryCategory>(i)));
    }
    // The display names of memoryCategoryName have spaces and are NOT the JSON keys.
    CHECK(std::string(memoryCategoryName(MemoryCategory::RenderTargets)) != f16MemoryCategoryKey(MemoryCategory::RenderTargets));
    CHECK(std::string(f16MemoryCategoryKey(MemoryCategory::COUNT)) == "?");

    F16MemorySamples samples;
    samples.sample(MemoryCategory::Geometry, 100, 2);
    samples.sample(MemoryCategory::Geometry, 300, 3);
    samples.sample(MemoryCategory::Geometry, 200, 4); // last 200, max 300
    samples.sample(MemoryCategory::RayTracing, 7, 1);
    BenchReport report;
    samples.fill(report.memory);
    const Json doc = Json::parse(reportToJson(report));
    const Json& geometry = doc.at("memory").at("categories").at("Geometry");
    CHECK(geometry.at("bytes_last") == 200);
    CHECK(geometry.at("count_last") == 4);
    CHECK(geometry.at("bytes_max") == 300);
    CHECK(keysOf(geometry) == std::set<std::string>{"bytes_last", "count_last", "bytes_max"});
    CHECK(doc.at("memory").at("categories").at("RayTracing").at("bytes_max") == 7);
    CHECK(doc.at("memory").at("categories").at("Textures").at("bytes_max") == 0);
}
