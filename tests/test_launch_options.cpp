#include "core/capture_signals.h"
#include "diagnostics/bench_report.h"
#include "options/launch_options.h"
#include "options/option_table.h"
#include "renderer/gpu_types.h"
#include "renderer/rt_proxy_transition.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

bool parse(std::vector<const char*> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    return parseLaunchOptions(static_cast<int>(args.size()), args.data(), out, error);
}

// The words of the line are separated by spaces.
bool parseLine(const char* line, LaunchOptions& out, std::string& error) {
    std::istringstream             stream(line);
    const std::vector<std::string> words{std::istream_iterator<std::string>(stream), {}};
    std::vector<const char*>       args;
    for (const std::string& word : words) args.push_back(word.c_str());
    return parse(args, out, error);
}

} // namespace

TEST_CASE("rf.76.reader: a number is the whole text") {
    CHECK(readU32("0") == 0u);
    CHECK(readU32("4294967295") == 4294967295u);
    for (const char* bad : {"", "-1", "+1", " 1", "1 ", "1x", "4294967296", "nan", "inf"}) {
        CAPTURE(bad);
        CHECK_FALSE(readU32(bad).has_value());
    }
    CHECK(readFloat("-2.5") == -2.5f);
    CHECK(readFloat(" +1e1") == 10.0f); // std::strtof skips leading blanks and takes a sign
    for (const char* bad : {"", "1 ", "1x", "nan", "inf", "-inf", "1e99"}) {
        CAPTURE(bad);
        CHECK_FALSE(readFloat(bad).has_value());
    }
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--gpu-capture-over", "inf"}, o, err));
    CHECK(err == "--gpu-capture-over: expected a positive number of ms, got 'inf'");
}

TEST_CASE("rf.76.help: every option is described and listed") {
    const std::string help = launchOptionsHelp();
    for (const Option& option : launchOptionTable()) {
        CAPTURE(option.name);
        CHECK_FALSE(option.help.empty());
        CHECK(help.find("  " + std::string(option.name)) != std::string::npos);
    }
}

// The words of "a|b|c", "a, b or c" or "a|b"; shuffle:N stands for any seed.
static std::set<std::string> wordsOf(std::string text) {
    for (const std::string_view separator : {", ", " or ", "|"})
        for (size_t at; (at = text.find(separator)) != std::string::npos;) text.replace(at, separator.size(), " ");
    std::istringstream stream(text);
    return {std::istream_iterator<std::string>(stream), {}};
}

TEST_CASE("rf.76.help: the placeholder, the refusal and the reader of a choice name the same words") {
    for (const Option& option : launchOptionTable()) {
        if (option.value.find('|') == std::string_view::npos) continue;
        CAPTURE(option.name);
        LaunchOptions out;
        std::string   refusal(option.refusal);
        REQUIRE(option.store(out, "?", refusal) == Read::Rejected);
        const std::string_view lead = refusal.find("expected ") != std::string::npos ? "expected " : "must be ";
        REQUIRE(refusal.find(lead) != std::string::npos);
        CHECK(wordsOf(refusal.substr(refusal.find(lead) + lead.size())) == wordsOf(std::string(option.value)));
        for (std::string word : wordsOf(std::string(option.value))) {
            if (word == "shuffle:N") word = "shuffle:1";
            CHECK(option.store(out, word, refusal) == Read::Ok);
        }
    }
}

TEST_CASE("rf.53.denoiser-values-are-off-and-custom") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--lighting-denoise", "metalfx"}, o, err));
    CHECK(err == "--lighting-denoise: expected off or custom");
}

TEST_CASE("launch options: --switch-sequence") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--bench", "2", "--frames", "100", "--switch-every", "20", "--switch-sequence", "2,4"}, o, err));
    REQUIRE(o.switchSequence.size() == 2);
    CHECK(o.switchSequence[0] == 1);
    CHECK(o.switchSequence[1] == 3);
    LaunchOptions bad;
    CHECK_FALSE(parse({"--bench", "2", "--switch-every", "20", "--switch-sequence", "4,2"}, bad, err)); // must start at --bench
    CHECK_FALSE(parse({"--bench", "2", "--switch-every", "20", "--switch-sequence", "2,"}, bad, err));  // empty entry
    CHECK_FALSE(parse({"--bench", "2", "--switch-every", "20", "--switch-sequence", "2,9"}, bad, err)); // beyond the bench count
    CHECK_FALSE(parse({"--bench", "2", "--switch-sequence", "2,4"}, bad, err));                          // needs --switch-every
}

TEST_CASE("launch options: defaults are interactive") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK_FALSE(o.bench.has_value());
    CHECK_FALSE(o.benchmark());
    CHECK(o.vsync);
    CHECK(o.ui);
    CHECK(o.warmup == 120);
}

TEST_CASE("launch options: benchmark switches") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--bench", "3", "--frames", "600", "--warmup", "10", "--no-vsync", "--no-ui",
                   "--fixed-timestep", "--switch-every", "20", "--simulate-pressure", "--capture", "out.png",
                   "--report", "r.json", "--dump-graph", "g.dot", "--debug-split-encoding", "--debug-async-compute", "--resize-every", "7"},
                  o, err));
    CHECK(o.bench == 2); // 1-based on the command line
    CHECK(o.frames == 600);
    CHECK(o.benchmark());
    CHECK(o.warmup == 10);
    CHECK_FALSE(o.vsync);
    CHECK_FALSE(o.ui);
    CHECK(o.fixedTimestep);
    CHECK(o.switchEvery == 20);
    CHECK(o.simulatePressure);
    CHECK(o.capturePath == "out.png");
    CHECK(o.reportPath == "r.json");
    CHECK(o.dumpGraphPath == "g.dot");
    CHECK(o.debugSplitEncoding);
    CHECK(o.debugAsyncCompute);
    CHECK(o.resizeEvery == 7);
}

TEST_CASE("launch options: --debug-graph-transients") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK_FALSE(o.debugGraphTransients);
    REQUIRE(parse({"--bench", "1", "--frames", "300", "--debug-graph-transients"}, o, err));
    CHECK(o.debugGraphTransients);
    CHECK(o.frames == 300);
}

TEST_CASE("launch options: memory stress") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--memory-stress", "10000", "--transient-test", "--inject-input"}, o, err));
    CHECK(o.injectInput);
    CHECK(o.memoryStress == 10000);
    CHECK(o.transientTest);
    CHECK_FALSE(o.benchmark());
}

TEST_CASE("launch options: F3 pipeline switches") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK(o.pipelineArchivePath.empty());
    CHECK_FALSE(o.noPipelineArchive);
    CHECK_FALSE(o.pipelineSync);
    CHECK_FALSE(o.compileQosInteractive);
    CHECK(o.pipelineSalt == 0);
    REQUIRE(parse({"--pipeline-archive", "a.metallib", "--no-pipeline-archive", "--harvest-pipelines", "p.mtl4-json",
                   "--pipeline-sync", "--debug-compile-storm", "--debug-pipeline-fallback", "--debug-pipeline-xpc-fail", "2", "--debug-flexible-pipelines", "--debug-mode", "2", "--force-variant", "41", "--compile-qos", "interactive", "--pipeline-salt", "42", "--frame-trace", "t.csv", "--frames", "10",
                   "--shader-dir", "shaders", "--debug-hot-reload", "probe.metallib"},
                  o, err));
    CHECK(o.pipelineArchivePath == "a.metallib");
    CHECK(o.noPipelineArchive);
    CHECK(o.harvestPipelinesPath == "p.mtl4-json");
    CHECK(o.pipelineSync);
    CHECK(o.debugCompileStorm);
    CHECK(o.debugPipelineFallback);
    CHECK(o.debugPipelineXpcFail == 2u);
    CHECK(o.debugFlexiblePipelines);
    CHECK(o.debugMode == 2);
    CHECK(o.forceVariant == 41u);
    CHECK(o.compileQosInteractive);
    CHECK(o.pipelineSalt == 42);
    CHECK(o.frameTracePath == "t.csv");
    CHECK(o.shaderDir == "shaders");
    CHECK(o.debugHotReloadPath == "probe.metallib");
    REQUIRE(parse({"--compile-qos", "utility"}, o, err));
    CHECK_FALSE(o.compileQosInteractive);
    CHECK_FALSE(parse({"--compile-qos", "background"}, o, err));
    CHECK(err.find("--compile-qos") != std::string::npos);
    CHECK_FALSE(parse({"--pipeline-archive"}, o, err));
    CHECK_FALSE(parse({"--debug-mode", "3"}, o, err));
    REQUIRE(parse({}, o, err));
    CHECK_FALSE(o.forceVariant.has_value());
}

TEST_CASE("RF 33: a measured-run output is refused without --frames") {
    LaunchOptions o;
    std::string err;
    for (const char* option : {"--report", "--report-frames", "--frame-trace"}) {
        CAPTURE(option);
        CHECK_FALSE(parse({option, "out"}, o, err));
        CHECK(err.find("require --frames") != std::string::npos);
        CHECK(parse({option, "out", "--frames", "1"}, o, err));
    }
}

TEST_CASE("a per-frame GPU report without GPU timing is refused before the run") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--report-frames", "f.csv", "--frames", "1", "--no-gpu-timing"}, o, err));
    CHECK(err.find("--report-frames") != std::string::npos);
    CHECK(err.find("--no-gpu-timing") != std::string::npos);
    CHECK(parse({"--report", "r.json", "--frames", "1", "--no-gpu-timing"}, o, err));
}

TEST_CASE("a corruption whose check never runs is refused") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--debug-gpu-scene-corrupt", "delta"}, o, err));
    CHECK(err.find("requires --debug-gpu-scene N") != std::string::npos);
    CHECK(parse({"--debug-gpu-scene-corrupt", "delta", "--debug-gpu-scene", "1"}, o, err));
    CHECK_FALSE(parse({"--geometry-path", "mesh", "--debug-meshlets-corrupt", "id"}, o, err));
    CHECK(err.find("requires --debug-meshlets N") != std::string::npos);
    CHECK(parse({"--geometry-path", "mesh", "--debug-meshlets-corrupt", "id", "--debug-meshlets", "1"}, o, err));
}

TEST_CASE("an output that a memory self-test would never write is refused") {
    LaunchOptions o;
    std::string err;
    const std::vector<std::vector<const char*>> tests = {{"--transient-test"}, {"--memory-stress", "10"}};
    const std::vector<std::vector<const char*>> outputs = {
        {"--frames", "1", "--report", "out"},
        {"--frames", "1", "--report-frames", "out"},
        {"--frames", "1", "--frame-trace", "out"},
        {"--frames", "1", "--capture", "out"},
        {"--frames", "1", "--capture-sequence", "out"},
        {"--frames", "1", "--render-path", "visibility", "--capture-linear", "out"},
        {"--frames", "1", "--render-path", "visibility", "--capture-linear-sequence", "out"},
        {"--frames", "1", "--render-path", "visibility", "--export-reference", "out"},
        {"--frames", "8", "--fixed-timestep", "--debug-particles", "8", "--debug-particles-dump", "out"},
        {"--dump-graph", "out"},
        {"--export-class-manifest", "out"},
        {"--harvest-pipelines", "out"}};
    for (const auto& test : tests) {
        CAPTURE(test[0]);
        CHECK(parse(test, o, err));
        for (const auto& output : outputs) {
            CAPTURE(output[output.size() - 2]);
            CHECK(parse(output, o, err));
            std::vector<const char*> both = test;
            both.insert(both.end(), output.begin(), output.end());
            CHECK_FALSE(parse(both, o, err));
            CHECK(err.find("--memory-stress and --transient-test") != std::string::npos);
        }
    }
}

TEST_CASE("launch options: F4 observability switches") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK(o.gpuTiming);
    CHECK_FALSE(o.gpuTimingUnfused);
    CHECK(o.debugGpuCost == 0);
    CHECK_FALSE(o.gpuCapture);
    CHECK_FALSE(o.gpuCaptureFrame.has_value());
    CHECK(o.gpuCaptureOverMs == 0.0f);
    CHECK(o.gpuCaptureDir == "captures");
    CHECK(o.gpuCaptureMax == 1);
    CHECK(o.overlay == OverlayMode::None);

    CHECK_FALSE(o.gpuTimingSerial);
    REQUIRE(parse({"--no-gpu-timing", "--gpu-timing-unfused", "--gpu-timing-serial", "--debug-gpu-cost", "2000"}, o,
                  err));
    CHECK_FALSE(o.gpuTiming);
    CHECK(o.gpuTimingUnfused);
    CHECK(o.gpuTimingSerial);
    CHECK(o.debugGpuCost == 2000);

    REQUIRE(parse({"--gpu-capture-frame", "30", "--gpu-capture-dir", "out", "--gpu-capture-max", "3"}, o, err));
    CHECK(o.gpuCapture);
    REQUIRE(o.gpuCaptureFrame.has_value());
    CHECK(*o.gpuCaptureFrame == 30);
    CHECK(o.gpuCaptureDir == "out");
    CHECK(o.gpuCaptureMax == 3);
    REQUIRE(parse({"--gpu-capture-over", "12.5"}, o, err));
    CHECK(o.gpuCapture);
    CHECK(o.gpuCaptureOverMs == doctest::Approx(12.5f));
    REQUIRE(parse({"--gpu-capture"}, o, err));
    CHECK(o.gpuCapture);
    CHECK_FALSE(parse({"--gpu-capture-over", "0"}, o, err));
    CHECK_FALSE(parse({"--gpu-capture-over", "fast"}, o, err));
    CHECK_FALSE(parse({"--gpu-capture-over", "3ms"}, o, err));

    CHECK_FALSE(parse({"--overlay", "heat"}, o, err));
    CHECK(err.find("--overlay") != std::string::npos);
}

TEST_CASE("launch options: errors") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--bench", "0"}, o, err));
    CHECK_FALSE(parse({"--bench", "9"}, o, err));
    CHECK_FALSE(parse({"--frames", "-5"}, o, err));
    CHECK_FALSE(parse({"--frames", "12x"}, o, err));
    CHECK_FALSE(parse({"--frames"}, o, err));
    CHECK_FALSE(parse({"--bogus"}, o, err));
    CHECK(err.find("--bogus") != std::string::npos);
}

TEST_CASE("launch options: macOS-injected arguments are ignored") {
    LaunchOptions o;
    std::string err;
    CHECK(parse({"-NSDocumentRevisionsDebugMode", "YES", "--bench", "1"}, o, err));
    CHECK(o.bench == 0);
}

TEST_CASE("bench report: nearest-rank statistics") {
    std::vector<float> v;
    for (int i = 1; i <= 100; ++i) v.push_back(static_cast<float>(101 - i)); // 100..1, unsorted
    const TimingSummary s = summarize(v);
    CHECK(s.min == doctest::Approx(1.0f));
    CHECK(s.max == doctest::Approx(100.0f));
    CHECK(s.mean == doctest::Approx(50.5f));
    CHECK(s.p50 == doctest::Approx(50.0f));
    CHECK(s.p99 == doctest::Approx(99.0f));

    const TimingSummary empty = summarize({});
    CHECK(empty.mean == 0.0f);
    CHECK(empty.p99 == 0.0f);

    const TimingSummary one = summarize({4.0f});
    CHECK(one.p50 == doctest::Approx(4.0f));
    CHECK(one.p99 == doctest::Approx(4.0f));
}

TEST_CASE("bench report: samples, fps and JSON") {
    std::vector<FrameRecord> samples(4, FrameRecord{.frameMs = 8.0f, .cpuMs = 2.0f, .waitMs = 1.0f, .gpuMs = 5.0f});
    BenchReport r;
    r.bench  = "Torus \"Demo\"";
    r.device = "Test GPU";
    summarizeSamples(samples, r);
    CHECK(r.frames == 4);
    CHECK(r.fps == doctest::Approx(125.0f));
    CHECK(r.cpuMs.mean == doctest::Approx(2.0f));
    CHECK(r.gpuMs.p99 == doctest::Approx(5.0f));
    CHECK(r.waitMs.mean == doctest::Approx(1.0f));

    const std::string json = reportToJson(r);
    CHECK(json.find("\"fps\": 125.00") != std::string::npos);
    CHECK(json.find("\"gpu_allocations\": 0") != std::string::npos);
    CHECK(json.find("Torus \\\"Demo\\\"") != std::string::npos);
    CHECK(json.find("\"gpu_ms\": {\"mean\": 5.0000") != std::string::npos);
    CHECK(json.find("\"wait_ms\": {\"mean\": 1.0000") != std::string::npos);
    CHECK(formatReportLine(r).find("125.0 fps") != std::string::npos);
}

namespace {

// Minimal strict JSON syntax checker (objects, arrays, strings with escapes,
// numbers, true/false/null) -- enough to prove reportToJson stays parseable
// by jq.
struct JsonChecker {
    const std::string& s;
    size_t             i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
    }
    bool lit(const char* word) {
        const std::string w = word;
        if (s.compare(i, w.size(), w) != 0) return false;
        i += w.size();
        return true;
    }
    bool str() {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        while (i < s.size() && s[i] != '"') {
            if (static_cast<unsigned char>(s[i]) < 0x20) return false;
            if (s[i] == '\\') {
                ++i;
                if (i >= s.size()) return false;
                if (s[i] == 'u') {
                    for (int k = 0; k < 4; ++k) {
                        ++i;
                        if (i >= s.size() || !std::isxdigit(static_cast<unsigned char>(s[i]))) return false;
                    }
                } else if (std::string("\"\\/bfnrt").find(s[i]) == std::string::npos) {
                    return false;
                }
            }
            ++i;
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool num() {
        const size_t b = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.' || s[i] == 'e' ||
                                s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        return i > b;
    }
    bool value() {
        ws();
        if (i >= s.size()) return false;
        if (s[i] == '{') {
            ++i;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            for (;;) {
                ws();
                if (!str()) return false;
                ws();
                if (i >= s.size() || s[i++] != ':') return false;
                if (!value()) return false;
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return false;
            }
        }
        if (s[i] == '[') {
            ++i;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            for (;;) {
                if (!value()) return false;
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return false;
            }
        }
        if (s[i] == '"') return str();
        if (s[i] == 't') return lit("true");
        if (s[i] == 'f') return lit("false");
        if (s[i] == 'n') return lit("null");
        return num();
    }
    bool document() {
        if (!value()) return false;
        ws();
        return i == s.size();
    }
};

bool validJson(const std::string& s) { return JsonChecker{s}.document(); }

BenchReport timedReport() {
    BenchReport r;
    r.bench            = "Forward \"PBR\"\n\tscene\\";
    r.device           = "Apple M5 Max";
    r.width            = 1920;
    r.height           = 1080;
    r.frames           = 300;
    r.fps              = 120.0f;
    r.gpuTiming        = true;
    r.gpuTimingUnfused = true;
    PassReport a;
    a.name      = "Forward + Overlay";
    a.queue     = "graphics";
    a.passes    = {"Forward", "Overlay"};
    a.shaders   = {"fwd_v", "fwd_f"};
    a.dramBytes = 123456;
    a.gpuMs     = {1.5f, 1.0f, 1.4f, 2.0f, 2.5f};
    PassReport b;
    b.name  = "Async \"reduce\"";
    b.queue = "async";
    r.passes          = {a, b};
    r.gpuPassSumMs    = {2.0f, 1.0f, 2.0f, 3.0f, 3.5f};
    r.gpuFrameSpanMs  = {2.5f, 1.5f, 2.5f, 3.5f, 4.0f};
    return r;
}

} // namespace

TEST_CASE("bench report: schema v3 without GPU timing keeps v1 fields and stays valid JSON") {
    BenchReport r;
    r.bench  = "Torus";
    r.device = "GPU";
    r.pipelinesJson = "{\"hits\": 3}";
    const std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"schema_version\": " + std::to_string(BENCH_REPORT_SCHEMA_VERSION)) != std::string::npos);
    CHECK(json.find("\"gpu_timing\": false") != std::string::npos);
    CHECK(json.find("\"gpu_timing_unfused\": false") != std::string::npos);
    CHECK(json.find("\"passes\"") == std::string::npos);
    CHECK(json.find("\"gpu_pass_sum_ms\"") == std::string::npos);
    for (const char* key : {"\"bench\"", "\"device\"", "\"width\"", "\"height\"", "\"vsync\"", "\"ui\"", "\"frames\"",
                            "\"fps\"", "\"gpu_allocations\"", "\"cpu_heap_blocks_delta\"", "\"cpu_heap_bytes_delta\"",
                            "\"frame_ms\"", "\"cpu_ms\"", "\"gpu_ms\"", "\"wait_ms\"", "\"pipelines\": {\"hits\": 3}"}) {
        CHECK_MESSAGE(json.find(key) != std::string::npos, key);
    }
    CHECK(formatReportLine(r).find("GPU passes") == std::string::npos);
}

TEST_CASE("bench report: schema v3 with GPU timing") {
    const BenchReport r = timedReport();
    const std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"schema_version\": " + std::to_string(BENCH_REPORT_SCHEMA_VERSION)) != std::string::npos);
    CHECK(json.find("\"gpu_timing\": true") != std::string::npos);
    CHECK(json.find("\"gpu_timing_unfused\": true") != std::string::npos);
    CHECK(json.find("\"passes\": [") != std::string::npos);
    CHECK(json.find("\"name\": \"Forward + Overlay\"") != std::string::npos);
    CHECK(json.find("\"queue\": \"async\"") != std::string::npos);
    CHECK(json.find("\"fused\": true") != std::string::npos);
    CHECK(json.find("\"passes\": [\"Forward\", \"Overlay\"]") != std::string::npos);
    CHECK(json.find("\"shaders\": [\"fwd_v\", \"fwd_f\"]") != std::string::npos);
    CHECK(json.find("\"dram_bytes\": 123456") != std::string::npos);
    CHECK(json.find("\"gpu_ms\": {\"mean\": 1.5000") != std::string::npos);
    CHECK(json.find("\"gpu_pass_sum_ms\": {\"mean\": 2.0000") != std::string::npos);
    CHECK(json.find("\"gpu_frame_span_ms\": {\"mean\": 2.5000") != std::string::npos);
    // Strings are escaped: quote, backslash, newline, tab.
    CHECK(json.find("Forward \\\"PBR\\\"\\n\\tscene\\\\") != std::string::npos);
    CHECK(json.find("Async \\\"reduce\\\"") != std::string::npos);

    const std::string line   = formatReportLine(r);
    const std::string suffix = " | GPU passes 2.000 ms (p99 3.000)";
    REQUIRE(line.size() >= suffix.size());
    CHECK(line.substr(line.size() - suffix.size()) == suffix);
}

TEST_CASE("bench report: timing enabled with no passes and long names stay valid JSON") {
    BenchReport r;
    r.gpuTiming = true;
    r.bench     = std::string(2000, 'x'); // longer than any fixed formatting buffer
    r.device    = std::string(700, 'd');
    CHECK(validJson(reportToJson(r)));
    CHECK(reportToJson(r).find("\"passes\": []") != std::string::npos);
    r.gpuPassSumMs.mean = std::nanf("");
    CHECK(validJson(reportToJson(r))); // non-finite numbers never reach the JSON
}

TEST_CASE("bench report: per-pass work (schema v3, OPT-0.4)") {
    BenchReport r = timedReport();
    CHECK(reportToJson(r).find("\"work\"") == std::string::npos); // omitted when unknown
    PassWork w;
    w.pass      = "Forward";
    w.draws     = 3;
    w.instances = 100;
    w.indices   = 307200;
    w.vertices  = 56100;
    w.pixels    = 5760000;
    w.lights    = 4;
    r.passes[0].work.push_back(w);
    const std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"work\": [{\"pass\": \"Forward\", \"draws\": 3, \"instances\": 100, \"indices\": 307200, "
                    "\"vertices\": 56100, \"pixels\": 5760000, \"threads\": 0, \"lights\": 4}]") != std::string::npos);
}

TEST_CASE("launch options: F5 scene switches") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK(o.gpuDriven == GpuDrivenMode::On); // F5 default
    CHECK(o.million.instances == 1000000);
    CHECK(o.million.dynamicCpuPercent == 1.0f);
    CHECK(o.debugGpuSceneCorrupt == SceneCorruption::None);

    REQUIRE(parse({"--bench", "8", "--gpu-driven", "on", "--instances", "250000", "--scene-meshes", "64",
                   "--dynamic-cpu", "2.5", "--churn", "100", "--cull-distance", "150.5", "--cull-min-pixels", "2",
                   "--debug-gpu-scene", "30", "--debug-gpu-scene-corrupt", "plane"},
                  o, err));
    CHECK(o.bench == 7);
    CHECK(o.gpuDriven == GpuDrivenMode::On);
    CHECK(o.million.instances == 250000);
    CHECK(o.million.meshes == 64);
    CHECK(o.million.dynamicCpuPercent == doctest::Approx(2.5f));
    CHECK(o.million.churn == 100);
    CHECK(o.cullDistance == doctest::Approx(150.5f));
    CHECK(o.cullMinPixels == doctest::Approx(2.0f));
    CHECK(o.debugGpuScene == 30);
    CHECK(o.debugGpuSceneCorrupt == SceneCorruption::Plane);

    REQUIRE(parse({"--gpu-driven", "off", "--dynamic-cpu", "0"}, o, err));
    CHECK(o.gpuDriven == GpuDrivenMode::Off);
    CHECK(o.million.dynamicCpuPercent == 0.0f);
    for (const auto& [text, kind] : {std::pair<const char*, SceneCorruption>{"delta", SceneCorruption::Delta},
                                     {"plane", SceneCorruption::Plane},
                                     {"command", SceneCorruption::Command},
                                     {"touch", SceneCorruption::Touch},
                                     {"extension", SceneCorruption::Extension}}) {
        REQUIRE(parse({"--debug-gpu-scene", "1", "--debug-gpu-scene-corrupt", text}, o, err));
        CHECK(o.debugGpuSceneCorrupt == kind);
    }
}

TEST_CASE("launch options: F5 scene switch errors") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--gpu-driven", "maybe"}, o, err));
    CHECK(err.find("--gpu-driven") != std::string::npos);
    CHECK_FALSE(parse({"--gpu-driven"}, o, err));
    CHECK_FALSE(parse({"--instances", "0"}, o, err));
    CHECK_FALSE(parse({"--instances", "-3"}, o, err));
    CHECK_FALSE(parse({"--scene-meshes", "0"}, o, err));
    CHECK_FALSE(parse({"--scene-meshes", "1025"}, o, err));
    CHECK(parse({"--scene-meshes", "1024"}, o, err));
    CHECK_FALSE(parse({"--dynamic-cpu", "101"}, o, err));
    CHECK_FALSE(parse({"--dynamic-cpu", "-1"}, o, err));
    CHECK_FALSE(parse({"--dynamic-cpu", "abc"}, o, err));
    CHECK_FALSE(parse({"--dynamic-cpu", "nan"}, o, err));
    CHECK_FALSE(parse({"--churn", "x"}, o, err));
    CHECK_FALSE(parse({"--cull-distance", "-1"}, o, err));
    CHECK_FALSE(parse({"--cull-min-pixels", "1.5px"}, o, err));
    CHECK_FALSE(parse({"--debug-gpu-scene", "-1"}, o, err));
    CHECK_FALSE(parse({"--debug-gpu-scene-corrupt", "everything"}, o, err));
    CHECK(err.find("--debug-gpu-scene-corrupt") != std::string::npos);
}

TEST_CASE("launch options: F16 closure OIT5 --debug-drop-drawable and --scene-blend") {
    LaunchOptions o;
    std::string err;
    CHECK(o.debugDropDrawable == 0u); // off by default: every iteration acquires
    CHECK(o.million.blendEvery == 0u);   // bench 8's library stays opaque
    REQUIRE(parse({"--bench", "8", "--debug-drop-drawable", "5", "--scene-blend", "16"}, o, err));
    CHECK(o.debugDropDrawable == 5u);
    CHECK(o.million.blendEvery == 16u);
    CHECK_FALSE(parse({"--debug-drop-drawable", "-1"}, o, err));
    CHECK_FALSE(parse({"--debug-drop-drawable"}, o, err));
    CHECK_FALSE(parse({"--scene-blend", "x"}, o, err));
}

TEST_CASE("launch options: F16 closure OIT5 fifth review --scene-burst and --scene-burst-at") {
    LaunchOptions o;
    std::string err;
    CHECK(o.million.burst == 0u); // no burst by default
    CHECK(o.million.burstAt == 0u);
    REQUIRE(parse({"--bench", "8", "--scene-burst", "300000", "--scene-burst-at", "39"}, o, err));
    CHECK(o.million.burst == 300000u);
    CHECK(o.million.burstAt == 39u);
    CHECK_FALSE(parse({"--scene-burst", "-1"}, o, err));
    CHECK_FALSE(parse({"--scene-burst"}, o, err));
    CHECK_FALSE(parse({"--scene-burst-at", "x"}, o, err));
}

TEST_CASE("launch options: F16 closure OIT5 sixth review burst rigs and --scene-static-hierarchy") {
    LaunchOptions o;
    std::string err;
    CHECK(o.million.burstCount == 1u); // defaults: the fifth review's single random burst
    CHECK(o.million.burstEvery == 0u);
    CHECK(o.million.burstMesh == ~0u);
    CHECK(o.million.burstMaterial == OwnMaterial::Random);
    CHECK_FALSE(o.million.staticHierarchy);
    REQUIRE(parse({"--bench", "8", "--scene-burst", "9000", "--scene-burst-count", "2", "--scene-burst-every", "10",
                   "--scene-burst-mesh", "3", "--scene-burst-material", "none", "--scene-static-hierarchy"}, o, err));
    CHECK(o.million.burstCount == 2u);
    CHECK(o.million.burstEvery == 10u);
    CHECK(o.million.burstMesh == 3u);
    CHECK(o.million.burstMaterial == OwnMaterial::Never);
    CHECK(o.million.staticHierarchy);
    REQUIRE(parse({"--scene-burst-material", "own"}, o, err));
    CHECK(o.million.burstMaterial == OwnMaterial::Always);
    REQUIRE(parse({"--scene-burst-material", "random"}, o, err));
    CHECK(o.million.burstMaterial == OwnMaterial::Random);
    CHECK_FALSE(parse({"--scene-burst-material", "some"}, o, err));
    CHECK_FALSE(parse({"--scene-burst-count", "0"}, o, err));
    CHECK_FALSE(parse({"--scene-burst-count", "2"}, o, err)); // needs --scene-burst-every
    CHECK(err.find("--scene-burst-every") != std::string::npos);
    CHECK_FALSE(parse({"--scene-burst-mesh", "x"}, o, err));
    LaunchOptions t;
    CHECK_FALSE(t.million.staticTouch);
    REQUIRE(parse({"--scene-static-hierarchy", "--scene-static-touch"}, t, err));
    CHECK(t.million.staticTouch);
    LaunchOptions u;
    CHECK_FALSE(parse({"--scene-static-touch"}, u, err)); // needs --scene-static-hierarchy
    CHECK(err.find("--scene-static-hierarchy") != std::string::npos);
    // Seventh review: --scene-burst-motion (needs a burst).
    LaunchOptions m;
    CHECK_FALSE(m.million.burstMotion);
    REQUIRE(parse({"--scene-burst", "1", "--scene-burst-motion"}, m, err));
    CHECK(m.million.burstMotion);
    LaunchOptions n;
    CHECK_FALSE(parse({"--scene-burst-motion"}, n, err));
    CHECK(err.find("--scene-burst N") != std::string::npos);
}

TEST_CASE("bench report: schema v5 scene and cpu_phases objects") {
    BenchReport base = timedReport();
    const std::string v4 = reportToJson(base);
    CHECK(v4.find("\"scene\"") == std::string::npos); // omitted when absent
    CHECK(v4.find("\"cpu_phases\"") == std::string::npos);

    BenchReport r = base;
    r.scene.present   = true;
    r.scene.mode      = "on";
    r.scene.instances = 1000000;
    r.scene.slots     = 1048576;
    r.scene.buckets   = 24;
    r.scene.materials = 256;
    r.scene.commands  = 40;
    r.scene.structureChanges = 7;
    r.scene.queueOverflow    = 0;
    r.scene.uploadBytes   = {1000.0f, 0.0f, 900.0f, 2000.0f, 2500.0f};
    r.scene.visible       = {350000.0f, 340000.0f, 350000.0f, 360000.0f, 361000.0f};
    r.scene.cpuCommands   = {3.0f, 3.0f, 3.0f, 3.0f, 3.0f};
    r.cpuPhases.present   = true;
    r.cpuPhases.sim       = {1.5f, 1.0f, 1.4f, 2.0f, 2.5f};
    r.cpuPhases.submit    = {0.25f, 0.2f, 0.25f, 0.3f, 0.35f};
    const std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"schema_version\": " + std::to_string(BENCH_REPORT_SCHEMA_VERSION)) != std::string::npos);
    CHECK(json.find("\"scene\": {\"mode\": \"on\", \"instances\": 1000000, \"slots\": 1048576, \"buckets\": 24, "
                    "\"materials\": 256, \"commands\": 40, \"structure_changes\": 7, \"queue_overflow\": 0, "
                    "\"upload_bytes\": {\"mean\": 1000.0000") != std::string::npos);
    for (const char* key : {"\"delta_records\"", "\"visible\": {\"mean\": 350000.0000", "\"culled_frustum\"",
                            "\"culled_distance\"", "\"culled_size\"", "\"draw_commands\"",
                            "\"cpu_commands\": {\"mean\": 3.0000", "\"cpu_phases\": {\"sim\": {\"mean\": 1.5000",
                            "\"scene_sync\"", "\"prepare\"", "\"ui\"", "\"graph\"", "\"submit\": {\"mean\": 0.2500"}) {
        CHECK_MESSAGE(json.find(key) != std::string::npos, key);
    }
    // The v4 content is unchanged: the new objects are only appended after it.
    CHECK(json.substr(0, v4.size() - 3) == v4.substr(0, v4.size() - 3));

    r.scene.mode = "of\"f";
    CHECK(validJson(reportToJson(r))); // strings are escaped
    r.scene.visible.mean = std::nanf("");
    CHECK(validJson(reportToJson(r))); // non-finite numbers never reach the JSON
}

// ---------------------------------------------------------------------------
// F6: launch options and report schema 6
// ---------------------------------------------------------------------------

TEST_CASE("launch options: F6 defaults") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK(o.geometryPath == GeometryPath::Indexed);
    CHECK(o.meshletCull == MeshletCull::TwoPhase);
    CHECK(o.hizPath == HiZPath::Auto);
    CHECK_FALSE(o.forceApple9);
    CHECK(o.debugMeshlets == 0);
    CHECK(o.debugMeshletsCorrupt == MeshletCorruption::None);
    CHECK(o.debugView == MeshletDebugView::None);
    CHECK(o.debugHiZLevel == 3);
    CHECK_FALSE(o.meshletSpatial);
    CHECK(o.meshletMaxVertices == 0);
    CHECK(o.meshletMaxTriangles == 0);
    CHECK(o.resolutionWidth == 0);
    CHECK(o.resolutionHeight == 0);
    CHECK_FALSE(o.cullingScript);
    CHECK(o.historyResetEvery == 0);
    CHECK(std::string(geometryPathName(o.geometryPath)) == "indexed");
    CHECK(std::string(meshletCullName(o.meshletCull)) == "two-phase");
    CHECK(std::string(hizPathName(o.hizPath)) == "auto");
    CHECK(std::string(meshletDebugViewName(o.debugView)) == "none");
}

TEST_CASE("launch options: F6 accepted values") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--geometry-path", "indexed"}, o, err));
    CHECK(o.geometryPath == GeometryPath::Indexed);
    REQUIRE(parse({"--geometry-path", "mesh"}, o, err));
    CHECK(o.geometryPath == GeometryPath::Mesh);
    CHECK(std::string(geometryPathName(o.geometryPath)) == "mesh");

    for (const auto& [text, cull] : {std::pair<const char*, MeshletCull>{"off", MeshletCull::Off},
                                     {"frustum", MeshletCull::Frustum},
                                     {"two-phase", MeshletCull::TwoPhase}}) {
        REQUIRE(parse({"--meshlet-cull", text}, o, err));
        CHECK(o.meshletCull == cull);
        CHECK(std::string(meshletCullName(o.meshletCull)) == text);
    }
    for (const auto& [text, hiz] : {std::pair<const char*, HiZPath>{"auto", HiZPath::Auto},
                                    {"compute", HiZPath::Compute},
                                    {"sampler", HiZPath::Sampler}}) {
        REQUIRE(parse({"--hiz-path", text}, o, err));
        CHECK(o.hizPath == hiz);
        CHECK(std::string(hizPathName(o.hizPath)) == text);
    }
    REQUIRE(parse({"--force-family", "apple9"}, o, err));
    CHECK(o.forceApple9);

    REQUIRE(parse({"--geometry-path", "mesh", "--debug-meshlets", "30"}, o, err));
    CHECK(o.debugMeshlets == 30);
    for (const auto& [text, kind] : {std::pair<const char*, MeshletCorruption>{"id", MeshletCorruption::Id},
                                     {"depth", MeshletCorruption::Depth},
                                     {"count", MeshletCorruption::Count}}) {
        REQUIRE(parse({"--geometry-path", "mesh", "--debug-meshlets", "1", "--debug-meshlets-corrupt", text}, o, err));
        CHECK(o.debugMeshletsCorrupt == kind);
    }
    for (const auto& [text, view] : {std::pair<const char*, MeshletDebugView>{"none", MeshletDebugView::None},
                                     {"meshlets", MeshletDebugView::Meshlets},
                                     {"cull", MeshletDebugView::Cull},
                                     {"hiz", MeshletDebugView::HiZ}}) {
        REQUIRE(parse({"--geometry-path", "mesh", "--debug-view", text}, o, err));
        CHECK(o.debugView == view);
        CHECK(std::string(meshletDebugViewName(o.debugView)) == text);
    }
    REQUIRE(parse({"--debug-hiz-level", "0"}, o, err));
    CHECK(o.debugHiZLevel == 0);
    REQUIRE(parse({"--debug-hiz-level", "15"}, o, err));
    CHECK(o.debugHiZLevel == 15);

    REQUIRE(parse({"--meshlet-builder", "spatial", "--meshlet-max-vertices", "96", "--meshlet-max-triangles", "128"},
                  o, err));
    CHECK(o.meshletSpatial);
    CHECK(o.meshletMaxVertices == 96);
    CHECK(o.meshletMaxTriangles == 128);
    REQUIRE(parse({"--meshlet-builder", "standard"}, o, err));
    CHECK_FALSE(o.meshletSpatial);

    REQUIRE(parse({"--culling-script", "--history-reset-every", "17"}, o, err));
    CHECK(o.cullingScript);
    CHECK(o.historyResetEvery == 17);
}

TEST_CASE("launch options: F6 malformed values name the option") {
    LaunchOptions o;
    std::string err;
    for (const auto& [opt, bad] : {std::pair<const char*, const char*>{"--geometry-path", "meshes"},
                                   {"--meshlet-cull", "full"},
                                   {"--hiz-path", "gpu"},
                                   {"--force-family", "apple10"},
                                   {"--force-family", "m3"},
                                   {"--debug-meshlets", "x"},
                                   {"--debug-meshlets", "-1"},
                                   {"--debug-meshlets-corrupt", "all"},
                                   {"--debug-view", "wireframe"},
                                   {"--debug-hiz-level", "16"},
                                   {"--debug-hiz-level", "abc"},
                                   {"--meshlet-builder", "greedy"},
                                   {"--meshlet-max-vertices", "many"},
                                   {"--meshlet-max-triangles", "1.5"},
                                   {"--resolution", "1920"},
                                   {"--resolution", "axb"},
                                   {"--history-reset-every", "soon"}}) {
        err.clear();
        CHECK_FALSE_MESSAGE(parse({opt, bad}, o, err), opt << " " << bad);
        CHECK_MESSAGE(err.find(opt) != std::string::npos, opt << ": " << err);
    }
    // Missing value.
    for (const char* opt : {"--geometry-path", "--meshlet-cull", "--hiz-path", "--force-family", "--debug-view",
                            "--meshlet-builder", "--resolution", "--history-reset-every"}) {
        err.clear();
        CHECK_FALSE(parse({opt}, o, err));
        CHECK_MESSAGE(err.find(opt) != std::string::npos, opt << ": " << err);
    }
}

TEST_CASE("launch options: F6 --resolution parsing and bounds") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--resolution", "1920x1080"}, o, err));
    CHECK(o.resolutionWidth == 1920);
    CHECK(o.resolutionHeight == 1080);
    REQUIRE(parse({"--resolution", "64x64"}, o, err));
    CHECK(o.resolutionWidth == 64);
    CHECK(o.resolutionHeight == 64);
    REQUIRE(parse({"--resolution", "8192x8192"}, o, err));
    CHECK(o.resolutionWidth == 8192);
    CHECK(o.resolutionHeight == 8192);
    for (const char* bad : {"63x64", "64x63", "8193x64", "64x8193", "0x0", "x1080", "1920x", "1920x1080x2",
                            "1920X1080", "-1920x1080", "", "1920 x 1080"}) {
        err.clear();
        CHECK_FALSE_MESSAGE(parse({"--resolution", bad}, o, err), bad);
        CHECK_MESSAGE(err.find("--resolution") != std::string::npos, err);
    }
}

TEST_CASE("a list of numbers is read whole, with one separator between two of them") {
    LaunchOptions o;
    std::string err;
    const auto accepts = [&](const char* option, const char* value, std::vector<const char*> needs = {}) {
        needs.insert(needs.end(), {option, value});
        return parse(needs, o, err);
    };
    const std::vector<const char*> gi{"--render-path", "visibility", "--rt", "on", "--lighting", "brute", "--gi", "ddgi"};
    CHECK(accepts("--graph-scenario-size", "64x16384"));
    CHECK(o.scenarioWidth == 64);
    CHECK(o.scenarioHeight == 16384);
    CHECK(accepts("--gi-grid", "2x3x32", gi));
    CHECK(o.giGrid[0] == 2);
    CHECK(o.giGrid[1] == 3);
    CHECK(o.giGrid[2] == 32);
    CHECK(accepts("--gi-probe-anchor", "1, -2.5,0x1p3", gi)); // std::strtof skips leading blanks
    CHECK(o.giProbeAnchor);
    CHECK(o.giAnchor[0] == 1.0f);
    CHECK(o.giAnchor[1] == -2.5f);
    CHECK(o.giAnchor[2] == 8.0f);
    for (const char* bad : {"64x63", "16385x64", "64", "64x", "x64", "64x64x", "64x64x64", "64X64", "+64x64", " 64x64", ""}) {
        CAPTURE(bad);
        CHECK_FALSE(accepts("--graph-scenario-size", bad));
        CHECK(err == "--graph-scenario-size: expected WxH (64..16384), got '" + std::string(bad) + "'");
    }
    for (const char* bad : {"1x2x2", "2x2x33", "2x2", "2x2x2x2", "2x2x2x", "x2x2", "+2x2x2", "2,2,2", ""}) {
        CAPTURE(bad);
        CHECK_FALSE(accepts("--gi-grid", bad, gi));
        CHECK(err == "--gi-grid: expected 2..32 x 2..32 x 2..32");
    }
    for (const char* bad : {"1,2", "1,2,3,4", "1,2,3,", ",1,2", "1,,2", "1 ,2,3", "nan,1,2", "1,2,1e99", "x,1,2", ""}) {
        CAPTURE(bad);
        CHECK_FALSE(accepts("--gi-probe-anchor", bad, gi));
        CHECK(err == "--gi-probe-anchor: expected finite X,Y,Z");
    }
    for (const char* bad : {"", ",", "2,", ",2", "2,,4", "0", "2,9", "2, 4", "2x4"}) {
        CAPTURE(bad);
        CHECK_FALSE(accepts("--switch-sequence", bad, {"--bench", "2", "--switch-every", "20"}));
        CHECK(err == "--switch-sequence: expected a comma list of benches 1..8, got '" + std::string(bad) + "'");
    }
}

TEST_CASE("a list of names has no empty name") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--graph-order", "a,,b,", "--graph-remat", "c d"}, o, err));
    CHECK(o.graphOrder == std::vector<std::string>{"a", "b"});
    CHECK(o.graphRemat == std::vector<std::string>{"c d"});
    REQUIRE(parse({"--graph-order", "a", "--graph-order", ","}, o, err));
    CHECK(o.graphOrder.empty());
}

TEST_CASE("a scale is a power of two or a positive number, up to its limit") {
    LaunchOptions o;
    std::string err;
    for (const char* scale : {"1", "2", "4", "8"}) CHECK(parse({"--reference-scale", scale}, o, err));
    CHECK(o.referenceScale == 8);
    for (const char* bad : {"0", "3", "6", "16"}) {
        CAPTURE(bad);
        CHECK_FALSE(parse({"--reference-scale", bad}, o, err));
        CHECK(err == "--reference-scale: expected 1, 2, 4 or 8");
    }
    CHECK_FALSE(parse({"--shadow-transmittance-divisor", "8"}, o, err));
    CHECK(err == "--shadow-transmittance-divisor: expected 1, 2 or 4");
    CHECK(parse({"--graph-scenario-work", "64"}, o, err));
    CHECK(o.scenarioWork == 64.0f);
    for (const char* bad : {"0", "-1", "64.5", "x", ""}) {
        CAPTURE(bad);
        CHECK_FALSE(parse({"--graph-scenario-work", bad}, o, err));
        CHECK(err == "--graph-scenario-work: expected a factor in (0, 64], got '" + std::string(bad) + "'");
    }
}

TEST_CASE("launch options: F6 meshlet cook bounds") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({"--meshlet-max-vertices", "3"}, o, err));
    CHECK(o.meshletMaxVertices == 3);
    REQUIRE(parse({"--meshlet-max-vertices", "128"}, o, err));
    CHECK(o.meshletMaxVertices == 128);
    REQUIRE(parse({"--meshlet-max-triangles", "1"}, o, err));
    CHECK(o.meshletMaxTriangles == 1);
    REQUIRE(parse({"--meshlet-max-triangles", "128"}, o, err));
    CHECK(o.meshletMaxTriangles == 128);
    for (const char* v : {"0", "2", "129", "256"}) {
        err.clear();
        CHECK_FALSE_MESSAGE(parse({"--meshlet-max-vertices", v}, o, err), v);
        CHECK(err.find("--meshlet-max-vertices") != std::string::npos);
    }
    for (const char* v : {"0", "129", "512"}) {
        err.clear();
        CHECK_FALSE_MESSAGE(parse({"--meshlet-max-triangles", v}, o, err), v);
        CHECK(err.find("--meshlet-max-triangles") != std::string::npos);
    }
}

TEST_CASE("launch options: F6 refused combinations") {
    LaunchOptions o;
    std::string err;

    SUBCASE("mesh path needs the GPU scene") {
        CHECK_FALSE(parse({"--geometry-path", "mesh", "--gpu-driven", "off"}, o, err));
        CHECK(err.find("--geometry-path") != std::string::npos);
        CHECK(err.find("--gpu-driven") != std::string::npos);
        CHECK_FALSE(parse({"--gpu-driven", "off", "--geometry-path", "mesh"}, o, err)); // order independent
        CHECK(parse({"--geometry-path", "mesh", "--gpu-driven", "on"}, o, err));
        CHECK(parse({"--geometry-path", "mesh"}, o, err)); // gpu-driven defaults to on
        CHECK(parse({"--geometry-path", "indexed", "--gpu-driven", "off"}, o, err));
    }
    SUBCASE("sampler Hi-Z needs Apple10") {
        CHECK_FALSE(parse({"--force-family", "apple9", "--hiz-path", "sampler"}, o, err));
        CHECK(err.find("--hiz-path") != std::string::npos);
        CHECK(err.find("--force-family") != std::string::npos);
        CHECK_FALSE(parse({"--hiz-path", "sampler", "--force-family", "apple9"}, o, err));
        CHECK(parse({"--force-family", "apple9", "--hiz-path", "compute"}, o, err));
        CHECK(parse({"--force-family", "apple9", "--hiz-path", "auto"}, o, err));
        CHECK(parse({"--hiz-path", "sampler"}, o, err));
    }
    SUBCASE("mesh path debug options need the mesh path") {
        CHECK_FALSE(parse({"--debug-meshlets", "10"}, o, err));
        CHECK(err.find("--geometry-path mesh") != std::string::npos);
        CHECK_FALSE(parse({"--debug-view", "meshlets"}, o, err));
        CHECK(err.find("--debug-view") != std::string::npos);
        CHECK_FALSE(parse({"--debug-meshlets-corrupt", "id"}, o, err));
        CHECK(err.find("--debug-meshlets-corrupt") != std::string::npos);
        CHECK_FALSE(parse({"--geometry-path", "indexed", "--debug-view", "cull"}, o, err));
        CHECK(parse({"--debug-view", "none"}, o, err));
        CHECK(parse({"--debug-meshlets", "0"}, o, err));
        CHECK(parse({"--geometry-path", "mesh", "--debug-view", "hiz", "--debug-meshlets", "5",
                     "--debug-meshlets-corrupt", "count"},
                    o, err));
    }
    SUBCASE("only apple9 can be forced") {
        CHECK_FALSE(parse({"--force-family", "apple10"}, o, err));
        CHECK(err.find("--force-family") != std::string::npos);
        CHECK_FALSE(parse({"--force-family", "apple8"}, o, err));
        CHECK_FALSE(parse({"--force-family", ""}, o, err));
    }
}

TEST_CASE("bench report: schema 6 nearest-rank p95") {
    std::vector<float> v;
    for (int i = 20; i >= 1; --i) v.push_back(static_cast<float>(i));
    const TimingSummary s = summarize(v);
    CHECK(s.p50 == doctest::Approx(10.0f));
    CHECK(s.p95 == doctest::Approx(19.0f));
    CHECK(s.p99 == doctest::Approx(20.0f));
    CHECK(s.max == doctest::Approx(20.0f));

    const TimingSummary one = summarize({7.0f});
    CHECK(one.p50 == doctest::Approx(7.0f));
    CHECK(one.p95 == doctest::Approx(7.0f));
    CHECK(one.p99 == doctest::Approx(7.0f));

    std::vector<float> h;
    for (int i = 1; i <= 100; ++i) h.push_back(static_cast<float>(i));
    const TimingSummary s100 = summarize(h);
    CHECK(s100.p50 == doctest::Approx(50.0f));
    CHECK(s100.p95 == doctest::Approx(95.0f));
    CHECK(s100.p99 == doctest::Approx(99.0f));

    const TimingSummary empty = summarize({});
    CHECK(empty.p95 == 0.0f);

    for (const TimingSummary& t : {s, one, s100}) {
        CHECK(t.p50 <= t.p95);
        CHECK(t.p95 <= t.p99);
        CHECK(t.p99 <= t.max);
    }
}

TEST_CASE("bench report: positional TimingSummary initialisers keep their meaning (p95 is last)") {
    const TimingSummary t{1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    CHECK(t.mean == 1.0f);
    CHECK(t.min == 2.0f);
    CHECK(t.p50 == 3.0f);
    CHECK(t.p99 == 4.0f);
    CHECK(t.max == 5.0f);
    CHECK(t.p95 == 0.0f);
    const TimingSummary u{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 3.5f};
    CHECK(u.p95 == 3.5f);
}

TEST_CASE("bench report: schema 6 JSON has p95 between p50 and p99 in every summary") {
    std::vector<FrameRecord> samples;
    for (int i = 1; i <= 20; ++i) {
        const float f = static_cast<float>(i);
        samples.push_back(FrameRecord{.frameMs = f, .cpuMs = f / 2.0f, .waitMs = 0.1f, .gpuMs = f / 4.0f});
    }
    BenchReport r = timedReport();
    r.bench  = "Torus";
    r.device = "GPU";
    summarizeSamples(samples, r);
    r.scene.present = true;
    r.scene.visible = summarize({1.0f, 2.0f, 3.0f});
    r.cpuPhases.present = true;
    r.cpuPhases.sim = summarize({1.0f, 2.0f, 3.0f});
    r.meshlets.present = true;
    r.meshlets.candidates = summarize({10.0f, 20.0f});
    const std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"schema_version\": " + std::to_string(BENCH_REPORT_SCHEMA_VERSION)) != std::string::npos);
    CHECK(r.frameMs.p95 == doctest::Approx(19.0f));
    CHECK(json.find("\"frame_ms\": {\"mean\": 10.5000, \"min\": 1.0000, \"p50\": 10.0000, \"p95\": 19.0000, "
                    "\"p99\": 20.0000, \"max\": 20.0000}") != std::string::npos);
    size_t summaries = 0;
    for (size_t pos = json.find("\"mean\":"); pos != std::string::npos; pos = json.find("\"mean\":", pos + 1)) {
        const size_t end = json.find('}', pos);
        const std::string obj = json.substr(pos, end - pos);
        const size_t p50 = obj.find("\"p50\"");
        const size_t p95 = obj.find("\"p95\"");
        const size_t p99 = obj.find("\"p99\"");
        CHECK_MESSAGE(p50 != std::string::npos, obj);
        CHECK_MESSAGE((p50 < p95 && p95 < p99), obj);
        ++summaries;
    }
    CHECK(summaries > 10);

    const std::string line = formatReportLine(r);
    CHECK(line.find("frame 10.500 ms (p95 19.000 p99 20.000)") != std::string::npos);
}

TEST_CASE("bench report: schema 6 hardware object only when present") {
    BenchReport r;
    r.bench  = "Torus";
    r.device = "GPU";
    CHECK(reportToJson(r).find("\"hardware\"") == std::string::npos);
    CHECK(reportToJson(r).find("\"meshlets\"") == std::string::npos);

    r.hardware.present = true;
    r.hardware.physicalDevice = "Apple M5 Max";
    r.hardware.physicalFamily = "apple10";
    r.hardware.memoryBytes = 137438953472ull;
    r.hardware.effectiveCapabilities = "apple9";
    r.hardware.preset = "t0-apple9";
    r.hardware.unverifiedDevices = {"M3 Base", "M4 \"Pro\""};
    std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"hardware\": {\"physical_device\": \"Apple M5 Max\", \"physical_family\": \"apple10\", "
                    "\"memory_bytes\": 137438953472, \"effective_capabilities\": \"apple9\", \"preset\": "
                    "\"t0-apple9\", \"validation_scope\": \"development\", \"unverified_devices\": [\"M3 Base\", "
                    "\"M4 \\\"Pro\\\"\"]}") != std::string::npos);
    CHECK(json.find("\"meshlets\"") == std::string::npos);

    r.hardware.unverifiedDevices.clear();
    r.hardware.physicalDevice = "GPU \"x\"\\y\n";
    r.hardware.validationScope = "multi\"device";
    json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"unverified_devices\": []") != std::string::npos);
    CHECK(json.find("\"physical_device\": \"GPU \\\"x\\\"\\\\y\\n\"") != std::string::npos);
    CHECK(json.find("\"validation_scope\": \"multi\\\"device\"") != std::string::npos);
}

TEST_CASE("bench report: schema 6 meshlets object only when present") {
    BenchReport r;
    r.bench  = "Culling";
    r.device = "GPU";
    r.meshlets.present = true;
    r.meshlets.path = "mesh";
    r.meshlets.cull = "two-phase";
    r.meshlets.hizRequested = "auto";
    r.meshlets.hizEffective = "compute";
    r.meshlets.cook = "standard-64v124t";
    r.meshlets.meshlets = 41210;
    r.meshlets.candidateCapacity = 1048576;
    r.meshlets.overflowFrames = 0;
    r.meshlets.historyResets = 2;
    r.meshlets.checks = 12;
    r.meshlets.checkFailures = 1;
    r.meshlets.candidates = summarize({350000.0f});
    r.meshlets.primitives = summarize({1.0e7f, 1.1e7f});
    std::string json = reportToJson(r);
    CHECK_MESSAGE(validJson(json), json);
    CHECK(json.find("\"hardware\"") == std::string::npos);
    CHECK(json.find("\"meshlets\": {\"path\": \"mesh\", \"cull\": \"two-phase\", \"hiz_requested\": \"auto\", "
                    "\"hiz_effective\": \"compute\", \"cook\": \"standard-64v124t\", \"meshlets\": 41210, "
                    "\"candidate_capacity\": 1048576, \"overflow_frames\": 0, \"history_resets\": 2, "
                    "\"checks\": 12, \"check_failures\": 1, \"candidates\": {\"mean\": 350000.0000") !=
          std::string::npos);
    for (const char* key : {"\"drawn_a\"", "\"frustum\"", "\"cone\"", "\"history_rejected\"", "\"drawn_b\"",
                            "\"occluded_b\"", "\"primitives\": {\"mean\": 10500000.0000"}) {
        CHECK_MESSAGE(json.find(key) != std::string::npos, key);
    }
    r.meshlets.cook = "spatial-\"64\"";
    CHECK(validJson(reportToJson(r)));
    r.meshlets.drawnA.mean = std::nanf("");
    CHECK(validJson(reportToJson(r)));
    r.meshlets.present = false;
    CHECK(reportToJson(r).find("\"meshlets\"") == std::string::npos);
}

TEST_CASE("F7 F8 options select explicit rendering contracts and bounded quality controls") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--post", "--upscaler", "temporal", "--render-scale", "0.5", "--tonemap", "agx", "--temporal-views",
                   "2", "--frames-in-flight", "1", "--scene", "assets/sponza/Sponza.gltf"},
                  o, error));
    CHECK(o.visibility);
    CHECK(o.geometryPath == GeometryPath::Mesh);
    CHECK(o.temporalUpscale);
    CHECK(o.renderScale == 0.5f);
    CHECK(o.tonemap == 1);
    CHECK(o.temporalViews == 2);
    CHECK(o.framesInFlight == 1);
    for (const char *option : {"--render-scale", "--sharpen", "--tone-white", "--drs-budget"}) {
        CHECK_FALSE(parse({option, "nan"}, o, error));
    }
    CHECK_FALSE(parse({"--render-scale", "0.4"}, o, error));
    CHECK_FALSE(parse({"--temporal-views", "5"}, o, error));
    CHECK_FALSE(parse({"--frames-in-flight", "0"}, o, error));
    CHECK_FALSE(parse({"--debug-motion-corrupt"}, o, error));
    CHECK_FALSE(parse({"--render-path", "visibility", "--gpu-driven", "off"}, o, error));
}

TEST_CASE("rf.43.path: an explicit forward, indexed or binned choice is refused when another option overrides it") {
    LaunchOptions o;
    std::string error;
    struct Case {
        std::vector<const char*> choice, other;
        const char*              named;
    };
    const Case cases[] = {
        {{"--render-path", "forward"}, {"--post"}, "--post"},
        {{"--render-path", "forward"}, {"--tonemap", "agx"}, "--tonemap"},
        {{"--render-path", "forward"}, {"--tile-resolve"}, "--tile-resolve"},
        {{"--render-path", "forward"}, {"--adaptive-shading"}, "--adaptive-shading"},
        {{"--render-path", "forward"}, {"--debug-visibility"}, "--debug-visibility"},
        {{"--render-path", "forward"}, {"--atmosphere", "on"}, "--atmosphere"},
        {{"--render-path", "forward"}, {"--fog", "on"}, "--fog"},
        {{"--render-path", "forward"}, {"--clouds", "on"}, "--clouds"},
        {{"--geometry-path", "indexed"}, {"--render-path", "visibility"}, "--render-path visibility"},
        {{"--geometry-path", "indexed"}, {"--post"}, "--post"},
        {{"--geometry-path", "indexed"}, {"--tile-resolve"}, "--tile-resolve"},
        {{"--material-binning", "on"}, {"--tile-resolve"}, "--tile-resolve"},
        {{"--material-binning", "on"}, {"--adaptive-shading"}, "--adaptive-shading"},
    };
    for (const Case& c : cases) {
        for (const bool choiceFirst : {true, false}) {
            std::vector<const char*> args = choiceFirst ? c.choice : c.other;
            const auto&              rest = choiceFirst ? c.other : c.choice;
            args.insert(args.end(), rest.begin(), rest.end());
            CAPTURE(c.choice[0]);
            CAPTURE(c.other[0]);
            CAPTURE(choiceFirst);
            CHECK_FALSE(parse(args, o, error));
            CHECK(error.find(std::string(c.choice[0]) + " " + c.choice[1] + " cannot be combined with ") == 0);
            CHECK(error.find(std::string("cannot be combined with ") + c.named + ":") != std::string::npos);
            if (std::string_view(c.choice[0]) == "--geometry-path")
                CHECK(error.find("the visibility path needs --geometry-path mesh") != std::string::npos);
        }
    }
}

TEST_CASE("rf.43.not_explicit: implications still apply to choices that were not made or were replaced") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--post"}, o, error));
    CHECK(o.visibility);
    CHECK(o.geometryPath == GeometryPath::Mesh);
    REQUIRE(parse({"--render-path", "forward", "--render-path", "visibility", "--post"}, o, error));
    REQUIRE(parse({"--geometry-path", "indexed", "--geometry-path", "mesh", "--post"}, o, error));
    REQUIRE(parse({"--material-binning", "on", "--material-binning", "off", "--tile-resolve"}, o, error));
    CHECK_FALSE(o.materialBinning);
    REQUIRE(parse({"--render-path", "forward", "--geometry-path", "mesh"}, o, error));
    CHECK_FALSE(o.visibility);
    CHECK(o.geometryPath == GeometryPath::Mesh);
    REQUIRE(parse({"--render-path", "forward", "--geometry-path", "indexed"}, o, error));
}

TEST_CASE("the first option written that needs the post chain is the one a refusal names") {
    LaunchOptions o;
    std::string error;
    struct Case {
        std::vector<const char*> args;
        const char*              named;
    };
    for (Case c : {Case{{"--sharpen", "0.5", "--auto-exposure"}, "--sharpen"},
                   Case{{"--auto-exposure", "--sharpen", "0.5"}, "--auto-exposure"},
                   Case{{"--render-scale", "1", "--post"}, "--render-scale"},
                   Case{{"--post", "--render-scale", "1"}, "--post"},
                   Case{{"--auto-exposure", "--clouds", "on", "--fog", "on"}, "--fog"}, // a volume is named before them, in this order
                   Case{{"--clouds", "on", "--fog", "on", "--atmosphere", "on"}, "--atmosphere"}}) {
        CAPTURE(c.named);
        c.args.insert(c.args.end(), {"--render-path", "forward"});
        CHECK_FALSE(parse(c.args, o, error));
        CHECK(error == std::string("--render-path forward cannot be combined with ") + c.named + ": it needs the visibility path");
    }
}

TEST_CASE("an option of the post chain turns it on, whatever its value") {
    LaunchOptions o;
    std::string error;
    for (const std::vector<const char*>& args : std::vector<std::vector<const char*>>{
             {"--output", "sdr"}, {"--debug-upscaler-reset"}, {"--debug-exposure-corrupt", "--debug-visibility"}, {"--debug-post-curves"},
             {"--debug-neutral-mip-bias"}, {"--post"}, {"--upscaler", "native"}, {"--auto-exposure"}, {"--tonemap", "aces"},
             {"--reference-scale", "1"}, {"--render-scale", "1"}, {"--sharpen", "0"}, {"--tone-white", "4"}, {"--dynamic-resolution"},
             {"--drs-budget", "14"}, {"--resolution-script", "0"}, {"--temporal-views", "1"}, {"--atmosphere", "on"}, {"--fog", "on"},
             {"--clouds", "on"}}) {
        CAPTURE(args[0]);
        CHECK(parse(args, o, error));
        CHECK(o.post);
        CHECK(o.visibility);
    }
    for (const std::vector<const char*>& args : std::vector<std::vector<const char*>>{
             {"--debug-visibility"}, {"--exposure-script"}, {"--fog", "off"}, {"--scene", "--post"}}) { // a value is not an option
        CAPTURE(args[0]);
        CHECK(parse(args, o, error));
        CHECK_FALSE(o.post);
    }
}

TEST_CASE("an option of the ray tracing needs --rt on, whatever its value") {
    LaunchOptions o;
    std::string error;
    for (const std::vector<const char*>& args : std::vector<std::vector<const char*>>{
             {"--rt-tlas-rebuild-every", "0"}, {"--rt-proxy-manifest", "p"}, {"--debug-rt", "0"}, {"--debug-rt-proxy-transition", "mask"},
             {"--debug-rt-deform"}, {"--debug-rt-corrupt", "mask"}, {"--rt-probe", "ao"}}) {
        CAPTURE(args[0]);
        CHECK_FALSE(parse(args, o, error));
        CHECK(error == "RT settings / --debug-view rt require --rt on");
    }
    CHECK(parse({"--rt-proxy", "off"}, o, error));
    CHECK(parse({"--scene", "--debug-rt"}, o, error)); // a value is not an option
}

TEST_CASE("every signal of the linear capture is refused without its producer") {
    struct Row {
        const char*              signal;
        std::vector<const char*> with, without;
        const char*              refusal; // nullptr: the visibility path is enough
    };
    const char* const guides = "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, --ao, "
                               "--lighting-denoise or --fog)";
    const Row rows[] = {
        {"hdr", {}, {}, nullptr},
        {"indirect-diffuse", {"--rt", "on", "--lighting", "brute", "--gi", "ddgi"}, {"--rt", "on", "--lighting", "brute"},
         "Indirect linear signal requires --gi"},
        {"direct", {"--rt", "on", "--lighting", "brute"}, {"--shadows", "csm"}, "Direct linear signal requires --lighting"},
        {"shadow", {"--shadows", "csm"}, {"--ao", "gtao"}, "Shadow linear signal requires --shadows csm|rt"},
        {"shadow-position", {"--ao", "gtao"}, {}, "Receiver guide capture requires a lighting producer"},
        {"shadow-normal", {"--ao", "gtao"}, {}, "Receiver guide capture requires a lighting producer"},
        {"specular", {"--reflections", "ssr"}, {"--ao", "gtao"}, "Specular capture requires --reflections"},
        {"ao", {"--ao", "gtao"}, {"--reflections", "ssr"}, "AO capture requires --ao"},
        {"indirect-diffuse-filtered", {"--rt", "on", "--lighting", "brute", "--gi", "ddgi", "--lighting-denoise", "custom"},
         {"--rt", "on", "--lighting", "brute", "--gi", "ddgi"}, "Filtered indirect capture requires GI and --lighting-denoise custom"},
        {"ao-filtered", {"--ao", "gtao", "--lighting-denoise", "custom"}, {"--reflections", "ssr", "--lighting-denoise", "custom"},
         "Filtered AO capture requires AO and --lighting-denoise custom"},
        {"specular-filtered", {"--reflections", "ssr", "--lighting-denoise", "custom"}, {"--ao", "gtao", "--lighting-denoise", "custom"},
         "Filtered specular capture requires reflections and --lighting-denoise custom"},
        {"cloud-transmittance", {"--clouds", "on"}, {"--fog", "on"}, "Cloud transmittance capture requires --clouds on and a linear capture"},
        {"reactive", {}, {}, nullptr},
        {"opaque", {}, {"--transparency", "off"}, "--capture-linear-signal opaque is refused with --transparency off"},
        {"opaque-pyramid", {}, {"--transparency", "off"}, "--capture-linear-signal opaque-pyramid is refused with --transparency off"},
        {"opaque-depth", {}, {"--transparency", "off"}, "--capture-linear-signal opaque-depth is refused with --transparency off"},
        {"guide-albedo", {"--ao", "gtao"}, {"--shadows", "csm"}, guides},
        {"guide-normal", {"--ao", "gtao"}, {"--shadows", "csm"}, guides},
        {"guide-material", {"--ao", "gtao"}, {"--shadows", "csm"}, guides},
        {"guide-emission", {"--ao", "gtao"}, {"--shadows", "csm"}, guides},
        {"resolve-normal", {}, {}, nullptr},
        {"post-input", {"--bloom", "on"}, {}, "--capture-linear-signal post-input requires at least one post effect, fixture or reference"},
        {"post-dof", {"--dof", "on"}, {}, "--capture-linear-signal post-dof requires --dof on"},
        {"post-motion-blur", {"--motion-blur", "on"}, {}, "--capture-linear-signal post-motion-blur requires --motion-blur on"},
        {"post-bloom", {"--bloom", "on"}, {}, "--capture-linear-signal post-bloom requires --bloom on"},
        {"post-coc", {"--dof", "on"}, {}, "--capture-linear-signal post-coc requires --dof on"},
        {"post-blur-vector", {"--motion-blur", "on"}, {}, "--capture-linear-signal post-blur-vector requires --motion-blur on"},
        {"post-blur-tiles", {"--motion-blur", "on"}, {}, "--capture-linear-signal post-blur-tiles requires --motion-blur on"},
        {"post-display", {"--vignette", "1"}, {}, "--capture-linear-signal post-display requires --grade-lut, --chromatic-aberration or --vignette"},
    };
    CHECK(std::size(rows) == CAPTURE_SIGNALS.size());
    LaunchOptions o;
    std::string error;
    for (const Row& row : rows) {
        CAPTURE(row.signal);
        const auto capture = [&](const std::vector<const char*>& extra) {
            std::vector<const char*> args{"--render-path", "visibility", "--frames", "4", "--capture-linear", "c.pfm", "--capture-linear-signal", row.signal};
            args.insert(args.end(), extra.begin(), extra.end());
            return parse(args, o, error);
        };
        CHECK_MESSAGE(capture(row.with), error);
        if (row.refusal == nullptr) continue;
        CHECK_FALSE(capture(row.without));
        CHECK(error == row.refusal);
    }
    CHECK_FALSE(parse({"--clouds", "on", "--frames", "4", "--capture-linear-signal", "cloud-transmittance"}, o, error)); // no capture
}

TEST_CASE("of two broken rules the refusal names the one that is checked first") {
    LaunchOptions o;
    std::string error;
    const auto refusal = [&](std::vector<const char*> args) {
        args.insert(args.end(), {"--render-path", "visibility", "--frames", "4", "--capture-linear", "c.pfm"});
        CHECK_FALSE(parse(args, o, error));
        return error;
    };
    // The rules of the capture signals are not one block: these three stand between them.
    CHECK(refusal({"--capture-linear-signal", "ao-filtered", "--ao", "gtao", "--lighting-denoise-energy", "on"}) ==
          "--lighting-denoise-energy on requires --lighting-denoise custom");
    CHECK(refusal({"--capture-linear-signal", "ao-filtered", "--ao", "gtao", "--cloud-full-rate"}) == "--cloud-full-rate requires --clouds on");
    CHECK(refusal({"--capture-linear-signal", "ao", "--corpus-rig", "0,0"}) == "AO capture requires --ao");
    CHECK(refusal({"--capture-linear-signal", "shadow", "--corpus-rig", "0,0"}) == "--corpus-rig requires --bench 4 and a glTF --scene");
}

TEST_CASE("the name of a mode is the word that selects it") {
    LaunchOptions o;
    std::string error;
    const auto check = [&]<class Mode>(const char* option, Mode LaunchOptions::* member, const char* (*name)(Mode),
                                       std::initializer_list<std::pair<const char*, Mode>> words, std::vector<const char*> args = {}) {
        args.push_back(option);
        for (const auto& [word, mode] : words) {
            CAPTURE(option);
            CAPTURE(word);
            args.push_back(word);
            REQUIRE_MESSAGE(parse(args, o, error), error);
            args.pop_back();
            CHECK(o.*member == mode);
            CHECK(std::string_view(name(mode)) == word);
        }
    };
    const std::vector<const char*> rt{"--render-path", "visibility", "--rt", "on"};
    check("--shadows", &LaunchOptions::shadows, shadowModeName, {{"off", ShadowMode::Off}, {"csm", ShadowMode::CSM}, {"rt", ShadowMode::RT}}, rt);
    check("--lighting", &LaunchOptions::directLighting, directLightingModeName,
          {{"legacy", DirectLightingMode::Legacy}, {"brute", DirectLightingMode::BruteForce}, {"clustered", DirectLightingMode::Clustered},
           {"restir", DirectLightingMode::ReSTIR}}, rt);
    check("--gi", &LaunchOptions::gi, giModeName,
          {{"off", GiMode::Off}, {"ddgi", GiMode::DDGI}, {"cache", GiMode::Cache}, {"restir", GiMode::ReSTIR}},
          {"--render-path", "visibility", "--rt", "on", "--lighting", "brute"});
    check("--reflections", &LaunchOptions::reflections, reflectionModeName,
          {{"off", ReflectionMode::Off}, {"ssr", ReflectionMode::SSR}, {"rt", ReflectionMode::RT}, {"probes", ReflectionMode::Probes}}, rt);
    check("--ao", &LaunchOptions::ao, aoModeName, {{"off", AoMode::Off}, {"gtao", AoMode::GTAO}, {"rtao", AoMode::RTAO}}, rt);
    check("--lighting-denoise", &LaunchOptions::lightingDenoise, lightingDenoiseName,
          {{"off", LightingDenoiseMode::Off}, {"custom", LightingDenoiseMode::Custom}}, rt);
    check("--graph-opt", &LaunchOptions::graphOpt, graphOptModeName,
          {{"off", GraphOptMode::Off}, {"greedy", GraphOptMode::Greedy}, {"plan", GraphOptMode::Plan}});
    check("--overlay", &LaunchOptions::overlay, overlayName,
          {{"none", OverlayMode::None}, {"overdraw", OverlayMode::Overdraw}, {"lights", OverlayMode::LightCount}, {"tilecost", OverlayMode::TileCost},
           {"timings", OverlayMode::Timings}});
    check("--transmission", &LaunchOptions::transmission, transmissionTransportName,
          {{"auto", TransmissionTransport::Auto}, {"rt", TransmissionTransport::Rt}, {"raster", TransmissionTransport::Raster}}, rt);
    check("--transmission", &LaunchOptions::transmission, transmissionTransportName, {{"probes", TransmissionTransport::Probes}});
}

TEST_CASE("the word of a corruption selects the id that the check reads") {
    LaunchOptions o;
    std::string error;
    const std::vector<const char*> lit{"--render-path", "visibility", "--rt", "on", "--lighting", "restir", "--gi", "cache", "--shadows", "csm",
                                       "--fog", "on", "--clouds", "on", "--atmosphere", "on", "--atmo-freeze-clock", "--debug-lighting", "1"};
    const auto check = [&](const char* option, u32 LaunchOptions::* member, std::initializer_list<std::pair<const char*, u32>> words) {
        for (const auto& [word, id] : words) {
            CAPTURE(option);
            CAPTURE(word);
            std::vector<const char*> args = lit;
            args.insert(args.end(), {option, word});
            REQUIRE_MESSAGE(parse(args, o, error), error);
            CHECK(o.*member == id);
        }
    };
    check("--debug-gi-corrupt", &LaunchOptions::debugGiCorrupt, {{"cache", GI_CORRUPT_CACHE}, {"probe", GI_CORRUPT_PROBE}, {"pdf", GI_CORRUPT_PDF}});
    check("--debug-lighting-corrupt", &LaunchOptions::debugLightingCorrupt,
          {{"bias", SHADOW_CORRUPT_BIAS}, {"caster", SHADOW_CORRUPT_CASTER}, {"history", SHADOW_CORRUPT_HISTORY}, {"pdf", 5}, {"light", 6}, {"overflow", 7}});
    check("--debug-volume-corrupt", &LaunchOptions::debugVolumeCorrupt,
          {{"units", VOLUME_CORRUPT_UNITS}, {"history", VOLUME_CORRUPT_HISTORY}, {"light", VOLUME_CORRUPT_LIGHT}, {"lut", VOLUME_CORRUPT_OMIT_LUT},
           {"moon", VOLUME_CORRUPT_MOON}, {"stale-fog", VOLUME_CORRUPT_STALE_FOG}, {"cloud-edge", VOLUME_CORRUPT_CLOUD_EDGE}});
    CHECK_FALSE(parse({"--render-path", "visibility", "--rt", "on", "--lighting", "restir", "--gi", "ddgi", "--debug-lighting", "1", "--debug-gi-corrupt", "pdf"}, o, error));
    CHECK(error == "GI corruption requires --debug-lighting and an applicable GI mode");
    CHECK_FALSE(parse({"--atmosphere", "on", "--debug-lighting", "1", "--debug-volume-corrupt", "light"}, o, error));
    CHECK(error == "Volume light control requires --fog on");
}

TEST_CASE("MetalFX runs in process by default; isolated workers stay opt-in") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--post", "--upscaler", "temporal"}, o, error));
    CHECK_FALSE(o.isolatedMetalFX);
    REQUIRE(parse({"--post", "--upscaler", "temporal", "--metalfx-mode", "isolated"}, o, error));
    CHECK(o.isolatedMetalFX);
    REQUIRE(parse({"--post", "--upscaler", "temporal", "--metalfx-mode", "direct"}, o, error));
    CHECK_FALSE(o.isolatedMetalFX);
    CHECK_FALSE(parse({"--metalfx-mode", "unknown"}, o, error));
    CHECK_FALSE(parse({"--debug-frame-delay-ms", "1001"}, o, error));
    CHECK_FALSE(parse({"--debug-metalfx-worker-crash", "2"}, o, error));
    CHECK_FALSE(parse({"--upscaler", "temporal", "--debug-metalfx-worker-crash", "2"}, o, error));
    CHECK_FALSE(parse({"--upscaler", "temporal", "--metalfx-mode", "isolated", "--debug-metalfx-worker-delay-ms",
                       "2001"},
                      o, error));
    REQUIRE(parse({"--upscaler", "temporal", "--metalfx-mode", "isolated", "--debug-metalfx-worker-crash", "2"}, o,
                  error));
    CHECK(o.debugMetalFXWorkerCrash == 2);
}

TEST_CASE("MetalFX resize settle frames are bounded") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--post", "--upscaler", "temporal"}, o, error));
    CHECK(o.metalfxResizeSettleFrames == 4);
    REQUIRE(parse({"--metalfx-resize-settle", "0"}, o, error));
    CHECK(o.metalfxResizeSettleFrames == 0);
    REQUIRE(parse({"--metalfx-resize-settle", "120"}, o, error));
    CHECK(o.metalfxResizeSettleFrames == 120);
    CHECK_FALSE(parse({"--metalfx-resize-settle", "121"}, o, error));
    CHECK_FALSE(parse({"--metalfx-resize-settle"}, o, error));
}

TEST_CASE("F9 launch options keep RT off by default and accept indexed diagnostics") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({}, o, error));
    CHECK_FALSE(o.rtEnabled);
    CHECK_FALSE(o.rtProxyManifest);
    CHECK(o.rtProxyManifestPath.empty());
    CHECK(o.rtTlasRebuildEvery == 0);
    CHECK(o.debugRt == 0);
    CHECK_FALSE(o.debugRtDeform);
    CHECK(o.debugRtCorrupt == RtCorruption::None);
    CHECK(o.rtProbe == RtProbe::None);
    REQUIRE(parse({"--rt", "off", "--rt-proxy", "off"}, o, error));
    CHECK_FALSE(o.rtEnabled);

    REQUIRE(parse({"--rt", "on", "--rt-proxy", "manifest", "--rt-proxy-manifest", "path with spaces/proxy.json",
                   "--rt-tlas-rebuild-every", "100", "--debug-rt", "5", "--debug-rt-corrupt", "mask",
                   "--rt-probe", "shadow", "--debug-view", "rt"}, o, error));
    CHECK(o.rtEnabled);
    CHECK(o.rtProxyManifest);
    CHECK(o.rtProxyManifestPath == "path with spaces/proxy.json");
    CHECK(o.rtTlasRebuildEvery == 100);
    CHECK(o.debugRt == 5);
    CHECK(o.debugRtCorrupt == RtCorruption::Mask);
    CHECK(o.rtProbe == RtProbe::Shadow);
    CHECK(o.debugView == MeshletDebugView::RT);
    CHECK(o.geometryPath == GeometryPath::Indexed);
    CHECK(std::string(meshletDebugViewName(o.debugView)) == "rt");
    CHECK(std::string(rtProbeName(o.rtProbe)) == "shadow");
    REQUIRE(parse({"--rt", "on", "--debug-view", "rt", "--geometry-path", "mesh"}, o, error));
    CHECK(o.geometryPath == GeometryPath::Mesh);
    REQUIRE(parse({"--rt-probe", "ao", "--rt", "on"}, o, error)); // order-independent dependencies
    CHECK(o.rtProbe == RtProbe::AO);
}

TEST_CASE("F9 launch options validate enum alternatives and complete u32 counts") {
    LaunchOptions o;
    std::string error;
    for (const auto& [name, expected] : std::vector<std::pair<const char*, RtProbe>>{
        {"primary", RtProbe::Primary}, {"shadow", RtProbe::Shadow}, {"ao", RtProbe::AO}, {"diffuse", RtProbe::Diffuse}}) {
        REQUIRE(parse({"--rt", "on", "--rt-probe", name}, o, error));
        CHECK(o.rtProbe == expected);
        CHECK(std::string(rtProbeName(o.rtProbe)) == name);
    }
    for (const auto& [name, expected] : std::vector<std::pair<const char*, RtCorruption>>{
        {"transform", RtCorruption::Transform}, {"mask", RtCorruption::Mask}, {"blas", RtCorruption::Blas}}) {
        REQUIRE(parse({"--rt", "on", "--debug-rt", "1", "--debug-rt-corrupt", name}, o, error));
        CHECK(o.debugRtCorrupt == expected);
    }
    CHECK(std::string(rtProbeName(RtProbe::None)) == "none");
    for (const char* option : {"--rt-tlas-rebuild-every", "--debug-rt"}) {
        REQUIRE(parse({"--rt", "on", option, "0"}, o, error));
        REQUIRE(parse({"--rt", "on", option, "4294967295"}, o, error));
        if (std::string(option) == "--debug-rt") CHECK(o.debugRt == 0xffffffffu);
        else CHECK(o.rtTlasRebuildEvery == 0xffffffffu);
        for (const char* bad : {"4294967296", "-1", "+1", "1.5", "1x", "nan", ""}) {
            CHECK_FALSE(parse({"--rt", "on", option, bad}, o, error));
            CHECK_FALSE(error.empty());
        }
    }
}

TEST_CASE("F9 launch options reject missing values and unsupported combinations") {
    LaunchOptions o;
    std::string error;
    for (const char* option : {"--rt", "--rt-proxy", "--rt-proxy-manifest", "--rt-tlas-rebuild-every",
                               "--debug-rt", "--debug-rt-corrupt", "--rt-probe"}) {
        CHECK_FALSE(parse({"--rt", "on", option}, o, error));
        CHECK_FALSE(error.empty());
    }
    for (const auto& args : std::vector<std::vector<const char*>>{
        {"--rt", "yes"}, {"--rt", "on", "--rt-proxy", "ratio"}, {"--rt", "on", "--rt-probe", "none"},
        {"--rt", "on", "--debug-rt", "1", "--debug-rt-corrupt", "unknown"},
        {"--debug-view", "rt"}, {"--rt-proxy", "manifest"}, {"--rt-probe", "primary"},
        {"--debug-rt", "0"}, {"--rt-tlas-rebuild-every", "0"}, {"--debug-rt", "1"},
        {"--rt", "on", "--rt-proxy-manifest", "proxy.json"},
        {"--rt", "on", "--rt-proxy", "manifest", "--rt-proxy-manifest", ""},
        {"--rt", "on", "--rt-proxy", "manifest", "--rt-proxy-manifest", "--frames", "10"},
        {"--rt", "on", "--debug-rt-corrupt", "blas"},
        {"--rt", "on", "--debug-rt", "0", "--debug-rt-corrupt", "transform"},
        {"--rt", "on", "--graph-scenario", "0"}, {"--rt", "on", "--memory-stress", "1"},
        {"--rt", "on", "--transient-test"},
        {"--rt", "on", "--debug-meshlets", "1"}, {"--rt", "on", "--debug-view", "meshlets"},
        {"--rt", "on", "--debug-view", "rt", "--rt", "off"}}) {
        CHECK_FALSE(parse(args, o, error));
        CHECK_FALSE(error.empty());
    }
}


TEST_CASE("F9 BLAS deformation requires the checked full-geometry RT debug view") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--debug-rt-deform", "--rt", "on", "--debug-rt", "1", "--debug-view", "rt"}, o, error));
    CHECK(o.debugRtDeform);
    CHECK(o.debugRt == 1);
    CHECK_FALSE(o.rtProxyManifest);
    REQUIRE(parse({"--rt", "on", "--debug-rt", "5", "--debug-view", "rt", "--rt-proxy", "off",
                   "--debug-rt-deform", "--frames", "30"}, o, error));
    CHECK(o.debugRtDeform);
    CHECK(o.frames == 30); // The flag consumes no argument.
    for (const auto& args : std::vector<std::vector<const char*>>{
        {"--debug-rt-deform"},
        {"--debug-rt-deform", "--debug-rt", "1", "--debug-view", "rt"},
        {"--rt", "off", "--debug-rt-deform", "--debug-rt", "1", "--debug-view", "rt"},
        {"--rt", "on", "--debug-rt-deform", "--debug-view", "rt"},
        {"--rt", "on", "--debug-rt-deform", "--debug-rt", "0", "--debug-view", "rt"},
        {"--rt", "on", "--debug-rt-deform", "--debug-rt", "1"},
        {"--rt", "on", "--debug-rt-deform", "--debug-rt", "1", "--debug-view", "none"},
        {"--rt", "on", "--debug-rt-deform", "--debug-rt", "1", "--debug-view", "rt", "--rt-proxy", "manifest"},
        {"--rt", "on", "--debug-rt-deform", "--debug-rt", "1", "--debug-view", "rt", "--rt-proxy", "manifest",
         "--rt-proxy-manifest", "proxy.json"}}) {
        CHECK_FALSE(parse(args, o, error));
        CHECK_FALSE(error.empty());
    }
}

TEST_CASE("F9 proxy transitions require measured proxies checks and enough total frames") {
    LaunchOptions o;
    std::string error;
    for (const char* mode : {"mask","emissive","reassign","full-upload"}) {
        REQUIRE(parse({"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition",mode},o,error));
        CHECK(std::string(rtProxyTransitionName(o.debugRtProxyTransition)) == mode); // interactive permitted
    }
    REQUIRE(parse({"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","mask",
                   "--frames","1","--warmup","23"},o,error));
    for (const auto& args : std::vector<std::vector<const char*>>{
        {"--debug-rt-proxy-transition","mask"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt-proxy-transition","mask"},
        {"--rt","on","--debug-rt","1","--debug-rt-proxy-transition","mask"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","unknown"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","mask","--switch-every","1"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","mask","--debug-rt-deform"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","mask","--debug-rt-corrupt","mask"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition","mask","--frames","23","--warmup","0"},
        {"--rt","on","--rt-proxy","manifest","--debug-rt","1","--debug-rt-proxy-transition"}}) {
        CHECK_FALSE(parse(args,o,error));
        CHECK_FALSE(error.empty());
    }
}

TEST_CASE("F10-F12 launch contract refuses unavailable receiver paths and tiers") {
    LaunchOptions o; std::string e;
    REQUIRE(parse({"--render-path","visibility","--shadows","csm"},o,e));
    CHECK(o.shadows==ShadowMode::CSM); CHECK_FALSE(o.rtEnabled);
    CHECK_FALSE(parse({"--shadows","rt","--rt","on"},o,e));
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","rt"},o,e));
    REQUIRE(parse({"--render-path","visibility","--shadows","rt","--rt","on"},o,e));
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--gi","restir","--force-family","apple9"},o,e));
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--lighting","restir","--adaptive-shading"},o,e));
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--shadow-map-size","1000"},o,e));
    CHECK_FALSE(parse({"--contact-shadows","on"},o,e));
    CHECK_FALSE(parse({"--debug-lighting-corrupt","caster"},o,e));
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-lighting","1","--debug-lighting-corrupt","caster"},o,e));
    CHECK(o.debugLightingCorrupt==2);
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--shadows","rt","--debug-lighting","1","--debug-lighting-corrupt","caster"},o,e));
    CHECK(e=="Caster negative control requires --shadows csm");
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--lighting","restir","--shadows","off","--debug-lighting","1","--debug-lighting-corrupt","caster"},o,e));
    CHECK(e=="Caster negative control requires --shadows csm");
}

TEST_CASE("the cascades have no cache to select or corrupt") {
    LaunchOptions o;std::string e;
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--shadow-cache","on"},o,e));
    CHECK(e=="unknown option --shadow-cache");
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--debug-lighting","1","--debug-lighting-corrupt","cache"},o,e));
    CHECK(e.find("--debug-lighting-corrupt")!=std::string::npos);
}

TEST_CASE("F15.3 --capture-linear-accumulate averages the frames ending at the capture frame") {
    LaunchOptions o;std::string e;
    const std::vector<const char*> base{"--render-path","visibility","--frames","64","--warmup","0","--capture-linear","x.pfm","--capture-linear-frame","63"};
    auto with=[&](std::initializer_list<const char*> extra){std::vector<const char*> a=base;a.insert(a.end(),extra.begin(),extra.end());return a;};
    CHECK(o.captureLinearAccumulate==0);
    REQUIRE(parse(with({"--capture-linear-accumulate","32"}),o,e));
    CHECK(o.captureLinearAccumulate==32);
    LaunchOptions whole;REQUIRE(parse(with({"--capture-linear-accumulate","64"}),whole,e));CHECK(whole.captureLinearAccumulate==64);
    LaunchOptions bad;
    CHECK_FALSE(parse(with({"--capture-linear-accumulate","0"}),bad,e));          // positive count
    CHECK_FALSE(parse(with({"--capture-linear-accumulate","65"}),bad,e));         // the window would start before frame 0
    CHECK_FALSE(parse(with({"--capture-linear-accumulate","x"}),bad,e));
    CHECK_FALSE(parse({"--render-path","visibility","--frames","64","--capture-linear-sequence","seq","--capture-linear-accumulate","4"},bad,e));
    CHECK_FALSE(parse({"--render-path","visibility","--frames","64","--capture-linear-accumulate","4"},bad,e)); // no single capture
}

TEST_CASE("F12 linear capture and exact-frame export validate their signal") {
    LaunchOptions o;std::string e;
    CHECK_FALSE(parse({"--capture-linear","x.pfm","--frames","1"},o,e));
    REQUIRE(parse({"--capture-linear","x.pfm","--render-path","visibility","--frames","1"},o,e));
    CHECK_FALSE(parse({"--export-reference","snap","--frames","1","--warmup","0","--export-reference-frame","2"},o,e));
    REQUIRE(parse({"--bench","6","--lighting-scene","thin-walls","--render-path","visibility","--rt","on","--lighting","restir","--gi","ddgi","--capture-linear-signal","indirect-diffuse"},o,e));
    CHECK(o.captureLinearSignal==1);CHECK(o.lightingScene=="thin-walls");
    CHECK_FALSE(parse({"--bench","5","--lighting-scene","thin-walls"},o,e));
}

TEST_CASE("F10 raw shadow capture requires an enabled shadow producer") {
    LaunchOptions o;std::string error;
    CHECK_FALSE(parse({"--render-path","visibility","--capture-linear-signal","shadow"},o,error));
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--capture-linear-signal","shadow"},o,error));
    CHECK(o.captureLinearSignal==3);
    REQUIRE(parse({"--render-path","visibility","--shadows","rt","--rt","on","--capture-linear-signal","shadow"},o,error));
    CHECK(o.captureLinearSignal==3);
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--capture-linear-signal","shadow-position"},o,error));
    CHECK(o.captureLinearSignal==4);
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--capture-linear-signal","shadow-normal"},o,error));
    CHECK(o.captureLinearSignal==5);
    REQUIRE(parse({"--render-path","visibility","--rt","on","--gi","ddgi","--lighting","brute","--capture-linear-signal","shadow-position"},o,error));
    CHECK(o.captureLinearSignal==4);
    CHECK_FALSE(parse({"--render-path","visibility","--capture-linear-signal","shadow-normal"},o,error));
}

TEST_CASE("F13 capture IDs preserve tester shadow diagnostics and named scalar AO") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--render-path","visibility","--reflections","ssr","--capture-linear-signal","specular"},o,error));
    CHECK(o.captureLinearSignal==6);
    REQUIRE(parse({"--render-path","visibility","--ao","gtao","--capture-linear-signal","ao"},o,error));
    CHECK(o.captureLinearSignal==7);
    CHECK_FALSE(parse({"--render-path","visibility","--capture-linear-signal","ao"},o,error));
}

TEST_CASE("F13/F14 diagnostic hooks require actual active consumers and checks") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--render-path","visibility","--reflections","ssr","--lighting-denoise","custom","--debug-lighting","1","--debug-reflection-corrupt","history"},o,error));
    CHECK(o.debugReflectionCorrupt==1);
    CHECK_FALSE(parse({"--render-path","visibility","--reflections","ssr","--debug-lighting","1","--debug-reflection-corrupt","history"},o,error));
    REQUIRE(parse({"--fog","on","--volume-oracle","oracle","--fog-homogeneous","--debug-lighting","1"},o,error));
    CHECK(o.fogHomogeneous);CHECK(o.volumeOracle=="oracle");
    CHECK_FALSE(parse({"--fog","on","--fog-homogeneous"},o,error));
    REQUIRE(parse({"--atmosphere","on","--debug-volume-corrupt","lut","--debug-lighting","1"},o,error));
    CHECK(o.debugVolumeCorrupt==4);
    CHECK_FALSE(parse({"--atmosphere","on","--debug-volume-corrupt","history","--debug-lighting","1"},o,error));
    CHECK_FALSE(parse({"--fog","on","--debug-volume-corrupt","history","--debug-lighting","1"},o,error));
    REQUIRE(parse({"--fog","on","--atmo-freeze-clock","--debug-volume-corrupt","history","--debug-lighting","1"},o,error));
    CHECK(o.atmoFreezeClock);CHECK(o.debugVolumeCorrupt==2);
    CHECK_FALSE(parse({"--atmo-freeze-clock"},o,error));
    CHECK_FALSE(parse({"--fog","on","--volume-oracle","oracle","--fog-homogeneous","--atmo-freeze-clock","--debug-volume-corrupt","history","--debug-lighting","1"},o,error));
}

TEST_CASE("F13 filtered indirect capture exports selected irradiance as diffuse radiance once") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--render-path","visibility","--rt","on","--gi","cache","--lighting","restir","--lighting-denoise","custom","--capture-linear-signal","indirect-diffuse-filtered"},o,error));
    CHECK(o.captureLinearSignal==8);
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--gi","cache","--lighting","restir","--capture-linear-signal","indirect-diffuse-filtered"},o,error));
    REQUIRE(parse({"--render-path","visibility","--rt","on","--gi","cache","--lighting","restir","--capture-linear-signal","indirect-diffuse"},o,error));
    CHECK(o.captureLinearSignal==1);
}

TEST_CASE("F12 physical visibility ablation is explicit and cannot masquerade as an invariant negative") {
    LaunchOptions options; std::string error;
    CHECK_FALSE(options.debugGiNoVisibility);
    REQUIRE(parse({"--render-path","visibility","--rt","on","--lighting","restir","--gi","ddgi","--debug-lighting","1","--debug-gi-no-visibility"},options,error));
    CHECK(options.debugGiNoVisibility); CHECK(options.debugGiCorrupt==0);
    CHECK_FALSE(parse({"--debug-gi-no-visibility"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--lighting","restir","--gi","ddgi","--debug-gi-no-visibility"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--lighting","restir","--gi","ddgi","--debug-lighting","1","--debug-gi-corrupt","probe","--debug-gi-no-visibility"},options,error));
}

TEST_CASE("Physical lighting HDR cannot enter the HALF-only standard temporal adapter") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--render-path","visibility","--post","--upscaler","temporal"},o,error));
    CHECK(o.temporalUpscale); // F7/F8 path remains supported.
    for(const auto& mode:std::vector<std::vector<const char*>>{{"--shadows","csm"},{"--rt","on","--lighting","brute"},
        {"--rt","on","--lighting","brute","--gi","ddgi"},{"--reflections","ssr"},{"--ao","gtao"},{"--atmosphere","on"}}) {
        auto args=mode;args.insert(args.end(),{"--render-path","visibility","--post","--upscaler","temporal"});
        CHECK_FALSE(parse(args,o,error));
        CHECK(error.find("Float32")!=std::string::npos);
        args.back()="native";REQUIRE(parse(args,o,error));CHECK_FALSE(o.temporalUpscale);
    }
    REQUIRE(parse({"--bench","6","--reflection-scene","wide-emission","--render-path","visibility","--ao","gtao","--frames","4","--capture-linear","wide.pfm"},o,error));
    CHECK(o.reflectionScene=="wide-emission");
}

TEST_CASE("F13 physical AO proof selects real custom visibility without other transport") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--bench","6","--reflection-scene","ao-temporal-wall","--render-path","visibility","--rt","on","--ao","rtao","--ao-radius","2","--lighting-denoise","custom","--capture-linear-signal","ao-filtered"},o,error));
    CHECK(o.captureLinearSignal==9);CHECK(o.gi==GiMode::Off);CHECK(o.reflections==ReflectionMode::Off);
    CHECK_FALSE(parse({"--render-path","visibility","--ao","gtao","--capture-linear-signal","ao-filtered"},o,error));
    CHECK_FALSE(parse({"--bench","6","--reflection-scene","ao-temporal-wall","--render-path","visibility","--rt","on","--ao","rtao","--ao-radius","1","--lighting-denoise","custom"},o,error));
}

TEST_CASE("F14.1 extreme atmosphere parameter controls") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--atmosphere","on","--atmo-scattering-scale","8","--atmo-ozone-scale","0","--atmo-mie-g","0.95","--atmo-ground-albedo","1"},o,error));
    CHECK(o.atmoScatteringScale==8);CHECK(o.atmoOzoneScale==0);CHECK(o.atmoMieG==doctest::Approx(.95f));CHECK(o.atmoGroundAlbedo==1);
    LaunchOptions d;REQUIRE(parse({"--atmosphere","on"},d,error));CHECK(d.atmoScatteringScale==1);CHECK(d.atmoMieG<-1);CHECK(d.atmoGroundAlbedo<0);
    LaunchOptions bad;CHECK_FALSE(parse({"--atmo-scattering-scale","2"},bad,error));                     // needs the atmosphere
    CHECK_FALSE(parse({"--atmosphere","on","--atmo-scattering-scale","0"},bad,error));
    CHECK_FALSE(parse({"--atmosphere","on","--atmo-mie-g","0.995"},bad,error));
    CHECK_FALSE(parse({"--atmosphere","on","--atmo-ground-albedo","1.5"},bad,error));
}

TEST_CASE("F14 moon corruption is selectable only with atmosphere diagnostics") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--atmosphere","on","--debug-lighting","1","--debug-volume-corrupt","moon"},o,error));
    CHECK(o.debugVolumeCorrupt==5);
    CHECK_FALSE(parse({"--atmosphere","on","--debug-volume-corrupt","moon"},o,error));
    CHECK_FALSE(parse({"--fog","on","--debug-lighting","1","--debug-volume-corrupt","moon"},o,error));
}

TEST_CASE("F13.6 reflection regularisation scale option") {
    LaunchOptions o;std::string error;REQUIRE(parse({"--reflection-regularization-scale","4"},o,error));CHECK(o.reflectionRegularizationScale==4);
    LaunchOptions d;REQUIRE(parse({},d,error));CHECK(d.reflectionRegularizationScale==8); // D5
    LaunchOptions one;REQUIRE(parse({"--reflection-regularization-scale","1"},one,error));CHECK(one.reflectionRegularizationScale==1);
    LaunchOptions bad;CHECK_FALSE(parse({"--reflection-regularization-scale","0.5"},bad,error));
}

TEST_CASE("F13/F14 budget defaults are the measured ones") {
    LaunchOptions o;std::string error;REQUIRE(parse({},o,error));
    CHECK(o.specularAtrousIterations==2);CHECK(o.ssrRoughSteps==16);CHECK(o.aoRays==0);CHECK(o.aoAtrousIterations==2); // D2: preset RTAO rays
    CHECK(o.specularMaxHistory==128);CHECK(o.reflectionBoostSamples==8);CHECK(o.reflectionBoostFrames==8);CHECK(o.reflectionBoostRoughness==0.2f);
    LaunchOptions nb;REQUIRE(parse({"--reflection-boost-samples","1","--reflection-boost-frames","0","--reflection-boost-roughness","0.5"},nb,error));CHECK(nb.reflectionBoostSamples==1);CHECK(nb.reflectionBoostFrames==0);
    CHECK_FALSE(parse({"--reflection-boost-samples","9"},nb,error));CHECK_FALSE(parse({"--reflection-boost-roughness","2"},nb,error));LaunchOptions mh;REQUIRE(parse({"--specular-max-history","32"},mh,error));CHECK(mh.specularMaxHistory==32);
    CHECK_FALSE(parse({"--specular-max-history","300"},mh,error));
    LaunchOptions ao3;REQUIRE(parse({"--ao-atrous-iterations","3"},ao3,error));CHECK(ao3.aoAtrousIterations==3);
    // F13.4 experiment: --lighting-denoise-energy defaults off, needs the custom denoiser.
    {LaunchOptions e0;REQUIRE(parse({},e0,error));CHECK_FALSE(e0.lightingDenoiseEnergy);
     LaunchOptions e1;REQUIRE(parse({"--render-path","visibility","--reflections","ssr","--lighting-denoise","custom","--lighting-denoise-energy","on"},e1,error));CHECK(e1.lightingDenoiseEnergy);
     LaunchOptions e2;CHECK_FALSE(parse({"--lighting-denoise-energy","on"},e2,error));LaunchOptions e3;CHECK_FALSE(parse({"--lighting-denoise-energy","maybe"},e3,error));}
    LaunchOptions badAo;CHECK_FALSE(parse({"--ao-atrous-iterations","0"},badAo,error));CHECK_FALSE(parse({"--ao-atrous-iterations","6"},badAo,error));
    LaunchOptions w;REQUIRE(parse({"--ssr-rough-steps","64","--ao-rays","4","--specular-atrous-iterations","3"},w,error));
    CHECK(w.ssrRoughSteps==64);CHECK(w.aoRays==4);CHECK(w.specularAtrousIterations==3);
    LaunchOptions bad;CHECK_FALSE(parse({"--ao-rays","0"},bad,error));CHECK_FALSE(parse({"--ssr-rough-steps","1"},bad,error));
    // DDGI irradiance is deterministic per pixel: denoised only on request; stochastic GI always.
    CHECK_FALSE(o.ddgiDenoise);CHECK_FALSE(denoisesGi(o));
    const std::vector<const char*> gi={"--render-path","visibility","--rt","on","--lighting","restir","--lighting-denoise","custom","--gi"};
    auto with=[&](std::vector<const char*> extra){auto args=gi;args.insert(args.end(),extra.begin(),extra.end());return args;};
    LaunchOptions on;REQUIRE(parse(with({"ddgi","--ddgi-denoise","on"}),on,error));CHECK(denoisesGi(on));
    LaunchOptions ddgi;REQUIRE(parse(with({"ddgi"}),ddgi,error));CHECK_FALSE(denoisesGi(ddgi));
    LaunchOptions cache;REQUIRE(parse(with({"cache"}),cache,error));CHECK(denoisesGi(cache));
    CHECK_FALSE(parse({"--ddgi-denoise","maybe"},bad,error));
}

TEST_CASE("an explicit zero, off or default is not the same as an option left out") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({}, o, error));
    CHECK_FALSE(o.subsurfaceWalkShadows);
    CHECK_FALSE(o.planetCameraHeight);
    REQUIRE(parse({"--subsurface-walk-shadows", "off"}, o, error));
    CHECK(o.subsurfaceWalkShadows == false);
    REQUIRE(parse({"--subsurface-walk-shadows", "on"}, o, error));
    CHECK(o.subsurfaceWalkShadows == true);
    REQUIRE(parse({"--frames", "10", "--fog", "on", "--planet-camera-height", "0", "--camera-climb", "1"}, o, error));
    CHECK(o.planetCameraHeight == 0.0f);
    CHECK_FALSE(parse({"--planet-camera-height", "0"}, o, error));
    CHECK(error == "Planetary camera control requires F14");
    CHECK_FALSE(parse({"--camera-pitch", "0"}, o, error));
    CHECK(error == "Camera controls require --frames and F14");
    CHECK_FALSE(parse({"--camera-aim-sun", "0"}, o, error));
    CHECK(error == "Camera controls require --frames and F14");
    CHECK_FALSE(parse({"--frames", "10", "--atmosphere", "on", "--camera-aim-sun", "0", "--camera-pitch", "0"}, o, error));
    CHECK(error == "--camera-aim-sun requires --atmosphere on and excludes --camera-pitch");
    CHECK_FALSE(parse({"--particles", "off", "--particle-sort", "on"}, o, error)); // on is the default
    CHECK(error == "--particle-sort is refused with --particles off");
}

TEST_CASE("F14.2/F14.3 validation controls keep product defaults") {
    LaunchOptions d;std::string error;REQUIRE(parse({"--fog","on","--clouds","on"},d,error));
    CHECK(d.fogDensity<0);CHECK(d.fogHeightFalloff<0);CHECK(d.fogFar<0);CHECK(d.fogHistory);CHECK(d.fogLocalSamples==0);CHECK(d.fogGrid[0]==0);
    CHECK(d.fogFixtureFalloff<0);CHECK(d.cameraClimb==0);CHECK_FALSE(d.cameraPitch);CHECK(d.cameraYawRate==0);CHECK_FALSE(d.cameraAimSun);CHECK_FALSE(d.planetCameraHeight);
    CHECK(d.cloudMarchSteps==0);
    LaunchOptions s;REQUIRE(parse({"--clouds","on","--cloud-full-rate","--cloud-march-steps","512"},s,error));CHECK(s.cloudMarchSteps==512);
    LaunchOptions sb;CHECK_FALSE(parse({"--clouds","on","--cloud-march-steps","513"},sb,error));CHECK_FALSE(parse({"--cloud-march-steps","64"},sb,error));
    LaunchOptions f;REQUIRE(parse({"--fog","on","--fog-density","0.05","--fog-height-falloff","0","--fog-far","250","--fog-history","off",
                                   "--fog-local-samples","16","--fog-grid","96x54x64"},f,error));
    CHECK(f.fogDensity==doctest::Approx(.05f));CHECK(f.fogHeightFalloff==0);CHECK(f.fogFar==250);CHECK_FALSE(f.fogHistory);CHECK(f.fogLocalSamples==16);
    CHECK(f.fogGrid[0]==96);CHECK(f.fogGrid[1]==54);CHECK(f.fogGrid[2]==64);
    LaunchOptions bad;
    CHECK_FALSE(parse({"--fog-density","0.05"},bad,error));                       // needs fog
    CHECK_FALSE(parse({"--fog","on","--fog-grid","64x36x200"},bad,error));         // integration bound 128
    CHECK_FALSE(parse({"--fog","on","--fog-grid","64x36"},bad,error));
    CHECK_FALSE(parse({"--fog","on","--fog-local-samples","17"},bad,error));
    CHECK_FALSE(parse({"--fog","on","--fog-history","maybe"},bad,error));
    LaunchOptions h;REQUIRE(parse({"--fog","on","--volume-oracle","o","--debug-lighting","1","--fog-height-fixture","0.05"},h,error));
    CHECK(h.fogFixtureFalloff==doctest::Approx(.05f));
    CHECK_FALSE(parse({"--fog","on","--volume-oracle","o","--debug-lighting","1","--fog-height-fixture","0.05","--fog-homogeneous"},bad,error));
    CHECK_FALSE(parse({"--fog","on","--fog-height-fixture","0.05"},bad,error));     // needs the oracle
    LaunchOptions stale;REQUIRE(parse({"--fog","on","--debug-lighting","1","--debug-volume-corrupt","stale-fog"},stale,error));
    CHECK(stale.debugVolumeCorrupt==6); // VOLUME_CORRUPT_STALE_FOG
    CHECK_FALSE(parse({"--fog","on","--fog-history","off","--debug-lighting","1","--debug-volume-corrupt","stale-fog"},bad,error));
    LaunchOptions edge;REQUIRE(parse({"--clouds","on","--debug-lighting","1","--debug-volume-corrupt","cloud-edge"},edge,error));
    CHECK(edge.debugVolumeCorrupt==7); // VOLUME_CORRUPT_CLOUD_EDGE
    CHECK_FALSE(parse({"--clouds","on","--debug-lighting","1","--debug-volume-corrupt","cloud-motion"},bad,error)); // removed control
    CHECK_FALSE(parse({"--clouds","on","--cloud-full-rate","--debug-lighting","1","--debug-volume-corrupt","cloud-edge"},bad,error));
    LaunchOptions cam;REQUIRE(parse({"--frames","10","--clouds","on","--planet-camera-height","1000","--camera-climb","700","--camera-pitch","0","--camera-yaw-rate","60"},cam,error));
    CHECK(cam.cameraClimb==700);CHECK(cam.cameraPitch==0);CHECK(cam.cameraYawRate==60);
    LaunchOptions sun;REQUIRE(parse({"--frames","10","--atmosphere","on","--clouds","on","--camera-aim-sun","8"},sun,error));CHECK(sun.cameraAimSun==8);
    CHECK_FALSE(parse({"--clouds","on","--camera-pitch","10"},bad,error));                         // benchmark only
    CHECK_FALSE(parse({"--frames","10","--clouds","on","--camera-climb","10"},bad,error));          // needs the planetary height
    CHECK_FALSE(parse({"--frames","10","--clouds","on","--camera-aim-sun","8"},bad,error));         // needs the atmosphere
    CHECK_FALSE(parse({"--frames","10","--atmosphere","on","--camera-aim-sun","8","--camera-pitch","3"},bad,error));
    LaunchOptions t;REQUIRE(parse({"--frames","10","--clouds","on","--capture-linear-sequence","seq","--capture-linear-signal","cloud-transmittance"},t,error));
    CHECK(t.captureLinearSignal==11);
    CHECK_FALSE(parse({"--frames","10","--fog","on","--capture-linear-sequence","seq","--capture-linear-signal","cloud-transmittance"},bad,error));
}

TEST_CASE("F13.5 no-parallax negative needs an actual probe") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--bench","6","--reflection-scene","probe-box","--render-path","visibility","--frames","4","--reflections","probes","--reflection-capture-probe","--debug-probe-no-parallax"},o,error));
    CHECK(o.debugProbeNoParallax);
    o={};CHECK_FALSE(parse({"--bench","6","--reflection-scene","probe-box","--render-path","visibility","--frames","4","--reflections","probes","--debug-probe-no-parallax"},o,error));
}

TEST_CASE("F14.2 --report-frames names the per-frame GPU pass timeline file") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--frames", "8", "--report-frames", "frames.csv"}, o, error));
    CHECK(o.reportFramesPath == "frames.csv");
    LaunchOptions missing;
    CHECK_FALSE(parse({"--report-frames"}, missing, error));
}

TEST_CASE("F15.3 material scenarios select bench 2 with the declared environment composite path") {
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--bench","2","--material-scenario","furnace-base","--render-path","visibility","--reflections","ssr","--post","--upscaler","native"},o,error));
    CHECK(o.materialScene=="furnace-base");
    CHECK_FALSE(parse({"--bench","6","--material-scenario","furnace-base","--render-path","visibility","--reflections","ssr"},o,error));
    CHECK_FALSE(parse({"--bench","2","--material-scenario","nope","--render-path","visibility","--reflections","ssr"},o,error));
    CHECK(error.find("unknown")!=std::string::npos);
    CHECK_FALSE(parse({"--bench","2","--material-scenario","furnace-base","--render-path","visibility"},o,error)); // reflections off needs the lit resolve
    // Deterministic environment terms: reflections off with the lit resolve.
    CHECK(parse({"--bench","2","--material-scenario","furnace-resolve","--render-path","visibility","--reflections","off","--lighting-denoise","custom"},o,error));
    // F15.1 (ticket 08): the RT and probe transports are valid fixtures of the ior/specular grid.
    CHECK(parse({"--bench","2","--material-scenario","specular-grid-env","--render-path","visibility","--reflections","rt","--rt","on"},o,error));
    CHECK(parse({"--bench","2","--material-scenario","specular-grid-env","--render-path","visibility","--reflections","probes"},o,error));
}

TEST_CASE("F15.3 the runner's exact capture command line is accepted") {
    // Mirrors tools/f15_check.py capture_command (same flags, paths shortened).
    LaunchOptions o;std::string error;
    REQUIRE(parse({"--scene","procedural","--bench","2","--material-scenario","base-grid-sun","--render-path","visibility",
                   "--geometry-path","mesh","--rt","off","--shadows","off","--lighting","legacy","--gi","off","--reflections","ssr",
                   "--ao","off","--lighting-denoise","custom","--reflection-samples","8","--lighting-seed","1","--post","--upscaler",
                   "native","--resolution","1280x720","--frames","128","--warmup","0","--fixed-timestep","--no-ui","--no-vsync",
                   "--no-gpu-timing","--debug-lighting","1","--capture-linear","engine.pfm","--capture-linear-frame","127",
                   "--capture-linear-signal","hdr","--export-reference","snapshot","--export-reference-frame","127","--report","r.json"},o,error));
    CHECK(error.empty());CHECK(o.materialScene=="base-grid-sun");CHECK(o.captureLinearFrame==127);CHECK(o.exportReference=="snapshot");
}

TEST_CASE("F15.3 the deterministic resolve scenarios accept the runner's capture command lines") {
    // base-grid-env-resolve runs with --reflections off (the resolve evaluates the declared environment);
    // roughness-extremes-sun mirrors base-grid-sun.  Mirrors tools/f15_check.py capture_command.
    for (const auto& [scenario, reflections] : {std::pair<const char*, const char*>{"base-grid-env-resolve", "off"},
                                                {"roughness-extremes-sun", "ssr"}}) {
        LaunchOptions o;std::string error;
        REQUIRE_MESSAGE(parse({"--scene","procedural","--bench","2","--material-scenario",scenario,"--render-path","visibility",
                       "--geometry-path","mesh","--rt","off","--shadows","off","--lighting","legacy","--gi","off","--reflections",reflections,
                       "--ao","off","--lighting-denoise","custom","--reflection-samples","8","--lighting-seed","1","--post","--upscaler",
                       "native","--resolution","1280x720","--frames","128","--warmup","0","--fixed-timestep","--no-ui","--no-vsync",
                       "--no-gpu-timing","--debug-lighting","1","--capture-linear","engine.pfm","--capture-linear-frame","127",
                       "--capture-linear-signal","hdr","--export-reference","snapshot","--export-reference-frame","127","--report","r.json"},o,error),error);
        CHECK(o.materialScene==scenario);
    }
    LaunchOptions bad;std::string error;
    // reflections off without the custom denoiser is refused (the resolve needs the lit path).
    CHECK_FALSE(parse({"--bench","2","--material-scenario","base-grid-env-resolve","--render-path","visibility","--reflections","off"},bad,error));
}

TEST_CASE("F15 launch option --material-overrides needs the scene viewer and a glTF scene") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--bench", "4", "--scene", "assets/a b/scene.gltf", "--material-overrides", "path with spaces/overrides.json"}, o, error));
    CHECK(o.materialOverridesPath == "path with spaces/overrides.json");
    // Without the scene viewer or a named glTF scene the overrides would be ignored: refused.
    LaunchOptions bad;
    CHECK_FALSE(parse({"--material-overrides", "o.json"}, bad, error));
    CHECK(error.find("--material-overrides") != std::string::npos);
    CHECK_FALSE(parse({"--bench", "2", "--scene", "s.gltf", "--material-overrides", "o.json"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--material-overrides", "o.json"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--scene", "procedural", "--material-overrides", "o.json"}, bad, error));
    // Malformed uses keep their own errors.
    CHECK_FALSE(parse({"--material-overrides"}, bad, error));
    CHECK_FALSE(parse({"--material-overrides", ""}, bad, error));
    CHECK_FALSE(parse({"--material-overrides", "--frames"}, bad, error));
}

TEST_CASE("launch options: F15.1 --material-toggle-every needs a specular grid scenario") {
    LaunchOptions o;
    std::string error;
    const std::vector<const char*> base{"--scene", "procedural", "--bench", "2", "--material-scenario", "specular-grid-sun",
                                        "--render-path", "visibility", "--reflections", "ssr", "--post", "--upscaler", "native"};
    auto with = [&](std::vector<const char*> extra, const char* scenario) {
        std::vector<const char*> args = base;
        args[5] = scenario;
        args.insert(args.end(), extra.begin(), extra.end());
        return parse(args, o, error);
    };
    CHECK(with({"--material-toggle-every", "30"}, "specular-grid-sun"));
    CHECK(o.materialToggleEvery == 30);
    CHECK_FALSE(with({"--material-toggle-every", "30"}, "base-grid-sun"));
    CHECK(error.find("specular grid") != std::string::npos);
    LaunchOptions fresh;
    CHECK(fresh.materialToggleEvery == 0);
}

TEST_CASE("launch options: F15.1 --transmission-motion needs a transmission scenario; --capture-linear-signal reactive") {
    LaunchOptions o;
    std::string error;
    const std::vector<const char*> base{"--scene", "procedural", "--bench", "2", "--material-scenario", "transmission-roughness-ior",
                                        "--render-path", "visibility", "--reflections", "ssr", "--post", "--upscaler", "native"};
    auto with = [&](std::vector<const char*> extra, const char* scenario) {
        std::vector<const char*> args = base;
        args[5] = scenario;
        args.insert(args.end(), extra.begin(), extra.end());
        return parse(args, o, error);
    };
    CHECK(with({"--transmission-motion"}, "transmission-roughness-ior"));
    CHECK(o.transmissionMotion);
    CHECK_FALSE(with({"--transmission-motion"}, "base-grid-sun"));
    CHECK(error.find("transmission") != std::string::npos);
    CHECK(with({}, "transmission-roughness-ior"));
    CHECK_FALSE(o.transmissionMotion);
    CHECK(with({"--capture-linear", "x.pfm", "--frames", "4", "--capture-linear-signal", "reactive"}, "transmission-roughness-ior"));
    CHECK(o.captureLinearSignal == 12);
    LaunchOptions fresh;
    CHECK_FALSE(fresh.transmissionMotion);
}

TEST_CASE("launch options: F15.1 --debug-transmission-both-branches is verification only") {
    LaunchOptions o;
    std::string error;
    const std::vector<const char*> base{"--scene", "procedural", "--bench", "2", "--material-scenario", "transmission-thin-volume", "--render-path", "visibility",
                                        "--rt", "on", "--reflections", "rt", "--post", "--upscaler", "native"};
    auto with = [&](std::vector<const char*> extra, const char* scenario = "transmission-thin-volume") {
        std::vector<const char*> args = base;
        args[5] = scenario;
        args.insert(args.end(), extra.begin(), extra.end());
        return parse(args, o, error);
    };
    CHECK_FALSE(with({"--debug-transmission-both-branches"}));              // refused without --debug-lighting
    CHECK(error.find("--debug-lighting") != std::string::npos);
    CHECK(with({"--debug-transmission-both-branches", "--debug-lighting", "1"}));
    CHECK(o.debugTransmissionBothBranches);
    CHECK_FALSE(with({"--debug-transmission-both-branches", "--debug-lighting", "1"}, "base-grid-sun")); // transmission scenarios only
    CHECK(with({"--debug-lighting", "1"}));
    CHECK_FALSE(o.debugTransmissionBothBranches);
}

TEST_CASE("launch options: --debug-lobe-guide (F15.1)") {
    LaunchOptions o;
    std::string e;
    const std::vector<const char*> base = {"--render-path", "visibility", "--geometry-path", "mesh", "--reflections", "ssr"};
    auto with = [&](std::vector<const char*> extra) {
        std::vector<const char*> args = base;
        args.insert(args.end(), extra.begin(), extra.end());
        o = LaunchOptions{};
        return parse(args, o, e);
    };
    CHECK(with({}));
    CHECK(o.debugLobeGuide == 0);
    REQUIRE(with({"--debug-lobe-guide", "4", "--debug-lobe-guide-corrupt", "--debug-lobe-guide-dump", "guide.bin"}));
    CHECK(o.debugLobeGuide == 4);
    CHECK(o.debugLobeGuideCorrupt);
    CHECK(o.debugLobeGuideDump == "guide.bin");
    // The control and the dump need the check.
    CHECK_FALSE(with({"--debug-lobe-guide-corrupt"}));
    CHECK_FALSE(with({"--debug-lobe-guide-dump", "guide.bin"}));
    CHECK_FALSE(with({"--debug-lobe-guide-dump"}));
    CHECK_FALSE(with({"--debug-lobe-guide", "-1"}));
    // F15 closure (ticket 06): the raster-order-group control and the skewed-cost delay need the check too.
    REQUIRE(with({"--debug-lobe-guide", "1", "--debug-lobe-guide-no-rog", "--debug-lobe-guide-delay"}));
    CHECK(o.debugLobeGuideNoRog);
    CHECK(o.debugLobeGuideDelay);
    REQUIRE(with({"--debug-lobe-guide", "1"}));
    CHECK_FALSE(o.debugLobeGuideNoRog);
    CHECK_FALSE(o.debugLobeGuideDelay);
    CHECK_FALSE(with({"--debug-lobe-guide-no-rog"}));
    CHECK_FALSE(with({"--debug-lobe-guide-delay"}));
    // The producers exist only on the visibility + mesh path with direct-lighting passes.
    LaunchOptions plain;
    CHECK_FALSE(parse({"--debug-lobe-guide", "1"}, plain, e));
    CHECK(e.find("--debug-lobe-guide") != std::string::npos);
    CHECK_FALSE(parse({"--render-path", "visibility", "--geometry-path", "mesh", "--shadows", "csm", "--debug-lobe-guide", "1"},
                      plain, e));
}

TEST_CASE("F15.1 ticket 14 transmittance duplicate filter controls need RT and are off by default") {
    LaunchOptions options; std::string error;
    CHECK(options.debugTransmittanceDedup); CHECK_FALSE(options.debugTransmittanceInject);
    REQUIRE(parse({"--rt","on","--debug-transmittance-dedup","off"},options,error));
    CHECK_FALSE(options.debugTransmittanceDedup);
    options = LaunchOptions{};
    REQUIRE(parse({"--rt","on","--debug-transmittance-inject","--debug-transmittance-dedup","on"},options,error));
    CHECK(options.debugTransmittanceDedup); CHECK(options.debugTransmittanceInject);
    options = LaunchOptions{};
    CHECK_FALSE(parse({"--debug-transmittance-dedup","off"},options,error));
    CHECK_FALSE(parse({"--debug-transmittance-inject"},options,error));
    CHECK_FALSE(parse({"--rt","on","--debug-transmittance-dedup","maybe"},options,error));
}

TEST_CASE("F15.1 ticket 15 --debug-transmittance-map is on by default and needs --shadows csm") {
    LaunchOptions options; std::string error;
    CHECK(options.debugTransmittanceMap);
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-transmittance-map","off"},options,error));
    CHECK_FALSE(options.debugTransmittanceMap);
    options = LaunchOptions{};
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-transmittance-map","on"},options,error));
    CHECK(options.debugTransmittanceMap);
    options = LaunchOptions{};
    CHECK_FALSE(parse({"--debug-transmittance-map","off"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--debug-transmittance-map","maybe"},options,error));
}

TEST_CASE("F15 closure ticket 13 --debug-glass-tint is entry by default and accepts entry or camera") {
    LaunchOptions options; std::string error;
    CHECK_FALSE(options.debugGlassTintCameraOnly);
    REQUIRE(parse({"--debug-glass-tint","camera"},options,error));
    CHECK(options.debugGlassTintCameraOnly);
    options = LaunchOptions{};
    REQUIRE(parse({"--debug-glass-tint","entry"},options,error));
    CHECK_FALSE(options.debugGlassTintCameraOnly);
    CHECK_FALSE(parse({"--debug-glass-tint","maybe"},options,error));
}

TEST_CASE("F15 closure ticket 15 --debug-receiver-own is on by default and needs --shadows csm") {
    LaunchOptions options; std::string error;
    CHECK(options.debugReceiverOwn);
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-receiver-own","off"},options,error));
    CHECK_FALSE(options.debugReceiverOwn);
    options = LaunchOptions{};
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-receiver-own","on"},options,error));
    CHECK(options.debugReceiverOwn);
    options = LaunchOptions{};
    CHECK_FALSE(parse({"--debug-receiver-own","off"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--debug-receiver-own","maybe"},options,error));
}

TEST_CASE("F16.46 --debug-csm-plane is on by default and needs --shadows csm (the F15 tap rule is the negative control)") {
    LaunchOptions options; std::string error;
    CHECK(options.debugCsmPlane);
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-csm-plane","off"},options,error));
    CHECK_FALSE(options.debugCsmPlane);
    options = LaunchOptions{};
    REQUIRE(parse({"--render-path","visibility","--shadows","csm","--debug-csm-plane","on"},options,error));
    CHECK(options.debugCsmPlane);
    options = LaunchOptions{};
    CHECK_FALSE(parse({"--debug-csm-plane","off"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--rt","on","--shadows","rt","--debug-csm-plane","off"},options,error));
    CHECK_FALSE(parse({"--render-path","visibility","--shadows","csm","--debug-csm-plane","maybe"},options,error));
}

TEST_CASE("F15.1 ticket 15 --shadow-transmittance-divisor accepts 1, 2 and 4 (default 2)") {
    LaunchOptions options; std::string error;
    CHECK(options.shadowTransmittanceDivisor == 2);
    for (u32 n : {1u, 2u, 4u}) {
        options = LaunchOptions{};
        REQUIRE(parse({"--shadow-transmittance-divisor", n == 1 ? "1" : n == 2 ? "2" : "4"}, options, error));
        CHECK(options.shadowTransmittanceDivisor == n);
    }
    options = LaunchOptions{};
    CHECK_FALSE(parse({"--shadow-transmittance-divisor", "3"}, options, error));
    CHECK_FALSE(parse({"--shadow-transmittance-divisor", "0"}, options, error));
}

TEST_CASE("F15 launch option --corpus-rig parses YAW,PITCH and needs the scene viewer with a glTF scene") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--bench", "4", "--scene", "m.gltf", "--corpus-rig", "-35.5,12"}, o, error));
    CHECK(o.corpusRig);
    CHECK(o.corpusYaw == doctest::Approx(-35.5f));
    CHECK(o.corpusPitch == doctest::Approx(12.0f));
    LaunchOptions bad;
    CHECK_FALSE(parse({"--corpus-rig", "0,0"}, bad, error));
    CHECK(error.find("--corpus-rig") != std::string::npos);
    CHECK_FALSE(parse({"--bench", "4", "--scene", "procedural", "--corpus-rig", "0,0"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--scene", "m.gltf", "--corpus-rig", "10"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--scene", "m.gltf", "--corpus-rig", "10,90"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--scene", "m.gltf", "--corpus-rig", "x,y"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--scene", "m.gltf", "--corpus-rig", "0,0,1"}, bad, error));
}

TEST_CASE("F15.1 (ticket 22) --reflection-bounces bounds the mirror chain at 0..3 (default 3)") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--bench", "4"}, o, error));
    CHECK(o.reflectionBounces == 3u);
    for (u32 n = 0; n <= 3; ++n) {
        const std::string value = std::to_string(n);
        o = LaunchOptions{};
        REQUIRE(parse({"--bench", "4", "--reflection-bounces", value.c_str()}, o, error));
        CHECK(o.reflectionBounces == n);
    }
    LaunchOptions bad;
    CHECK_FALSE(parse({"--bench", "4", "--reflection-bounces", "4"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--reflection-bounces", "-1"}, bad, error));
    CHECK_FALSE(parse({"--bench", "4", "--reflection-bounces"}, bad, error));
}

TEST_CASE("F15 closure launch option --specular-ms defaults on (ADR-0007) and parses on|off") {
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({}, o, error));
    CHECK(o.specularMs); // owner decision 2026-11-15: on by default; off = the Appendix B model, bit-identical to before
    REQUIRE(parse({"--specular-ms", "off"}, o, error));
    CHECK_FALSE(o.specularMs);
    REQUIRE(parse({"--specular-ms", "on"}, o, error));
    CHECK(o.specularMs);
    LaunchOptions bad;
    CHECK_FALSE(parse({"--specular-ms", "maybe"}, bad, error));
    CHECK(error.find("--specular-ms") != std::string::npos);
    CHECK_FALSE(parse({"--specular-ms"}, bad, error));
}

TEST_CASE("launch options: --debug-material-module") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK(o.debugMaterialModule == MaterialModule::Exact);
    REQUIRE(parse({"--debug-material-module", "fast"}, o, err));
    CHECK(o.debugMaterialModule == MaterialModule::Fast);
    REQUIRE(parse({"--debug-material-module", "exact-all"}, o, err));
    CHECK(o.debugMaterialModule == MaterialModule::ExactAll);
    REQUIRE(parse({"--debug-material-module", "exact"}, o, err));
    CHECK(o.debugMaterialModule == MaterialModule::Exact);
}

TEST_CASE("rf.15.text: a wrong --debug-material-module value is refused by name") {
    LaunchOptions o;
    std::string err;
    CHECK_FALSE(parse({"--debug-material-module", "other"}, o, err));
    CHECK(err.find("--debug-material-module: expected exact, fast or exact-all") != std::string::npos);
    CHECK(err.find("'other'") != std::string::npos);
}

TEST_CASE("F16-B0 --debug-shader-log parses and implies --no-pipeline-archive") {
    LaunchOptions o;
    std::string err;
    REQUIRE(parse({}, o, err));
    CHECK_FALSE(o.debugShaderLog);
    CHECK_FALSE(o.noPipelineArchive);
    LaunchOptions on;
    REQUIRE(parse({"--debug-shader-log"}, on, err));
    CHECK(on.debugShaderLog);
    CHECK(on.noPipelineArchive);
}

TEST_CASE("F16-B0 --debug-shader-log refuses shader hot reload") {
    std::string err;
    LaunchOptions o;
    const char* withReload[] = {"phosphor", "--debug-shader-log", "--debug-hot-reload", "/tmp/x"};
    CHECK_FALSE(parseLaunchOptions(4, withReload, o, err));
    CHECK(err.find("--debug-shader-log") != std::string::npos);
    LaunchOptions o2;
    const char* withDir[] = {"phosphor", "--debug-shader-log", "--shader-dir", "/tmp/x"};
    CHECK_FALSE(parseLaunchOptions(4, withDir, o2, err));
    LaunchOptions o3;
    const char* alone[] = {"phosphor", "--debug-shader-log"};
    CHECK(parseLaunchOptions(2, alone, o3, err));
}


TEST_CASE("launch options: a settled reference takes native reconstruction, one view, no warm-up") {
    const std::vector<const char*> base{"--lighting", "restir", "--rt", "on", "--upscaler", "native",
                                        "--settled-reference", "64", "--fixed-timestep", "--warmup", "0",
                                        "--frames", "128"};
    LaunchOptions o;
    std::string   error;
    CHECK(parse(base, o, error));
    CHECK_MESSAGE(o.settledReference == 64, error);
    for (const std::vector<const char*>& extra : {std::vector<const char*>{"--temporal-views", "2"},
                                                  {"--warmup", "1"},
                                                  {"--dynamic-resolution"}}) {
        auto args = base;
        args.insert(args.end(), extra.begin(), extra.end());
        CAPTURE(extra.front());
        CHECK_FALSE(parse(args, o, error));
        CHECK(error.starts_with("Settled reference requires"));
    }
    const std::vector<const char*> endless(base.begin(), base.end() - 2);
    CHECK_FALSE(parse(endless, o, error));
    CHECK(error.starts_with("Settled reference requires"));
}

TEST_CASE("launch options: each rule between options keeps its text and its place") {
    // One line per rule, in the order of the rules: a lost rule or another text gives another refusal.  Most lines also
    // break the next rule that can be broken with theirs; the next test has the pairs that are missing here.
    const std::pair<const char*, const char*> rules[] = {
        {"--debug-history-corrupt --debug-metalfx-worker-delay-ms 2",
         "Guide/motion/exposure corruption requires --debug-visibility"},
        {"--capture f --capture-sequence f --debug-metalfx-worker-delay-ms 2",
         "Worker crash control requires isolated temporal upscaling"},
        {"--capture f --capture-sequence f --offscreen", "Choose --capture or --capture-sequence, not both"},
        {"--frame-trace f --offscreen", "--offscreen requires --frames"},
        {"--pipeline-sync --debug-pipeline-delay 2 --frame-trace f",
         "--report, --report-frames and --frame-trace require --frames"},
        {"--pipeline-sync --debug-pipeline-delay 2 --reference-scale 2 --resolution-script 4",
         "--debug-pipeline-delay cannot be combined with --pipeline-sync (a synchronous request must be final when "
         "it returns)"},
        {"--debug-pipeline-delay-scope union --reference-scale 2 --resolution-script 4",
         "--debug-pipeline-delay-scope union needs --debug-pipeline-delay N"},
        {"--reference-scale 2 --settled-reference 16 --resolution-script 4",
         "Supersampled reference requires fixed native reconstruction"},
        {"--settled-reference 16 --temporal-views 1 --render-path forward",
         "Settled reference requires fixed timestep, one view, zero warmup and fixed resolution"},
        {"--geometry-path indexed --temporal-views 1 --render-path forward",
         "--render-path forward cannot be combined with --temporal-views: it needs the visibility path"},
        {"--geometry-path indexed --adaptive-shading --material-binning on",
         "--geometry-path indexed cannot be combined with --adaptive-shading: the visibility path needs "
         "--geometry-path mesh"},
        {"--adaptive-shading --debug-post-curves-corrupt --material-binning on",
         "--material-binning on cannot be combined with --adaptive-shading: it resolves without material bins"},
        {"--tile-resolve --adaptive-shading --debug-post-curves-corrupt",
         "--debug-post-curves-corrupt requires --debug-post-curves"},
        {"--graph-scenario 0 --tile-resolve --adaptive-shading", "Tile and adaptive shading are separate experiments"},
        {"--graph-scenario 0 --debug-adaptive-no-history --temporal-views 1",
         "--debug-adaptive-no-history requires --adaptive-shading"},
        {"--graph-scenario 0 --shadows csm --temporal-views 1",
         "Visibility is unavailable in synthetic graph scenarios"},
        {"--transient-test --clouds on --debug-volume-corrupt units",
         "F10-F12 lighting requires --render-path visibility with generic/binned resolve and a scene"},
        {"--fog-homogeneous --debug-volume-corrupt units",
         "Volume oracle/corruption requires F14 and --debug-lighting N"},
        {"--atmo-freeze-clock --fog-homogeneous", "Homogeneous fog requires --fog on and --volume-oracle"},
        {"--atmosphere on --atmo-freeze-clock --debug-volume-corrupt history --debug-lighting 2",
         "Volume history control requires fog or reconstructed clouds"},
        {"--atmo-freeze-clock --fog-height-fixture 0.5", "--atmo-freeze-clock requires F14"},
        {"--clouds on --debug-volume-corrupt history --debug-lighting 2",
         "Volume history control requires --atmo-freeze-clock and a non-homogeneous-fixture history path"},
        {"--clouds on --debug-volume-corrupt light --debug-lighting 2", "Volume light control requires --fog on"},
        {"--clouds on --debug-volume-corrupt moon --debug-lighting 2", "Volume moon control requires --atmosphere on"},
        {"--clouds on --debug-volume-corrupt stale-fog --debug-lighting 2",
         "Stale fog control requires --fog on with its history and no analytic fixture"},
        {"--fog on --debug-volume-corrupt cloud-edge --debug-lighting 2",
         "Cloud edge control requires reconstructed clouds"},
        {"--fog-height-fixture 0.5 --fog-grid 8x8x8",
         "Height fog fixture requires --fog on and --volume-oracle, without --fog-homogeneous"},
        {"--fog-grid 8x8x8 --capture-linear-signal cloud-transmittance", "Fog controls require --fog on"},
        {"--camera-climb 1", "Camera controls require --frames and F14"},
        {"--frames 1 --clouds on --camera-climb 1", "--camera-climb requires --planet-camera-height"},
        {"--frames 1 --clouds on --camera-aim-sun 3",
         "--camera-aim-sun requires --atmosphere on and excludes --camera-pitch"},
        {"--debug-shader-log --shader-dir f --capture-linear-signal cloud-transmittance",
         "Cloud transmittance capture requires --clouds on and a linear capture"},
        {"--debug-reflection-corrupt history", "Reflection control requires F13 and --debug-lighting N"},
        {"--ao gtao --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1",
         "Reflection history control requires custom denoise and an active signal"},
        {"--debug-shader-log --shader-dir f --cloud-full-rate",
         "--debug-shader-log cannot be combined with shader hot reload (--debug-hot-reload, --shader-dir): the "
         "reloader rebuilds the default library"},
        {"--cloud-full-rate --cloud-march-steps 8", "--cloud-full-rate requires --clouds on"},
        {"--atmosphere on --cloud-march-steps 8 --upscaler temporal", "--cloud-march-steps requires --clouds on"},
        {"--planet-camera-height 100 --shadows csm --upscaler temporal",
         "Physical Float32 lighting HDR requires native reconstruction; standard temporal ABI is RGBA16"},
        {"--atmo-ground-albedo 0.5 --planet-camera-height 100", "Planetary camera control requires F14"},
        {"--atmo-ground-albedo 0.5 --reflection-capture-probe",
         "Atmosphere parameter controls require --atmosphere on"},
        {"--gpu-driven off --ao rtao --temporal-views 1", "RT reflections/AO/probe capture require --rt on"},
        {"--reflection-capture-probe --legacy-environment", "Probe controls require --reflections"},
        {"--legacy-environment --debug-probe-no-parallax",
         "--legacy-environment requires --material-scenario, --reflections off, --ao off and --lighting-denoise off "
         "(a reflection composite would own the declared environment)"},
        {"--lighting-denoise-energy on --debug-probe-no-parallax",
         "--debug-probe-no-parallax requires a captured or cooked probe"},
        {"--lighting brute --temporal-views 1", "RT sun, local visibility and GI require --rt on"},
        {"--reflection-scene ao-temporal-wall", "--reflection-scene requires --bench 6 and exclusive scene fixture"},
        {"--lighting-denoise-energy on --capture-linear-signal ao-filtered",
         "--lighting-denoise-energy on requires --lighting-denoise custom"},
        {"--capture-linear-signal ao-filtered --corpus-rig 30,20",
         "Filtered AO capture requires AO and --lighting-denoise custom"},
        {"--capture-linear-signal specular-filtered --corpus-rig 30,20",
         "Filtered specular capture requires reflections and --lighting-denoise custom"},
        {"--bench 6 --reflection-scene ao-temporal-wall",
         "Physical AO control requires RTAO radius2, fixed native geometry, one view and exclusive AO"},
        {"--capture-linear-signal indirect-diffuse-filtered --corpus-rig 30,20",
         "Filtered indirect capture requires GI and --lighting-denoise custom"},
        {"--capture-linear-signal specular --corpus-rig 30,20", "Specular capture requires --reflections"},
        {"--capture-linear-signal ao --corpus-rig 30,20", "AO capture requires --ao"},
        {"--material-overrides f --corpus-rig 30,20", "--corpus-rig requires --bench 4 and a glTF --scene"},
        {"--transmission-motion --material-overrides f",
         "--material-overrides requires --bench 4 (or --bench 2 with a chess --material-scenario) and a glTF --scene "
         "(the overrides name its materials)"},
        {"--transmission-motion --material-toggle-every 3",
         "--transmission-motion requires a transmission --material-scenario"},
        {"--material-toggle-every 3 --lighting-scene cornell",
         "--material-toggle-every requires a specular grid --material-scenario"},
        {"--material-scenario aniso-bent-env", "--material-scenario requires --bench 2 and exclusive scene fixture"},
        {"--bench 2 --material-scenario aniso-bent-env",
         "--material-scenario with --reflections off requires --lighting-denoise custom (lit resolve)"},
        {"--switch-sequence 1 --lighting-scene cornell", "--lighting-scene requires --bench 6"},
        {"--switch-sequence 1 --capture-linear-accumulate 1",
         "--switch-sequence requires --switch-every and its first bench equal to --bench"},
        {"--capture-linear f --capture-linear-sequence f", "Choose single linear capture or linear sequence"},
        {"--capture-linear-sequence f --capture-linear-accumulate 1",
         "--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1 (the averaged "
         "frames end at the capture frame)"},
        {"--gi-grid 4x4x4 --capture-linear-sequence f",
         "Linear capture requires --render-path visibility and --frames"},
        {"--gi-grid 4x4x4 --debug-transmittance-map off", "GI volume controls require --gi"},
        {"--debug-transmittance-map off --debug-receiver-own off",
         "--debug-transmittance-map off requires --shadows csm"},
        {"--debug-receiver-own off --debug-csm-plane off", "--debug-receiver-own off requires --shadows csm"},
        {"--debug-transmittance-inject --debug-csm-plane off", "--debug-csm-plane off requires --shadows csm"},
        {"--debug-gi-no-visibility --debug-transmittance-inject",
         "--debug-transmittance-dedup off / --debug-transmittance-inject require --rt on"},
        {"--debug-gi-no-visibility --debug-gi-corrupt cache",
         "--debug-gi-no-visibility requires GI, --debug-lighting N>0 and no GI state corruption"},
        {"--capture-linear-signal indirect-diffuse --debug-gi-corrupt cache",
         "GI corruption requires --debug-lighting and an applicable GI mode"},
        {"--capture-linear-signal indirect-diffuse --export-reference f", "Indirect linear signal requires --gi"},
        {"--capture-linear-signal direct --export-reference f", "Direct linear signal requires --lighting"},
        {"--capture-linear-signal shadow --export-reference f", "Shadow linear signal requires --shadows csm|rt"},
        {"--capture-linear-signal shadow-position --export-reference f",
         "Receiver guide capture requires a lighting producer"},
        {"--frames 1 --warmup 0 --capture-linear f --capture-linear-frame 7 --temporal-views 1",
         "Capture/export frame is outside the requested run"},
        {"--contact-shadows on --export-reference f", "Reference export requires --frames"},
        {"--rt on --clouds on --debug-rt 2 --debug-rt-deform --debug-view rt",
         "F9 diagnostic deformation does not publish raster bounds for lighting"},
        {"--debug-lighting-corrupt overflow", "Finite-overflow control requires --lighting"},
        {"--debug-lighting-corrupt caster", "Caster negative control requires --shadows csm"},
        {"--debug-lighting-corrupt pdf", "PDF/light negative controls require --lighting restir"},
        {"--contact-shadows on --gi-rays 7", "Contact shadows require an enabled shadow signal"},
        {"--gi-rays 7 --debug-lighting-corrupt bias",
         "Lighting preset exceeds bounded map/candidate/spatial/ray limits"},
        {"--rt on --gi ddgi --temporal-views 1",
         "GI requires --lighting clustered, brute or restir for emissive direct transport"},
        {"--rt on --lighting brute --gi restir --lighting-preset reduced --temporal-views 1",
         "ReSTIR GI requires the full T2 preset; select DDGI on the reduced path"},
        {"--debug-lighting 2 --debug-lighting-corrupt bias",
         "Lighting corruption requires an enabled lighting path and --debug-lighting N"},
        {"--debug-lighting 2 --debug-transmission-both-branches", "--debug-lighting requires F10-F12 lighting"},
        {"--debug-transmission-both-branches --debug-lobe-guide-dump f",
         "--debug-transmission-both-branches requires --debug-lighting, --reflections rt and a transmission "
         "--material-scenario"},
        {"--debug-lobe-guide-dump f --debug-view rt",
         "--debug-lobe-guide-corrupt / --debug-lobe-guide-no-rog / --debug-lobe-guide-delay / "
         "--debug-lobe-guide-dump require --debug-lobe-guide N"},
        {"--debug-lobe-guide 2 --debug-view rt",
         "--debug-lobe-guide requires --render-path visibility, --geometry-path mesh and a lighting path with "
         "direct-lighting passes (--lighting not legacy, or GI, reflections, AO, denoise or fog)"},
        {"--rt-proxy-manifest f", "RT settings / --debug-view rt require --rt on"},
        {"--transient-test --rt on --rt-proxy-manifest f", "--rt-proxy-manifest requires --rt-proxy manifest"},
        {"--scene-burst-motion --scene-static-touch", "--scene-static-touch needs --scene-static-hierarchy"},
        {"--scene-burst-count 2 --scene-burst-motion", "--scene-burst-motion needs --scene-burst N >= 1"},
        {"--transient-test --scene-burst-count 2 --rt on", "--scene-burst-count > 1 needs --scene-burst-every E >= 1"},
        {"--transient-test --rt on --debug-rt-proxy-transition mask",
         "--debug-rt-proxy-transition requires --rt-proxy manifest and --debug-rt N > 0, without "
         "switch/deform/corrupt"},
        {"--frames 1 --warmup 0 --rt on --rt-proxy manifest --debug-rt 2 --debug-rt-proxy-transition mask",
         "--debug-rt-proxy-transition needs at least 24 total frames including warmup"},
        {"--transient-test --rt on --debug-rt-deform",
         "--debug-rt-deform requires --debug-rt N with N > 0, --debug-view rt and --rt-proxy off"},
        {"--transient-test --rt on --debug-rt-corrupt transform",
         "--debug-rt-corrupt requires --debug-rt N with N > 0"},
        {"--transient-test --gpu-driven off --rt on --temporal-views 1",
         "--rt on is unavailable with --graph-scenario, --memory-stress or --transient-test"},
        {"--gpu-driven off --hiz-path sampler --force-family apple9 --temporal-views 1",
         "--geometry-path mesh needs --gpu-driven on (meshlet candidates come from the GPU instance cull)"},
        {"--hiz-path sampler --force-family apple9 --debug-view meshlets",
         "--hiz-path sampler needs Apple10 sampler min reduction: refused with --force-family apple9"},
        {"--debug-view meshlets --transmission rt",
         "--debug-meshlets / --debug-meshlets-corrupt / --debug-view need --geometry-path mesh"},
        {"--transmission rt --debug-transmission-route off", "--transmission rt requires --rt on"},
        {"--rt on --transmission probes --debug-transmission-route off",
         "--transmission probes is refused with --rt on (the RT transport serves: use rt or auto)"},
        {"--transparency off --transmission raster", "--transmission raster is refused with --transparency off"},
        {"--transmission raster --oit-debug rows", "--transmission raster requires --render-path visibility"},
        {"--oit-debug rows --debug-transmission-route off",
         "--debug-transmission-route off requires --transmission raster"},
        {"--transparency off --oit-debug rows", "--oit-debug is refused with --transparency off"},
        {"--oit-debug rows --debug-oit-order reversed", "--oit-debug requires --render-path visibility"},
        {"--debug-oit-order reversed --debug-oit-skew 1",
         "--debug-oit-order requires a --material-scenario of the transparency bench"},
        {"--transparency off --debug-oit-skew 1", "--debug-oit-skew is refused with --transparency off"},
        {"--debug-oit-skew 1 --debug-oit-burst", "--debug-oit-skew requires --render-path visibility"},
        {"--transparency off --debug-oit-burst", "--debug-oit-burst is refused with --transparency off"},
        {"--debug-oit-burst --debug-transparency-indexed", "--debug-oit-burst requires --render-path visibility"},
        {"--debug-imageblock 16", "--debug-imageblock requires --render-path visibility"},
        {"--temporal-views 2 --debug-imageblock 16 --debug-transparency-corrupt lag",
         "--debug-imageblock requires --frames"},
        {"--transparency off --debug-transparency-indexed",
         "--debug-transparency-indexed is refused with --transparency off"},
        {"--debug-transparency-corrupt unsorted --debug-transparency-indexed",
         "--debug-transparency-indexed requires --render-path visibility"},
        {"--transparency off --debug-transparency-corrupt unsorted",
         "--debug-transparency-corrupt is refused with --transparency off"},
        {"--debug-transparency-corrupt visibility", "--debug-transparency-corrupt requires --render-path visibility"},
        {"--temporal-views 1 --debug-transparency-corrupt visibility",
         "--debug-transparency-corrupt visibility requires --shadows rt|csm"},
        {"--temporal-views 1 --debug-transparency-corrupt gi-normal",
         "--debug-transparency-corrupt gi-normal requires --gi"},
        {"--temporal-views 1 --debug-transparency-corrupt fog-opaque-depth",
         "--debug-transparency-corrupt fog-opaque-depth requires --fog on"},
        {"--temporal-views 1 --debug-transparency-corrupt caster-opaque",
         "--debug-transparency-corrupt caster-opaque requires --shadows rt|csm"},
        {"--temporal-views 1 --debug-transparency-corrupt tlas-opaque",
         "--debug-transparency-corrupt tlas-opaque requires --rt on"},
        {"--temporal-views 2 --debug-transparency-corrupt lag --debug-opaque-depth-corrupt meshlet-depth",
         "--debug-transparency-corrupt lag requires --temporal-views 1 (one lag target serves one view)"},
        {"--debug-transparency-corrupt lag-no-reset --temporal-views 2",
         "--debug-transparency-corrupt lag-no-reset requires --temporal-views 1 (one lag target serves one view)"},
        {"--temporal-views 1 --debug-transparency-corrupt reactive-off",
         "--debug-transparency-corrupt reactive-off requires --upscaler temporal"},
        {"--temporal-views 1 --debug-transparency-corrupt reactive-limit-1",
         "--debug-transparency-corrupt reactive-limit-1 requires --upscaler temporal"},
        {"--clouds on --debug-transparency-corrupt footprint-lit --debug-opaque-depth-corrupt meshlet-depth",
         "--debug-transparency-corrupt footprint-lit requires legacy lighting (no shadows, GI, reflections, AO, "
         "lighting denoiser, atmosphere, fog or clouds; --lighting legacy)"},
        {"--temporal-views 1 --debug-transparency-corrupt stack-raster",
         "--debug-transparency-corrupt stack-raster requires a lighting receiver (shadows, GI, reflections, AO, the "
         "lighting denoiser, atmosphere, fog, clouds or --lighting other than legacy)"},
        {"--transparency off --debug-opaque-pyramid", "--debug-opaque-pyramid is refused with --transparency off"},
        {"--debug-opaque-pyramid --debug-opaque-depth 2", "--debug-opaque-pyramid requires --render-path visibility"},
        {"--transparency off --debug-opaque-pyramid-corrupt box --debug-opaque-depth-corrupt meshlet-depth",
         "--debug-opaque-pyramid-corrupt is refused with --transparency off"},
        {"--transparency off --debug-opaque-depth 2", "--debug-opaque-depth is refused with --transparency off"},
        {"--debug-opaque-depth 2 --particles off --particle-capacity 64",
         "--debug-opaque-depth requires --render-path visibility"},
        {"--debug-opaque-depth-corrupt meshlet-depth --particles off --particle-capacity 64",
         "--debug-opaque-depth-corrupt requires --debug-opaque-depth N"},
        {"--particles off --particle-capacity 64 --particle-sort on",
         "--particle-capacity is refused with --particles off"},
        {"--particles off --particle-sort on --debug-particles-corrupt order",
         "--particle-sort is refused with --particles off"},
        {"--particles off --debug-particles 2", "--debug-particles is refused with --particles off"},
        {"--transparency off --debug-particles 2",
         "--debug-particles is refused with --transparency off (no particles exist then)"},
        {"--debug-particles 2 --decals off --debug-decals 2",
         "--debug-particles requires --frames and --fixed-timestep"},
        {"--debug-particles-corrupt order --debug-particles-dump f",
         "--debug-particles-corrupt order|seed|drop requires --debug-particles N"},
        {"--transparency off --particles off --debug-particles-corrupt skip-group",
         "--debug-particles-corrupt skip-group|reseed is refused with --particles off"},
        {"--transparency off --debug-particles-corrupt skip-group --debug-particles-dump f",
         "--debug-particles-corrupt skip-group|reseed is refused with --transparency off"},
        {"--debug-particles-dump f --decals off --debug-decals 2",
         "--debug-particles-dump requires --debug-particles N"},
        {"--decals off --debug-decals 2 --debug-decals-corrupt mask", "--debug-decals is refused with --decals off"},
        {"--decals off --debug-decals-corrupt mask", "--debug-decals-corrupt is refused with --decals off"},
        {"--debug-decals-corrupt mask --capture-linear-level 2",
         "--debug-decals-corrupt mask requires --debug-decals N"},
        {"--capture-linear-signal opaque --capture-linear-level 2",
         "--capture-linear-level requires --capture-linear-signal opaque-pyramid"},
        {"--capture-linear-signal opaque --transparency off",
         "--capture-linear-signal opaque requires --render-path visibility"},
        {"--capture-linear-signal opaque --temporal-views 1 --transparency off",
         "--capture-linear-signal opaque is refused with --transparency off"},
        {"--debug-gpu-scene-corrupt delta --capture-linear-signal guide-albedo",
         "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, "
         "--ao, --lighting-denoise or --fog)"},
        {"--export-fog f", "--export-fog requires --fog on"},
        {"--fog on --export-fog f", "--export-fog requires --frames"},
        {"--memory-stress 2 --capture f --debug-gpu-scene-corrupt delta",
         "--debug-gpu-scene-corrupt requires --debug-gpu-scene N"},
        {"--debug-meshlets-corrupt id --temporal-views 1", "--debug-meshlets-corrupt requires --debug-meshlets N"},
        {"--transient-test --report a --report-frames b --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write a"},
        {"--transient-test --report-frames b --frame-trace c --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write b"},
        {"--transient-test --frame-trace c --capture d --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write c"},
        {"--transient-test --capture d --capture-linear f --render-path visibility --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write d"},
        {"--transient-test --capture-sequence e --capture-linear f --render-path visibility --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write e"},
        {"--transient-test --capture-linear f --export-reference h --render-path visibility --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write f"},
        {"--transient-test --capture-linear-sequence g --export-reference h --render-path visibility --frames 30",
         "--memory-stress and --transient-test exit before the first frame and cannot write g"},
        {"--memory-stress 2 --export-reference h --dump-graph i --frames 200",
         "--memory-stress and --transient-test exit before the first frame and cannot write h"},
        {"--memory-stress 2 --dump-graph i --export-class-manifest j",
         "--memory-stress and --transient-test exit before the first frame and cannot write i"},
        {"--memory-stress 2 --export-class-manifest j --harvest-pipelines k",
         "--memory-stress and --transient-test exit before the first frame and cannot write j"},
        {"--memory-stress 2 --harvest-pipelines k --debug-particles-dump l --debug-particles 2 --frames 30 "
         "--fixed-timestep",
         "--memory-stress and --transient-test exit before the first frame and cannot write k"},
        {"--memory-stress 2 --debug-particles-dump l --debug-particles 2 --frames 30 --fixed-timestep",
         "--memory-stress and --transient-test exit before the first frame and cannot write l"},
        {"--frames 1 --report-frames f --no-gpu-timing",
         "--report-frames cannot be combined with --no-gpu-timing: it is the GPU time of every pass"},
        {"--post-reference lens:4 --fixed-timestep --warmup 0 --frames 8 --settled-reference 16",
         "--post-reference cannot be combined with --settled-reference"},
        {"--dof on --render-path forward",
         "--render-path forward cannot be combined with --post: it needs the visibility path"},
    };
    for (const auto& [line, refusal] : rules) {
        CAPTURE(line);
        LaunchOptions o;
        std::string   error;
        CHECK_FALSE(parseLine(line, o, error));
        CHECK(error == refusal);
    }
}

TEST_CASE("launch options: a lost operand or two exchanged rules change an answer") {
    // The answer of a line changes if one operand of a rule is lost or if a rule and the next one change places.  The
    // other tests do not show these cases.  The second text starts the refusal; it is empty where the line is accepted.
    const std::pair<const char*, const char*> lines[] = {
        {"--metalfx-mode isolated --debug-metalfx-worker-delay-ms 2", "Worker crash control requires"},
        {"--frames 1 --warmup 0 --settled-reference 16", "Settled reference requires"},
        {"--material-binning on", ""},
        {"--debug-oit-burst --debug-imageblock 16", "--debug-oit-burst requires"},
        {"--render-path visibility --transparency off --debug-imageblock 16 --debug-transparency-indexed",
         "--debug-imageblock requires --frames"},
        {"--transparency off --debug-opaque-pyramid --debug-opaque-pyramid-corrupt box", "--debug-opaque-pyramid is"},
        {"--transparency off --debug-opaque-pyramid-corrupt box --debug-opaque-depth 2",
         "--debug-opaque-pyramid-corrupt"},
        {"--particles off --particle-sort on --debug-particles 2", "--particle-sort is refused"},
        {"--particles off --debug-particles 2 --debug-particles-corrupt skip-group",
         "--debug-particles is refused with --particles"},
        {"--debug-decals 2 --debug-decals-corrupt mask", ""},
        {"--clouds on --tile-resolve", "F10-F12 lighting requires"},
        {"--volume-oracle f", "Volume oracle/corruption"},
        {"--debug-volume-corrupt moon --debug-lighting 2", "Volume oracle/corruption"},
        {"--fog-homogeneous --clouds on --cloud-full-rate --debug-volume-corrupt history --debug-lighting 2",
         "Homogeneous fog requires"},
        {"--clouds on --fog-homogeneous --volume-oracle f --debug-lighting 2", "Homogeneous fog requires"},
        {"--fog on --fog-homogeneous --volume-oracle f --debug-volume-corrupt stale-fog --debug-lighting 2",
         "Stale fog control requires"},
        {"--fog on --fog-height-fixture 0.5 --debug-volume-corrupt stale-fog --debug-lighting 2",
         "Stale fog control requires"},
        {"--debug-volume-corrupt cloud-edge --debug-lighting 2 --fog on --fog-height-fixture 0.5",
         "Cloud edge control requires"},
        {"--clouds on --fog-height-fixture 0.5 --volume-oracle f --debug-lighting 2", "Height fog fixture requires"},
        {"--fog-grid 8x8x8 --camera-climb 1", "Fog controls require --fog"},
        {"--fog-height-falloff 0.5", "Fog controls require --fog"},
        {"--fog-far 100", "Fog controls require --fog"},
        {"--fog-history off", "Fog controls require --fog"},
        {"--fog-local-samples 4", "Fog controls require --fog"},
        {"--camera-yaw-rate 5", "Camera controls require"},
        {"--frames 1 --camera-aim-sun 3", "Camera controls require"},
        {"--frames 1 --camera-aim-sun 3 --clouds on --capture-linear-signal cloud-transmittance",
         "--camera-aim-sun requires"},
        {"--debug-reflection-corrupt history --capture-linear-signal cloud-transmittance",
         "Cloud transmittance capture"},
        {"--lighting-denoise custom --debug-reflection-corrupt history --temporal-views 1",
         "Reflection control requires"},
        {"--reflections ssr --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1",
         "Reflection history control"},
        {"--lighting-denoise custom --gi ddgi --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1",
         "RT sun, local visibility"},
        {"--debug-reflection-corrupt history --debug-lighting 2", "Reflection control requires"},
        {"--ao gtao --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1 --debug-shader-log "
         "--shader-dir f",
         "Reflection history control"},
        {"--ao gtao --lighting-denoise custom --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1",
         ""},
        {"--lighting-denoise custom --lighting brute --debug-reflection-corrupt history --debug-lighting 2 "
         "--temporal-views 1",
         "RT sun, local visibility"},
        {"--atmo-mie-g 0.5 --ao rtao --temporal-views 1", "Atmosphere parameter controls"},
        {"--ao rtao --temporal-views 1 --reflection-probe f", "RT reflections/AO/probe"},
        {"--reflections ssr --material-scenario activation-toggle --legacy-environment --temporal-views 1",
         "--legacy-environment requires"},
        {"--lighting-denoise custom --material-scenario activation-toggle --legacy-environment --temporal-views 1",
         "--legacy-environment requires"},
        {"--ao gtao --material-scenario activation-toggle --legacy-environment --temporal-views 1",
         "--legacy-environment requires"},
        {"--debug-probe-no-parallax --shadows rt --render-path visibility", "--debug-probe-no-parallax"},
        {"--gi ddgi --temporal-views 1 --reflection-scene ao-temporal-wall", "RT sun, local visibility"},
        {"--bench 6 --reflection-scene ao-temporal-wall --lighting-scene cornell", "--reflection-scene requires"},
        {"--bench 6 --reflection-scene ao-temporal-wall --capture-linear-signal specular-filtered",
         "Filtered specular capture"},
        {"--reflections ssr --capture-linear-signal specular-filtered --temporal-views 1", "Filtered specular capture"},
        {"--bench 6 --reflection-scene ao-temporal-wall --capture-linear-signal indirect-diffuse-filtered",
         "Physical AO control requires"},
        {"--bench 6 --ao-radius 2 --reflection-scene ao-temporal-wall", "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --gi ddgi --reflection-scene ao-temporal-wall --drs-budget 14",
         "Physical AO control requires"},
        {"--bench 6 --rt on --reflections rt --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall "
         "--drs-budget 14",
         "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall --render-scale 0.5",
         "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall --dynamic-resolution",
         "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall --resolution-script 4",
         "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall --temporal-views 2",
         "Physical AO control requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --reflection-scene ao-temporal-wall --reference-scale 2",
         "Physical AO control requires"},
        {"--lighting-denoise custom --capture-linear-signal indirect-diffuse-filtered --temporal-views 1",
         "Filtered indirect capture"},
        {"--corpus-rig 30,20 --scene f.gltf", "--corpus-rig requires --bench"},
        {"--material-scenario chess-backlight --material-overrides f --scene f.gltf", "--material-overrides requires"},
        {"--bench 2 --material-scenario chess-shadow --material-overrides f --scene f.gltf", ""},
        {"--material-scenario chess-shadow --material-toggle-every 3", "--material-toggle-every"},
        {"--bench 2 --material-scenario activation-toggle --lighting-scene cornell", "--material-scenario requires"},
        {"--switch-sequence 1 --capture-linear f --capture-linear-sequence f", "--switch-sequence requires"},
        {"--capture-linear f --capture-linear-sequence f --capture-linear-accumulate 8",
         "Choose single linear capture"},
        {"--capture-linear-sequence f --temporal-views 1", "Linear capture requires"},
        {"--debug-lighting 2 --debug-gi-no-visibility", "--debug-gi-no-visibility"},
        {"--rt on --gi ddgi --debug-gi-corrupt cache --temporal-views 1", "GI corruption requires"},
        {"--debug-lighting 2 --debug-gi-corrupt cache", "GI corruption requires"},
        {"--capture-linear-signal shadow-position --warmup 0 --export-reference f", "Receiver guide capture"},
        {"--warmup 0 --export-reference f", "Capture/export frame is"},
        {"--warmup 0 --rt on --rt-proxy manifest --debug-rt 2 --debug-rt-proxy-transition mask", ""},
        {"--clouds on --export-reference f --debug-rt-deform", "Reference export requires"},
        {"--clouds on --debug-lighting-corrupt overflow --debug-rt-deform", "F9 diagnostic deformation"},
        {"--contact-shadows on --debug-lighting-corrupt pdf", "PDF/light negative controls"},
        {"--debug-lighting-corrupt light", "PDF/light negative controls"},
        {"--shadows csm --contact-shadows on --temporal-views 1", ""},
        {"--gi-rays 7 --rt on --gi ddgi --temporal-views 1", "Lighting preset exceeds"},
        {"--rt on --gi restir --force-family apple9 --render-path visibility", "GI requires --lighting"},
        {"--force-family apple9 --rt on --lighting brute --gi restir --clouds on --debug-lighting-corrupt bias",
         "ReSTIR GI requires the"},
        {"--clouds on --debug-lighting-corrupt bias", "Lighting corruption requires"},
        {"--bench 2 --reflections ssr --material-scenario transmission-attenuation --debug-lighting 2 "
         "--debug-transmission-both-branches --temporal-views 1",
         "--debug-transmission-both-branches"},
        {"--scene-burst-count 2 --debug-rt-proxy-transition mask --rt on", "--scene-burst-count > 1"},
        {"--rt on --rt-proxy manifest --debug-rt 2 --debug-rt-proxy-transition mask --debug-rt-deform",
         "--debug-rt-proxy-transition requires"},
        {"--debug-rt-deform --rt on --debug-rt-corrupt blas", "--debug-rt-deform requires"},
        {"--capture-linear-signal guide-albedo --oit-debug rows", "--oit-debug requires --render-path"},
        {"--debug-meshlets-corrupt id --post --capture f --transient-test", "--debug-meshlets-corrupt"},
        {"--transient-test --frames 3 --report-frames b --no-gpu-timing",
         "--memory-stress and --transient-test exit before the first frame and cannot write b"},
        {"--debug-exposure-corrupt", "Guide/motion/exposure corruption"},
        {"--debug-guide-corrupt", "Guide/motion/exposure corruption"},
        {"--upscaler temporal --reference-scale 2", "Supersampled reference"},
        {"--debug-post-curves --debug-post-curves-corrupt --adaptive-shading --debug-adaptive-no-history", ""},
        {"--camera-climb 1 --frames 1 --clouds on --camera-aim-sun 3", "--camera-climb requires"},
        {"--lighting-denoise custom --debug-reflection-corrupt history --debug-lighting 2 --temporal-views 1",
         "Reflection history control"},
        {"--atmo-ozone-scale 2", "Atmosphere parameter controls"},
        {"--lighting-denoise-energy on --reflection-scene ao-temporal-wall", "--reflection-scene requires"},
        {"--bench 6 --rt on --ao rtao --ao-radius 2 --lighting brute --reflection-scene ao-temporal-wall --drs-budget 14",
         "Physical AO control requires"},
        {"--gi-probe-anchor 1,2,3", "GI volume controls require"},
        {"--gi-spacing 2", "GI volume controls require"},
        {"--rt on --gi ddgi --debug-lighting 2 --debug-gi-corrupt cache --temporal-views 1", "GI requires --lighting"},
        {"--rt on --rt-proxy-manifest f --scene-static-touch", "--rt-proxy-manifest requires"},
        {"--capture-linear-signal guide-albedo --export-fog f", "Guide capture requires"},
        {"--export-fog f --fog on --debug-gpu-scene-corrupt delta", "--export-fog requires --frames"},
        {"--debug-gpu-scene-corrupt delta --debug-meshlets-corrupt id --post", "--debug-gpu-scene-corrupt"},
        {"--bench 6 --rt on --ao rtao --ao-radius 3 --reflection-scene ao-temporal-wall --render-path visibility",
         "Physical AO control requires"},
        {"--frames 1 --clouds on --camera-climb -5", "--camera-climb requires"},
        {"--reflection-probe f", "Probe controls require"},
        {"--particles off --transparency off --debug-particles 2", "--debug-particles is refused with --particles"},
        {"--render-path forward --tile-resolve --adaptive-shading",
         "--render-path forward cannot be combined with --tile-resolve"},
        {"--render-path forward --tile-resolve --debug-visibility",
         "--render-path forward cannot be combined with --tile-resolve"},
        {"--render-path forward --debug-visibility --post",
         "--render-path forward cannot be combined with --debug-visibility"},
        {"--frames 1 --warmup 4294967295 --capture-linear f --render-path visibility", ""},
    };
    for (const auto& [line, refusal] : lines) {
        CAPTURE(line);
        LaunchOptions options;
        std::string   error;
        CHECK(parseLine(line, options, error) == !*refusal);
        CHECK(error.starts_with(refusal));
    }
}

TEST_CASE("launch options: two captures are refused before --offscreen in every order") {
    const std::vector<const char*> options[]{{"--capture", "a.png"}, {"--capture-sequence", "out"}, {"--offscreen"}};
    int order[]{0, 1, 2};
    int orders = 0;
    do {
        std::vector<const char*> args;
        for (const int i : order) args.insert(args.end(), options[i].begin(), options[i].end());
        LaunchOptions o;
        std::string   error;
        CHECK_FALSE(parse(args, o, error));
        CHECK(error == "Choose --capture or --capture-sequence, not both");
        ++orders;
    } while (std::next_permutation(std::begin(order), std::end(order)));
    CHECK(orders == 6);
}

TEST_CASE("launch options: the limits of the lighting preset are accepted and the next values refused") {
    const char* const limits[][3] = {{"--shadow-map-size", "128", "64"},       {"--shadow-map-size", "8192", "16384"},
                                     {"--shadow-map-size", "1024", "1000"},    {"--lighting-candidates", "1", "0"},
                                     {"--lighting-candidates", "8", "9"},      {"--lighting-spatial-samples", "4", "5"},
                                     {"--gi-rays", "8", "7"},                  {"--gi-rays", "512", "513"}};
    for (const auto& [option, limit, beyond] : limits) {
        CAPTURE(option);
        CAPTURE(limit);
        LaunchOptions o;
        std::string   error;
        CHECK(parse({option, limit}, o, error));
        CHECK_FALSE(parse({option, beyond}, o, error));
        CHECK(error == "Lighting preset exceeds bounded map/candidate/spatial/ray limits");
    }
}

TEST_CASE("launch options: a refusal keeps the implications that come before its rule") {
    LaunchOptions o;
    std::string   error;
    CHECK_FALSE(parse(
        {"--debug-shader-log", "--gpu-capture-over", "5", "--debug-visibility", "--render-path", "forward"}, o, error));
    CHECK(o.noPipelineArchive);
    CHECK(o.gpuCapture);
    CHECK_FALSE(o.visibility);
    CHECK_FALSE(parse({"--tile-resolve", "--adaptive-shading"}, o, error));
    CHECK(o.visibility);
    CHECK(o.geometryPath == GeometryPath::Indexed);
}

TEST_CASE("launch options: an accepted line leaves the error text alone") {
    LaunchOptions o;
    std::string   error = "kept";
    CHECK(parse({"--fog", "on"}, o, error));
    CHECK(error == "kept");
}
