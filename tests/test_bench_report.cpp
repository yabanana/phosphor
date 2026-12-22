// F5 (schema 5): the one-line summary.  The JSON checks of the report live in
// test_launch_options.cpp next to the JSON syntax checker they share.
#include "diagnostics/bench_report.h"

#include <doctest/doctest.h>
#include <json.hpp>
#include <limits>

#include <string>

using namespace phosphor;

TEST_CASE("bench report line: scene part is appended only when present") {
    BenchReport r;
    r.bench     = "1M Instances (dynamic)";
    r.gpuTiming = true;
    const std::string plain = formatReportLine(r);
    CHECK(plain.find("scene") == std::string::npos);

    r.scene.present          = true;
    r.scene.mode             = "on";
    r.scene.instances        = 1000000;
    r.scene.buckets          = 24;
    r.scene.visible.mean     = 350000.0f;
    r.scene.uploadBytes.mean = 4096.0f;
    r.scene.cpuCommands.mean = 3.0f;
    const std::string line = formatReportLine(r);
    // The existing line (what tools parse) is an unchanged prefix.
    CHECK(line.compare(0, plain.size(), plain) == 0);
    CHECK(line.substr(plain.size()) ==
          " | scene on 1000000 inst 24 buckets visible 350000 upload 4096 B cpu-cmds 3");
}

TEST_CASE("bench report: finite values keep their text") {
    BenchReport r;
    r.fps = 59.94f;
    r.frameMs = {16.684f, 0.1f, 16.5f, 33.0f, 40.0f, 20.25f};
    r.rendering.present = true;
    r.rendering.exposure = 0.1f;
    r.rendering.headroom = 2.5f;
    r.rendering.potentialHeadroom = 16.0f;
    r.rendering.mipBias = -1.0f;
    r.rt.present = true;
    r.rt.blasBuildMs = 2.5f;
    r.rt.proxyShadowErrorPct = 0.1f;
    r.rt.proxyPrimaryErrorPct = 0.0625f;
    r.rt.proxyDt95 = 1234.5f;
    r.rt.proxyAcnePct = 1e-7f;
    CHECK(reportToJson(r) == R"({
  "schema_version": 13,
  "bench": "",
  "device": "",
  "width": 0,
  "height": 0,
  "vsync": true,
  "ui": true,
  "frames": 0,
  "fps": 59.94,
  "gpu_allocations": 0,
  "cpu_heap_blocks_delta": 0,
  "cpu_heap_bytes_delta": 0,
  "frame_ms": {"mean": 16.6840, "min": 0.1000, "p50": 16.5000, "p95": 20.2500, "p99": 33.0000, "max": 40.0000},
  "cpu_ms": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000},
  "gpu_ms": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000},
  "wait_ms": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000},
  "gpu_timing": false,
  "gpu_timing_unfused": false,
  "memory": {"categories": {"Geometry": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "Textures": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "Upload": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "Transient": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "RenderTargets": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "Scene": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "RayTracing": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}, "Other": {"bytes_last": 0, "count_last": 0, "bytes_max": 0}}},
  "rendering": {"offscreen": false, "path": "", "asset": "", "material_binning_requested": false, "post": false, "specular_ms": false, "upscaler_effective": "", "tonemap": "", "input_width_last": 0, "input_height_last": 0, "views": 1, "frames_in_flight": 3, "gpu_failures": 0, "auto_exposure": false, "exposure_last": 0.100000, "edr": false, "display_headroom_last": 2.500000, "display_potential_headroom": 16.000000, "temporal_frames_total": 0, "native_frames_total": 0, "history_resets_total": 0, "binned_frames_total": 0, "generic_frames_total": 0, "feature_binned_frames_total": 0, "class_bins": 0, "class_overflow": 0, "guide_checks": 0, "shaded_pixels_last": 0, "reused_pixels_last": 0, "device_allocated_bytes_last": 0, "engine_resource_bytes_last": 0, "worker_device_allocated_bytes_last": 0, "worker_physical_footprint_last": 0, "worker_shared_bridge_bytes_last": 0, "parent_physical_footprint_last": 0, "workers_spawned_total": 0, "workers_reaped_at_report": 0, "workers_peak_live": 0, "worker_failures": 0, "gpu_time_scope": "graphics_submission_span", "command_buffer_rebuilds_total": 0, "command_buffer_rebuilds_measured": 0, "mip_bias_last": -1.000000, "guide_failures": 0},
  "rt": {"enabled": false, "proxy_mode": "", "probe": "", "alpha_strategy": "", "effective_family": "", "blas_count": 0, "compacted_count": 0, "instances": 0, "capacity": 0, "checks": 0, "check_failures": 0, "blas_bytes": 0, "uncompacted_bytes": 0, "blas_scratch_bytes": 0, "tlas_bytes": 0, "tlas_scratch_bytes": 0, "full_triangles": 0, "proxy_triangles": 0, "tlas_builds": 0, "tlas_refits": 0, "blas_builds": 0, "blas_refits": 0, "compactions": 0, "proxy_meshes": 0, "probe_rays": 0, "visibility_compared": 0, "visibility_mismatches": 0, "alpha_tests": 0, "opaque_alpha_tests": 0, "blas_build_ms": 2.500000, "proxy_shadow_error_pct": 0.100000, "proxy_primary_error_pct": 0.062500, "proxy_dt95_cm": 1234.500000, "proxy_acne_pct": 0.000000, "tlas_update_ms": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000}, "probe_ms": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000}, "probe_ns_per_ray": {"mean": 0.0000, "min": 0.0000, "p50": 0.0000, "p95": 0.0000, "p99": 0.0000, "max": 0.0000}}
}
)");
}

TEST_CASE("F9 bench report emits all typed RT evidence only when present") {
    BenchReport report;
    auto document = nlohmann::json::parse(reportToJson(report));
    CHECK(document.at("schema_version") == BENCH_REPORT_SCHEMA_VERSION);
    CHECK_FALSE(document.contains("rt"));
    auto& rt = report.rt;
    rt.present = true;
    rt.enabled = true;
    rt.proxyMode = "manifest";
    rt.probe = "shadow";
    rt.alphaStrategy = "generic \"A\"\n";
    rt.effectiveFamily = "apple9";
    rt.blasCount = 103;
    rt.compactedCount = 102;
    rt.instances = 100000;
    rt.capacity = 131072;
    rt.checks = 20;
    rt.checkFailures = 2;
    rt.blasBytes = 1ull << 34;
    rt.uncompactedBytes = 1ull << 35;
    rt.blasScratchBytes = 1ull << 33;
    rt.tlasBytes = 8192;
    rt.tlasScratchBytes = 4096;
    rt.fullTriangles = 262267;
    rt.proxyTriangles = 150000;
    rt.tlasBuilds = 3;
    rt.tlasRefits = 97;
    rt.blasBuilds = (1ull << 54) + 11;
    rt.blasRefits = 27;
    rt.compactions = 102;
    rt.proxyMeshes = 80;
    rt.probeRays = (1ull << 54) + 9; // retain exact integers beyond double precision
    rt.visibilityCompared = 2000000;
    rt.visibilityMismatches = 7;
    rt.alphaTests = 30000;
    rt.opaqueAlphaTests = 0;
    rt.blasBuildMs = 2.5;
    rt.proxyShadowErrorPct = 0.125;
    rt.proxyPrimaryErrorPct = 0.0625;
    rt.proxyDt95 = 0.5;
    rt.proxyAcnePct = 0.25;
    rt.tlasUpdateMs = summarize({0.125f, 0.25f});
    rt.probeMs = summarize({0.5f, 1.0f});
    rt.probeNsPerRay = summarize({0.25f, 0.5f});
    document = nlohmann::json::parse(reportToJson(report));
    const nlohmann::json expected = {
        {"enabled", true}, {"proxy_mode", "manifest"}, {"probe", "shadow"},
        {"alpha_strategy", "generic \"A\"\n"}, {"effective_family", "apple9"},
        {"blas_count", 103}, {"compacted_count", 102}, {"instances", 100000}, {"capacity", 131072},
        {"checks", 20}, {"check_failures", 2}, {"blas_bytes", 1ull << 34}, {"uncompacted_bytes", 1ull << 35},
        {"blas_scratch_bytes", 1ull << 33}, {"tlas_bytes", 8192}, {"tlas_scratch_bytes", 4096},
        {"full_triangles", 262267}, {"proxy_triangles", 150000}, {"tlas_builds", 3}, {"tlas_refits", 97},
        {"blas_builds", (1ull << 54) + 11}, {"blas_refits", 27}, {"compactions", 102},
        {"proxy_meshes", 80}, {"probe_rays", (1ull << 54) + 9}, {"visibility_compared", 2000000},
        {"visibility_mismatches", 7}, {"alpha_tests", 30000}, {"opaque_alpha_tests", 0}, {"blas_build_ms", 2.5},
        {"proxy_shadow_error_pct", 0.125}, {"proxy_primary_error_pct", 0.0625}, {"proxy_dt95_cm", 0.5},
        {"proxy_acne_pct", 0.25},
        {"tlas_update_ms", {{"mean", 0.1875}, {"min", 0.125}, {"p50", 0.125}, {"p95", 0.25}, {"p99", 0.25}, {"max", 0.25}}},
        {"probe_ms", {{"mean", 0.75}, {"min", 0.5}, {"p50", 0.5}, {"p95", 1.0}, {"p99", 1.0}, {"max", 1.0}}},
        {"probe_ns_per_ray", {{"mean", 0.375}, {"min", 0.25}, {"p50", 0.25}, {"p95", 0.5}, {"p99", 0.5}, {"max", 0.5}}},
    };
    CHECK(document.at("rt") == expected);
    CHECK(document.at("rt").at("probe_rays").get<u64>() == (1ull << 54) + 9);
    CHECK(document.at("rt").at("blas_builds").get<u64>() == (1ull << 54) + 11);
    rt.enabled = false;
    CHECK_FALSE(nlohmann::json::parse(reportToJson(report)).at("rt").at("enabled").get<bool>());
    rt.present = false;
    CHECK_FALSE(nlohmann::json::parse(reportToJson(report)).contains("rt"));
}

TEST_CASE("F9 RT report writes null for a diagnostic sample that is not finite") {
    BenchReport report;
    auto& rt = report.rt;
    rt.present = true;
    rt.blasBuildMs = std::numeric_limits<float>::infinity();
    rt.proxyShadowErrorPct = std::numeric_limits<float>::quiet_NaN();
    rt.proxyPrimaryErrorPct = -std::numeric_limits<float>::infinity();
    rt.proxyDt95 = std::numeric_limits<float>::quiet_NaN();
    rt.proxyAcnePct = std::numeric_limits<float>::infinity();
    rt.tlasUpdateMs.mean = std::numeric_limits<float>::infinity();
    rt.probeMs.max = std::numeric_limits<float>::quiet_NaN();
    rt.probeNsPerRay.p99 = -std::numeric_limits<float>::infinity();
    const auto object = nlohmann::json::parse(reportToJson(report)).at("rt");
    for (const char* key : {"blas_build_ms", "proxy_shadow_error_pct", "proxy_primary_error_pct", "proxy_dt95_cm", "proxy_acne_pct"})
        CHECK(object.at(key).is_null());
    CHECK(object.at("tlas_update_ms").at("mean").is_null());
    CHECK(object.at("probe_ms").at("max").is_null());
    CHECK(object.at("probe_ns_per_ray").at("p99").is_null());
}

TEST_CASE("bench report: a rendering value or fps that is not finite is written as null") {
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        BenchReport report;
        report.fps = bad;
        report.rendering.present = true;
        report.rendering.exposure = bad;
        report.rendering.headroom = bad;
        report.rendering.potentialHeadroom = bad;
        report.rendering.mipBias = bad;
        const auto document = nlohmann::json::parse(reportToJson(report));
        CHECK(document.at("fps").is_null());
        for (const char* key : {"exposure_last", "display_headroom_last", "display_potential_headroom", "mip_bias_last"})
            CHECK(document.at("rendering").at(key).is_null());
    }
}

TEST_CASE("F10-F12 report labels opt-in lighting and the denoise boundary") {
    BenchReport r;auto json=nlohmann::json::parse(reportToJson(r));CHECK_FALSE(json.contains("lighting"));
    r.lighting.present=true;r.lighting.shadows="rt";r.lighting.direct="restir";r.lighting.gi="ddgi";
    r.lighting.checks=3;r.lighting.failures=1;json=nlohmann::json::parse(reportToJson(r));
    CHECK(json["lighting"]["shadows"]=="rt");CHECK(json["lighting"]["direct"]=="restir");
    CHECK(json["lighting"]["failures"]==1);CHECK(json["lighting"]["experimental"]==true);
    CHECK(json["lighting"]["full_lighting_denoise"]=="F13_SOURCE_UNVERIFIED");
}


TEST_CASE("F12 report identifies physical visibility ablation independently of check failures") {
    BenchReport report;report.lighting.present=true;
    auto json=nlohmann::json::parse(reportToJson(report));
    CHECK(json["lighting"]["gi_visibility_disabled"]==false);
    report.lighting.giVisibilityDisabled=true;report.lighting.checks=512;
    json=nlohmann::json::parse(reportToJson(report));
    CHECK(json["lighting"]["gi_visibility_disabled"]==true);
    CHECK(json["lighting"]["checks"]==512);CHECK(json["lighting"]["failures"]==0);
}

TEST_CASE("Native denoise request reports custom execution and unqualified domain honestly") {
    BenchReport report;report.lighting.present=true;
    report.lighting.denoiseRequested="metalfx";report.lighting.denoiseEffective="custom";
    report.lighting.denoiseFallback="UnqualifiedRadiometricDomain: custom Float32 selected before graph encoding";
    report.lighting.denoiseRadiometricDomain="unqualified-scene-linear";
    const auto json=nlohmann::json::parse(reportToJson(report));
    CHECK(json["lighting"]["denoise_requested"]=="metalfx");
    CHECK(json["lighting"]["denoise_effective"]=="custom");
    CHECK(json["lighting"]["denoise_radiometric_domain"]=="unqualified-scene-linear");
    CHECK(json["lighting"]["denoise_native_production_qualified"]==false);
    CHECK(json["lighting"]["denoise_native_factory_requests"]==0);
    CHECK(json["lighting"]["denoise_native_encoded_frames"]==0);
    CHECK(json["lighting"]["denoise_fallback"].get<std::string>().find("UnqualifiedRadiometricDomain")!=std::string::npos);
}

TEST_CASE("F15 bench report: schema 12 carries the materials support section only when present") {
    CHECK(BENCH_REPORT_SCHEMA_VERSION == 13);
    BenchReport report;
    CHECK_FALSE(nlohmann::json::parse(reportToJson(report)).contains("materials"));
    report.materialsJson = R"({"schema":"phosphor.materials.v2","count":2,"features":{"unsupported":1}})";
    const auto document = nlohmann::json::parse(reportToJson(report));
    CHECK(document.at("schema_version") == 13);
    CHECK(document.at("materials").at("count") == 2);
    CHECK(document.at("materials").at("features").at("unsupported") == 1);
    CHECK(document.contains("frame_ms")); // existing fields stay
}
