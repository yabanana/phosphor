#include "diagnostics/bench_report.h"

#include "diagnostics/f16_report_state.h"
#include "renderer/scene_upload_route.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace phosphor {

namespace {

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char esc[8];
                std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                out += esc;
            } else {
                out.push_back(c);
            }
        }
    }
    return out;
}

float finiteOrZero(float v) { return std::isfinite(v) ? v : 0.0f; }

std::string summaryToJson(const TimingSummary& t) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "{\"mean\": %.4f, \"min\": %.4f, \"p50\": %.4f, \"p95\": %.4f, \"p99\": %.4f, \"max\": %.4f}",
                  finiteOrZero(t.mean), finiteOrZero(t.min), finiteOrZero(t.p50), finiteOrZero(t.p95),
                  finiteOrZero(t.p99), finiteOrZero(t.max));
    return buf;
}

std::string workToJson(const std::vector<PassWork>& work) {
    if (work.empty()) return "";
    std::string out = ", \"work\": [";
    for (size_t i = 0; i < work.size(); ++i) {
        const PassWork& w = work[i];
        auto n = [](u64 v) { return std::to_string(static_cast<unsigned long long>(v)); };
        out += (i ? ", " : "") + std::string("{\"pass\": \"") + jsonEscape(w.pass) + "\", \"draws\": " + n(w.draws) +
               ", \"instances\": " + n(w.instances) + ", \"indices\": " + n(w.indices) + ", \"vertices\": " +
               n(w.vertices) + ", \"pixels\": " + n(w.pixels) + ", \"threads\": " + n(w.threads) +
               ", \"lights\": " + std::to_string(w.lights) + "}";
    }
    return out + "]";
}

std::string passToJson(const PassReport& p) {
    auto list = [](const std::vector<std::string>& v) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) out += (i ? ", \"" : "\"") + jsonEscape(v[i]) + "\"";
        return out + "]";
    };
    return "    {\"name\": \"" + jsonEscape(p.name) + "\", \"queue\": \"" + jsonEscape(p.queue) +
           "\", \"fused\": " + (p.fused ? "true" : "false") + ", \"passes\": " + list(p.passes) +
           ", \"shaders\": " + list(p.shaders) + ", \"dram_bytes\": " +
           std::to_string(static_cast<unsigned long long>(p.dramBytes)) +
           ", \"frames\": " + std::to_string(p.frames) + ", \"gpu_ms\": " +
           summaryToJson(p.gpuMs) + workToJson(p.work) + "}";
}

std::string rtToJson(const RtReport& rt) {
    if (!rt.present) return {};
    std::string out = ",\n  \"rt\": {\"enabled\": " + std::string(rt.enabled ? "true" : "false");
    out += ", \"proxy_mode\": \"" + jsonEscape(rt.proxyMode) + "\"";
    out += ", \"probe\": \"" + jsonEscape(rt.probe) + "\"";
    out += ", \"alpha_strategy\": \"" + jsonEscape(rt.alphaStrategy) + "\"";
    out += ", \"effective_family\": \"" + jsonEscape(rt.effectiveFamily) + "\"";
    out += ", \"blas_count\": " + std::to_string(rt.blasCount);
    out += ", \"compacted_count\": " + std::to_string(rt.compactedCount);
    out += ", \"instances\": " + std::to_string(rt.instances);
    out += ", \"capacity\": " + std::to_string(rt.capacity);
    out += ", \"checks\": " + std::to_string(rt.checks);
    out += ", \"check_failures\": " + std::to_string(rt.checkFailures);
    out += ", \"blas_bytes\": " + std::to_string(rt.blasBytes);
    out += ", \"uncompacted_bytes\": " + std::to_string(rt.uncompactedBytes);
    out += ", \"blas_scratch_bytes\": " + std::to_string(rt.blasScratchBytes);
    out += ", \"tlas_bytes\": " + std::to_string(rt.tlasBytes);
    out += ", \"tlas_scratch_bytes\": " + std::to_string(rt.tlasScratchBytes);
    out += ", \"full_triangles\": " + std::to_string(rt.fullTriangles);
    out += ", \"proxy_triangles\": " + std::to_string(rt.proxyTriangles);
    out += ", \"tlas_builds\": " + std::to_string(rt.tlasBuilds);
    out += ", \"tlas_refits\": " + std::to_string(rt.tlasRefits);
    out += ", \"blas_builds\": " + std::to_string(rt.blasBuilds);
    out += ", \"blas_refits\": " + std::to_string(rt.blasRefits);
    out += ", \"compactions\": " + std::to_string(rt.compactions);
    out += ", \"proxy_meshes\": " + std::to_string(rt.proxyMeshes);
    out += ", \"probe_rays\": " + std::to_string(rt.probeRays);
    out += ", \"visibility_compared\": " + std::to_string(rt.visibilityCompared);
    out += ", \"visibility_mismatches\": " + std::to_string(rt.visibilityMismatches);
    out += ", \"alpha_tests\": " + std::to_string(rt.alphaTests);
    out += ", \"opaque_alpha_tests\": " + std::to_string(rt.opaqueAlphaTests);
    out += ", \"blas_build_ms\": " + std::to_string(finiteOrZero(rt.blasBuildMs));
    out += ", \"proxy_shadow_error_pct\": " + std::to_string(finiteOrZero(rt.proxyShadowErrorPct));
    out += ", \"proxy_primary_error_pct\": " + std::to_string(finiteOrZero(rt.proxyPrimaryErrorPct));
    out += ", \"proxy_dt95_cm\": " + std::to_string(finiteOrZero(rt.proxyDt95));
    out += ", \"proxy_acne_pct\": " + std::to_string(finiteOrZero(rt.proxyAcnePct));
    out += ", \"tlas_update_ms\": " + summaryToJson(rt.tlasUpdateMs);
    out += ", \"probe_ms\": " + summaryToJson(rt.probeMs);
    out += ", \"probe_ns_per_ray\": " + summaryToJson(rt.probeNsPerRay);
    return out + "}";
}

} // namespace

TimingSummary summarize(std::vector<float> values) {
    TimingSummary s;
    if (values.empty()) return s;

    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    // Nearest-rank percentile: the smallest value with at least p of the samples at or below it.
    auto rank = [&](double p) {
        const size_t r = static_cast<size_t>(std::ceil(p * static_cast<double>(n)));
        return values[std::clamp<size_t>(r, 1, n) - 1];
    };
    s.mean = static_cast<float>(std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(n));
    s.min  = values.front();
    s.p50  = rank(0.50);
    s.p95  = rank(0.95);
    s.p99  = rank(0.99);
    s.max  = values.back();
    return s;
}

void summarizeSamples(const std::vector<FrameSample>& samples, BenchReport& report) {
    std::vector<float> frame, cpu, gpu, wait;
    frame.reserve(samples.size());
    cpu.reserve(samples.size());
    gpu.reserve(samples.size());
    wait.reserve(samples.size());
    for (const FrameSample& s : samples) {
        frame.push_back(s.frameMs);
        cpu.push_back(s.cpuMs);
        gpu.push_back(s.gpuMs);
        wait.push_back(s.waitMs);
    }
    report.frames  = static_cast<u32>(samples.size());
    report.frameMs = summarize(std::move(frame));
    report.cpuMs   = summarize(std::move(cpu));
    report.gpuMs   = summarize(std::move(gpu));
    report.waitMs  = summarize(std::move(wait));
    report.fps     = report.frameMs.mean > 0.0f ? 1000.0f / report.frameMs.mean : 0.0f;
}

std::string formatReportLine(const BenchReport& r) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%s | %ux%u vsync=%s ui=%s | %u frames | %.1f fps | "
                  "frame %.3f ms (p95 %.3f p99 %.3f) | CPU %.3f ms (p99 %.3f) | GPU %.3f ms (p99 %.3f) | "
                  "wait %.3f ms (p99 %.3f) | GPU allocations %llu | CPU heap %+lld blocks %+lld bytes",
                  r.bench.c_str(), r.width, r.height, r.vsync ? "on" : "off", r.ui ? "on" : "off",
                  r.frames, r.fps, r.frameMs.mean, r.frameMs.p95, r.frameMs.p99, r.cpuMs.mean, r.cpuMs.p99,
                  r.gpuMs.mean, r.gpuMs.p99, r.waitMs.mean, r.waitMs.p99,
                  static_cast<unsigned long long>(r.gpuAllocations), static_cast<long long>(r.cpuHeapBlocksDelta),
                  static_cast<long long>(r.cpuHeapBytesDelta));
    std::string line = buf;
    if (r.gpuTiming) {
        char extra[96];
        std::snprintf(extra, sizeof(extra), " | GPU passes %.3f ms (p99 %.3f)", r.gpuPassSumMs.mean,
                      r.gpuPassSumMs.p99);
        line += extra;
    }
    if (r.scene.present) {
        // Short, `|`-separated like the rest, appended last so the fields
        // above keep their positions for the scripts that parse them.
        char extra[256];
        std::snprintf(extra, sizeof(extra),
                      " | scene %s %u inst %u buckets visible %.0f upload %.0f B cpu-cmds %.0f",
                      r.scene.mode.c_str(), r.scene.instances, r.scene.buckets, r.scene.visible.mean,
                      r.scene.uploadBytes.mean, r.scene.cpuCommands.mean);
        line += extra;
    }
    return line;
}

static std::string lightingToJson(const LightingReport& l) {
    return ",\n  \"lighting\": {\"shadows\": \""+jsonEscape(l.shadows)+"\", \"direct\": \""+jsonEscape(l.direct)+
        "\", \"gi\": \""+jsonEscape(l.gi)+"\", \"preset\": \""+(l.reduced?"reduced":"full")+
        "\", \"experimental\": true, \"seed\": "+std::to_string(l.seed)+", \"sun_index\": "+std::to_string(l.sunIndex)+
        ", \"contact\": "+(l.contact?"true":"false")+", \"shadow_cache\": "+(l.cache?"true":"false")+
        ", \"candidate_count\": "+std::to_string(l.candidates)+", \"spatial_samples\": "+std::to_string(l.spatialSamples)+
        ", \"gi_visibility_disabled\": "+(l.giVisibilityDisabled?"true":"false")+
        ", \"gi_rays\": "+std::to_string(l.giRays)+", \"checks\": "+std::to_string(l.checks)+
        ", \"failures\": "+std::to_string(l.failures)+", \"full_lighting_denoise\": \"F13_SOURCE_UNVERIFIED\", \"reflections\": \""+jsonEscape(l.reflections)+
        "\", \"ao\": \""+jsonEscape(l.ao)+"\", \"denoise_requested\": \""+jsonEscape(l.denoiseRequested)+
        "\", \"denoise_effective\": \""+jsonEscape(l.denoiseEffective)+"\", \"denoise_fallback\": \""+jsonEscape(l.denoiseFallback)+
        "\", \"denoise_radiometric_domain\": \""+jsonEscape(l.denoiseRadiometricDomain)+
        "\", \"denoise_native_production_qualified\": false, \"denoise_native_factory_requests\": "+std::to_string(l.denoiseNativeFactoryRequests)+
        ", \"denoise_native_encoded_frames\": "+std::to_string(l.denoiseNativeEncodedFrames)+
        ", \"probe_source\": \""+jsonEscape(l.probeSource)+"\", \"atmosphere\": "+(l.atmosphere?"true":"false")+
        ", \"fog\": "+(l.fog?"true":"false")+", \"clouds\": "+(l.clouds?"true":"false")+
        ", \"cloud_full_rate\": "+(l.cloudFullRate?"true":"false")+", \"fog_homogeneous\": "+(l.fogHomogeneous?"true":"false")+
        ", \"reflection_corrupt\": "+std::to_string(l.reflectionCorrupt)+", \"volume_corrupt\": "+std::to_string(l.volumeCorrupt)+
        ", \"volume_oracle\": \""+jsonEscape(l.volumeOracle)+"\"}";
}

// F16 (schema 13, ticket 03).  Each object is emitted only when its `present` flag is set; `memory` always.
static std::string jsonBool(bool v) { return v ? "true" : "false"; }
static std::string jsonStr(const std::string& s) { return "\"" + jsonEscape(s) + "\""; }
static std::string jsonNum(u64 v) { return std::to_string(static_cast<unsigned long long>(v)); }

static std::string transparencyToJson(const TransparencyReport& t) {
    if (!t.present) return {};
    std::string lagResets = "[";
    for (size_t i = 0; i < t.lagResetFrames.size(); ++i) lagResets += (i ? ", " : "") + jsonNum(t.lagResetFrames[i]);
    lagResets += "]";
    return ",\n  \"transparency\": {\"present\": true, \"requested\": " + jsonBool(t.requested) + ", \"effective\": " + jsonBool(t.effective) +
        ", \"reason\": " + jsonStr(t.reason) + ", \"transmission_requested\": " + jsonStr(t.transmissionRequested) +
        ", \"transmission_effective\": " + jsonStr(t.transmissionEffective) + ", \"pass_present\": " + jsonBool(t.passPresent) +
        ", \"rows\": " + jsonNum(t.rows) + ", \"tile_width\": " + jsonNum(t.tileWidth) + ", \"tile_height\": " + jsonNum(t.tileHeight) +
        ", \"blended_instances_last\": " + jsonNum(t.blendedInstancesLast) +
        ", \"held_blend_materials_last\": " + jsonNum(t.heldBlendMaterialsLast) +
        ", \"deferred_frames_total\": " + jsonNum(t.deferredFramesTotal) +
        ", \"covered_pixels_last\": " + jsonNum(t.coveredPixelsLast) + ", \"overflow_pixels_last\": " + jsonNum(t.overflowPixelsLast) +
        ", \"overflow_pixels_max\": " + jsonNum(t.overflowPixelsMax) + ", \"triangles_last\": " + jsonNum(t.trianglesLast) +
        ", \"capped_triangles\": " + jsonNum(t.cappedTriangles) + ", \"capped_instances\": " + jsonNum(t.cappedInstances) +
        ", \"capped_frames_total\": " + jsonNum(t.cappedFramesTotal) + ", \"unsorted_frames_total\": " + jsonNum(t.unsortedFramesTotal) +
        ", \"deferred_draws\": " + jsonNum(t.deferredDraws) + ", \"pyramid_levels\": " + jsonNum(t.pyramidLevels) +
        ", \"pyramid_width\": " + jsonNum(t.pyramidWidth) + ", \"pyramid_height\": " + jsonNum(t.pyramidHeight) +
        ", \"pyramid_bytes\": " + jsonNum(t.pyramidBytes) + ", \"pyramid_deferred_frames_total\": " + jsonNum(t.pyramidDeferredFramesTotal) +
        ", \"opaque_depth_bytes\": " + jsonNum(t.opaqueDepthBytes) +
        ", \"opaque_depth_deferred_frames_total\": " + jsonNum(t.opaqueDepthDeferredFramesTotal) +
        ", \"raster_transport_materials\": " + jsonNum(t.rasterTransportMaterials) +
        ", \"raster_transport_instances\": " + jsonNum(t.rasterTransportInstances) + ", \"lag_resets\": " + lagResets + ", \"lag_reset_count\": " + jsonNum(t.lagResetCount) +
        ", \"order_shortfall_frames\": " + jsonNum(t.orderShortfallFrames) + ", \"order_shortfall_first_frame\": " +
        (t.orderShortfallFirstFrame == ~0ull ? std::string("null") : jsonNum(t.orderShortfallFirstFrame)) + "}";
}

static std::string particlesToJson(const ParticlesReport& p) {
    if (!p.present) return {};
    return ",\n  \"particles\": {\"present\": true, \"requested\": " + jsonBool(p.requested) + ", \"effective\": " + jsonBool(p.effective) +
        ", \"reason\": " + jsonStr(p.reason) + ", \"sort\": " + jsonBool(p.sort) + ", \"capacity\": " + jsonNum(p.capacity) +
        ", \"support\": " + jsonStr(p.support) + ", \"approximation\": " + jsonStr(p.approximation) +
        ", \"alive_last\": " + jsonNum(p.aliveLast) + ", \"spawned_total\": " + jsonNum(p.spawnedTotal) +
        ", \"dropped_total\": " + jsonNum(p.droppedTotal) + ", \"steps_total\": " + jsonNum(p.stepsTotal) +
        ", \"first_step_frame\": " + jsonNum(p.firstStepFrame) + ", \"deferred_frames_total\": " + jsonNum(p.deferredFramesTotal) +
        ", \"checks\": " + jsonNum(p.checks) + ", \"check_failures\": " + jsonNum(p.checkFailures) +
        ", \"sorted\": " + jsonBool(p.sorted) + ", \"slices\": " + jsonNum(p.slices) + ", \"drawn_last\": " + jsonNum(p.drawnLast) +
        ", \"collided_total\": " + jsonNum(p.collidedTotal) + "}";
}

static std::string decalsToJson(const DecalsReport& d) {
    if (!d.present) return {};
    return ",\n  \"decals\": {\"present\": true, \"requested\": " + jsonBool(d.requested) + ", \"effective\": " + jsonBool(d.effective) +
        ", \"inactive_reason\": " + jsonStr(d.inactiveReason) + ", \"support\": " + jsonStr(d.support) +
        ", \"approximation\": " + jsonStr(d.approximation) + ", \"count_last\": " + jsonNum(d.countLast) +
        ", \"tiles_touched_last\": " + jsonNum(d.tilesTouchedLast) + ", \"dropped_last\": " + jsonNum(d.droppedLast) +
        ", \"rejected_last\": " + jsonNum(d.rejectedLast) + ", \"deferred_frames_total\": " + jsonNum(d.deferredFramesTotal) +
        ", \"unapplied_overflow_frames_total\": " + jsonNum(d.unappliedOverflowFramesTotal) +
        ", \"checks\": " + jsonNum(d.checks) + ", \"check_failures\": " + jsonNum(d.checkFailures) + "}";
}

static std::string postToJson(const PostReport& p) {
    if (!p.present) return {};
    auto num = [](float v) { return std::to_string(v); };
    return ",\n  \"post\": {\"present\": true, \"chain\": " + jsonStr(p.chain) + ", \"fixture\": " + jsonStr(p.fixture) +
        ", \"fixture_present\": " + jsonBool(p.fixturePresent) + ", \"scene\": " + jsonStr(p.scene) +
        ", \"reference\": " + jsonStr(p.reference) + ", \"reference_samples\": " + jsonNum(p.referenceSamples) +
        ", \"passes\": " + jsonNum(p.passes) + ", \"pre_exposed\": " + jsonBool(p.preExposed) +
        ", \"bloom\": {\"requested\": " + jsonBool(p.bloomRequested) + ", \"present\": " + jsonBool(p.bloomPresent) +
        ", \"strength\": " + num(p.bloomStrength) + ", \"levels\": " + jsonNum(p.bloomLevels) +
        ", \"dirt\": " + jsonStr(p.bloomDirt) + ", \"dirt_intensity\": " + num(p.bloomDirtIntensity) + "}" +
        ", \"dof\": {\"requested\": " + jsonBool(p.dofRequested) + ", \"present\": " + jsonBool(p.dofPresent) +
        ", \"max_radius_px\": " + num(p.dofMaxRadiusPx) + "}" +
        ", \"motion_blur\": {\"requested\": " + jsonBool(p.motionBlurRequested) + ", \"present\": " + jsonBool(p.motionBlurPresent) +
        ", \"shutter\": " + num(p.motionBlurShutter) + ", \"max_radius_px\": " + num(p.motionBlurMaxRadiusPx) +
        ", \"samples\": " + jsonNum(p.motionBlurSamples) + "}" +
        ", \"display\": {\"present\": " + jsonBool(p.displayPresent) + ", \"grade_lut\": " + jsonStr(p.gradeLut) +
        ", \"ev_min\": " + num(p.evMin) + ", \"ev_max\": " + num(p.evMax) +
        ", \"chromatic_aberration\": " + num(p.chromaticAberration) + ", \"vignette\": " + num(p.vignette) +
        ", \"grain\": " + num(p.grain) + ", \"grain_seed\": " + jsonNum(p.grainSeed) + "}" +
        ", \"lens\": {\"fov_y_degrees\": " + num(p.fovYDegrees) + ", \"sensor_height_mm\": " + num(p.sensorHeightMm) +
        ", \"f_number\": " + num(p.fNumber) + ", \"focus_distance_m\": " + num(p.focusDistanceM) +
        ", \"blades\": " + jsonNum(p.blades) + ", \"blade_rotation_degrees\": " + num(p.bladeRotationDegrees) + "}" +
        ", \"debug_view\": " + jsonStr(p.debugView) + ", \"debug_corrupt\": " + jsonStr(p.debugCorrupt) + "}";
}

static std::string memoryToJson(const MemoryReport& m) {
    std::string out = ",\n  \"memory\": {\"categories\": {";
    for (u32 i = 0; i < MEMORY_CATEGORY_COUNT; ++i) {
        const MemoryCategoryReport& c = m.categories[i];
        if (i != 0) out += ", ";
        out += std::string("\"") + f16MemoryCategoryKey(static_cast<MemoryCategory>(i)) + "\": {\"bytes_last\": " + jsonNum(c.bytesLast) +
               ", \"count_last\": " + jsonNum(c.countLast) + ", \"bytes_max\": " + jsonNum(c.bytesMax) + "}";
    }
    return out + "}}";
}

std::string reportToJson(const BenchReport& r) {
    const std::string bench  = jsonEscape(r.bench);
    const std::string device = jsonEscape(r.device);
    static constexpr char headFormat[] =
                  "{\n  \"schema_version\": %u,\n  \"bench\": \"%s\",\n  \"device\": \"%s\",\n  \"width\": %u,\n  \"height\": %u,\n"
                  "  \"vsync\": %s,\n  \"ui\": %s,\n  \"frames\": %u,\n  \"fps\": %.2f,\n"
                  "  \"gpu_allocations\": %llu,\n  \"cpu_heap_blocks_delta\": %lld,\n"
                  "  \"cpu_heap_bytes_delta\": %lld,\n";
    auto formatHead = [&](char* dst, size_t size) {
        return std::snprintf(dst, size, headFormat, BENCH_REPORT_SCHEMA_VERSION, bench.c_str(), device.c_str(),
                             r.width, r.height, r.vsync ? "true" : "false", r.ui ? "true" : "false", r.frames,
                             r.fps, static_cast<unsigned long long>(r.gpuAllocations),
                             static_cast<long long>(r.cpuHeapBlocksDelta),
                             static_cast<long long>(r.cpuHeapBytesDelta));
    };
    // Sized to fit: a truncated head would make the JSON invalid.
    std::string head(static_cast<size_t>(std::max(formatHead(nullptr, 0), 0)) + 1, '\0');
    formatHead(head.data(), head.size());
    head.pop_back();
    std::string timing = std::string("  \"gpu_timing\": ") + (r.gpuTiming ? "true" : "false") +
                         ",\n  \"gpu_timing_unfused\": " + (r.gpuTimingUnfused ? "true" : "false");
    if (r.gpuTiming) {
        timing += ",\n  \"passes\": [";
        for (size_t i = 0; i < r.passes.size(); ++i) timing += (i ? ",\n" : "\n") + passToJson(r.passes[i]);
        timing += r.passes.empty() ? "]" : "\n  ]";
        timing += ",\n  \"gpu_pass_sum_ms\": " + summaryToJson(r.gpuPassSumMs) +
                  ",\n  \"gpu_frame_span_ms\": " + summaryToJson(r.gpuFrameSpanMs);
    }
    std::string graph;
    if (r.graph.present) {
        const GraphReport& g = r.graph;
        char nums[512];
        std::snprintf(nums, sizeof nums,
                      "\"passes\": %u, \"render_passes\": %u, \"memoryless\": %u, \"barriers\": %u, "
                      "\"dram_bytes\": %llu, \"heap_bytes\": %llu, \"heap_unaliased_bytes\": %llu, "
                      "\"max_live_bytes\": %llu",
                      g.passes, g.renderPasses, g.memoryless, g.barrierCount,
                      static_cast<unsigned long long>(g.dramBytes), static_cast<unsigned long long>(g.heapBytes),
                      static_cast<unsigned long long>(g.heapUnaliasedBytes),
                      static_cast<unsigned long long>(g.maxLiveBytes));
        graph = ",\n  \"graph\": {\"mode\": \"" + jsonEscape(g.mode) + "\", \"family\": \"" + jsonEscape(g.family) +
                "\", \"plan\": \"" + jsonEscape(g.plan) + "\", \"alias\": \"" + jsonEscape(g.alias) +
                "\", \"barriers_policy\": \"" + jsonEscape(g.barriers) + "\", " + nums + "}";
    }
    std::string scene;
    if (r.scene.present) {
        const SceneReport& sc = r.scene;
        auto u = [](u64 v) { return std::to_string(static_cast<unsigned long long>(v)); };
        std::string fullFrames = "[";
        for (size_t i = 0; i < sc.fullUploadFrames.size(); ++i)
            fullFrames += std::string(i ? ", " : "") + "{\"frame\": " + u(sc.fullUploadFrames[i].frame) + ", \"reason\": \"" +
                          wholeUploadReasonName(sc.fullUploadFrames[i].reasons) + "\"}";
        fullFrames += "]";
        scene = ",\n  \"scene\": {\"mode\": \"" + jsonEscape(sc.mode) + "\", \"instances\": " + u(sc.instances) +
                ", \"slots\": " + u(sc.slots) + ", \"buckets\": " + u(sc.buckets) +
                ", \"materials\": " + u(sc.materials) + ", \"commands\": " + u(sc.commands) +
                ", \"structure_changes\": " + u(sc.structureChanges) + ", \"queue_overflow\": " + u(sc.queueOverflow) +
                ", \"upload_bytes\": " + summaryToJson(sc.uploadBytes) +
                ", \"delta_records\": " + summaryToJson(sc.deltaRecords) +
                ", \"visible\": " + summaryToJson(sc.visible) +
                ", \"culled_frustum\": " + summaryToJson(sc.culledFrustum) +
                ", \"culled_distance\": " + summaryToJson(sc.culledDistance) +
                ", \"culled_size\": " + summaryToJson(sc.culledSize) +
                ", \"draw_commands\": " + summaryToJson(sc.drawCommands) +
                ", \"cpu_commands\": " + summaryToJson(sc.cpuCommands) +
                ", \"unacquired_frames\": " + u(sc.unacquiredFrames) + ", \"forced_full_uploads\": " + u(sc.forcedFullUploads) +
                ", \"full_upload_frames\": " + fullFrames + "}";
    }
    std::string phases;
    if (r.cpuPhases.present) {
        const CpuPhasesReport& c = r.cpuPhases;
        phases = ",\n  \"cpu_phases\": {\"sim\": " + summaryToJson(c.sim) +
                 ", \"scene_sync\": " + summaryToJson(c.sceneSync) + ", \"prepare\": " + summaryToJson(c.prepare) +
                 ", \"ui\": " + summaryToJson(c.ui) + ", \"graph\": " + summaryToJson(c.graph) +
                 ", \"submit\": " + summaryToJson(c.submit) + "}";
    }
    std::string hardware;
    if (r.hardware.present) {
        const DeviceReport& h = r.hardware;
        std::string unverified = "[";
        for (size_t i = 0; i < h.unverifiedDevices.size(); ++i) {
            unverified += (i ? ", \"" : "\"") + jsonEscape(h.unverifiedDevices[i]) + "\"";
        }
        unverified += "]";
        hardware = ",\n  \"hardware\": {\"physical_device\": \"" + jsonEscape(h.physicalDevice) +
                   "\", \"physical_family\": \"" + jsonEscape(h.physicalFamily) +
                   "\", \"memory_bytes\": " + std::to_string(static_cast<unsigned long long>(h.memoryBytes)) +
                   ", \"effective_capabilities\": \"" + jsonEscape(h.effectiveCapabilities) + "\", \"preset\": \"" +
                   jsonEscape(h.preset) + "\", \"validation_scope\": \"" + jsonEscape(h.validationScope) +
                   "\", \"unverified_devices\": " + unverified + "}";
    }
    std::string meshlets;
    if (r.meshlets.present) {
        const MeshletReport& m = r.meshlets;
        auto u = [](u64 v) { return std::to_string(static_cast<unsigned long long>(v)); };
        meshlets = ",\n  \"meshlets\": {\"path\": \"" + jsonEscape(m.path) + "\", \"cull\": \"" + jsonEscape(m.cull) +
                   "\", \"hiz_requested\": \"" + jsonEscape(m.hizRequested) + "\", \"hiz_effective\": \"" +
                   jsonEscape(m.hizEffective) + "\", \"cook\": \"" + jsonEscape(m.cook) + "\", \"meshlets\": " +
                   u(m.meshlets) + ", \"candidate_capacity\": " + u(m.candidateCapacity) +
                   ", \"overflow_frames\": " + u(m.overflowFrames) + ", \"history_resets\": " + u(m.historyResets) +
                   ", \"checks\": " + u(m.checks) + ", \"check_failures\": " + u(m.checkFailures) +
                   ", \"candidates\": " + summaryToJson(m.candidates) + ", \"drawn_a\": " + summaryToJson(m.drawnA) +
                   ", \"frustum\": " + summaryToJson(m.frustum) + ", \"cone\": " + summaryToJson(m.cone) +
                   ", \"history_rejected\": " + summaryToJson(m.historyRejected) +
                   ", \"drawn_b\": " + summaryToJson(m.drawnB) + ", \"occluded_b\": " + summaryToJson(m.occludedB) +
                   ", \"primitives\": " + summaryToJson(m.primitives) + ", \"emitted\": " + summaryToJson(m.emitted) +
                   ", \"size_culled\": " + summaryToJson(m.sizeCulled) + "}";
    }
    std::string rendering;
    if (r.rendering.present) {
        const auto &v = r.rendering;
        const auto boolean = [](bool x) { return x ? "true" : "false"; };
        rendering =
            ",\n  \"rendering\": {\"offscreen\": " + std::string(boolean(v.offscreen)) + ", \"path\": \"" +
            jsonEscape(v.path) + "\", \"asset\": \"" + jsonEscape(v.asset) +
            "\", \"material_binning_requested\": " + boolean(v.materialBinning) + ", \"post\": " + boolean(v.post) +
            ", \"specular_ms\": " + boolean(v.specularMs) +
            ", \"upscaler_effective\": \"" + jsonEscape(v.upscaler) + "\", \"tonemap\": \"" + jsonEscape(v.tonemap) +
            "\", \"input_width_last\": " + std::to_string(v.inputWidth) +
            ", \"input_height_last\": " + std::to_string(v.inputHeight) + ", \"views\": " + std::to_string(v.views) +
            ", \"frames_in_flight\": " + std::to_string(v.framesInFlight) +
            ", \"gpu_failures\": " + std::to_string(v.gpuFailures) + ", \"auto_exposure\": " + boolean(v.autoExposure) +
            ", \"exposure_last\": " + std::to_string(v.exposure) + ", \"edr\": " + boolean(v.edr) +
            ", \"display_headroom_last\": " + std::to_string(v.headroom) +
            ", \"display_potential_headroom\": " + std::to_string(v.potentialHeadroom) +
            ", \"temporal_frames_total\": " + std::to_string(v.temporalFrames) +
            ", \"native_frames_total\": " + std::to_string(v.nativeFrames) +
            ", \"history_resets_total\": " + std::to_string(v.historyResets) +
            ", \"binned_frames_total\": " + std::to_string(v.binnedFrames) +
            ", \"generic_frames_total\": " + std::to_string(v.genericFrames) +
            ", \"feature_binned_frames_total\": " + std::to_string(v.featureBinnedFrames) +
            ", \"class_bins\": " + std::to_string(v.classBins) +
            ", \"class_overflow\": " + std::to_string(v.classOverflow) +
            ", \"guide_checks\": " + std::to_string(v.guideChecks) +
            ", \"shaded_pixels_last\": " + std::to_string(v.shadedPixels) +
            ", \"reused_pixels_last\": " + std::to_string(v.reusedPixels) +
            ", \"device_allocated_bytes_last\": " + std::to_string(v.deviceAllocatedBytes) +
            ", \"engine_resource_bytes_last\": " + std::to_string(v.engineResourceBytes) +
            ", \"worker_device_allocated_bytes_last\": " + std::to_string(v.workerDeviceBytes) +
            ", \"worker_physical_footprint_last\": " + std::to_string(v.workerPhysicalFootprint) +
            ", \"worker_shared_bridge_bytes_last\": " + std::to_string(v.workerBridgeBytes) +
            ", \"parent_physical_footprint_last\": " + std::to_string(v.parentPhysicalFootprint) +
            ", \"workers_spawned_total\": " + std::to_string(v.workersSpawned) +
            ", \"workers_reaped_at_report\": " + std::to_string(v.workersReaped) +
            ", \"workers_peak_live\": " + std::to_string(v.workersPeakLive) +
            ", \"worker_failures\": " + std::to_string(v.workerFailures) +
            ", \"gpu_time_scope\": \"graphics_submission_span\"" +
            ", \"command_buffer_rebuilds_total\": " + std::to_string(v.commandBufferRebuilds) +
            ", \"command_buffer_rebuilds_measured\": " + std::to_string(v.commandBufferRebuildsMeasured) +
            ", \"mip_bias_last\": " + std::to_string(v.mipBias) +
            ", \"guide_failures\": " + std::to_string(v.guideFailures) + "}";
    }
    return head + "  \"frame_ms\": " + summaryToJson(r.frameMs) + ",\n" + "  \"cpu_ms\": " + summaryToJson(r.cpuMs) +
           ",\n" + "  \"gpu_ms\": " + summaryToJson(r.gpuMs) + ",\n" + "  \"wait_ms\": " + summaryToJson(r.waitMs) +
           (r.pipelinesJson.empty() ? std::string() : ",\n  \"pipelines\": " + r.pipelinesJson) + ",\n" + timing +
           // F16 `memory` is in every report; placed before the optional objects so that, as for every older object, a report that
           // lacks a later optional object is a prefix of one that has it (tests/test_launch_options.cpp: the v4 prefix check).
           memoryToJson(r.memory) +
           graph + scene + phases + hardware + meshlets + rendering + rtToJson(r.rt) +
           (r.lighting.present ? lightingToJson(r.lighting) : std::string()) +
           transparencyToJson(r.transparency) + particlesToJson(r.particles) + decalsToJson(r.decals) + postToJson(r.post) +
           (r.denoisedFixtureJson.empty()?std::string():",\n  \"denoised_fixture\": "+r.denoisedFixtureJson) +
           (r.materialsJson.empty() ? std::string() : ",\n  \"materials\": " + r.materialsJson) +
           (r.subsurfaceJson.empty() ? std::string() : ",\n  \"subsurface\": " + r.subsurfaceJson) +
           (r.overflowSkipJson.empty() ? std::string() : ",\n  \"overflow_skip\": " + r.overflowSkipJson) + "\n}\n";
}

} // namespace phosphor
