#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/launch_options_f17.h"
#include "renderer/gpu_types.h"
#include "testbench/lighting_validation.h"
#include "testbench/material_validation.h"
#include "testbench/transmission_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/transmissive_shadow_validation.h"
#include "testbench/glass_receiver_validation.h"
#include "testbench/chess_fixture.h"
#include "testbench/decal_validation.h"
#include "testbench/terrain_fixture.h"
#include "testbench/reflection_validation.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace phosphor {

namespace {

bool parseU32(std::string_view text, u32& value) {
    const char* end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, value);
    return ec == std::errc{} && ptr == end;
}

} // namespace

const char* graphOptModeName(GraphOptMode mode) {
    switch (mode) {
    case GraphOptMode::Off:    return "off";
    case GraphOptMode::Greedy: return "greedy";
    case GraphOptMode::Plan:   return "plan";
    }
    return "off";
}

const char* overlayName(OverlayMode mode) {
    switch (mode) {
    case OverlayMode::None:       return "none";
    case OverlayMode::Overdraw:   return "overdraw";
    case OverlayMode::LightCount: return "lights";
    case OverlayMode::TileCost:   return "tilecost";
    case OverlayMode::Timings:    return "timings";
    }
    return "none";
}

const char* geometryPathName(GeometryPath path) { return path == GeometryPath::Mesh ? "mesh" : "indexed"; }

const char* meshletCullName(MeshletCull cull) {
    switch (cull) {
    case MeshletCull::Off:      return "off";
    case MeshletCull::Frustum:  return "frustum";
    case MeshletCull::TwoPhase: return "two-phase";
    }
    return "off";
}

const char* hizPathName(HiZPath path) {
    switch (path) {
    case HiZPath::Auto:    return "auto";
    case HiZPath::Compute: return "compute";
    case HiZPath::Sampler: return "sampler";
    }
    return "auto";
}

const char* meshletDebugViewName(MeshletDebugView view) {
    switch (view) {
    case MeshletDebugView::None:     return "none";
    case MeshletDebugView::Meshlets: return "meshlets";
    case MeshletDebugView::Cull:     return "cull";
    case MeshletDebugView::HiZ:      return "hiz";
    case MeshletDebugView::RT:       return "rt";
    }
    return "none";
}

const char* rtCorruptionName(RtCorruption corruption) {
    switch (corruption) {
    case RtCorruption::None:      return "none";
    case RtCorruption::Transform: return "transform";
    case RtCorruption::Mask:      return "mask";
    case RtCorruption::Blas:      return "blas";
    }
    return "none";
}

const char* rtProbeName(RtProbe probe) {
    switch (probe) {
    case RtProbe::None:    return "none";
    case RtProbe::Primary: return "primary";
    case RtProbe::Shadow:  return "shadow";
    case RtProbe::AO:      return "ao";
    case RtProbe::Diffuse: return "diffuse";
    }
    return "none";
}

const char* rtProxyTransitionName(RtProxyTransition transition) {
    switch (transition) {
    case RtProxyTransition::None: return "none";
    case RtProxyTransition::Mask: return "mask";
    case RtProxyTransition::Emissive: return "emissive";
    case RtProxyTransition::Reassign: return "reassign";
    case RtProxyTransition::FullUpload: return "full-upload";
    }
    return "none";
}

const char* shadowModeName(ShadowMode m) {
    switch (m) { case ShadowMode::CSM: return "csm"; case ShadowMode::RT: return "rt"; default: return "off"; }
}
const char* directLightingModeName(DirectLightingMode m) {
    switch (m) { case DirectLightingMode::BruteForce: return "brute"; case DirectLightingMode::Clustered: return "clustered";
        case DirectLightingMode::ReSTIR: return "restir"; default: return "legacy"; }
}
const char* giModeName(GiMode m) {
    switch (m) { case GiMode::DDGI: return "ddgi"; case GiMode::Cache: return "cache";
        case GiMode::ReSTIR: return "restir"; default: return "off"; }
}

bool parseLaunchOptions(int argc, const char* const* argv, int benchCount,
                        LaunchOptions& out, std::string& error) {
    out = LaunchOptions{};
    bool rtSettingsSpecified = false,fixturePrewarmSpecified=false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (!arg.starts_with("--")) continue;

        const bool hasValue = i + 1 < argc;
        auto needValue = [&]() -> std::optional<std::string_view> {
            if (!hasValue) {
                error = std::string(arg) + " requires a value";
                return std::nullopt;
            }
            return std::string_view(argv[++i]);
        };
        auto needCount = [&](u32& target) {
            const auto value = needValue();
            if (!value) return false;
            if (!parseU32(*value, target)) {
                error = std::string(arg) + ": expected a non-negative integer, got '" + std::string(*value) + "'";
                return false;
            }
            return true;
        };
        // A finite decimal number (std::strtof); NaN/inf are rejected.
        auto needFloat = [&](float& target) {
            const auto value = needValue();
            if (!value) return false;
            const std::string text(*value);
            char* end = nullptr;
            const float f = std::strtof(text.c_str(), &end);
            if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(f)) {
                error = std::string(arg) + ": expected a number, got '" + text + "'";
                return false;
            }
            target = f;
            return true;
        };
        auto needString =[&](std::string& target) {
            const auto value = needValue();
            if (!value) return false;
            target = *value;
            return true;
        };

        if (arg == "--bench") {
            u32 bench = 0;
            if (!needCount(bench)) return false;
            if (bench < 1 || bench > static_cast<u32>(benchCount)) {
                error = "--bench: expected 1.." + std::to_string(benchCount);
                return false;
            }
            out.bench = static_cast<int>(bench) - 1;
        } else if (arg == "--frames") {
            if (!needCount(out.frames)) return false;
        } else if (arg == "--warmup") {
            if (!needCount(out.warmup)) return false;
        } else if (arg == "--no-vsync") {
            out.vsync = false;
        } else if (arg == "--no-ui") {
            out.ui = false;
        } else if (arg == "--fixed-timestep") {
            out.fixedTimestep = true;
        } else if (arg == "--inject-input") {
            out.injectInput = true;
        } else if (arg == "--debug-graph-transients") {
            out.debugGraphTransients = true;
        } else if (arg == "--transient-test") {
            out.transientTest = true;
        } else if (arg == "--memory-stress") {
            if (!needCount(out.memoryStress)) return false;
        } else if (arg == "--simulate-pressure") {
            out.simulatePressure = true;
        } else if (arg == "--switch-every") {
            if (!needCount(out.switchEvery)) return false;
        } else if (arg == "--switch-sequence") {
            // F16 6.14a.d12: the benches --switch-every visits, in order and cyclically (1-based like --bench).
            const auto value = needValue();
            if (!value) return false;
            out.switchSequence.clear();
            size_t begin = 0;
            while (begin <= value->size()) {
                size_t end = value->find(',', begin);
                if (end == std::string_view::npos) end = value->size();
                u32 bench = 0;
                if (!parseU32(value->substr(begin, end - begin), bench) || bench < 1 || bench > static_cast<u32>(benchCount)) {
                    error = "--switch-sequence: expected a comma list of benches 1.." + std::to_string(benchCount) + ", got '" + std::string(*value) + "'";
                    return false;
                }
                out.switchSequence.push_back(bench - 1);
                begin = end + 1;
            }
        } else if (arg == "--resize-every") {
            if (!needCount(out.resizeEvery)) return false;
        } else if (arg == "--capture") {
            const auto value = needValue();
            if (!value) return false;
            out.capturePath = *value;
        } else if (arg == "--report") {
            const auto value = needValue();
            if (!value) return false;
            out.reportPath = *value;
        } else if (arg == "--report-frames") {
            const auto value = needValue();
            if (!value) return false;
            out.reportFramesPath = *value;
        } else if (arg == "--dump-graph") {
            const auto value = needValue();
            if (!value) return false;
            out.dumpGraphPath = *value;
        } else if (arg == "--debug-split-encoding") {
            out.debugSplitEncoding = true;
        } else if (arg == "--debug-async-compute") {
            out.debugAsyncCompute = true;
        } else if (arg == "--pipeline-archive") {
            if (!needString(out.pipelineArchivePath)) return false;
        } else if (arg == "--no-pipeline-archive") {
            out.noPipelineArchive = true;
        } else if (arg == "--debug-shader-log") {
            out.debugShaderLog    = true;
            out.noPipelineArchive = true; // archive descriptors come from the default library
        } else if (arg == "--harvest-pipelines") {
            if (!needString(out.harvestPipelinesPath)) return false;
        } else if (arg == "--pipeline-sync") {
            out.pipelineSync = true;
        } else if (arg == "--compile-qos") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "utility") {
                out.compileQosInteractive = false;
            } else if (*value == "interactive") {
                out.compileQosInteractive = true;
            } else {
                error = "--compile-qos: expected utility or interactive, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--pipeline-salt") {
            if (!needCount(out.pipelineSalt)) return false;
        } else if (arg == "--debug-mode") {
            if (!needCount(out.debugMode)) return false;
            if (out.debugMode > 2) {
                error = "--debug-mode: expected 0..2";
                return false;
            }
        } else if (arg == "--force-variant") {
            u32 variant = 0;
            if (!needCount(variant)) return false;
            out.forceVariant = variant; // range checked by the engine (generated table)
        } else if (arg == "--debug-flexible-pipelines") {
            out.debugFlexiblePipelines = true;
        } else if (arg == "--debug-pipeline-fallback") {
            out.debugPipelineFallback = true;
        } else if (arg == "--debug-material-module") {
            std::string v;
            if (!needString(v) || (v != "exact" && v != "fast" && v != "exact-all")) return false;
            out.debugMaterialModuleFast = v == "fast";
            out.debugMaterialModuleAll  = v == "exact-all";
        } else if (arg == "--debug-pipeline-xpc-fail") {
            if (!needCount(out.debugPipelineXpcFail)) return false;
        } else if (arg == "--debug-pipeline-delay") {
            if (!needCount(out.debugPipelineDelay)) return false; // F16 R7 (third closing review, item 2)
        } else if (arg == "--debug-pipeline-delay-scope") {
            std::string v; // F16.46 (WP UNION, TEST): which pipelines the delay selects
            if (!needString(v)) return false;
            if (v != "blend" && v != "union") { // review round 2 (D3): named, as every other value option
                error = "--debug-pipeline-delay-scope: expected blend or union, got '" + v + "'";
                return false;
            }
            out.debugPipelineDelayUnion = v == "union";
        } else if (arg == "--debug-blend-gate-lag") {
            if (!needCount(out.debugBlendGateLag)) return false; // F16 R7 residual review 1
        } else if (arg == "--debug-route-depth-unheld") {
            out.debugRouteDepthUnheld = true; // F16 R7 (ras-volume-toggle@deferral: R20's routed-volume deferral, TEST)
        } else if (arg == "--debug-compile-storm") {
            out.debugCompileStorm = true;
        } else if (arg == "--frame-trace") {
            if (!needString(out.frameTracePath)) return false;
        } else if (arg == "--shader-dir") {
            if (!needString(out.shaderDir)) return false;
        } else if (arg == "--debug-hot-reload") {
            if (!needString(out.debugHotReloadPath)) return false;
        } else if (arg == "--no-gpu-timing") {
            out.gpuTiming = false;
        } else if (arg == "--gpu-timing-unfused") {
            out.gpuTimingUnfused = true;
        } else if (arg == "--gpu-timing-serial") {
            out.gpuTimingSerial = true;
        } else if (arg == "--debug-gpu-cost") {
            if (!needCount(out.debugGpuCost)) return false;
        } else if (arg == "--gpu-capture") {
            out.gpuCapture = true;
        } else if (arg == "--gpu-capture-frame") {
            u32 frame = 0;
            if (!needCount(frame)) return false;
            out.gpuCaptureFrame = frame;
            out.gpuCapture = true;
        } else if (arg == "--gpu-capture-over") {
            const auto value = needValue();
            if (!value) return false;
            const std::string text(*value);
            char* end = nullptr;
            const float ms = std::strtof(text.c_str(), &end);
            if (text.empty() || end != text.c_str() + text.size() || !(ms > 0.0f)) {
                error = "--gpu-capture-over: expected a positive number of ms, got '" + std::string(*value) + "'";
                return false;
            }
            out.gpuCaptureOverMs = ms;
            out.gpuCapture = true;
        } else if (arg == "--gpu-capture-dir") {
            if (!needString(out.gpuCaptureDir)) return false;
        } else if (arg == "--gpu-capture-max") {
            if (!needCount(out.gpuCaptureMax)) return false;
        } else if (arg == "--overlay") {
            const auto value = needValue();
            if (!value) return false;
            bool found = false;
            for (const OverlayMode m : {OverlayMode::None, OverlayMode::Overdraw, OverlayMode::LightCount,
                                        OverlayMode::TileCost, OverlayMode::Timings}) {
                if (*value == overlayName(m)) {
                    out.overlay = m;
                    found = true;
                }
            }
            if (!found) {
                error = "--overlay: expected none, overdraw, lights, tilecost or timings, got '" +
                        std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--graph-scenario") {
            u32 n = 0;
            if (!needCount(n)) return false;
            out.graphScenario = n;
        } else if (arg == "--graph-scenario-size") {
            const auto value = needValue();
            if (!value) return false;
            const size_t x = value->find('x');
            u32 w = 0, h = 0;
            if (x == std::string_view::npos || !parseU32(value->substr(0, x), w) || !parseU32(value->substr(x + 1), h) ||
                w < 64 || h < 64 || w > 16384 || h > 16384) {
                error = "--graph-scenario-size: expected WxH (64..16384), got '" + std::string(*value) + "'";
                return false;
            }
            out.scenarioWidth  = w;
            out.scenarioHeight = h;
        } else if (arg == "--graph-scenario-work") {
            const auto value = needValue();
            if (!value) return false;
            const std::string text(*value);
            char* end = nullptr;
            const float work = std::strtof(text.c_str(), &end);
            if (text.empty() || end != text.c_str() + text.size() || !(work > 0.0f) || work > 64.0f) {
                error = "--graph-scenario-work: expected a factor in (0, 64], got '" + text + "'";
                return false;
            }
            out.scenarioWork = work;
        } else if (arg == "--graph-scenario-wide") {
            out.scenarioWide = true;
        } else if (arg == "--graph-scenario-no-async") {
            out.scenarioAsync = false;
        } else if (arg == "--graph-opt") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "off") out.graphOpt = GraphOptMode::Off;
            else if (*value == "greedy") out.graphOpt = GraphOptMode::Greedy;
            else if (*value == "plan") out.graphOpt = GraphOptMode::Plan;
            else {
                error = "--graph-opt: expected off, greedy or plan, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--graph-plan") {
            if (!needString(out.graphPlanPath)) return false;
        } else if (arg == "--gpu-driven") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "off") out.gpuDriven = GpuDrivenMode::Off;
            else if (*value == "on") out.gpuDriven = GpuDrivenMode::On;
            else {
                error = "--gpu-driven: expected off or on, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--instances") {
            if (!needCount(out.sceneInstances)) return false;
            if (out.sceneInstances < 1 || out.sceneInstances > 16777216) {
                error = "--instances: expected 1..16777216";
                return false;
            }
        } else if (arg == "--scene-meshes") {
            if (!needCount(out.sceneMeshes)) return false;
            if (out.sceneMeshes < 1 || out.sceneMeshes > 1024) {
                error = "--scene-meshes: expected 1..1024";
                return false;
            }
        } else if (arg == "--dynamic-cpu") {
            float pct = 0.0f;
            if (!needFloat(pct)) return false;
            if (pct < 0.0f || pct > 100.0f) {
                error = "--dynamic-cpu: expected a percentage in 0..100";
                return false;
            }
            out.dynamicCpuPercent = pct;
        } else if (arg == "--churn") {
            if (!needCount(out.churn)) return false;
        } else if (arg == "--scene-blend") {
            if (!needCount(out.sceneBlendEvery)) return false;
        } else if (arg == "--scene-burst") {
            if (!needCount(out.sceneBurst)) return false;
        } else if (arg == "--scene-burst-at") {
            if (!needCount(out.sceneBurstAt)) return false;
        } else if (arg == "--scene-burst-count") {
            if (!needCount(out.sceneBurstCount)) return false;
            if (out.sceneBurstCount == 0) { error = "--scene-burst-count: expected a count >= 1"; return false; }
        } else if (arg == "--scene-burst-every") {
            if (!needCount(out.sceneBurstEvery)) return false;
        } else if (arg == "--scene-burst-mesh") {
            if (!needCount(out.sceneBurstMesh)) return false;
        } else if (arg == "--scene-burst-material") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "random") out.sceneBurstMaterial = 0;
            else if (*value == "own") out.sceneBurstMaterial = 1;
            else if (*value == "none") out.sceneBurstMaterial = 2;
            else { error = "--scene-burst-material: expected own, none or random"; return false; }
        } else if (arg == "--scene-burst-motion") {
            out.sceneBurstMotion = true;
        } else if (arg == "--scene-static-hierarchy") {
            out.sceneStaticHierarchy = true;
        } else if (arg == "--scene-static-touch") {
            out.sceneStaticTouch = true;
        } else if (arg == "--cull-distance") {
            if (!needFloat(out.cullDistance)) return false;
            if (out.cullDistance < 0.0f) {
                error = "--cull-distance: expected a distance >= 0 (0 = off)";
                return false;
            }
        } else if (arg == "--cull-min-pixels") {
            if (!needFloat(out.cullMinPixels)) return false;
            if (out.cullMinPixels < 0.0f) {
                error = "--cull-min-pixels: expected a size >= 0 (0 = off)";
                return false;
            }
        } else if (arg == "--debug-gpu-scene") {
            if (!needCount(out.debugGpuScene)) return false;
        } else if (arg == "--debug-drop-drawable") {
            if (!needCount(out.debugDropDrawable)) return false;
        } else if (arg == "--debug-gpu-scene-corrupt") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "delta") out.debugGpuSceneCorrupt = SceneCorruption::Delta;
            else if (*value == "plane") out.debugGpuSceneCorrupt = SceneCorruption::Plane;
            else if (*value == "command") out.debugGpuSceneCorrupt = SceneCorruption::Command;
            else if (*value == "touch") out.debugGpuSceneCorrupt = SceneCorruption::Touch;
            else if (*value == "extension") out.debugGpuSceneCorrupt = SceneCorruption::Extension;
            else {
                error = "--debug-gpu-scene-corrupt: expected delta, plane, command, touch or extension, got '" +
                        std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--geometry-path") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "indexed") out.geometryPath = GeometryPath::Indexed;
            else if (*value == "mesh") out.geometryPath = GeometryPath::Mesh;
            else {
                error = "--geometry-path: expected indexed or mesh, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--meshlet-cull") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "off") out.meshletCull = MeshletCull::Off;
            else if (*value == "frustum") out.meshletCull = MeshletCull::Frustum;
            else if (*value == "two-phase") out.meshletCull = MeshletCull::TwoPhase;
            else {
                error = "--meshlet-cull: expected off, frustum or two-phase, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--hiz-path") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "auto") out.hizPath = HiZPath::Auto;
            else if (*value == "compute") out.hizPath = HiZPath::Compute;
            else if (*value == "sampler") out.hizPath = HiZPath::Sampler;
            else {
                error = "--hiz-path: expected compute, sampler or auto, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--force-family") {
            const auto value = needValue();
            if (!value) return false;
            if (*value != "apple9") {
                error = "--force-family: expected apple9 (capabilities can only be removed), got '" +
                        std::string(*value) + "'";
                return false;
            }
            out.forceApple9 = true;
        } else if (arg == "--debug-meshlets") {
            if (!needCount(out.debugMeshlets)) return false;
        } else if (arg == "--debug-meshlets-corrupt") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "id") out.debugMeshletsCorrupt = MeshletCorruption::Id;
            else if (*value == "depth") out.debugMeshletsCorrupt = MeshletCorruption::Depth;
            else if (*value == "count") out.debugMeshletsCorrupt = MeshletCorruption::Count;
            else if (*value == "tcount") out.debugMeshletsCorrupt = MeshletCorruption::TCount; // F16 ticket 03
            else if (*value == "ocount") out.debugMeshletsCorrupt = MeshletCorruption::OCount; // F16 closure (OIT5, review R1)
            else {
                error = "--debug-meshlets-corrupt: expected id, depth, count, tcount or ocount, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--rt") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "on") out.rtEnabled = true;
            else if (*value == "off") out.rtEnabled = false;
            else { error = "--rt: expected off or on"; return false; }
        } else if (arg == "--subsurface-mode") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "diffusion") out.subsurfaceMode = LaunchOptions::SubsurfaceMode::Diffusion;
            else if (*value == "rt-walk") out.subsurfaceMode = LaunchOptions::SubsurfaceMode::RtWalk;
            else { error = "--subsurface-mode: expected diffusion or rt-walk"; return false; }
        } else if (arg == "--subsurface-samples" || arg == "--subsurface-steps") {
            u32 count = 0;
            if (!needCount(count)) return false;
            if (count == 0 || count > 4096) { error = std::string(arg) + ": expected 1..4096"; return false; }
            if (arg == "--subsurface-samples") out.subsurfaceSamples = count; else out.subsurfaceSteps = count;
        } else if (arg == "--material-motion") {
            out.materialMotion = true;
        } else if (arg == "--debug-subsurface-history") {
            const auto value = needValue();
            if (!value) return false;
            if (*value != "reject-never" && *value != "normal") { error = "--debug-subsurface-history: expected reject-never or normal"; return false; }
            out.debugSubsurfaceHistoryNoReject = *value == "reject-never";
        } else if (arg == "--subsurface-accumulate") {
            const auto value = needValue();
            if (!value) return false;
            if (*value != "on" && *value != "off") { error = "--subsurface-accumulate: expected on or off"; return false; }
            out.subsurfaceAccumulate = *value == "on";
        } else if (arg == "--subsurface-history") {
            u32 count = 0;
            if (!needCount(count)) return false;
            if (count == 0 || count > 255) { error = "--subsurface-history: expected 1..255"; return false; }
            out.subsurfaceHistory = count;
        } else if (arg == "--debug-subsurface-di-diffuse") {
            const auto value = needValue();
            if (!value) return false;
            if (*value != "keep" && *value != "drop") { error = "--debug-subsurface-di-diffuse: expected keep or drop"; return false; }
            out.debugSubsurfaceDiDiffuse = *value == "keep";
        } else if (arg == "--subsurface-walk-shadows" || arg == "--debug-subsurface-walk-lights") {
            const auto value = needValue();
            if (!value) return false;
            if (*value != "on" && *value != "off") { error = std::string(arg) + ": expected on or off"; return false; }
            if (arg == "--subsurface-walk-shadows") out.subsurfaceWalkShadows = *value == "on" ? 1 : 0;
            else out.debugSubsurfaceWalkLights = *value == "on";
        } else if (arg == "--atmosphere" || arg == "--fog" || arg == "--clouds") {
            auto v=needValue();if(!v)return false;if(*v!="on"&&*v!="off"){error=std::string(arg)+": expected on or off";return false;}
            if(arg=="--atmosphere")out.atmosphere=*v=="on";else if(arg=="--fog")out.fog=*v=="on";else out.clouds=*v=="on";
        } else if (arg == "--cloud-full-rate") {out.cloudFullRate=true;
        } else if (arg == "--day-length") {
            if(!needFloat(out.atmoDayLength)||out.atmoDayLength<=0){error="--day-length: seconds >0";return false;}
        } else if (arg == "--start-hour") {
            if(!needFloat(out.atmoStartHour)||out.atmoStartHour<0||out.atmoStartHour>=24){error="--start-hour: expected0..24";return false;}
        } else if (arg == "--time-jump-every") {if(!needCount(out.timeJumpEveryN))return false;
        } else if (arg == "--atmo-freeze-clock") {out.atmoFreezeClock=true;
        } else if (arg == "--ssr-rough-steps") {
            if(!needCount(out.ssrRoughSteps)||out.ssrRoughSteps<2||out.ssrRoughSteps>512){error="--ssr-rough-steps: expected 2..512";return false;}
        } else if (arg == "--ao-rays") {
            if(!needCount(out.aoRays)||out.aoRays<1||out.aoRays>64){error="--ao-rays: expected 1..64";return false;}
        } else if (arg == "--ddgi-denoise") {
            const auto value=needValue();if(!value)return false;
            if(*value=="on")out.ddgiDenoise=true;else if(*value=="off")out.ddgiDenoise=false;else{error="--ddgi-denoise: expected on|off";return false;}
        } else if (arg == "--reflection-boost-samples") {
            if(!needCount(out.reflectionBoostSamples)||out.reflectionBoostSamples<1||out.reflectionBoostSamples>8){error="--reflection-boost-samples: expected 1..8";return false;}
        } else if (arg == "--reflection-boost-roughness") {
            if(!needFloat(out.reflectionBoostRoughness)||!(out.reflectionBoostRoughness>=0&&out.reflectionBoostRoughness<=1)){error="--reflection-boost-roughness: expected [0,1]";return false;}
        } else if (arg == "--reflection-boost-frames") {
            if(!needCount(out.reflectionBoostFrames)||out.reflectionBoostFrames>64){error="--reflection-boost-frames: expected 0..64";return false;}
        } else if (arg == "--specular-max-history") {
            if(!needCount(out.specularMaxHistory)||out.specularMaxHistory<1||out.specularMaxHistory>256){error="--specular-max-history: expected 1..256";return false;}
        } else if (arg == "--ao-atrous-iterations") {
            if(!needCount(out.aoAtrousIterations)||out.aoAtrousIterations<1||out.aoAtrousIterations>5){error="--ao-atrous-iterations: expected 1..5";return false;}
        } else if (arg == "--specular-atrous-iterations") {
            if(!needCount(out.specularAtrousIterations)||out.specularAtrousIterations<1||out.specularAtrousIterations>5){error="--specular-atrous-iterations: expected 1..5";return false;}
        } else if (arg == "--reflection-regularization-scale") {
            if(!needFloat(out.reflectionRegularizationScale)||!(out.reflectionRegularizationScale>=1&&out.reflectionRegularizationScale<=100)){
                error="--reflection-regularization-scale: expected [1,100]";return false;}
        } else if (arg == "--atmo-scattering-scale") {
            if(!needFloat(out.atmoScatteringScale)||!(out.atmoScatteringScale>0&&out.atmoScatteringScale<=100)){error="--atmo-scattering-scale: expected (0,100]";return false;}
        } else if (arg == "--atmo-ozone-scale") {
            if(!needFloat(out.atmoOzoneScale)||!(out.atmoOzoneScale>=0&&out.atmoOzoneScale<=100)){error="--atmo-ozone-scale: expected [0,100]";return false;}
        } else if (arg == "--atmo-mie-g") {
            if(!needFloat(out.atmoMieG)||!(std::abs(out.atmoMieG)<0.99f)){error="--atmo-mie-g: expected (-0.99,0.99)";return false;}
        } else if (arg == "--atmo-ground-albedo") {
            if(!needFloat(out.atmoGroundAlbedo)||!(out.atmoGroundAlbedo>=0&&out.atmoGroundAlbedo<=1)){error="--atmo-ground-albedo: expected [0,1]";return false;}
        } else if (arg == "--planet-camera-height") {
            if(!needFloat(out.planetCameraHeight)||out.planetCameraHeight<0){error="--planet-camera-height: metres >=0";return false;}
        } else if (arg == "--reflections") {
            auto v=needValue();if(!v)return false;
            if(*v=="off")out.reflections=ReflectionMode::Off;else if(*v=="ssr")out.reflections=ReflectionMode::SSR;
            else if(*v=="rt")out.reflections=ReflectionMode::RT;else if(*v=="probes")out.reflections=ReflectionMode::Probes;
            else{error="--reflections: expected off, ssr, rt or probes";return false;}
        } else if (arg == "--ao") {
            auto v=needValue();if(!v)return false;
            if(*v=="off")out.ao=AoMode::Off;else if(*v=="gtao")out.ao=AoMode::GTAO;else if(*v=="rtao")out.ao=AoMode::RTAO;
            else{error="--ao: expected off, gtao or rtao";return false;}
        } else if (arg == "--lighting-denoise") {
            auto v=needValue();if(!v)return false;
            if(*v=="off")out.lightingDenoise=LightingDenoiseMode::Off;else if(*v=="custom")out.lightingDenoise=LightingDenoiseMode::Custom;
            else if(*v=="metalfx")out.lightingDenoise=LightingDenoiseMode::MetalFX;
            else{error="--lighting-denoise: expected off, custom or metalfx";return false;}
        } else if (arg == "--lighting-denoise-energy") {
            auto v=needValue();if(!v)return false;
            if(*v=="on")out.lightingDenoiseEnergy=true;else if(*v=="off")out.lightingDenoiseEnergy=false;
            else{error="--lighting-denoise-energy: expected on or off";return false;}
        } else if (arg == "--ao-radius") {
            if(!needFloat(out.aoRadius)||out.aoRadius<=0||out.aoRadius>100){error="--ao-radius: expected world metres in (0,100]";return false;}
        } else if (arg == "--reflection-bounces") {
            if(!needCount(out.reflectionBounces)||out.reflectionBounces>3){error="--reflection-bounces: expected 0..3";return false;}
        } else if (arg == "--reflection-samples") {
            if(!needCount(out.reflectionSamples)||out.reflectionSamples<1||out.reflectionSamples>8){error="--reflection-samples: expected1..8";return false;}
        } else if (arg == "--reflection-probe") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--reflection-probe: expected cooked path";return false;}out.reflectionProbePath=*v;
        } else if (arg == "--reflection-capture-probe") {out.reflectionCaptureProbe=true;
        } else if (arg == "--shadows") {
            auto v = needValue(); if (!v) return false;
            if (*v == "off") out.shadows = ShadowMode::Off;
            else if (*v == "csm") out.shadows = ShadowMode::CSM;
            else if (*v == "rt") out.shadows = ShadowMode::RT;
            else { error = "--shadows: expected off, csm or rt"; return false; }
        } else if (arg == "--contact-shadows" || arg == "--shadow-cache") {
            auto v = needValue(); if (!v) return false;
            if (*v != "off" && *v != "on") { error = std::string(arg) + ": expected off or on"; return false; }
            (arg == "--contact-shadows" ? out.contactShadows : out.shadowCache) = *v == "on";
        } else if (arg == "--lighting") {
            auto v = needValue(); if (!v) return false;
            if (*v == "legacy") out.directLighting = DirectLightingMode::Legacy;
            else if (*v == "brute") out.directLighting = DirectLightingMode::BruteForce;
            else if (*v == "clustered") out.directLighting = DirectLightingMode::Clustered;
            else if (*v == "restir") out.directLighting = DirectLightingMode::ReSTIR;
            else { error = "--lighting: expected legacy, brute, clustered or restir"; return false; }
        } else if (arg == "--gi") {
            auto v = needValue(); if (!v) return false;
            if (*v == "off") out.gi = GiMode::Off;
            else if (*v == "ddgi") out.gi = GiMode::DDGI;
            else if (*v == "cache") out.gi = GiMode::Cache;
            else if (*v == "restir") out.gi = GiMode::ReSTIR;
            else { error = "--gi: expected off, ddgi, cache or restir"; return false; }
        } else if (arg == "--local-light-count") {
            if (!needCount(out.localLightCount) || out.localLightCount > 16384) { error = "--local-light-count: max16384"; return false; }
        } else if (arg == "--area-lights") {
            out.areaLights = true;
        } else if (arg == "--stationary-lights") {
            out.stationaryLights = true;
        } else if (arg == "--lighting-preset") {
            auto v = needValue(); if (!v) return false;
            if (*v != "full" && *v != "reduced") { error = "--lighting-preset: expected full or reduced"; return false; }
            out.reducedLighting = *v == "reduced";
        } else if (arg == "--shadow-map-size") {
            if (!needCount(out.shadowMapResolution)) return false;
        } else if (arg == "--shadow-transmittance-divisor") {
            if (!needCount(out.shadowTransmittanceDivisor)) return false;
            if (out.shadowTransmittanceDivisor != 1 && out.shadowTransmittanceDivisor != 2 && out.shadowTransmittanceDivisor != 4) {
                error = "--shadow-transmittance-divisor: expected 1, 2 or 4"; return false;
            }
        } else if (arg == "--lighting-seed") {
            if (!needCount(out.lightingSeed)) return false;
        } else if (arg == "--lighting-candidates") {
            if (!needCount(out.lightingCandidates)) return false;
        } else if (arg == "--lighting-spatial-samples") {
            if (!needCount(out.lightingSpatialSamples)) return false;
        } else if (arg == "--gi-probe-anchor") {
            auto v=needValue();if(!v)return false;std::string text(*v);const char* next=text.c_str();
            for(u32 i=0;i<3;++i){char* end=nullptr;out.giAnchor[i]=std::strtof(next,&end);if(end==next||!std::isfinite(out.giAnchor[i])||(i<2?*end!=',':*end!=0)){error="--gi-probe-anchor: expected finite X,Y,Z";return false;}next=end+1;}
            out.giProbeAnchor=true;
        } else if (arg == "--gi-spacing") {
            if(!needFloat(out.giSpacing)||out.giSpacing<=0){error="--gi-spacing: expected metres >0";return false;}
        } else if (arg == "--gi-grid") {
            auto v=needValue();if(!v)return false;size_t start=0;
            for(u32 i=0;i<3;++i){const auto end=v->find('x',start);const auto text=v->substr(start,end==std::string_view::npos?v->size()-start:end-start);
                if(!parseU32(text,out.giGrid[i])||out.giGrid[i]<2||out.giGrid[i]>32||(i<2?end==std::string_view::npos:end!=std::string_view::npos)){error="--gi-grid: expected 2..32 x 2..32 x 2..32";return false;}start=end+1;}
        } else if (arg == "--gi-rays") {
            if (!needCount(out.giRays)) return false;
        } else if (arg == "--reflection-scene") {
            auto v=needValue();if(!v)return false;if(!ReflectionValidation::validScenario(*v)){error="--reflection-scene: unknown scenario";return false;}out.reflectionScene=*v;
        } else if (arg == "--material-scenario") {
            auto v=needValue();if(!v)return false;
            if(!MaterialValidation::validScenario(*v)&&!TransmissionValidation::validScenario(*v)&&!isTransparencyBenchScenario(*v)&&!isParticleBenchScenario(*v)&&!isDecalBenchScenario(*v)&&!TransmissiveShadowValidation::validScenario(*v)&&!GlassReceiverValidation::validScenario(*v)&&!ChessFixture::validScenario(*v)&&!TerrainFixture::validScenario(*v)){error="--material-scenario: unknown scenario";return false;}out.materialScene=*v;
        } else if (arg == "--transmission-motion") {
            out.transmissionMotion = true;
        } else if (arg == "--resolve-features") {
            const auto v = needValue();
            if (!v) return false;
            if (*v == "all") out.resolveFeaturesAll = true;
            else if (*v == "union") out.resolveFeaturesAll = false;
            else { error = "--resolve-features: expected union or all"; return false; }
        } else if (arg == "--debug-class-drop-lobes") {
            if (!needCount(out.debugClassDropLobes)) return false;
            if (out.debugClassDropLobes > 0x1FFu) { error = "--debug-class-drop-lobes: expected a lobe mask up to 511"; return false; }
        } else if (arg == "--debug-class-budget") {
            if (!needCount(out.debugClassBudget)) return false;
            if (out.debugClassBudget < 1 || out.debugClassBudget > 16) { error = "--debug-class-budget: expected 1..16"; return false; }
        } else if (arg == "--export-class-manifest") {
            if (!needString(out.exportClassManifest)) return false;
        } else if (arg == "--material-toggle-every") {
            if (!needCount(out.materialToggleEvery)) return false;
        } else if (arg == "--lighting-scene") {
            auto v=needValue();if(!v)return false;
            if(!LightingValidation::validScenario(*v)){error="--lighting-scene: unknown analytic scenario";return false;}out.lightingScene=*v;
        } else if (arg == "--denoised-fixture") {
            auto v=needValue();if(!v)return false;
            if(*v!="constant"&&*v!="impulse"&&*v!="channels"&&*v!="lifecycle"&&*v!="wide-hdr"){error="--denoised-fixture: expected constant, impulse, channels, lifecycle or wide-hdr";return false;}out.denoisedFixture=*v;
        } else if (arg == "--denoised-fixture-output") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--denoised-fixture-output: expected output directory";return false;}out.denoisedFixtureOutput=*v;
        } else if (arg == "--denoised-fixture-prewarm-ms") {
            fixturePrewarmSpecified=true;
            if(!needCount(out.denoisedFixturePrewarmMs)||!out.denoisedFixturePrewarmMs||out.denoisedFixturePrewarmMs>120000){error="--denoised-fixture-prewarm-ms: expected 1..120000";return false;}
        } else if (arg == "--denoised-fixture-pre-exposed") {
            out.denoisedFixturePreExposed=true;
        } else if (arg == "--legacy-environment") {
            out.legacyEnvironment=true;
        } else if (arg == "--debug-probe-no-parallax") {
            out.debugProbeNoParallax=true;
        } else if (arg == "--metalfx-native-diagnostic") {
            out.metalfxNativeDiagnostic=true;
        } else if (arg == "--denoised-fixture-auto-exposure") {
            out.denoisedFixtureAutoExposure=true;
        } else if (arg == "--denoised-fixture-manual-exposure-control") {
            out.denoisedFixtureManualExposureControl=true;
        } else if (arg == "--fog-homogeneous") {
            out.fogHomogeneous=true;
        } else if (arg == "--fog-height-fixture") {
            if(!needFloat(out.fogFixtureFalloff)||!(out.fogFixtureFalloff>0&&out.fogFixtureFalloff<=1)){error="--fog-height-fixture: falloff per metre in (0,1]";return false;}
        } else if (arg == "--fog-density") {
            if(!needFloat(out.fogDensity)||!(out.fogDensity>0&&out.fogDensity<=1)){error="--fog-density: extinction per metre in (0,1]";return false;}
        } else if (arg == "--fog-height-falloff") {
            if(!needFloat(out.fogHeightFalloff)||!(out.fogHeightFalloff>=0&&out.fogHeightFalloff<=1)){error="--fog-height-falloff: per metre in [0,1]";return false;}
        } else if (arg == "--fog-far") {
            if(!needFloat(out.fogFar)||!(out.fogFar>1&&out.fogFar<=10000)){error="--fog-far: metres in (1,10000]";return false;}
        } else if (arg == "--cloud-march-steps") {
            if(!needCount(out.cloudMarchSteps)||out.cloudMarchSteps<1||out.cloudMarchSteps>512){error="--cloud-march-steps: expected 1..512";return false;}
        } else if (arg == "--fog-history") {
            auto v=needValue();if(!v)return false;if(*v!="on"&&*v!="off"){error="--fog-history: expected on or off";return false;}out.fogHistory=*v=="on";
        } else if (arg == "--fog-local-samples") {
            if(!needCount(out.fogLocalSamples)||out.fogLocalSamples<1||out.fogLocalSamples>16){error="--fog-local-samples: expected 1..16";return false;}
        } else if (arg == "--fog-grid") {
            auto v=needValue();if(!v)return false;unsigned x=0,y=0,z=0;char a=0,b=0,tail=0;
            if(std::sscanf(std::string(*v).c_str(),"%u%c%u%c%u%c",&x,&a,&y,&b,&z,&tail)!=5||a!='x'||b!='x'||x<2||y<2||z<2||x>256||y>256||z>128){
                error="--fog-grid: expected XxYxZ with X,Y in 2..256 and Z in 2..128";return false;}
            out.fogGrid[0]=x;out.fogGrid[1]=y;out.fogGrid[2]=z;
        } else if (arg == "--camera-climb") {
            if(!needFloat(out.cameraClimb)||!std::isfinite(out.cameraClimb)||std::abs(out.cameraClimb)>10000){error="--camera-climb: m/s in [-10000,10000]";return false;}
        } else if (arg == "--camera-pitch") {
            if(!needFloat(out.cameraPitch)||!(std::abs(out.cameraPitch)<=85)){error="--camera-pitch: degrees in [-85,85]";return false;}
        } else if (arg == "--camera-yaw-rate") {
            if(!needFloat(out.cameraYawRate)||!(std::abs(out.cameraYawRate)<=720)){error="--camera-yaw-rate: degrees per second in [-720,720]";return false;}
        } else if (arg == "--camera-aim-sun") {
            if(!needFloat(out.cameraAimSun)||!(std::abs(out.cameraAimSun)<=60)){error="--camera-aim-sun: pitch offset degrees in [-60,60]";return false;}
        } else if (arg == "--volume-oracle") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--volume-oracle: expected output directory";return false;}out.volumeOracle=*v;
        } else if (arg == "--debug-volume-corrupt") {
            auto v=needValue();if(!v)return false;
            if(*v=="units")out.debugVolumeCorrupt=1;else if(*v=="history")out.debugVolumeCorrupt=2;
            else if(*v=="light")out.debugVolumeCorrupt=3;else if(*v=="lut")out.debugVolumeCorrupt=4;
            else if(*v=="moon")out.debugVolumeCorrupt=VOLUME_CORRUPT_MOON;
            else if(*v=="stale-fog")out.debugVolumeCorrupt=VOLUME_CORRUPT_STALE_FOG;
            else if(*v=="cloud-edge")out.debugVolumeCorrupt=VOLUME_CORRUPT_CLOUD_EDGE;
            else{error="--debug-volume-corrupt: expected units, history, light, lut, moon, stale-fog or cloud-edge";return false;}
        } else if (arg == "--debug-reflection-corrupt") {
            auto v=needValue();if(!v)return false;
            if(*v=="history")out.debugReflectionCorrupt=1;else if(*v=="motion")out.debugReflectionCorrupt=2;else if(*v=="normal")out.debugReflectionCorrupt=3;
            else{error="--debug-reflection-corrupt: expected history, motion or normal";return false;}
        } else if (arg == "--capture-linear" || arg == "--capture-linear-sequence") {
            auto v=needValue();if(!v || v->empty() || v->starts_with("--")){error=std::string(arg)+": expected path";return false;}
            (arg=="--capture-linear"?out.captureLinear:out.captureLinearSequence)=*v;
        } else if (arg == "--capture-linear-signal") {
            auto v=needValue();if(!v)return false;
            if(*v=="hdr")out.captureLinearSignal=0;
            else if(*v=="indirect-diffuse")out.captureLinearSignal=1;
            else if(*v=="direct")out.captureLinearSignal=2;
            else if(*v=="shadow")out.captureLinearSignal=3;
            else if(*v=="shadow-position")out.captureLinearSignal=4;
            else if(*v=="shadow-normal")out.captureLinearSignal=5;
            else if(*v=="specular")out.captureLinearSignal=6;else if(*v=="ao")out.captureLinearSignal=7;
            else if(*v=="indirect-diffuse-filtered")out.captureLinearSignal=8;else if(*v=="ao-filtered")out.captureLinearSignal=9;else if(*v=="specular-filtered")out.captureLinearSignal=10;
            else if(*v=="cloud-transmittance")out.captureLinearSignal=11;
            else if(*v=="reactive")out.captureLinearSignal=12;
            else if(const auto f16Signal=f16CaptureSignalId(*v))out.captureLinearSignal=*f16Signal; // F16 ticket 03: ids 13-20
            else if(const auto f17Signal=f17CaptureSignalId(*v))out.captureLinearSignal=*f17Signal; // F17 ticket 03a: ids 21-28 and the post-before words
            else{error="--capture-linear-signal: expected hdr, indirect-diffuse, indirect-diffuse-filtered, direct, shadow, shadow-position, shadow-normal, specular, specular-filtered, ao, ao-filtered, reactive, opaque, opaque-pyramid, opaque-depth, guide-albedo, guide-normal, guide-material, guide-emission, resolve-normal, post-input, post-dof, post-motion-blur, post-bloom, post-coc, post-blur-vector, post-blur-tiles, post-display, post-before-dof, post-before-motion-blur, post-before-bloom or post-before-display";return false;}
        } else if (arg == "--export-reference-frame") {
            if(!needCount(out.exportReferenceFrame))return false;
        } else if (arg == "--capture-linear-frame") {
            if(!needCount(out.captureLinearFrame))return false;
        } else if (arg == "--capture-linear-accumulate") {
            if(!needCount(out.captureLinearAccumulate))return false;
            if(out.captureLinearAccumulate==0){error="--capture-linear-accumulate: expected a positive frame count";return false;}
        } else if (arg == "--export-reference") {
            auto v = needValue(); if (!v || v->empty() || v->starts_with("--")) {
                error = "--export-reference: expected output directory"; return false;
            }
            out.exportReference = *v;
        } else if (arg == "--debug-lighting") {
            if (!needCount(out.debugLighting)) return false;
        } else if (arg == "--debug-lobe-guide") {
            if (!needCount(out.debugLobeGuide)) return false;
        } else if (arg == "--debug-transmission-both-branches") {
            out.debugTransmissionBothBranches = true;
        } else if (arg == "--debug-lobe-guide-corrupt") {
            out.debugLobeGuideCorrupt = true;
        } else if (arg == "--debug-lobe-guide-no-rog") {
            out.debugLobeGuideNoRog = true;
        } else if (arg == "--debug-lobe-guide-delay") {
            out.debugLobeGuideDelay = true;
        } else if (arg == "--debug-lobe-guide-dump") {
            auto v = needValue();
            if (!v || v->empty() || v->starts_with("--")) { error = "--debug-lobe-guide-dump: expected a file path"; return false; }
            out.debugLobeGuideDump = std::string(*v);
        } else if (arg == "--debug-gi-no-visibility") {
            out.debugGiNoVisibility=true;
        } else if (arg == "--debug-transmittance-inject") {
            out.debugTransmittanceInject = true;
        } else if (arg == "--debug-transmittance-dedup") {
            auto v = needValue(); if (!v) return false;
            if (*v == "on") out.debugTransmittanceDedup = true;
            else if (*v == "off") out.debugTransmittanceDedup = false;
            else { error = "--debug-transmittance-dedup: expected on or off"; return false; }
        } else if (arg == "--debug-transmittance-map") {
            auto v = needValue(); if (!v) return false;
            if (*v == "on") out.debugTransmittanceMap = true;
            else if (*v == "off") out.debugTransmittanceMap = false;
            else { error = "--debug-transmittance-map: expected on or off"; return false; }
        } else if (arg == "--debug-glass-tint") {
            auto v = needValue(); if (!v) return false;
            if (*v == "entry") out.debugGlassTintCameraOnly = false;
            else if (*v == "camera") out.debugGlassTintCameraOnly = true;
            else { error = "--debug-glass-tint: expected entry or camera"; return false; }
        } else if (arg == "--debug-receiver-own") {
            auto v = needValue(); if (!v) return false;
            if (*v == "on") out.debugReceiverOwn = true;
            else if (*v == "off") out.debugReceiverOwn = false;
            else { error = "--debug-receiver-own: expected on or off"; return false; }
        } else if (arg == "--debug-csm-plane") { // F16.46 (WP CSM, D11): off = the F15 CSM tap rule (negative control)
            auto v = needValue(); if (!v) return false;
            if (*v == "on") out.debugCsmPlane = true;
            else if (*v == "off") out.debugCsmPlane = false;
            else { error = "--debug-csm-plane: expected on or off"; return false; }
        } else if (arg == "--debug-gi-corrupt") {
            auto v=needValue();if(!v)return false;
            if(*v=="cache")out.debugGiCorrupt=1;else if(*v=="probe")out.debugGiCorrupt=2;else if(*v=="pdf")out.debugGiCorrupt=3;
            else{error="--debug-gi-corrupt: expected cache, probe or pdf";return false;}
        } else if (arg == "--debug-lighting-corrupt") {
            auto v = needValue(); if (!v) return false;
            if (*v == "bias") out.debugLightingCorrupt = 1;
            else if (*v == "caster") out.debugLightingCorrupt = 2;
            else if (*v == "history") out.debugLightingCorrupt = 3;
            else if (*v == "cache") out.debugLightingCorrupt = 4;
            else if (*v == "pdf") out.debugLightingCorrupt = 5;
            else if (*v == "light") out.debugLightingCorrupt = 6;
            else if (*v == "overflow") out.debugLightingCorrupt = 7;
            else { error = "--debug-lighting-corrupt: expected bias, caster, history, cache, pdf, light or overflow"; return false; }
        } else if (arg == "--rt-tlas-rebuild-every") {
            if (!needCount(out.rtTlasRebuildEvery)) return false;
            rtSettingsSpecified = true;
        } else if (arg == "--rt-proxy") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "manifest") out.rtProxyManifest = true;
            else if (*value == "off") out.rtProxyManifest = false;
            else { error = "--rt-proxy: expected off or manifest"; return false; }
        } else if (arg == "--rt-proxy-manifest") {
            const auto value = needValue();
            if (!value) return false;
            if (value->empty() || value->starts_with("--")) {
                error = "--rt-proxy-manifest requires a non-empty file path";
                return false;
            }
            out.rtProxyManifestPath = *value;
            rtSettingsSpecified = true;
        } else if (arg == "--material-overrides") {
            const auto value = needValue();
            if (!value) return false;
            if (value->empty() || value->starts_with("--")) {
                error = "--material-overrides requires a non-empty file path";
                return false;
            }
            // F15.1 (ticket 05): the scene viewer applies the file after the glTF loads,
            // before the scene store mirrors the library (records reach the GPU as deltas).
            out.materialOverridesPath = std::string(*value);
        } else if (arg == "--terrain-textures") {
            const auto value = needValue();
            if (!value) return false;
            if (value->empty() || value->starts_with("--")) {
                error = "--terrain-textures requires a directory";
                return false;
            }
            out.terrainTexturesPath = std::string(*value);
        } else if (arg == "--corpus-rig") {
            // F15.3 (ticket 22): the declared Phosphor rig of the Khronos corpus run, camera yaw,pitch in degrees around the model bounds.
            const auto value = needValue();
            if (!value) return false;
            const size_t comma = value->find(',');
            const std::string text(*value);
            char* end = nullptr;
            const float yaw = std::strtof(text.c_str(), &end);
            if (comma == std::string_view::npos || end != text.c_str() + comma) {
                error = "--corpus-rig: expected YAW,PITCH in degrees";
                return false;
            }
            const float pitch = std::strtof(text.c_str() + comma + 1, &end);
            if (*end != 0 || !std::isfinite(yaw) || !std::isfinite(pitch) || std::abs(yaw) > 360 || std::abs(pitch) > 85) {
                error = "--corpus-rig: expected YAW,PITCH with |yaw| <= 360 and |pitch| <= 85 degrees";
                return false;
            }
            out.corpusRig = true;
            out.corpusYaw = yaw;
            out.corpusPitch = pitch;
        } else if (arg == "--debug-rt") {
            if (!needCount(out.debugRt)) return false;
            rtSettingsSpecified = true;
        } else if (arg == "--debug-rt-proxy-transition") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "mask") out.debugRtProxyTransition = RtProxyTransition::Mask;
            else if (*value == "emissive") out.debugRtProxyTransition = RtProxyTransition::Emissive;
            else if (*value == "reassign") out.debugRtProxyTransition = RtProxyTransition::Reassign;
            else if (*value == "full-upload") out.debugRtProxyTransition = RtProxyTransition::FullUpload;
            else { error = "--debug-rt-proxy-transition: expected mask, emissive, reassign or full-upload"; return false; }
            rtSettingsSpecified = true;
        } else if (arg == "--debug-rt-deform") {
            out.debugRtDeform = true;
            rtSettingsSpecified = true;
        } else if (arg == "--debug-rt-corrupt") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "transform") out.debugRtCorrupt = RtCorruption::Transform;
            else if (*value == "mask") out.debugRtCorrupt = RtCorruption::Mask;
            else if (*value == "blas") out.debugRtCorrupt = RtCorruption::Blas;
            else { error = "--debug-rt-corrupt: expected transform, mask or blas"; return false; }
            rtSettingsSpecified = true;
        } else if (arg == "--rt-probe") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "primary") out.rtProbe = RtProbe::Primary;
            else if (*value == "shadow") out.rtProbe = RtProbe::Shadow;
            else if (*value == "ao") out.rtProbe = RtProbe::AO;
            else if (*value == "diffuse") out.rtProbe = RtProbe::Diffuse;
            else { error = "--rt-probe: expected primary, shadow, ao or diffuse"; return false; }
            rtSettingsSpecified = true;
        } else if (arg == "--debug-view") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "none") out.debugView = MeshletDebugView::None;
            else if (*value == "meshlets") out.debugView = MeshletDebugView::Meshlets;
            else if (*value == "cull") out.debugView = MeshletDebugView::Cull;
            else if (*value == "hiz") out.debugView = MeshletDebugView::HiZ;
            else if (*value == "rt") out.debugView = MeshletDebugView::RT;
            else {
                error = "--debug-view: expected none, meshlets, cull, hiz or rt, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--debug-hiz-level") {
            if (!needCount(out.debugHiZLevel)) return false;
            if (out.debugHiZLevel > 15) {
                error = "--debug-hiz-level: expected 0..15";
                return false;
            }
        } else if (arg == "--meshlet-builder") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "standard") out.meshletSpatial = false;
            else if (*value == "spatial") out.meshletSpatial = true;
            else {
                error = "--meshlet-builder: expected standard or spatial, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--meshlet-max-vertices" || arg == "--meshlet-max-triangles") {
            u32& target = arg == "--meshlet-max-vertices" ? out.meshletMaxVertices : out.meshletMaxTriangles;
            if (!needCount(target)) return false;
            const u32 lo = arg == "--meshlet-max-vertices" ? 3u : 1u;
            if (target < lo || target > 128) {
                error = std::string(arg) + ": expected " + std::to_string(lo) + "..128 (mesh shader output limit)";
                return false;
            }
        } else if (arg == "--capture-sequence") {
            if (!needString(out.captureSequence))
                return false;
        } else if (arg == "--capture-every") {
            if (!needCount(out.captureEvery))
                return false;
            if (out.captureEvery == 0) {
                error = "--capture-every must be positive";
                return false;
            }
        } else if (arg == "--temporal-script") {
            out.temporalScript = true;
        } else if (arg == "--exposure-script") {
            out.exposureScript = true;
        } else if (arg == "--offscreen") {
            out.offscreen = true;
        } else if (arg == "--frames-in-flight") {
            if (!needCount(out.framesInFlight))
                return false;
            if (out.framesInFlight < 1 || out.framesInFlight > 3) {
                error = "--frames-in-flight: expected 1..3";
                return false;
            }
        } else if (arg == "--debug-motion-scale") {
            if (!needFloat(out.debugMotionScale))
                return false;
            if (std::abs(out.debugMotionScale) > 2) {
                error = "--debug-motion-scale: expected -2..2";
                return false;
            }
        } else if (arg == "--debug-jitter-variant") {
            if (!needCount(out.jitterVariant))
                return false;
            if (out.jitterVariant > 3) {
                error = "--debug-jitter-variant: expected 0..3";
                return false;
            }
        } else if (arg == "--debug-feedback-delay-ms") {
            if (!needCount(out.feedbackDelayMs))
                return false;
            if (out.feedbackDelayMs > 1000) {
                error = "Feedback delay is limited to 1000 ms";
                return false;
            }
        } else if (arg == "--debug-feedback-error") {
            if (!needCount(out.feedbackFailFrame))
                return false;
        } else if (arg == "--output") {
            const auto value = needValue();
            if (!value)
                return false;
            out.post = true;
            if (*value == "sdr")
                out.displayOutput = 0;
            else if (*value == "edr")
                out.displayOutput = 1;
            else if (*value == "auto")
                out.displayOutput = 2;
            else {
                error = "--output: expected sdr, edr or auto";
                return false;
            }
        } else if (arg == "--tile-resolve") {
            out.tileResolve = true;
            out.visibility = true;
            out.materialBinning = false;
        } else if (arg == "--adaptive-shading") {
            out.adaptiveShading = true;
            out.visibility = true;
            out.materialBinning = false;
        } else if (arg == "--debug-adaptive-no-history") {
            out.debugAdaptiveNoHistory = true;
        } else if (arg == "--debug-upscaler-reset") {
            out.debugUpscalerReset = true;
            out.post = true;
        } else if (arg == "--debug-visibility") {
            out.debugVisibility = true;
            out.visibility = true;
        } else if (arg == "--debug-exposure-corrupt") {
            out.debugExposureCorrupt = true;
            out.post = true;
        } else if (arg == "--debug-motion-corrupt") {
            out.debugMotionCorrupt = true;
        } else if (arg == "--debug-guide-corrupt") {
            out.debugGuideCorrupt = true;
        } else if (arg == "--debug-history-corrupt") {
            out.debugHistoryCorrupt = true;
        } else if (arg == "--debug-post-curves") {
            out.debugPostCurves = true;
            out.post = true;
        } else if (arg == "--debug-post-curves-corrupt") {
            out.debugPostCurvesCorrupt = true;
        } else if (arg == "--debug-neutral-mip-bias") {
            out.debugNeutralMipBias = true;
            out.post = true;
        } else if (arg == "--post") {
            out.post = true;
        } else if (arg == "--upscaler") {
            const auto value = needValue();
            if (!value)
                return false;
            out.post = true;
            if (*value == "temporal")
                out.temporalUpscale = true;
            else if (*value == "native")
                out.temporalUpscale = false;
            else {
                error = "--upscaler: expected native or temporal";
                return false;
            }
        } else if (arg == "--auto-exposure") {
            out.autoExposure = true;
            out.post = true;
        } else if (arg == "--tonemap") {
            const auto value = needValue();
            if (!value)
                return false;
            out.post = true;
            if (*value == "aces")
                out.tonemap = 0;
            else if (*value == "agx")
                out.tonemap = 1;
            else if (*value == "custom")
                out.tonemap = 2;
            else {
                error = "--tonemap: expected aces, agx or custom";
                return false;
            }
        } else if (arg == "--reference-scale") {
            if (!needCount(out.referenceScale))
                return false;
            out.post = true;
            if (out.referenceScale != 1 && out.referenceScale != 2 && out.referenceScale != 4 &&
                out.referenceScale != 8) {
                error = "--reference-scale: expected 1, 2, 4 or 8";
                return false;
            }
        } else if (arg == "--settled-reference") {
            if (!needCount(out.settledReference))
                return false;
            if (out.settledReference < 16 || out.settledReference > 64) {
                error = "--settled-reference: expected 16..64 samples";
                return false;
            }
        } else if (arg == "--metalfx-mode") {
            std::string mode;
            if (!needString(mode))
                return false;
            if (mode == "isolated")
                out.isolatedMetalFX = true;
            else if (mode == "direct")
                out.isolatedMetalFX = false;
            else {
                error = "--metalfx-mode must be isolated or direct";
                return false;
            }
        } else if (arg == "--metalfx-resize-settle") {
            if (!needCount(out.metalfxResizeSettleFrames))
                return false;
            if (out.metalfxResizeSettleFrames > 120) {
                error = "--metalfx-resize-settle: expected 0..120 frames";
                return false;
            }
        } else if (arg == "--debug-frame-delay-ms") {
            if (!needCount(out.debugFrameDelayMs))
                return false;
            if (out.debugFrameDelayMs > 1000) {
                error = "Frame diagnostic delay must be at most 1000 ms";
                return false;
            }
        } else if (arg == "--debug-metalfx-worker-delay-ms") {
            if (!needCount(out.debugMetalFXWorkerDelayMs))
                return false;
            if (out.debugMetalFXWorkerDelayMs > 2000) {
                error = "Worker delay must be at most 2000 ms";
                return false;
            }
        } else if (arg == "--debug-metalfx-worker-crash") {
            if (!needCount(out.debugMetalFXWorkerCrash))
                return false;
        } else if (arg == "--render-scale") {
            if (!needFloat(out.renderScale))
                return false;
            out.post = true;
            if (out.renderScale < 0.5f || out.renderScale > 1.0f) {
                error = "--render-scale: expected 0.5..1";
                return false;
            }
        } else if (arg == "--sharpen") {
            if (!needFloat(out.sharpening))
                return false;
            out.post = true;
            if (out.sharpening < 0 || out.sharpening > 1) {
                error = "--sharpen: expected 0..1";
                return false;
            }
        } else if (arg == "--tone-white") {
            if (!needFloat(out.toneWhite))
                return false;
            out.post = true;
            if (out.toneWhite < 0.1f || out.toneWhite > 100) {
                error = "--tone-white: expected 0.1..100";
                return false;
            }
        } else if (arg == "--dynamic-resolution") {
            out.dynamicResolution = true;
            out.post = true;
        } else if (arg == "--drs-budget") {
            if (!needFloat(out.drsBudget))
                return false;
            out.post = true;
            if (out.drsBudget < 0.1f || out.drsBudget > 100) {
                error = "--drs-budget: expected 0.1..100 ms";
                return false;
            }
        } else if (arg == "--resolution-script") {
            if (!needCount(out.resolutionScript))
                return false;
            out.post = true;
        } else if (arg == "--temporal-views") {
            if (!needCount(out.temporalViews))
                return false;
            out.post = true;
            if (out.temporalViews < 1 || out.temporalViews > 4) {
                error = "--temporal-views: expected 1..4";
                return false;
            }
        } else if (arg == "--render-path") {
            const auto value = needValue();
            if (!value)
                return false;
            if (*value == "forward")
                out.visibility = false;
            else if (*value == "visibility")
                out.visibility = true;
            else {
                error = "--render-path: expected forward or visibility";
                return false;
            }
        } else if (arg == "--material-binning") {
            const auto value = needValue();
            if (!value)
                return false;
            if (*value == "on")
                out.materialBinning = true;
            else if (*value == "off")
                out.materialBinning = false;
            else {
                error = "--material-binning: expected on or off";
                return false;
            }
        } else if (arg == "--scene") {
            if (!needString(out.scenePath))
                return false;
        } else if (arg == "--resolution") {
            const auto value = needValue();
            if (!value) return false;
            const size_t x = value->find('x');
            if (x == std::string_view::npos || !parseU32(value->substr(0, x), out.resolutionWidth) ||
                !parseU32(value->substr(x + 1), out.resolutionHeight) || out.resolutionWidth < 64 ||
                out.resolutionHeight < 64 || out.resolutionWidth > 8192 || out.resolutionHeight > 8192) {
                error = "--resolution: expected WxH in pixels (64..8192), got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--culling-script") {
            out.cullingScript = true;
        } else if (arg == "--meshlet-min-pixels") {
            if (!needFloat(out.meshletMinPixels)) return false;
            if (out.meshletMinPixels < 0.0f) {
                error = "--meshlet-min-pixels: expected a size >= 0 (0 = off)";
                return false;
            }
        } else if (arg == "--meshlet-triangle-cull") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "on") out.meshletTriangleCull = true;
            else if (*value == "off") out.meshletTriangleCull = false;
            else {
                error = "--meshlet-triangle-cull: expected on or off, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--specular-ms") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "on") out.specularMs = true;
            else if (*value == "off") out.specularMs = false;
            else {
                error = "--specular-ms: expected on or off, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--thin-gi-back") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "on") out.thinGiBack = true;
            else if (*value == "off") out.thinGiBack = false;
            else {
                error = "--thin-gi-back: expected on or off, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--meshlet-object") {
            const auto value = needValue();
            if (!value) return false;
            if (*value == "on") out.meshletObjectStage = true;
            else if (*value == "off") out.meshletObjectStage = false;
            else {
                error = "--meshlet-object: expected on or off, got '" + std::string(*value) + "'";
                return false;
            }
        } else if (arg == "--history-reset-every") {
            if (!needCount(out.historyResetEvery)) return false;
        } else if (arg == "--graph-no-alias") {
            out.graphNoAlias = true;
        } else if (arg == "--graph-remat-cost") {
            if (!needCount(out.graphRematCost)) return false;
        } else if (arg == "--graph-scenario-views") {
            if (!needCount(out.scenarioViews)) return false;
            if (out.scenarioViews < 1 || out.scenarioViews > 6) {
                error = "--graph-scenario-views: expected 1..6";
                return false;
            }
        } else if (arg == "--graph-remat" || arg == "--graph-order") {
            const auto value = needValue();
            if (!value) return false;
            std::vector<std::string>& list = arg == "--graph-remat" ? out.graphRemat : out.graphOrder;
            list.clear();
            size_t start = 0;
            while (start <= value->size()) {
                const size_t comma = value->find(',', start);
                const size_t end   = comma == std::string_view::npos ? value->size() : comma;
                if (end > start) list.emplace_back(value->substr(start, end - start));
                if (comma == std::string_view::npos) break;
                start = comma + 1;
            }
        } else {
            // F16 ticket 03: the F16 lane parsers (core/launch_options_f16.cpp).
            F16ArgReader f16Reader{needValue, needCount};
            const F16ParseResult f16 = parseF16Option(arg, f16Reader, out, error);
            if (f16 == F16ParseResult::Failed) return false;
            if (f16 == F16ParseResult::NotMine) {
                // F17 ticket 03a: the F17 parser (core/launch_options_f17.h).
                F17ArgReader f17Reader{needValue, needCount, needFloat};
                const F17ParseResult f17 = parseF17Option(arg, f17Reader, out, error);
                if (f17 == F17ParseResult::Failed) return false;
                if (f17 == F17ParseResult::Parsed) continue;
                error = "unknown option " + std::string(arg);
                return false;
            }
        }
    }
    if ((out.debugMotionCorrupt || out.debugExposureCorrupt || out.debugGuideCorrupt || out.debugHistoryCorrupt) &&
        !out.debugVisibility) {
        error = "Guide/motion/exposure corruption requires --debug-visibility";
        return false;
    }
    if ((out.debugMetalFXWorkerCrash || out.debugMetalFXWorkerDelayMs) &&
        (!out.temporalUpscale || !out.isolatedMetalFX)) {
        error = "Worker crash control requires isolated temporal upscaling";
        return false;
    }
    if (!out.captureSequence.empty() && !out.capturePath.empty()) {
        error = "Choose --capture or --capture-sequence, not both";
        return false;
    }
    if (out.offscreen && !out.benchmark()) {
        error = "--offscreen requires --frames";
        return false;
    }
    if (out.debugPipelineDelay != 0 && out.pipelineSync) { // F16 R7 residual review (INFO): a synchronous request is final at its return
        error = "--debug-pipeline-delay cannot be combined with --pipeline-sync (a synchronous request must be final when it returns)";
        return false;
    }
    if (out.debugPipelineDelayUnion && out.debugPipelineDelay == 0) { // F16.46 (WP UNION): the scope alone delays nothing
        error = "--debug-pipeline-delay-scope union needs --debug-pipeline-delay N";
        return false;
    }
    if (out.referenceScale > 1 && (out.temporalUpscale || out.dynamicResolution || out.resolutionScript)) {
        error = "Supersampled reference requires fixed native reconstruction";
        return false;
    }
    if (out.settledReference > 1 &&
        (!out.temporalUpscale || !out.fixedTimestep || out.warmup != 0 || out.dynamicResolution ||
         out.resolutionScript || out.temporalViews != 1 || !out.benchmark())) {
        error =
            "Settled reference requires fixed timestep, temporal upscaling, one view, zero warmup and fixed resolution";
        return false;
    }
    applyF17Implications(out); // F17 ticket 03a
    if(out.lightingDenoise==LightingDenoiseMode::MetalFX || out.atmosphere || out.fog || out.clouds || !out.denoisedFixture.empty())out.post=true;
    if (out.post)
        out.visibility = true;
    if (out.debugPostCurvesCorrupt && !out.debugPostCurves) {
        error = "--debug-post-curves-corrupt requires --debug-post-curves";
        return false;
    }
    if (out.tileResolve && out.adaptiveShading) {
        error = "Tile and adaptive shading are separate experiments";
        return false;
    }
    if (out.debugAdaptiveNoHistory && !out.adaptiveShading) {
        error = "--debug-adaptive-no-history requires --adaptive-shading";
        return false;
    }
    if (out.visibility) {
        if (out.graphScenario) {
            error = "Visibility is unavailable in synthetic graph scenarios";
            return false;
        }
        out.geometryPath = GeometryPath::Mesh;
        if (out.meshletMaxTriangles > 128) {
            error = "Visibility IDs allow at most 128 triangles per meshlet";
            return false;
        }
    }
    const bool lighting = out.shadows != ShadowMode::Off || out.directLighting != DirectLightingMode::Legacy || out.gi != GiMode::Off ||
                          out.reflections!=ReflectionMode::Off || out.ao!=AoMode::Off || out.lightingDenoise!=LightingDenoiseMode::Off || out.atmosphere || out.fog || out.clouds;
    if (lighting && (!out.visibility || out.tileResolve || out.adaptiveShading || out.graphScenario || out.memoryStress || out.transientTest)) {
        error = "F10-F12 lighting requires --render-path visibility with generic/binned resolve and a scene"; return false;
    }
    if(!out.denoisedFixture.empty()&&(out.denoisedFixtureOutput.empty()||!out.benchmark()||out.temporalUpscale||out.atmosphere||out.fog||out.clouds||out.lightingDenoise!=LightingDenoiseMode::Off||out.reflections!=ReflectionMode::Off||out.ao!=AoMode::Off||!out.captureLinear.empty()||!out.captureLinearSequence.empty())){error="SDK fixture requires --frames and --denoised-fixture-output, with native post and exclusive fixture inputs";return false;}
    if(out.denoisedFixture.empty()&&(!out.denoisedFixtureOutput.empty()||out.denoisedFixturePreExposed||out.denoisedFixtureAutoExposure||out.denoisedFixtureManualExposureControl||fixturePrewarmSpecified)){error="SDK fixture controls require --denoised-fixture";return false;}
    if(out.denoisedFixtureAutoExposure&&(out.denoisedFixture!="wide-hdr"||!out.denoisedFixturePreExposed)){error="Automatic SDK exposure experiment requires wide-hdr fixture and explicit pre-exposed policy";return false;}
    if(out.denoisedFixtureManualExposureControl&&(out.denoisedFixture!="wide-hdr"||!out.denoisedFixturePreExposed||out.denoisedFixtureAutoExposure)){error="Manual SDK exposure control requires wide-hdr fixture, explicit pre-exposed policy and automatic exposure off";return false;}
    if((!out.volumeOracle.empty()||out.debugVolumeCorrupt) && (!(out.atmosphere||out.fog||out.clouds)||!out.debugLighting)){error="Volume oracle/corruption requires F14 and --debug-lighting N";return false;}
    if(out.fogHomogeneous&&(!out.fog||out.volumeOracle.empty())){error="Homogeneous fog requires --fog on and --volume-oracle";return false;}
    if(out.debugVolumeCorrupt==2&&(!out.fog&&(!out.clouds||out.cloudFullRate))){error="Volume history control requires fog or reconstructed clouds";return false;}
    if(out.atmoFreezeClock&&!(out.atmosphere||out.fog||out.clouds)){error="--atmo-freeze-clock requires F14";return false;}
    if(out.debugVolumeCorrupt==2&&(!out.atmoFreezeClock||out.fogHomogeneous)){error="Volume history control requires --atmo-freeze-clock and a non-homogeneous-fixture history path";return false;}
    if(out.debugVolumeCorrupt==3&&!out.fog){error="Volume light control requires --fog on";return false;}
    if(out.debugVolumeCorrupt==VOLUME_CORRUPT_MOON&&!out.atmosphere){error="Volume moon control requires --atmosphere on";return false;}
    if(out.debugVolumeCorrupt==VOLUME_CORRUPT_STALE_FOG&&(!out.fog||!out.fogHistory||out.fogHomogeneous||out.fogFixtureFalloff>=0)){error="Stale fog control requires --fog on with its history and no analytic fixture";return false;}
    if(out.debugVolumeCorrupt==VOLUME_CORRUPT_CLOUD_EDGE&&(!out.clouds||out.cloudFullRate)){error="Cloud edge control requires reconstructed clouds";return false;}
    if(out.fogFixtureFalloff>=0&&(out.fogHomogeneous||!out.fog||out.volumeOracle.empty())){error="Height fog fixture requires --fog on and --volume-oracle, without --fog-homogeneous";return false;}
    if((out.fogDensity>=0||out.fogHeightFalloff>=0||out.fogFar>=0||!out.fogHistory||out.fogLocalSamples||out.fogGrid[0])&&!out.fog){error="Fog controls require --fog on";return false;}
    if((out.cameraClimb!=0||out.cameraPitch>-1000||out.cameraYawRate!=0||out.cameraAimSun>-1000)&&(!out.benchmark()||!(out.atmosphere||out.fog||out.clouds))){error="Camera controls require --frames and F14";return false;}
    if(out.cameraClimb!=0&&out.planetCameraHeight<0){error="--camera-climb requires --planet-camera-height";return false;}
    if(out.cameraAimSun>-1000&&(out.cameraPitch>-1000||!out.atmosphere)){error="--camera-aim-sun requires --atmosphere on and excludes --camera-pitch";return false;}
    if(out.captureLinearSignal==11&&(!out.clouds||(out.captureLinearSequence.empty()&&out.captureLinear.empty()))){error="Cloud transmittance capture requires --clouds on and a linear capture";return false;}
    if(out.debugReflectionCorrupt&&(!out.debugLighting||!(out.reflections!=ReflectionMode::Off||out.ao!=AoMode::Off||out.lightingDenoise!=LightingDenoiseMode::Off))){error="Reflection control requires F13 and --debug-lighting N";return false;}
    if(out.debugReflectionCorrupt==1&&(out.lightingDenoise!=LightingDenoiseMode::Custom||!(out.reflections!=ReflectionMode::Off||out.ao!=AoMode::Off||out.directLighting!=DirectLightingMode::Legacy||out.gi!=GiMode::Off))){error="Reflection history control requires custom denoise and an active signal";return false;}
    if(out.debugShaderLog&&(!out.debugHotReloadPath.empty()||!out.shaderDir.empty())){error="--debug-shader-log cannot be combined with shader hot reload (--debug-hot-reload, --shader-dir): the reloader rebuilds the default library";return false;}
    if(out.cloudFullRate&&!out.clouds){error="--cloud-full-rate requires --clouds on";return false;}
    if(out.cloudMarchSteps&&!out.clouds){error="--cloud-march-steps requires --clouds on";return false;}
    if(lighting && out.temporalUpscale){error="Physical Float32 lighting HDR requires native or F13 denoised reconstruction; standard temporal ABI is RGBA16";return false;}
    if(out.planetCameraHeight>=0&&!out.atmosphere&&!out.fog&&!out.clouds){error="Planetary camera control requires F14";return false;}
    if((out.atmoScatteringScale!=1||out.atmoOzoneScale!=1||out.atmoMieG>-2||out.atmoGroundAlbedo>=0)&&!out.atmosphere){
        error="Atmosphere parameter controls require --atmosphere on";return false;}
    if((out.reflections==ReflectionMode::RT || out.ao==AoMode::RTAO) && !out.rtEnabled){error="RT reflections/AO/probe capture require --rt on";return false;}
    if(out.lightingDenoise==LightingDenoiseMode::MetalFX && out.temporalUpscale){error="Denoised and standard temporal reconstruction are separate paths";return false;}
    if(out.metalfxNativeDiagnostic&&(out.lightingDenoise!=LightingDenoiseMode::MetalFX||!out.denoisedFixture.empty()||!out.benchmark())){
        error="--metalfx-native-diagnostic requires --lighting-denoise metalfx, a benchmark run and no SDK fixture";return false;}
    if((!out.reflectionProbePath.empty() || out.reflectionCaptureProbe) && out.reflections==ReflectionMode::Off){error="Probe controls require --reflections";return false;}
    if(out.legacyEnvironment&&(out.materialScene.empty()||out.reflections!=ReflectionMode::Off||out.lightingDenoise!=LightingDenoiseMode::Off||out.ao!=AoMode::Off)){error="--legacy-environment requires --material-scenario, --reflections off, --ao off and --lighting-denoise off (a reflection composite would own the declared environment)";return false;}
    if(out.debugProbeNoParallax&&(out.reflectionProbePath.empty()&&!out.reflectionCaptureProbe)){error="--debug-probe-no-parallax requires a captured or cooked probe";return false;}
    if ((out.shadows == ShadowMode::RT || out.directLighting != DirectLightingMode::Legacy || out.gi != GiMode::Off) && !out.rtEnabled) {
        error = "RT sun, local visibility and GI require --rt on"; return false;
    }
    if(!out.reflectionScene.empty() && (!out.bench||*out.bench!=5||!out.lightingScene.empty())){error="--reflection-scene requires --bench 6 and exclusive scene fixture";return false;}
    if(out.lightingDenoiseEnergy&&out.lightingDenoise!=LightingDenoiseMode::Custom){error="--lighting-denoise-energy on requires --lighting-denoise custom";return false;}
    if(out.captureLinearSignal==9&&(out.ao==AoMode::Off||out.lightingDenoise!=LightingDenoiseMode::Custom)){error="Filtered AO capture requires AO and --lighting-denoise custom";return false;}
    if(out.captureLinearSignal==10&&(out.reflections==ReflectionMode::Off||out.lightingDenoise!=LightingDenoiseMode::Custom)){error="Filtered specular capture requires reflections and --lighting-denoise custom";return false;}
    if(out.reflectionScene=="ao-temporal-wall"&&(out.ao!=AoMode::RTAO||out.aoRadius!=2||out.gi!=GiMode::Off||out.reflections!=ReflectionMode::Off||out.directLighting!=DirectLightingMode::Legacy||out.temporalUpscale||out.renderScale!=1||out.dynamicResolution||out.temporalViews!=1||out.resolutionScript||out.referenceScale!=1)){error="Physical AO control requires RTAO radius2, fixed native geometry, one view and exclusive AO";return false;}
    if(out.captureLinearSignal==8&&(out.gi==GiMode::Off||out.lightingDenoise!=LightingDenoiseMode::Custom)){error="Filtered indirect capture requires GI and --lighting-denoise custom";return false;}
    if(out.captureLinearSignal==6 && out.reflections==ReflectionMode::Off){error="Specular capture requires --reflections";return false;}
    if(out.captureLinearSignal==7 && out.ao==AoMode::Off){error="AO capture requires --ao";return false;}
    if(out.corpusRig && (!out.bench||*out.bench!=3||out.scenePath.empty()||out.scenePath=="procedural")){error="--corpus-rig requires --bench 4 and a glTF --scene";return false;}
    if(!out.materialOverridesPath.empty() && (!out.bench||(*out.bench!=3&&!(*out.bench==1&&ChessFixture::validScenario(out.materialScene)))||out.scenePath.empty()||out.scenePath=="procedural")){error="--material-overrides requires --bench 4 (or --bench 2 with a chess --material-scenario) and a glTF --scene (the overrides name its materials)";return false;}
    if(out.transmissionMotion && (out.materialScene.empty()||!TransmissionValidation::validScenario(out.materialScene))){error="--transmission-motion requires a transmission --material-scenario";return false;}
    // F16 ticket 04: also accepted for the toggle rigs of the transparency bench (a scenario that declares a toggle target), and (ticket 38c) for the decal-toggle rig of the decal bench.
    if(out.materialToggleEvery>0 && !transparencyToggleAccepted(out.materialScene,!TransparencyValidation::toggleTarget(out.materialScene).empty()||!DecalValidation::toggleTarget(out.materialScene).empty()) && (out.materialScene.empty()||!MaterialValidation::validScenario(out.materialScene)||!MaterialValidation::spec(out.materialScene).hasSpecularGrid())){error="--material-toggle-every requires a specular grid --material-scenario";return false;}
    if(!out.materialScene.empty() && (!out.bench||*out.bench!=1||!out.lightingScene.empty()||!out.reflectionScene.empty())){error="--material-scenario requires --bench 2 and exclusive scene fixture";return false;}
    // F15.3: the declared environment reaches the image through the reflection transport (--reflections ssr, rt or
    // probes: no captured probe, so the environment weight; F15.1 ticket 08) or, with reflections off, through the
    // resolve's own deterministic environment terms.  A scenario without environment (sun/point lights only) has nothing the plain resolve would miss: it runs with
    // --reflections off --lighting-denoise off (F15.1 ticket 08: --adaptive-shading compares two plain-resolve renders).
    if(!out.legacyEnvironment && !out.materialScene.empty() && out.reflections==ReflectionMode::Off && out.lightingDenoise==LightingDenoiseMode::Off && MaterialValidation::environmentRadiance(out.materialScene)>0.0f){error="--material-scenario with --reflections off requires --lighting-denoise custom (lit resolve)";return false;}
    if(!out.lightingScene.empty() && (!out.bench || *out.bench!=5)){error="--lighting-scene requires --bench 6";return false;}
    if(!out.switchSequence.empty() && (out.switchEvery==0 || !out.bench || out.switchSequence.front()!=static_cast<u32>(*out.bench))){error="--switch-sequence requires --switch-every and its first bench equal to --bench";return false;}
    if(!out.captureLinear.empty() && !out.captureLinearSequence.empty()){error="Choose single linear capture or linear sequence";return false;}
    if(out.captureLinearAccumulate>0 && (out.captureLinear.empty() || out.captureLinearFrame+1<out.captureLinearAccumulate)){
        error="--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1 (the averaged frames end at the capture frame)";return false;}
    if((!out.captureLinear.empty() || !out.captureLinearSequence.empty()) && (!out.visibility || !out.benchmark())){error="Linear capture requires --render-path visibility and --frames";return false;}
    if((out.giProbeAnchor||out.giSpacing||out.giGrid[0])&&out.gi==GiMode::Off){error="GI volume controls require --gi";return false;}
    if(!out.debugTransmittanceMap && out.shadows!=ShadowMode::CSM){error="--debug-transmittance-map off requires --shadows csm";return false;}
    if(!out.debugReceiverOwn && out.shadows!=ShadowMode::CSM){error="--debug-receiver-own off requires --shadows csm";return false;}
    if(!out.debugCsmPlane && out.shadows!=ShadowMode::CSM){error="--debug-csm-plane off requires --shadows csm";return false;}
    if((!out.debugTransmittanceDedup || out.debugTransmittanceInject) && !out.rtEnabled){error="--debug-transmittance-dedup off / --debug-transmittance-inject require --rt on";return false;}
    if(out.debugGiNoVisibility && (!out.debugLighting || out.gi==GiMode::Off || out.debugGiCorrupt)) {
        error="--debug-gi-no-visibility requires GI, --debug-lighting N>0 and no GI state corruption";return false;
    }
    if(out.debugGiCorrupt && (!out.debugLighting || out.gi==GiMode::Off || (out.debugGiCorrupt==3 && out.gi==GiMode::DDGI))){error="GI corruption requires --debug-lighting and an applicable GI mode";return false;}
    if(out.captureLinearSignal==1 && out.gi==GiMode::Off){error="Indirect linear signal requires --gi";return false;}
    if(out.captureLinearSignal==2 && out.directLighting==DirectLightingMode::Legacy){error="Direct linear signal requires --lighting";return false;}
    if(out.captureLinearSignal==3 && out.shadows==ShadowMode::Off){error="Shadow linear signal requires --shadows csm|rt";return false;}
    if((out.captureLinearSignal==4||out.captureLinearSignal==5) && !lighting){error="Receiver guide capture requires a lighting producer";return false;}
    if((!out.exportReference.empty() && out.exportReferenceFrame>=u64(out.warmup)+out.frames) ||
       (!out.captureLinear.empty() && out.captureLinearFrame>=u64(out.warmup)+out.frames)){error="Capture/export frame is outside the requested run";return false;}
    if(!out.exportReference.empty() && !out.benchmark()){error="Reference export requires --frames";return false;}
    if(lighting && out.debugRtDeform){error="F9 diagnostic deformation does not publish raster bounds for lighting";return false;}
    if(out.debugLightingCorrupt==7 && out.directLighting==DirectLightingMode::Legacy){error="Finite-overflow control requires --lighting";return false;}
    if((out.debugLightingCorrupt==5 || out.debugLightingCorrupt==6) && out.directLighting!=DirectLightingMode::ReSTIR){error="PDF/light negative controls require --lighting restir";return false;}
    if (out.shadowCache && out.shadows != ShadowMode::CSM) { error = "--shadow-cache on requires --shadows csm"; return false; }
    if ((out.contactShadows || out.shadowCache) && out.shadows == ShadowMode::Off) {
        error = "Contact/cache requires an enabled shadow signal"; return false;
    }
    if (out.shadowMapResolution < 128 || out.shadowMapResolution > 8192 ||
        (out.shadowMapResolution & (out.shadowMapResolution - 1)) || out.lightingCandidates < 1 ||
        out.lightingCandidates > 8 || out.lightingSpatialSamples > 4 || out.giRays < 8 || out.giRays > 512) {
        error = "Lighting preset exceeds bounded map/candidate/spatial/ray limits"; return false;
    }
    if (out.gi != GiMode::Off && out.directLighting == DirectLightingMode::Legacy) {
        error = "GI requires --lighting clustered, brute or restir for emissive direct transport"; return false;
    }
    if (out.gi == GiMode::ReSTIR && (out.forceApple9 || out.reducedLighting)) {
        error = "ReSTIR GI requires the full T2 preset; select DDGI on the reduced path"; return false;
    }
    if (out.debugLightingCorrupt && (!lighting || !out.debugLighting)) {
        error = "Lighting corruption requires an enabled lighting path and --debug-lighting N"; return false;
    }
    if (out.debugLighting && !lighting) { error = "--debug-lighting requires F10-F12 lighting"; return false; }
    // F15.1: the lobe guide is produced by the direct-lighting passes (visibility + mesh path).
    if (out.debugTransmissionBothBranches && (!out.debugLighting || out.reflections != ReflectionMode::RT || out.materialScene.empty() || !TransmissionValidation::validScenario(out.materialScene))) {
        error = "--debug-transmission-both-branches requires --debug-lighting, --reflections rt and a transmission --material-scenario"; return false;
    }
    if ((out.debugLobeGuideCorrupt || out.debugLobeGuideNoRog || out.debugLobeGuideDelay || !out.debugLobeGuideDump.empty()) && !out.debugLobeGuide) {
        error = "--debug-lobe-guide-corrupt / --debug-lobe-guide-no-rog / --debug-lobe-guide-delay / --debug-lobe-guide-dump require --debug-lobe-guide N"; return false;
    }
    if (out.debugLobeGuide &&
        (!out.visibility || out.geometryPath != GeometryPath::Mesh ||
         !(out.directLighting != DirectLightingMode::Legacy || out.gi != GiMode::Off || out.reflections != ReflectionMode::Off ||
           out.ao != AoMode::Off || out.lightingDenoise != LightingDenoiseMode::Off || out.fog))) {
        error = "--debug-lobe-guide requires --render-path visibility, --geometry-path mesh and a lighting path with "
                "direct-lighting passes (--lighting not legacy, or GI, reflections, AO, denoise or fog)";
        return false;
    }
    // F9: diagnostics must never appear accepted when their graph is absent.
    if (!out.rtEnabled && (rtSettingsSpecified || out.rtProxyManifest || out.debugView == MeshletDebugView::RT)) {
        error = "RT settings / --debug-view rt require --rt on";
        return false;
    }
    if (!out.rtProxyManifestPath.empty() && !out.rtProxyManifest) {
        error = "--rt-proxy-manifest requires --rt-proxy manifest";
        return false;
    }
    if (out.sceneStaticTouch && !out.sceneStaticHierarchy) {
        error = "--scene-static-touch needs --scene-static-hierarchy";
        return false;
    }
    if (out.sceneBurstMotion && out.sceneBurst == 0) {
        error = "--scene-burst-motion needs --scene-burst N >= 1";
        return false;
    }
    if (out.sceneBurstCount > 1 && out.sceneBurstEvery == 0) {
        error = "--scene-burst-count > 1 needs --scene-burst-every E >= 1";
        return false;
    }
    if (out.debugRtProxyTransition != RtProxyTransition::None) {
        if (!out.rtProxyManifest || out.debugRt == 0 || out.switchEvery || out.debugRtDeform ||
            out.debugRtCorrupt != RtCorruption::None) {
            error = "--debug-rt-proxy-transition requires --rt-proxy manifest and --debug-rt N > 0, without switch/deform/corrupt";
            return false;
        }
        // The transition happens after eight rendered frames. Preserve an
        // interactive mode, but reject short benchmark runs including warmup.
        if (out.benchmark() && u64(out.frames) + out.warmup < 24) {
            error = "--debug-rt-proxy-transition needs at least 24 total frames including warmup";
            return false;
        }
    }
    if (out.debugRtDeform && (out.debugRt == 0 || out.debugView != MeshletDebugView::RT || out.rtProxyManifest)) {
        error = "--debug-rt-deform requires --debug-rt N with N > 0, --debug-view rt and --rt-proxy off";
        return false;
    }
    if (out.debugRtCorrupt != RtCorruption::None && out.debugRt == 0) {
        error = "--debug-rt-corrupt requires --debug-rt N with N > 0";
        return false;
    }
    if (out.rtEnabled && (out.graphScenario || out.memoryStress > 0 || out.transientTest)) {
        error = "--rt on is unavailable with --graph-scenario, --memory-stress or --transient-test";
        return false;
    }
    // F6: combinations the engine cannot honour are refused, never ignored.
    if (out.geometryPath == GeometryPath::Mesh && out.gpuDriven != GpuDrivenMode::On) {
        error = "--geometry-path mesh needs --gpu-driven on (meshlet candidates come from the GPU instance cull)";
        return false;
    }
    if (out.forceApple9 && out.hizPath == HiZPath::Sampler) {
        error = "--hiz-path sampler needs Apple10 sampler min reduction: refused with --force-family apple9";
        return false;
    }
    if (out.geometryPath != GeometryPath::Mesh &&
        (out.debugMeshlets > 0 || out.debugMeshletsCorrupt != MeshletCorruption::None ||
         (out.debugView != MeshletDebugView::None && out.debugView != MeshletDebugView::RT))) {
        error = "--debug-meshlets / --debug-meshlets-corrupt / --debug-view need --geometry-path mesh";
        return false;
    }
    // F16 ticket 03: every "refused when" row of the F16 options and the capture-signal refusals (core/launch_options_f16.cpp).
    if (!validateF16Options(out, error)) return false;
    if (!validateF17Options(out, error)) return false;
    return true;
}

} // namespace phosphor
