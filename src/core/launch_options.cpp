#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/option_table.h"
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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace phosphor {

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

namespace {

constexpr Words<bool, 2> kCompileQos{{{"utility", false}, {"interactive", true}}};
constexpr Words<GraphOptMode, 3> kGraphOpt{{{"off", GraphOptMode::Off}, {"greedy", GraphOptMode::Greedy},
    {"plan", GraphOptMode::Plan}}};
constexpr Words<GpuDrivenMode, 2> kGpuDriven{{{"off", GpuDrivenMode::Off}, {"on", GpuDrivenMode::On}}};
constexpr Words<u32, 3> kBurstMaterials{{{"random", 0}, {"own", 1}, {"none", 2}}};
constexpr Words<SceneCorruption, 5> kSceneCorruptions{{{"delta", SceneCorruption::Delta}, {"plane", SceneCorruption::Plane},
    {"command", SceneCorruption::Command}, {"touch", SceneCorruption::Touch}, {"extension", SceneCorruption::Extension}}};
constexpr Words<GeometryPath, 2> kGeometryPaths{{{"indexed", GeometryPath::Indexed}, {"mesh", GeometryPath::Mesh}}};
constexpr Words<MeshletCull, 3> kMeshletCulls{{{"off", MeshletCull::Off}, {"frustum", MeshletCull::Frustum},
    {"two-phase", MeshletCull::TwoPhase}}};
constexpr Words<HiZPath, 3> kHiZPaths{{{"auto", HiZPath::Auto}, {"compute", HiZPath::Compute}, {"sampler", HiZPath::Sampler}}};
constexpr Words<bool, 1> kForcedFamilies{{{"apple9", true}}};
constexpr Words<MeshletCorruption, 5> kMeshletCorruptions{{{"id", MeshletCorruption::Id}, {"depth", MeshletCorruption::Depth},
    {"count", MeshletCorruption::Count}, {"tcount", MeshletCorruption::TCount}, {"ocount", MeshletCorruption::OCount}}};
constexpr Words<LaunchOptions::SubsurfaceMode, 2> kSubsurfaceModes{{{"diffusion", LaunchOptions::SubsurfaceMode::Diffusion},
    {"rt-walk", LaunchOptions::SubsurfaceMode::RtWalk}}};
constexpr Words<bool, 2> kHistoryRejections{{{"reject-never", true}, {"normal", false}}};
constexpr Words<bool, 2> kKeepDrop{{{"keep", true}, {"drop", false}}};
constexpr Words<ReflectionMode, 4> kReflectionModes{{{"off", ReflectionMode::Off}, {"ssr", ReflectionMode::SSR},
    {"rt", ReflectionMode::RT}, {"probes", ReflectionMode::Probes}}};
constexpr Words<AoMode, 3> kAoModes{{{"off", AoMode::Off}, {"gtao", AoMode::GTAO}, {"rtao", AoMode::RTAO}}};
constexpr Words<LightingDenoiseMode, 3> kDenoiseModes{{{"off", LightingDenoiseMode::Off},
    {"custom", LightingDenoiseMode::Custom}, {"metalfx", LightingDenoiseMode::MetalFX}}};
constexpr Words<ShadowMode, 3> kShadowModes{{{"off", ShadowMode::Off}, {"csm", ShadowMode::CSM}, {"rt", ShadowMode::RT}}};
constexpr Words<DirectLightingMode, 4> kLightingModes{{{"legacy", DirectLightingMode::Legacy},
    {"brute", DirectLightingMode::BruteForce}, {"clustered", DirectLightingMode::Clustered},
    {"restir", DirectLightingMode::ReSTIR}}};
constexpr Words<GiMode, 4> kGiModes{{{"off", GiMode::Off}, {"ddgi", GiMode::DDGI}, {"cache", GiMode::Cache},
    {"restir", GiMode::ReSTIR}}};
constexpr Words<bool, 2> kLightingPresets{{{"full", false}, {"reduced", true}}};
constexpr Words<bool, 2> kResolveFeatures{{{"union", false}, {"all", true}}};
constexpr Words<u32, 7> kVolumeCorruptions{{{"units", 1}, {"history", 2}, {"light", 3}, {"lut", 4},
    {"moon", VOLUME_CORRUPT_MOON}, {"stale-fog", VOLUME_CORRUPT_STALE_FOG}, {"cloud-edge", VOLUME_CORRUPT_CLOUD_EDGE}}};
constexpr Words<u32, 3> kReflectionCorruptions{{{"history", 1}, {"motion", 2}, {"normal", 3}}};
constexpr Words<bool, 2> kGlassTints{{{"entry", false}, {"camera", true}}};
constexpr Words<u32, 3> kGiCorruptions{{{"cache", 1}, {"probe", 2}, {"pdf", 3}}};
constexpr Words<u32, 7> kLightingCorruptions{{{"bias", 1}, {"caster", 2}, {"history", 3}, {"cache", 4}, {"pdf", 5}, {"light", 6},
    {"overflow", 7}}};
constexpr Words<bool, 2> kRtProxies{{{"off", false}, {"manifest", true}}};
constexpr Words<RtProxyTransition, 4> kProxyTransitions{{{"mask", RtProxyTransition::Mask},
    {"emissive", RtProxyTransition::Emissive}, {"reassign", RtProxyTransition::Reassign},
    {"full-upload", RtProxyTransition::FullUpload}}};
constexpr Words<RtCorruption, 3> kRtCorruptions{{{"transform", RtCorruption::Transform}, {"mask", RtCorruption::Mask},
    {"blas", RtCorruption::Blas}}};
constexpr Words<RtProbe, 4> kRtProbes{{{"primary", RtProbe::Primary}, {"shadow", RtProbe::Shadow}, {"ao", RtProbe::AO},
    {"diffuse", RtProbe::Diffuse}}};
constexpr Words<MeshletDebugView, 5> kDebugViews{{{"none", MeshletDebugView::None}, {"meshlets", MeshletDebugView::Meshlets},
    {"cull", MeshletDebugView::Cull}, {"hiz", MeshletDebugView::HiZ}, {"rt", MeshletDebugView::RT}}};
constexpr Words<bool, 2> kMeshletBuilders{{{"standard", false}, {"spatial", true}}};
constexpr Words<bool, 2> kRenderPaths{{{"forward", false}, {"visibility", true}}};
constexpr Words<bool, 2> kMetalfxModes{{{"isolated", true}, {"direct", false}}};
constexpr Words<u32, 3> kOutputs{{{"sdr", 0}, {"edr", 1}, {"auto", 2}}};
constexpr Words<bool, 2> kUpscalers{{{"temporal", true}, {"native", false}}};
constexpr Words<u32, 3> kTonemaps{{{"aces", 0}, {"agx", 1}, {"custom", 2}}};
constexpr Words<bool, 2> kDelayScopes{{{"blend", false}, {"union", true}}};
constexpr Words<TransmissionTransport, 4> kTransmissions{{{"rt", TransmissionTransport::Rt},
    {"probes", TransmissionTransport::Probes}, {"raster", TransmissionTransport::Raster}, {"auto", TransmissionTransport::Auto}}};
constexpr Words<OitDebug, 2> kOitViews{{{"rows", OitDebug::Rows}, {"overflow", OitDebug::Overflow}}};
constexpr Words<u32, 1> kPyramidCorruptions{{{"box", OPAQUE_PYRAMID_CORRUPT_BOX}}};
constexpr Words<u32, 1> kDepthCorruptions{{{"meshlet-depth", OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH}}};
constexpr Words<u32, 23> kTransparencyCorruptions{{{"unsorted", TRANSPARENCY_CORRUPT_UNSORTED},
    {"overflow-opaque", TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE}, {"sun", TRANSPARENCY_CORRUPT_SUN},
    {"visibility", TRANSPARENCY_CORRUPT_VISIBILITY}, {"gi-normal", TRANSPARENCY_CORRUPT_GI_NORMAL},
    {"fog-opaque-depth", TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH}, {"caster-opaque", TRANSPARENCY_CORRUPT_CASTER_OPAQUE},
    {"tlas-opaque", TRANSPARENCY_CORRUPT_TLAS_OPAQUE}, {"cull-mirrored", TRANSPARENCY_CORRUPT_CULL_MIRRORED},
    {"lag", TRANSPARENCY_CORRUPT_LAG}, {"reactive-off", TRANSPARENCY_CORRUPT_REACTIVE_OFF},
    {"reactive-limit-1", TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1}, {"always-present", TRANSPARENCY_CORRUPT_ALWAYS_PRESENT},
    {"blend-gate-off", TRANSPARENCY_CORRUPT_BLEND_GATE_OFF}, {"tt-gradient", TRANSPARENCY_CORRUPT_TT_GRADIENT},
    {"lag-no-reset", TRANSPARENCY_CORRUPT_LAG_NO_RESET}, {"footprint-lit", TRANSPARENCY_CORRUPT_FOOTPRINT_LIT},
    {"stack-raster", TRANSPARENCY_CORRUPT_STACK_RASTER}, {"no-full-twins", TRANSPARENCY_CORRUPT_NO_FULL_TWINS},
    {"drawn-held", TRANSPARENCY_CORRUPT_DRAWN_HELD}, {"held-unroute", TRANSPARENCY_CORRUPT_HELD_UNROUTE},
    {"rebuild-unroute", TRANSPARENCY_CORRUPT_REBUILD_UNROUTE}, {"union-unwaited", TRANSPARENCY_CORRUPT_UNION_UNWAITED}}};
constexpr Words<u32, 5> kParticleCorruptions{{{"order", PARTICLE_CORRUPT_ORDER}, {"seed", PARTICLE_CORRUPT_SEED},
    {"drop", PARTICLE_CORRUPT_DROP}, {"skip-group", PARTICLE_CORRUPT_SKIP_GROUP}, {"reseed", PARTICLE_CORRUPT_RESEED}}};
constexpr Words<u32, 9> kDecalCorruptions{{{"mask", DECAL_CORRUPT_MASK}, {"after-guides", DECAL_CORRUPT_AFTER_GUIDES},
    {"no-overflow", DECAL_CORRUPT_NO_OVERFLOW}, {"quad-derivatives", DECAL_CORRUPT_QUAD_DERIVATIVES},
    {"normal-lerp", DECAL_CORRUPT_NORMAL_LERP}, {"emission-guide", DECAL_CORRUPT_EMISSION_GUIDE}, {"order", DECAL_CORRUPT_ORDER},
    {"attach", DECAL_CORRUPT_ATTACH}, {"stale", DECAL_CORRUPT_STALE}}};

Read storeOitOrder(LaunchOptions& out, std::string_view value, int, std::string& refusal) {
    if (value == "forward") {
        out.debugOitOrder = OitOrder{OitOrderKind::Forward, 0};
    } else if (value == "reversed") {
        out.debugOitOrder = OitOrder{OitOrderKind::Reversed, 0};
    } else if (value.starts_with("shuffle:")) {
        const auto seed = readU32(value.substr(8));
        if (!seed || *seed == 0) {
            refusal = "--debug-oit-order: shuffle needs a seed in 1 ... 4294967295 (shuffle:N)";
            return Read::Rejected;
        }
        out.debugOitOrder = OitOrder{OitOrderKind::Shuffle, *seed};
    } else {
        return Read::Rejected;
    }
    return Read::Ok;
}

Read storeImageblock(LaunchOptions& out, std::string_view value, int benchCount, std::string& refusal) {
    const Read read = numbered<&LaunchOptions::debugImageblock, 4, 128>(out, value, benchCount, refusal);
    if (read != Read::Ok || out.debugImageblock % 4 == 0) return read;
    refusal = "--debug-imageblock: expected a multiple of 4 bytes, got " + std::to_string(out.debugImageblock);
    return Read::Rejected;
}

constexpr Option kOptions[] = {
    {"--frames", "N", count<&LaunchOptions::frames>},
    {"--warmup", "N", count<&LaunchOptions::warmup>},
    {"--no-vsync", "", flag<&LaunchOptions::vsync, false>},
    {"--no-ui", "", flag<&LaunchOptions::ui, false>},
    {"--fixed-timestep", "", flag<&LaunchOptions::fixedTimestep>},
    {"--inject-input", "", flag<&LaunchOptions::injectInput>},
    {"--debug-graph-transients", "", flag<&LaunchOptions::debugGraphTransients>},
    {"--transient-test", "", flag<&LaunchOptions::transientTest>},
    {"--memory-stress", "N", count<&LaunchOptions::memoryStress>},
    {"--simulate-pressure", "", flag<&LaunchOptions::simulatePressure>},
    {"--switch-every", "N", count<&LaunchOptions::switchEvery>},
    {"--resize-every", "N", count<&LaunchOptions::resizeEvery>},
    {"--debug-split-encoding", "", flag<&LaunchOptions::debugSplitEncoding>},
    {"--debug-async-compute", "", flag<&LaunchOptions::debugAsyncCompute>},
    {"--no-pipeline-archive", "", flag<&LaunchOptions::noPipelineArchive>},
    {"--debug-shader-log", "", also<&LaunchOptions::noPipelineArchive, flag<&LaunchOptions::debugShaderLog>>},
    {"--pipeline-sync", "", flag<&LaunchOptions::pipelineSync>},
    {"--compile-qos", "utility|interactive", choice<&LaunchOptions::compileQosInteractive, kCompileQos>,
     "--compile-qos: expected utility or interactive", Reply::Quoted},
    {"--pipeline-salt", "N", count<&LaunchOptions::pipelineSalt>},
    {"--debug-mode", "N", count<&LaunchOptions::debugMode, 0, 2>, "--debug-mode: expected 0..2"},
    {"--force-variant", "N", count<&LaunchOptions::forceVariant>},
    {"--debug-flexible-pipelines", "", flag<&LaunchOptions::debugFlexiblePipelines>},
    {"--debug-pipeline-fallback", "", flag<&LaunchOptions::debugPipelineFallback>},
    {"--debug-pipeline-xpc-fail", "N", count<&LaunchOptions::debugPipelineXpcFail>},
    {"--debug-pipeline-delay", "N", count<&LaunchOptions::debugPipelineDelay>},
    {"--debug-pipeline-delay-scope", "blend|union", choice<&LaunchOptions::debugPipelineDelayUnion, kDelayScopes>,
     "--debug-pipeline-delay-scope: expected blend or union", Reply::Quoted},
    {"--debug-blend-gate-lag", "N", count<&LaunchOptions::debugBlendGateLag>},
    {"--debug-route-depth-unheld", "", flag<&LaunchOptions::debugRouteDepthUnheld>},
    {"--debug-compile-storm", "", flag<&LaunchOptions::debugCompileStorm>},
    {"--no-gpu-timing", "", flag<&LaunchOptions::gpuTiming, false>},
    {"--gpu-timing-unfused", "", flag<&LaunchOptions::gpuTimingUnfused>},
    {"--gpu-timing-serial", "", flag<&LaunchOptions::gpuTimingSerial>},
    {"--debug-gpu-cost", "N", count<&LaunchOptions::debugGpuCost>},
    {"--gpu-capture", "", flag<&LaunchOptions::gpuCapture>},
    {"--gpu-capture-frame", "N", also<&LaunchOptions::gpuCapture, count<&LaunchOptions::gpuCaptureFrame>>},
    {"--gpu-capture-max", "N", count<&LaunchOptions::gpuCaptureMax>},
    {"--graph-scenario", "N", count<&LaunchOptions::graphScenario>},
    {"--graph-scenario-wide", "", flag<&LaunchOptions::scenarioWide>},
    {"--graph-scenario-no-async", "", flag<&LaunchOptions::scenarioAsync, false>},
    {"--graph-opt", "off|greedy|plan", choice<&LaunchOptions::graphOpt, kGraphOpt>, "--graph-opt: expected off, greedy or plan",
     Reply::Quoted},
    {"--gpu-driven", "off|on", choice<&LaunchOptions::gpuDriven, kGpuDriven>, "--gpu-driven: expected off or on", Reply::Quoted},
    {"--instances", "N", count<&LaunchOptions::sceneInstances, 1, 16777216>, "--instances: expected 1..16777216"},
    {"--scene-meshes", "N", count<&LaunchOptions::sceneMeshes, 1, 1024>, "--scene-meshes: expected 1..1024"},
    {"--dynamic-cpu", "PCT", checkedReal<&LaunchOptions::dynamicCpuPercent, [](float v) { return v >= 0 && v <= 100; }>,
     "--dynamic-cpu: expected a percentage in 0..100"},
    {"--churn", "N", count<&LaunchOptions::churn>},
    {"--scene-blend", "N", count<&LaunchOptions::sceneBlendEvery>},
    {"--scene-burst", "N", count<&LaunchOptions::sceneBurst>},
    {"--scene-burst-at", "N", count<&LaunchOptions::sceneBurstAt>},
    {"--scene-burst-count", "N", count<&LaunchOptions::sceneBurstCount, 1>, "--scene-burst-count: expected a count >= 1"},
    {"--scene-burst-every", "N", count<&LaunchOptions::sceneBurstEvery>},
    {"--scene-burst-mesh", "N", count<&LaunchOptions::sceneBurstMesh>},
    {"--scene-burst-material", "own|none|random", choice<&LaunchOptions::sceneBurstMaterial, kBurstMaterials>,
     "--scene-burst-material: expected own, none or random"},
    {"--scene-burst-motion", "", flag<&LaunchOptions::sceneBurstMotion>},
    {"--scene-static-hierarchy", "", flag<&LaunchOptions::sceneStaticHierarchy>},
    {"--scene-static-touch", "", flag<&LaunchOptions::sceneStaticTouch>},
    {"--cull-distance", "D", real<&LaunchOptions::cullDistance, [](float v) { return v >= 0; }>,
     "--cull-distance: expected a distance >= 0 (0 = off)"},
    {"--cull-min-pixels", "P", real<&LaunchOptions::cullMinPixels, [](float v) { return v >= 0; }>,
     "--cull-min-pixels: expected a size >= 0 (0 = off)"},
    {"--debug-gpu-scene", "N", count<&LaunchOptions::debugGpuScene>},
    {"--debug-drop-drawable", "N", count<&LaunchOptions::debugDropDrawable>},
    {"--debug-gpu-scene-corrupt", "delta|plane|command|touch|extension",
     choice<&LaunchOptions::debugGpuSceneCorrupt, kSceneCorruptions>,
     "--debug-gpu-scene-corrupt: expected delta, plane, command, touch or extension", Reply::Quoted},
    {"--geometry-path", "indexed|mesh", choice<&LaunchOptions::geometryPath, kGeometryPaths>,
     "--geometry-path: expected indexed or mesh", Reply::Quoted},
    {"--meshlet-cull", "off|frustum|two-phase", choice<&LaunchOptions::meshletCull, kMeshletCulls>,
     "--meshlet-cull: expected off, frustum or two-phase", Reply::Quoted},
    {"--hiz-path", "compute|sampler|auto", choice<&LaunchOptions::hizPath, kHiZPaths>,
     "--hiz-path: expected compute, sampler or auto", Reply::Quoted},
    {"--force-family", "apple9", choice<&LaunchOptions::forceApple9, kForcedFamilies>,
     "--force-family: expected apple9 (capabilities can only be removed)", Reply::Quoted},
    {"--debug-meshlets", "N", count<&LaunchOptions::debugMeshlets>},
    {"--debug-meshlets-corrupt", "id|depth|count|tcount|ocount",
     choice<&LaunchOptions::debugMeshletsCorrupt, kMeshletCorruptions>,
     "--debug-meshlets-corrupt: expected id, depth, count, tcount or ocount", Reply::Quoted},
    {"--rt", "off|on", choice<&LaunchOptions::rtEnabled, kOnOff>, "--rt: expected off or on"},
    {"--subsurface-mode", "diffusion|rt-walk", choice<&LaunchOptions::subsurfaceMode, kSubsurfaceModes>,
     "--subsurface-mode: expected diffusion or rt-walk"},
    {"--subsurface-samples", "N", checkedCount<&LaunchOptions::subsurfaceSamples, 1, 4096>,
     "--subsurface-samples: expected 1..4096"},
    {"--subsurface-steps", "N", checkedCount<&LaunchOptions::subsurfaceSteps, 1, 4096>, "--subsurface-steps: expected 1..4096"},
    {"--material-motion", "", flag<&LaunchOptions::materialMotion>},
    {"--debug-subsurface-history", "reject-never|normal",
     choice<&LaunchOptions::debugSubsurfaceHistoryNoReject, kHistoryRejections>,
     "--debug-subsurface-history: expected reject-never or normal"},
    {"--subsurface-accumulate", "on|off", choice<&LaunchOptions::subsurfaceAccumulate, kOnOff>,
     "--subsurface-accumulate: expected on or off"},
    {"--subsurface-history", "N", checkedCount<&LaunchOptions::subsurfaceHistory, 1, 255>,
     "--subsurface-history: expected 1..255"},
    {"--debug-subsurface-di-diffuse", "keep|drop", choice<&LaunchOptions::debugSubsurfaceDiDiffuse, kKeepDrop>,
     "--debug-subsurface-di-diffuse: expected keep or drop"},
    {"--subsurface-walk-shadows", "on|off", choice<&LaunchOptions::subsurfaceWalkShadows, kOnOff>,
     "--subsurface-walk-shadows: expected on or off"},
    {"--debug-subsurface-walk-lights", "on|off", choice<&LaunchOptions::debugSubsurfaceWalkLights, kOnOff>,
     "--debug-subsurface-walk-lights: expected on or off"},
    {"--atmosphere", "on|off", choice<&LaunchOptions::atmosphere, kOnOff>, "--atmosphere: expected on or off"},
    {"--fog", "on|off", choice<&LaunchOptions::fog, kOnOff>, "--fog: expected on or off"},
    {"--clouds", "on|off", choice<&LaunchOptions::clouds, kOnOff>, "--clouds: expected on or off"},
    {"--cloud-full-rate", "", flag<&LaunchOptions::cloudFullRate>},
    {"--day-length", "S", real<&LaunchOptions::atmoDayLength, [](float v) { return v > 0; }>, "--day-length: seconds >0",
     Reply::Always},
    {"--start-hour", "H", real<&LaunchOptions::atmoStartHour, [](float v) { return v >= 0 && v < 24; }>,
     "--start-hour: expected 0..24", Reply::Always},
    {"--time-jump-every", "N", count<&LaunchOptions::timeJumpEveryN>},
    {"--atmo-freeze-clock", "", flag<&LaunchOptions::atmoFreezeClock>},
    {"--ssr-rough-steps", "N", count<&LaunchOptions::ssrRoughSteps, 2, 512>, "--ssr-rough-steps: expected 2..512", Reply::Always},
    {"--ao-rays", "N", count<&LaunchOptions::aoRays, 1, 64>, "--ao-rays: expected 1..64", Reply::Always},
    {"--ddgi-denoise", "on|off", choice<&LaunchOptions::ddgiDenoise, kOnOff>, "--ddgi-denoise: expected on|off"},
    {"--reflection-boost-samples", "N", count<&LaunchOptions::reflectionBoostSamples, 1, 8>,
     "--reflection-boost-samples: expected 1..8", Reply::Always},
    {"--reflection-boost-roughness", "R",
     real<&LaunchOptions::reflectionBoostRoughness, [](float v) { return v >= 0 && v <= 1; }>,
     "--reflection-boost-roughness: expected [0,1]", Reply::Always},
    {"--reflection-boost-frames", "N", count<&LaunchOptions::reflectionBoostFrames, 0, 64>,
     "--reflection-boost-frames: expected 0..64", Reply::Always},
    {"--specular-max-history", "N", count<&LaunchOptions::specularMaxHistory, 1, 256>, "--specular-max-history: expected 1..256",
     Reply::Always},
    {"--ao-atrous-iterations", "N", count<&LaunchOptions::aoAtrousIterations, 1, 5>, "--ao-atrous-iterations: expected 1..5",
     Reply::Always},
    {"--specular-atrous-iterations", "N", count<&LaunchOptions::specularAtrousIterations, 1, 5>,
     "--specular-atrous-iterations: expected 1..5", Reply::Always},
    {"--reflection-regularization-scale", "K",
     real<&LaunchOptions::reflectionRegularizationScale, [](float v) { return v >= 1 && v <= 100; }>,
     "--reflection-regularization-scale: expected [1,100]", Reply::Always},
    {"--atmo-scattering-scale", "X", real<&LaunchOptions::atmoScatteringScale, [](float v) { return v > 0 && v <= 100; }>,
     "--atmo-scattering-scale: expected (0,100]", Reply::Always},
    {"--atmo-ozone-scale", "X", real<&LaunchOptions::atmoOzoneScale, [](float v) { return v >= 0 && v <= 100; }>,
     "--atmo-ozone-scale: expected [0,100]", Reply::Always},
    {"--atmo-mie-g", "G", real<&LaunchOptions::atmoMieG, [](float v) { return std::abs(v) < 0.99f; }>,
     "--atmo-mie-g: expected (-0.99,0.99)", Reply::Always},
    {"--atmo-ground-albedo", "A", real<&LaunchOptions::atmoGroundAlbedo, [](float v) { return v >= 0 && v <= 1; }>,
     "--atmo-ground-albedo: expected [0,1]", Reply::Always},
    {"--planet-camera-height", "M", real<&LaunchOptions::planetCameraHeight, [](float v) { return v >= 0; }>,
     "--planet-camera-height: metres >=0", Reply::Always},
    {"--reflections", "off|ssr|rt|probes", choice<&LaunchOptions::reflections, kReflectionModes>,
     "--reflections: expected off, ssr, rt or probes"},
    {"--ao", "off|gtao|rtao", choice<&LaunchOptions::ao, kAoModes>, "--ao: expected off, gtao or rtao"},
    {"--lighting-denoise", "off|custom|metalfx", choice<&LaunchOptions::lightingDenoise, kDenoiseModes>,
     "--lighting-denoise: expected off, custom or metalfx"},
    {"--lighting-denoise-energy", "on|off", choice<&LaunchOptions::lightingDenoiseEnergy, kOnOff>,
     "--lighting-denoise-energy: expected on or off"},
    {"--ao-radius", "M", real<&LaunchOptions::aoRadius, [](float v) { return v > 0 && v <= 100; }>,
     "--ao-radius: expected world metres in (0,100]", Reply::Always},
    {"--reflection-bounces", "N", count<&LaunchOptions::reflectionBounces, 0, 3>, "--reflection-bounces: expected 0..3",
     Reply::Always},
    {"--reflection-samples", "N", count<&LaunchOptions::reflectionSamples, 1, 8>, "--reflection-samples: expected 1..8",
     Reply::Always},
    {"--reflection-capture-probe", "", flag<&LaunchOptions::reflectionCaptureProbe>},
    {"--shadows", "off|csm|rt", choice<&LaunchOptions::shadows, kShadowModes>, "--shadows: expected off, csm or rt"},
    {"--contact-shadows", "off|on", choice<&LaunchOptions::contactShadows, kOnOff>, "--contact-shadows: expected off or on"},
    {"--shadow-cache", "off|on", choice<&LaunchOptions::shadowCache, kOnOff>, "--shadow-cache: expected off or on"},
    {"--lighting", "legacy|brute|clustered|restir", choice<&LaunchOptions::directLighting, kLightingModes>,
     "--lighting: expected legacy, brute, clustered or restir"},
    {"--gi", "off|ddgi|cache|restir", choice<&LaunchOptions::gi, kGiModes>, "--gi: expected off, ddgi, cache or restir"},
    {"--local-light-count", "N", count<&LaunchOptions::localLightCount, 0, 16384>, "--local-light-count: max 16384",
     Reply::Always},
    {"--area-lights", "", flag<&LaunchOptions::areaLights>},
    {"--stationary-lights", "", flag<&LaunchOptions::stationaryLights>},
    {"--lighting-preset", "full|reduced", choice<&LaunchOptions::reducedLighting, kLightingPresets>,
     "--lighting-preset: expected full or reduced"},
    {"--shadow-map-size", "N", count<&LaunchOptions::shadowMapResolution>},
    {"--lighting-seed", "N", count<&LaunchOptions::lightingSeed>},
    {"--lighting-candidates", "N", count<&LaunchOptions::lightingCandidates>},
    {"--lighting-spatial-samples", "N", count<&LaunchOptions::lightingSpatialSamples>},
    {"--gi-spacing", "M", real<&LaunchOptions::giSpacing, [](float v) { return v > 0; }>, "--gi-spacing: expected metres >0",
     Reply::Always},
    {"--gi-rays", "N", count<&LaunchOptions::giRays>},
    {"--transmission-motion", "", flag<&LaunchOptions::transmissionMotion>},
    {"--resolve-features", "union|all", choice<&LaunchOptions::resolveFeaturesAll, kResolveFeatures>,
     "--resolve-features: expected union or all"},
    {"--debug-class-drop-lobes", "MASK", count<&LaunchOptions::debugClassDropLobes, 0, 0x1FF>,
     "--debug-class-drop-lobes: expected a lobe mask up to 511"},
    {"--debug-class-budget", "N", count<&LaunchOptions::debugClassBudget, 1, 16>, "--debug-class-budget: expected 1..16"},
    {"--material-toggle-every", "N", count<&LaunchOptions::materialToggleEvery>},
    {"--denoised-fixture-prewarm-ms", "MS", count<&LaunchOptions::denoisedFixturePrewarmMs, 1, 120000>,
     "--denoised-fixture-prewarm-ms: expected 1..120000", Reply::Always},
    {"--denoised-fixture-pre-exposed", "", flag<&LaunchOptions::denoisedFixturePreExposed>},
    {"--legacy-environment", "", flag<&LaunchOptions::legacyEnvironment>},
    {"--debug-probe-no-parallax", "", flag<&LaunchOptions::debugProbeNoParallax>},
    {"--metalfx-native-diagnostic", "", flag<&LaunchOptions::metalfxNativeDiagnostic>},
    {"--denoised-fixture-auto-exposure", "", flag<&LaunchOptions::denoisedFixtureAutoExposure>},
    {"--denoised-fixture-manual-exposure-control", "", flag<&LaunchOptions::denoisedFixtureManualExposureControl>},
    {"--fog-homogeneous", "", flag<&LaunchOptions::fogHomogeneous>},
    {"--fog-height-fixture", "K", real<&LaunchOptions::fogFixtureFalloff, [](float v) { return v > 0 && v <= 1; }>,
     "--fog-height-fixture: falloff per metre in (0,1]", Reply::Always},
    {"--fog-density", "K", real<&LaunchOptions::fogDensity, [](float v) { return v > 0 && v <= 1; }>,
     "--fog-density: extinction per metre in (0,1]", Reply::Always},
    {"--fog-height-falloff", "K", real<&LaunchOptions::fogHeightFalloff, [](float v) { return v >= 0 && v <= 1; }>,
     "--fog-height-falloff: per metre in [0,1]", Reply::Always},
    {"--fog-far", "M", real<&LaunchOptions::fogFar, [](float v) { return v > 1 && v <= 10000; }>,
     "--fog-far: metres in (1,10000]", Reply::Always},
    {"--cloud-march-steps", "N", count<&LaunchOptions::cloudMarchSteps, 1, 512>, "--cloud-march-steps: expected 1..512",
     Reply::Always},
    {"--fog-history", "on|off", choice<&LaunchOptions::fogHistory, kOnOff>, "--fog-history: expected on or off"},
    {"--fog-local-samples", "N", count<&LaunchOptions::fogLocalSamples, 1, 16>, "--fog-local-samples: expected 1..16",
     Reply::Always},
    {"--camera-climb", "V", real<&LaunchOptions::cameraClimb, [](float v) { return std::abs(v) <= 10000; }>,
     "--camera-climb: m/s in [-10000,10000]", Reply::Always},
    {"--camera-pitch", "DEG", real<&LaunchOptions::cameraPitch, [](float v) { return std::abs(v) <= 85; }>,
     "--camera-pitch: degrees in [-85,85]", Reply::Always},
    {"--camera-yaw-rate", "DEG", real<&LaunchOptions::cameraYawRate, [](float v) { return std::abs(v) <= 720; }>,
     "--camera-yaw-rate: degrees per second in [-720,720]", Reply::Always},
    {"--camera-aim-sun", "DEG", real<&LaunchOptions::cameraAimSun, [](float v) { return std::abs(v) <= 60; }>,
     "--camera-aim-sun: pitch offset degrees in [-60,60]", Reply::Always},
    {"--debug-volume-corrupt", "units|history|light|lut|moon|stale-fog|cloud-edge",
     choice<&LaunchOptions::debugVolumeCorrupt, kVolumeCorruptions>,
     "--debug-volume-corrupt: expected units, history, light, lut, moon, stale-fog or cloud-edge"},
    {"--debug-reflection-corrupt", "history|motion|normal",
     choice<&LaunchOptions::debugReflectionCorrupt, kReflectionCorruptions>,
     "--debug-reflection-corrupt: expected history, motion or normal"},
    {"--export-reference-frame", "N", count<&LaunchOptions::exportReferenceFrame>},
    {"--capture-linear-frame", "N", count<&LaunchOptions::captureLinearFrame>},
    {"--capture-linear-accumulate", "N", count<&LaunchOptions::captureLinearAccumulate, 1>,
     "--capture-linear-accumulate: expected a positive frame count"},
    {"--debug-lighting", "N", count<&LaunchOptions::debugLighting>},
    {"--debug-lobe-guide", "N", count<&LaunchOptions::debugLobeGuide>},
    {"--debug-transmission-both-branches", "", flag<&LaunchOptions::debugTransmissionBothBranches>},
    {"--debug-lobe-guide-corrupt", "", flag<&LaunchOptions::debugLobeGuideCorrupt>},
    {"--debug-lobe-guide-no-rog", "", flag<&LaunchOptions::debugLobeGuideNoRog>},
    {"--debug-lobe-guide-delay", "", flag<&LaunchOptions::debugLobeGuideDelay>},
    {"--debug-gi-no-visibility", "", flag<&LaunchOptions::debugGiNoVisibility>},
    {"--debug-transmittance-inject", "", flag<&LaunchOptions::debugTransmittanceInject>},
    {"--debug-transmittance-dedup", "on|off", choice<&LaunchOptions::debugTransmittanceDedup, kOnOff>,
     "--debug-transmittance-dedup: expected on or off"},
    {"--debug-transmittance-map", "on|off", choice<&LaunchOptions::debugTransmittanceMap, kOnOff>,
     "--debug-transmittance-map: expected on or off"},
    {"--debug-glass-tint", "entry|camera", choice<&LaunchOptions::debugGlassTintCameraOnly, kGlassTints>,
     "--debug-glass-tint: expected entry or camera"},
    {"--debug-receiver-own", "on|off", choice<&LaunchOptions::debugReceiverOwn, kOnOff>,
     "--debug-receiver-own: expected on or off"},
    {"--debug-csm-plane", "on|off", choice<&LaunchOptions::debugCsmPlane, kOnOff>, "--debug-csm-plane: expected on or off"},
    {"--debug-gi-corrupt", "cache|probe|pdf", choice<&LaunchOptions::debugGiCorrupt, kGiCorruptions>,
     "--debug-gi-corrupt: expected cache, probe or pdf"},
    {"--debug-lighting-corrupt", "bias|caster|history|cache|pdf|light|overflow",
     choice<&LaunchOptions::debugLightingCorrupt, kLightingCorruptions>,
     "--debug-lighting-corrupt: expected bias, caster, history, cache, pdf, light or overflow"},
    {"--rt-tlas-rebuild-every", "N", count<&LaunchOptions::rtTlasRebuildEvery>},
    {"--rt-proxy", "off|manifest", choice<&LaunchOptions::rtProxyManifest, kRtProxies>, "--rt-proxy: expected off or manifest"},
    {"--debug-rt", "N", count<&LaunchOptions::debugRt>},
    {"--debug-rt-proxy-transition", "mask|emissive|reassign|full-upload",
     choice<&LaunchOptions::debugRtProxyTransition, kProxyTransitions>,
     "--debug-rt-proxy-transition: expected mask, emissive, reassign or full-upload"},
    {"--debug-rt-deform", "", flag<&LaunchOptions::debugRtDeform>},
    {"--debug-rt-corrupt", "transform|mask|blas", choice<&LaunchOptions::debugRtCorrupt, kRtCorruptions>,
     "--debug-rt-corrupt: expected transform, mask or blas"},
    {"--rt-probe", "primary|shadow|ao|diffuse", choice<&LaunchOptions::rtProbe, kRtProbes>,
     "--rt-probe: expected primary, shadow, ao or diffuse"},
    {"--debug-view", "none|meshlets|cull|hiz|rt", choice<&LaunchOptions::debugView, kDebugViews>,
     "--debug-view: expected none, meshlets, cull, hiz or rt", Reply::Quoted},
    {"--debug-hiz-level", "L", count<&LaunchOptions::debugHiZLevel, 0, 15>, "--debug-hiz-level: expected 0..15"},
    {"--meshlet-builder", "standard|spatial", choice<&LaunchOptions::meshletSpatial, kMeshletBuilders>,
     "--meshlet-builder: expected standard or spatial", Reply::Quoted},
    {"--meshlet-max-vertices", "N", count<&LaunchOptions::meshletMaxVertices, 3, 128>,
     "--meshlet-max-vertices: expected 3..128 (mesh shader output limit)"},
    {"--meshlet-max-triangles", "N", count<&LaunchOptions::meshletMaxTriangles, 1, 128>,
     "--meshlet-max-triangles: expected 1..128 (mesh shader output limit)"},
    {"--capture-every", "N", count<&LaunchOptions::captureEvery, 1>, "--capture-every must be positive"},
    {"--temporal-script", "", flag<&LaunchOptions::temporalScript>},
    {"--exposure-script", "", flag<&LaunchOptions::exposureScript>},
    {"--offscreen", "", flag<&LaunchOptions::offscreen>},
    {"--frames-in-flight", "N", count<&LaunchOptions::framesInFlight, 1, 3>, "--frames-in-flight: expected 1..3"},
    {"--debug-motion-scale", "X", real<&LaunchOptions::debugMotionScale, [](float v) { return std::abs(v) <= 2; }>,
     "--debug-motion-scale: expected -2..2"},
    {"--debug-jitter-variant", "N", count<&LaunchOptions::jitterVariant, 0, 3>, "--debug-jitter-variant: expected 0..3"},
    {"--debug-feedback-delay-ms", "N", count<&LaunchOptions::feedbackDelayMs, 0, 1000>, "Feedback delay is limited to 1000 ms"},
    {"--debug-feedback-error", "N", count<&LaunchOptions::feedbackFailFrame>},
    {"--output", "sdr|edr|auto", posting<choice<&LaunchOptions::displayOutput, kOutputs>>, "--output: expected sdr, edr or auto"},
    {"--tile-resolve", "", flag<&LaunchOptions::tileResolve>},
    {"--adaptive-shading", "", flag<&LaunchOptions::adaptiveShading>},
    {"--debug-adaptive-no-history", "", flag<&LaunchOptions::debugAdaptiveNoHistory>},
    {"--debug-upscaler-reset", "", posting<flag<&LaunchOptions::debugUpscalerReset>>},
    {"--debug-visibility", "", flag<&LaunchOptions::debugVisibility>},
    {"--debug-exposure-corrupt", "", posting<flag<&LaunchOptions::debugExposureCorrupt>>},
    {"--debug-motion-corrupt", "", flag<&LaunchOptions::debugMotionCorrupt>},
    {"--debug-guide-corrupt", "", flag<&LaunchOptions::debugGuideCorrupt>},
    {"--debug-history-corrupt", "", flag<&LaunchOptions::debugHistoryCorrupt>},
    {"--debug-post-curves", "", posting<flag<&LaunchOptions::debugPostCurves>>},
    {"--debug-post-curves-corrupt", "", flag<&LaunchOptions::debugPostCurvesCorrupt>},
    {"--debug-neutral-mip-bias", "", posting<flag<&LaunchOptions::debugNeutralMipBias>>},
    {"--post", "", flag<&LaunchOptions::post>},
    {"--upscaler", "native|temporal", posting<choice<&LaunchOptions::temporalUpscale, kUpscalers>>,
     "--upscaler: expected native or temporal"},
    {"--auto-exposure", "", posting<flag<&LaunchOptions::autoExposure>>},
    {"--tonemap", "aces|agx|custom", posting<choice<&LaunchOptions::tonemap, kTonemaps>>,
     "--tonemap: expected aces, agx or custom"},
    {"--settled-reference", "N", count<&LaunchOptions::settledReference, 16, 64>, "--settled-reference: expected 16..64 samples"},
    {"--metalfx-mode", "isolated|direct", choice<&LaunchOptions::isolatedMetalFX, kMetalfxModes>,
     "--metalfx-mode must be isolated or direct"},
    {"--metalfx-resize-settle", "N", count<&LaunchOptions::metalfxResizeSettleFrames, 0, 120>,
     "--metalfx-resize-settle: expected 0..120 frames"},
    {"--debug-frame-delay-ms", "N", count<&LaunchOptions::debugFrameDelayMs, 0, 1000>,
     "Frame diagnostic delay must be at most 1000 ms"},
    {"--debug-metalfx-worker-delay-ms", "N", count<&LaunchOptions::debugMetalFXWorkerDelayMs, 0, 2000>,
     "Worker delay must be at most 2000 ms"},
    {"--debug-metalfx-worker-crash", "N", count<&LaunchOptions::debugMetalFXWorkerCrash>},
    {"--render-scale", "S", posting<real<&LaunchOptions::renderScale, [](float v) { return v >= 0.5f && v <= 1; }>>,
     "--render-scale: expected 0.5..1"},
    {"--sharpen", "S", posting<real<&LaunchOptions::sharpening, [](float v) { return v >= 0 && v <= 1; }>>,
     "--sharpen: expected 0..1"},
    {"--tone-white", "W", posting<real<&LaunchOptions::toneWhite, [](float v) { return v >= 0.1f && v <= 100; }>>,
     "--tone-white: expected 0.1..100"},
    {"--dynamic-resolution", "", posting<flag<&LaunchOptions::dynamicResolution>>},
    {"--drs-budget", "MS", posting<real<&LaunchOptions::drsBudget, [](float v) { return v >= 0.1f && v <= 100; }>>,
     "--drs-budget: expected 0.1..100 ms"},
    {"--resolution-script", "N", posting<count<&LaunchOptions::resolutionScript>>},
    {"--temporal-views", "N", posting<count<&LaunchOptions::temporalViews, 1, 4>>, "--temporal-views: expected 1..4"},
    {"--render-path", "forward|visibility", choice<&LaunchOptions::visibility, kRenderPaths>,
     "--render-path: expected forward or visibility"},
    {"--material-binning", "on|off", choice<&LaunchOptions::materialBinning, kOnOff>, "--material-binning: expected on or off"},
    {"--culling-script", "", flag<&LaunchOptions::cullingScript>},
    {"--meshlet-min-pixels", "P", real<&LaunchOptions::meshletMinPixels, [](float v) { return v >= 0; }>,
     "--meshlet-min-pixels: expected a size >= 0 (0 = off)"},
    {"--meshlet-triangle-cull", "on|off", choice<&LaunchOptions::meshletTriangleCull, kOnOff>,
     "--meshlet-triangle-cull: expected on or off", Reply::Quoted},
    {"--specular-ms", "on|off", choice<&LaunchOptions::specularMs, kOnOff>, "--specular-ms: expected on or off", Reply::Quoted},
    {"--thin-gi-back", "on|off", choice<&LaunchOptions::thinGiBack, kOnOff>, "--thin-gi-back: expected on or off", Reply::Quoted},
    {"--meshlet-object", "on|off", choice<&LaunchOptions::meshletObjectStage, kOnOff>, "--meshlet-object: expected on or off",
     Reply::Quoted},
    {"--history-reset-every", "N", count<&LaunchOptions::historyResetEvery>},
    {"--graph-no-alias", "", flag<&LaunchOptions::graphNoAlias>},
    {"--graph-remat-cost", "N", count<&LaunchOptions::graphRematCost>},
    {"--graph-scenario-views", "N", count<&LaunchOptions::scenarioViews, 1, 6>, "--graph-scenario-views: expected 1..6"},
    {"--transparency", "on|off", choice<&LaunchOptions::transparency, kOnOff>, "--transparency: expected on or off",
     Reply::Quoted},
    {"--transmission", "rt|probes|raster|auto", choice<&LaunchOptions::transmission, kTransmissions>,
     "--transmission: expected rt, probes, raster or auto", Reply::Quoted},
    {"--oit-debug", "rows|overflow", choice<&LaunchOptions::oitDebug, kOitViews>, "--oit-debug: expected rows or overflow",
     Reply::Quoted},
    {"--debug-oit-order", "forward|reversed|shuffle:N", storeOitOrder,
     "--debug-oit-order: expected forward, reversed or shuffle:N", Reply::Quoted},
    {"--debug-oit-skew", "N", numbered<&LaunchOptions::debugOitSkew, 1, 100000>,
     "--debug-oit-skew: expected an integer in 1 ... 100000"},
    {"--debug-oit-burst", "", flag<&LaunchOptions::debugOitBurst>},
    {"--debug-imageblock", "BYTES", storeImageblock, "--debug-imageblock: expected an integer in 4 ... 128"},
    {"--debug-transparency-corrupt",
     "unsorted|overflow-opaque|sun|visibility|gi-normal|fog-opaque-depth|caster-opaque|tlas-opaque|cull-mirrored|lag|reactive-off|reactive-limit-1|always-present|blend-gate-off|tt-gradient|lag-no-reset|footprint-lit|stack-raster|no-full-twins|drawn-held|held-unroute|rebuild-unroute|union-unwaited",
     listed<&LaunchOptions::debugTransparencyCorrupt, kTransparencyCorruptions>, "--debug-transparency-corrupt: expected ",
     Reply::Quoted},
    {"--debug-transparency-indexed", "", flag<&LaunchOptions::debugTransparencyIndexed>},
    {"--debug-opaque-pyramid", "", flag<&LaunchOptions::debugOpaquePyramid>},
    {"--debug-opaque-pyramid-corrupt", "box", choice<&LaunchOptions::debugOpaquePyramidCorrupt, kPyramidCorruptions>,
     "--debug-opaque-pyramid-corrupt: expected box", Reply::Quoted},
    {"--debug-opaque-depth", "N", count<&LaunchOptions::debugOpaqueDepth>},
    {"--debug-opaque-depth-corrupt", "meshlet-depth", choice<&LaunchOptions::debugOpaqueDepthCorrupt, kDepthCorruptions>,
     "--debug-opaque-depth-corrupt: expected meshlet-depth", Reply::Quoted},
    {"--debug-transmission-route", "on|off", choice<&LaunchOptions::debugTransmissionRoute, kOnOff>,
     "--debug-transmission-route: expected on or off", Reply::Quoted},
    {"--particles", "on|off", choice<&LaunchOptions::particles, kOnOff>, "--particles: expected on or off", Reply::Quoted},
    {"--particle-capacity", "N",
     also<&LaunchOptions::particleCapacityGiven, numbered<&LaunchOptions::particleCapacity, 1, PARTICLE_CAPACITY_MAX>>,
     "--particle-capacity: expected an integer in 1 ... 1048576"},
    {"--particle-sort", "on|off", also<&LaunchOptions::particleSortGiven, choice<&LaunchOptions::particleSort, kOnOff>>,
     "--particle-sort: expected on or off", Reply::Quoted},
    {"--debug-particles", "N", count<&LaunchOptions::debugParticles>},
    {"--debug-particles-corrupt", "order|seed|drop|skip-group|reseed",
     listed<&LaunchOptions::debugParticlesCorrupt, kParticleCorruptions>, "--debug-particles-corrupt: expected ", Reply::Quoted},
    {"--debug-particles-dump", "DIR", path<&LaunchOptions::debugParticlesDump>, "--debug-particles-dump: expected a directory"},
    {"--decals", "on|off", choice<&LaunchOptions::decals, kOnOff>, "--decals: expected on or off", Reply::Quoted},
    {"--debug-decals", "N", count<&LaunchOptions::debugDecals>},
    {"--debug-decals-corrupt", "mask|after-guides|no-overflow|quad-derivatives|normal-lerp|emission-guide|order|attach|stale",
     listed<&LaunchOptions::debugDecalsCorrupt, kDecalCorruptions>, "--debug-decals-corrupt: expected ", Reply::Quoted},
    {"--capture-linear-level", "N", count<&LaunchOptions::captureLinearLevel>},
    {"--export-fog", "DIR", path<&LaunchOptions::exportFog>, "--export-fog: expected a directory"},
};

static_assert([] {
    for (size_t i = 0; i < std::size(kOptions); ++i)
        for (size_t j = i + 1; j < std::size(kOptions); ++j)
            if (kOptions[i].name == kOptions[j].name) return false;
    return true;
}(), "two options have the same name");

// The options that mean nothing without --rt on.
constexpr std::array<std::string_view, 7> kRtSettings{
    "--rt-tlas-rebuild-every", "--rt-proxy-manifest", "--debug-rt", "--debug-rt-proxy-transition", 
    "--debug-rt-deform", "--debug-rt-corrupt", "--rt-probe"};

const Option* findOption(std::string_view name) {
    const auto* found = std::ranges::find(kOptions, name, &Option::name);
    return found == std::end(kOptions) ? nullptr : found;
}

std::string refusalText(const Option& option, Read read, std::string_view value, std::string refusal) {
    const std::string name(option.name), got = ", got '" + std::string(value) + "'";
    if (option.reply != Reply::Always) {
        if (read == Read::Missing) return name + " requires a value";
        if (read == Read::NotInteger) return name + ": expected a non-negative integer" + got;
        if (read == Read::NotNumber) return name + ": expected a number" + got;
    }
    return option.reply == Reply::Quoted ? refusal + got : refusal;
}

} // namespace

bool parseLaunchOptions(int argc, const char* const* argv, int benchCount,
                        LaunchOptions& out, std::string& error) {
    out = LaunchOptions{};
    bool rtSettingsSpecified = false,fixturePrewarmSpecified=false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (!arg.starts_with("--")) continue;

        if (const Option* option = findOption(arg)) {
            std::string_view value;
            std::string      refusal(option->refusal);
            Read             read = Read::Ok;
            if (!option->value.empty()) {
                if (i + 1 < argc) value = argv[++i];
                else read = Read::Missing;
            }
            if (read == Read::Ok) read = option->store(out, value, benchCount, refusal);
            if (read != Read::Ok) {
                error = refusalText(*option, read, value, std::move(refusal));
                return false;
            }
            rtSettingsSpecified |= std::ranges::find(kRtSettings, arg) != kRtSettings.end();
            fixturePrewarmSpecified |= arg == "--denoised-fixture-prewarm-ms";
            continue;
        }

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
            const auto number = readU32(*value);
            if (!number) {
                error = std::string(arg) + ": expected a non-negative integer, got '" + std::string(*value) + "'";
                return false;
            }
            target = *number;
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
        } else if (arg == "--switch-sequence") {
            // F16 6.14a.d12: the benches --switch-every visits, in order and cyclically (1-based like --bench).
            const auto value = needValue();
            if (!value) return false;
            out.switchSequence.clear();
            size_t begin = 0;
            while (begin <= value->size()) {
                size_t end = value->find(',', begin);
                if (end == std::string_view::npos) end = value->size();
                const auto bench = readU32(value->substr(begin, end - begin));
                if (!bench || *bench < 1 || *bench > static_cast<u32>(benchCount)) {
                    error = "--switch-sequence: expected a comma list of benches 1.." + std::to_string(benchCount) + ", got '" + std::string(*value) + "'";
                    return false;
                }
                out.switchSequence.push_back(*bench - 1);
                begin = end + 1;
            }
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
        } else if (arg == "--pipeline-archive") {
            if (!needString(out.pipelineArchivePath)) return false;
        } else if (arg == "--harvest-pipelines") {
            if (!needString(out.harvestPipelinesPath)) return false;
        } else if (arg == "--debug-material-module") {
            std::string v;
            if (!needString(v)) return false;
            if (v != "exact" && v != "fast" && v != "exact-all") {
                error = "--debug-material-module: expected exact, fast or exact-all, got '" + v + "'";
                return false;
            }
            out.debugMaterialModuleFast = v == "fast";
            out.debugMaterialModuleAll  = v == "exact-all";
        } else if (arg == "--frame-trace") {
            if (!needString(out.frameTracePath)) return false;
        } else if (arg == "--shader-dir") {
            if (!needString(out.shaderDir)) return false;
        } else if (arg == "--debug-hot-reload") {
            if (!needString(out.debugHotReloadPath)) return false;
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
        } else if (arg == "--graph-scenario-size") {
            const auto value = needValue();
            if (!value) return false;
            const size_t x = value->find('x');
            const auto w = readU32(value->substr(0, x));
            const auto h = x == std::string_view::npos ? std::nullopt : readU32(value->substr(x + 1));
            if (!w || !h || *w < 64 || *h < 64 || *w > 16384 || *h > 16384) {
                error = "--graph-scenario-size: expected WxH (64..16384), got '" + std::string(*value) + "'";
                return false;
            }
            out.scenarioWidth  = *w;
            out.scenarioHeight = *h;
        } else if (arg == "--graph-scenario-work") {
            const auto value = needValue();
            if (!value) return false;
            const auto work = readFloat(*value);
            if (!work || !(*work > 0.0f) || *work > 64.0f) {
                error = "--graph-scenario-work: expected a factor in (0, 64], got '" + std::string(*value) + "'";
                return false;
            }
            out.scenarioWork = *work;
        } else if (arg == "--graph-plan") {
            if (!needString(out.graphPlanPath)) return false;
        } else if (arg == "--reflection-probe") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--reflection-probe: expected cooked path";return false;}out.reflectionProbePath=*v;
        } else if (arg == "--shadow-transmittance-divisor") {
            if (!needCount(out.shadowTransmittanceDivisor)) return false;
            if (out.shadowTransmittanceDivisor != 1 && out.shadowTransmittanceDivisor != 2 && out.shadowTransmittanceDivisor != 4) {
                error = "--shadow-transmittance-divisor: expected 1, 2 or 4"; return false;
            }
        } else if (arg == "--gi-probe-anchor") {
            auto v=needValue();if(!v)return false;std::string text(*v);const char* next=text.c_str();
            for(u32 i=0;i<3;++i){char* end=nullptr;out.giAnchor[i]=std::strtof(next,&end);if(end==next||!std::isfinite(out.giAnchor[i])||(i<2?*end!=',':*end!=0)){error="--gi-probe-anchor: expected finite X,Y,Z";return false;}next=end+1;}
            out.giProbeAnchor=true;
        } else if (arg == "--gi-grid") {
            auto v=needValue();if(!v)return false;size_t start=0;
            for(u32 i=0;i<3;++i){const auto end=v->find('x',start);const auto text=v->substr(start,end==std::string_view::npos?v->size()-start:end-start);
                const auto size=readU32(text);if(size)out.giGrid[i]=*size;
                if(!size||*size<2||*size>32||(i<2?end==std::string_view::npos:end!=std::string_view::npos)){error="--gi-grid: expected 2..32 x 2..32 x 2..32";return false;}start=end+1;}
        } else if (arg == "--reflection-scene") {
            auto v=needValue();if(!v)return false;if(!ReflectionValidation::validScenario(*v)){error="--reflection-scene: unknown scenario";return false;}out.reflectionScene=*v;
        } else if (arg == "--material-scenario") {
            auto v=needValue();if(!v)return false;
            if(!MaterialValidation::validScenario(*v)&&!TransmissionValidation::validScenario(*v)&&!isTransparencyBenchScenario(*v)&&!isParticleBenchScenario(*v)&&!isDecalBenchScenario(*v)&&!TransmissiveShadowValidation::validScenario(*v)&&!GlassReceiverValidation::validScenario(*v)&&!ChessFixture::validScenario(*v)&&!TerrainFixture::validScenario(*v)){error="--material-scenario: unknown scenario";return false;}out.materialScene=*v;
        } else if (arg == "--export-class-manifest") {
            if (!needString(out.exportClassManifest)) return false;
        } else if (arg == "--lighting-scene") {
            auto v=needValue();if(!v)return false;
            if(!LightingValidation::validScenario(*v)){error="--lighting-scene: unknown analytic scenario";return false;}out.lightingScene=*v;
        } else if (arg == "--denoised-fixture") {
            auto v=needValue();if(!v)return false;
            if(*v!="constant"&&*v!="impulse"&&*v!="channels"&&*v!="lifecycle"&&*v!="wide-hdr"){error="--denoised-fixture: expected constant, impulse, channels, lifecycle or wide-hdr";return false;}out.denoisedFixture=*v;
        } else if (arg == "--denoised-fixture-output") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--denoised-fixture-output: expected output directory";return false;}out.denoisedFixtureOutput=*v;
        } else if (arg == "--fog-grid") {
            auto v=needValue();if(!v)return false;unsigned x=0,y=0,z=0;char a=0,b=0,tail=0;
            if(std::sscanf(std::string(*v).c_str(),"%u%c%u%c%u%c",&x,&a,&y,&b,&z,&tail)!=5||a!='x'||b!='x'||x<2||y<2||z<2||x>256||y>256||z>128){
                error="--fog-grid: expected XxYxZ with X,Y in 2..256 and Z in 2..128";return false;}
            out.fogGrid[0]=x;out.fogGrid[1]=y;out.fogGrid[2]=z;
        } else if (arg == "--volume-oracle") {
            auto v=needValue();if(!v||v->empty()||v->starts_with("--")){error="--volume-oracle: expected output directory";return false;}out.volumeOracle=*v;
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
            else{error="--capture-linear-signal: expected hdr, indirect-diffuse, indirect-diffuse-filtered, direct, shadow, shadow-position, shadow-normal, specular, specular-filtered, ao, ao-filtered, cloud-transmittance, reactive, opaque, opaque-pyramid, opaque-depth, guide-albedo, guide-normal, guide-material, guide-emission or resolve-normal";return false;}
        } else if (arg == "--export-reference") {
            auto v = needValue(); if (!v || v->empty() || v->starts_with("--")) {
                error = "--export-reference: expected output directory"; return false;
            }
            out.exportReference = *v;
        } else if (arg == "--debug-lobe-guide-dump") {
            auto v = needValue();
            if (!v || v->empty() || v->starts_with("--")) { error = "--debug-lobe-guide-dump: expected a file path"; return false; }
            out.debugLobeGuideDump = std::string(*v);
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
        } else if (arg == "--capture-sequence") {
            if (!needString(out.captureSequence))
                return false;
        } else if (arg == "--reference-scale") {
            if (!needCount(out.referenceScale))
                return false;
            out.post = true;
            if (out.referenceScale != 1 && out.referenceScale != 2 && out.referenceScale != 4 &&
                out.referenceScale != 8) {
                error = "--reference-scale: expected 1, 2, 4 or 8";
                return false;
            }
        } else if (arg == "--scene") {
            if (!needString(out.scenePath))
                return false;
        } else if (arg == "--resolution") {
            const auto value = needValue();
            if (!value) return false;
            const size_t x = value->find('x');
            const auto w = x == std::string_view::npos ? std::nullopt : readU32(value->substr(0, x));
            const auto h = w ? readU32(value->substr(x + 1)) : std::nullopt;
            if (w) out.resolutionWidth = *w;
            if (h) out.resolutionHeight = *h;
            if (!w || !h || *w < 64 || *h < 64 || *w > 8192 || *h > 8192) {
                error = "--resolution: expected WxH in pixels (64..8192), got '" + std::string(*value) + "'";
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
            error = "unknown option " + std::string(arg);
            return false;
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
    if(out.lightingDenoise==LightingDenoiseMode::MetalFX || out.atmosphere || out.fog || out.clouds || !out.denoisedFixture.empty())out.post=true;
    // Applied after the loop, so that no earlier or later option can undo them.
    if (out.post || out.tileResolve || out.adaptiveShading || out.debugVisibility)
        out.visibility = true;
    if (out.tileResolve || out.adaptiveShading)
        out.materialBinning = false;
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
    const bool lighting = opaqueLightingReceivers(out);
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
        (!out.visibility || out.geometryPath != GeometryPath::Mesh || !needsDirectLightingPasses(out))) {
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
    return true;
}

} // namespace phosphor
