#include "options/launch_options.h"
#include "core/capture_signals.h"
#include "options/option_table.h"
#include "options/launch_options_f17.h"
#include "renderer/gpu_types.h"
#include "testbench/lighting_validation.h"
#include "testbench/reflection_validation.h"
#include "testbench/scenario_catalogue.h"
#include "testbench/testbench.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace phosphor {

namespace {

constexpr Words<bool, 2> kCompileQos{{{"utility", false}, {"interactive", true}}};
constexpr Words<OverlayMode, 5> kOverlays{{{"none", OverlayMode::None}, {"overdraw", OverlayMode::Overdraw},
    {"lights", OverlayMode::LightCount}, {"tilecost", OverlayMode::TileCost}, {"timings", OverlayMode::Timings}}};
constexpr Words<GraphOptMode, 3> kGraphOpt{{{"off", GraphOptMode::Off}, {"greedy", GraphOptMode::Greedy},
    {"plan", GraphOptMode::Plan}}};
constexpr Words<GpuDrivenMode, 2> kGpuDriven{{{"off", GpuDrivenMode::Off}, {"on", GpuDrivenMode::On}}};
constexpr Words<OwnMaterial, 3> kBurstMaterials{{{"own", OwnMaterial::Always}, {"none", OwnMaterial::Never}, {"random", OwnMaterial::Random}}};
/// A member of the parameters of bench 8, as the readers want it.
template <auto Member>
constexpr auto bench8 = [](LaunchOptions& out) -> auto& { return out.million.*Member; };
constexpr Words<SceneCorruption, 5> kSceneCorruptions{{{"delta", SceneCorruption::Delta}, {"plane", SceneCorruption::Plane},
    {"command", SceneCorruption::Command}, {"touch", SceneCorruption::Touch}, {"extension", SceneCorruption::Extension}}};
constexpr Words<MaterialModule, 3> kMaterialModules{{{"exact", MaterialModule::Exact},
    {"fast", MaterialModule::Fast}, {"exact-all", MaterialModule::ExactAll}}};
constexpr Words<GeometryPath, 2> kGeometryPaths{{{"indexed", GeometryPath::Indexed}, {"mesh", GeometryPath::Mesh}}};
constexpr Words<MeshletCull, 3> kMeshletCulls{{{"off", MeshletCull::Off}, {"frustum", MeshletCull::Frustum},
    {"two-phase", MeshletCull::TwoPhase}}};
constexpr Words<HiZPath, 3> kHiZPaths{{{"compute", HiZPath::Compute}, {"sampler", HiZPath::Sampler}, {"auto", HiZPath::Auto}}};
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
constexpr Words<LightingDenoiseMode, 2> kDenoiseModes{{{"off", LightingDenoiseMode::Off},
    {"custom", LightingDenoiseMode::Custom}}};
constexpr Words<ShadowMode, 3> kShadowModes{{{"off", ShadowMode::Off}, {"csm", ShadowMode::CSM}, {"rt", ShadowMode::RT}}};
constexpr Words<DirectLightingMode, 4> kLightingModes{{{"legacy", DirectLightingMode::Legacy},
    {"brute", DirectLightingMode::BruteForce}, {"clustered", DirectLightingMode::Clustered},
    {"restir", DirectLightingMode::ReSTIR}}};
constexpr Words<GiMode, 4> kGiModes{{{"off", GiMode::Off}, {"ddgi", GiMode::DDGI}, {"cache", GiMode::Cache},
    {"restir", GiMode::ReSTIR}}};
constexpr Words<bool, 2> kLightingPresets{{{"full", false}, {"reduced", true}}};
constexpr Words<bool, 2> kResolveFeatures{{{"union", false}, {"all", true}}};
constexpr Words<u32, 7> kVolumeCorruptions{{{"units", VOLUME_CORRUPT_UNITS}, {"history", VOLUME_CORRUPT_HISTORY},
    {"light", VOLUME_CORRUPT_LIGHT}, {"lut", VOLUME_CORRUPT_OMIT_LUT}, {"moon", VOLUME_CORRUPT_MOON},
    {"stale-fog", VOLUME_CORRUPT_STALE_FOG}, {"cloud-edge", VOLUME_CORRUPT_CLOUD_EDGE}}};
constexpr Words<u32, 3> kReflectionCorruptions{{{"history", 1}, {"motion", 2}, {"normal", 3}}};
constexpr Words<bool, 2> kGlassTints{{{"entry", false}, {"camera", true}}};
constexpr Words<u32, 3> kGiCorruptions{{{"cache", GI_CORRUPT_CACHE}, {"probe", GI_CORRUPT_PROBE}, {"pdf", GI_CORRUPT_PDF}}};
constexpr Words<u32, 6> kLightingCorruptions{{{"bias", SHADOW_CORRUPT_BIAS}, {"caster", SHADOW_CORRUPT_CASTER},
    {"history", SHADOW_CORRUPT_HISTORY}, {"pdf", 5}, {"light", 6}, {"overflow", 7}}};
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
constexpr Words<bool, 2> kUpscalers{{{"native", false}, {"temporal", true}}};
constexpr Words<u32, 3> kTonemaps{{{"aces", 0}, {"agx", 1}, {"custom", 2}}};
constexpr Words<bool, 2> kDelayScopes{{{"blend", false}, {"union", true}}};
constexpr Words<TransmissionTransport, 4> kTransmissions{{{"rt", TransmissionTransport::Rt},
    {"probes", TransmissionTransport::Probes}, {"raster", TransmissionTransport::Raster}, {"auto", TransmissionTransport::Auto}}};
constexpr Words<OitDebug, 2> kOitViews{{{"rows", OitDebug::Rows}, {"overflow", OitDebug::Overflow}}};
constexpr Words<u32, 1> kPyramidCorruptions{{{"box", OPAQUE_PYRAMID_CORRUPT_BOX}}};
constexpr Words<u32, 1> kDepthCorruptions{{{"meshlet-depth", OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH}}};
constexpr Words<u32, 22> kTransparencyCorruptions{{{"unsorted", TRANSPARENCY_CORRUPT_UNSORTED},
    {"overflow-opaque", TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE}, {"sun", TRANSPARENCY_CORRUPT_SUN},
    {"visibility", TRANSPARENCY_CORRUPT_VISIBILITY}, {"gi-normal", TRANSPARENCY_CORRUPT_GI_NORMAL},
    {"fog-opaque-depth", TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH}, {"caster-opaque", TRANSPARENCY_CORRUPT_CASTER_OPAQUE},
    {"tlas-opaque", TRANSPARENCY_CORRUPT_TLAS_OPAQUE}, {"cull-mirrored", TRANSPARENCY_CORRUPT_CULL_MIRRORED},
    {"lag", TRANSPARENCY_CORRUPT_LAG}, {"reactive-off", TRANSPARENCY_CORRUPT_REACTIVE_OFF},
    {"reactive-limit-1", TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1}, {"always-present", TRANSPARENCY_CORRUPT_ALWAYS_PRESENT},
    {"blend-gate-off", TRANSPARENCY_CORRUPT_BLEND_GATE_OFF}, {"tt-gradient", TRANSPARENCY_CORRUPT_TT_GRADIENT},
    {"lag-no-reset", TRANSPARENCY_CORRUPT_LAG_NO_RESET}, {"footprint-lit", TRANSPARENCY_CORRUPT_FOOTPRINT_LIT},
    {"stack-raster", TRANSPARENCY_CORRUPT_STACK_RASTER}, {"drawn-held", TRANSPARENCY_CORRUPT_DRAWN_HELD},
    {"held-unroute", TRANSPARENCY_CORRUPT_HELD_UNROUTE},
    {"rebuild-unroute", TRANSPARENCY_CORRUPT_REBUILD_UNROUTE}, {"union-unwaited", TRANSPARENCY_CORRUPT_UNION_UNWAITED}}};
constexpr Words<u32, 5> kParticleCorruptions{{{"order", PARTICLE_CORRUPT_ORDER}, {"seed", PARTICLE_CORRUPT_SEED},
    {"drop", PARTICLE_CORRUPT_DROP}, {"skip-group", PARTICLE_CORRUPT_SKIP_GROUP}, {"reseed", PARTICLE_CORRUPT_RESEED}}};
constexpr Words<u32, 9> kDecalCorruptions{{{"mask", DECAL_CORRUPT_MASK}, {"after-guides", DECAL_CORRUPT_AFTER_GUIDES},
    {"no-overflow", DECAL_CORRUPT_NO_OVERFLOW}, {"quad-derivatives", DECAL_CORRUPT_QUAD_DERIVATIVES},
    {"normal-lerp", DECAL_CORRUPT_NORMAL_LERP}, {"emission-guide", DECAL_CORRUPT_EMISSION_GUIDE}, {"order", DECAL_CORRUPT_ORDER},
    {"attach", DECAL_CORRUPT_ATTACH}, {"stale", DECAL_CORRUPT_STALE}}};

} // namespace

const char* transmissionTransportName(TransmissionTransport transport) { return nameOf(kTransmissions, transport); }
const char* geometryPathName(GeometryPath path) { return nameOf(kGeometryPaths, path); }
const char* meshletCullName(MeshletCull cull) { return nameOf(kMeshletCulls, cull); }
const char* hizPathName(HiZPath path) { return nameOf(kHiZPaths, path); }
const char* meshletDebugViewName(MeshletDebugView view) { return nameOf(kDebugViews, view); }
const char* rtProbeName(RtProbe probe) { return probe == RtProbe::None ? "none" : nameOf(kRtProbes, probe); }
const char* shadowModeName(ShadowMode mode) { return nameOf(kShadowModes, mode); }
const char* directLightingModeName(DirectLightingMode mode) { return nameOf(kLightingModes, mode); }
const char* giModeName(GiMode mode) { return nameOf(kGiModes, mode); }
const char* reflectionModeName(ReflectionMode mode) { return nameOf(kReflectionModes, mode); }
const char* aoModeName(AoMode mode) { return nameOf(kAoModes, mode); }
const char* lightingDenoiseName(LightingDenoiseMode mode) { return nameOf(kDenoiseModes, mode); }
const char* graphOptModeName(GraphOptMode mode) { return nameOf(kGraphOpt, mode); }
const char* overlayName(OverlayMode mode) { return nameOf(kOverlays, mode); }

namespace {

Read storeBench(LaunchOptions& out, std::string_view value, std::string& refusal) {
    const auto bench = readU32(value);
    if (!bench) return Read::NotInteger;
    if (*bench < 1 || *bench > static_cast<u32>(testBenchCount())) {
        refusal = "--bench: expected 1.." + std::to_string(testBenchCount());
        return Read::Rejected;
    }
    out.bench = static_cast<int>(*bench) - 1;
    return Read::Ok;
}

// The benches --switch-every visits, in order and cyclically, 1-based like --bench.
Read storeSwitchSequence(LaunchOptions& out, std::string_view value, std::string& refusal) {
    std::vector<u32> benches = readList(value, ',', readU32);
    if (benches.empty() || std::ranges::min(benches) < 1 || std::ranges::max(benches) > static_cast<u32>(testBenchCount())) {
        refusal = "--switch-sequence: expected a comma list of benches 1.." + std::to_string(testBenchCount());
        return Read::Rejected;
    }
    for (u32& bench : benches) --bench;
    out.switchSequence = std::move(benches);
    return Read::Ok;
}

// WxH, both in 64..Max.
template <auto Width, auto Height, u32 Max>
Read storeSize(LaunchOptions& out, std::string_view value, std::string&) {
    const auto size = readList(value, 'x', readU32);
    if (size.size() != 2 || std::ranges::min(size) < 64 || std::ranges::max(size) > Max) return Read::Rejected;
    out.*Width  = size[0];
    out.*Height = size[1];
    return Read::Ok;
}

// A number in (0, Max]; one refusal answers every other text.
template <auto Member, float Max = std::numeric_limits<float>::max()>
Read storePositive(LaunchOptions& out, std::string_view value, std::string& refusal) {
    return real<Member, [](float v) { return v > 0 && v <= Max; }>(out, value, refusal) == Read::Ok ? Read::Ok : Read::Rejected;
}

// 1, 2, 4 ... Max.
template <auto Member, u32 Max>
Read storePowerOfTwo(LaunchOptions& out, std::string_view value, std::string& refusal) {
    const Read read = count<Member, 1, Max>(out, value, refusal);
    return read == Read::Ok && !std::has_single_bit(out.*Member) ? Read::Rejected : read;
}

Read storeGiAnchor(LaunchOptions& out, std::string_view value, std::string&) {
    const auto anchor = readList(value, ',', readFloat);
    if (anchor.size() != 3) return Read::Rejected;
    std::ranges::copy(anchor, out.giAnchor);
    out.giProbeAnchor = true;
    return Read::Ok;
}

Read storeGiGrid(LaunchOptions& out, std::string_view value, std::string&) {
    const auto grid = readList(value, 'x', readU32);
    if (grid.size() != 3 || std::ranges::min(grid) < 2 || std::ranges::max(grid) > 32) return Read::Rejected;
    std::ranges::copy(grid, out.giGrid);
    return Read::Ok;
}

Read storeFogGrid(LaunchOptions& out, std::string_view value, std::string&) {
    unsigned x = 0, y = 0, z = 0;
    char     a = 0, b = 0, tail = 0;
    if (std::sscanf(std::string(value).c_str(), "%u%c%u%c%u%c", &x, &a, &y, &b, &z, &tail) != 5 || a != 'x' || b != 'x' ||
        x < 2 || y < 2 || z < 2 || x > 256 || y > 256 || z > 128)
        return Read::Rejected;
    out.fogGrid[0] = x;
    out.fogGrid[1] = y;
    out.fogGrid[2] = z;
    return Read::Ok;
}

// The light rig of the Khronos corpus run: camera yaw and pitch in degrees around the model bounds.
Read storeCorpusRig(LaunchOptions& out, std::string_view value, std::string& refusal) {
    const size_t      comma = value.find(',');
    const std::string text(value);
    char*             end = nullptr;
    const float       yaw = std::strtof(text.c_str(), &end);
    if (comma == std::string_view::npos || end != text.c_str() + comma) return Read::Rejected;
    const float pitch = std::strtof(text.c_str() + comma + 1, &end);
    if (*end != 0 || !std::isfinite(yaw) || !std::isfinite(pitch) || std::abs(yaw) > 360 || std::abs(pitch) > 85) {
        refusal = "--corpus-rig: expected YAW,PITCH with |yaw| <= 360 and |pitch| <= 85 degrees";
        return Read::Rejected;
    }
    out.corpusRig   = true;
    out.corpusYaw   = yaw;
    out.corpusPitch = pitch;
    return Read::Ok;
}

Read storeCaptureSignal(LaunchOptions& out, std::string_view value, std::string&) {
    const auto id = value.starts_with("post-") ? f17CaptureSignalId(value) : captureSignalId(value);
    if (!id) return Read::Rejected;
    out.captureLinearSignal = *id;
    return Read::Ok;
}

Read storeOitOrder(LaunchOptions& out, std::string_view value, std::string& refusal) {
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

Read storeImageblock(LaunchOptions& out, std::string_view value, std::string& refusal) {
    const Read read = numbered<&LaunchOptions::debugImageblock, 4, 128>(out, value, refusal);
    if (read != Read::Ok || out.debugImageblock % 4 == 0) return read;
    refusal = "--debug-imageblock: expected a multiple of 4 bytes, got " + std::to_string(out.debugImageblock);
    return Read::Rejected;
}

constexpr Words<bool, 2> kPostChains{{{"explicit", false}, {"fused", true}}};

Read storePostFixture(LaunchOptions& out, std::string_view value, std::string&) {
    const auto& names = f17::kFixtureNames;
    const auto it = std::ranges::find(names, value);
    if (it == names.end()) return Read::Rejected;
    out.postFixture = static_cast<PostFixture>(it - names.begin());
    return Read::Ok;
}

Read storePostReference(LaunchOptions& out, std::string_view value, std::string&) {
    if (value == "none") {
        out.postReference = PostReference::None;
        out.postReferenceSamples = 0;
        return Read::Ok;
    }
    const auto colon = value.find(':');
    if (colon == value.npos) return Read::Rejected;
    const auto kind = value.substr(0, colon);
    const auto samples = readU32(value.substr(colon + 1));
    if ((kind != "lens" && kind != "shutter") || !samples || *samples < 2 || *samples > 1024) return Read::Rejected;
    out.postReference = kind == "lens" ? PostReference::Lens : PostReference::Shutter;
    out.postReferenceSamples = *samples;
    return Read::Ok;
}

Read storeFocusScript(LaunchOptions& out, std::string_view value, std::string&) {
    const auto first = value.find(':');
    if (first == value.npos) return Read::Rejected;
    const auto second = value.find(':', first + 1);
    if (second == value.npos) return Read::Rejected;
    const auto start = readFloat(value.substr(0, first));
    const auto end = readFloat(value.substr(first + 1, second - first - 1));
    const auto frames = readU32(value.substr(second + 1));
    if (!start || !end || *start <= 0 || *end <= 0 || !frames || *frames < 2 || *frames > 100000)
        return Read::Rejected;
    out.lensFocusScriptStart = *start;
    out.lensFocusScriptEnd = *end;
    out.lensFocusScriptFrames = *frames;
    return Read::Ok;
}

Read storeSensorHeight(LaunchOptions& out, std::string_view value, std::string&) {
    const auto mm = readFloat(value);
    if (!mm) return Read::NotNumber;
    if (*mm <= 0 || *mm > 100) return Read::Rejected;
    out.postSettings.lens.sensorHeight = *mm / 1000.0f;
    return Read::Ok;
}

Read storeBladeCount(LaunchOptions& out, std::string_view value, std::string&) {
    const auto blades = readU32(value);
    if (!blades) return Read::NotInteger;
    if (*blades != 0 && (*blades < 3 || *blades > 16)) return Read::Rejected;
    out.postSettings.lens.bladeCount = *blades;
    return Read::Ok;
}

Read storeBladeRotation(LaunchOptions& out, std::string_view value, std::string&) {
    const auto degrees = readFloat(value);
    if (!degrees) return Read::NotNumber;
    out.postSettings.lens.bladeRotation = *degrees * (3.14159265358979323846f / 180.0f);
    return Read::Ok;
}

Read storePostView(LaunchOptions& out, std::string_view value, std::string&) {
    if (value.starts_with("bloom-level:")) {
        const auto level = readU32(value.substr(12));
        if (!level || *level > 7) return Read::Rejected;
        out.debugPostView = PostDebugView::BloomLevel;
        out.debugPostViewLevel = *level;
        return Read::Ok;
    }
    const auto& names = f17::kDebugViewNames;
    const auto it = std::ranges::find(names, value);
    if (it == names.end() || it - names.begin() == static_cast<int>(PostDebugView::BloomLevel)) return Read::Rejected;
    out.debugPostView = static_cast<PostDebugView>(it - names.begin());
    out.debugPostViewLevel = 0;
    return Read::Ok;
}

constexpr Option kOptions[] = {
    {"--bench", "N", "start on test bench N (1-based, like the hotkeys)", storeBench},
    {"--frames", "N", "benchmark mode: measure N frames, print a summary, exit; keyboard and mouse input is ignored",
     count<&LaunchOptions::frames>},
    {"--warmup", "N", "frames skipped before measuring (default 120)", count<&LaunchOptions::warmup>},
    {"--no-vsync", "", "disable display sync (uncapped frame rate)", flag<&LaunchOptions::vsync, false>},
    {"--no-ui", "", "do not draw the ImGui overlay", flag<&LaunchOptions::ui, false>},
    {"--fixed-timestep", "", "advance the simulation by 1/60 s per frame regardless of real time (deterministic captures)",
     flag<&LaunchOptions::fixedTimestep>},
    {"--inject-input", "", "push synthetic key and mouse events every frame (tests that benchmark mode ignores input)",
     flag<&LaunchOptions::injectInput>},
    {"--debug-graph-transients", "",
     "add compute and raster passes on transient resources and check their result on the CPU; exit 1 on mismatch",
     flag<&LaunchOptions::debugGraphTransients>},
    {"--transient-test", "", "aliasing self-test of the transient heap, then exit", flag<&LaunchOptions::transientTest>},
    {"--memory-stress", "N", "create and destroy N GPU resources, check that device memory does not grow, exit",
     count<&LaunchOptions::memoryStress>},
    {"--simulate-pressure", "", "inject a memory-pressure warning at frame 10 and a critical one at frame 20",
     flag<&LaunchOptions::simulatePressure>},
    {"--switch-every", "N", "switch to the next test bench every N frames, as the hotkeys do",
     count<&LaunchOptions::switchEvery>},
    {"--switch-sequence", "A,B,..", "with --switch-every: visit these benches in order, cyclically; the first must be --bench",
     storeSwitchSequence, {}, Reply::Quoted},
    {"--resize-every", "N", "resize the window every N frames, alternating between two sizes",
     count<&LaunchOptions::resizeEvery>},
    {"--capture", "FILE", "write a frame as PNG: the last measured one in benchmark mode, otherwise the first",
     text<&LaunchOptions::capturePath>},
    {"--report", "FILE", "write the benchmark summary (JSON)", text<&LaunchOptions::reportPath>},
    {"--report-frames", "FILE", "write the GPU pass times of every frame (CSV; needs GPU timing)",
     text<&LaunchOptions::reportFramesPath>},
    {"--dump-graph", "FILE", "write the frame's render graph (Graphviz, with estimated DRAM bytes) whenever it is compiled",
     text<&LaunchOptions::dumpGraphPath>},
    {"--debug-split-encoding", "",
     "encode the forward pass on several threads, in render passes suspended and resumed across command buffers",
     flag<&LaunchOptions::debugSplitEncoding>},
    {"--debug-async-compute", "", "add a synthetic compute pass on the second queue, synchronised with events",
     flag<&LaunchOptions::debugAsyncCompute>},
    {"--pipeline-archive", "FILE", "MTL4Archive to look pipelines up in (default: the one next to the shader library)",
     text<&LaunchOptions::pipelineArchivePath>},
    {"--no-pipeline-archive", "", "ignore any archive: every pipeline is compiled", flag<&LaunchOptions::noPipelineArchive>},
    {"--debug-shader-log", "",
     "load the shader library built with MSL logging and print its messages; implies --no-pipeline-archive",
     flag<&LaunchOptions::debugShaderLog>},
    {"--harvest-pipelines", "FILE",
     "record every pipeline descriptor the app creates, plus the whole variant table (.mtl4-json)",
     text<&LaunchOptions::harvestPipelinesPath>},
    {"--pipeline-sync", "", "compile requested pipelines on the render thread (negative control of the asynchronous path)",
     flag<&LaunchOptions::pipelineSync>},
    {"--compile-qos", "utility|interactive", "QoS of the compile threads (default utility; interactive is the negative control)",
     listed<&LaunchOptions::compileQosInteractive, kCompileQos>, "--compile-qos: expected ", Reply::Quoted},
    {"--pipeline-salt", "N", "add a salt constant to every specialised variant, so the OS shader cache cannot serve it",
     count<&LaunchOptions::pipelineSalt>},
    {"--debug-mode", "N", "start in debug view N: 0 lit, 1 normals, 2 base colour", count<&LaunchOptions::debugMode, 0, 2>,
     "--debug-mode: expected 0..2"},
    {"--force-variant", "N", "the forward pass draws with variant N of the generated table, matching the scene or not",
     count<&LaunchOptions::forceVariant>},
    {"--debug-flexible-pipelines", "", "render pipelines stay on their Metal 4 flexible form",
     flag<&LaunchOptions::debugFlexiblePipelines>},
    {"--debug-pipeline-fallback", "", "the forward pass draws with the generic pipeline, as while a variant compiles",
     flag<&LaunchOptions::debugPipelineFallback>},
    {"--debug-material-module", "exact|fast|exact-all",
     "resolve module: exact maths where materials need it (default), fast (needs --pipeline-sync), or exact-all",
     listed<&LaunchOptions::debugMaterialModule, kMaterialModules>, "--debug-material-module: expected ", Reply::Quoted},
    {"--debug-pipeline-xpc-fail", "N",
     "the first N pipeline compile attempts fail with a synthetic interrupted connection (up to 3 are retried)",
     count<&LaunchOptions::debugPipelineXpcFail>},
    {"--debug-pipeline-delay", "N", "publish the delayed pipelines N frames late; scene loads are exempt (0 = off)",
     count<&LaunchOptions::debugPipelineDelay>},
    {"--debug-pipeline-delay-scope", "blend|union",
     "which pipelines the delay holds: the BLEND forms (default) or the union-keyed ones",
     listed<&LaunchOptions::debugPipelineDelayUnion, kDelayScopes>, "--debug-pipeline-delay-scope: expected ",
     Reply::Quoted},
    {"--debug-blend-gate-lag", "N", "keep the BLEND gate closed for the first N syncs of every held episode (0 = off)",
     count<&LaunchOptions::debugBlendGateLag>},
    {"--debug-route-depth-unheld", "", "the routed hold does not wait for the opaque depth copy's pipeline, nor prewarm it",
     flag<&LaunchOptions::debugRouteDepthUnheld>},
    {"--debug-compile-storm", "", "after 60 measured frames request every forward variant at once",
     flag<&LaunchOptions::debugCompileStorm>},
    {"--frame-trace", "FILE", "write per-frame times and bench-switch phases (CSV)", text<&LaunchOptions::frameTracePath>},
    {"--shader-dir", "DIR", "Debug build: hot-reload the pipelines when a .metal file in DIR changes",
     text<&LaunchOptions::shaderDir>},
    {"--debug-hot-reload", "FILE",
     "Debug self-test: swap in the pipelines of the probe .metallib after a few frames and check the image",
     text<&LaunchOptions::debugHotReloadPath>},
    {"--no-gpu-timing", "", "no GPU timestamps (no counter heap, no timestamp commands)", flag<&LaunchOptions::gpuTiming, false>},
    {"--gpu-timing-unfused", "", "compile the graph without raster pass fusion, so that every pass has its own GPU time",
     flag<&LaunchOptions::gpuTimingUnfused>},
    {"--gpu-timing-serial", "",
     "wait for each frame's GPU work before the next one (per-pass times without overlap; use with --no-vsync)",
     flag<&LaunchOptions::gpuTimingSerial>},
    {"--debug-gpu-cost", "N", "add a compute pass of known cost, N LCG iterations per thread (control of the pass timings)",
     count<&LaunchOptions::debugGpuCost>},
    {"--gpu-capture", "", "insert the Metal capture layer; F12 captures the next frame", flag<&LaunchOptions::gpuCapture>},
    {"--gpu-capture-frame", "N", "capture presented frame N (0-based; implies --gpu-capture)",
     count<&LaunchOptions::gpuCaptureFrame>},
    {"--gpu-capture-over", "MS", "capture the frame after one whose timed passes exceed MS (implies --gpu-capture)",
     storePositive<&LaunchOptions::gpuCaptureOverMs>, "--gpu-capture-over: expected a positive number of ms", Reply::Quoted},
    {"--gpu-capture-dir", "DIR", "where .gputrace documents go (default captures)", text<&LaunchOptions::gpuCaptureDir>},
    {"--gpu-capture-max", "N", "at most N captures per run (default 1)", count<&LaunchOptions::gpuCaptureMax>},
    {"--overlay", "none|overdraw|lights|tilecost|timings", "debug overlay", listed<&LaunchOptions::overlay, kOverlays>,
     "--overlay: expected ", Reply::Quoted},
    {"--graph-scenario", "N",
     "replace the scene with synthetic graph scenario N: 0 deferred, 1 forward-plus, 2 post-chain, 3 async-compute",
     count<&LaunchOptions::graphScenario>},
    {"--graph-scenario-size", "WxH", "internal resolution of the scenario (default 2560x1440)",
     storeSize<&LaunchOptions::scenarioWidth, &LaunchOptions::scenarioHeight, 16384>,
     "--graph-scenario-size: expected WxH (64..16384)", Reply::Quoted},
    {"--graph-scenario-work", "F", "scale of the scenario's ALU work and triangles, in (0, 64]",
     storePositive<&LaunchOptions::scenarioWork, 64.0f>,
     "--graph-scenario-work: expected a factor in (0, 64]", Reply::Quoted},
    {"--graph-scenario-wide", "", "RGBA32Float instead of RGBA16Float intermediates (twice the bytes, same work)",
     flag<&LaunchOptions::scenarioWide>},
    {"--graph-scenario-no-async", "", "the eligible passes of scenario 3 stay on the graphics queue",
     flag<&LaunchOptions::scenarioAsync, false>},
    {"--graph-opt", "off|greedy|plan",
     "graph compilation: off (greedy aliasing, conservative barriers), greedy (optimiser heuristics) or plan",
     listed<&LaunchOptions::graphOpt, kGraphOpt>, "--graph-opt: expected ", Reply::Quoted},
    {"--graph-plan", "FILE", "plans file (default: graph-plans.json next to the shader library)",
     text<&LaunchOptions::graphPlanPath>},
    {"--gpu-driven", "off|on",
     "off: the CPU encodes one draw per cull class and mesh; on (default): GPU culling writes the indirect commands",
     listed<&LaunchOptions::gpuDriven, kGpuDriven>, "--gpu-driven: expected ", Reply::Quoted},
    {"--instances", "N", "bench 8: number of instances (default 1000000)", count<bench8<&MillionInstancesParams::instances>, 1, 16777216>,
     "--instances: expected 1..16777216"},
    {"--scene-meshes", "N", "bench 8: number of distinct meshes (default 8)", count<bench8<&MillionInstancesParams::meshes>, 1, 1024>,
     "--scene-meshes: expected 1..1024"},
    {"--dynamic-cpu", "PCT", "bench 8: percentage of instances whose transform the CPU changes every frame (default 1)",
     real<bench8<&MillionInstancesParams::dynamicCpuPercent>, [](float v) { return v >= 0 && v <= 100; }>,
     "--dynamic-cpu: expected a percentage in 0..100"},
    {"--churn", "N", "bench 8: leaf instances destroyed and created per frame", count<bench8<&MillionInstancesParams::churn>>},
    {"--scene-blend", "N", "bench 8: every N-th library material is BLEND (alpha 0.5; 0 = none)",
     count<bench8<&MillionInstancesParams::blendEvery>>},
    {"--scene-burst", "N", "bench 8: N extra leaf instances created once and kept", count<bench8<&MillionInstancesParams::burst>>},
    {"--scene-burst-at", "N", "bench 8: the update on which the burst happens (0-based, default 0)",
     count<bench8<&MillionInstancesParams::burstAt>>},
    {"--scene-burst-count", "N", "bench 8: number of bursts (default 1)", count<bench8<&MillionInstancesParams::burstCount>, 1>,
     "--scene-burst-count: expected a count >= 1"},
    {"--scene-burst-every", "N", "bench 8: updates between bursts (needed with --scene-burst-count above 1)",
     count<bench8<&MillionInstancesParams::burstEvery>>},
    {"--scene-burst-mesh", "N", "bench 8: burst k uses mesh (N + k) modulo the mesh count (default random)",
     count<bench8<&MillionInstancesParams::burstMesh>>},
    {"--scene-burst-material", "own|none|random",
     "bench 8: burst roots with an own material always, never, or about 1 % of them (default)",
     listed<bench8<&MillionInstancesParams::burstMaterial>, kBurstMaterials>, "--scene-burst-material: expected "},
    {"--scene-burst-motion", "", "bench 8: burst roots move", flag<bench8<&MillionInstancesParams::burstMotion>>},
    {"--scene-static-hierarchy", "", "bench 8: the satellites hang off static roots", flag<bench8<&MillionInstancesParams::staticHierarchy>>},
    {"--scene-static-touch", "", "bench 8: with --scene-static-hierarchy, every static parent moves once, on update 0",
     flag<bench8<&MillionInstancesParams::staticTouch>>},
    {"--cull-distance", "D", "cull instances farther than D from the camera (0 = off)",
     real<&LaunchOptions::cullDistance, [](float v) { return v >= 0; }>, "--cull-distance: expected a distance >= 0 (0 = off)"},
    {"--cull-min-pixels", "P", "cull instances whose projected size is below P pixels (0 = off)",
     real<&LaunchOptions::cullMinPixels, [](float v) { return v >= 0; }>, "--cull-min-pixels: expected a size >= 0 (0 = off)"},
    {"--debug-gpu-scene", "N", "every N frames compare the GPU scene read back with the CPU model; exit 1 on mismatch (0 = off)",
     count<&LaunchOptions::debugGpuScene>},
    {"--debug-drop-drawable", "N", "before every N-th frame, one loop iteration gets no drawable",
     count<&LaunchOptions::debugDropDrawable>},
    {"--debug-gpu-scene-corrupt", "delta|plane|command|touch|extension",
     "negative control of --debug-gpu-scene: one deliberate corruption it must report",
     listed<&LaunchOptions::debugGpuSceneCorrupt, kSceneCorruptions>,
     "--debug-gpu-scene-corrupt: expected ", Reply::Quoted},
    {"--geometry-path", "indexed|mesh",
     "draw with indexed draws (default) or object and mesh shaders over meshlets (needs --gpu-driven on)",
     listed<&LaunchOptions::geometryPath, kGeometryPaths>, "--geometry-path: expected ", Reply::Quoted},
    {"--meshlet-cull", "off|frustum|two-phase",
     "mesh path: no meshlet culling, frustum and cone, or those plus two-phase Hi-Z occlusion (default)",
     listed<&LaunchOptions::meshletCull, kMeshletCulls>, "--meshlet-cull: expected ", Reply::Quoted},
    {"--hiz-path", "compute|sampler|auto", "Hi-Z build: compute, sampler min reduction (Apple10 only), or auto",
     listed<&LaunchOptions::hizPath, kHiZPaths>, "--hiz-path: expected ", Reply::Quoted},
    {"--force-family", "apple9",
     "restrict the effective GPU capabilities to Apple9; the physical device and its memory are unchanged",
     choice<&LaunchOptions::forceApple9, kForcedFamilies>, "--force-family: expected apple9 (capabilities can only be removed)",
     Reply::Quoted},
    {"--debug-meshlets", "N",
     "every N frames check the meshlet lists, decisions, counters and pyramids against the CPU; exit 1 on mismatch",
     count<&LaunchOptions::debugMeshlets>},
    {"--debug-meshlets-corrupt", "id|depth|count|tcount|ocount",
     "negative control: a corrupted id, depth or count; tcount and ocount force the transparent list to overflow",
     listed<&LaunchOptions::debugMeshletsCorrupt, kMeshletCorruptions>,
     "--debug-meshlets-corrupt: expected ", Reply::Quoted},
    {"--rt", "off|on", "build the ray-tracing acceleration structures (default off)", choice<&LaunchOptions::rtEnabled, kOnOff>,
     "--rt: expected off or on"},
    {"--subsurface-mode", "diffusion|rt-walk",
     "volumetric subsurface: screen-space diffusion (default) or ray-traced random walk (needs --rt on)",
     listed<&LaunchOptions::subsurfaceMode, kSubsurfaceModes>, "--subsurface-mode: expected "},
    {"--subsurface-samples", "N", "walks per pixel and frame of rt-walk (default 16)",
     count<&LaunchOptions::subsurfaceSamples, 1, 4096>, "--subsurface-samples: expected 1..4096"},
    {"--subsurface-steps", "N", "bound on the events of one walk (default 512)",
     count<&LaunchOptions::subsurfaceSteps, 1, 4096>, "--subsurface-steps: expected 1..4096"},
    {"--material-motion", "", "scripted camera strafe on a material scenario", flag<&LaunchOptions::materialMotion>},
    {"--debug-subsurface-history", "reject-never|normal", "reject-never: negative control of the walk's temporal accumulation",
     listed<&LaunchOptions::debugSubsurfaceHistoryNoReject, kHistoryRejections>,
     "--debug-subsurface-history: expected "},
    {"--subsurface-accumulate", "on|off", "temporal accumulation and spatial prefilter of the walk (default on)",
     listed<&LaunchOptions::subsurfaceAccumulate, kOnOff>, "--subsurface-accumulate: expected "},
    {"--subsurface-history", "N", "bound on the accumulated history length, in frames (default 64)",
     count<&LaunchOptions::subsurfaceHistory, 1, 255>, "--subsurface-history: expected 1..255"},
    {"--debug-subsurface-di-diffuse", "keep|drop", "keep: negative control, DI keeps the diffuse of walk pixels",
     listed<&LaunchOptions::debugSubsurfaceDiDiffuse, kKeepDrop>, "--debug-subsurface-di-diffuse: expected "},
    {"--subsurface-walk-shadows", "on|off", "shadow rays at the exits of the walk (default: on unless --shadows off)",
     listed<&LaunchOptions::subsurfaceWalkShadows, kOnOff>, "--subsurface-walk-shadows: expected "},
    {"--debug-subsurface-walk-lights", "on|off", "off: negative control, the walk lights nothing",
     listed<&LaunchOptions::debugSubsurfaceWalkLights, kOnOff>, "--debug-subsurface-walk-lights: expected "},
    {"--atmosphere", "on|off", "physical sky and aerial perspective", listed<&LaunchOptions::atmosphere, kOnOff>,
     "--atmosphere: expected "},
    {"--fog", "on|off", "volumetric fog", listed<&LaunchOptions::fog, kOnOff>, "--fog: expected "},
    {"--clouds", "on|off", "volumetric clouds", listed<&LaunchOptions::clouds, kOnOff>, "--clouds: expected "},
    {"--cloud-full-rate", "", "march the clouds at full rate, without reconstruction", flag<&LaunchOptions::cloudFullRate>},
    {"--day-length", "S", "seconds of one day of the atmosphere clock (default 1200)",
     real<&LaunchOptions::atmoDayLength, [](float v) { return v > 0; }>, "--day-length: seconds >0", Reply::Always},
    {"--start-hour", "H", "hour of day at the start (default 12)",
     real<&LaunchOptions::atmoStartHour, [](float v) { return v >= 0 && v < 24; }>, "--start-hour: expected 0..24",
     Reply::Always},
    {"--time-jump-every", "N", "jump the time of day every N frames (0 = off)", count<&LaunchOptions::timeJumpEveryN>},
    {"--atmo-freeze-clock", "", "stop the atmosphere clock", flag<&LaunchOptions::atmoFreezeClock>},
    {"--ssr-rough-steps", "N", "march steps of screen-space reflections on rough surfaces (default 16)",
     count<&LaunchOptions::ssrRoughSteps, 2, 512>, "--ssr-rough-steps: expected 2..512", Reply::Always},
    {"--ao-rays", "N", "rays of ray-traced AO per pixel (default: the preset's)", count<&LaunchOptions::aoRays, 1, 64>,
     "--ao-rays: expected 1..64", Reply::Always},
    {"--ddgi-denoise", "on|off", "also denoise the DDGI irradiance (default off)", choice<&LaunchOptions::ddgiDenoise, kOnOff>,
     "--ddgi-denoise: expected on|off"},
    {"--reflection-boost-samples", "N",
     "RT reflection samples of near-specular pixels while their history is young (default 8; 1 = off)",
     count<&LaunchOptions::reflectionBoostSamples, 1, 8>, "--reflection-boost-samples: expected 1..8", Reply::Always},
    {"--reflection-boost-roughness", "R", "roughness below which the boost applies (default 0.2)",
     real<&LaunchOptions::reflectionBoostRoughness, [](float v) { return v >= 0 && v <= 1; }>,
     "--reflection-boost-roughness: expected [0,1]", Reply::Always},
    {"--reflection-boost-frames", "N", "history length during which the boost applies (default 8)",
     count<&LaunchOptions::reflectionBoostFrames, 0, 64>, "--reflection-boost-frames: expected 0..64", Reply::Always},
    {"--specular-max-history", "N", "history cap of the specular signal in stationary frames (default 128)",
     count<&LaunchOptions::specularMaxHistory, 1, 256>, "--specular-max-history: expected 1..256", Reply::Always},
    {"--ao-atrous-iterations", "N", "a-trous iterations of the AO denoiser (default 2)",
     count<&LaunchOptions::aoAtrousIterations, 1, 5>, "--ao-atrous-iterations: expected 1..5", Reply::Always},
    {"--specular-atrous-iterations", "N", "a-trous iterations of the specular denoiser (default 2)",
     count<&LaunchOptions::specularAtrousIterations, 1, 5>, "--specular-atrous-iterations: expected 1..5", Reply::Always},
    {"--reflection-regularization-scale", "K", "path regularisation of the reflection light connection (default 8)",
     real<&LaunchOptions::reflectionRegularizationScale, [](float v) { return v >= 1 && v <= 100; }>,
     "--reflection-regularization-scale: expected [1,100]", Reply::Always},
    {"--atmo-scattering-scale", "X", "scale of the atmosphere's scattering",
     real<&LaunchOptions::atmoScatteringScale, [](float v) { return v > 0 && v <= 100; }>,
     "--atmo-scattering-scale: expected (0,100]", Reply::Always},
    {"--atmo-ozone-scale", "X", "scale of the atmosphere's ozone",
     real<&LaunchOptions::atmoOzoneScale, [](float v) { return v >= 0 && v <= 100; }>, "--atmo-ozone-scale: expected [0,100]",
     Reply::Always},
    {"--atmo-mie-g", "G", "anisotropy of the Mie phase function",
     real<&LaunchOptions::atmoMieG, [](float v) { return std::abs(v) < 0.99f; }>, "--atmo-mie-g: expected (-0.99,0.99)",
     Reply::Always},
    {"--atmo-ground-albedo", "A", "albedo of the planet ground",
     real<&LaunchOptions::atmoGroundAlbedo, [](float v) { return v >= 0 && v <= 1; }>, "--atmo-ground-albedo: expected [0,1]",
     Reply::Always},
    {"--planet-camera-height", "M", "camera height above the planet ground, in metres",
     real<&LaunchOptions::planetCameraHeight, [](float v) { return v >= 0; }>, "--planet-camera-height: metres >=0",
     Reply::Always},
    {"--reflections", "off|ssr|rt|probes", "reflections: off (default), screen space, ray traced or probes",
     listed<&LaunchOptions::reflections, kReflectionModes>, "--reflections: expected "},
    {"--ao", "off|gtao|rtao", "ambient occlusion: off (default), screen space or ray traced",
     listed<&LaunchOptions::ao, kAoModes>, "--ao: expected "},
    {"--lighting-denoise", "off|custom", "lighting denoiser: off (default) or custom",
     listed<&LaunchOptions::lightingDenoise, kDenoiseModes>, "--lighting-denoise: expected "},
    {"--lighting-denoise-energy", "on|off", "energy-preserving a-trous filter of the custom denoiser (default off)",
     listed<&LaunchOptions::lightingDenoiseEnergy, kOnOff>, "--lighting-denoise-energy: expected "},
    {"--ao-radius", "M", "AO radius in world metres (default 1)",
     real<&LaunchOptions::aoRadius, [](float v) { return v > 0 && v <= 100; }>, "--ao-radius: expected world metres in (0,100]",
     Reply::Always},
    {"--reflection-bounces", "N", "extra mirror bounces of a reflection ray (default 3)",
     count<&LaunchOptions::reflectionBounces, 0, 3>, "--reflection-bounces: expected 0..3", Reply::Always},
    {"--reflection-samples", "N", "reflection samples per pixel (default 1)", count<&LaunchOptions::reflectionSamples, 1, 8>,
     "--reflection-samples: expected 1..8", Reply::Always},
    {"--reflection-probe", "FILE", "cooked linear probe to use instead of the analytic environment",
     path<&LaunchOptions::reflectionProbePath>, "--reflection-probe: expected cooked path", Reply::Always},
    {"--reflection-capture-probe", "", "capture the probe from the scene", flag<&LaunchOptions::reflectionCaptureProbe>},
    {"--shadows", "off|csm|rt", "sun shadows: off (default), cascaded maps or ray traced (needs --rt on)",
     listed<&LaunchOptions::shadows, kShadowModes>, "--shadows: expected "},
    {"--contact-shadows", "off|on", "screen-space contact shadows (default off)", choice<&LaunchOptions::contactShadows, kOnOff>,
     "--contact-shadows: expected off or on"},
    {"--lighting", "legacy|brute|clustered|restir", "direct lighting (default legacy); every other mode needs --rt on",
     listed<&LaunchOptions::directLighting, kLightingModes>, "--lighting: expected "},
    {"--gi", "off|ddgi|cache|restir", "global illumination (default off; needs a --lighting other than legacy)",
     listed<&LaunchOptions::gi, kGiModes>, "--gi: expected "},
    {"--local-light-count", "N", "number of local lights of the lighting scene (default 1024)",
     count<&LaunchOptions::localLightCount, 0, 16384>, "--local-light-count: max 16384", Reply::Always},
    {"--area-lights", "", "the local lights are area lights", flag<&LaunchOptions::areaLights>},
    {"--stationary-lights", "", "the local lights do not move", flag<&LaunchOptions::stationaryLights>},
    {"--lighting-preset", "full|reduced", "full (default) or reduced lighting budgets",
     listed<&LaunchOptions::reducedLighting, kLightingPresets>, "--lighting-preset: expected "},
    {"--shadow-map-size", "N", "cascade shadow map resolution, a power of two (default 2048)",
     count<&LaunchOptions::shadowMapResolution>},
    {"--shadow-transmittance-divisor", "N", "the transmittance map has (shadow map size / N) squared texels (default 2)",
     storePowerOfTwo<&LaunchOptions::shadowTransmittanceDivisor, 4>, "--shadow-transmittance-divisor: expected 1, 2 or 4"},
    {"--lighting-seed", "N", "seed of the stochastic lighting (default 1)", count<&LaunchOptions::lightingSeed>},
    {"--lighting-candidates", "N", "light candidates per pixel (default 8)", count<&LaunchOptions::lightingCandidates>},
    {"--lighting-spatial-samples", "N", "spatial reuse samples (default 4)", count<&LaunchOptions::lightingSpatialSamples>},
    {"--gi-probe-anchor", "X,Y,Z", "anchor of the probe volume", storeGiAnchor, "--gi-probe-anchor: expected finite X,Y,Z"},
    {"--gi-spacing", "M", "probe spacing in metres", real<&LaunchOptions::giSpacing, [](float v) { return v > 0; }>,
     "--gi-spacing: expected metres >0", Reply::Always},
    {"--gi-grid", "XxYxZ", "probe counts of the volume", storeGiGrid, "--gi-grid: expected 2..32 x 2..32 x 2..32"},
    {"--gi-rays", "N", "rays per probe (default 64)", count<&LaunchOptions::giRays>},
    {"--reflection-scene", "NAME", "analytic reflection scenario (needs --bench 6)",
     known<&LaunchOptions::reflectionScene, [](std::string_view name) { return ReflectionValidation::validScenario(name); }>,
     "--reflection-scene: unknown scenario"},
    {"--material-scenario", "NAME", "material, transparency, particle, decal, chess or terrain scenario (needs --bench 2)",
     known<&LaunchOptions::materialScene,
           [](std::string_view name) { return materialScenario(name).family != ScenarioFamily::None; }>,
     "--material-scenario: unknown scenario"},
    {"--transmission-motion", "", "scripted camera orbit and moving emissive panel on a transmission scenario",
     flag<&LaunchOptions::transmissionMotion>},
    {"--resolve-features", "union|all", "resolve material features with the scene's union (default) or the all-lobes pipeline",
     listed<&LaunchOptions::resolveFeaturesAll, kResolveFeatures>, "--resolve-features: expected "},
    {"--debug-class-drop-lobes", "MASK", "compile the class bin pipelines without these lobes (negative control)",
     count<&LaunchOptions::debugClassDropLobes, 0, 0x1FF>, "--debug-class-drop-lobes: expected a lobe mask up to 511"},
    {"--debug-class-budget", "N", "the material class table keeps N classes, the rest goes to the overflow bin (default 16)",
     count<&LaunchOptions::debugClassBudget, 1, 16>, "--debug-class-budget: expected 1..16"},
    {"--export-class-manifest", "FILE", "write the material feature-class manifest of the loaded scene",
     text<&LaunchOptions::exportClassManifest>},
    {"--material-toggle-every", "N", "edit and toggle the material extension of a specular grid or toggle rig every N frames",
     count<&LaunchOptions::materialToggleEvery>},
    {"--lighting-scene", "NAME", "analytic lighting scenario (needs --bench 6)",
     known<&LaunchOptions::lightingScene, [](std::string_view name) { return LightingValidation::validScenario(name); }>,
     "--lighting-scene: unknown analytic scenario"},
    {"--legacy-environment", "", "a material scenario uses the two-colour hemisphere environment instead of its declared one",
     flag<&LaunchOptions::legacyEnvironment>},
    {"--debug-probe-no-parallax", "", "negative control: direction-only probe lookup",
     flag<&LaunchOptions::debugProbeNoParallax>},
    {"--fog-homogeneous", "", "homogeneous fog fixture of the volume oracle", flag<&LaunchOptions::fogHomogeneous>},
    {"--fog-height-fixture", "K", "analytic height fog fixture with falloff K per metre",
     real<&LaunchOptions::fogFixtureFalloff, [](float v) { return v > 0 && v <= 1; }>,
     "--fog-height-fixture: falloff per metre in (0,1]", Reply::Always},
    {"--fog-density", "K", "fog extinction per metre", real<&LaunchOptions::fogDensity, [](float v) { return v > 0 && v <= 1; }>,
     "--fog-density: extinction per metre in (0,1]", Reply::Always},
    {"--fog-height-falloff", "K", "fog height falloff per metre",
     real<&LaunchOptions::fogHeightFalloff, [](float v) { return v >= 0 && v <= 1; }>,
     "--fog-height-falloff: per metre in [0,1]", Reply::Always},
    {"--fog-far", "M", "far distance of the fog volume in metres",
     real<&LaunchOptions::fogFar, [](float v) { return v > 1 && v <= 10000; }>, "--fog-far: metres in (1,10000]", Reply::Always},
    {"--cloud-march-steps", "N", "view-ray steps of the clouds", count<&LaunchOptions::cloudMarchSteps, 1, 512>,
     "--cloud-march-steps: expected 1..512", Reply::Always},
    {"--fog-history", "on|off", "temporal history of the fog (default on)", listed<&LaunchOptions::fogHistory, kOnOff>,
     "--fog-history: expected "},
    {"--fog-local-samples", "N", "local light samples per fog voxel", count<&LaunchOptions::fogLocalSamples, 1, 16>,
     "--fog-local-samples: expected 1..16", Reply::Always},
    {"--fog-grid", "XxYxZ", "size of the fog volume", storeFogGrid,
     "--fog-grid: expected XxYxZ with X,Y in 2..256 and Z in 2..128"},
    {"--camera-climb", "V", "camera climb in m/s from --planet-camera-height",
     real<&LaunchOptions::cameraClimb, [](float v) { return std::abs(v) <= 10000; }>, "--camera-climb: m/s in [-10000,10000]",
     Reply::Always},
    {"--camera-pitch", "DEG", "fixed camera pitch in degrees",
     real<&LaunchOptions::cameraPitch, [](float v) { return std::abs(v) <= 85; }>, "--camera-pitch: degrees in [-85,85]",
     Reply::Always},
    {"--camera-yaw-rate", "DEG", "camera yaw rate in degrees per second",
     real<&LaunchOptions::cameraYawRate, [](float v) { return std::abs(v) <= 720; }>,
     "--camera-yaw-rate: degrees per second in [-720,720]", Reply::Always},
    {"--camera-aim-sun", "DEG", "aim at the sun with this pitch offset",
     real<&LaunchOptions::cameraAimSun, [](float v) { return std::abs(v) <= 60; }>,
     "--camera-aim-sun: pitch offset degrees in [-60,60]", Reply::Always},
    {"--volume-oracle", "DIR", "write the data of the atmosphere volume checks", path<&LaunchOptions::volumeOracle>,
     "--volume-oracle: expected output directory", Reply::Always},
    {"--debug-volume-corrupt", "units|history|light|lut|moon|stale-fog|cloud-edge", "negative control of the volume checks",
     listed<&LaunchOptions::debugVolumeCorrupt, kVolumeCorruptions>,
     "--debug-volume-corrupt: expected "},
    {"--debug-reflection-corrupt", "history|motion|normal", "negative control of the reflection checks",
     listed<&LaunchOptions::debugReflectionCorrupt, kReflectionCorruptions>,
     "--debug-reflection-corrupt: expected "},
    {"--capture-linear", "FILE", "write the linear signal of --capture-linear-frame (PFM)", path<&LaunchOptions::captureLinear>,
     "--capture-linear: expected path", Reply::Always},
    {"--capture-linear-sequence", "DIR",
     "write the linear signal as DIR/frame-NNNNNN.pfm, one frame every --capture-every",
     path<&LaunchOptions::captureLinearSequence>,
     "--capture-linear-sequence: expected path", Reply::Always},
    {"--capture-linear-signal", "NAME",
     "signal of the linear capture: hdr (default), indirect-diffuse[-filtered], direct, shadow, shadow-position, shadow-normal, specular[-filtered], ao[-filtered], cloud-transmittance, reactive, opaque, opaque-pyramid, opaque-depth, guide-albedo, guide-normal, guide-material, guide-emission, resolve-normal, post-input, post-dof, post-motion-blur, post-bloom, post-coc, post-blur-vector, post-blur-tiles, post-display, post-before-dof, post-before-motion-blur, post-before-bloom or post-before-display",
     storeCaptureSignal,
     "--capture-linear-signal: expected hdr, indirect-diffuse, indirect-diffuse-filtered, direct, shadow, shadow-position, shadow-normal, specular, specular-filtered, ao, ao-filtered, cloud-transmittance, reactive, opaque, opaque-pyramid, opaque-depth, guide-albedo, guide-normal, guide-material, guide-emission, resolve-normal, post-input, post-dof, post-motion-blur, post-bloom, post-coc, post-blur-vector, post-blur-tiles, post-display, post-before-dof, post-before-motion-blur, post-before-bloom or post-before-display"},
    {"--export-reference-frame", "N", "frame that --export-reference exports", count<&LaunchOptions::exportReferenceFrame>},
    {"--capture-linear-frame", "N", "frame that --capture-linear writes", count<&LaunchOptions::captureLinearFrame>},
    {"--capture-linear-accumulate", "N", "average the last N frames, ending at --capture-linear-frame",
     count<&LaunchOptions::captureLinearAccumulate, 1>, "--capture-linear-accumulate: expected a positive frame count"},
    {"--export-reference", "DIR", "export the scene and camera of one frame for the reference renderer",
     path<&LaunchOptions::exportReference>, "--export-reference: expected output directory", Reply::Always},
    {"--debug-lighting", "N", "every N frames check the lighting state against the CPU (0 = off)",
     count<&LaunchOptions::debugLighting>},
    {"--debug-lobe-guide", "N",
     "every N frames compare the lobe guide with its CPU reconstruction; exit 1 on mismatch (0 = off)",
     count<&LaunchOptions::debugLobeGuide>},
    {"--debug-transmission-both-branches", "", "trace both Fresnel branches at the visible glass interface",
     flag<&LaunchOptions::debugTransmissionBothBranches>},
    {"--debug-lobe-guide-corrupt", "", "negative control of --debug-lobe-guide", flag<&LaunchOptions::debugLobeGuideCorrupt>},
    {"--debug-lobe-guide-no-rog", "", "overflow receivers without the raster order group on the guide (negative control)",
     flag<&LaunchOptions::debugLobeGuideNoRog>},
    {"--debug-lobe-guide-delay", "",
     "bounded per-fragment delay before the guide write, so overlapping fragments finish out of order",
     flag<&LaunchOptions::debugLobeGuideDelay>},
    {"--debug-lobe-guide-dump", "FILE", "write the raw guide bytes of the last checked frame",
     path<&LaunchOptions::debugLobeGuideDump>, "--debug-lobe-guide-dump: expected a file path", Reply::Always},
    {"--debug-gi-no-visibility", "", "GI ignores visibility (quality negative control)",
     flag<&LaunchOptions::debugGiNoVisibility>},
    {"--debug-transmittance-inject", "",
     "every transmissive triangle accumulates twice (control of the duplicate filter; needs --rt on)",
     flag<&LaunchOptions::debugTransmittanceInject>},
    {"--debug-transmittance-dedup", "on|off",
     "off removes the per-primitive duplicate filter of shadow-ray transmittance (needs --rt on)",
     listed<&LaunchOptions::debugTransmittanceDedup, kOnOff>, "--debug-transmittance-dedup: expected "},
    {"--debug-transmittance-map", "on|off", "off: the receiver ignores the CSM transmittance map (negative control)",
     listed<&LaunchOptions::debugTransmittanceMap, kOnOff>, "--debug-transmittance-map: expected "},
    {"--debug-glass-tint", "entry|camera", "where the refraction walk tints: entry (default) or the camera-visible surface only",
     listed<&LaunchOptions::debugGlassTintCameraOnly, kGlassTints>, "--debug-glass-tint: expected "},
    {"--debug-receiver-own", "on|off",
     "off: a transmissive receiver keeps its own surface in the transmittance map (negative control)",
     listed<&LaunchOptions::debugReceiverOwn, kOnOff>, "--debug-receiver-own: expected "},
    {"--debug-csm-plane", "on|off",
     "off: CSM taps compare the depth at the receiver's own uv with a slope bias (negative control)",
     listed<&LaunchOptions::debugCsmPlane, kOnOff>, "--debug-csm-plane: expected "},
    {"--debug-gi-corrupt", "cache|probe|pdf", "negative control of the GI checks",
     listed<&LaunchOptions::debugGiCorrupt, kGiCorruptions>, "--debug-gi-corrupt: expected "},
    {"--debug-lighting-corrupt", "bias|caster|history|pdf|light|overflow", "negative control of the lighting checks",
     listed<&LaunchOptions::debugLightingCorrupt, kLightingCorruptions>,
     "--debug-lighting-corrupt: expected "},
    {"--rt-tlas-rebuild-every", "N", "rebuild the TLAS every N frames (0 = on structural changes only)",
     count<&LaunchOptions::rtTlasRebuildEvery>, {}, {}, Needs::RayTracing},
    {"--rt-proxy", "off|manifest", "ray-tracing geometry: full geometry (default) or measured proxies",
     listed<&LaunchOptions::rtProxyManifest, kRtProxies>, "--rt-proxy: expected "},
    {"--rt-proxy-manifest", "FILE", "explicit proxy manifest (needs --rt-proxy manifest)",
     path<&LaunchOptions::rtProxyManifestPath>, "--rt-proxy-manifest requires a non-empty file path", {}, Needs::RayTracing},
    {"--material-overrides", "FILE", "name-keyed material overrides (JSON) applied over the loaded glTF",
     path<&LaunchOptions::materialOverridesPath>, "--material-overrides requires a non-empty file path"},
    {"--terrain-textures", "DIR", "unpacked CC0 terrain texture sets for a terrain scenario",
     path<&LaunchOptions::terrainTexturesPath>, "--terrain-textures requires a directory"},
    {"--corpus-rig", "YAW,PITCH", "declared light rig and bounds framing, camera yaw and pitch in degrees", storeCorpusRig,
     "--corpus-rig: expected YAW,PITCH in degrees"},
    {"--debug-rt", "N", "every N frames compare ray hits with the CPU reference (0 = off)", count<&LaunchOptions::debugRt>, {}, {},
     Needs::RayTracing},
    {"--debug-rt-proxy-transition", "mask|emissive|reassign|full-upload",
     "material transition on a measured proxy (needs --debug-rt and manifest proxies)",
     listed<&LaunchOptions::debugRtProxyTransition, kProxyTransitions>,
     "--debug-rt-proxy-transition: expected ", {}, Needs::RayTracing},
    {"--debug-rt-deform", "", "deform mesh 0 to exercise the BLAS lifecycle", flag<&LaunchOptions::debugRtDeform>, {}, {},
     Needs::RayTracing},
    {"--debug-rt-corrupt", "transform|mask|blas", "negative control of --debug-rt",
     listed<&LaunchOptions::debugRtCorrupt, kRtCorruptions>, "--debug-rt-corrupt: expected ", {}, Needs::RayTracing},
    {"--rt-probe", "primary|shadow|ao|diffuse", "measure ray traversal of this ray type",
     listed<&LaunchOptions::rtProbe, kRtProbes>, "--rt-probe: expected ", {}, Needs::RayTracing},
    {"--debug-view", "none|meshlets|cull|hiz|rt",
     "mesh-path view: meshlet colours, cull decisions or Hi-Z levels; rt shows primary hits",
     listed<&LaunchOptions::debugView, kDebugViews>, "--debug-view: expected ", Reply::Quoted},
    {"--debug-hiz-level", "L", "pyramid level of --debug-view hiz (default 3)", count<&LaunchOptions::debugHiZLevel, 0, 15>,
     "--debug-hiz-level: expected 0..15"},
    {"--meshlet-builder", "standard|spatial", "meshlet cook strategy (default standard)",
     listed<&LaunchOptions::meshletSpatial, kMeshletBuilders>, "--meshlet-builder: expected ", Reply::Quoted},
    {"--meshlet-max-vertices", "N", "vertex limit per meshlet (default 64)", count<&LaunchOptions::meshletMaxVertices, 3, 128>,
     "--meshlet-max-vertices: expected 3..128 (mesh shader output limit)"},
    {"--meshlet-max-triangles", "N", "triangle limit per meshlet (default 124)",
     count<&LaunchOptions::meshletMaxTriangles, 1, 128>, "--meshlet-max-triangles: expected 1..128 (mesh shader output limit)"},
    {"--capture-sequence", "DIR", "write a PNG and its metadata into DIR, one frame every --capture-every",
     text<&LaunchOptions::captureSequence>},
    {"--capture-every", "N", "interval in frames of --capture-sequence and --capture-linear-sequence (default 1)",
     count<&LaunchOptions::captureEvery, 1>,
     "--capture-every must be positive"},
    {"--temporal-script", "", "scripted camera and scene motion for temporal reconstruction",
     flag<&LaunchOptions::temporalScript>},
    {"--exposure-script", "", "scripted exposure changes", flag<&LaunchOptions::exposureScript>},
    {"--offscreen", "", "hidden window (needs --frames)", flag<&LaunchOptions::offscreen>},
    {"--frames-in-flight", "N", "frames recorded ahead of the GPU (default 3)", count<&LaunchOptions::framesInFlight, 1, 3>,
     "--frames-in-flight: expected 1..3"},
    {"--debug-motion-scale", "X", "scale of the motion vectors given to the upscaler (negative control)",
     real<&LaunchOptions::debugMotionScale, [](float v) { return std::abs(v) <= 2; }>, "--debug-motion-scale: expected -2..2"},
    {"--debug-jitter-variant", "N", "bit 0 negates the x jitter given to the upscaler, bit 1 the y jitter",
     count<&LaunchOptions::jitterVariant, 0, 3>, "--debug-jitter-variant: expected 0..3"},
    {"--debug-feedback-delay-ms", "N", "delay the command buffer feedback", count<&LaunchOptions::feedbackDelayMs, 0, 1000>,
     "Feedback delay is limited to 1000 ms"},
    {"--debug-feedback-error", "N", "report a feedback error on frame N", count<&LaunchOptions::feedbackFailFrame>},
    {"--output", "sdr|edr|auto", "display output (implies the post chain)",
     listed<&LaunchOptions::displayOutput, kOutputs>, "--output: expected ", {}, Needs::Post},
    {"--tile-resolve", "", "tile-shader visibility resolve (experiment)", flag<&LaunchOptions::tileResolve>},
    {"--adaptive-shading", "", "adaptive shading (experiment)", flag<&LaunchOptions::adaptiveShading>},
    {"--debug-adaptive-no-history", "", "adaptive shading without history", flag<&LaunchOptions::debugAdaptiveNoHistory>},
    {"--debug-upscaler-reset", "", "reset the upscaler history every frame",
     flag<&LaunchOptions::debugUpscalerReset>, {}, {}, Needs::Post},
    {"--debug-visibility", "", "check the visibility buffer on the CPU", flag<&LaunchOptions::debugVisibility>},
    {"--debug-exposure-corrupt", "", "negative control of the exposure check",
     flag<&LaunchOptions::debugExposureCorrupt>, {}, {}, Needs::Post},
    {"--debug-motion-corrupt", "", "negative control of the motion vector check", flag<&LaunchOptions::debugMotionCorrupt>},
    {"--debug-guide-corrupt", "", "negative control of the guide check", flag<&LaunchOptions::debugGuideCorrupt>},
    {"--debug-history-corrupt", "", "negative control of the history check", flag<&LaunchOptions::debugHistoryCorrupt>},
    {"--debug-post-curves", "", "check the post curves on the GPU",
     flag<&LaunchOptions::debugPostCurves>, {}, {}, Needs::Post},
    {"--debug-post-curves-corrupt", "", "negative control of --debug-post-curves", flag<&LaunchOptions::debugPostCurvesCorrupt>},
    {"--debug-neutral-mip-bias", "", "no mip bias while upscaling",
     flag<&LaunchOptions::debugNeutralMipBias>, {}, {}, Needs::Post},
    {"--post", "", "post-processing chain on the visibility path", flag<&LaunchOptions::post>, {}, {}, Needs::Post},
    {"--upscaler", "native|temporal", "native or MetalFX temporal reconstruction",
     listed<&LaunchOptions::temporalUpscale, kUpscalers>, "--upscaler: expected ", {}, Needs::Post},
    {"--auto-exposure", "", "automatic exposure", flag<&LaunchOptions::autoExposure>, {}, {}, Needs::Post},
    {"--tonemap", "aces|agx|custom", "tone curve (default aces)",
     listed<&LaunchOptions::tonemap, kTonemaps>, "--tonemap: expected ", {}, Needs::Post},
    {"--reference-scale", "N", "supersampled reference at N times the output resolution (1, 2, 4 or 8)",
     storePowerOfTwo<&LaunchOptions::referenceScale, 8>, "--reference-scale: expected 1, 2, 4 or 8", {}, Needs::Post},
    {"--settled-reference", "N", "settle a temporal reference over N samples", count<&LaunchOptions::settledReference, 16, 64>,
     "--settled-reference: expected 16..64 samples"},
    {"--metalfx-mode", "isolated|direct", "MetalFX in process (default) or in isolated worker processes",
     choice<&LaunchOptions::isolatedMetalFX, kMetalfxModes>, "--metalfx-mode must be isolated or direct"},
    {"--metalfx-resize-settle", "N", "stable frames before a new in-process scaler is requested (default 4)",
     count<&LaunchOptions::metalfxResizeSettleFrames, 0, 120>, "--metalfx-resize-settle: expected 0..120 frames"},
    {"--debug-frame-delay-ms", "N", "delay every frame on the CPU", count<&LaunchOptions::debugFrameDelayMs, 0, 1000>,
     "Frame diagnostic delay must be at most 1000 ms"},
    {"--debug-metalfx-worker-delay-ms", "N", "delay the isolated MetalFX worker",
     count<&LaunchOptions::debugMetalFXWorkerDelayMs, 0, 2000>, "Worker delay must be at most 2000 ms"},
    {"--debug-metalfx-worker-crash", "N", "crash the isolated MetalFX worker on frame N",
     count<&LaunchOptions::debugMetalFXWorkerCrash>},
    {"--render-scale", "S", "internal resolution as a fraction of the output",
     real<&LaunchOptions::renderScale, [](float v) { return v >= 0.5f && v <= 1; }>,
     "--render-scale: expected 0.5..1", {}, Needs::Post},
    {"--sharpen", "S", "sharpening amount",
     real<&LaunchOptions::sharpening, [](float v) { return v >= 0 && v <= 1; }>,
     "--sharpen: expected 0..1", {}, Needs::Post},
    {"--tone-white", "W", "white point of the tone curve",
     real<&LaunchOptions::toneWhite, [](float v) { return v >= 0.1f && v <= 100; }>,
     "--tone-white: expected 0.1..100", {}, Needs::Post},
    {"--dynamic-resolution", "", "adjust the render scale to the GPU time budget",
     flag<&LaunchOptions::dynamicResolution>, {}, {}, Needs::Post},
    {"--drs-budget", "MS", "GPU time budget of dynamic resolution (default 14)",
     real<&LaunchOptions::drsBudget, [](float v) { return v >= 0.1f && v <= 100; }>,
     "--drs-budget: expected 0.1..100 ms", {}, Needs::Post},
    {"--resolution-script", "N", "cycle the render scale every N frames",
     count<&LaunchOptions::resolutionScript>, {}, {}, Needs::Post},
    {"--temporal-views", "N", "independent temporal views rendered in turn",
     count<&LaunchOptions::temporalViews, 1, 4>, "--temporal-views: expected 1..4", {}, Needs::Post},
    {"--render-path", "forward|visibility", "forward (default) or visibility buffer",
     listed<&LaunchOptions::visibility, kRenderPaths>, "--render-path: expected "},
    {"--material-binning", "on|off", "bin the visibility resolve by material (default off)",
     listed<&LaunchOptions::materialBinning, kOnOff>, "--material-binning: expected "},
    {"--scene", "FILE", "glTF scene file, or procedural", text<&LaunchOptions::scenePath>},
    {"--resolution", "WxH", "drawable size in pixels", storeSize<&LaunchOptions::resolutionWidth, &LaunchOptions::resolutionHeight, 8192>,
     "--resolution: expected WxH in pixels (64..8192)", Reply::Quoted},
    {"--culling-script", "", "bench 7: scripted culling scenario with occluders, camera cut, fast object and spawn or delete",
     flag<&LaunchOptions::cullingScript>},
    {"--meshlet-min-pixels", "P", "APPROXIMATE: cull meshlets covering less than P x P pixels (0 = off)",
     real<&LaunchOptions::meshletMinPixels, [](float v) { return v >= 0; }>,
     "--meshlet-min-pixels: expected a size >= 0 (0 = off)"},
    {"--meshlet-triangle-cull", "on|off", "the mesh shader also drops back-facing triangles (default off)",
     listed<&LaunchOptions::meshletTriangleCull, kOnOff>, "--meshlet-triangle-cull: expected ", Reply::Quoted},
    {"--specular-ms", "on|off", "multiple-scattering energy compensation of the GGX lobes (default on)",
     listed<&LaunchOptions::specularMs, kOnOff>, "--specular-ms: expected ", Reply::Quoted},
    {"--thin-gi-back", "on|off", "thin-walled subsurface reads the probe irradiance behind the surface (default on)",
     listed<&LaunchOptions::thinGiBack, kOnOff>, "--thin-gi-back: expected ", Reply::Quoted},
    {"--meshlet-object", "on|off", "off: mesh-only pipeline without object stage (needs --meshlet-cull off)",
     listed<&LaunchOptions::meshletObjectStage, kOnOff>, "--meshlet-object: expected ", Reply::Quoted},
    {"--history-reset-every", "N", "invalidate the Hi-Z and temporal histories every N frames (0 = on real cuts only)",
     count<&LaunchOptions::historyResetEvery>},
    {"--graph-no-alias", "", "every transient gets its own memory", flag<&LaunchOptions::graphNoAlias>},
    {"--graph-remat-cost", "N", "ALU steps a consumer spends per recomputed signal (default 16)",
     count<&LaunchOptions::graphRematCost>},
    {"--graph-scenario-views", "N", "independent copies of the scenario, split screen",
     count<&LaunchOptions::scenarioViews, 1, 6>, "--graph-scenario-views: expected 1..6"},
    {"--graph-remat", "LIST", "comma-separated scenario signals recomputed by their consumers instead of stored",
     names<&LaunchOptions::graphRemat>},
    {"--graph-order", "LIST", "comma-separated pass names: the execution order the compiler must use",
     names<&LaunchOptions::graphOrder>},
    {"--transparency", "on|off", "transparency module and particles of the visibility path (default on)",
     listed<&LaunchOptions::transparency, kOnOff>, "--transparency: expected ", Reply::Quoted},
    {"--transmission", "rt|probes|raster|auto",
     "transport of transmissive materials; auto (default) is rt with RT active, else probes",
     listed<&LaunchOptions::transmission, kTransmissions>, "--transmission: expected ", Reply::Quoted},
    {"--oit-debug", "rows|overflow", "order-independent transparency debug view (visibility path)",
     listed<&LaunchOptions::oitDebug, kOitViews>, "--oit-debug: expected ", Reply::Quoted},
    {"--debug-oit-order", "forward|reversed|shuffle:N", "creation order of the transparency bench's blended instances",
     storeOitOrder, "--debug-oit-order: expected forward, reversed or shuffle:N", Reply::Quoted},
    {"--debug-oit-skew", "N", "dummy iterations in the transparent fragment shader",
     numbered<&LaunchOptions::debugOitSkew, 1, 100000>, "--debug-oit-skew: expected an integer in 1 ... 100000"},
    {"--debug-oit-burst", "", "transparent pipeline with sixteen float4 varyings", flag<&LaunchOptions::debugOitBurst>},
    {"--debug-imageblock", "BYTES", "explicit imageblock size, a multiple of 4 (needs --frames)", storeImageblock,
     "--debug-imageblock: expected an integer in 4 ... 128"},
    {"--debug-transparency-corrupt",
     "unsorted|overflow-opaque|sun|visibility|gi-normal|fog-opaque-depth|caster-opaque|tlas-opaque|cull-mirrored|lag|reactive-off|reactive-limit-1|always-present|blend-gate-off|tt-gradient|lag-no-reset|footprint-lit|stack-raster|drawn-held|held-unroute|rebuild-unroute|union-unwaited",
     "negative controls of the transparency checks", listed<&LaunchOptions::debugTransparencyCorrupt, kTransparencyCorruptions>,
     "--debug-transparency-corrupt: expected ", Reply::Quoted},
    {"--debug-transparency-indexed", "", "draw transparent instances through the indirect commands instead of the meshlet draw",
     flag<&LaunchOptions::debugTransparencyIndexed>},
    {"--debug-opaque-pyramid", "", "force the opaque colour pyramid pass", flag<&LaunchOptions::debugOpaquePyramid>},
    {"--debug-opaque-pyramid-corrupt", "box", "2x2 box filter instead of the pyramid's own",
     listed<&LaunchOptions::debugOpaquePyramidCorrupt, kPyramidCorruptions>, "--debug-opaque-pyramid-corrupt: expected ",
     Reply::Quoted},
    {"--debug-opaque-depth", "N", "force the opaque depth copy and check it every N frames",
     count<&LaunchOptions::debugOpaqueDepth>},
    {"--debug-opaque-depth-corrupt", "meshlet-depth", "the copy reads the depth before the receiver prepass",
     listed<&LaunchOptions::debugOpaqueDepthCorrupt, kDepthCorruptions>, "--debug-opaque-depth-corrupt: expected ",
     Reply::Quoted},
    {"--debug-transmission-route", "on|off", "off: --transmission raster routes only blended and liquid materials, as the other transports do",
     listed<&LaunchOptions::debugTransmissionRoute, kOnOff>, "--debug-transmission-route: expected ", Reply::Quoted},
    {"--particles", "on|off", "emitters (default on; off with --transparency off)", listed<&LaunchOptions::particles, kOnOff>,
     "--particles: expected ", Reply::Quoted},
    {"--particle-capacity", "N", "particle pool size (default 65536)",
     numbered<&LaunchOptions::particleCapacity, 1, PARTICLE_CAPACITY_MAX>,
     "--particle-capacity: expected an integer in 1 ... 1048576"},
    {"--particle-sort", "on|off", "depth ordering of particles (default on)",
     listed<&LaunchOptions::particleSort, kOnOff>,
     "--particle-sort: expected ", Reply::Quoted},
    {"--debug-particles", "N", "every N frames check the particles (needs --frames and --fixed-timestep)",
     count<&LaunchOptions::debugParticles>},
    {"--debug-particles-corrupt", "order|seed|drop|skip-group|reseed", "negative controls of the particle checks",
     listed<&LaunchOptions::debugParticlesCorrupt, kParticleCorruptions>, "--debug-particles-corrupt: expected ", Reply::Quoted},
    {"--debug-particles-dump", "DIR", "export the particle pool at every check frame (needs --debug-particles)",
     path<&LaunchOptions::debugParticlesDump>, "--debug-particles-dump: expected a directory"},
    {"--decals", "on|off", "decal rows and guides (default on; inactive with --tile-resolve or --adaptive-shading)",
     listed<&LaunchOptions::decals, kOnOff>, "--decals: expected ", Reply::Quoted},
    {"--debug-decals", "N", "every N frames read back and check the decal mask", count<&LaunchOptions::debugDecals>},
    {"--debug-decals-corrupt", "mask|after-guides|no-overflow|quad-derivatives|normal-lerp|emission-guide|order|attach|stale",
     "negative controls of the decal checks", listed<&LaunchOptions::debugDecalsCorrupt, kDecalCorruptions>,
     "--debug-decals-corrupt: expected ", Reply::Quoted},
    {"--capture-linear-level", "N", "mip level of --capture-linear-signal opaque-pyramid",
     count<&LaunchOptions::captureLinearLevel>},
    {"--export-fog", "DIR", "export the fog volume (needs --fog on and --frames)", path<&LaunchOptions::exportFog>,
     "--export-fog: expected a directory"},
    // F17 parses and validates requests here. The runtime stages are still in development.
    {"--post-chain", "explicit|fused", "F17: how the post effects are scheduled (default explicit)",
     listed<[](LaunchOptions& o) -> auto& { return o.postSettings.fused; }, kPostChains>,
     "--post-chain: expected ", Reply::Quoted},
    {"--post-fixture", "none|impulse|edge|focus-chart|motion-bars|gamut-chart|impulse-sweep", "F17: synthetic scene signals replace the scene (default none)",
     storePostFixture,
     "--post-fixture: expected none, impulse, edge, focus-chart, motion-bars, gamut-chart or impulse-sweep", Reply::Quoted},
    {"--post-scene", "<name>", "F17: named scene of bench 2: dof-pane, dof-occluders, mb-object, mb-camera, mb-spin, mb-disocclusion, mb-cut, mb-paused, mb-transparent or grade-rig",
     known<&LaunchOptions::postScene, f17::postSceneKnown>,
     "--post-scene: expected a known post scene", Reply::Quoted},
    {"--post-reference", "VALUE", "F17: none|lens:<n>|shutter:<n> — accumulation reference of n sub-frames per frame, 2 <= n <= 1024 (default none)",
     storePostReference,
     "--post-reference: expected none, lens:<n> or shutter:<n> with 2 <= n <= 1024", Reply::Quoted},
    {"--fov-y", "<deg>", "F17: vertical field of view of the camera, 1 < v < 150 (default 60)",
     real<&LaunchOptions::fovYDegrees, [](float v) { return v > 1 && v < 150; }>,
     "--fov-y: expected 1 < v < 150", Reply::Quoted},
    {"--lens-sensor-height", "<mm>", "F17: sensor height in millimetres, 0 < v <= 100 (default 24)",
     storeSensorHeight,
     "--lens-sensor-height: expected 0 < v <= 100", Reply::Quoted},
    {"--lens-f-number", "<n>", "F17: lens aperture number, 0.5 <= v <= 64 (default 2.8)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.lens.fNumber; }, [](float v) { return v >= 0.5f && v <= 64; }>,
     "--lens-f-number: expected 0.5 <= v <= 64", Reply::Quoted},
    {"--lens-focus-distance", "<m>", "F17: focus distance along the view axis in metres, above the focal length (default 3)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.lens.focusDistance; }, [](float v) { return v > 0; }>,
     "--lens-focus-distance: expected v > 0", Reply::Quoted},
    {"--lens-focus-script", "<start>:<end>:<frames>", "F17: focus distance in metres moving linearly over frames steps, then held (needs --fixed-timestep and --frames)",
     storeFocusScript,
     "--lens-focus-script: expected <start>:<end>:<frames> with start > 0, end > 0 and 2 <= frames <= 100000", Reply::Quoted},
    {"--lens-blades", "<n>", "F17: aperture blades, 0 = circular or 3 <= n <= 16 (default 0)",
     storeBladeCount,
     "--lens-blades: expected 0, or 3 <= v <= 16", Reply::Quoted},
    {"--lens-blade-rotation", "<deg>", "F17: rotation of the aperture polygon in degrees (default 0)",
     storeBladeRotation},
    {"--bloom", "on|off", "F17: bloom (default off)",
     listed<[](LaunchOptions& o) -> auto& { return o.postSettings.bloom.enabled; }, kOnOff>,
     "--bloom: expected ", Reply::Quoted},
    {"--bloom-strength", "<v>", "F17: bloom strength, 0 <= v <= 1 (default 0.04)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.bloom.strength; }, [](float v) { return v >= 0 && v <= 1; }>,
     "--bloom-strength: expected 0 <= v <= 1", Reply::Quoted},
    {"--bloom-levels", "<n>", "F17: bloom pyramid levels, 1 <= n <= 8 (default 6)",
     count<[](LaunchOptions& o) -> auto& { return o.postSettings.bloom.levels; }, 1, 8>,
     "--bloom-levels: expected 1 <= v <= 8", Reply::Quoted},
    {"--bloom-dirt", "<file>", "F17: lens dirt texture of the bloom (needs --bloom on; default none)",
     path<[](LaunchOptions& o) -> auto& { return o.postSettings.bloom.dirtPath; }>,
     "--bloom-dirt: expected a file path", Reply::Quoted},
    {"--bloom-dirt-intensity", "<v>", "F17: lens dirt intensity, 0 <= v <= 16 (needs --bloom-dirt; default 0)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.bloom.dirtIntensity; }, [](float v) { return v >= 0 && v <= 16; }>,
     "--bloom-dirt-intensity: expected 0 <= v <= 16", Reply::Quoted},
    {"--dof", "on|off", "F17: depth of field (default off)",
     listed<[](LaunchOptions& o) -> auto& { return o.postSettings.dof.enabled; }, kOnOff>,
     "--dof: expected ", Reply::Quoted},
    {"--dof-max-radius", "<px>", "F17: largest circle of confusion radius in output pixels, 1 <= v <= 64 (default 32)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.dof.maxRadiusPx; }, [](float v) { return v >= 1 && v <= 64; }>,
     "--dof-max-radius: expected 1 <= v <= 64", Reply::Quoted},
    {"--motion-blur", "on|off", "F17: motion blur (default off)",
     listed<[](LaunchOptions& o) -> auto& { return o.postSettings.motionBlur.enabled; }, kOnOff>,
     "--motion-blur: expected ", Reply::Quoted},
    {"--motion-blur-shutter", "<v>", "F17: shutter as a fraction of the frame time, 0 < v <= 1 (default 0.5)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.motionBlur.shutterFraction; }, [](float v) { return v > 0 && v <= 1; }>,
     "--motion-blur-shutter: expected 0 < v <= 1", Reply::Quoted},
    {"--motion-blur-max-radius", "<px>", "F17: half-spread R of the motion blur, output pixels (vector clamped to 2R, tile R), default 32",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.motionBlur.maxRadiusPx; }, [](float v) { return v >= 1 && v <= 64; }>,
     "--motion-blur-max-radius: expected 1 <= v <= 64", Reply::Quoted},
    {"--motion-blur-samples", "<n>", "F17: samples along the blur vector, 4 <= n <= 32 (default 12)",
     count<[](LaunchOptions& o) -> auto& { return o.postSettings.motionBlur.samples; }, 4, 32>,
     "--motion-blur-samples: expected 4 <= v <= 32", Reply::Quoted},
    {"--grade-lut", "<file>", "F17: .cube look table of the grade (default none)",
     path<[](LaunchOptions& o) -> auto& { return o.postSettings.grade.lutPath; }>,
     "--grade-lut: expected a file path", Reply::Quoted},
    {"--grade-ev-min", "<stops>", "F17: lowest exposure of the grade in stops about 0.18 (default -12)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.grade.evMin; }, [](float) { return true; }>},
    {"--grade-ev-max", "<stops>", "F17: highest exposure of the grade in stops about 0.18 (default 12)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.grade.evMax; }, [](float) { return true; }>},
    {"--chromatic-aberration", "<v>", "F17: chromatic aberration strength, 0 <= v <= 1 (default 0)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.lensEffects.chromaticStrength; }, [](float v) { return v >= 0 && v <= 1; }>,
     "--chromatic-aberration: expected 0 <= v <= 1", Reply::Quoted},
    {"--vignette", "<v>", "F17: vignette strength, 0 <= v <= 1 (default 0)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.lensEffects.vignetteStrength; }, [](float v) { return v >= 0 && v <= 1; }>,
     "--vignette: expected 0 <= v <= 1", Reply::Quoted},
    {"--grain", "<v>", "F17: film grain strength, 0 <= v <= 1 (default 0)",
     real<[](LaunchOptions& o) -> auto& { return o.postSettings.lensEffects.grainStrength; }, [](float v) { return v >= 0 && v <= 1; }>,
     "--grain: expected 0 <= v <= 1", Reply::Quoted},
    {"--grain-seed", "<n>", "F17: film grain seed (default 0)",
     count<[](LaunchOptions& o) -> auto& { return o.postSettings.lensEffects.grainSeed; }>},
    {"--debug-post-view", "VALUE", "F17: none|coc|dof-near|dof-far|blur-vector|blur-tiles|bloom-level:<n> — show an intermediate of the chain (default none)",
     storePostView,
     "--debug-post-view: expected none, coc, dof-near, dof-far, blur-vector, blur-tiles or bloom-level:<n> with n <= 7", Reply::Quoted},
    {"--debug-post-corrupt", "<name>", "F17: negative control: one named corruption of a stage that must be on (closed list of f17::corrupt)",
     known<&LaunchOptions::debugPostCorrupt, [](std::string_view name) { return f17::corrupt::findCorruption(name) != nullptr; }>,
     "--debug-post-corrupt: expected a known corruption name", Reply::Quoted},
    {"--debug-display-headroom", "<h>", "F17: force the display headroom the tone map receives, 1 <= h <= 16 (needs --output edr or auto)",
     real<&LaunchOptions::debugDisplayHeadroom, [](float v) { return v >= 1 && v <= 16; }>,
     "--debug-display-headroom: expected 1 <= v <= 16", Reply::Quoted},
};

static_assert([] {
    for (size_t i = 0; i < std::size(kOptions); ++i)
        for (size_t j = i + 1; j < std::size(kOptions); ++j)
            if (kOptions[i].name == kOptions[j].name) return false;
    return true;
}(), "two options have the same name");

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

// The first option written that has this need, or nullptr.
const char* firstNeeding(const GivenOptions& given, Needs need) {
    const auto found = std::ranges::find(given, need, &Option::needs);
    return found == given.end() ? nullptr : (*found)->name.data();
}

// The option that needs post-processing, or nullptr.
const char* postUser(const LaunchOptions& o, const GivenOptions& given) {
    if (o.atmosphere) return "--atmosphere";
    if (o.fog) return "--fog";
    if (o.clouds) return "--clouds";
    return firstNeeding(given, Needs::Post);
}

// Applies what an option implies for others.  The rules in between read the options as they are at that point, and the
// return value is the message of the first one that the command line breaks, or an empty text.
std::string applyImplications(LaunchOptions& o, const GivenOptions& given) {
    if ((o.debugMotionCorrupt || o.debugExposureCorrupt || o.debugGuideCorrupt || o.debugHistoryCorrupt) &&
        !o.debugVisibility)
        return "Guide/motion/exposure corruption requires --debug-visibility";
    if ((o.debugMetalFXWorkerCrash || o.debugMetalFXWorkerDelayMs) && !(o.temporalUpscale && o.isolatedMetalFX))
        return "Worker crash control requires isolated temporal upscaling";
    if (!o.captureSequence.empty() && !o.capturePath.empty()) return "Choose --capture or --capture-sequence, not both";
    if (o.offscreen && !o.benchmark()) return "--offscreen requires --frames";
    if (!(o.reportPath.empty() && o.reportFramesPath.empty() && o.frameTracePath.empty()) && !o.benchmark())
        return "--report, --report-frames and --frame-trace require --frames";
    if (o.debugPipelineDelay && o.pipelineSync)
        return "--debug-pipeline-delay cannot be combined with --pipeline-sync (a synchronous request must be final "
               "when it returns)";
    if (o.debugPipelineDelayUnion && !o.debugPipelineDelay)
        return "--debug-pipeline-delay-scope union needs --debug-pipeline-delay N";
    const bool resolutionChanges = o.dynamicResolution || o.resolutionScript;
    if (o.referenceScale > 1 && (o.temporalUpscale || resolutionChanges))
        return "Supersampled reference requires fixed native reconstruction";
    if (o.settledReference > 1 &&
        !(o.fixedTimestep && o.warmup == 0 && !resolutionChanges && o.temporalViews == 1 && o.benchmark()))
        return "Settled reference requires fixed timestep, one view, zero warmup and fixed resolution";

    // Read before the implications: a path that was asked for is refused, never overridden.
    const bool forwardRequested = isGiven(given, "--render-path") && !o.visibility;
    const bool indexedRequested = isGiven(given, "--geometry-path") && o.geometryPath == GeometryPath::Indexed;
    o.fovYGiven = isGiven(given, "--fov-y");
    o.lensFocusGiven = isGiven(given, "--lens-focus-distance");
    applyF17Implications(o);
    const char* forPost = postUser(o, given);
    if (!forPost && o.post) forPost = "--post";
    o.post = forPost != nullptr;
    o.noPipelineArchive |= o.debugShaderLog;
    o.gpuCapture |= o.gpuCaptureFrame.has_value() || o.gpuCaptureOverMs > 0;
    const char* const unbinned = o.tileResolve ? "--tile-resolve" : o.adaptiveShading ? "--adaptive-shading" : nullptr;
    // The option that needs the visibility path, or nullptr.
    const char* const user = unbinned ? unbinned : o.debugVisibility ? "--debug-visibility" : forPost;
    if (user && forwardRequested)
        return std::string("--render-path forward cannot be combined with ") + user + ": it needs the visibility path";
    o.visibility |= user != nullptr;
    if (o.visibility && indexedRequested)
        return std::string("--geometry-path indexed cannot be combined with ") +
               (user ? user : "--render-path visibility") + ": the visibility path needs --geometry-path mesh";
    if (o.materialBinning && unbinned)
        return std::string("--material-binning on cannot be combined with ") + unbinned +
               ": it resolves without material bins";
    if (o.debugPostCurvesCorrupt && !o.debugPostCurves)
        return "--debug-post-curves-corrupt requires --debug-post-curves";
    if (o.tileResolve && o.adaptiveShading) return "Tile and adaptive shading are separate experiments";
    if (o.debugAdaptiveNoHistory && !o.adaptiveShading)
        return "--debug-adaptive-no-history requires --adaptive-shading";
    if (o.visibility) {
        if (o.graphScenario) return "Visibility is unavailable in synthetic graph scenarios";
        o.geometryPath = GeometryPath::Mesh;
    }
    return {};
}

// The message of the first broken rule of transparency, particles, decals and their captures, or an empty text.
std::string brokenTransparencyRule(const LaunchOptions& o, const GivenOptions& given) {
    // Why the transparency module is absent, or nullptr.
    const char* const noModule = !o.transparency ? " is refused with --transparency off"
                                 : !o.visibility ? " requires --render-path visibility"
                                                 : nullptr;
    if (o.transmission == TransmissionTransport::Rt && !o.rtEnabled) return "--transmission rt requires --rt on";
    if (o.transmission == TransmissionTransport::Probes && o.rtEnabled)
        return "--transmission probes is refused with --rt on (the RT transport serves: use rt or auto)";
    const bool raster = o.transmission == TransmissionTransport::Raster;
    if (raster && noModule) return std::string("--transmission raster") + noModule;
    if (!o.debugTransmissionRoute && !raster) return "--debug-transmission-route off requires --transmission raster";
    if (o.oitDebug != OitDebug::Off && noModule) return std::string("--oit-debug") + noModule;
    if (o.debugOitOrder.kind != OitOrderKind::Forward &&
        materialScenario(o.materialScene).family != ScenarioFamily::Transparency)
        return "--debug-oit-order requires a --material-scenario of the transparency bench";
    if (o.debugOitSkew && noModule) return std::string("--debug-oit-skew") + noModule;
    if (o.debugOitBurst && noModule) return std::string("--debug-oit-burst") + noModule;
    if (o.debugImageblock && !o.visibility) return "--debug-imageblock requires --render-path visibility";
    if (o.debugImageblock && !o.benchmark()) return "--debug-imageblock requires --frames";
    if (o.debugTransparencyIndexed && noModule) return std::string("--debug-transparency-indexed") + noModule;
    if (o.debugTransparencyCorrupt && noModule) return std::string("--debug-transparency-corrupt") + noModule;
    const char* need = nullptr; // what the negative control does nothing without, when it is missing
    switch (o.debugTransparencyCorrupt) {
    case TRANSPARENCY_CORRUPT_VISIBILITY:
    case TRANSPARENCY_CORRUPT_CASTER_OPAQUE:
        if (o.shadows == ShadowMode::Off) need = "--shadows rt|csm";
        break;
    case TRANSPARENCY_CORRUPT_GI_NORMAL:
        if (o.gi == GiMode::Off) need = "--gi";
        break;
    case TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH:
        if (!o.fog) need = "--fog on";
        break;
    case TRANSPARENCY_CORRUPT_TLAS_OPAQUE:
        if (!o.rtEnabled) need = "--rt on";
        break;
    case TRANSPARENCY_CORRUPT_LAG:
    case TRANSPARENCY_CORRUPT_LAG_NO_RESET: // the previous frame would belong to another view
        if (o.temporalViews != 1) need = "--temporal-views 1 (one lag target serves one view)";
        break;
    case TRANSPARENCY_CORRUPT_REACTIVE_OFF:
    case TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1:
        if (!o.temporalUpscale) need = "--upscaler temporal";
        break;
    case TRANSPARENCY_CORRUPT_FOOTPRINT_LIT: // under lighting receivers the fragments already take the explicit form
        if (opaqueLightingReceivers(o))
            need = "legacy lighting (no shadows, GI, reflections, AO, lighting denoiser, atmosphere, fog or clouds; "
                   "--lighting legacy)";
        break;
    case TRANSPARENCY_CORRUPT_STACK_RASTER: // under legacy lighting the lit fragments take the implicit coverage
        if (!opaqueLightingReceivers(o))
            need = "a lighting receiver (shadows, GI, reflections, AO, the lighting denoiser, atmosphere, fog, clouds "
                   "or --lighting other than legacy)";
        break;
    default:
        break;
    }
    if (need)
        return std::string("--debug-transparency-corrupt ") +
               nameOf(kTransparencyCorruptions, o.debugTransparencyCorrupt) + " requires " + need;
    if (o.debugOpaquePyramid && noModule) return std::string("--debug-opaque-pyramid") + noModule;
    if (o.debugOpaquePyramidCorrupt && !o.transparency)
        return "--debug-opaque-pyramid-corrupt is refused with --transparency off";
    if (o.debugOpaqueDepth && noModule) return std::string("--debug-opaque-depth") + noModule;
    if (o.debugOpaqueDepthCorrupt && !o.debugOpaqueDepth)
        return "--debug-opaque-depth-corrupt requires --debug-opaque-depth N";

    if (isGiven(given, "--particle-capacity") && !o.particles)
        return "--particle-capacity is refused with --particles off";
    if (isGiven(given, "--particle-sort") && !o.particles) return "--particle-sort is refused with --particles off";
    if (o.debugParticles) {
        if (!o.particles) return "--debug-particles is refused with --particles off";
        if (!o.transparency) return "--debug-particles is refused with --transparency off (no particles exist then)";
        if (!o.benchmark() || !o.fixedTimestep) return "--debug-particles requires --frames and --fixed-timestep";
    }
    switch (o.debugParticlesCorrupt) {
    case PARTICLE_CORRUPT_ORDER:
    case PARTICLE_CORRUPT_SEED:
    case PARTICLE_CORRUPT_DROP:
        if (!o.debugParticles) return "--debug-particles-corrupt order|seed|drop requires --debug-particles N";
        break;
    case PARTICLE_CORRUPT_SKIP_GROUP:
    case PARTICLE_CORRUPT_RESEED:
        if (!o.particles) return "--debug-particles-corrupt skip-group|reseed is refused with --particles off";
        if (!o.transparency) return "--debug-particles-corrupt skip-group|reseed is refused with --transparency off";
        break;
    default:
        break;
    }
    if (!o.debugParticlesDump.empty() && !o.debugParticles)
        return "--debug-particles-dump requires --debug-particles N";

    // --decals on with --tile-resolve or --adaptive-shading is no error: the report says why the decals are inactive.
    if (o.debugDecals && !o.decals) return "--debug-decals is refused with --decals off";
    if (o.debugDecalsCorrupt && !o.decals) return "--debug-decals-corrupt is refused with --decals off";
    if (o.debugDecalsCorrupt == DECAL_CORRUPT_MASK && !o.debugDecals)
        return "--debug-decals-corrupt mask requires --debug-decals N";

    const u32 signal = o.captureLinearSignal;
    if (o.captureLinearLevel && signal != CAPTURE_SIGNAL_OPAQUE_PYRAMID)
        return "--capture-linear-level requires --capture-linear-signal opaque-pyramid";
    if (signal >= CAPTURE_SIGNAL_OPAQUE && signal <= CAPTURE_SIGNAL_OPAQUE_DEPTH) {
        const std::string option = "--capture-linear-signal " + std::string(CAPTURE_SIGNALS[signal].name);
        if (!o.visibility) return option + " requires --render-path visibility";
        if (!o.transparency) return option + " is refused with --transparency off";
    }
    return {};
}

// The message of the first rule that the options break once the implications are applied, or an empty text.  The order
// decides which of several broken rules is reported.
std::string brokenRule(const LaunchOptions& o, const GivenOptions& given) {
    const bool exitsEarly = o.memoryStress > 0 || o.transientTest; // before the first frame
    const bool lighting = opaqueLightingReceivers(o);
    if (lighting && (!o.visibility || o.tileResolve || o.adaptiveShading || exitsEarly))
        return "F10-F12 lighting requires --render-path visibility with generic/binned resolve and a scene";

    // Atmosphere, fog and clouds: what the messages call F14.
    const bool volumes = o.atmosphere || o.fog || o.clouds;
    const bool volumeOracle = !o.volumeOracle.empty();
    const bool reconstructedClouds = o.clouds && !o.cloudFullRate;
    if ((volumeOracle || o.debugVolumeCorrupt) && !(volumes && o.debugLighting))
        return "Volume oracle/corruption requires F14 and --debug-lighting N";
    if (o.fogHomogeneous && !(o.fog && volumeOracle)) return "Homogeneous fog requires --fog on and --volume-oracle";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_HISTORY && !(o.fog || reconstructedClouds))
        return "Volume history control requires fog or reconstructed clouds";
    if (o.atmoFreezeClock && !volumes) return "--atmo-freeze-clock requires F14";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_HISTORY && (!o.atmoFreezeClock || o.fogHomogeneous))
        return "Volume history control requires --atmo-freeze-clock and a non-homogeneous-fixture history path";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_LIGHT && !o.fog) return "Volume light control requires --fog on";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_MOON && !o.atmosphere)
        return "Volume moon control requires --atmosphere on";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_STALE_FOG &&
        !(o.fog && o.fogHistory && !o.fogHomogeneous && o.fogFixtureFalloff < 0))
        return "Stale fog control requires --fog on with its history and no analytic fixture";
    if (o.debugVolumeCorrupt == VOLUME_CORRUPT_CLOUD_EDGE && !reconstructedClouds)
        return "Cloud edge control requires reconstructed clouds";
    if (o.fogFixtureFalloff >= 0 && !(o.fog && volumeOracle && !o.fogHomogeneous))
        return "Height fog fixture requires --fog on and --volume-oracle, without --fog-homogeneous";
    if ((o.fogDensity >= 0 || o.fogHeightFalloff >= 0 || o.fogFar >= 0 || !o.fogHistory || o.fogLocalSamples ||
         o.fogGrid[0]) &&
        !o.fog)
        return "Fog controls require --fog on";
    if ((o.cameraClimb != 0 || o.cameraPitch || o.cameraYawRate != 0 || o.cameraAimSun) && !(o.benchmark() && volumes))
        return "Camera controls require --frames and F14";
    if (o.cameraClimb != 0 && !o.planetCameraHeight) return "--camera-climb requires --planet-camera-height";
    if (o.cameraAimSun && (o.cameraPitch || !o.atmosphere))
        return "--camera-aim-sun requires --atmosphere on and excludes --camera-pitch";

    const u32 signal = o.captureLinearSignal;
    const bool linearCapture = !o.captureLinear.empty() || !o.captureLinearSequence.empty();
    const bool reflections = o.reflections != ReflectionMode::Off, ao = o.ao != AoMode::Off, gi = o.gi != GiMode::Off;
    const bool denoised = o.lightingDenoise == LightingDenoiseMode::Custom;
    const bool localLights = o.directLighting != DirectLightingMode::Legacy;
    if (signal == CAPTURE_SIGNAL_CLOUD_TRANSMITTANCE && !(o.clouds && linearCapture))
        return "Cloud transmittance capture requires --clouds on and a linear capture";
    if (o.debugReflectionCorrupt && !(o.debugLighting && (reflections || ao || denoised)))
        return "Reflection control requires F13 and --debug-lighting N";
    if (o.debugReflectionCorrupt == 1 && !(denoised && (reflections || ao || localLights || gi)))
        return "Reflection history control requires custom denoise and an active signal";
    if (o.debugShaderLog && (!o.debugHotReloadPath.empty() || !o.shaderDir.empty()))
        return "--debug-shader-log cannot be combined with shader hot reload (--debug-hot-reload, --shader-dir): the "
               "reloader rebuilds the default library";
    if (o.cloudFullRate && !o.clouds) return "--cloud-full-rate requires --clouds on";
    if (o.cloudMarchSteps && !o.clouds) return "--cloud-march-steps requires --clouds on";
    if (lighting && o.temporalUpscale)
        return "Physical Float32 lighting HDR requires native reconstruction; standard temporal ABI is RGBA16";
    if (o.planetCameraHeight && !volumes) return "Planetary camera control requires F14";
    if ((o.atmoScatteringScale != 1 || o.atmoOzoneScale != 1 || o.atmoMieG > -2 || o.atmoGroundAlbedo >= 0) &&
        !o.atmosphere)
        return "Atmosphere parameter controls require --atmosphere on";
    const bool probe = !o.reflectionProbePath.empty() || o.reflectionCaptureProbe;
    if ((o.reflections == ReflectionMode::RT || o.ao == AoMode::RTAO) && !o.rtEnabled)
        return "RT reflections/AO/probe capture require --rt on";
    if (probe && !reflections) return "Probe controls require --reflections";
    if (o.legacyEnvironment && (o.materialScene.empty() || reflections || denoised || ao))
        return "--legacy-environment requires --material-scenario, --reflections off, --ao off and --lighting-denoise "
               "off (a reflection composite would own the declared environment)";
    if (o.debugProbeNoParallax && !probe) return "--debug-probe-no-parallax requires a captured or cooked probe";
    if ((o.shadows == ShadowMode::RT || localLights || gi) && !o.rtEnabled)
        return "RT sun, local visibility and GI require --rt on";
    if (!o.reflectionScene.empty() && !(o.bench == 5 && o.lightingScene.empty()))
        return "--reflection-scene requires --bench 6 and exclusive scene fixture";
    if (o.lightingDenoiseEnergy && !denoised) return "--lighting-denoise-energy on requires --lighting-denoise custom";
    if (signal == CAPTURE_SIGNAL_AO_FILTERED && !(ao && denoised))
        return "Filtered AO capture requires AO and --lighting-denoise custom";
    if (signal == CAPTURE_SIGNAL_SPECULAR_FILTERED && !(reflections && denoised))
        return "Filtered specular capture requires reflections and --lighting-denoise custom";
    if (o.reflectionScene == "ao-temporal-wall" &&
        !(o.ao == AoMode::RTAO && o.aoRadius == 2 && !gi && !reflections && !localLights && o.renderScale == 1 &&
          !o.dynamicResolution && !o.resolutionScript && o.temporalViews == 1 && o.referenceScale == 1))
        return "Physical AO control requires RTAO radius2, fixed native geometry, one view and exclusive AO";
    if (signal == CAPTURE_SIGNAL_INDIRECT_DIFFUSE_FILTERED && !(gi && denoised))
        return "Filtered indirect capture requires GI and --lighting-denoise custom";
    if (signal == CAPTURE_SIGNAL_SPECULAR && !reflections) return "Specular capture requires --reflections";
    if (signal == CAPTURE_SIGNAL_AO && !ao) return "AO capture requires --ao";

    const bool gltfScene = !o.scenePath.empty() && o.scenePath != "procedural";
    const ScenarioFacts scenario = materialScenario(o.materialScene);
    if (o.corpusRig && !(o.bench == 3 && gltfScene)) return "--corpus-rig requires --bench 4 and a glTF --scene";
    if (!o.materialOverridesPath.empty() &&
        !((o.bench == 3 || (o.bench == 1 && scenario.family == ScenarioFamily::Chess)) && gltfScene))
        return "--material-overrides requires --bench 4 (or --bench 2 with a chess --material-scenario) and a glTF "
               "--scene (the overrides name its materials)";
    if (o.transmissionMotion && scenario.family != ScenarioFamily::Transmission)
        return "--transmission-motion requires a transmission --material-scenario";
    if (o.materialToggleEvery > 0 && !scenario.toggles && !scenario.specularGrid)
        return "--material-toggle-every requires a specular grid --material-scenario";
    if (!o.materialScene.empty() && !(o.bench == 1 && o.lightingScene.empty()))
        return "--material-scenario requires --bench 2 and exclusive scene fixture";
    // Without reflections the declared environment reaches the image only through the lit resolve.
    if (scenario.environment > 0 && !o.legacyEnvironment && !reflections && !denoised)
        return "--material-scenario with --reflections off requires --lighting-denoise custom (lit resolve)";
    if (!o.lightingScene.empty() && o.bench != 5) return "--lighting-scene requires --bench 6";
    if (!o.switchSequence.empty() && (o.switchEvery == 0 || o.bench != static_cast<int>(o.switchSequence.front())))
        return "--switch-sequence requires --switch-every and its first bench equal to --bench";

    if (!o.captureLinear.empty() && !o.captureLinearSequence.empty())
        return "Choose single linear capture or linear sequence";
    if (o.captureLinearAccumulate > 0 &&
        (o.captureLinear.empty() || o.captureLinearFrame + 1 < o.captureLinearAccumulate))
        return "--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1 (the "
               "averaged frames end at the capture frame)";
    if (linearCapture && !(o.visibility && o.benchmark()))
        return "Linear capture requires --render-path visibility and --frames";
    if ((o.giProbeAnchor || o.giSpacing || o.giGrid[0]) && !gi) return "GI volume controls require --gi";
    const bool csm = o.shadows == ShadowMode::CSM, shadows = o.shadows != ShadowMode::Off;
    if (!o.debugTransmittanceMap && !csm) return "--debug-transmittance-map off requires --shadows csm";
    if (!o.debugReceiverOwn && !csm) return "--debug-receiver-own off requires --shadows csm";
    if (!o.debugCsmPlane && !csm) return "--debug-csm-plane off requires --shadows csm";
    if ((!o.debugTransmittanceDedup || o.debugTransmittanceInject) && !o.rtEnabled)
        return "--debug-transmittance-dedup off / --debug-transmittance-inject require --rt on";
    if (o.debugGiNoVisibility && !(o.debugLighting && gi && !o.debugGiCorrupt))
        return "--debug-gi-no-visibility requires GI, --debug-lighting N>0 and no GI state corruption";
    if (o.debugGiCorrupt && (!o.debugLighting || !gi || (o.debugGiCorrupt == GI_CORRUPT_PDF && o.gi == GiMode::DDGI)))
        return "GI corruption requires --debug-lighting and an applicable GI mode";
    if (signal == CAPTURE_SIGNAL_INDIRECT_DIFFUSE && !gi) return "Indirect linear signal requires --gi";
    if (signal == CAPTURE_SIGNAL_DIRECT && !localLights) return "Direct linear signal requires --lighting";
    if (signal == CAPTURE_SIGNAL_SHADOW && !shadows) return "Shadow linear signal requires --shadows csm|rt";
    if ((signal == CAPTURE_SIGNAL_SHADOW_POSITION || signal == CAPTURE_SIGNAL_SHADOW_NORMAL) && !lighting)
        return "Receiver guide capture requires a lighting producer";
    const u64 runFrames = u64(o.warmup) + o.frames;
    if ((!o.exportReference.empty() && o.exportReferenceFrame >= runFrames) ||
        (!o.captureLinear.empty() && o.captureLinearFrame >= runFrames))
        return "Capture/export frame is outside the requested run";
    if (!o.exportReference.empty() && !o.benchmark()) return "Reference export requires --frames";

    if (lighting && o.debugRtDeform) return "F9 diagnostic deformation does not publish raster bounds for lighting";
    if (o.debugLightingCorrupt == 7 && !localLights) return "Finite-overflow control requires --lighting";
    if (o.debugLightingCorrupt == SHADOW_CORRUPT_CASTER && !csm)
        return "Caster negative control requires --shadows csm";
    if ((o.debugLightingCorrupt == 5 || o.debugLightingCorrupt == 6) && o.directLighting != DirectLightingMode::ReSTIR)
        return "PDF/light negative controls require --lighting restir";
    if (o.contactShadows && !shadows) return "Contact shadows require an enabled shadow signal";
    const auto outside = [](u32 value, u32 min, u32 max) { return value < min || value > max; };
    if (outside(o.shadowMapResolution, 128, 8192) || !std::has_single_bit(o.shadowMapResolution) ||
        outside(o.lightingCandidates, 1, 8) || o.lightingSpatialSamples > 4 || outside(o.giRays, 8, 512))
        return "Lighting preset exceeds bounded map/candidate/spatial/ray limits";
    if (gi && !localLights) return "GI requires --lighting clustered, brute or restir for emissive direct transport";
    if (o.gi == GiMode::ReSTIR && (o.forceApple9 || o.reducedLighting))
        return "ReSTIR GI requires the full T2 preset; select DDGI on the reduced path";
    if (o.debugLightingCorrupt && !(lighting && o.debugLighting))
        return "Lighting corruption requires an enabled lighting path and --debug-lighting N";
    if (o.debugLighting && !lighting) return "--debug-lighting requires F10-F12 lighting";
    if (o.debugTransmissionBothBranches &&
        !(o.debugLighting && o.reflections == ReflectionMode::RT && scenario.family == ScenarioFamily::Transmission))
        return "--debug-transmission-both-branches requires --debug-lighting, --reflections rt and a transmission "
               "--material-scenario";
    if ((o.debugLobeGuideCorrupt || o.debugLobeGuideNoRog || o.debugLobeGuideDelay || !o.debugLobeGuideDump.empty()) &&
        !o.debugLobeGuide)
        return "--debug-lobe-guide-corrupt / --debug-lobe-guide-no-rog / --debug-lobe-guide-delay / "
               "--debug-lobe-guide-dump require --debug-lobe-guide N";
    // Its passes are lighting: the visibility and mesh paths are on.
    if (o.debugLobeGuide && !needsDirectLightingPasses(o))
        return "--debug-lobe-guide requires --render-path visibility, --geometry-path mesh and a lighting path with "
               "direct-lighting passes (--lighting not legacy, or GI, reflections, AO, denoise or fog)";

    if (!o.rtEnabled &&
        (firstNeeding(given, Needs::RayTracing) || o.rtProxyManifest || o.debugView == MeshletDebugView::RT))
        return "RT settings / --debug-view rt require --rt on";
    if (!o.rtProxyManifestPath.empty() && !o.rtProxyManifest) return "--rt-proxy-manifest requires --rt-proxy manifest";
    if (o.million.staticTouch && !o.million.staticHierarchy) return "--scene-static-touch needs --scene-static-hierarchy";
    if (o.million.burstMotion && o.million.burst == 0) return "--scene-burst-motion needs --scene-burst N >= 1";
    if (o.million.burstCount > 1 && o.million.burstEvery == 0)
        return "--scene-burst-count > 1 needs --scene-burst-every E >= 1";
    if (o.debugRtProxyTransition != RtProxyTransition::None) {
        if (!o.rtProxyManifest || o.debugRt == 0 || o.switchEvery || o.debugRtDeform ||
            o.debugRtCorrupt != RtCorruption::None)
            return "--debug-rt-proxy-transition requires --rt-proxy manifest and --debug-rt N > 0, without "
                   "switch/deform/corrupt";
        // It happens after eight rendered frames.  An interactive run is long enough.
        if (o.benchmark() && runFrames < 24)
            return "--debug-rt-proxy-transition needs at least 24 total frames including warmup";
    }
    if (o.debugRtDeform && !(o.debugRt && o.debugView == MeshletDebugView::RT && !o.rtProxyManifest))
        return "--debug-rt-deform requires --debug-rt N with N > 0, --debug-view rt and --rt-proxy off";
    if (o.debugRtCorrupt != RtCorruption::None && !o.debugRt)
        return "--debug-rt-corrupt requires --debug-rt N with N > 0";
    if (o.rtEnabled && (o.graphScenario || exitsEarly))
        return "--rt on is unavailable with --graph-scenario, --memory-stress or --transient-test";
    const bool mesh = o.geometryPath == GeometryPath::Mesh;
    if (mesh && o.gpuDriven != GpuDrivenMode::On)
        return "--geometry-path mesh needs --gpu-driven on (meshlet candidates come from the GPU instance cull)";
    if (o.forceApple9 && o.hizPath == HiZPath::Sampler)
        return "--hiz-path sampler needs Apple10 sampler min reduction: refused with --force-family apple9";
    if (!mesh && (o.debugMeshlets || o.debugMeshletsCorrupt != MeshletCorruption::None ||
                  (o.debugView != MeshletDebugView::None && o.debugView != MeshletDebugView::RT)))
        return "--debug-meshlets / --debug-meshlets-corrupt / --debug-view need --geometry-path mesh";

    if (std::string broken = brokenTransparencyRule(o, given); !broken.empty()) return broken;

    if (signal >= CAPTURE_SIGNAL_GUIDE_ALBEDO && signal <= CAPTURE_SIGNAL_GUIDE_EMISSION &&
        !needsDirectLightingPasses(o))
        return "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, "
               "--reflections, --ao, --lighting-denoise or --fog)";
    if (!o.exportFog.empty() && !o.fog) return "--export-fog requires --fog on";
    if (!o.exportFog.empty() && !o.benchmark()) return "--export-fog requires --frames";

    if (o.debugGpuSceneCorrupt != SceneCorruption::None && !o.debugGpuScene)
        return "--debug-gpu-scene-corrupt requires --debug-gpu-scene N";
    if (o.debugMeshletsCorrupt != MeshletCorruption::None && !o.debugMeshlets)
        return "--debug-meshlets-corrupt requires --debug-meshlets N";
    if (exitsEarly)
        for (const std::string* const output :
             {&o.reportPath, &o.reportFramesPath, &o.frameTracePath, &o.capturePath, &o.captureSequence,
              &o.captureLinear, &o.captureLinearSequence, &o.exportReference, &o.dumpGraphPath, &o.exportClassManifest,
              &o.harvestPipelinesPath, &o.debugParticlesDump})
            if (!output->empty())
                return "--memory-stress and --transient-test exit before the first frame and cannot write " + *output;
    if (!o.reportFramesPath.empty() && !o.gpuTiming)
        return "--report-frames cannot be combined with --no-gpu-timing: it is the GPU time of every pass";
    return {};
}

} // namespace

std::span<const Option> launchOptionTable() { return kOptions; }

std::string launchOptionsHelp() {
    std::string help = "usage: phosphor [options]   (--help alone prints this)\n";
    for (const Option& option : kOptions) {
        if (option.name == "--post-chain")
            help += "\nF17 options are parsed for testing. The post effects are not wired into the engine yet.\n";
        help += "  ";
        help += option.name;
        if (!option.value.empty()) {
            help += ' ';
            help += option.value;
        }
        help += "\n      ";
        help += option.help;
        help += '\n';
    }
    return help;
}

bool parseLaunchOptions(int argc, const char* const* argv, LaunchOptions& out, std::string& error) {
    out = LaunchOptions{};
    GivenOptions given;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (!arg.starts_with("--")) continue;
        const Option* option = findOption(arg);
        if (!option) {
            error = "unknown option " + std::string(arg);
            return false;
        }
        std::string_view value;
        std::string      refusal(option->refusal);
        Read             read = Read::Ok;
        if (!option->value.empty()) {
            if (i + 1 < argc) value = argv[++i];
            else read = Read::Missing;
        }
        if (read == Read::Ok) read = option->store(out, value, refusal);
        if (read != Read::Ok) {
            error = refusalText(*option, read, value, std::move(refusal));
            return false;
        }
        given.push_back(option);
    }
    std::string broken = applyImplications(out, given);
    if (broken.empty()) broken = brokenRule(out, given);
    if (broken.empty()) return validateF17Options(out, error);
    error = std::move(broken);
    return false;
}

} // namespace phosphor
