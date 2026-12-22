#pragma once

#include "core/oit_order.h"
#include "core/types.h"
#include "renderer/gpu_types.h"

#include <optional>
#include <string>
#include <vector>

namespace phosphor {

// The command-line switches of the app are the members of LaunchOptions; each option is a row of the table in
// launch_options.cpp, which `--help` prints.  Arguments not starting with "--" are ignored: macOS may add its own
// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).

/// F5.3 submission of the scene's draws (--gpu-driven).
enum class GpuDrivenMode : u8 { Off, On };
/// F5 self-check negative controls (--debug-gpu-scene-corrupt).
enum class SceneCorruption : u8 { None, Delta, Plane, Command, Touch, Extension };

/// F6 geometry submission and meshlet culling.
enum class GeometryPath : u8 { Indexed, Mesh };
enum class MeshletCull : u8 { Off, Frustum, TwoPhase };
enum class HiZPath : u8 { Auto, Compute, Sampler };
enum class MeshletCorruption : u8 { None, Id, Depth, Count, TCount, OCount }; // TCount (F16 ticket 03): the transparent list capacity forced to 0
// OCount (F16 closure, OIT5 review R1): the transparent order ICB executes at most one command on a forced-overflow frame (the detection
// control, guard = detection: GPUTransparentCounters::orderShortfall > 0 on every frame, no transparent instance drawn, the self-check fails)
enum class MeshletDebugView : u8 { None, Meshlets, Cull, HiZ, RT };

/// F16 (ticket 03): requested transport of transmissive materials (--transmission) and the OIT debug view (--oit-debug).
enum class TransmissionTransport : u8 { Auto, Rt, Probes, Raster };
enum class OitDebug : u8 { Off, Rows, Overflow };
[[nodiscard]] const char* transmissionTransportName(TransmissionTransport transport);
[[nodiscard]] const char* geometryPathName(GeometryPath path);
[[nodiscard]] const char* meshletCullName(MeshletCull cull);
[[nodiscard]] const char* hizPathName(HiZPath path);
[[nodiscard]] const char* meshletDebugViewName(MeshletDebugView view);

/// F9 ray-tracing diagnostics (available on indexed and mesh paths).
enum class RtCorruption : u8 { None, Transform, Mask, Blas };
enum class RtProbe : u8 { None, Primary, Shadow, AO, Diffuse };
enum class RtProxyTransition : u8 { None, Mask, Emissive, Reassign, FullUpload };
[[nodiscard]] const char* rtCorruptionName(RtCorruption corruption);
[[nodiscard]] const char* rtProbeName(RtProbe probe);
[[nodiscard]] const char* rtProxyTransitionName(RtProxyTransition transition);

// F10-F12 experimental lighting paths. Defaults preserve the F9 baseline.
enum class ShadowMode : u8 { Off, CSM, RT };
enum class DirectLightingMode : u8 { Legacy, BruteForce, Clustered, ReSTIR };
enum class GiMode : u8 { Off, DDGI, Cache, ReSTIR };
enum class ReflectionMode : u8 { Off, SSR, RT, Probes };
enum class AoMode : u8 { Off, GTAO, RTAO };
enum class LightingDenoiseMode : u8 { Off, Custom, MetalFX };
[[nodiscard]] const char* shadowModeName(ShadowMode);
[[nodiscard]] const char* directLightingModeName(DirectLightingMode);
[[nodiscard]] const char* giModeName(GiMode);

/// OPT-1 graph compilation modes (--graph-opt).
enum class GraphOptMode : u8 { Off, Greedy, Plan };
[[nodiscard]] const char* graphOptModeName(GraphOptMode mode);

/// F4.7 debug overlays.
enum class OverlayMode : u8 { None, Overdraw, LightCount, TileCost, Timings };
[[nodiscard]] const char* overlayName(OverlayMode mode);

struct LaunchOptions {
    std::optional<int> bench;  // 0-based TestBenchType index
    u32         frames = 0;    // 0 = interactive
    u32         warmup = 120;
    bool        vsync  = true;
    bool        ui     = true;
    bool        fixedTimestep = false;
    u32         switchEvery   = 0; // 0 = never
    std::vector<u32> switchSequence; // --switch-sequence: 0-based benches --switch-every visits in order (cyclic); empty = the next bench
    u32         resizeEvery   = 0; // 0 = never
    bool        simulatePressure = false;
    u32         memoryStress  = 0; // cycles; 0 = off
    bool        transientTest = false;
    bool        debugGraphTransients = false; // F2.2 aliasing self-test on the GPU
    bool        injectInput   = false; // test: synthetic keys/mouse every frame
    std::string capturePath;
    std::string reportPath;
    std::string reportFramesPath; // F14.2: --report-frames, per-frame GPU pass timeline (CSV)
    std::string dumpGraphPath;
    bool        debugSplitEncoding = false;
    bool        debugAsyncCompute  = false;
    // F3: pipelines.
    std::string pipelineArchivePath;          // empty: default location
    bool        noPipelineArchive  = false;
    bool        debugShaderLog     = false; // F16-B0: --debug-shader-log (implies noPipelineArchive)
    std::string harvestPipelinesPath;
    bool        pipelineSync       = false;
    bool        compileQosInteractive = false; // --compile-qos interactive
    u32         pipelineSalt       = 0;        // 0 = no salt
    std::string frameTracePath;
    bool        debugCompileStorm  = false;
    bool        debugPipelineFallback = false;
    bool        debugMaterialModuleFast = false; // --debug-material-module fast
    bool        debugMaterialModuleAll  = false; // --debug-material-module exact-all
    u32         debugPipelineXpcFail  = 0;    // --debug-pipeline-xpc-fail N (0 = off)
    u32         debugPipelineDelay    = 0;    // --debug-pipeline-delay N (0 = off; F16 R7)
    bool        debugPipelineDelayUnion = false; // --debug-pipeline-delay-scope union (F16.46 WP UNION, TEST; default blend)
    u32         debugBlendGateLag     = 0;    // --debug-blend-gate-lag N (0 = off; F16 R7 residual review 1)
    bool        debugRouteDepthUnheld = false; // --debug-route-depth-unheld (F16 R7, TEST: R20's routed-volume deferral)
    bool        debugFlexiblePipelines = false;
    u32         debugMode      = 0;
    std::optional<u32> forceVariant;
    std::string shaderDir;                     // hot reload (Debug)
    std::string debugHotReloadPath;
    // F4: observability.
    bool        gpuTiming        = true;
    bool        gpuTimingUnfused = false;
    bool        gpuTimingSerial  = false;
    u32         debugGpuCost     = 0;      // 0 = no known-cost pass
    bool        gpuCapture       = false;  // capture layer inserted
    std::optional<u32> gpuCaptureFrame;
    float       gpuCaptureOverMs = 0.0f;   // 0 = off
    std::string gpuCaptureDir    = "captures";
    u32         gpuCaptureMax    = 1;
    OverlayMode overlay          = OverlayMode::None;
    // OPT-1: graph scenarios and plans.
    std::optional<u32> graphScenario;
    u32         scenarioWidth    = 2560;
    u32         scenarioHeight   = 1440;
    float       scenarioWork     = 1.0f;
    bool        scenarioWide     = false;
    bool        scenarioAsync    = true;
    u32         scenarioViews    = 1;
    std::vector<std::string> graphRemat;
    u32         graphRematCost   = 16;
    std::vector<std::string> graphOrder;
    bool        graphNoAlias     = false;
    GraphOptMode graphOpt        = GraphOptMode::Off;
    std::string graphPlanPath;               // empty: default location

    /// True when the app runs a fixed number of frames and then exits.
    // F5: GPU scene and GPU-driven submission.
    GpuDrivenMode gpuDriven      = GpuDrivenMode::On; // --gpu-driven off|on
    u32         sceneInstances   = 0;     // --instances N (bench 8; 0 = bench default)
    u32         sceneMeshes      = 0;     // --scene-meshes K (bench 8; 0 = bench default)
    float       dynamicCpuPercent = -1.0f; // --dynamic-cpu PCT (bench 8; < 0 = bench default)
    u32         churn            = 0;     // --churn N spawn + despawn per frame (bench 8)
    u32         sceneBlendEvery  = 0;     // --scene-blend N: every N-th library material BLEND (bench 8; 0 = none)
    u32         sceneBurst       = 0;     // --scene-burst N: extra leaf instances created once (bench 8; 0 = none)
    u32         sceneBurstAt     = 0;     // --scene-burst-at F: the bench update of the burst (bench 8)
    u32         sceneBurstCount  = 1;     // --scene-burst-count C (bench 8, OIT5 sixth review)
    u32         sceneBurstEvery  = 0;     // --scene-burst-every E: updates between bursts
    u32         sceneBurstMesh   = ~0u;   // --scene-burst-mesh K (~0u = random meshes)
    u32         sceneBurstMaterial = 0;   // --scene-burst-material: 0 random, 1 own, 2 none
    bool        sceneBurstMotion = false; // --scene-burst-motion (bench 8, OIT5 seventh review)
    bool        sceneStaticHierarchy = false; // --scene-static-hierarchy
    bool        sceneStaticTouch = false;     // --scene-static-touch
    float       cullDistance     = 0.0f;  // --cull-distance D (0 = off)
    float       cullMinPixels    = 0.0f;  // --cull-min-pixels P (0 = off)
    u32         debugGpuScene    = 0;     // --debug-gpu-scene N: exact readback check every N frames (0 = off)
    u32         debugDropDrawable = 0;    // --debug-drop-drawable N: an unacquired iteration before every N-th frame (0 = off)
    SceneCorruption debugGpuSceneCorrupt = SceneCorruption::None; // --debug-gpu-scene-corrupt KIND
    // F6: mesh shaders, meshlet culling, Hi-Z, capabilities.
    GeometryPath geometryPath    = GeometryPath::Indexed;
    MeshletCull  meshletCull     = MeshletCull::TwoPhase;
    HiZPath      hizPath         = HiZPath::Auto;
    bool         forceApple9     = false;
    u32          debugMeshlets   = 0;     // --debug-meshlets N (0 = off)
    MeshletCorruption debugMeshletsCorrupt = MeshletCorruption::None;
    MeshletDebugView debugView   = MeshletDebugView::None;
    u32          debugHiZLevel   = 3;
    bool         meshletSpatial  = false; // --meshlet-builder spatial
    u32          meshletMaxVertices  = 0; // 0 = default (64)
    u32          meshletMaxTriangles = 0; // 0 = default (124)
    // F9: RT infrastructure is opt-in until a lighting consumer needs it.
    bool         rtEnabled = false;           // --rt off|on
    // F15.1 (ticket 17/18): the volumetric-subsurface technique (SubsurfaceMode::RtWalk needs rtEnabled).
    enum class SubsurfaceMode : u8 { Diffusion, RtWalk };
    SubsurfaceMode subsurfaceMode = SubsurfaceMode::Diffusion;
    u32          subsurfaceSamples = 16;       // walks per pixel and frame (accumulated over frames: the product default)
    bool         subsurfaceAccumulate = true;  // --subsurface-accumulate on|off: temporal accumulation + spatial prefilter of the walk signal
    u32          subsurfaceHistory = 64;       // --subsurface-history N: bound of the accumulated history length (frames, <= 255)
    u32          subsurfaceSteps = 512;
    int          subsurfaceWalkShadows = -1;  // -1 = follows --shadows, 0 off, 1 on
    bool         debugSubsurfaceDiDiffuse = false; // --debug-subsurface-di-diffuse keep: negative control, DI keeps its full diffuse on top of the walk
    bool         debugSubsurfaceWalkLights = true; // false = negative control: the walk lights nothing
    u32          rtTlasRebuildEvery = 0;        // 0 = structural changes only; cadence needs engine measurements
    bool         rtProxyManifest = false;      // --rt-proxy off|manifest
    std::string  rtProxyManifestPath;          // empty = scene's default manifest, missing = full geometry
    std::string  terrainTexturesPath;          // F15.4 --terrain-textures DIR (empty = procedural stand-ins)
    std::string  materialOverridesPath;        // F15.1 --material-overrides FILE (empty = none), applied by the scene viewer
    bool         corpusRig = false;            // F15.3 ticket 22 --corpus-rig YAW,PITCH: declared light rig + bounds framing (testbench/corpus_rig.h)
    float        corpusYaw = 0, corpusPitch = 0;
    u32          debugRt = 0;                  // --debug-rt N: readback/check cadence, 0 = off
    bool         debugRtDeform = false;       // diagnostic mesh-0 deformation; raster bounds are unchanged
    RtProxyTransition debugRtProxyTransition = RtProxyTransition::None;
    RtCorruption debugRtCorrupt = RtCorruption::None;
    RtProbe      rtProbe = RtProbe::None;
    // F10-F12: writing presets only; numerical adoption requires tester evidence.
    bool atmosphere=false,fog=false,clouds=false,cloudFullRate=false;
    float atmoDayLength=1200,atmoStartHour=12,planetCameraHeight=-1;
    // F14.1 extreme-parameter validation: scale the default Hillaire medium.
    // Unset (<0 for g/albedo) keeps the defaults; the oracle reads the actual GPU block.
    float atmoScatteringScale=1,atmoOzoneScale=1,atmoMieG=-2,atmoGroundAlbedo=-1;
    // F13.6 declared path regularisation of the reflection light connection,
    // alpha' = max(alpha_secondary, k * alpha_camera). Owner decision D5
    // (2026-11-11): k = 8, the smallest scale whose roughness fixture passes
    // against its independent clip on every seed (k = 4 did not).
    float reflectionRegularizationScale=8;
    u32 specularAtrousIterations=2; // capped by the denoiser's a-trous iterations; 2 measured: -1.5 ms, fixtures unchanged
    // Capped likewise; fewer than the denoiser's disables the batched diffuse
    // final stride. 2 measured: ao-cavity-rtao p95 0.0101 -> 0.0070 (less blur).
    u32 aoAtrousIterations=2;
    // History cap of the soft (specular) signal, reached only in stationary frames.
    u32 specularMaxHistory=128;
    // RT reflection samples per near-specular pixel (roughness below
    // reflectionBoostRoughness) during the first frames of a specular history
    // (single-sample custom path); 1 disables the boost. 8x8 below 0.2 measured:
    // every F13 fixture improves, Sponza GPU p95 unchanged, p99 +0.5 ms.
    u32 reflectionBoostSamples=8,reflectionBoostFrames=8;float reflectionBoostRoughness=0.2f;
    // ssrRoughSteps: budget default measured on Sponza 1080p and the F13
    // fixtures (0 = 64 SSR steps). aoRays 0 = the preset's RTAO rays (4, or 2
    // reduced): owner decision D2 keeps the ray budgets, so the budget closure
    // does not lower them.
    u32 ssrRoughSteps=16,aoRays=0;
    // DDGI irradiance is a deterministic probe interpolation per pixel (no
    // Monte Carlo noise), so the custom denoiser leaves it unfiltered unless
    // --ddgi-denoise on; stochastic GI (cache, ReSTIR) is always denoised.
    bool ddgiDenoise=false;
    u32 timeJumpEveryN=0,debugVolumeCorrupt=0;
    // F14.2/F14.3 validation controls; unset values keep the product defaults.
    // fogDensity/fogHeightFalloff < 0 keep FogSettings; fogFixtureFalloff >= 0
    // selects the analytic height fixture (--fog-height-fixture K).
    float fogDensity=-1,fogHeightFalloff=-1,fogFar=-1,fogFixtureFalloff=-1;
    bool fogHistory=true;u32 fogLocalSamples=0;u32 fogGrid[3]{0,0,0};
    // Camera controls for non-scripted fixtures: climb (m/s) from
    // --planet-camera-height, absolute pitch, yaw rate (deg/s) and aiming at
    // the sun with a pitch offset (deg; the sun lies that far below centre).
    float cameraClimb=0,cameraPitch=-1000,cameraYawRate=0,cameraAimSun=-1000;
    u32 cloudMarchSteps=0; // F14.3 validation control: view-ray steps (0 keeps CloudSettings)
    std::string volumeOracle;bool fogHomogeneous=false,atmoFreezeClock=false;
    // F13.3 spike: run the native SDK on the product inputs in the controlled
    // diagnostic domain (measurement only, never production qualification).
    bool metalfxNativeDiagnostic=false;
    bool debugProbeNoParallax=false; // F13.5 negative control: direction-only probe lookup
    bool legacyEnvironment=false;    // F15.3 (ticket 11): a material scenario shades with the legacy two-colour hemisphere environment instead of its declared constant one (requires --reflections off, --ao off, --lighting-denoise off)
    std::string denoisedFixture,denoisedFixtureOutput;bool denoisedFixturePreExposed=false,denoisedFixtureAutoExposure=false,denoisedFixtureManualExposureControl=false;u32 denoisedFixturePrewarmMs=120000;
    ReflectionMode reflections=ReflectionMode::Off;
    AoMode ao=AoMode::Off;
    LightingDenoiseMode lightingDenoise=LightingDenoiseMode::Off;
    bool lightingDenoiseEnergy=false; // F13.4 experiment: energy-preserving (sender-normalised, symmetric-weight) a-trous; default off = the row-normalised filter
    float aoRadius=1.0f;u32 reflectionSamples=1,debugReflectionCorrupt=0;u32 reflectionBounces=3; // --reflection-bounces 0..3: extra ideal-mirror bounces of a reflection ray through metal-like mirror hits (3 = ticket 22 C22-A1, the default; 0 = the F13 single bounce)
    bool reflectionCaptureProbe=false;
    std::string reflectionProbePath;
    ShadowMode shadows = ShadowMode::Off;
    DirectLightingMode directLighting = DirectLightingMode::Legacy;
    GiMode gi = GiMode::Off;
    bool contactShadows = false, shadowCache = false, reducedLighting = false;
    u32 localLightCount = 1024;
    bool areaLights = false, stationaryLights = false;
    u32 shadowMapResolution = 2048, lightingSeed = 1;
    // F15.1 (ticket 15): --shadow-transmittance-divisor 1|2|4: the CSM transmittance map has (--shadow-map-size / divisor)^2 texels.
    // Default 2 (measured, F15.1 ticket 15: the three @csm gates are identical at 1, 2 and 4; 64.25 / 16.06 / 4.2 MiB per cascade at 2048^2).
    u32 shadowTransmittanceDivisor = 2;
    u32 lightingCandidates = 8, lightingSpatialSamples = 4, giRays = 64;
    u32 debugLighting = 0, debugLightingCorrupt = 0, debugGiCorrupt=0;
    // F15.1 (ticket 06): --debug-lobe-guide N reads back the lobe guide and the DI surfaces every N frames and
    // compares the guide with its CPU reconstruction (LOBE-GUIDE line, exit 1 on FAIL); --debug-lobe-guide-corrupt
    // is its negative control (producers add 0.25 to the ior of extended pixels); --debug-lobe-guide-dump FILE writes
    // the raw guide bytes of the last checked frame.
    u32 debugLobeGuide = 0;
    bool debugLobeGuideCorrupt = false;
    // F15 closure (ticket 06): --debug-lobe-guide-no-rog runs the overflow receivers with the entry point whose guide buffer is NOT a
    // raster order group (negative control of the coplanar-overlap fixture, tools/f15_lobe_guide_coplanar_check.sh).
    bool debugLobeGuideNoRog = false;
    // --debug-lobe-guide-delay: the guide-writing receivers wait a data-dependent bounded time before the write (see DI_LOBE_GUIDE_DELAY).
    bool debugLobeGuideDelay = false;
    bool debugTransmissionBothBranches = false; // --debug-transmission-both-branches (verification only; needs --debug-lighting): both Fresnel branches at the visible glass interface
    std::string debugLobeGuideDump;
    bool debugGiNoVisibility=false; // Physical quality negative; invariant checks stay enabled.
    // F15.1 (ticket 14): --debug-transmittance-dedup on|off.  off removes the per-primitive duplicate filter of the transmittance accumulation
    // (negative control: if hardware invokes the intersection function twice for a triangle the surface factor is applied twice).
    bool debugTransmittanceDedup=true;
    // --debug-transmittance-inject: every transmissive triangle invokes the accumulation twice (a deliberate duplicate: with the filter on the
    // image is unchanged, with --debug-transmittance-dedup off every surface factor is applied twice).
    bool debugTransmittanceInject=false;
    // F15.1 (ticket 15): --debug-transmittance-map on|off (--shadows csm).  off: the receiver ignores the CSM transmittance map, so transmissive
    // casters cast no shadow at all (negative control of the map).
    bool debugTransmittanceMap=true;
    // F15 closure (ticket 15): --debug-receiver-own on|off (--shadows csm).  off: a transmissive RECEIVER keeps its own surface in the transmittance
    // map sum (the behaviour before the fix: a pane behind another pane is attenuated by its own Fresnel pass and tint again); the negative control.
    bool debugReceiverOwn=true;
    // F16.46 (closure attempt 7, WP CSM, D11): --debug-csm-plane on|off (--shadows csm).  off: the CSM taps compare the receiver's depth at its own uv with a
    // quarter-texel slope bias (the F15 rule: a tilted receiver that is also a caster self-shadows in bands along the texel grid); the negative control.
    bool debugCsmPlane=true;
    // F15 closure (ticket 13): --debug-glass-tint entry|camera.  camera: the refraction walk tints only the camera-visible surface (the behaviour before the
    // tint rule; the negative control of the tint fixtures); entry (default): once per closed solid at its entering interface and at every thin-walled surface.
    bool debugGlassTintCameraOnly=false;
    std::string exportReference, captureLinear, captureLinearSequence, lightingScene,reflectionScene,materialScene;
    // F15.3 (ticket 13): --capture-linear-accumulate N averages the last N frames (ending at --capture-linear-frame) of the
    // linear signal on the CPU (test infrastructure for the one-stochastic-sample-per-pixel transport; 0 = the single frame).
    u32 captureLinearAccumulate = 0;
    bool materialMotion = false;  // --material-motion: scripted camera strafe on a material scenario (walk clip)
    bool debugSubsurfaceHistoryNoReject = false; // --debug-subsurface-history reject-never: negative control of the walk accumulation
    bool transmissionMotion = false; // --transmission-motion: scripted camera orbit + moving emissive panel on a transmission fixture (F15.1 ticket 13 clip)
    u32 materialToggleEvery = 0; // --material-toggle-every N: specular grids edit/toggle their extension every N frames
    bool giProbeAnchor=false;
    float giAnchor[3]{},giSpacing=0;
    u32 giGrid[3]{};
    u32 exportReferenceFrame=0, captureLinearFrame=0, captureLinearSignal=0; // 0 HDR, 1 indirect diffuse, 2 direct; tester reserves 3 shadow, 4 world position, 5 world normal; 6 specular, 7 AO, 8 filtered indirect diffuse Lo, 9 filtered AO visibility, 10 filtered specular Lo, 11 composed cloud transmittance, 12 MetalFX reactive mask (R8Unorm, F15.1 ticket 13); F16 ticket 03 (core/capture_signals.h): 13 opaque, 14 opaque-pyramid, 15 opaque-depth (scalar), 16 guide-albedo, 17 guide-normal, 18 guide-material, 19 guide-emission, 20 resolve-normal
    // F7/F8 renderer, temporal reconstruction, capture and bounded diagnostics.
    std::string scenePath;
    bool visibility = false, materialBinning = false; // measured baseline; specialization stays opt-in
    // F15.2 (ticket 21): --resolve-features all serves the visibility resolve of a scene with material features by the
    // all-lobes pipeline (the exact-equivalence reference of the class pipelines; union = the default, the scene's union);
    // --debug-class-drop-lobes MASK compiles every class bin pipeline without those lobes (negative control, must differ);
    // --export-class-manifest FILE writes the feature-class manifest of the scene the app loaded (renderer/material_class_manifest.h).
    bool resolveFeaturesAll = false;
    u32 debugClassDropLobes = 0;
    u32 debugClassBudget = 16; // --debug-class-budget N: the class table keeps N classes (1..16), the rest takes the overflow bin
    std::string exportClassManifest;
    bool tileResolve = false;
    bool adaptiveShading = false;
    bool debugAdaptiveNoHistory = false;
    bool post = false, temporalUpscale = false, autoExposure = false, dynamicResolution = false;
    bool isolatedMetalFX = false;
    u32 metalfxResizeSettleFrames = 4; // stable output frames before a new in-process scaler is requested
    u32 debugMetalFXWorkerCrash = 0, debugMetalFXWorkerDelayMs = 0;
    u32 debugFrameDelayMs = 0;
    bool debugVisibility = false, debugMotionCorrupt = false, debugExposureCorrupt = false, debugUpscalerReset = false;
    bool debugGuideCorrupt = false;
    bool debugHistoryCorrupt = false;
    bool debugPostCurves = false, debugPostCurvesCorrupt = false;
    bool debugNeutralMipBias = false;
    bool offscreen = false, temporalScript = false, exposureScript = false;
    std::string captureSequence;
    u32 captureEvery = 1;
    u32 referenceScale = 1;
    u32 settledReference = 1;
    u32 framesInFlight = 3, feedbackDelayMs = 0, feedbackFailFrame = 0, jitterVariant = 0;
    u32 tonemap = 0, temporalViews = 1, resolutionScript = 0, displayOutput = 0;
    float renderScale = 1.0f, drsBudget = 14.0f, sharpening = 0.0f, toneWhite = 4.0f, debugMotionScale = 1.0f;
    u32          resolutionWidth  = 0;    // --resolution WxH (0 = window default)
    u32          resolutionHeight = 0;
    bool         cullingScript    = false;
    u32          historyResetEvery = 0;
    bool         meshletObjectStage = true; // --meshlet-object off: spike S2 mesh-only pipeline
    float        meshletMinPixels   = 0.0f; // --meshlet-min-pixels P (approximate size cull, 0 = off)
    bool         meshletTriangleCull = false; // --meshlet-triangle-cull on
    bool         specularMs = true; // --specular-ms on|off (F15 closure, ADR-0007: default on)
    bool         thinGiBack = true; // --thin-gi-back on|off (F15.1 ticket 19)

    // F16 options (ticket 03) begin
    bool                  transparency = true;                          // --transparency on|off
    TransmissionTransport transmission = TransmissionTransport::Auto;   // --transmission rt|probes|raster|auto
    bool                  particles = true;                             // --particles on|off
    u32                   particleCapacity = PARTICLE_CAPACITY_DEFAULT; // --particle-capacity N, 1 ... PARTICLE_CAPACITY_MAX
    bool                  particleCapacityGiven = false;                // set by the parser: refused with --particles off
    bool                  particleSort = true;                          // --particle-sort on|off
    bool                  particleSortGiven = false;                    // set by the parser: refused with --particles off
    bool                  decals = true;                                // --decals on|off
    OitDebug              oitDebug = OitDebug::Off;                     // --oit-debug rows|overflow
    OitOrder              debugOitOrder;                                // --debug-oit-order forward|reversed|shuffle:N
    u32                   debugOitSkew = 0;                             // --debug-oit-skew N, 1 ... 100000 (0 = off)
    bool                  debugOitBurst = false;                        // --debug-oit-burst
    u32                   debugImageblock = 0;                          // --debug-imageblock N bytes, 4 ... 128, multiple of 4 (0 = off)
    std::string           exportFog;                                    // --export-fog DIR
    u32                   debugTransparencyCorrupt = TRANSPARENCY_CORRUPT_NONE; // --debug-transparency-corrupt (02's TRANSPARENCY_CORRUPT_*)
    bool                  debugTransparencyIndexed = false;             // --debug-transparency-indexed
    u32                   debugParticles = 0;                           // --debug-particles N frames
    u32                   debugParticlesCorrupt = PARTICLE_CORRUPT_NONE; // --debug-particles-corrupt (02's PARTICLE_CORRUPT_*)
    std::string           debugParticlesDump;                           // --debug-particles-dump DIR
    u32                   debugDecals = 0;                              // --debug-decals N frames
    u32                   debugDecalsCorrupt = 0;                       // --debug-decals-corrupt (DECAL_CORRUPT_*, launch_options_f16.h)
    bool                  debugOpaquePyramid = false;                   // --debug-opaque-pyramid
    u32                   debugOpaquePyramidCorrupt = OPAQUE_PYRAMID_CORRUPT_NONE; // --debug-opaque-pyramid-corrupt box (02)
    u32                   debugOpaqueDepth = 0;                         // --debug-opaque-depth N frames
    u32                   debugOpaqueDepthCorrupt = 0;                  // --debug-opaque-depth-corrupt (OPAQUE_DEPTH_CORRUPT_*, launch_options_f16.h)
    u32                   captureLinearLevel = 0;                       // --capture-linear-level N (with --capture-linear-signal opaque-pyramid)
    bool                  debugTransmissionRoute = true;                // --debug-transmission-route on|off
    // F16 options (ticket 03) end

    [[nodiscard]] bool benchmark() const { return frames > 0; }
};

/// Parse argv into `out`.  Returns false and sets `error` on malformed input.
/// `benchCount` bounds the accepted --bench values.
bool parseLaunchOptions(int argc, const char* const* argv, int benchCount,
                        LaunchOptions& out, std::string& error);

/// Every option with its value and description, as `--help` prints it.
[[nodiscard]] std::string launchOptionsHelp();

/// F16 (ticket 03, consumed by 24): `--transmission auto` is the RT transport with RT active and the probe transport otherwise;
/// an explicit request stands.  `rtActive` is whether the acceleration structures serve this frame, not the `--rt` option.
[[nodiscard]] inline TransmissionTransport effectiveTransmission(TransmissionTransport requested, bool rtActive) {
    if (requested != TransmissionTransport::Auto) return requested;
    return rtActive ? TransmissionTransport::Rt : TransmissionTransport::Probes;
}

/// F13.1: whether a reflection path can see emissive geometry (RT rays or
/// their SSR fallback, SSR, a captured probe). Then primary DI keeps only the
/// roughness band of an emitter's specular lobe and reflections own the rest.
inline bool reflectionPathsSeeEmitters(const LaunchOptions& o) {
    return o.reflections == ReflectionMode::RT || o.reflections == ReflectionMode::SSR ||
           (o.reflections == ReflectionMode::Probes && o.reflectionCaptureProbe);
}

/// Whether the direct-lighting passes exist, and with them their guides.
[[nodiscard]] inline bool needsDirectLightingPasses(const LaunchOptions& o) {
    return o.directLighting != DirectLightingMode::Legacy || o.gi != GiMode::Off || o.reflections != ReflectionMode::Off ||
           o.ao != AoMode::Off || o.lightingDenoise != LightingDenoiseMode::Off || o.fog;
}

/// F16.43 decision C (G43b): the lighting configuration whose opaque alpha tests sample with the explicit derivative footprint
/// (MeshRenderer::Options::lightingReceivers: visibility_alpha_lit_*): any lighting receiver (shadows, non-legacy direct lighting, GI,
/// reflections, AO, the lighting denoiser, atmosphere, fog or clouds).  Under legacy lighting the opaque alpha test keeps the implicit
/// LOD with bias(mipBias) (the F7/F8 forward-reference contract).  The transparency word's TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT is
/// the same predicate.
[[nodiscard]] inline bool opaqueLightingReceivers(const LaunchOptions& o) {
    return needsDirectLightingPasses(o) || o.shadows != ShadowMode::Off || o.atmosphere || o.clouds;
}

/// Whether the F13 custom denoiser filters the GI signal (see ddgiDenoise).
inline bool denoisesGi(const LaunchOptions& o) { return o.gi != GiMode::Off && (o.gi != GiMode::DDGI || o.ddgiDenoise); }

} // namespace phosphor
