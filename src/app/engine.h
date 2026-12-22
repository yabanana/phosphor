#pragma once

#include "core/launch_options.h"
#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "renderer/blend_gate.h"
#include "diagnostics/frame_trace.h"
#include "diagnostics/pass_timings.h"
#include "diagnostics/tracy_gpu.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/gpu_timestamps.h"
#include "imgui/ui_panels.h"
#include "rendergraph/optimizer/plan.h"
#include "rendergraph/render_graph.h"
#include "renderer/gpu_types.h"
#include "renderer/history_registry.h"
#include "renderer/overflow_skip.h"
#include "renderer/pending_views.h"
#include "renderer/gi_lighting_epoch.h"
#include "renderer/scene_extract.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <vector>

struct SDL_Window;

namespace phosphor {

class Camera;
class ECS;
class FrameCapture;
class FrameStats;
class GpuCapture;
class GpuScene;
class KnownCostPass;
class ImageblockProbePass;
class TransparencyPasses;
class OpaqueDepthCopy;
class OpaquePyramid;
class ParticlePasses;
class DecalPasses;
class ScenarioPasses;
class GraphDebugPasses;
class AsyncComputeProbe;
class DebugOverlays;
class ImGuiRenderer;
class Input;
class MetalContext;
class MetalGraphExecutor;
class MemoryPressureMonitor;
class MetalTextureManager;
class PipelineCache;
class ShaderReloader;
class SceneRenderer;
class VisibilityRenderer;
class PostProcessor;
class MeshRenderer;
class SceneStore;
class GpuSceneChecker;
class Timer;
class AccelerationStructures;
class RtChecker;
class RtProxyTransitionCheck;
class RtVisibilityChecker;
class ShadowPasses;
class DirectLightingPasses;
class GiPasses;
class ReferenceSnapshot;
class LinearCapture;
class ReflectionPasses;
class MetalfxDenoise;
class MetalfxDenoiseFixture;
class AtmospherePasses;
struct MeshletCheckResult; // F16 ticket 13a: checkF16OverflowSkip

// ---------------------------------------------------------------------------
// Engine -- composition root for the macOS app.
// Owns the SDL window, the Metal 4 backend, the scene and the test benches.
// ---------------------------------------------------------------------------

class Engine {
public:
    Engine(int argc, char* argv[]);
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// F16 closure (OIT5, eighth review): "Scene sync: whole scene mirror uploaded ..." lines logged before only powers of two are
    /// (logOccurrence); the battery steps count up to 18 of them (OIT5.l).
    static constexpr u64 kReacquireFullLogs = 32;

    void run();

    /// Process exit code: non-zero when a self-test (--memory-stress) failed.
    [[nodiscard]] int exitCode() const { return exitCode_; }

private:
    void processEvents();
    void injectSyntheticInput();
    void handleShortcuts();
    void switchTestBench(TestBenchType type);
    /// The render scale of the frame numbered `presented`: the post path's render scale, the dynamic scale or an entry of the resolution
    /// script; the reference scale overrides them all and a path without post renders at 1.0.  The one rule behind frame()'s internal extent
    /// and the capture reservation at scene load.  The dynamic scale starts at the render scale (dynamicScale_, set with the post path).
    [[nodiscard]] float renderScaleAt(u32 presented) const;
    void aimCamera(const CameraSetup& setup);
    void logMemory() const;
    void fillMemoryInfo();
    void handleMemoryPressure();
    // F16 section: oit begin
    /// F16 ticket 07: --debug-imageblock N. After the start-up pipeline wait: the CPU compile of the probe declaration, then the probe's
    /// pipeline requests.
    void initF16Oit();
    /// Adds the probe passes to the frame graph when both pipelines are final (R20); called from declareFrameGraph.
    void addF16OitPasses(u32 width, u32 height);
    /// After waitIdle(): prints `IMAGEBLOCK probe | PASS|FAIL`; false = FAIL (exit 1).
    [[nodiscard]] bool finishF16Oit();
    /// F16.46 (WP EXCL review): after the bench's update: a flip that ActivationToggleWaitBound released (`waited` > 0) prints
    /// `ACTIVATION RIG TIMEOUT key=<scenario> held=<waited> frame=<F>` and sets the exit code 1.
    void noteF16ToggleTimeout(u32 waited);
    /// F16.46: at the end of the run: a flip still due prints the same line with `(the run ended)`; false = exit 1.
    [[nodiscard]] bool finishF16ActivationToggle();
    /// F16 ticket 06: once per loaded scene, after the store's load sync: warns when blended materials will be drawn opaque.
    void warnF16OpaqueBlend();
    /// F16 ticket 08: after the scene load (mesh path loaded): requests the transparent candidate kernels and waits for them when the scene declares a blended material.
    void loadF16TransparentList();
    /// F16 ticket 08: per frame before MeshRenderer::prepareFrame: requests the kernels for a late blended material; returns whether the transparent list runs (staging, Q20).
    [[nodiscard]] bool prepareF16TransparentList();
    /// F16 ticket 09a: per frame before the graph key: requests the pipelines of a declared scene and updates the Transparency module's presence and parameters.
    /// F16.43: `mipBias` is the frame's GPUTemporalParams::mipBias (the value prepareF16Decals takes), the lit fragments' derivative footprint.
    void prepareF16Transparency(u32 renderWidth, u32 renderHeight, float mipBias);
    /// F16 ticket 09a: from declareFrameGraph, after the particle passes: adds the Transparency passes while present and replaces the visibility colour.
    void addF16TransparencyPasses();
    /// F16 ticket 09a: when the report is filled: the Transparency module's pass_present, deferred_frames_total, rows and tile size.
    void fillF16OitReport(BenchReport& report) const;
    /// F16 ticket 13a: after the scene load: requests and waits for the skip twins of the three opaque overflow passes when the scene declares a blended material.
    void loadF16OverflowSkip();
    /// F16 ticket 13a: per frame after MeshRenderer::prepareFrame, before the three owners prepare: arms them and tells them whether the skip runs.
    void prepareF16OverflowSkip();
    /// F16 ticket 13a: adds the "overflow skip: not served" reason to the meshlet check of a frame whose skip ran and whose twin a pass did not serve.
    [[nodiscard]] MeshletCheckResult checkF16OverflowSkip(MeshletCheckResult r) const;
    /// F16 ticket 10: every frame before the graph executes: the Transparency module zeroes and binds the frame slot's
    /// counters while the pass is present.
    void bindF16Transparency(u32 slot);
    /// F16 ticket 10: when a frame slot's frame has completed (onSceneCounters): that frame's covered / overflow pixel
    /// counts.
    void consumeF16Transparency(u32 slot);
    /// F16 ticket 22: the BLEND gate of this frame's sync (renderer/blend_gate.h): closed without the module, open under blend-gate-off,
    /// otherwise transparencyReady over the gate bits (renderer/transparent_list.h transparentGateBits).
    [[nodiscard]] bool f16BlendGateOpen() const;
    /// The readiness both gates wait for, composed by composeRoutedGate over the owners' answers: the one list of the pipelines a held
    /// BLEND edit needs.  The caller sets the bits, the unions and blendForms (the routed half also unionCover); the members common to both gates are set here.
    [[nodiscard]] RoutedGateComposition composeBlendGate(RoutedGateInputs in) const;
    /// F16 R7 residual review 4: the pipeline feature union f16BlendGateOpen found the forms final for (SceneStore::setBlendGate's
    /// coveredUnion): transparentTargetUnion, ~0u under blend-gate-off or without the module.
    [[nodiscard]] u32 f16BlendGateUnion() const;
    /// F16 R7 (third closing review, item 4; residual review: generalised): the routed half of this sync's gate
    /// (SceneStore::setRoutedBlendGate): open once the routed gate value's and TRANSPARENCY_BLEND's union-independent forms are final and
    /// their lit pairs are final for the target union (pipelineFeatureUnion | heldFeatureUnion, then covered) or else for the current
    /// union (covered: the routed records already drawn); coveredDepthCopy = the opaque depth copy is final.
    struct F16RoutedGate {
        bool open = true;
        u32  coveredUnion = ~0u;
        bool coveredDepthCopy = true;
    };
    [[nodiscard]] F16RoutedGate f16RoutedBlendGate() const;
    /// F16.46 (WP UNION): requests (never serves, never waits for) every union-keyed pipeline the owners serve for the pipeline union
    /// `target` -- the forward pipeline, visibility resolve and overflow fallback, the alpha raster twin, DI guide producers and lobe kernels, reflection and
    /// specular denoiser lobe kernels, shadow receiver variant and full-payload kernels; the owners' target bases join their overflow-skip
    /// later bases -- and returns whether each is ready (final, failed or usable under --debug-flexible-pipelines).  Review round 2 (D2):
    /// `transmissionWaiting` collects the transmission-dependent kernels found not ready (union_owners::WAIT_*).
    bool f16UnionOwnersReady(u32 target, u32* transmissionWaiting = nullptr);
    /// F16.46 (WP UNION): the owners' term of both halves of this sync's gate (renderer/blend_gate.h unionOwnersCover): true when the held
    /// deltas leave the pipeline union unchanged, else once f16UnionOwnersReady(target) holds (true under union-unwaited, the control).
    bool f16UnionCover();
    /// F16.46 (WP UNION): after the sync, the requests of f16UnionOwnersReady for a held delta that moves the union (none under the
    /// control), before the owners' overflow-skip twin prewarm, so the compiles start on the frame that holds it.
    void prewarmF16UnionOwners();
    /// F16 ticket 22: right before the per-frame SceneStore::sync: lists the previous frame if marked, sets the gate, remembers the
    /// held count.
    void beginF16BlendSync();
    /// F16 ticket 22: first statement of prepareF16Transparency (module present): a held frame (deferred_draws, FrameHeldBlend), an apply.
    void noteF16BlendSync();
    /// F16 ticket 22c: Engine::frame returns after the sync without its drawable (prepareF16Transparency does not run): counts that
    /// sync's apply; the iteration produces no frame, so it is neither a held frame nor marked.
    void noteF16UnacquiredSync();
    /// F16 closure (OIT5, third review item 1): --debug-drop-drawable N: true for one loop iteration before every N-th produced frame
    /// (that iteration's beginFrame is treated as unacquired, as with a hidden or occluded window).
    bool debugDropDrawable();
    /// F16 ticket 22: after the lane's run-time requests: when they allocated since `before`, the frame is marked (its whole-frame
    /// allocations are listed); `structureChange` also counts a measured structure change.
    void noteF16ActivationAllocations(u64 before, bool structureChange);
    /// F16 ticket 22: last statement of prepareF16Transparency: the apply frame's switch record and the per-frame gate counters.
    void noteF16TransparencyFrame();
    /// F16 ticket 22: marks the frame being produced: flushF16ActivationFrame lists its whole-frame GPU allocations.
    void markF16ActivationFrame();
    /// F16 ticket 22: prints the TRANSPARENCY-ACTIVATION line of a marked frame (allocations since its beginF16BlendSync, when
    /// non-zero), counts them, and starts the next frame's window.
    void flushF16ActivationFrame();
    // F16 section: oit end
    // F16 section: particles begin
    /// F16 ticket 31a: constructs the particle module (no allocation, no pipeline request) when `--particles on`, `--transparency on` and the
    /// visibility path exist; after PipelineCache::startupDone().
    void initF16Particles();
    /// Scene load (GPU idle): the table and clocks restart, the module activates when the scene holds an emitter.
    void loadF16Particles();
    /// The number of particle steps executed so far (ticket 30 rule 6), handed to the bench before its update.
    [[nodiscard]] u64 f16ParticleStep() const;
    /// After the scene sync, before ECS::endFrame(): activation on the first emitter, the emitter table, the step clock; a lost step exits 1.
    void syncF16Particles(float dt);
    /// After context_->beginFrame(): the slot's counters header, the emitter table and the step constants (only while the pass is present).
    void prepareF16Particles(u32 slot, u64 frameIndex);
    /// F16 ticket 32: hands the frame's FrameConstants::view and the camera near plane to the particle module (the order's view source).
    void setF16ParticleView(const FrameConstants& constants);
    /// F16 ticket 35a: before prepareF16Particles, the frame's lights, the declared environment and the scene's slot capacity (the lighting
    /// words of the step constants while a lit emitter exists).
    void prepareF16ParticleLighting(const GiEnvironment& environment);
    /// F16 ticket 35b: this frame's sync found an EMITTER_FLAG_LIT emitter (ParticlePasses::litScene()): engine.cpp evaluates the declared
    /// environment for prepareF16ParticleLighting only then.
    [[nodiscard]] bool f16ParticleLightingWanted() const;
    /// Binds the physical buffers of the "Particle step" pass (only while present).
    void bindF16Particles();
    /// F16 ticket 34: before the overlays' prepareFrame, hands the module the matrix the opaque depth was rendered with (jittered), the active
    /// region and whether the guide normal exists.
    void prepareF16ParticleCollision(const FrameConstants& constants, u32 renderWidth, u32 renderHeight);
    /// Adds the "Particle step" pass to the frame graph while present (R20); called from declareFrameGraph.
    void addF16ParticlePasses();
    /// The counters of the slot's previous frame; a step the GPU did not write exits 1.
    void consumeF16Particles(u32 slot);
    /// F16 ticket 31b: on a `--debug-particles N` check frame (after the frame's submit): the readback check against the CPU twin, the
    /// `PARTICLES frame F step S | ...` line and the dump.  False on a FAIL or a dump write error (exit 1).
    [[nodiscard]] bool checkF16Particles();
    /// F16 ticket 31b: the `PARTICLES checks N | failures M | PASS|FAIL` line of a run with checks.
    void printF16ParticleSummary() const;
    /// The six run totals of the particles report object.
    void fillF16ParticleReport(ParticlesReport& report) const;
    // F16 section: particles end
    // F16 section: decals begin
    /// F16 ticket 37: constructs the decal module (no allocation, no pipeline request) on the visibility path with `--decals on` and without
    /// `--tile-resolve` / `--adaptive-shading`; after PipelineCache::startupDone().
    void initF16Decals();
    /// Scene load (GPU idle): the decal table is rebuilt, the module activates when it has a row.
    void loadF16Decals();
    /// After the scene sync: the decal table; activates at the first row (a counted structure change).
    void syncF16Decals();
    /// After context_->beginFrame(), before SceneRenderer::prepareFrame: presence, the rows and the frame block; sets constants.decalFrame.
    void prepareF16Decals(FrameConstants& constants, u32 slot, u32 renderWidth, u32 renderHeight, float mipBias);
    /// Binds the physical buffers of the "Decal tile mask" pass (only while present).
    void bindF16Decals();
    /// Adds the "Decal tile mask" pass (and the snapshot with --debug-decals) to the frame graph while present (R20); called from declareFrameGraph.
    void addF16DecalPasses();
    /// The counter of the slot's previous frame (tiles_touched_last).
    void consumeF16Decals(u32 slot);
    /// `--debug-decals N`: the three tests on a check frame, one DECALS line; false on a FAIL.
    [[nodiscard]] bool checkF16Decals(u32 slot);
    /// The seven run totals of the decals report object.
    void fillF16DecalReport(DecalsReport& report) const;
    // F16 section: decals end
    /// Simulate and render one frame; false if nothing was presented.
    bool frame(float dt);
    /// Describe the frame as a render graph and compile it; only when the
    /// graph key changes (resize, UI or capture toggled).
    void buildFrameGraph(u32 width, u32 height);
    /// Declare every pass of the frame graph (reset first); no compilation.
    void declareFrameGraph(u32 width, u32 height);
    void drawUi();
    void recordBenchmarkFrame(float dt, float cpuMs, float waitMs);
    /// Hand a hot-reloaded shader library to the pipeline cache (frame start).
    void pollShaderReload();
    /// --debug-hot-reload: exact check of the captured frame; true on PASS.
    [[nodiscard]] bool checkHotReloadCapture() const;
    /// Benchmark frames are being measured (after the warm-up).
    [[nodiscard]] bool measuring() const;
    /// Path of the pipeline archive to load ("" = none), from the options.
    [[nodiscard]] std::string pipelineArchivePath() const;
    void finishBenchmark();
    /// F4.1: consume the GPU times of a completed frame (panel window,
    /// benchmark measurement, Tracy GPU zones, capture threshold).
    void onFrameTimes(const GpuTimestamps::Resolved& r);
    /// F5: the GPU scene counters of the frame that last used `slot` (it is
    /// complete): report samples and the panel.
    void onSceneCounters(u32 slot);
    /// GPU must be idle; preserve pending counters/times before resource reset.
    void drainFrameReadbacks();
    /// F5: --debug-gpu-scene: wait for the frame, read the scene back and
    /// compare it with the CPU mirror and references; false on FAIL.
    bool checkGpuScene(u32 slot);
    bool checkRayTracing(u32 slot);
    /// OPT-0.4 work of the forward pass for the report (F5: from the scene store).
    [[nodiscard]] ForwardWork sceneForwardWork(u32 width, u32 height) const;

    // The first member, so it goes last: the context uses the view's layer.  Also releases a start the constructor refuses.
    struct Host {
        SDL_Window* window    = nullptr;
        void*       metalView = nullptr; // SDL_MetalView
        ~Host();
    } host_;

    std::unique_ptr<MetalContext>        context_;
    std::unique_ptr<PipelineCache>       pipelines_; // F3: every pipeline of the engine
    std::unique_ptr<ShaderReloader>      reloader_;  // F3.6 hot reload (Debug)
    std::unique_ptr<SceneRenderer>       renderer_;
    std::unique_ptr<MeshRenderer>        mesh_;      // F6 --geometry-path mesh
    std::unique_ptr<AccelerationStructures> rt_;
    std::unique_ptr<RtChecker> rtChecker_;
    std::unique_ptr<RtProxyTransitionCheck> rtProxyTransition_;
    std::unique_ptr<RtVisibilityChecker> rtVisibility_;
    u64 rtCheckerGeometry_ = ~u64{0};
    u32 rtChecks_ = 0, rtFailures_ = 0;
    u64 rtCheckedRays_ = 0, rtAmbiguous_ = 0, rtUnsupported_ = 0, rtEdgeExcluded_ = 0;
    u64 rtVisibilityCompared_ = 0, rtVisibilityMismatches_ = 0;
    std::vector<GPURtRay> rtCheckRays_;
    std::vector<GPURtHit> rtCheckHits_;
    std::vector<GPUVertex> rtDeformedVertices_;
    std::vector<float> rtTlasTimes_, rtProbeTimes_, rtProbeNs_;
    u64 rtProbeRays_ = 0, rtAlphaTests_ = 0, rtOpaqueAlphaTests_ = 0;
    std::array<GPURtCounters, 3> rtCounterSnapshots_{};
    std::array<u64, 3> rtCounterFrames_{~u64{0}, ~u64{0}, ~u64{0}};
    std::unique_ptr<VisibilityRenderer> visibility_;
    std::unique_ptr<ShadowPasses> shadows_;
    std::unique_ptr<DirectLightingPasses> directLighting_;
    std::unique_ptr<GiPasses> gi_;
    std::unique_ptr<ReflectionPasses> reflections_;
    std::unique_ptr<MetalfxDenoise> denoised_;
    std::unique_ptr<MetalfxDenoiseFixture> denoisedFixture_;
    std::unique_ptr<AtmospherePasses> atmosphere_;
    // F16 section: glass begin
    // Declared after context_ and pipelines_ (an exception later in the constructor destroys it first).
    /// F16 ticket 23b: after the start-up pipeline wait; creates the (empty) depth copy module whenever the visibility path exists.
    void initF16Glass();
    /// Once per frame before the graph key: the consumer mask, the R20 presence and the check frame of the depth copy; ticket 23: the
    /// pyramid's request, presence and level parameters at the logical render size renderWidth x renderHeight.
    void prepareF16Glass(u32 renderWidth, u32 renderHeight);
    /// Adds the glass lane's passes, first in the F16 block of declareFrameGraph; `meshletDepth` is the depth version returned by
    /// MeshRenderer::addRasterPasses (the source of --debug-opaque-depth-corrupt meshlet-depth).  Ticket 23: then the opaque colour
    /// pyramid of the colour at that point (kept in opaqueColour_ for the capture signal opaque).
    void addF16GlassPasses(rg::TextureRef meshletDepth);
    /// The texture of the linear capture selected by --capture-linear-signal (this lane: opaque-depth; 23: opaque = opaqueColour_, opaque-pyramid = the pyramid's mip chain; 38a: guide-albedo / -normal /
    /// -material / -emission through DirectLightingPasses::guideCapture, resolve-normal = the resolve's normal + roughness target);
    /// throws when a capture frame has no producer.  Every other id: the visibility colour.
    [[nodiscard]] rg::TextureRef f16CaptureSource() const;
    /// After checkGpuScene: prints `DEPTHCOPY frame N | ...` on check frames; false = a check failed (exit 1).
    [[nodiscard]] bool checkF16Glass();
    void fillF16GlassReport(BenchReport& report) const;
    std::unique_ptr<OpaqueDepthCopy> depthCopy_; // the opaque depth copy (ticket 23b, single owner, directive A8)
    std::unique_ptr<OpaquePyramid> opaquePyramid_; // the opaque colour pyramid (ticket 23, single owner)
    rg::TextureRef opaqueColour_; // the colour the pyramid reads (capture signal opaque), set by addF16GlassPasses
    // F16 section: glass end
    GiLightingEpoch surfaceLightingEpoch_;
    u64 surfaceGeometryEpoch_=1,surfaceMaterialEpoch_=1,surfaceSignalEpoch_=1;
    struct SurfaceSignal {u64 scene=0,geometry=0,material=0,rtGeometry=0,lighting=0;u32 pipeline=0;bool operator==(const SurfaceSignal&)const=default;};
    SurfaceSignal previousSurfaceSignal_{};
    pipe::PipelineHandle roughnessSplit_;
    NS::SharedPtr<MTL4::ArgumentTable> roughnessTable_;
    rg::TextureRef roughnessRef_;
    std::unique_ptr<ReferenceSnapshot> referenceSnapshot_;
    std::unique_ptr<LinearCapture> linearCapture_;
    u32 lightingChecks_=0,lightingFailures_=0;
    std::unique_ptr<PostProcessor> post_;
    u64 sceneEpoch_ = 0;
    float dynamicScale_ = 1.0f;
    u32 renderBackingWidth_ = 0, renderBackingHeight_ = 0;
    float displayHeadroom_ = 1.0f, displayPotentialHeadroom_ = 1.0f;
    bool displayEDR_ = false;
    std::unique_ptr<MetalTextureManager> textures_;
    std::unique_ptr<ImGuiRenderer>       imguiRenderer_;
    std::unique_ptr<FrameCapture>        capture_;
    std::unique_ptr<GpuTimestamps>       timestamps_;  // F4.1 (null with --no-gpu-timing)
    std::unique_ptr<MetalGraphExecutor>  graphExecutor_;
    std::unique_ptr<GraphDebugPasses>    graphDebug_; // --debug-graph-transients
    std::unique_ptr<AsyncComputeProbe>   asyncProbe_;  // --debug-async-compute
    std::unique_ptr<KnownCostPass>       knownCost_;   // --debug-gpu-cost (F4.1)
    // F16 section: oit members begin
    std::unique_ptr<ImageblockProbePass> imageblockProbe_; // --debug-imageblock (ticket 07); declared after context_ and pipelines_
    std::unique_ptr<TransparencyPasses> transparency_; // F16 ticket 09a; declared after context_ and pipelines_ (destroyed before them)
    BlendGateCounters f16Gate_{};      // F16 ticket 22: the TRANSPARENCY-GATE counters
    u64  f16TransparencyVersion_ = 0;  // F16 ticket 22: TransparencyPasses::version() at the previous frame
    bool f16ToggleThisFrame_ = false;  // rule O7 (WP EXCL): the bench took a toggle event in this frame's simulation
    u64  f16FrameAllocations_ = 0;     // F16 ticket 22: GPU allocations (memory + temporal workers) at this frame's beginF16BlendSync
    u64  f16ActivationFrame_ = 0;      // F16 ticket 22: presentedFrames_ of the marked frame
    u32  f16HeldBefore_ = 0;           // F16 ticket 22: SceneStore::heldBlendMaterialCount() before this frame's sync
    u64  f16AppliedBefore_ = 0;        // F16 R7 residual review 7: SceneStore::heldAppliedCount() before this frame's sync
    // F16 R7 residual review 1: --debug-blend-gate-lag's syncs into the held episode, the syncs it closed the BLEND gate, and the syncs
    // (any run) whose BLEND gate was closed while the routed half was open with a held delta (BLEND-GATE-LAG line).
    u32  f16LagSyncs_ = 0;
    u64  f16LagClosed_ = 0, f16SplitSyncs_ = 0;
    bool f16GateOpen_ = false;         // F16 ticket 22: the gate of this frame's sync
    bool f16UnionCover_ = true;        // F16.46 (WP UNION): the owners' term of this sync's gate (f16UnionCover)
    // F16.46 (WP UNION): syncs whose held deltas moved the pipeline union, and those the owners' term closed the gate (UNION-GATE line).
    u64  f16UnionMoves_ = 0, f16UnionWaits_ = 0;
    u64  f16UnionTransmissionWaits_ = 0; u32 f16UnionTransmissionMask_ = 0; // review round 2 (D2): syncs with one waiting, their union
    bool f16ActivationPending_ = false;  // F16 ticket 22: the frame since the last beginF16BlendSync is marked
    bool f16ActivationMeasured_ = false; // F16 ticket 22: measuring() on the marked frame
    bool f16Activated_ = false;        // F16 ticket 22: a frame of this run was marked (presence changes are listed from then on)
    // F16 section: oit members end
    // F16 section: particles members begin
    std::unique_ptr<ParticlePasses>      particles_;   // F16 ticket 31a; declared after context_ and pipelines_ (destroyed before them)
    // F16 section: particles members end
    // F16 section: decals members begin
    std::unique_ptr<DecalPasses>         decals_;      // F16 ticket 37; declared after context_ and pipelines_ (destroyed before them)
    // F16 section: decals members end
    std::unique_ptr<ScenarioPasses>      scenario_;    // --graph-scenario (OPT-1)
    std::unique_ptr<GpuCapture>          gpuCapture_;  // F4.3 (--gpu-capture*)
    PassTimings                          passTimings_;
    TracyGpuZones                        tracyGpu_;
    // F4.1 benchmark measurement: frame indices [first, last] of the measured
    // frames; their timestamps are resolved METAL_FRAMES_IN_FLIGHT frames later.
    u64                                  measureFirstFrame_ = ~0ull;
    u64                                  measureLastFrame_  = ~0ull;
    bool                                 passMeasureStarted_ = false;
    std::vector<std::string>             passNames_;    // per graph pass (PassTimings::configure)
    std::vector<std::string>             passShaders_;
    std::unique_ptr<DebugOverlays>       overlays_;    // F4.7 heatmaps
    std::unique_ptr<MemoryPressureMonitor> pressure_;

    std::unique_ptr<ECS>        ecs_;
    std::unique_ptr<GpuScene>   gpuScene_;
    std::unique_ptr<SceneStore> store_;       // F5.1 CPU mirror of the GPU scene
    std::vector<GPULight>       lights_;      // extracted every frame (few)
    double                      sceneTime_ = 0.0; // simulated seconds since the bench started (motion)
    std::array<float, SCENE_MOTION_CLASSES * 2> motionSinCos_{};
    GPUCullParams               cullParams_{};
    std::unique_ptr<Camera>     camera_;
    std::unique_ptr<Input>      input_;
    std::unique_ptr<Timer>      timer_;
    std::unique_ptr<FrameStats> frameStats_;

    std::unique_ptr<TestBench> activeBench_;
    TestBenchType              currentBench_ = TestBenchType::TorusDemo;
    std::optional<TestBenchType> pendingBench_;

    LaunchOptions  options_;
    // Benchmark mode (--frames): presented frames so far and measured samples.
    u32                      presentedFrames_ = 0;
    u32                      framesOnBench_   = 0; // for --switch-every
    size_t                   switchSequenceIndex_ = 0; // for --switch-sequence (index of the current bench in the list)
    u32                      droppedBefore_   = ~0u; // --debug-drop-drawable: the produced frame whose drop iteration ran
    u64                      reacquireFulls_  = 0;   // whole-mirror uploads after an unacquired iteration (paced log, exit count)
    u32                      simulatedFrames_ = 0; // for --simulate-pressure
    u32                      ignoredInputEvents_ = 0; // benchmark mode ignores input
    std::vector<FrameSample> samples_;
    u64                      allocationsAtStart_ = 0;
    u64 commandRebuildsAtStart_ = 0;
    pipe::PipelineStats pipelineStatsAtStart_{}; // F15.2: pipeline counters when the measured frames start (report pipelines.measured)
    std::array<OverflowSkipCounters, 3> overflowSkipAtStart_{}; // F16 R7 (closing review): per-owner overflow-skip counters at the same instant
    [[nodiscard]] std::array<OverflowSkipCounters, 3> overflowSkipCounters() const; // visibility, shadows, direct (zero for a missing owner)
    [[nodiscard]] OverflowSkipReport overflowSkipNow() const;
    // F16 R7 (second closing review, item 4): the owners' holds per frame slot, attributed once the slot's meshlet counters are read.
    void encodeF16OverflowSkipHolds(u32 slot);
    void completeF16OverflowSkipHolds(u32 slot, bool overflowDrew);
    OverflowSkipHoldLedger overflowSkipHolds_;
    u64                      heapBlocksAtStart_  = 0;
    u64                      heapBytesAtStart_   = 0;
    // CPU time spent blocked in beginFrame() (slot + drawable waits).
    std::chrono::steady_clock::duration frameWait_{};
    std::chrono::steady_clock::duration fixtureStartupThisFrame_{},fixtureStartupPreviousFrame_{};
    bool fixtureMeasurementStarted_=false;
    // F5 (report schema 5): per measured frame CPU phases and scene samples.
    struct SceneSamples {
        std::vector<float> sim, sceneSync, prepare, ui, graph, submit;            // CPU ms
        std::vector<float> uploadBytes, deltaRecords, cpuCommands;                 // per encoded frame
        std::vector<float> visible, culledFrustum, culledDistance, culledSize, drawCommands; // GPU counters
        u32 structureChanges = 0;
        u32 queueOverflow    = 0;
        u32 unacquiredFrames  = 0; // F16 closure (OIT5, fourth review item 3): measured iterations without a drawable
        u32 forcedFullUploads = 0; // ... and the whole-mirror uploads they forced (not structure changes: fifth review item 3)
        // Sixth review item 5: every frame whose scene upload took the whole-mirror staging route, with its reasons (reserved:
        // never allocates while measuring).
        std::vector<SceneReport::FullUploadFrame> fullUploadFrames;
        void reserve(u32 frames);
    } sceneSamples_;
    F16MemorySamples f16Memory_; // F16 ticket 03 (report schema 13 `memory`): GpuMemory per category over the measured frames
    std::array<u64, 3> slotFrame_{~0ull, ~0ull, ~0ull}; // frame index last submitted per slot
    std::array<bool, 3> slotReflectionRecorded_{}; // producer recorded in this submitted slot
    std::array<bool, 3> slotMeasured_{};                // ... and whether it was a measured frame
    GPUSceneCounters lastCounters_{};
    u32  lastCpuCommands_  = 0;
    std::unique_ptr<GpuSceneChecker> sceneChecker_; // --debug-gpu-scene
    u32  gpuSceneChecks_   = 0;
    u32  gpuSceneFailures_ = 0;
    // Camera metadata accompanies the per-view geometry history registry.
    // The registered matrix is jittered for Hi-Z; MetalFX registers its
    // independent unjittered signal in PostProcessor.
    struct HiZHistory {
        glm::vec3 cameraPosition{0.0f};
        glm::vec3 cameraFront{0.0f,0.0f,-1.0f};
        double sceneTime=0;
    };
    std::array<HiZHistory,HistoryRegistry::MaxViews> histories_{};
    HistoryRegistry hizRegistry_;
    const HistoryRegistry::View &hizHistory() const { return hizRegistry_.get(currentView_); }
    u32 currentView_ = 0;
    PendingViews cameraCut_;
    u32 shaderGeneration_ = ~u32{0};
    HiZHistory &history() { return histories_[currentView_]; }
    const HiZHistory &history() const { return histories_[currentView_]; }
    struct MeshletSamples {
        std::vector<float> candidates, drawnA, frustum, cone, historyRejected, drawnB, occludedB, primitives, emitted, sizeCulled;
        u32 overflowFrames = 0;
        u32 historyResets  = 0;
        void reserve(u32 frames);
    } meshletSamples_;
    GPUMeshletCounters lastMeshletCounters_{};
    u32  meshletChecks_   = 0;
    u32  meshletFailures_ = 0;
    std::unique_ptr<class MeshletChecker> meshletChecker_; // --debug-meshlets
    /// F6.7 --debug-meshlets: read the frame's meshlet data back and check it; false on FAIL.
    bool checkMeshlets(u32 slot);

    // F3 hitch measurement: per-frame records and bench-switch phases.
    FrameTrace                  trace_;
    u32                         frameFlags_ = 0;        // FrameFlags of the frame being produced
    float                       graphCompileMs_ = 0.0f; // F16.46 (6.38c.d1): buildFrameGraph time of the frame being produced
    std::optional<SwitchRecord> pendingSwitch_;         // completed after the switch frame
    u32                         requestsBeforeFrame_ = 0;
    double                      requestMsBeforeFrame_ = 0.0;
    double                      rtCompileMsBeforeFrame_ = 0.0;
    bool                        classManifestExported_ = false; // --export-class-manifest (F15.2): written once, after the first scene sync
    std::chrono::steady_clock::time_point launch_;
    float eventPumpMs_ = 0.0f;
    bool                        firstFrameLogged_ = false;
    bool                        neverArrivesLogged_ = false; // F16.46 (WP UNION) review round 4 (R4-2): once per episode
    float                       startupPipelinesMs_ = 0.0f;
    bool                        hotReloadRequested_ = false; // --debug-hot-reload issued

    // Render graph of the frame (F2), rebuilt only when its key changes.
    struct GraphKey {
        u32  width   = 0;
        u32  height  = 0;
        bool ui      = false;
        bool capture = false;
        bool splitEncoding = false;
        bool asyncCompute  = false;
        OverlayMode overlay = OverlayMode::None;
        GpuDrivenMode gpuDriven = GpuDrivenMode::Off;
        u64  sceneBuffers  = 0; // GpuSceneBuffers::version(): capacities changed
        u64  meshletBuffers = 0; // F6: MeshRenderer::version() (+ debug view)
        u32  debugView      = 0;
        rg::Format outputFormat = rg::Format::BGRA8Srgb;
        u32 backingWidth = 0, backingHeight = 0;
        u64 rtResources = 0;
        bool rtVisibilityReady = false;
        u64 shadowResources=0,directResources=0,giResources=0,referenceResources=0,linearResources=0;
        u32 logicalWidth=0,logicalHeight=0;
        u64 reflectionResources=0,denoiseResources=0,atmosphereResources=0;
        bool reflectionReady=false;
        u64 fixtureResources=0;bool fixtureReady=false;
        u32 subsurface=0; // F15.1 (ticket 17/18): 0 none, 1 diffuse-irradiance target + diffusion pass, 2 target + RT walk pass
        bool imageblockProbe = false; // F16 ticket 07 (R20): both pipelines of the imageblock probe are final
        u64 depthCopyResources = 0; // F16 ticket 23b (R20): OpaqueDepthCopy::version(), flips with the copy's presence and with the check pass
        u64 particleResources = 0; // F16 ticket 31a (R20): ParticlePasses::version()
        u64 decalResources = 0; // F16 ticket 37 (directive R20): DecalPasses::version()
        u64 pyramidResources = 0; // F16 ticket 23 (R20): OpaquePyramid::version(), flips with the pyramid's presence
        u64 transparentList = 0; // F16 ticket 08 (directive R20): MeshRenderer::transparentListVersion()
        u64 transparencyResources = 0; // F16 ticket 09a (directive R20): TransparencyPasses::version(), flips with the pass's presence
        bool operator==(const GraphKey&) const = default;
    };
    rg::RenderGraph frameGraph_;
    GraphKey        graphKey_;
    GraphReport     graphReport_;                 // OPT-1: how the graph was compiled
    std::vector<rg::GraphPlan> graphPlans_;       // --graph-opt plan
    OverlayMode     overlayMode_ = OverlayMode::None; // --overlay, changed from the Rendering panel
    rg::TextureRef  drawableRef_;
    rg::BufferRef   captureRef_;
    rg::TextureRef captureColorRef_;
    bool            captureThisFrame_ = false;

    MemoryPanelInfo memoryInfo_; // reused every frame (keeps vector capacity)
    std::vector<GpuMemory::HeapStats> heapStatsScratch_;
    RenderSettings settings_;
    bool           captured_  = false;
    bool           orbitMode_ = false;
    bool           resizeToggle_ = false; // --resize-every
    u32            resizeFrames_ = 0;
    bool           running_   = true;
    int            exitCode_  = 0;
    bool           captureGuardFailed_ = false; // F16 ticket 03: a linear-capture signal (ids 13-20) has no producer: run() returns at once
};

} // namespace phosphor
