#pragma once

#include "core/types.h"
#include "platform/metal/metal_context.h"
#include "renderer/gpu_types.h"
#include "renderer/history_registry.h"

#include <array>
#include <memory>
#include <vector>

namespace phosphor {

class AccelerationStructures;
class AtmospherePasses;
class DecalPasses;
class DirectLightingPasses;
class ECS;
class GiPasses;
class GpuScene;
class GpuSceneChecker;
class MeshRenderer;
class MeshletChecker;
class MetalTextureManager;
class MetalfxDenoise;
class MetalfxDenoiseFixture;
class OpaqueDepthCopy;
class ParticlePasses;
class PostProcessor;
class ReflectionPasses;
class RtChecker;
class RtProxyTransitionCheck;
class RtVisibilityChecker;
class SceneRenderer;
class SceneStore;
class ShadowPasses;
class VisibilityRenderer;
struct BenchReport;
struct FrameObservation;
struct LaunchOptions;
struct MeshletCheckResult;

/// What the checks read; a null module is one this run does not have.  They are read only while the engine runs a frame or ends
/// the run, never at destruction.
struct CheckedModules {
    const SceneRenderer*    renderer = nullptr;
    MeshRenderer*           mesh = nullptr;
    VisibilityRenderer*     visibility = nullptr;
    PostProcessor*          post = nullptr;
    AccelerationStructures* rt = nullptr;
    RtVisibilityChecker*    rtVisibility = nullptr;
    RtProxyTransitionCheck* rtProxyTransition = nullptr;
    ShadowPasses*           shadows = nullptr;
    DirectLightingPasses*   directLighting = nullptr;
    GiPasses*               gi = nullptr;
    ReflectionPasses*       reflections = nullptr;
    AtmospherePasses*       atmosphere = nullptr;
    MetalfxDenoise*         denoised = nullptr;
    MetalfxDenoiseFixture*  denoisedFixture = nullptr;
    ParticlePasses*         particles = nullptr;
    DecalPasses*            decals = nullptr;
    OpaqueDepthCopy*        depthCopy = nullptr;
    const SceneStore*       store = nullptr;
    const GpuScene*         gpuScene = nullptr;
    const ECS*              ecs = nullptr;
};

/// What the checks of a submitted frame read beside its observation.  The flags are the frames on which the readbacks were
/// requested while recording.
struct CheckFrame {
    bool scene = false, meshlets = false, rt = false, lobeGuide = false;
    bool reflections = false; // the reflection passes were recorded
    const GPUCullParams& cull;
    const float* motionSinCos;
};

/// The --debug-* checks of a run: each reads a frame back, prints its line and counts.  They may wait for the GPU and never
/// change what a later frame draws.  A false return is a failed check.
class SelfChecks {
public:
    /// `textures` is the engine's manager, replaced at every bench switch.
    SelfChecks(MetalContext& context, const LaunchOptions& options, const CheckedModules& modules,
               const std::unique_ptr<MetalTextureManager>& textures);
    ~SelfChecks();
    SelfChecks(const SelfChecks&) = delete;
    SelfChecks& operator=(const SelfChecks&) = delete;

    /// After the submit: scene, particles, opaque depth, decals, lobe guide, RT, visibility and post curves, in this order.
    [[nodiscard]] bool submitted(const FrameObservation& frame, const CheckFrame& check);
    /// After the Hi-Z history of the frame is published: `history` is what the line reports.
    [[nodiscard]] bool checkMeshlets(const FrameObservation& frame, const HistoryRegistry::View& history);
    /// The lighting checks of the frame that used `slot`, which has completed.
    [[nodiscard]] bool slotCompleted(u32 slot);
    /// The RT geometry was rebuilt: the CPU oracle reads it again.
    void rtGeometryReloaded() { rtCheckerGeometry_ = ~u64{0}; }

    void fillReport(BenchReport& report) const;
    // The summary lines of the end of a run, between the report's own lines.
    void printRtSummary() const;
    void printSceneSummary() const;
    /// The last summary, then one line per requested check that never ran; false when one did not.
    [[nodiscard]] bool finish() const;

private:
    struct Tally {
        u32 checks = 0, failures = 0;
    };
    [[nodiscard]] bool checkScene(const FrameObservation& frame, const CheckFrame& check);
    [[nodiscard]] bool checkParticles(u32 presented);
    [[nodiscard]] bool checkOpaqueDepth(u32 presented);
    [[nodiscard]] bool checkDecals(const FrameObservation& frame, const float* motionSinCos);
    [[nodiscard]] bool checkRayTracing(const FrameObservation& frame);
    [[nodiscard]] bool checkVisibility();
    [[nodiscard]] MeshletCheckResult checkOverflowSkip(MeshletCheckResult result) const;

    MetalContext&        context_;
    const LaunchOptions& options_;
    CheckedModules       modules_;
    const std::unique_ptr<MetalTextureManager>& textures_;

    std::unique_ptr<GpuSceneChecker> sceneChecker_;
    std::unique_ptr<MeshletChecker>  meshletChecker_;
    std::unique_ptr<RtChecker>       rtChecker_;
    Tally scene_, meshlets_, rt_, lighting_;
    u64 rtCheckerGeometry_ = ~u64{0};
    u64 rtCheckedRays_ = 0, rtEdgeExcluded_ = 0;
    u64 rtVisibilityCompared_ = 0, rtVisibilityMismatches_ = 0;
    std::vector<GPURtRay> rtRays_;
    std::vector<GPURtHit> rtHits_;
    struct Slot {
        u64  frame = 0;
        bool reflections = false;
    };
    std::array<Slot, METAL_FRAMES_IN_FLIGHT> slots_{};
};

} // namespace phosphor
