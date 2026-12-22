#include "app/self_checks.h"

#include "app/capture_set.h"
#include "core/log.h"
#include "core/profile.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/self_check.h"
#include "options/launch_options.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/atmosphere_passes.h"
#include "platform/metal/decal_passes.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/gi_passes.h"
#include "platform/metal/gpu_scene_check.h"
#include "platform/metal/mesh_renderer.h"
#include "platform/metal/meshlet_check.h"
#include "platform/metal/metal_texture_manager.h"
#include "platform/metal/metalfx_denoise.h"
#include "platform/metal/metalfx_denoise_fixture.h"
#include "platform/metal/opaque_depth_copy.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/post_processor.h"
#include "platform/metal/reflection_passes.h"
#include "platform/metal/rt_visibility_check.h"
#include "platform/metal/scene_renderer.h"
#include "platform/metal/shadow_passes.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/decal_mask.h"
#include "renderer/meshlet_check.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/overflow_skip.h"
#include "renderer/particle_check.h"
#include "renderer/particle_order_reference.h"
#include "renderer/rt_check.h"
#include "renderer/rt_proxy_transition.h"
#include "renderer/scene_check.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_list.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>

namespace phosphor {

SelfChecks::SelfChecks(MetalContext& context, const LaunchOptions& options, const CheckedModules& modules,
                       const std::unique_ptr<MetalTextureManager>& textures)
    : context_(context), options_(options), modules_(modules), textures_(textures) {
    if (modules.rt && options.debugRt) {
        rtChecker_ = std::make_unique<RtChecker>();
        rtRays_.reserve(512);
        rtHits_.reserve(512);
    }
}

SelfChecks::~SelfChecks() = default;

bool SelfChecks::submitted(const FrameObservation& frame, const CheckFrame& check) {
    slots_[frame.slot] = {frame.index, check.reflections};
    bool passed = true;
    if (check.scene) passed &= checkScene(frame, check);
    passed &= checkParticles(frame.presented);
    passed &= checkOpaqueDepth(frame.presented);
    passed &= checkDecals(frame, check.motionSinCos);
    if (check.lobeGuide) {
        // The guide and the DI surfaces of this frame against their CPU reconstruction.
        PH_ZONE("Lobe guide check");
        context_.waitIdle();
        passed &= modules_.directLighting->checkLobeGuide(frame.slot, *modules_.store);
    }
    if (check.rt) passed &= checkRayTracing(frame);
    if (modules_.visibility && options_.debugVisibility) passed &= checkVisibility();
    if (modules_.post && options_.debugPostCurves) {
        context_.waitIdle();
        passed &= modules_.post->checkCurves();
    }
    return passed;
}

bool SelfChecks::checkScene(const FrameObservation& frame, const CheckFrame& check) {
    PH_ZONE("GPU scene check");
    context_.waitIdle();
    ++scene_.checks;
    if (!sceneChecker_) sceneChecker_ = std::make_unique<GpuSceneChecker>(context_);
    MeshRenderer* mesh = modules_.mesh;
    // In the mesh path Draw build writes draws only on an overflow frame.
    const bool gateOpen = !mesh || *static_cast<const u32*>(mesh->frame(frame.slot).gate->contents()) != 0u;
    SceneCheckResult r = sceneChecker_->check(*modules_.renderer, *modules_.store, *modules_.gpuScene, *modules_.ecs, check.cull,
                                              check.motionSinCos, frame.slot, mesh ? GpuDrivenMode::On : options_.gpuDriven,
                                              gateOpen);
    // The frame's transparent ordered pairs exceeded the order ICB's commands (the CPU bound verifyAgainstEcs re-counts above):
    // a GPU counter error of this frame, never a silent pass.
    if (const u32 shortfall = mesh ? mesh->transparentOrderShortfall(frame.slot) : 0u; shortfall != 0u) {
        ++r.counterErrors;
        if (r.pass) r.first = "transparent order ICB short by " + std::to_string(shortfall) + " ordered pairs (F16 closure, OIT5)";
        r.pass = false;
    }
    if (!r.pass) ++scene_.failures;
    // stdout: scripts and the negative controls read these lines.
    std::printf("GPU-SCENE frame %u | %s\n", frame.presented, formatSceneCheck(r).c_str());
    std::fflush(stdout);
    return r.pass;
}

bool SelfChecks::checkParticles(u32 presented) {
    // The cadence of --debug-gpu-scene: frame 599 for N = 600, every frame for N = 1.
    ParticlePasses* particles = modules_.particles;
    if (!particles || options_.debugParticles == 0 || (presented + 1) % options_.debugParticles != 0) return true;
    const ParticlePasses::CheckOutcome outcome = particles->check(presented);
    if (!outcome.checked) return true; // nothing was stepped this frame: no line
    std::printf("%s\n", formatParticleCheckLine(outcome.result, outcome.order).c_str());
    std::fflush(stdout);
    if (!outcome.dumpError.empty()) {
        LOG_ERROR("Particle check: --debug-particles-dump: %s", outcome.dumpError.c_str());
        return false;
    }
    return outcome.result.pass() && outcome.order.pass();
}

bool SelfChecks::checkOpaqueDepth(u32 presented) {
    OpaqueDepthCopy* copy = modules_.depthCopy;
    if (!copy || !opaqueDepthCheckFrame(presented, options_.debugOpaqueDepth)) return true;
    if (!copy->checkEncoded()) {
        // The copy was absent (pipeline not final yet): not a check, never a pass.
        std::printf("%s\n", formatOpaqueDepthAbsent(presented).c_str());
        std::fflush(stdout);
        return true;
    }
    context_.waitIdle();
    const u64 mismatches = copy->compareCheck();
    std::printf("%s\n", formatOpaqueDepthCheck(presented, copy->width(), copy->height(), mismatches).c_str());
    std::fflush(stdout);
    return mismatches == 0;
}

bool SelfChecks::checkDecals(const FrameObservation& frame, const float* motionSinCos) {
    DecalPasses* decals = modules_.decals;
    if (!decals || options_.debugDecals == 0 || (frame.presented + 1) % options_.debugDecals != 0) return true;
    if (!decals->snapshotEncoded(frame.slot)) {
        // The pass was absent on this frame (a kernel not final yet): not a check, never a pass.
        std::printf("%s\n", formatDecalAbsent(frame.presented).c_str());
        std::fflush(stdout);
        return true;
    }
    context_.waitIdle();
    const DecalCheckResult result = decals->check(frame.slot);
    std::printf("%s\n", formatDecalCheck(frame.presented, result).c_str());
    std::fflush(stdout);
    bool pass = result.pass();
    if (decals->rowsSnapshotEncoded(frame.slot)) { // the resolved rows against the CPU twin
        const DecalRowsCheck rows = decals->checkRows(frame.slot, *modules_.store, motionSinCos);
        std::printf("%s\n", formatDecalRowsCheck(frame.presented, rows).c_str());
        std::fflush(stdout);
        pass = pass && rows.pass();
    }
    return pass;
}

bool SelfChecks::checkRayTracing(const FrameObservation& frame) {
    context_.waitIdle();
    ++rt_.checks;
    AccelerationStructures& rt = *modules_.rt;
    const auto readback = rt.readback(frame.slot);
    if (!readback.valid || readback.rays.empty() || readback.rays.size() != readback.hits.size()) {
        ++rt_.failures;
        std::printf("RT check frame %u | FAIL: missing same-frame readback\n", frame.presented);
        return false;
    }
    if (rtCheckerGeometry_ != readback.geometryRevision) {
        rtChecker_->setGeometry(readback.vertices, rt.geometry().indices, rt.meshes());
        rtCheckerGeometry_ = readback.geometryRevision;
    }
    // The visibility comparison covers the full image on the GPU. The exact
    // CPU oracle samples the whole ray population, not just its first row.
    const size_t count = std::min<size_t>(512, readback.rays.size());
    rtRays_.resize(count);
    rtHits_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t index = (2 * i + 1) * readback.rays.size() / (2 * count);
        rtRays_[i] = readback.rays[index];
        rtHits_[i] = readback.hits[index];
    }
    const auto result =
        rtChecker_->check(rtRays_, rtHits_, readback.instances, readback.materials, textures_->cpuTextures());
    const auto counters = rt.counters(frame.slot);
    bool passed = result.ok() && counters.opaqueAlphaTests == 0 && counters.invalidMesh == 0;
    if (modules_.rtVisibility) {
        const auto v = modules_.rtVisibility->result(frame.slot);
        const bool complete = v.valid && v.frame == readback.frame && v.compared == u64(v.width) * v.height &&
                              !v.invalidVisibility && !v.invalidRt && !v.invalidDepth && !v.depthWithoutVisibility;
        passed &= complete;
        rtVisibilityCompared_ += v.compared;
        rtVisibilityMismatches_ += v.mismatches;
        std::printf("RT visibility frame %llu | %u/%u mismatches (hit/miss %u slot %u depth %u) | "
                    "interior opaque %u/%u edge opaque %u/%u interior MASK %u/%u edge MASK %u/%u | "
                    "max relative distance %.7g tolerance %.7g | %s\n",
                    static_cast<unsigned long long>(v.frame), v.mismatches, v.compared, v.hitMiss, v.slot, v.depth,
                    v.category[0].mismatches, v.category[0].compared, v.category[1].mismatches, v.category[1].compared,
                    v.category[2].mismatches, v.category[2].compared, v.category[3].mismatches, v.category[3].compared,
                    static_cast<double>(v.maxRelativeDistanceError), static_cast<double>(v.relativeDistanceTolerance),
                    complete ? "MEASURED" : "INCOMPLETE");
    }
    if (modules_.rtProxyTransition)
        passed &= modules_.rtProxyTransition->afterReadback(readback.instances, readback.materials, passed);
    if (!passed) ++rt_.failures;
    rtCheckedRays_ += result.checked;
    rtEdgeExcluded_ += result.edgeExclusions;
    std::printf("RT check frame %llu | checked %llu ambiguous %llu edge-excluded %llu skipped %llu unsupported %llu | "
                "failures %llu opaque-alpha %u invalid-mesh %u | %s%s%s\n",
                static_cast<unsigned long long>(readback.frame), static_cast<unsigned long long>(result.checked),
                static_cast<unsigned long long>(result.ambiguous), static_cast<unsigned long long>(result.edgeExclusions),
                static_cast<unsigned long long>(result.skipped),
                static_cast<unsigned long long>(result.unsupported), static_cast<unsigned long long>(result.failures),
                counters.opaqueAlphaTests, counters.invalidMesh, passed ? "PASS" : "FAIL",
                result.firstError.empty() ? "" : ": ", result.firstError.c_str());
    std::fflush(stdout);
    return passed;
}

bool SelfChecks::checkVisibility() {
    context_.waitIdle();
    VisibilityRenderer& visibility = *modules_.visibility;
    bool passed = visibility.check(*modules_.gpuScene);
    if (modules_.post)
        passed &= modules_.post->checkExposure(visibility.checkedHistogram(), visibility.checkedHistogramLow(),
                                               visibility.checkedHistogramHigh());
    return passed;
}

bool SelfChecks::checkMeshlets(const FrameObservation& frame, const HistoryRegistry::View& history) {
    PH_ZONE("Meshlet check");
    context_.waitIdle();
    ++meshlets_.checks;
    if (!meshletChecker_) meshletChecker_ = std::make_unique<MeshletChecker>(context_);
    const MeshletCheckResult r = checkOverflowSkip(
        meshletChecker_->check(*modules_.mesh, *modules_.renderer, *modules_.store, *modules_.gpuScene, frame.slot));
    if (!r.pass) ++meshlets_.failures;
    // stdout: scripts and the negative controls read these lines.
    std::printf("MESHLETS frame %u | history %s (generation %llu, last reset: %s) | %s\n", frame.presented,
                history.valid ? "valid" : "invalid", static_cast<unsigned long long>(history.generation), history.resetReason,
                formatMeshletCheck(r).c_str());
    std::fflush(stdout);
    return r.pass;
}

// Adds the "overflow skip: not served" reason on a frame whose skip ran and whose twin a pass did not serve.
MeshletCheckResult SelfChecks::checkOverflowSkip(MeshletCheckResult r) const {
    if (!modules_.mesh || !modules_.visibility) return r; // the mesh-forward path: the base line, byte for byte
    OverflowSkipFrame frame;
    frame.skip = overflowSkipRuns(modules_.mesh->transparentListEnabled(), options_.debugMeshlets);
    const auto pass = [&frame](bool served, const char* name) {
        ++frame.passes;
        if (served) ++frame.served;
        else frame.missing += (frame.missing.empty() ? "" : ", ") + std::string(name);
    };
    pass(modules_.visibility->transparentOverflowServed(), OVERFLOW_PASS_FALLBACK);
    if (modules_.shadows) pass(modules_.shadows->transparentOverflowServed(), OVERFLOW_PASS_RECEIVER_PREPASS);
    if (modules_.directLighting) pass(modules_.directLighting->transparentOverflowServed(), OVERFLOW_PASS_MATERIAL_RECEIVERS);
    return withOverflowSkipCheck(std::move(r), frame);
}

bool SelfChecks::slotCompleted(u32 slot) {
    const Slot& recorded = slots_[slot];
    bool passed = true;
    const auto fail = [this, &passed] {
        ++lighting_.failures;
        passed = false;
    };
    if (modules_.denoised)
        for (const auto& check : modules_.denoised->drainPackChecks())
            if (check.available && !check.ok) fail();
    if (modules_.denoisedFixture && !modules_.denoisedFixture->consume(slot)) fail();
    const bool reflectionPassed = !recorded.reflections || modules_.reflections->check(slot);
    AtmospherePasses* atmosphere = modules_.atmosphere;
    const bool volumePassed = !atmosphere || atmosphere->consumeDiagnostics(slot);
    if (!reflectionPassed || !volumePassed) fail();
    if (modules_.shadows && options_.debugLighting && (recorded.frame + 1) % options_.debugLighting == 0) {
        ++lighting_.checks;
        const bool pass = modules_.shadows->check(slot) && (!modules_.directLighting || modules_.directLighting->check(slot)) &&
                          (!modules_.gi || modules_.gi->check(slot)) && reflectionPassed && volumePassed &&
                          (!atmosphere || atmosphere->check(slot));
        if (!pass) {
            if (reflectionPassed && volumePassed) ++lighting_.failures;
            passed = false;
        }
        std::printf("LIGHTING check frame %llu | %s\n", static_cast<unsigned long long>(recorded.frame), pass ? "PASS" : "FAIL");
        std::fflush(stdout); // Keep each diagnostic intact beside stderr capture logs.
    }
    return passed;
}

void SelfChecks::fillReport(BenchReport& report) const {
    report.meshlets.checks = meshlets_.checks;
    report.meshlets.checkFailures = meshlets_.failures;
    report.lighting.checks = lighting_.checks;
    report.lighting.failures = lighting_.failures;
    report.rt.checks = rt_.checks;
    report.rt.checkFailures = rt_.failures;
    report.rt.visibilityCompared = rtVisibilityCompared_;
    report.rt.visibilityMismatches = rtVisibilityMismatches_;
}

void SelfChecks::printRtSummary() const {
    if (!modules_.rt || !options_.debugRt) return;
    std::printf("RT checks %u failures %u | %s | edge-excluded rays %llu of %llu\n", rt_.checks, rt_.failures,
                rt_.checks && !rt_.failures ? "PASS" : "FAIL", static_cast<unsigned long long>(rtEdgeExcluded_),
                static_cast<unsigned long long>(rtCheckedRays_));
}

void SelfChecks::printSceneSummary() const {
    if (scene_.checks > 0)
        std::printf("GPU-SCENE checks %u | failures %u | %s\n", scene_.checks, scene_.failures,
                    scene_.failures == 0 ? "PASS" : "FAIL");
    const ParticlePasses* particles = modules_.particles;
    if (particles && particles->checks() > 0)
        std::printf("%s\n", formatParticleSummary(particles->checks(), particles->checkFailures()).c_str());
}

bool SelfChecks::finish() const {
    if (meshlets_.checks > 0)
        std::printf("MESHLETS checks %u | failures %u | %s\n", meshlets_.checks, meshlets_.failures,
                    meshlets_.failures == 0 ? "PASS" : "FAIL");
    bool allRan = true;
    const auto require = [&allRan](std::string_view name, bool requested, u64 performed) {
        const std::string line = selfCheckMissingLine(name, requested, performed);
        if (line.empty()) return;
        std::printf("%s\n", line.c_str());
        allRan = false;
    };
    // These corruptions act only in the frames of their check: asking for one asks for the check.
    require("gpu-scene", options_.debugGpuScene > 0 || options_.debugGpuSceneCorrupt != SceneCorruption::None, scene_.checks);
    require("meshlets", options_.debugMeshlets > 0 || options_.debugMeshletsCorrupt != MeshletCorruption::None, meshlets_.checks);
    require("rt", options_.debugRt > 0, rt_.checks);
    require("lighting", options_.debugLighting > 0, lighting_.checks);
    require("visibility", options_.debugVisibility, modules_.visibility ? modules_.visibility->checkCount() : 0);
    require("lobe-guide", options_.debugLobeGuide > 0,
            modules_.directLighting ? modules_.directLighting->lobeGuideChecks() : 0);
    require("particles", options_.debugParticles > 0, modules_.particles ? modules_.particles->checks() : 0);
    require("decals", options_.debugDecals > 0, modules_.decals ? modules_.decals->totals().checks : 0);
    return allRan;
}

} // namespace phosphor
