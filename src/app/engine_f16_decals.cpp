// F16 decal lane: the Engine members of the decal tile mask (ticket 37 first: the "Decal tile mask" pass and its `--debug-decals` check;
// 38b1 / 38c / 41 extend it).
#include "app/engine.h"
#include "core/launch_options_f16.h"
#include "core/log.h"
#include "diagnostics/bench_report.h"
#include "pipeline/forward_variants.h"
#include "platform/metal/decal_passes.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/metal_context.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_probe.h"
#include "renderer/decal_sites.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace phosphor {

namespace {

// The largest render area the frames can take: the last backing when a frame has set one, else the drawable times --reference-scale.
void allocationExtent(u32 backingWidth, u32 backingHeight, u32 drawableWidth, u32 drawableHeight, u32 referenceScale, u32& width, u32& height) {
    const u32 scale = std::max(1u, referenceScale);
    width = backingWidth != 0 ? backingWidth : std::max(32u, drawableWidth * scale);
    height = backingHeight != 0 ? backingHeight : std::max(32u, drawableHeight * scale);
}

// F16 tickets 38b1 / 38c: requests the DECALS site handles of the plan (never served here); true when every one is final.  The raster twins are
// included: the overflow fallbacks through requestDecalResolve, the DI receivers beside the guides kernel.
bool requestDecalSites(const DecalSitePlan& plan, VisibilityRenderer& visibility, DirectLightingPasses* direct, PipelineCache& pipelines,
                       const SceneStore& store) {
    bool resolveFinal = false, guidesFinal = false;
    if (plan.requestResolve) resolveFinal = visibility.requestDecalResolve(store);
    if (plan.requestGuides && direct) {
        const pipe::PipelineHandle guides = direct->requestDecalGuides(store);
        const pipe::PipelineHandle receivers = direct->requestDecalReceiver(store); // F16 ticket 38c: the DI receivers (slot 201)
        guidesFinal = pipelines.isFinal(guides) && pipelines.isFinal(receivers);
    }
    return decalSitesReady(plan, resolveFinal, guidesFinal);
}

} // namespace

void Engine::initF16Decals() {
    // Only on the visibility path without a graph scenario, with `--decals on` and neither option that owns the shading of the
    // surface (03's report reasons "forward path", "off", "tile resolve", "adaptive shading"); nothing is allocated or requested here.
    const bool classNoMarker = decalClassNoMarker(std::getenv(kDecalClassNoMarkerDiagnostic), options_); // F16 ticket 38b2: test-only control; a misuse throws before anything is built (main prints the [ERROR] Fatal line)
    const bool historyKey = decalHistoryKeyDiagnostic(std::getenv(kDecalHistoryKeyDiagnostic), options_); // F16 ticket 42: outcome B under test; a misuse throws before anything is built
    if (!visibility_ || scenario_ || !options_.decals || options_.tileResolve || options_.adaptiveShading) return;
    DecalPasses::Config config;
    config.debugDecals = options_.debugDecals;
    config.corruptMask = options_.debugDecalsCorrupt == DECAL_CORRUPT_MASK;
    config.stale = options_.debugDecalsCorrupt == DECAL_CORRUPT_STALE; // F16 ticket 42
    config.historyKey = historyKey; // F16 ticket 42
    config.creationOrder = options_.debugDecalsCorrupt == DECAL_CORRUPT_ORDER; // F16 ticket 41
    config.noSlotTest = options_.debugDecalsCorrupt == DECAL_CORRUPT_ATTACH;   // F16 ticket 41
    decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);
    visibility_->setDecalClassNoMarker(classNoMarker);
    const bool overflowNoMarker = options_.debugDecalsCorrupt == DECAL_CORRUPT_NO_OVERFLOW; // F16 ticket 38c: test-only control (the raster overflow sites without DECALS)
    visibility_->setDecalOverflowNoMarker(overflowNoMarker);
    if (overflowNoMarker) LOG_INFO("Decals: the overflow fallback and the DI receivers are served without DECALS (--debug-decals-corrupt no-overflow, ticket 38c)");
    if (historyKey) LOG_INFO("Decals: the history key of ticket 42 is on (PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1)");
    if (config.creationOrder) LOG_INFO("Decals: the decal table is left in component creation order (--debug-decals-corrupt order, ticket 41)");
    if (config.noSlotTest) LOG_INFO("Decals: the attachment slot test is skipped (--debug-decals-corrupt attach, ticket 41)");
    const bool quadDerivatives = options_.debugDecalsCorrupt == DECAL_CORRUPT_QUAD_DERIVATIVES; // F16 ticket 39: test-only control
    pipe::forward::setDecalDebugBits(quadDerivatives ? DECALS_DEBUG_QUAD_DERIVATIVES : 0u);
    if (quadDerivatives) LOG_INFO("Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, ticket 39)");
    const u32 shadeBits = (options_.debugDecalsCorrupt == DECAL_CORRUPT_NORMAL_LERP ? DECALS_DEBUG_NORMAL_LERP : 0u) |
                          (options_.debugDecalsCorrupt == DECAL_CORRUPT_EMISSION_GUIDE ? DECALS_DEBUG_EMISSION_GUIDE : 0u); // F16 ticket 40: test-only controls
    pipe::forward::setDecalDebugBits(pipe::forward::decalDebugBits() | shadeBits);
    if (shadeBits == DECALS_DEBUG_NORMAL_LERP)
        LOG_INFO("Decals: the guides kernel blends decal normals with the projector direction (--debug-decals-corrupt normal-lerp, ticket 40)");
    if (shadeBits == DECALS_DEBUG_EMISSION_GUIDE)
        LOG_INFO("Decals: the guides kernel adds the decal emission to the DI emission guide (--debug-decals-corrupt emission-guide, ticket 40)");
}

void Engine::loadF16Decals() {
    if (!decals_) return;
    u32 width = 0, height = 0;
    allocationExtent(renderBackingWidth_, renderBackingHeight_, context_->width(), context_->height(), options_.referenceScale, width, height);
    decals_->loadScene(*ecs_, *store_, width, height);
    // F16 closure (rule O7): a bench that creates its decals after setup (decal-clip, decal-appear, decal-mask-appear, decal-toggle with a toggle
    // period) takes the module's per-slot buffers here, not at the update that creates the first row (frame 60 of a clip: 9 GPU allocations
    // inside the measured frames).  The module stays inactive: its first row still activates it, as a counted structure change (syncF16Decals).
    if (activeBench_ && activeBench_->createsDecalsLate()) decals_->reserve(width, height);
    // F16 ticket 38b1: prewarm the DECALS site handles (requested, never waited for); prepareF16Decals asks isFinal every frame.
    if (decals_->hasRows() && visibility_) {
        (void)requestDecalSites(decalSitePlan(decalSiteFacts(true, *store_, options_, directLighting_ != nullptr)), *visibility_, directLighting_.get(),
                                *pipelines_, *store_);
        // F16 R7 (second review, finding 4): a routed-only scene whose guide appears at run time serves the full-union DECALS producers.
        if (directLighting_) directLighting_->prewarmDecalActivation(*store_);
    }
}

void Engine::syncF16Decals() {
    if (!decals_) return;
    u32 width = 0, height = 0;
    allocationExtent(renderBackingWidth_, renderBackingHeight_, context_->width(), context_->height(), options_.referenceScale, width, height);
    const u64 events = decals_->allocationEvents();
    decals_->sync(*ecs_, *store_, width, height);
    if (decals_->allocationEvents() != events && measuring()) ++recorder_.scene.structureChanges; // a run-time activation (counted with or without the buffer allocation)
}

void Engine::prepareF16Decals(FrameConstants& constants, u32 slot, u32 renderWidth, u32 renderHeight, float mipBias) {
    constants.decalFrame = 0; // the value of every frame without the pass: the uploaded constants stay byte-identical
    if (!decals_) return;
    // F16 ticket 38b1: the DECALS site handles of the frame (requested, never served here) decide the presence together with 37's kernels.
    DecalSitePlan plan;
    bool sitesReady = false;
    const char* unsupported = nullptr;
    if (decals_->hasRows() && visibility_) {
        const DecalSiteFacts facts = decalSiteFacts(true, *store_, options_, directLighting_ != nullptr);
        plan = decalSitePlan(facts);
        unsupported = decalSiteUnsupportedReason(facts);
        sitesReady = requestDecalSites(plan, *visibility_, directLighting_.get(), *pipelines_, *store_);
    }
    decals_->setSitesReady(sitesReady, unsupported);
    const u64 events = decals_->allocationEvents();
    decals_->prepareFrame(slot, constants, camera_->getNear(), renderWidth, renderHeight, renderBackingWidth_, renderBackingHeight_, mipBias);
    constants.decalFrame = decals_->frameAddress();
    if (decals_->allocationEvents() != events && measuring()) ++recorder_.scene.structureChanges; // a growth of the mask capacity
    // The sites take the DECALS marker exactly while the pass is present: all or nothing.
    const bool applied = decals_->present();
    if (visibility_) visibility_->setDecalsApplied(applied);
    if (directLighting_) directLighting_->setDecalsApplied(applied && plan.requestGuides);
}

void Engine::bindF16Decals() {
    if (decals_ && decals_->present()) decals_->bindFrame(*graphExecutor_);
}

void Engine::addF16DecalPasses() {
    // R20: only while present() (rows and both kernels final); GraphKey::decalResources rebuilds the graph when that flips.
    if (!decals_) return;
    const bool present = decals_->present();
    if (present) decals_->addToGraph(frameGraph_);
    const rg::BufferRef masks = present ? decals_->masksRef() : rg::BufferRef{};
    if (visibility_) visibility_->setDecalMasks(masks);
    if (directLighting_) directLighting_->setDecalMasks(masks);
    const rg::BufferRef rows = present ? decals_->rowsRef() : rg::BufferRef{}; // F16 ticket 41: "Decal rows (resolved)", invalid without the pass
    if (visibility_) visibility_->setDecalRows(rows);
    if (directLighting_) directLighting_->setDecalRows(rows);
}

void Engine::consumeF16Decals(u32 slot) {
    if (decals_)
        decals_->consume(slot, mesh_ && slotMeasured_[slot] && lastMeshletCounters_.overflow != 0u && options_.debugDecalsCorrupt == DECAL_CORRUPT_NO_OVERFLOW); // F16 ticket 38c (R28 closed): an overflow frame is undecorated only under the no-overflow control
}

bool Engine::checkF16Decals(u32 slot) {
    if (!decals_ || options_.debugDecals == 0 || (presentedFrames_ + 1) % options_.debugDecals != 0) return true;
    if (!decals_->snapshotEncoded(slot)) {
        // The pass was absent on this frame (a kernel not final yet): not a check, never a pass.
        std::printf("%s\n", formatDecalAbsent(presentedFrames_).c_str());
        std::fflush(stdout);
        return true;
    }
    context_->waitIdle();
    const DecalCheckResult result = decals_->check(slot);
    std::printf("%s\n", formatDecalCheck(presentedFrames_, result).c_str());
    std::fflush(stdout);
    bool pass = result.pass();
    if (decals_->rowsSnapshotEncoded(slot)) { // F16 ticket 41: the resolved rows against the CPU twin
        const DecalRowsCheck rows = decals_->checkRows(slot, *store_, motionSinCos_.data());
        std::printf("%s\n", formatDecalRowsCheck(presentedFrames_, rows).c_str());
        std::fflush(stdout);
        pass = pass && rows.pass();
    }
    return pass;
}

void Engine::fillF16DecalReport(DecalsReport& report) const {
    if (!decals_) return;
    const DecalPasses::Totals t = decals_->totals();
    report.countLast = t.countLast;
    report.droppedLast = t.droppedLast;
    report.rejectedLast = t.rejectedLast;
    report.tilesTouchedLast = t.tilesTouchedLast;
    report.deferredFramesTotal = t.deferredFramesTotal;
    report.checks = t.checks;
    report.checkFailures = t.checkFailures;
    report.unappliedOverflowFramesTotal = t.unappliedOverflowFramesTotal;
}

} // namespace phosphor
