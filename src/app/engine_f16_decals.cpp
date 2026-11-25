// F16 decal lane: the Engine members of the decal tile mask (ticket 37 first: the "Decal tile mask" pass and its `--debug-decals` check;
// 38b1 / 38c / 41 extend it).
#include "app/engine.h"
#include "core/launch_options_f16.h"
#include "diagnostics/bench_report.h"
#include "platform/metal/decal_passes.h"
#include "platform/metal/metal_context.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/decal_mask.h"
#include "scene/camera.h"

#include <algorithm>
#include <cstdio>
#include <memory>

namespace phosphor {

namespace {

// The largest render area the frames can take: the last backing when a frame has set one, else the drawable times --reference-scale.
void allocationExtent(u32 backingWidth, u32 backingHeight, u32 drawableWidth, u32 drawableHeight, u32 referenceScale, u32& width, u32& height) {
    const u32 scale = std::max(1u, referenceScale);
    width = backingWidth != 0 ? backingWidth : std::max(32u, drawableWidth * scale);
    height = backingHeight != 0 ? backingHeight : std::max(32u, drawableHeight * scale);
}

} // namespace

void Engine::initF16Decals() {
    // Only on the visibility path without a graph scenario, with `--decals on` and neither option that owns the shading of the
    // surface (03's report reasons "forward path", "off", "tile resolve", "adaptive shading"); nothing is allocated or requested here.
    if (!visibility_ || scenario_ || !options_.decals || options_.tileResolve || options_.adaptiveShading) return;
    DecalPasses::Config config;
    config.debugDecals = options_.debugDecals;
    config.corruptMask = options_.debugDecalsCorrupt == DECAL_CORRUPT_MASK;
    decals_ = std::make_unique<DecalPasses>(*context_, *pipelines_, *renderer_, config);
}

void Engine::loadF16Decals() {
    if (!decals_) return;
    u32 width = 0, height = 0;
    allocationExtent(renderBackingWidth_, renderBackingHeight_, context_->width(), context_->height(), options_.referenceScale, width, height);
    decals_->loadScene(*ecs_, *store_, width, height);
}

void Engine::syncF16Decals() {
    if (!decals_) return;
    u32 width = 0, height = 0;
    allocationExtent(renderBackingWidth_, renderBackingHeight_, context_->width(), context_->height(), options_.referenceScale, width, height);
    const u64 events = decals_->allocationEvents();
    decals_->sync(*ecs_, *store_, width, height);
    if (decals_->allocationEvents() != events && measuring()) ++sceneSamples_.structureChanges; // a run-time activation
}

void Engine::prepareF16Decals(FrameConstants& constants, u32 slot, u32 renderWidth, u32 renderHeight, float mipBias) {
    constants.decalFrame = 0; // the value of every frame without the pass: the uploaded constants stay byte-identical
    if (!decals_) return;
    const u64 events = decals_->allocationEvents();
    decals_->prepareFrame(slot, constants, camera_->getNear(), renderWidth, renderHeight, renderBackingWidth_, renderBackingHeight_, mipBias);
    constants.decalFrame = decals_->frameAddress();
    if (decals_->allocationEvents() != events && measuring()) ++sceneSamples_.structureChanges; // a growth of the mask capacity
}

void Engine::bindF16Decals() {
    if (decals_ && decals_->present()) decals_->bindFrame(*graphExecutor_);
}

void Engine::addF16DecalPasses() {
    // R20: only while present() (rows and both kernels final); GraphKey::decalResources rebuilds the graph when that flips.
    if (decals_ && decals_->present()) decals_->addToGraph(frameGraph_);
}

void Engine::consumeF16Decals(u32 slot) {
    if (decals_) decals_->consume(slot);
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
    return result.pass();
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
}

} // namespace phosphor
