// F16 glass lane: the Engine members of the transparent-surface work that reads the opaque scene (ticket 23b first: the opaque depth
// copy; 23 adds the colour pyramid, 27b / 28 / 34 / 35b add their consumer bits).
#include "app/engine.h"
#include "core/log.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/self_check.h"
#include "options/launch_options_f16.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/opaque_depth_copy.h"
#include "platform/metal/opaque_pyramid.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/transparency_passes.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_support.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/scene_store.h"
#include "rendergraph/render_graph.h"

#include <memory>
#include <string>
#include <vector>

namespace phosphor {

void Engine::initF16Glass() {
    if (visibility_) {
        visibility_->setTransparencyEffective(options_.transparency); // the glass walk's blended-caster rule
        // Both create nothing on the GPU: tables and pipelines come with the first consumer.
        depthCopy_     = std::make_unique<OpaqueDepthCopy>(*context_, *pipelines_);
        opaquePyramid_ = std::make_unique<OpaquePyramid>(*context_, *pipelines_);
    }
    if (transparency_) {
        transparency_->setPyramidSource(opaquePyramid_.get());
        transparency_->setDepthCopySource(depthCopy_.get()); // the foreground test's copy
    }
    if (options_.debugRouteDepthUnheld)
        LOG_INFO("F16 TEST --debug-route-depth-unheld: routed volumes do not wait for the opaque depth copy (R20's deferral covers its compile)");
}

void Engine::prepareF16Glass(u32 renderWidth, u32 renderHeight) {
    if (!depthCopy_) return;
    u32 consumers = 0;
    if (options_.debugOpaqueDepth != 0) consumers |= OpaqueDepthCopy::Debug;
    // 27b RasterVolume, 28 Liquid, 34 ParticleCollision, 35b SoftParticles add their bits here.
    if (particles_ && particles_->collidesWithDepth()) consumers |= OpaqueDepthCopy::ParticleCollision; // F16 ticket 34
    if (particles_ && particles_->softFade()) consumers |= OpaqueDepthCopy::SoftParticles; // F16 ticket 35b
    if (store_->rasterVolumeInstances() > 0u) consumers |= OpaqueDepthCopy::RasterVolume; // F16 ticket 27b (A7): a routed volume reads the copy
    if (store_->liquidInstances() > 0u) consumers |= OpaqueDepthCopy::Liquid; // F16 ticket 28 (A7): a routed liquid reads the copy for its path length
    depthCopy_->setConsumers(consumers);
    depthCopy_->prepareFrame(renderBackingWidth_, renderBackingHeight_, isCheckFrame(presentedFrames_, options_.debugOpaqueDepth));
    if (transparency_) transparency_->setParticleDepthCopy(depthCopy_->present()); // F16 ticket 35b: the particle draw's R20 term (before prepareF16Transparency)
    // A routed raster-transport instance samples the pyramid.
    opaquePyramid_->setRequested(options_.debugOpaquePyramid || store_->rasterTransportInstances() > 0u);
    // A held routed edit prewarms the pyramid's two pipelines (never the pass).
    if (store_->pendingRasterTransportInstances() > 0u) opaquePyramid_->prewarm(false);
    // A held delta that adds a routed volume boundary prewarms the copy's pipeline the routed half waits for (not under the TEST
    // --debug-route-depth-unheld, whose half does not wait for it: the copy's first consumer frame requests it).
    if (!options_.debugRouteDepthUnheld && store_->pendingRasterVolumeInstances() > 0u) depthCopy_->prewarm(false);
    opaquePyramid_->prepareFrame(renderWidth, renderHeight, options_.debugOpaquePyramidCorrupt);
}

void Engine::addF16GlassPasses(rg::TextureRef meshletDepth) {
    // --debug-opaque-depth-corrupt meshlet-depth: the copy reads the depth version that precedes the receiver prepass and the overflow
    // fallback; the check still compares the copy with the final version, so a forced-overflow frame must FAIL.
    const rg::TextureRef source = options_.debugOpaqueDepthCorrupt == OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH ? meshletDepth : visibility_->depth();
    depthCopy_->addToGraph(frameGraph_, source, visibility_->depth());
    opaquePyramid_->addToGraph(frameGraph_, visibility_->color());
}

void Engine::fillF16GlassReport(BenchReport& report) const {
    if (depthCopy_) { // the visibility path has both
        report.transparency.opaqueDepthBytes               = depthCopy_->bytes();
        report.transparency.opaqueDepthDeferredFramesTotal = depthCopy_->deferredFrames();
        report.transparency.pyramidLevels                  = opaquePyramid_->levels();
        report.transparency.pyramidWidth                   = opaquePyramid_->width();
        report.transparency.pyramidHeight                  = opaquePyramid_->height();
        report.transparency.pyramidBytes                   = opaquePyramid_->bytes();
        report.transparency.pyramidDeferredFramesTotal     = opaquePyramid_->deferredFrames();
    }
    // F16 ticket 24: the routed counts (report object of 03) and the transport of every transmissive material in the materials JSON
    // (written by the report before this call only when a valid support report exists).
    report.transparency.rasterTransportMaterials = store_->rasterTransportMaterials();
    report.transparency.rasterTransportInstances = store_->rasterTransportInstances();
    if (!report.materialsJson.empty()) {
        const std::vector<MaterialSupportReport>& support = gpuScene_->materialSupport();
        std::vector<u8> routed(support.size(), u8{0});
        for (size_t i = 0; i < support.size(); ++i) routed[i] = store_->routedToRasterTransport(static_cast<u32>(i)) ? u8{1} : u8{0};
        const bool rtActive = rt_ && rt_->active();
        report.materialsJson = supportToJson(withTransmissionTransport(support, routed, transmissionTransportName(
                                                 effectiveTransmission(TransmissionTransport::Auto, rtActive))),
                                             gpuScene_->assetUnknownExtensions());
    }
}

} // namespace phosphor
