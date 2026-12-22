// F16 glass lane: the Engine members of the transparent-surface work that reads the opaque scene (ticket 23b first: the opaque depth
// copy; 23 adds the colour pyramid, 27b / 28 / 34 / 35b add their consumer bits).
#include "app/engine.h"
#include "core/log.h"
#include "diagnostics/bench_report.h"
#include "options/launch_options_f16.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/linear_capture.h"
#include "platform/metal/opaque_depth_copy.h"
#include "platform/metal/opaque_pyramid.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/transparency_passes.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/gpu_scene.h"
#include "renderer/guide_capture.h"
#include "renderer/material_support.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/scene_store.h"
#include "rendergraph/render_graph.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace phosphor {

void Engine::initF16Glass() {
    if (visibility_) visibility_->setTransparencyEffective(options_.visibility && options_.transparency); // F16 ticket 18a: the glass walk's blended-caster rule
    // Creates nothing on the GPU: the argument table and the pipeline come with the first consumer bit (R20).
    if (visibility_) depthCopy_ = std::make_unique<OpaqueDepthCopy>(*context_, *pipelines_);
    if (visibility_) opaquePyramid_ = std::make_unique<OpaquePyramid>(*context_, *pipelines_); // ticket 23: creates and requests nothing too
    if (transparency_ && opaquePyramid_) transparency_->setPyramidSource(opaquePyramid_.get()); // F16 ticket 26: the raster transport's pyramid
    if (transparency_ && depthCopy_) transparency_->setDepthCopySource(depthCopy_.get()); // F16 ticket 27b: the foreground test's copy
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
    if (store_ && store_->rasterVolumeInstances() > 0u) consumers |= OpaqueDepthCopy::RasterVolume; // F16 ticket 27b (A7): a routed volume reads the copy
    if (store_ && store_->liquidInstances() > 0u) consumers |= OpaqueDepthCopy::Liquid; // F16 ticket 28 (A7): a routed liquid reads the copy for its path length
    depthCopy_->setConsumers(consumers);
    depthCopy_->prepareFrame(renderBackingWidth_, renderBackingHeight_, opaqueDepthCheckFrame(presentedFrames_, options_.debugOpaqueDepth));
    if (transparency_) transparency_->setParticleDepthCopy(depthCopy_->present()); // F16 ticket 35b: the particle draw's R20 term (before prepareF16Transparency)
    if (opaquePyramid_) {
        // Ticket 23: --debug-opaque-pyramid requests the pyramid; ticket 24: so does a routed raster-transport instance (read by 26).
        opaquePyramid_->setRequested(options_.debugOpaquePyramid || (store_ && store_->rasterTransportInstances() > 0u));
        // F16 ticket 26 (brief 22's "Consequences"): a held routed edit prewarms the two pipelines the BLEND gate waits for (never the pass).
        if (store_ && store_->pendingRasterTransportInstances() > 0u) opaquePyramid_->prewarm(false);
        // F16 R7 residual: a held delta that adds a routed volume boundary prewarms the copy's pipeline the routed half waits for (not
        // under the TEST --debug-route-depth-unheld, whose half does not wait for it: the copy's first consumer frame requests it, R20).
        if (!options_.debugRouteDepthUnheld && store_ && store_->pendingRasterVolumeInstances() > 0u) depthCopy_->prewarm(false);
        opaquePyramid_->prepareFrame(renderWidth, renderHeight, options_.debugOpaquePyramidCorrupt);
    }
}

void Engine::addF16GlassPasses(rg::TextureRef meshletDepth) {
    if (!depthCopy_) return;
    // --debug-opaque-depth-corrupt meshlet-depth: the copy reads the depth version that precedes the receiver prepass and the overflow
    // fallback; the check still compares the copy with the final version, so a forced-overflow frame must FAIL.
    const rg::TextureRef source = options_.debugOpaqueDepthCorrupt == OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH ? meshletDepth : visibility_->depth();
    depthCopy_->addToGraph(frameGraph_, source, visibility_->depth());
    // Ticket 23: the opaque colour pyramid of the colour at this point of the frame (the capture signal opaque reads the same version).
    opaqueColour_ = visibility_->color();
    if (opaquePyramid_) opaquePyramid_->addToGraph(frameGraph_, opaqueColour_);
}

rg::TextureRef Engine::f16CaptureSource() const {
    // Ticket 23: opaque = the colour the pyramid reads (it exists on every visibility frame, whether or not the pyramid does).
    if (options_.captureLinearSignal == CAPTURE_SIGNAL_OPAQUE) return opaqueColour_;
    if (options_.captureLinearSignal == CAPTURE_SIGNAL_OPAQUE_PYRAMID) {
        const rg::TextureRef chain = opaquePyramid_ ? opaquePyramid_->texture() : rg::TextureRef{};
        if (!chain.valid() && linearCapture_ && linearCapture_->active())
            throw std::runtime_error("linear capture signal opaque-pyramid has no producer in this frame (the opaque colour pyramid is absent)");
        return chain; // invalid on a frame that does not capture: LinearCapture::addToGraph returns before reading it
    }
    if (options_.captureLinearSignal == CAPTURE_SIGNAL_OPAQUE_DEPTH) {
        const rg::TextureRef copy = depthCopy_ ? depthCopy_->texture() : rg::TextureRef{};
        if (!copy.valid() && linearCapture_ && linearCapture_->active())
            throw std::runtime_error("linear capture signal opaque-depth has no producer in this frame (the opaque depth copy is absent)");
        return copy; // invalid on a frame that does not capture: LinearCapture::addToGraph returns before reading it
    }
    if (isGuideCaptureSignal(options_.captureLinearSignal)) {
        // Ticket 38a: the guide fields of DirectLightingPasses::guideCapture (guide-albedo / -normal / -material / -emission).
        const rg::TextureRef guide = directLighting_ ? directLighting_->guideCapture() : rg::TextureRef{};
        if (!guide.valid() && linearCapture_ && linearCapture_->active())
            throw std::runtime_error(std::string("linear capture signal ") + f16CaptureSignalName(options_.captureLinearSignal) +
                                     " has no producer in this frame (the guide capture pass is absent)");
        return guide; // invalid on a frame that does not capture: LinearCapture::addToGraph returns before reading it
    }
    // resolve-normal: the resolve's normal (xyz) + roughness target, resolve output 1 (also written in the unlit visibility mode).
    if (options_.captureLinearSignal == CAPTURE_SIGNAL_RESOLVE_NORMAL) return visibility_->normalRoughness();
    return visibility_->color();
}

bool Engine::checkF16Glass() {
    if (!depthCopy_ || !opaqueDepthCheckFrame(presentedFrames_, options_.debugOpaqueDepth)) return true;
    if (!depthCopy_->checkEncoded()) {
        // The copy was absent (pipeline not final yet): not a check, never a pass.
        std::printf("%s\n", formatOpaqueDepthAbsent(presentedFrames_).c_str());
        std::fflush(stdout);
        return true;
    }
    context_->waitIdle();
    const u64 mismatches = depthCopy_->compareCheck();
    std::printf("%s\n", formatOpaqueDepthCheck(presentedFrames_, depthCopy_->width(), depthCopy_->height(), mismatches).c_str());
    std::fflush(stdout);
    return mismatches == 0;
}

void Engine::fillF16GlassReport(BenchReport& report) const {
    report.transparency.opaqueDepthBytes               = depthCopy_ ? depthCopy_->bytes() : 0;
    report.transparency.opaqueDepthDeferredFramesTotal = depthCopy_ ? depthCopy_->deferredFrames() : 0;
    report.transparency.pyramidLevels                  = opaquePyramid_ ? opaquePyramid_->levels() : 0;
    report.transparency.pyramidWidth                   = opaquePyramid_ ? opaquePyramid_->width() : 0;
    report.transparency.pyramidHeight                  = opaquePyramid_ ? opaquePyramid_->height() : 0;
    report.transparency.pyramidBytes                   = opaquePyramid_ ? opaquePyramid_->bytes() : 0;
    report.transparency.pyramidDeferredFramesTotal     = opaquePyramid_ ? opaquePyramid_->deferredFrames() : 0;
    // F16 ticket 24: the routed counts (report object of 03) and the transport of every transmissive material in the materials JSON
    // (written by the report before this call only when a valid support report exists).
    report.transparency.rasterTransportMaterials = store_ ? store_->rasterTransportMaterials() : 0;
    report.transparency.rasterTransportInstances = store_ ? store_->rasterTransportInstances() : 0;
    if (!report.materialsJson.empty() && store_) {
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
