// F16 glass lane: the Engine members of the transparent-surface work that reads the opaque scene (ticket 23b first: the opaque depth
// copy; 23 adds the colour pyramid, 27b / 28 / 34 / 35b add their consumer bits).
#include "app/engine.h"
#include "core/log.h"
#include "core/launch_options_f16.h"
#include "diagnostics/bench_report.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/linear_capture.h"
#include "platform/metal/opaque_depth_copy.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/guide_capture.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "rendergraph/render_graph.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace phosphor {

void Engine::initF16Glass() {
    // Creates nothing on the GPU: the argument table and the pipeline come with the first consumer bit (R20).
    if (visibility_) depthCopy_ = std::make_unique<OpaqueDepthCopy>(*context_, *pipelines_);
}

void Engine::prepareF16Glass() {
    if (!depthCopy_) return;
    u32 consumers = 0;
    if (options_.debugOpaqueDepth != 0) consumers |= OpaqueDepthCopy::Debug;
    // 27b RasterVolume, 28 Liquid, 34 ParticleCollision, 35b SoftParticles add their bits here.
    depthCopy_->setConsumers(consumers);
    depthCopy_->prepareFrame(renderBackingWidth_, renderBackingHeight_, opaqueDepthCheckFrame(presentedFrames_, options_.debugOpaqueDepth));
}

void Engine::addF16GlassPasses(rg::TextureRef meshletDepth) {
    if (!depthCopy_) return;
    // --debug-opaque-depth-corrupt meshlet-depth: the copy reads the depth version that precedes the receiver prepass and the overflow
    // fallback; the check still compares the copy with the final version, so a forced-overflow frame must FAIL.
    const rg::TextureRef source = options_.debugOpaqueDepthCorrupt == OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH ? meshletDepth : visibility_->depth();
    depthCopy_->addToGraph(frameGraph_, source, visibility_->depth());
}

rg::TextureRef Engine::f16CaptureSource() const {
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
}

} // namespace phosphor
