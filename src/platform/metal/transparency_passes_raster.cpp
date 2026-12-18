// F16 ticket 26: the raster transport of TransparencyPasses -- the opaque colour pyramid (ticket 23) that a lit pair samples while its
// list bits carry TRANSPARENCY_RASTER_TRANSPORT (shaders/transparency_shading.h, transparencyRowAt): the serving rule (directive R20)
// and the BLEND gate's term (brief 22's "Consequences"), the Fragment read of the "Transparency" pass and the TF_TEX_PYRAMID binding of
// both draws (the pyramid, or 14a's 1x1 dummy colour on a frame that samples none).  A fourth translation unit of the class (the
// pattern of transparency_passes_rt.cpp).
// F16 ticket 27b adds the opaque depth copy (ticket 23b) of the volume fragments' foreground test: serving rule, read and binding.
#include "platform/metal/transparency_passes.h"
#include "platform/metal/opaque_pyramid.h"
#include "platform/metal/opaque_depth_copy.h"
#include "renderer/transparency_bindings.h"
#include "rendergraph/pass_context.h"

#include <stdexcept>

namespace phosphor {

bool TransparencyPasses::rasterTransportServable() const {
    return !transparencyNeedsPyramid(listBits_) || (pyramid_ != nullptr && pyramid_->present());
}

bool TransparencyPasses::rasterTransportReadyFor(u32 listBits) const {
    return !transparencyNeedsPyramid(listBits) || (pyramid_ != nullptr && pyramid_->pipelinesGateReady()); // review round 3 (LIT)
}

void TransparencyPasses::declareRasterTransportRead(TransparencyDrawRefs& reads) {
    reads.pyramid = present() && pyramid_ != nullptr && pyramid_->present() ? pyramid_->texture() : rg::TextureRef{};
    pyramidRef_   = reads.pyramid;
}

void TransparencyPasses::bindRasterTransport(rg::PassContext& ctx) const {
    // drawEncoded() implies litReady(), hence rasterTransportServable(): bits that need the pyramid have it in this graph (R20).
    if (transparencyNeedsPyramid(listBits_) && !pyramidRef_.valid())
        throw std::logic_error("Raster-transport draw encoded without the opaque colour pyramid (F16 ticket 26, directive R20)");
    MTL::Texture* texture = pyramidRef_.valid() ? static_cast<MTL::Texture*>(ctx.texture(pyramidRef_)) : litColour_;
    if (texture == nullptr || rasterTable_ == nullptr || indexedTable_ == nullptr)
        throw std::logic_error("Transparent draw bound without its pyramid texture or argument tables (F16 ticket 26)");
    bindSurfaceTexture(rasterTable_, texture, TF_TEX_PYRAMID); // F16 battery fix F3: the TF_TEXTURES handles
    bindSurfaceTexture(indexedTable_, texture, TF_TEX_PYRAMID);
}

// F16 ticket 27b: the opaque depth copy of the volume fragments' foreground test (directive R20, 23b's interim serving rule).
bool TransparencyPasses::rasterVolumeRequested() const {
    return depthCopy_ != nullptr && (depthCopy_->consumers() & OpaqueDepthCopyState::RasterVolume) != 0u;
}

bool TransparencyPasses::rasterVolumeServable() const {
    return !transparencyNeedsDepthCopy(listBits_, rasterVolumeRequested()) || (depthCopy_ != nullptr && depthCopy_->present());
}

void TransparencyPasses::declareDepthCopyRead(TransparencyDrawRefs& reads) {
    // Keyed by graph-key members only (this pass's, the pyramid's and the copy's presence: engine.cpp's GraphKey), never by the mask.
    reads.depthCopy = pyramidRef_.valid() && depthCopy_ != nullptr && depthCopy_->present() ? depthCopy_->texture() : rg::TextureRef{};
    depthCopyRef_   = reads.depthCopy;
}

void TransparencyPasses::bindDepthCopy(rg::PassContext& ctx) const {
    // drawEncoded() implies litReady(), hence rasterVolumeServable(): a frame whose routed volume needs the copy has it in this graph.
    if (transparencyNeedsDepthCopy(listBits_, rasterVolumeRequested()) && !depthCopyRef_.valid())
        throw std::logic_error("Raster-transport volume draw encoded without the opaque depth copy (F16 ticket 27b, directive R20)");
    MTL::Texture* texture = depthCopyRef_.valid() ? static_cast<MTL::Texture*>(ctx.texture(depthCopyRef_)) : litColour_;
    if (texture == nullptr || rasterTable_ == nullptr || indexedTable_ == nullptr)
        throw std::logic_error("Transparent draw bound without its opaque depth texture or argument tables (F16 ticket 27b)");
    bindSurfaceTexture(rasterTable_, texture, TF_TEX_OPAQUE_DEPTH); // F16 battery fix F3: the TF_TEXTURES handles
    bindSurfaceTexture(indexedTable_, texture, TF_TEX_OPAQUE_DEPTH);
    surfaceDepthTexture_ = texture; // F16 ticket 27c: the particle draw rebinds it in a frame whose routed volume fragments read it
}

} // namespace phosphor
