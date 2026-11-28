// F16 ticket 26: the raster transport of TransparencyPasses -- the opaque colour pyramid (ticket 23) that a lit pair samples while its
// list bits carry TRANSPARENCY_RASTER_TRANSPORT (shaders/transparency_shading.h, transparencyRowAt): the serving rule (directive R20)
// and the BLEND gate's term (brief 22's "Consequences"), the Fragment read of the "Transparency" pass and the TF_TEX_PYRAMID binding of
// both draws (the pyramid, or 14a's 1x1 dummy colour on a frame that samples none).  A fourth translation unit of the class (the
// pattern of transparency_passes_rt.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/opaque_pyramid.h"
#include "renderer/transparency_bindings.h"
#include "rendergraph/pass_context.h"

#include <stdexcept>

namespace phosphor {

bool TransparencyPasses::rasterTransportServable() const {
    return !transparencyNeedsPyramid(listBits_) || (pyramid_ != nullptr && pyramid_->present());
}

bool TransparencyPasses::rasterTransportReadyFor(u32 listBits) const {
    return !transparencyNeedsPyramid(listBits) || (pyramid_ != nullptr && pyramid_->pipelinesFinal());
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
    rasterTable_->setTexture(texture->gpuResourceID(), TF_TEX_PYRAMID);
    indexedTable_->setTexture(texture->gpuResourceID(), TF_TEX_PYRAMID);
}

} // namespace phosphor
