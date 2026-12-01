// F16 ticket 17: the froxel fog of the lit transparent fragments (shaders/transparency_lit*.metal: fogLookup of shaders/fog_lookup.h at
// the fragment's pixel and view depth while TRANSPARENCY_PARAM_FOG is set) and FOG-1's negative control in the Transparency composite
// (--debug-transparency-corrupt fog-opaque-depth).  The reads of this graph's froxel buffers, this frame's addresses, the bindings of both
// draws (TF_FOG_PARAMS, TF_FOG_INTEGRATED, TF_FOG_CELLS) and those of the composite (plus TF_COMPOSITE_DEPTH).  A translation unit of the
// class (the pattern of transparency_passes_rt.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/atmosphere_passes.h"
#include "platform/metal/lighting_dispatch.h"
#include "renderer/transparency_bindings.h"
#include "rendergraph/pass_context.h"

#include <stdexcept>

namespace phosphor {

// The fog-off stand-in of the composite's three fog slots is one zeroed GPUFogParams: at least as long as one element of each declared
// type (shaders/transparency.metal: constant GPUFogParams&, const device GPUFogIntegrated*, const device GPUFogCell*).
static_assert(sizeof(GPUFogParams) >= sizeof(GPUFogIntegrated) && sizeof(GPUFogParams) >= sizeof(GPUFogCell),
              "the composite's fog stand-in covers one element of every fog slot (F16 ticket 17)");

void TransparencyPasses::declareFogReads(TransparencyDrawRefs& reads, rg::TextureRef depth) {
    // While present with a fog source (fog on, run-constant): the integrated prefix and the filtered injection of this graph, read by the
    // lit fragments at Fragment; under the fog-opaque-depth control the composite also reads them and the scene depth at Dispatch.
    // AtmospherePasses::addToGraph runs before the transparency lane's passes (engine.cpp), so the refs are this graph's; the graph key
    // holds atmosphere_->version() and this module's version().  A pass present for ticket 33b's particles alone reads them too (declared).
    fogRefs_ = {};
    if (fog_ != nullptr && present()) {
        const AtmospherePasses::ReadResources r = fog_->readResources();
        if (!r.fogIntegratedRef.valid() || !r.fogCellsRef.valid() || !depth.valid())
            throw std::logic_error("Transparency fog without this graph's froxel buffers or scene depth (F16 ticket 17)");
        fogRefs_.integrated  = r.fogIntegratedRef;
        fogRefs_.cells       = r.fogCellsRef;
        fogRefs_.opaqueDepth = fogControl_ ? depth : rg::TextureRef{};
    }
    reads.fog = fogRefs_;
}

void TransparencyPasses::prepareFog() {
    // From bindFrame while present: AtmospherePasses::prepareFrame (this frame's GPUFogParams upload) and AtmospherePasses::bindFrame (the
    // frame slot's buffers) ran first (engine.cpp).  Fog off: a zeroed GPUFogParams in this frame's upload ring (lighting::upload, no GPU
    // allocation: rule O7) stands in at the composite's three fog slots (bindCompositeFog), never read (the kernel's params.corrupt test);
    // the lit tables keep 14a's zero buffer (bindFogSlots returns without a fog source).
    fogParams_     = 0;
    fogIntegrated_ = 0;
    fogCells_      = 0;
    if (fog_ == nullptr) {
        fogParams_     = lighting::upload(context_, GPUFogParams{});
        fogIntegrated_ = fogParams_;
        fogCells_      = fogParams_;
        return;
    }
    const AtmospherePasses::ReadResources r = fog_->readResources();
    if (r.fogParams == 0 || r.fogIntegrated == nullptr || r.fogCells == nullptr || !fogRefs_.integrated.valid() || !fogRefs_.cells.valid())
        throw std::logic_error("Transparency fog without this frame's parameters, froxel buffers or graph reads (F16 ticket 17)");
    fogParams_     = r.fogParams;
    fogIntegrated_ = r.fogIntegrated->gpuAddress();
    fogCells_      = r.fogCells->gpuAddress();
}

void TransparencyPasses::bindFogSlots(MTL4::ArgumentTable* table) const {
    if (fog_ == nullptr) return; // fog off: 14a's zero buffer stays at TF_FOG_* (never read: TRANSPARENCY_PARAM_FOG is clear)
    if (table == nullptr || fogParams_ == 0 || fogIntegrated_ == 0 || fogCells_ == 0)
        throw std::logic_error("Transparent draw bound without this frame's froxel fog (F16 ticket 17)");
    table->setAddress(fogParams_, TF_FOG_PARAMS);
    table->setAddress(fogIntegrated_, TF_FOG_INTEGRATED);
    table->setAddress(fogCells_, TF_FOG_CELLS);
}

void TransparencyPasses::bindCompositeFog(rg::PassContext& ctx, MTL::Texture* standIn) const {
    // shaders/transparency.metal reads TF_COMPOSITE_DEPTH and TF_FOG_* only under the fog-opaque-depth control (its params.corrupt test);
    // every declared slot is bound anyway (ticket 20a's rule), each to a resource that covers its declared type: TF_FOG_* to prepareFog's
    // three addresses (with --fog on this frame's GPUFogParams and froxel buffers, the control or not; fog off the zeroed GPUFogParams
    // stand-in), TF_COMPOSITE_DEPTH to the scene depth under the control, else to `standIn` (the accumulation, a 2D float-read texture).
    MTL::Texture* depth = fogRefs_.opaqueDepth.valid() ? static_cast<MTL::Texture*>(ctx.texture(fogRefs_.opaqueDepth)) : standIn;
    if (depth == nullptr || fogParams_ == 0 || fogIntegrated_ == 0 || fogCells_ == 0)
        throw std::logic_error("Transparency composite encoded without its depth or fog bindings (F16 ticket 17)");
    compositeTable_->setTexture(depth->gpuResourceID(), TF_COMPOSITE_DEPTH);
    compositeTable_->setAddress(fogParams_, TF_FOG_PARAMS);
    compositeTable_->setAddress(fogIntegrated_, TF_FOG_INTEGRATED);
    compositeTable_->setAddress(fogCells_, TF_FOG_CELLS);
}

} // namespace phosphor
