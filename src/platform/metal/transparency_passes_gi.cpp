// F16 ticket 16: the DDGI irradiance of the lit transparent fragments (shaders/transparency_lit.metal and its _vc, RT and CSM twins:
// giIrradiance of this frame's probe atlas at the fragment's world position and geometric normal while TRANSPARENCY_PARAM_GI is set).
// The reads of the "Transparency" pass at the Fragment stage and this frame's bindings over 14a's dummies.  The sixth translation unit
// of the class (.cpp, _lit, _particles, _rt, _csm, _gi; the pattern of transparency_passes_rt.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/gi_passes.h"
#include "platform/metal/metal_graph_executor.h"
#include "renderer/transparency_bindings.h"

#include <stdexcept>

namespace phosphor {

TransparencyGiRefs TransparencyPasses::giReads() const {
    // While present (the graph holds the pass; with ticket 33b an emitter alone makes it present: the reads are then declared without
    // a surface draw, a dependency and no binding).  GiPasses::addToGraph runs before the transparency lane's passes (engine.cpp), so
    // the refs are this graph's; the graph key holds gi_->version() and this module's version().
    if (gi_ == nullptr || !present()) return {};
    const GiPasses::ReadResources r = gi_->readResources();
    if (!r.stateRef.valid() || !r.irradiance.valid() || !r.moments.valid())
        throw std::logic_error("Transparency DDGI lookup without this graph's probe states or atlases (F16 ticket 16)");
    return TransparencyGiRefs{r.stateRef, r.irradiance, r.moments};
}

void TransparencyPasses::prepareGi(MetalGraphExecutor& executor) {
    // bindFrame runs after prepareFrame (drawEncoded() is this frame's), GiPasses::prepareFrame (this frame's parameter upload) and
    // GiPasses::bindFrame (this frame's physical atlases: the previous / current pair swaps every frame).
    if (gi_ == nullptr || !drawEncoded()) return;
    const GiPasses::ReadResources r = gi_->readResources();
    if (r.states == nullptr || r.params == 0 || !giRefs_.irradiance.valid() || !giRefs_.moments.valid())
        throw std::logic_error("Transparent draw with the DDGI lookup but without its parameters, states or graph reads (F16 ticket 16)");
    giParams_     = r.params;
    giStates_     = r.states->gpuAddress();
    giIrradiance_ = executor.texture(giRefs_.irradiance.resource);
    giMoments_    = executor.texture(giRefs_.moments.resource);
    if (giIrradiance_ == nullptr || giMoments_ == nullptr)
        throw std::logic_error("Transparent draw with the DDGI lookup but the atlases are not bound this frame (F16 ticket 16)");
}

void TransparencyPasses::bindGiSlots(MTL4::ArgumentTable* table) const {
    if (gi_ == nullptr) return; // GI off: 14a's dummies stay (never read: TRANSPARENCY_PARAM_GI is clear)
    if (table == nullptr || giParams_ == 0 || giStates_ == 0 || giIrradiance_ == nullptr || giMoments_ == nullptr)
        throw std::logic_error("Transparent draw bound without the DDGI parameters, states or atlases (F16 ticket 16)");
    table->setAddress(giParams_, TF_PROBE_GRID);
    table->setAddress(giStates_, TF_PROBE_STATES);
    bindSurfaceTexture(table, giIrradiance_, TF_TEX_IRRADIANCE); // F16 battery fix F3: the TF_TEXTURES handles
    bindSurfaceTexture(table, giMoments_, TF_TEX_MOMENTS);
}

} // namespace phosphor
