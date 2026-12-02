// F16 ticket 15b: the CSM pair of TransparencyPasses (shaders/transparency_lit_csm.metal): the hard comparison of each transparent
// fragment with the CSM cascade depth maps while --shadows csm runs without RT.  The four maps of the frame graph (the lane hands
// ShadowPasses::readResources().maps over), their textures once the graph is compiled, the bindings TF_SHADOW / TF_TEX_CASCADE0..3 and
// the reads of the "Transparency" pass at the Fragment stage.  A fourth translation unit of the class (the pattern of
// transparency_passes_rt.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/metal_graph_executor.h"
#include "renderer/transparency_bindings.h"

#include <stdexcept>

namespace phosphor {

void TransparencyPasses::declareSunCsmReads(TransparencyDrawRefs& reads) {
    // Only while present with the CSM pair (addToGraph runs only while present: the lane's rule).  The graph is rebuilt when the
    // presence flips and sunCsm() is run-constant, so the maps kept here are those of the graph bindFrame binds.  A pass present for
    // ticket 33b's particles alone reads them too (no surface draw binds them; declared).
    csmRefs_ = {};
    if (sunCsm() && present()) {
        for (const rg::TextureRef& map : reads.cascadeMaps)
            if (!map.valid()) throw std::logic_error("CSM transparent pair without the four cascade maps of this graph (ticket 15b)");
        csmRefs_ = reads.cascadeMaps;
    }
    reads.cascadeMaps = csmRefs_;
}

void TransparencyPasses::prepareSunCsm(const MetalGraphExecutor& executor) {
    // bindFrame runs after this frame's graph compile (Engine::buildFrameGraph): the maps are textures of the compiled graph.
    csmMaps_ = {};
    if (!sunCsm() || !drawEncoded()) return;
    for (u32 i = 0; i < 4u; ++i) {
        if (!csmRefs_[i].valid()) throw std::logic_error("CSM transparent draw encoded without its cascade maps (ticket 15b)");
        csmMaps_[i] = executor.texture(csmRefs_[i].resource);
        if (csmMaps_[i] == nullptr) throw std::logic_error("CSM transparent draw encoded without a cascade map texture (ticket 15b)");
    }
}

void TransparencyPasses::bindSunCsmSlots(MTL4::ArgumentTable* table) const {
    if (!sunCsm()) return; // the lit pair: 14a's zero TF_SHADOW and dummy maps stay; the RT pair: 15a's TF_SHADOW
    if (table == nullptr || shadowParams_ == 0 || csmMaps_[0] == nullptr || csmMaps_[1] == nullptr || csmMaps_[2] == nullptr ||
        csmMaps_[3] == nullptr)
        throw std::logic_error("CSM transparent draw bound without the shadow parameters or the cascade maps (ticket 15b)");
    table->setAddress(shadowParams_, TF_SHADOW);
    bindSurfaceTexture(table, csmMaps_[0], TF_TEX_CASCADE0); // F16 battery fix F3: the TF_TEXTURES handles
    bindSurfaceTexture(table, csmMaps_[1], TF_TEX_CASCADE1);
    bindSurfaceTexture(table, csmMaps_[2], TF_TEX_CASCADE2);
    bindSurfaceTexture(table, csmMaps_[3], TF_TEX_CASCADE3);
}

} // namespace phosphor
