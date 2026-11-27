// F16 ticket 33b: the particle draw of TransparencyPasses (shaders/particles_raster.metal): its pipeline (final-only, directive R20), the
// drawn counters (TF_PARTICLE_DRAWN, one shared buffer per frame slot: ticket 10's counter pattern) and the encoding after the surface draws,
// before the resolve.  A third translation unit of the class (the pattern of transparency_passes_lit.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/render_state_tracker.h"
#include "renderer/meshlet_layout.h"
#include "renderer/particle_draw_layout.h"
#include "renderer/particle_draw_rules.h"
#include "renderer/transparency_bindings.h"

#include <cstring>
#include <stdexcept>

namespace phosphor {

void TransparencyPasses::requestParticles(bool loading) {
    requestAll(loading); // 09a's three and the tables: an emitter-only scene has no other request site
    if (particleMesh_ == pipe::INVALID_PIPELINE) {
        // Created at the first request (the load of a scene with an emitter, or the first emitter at run time): never without one.
        for (MTL::Buffer*& b : particleDrawn_) {
            b = context_.memory().newBuffer(static_cast<u64>(PARTICLE_DRAWN_WORDS) * sizeof(u32), MTL::ResourceStorageModeShared,
                                            MemoryCategory::Other, "Particle drawn counter");
            if (!b) throw std::runtime_error("Failed to create the particle drawn counter (F16 ticket 33b)");
            std::memset(b->contents(), 0, b->length());
        }
        particleMesh_ = pipelines_.request(particleDrawMeshDesc(), loading);
    }
    if (loading) pipelines_.waitReady(particleMesh_);
}

bool TransparencyPasses::particleDrawReady() const {
    if (!particleSource_ || !depthTest_ || !rasterTable_ || particleMesh_ == pipe::INVALID_PIPELINE) return false;
    for (const MTL::Buffer* b : particleDrawn_)
        if (b == nullptr) return false;
    return pipelines_.isFinal(particleMesh_) && pipelines_.render(particleMesh_) != nullptr;
}

void TransparencyPasses::encodeParticleDraw(MTL4::RenderCommandEncoder* enc) const {
    // particleDrawEncoded() implies particleDrawReady() at prepareFrame and particlesPresent(), i.e. ParticlePasses::present(): this frame's
    // "Particle step" (and "Particle order") wrote the pool, the draw-order list and "Particle draw arguments" in this graph (R20).
    MTL::RenderPipelineState* pso = pipelines_.render(particleMesh_);
    const ParticlePasses::DrawBindings b = particleSource_ ? particleSource_->drawBindings() : ParticlePasses::DrawBindings{};
    MTL::Buffer* const drawn = particleDrawn_[frameSlot_];
    if (!enc || !pso || !depthTest_ || !drawn || litFrameAddress_ == 0 || b.pool == 0 || b.order == 0 || b.args == 0 || b.range == 0 ||
        b.params == 0 || b.emitters == 0)
        throw std::logic_error("Particle draw encoded without its pipeline, depth state, counter, frame constants or particle bindings "
                               "(directive R20, F16 ticket 33b)");
    rasterTable_->setAddress(litFrameAddress_, MR_FRAME); // view and viewProjection of this frame (14a's copy or the scene renderer's record)
    rasterTable_->setAddress(b.pool, TF_PARTICLE_POOL);
    rasterTable_->setAddress(b.lit != 0 ? b.lit : b.pool, TF_PARTICLE_LIT); // F16 ticket 35a: read only for a lit emitter (the pool stands in, never read)
    rasterTable_->setAddress(b.order, TF_PARTICLE_ORDER);
    rasterTable_->setAddress(b.params, TF_PARTICLE_PARAMS);
    rasterTable_->setAddress(b.emitters, TF_PARTICLE_EMITTERS);
    rasterTable_->setAddress(b.range, TF_PARTICLE_DRAW_RANGE);
    rasterTable_->setAddress(drawn->gpuAddress(), TF_PARTICLE_DRAWN);
    // Directive R10: no winding and no cull mode (quads with culling off do not depend on the facing); the depth state (GreaterEqual, no
    // write) and the region viewport are the surface draw's when it ran this frame (tracked: no redundant call).
    metal_state::setDepthStencil(enc, depthTest_);
    metal_state::setViewport(enc, MTL::Viewport{0.0, 0.0, double(regionWidth_), double(regionHeight_), 0.0, 1.0});
    enc->setRenderPipelineState(pso);
    enc->setArgumentTable(rasterTable_, MTL::RenderStageObject | MTL::RenderStageMesh | MTL::RenderStageFragment);
    enc->drawMeshThreadgroups(b.args, MTL::Size::Make(0, 0, 0), MTL::Size::Make(PARTICLE_GROUP, 1, 1));
}

void TransparencyPasses::bindParticleFrame(MetalGraphExecutor& executor, u32 slot) {
    particleCounted_[slot] = particleDrawEncoded();
    if (!particlesPresent()) return;
    MTL::Buffer* const drawn = particleDrawn_[slot];
    if (!drawn || !particleDrawnRef_.valid())
        throw std::logic_error("Particle draw present without its drawn counter or its graph import (F16 ticket 33b)");
    std::memset(drawn->contents(), 0, drawn->length());
    executor.bindBuffer(particleDrawnRef_, drawn);
}

void TransparencyPasses::consumeParticle(u32 slot) {
    if (slot >= particleCounted_.size()) return;
    const bool counted     = particleCounted_[slot] && particleDrawn_[slot] != nullptr;
    particleCounted_[slot] = false;
    particleDrawnLast_     = counted ? static_cast<const u32*>(particleDrawn_[slot]->contents())[0] : 0u;
}

void TransparencyPasses::releaseParticles() {
    for (MTL::Buffer*& b : particleDrawn_) {
        context_.memory().release(b, MemoryCategory::Other);
        b = nullptr;
    }
}

} // namespace phosphor
