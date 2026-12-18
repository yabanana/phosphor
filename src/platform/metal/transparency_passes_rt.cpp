// F16 ticket 15a: the RT pair of TransparencyPasses (shaders/transparency_lit_rt.metal): one lite any-hit shadow ray towards the sun
// centre per transparent fragment while RT is on and --shadows is not off.  The per-slot intersection function tables of the RT
// mesh and indexed pipelines (RtRenderConsumer: rt_alpha_lite at slot 0), the bindings TF_TLAS / TF_IFT / TF_SHADOW and the trace
// reads of the "Transparency" pass at the Fragment stage.  A third translation unit of the class (the pattern of
// transparency_passes_lit.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/rt_consumer.h"
#include "renderer/transparency_bindings.h"

#include <memory>
#include <stdexcept>

namespace phosphor {

void TransparencyPasses::createSunRayTables() {
    // Review F7: the tables need the final pipelines only (no AS resource), so a loading request gets them at the load's wait and
    // no measured frame allocates one; a pair requested in a frame gets them in the frame both its pipelines turn final, before
    // prepareFrame can encode a draw with it.  The tables follow the pair's own pipelines, never litMeshHandle() (ticket 12's
    // --debug-oit-burst replaces it by an unlinked burst pipeline).
    if (rt_ == nullptr) return;
    const LitPipelines* pair = servedLitPipelines(); // F16.46 (WP UNION): the pair the frame draws (a final superset while its own compiles)
    if (pair == nullptr || pipelines_.render(pair->mesh) == nullptr || pipelines_.render(pair->indexed) == nullptr) return;
    if (!rtMesh_) rtMesh_ = std::make_unique<RtRenderConsumer>(context_, pipelines_, *rt_);
    if (!rtIndexed_) rtIndexed_ = std::make_unique<RtRenderConsumer>(context_, pipelines_, *rt_);
    rtMesh_->createTables(pair->mesh);
    rtIndexed_->createTables(pair->indexed);
}

void TransparencyPasses::prepareSunRay(u32 slot) {
    // bindFrame runs after prepareFrame (drawEncoded() is this frame's) and after AccelerationStructures::prepareFrame (the slot's
    // trace resources exist); drawEncoded() implies both RT pipelines final, so createSunRayTables made the tables.
    if (rt_ == nullptr || !drawEncoded()) return;
    // F16 ticket 15a2: a pending shader reload can commit after requestLit made the tables (the capture frame's
    // PipelineCache::waitAllFinal drains between prepareF16Transparency and bindF16Transparency, engine.cpp): remake them for
    // the pipeline objects this frame encodes (RtRenderConsumer::createTables is a no-op while they are current).
    createSunRayTables();
    const LitPipelines* pair = servedLitPipelines(); // F16.46 (WP UNION)
    if (pair == nullptr || !rtMesh_ || !rtIndexed_)
        throw std::logic_error("RT transparent draw encoded without its pair or its intersection function tables (ticket 15a)");
    rtMesh_->prepare(slot, pair->mesh);
    rtIndexed_->prepare(slot, pair->indexed);
}

void TransparencyPasses::bindSunRaySlots(MTL4::ArgumentTable* table, bool indexed) const {
    if (rt_ == nullptr) return; // the lit pair: 14a's zero TF_SHADOW stays, TF_TLAS / TF_IFT stay unbound (never read)
    const RtRenderConsumer* consumer = indexed ? rtIndexed_.get() : rtMesh_.get();
    if (table == nullptr || consumer == nullptr || shadowParams_ == 0)
        throw std::logic_error("RT transparent draw bound without its intersection function table or the shadow parameters (ticket 15a)");
    table->setAddress(shadowParams_, TF_SHADOW);
    consumer->bind(table, TF_TLAS, TF_IFT);
}

void TransparencyPasses::declareSunRayReads(TransparencyDrawRefs& reads) const {
    // Only while present with an active RT backend (review F5: ticket 22's always-present control makes the pass present without a
    // blended instance, and declareTraceReads throws without a graph TLAS).  The graph is rebuilt when the presence flips, rt_ is
    // run-constant and a scene load bumps the RT version of the graph key.  Ticket 33b: an emitter alone also makes the pass present;
    // the reads are then declared and unread, as 09b's surface reads are (the graph is not rebuilt when only wanted() flips).
    if (rt_ == nullptr || !present() || !rt_->active()) return;
    const AccelerationStructures* rt = rt_;
    reads.traceReads = [rt](rg::PassBuilder& b) { rt->declareTraceReads(b, rg::StageFragment); };
}

} // namespace phosphor
