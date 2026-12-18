#include "platform/metal/transparency_passes.h"
#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/mesh_renderer.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/render_state_tracker.h"
#include "platform/metal/scene_renderer.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_composite_math.h"
#include "renderer/particle_draw_rules.h" // F16 ticket 33b: importParticleDrawn
#include "renderer/transparency_bindings.h"
#include "rendergraph/pass_context.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace phosphor {

namespace {

// The probe's pattern (imageblock_probe_pass.cpp): descriptor, bind counts, label, newArgumentTable.
MTL4::ArgumentTable* makeTable(MetalContext& context, u32 buffers, u32 textures, const char* label) {
    MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(buffers);
    d->setMaxTextureBindCount(textures);
    d->setLabel(NS::String::string(label, NS::UTF8StringEncoding));
    NS::Error* error = nullptr;
    MTL4::ArgumentTable* table = context.device()->newArgumentTable(d, &error);
    d->release();
    if (!table) throw std::runtime_error(std::string("Failed to create the argument table ") + label);
    return table;
}

} // namespace

TransparencyPasses::TransparencyPasses(MetalContext& context, PipelineCache& pipelines) : context_(context), pipelines_(pipelines) {}

TransparencyPasses::~TransparencyPasses() {
    context_.waitIdle();
    if (rasterTable_) rasterTable_->release();
    if (compositeTable_) compositeTable_->release();
    if (depthTest_) depthTest_->release();
    if (indexedTable_) indexedTable_->release(); // F16 ticket 13b
    for (MTL::Buffer*& b : counters_) context_.memory().release(b, MemoryCategory::Other); // F16 ticket 10
    releaseLit(); // F16 ticket 14a: the lit fragment's dummy bindings
    releaseParticles(); // F16 ticket 33b: the drawn counters
    if (lag_) context_.memory().release(lag_, MemoryCategory::RenderTargets); // F16 ticket 20b
}

void TransparencyPasses::requestAll(bool loading) {
    if (handles_.empty()) {
        rasterTable_    = makeTable(context_, TF_BUFFER_BIND_COUNT, TF_TEXTURE_BIND_COUNT, "Transparency arguments");
        compositeTable_ = makeTable(context_, TF_BUFFER_BIND_COUNT, TF_COMPOSITE_TEXTURE_BIND_COUNT, "Transparency composite arguments");
        // F16 ticket 13b: ticket 02's indexed argument table (the indexed overflow draw: Vertex, Fragment).
        indexedTable_   = makeTable(context_, TF_BUFFER_BIND_COUNT, TF_TEXTURE_BIND_COUNT, "Transparency indexed arguments");
        // F16 ticket 09b: the transparent draw's depth test against the opaque depth, read-only (pattern
        // direct_lighting_passes.cpp).
        MTL::DepthStencilDescriptor* depthDesc = MTL::DepthStencilDescriptor::alloc()->init();
        depthDesc->setDepthCompareFunction(MTL::CompareFunctionGreaterEqual);
        depthDesc->setDepthWriteEnabled(false);
        depthTest_ = context_.device()->newDepthStencilState(depthDesc);
        depthDesc->release();
        if (!depthTest_) throw std::runtime_error("Failed to create the Transparency depth state");
        // F16 ticket 10: the blending-array counters, one shared buffer of OIT_COUNTER_WORDS words per frame slot (the
        // DecalPasses precedent): zeroed by bindFrame, written by the resolve, read by consume.  Created only here, at the
        // first request (the load of a scene that declares a blended material, or the first activation).
        for (MTL::Buffer*& b : counters_)
            b = context_.memory().newBuffer(static_cast<u64>(OIT_COUNTER_WORDS) * sizeof(u32),
                                            MTL::ResourceStorageModeShared, MemoryCategory::Other, "Transparency counters");
        const std::vector<pipe::PipelineDesc> list = transparencyRequestList(); // F16 ticket 14a: 09a's three (the lit pair: requestLit)
        for (const pipe::PipelineDesc& d : list) handles_.push_back(pipelines_.request(d, loading));
    }
    if (loading) {
        for (const pipe::PipelineHandle h : handles_) pipelines_.waitReady(h);
    }
}

void TransparencyPasses::setListBits(u32 bits) {
    if (bits == 0u || bits == listBits_) return;
    listBits_ = bits; // F16 ticket 14a: selects the drawn lit pair; requestLit, right after it, requests that pair with its loading flag
}

void TransparencyPasses::prewarmLitLoading(u32 featureUnion, u32 listBits) {
    if (listBits == 0u || listBits == listBits_) return;
    const u32 drawn = listBits_;
    listBits_ = listBits;
    requestLit(true, featureUnion); // F16 R7 (third review, finding 1): the pair of `listBits`, a loading request, waited for
    listBits_ = drawn;
    requestLit(true, featureUnion); // the drawn pair again (final: its burst handle and RT tables follow it)
}

bool TransparencyPasses::passReady() const {
    if (handles_.size() < TRANSPARENCY_BASE_PIPELINES || !rasterTable_ || !compositeTable_) return false;
    for (size_t i = 0; i < TRANSPARENCY_BASE_PIPELINES; ++i) {
        const pipe::PipelineHandle h = handles_[i];
        if (!pipelines_.isFinal(h)) return false;
        if (i < 2 ? pipelines_.render(h) == nullptr : pipelines_.compute(h) == nullptr) return false;
    }
    return true;
}

bool TransparencyPasses::passGateReady() const { // F16.46 (WP UNION) review round 3 (LIT): the gate's pass term
    if (handles_.size() < TRANSPARENCY_BASE_PIPELINES || !rasterTable_ || !compositeTable_) return false;
    for (size_t i = 0; i < TRANSPARENCY_BASE_PIPELINES; ++i)
        if (!pipelines_.gateReady(handles_[i])) return false;
    return true;
}

void TransparencyPasses::prepareFrame(TransparencyFrameFacts facts, const TransparencyFrameParams& params) {
    facts.pipelinesFinal = passReady();
    update(facts);
    // F16 ticket 09b: the draw is encoded only when it can be (R20: never a fallback); a present frame without it counts a
    // skipped draw; a frame that wants the pass but encodes no draw (draw skipped, or pass deferred by 09a's pipelines)
    // warns once per episode.
    updateDraw(drawReady());
    if (transparencySkipWarning(wanted(), drawEncoded(), skipWarned_))
        LOG_WARN(
            "Transparent draw skipped: the Transparency pass or its draw is not ready; blended instances are not drawn");
    updateParticleDraw(particleDrawReady()); // F16 ticket 33b: the particle draw is encoded only when it can be (R20), else counted
    regionWidth_  = params.regionWidth;
    regionHeight_ = params.regionHeight;
    reactive_      = params.reactive; // F16 ticket 20a: the composite's rule (the parameter word carries it through transparencyParams)
    updateLag(params); // F16 closure (20b): the reset rule, before the parameter word is built (it carries TRANSPARENCY_PARAM_LAG_RESET)
    TransparencyFrameParams word = params;
    word.lagReset = lagReset_;
    paramsAddress_ = present() ? lighting::upload(context_, prepareLights(word)) : 0; // F16 ticket 14a: light list and lit fields
    shadowParams_  = params.shadowParamsAddress; // F16 ticket 15a: TF_SHADOW of the RT pair (bindSunRaySlots)
}

void TransparencyPasses::updateLag(const TransparencyFrameParams& params) {
    lagWanted_        = params.corrupt == TRANSPARENCY_CORRUPT_LAG || params.corrupt == TRANSPARENCY_CORRUPT_LAG_NO_RESET; // a launch constant (values 10, 16)
    lagResetDisabled_ = params.corrupt == TRANSPARENCY_CORRUPT_LAG_NO_RESET;
    lagReset_         = false;
    if (!lagWanted_ || !present()) {
        lagLast_.carried = false; // this frame's graph has no lag import: a presence gap
        return;
    }
    const TransparencyLagAction action =
        transparencyLagAction(lag_ != nullptr, lag_ ? static_cast<u32>(lag_->width()) : 0u, lag_ ? static_cast<u32>(lag_->height()) : 0u, params.width,
                              params.height, lagLast_, params.regionWidth, params.regionHeight, params.sceneEpoch);
    // The control keeps the target physically valid (a missing or resized one is still created) and disables only the reset rule.
    if (action == TransparencyLagAction::Reallocate || (action == TransparencyLagAction::Identity && !lagResetDisabled_)) {
        lagReset_ = true;
        ++lagResetCount_;
        if (lagResetFrames_.size() < LagResetListMax) lagResetFrames_.push_back(params.frameIndex);
    }
    lagLast_ = {true, params.regionWidth, params.regionHeight, params.sceneEpoch}; // this frame's graph imports the target and writes it
}

rg::TextureRef TransparencyPasses::addToGraph(rg::RenderGraph& graph, rg::TextureRef hdr, rg::TextureRef depth,
                                              const TransparencyDrawRefs& draw) {
    hdrIn_ = hdr;
    // F16 ticket 10: the frame slot's counter buffer, written by the resolve (bound per frame by bindFrame).
    TransparencyDrawRefs reads = draw;
    // F16 ticket 20a: the incoming reactive mask, read and replaced by the composite only while it raises it.
    reads.reactive = reactiveWritten() ? draw.reactive : rg::TextureRef{};
    reactiveIn_    = reads.reactive;
    reads.counters             = present() ? importTransparencyCounters(graph) : rg::BufferRef{};
    countersRef_               = reads.counters;
    // F16 ticket 33b: the frame slot's drawn counter, written by particle_mesh (bound per frame by bindFrame), while the particle draw is in
    // the pass.
    reads.particleDrawn = particlesPresent() ? importParticleDrawn(graph) : rg::BufferRef{};
    particleDrawnRef_   = reads.particleDrawn;
    declareSunRayReads(reads); // F16 ticket 15a: the RT pair's trace reads at the Fragment stage
    declareSunCsmReads(reads); // F16 ticket 15b: the CSM pair's cascade maps at the Fragment stage
    declareLag(graph, depth, reads); // F16 ticket 20b: the lag switch's import and copy
    declareRasterTransportRead(reads); // F16 ticket 26: the opaque colour pyramid, read at the Fragment stage while present
    declareDepthCopyRead(reads); // F16 ticket 27b: the opaque depth copy, read at the Fragment stage while present with the pyramid
    declareFogReads(reads, depth); // F16 ticket 17: this graph's froxel fog (and, under fog-opaque-depth, the scene depth)
    giRefs_  = giReads(); // F16 ticket 16: the DDGI lookup's reads at the Fragment stage (empty without a GI module or presence)
    reads.gi = giRefs_;
    const TransparencyGraphRefs refs =
        addTransparencyPasses(graph, *this, hdr, depth, [this](rg::PassContext& ctx) { encodeRaster(ctx); },
                              [this](rg::PassContext& ctx) { encodeComposite(ctx); }, reads);
    accumulation_ = refs.accumulation;
    reactiveOut_  = refs.reactive; // F16 ticket 20a
    return refs.hdr.valid() ? refs.hdr : hdr;
}

void TransparencyPasses::encodeRaster(rg::PassContext& ctx) const {
    // Directive R20: the passes are in the graph only with final pipelines, so a null object here is a bug.
    if (!rasterTable_ || handles_.size() < TRANSPARENCY_BASE_PIPELINES || pipelines_.render(handles_[0]) == nullptr ||
        pipelines_.render(handles_[1]) == nullptr)
        throw std::logic_error("Transparency pass encoded without a table or a final pipeline (directive R20)");
    auto* enc = static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder());
    rasterTable_->setAddress(paramsAddress_, TF_PARAMS);
    // F16 ticket 10: the frame slot's counters, written by the resolve fragment (TF_COUNTERS; zeroed and bound by
    // bindFrame).
    if (!counters_[frameSlot_]) throw std::logic_error("Transparency pass encoded without its counter buffer (ticket 10)");
    rasterTable_->setAddress(counters_[frameSlot_]->gpuAddress(), TF_COUNTERS);
    enc->setArgumentTable(rasterTable_, MTL::RenderStageTile | MTL::RenderStageVertex | MTL::RenderStageFragment);
    enc->setRenderPipelineState(pipelines_.render(handles_[0]));
    enc->dispatchThreadsPerTile(MTL::Size::Make(OIT_TILE_WIDTH, OIT_TILE_HEIGHT, 1));
    // 09b: winding CCW, the transparent draw(s), winding CW -- between the clear and the resolve (ticket 09b, directive R10)
    if (drawEncoded()) bindDepthCopy(ctx); // F16 ticket 27b: TF_TEX_OPAQUE_DEPTH of both surface draws (the copy, or 14a's dummy colour)
    if (drawEncoded()) bindRasterTransport(ctx); // F16 ticket 26: TF_TEX_PYRAMID of both draws (the pyramid, or 14a's dummy colour)
    if (drawEncoded()) encodeTransparentDraws(enc); // F16 ticket 09b
    if (particleDrawEncoded()) encodeParticleDraw(enc); // F16 ticket 33b: after the surface draws and their winding bracket, before the resolve
    enc->setRenderPipelineState(pipelines_.render(handles_[1]));
    metal_state::setViewport(enc, MTL::Viewport{0.0, 0.0, double(regionWidth_), double(regionHeight_), 0.0, 1.0});
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
}

void TransparencyPasses::encodeComposite(rg::PassContext& ctx) const {
    auto* hdr = static_cast<MTL::Texture*>(ctx.texture(hdrIn_));
    auto* acc = static_cast<MTL::Texture*>(ctx.texture(lagRef_.valid() ? lagRef_ : accumulation_)); // F16 ticket 20b: the lag target under the switch
    if (!hdr || !acc || !compositeTable_ || handles_.size() < TRANSPARENCY_BASE_PIPELINES)
        throw std::logic_error("Transparency composite encoded without a texture, a table or a pipeline (directive R20)");
    compositeTable_->setTexture(hdr->gpuResourceID(), TF_COMPOSITE_HDR);
    compositeTable_->setTexture(acc->gpuResourceID(), TF_COMPOSITE_ACC);
    // F16 ticket 20a: the parameter word (TRANSPARENCY_PARAM_REACTIVE, reactiveLimit) and the two reactive slots.  The flag and the
    // graph come from the same frame's rule; a mismatch would make the kernel write into the slot-4 stand-in.  Without the reactive
    // write the kernel never touches slots 3 and 4: they hold the accumulation and the HDR, so that no declared slot is unbound.
    if (reactiveWritten() != reactiveOut_.valid())
        throw std::logic_error("Transparency composite: the reactive flag and the graph disagree (F16 ticket 20a)");
    auto* reactiveIn  = reactiveOut_.valid() ? static_cast<MTL::Texture*>(ctx.texture(reactiveIn_)) : acc;
    auto* reactiveOut = reactiveOut_.valid() ? static_cast<MTL::Texture*>(ctx.texture(reactiveOut_)) : hdr;
    if (!reactiveIn || !reactiveOut || paramsAddress_ == 0)
        throw std::logic_error("Transparency composite encoded without its reactive textures or parameters (F16 ticket 20a)");
    compositeTable_->setAddress(paramsAddress_, TF_PARAMS);
    compositeTable_->setTexture(reactiveIn->gpuResourceID(), TF_COMPOSITE_REACTIVE_IN);
    compositeTable_->setTexture(reactiveOut->gpuResourceID(), TF_COMPOSITE_REACTIVE_OUT);
    bindCompositeFog(ctx, acc); // F16 ticket 17: TF_COMPOSITE_DEPTH and TF_FOG_* (FOG-1's control, else stand-ins)
    lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()), pipelines_, handles_[2], compositeTable_,
                       u32(hdr->width()), u32(hdr->height()));
}

// --- F16 ticket 09b: the transparent stream ---

bool TransparencyPasses::drawReady() const {
    if (!depthTest_ || !mesh_ || !mesh_->transparentDrawReady()) return false;
    return litReady() && indexedReady(); // F16 ticket 14a: the drawn lit pair and the dummies; 13b: both draws or neither
}

void TransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder* enc) const {
    // drawEncoded() implies drawReady() at prepareFrame and present(), hence this frame's transparent list (directive R20).
    MTL::RenderPipelineState* lit = pipelines_.render(litMeshHandle()); // F16 ticket 14a: the lit fragment's mesh pipeline
    const MTL::GPUAddress args = mesh_ ? mesh_->transparentArgsAddress() : 0;
    if (!lit || !depthTest_ || args == 0)
        throw std::logic_error("Transparent draw encoded without its pipeline, depth state or arguments (directive R20)");
    mesh_->bindTransparentDraw(rasterTable_);
    bindLitSlots(rasterTable_); // F16 ticket 14a: the lit fragment's frame constants, lights and dummy bindings
    bindSunRaySlots(rasterTable_, false); // F16 ticket 15a: TF_TLAS, TF_IFT (the mesh pipeline's table) and TF_SHADOW
    bindSunCsmSlots(rasterTable_); // F16 ticket 15b: TF_SHADOW and the four cascade maps of the CSM pair
    bindGiSlots(rasterTable_); // F16 ticket 16: the probe grid, states and current atlases over 14a's dummies (GI on)
    bindFogSlots(rasterTable_); // F16 ticket 17: TF_FOG_PARAMS, TF_FOG_INTEGRATED, TF_FOG_CELLS over 14a's zero buffer (fog on)
    // Directive R10: the winding is set once before the first transparent draw and restored once after the last; the cull
    // mode is never touched (Metal's default None: back faces reach the fragment, which discards those of single-sided
    // materials). The depth state stays for 09a's resolve: its triangle at z = 1 passes GreaterEqual on every pixel.
    enc->setFrontFacingWinding(MTL::WindingCounterClockwise);
    metal_state::setDepthStencil(enc, depthTest_);
    metal_state::setViewport(enc, MTL::Viewport{0.0, 0.0, double(regionWidth_), double(regionHeight_), 0.0, 1.0});
    if (!indexedEveryFrame_) { // F16 ticket 13b (directive S7): the every-frame ICB replaces the meshlet draw
        enc->setRenderPipelineState(lit);
        uploadSurfaceTextures(rasterTable_); // F16 battery fix F3: TF_TEXTURES, the fragment's texture handles
        enc->setArgumentTable(rasterTable_, MTL::RenderStageObject | MTL::RenderStageMesh | MTL::RenderStageFragment);
        enc->drawMeshThreadgroups(args, MTL::Size::Make(MESHLET_OBJECT_GROUP, 1, 1), MTL::Size::Make(MESHLET_MESH_GROUP, 1, 1));
    }
    // 13b (the indexed draw) encodes here, before the winding is restored; ticket 33b's particle draw follows the bracket (encodeRaster).
    encodeIndexedDraw(enc); // F16 ticket 13b: the indexed overflow draw (OVF-1), inside the CCW bracket
    enc->setFrontFacingWinding(MTL::WindingClockwise);
}

// --- F16 ticket 10: the blending-array counters ---

void TransparencyPasses::bindFrame(MetalGraphExecutor& executor, u32 slot) {
    if (slot >= counters_.size()) throw std::logic_error("Transparency counters: frame slot out of range (ticket 10)");
    frameSlot_     = slot;
    counted_[slot] = present();
    bindParticleFrame(executor, slot); // F16 ticket 33b: zeroes and binds the slot's drawn counter while the particle draw is in the pass
    if (!present()) return;
    if (!counters_[slot] || !countersRef_.valid())
        throw std::logic_error("Transparency pass present without its counter buffer or its graph import (ticket 10)");
    std::memset(counters_[slot]->contents(), 0, counters_[slot]->length());
    executor.bindBuffer(countersRef_, counters_[slot]);
    prepareSunRay(slot); // F16 ticket 15a: the RT pair's per-slot intersection function tables (the slot's AS resources are prepared)
    prepareSunCsm(executor); // F16 ticket 15b: the CSM pair's cascade map textures of the compiled graph
    if (lagRef_.valid()) executor.bindTexture(lagRef_, lag_); // F16 ticket 20b: the same texture every frame
    prepareGi(executor); // F16 ticket 16: this frame's DDGI parameters, states and atlases (GiPasses::bindFrame ran first)
    prepareFog(); // F16 ticket 17: this frame's fog parameters and froxel buffers (AtmospherePasses::bindFrame ran first)
}

void TransparencyPasses::consume(u32 slot) {
    if (slot >= counters_.size()) return;
    const bool counted = counted_[slot] && counters_[slot] != nullptr;
    counted_[slot]     = false;
    const u32* words   = counted ? static_cast<const u32*>(counters_[slot]->contents()) : nullptr;
    recordCounters(counted, words != nullptr ? words[OIT_COUNTER_COVERED] : 0u,
                   words != nullptr ? words[OIT_COUNTER_OVERFLOW] : 0u);
    consumeParticle(slot); // F16 ticket 33b: particles.drawn_last
}

// --- F16 ticket 13b: the indexed overflow draw ---

bool TransparencyPasses::indexedReady() const {
    if (!indexedTable_ || !scene_ || !scene_->icbReady(indexedEveryFrame_)) return false;
    // F16 closure (OIT-5 on the indexed overflow path): the overflow draw executes the transparent order ICB of this frame.
    if (!indexedEveryFrame_ && (!mesh_ || !mesh_->transparentOrderIcbReady())) return false;
    const pipe::PipelineHandle h = litIndexedHandle(); // F16 ticket 14a: the drawn pair's lit indexed pipeline
    return pipelines_.isFinal(h) && pipelines_.render(h) != nullptr;
}

void TransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder* enc) const {
    // R16: the overflow fallback did not serve its skip twin this frame, so an overflow frame draws the blended instances
    // opaque there (13a's warning): the indexed draw is not encoded (never twice).  Directive S7 keeps it (the only transparent
    // draw).  Nothing below has run, so rasterTable_ still holds the Fragment stage for the resolve.
    if (!indexedOverflowAllowed_ && !indexedEveryFrame_) return;
    // drawEncoded() implies indexedReady() at prepareFrame (directive R20): the pipeline is final and the frame's ICB exists.
    MTL::RenderPipelineState* indexed = pipelines_.render(litIndexedHandle()); // F16 ticket 14a: the lit indexed pipeline
    if (!indexed || !scene_ || !indexedTable_ || !depthTest_)
        throw std::logic_error("Indexed transparent draw encoded without its pipeline, scene, table or depth state (directive R20)");
    // Ticket 02's indexed table: the slots the forward pass binds (0, 1, 2, 3, 5, 6) and the parameters (17); 8
    // (TF_INDEXED_ADMITTED) is ticket 12's admission word (bound below), 16 (TF_COUNTERS) is the resolve's.
    scene_->bindIcbInputs(indexedTable_);
    indexedTable_->setAddress(paramsAddress_, TF_PARAMS);
    bindLitSlots(indexedTable_); // F16 ticket 14a: MR_FRAME (the copy), MR_LIGHTS (4) and the dummies, after the forward slots
    bindSunRaySlots(indexedTable_, true); // F16 ticket 15a: TF_TLAS, TF_IFT (the indexed pipeline's table) and TF_SHADOW
    bindSunCsmSlots(indexedTable_); // F16 ticket 15b: TF_SHADOW and the four cascade maps (ICB commands take the encoder's textures)
    bindGiSlots(indexedTable_); // F16 ticket 16: the probe grid, states and current atlases over 14a's dummies (GI on)
    bindFogSlots(indexedTable_); // F16 ticket 17: the same three buffers (ICB commands inherit the encoder's buffers)
    mesh_->bindTransparentAdmission(indexedTable_); // F16 ticket 12: slot 8, the cap's admission words (transparency_vs)
    uploadSurfaceTextures(indexedTable_); // F16 battery fix F3: TF_TEXTURES (ICB commands inherit the encoder's buffers)
    // Directives N9 / R10: no winding (the caller's CCW bracket) and no cull mode (Metal's default None); the depth state and
    // the region viewport are the mesh draw's (tracked: no redundant call).
    const MTL::Viewport region{0.0, 0.0, double(regionWidth_), double(regionHeight_), 0.0, 1.0};
    // F16 closure (OIT-5 on the indexed overflow path): an overflow frame draws the transparent instances in the transparent
    // list's order (back to front; slot order where the list keeps it) through the transparent order ICB that
    // transparent_order_write rewrote this frame, not in the F5 ICB's (class, bucket, slot) order, so a coherent stream merges
    // its rows beyond four fragments exactly as on the meshlet path.  Directive S7's every-frame ICB keeps 13b's execution.
    // F16 closure (OIT5, second review: guard = detection, bound proven): the order ICB alone -- its commands are a CPU bound proven
    // >= the frame's ordered pairs (renderer/transparent_list.h transparentOrderBound); a frame short of it (only the ocount control)
    // draws no transparent instance here and fails loudly (transparency.order_shortfall_frames, WARN, self-checks): no F5-ICB fallback.
    if (indexedEveryFrame_)
        scene_->encodeIcb(enc, indexed, depthTest_, indexedTable_, region, true);
    else
        mesh_->encodeTransparentOrderIcb(enc, indexed, depthTest_, indexedTable_, region);
    // Ticket 10: the resolve reads TF_COUNTERS from the table bound at the Fragment stage and the indexed table leaves slot
    // 16 unbound, so the Transparency arguments go back to the Fragment stage before the resolve's pipeline state.
    enc->setArgumentTable(rasterTable_, MTL::RenderStageFragment);
}

// --- F16 battery fix F3: the surface fragments' texture handle table (TF_TEXTURES) ---

void TransparencyPasses::bindSurfaceTexture(MTL4::ArgumentTable* table, MTL::Texture* texture, u32 slot) const {
    SurfaceTextureHandles* handles =
        table != nullptr && table == rasterTable_ ? &rasterSurfaceTextures_ : table != nullptr && table == indexedTable_ ? &indexedSurfaceTextures_ : nullptr;
    if (handles == nullptr || texture == nullptr || slot >= TF_TEXTURE_BIND_COUNT)
        throw std::logic_error("Surface texture bound without a transparency argument table, a texture or a valid slot (F16 battery fix F3)");
    (*handles)[slot] = texture->gpuResourceID();
}

void TransparencyPasses::uploadSurfaceTextures(MTL4::ArgumentTable* table) const {
    static_assert(sizeof(MTL::ResourceID) == 8 && sizeof(SurfaceTextureHandles) == TF_TEXTURE_BIND_COUNT * 8,
                  "TF_TEXTURES handle table ABI (shaders/transparency_shading.h, TransparencySurfaceTextures)");
    const SurfaceTextureHandles* handles =
        table != nullptr && table == rasterTable_ ? &rasterSurfaceTextures_ : table != nullptr && table == indexedTable_ ? &indexedSurfaceTextures_ : nullptr;
    if (handles == nullptr)
        throw std::logic_error("Surface texture handles uploaded for an unknown argument table (F16 battery fix F3)");
    // Textures 1..8 (TF_TEX_IRRADIANCE .. TF_TEX_OPAQUE_DEPTH) are bound every frame before the draw (14a's dummies, then 15b, 16,
    // 26, 27b); slots 0 and 9 are never read by a surface fragment.
    for (u32 slot = TF_TEX_IRRADIANCE; slot <= TF_TEX_OPAQUE_DEPTH; ++slot)
        if ((*handles)[slot]._impl == 0)
            throw std::logic_error("Surface draw encoded with an unbound texture handle (F16 battery fix F3, directive R20)");
    table->setAddress(lighting::upload(context_, *handles), TF_TEXTURES);
}

// --- F16 ticket 20b: --debug-transparency-corrupt lag (decision 04's one-frame lag of the transparent composite) ---

void TransparencyPasses::declareLag(rg::RenderGraph& graph, rg::TextureRef depth, TransparencyDrawRefs& reads) {
    lagRef_ = {};
    if (!lagWanted_ || !present()) return;
    const rg::TextureDesc d = graph.resources().at(depth.resource).texture; // the accumulation's size (addTransparencyPasses)
    // Only a missing target or a real size change allocates (updateLag decided the same from this frame's parameters, and the composite reads the
    // identity of the new target either way); a same-size target that holds a stale accumulation is not touched here: the composite does not read it.
    if (!lag_ || static_cast<u32>(lag_->width()) != d.width || static_cast<u32>(lag_->height()) != d.height) {
        if (lag_) context_.memory().release(lag_, MemoryCategory::RenderTargets);
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, d.width, d.height, false);
        desc->setStorageMode(MTL::StorageModeShared);
        desc->setUsage(MTL::TextureUsageShaderRead);
        lag_ = context_.memory().newTexture(desc, MemoryCategory::RenderTargets, "Transparency lag");
        if (!lag_) throw std::runtime_error("Failed to allocate the Transparency lag target (F16 ticket 20b)");
        // Cleared once, before any GPU use, to the identity composite: the first frame after an allocation applies no row.
        const std::vector<u16> identity = transparencyLagIdentityRow(d.width);
        for (u32 y = 0; y < d.height; ++y)
            lag_->replaceRegion(MTL::Region::Make2D(0, y, d.width, 1), 0, identity.data(), static_cast<NS::UInteger>(d.width) * 8u);
    }
    reads.lag     = importTransparencyLag(graph, d.width, d.height);
    reads.lagCopy = [this](rg::PassContext& ctx) { encodeLagCopy(ctx); };
    lagRef_       = reads.lag;
}

void TransparencyPasses::encodeLagCopy(rg::PassContext& ctx) const {
    auto* acc = static_cast<MTL::Texture*>(ctx.texture(accumulation_));
    auto* lag = static_cast<MTL::Texture*>(ctx.texture(lagRef_));
    if (!acc || !lag || acc->width() != lag->width() || acc->height() != lag->height())
        throw std::logic_error("Transparency lag copy encoded without its two textures of one size (F16 ticket 20b)");
    static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder())->copyFromTexture(acc, lag);
}

} // namespace phosphor
