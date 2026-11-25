#include "platform/metal/transparency_passes.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/render_state_tracker.h"
#include "renderer/transparency_bindings.h"
#include "rendergraph/pass_context.h"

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
}

void TransparencyPasses::requestAll(bool loading) {
    if (handles_.empty()) {
        rasterTable_    = makeTable(context_, TF_BUFFER_BIND_COUNT, TF_TEXTURE_BIND_COUNT, "Transparency arguments");
        compositeTable_ = makeTable(context_, TF_BUFFER_BIND_COUNT, TF_COMPOSITE_TEXTURE_BIND_COUNT, "Transparency composite arguments");
        const std::vector<pipe::PipelineDesc> list = transparencyRequestList();
        for (const pipe::PipelineDesc& d : list) handles_.push_back(pipelines_.request(d, loading));
    }
    if (loading) {
        for (const pipe::PipelineHandle h : handles_) pipelines_.waitReady(h);
    }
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

void TransparencyPasses::prepareFrame(TransparencyFrameFacts facts, const TransparencyFrameParams& params) {
    facts.pipelinesFinal = passReady();
    update(facts);
    regionWidth_  = params.regionWidth;
    regionHeight_ = params.regionHeight;
    paramsAddress_ = present() ? lighting::upload(context_, transparencyParams(params)) : 0;
}

rg::TextureRef TransparencyPasses::addToGraph(rg::RenderGraph& graph, rg::TextureRef hdr, rg::TextureRef depth) {
    hdrIn_ = hdr;
    const TransparencyGraphRefs refs =
        addTransparencyPasses(graph, *this, hdr, depth, [this](rg::PassContext& ctx) { encodeRaster(ctx); },
                              [this](rg::PassContext& ctx) { encodeComposite(ctx); });
    accumulation_ = refs.accumulation;
    return refs.hdr.valid() ? refs.hdr : hdr;
}

void TransparencyPasses::encodeRaster(rg::PassContext& ctx) const {
    // Directive R20: the passes are in the graph only with final pipelines, so a null object here is a bug.
    if (!rasterTable_ || handles_.size() < TRANSPARENCY_BASE_PIPELINES || pipelines_.render(handles_[0]) == nullptr ||
        pipelines_.render(handles_[1]) == nullptr)
        throw std::logic_error("Transparency pass encoded without a table or a final pipeline (directive R20)");
    auto* enc = static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder());
    rasterTable_->setAddress(paramsAddress_, TF_PARAMS);
    enc->setArgumentTable(rasterTable_, MTL::RenderStageTile | MTL::RenderStageVertex | MTL::RenderStageFragment);
    enc->setRenderPipelineState(pipelines_.render(handles_[0]));
    enc->dispatchThreadsPerTile(MTL::Size::Make(OIT_TILE_WIDTH, OIT_TILE_HEIGHT, 1));
    // 09b: winding CCW, the transparent draw(s), winding CW -- between the clear and the resolve (ticket 09b, directive R10)
    enc->setRenderPipelineState(pipelines_.render(handles_[1]));
    metal_state::setViewport(enc, MTL::Viewport{0.0, 0.0, double(regionWidth_), double(regionHeight_), 0.0, 1.0});
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
}

void TransparencyPasses::encodeComposite(rg::PassContext& ctx) const {
    auto* hdr = static_cast<MTL::Texture*>(ctx.texture(hdrIn_));
    auto* acc = static_cast<MTL::Texture*>(ctx.texture(accumulation_));
    if (!hdr || !acc || !compositeTable_ || handles_.size() < TRANSPARENCY_BASE_PIPELINES)
        throw std::logic_error("Transparency composite encoded without a texture, a table or a pipeline (directive R20)");
    compositeTable_->setTexture(hdr->gpuResourceID(), TF_COMPOSITE_HDR);
    compositeTable_->setTexture(acc->gpuResourceID(), TF_COMPOSITE_ACC);
    lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()), pipelines_, handles_[2], compositeTable_,
                       u32(hdr->width()), u32(hdr->height()));
}

} // namespace phosphor
