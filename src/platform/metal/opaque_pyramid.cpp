#include "platform/metal/opaque_pyramid.h"
#include "platform/metal/pipeline_cache.h"
#include "rendergraph/pass_context.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

constexpr u64 kParamStride = 256; // one parameter entry per level, as the Hi-Z builder

pipe::PipelineDesc kernelDesc(const char* function) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = function;
    d.functions = {function, "", ""};
    return d;
}

MTL::Size groups(u32 width, u32 height) {
    return MTL::Size::Make((width + kOpaquePyramidGroup - 1) / kOpaquePyramidGroup, (height + kOpaquePyramidGroup - 1) / kOpaquePyramidGroup, 1);
}

} // namespace

OpaquePyramid::OpaquePyramid(MetalContext& context, PipelineCache& pipelines) : context_(context), pipelines_(pipelines) {}

OpaquePyramid::~OpaquePyramid() {
    context_.waitIdle();
    // With no requester (every existing run) the table was never created: nothing to release.  No buffer is owned.
    if (table_) table_->release();
}

void OpaquePyramid::setRequested(bool requested) {
    requested_ = requested;
    if (!requested || table_ != nullptr) return;
    // The first frame with a requester: the table and the two pipeline requests (R20: never at start-up, never again).
    MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(1);
    d->setMaxTextureBindCount(2);
    d->setLabel(NS::String::string("Opaque colour pyramid arguments", NS::UTF8StringEncoding));
    NS::Error* error = nullptr;
    table_ = context_.device()->newArgumentTable(d, &error);
    d->release();
    if (!table_) throw std::runtime_error("Failed to create the opaque colour pyramid argument table");
    level0_ = pipelines_.request(kernelDesc("opaque_pyramid_level0"));
    reduce_ = pipelines_.request(kernelDesc("opaque_pyramid_reduce"));
}

void OpaquePyramid::prewarm(bool loading) {
    // F16 ticket 26: the two pipelines only (no table, no request, no pass); setRequested's later requests return these handles.
    if (level0_ == pipe::INVALID_PIPELINE) level0_ = pipelines_.request(kernelDesc("opaque_pyramid_level0"), loading);
    if (reduce_ == pipe::INVALID_PIPELINE) reduce_ = pipelines_.request(kernelDesc("opaque_pyramid_reduce"), loading);
    if (!loading) return;
    pipelines_.waitReady(level0_);
    pipelines_.waitReady(reduce_);
}

bool OpaquePyramid::pipelinesFinal() const {
    return level0_ != pipe::INVALID_PIPELINE && reduce_ != pipe::INVALID_PIPELINE && pipelines_.isFinal(level0_) && pipelines_.isFinal(reduce_);
}

bool OpaquePyramid::pipelinesGateReady() const { // F16.46 (WP UNION) review round 3 (LIT): the gate's term (the presence stays final-only)
    return pipelines_.gateReady(level0_) && pipelines_.gateReady(reduce_);
}

void OpaquePyramid::prepareFrame(u32 width, u32 height, u32 corrupt) {
    const bool final = pipelinesFinal(); // F16 ticket 26: one rule for the presence and the BLEND gate's pyramid term
    update(requested_, final, width, height);
    if (!present()) return;
    // One parameter entry per level in one per-frame slice (a resize or a corruption switch never rewrites a buffer in flight).
    const u32 count  = levels();
    auto      upload = context_.frameUploads().allocate(static_cast<u64>(count) * kParamStride);
    for (u32 level = 0; level < count; ++level) {
        const GPUOpaquePyramidParams param = opaquePyramidParam(width, height, level, corrupt);
        std::memcpy(upload.cpu + static_cast<u64>(level) * kParamStride, &param, sizeof(param));
    }
    paramsAddress_ = upload.gpu;
}

void OpaquePyramid::addToGraph(rg::RenderGraph& graph, rg::TextureRef source) {
    pyramid_ = {};
    pyramid_ = addOpaquePyramidPass(graph, *this, source, [this, source](rg::PassContext& ctx) { encode(ctx, source); });
}

void OpaquePyramid::encode(rg::PassContext& ctx, rg::TextureRef source) {
    auto* hdr     = static_cast<MTL::Texture*>(ctx.texture(source));
    auto* pyramid = static_cast<MTL::Texture*>(ctx.texture(pyramid_));
    auto* level0  = pipelines_.compute(level0_);
    auto* reduce  = pipelines_.compute(reduce_);
    if (!hdr || !pyramid || !level0 || !reduce) throw std::runtime_error("Opaque colour pyramid has a missing texture or pipeline");
    const MTL::Size threads = MTL::Size::Make(kOpaquePyramidGroup, kOpaquePyramidGroup, 1);
    auto*           enc     = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    // Level 0: the source at texture 0, the pyramid at texture 1.
    table_->setAddress(paramsAddress_, 0);
    table_->setTexture(hdr->gpuResourceID(), 0);
    table_->setTexture(pyramid->gpuResourceID(), 1);
    enc->setComputePipelineState(level0);
    enc->setArgumentTable(table_);
    enc->dispatchThreadgroups(groups(width(), height()), threads);
    // The pyramid is its own source from here on (other mip levels, the Hi-Z arrangement): one barrier and one table re-set per level.
    table_->setTexture(pyramid->gpuResourceID(), 0);
    enc->setComputePipelineState(reduce);
    const u32 count = levels();
    for (u32 level = 1; level < count; ++level) {
        enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
        table_->setAddress(paramsAddress_ + static_cast<u64>(level) * kParamStride, 0);
        enc->setArgumentTable(table_);
        enc->dispatchThreadgroups(groups(opaquePyramidLevelSize(width(), level), opaquePyramidLevelSize(height(), level)), threads);
    }
}

} // namespace phosphor
