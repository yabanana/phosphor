#include "platform/metal/opaque_depth_copy.h"
#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/pipeline_cache.h"
#include "rendergraph/pass_context.h"

#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

constexpr u32 kGroup = 16; // threadgroup edge of opaque_depth_copy (16x16, shaders/opaque_depth_copy.metal)

pipe::PipelineDesc copyDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = "Opaque depth copy";
    d.functions = {"opaque_depth_copy", "", ""};
    return d;
}

} // namespace

OpaqueDepthCopy::OpaqueDepthCopy(MetalContext& context, PipelineCache& pipelines) : context_(context), pipelines_(pipelines) {}

OpaqueDepthCopy::~OpaqueDepthCopy() {
    context_.waitIdle();
    // With no consumer (every existing run) the table was never created: nothing to release.
    if (table_) table_->release();
    context_.memory().release(checkDepth_, MemoryCategory::Other);
    context_.memory().release(checkCopy_, MemoryCategory::Other);
}

void OpaqueDepthCopy::setConsumers(u32 mask) {
    mask_ = mask;
    if (mask == 0 || table_ != nullptr) return;
    // The first frame with a consumer: the table and the pipeline request (R20: never at start-up, never again).
    MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(1);
    d->setMaxTextureBindCount(2);
    d->setLabel(NS::String::string("Opaque depth copy arguments", NS::UTF8StringEncoding));
    NS::Error* error = nullptr;
    table_ = context_.device()->newArgumentTable(d, &error);
    d->release();
    if (!table_) throw std::runtime_error("Failed to create the opaque depth copy argument table");
    pipeline_ = pipelines_.request(copyDesc());
}

void OpaqueDepthCopy::prewarm(bool loading) {
    // F16 ticket 27b: the pipeline only (no table, no consumer, no pass); setConsumers' later request returns this handle.
    if (pipeline_ == pipe::INVALID_PIPELINE) pipeline_ = pipelines_.request(copyDesc(), loading);
    if (loading) pipelines_.waitReady(pipeline_);
}

bool OpaqueDepthCopy::pipelinesFinal() const { return pipeline_ != pipe::INVALID_PIPELINE && pipelines_.isFinal(pipeline_); }
bool OpaqueDepthCopy::pipelinesGateReady() const { return pipelines_.gateReady(pipeline_); } // F16.46 review round 3 (LIT)

void OpaqueDepthCopy::prepareFrame(u32 width, u32 height, bool checkFrame) {
    checkEncoded_ = false;
    const bool final = pipelinesFinal(); // F16 ticket 27b: one rule with the load prewarm
    update(mask_, final, checkFrame, width, height);
    // Rule O7 (closure attempt 7, WP EXCL): the --debug-opaque-depth readback is allocated on the first frame the check is enabled (its
    // Debug bit) and again only when the backing size changes, never lazily at the graph build of the first check frame (frame 3).
    if ((mask_ & Debug) != 0u && width != 0u && height != 0u && (!checkDepth_ || checkWidth_ != width || checkHeight_ != height)) {
        context_.memory().release(checkDepth_, MemoryCategory::Other);
        context_.memory().release(checkCopy_, MemoryCategory::Other);
        checkWidth_  = width;
        checkHeight_ = height;
        const u64 bytes = static_cast<u64>(checkWidth_) * checkHeight_ * 4u;
        checkDepth_ = context_.memory().newBuffer(bytes, MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                                  "Opaque depth copy check depth");
        checkCopy_  = context_.memory().newBuffer(bytes, MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                                  "Opaque depth copy check copy");
        if (!checkDepth_ || !checkCopy_) throw std::runtime_error("Opaque depth copy check readback allocation failed");
    }
    if (!present()) return;
    // The extent, a per-frame upload read as `constant uint2&` at buffer slot 0 (the pattern of LinearCapture::prepareFrame).
    const std::array<u32, 2> extent{width, height};
    auto upload = context_.frameUploads().allocate(sizeof(extent));
    std::memcpy(upload.cpu, extent.data(), sizeof(extent));
    extentAddress_ = upload.gpu;
}

rg::TextureRef OpaqueDepthCopy::addToGraph(rg::RenderGraph& graph, rg::TextureRef source, rg::TextureRef finalDepth) {
    copy_ = {};
    if (!present()) return {};
    // prepareFrame allocated the readback at this frame's extent (the check frame's Debug bit is set by then).
    if (checkPresent() && (!checkDepth_ || checkWidth_ != width() || checkHeight_ != height()))
        throw std::runtime_error("Opaque depth copy check readback does not match the frame extent");
    copy_ = addOpaqueDepthCopyPasses(
        graph, *this, source, finalDepth, [this, source](rg::PassContext& ctx) { encodeCopy(ctx, source); },
        [this, finalDepth](rg::PassContext& ctx) { encodeCheck(ctx, finalDepth); });
    return copy_;
}

void OpaqueDepthCopy::encodeCopy(rg::PassContext& ctx, rg::TextureRef source) {
    auto* depth = static_cast<MTL::Texture*>(ctx.texture(source));
    auto* copy  = static_cast<MTL::Texture*>(ctx.texture(copy_));
    auto* state = pipelines_.compute(pipeline_);
    if (!depth || !copy || !state) throw std::runtime_error("Opaque depth copy has a missing texture or pipeline");
    table_->setAddress(extentAddress_, 0);
    table_->setTexture(depth->gpuResourceID(), 0);
    table_->setTexture(copy->gpuResourceID(), 1);
    auto* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    enc->setComputePipelineState(state);
    enc->setArgumentTable(table_);
    enc->dispatchThreadgroups(MTL::Size::Make((width() + kGroup - 1) / kGroup, (height() + kGroup - 1) / kGroup, 1),
                              MTL::Size::Make(kGroup, kGroup, 1));
}

void OpaqueDepthCopy::encodeCheck(rg::PassContext& ctx, rg::TextureRef finalDepth) {
    if (!checkDepth_ || !checkCopy_) throw std::runtime_error("Opaque depth copy check has no readback buffer");
    auto* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    const u64 rowBytes = static_cast<u64>(checkWidth_) * 4u;
    const u64 imageBytes = rowBytes * checkHeight_;
    // The depth first, then the copy: two plain texture-to-buffer copies, independent of the compute kernel under test.
    enc->copyFromTexture(static_cast<MTL::Texture*>(ctx.texture(finalDepth)), 0, 0, MTL::Origin::Make(0, 0, 0),
                         MTL::Size::Make(checkWidth_, checkHeight_, 1), checkDepth_, 0, rowBytes, imageBytes);
    enc->copyFromTexture(static_cast<MTL::Texture*>(ctx.texture(copy_)), 0, 0, MTL::Origin::Make(0, 0, 0),
                         MTL::Size::Make(checkWidth_, checkHeight_, 1), checkCopy_, 0, rowBytes, imageBytes);
    checkEncoded_ = true;
}

u64 OpaqueDepthCopy::compareCheck() const {
    if (!checkDepth_ || !checkCopy_) return 0;
    const auto* depth = static_cast<const u32*>(checkDepth_->contents());
    const auto* copy  = static_cast<const u32*>(checkCopy_->contents());
    if (!depth || !copy) throw std::runtime_error("Opaque depth copy check buffers have no CPU contents");
    return countWordMismatches(depth, copy, static_cast<u64>(checkWidth_) * checkHeight_);
}

} // namespace phosphor
