#include "platform/metal/graph_debug_passes.h"
#include "platform/metal/pipeline_cache.h"
#include "rendergraph/pass_context.h"
#include "core/log.h"

namespace phosphor {
namespace {
// Argument table slots; must match shaders/async_compute.metal.
constexpr NS::UInteger kBindFrame    = 0;
constexpr NS::UInteger kBindSeed     = 1;
constexpr NS::UInteger kBindResult   = 2;
constexpr NS::UInteger kBindReadback = 3;

} // namespace

void GraphDebugPasses::addProducers(rg::RenderGraph& graph) {
    if (!seedArgs_) return;
    rg::AsyncProbeExec& exec = exec_;
    exec.seed = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        // The frame index goes through the per-frame upload ring (no allocation).
        const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));
        *reinterpret_cast<u32*>(constants.cpu) = static_cast<u32>(ctx.frameIndex());
        seedArgs_->setAddress(constants.gpu, kBindFrame);
        seedArgs_->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(asyncRefs_.s))->gpuAddress(), kBindSeed);
        enc->setComputePipelineState(pipelines_.compute(seed_));
        enc->setArgumentTable(seedArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kAsyncSeedCount, 1, 1), MTL::Size::Make(256, 1, 1));
    };
    exec.reduce = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        reduceArgs_->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(asyncRefs_.s))->gpuAddress(), kBindSeed);
        reduceArgs_->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(asyncRefs_.r))->gpuAddress(), kBindResult);
        enc->setComputePipelineState(pipelines_.compute(asyncReduce_));
        enc->setArgumentTable(reduceArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kAsyncResultCount, 1, 1), MTL::Size::Make(64, 1, 1));
    };
    exec.consume = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));
        *reinterpret_cast<u32*>(constants.cpu) = static_cast<u32>(ctx.frameIndex());
        consumeArgs_->setAddress(constants.gpu, kBindFrame);
        consumeArgs_->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(asyncRefs_.r))->gpuAddress(), kBindResult);
        consumeArgs_->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(asyncRefs_.readback))->gpuAddress(), kBindReadback);
        enc->setComputePipelineState(pipelines_.compute(consume_));
        enc->setArgumentTable(consumeArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kAsyncResultCount, 1, 1), MTL::Size::Make(64, 1, 1));
    };
    rg::addAsyncProbeProducers(graph, asyncRefs_, exec);
}

void GraphDebugPasses::onAsyncCompiled(const rg::RenderGraph& graph, const rg::CompiledGraph& compiled) {
    queueSyncs_ = static_cast<u32>(compiled.queueSyncs.size());
    asyncPass_  = false;
    for (u32 pass = 0; pass < graph.passes().size(); ++pass) {
        const rg::PassNode& node = graph.passes()[pass];
        if (node.name == "Async reduce") {
            asyncPass_ = node.queue == rg::Queue::AsyncCompute && !compiled.culled(pass);
        }
    }
    LOG_INFO("Async probe: %u queue sync(s), reduce pass %s the async queue", queueSyncs_,
             asyncPass_ ? "on" : "NOT on");
    for (const rg::QueueSync& s : compiled.queueSyncs) {
        LOG_INFO("Async probe:   signal %u after position %u, wait before position %u", s.value,
                 s.signalAfterPosition, s.waitBeforePosition);
    }
}

} // namespace phosphor
