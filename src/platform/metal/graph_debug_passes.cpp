#include "platform/metal/graph_debug_passes.h"
#include "platform/metal/argument_table.h"
#include "platform/metal/gpu_memory.h"
#include "options/launch_options.h"
#include "diagnostics/self_check.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "rendergraph/pass_context.h"
#include "core/log.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace phosphor {

namespace {

// Argument table slots; must match shaders/graph_debug.metal.
constexpr NS::UInteger kBindFrame  = 0;
constexpr NS::UInteger kBindBuffer = 1;
constexpr NS::UInteger kBindTex    = 0;

MTL4::ComputeCommandEncoder* computeEncoder(rg::PassContext& ctx) {
    return static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
}

MTL::ResourceID textureId(rg::PassContext& ctx, rg::TextureRef ref) {
    return static_cast<MTL::Texture*>(ctx.texture(ref))->gpuResourceID();
}

MTL::GPUAddress bufferAddress(rg::PassContext& ctx, rg::BufferRef ref) {
    return static_cast<MTL::Buffer*>(ctx.buffer(ref))->gpuAddress();
}

} // namespace

GraphDebugPasses::GraphDebugPasses(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options)
    : context_(context), pipelines_(pipelines) {
    const auto allocate = [&](Readback& output, const char* prefix, const char* failure) {
        const u64 bytes = output.words * sizeof(u32);
        for (u32 slot = 0; slot < METAL_FRAMES_IN_FLIGHT; ++slot) {
            const auto label = prefix + std::to_string(slot);
            auto& buffer = output.buffers[slot];
            buffer = context_.memory().newBuffer(bytes, MTL::ResourceStorageModeShared, MemoryCategory::Other, label.c_str());
            if (!buffer) throw std::runtime_error(failure);
            std::memset(buffer->contents(), 0, bytes);
        }
    };
    if (options.debugGraphTransients) {
        buildPipelines();
        computeArgs_ = newArgumentTable(context_.device(), 2, 1, "Graph debug compute arguments");
        rasterArgs_ = newArgumentTable(context_.device(), 1, 1, "Graph debug raster arguments");
        allocate(transients_, "Debug readback ", "Failed to allocate the graph debug readback buffer");
    }
    if (options.debugAsyncCompute) {
        seed_ = computePipeline("async_seed");
        asyncReduce_ = computePipeline("async_reduce");
        consume_ = computePipeline("async_consume");
        seedArgs_ = newArgumentTable(context_.device(), 4, 0, "Async probe seed arguments");
        reduceArgs_ = newArgumentTable(context_.device(), 4, 0, "Async probe reduce arguments");
        consumeArgs_ = newArgumentTable(context_.device(), 4, 0, "Async probe consume arguments");
        allocate(async_, "Async probe readback ", "Failed to allocate the async probe readback buffer");
    }
}

GraphDebugPasses::~GraphDebugPasses() {
    context_.waitIdle();
    if (seedArgs_) {
        for (auto* buffer : async_.buffers) context_.memory().release(buffer, MemoryCategory::Other);
        consumeArgs_->release();
        reduceArgs_->release();
        seedArgs_->release();
    }
    if (computeArgs_) {
        for (auto* buffer : transients_.buffers) context_.memory().release(buffer, MemoryCategory::Other);
        rasterArgs_->release();
        computeArgs_->release();
    }
}

pipe::PipelineHandle GraphDebugPasses::computePipeline(const char* function) {
    pipe::PipelineDesc desc;
    desc.kind         = pipe::PipelineKind::Compute;
    desc.label        = function;
    desc.functions[0] = function;
    return pipelines_.request(desc);
}

void GraphDebugPasses::buildPipelines() {
    // Created before the first frame: the engine waits for every pipeline.
    fill_     = computePipeline("debug_fill");
    reduce_   = computePipeline("debug_reduce");
    expand_   = computePipeline("debug_expand");
    checksum_ = computePipeline("debug_checksum");

    pipe::PipelineDesc desc;
    desc.label        = "Graph debug raster";
    desc.functions[0] = "debug_vs";
    desc.functions[1] = "debug_fs";
    desc.output(0, rg::Format::R32Uint);
    raster_ = pipelines_.request(desc);
}

void GraphDebugPasses::addToGraph(rg::RenderGraph& graph) {
    if (seedArgs_) rg::addAsyncProbeConsumer(graph, asyncRefs_, exec_);
    if (!computeArgs_) return;
    rg::DebugChainExec exec;
    exec.fill = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = computeEncoder(ctx);
        // The frame index goes through the per-frame upload ring (no allocation).
        const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));
        *reinterpret_cast<u32*>(constants.cpu) = static_cast<u32>(ctx.frameIndex());
        computeArgs_->setAddress(constants.gpu, kBindFrame);
        computeArgs_->setTexture(textureId(ctx, refs_.a), kBindTex);
        enc->setComputePipelineState(pipelines_.compute(fill_));
        enc->setArgumentTable(computeArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kDebugSize, rg::kDebugSize, 1), MTL::Size::Make(16, 16, 1));
    };
    exec.reduce = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = computeEncoder(ctx);
        computeArgs_->setTexture(textureId(ctx, refs_.a), kBindTex);
        computeArgs_->setAddress(bufferAddress(ctx, refs_.b), kBindBuffer);
        enc->setComputePipelineState(pipelines_.compute(reduce_));
        enc->setArgumentTable(computeArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kDebugSize, 1, 1), MTL::Size::Make(64, 1, 1));
    };
    exec.expand = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = computeEncoder(ctx);
        computeArgs_->setTexture(textureId(ctx, refs_.c), kBindTex);
        computeArgs_->setAddress(bufferAddress(ctx, refs_.b), kBindBuffer);
        enc->setComputePipelineState(pipelines_.compute(expand_));
        enc->setArgumentTable(computeArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kDebugSize, rg::kDebugSize, 1), MTL::Size::Make(16, 16, 1));
    };
    exec.raster = [this](rg::PassContext& ctx) {
        auto* enc = static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder());
        rasterArgs_->setTexture(textureId(ctx, refs_.c), kBindTex);
        enc->setRenderPipelineState(pipelines_.render(raster_));
        enc->setArgumentTable(rasterArgs_, MTL::RenderStageVertex | MTL::RenderStageFragment);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, 0, 3);
    };
    exec.checksum = [this](rg::PassContext& ctx) {
        MTL4::ComputeCommandEncoder* enc = computeEncoder(ctx);
        computeArgs_->setTexture(textureId(ctx, refs_.d), kBindTex);
        computeArgs_->setAddress(bufferAddress(ctx, refs_.readback), kBindBuffer);
        enc->setComputePipelineState(pipelines_.compute(checksum_));
        enc->setArgumentTable(computeArgs_);
        enc->dispatchThreads(MTL::Size::Make(rg::kDebugSize, rg::kDebugSize, 1), MTL::Size::Make(16, 16, 1));
    };
    rg::addDebugChain(graph, refs_, exec);
}

void GraphDebugPasses::onCompiled(const rg::RenderGraph& graph, const rg::CompiledGraph& compiled) {
    alias_    = rg::summarizeAliasing(compiled);

    const auto& resources = graph.resources();
    LOG_INFO("Graph transients: heap %llu bytes vs %llu unaliased, %u aliased placement(s)",
             static_cast<unsigned long long>(alias_.heapSize), static_cast<unsigned long long>(alias_.unaliasedSize),
             alias_.aliasedFlags);
    for (const rg::Placement& p : compiled.aliasing.placements) {
        LOG_INFO("Graph transients:   %-10s offset %8llu size %8llu%s", resources[p.resource].name.c_str(),
                 static_cast<unsigned long long>(p.offset), static_cast<unsigned long long>(p.size),
                 p.aliased ? " (aliased)" : "");
    }
    for (const auto& [a, b] : alias_.sharedPairs) {
        LOG_INFO("Graph transients: %s shares memory with %s", resources[a].name.c_str(), resources[b].name.c_str());
    }
}

void GraphDebugPasses::Readback::verify(u32 slot, u64 submitted) {
    const auto frame = lastProbeFrame<METAL_FRAMES_IN_FLIGHT>(submitted, slot);
    if (!frame) return;
    const u64 bad = count(static_cast<u32>(*frame), static_cast<const u32*>(buffers[slot]->contents()));
    ++checked;
    if (!bad) return;
    mismatches += bad;
    if (++badFrames <= 5)
        LOG_ERROR("%s: frame %llu has %llu wrong value(s) out of %u", name, static_cast<unsigned long long>(*frame),
                  static_cast<unsigned long long>(bad), words);
}

bool GraphDebugPasses::Readback::finish(u64 submitted) {
    for (u32 slot = 0; slot < buffers.size(); ++slot) verify(slot, submitted);
    return submitted > 0 && checked == submitted && mismatches == 0;
}

void GraphDebugPasses::beginFrame(u32 slot) {
    const auto submitted = context_.frameIndex();
    if (computeArgs_) transients_.verify(slot, submitted);
    if (seedArgs_) async_.verify(slot, submitted);
}

void GraphDebugPasses::bind(MetalGraphExecutor& executor, u32 slot) const {
    if (computeArgs_) executor.bindBuffer(refs_.readback, transients_.buffers[slot]);
    if (seedArgs_) executor.bindBuffer(asyncRefs_.readback, async_.buffers[slot]);
}

bool GraphDebugPasses::finish() {
    const auto frames = static_cast<unsigned long long>(context_.frameIndex());
    bool passed = true;
    if (computeArgs_) {
        const bool pass = transients_.finish(frames) && alias_.aliasedFlags && !alias_.sharedPairs.empty();
        std::printf("GRAPH-TRANSIENTS frames=%llu checked=%llu mismatches=%llu heap=%llu unaliased=%llu aliased=%u %s\n",
                    frames, static_cast<unsigned long long>(transients_.checked), static_cast<unsigned long long>(transients_.mismatches),
                    static_cast<unsigned long long>(alias_.heapSize), static_cast<unsigned long long>(alias_.unaliasedSize),
                    alias_.aliasedFlags, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        passed &= pass;
    }
    if (seedArgs_) {
        const bool pass = async_.finish(frames) && asyncPass_ && queueSyncs_ == 2;
        std::printf("ASYNC-COMPUTE frames=%llu checked=%llu mismatches=%llu %s\n", frames,
                    static_cast<unsigned long long>(async_.checked), static_cast<unsigned long long>(async_.mismatches),
                    pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        passed &= pass;
    }
    return passed;
}

} // namespace phosphor
