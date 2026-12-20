// F17 ticket 07a: the chain host.  Runs the plan of ticket 06: constructs the requested stages, uploads the five parameter blocks
// each frame, encodes the pre-exposure pass, calls the stages in order and answers the capture sources.
#include "platform/metal/post_f17_chain.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_context.h"
#include "platform/metal/upload_ring.h"
#include "rendergraph/pass_context.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {

pipe::PipelineDesc kernel(const char *name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

} // namespace

PostChain::Config PostChain::configFromOptions(const LaunchOptions &o) {
    return Config{postChainRequestFromOptions(o), f17EffectiveDebugView(o), o.debugPostViewLevel,
                  o.debugPostView != PostDebugView::None, o.debugPostCorrupt};
}

PostChain::PostChain(MetalContext &context, PipelineCache &pipelines, Config config)
    : context_(context), pipelines_(pipelines), config_(std::move(config)) {
    preExposure_ = pipelines_.request(kernel("post_pre_exposure"));
    MTL4::ArgumentTableDescriptor *d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(1);
    d->setMaxTextureBindCount(4);
    d->setLabel(NS::String::string("F17 chain arguments", NS::UTF8StringEncoding));
    NS::Error *error = nullptr;
    table_ = context_.device()->newArgumentTable(d, &error);
    d->release();
    if (!table_) throw std::runtime_error("F17 chain: argument table creation failed");

    const PostSettings &s = config_.request.settings;
    if (postStageRequested(s, POST_STAGE_DOF)) stages_[POST_STAGE_DOF] = makePostDofStage(context_, pipelines_, s);
    if (postStageRequested(s, POST_STAGE_MOTION_BLUR))
        stages_[POST_STAGE_MOTION_BLUR] = makePostMotionBlurStage(context_, pipelines_, s);
    if (postStageRequested(s, POST_STAGE_BLOOM)) stages_[POST_STAGE_BLOOM] = makePostBloomStage(context_, pipelines_, s);
    if (postStageRequested(s, POST_STAGE_DISPLAY_OPS))
        stages_[POST_STAGE_DISPLAY_OPS] = makePostDisplayOpsStage(context_, pipelines_, s);
    if (config_.request.fixture != PostFixture::None) fixtureStage_ = makePostFixtureStage(context_, pipelines_, s);
}

PostChain::~PostChain() {
    context_.waitIdle();
    table_->release();
}

bool PostChain::stagePresent(u32 stage) const {
    for (u32 k = 0; k < plan_.stageCount; ++k)
        if (plan_.stages[k] == stage) return true;
    return false;
}

void PostChain::prepareFrame(const Frame &frame) {
    const PostSettings &settings = config_.request.settings;
    PostChainReady ready;
    ready.preExposure = pipelines_.isFinal(preExposure_);
    ready.fixture = fixtureStage_ && fixtureStage_->present(settings);
    for (u32 s = 0; s < POST_STAGE_COUNT; ++s) ready.stage[s] = stages_[s] && stages_[s]->present(settings);

    const PostChainPlan plan = planPostChain(config_.request, ready, frame.extent, frame.reconstruction);
    std::array<u64, 5> versions{};
    versions[0] = fixtureStage_ ? fixtureStage_->version() : 0;
    for (u32 s = 0; s < POST_STAGE_COUNT; ++s) versions[s + 1] = stages_[s] ? stages_[s]->version() : 0;
    if (!(plan == plan_) || versions != stageVersions_) {
        ++version_;
        plan_ = plan;
        stageVersions_ = versions;
    }

    if (!plan_.active) {
        frameBlocks_ = {};
        frameBlocks_.temporalParams = 0;
        return;
    }
    const PostChainBlocks blocks = fillPostChainBlocks(config_.request, frame.extent, frame.facts);
    const auto upload = [this](const auto &block) {
        const UploadRing::Slice s = context_.frameUploads().allocate(sizeof(block));
        std::memcpy(s.cpu, &block, sizeof(block));
        return s.gpu;
    };
    frameBlocks_.chain = upload(blocks.chain);
    frameBlocks_.lens = upload(blocks.lens);
    frameBlocks_.bloom = upload(blocks.bloom);
    frameBlocks_.motionBlur = upload(blocks.motionBlur);
    frameBlocks_.displayOps = upload(blocks.displayOps);
    frameBlocks_.temporalParams = frame.temporalParams;
}

PostChain::Output PostChain::addToGraph(rg::RenderGraph &graph, rg::TextureRef reconstructed, rg::TextureRef depth,
                                        rg::TextureRef motion, rg::TextureRef exposure) {
    const size_t before = graph.passes().size();
    slots_.fill(rg::TextureRef{});
    preExposed_ = rg::TextureRef{};
    unitExposure_ = rg::TextureRef{};
    if (!plan_.active) {
        passCount_ = 0;
        return {};
    }

    PostStageIO io;
    io.depth = depth;
    io.motion = motion;
    io.exposure = exposure;
    io.outputWidth = plan_.colorWidth;
    io.outputHeight = plan_.colorHeight;
    io.renderWidth = plan_.guideWidth;
    io.renderHeight = plan_.guideHeight;
    io.blocks = &frameBlocks_;
    io.settings = &config_.request.settings;
    io.fixture = config_.request.fixture;
    io.fused = plan_.fused;
    io.corrupt = config_.corrupt;
    io.debugView = config_.debugView;
    io.debugViewLevel = config_.debugViewLevel;

    rg::TextureRef color;
    if (plan_.fixturePass) {
        PostFixtureOutputs fx;
        io.color = reconstructed;
        io.fixtureOut = &fx;
        color = fixtureStage_->addToGraph(graph, io);
        io.fixtureOut = nullptr;
        if (!color.valid() || !fx.depth.valid() || !fx.motion.valid() || !fx.unitExposure.valid())
            throw std::logic_error("F17 chain: the fixture stage returned an invalid texture");
        io.depth = fx.depth;
        io.motion = fx.motion;
        io.exposure = fx.unitExposure;
        unitExposure_ = fx.unitExposure;
    } else {
        const PostPreExposureRefs refs = addPostPreExposurePass(
            graph, plan_, reconstructed, exposure,
            [this, reconstructed, exposure](rg::PassContext &ctx) { encodePreExposure(ctx, reconstructed, exposure); });
        preExposed_ = refs.color;
        unitExposure_ = refs.unitExposure;
        color = refs.color;
    }

    slots_[0] = color;
    for (u32 k = 0; k < plan_.stageCount; ++k) {
        io.color = color;
        color = stages_[plan_.stages[k]]->addToGraph(graph, io);
        if (!color.valid()) throw std::logic_error("F17 chain: a stage returned an invalid texture");
        slots_[k + 1] = color;
    }

    if (config_.debugViewOnScreen) {
        const u32 owner = postDebugViewStage(config_.debugView);
        if (owner < POST_STAGE_COUNT && stagePresent(owner)) {
            const rg::TextureRef view = stages_[owner]->captureSource(kPostDebugViewQuery);
            if (!view.valid()) throw std::logic_error("F17 chain: the stage that owns the debug view added no view pass");
            color = view;
        }
    }

    passCount_ = u32(graph.passes().size() - before);
    return {color, unitExposure_};
}

void PostChain::encodePreExposure(rg::PassContext &ctx, rg::TextureRef source, rg::TextureRef exposure) {
    auto *sourceTexture = static_cast<MTL::Texture *>(ctx.texture(source));
    auto *exposureTexture = static_cast<MTL::Texture *>(ctx.texture(exposure));
    auto *colorTexture = static_cast<MTL::Texture *>(ctx.texture(preExposed_));
    auto *unitTexture = static_cast<MTL::Texture *>(ctx.texture(unitExposure_));
    auto *state = pipelines_.compute(preExposure_);
    if (!sourceTexture || !exposureTexture || !colorTexture || !unitTexture || !state)
        throw std::runtime_error("F17 chain: pre-exposure has a missing texture or pipeline");
    table_->setAddress(frameBlocks_.chain, 0);
    table_->setTexture(sourceTexture->gpuResourceID(), 0);
    table_->setTexture(exposureTexture->gpuResourceID(), 1);
    table_->setTexture(colorTexture->gpuResourceID(), 2);
    table_->setTexture(unitTexture->gpuResourceID(), 3);
    auto *enc = static_cast<MTL4::ComputeCommandEncoder *>(ctx.encoder());
    enc->setComputePipelineState(state);
    enc->setArgumentTable(table_);
    enc->dispatchThreadgroups(MTL::Size::Make((plan_.colorWidth + 15) / 16, (plan_.colorHeight + 15) / 16, 1),
                              MTL::Size::Make(16, 16, 1));
}

rg::TextureRef PostChain::captureSource(u32 signal) const {
    if (!plan_.active) return {};
    const PostCapturePoint p = postCapturePoint(signal);
    switch (p.kind) {
    case PostCaptureKind::ChainInput: return slots_[0];
    case PostCaptureKind::AfterStage: {
        const u32 slot = postCaptureSlot(plan_, p.stage);
        return slot == POST_NO_SLOT ? rg::TextureRef{} : slots_[slot];
    }
    case PostCaptureKind::StageOwned:
        return stagePresent(p.stage) ? stages_[p.stage]->captureSource(signal) : rg::TextureRef{};
    case PostCaptureKind::None: break;
    }
    return {};
}

} // namespace phosphor
