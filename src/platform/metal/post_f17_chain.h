#pragma once

#include "core/types.h"
#include "options/launch_options.h"
#include "renderer/f17_names.h"
#include "renderer/post/post_settings.h"
#include "renderer/post/post_chain_rules.h"
#include "rendergraph/render_graph.h"
#include "platform/metal/pipeline_cache.h"

#include <Metal/Metal.hpp>

#include <array>
#include <memory>
#include <string>
#include <string_view>

namespace phosphor {

class MetalContext;

inline constexpr u32 kPostDebugViewQuery = 0xF17D;   // not a capture id: PostStage::captureSource(kPostDebugViewQuery)

struct PostFrameBlocks {                 // GPU addresses of this frame's blocks; all 0 while the chain is inactive
    MTL::GPUAddress chain = 0;           // GPUPostChainParams (ticket 04)
    MTL::GPUAddress lens = 0;            // GPULensParams
    MTL::GPUAddress bloom = 0;           // GPUBloomParams
    MTL::GPUAddress motionBlur = 0;      // GPUMotionBlurParams
    MTL::GPUAddress displayOps = 0;      // GPUDisplayOpsParams
    u64 temporalParams = 0;              // GPU address of the frame's GPUTemporalParams (192 bytes, second anchor); 0 = the
                                         // frame has none: a stage that needs it treats 0 as "history invalid" (rule R1)
};
struct PostFixtureOutputs { rg::TextureRef depth, motion, unitExposure; };

struct PostStageIO {
    rg::TextureRef color;                // the HDR input of the stage: RGBA16Float, outputWidth x outputHeight, pre-exposed
    rg::TextureRef depth;                // reverse-Z depth, d = nearPlane / z, 0 at infinity; valid region renderWidth x
                                         // renderHeight at the top-left (the texture may be larger)
    rg::TextureRef motion;               // "Motion pixels": current -> previous, render pixels, +Y down, without jitter;
                                         // same valid region
    rg::TextureRef exposure;             // 1x1 R16Float: the multiplier that turned scene radiance into `color`
    u32 outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0;
    const PostFrameBlocks *blocks = nullptr;    // lives as long as the chain; read it only while encoding
    const PostSettings *settings = nullptr;     // the settings of the run; lives as long as the chain
    PostFixture fixture = PostFixture::None;
    bool fused = false;                         // --post-chain fused
    std::string_view corrupt;                   // empty, or a name of f17::corrupt::kCorruptions; lives as long as the chain
    PostDebugView debugView = PostDebugView::None;   // the view asked of the stages (f17EffectiveDebugView, ticket 03a)
    u32 debugViewLevel = 0;                     // the <n> of bloom-level:<n>
    PostFixtureOutputs *fixtureOut = nullptr;   // non-null only in the call to the fixture stage
};

// B1 construction: once per requested stage before frame 1; an unreadable file throws with its path (tickets 07b, 13, 45)
// B2 presence: addToGraph only after present() was true; output has the format and size of io.color (ticket 07a)
// B3 guides: depth and motion are texture2d<float, access::read>, read at integer render pixels (tickets 24, 34)
// B4 jitter: GPUPostChainParams::jitterX, jitterY, render pixels, +right +down; the raster moves by it (ticket 25)
// B5 temporal block: io.blocks->temporalParams is the GPUTemporalParams address, 0 = history invalid (ticket 34)
// B6 blocks: dereference io.blocks only in the execution callback; focus distance from GPULensParams (ticket 24)
// B7 exposure: io.exposure is information; divide by it for scene radiance, never multiply (ticket 07a)
// B8 corruption: map only the names of the stage's own kernel ticket, ignore every other name (tickets 13, 24, 34, 45)
// B9 fused chain: io.fused matters to the display-operator stage only (tickets 45, 52)
// B10 debug view: the owner adds a last pass f17::pass::kDebugView, RGBA16Float, output size, alpha 1 (tickets 13, 24, 34)
// B11 fixture stage: fills *io.fixtureOut with depth, motion and a 1x1 texture holding 1.0 (ticket 08b)
class PostStage {
public:
    virtual ~PostStage() = default;
    virtual bool present(const PostSettings &settings) const = 0;      // false: the stage adds no pass
    virtual u64 version() const = 0;                                   // changes when its passes or resources change
    virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0;   // returns the stage output
    virtual rg::TextureRef captureSource(u32 signal) const = 0;        // invalid ref when the signal is not this stage's
};
std::unique_ptr<PostStage> makePostDofStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostMotionBlurStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostDisplayOpsStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostFixtureStage(MetalContext &, PipelineCache &, const PostSettings &);

class PostChain {
public:
    struct Config {
        PostChainRequest request;                       // ticket 06
        PostDebugView debugView = PostDebugView::None;  // f17EffectiveDebugView(options)
        u32 debugViewLevel = 0;
        bool debugViewOnScreen = false;                 // options.debugPostView != None: the view replaces the chain output
        std::string corrupt;                            // options.debugPostCorrupt
    };
    struct Frame {
        PostChainExtent extent;
        PostFrameFacts facts;
        PostReconstruction reconstruction = PostReconstruction::Native;
        u64 temporalParams = 0;                         // copied into PostFrameBlocks::temporalParams
    };
    struct Output { rg::TextureRef color, displayExposure; };   // both invalid: the chain added nothing

    static Config configFromOptions(const LaunchOptions &options);
    PostChain(MetalContext &context, PipelineCache &pipelines, Config config);
    ~PostChain();
    PostChain(const PostChain &) = delete;
    PostChain &operator=(const PostChain &) = delete;

    void prepareFrame(const Frame &frame);     // every frame, after the frame has begun and before the graph key is formed
    [[nodiscard]] u64 version() const { return version_; }
    Output addToGraph(rg::RenderGraph &graph, rg::TextureRef reconstructed, rg::TextureRef depth, rg::TextureRef motion,
                      rg::TextureRef exposure);
    [[nodiscard]] rg::TextureRef captureSource(u32 signal) const;   // of the last addToGraph
    [[nodiscard]] const PostChainPlan &plan() const { return plan_; }
    [[nodiscard]] bool stagePresent(u32 stage) const;               // the stage is in plan().stages
    [[nodiscard]] u32 passCount() const { return passCount_; }      // passes the last addToGraph added

private:
    void encodePreExposure(rg::PassContext &ctx, rg::TextureRef source, rg::TextureRef exposure);
    MetalContext &context_;
    PipelineCache &pipelines_;
    Config config_;
    pipe::PipelineHandle preExposure_{};
    MTL4::ArgumentTable *table_ = nullptr;
    std::unique_ptr<PostStage> fixtureStage_;
    std::array<std::unique_ptr<PostStage>, 4> stages_;     // index = POST_STAGE_* of ticket 06; null = not requested
    PostChainPlan plan_;
    std::array<u64, 5> stageVersions_{};
    u64 version_ = 1;
    PostFrameBlocks frameBlocks_;
    rg::TextureRef preExposed_, unitExposure_;
    std::array<rg::TextureRef, 5> slots_;                  // slot 0 = chain input, slot k = output of the k-th present stage
    u32 passCount_ = 0;
};

} // namespace phosphor
