#pragma once
// F17 (ticket 06): the portable rules of the post chain -- which passes exist, in which order, with which sizes and formats, which
// capture id reads which point, how the pre-exposure pass is declared and what the five parameter blocks contain.  Header-only,
// portable (phosphor_core): no Metal header; the Metal side only supplies execution callbacks.
#include "core/launch_options.h"
#include "core/launch_options_f17.h"
#include "renderer/f17_names.h"
#include "renderer/post/post_settings.h"
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_chain_math.h"
#include "rendergraph/render_graph.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>

namespace phosphor {

inline constexpr u32 POST_STAGE_DOF = 0, POST_STAGE_MOTION_BLUR = 1, POST_STAGE_BLOOM = 2, POST_STAGE_DISPLAY_OPS = 3;
inline constexpr u32 POST_STAGE_COUNT = 4;
inline constexpr u32 POST_NO_SLOT = ~0u;
enum class PostReconstruction : u8 { Native = 0, Temporal = 1, Denoised = 2 };

struct PostChainRequest {                 // fixed for a run
    PostSettings  settings;
    PostFixture   fixture = PostFixture::None;
    PostReference reference = PostReference::None;
    bool          identityOffset = false; // --debug-post-corrupt identity-offset
};
struct PostChainReady {                   // per frame: what is final right now
    bool preExposure = false;             // the pipeline of "Post pre-exposure"
    bool fixture = false;                 // the fixture stage reports present
    std::array<bool, POST_STAGE_COUNT> stage{};   // PostStage::present(settings) of each stage that exists
};
struct PostChainExtent { u32 outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0; };

struct PostChainPlan {
    bool active = false;                  // false: no F17 pass; the caller keeps its own textures
    bool fixturePass = false;             // "Post fixture" supplies colour, depth, motion and the unit exposure
    bool preExposurePass = false;         // "Post pre-exposure" supplies colour and the unit exposure
    u32  stageCount = 0;
    std::array<u32, POST_STAGE_COUNT> stages{};   // the present stages in execution order; entries past stageCount are 0
    bool fused = false;                   // settings.fused, forwarded to the stages
    bool fusedDisplay = false;            // the display-operator stage is present AND fused: it adds "Post fused display"
                                          // in place of "Post chromatic aberration", "Post vignette" and "Post grade"
    rg::Format colorFormat = rg::Format::Unknown; // RGBA16Float when active
    u32  colorWidth = 0, colorHeight = 0; // the output size when active
    u32  guideWidth = 0, guideHeight = 0; // the active region of depth and Motion pixels = the render size
    PostReconstruction reconstruction = PostReconstruction::Native; // recorded for the report only
    bool operator==(const PostChainPlan&) const = default;
};

inline PostChainRequest postChainRequestFromOptions(const LaunchOptions& o) {
    return PostChainRequest{o.postSettings, o.postFixture, o.postReference, o.debugPostCorrupt == f17::corrupt::kIdentityOffset};
}

// Grain is in no stage: it has no pass (it acts inside the existing display tone map).
inline bool postStageRequested(const PostSettings& s, u32 stage) {
    switch (stage) {
    case POST_STAGE_DOF: return s.dof.enabled;
    case POST_STAGE_MOTION_BLUR: return s.motionBlur.enabled;
    case POST_STAGE_BLOOM: return s.bloom.enabled;
    case POST_STAGE_DISPLAY_OPS:
        return !s.grade.lutPath.empty() || s.lensEffects.chromaticStrength > 0 || s.lensEffects.vignetteStrength > 0;
    default: return false;
    }
}

inline bool postChainRequested(const PostChainRequest& r) {
    for (u32 stage = 0; stage < POST_STAGE_COUNT; ++stage)
        if (postStageRequested(r.settings, stage)) return true;
    return r.fixture != PostFixture::None || r.reference != PostReference::None || r.identityOffset;
}

inline PostChainPlan planPostChain(const PostChainRequest& r, const PostChainReady& ready, const PostChainExtent& e,
                                   PostReconstruction reconstruction) {
    if (!postChainRequested(r)) return PostChainPlan{};
    PostChainPlan p;
    p.fixturePass = r.fixture != PostFixture::None && ready.fixture;
    p.preExposurePass = !p.fixturePass && ready.preExposure;
    if (!p.fixturePass && !p.preExposurePass) return PostChainPlan{}; // the first pass cannot run yet, so no stage may run
    p.active = true;
    for (u32 stage = 0; stage < POST_STAGE_COUNT; ++stage)
        if (postStageRequested(r.settings, stage) && ready.stage[stage]) p.stages[p.stageCount++] = stage;
    p.fused = r.settings.fused;
    bool display = false;
    for (u32 k = 0; k < p.stageCount; ++k) display = display || p.stages[k] == POST_STAGE_DISPLAY_OPS;
    p.fusedDisplay = p.fused && display;
    p.colorFormat = rg::Format::RGBA16Float;
    p.colorWidth = e.outputWidth;
    p.colorHeight = e.outputHeight;
    p.guideWidth = e.renderWidth;
    p.guideHeight = e.renderHeight;
    p.reconstruction = reconstruction;
    return p;
}

// Passes the display-operator stage adds: explicit = one per active operator (chromatic aberration, vignette, grade); fused = one.
inline u32 postDisplayPassCount(const PostSettings& s, bool fused) {
    const u32 n = (s.lensEffects.chromaticStrength > 0 ? 1u : 0u) + (s.lensEffects.vignetteStrength > 0 ? 1u : 0u) +
                  (!s.grade.lutPath.empty() ? 1u : 0u);
    return fused ? (n > 0 ? 1u : 0u) : n;
}

constexpr u32 postDebugViewStage(PostDebugView v) {
    switch (v) {
    case PostDebugView::Coc:
    case PostDebugView::DofNear:
    case PostDebugView::DofFar: return POST_STAGE_DOF;
    case PostDebugView::BlurVector:
    case PostDebugView::BlurTiles: return POST_STAGE_MOTION_BLUR;
    case PostDebugView::BloomLevel: return POST_STAGE_BLOOM;
    case PostDebugView::None: break;
    }
    return POST_STAGE_COUNT;
}

enum class PostCaptureKind : u8 { None, ChainInput, AfterStage, StageOwned };
struct PostCapturePoint { PostCaptureKind kind = PostCaptureKind::None; u32 stage = 0; };
constexpr PostCapturePoint postCapturePoint(u32 signal) {
    switch (signal) {
    case f17::capture::kChainInput: return {PostCaptureKind::ChainInput, 0};
    case f17::capture::kAfterDof: return {PostCaptureKind::AfterStage, POST_STAGE_DOF};
    case f17::capture::kAfterMotionBlur: return {PostCaptureKind::AfterStage, POST_STAGE_MOTION_BLUR};
    case f17::capture::kAfterBloom: return {PostCaptureKind::AfterStage, POST_STAGE_BLOOM};
    case f17::capture::kAfterDisplayOps: return {PostCaptureKind::AfterStage, POST_STAGE_DISPLAY_OPS};
    case f17::capture::kCoc: return {PostCaptureKind::StageOwned, POST_STAGE_DOF};
    case f17::capture::kBlurVector:
    case f17::capture::kBlurTileMax: return {PostCaptureKind::StageOwned, POST_STAGE_MOTION_BLUR};
    default: return {PostCaptureKind::None, 0};
    }
}
// Slot 0 is the chain input; slot k (k >= 1) is the output of the k-th present stage.
inline u32 postCaptureSlot(const PostChainPlan& plan, u32 stage) {
    for (u32 k = 0; k < plan.stageCount; ++k)
        if (plan.stages[k] == stage) return k + 1;
    return POST_NO_SLOT;
}

struct PostPreExposureRefs { rg::TextureRef color, unitExposure; };
inline PostPreExposureRefs addPostPreExposurePass(rg::RenderGraph& graph, const PostChainPlan& plan, rg::TextureRef source,
                                                  rg::TextureRef exposure, rg::ExecuteFn execute) {
    PostPreExposureRefs refs;
    if (!plan.preExposurePass) return refs;
    graph.addPass(
        std::string(f17::pass::kPreExposure), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(source, rg::Usage::ShaderRead, rg::StageDispatch);
            b.read(exposure, rg::Usage::ShaderRead, rg::StageDispatch);
            refs.color = b.createTexture("Post pre-exposed HDR", {plan.colorFormat, plan.colorWidth, plan.colorHeight});
            refs.color = b.write(refs.color, rg::Usage::ShaderWrite, rg::StageDispatch);
            // "Post unit exposure" holds 1.0: Display tone map multiplies by it when the chain ran (D18 as amended).
            refs.unitExposure = b.createTexture("Post unit exposure", {rg::Format::R16Float, 1, 1});
            refs.unitExposure = b.write(refs.unitExposure, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setProfileShaders("post_pre_exposure");
        },
        std::move(execute));
    return refs;
}

struct PostFrameFacts {
    u64   frameIndex = 0;           // index of the frame in the run, starting at 0
    float deltaTime = 0;            // seconds since the previous frame
    bool  historyValid = false;     // the previous frame's motion and matrices describe this view
    float nearPlane = 0.05f;        // metres
    float fovYRadians = 1.0471976f; // vertical field of view
    float jitterX = 0, jitterY = 0; // raster jitter in render pixels, +right and +down: GPUTemporalParams::jitter; 0 when the
                                    // frame has no jitter (rule R1)
    float exposure = 0;             // the pre-exposure multiplier when the CPU knows it (manual exposure with auto-exposure
                                    // off), else 0 (field chain.exposure)
    float focusDistance = 3.0f;     // metres: the focus distance of THIS frame (f17FocusDistanceAtFrame)
};
struct PostChainBlocks { GPUPostChainParams chain; GPULensParams lens; GPUBloomParams bloom;
                         GPUMotionBlurParams motionBlur; GPUDisplayOpsParams displayOps; };
inline PostChainBlocks fillPostChainBlocks(const PostChainRequest& r, const PostChainExtent& e, const PostFrameFacts& f) {
    return PostChainBlocks{};
}

} // namespace phosphor
