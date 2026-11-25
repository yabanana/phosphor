#pragma once
// F16 ticket 09a: the portable rules of the Transparency pass: pipeline descriptors, the R20 presence accounting, the parameter word
// and the graph shape of the two passes.  Everything the presence and the graph depend on lives here so that doctests exercise the code
// the engine runs (src/platform/metal/transparency_passes.{h,cpp} only adds the GPU objects).  Header-only, portable (phosphor_core):
// no Metal or Apple header.  Three translation units include it (the module, the lane through the module header, the test): every free
// function is inline and every member is defined in the class body.
#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "rendergraph/render_graph.h"

#include <string>
#include <utility>
#include <vector>

namespace phosphor {

/// 09a's clear, resolve and composite: the first entries of the request list (later tickets append theirs).
inline constexpr u32 TRANSPARENCY_BASE_PIPELINES = 3;

/// Tile kernel that clears the four rows.  Final-only (an explicit imageblock sample length); constant 28 = TRANSPARENCY_FRAGMENT.
[[nodiscard]] inline pipe::PipelineDesc transparencyClearRowsDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Tile;
    d.label     = "Transparency clear rows";
    d.functions = {"transparency_clear_rows", "", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// Full-screen resolve of the rows into the accumulation.  Final-only.
[[nodiscard]] inline pipe::PipelineDesc transparencyResolveDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Render;
    d.label     = "Transparency resolve";
    d.functions = {"transparency_fullscreen_vs", "transparency_resolve_fs", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// The composite kernel: one variant (the HDR is a float read_write texture for RGBA32Float and RGBA16Float).
[[nodiscard]] inline pipe::PipelineDesc transparencyCompositeDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = "Transparency composite";
    d.functions = {"transparency_composite", "", ""};
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// The module's request list: clear rows, resolve, composite (later tickets append theirs after these three).
[[nodiscard]] inline std::vector<pipe::PipelineDesc> transparencyRequestList() {
    return {transparencyClearRowsDesc(), transparencyResolveDesc(), transparencyCompositeDesc()};
}

/// The facts of one frame.  effective: visibility path and --transparency on; blendedInstances: SceneStore::blendedInstanceCount()
/// (applied bits only); listRuns: ticket 08's transparent list runs this frame (its staging included); pipelinesFinal: the module's
/// pipelines are final.
struct TransparencyFrameFacts {
    bool effective        = false;
    u32  blendedInstances = 0;
    bool listRuns         = false;
    bool pipelinesFinal   = false;
};

/// The content rule: the pass is wanted when effective, a blended instance is applied and the transparent list runs (a frame whose list
/// does not run keeps the blended instances in the opaque list).  Later content kinds OR their own terms here.
[[nodiscard]] inline bool transparencyPassWanted(const TransparencyFrameFacts& f) {
    return f.effective && f.blendedInstances > 0 && f.listRuns;
}

/// Sizes and switches of one frame's parameter word.
struct TransparencyFrameParams {
    u32 width = 0, height = 0;             // the accumulation = scene depth = render backing size
    u32 regionWidth = 0, regionHeight = 0; // the logical render size, the resolve's viewport
    u32 debugMode = 0;                     // static_cast<u32>(LaunchOptions::oitDebug)
    u32 corrupt   = 0;                     // LaunchOptions::debugTransparencyCorrupt, carried unfiltered
};

/// The 144-byte parameter word: value-initialised, then the six fields, rows = OIT_ROWS and sunIndex = 0xFFFFFFFF (none).
[[nodiscard]] inline GPUTransparencyParams transparencyParams(const TransparencyFrameParams& f) {
    GPUTransparencyParams p{};
    p.width        = f.width;
    p.height       = f.height;
    p.regionWidth  = f.regionWidth;
    p.regionHeight = f.regionHeight;
    p.debugMode    = f.debugMode;
    p.corrupt      = f.corrupt;
    p.rows         = OIT_ROWS;
    p.sunIndex     = 0xFFFFFFFFu;
    return p;
}

/// R20 presence accounting.  `update` is called once per frame, before the graph key is built.
class TransparencyPassState {
public:
    /// The content rule held at the last update.
    [[nodiscard]] bool wanted() const { return wanted_; }
    /// The pipelines were final at the last update.
    [[nodiscard]] bool ready() const { return ready_; }
    /// The passes are in this frame's graph: wanted && ready.
    [[nodiscard]] bool present() const { return wanted_ && ready_; }
    /// +1 at every update that changes present(); starts at 0.  The graph-key member.
    [[nodiscard]] u64 version() const { return version_; }
    /// Updates with wanted && !ready.
    [[nodiscard]] u64 deferredFrames() const { return deferred_; }
    /// Updates with present().
    [[nodiscard]] u64 presentFrames() const { return presentFrames_; }
    /// passPresent and deferredFramesTotal always; rows and tile size only once the pass has been present in the run.
    void fill(TransparencyReport& t) const {
        t.passPresent         = present();
        t.deferredFramesTotal = deferred_;
        if (presentFrames_ > 0) {
            t.rows       = OIT_ROWS;
            t.tileWidth  = OIT_TILE_WIDTH;
            t.tileHeight = OIT_TILE_HEIGHT;
        }
    }

protected:
    void update(const TransparencyFrameFacts& facts) {
        const bool wasPresent = present();
        wanted_               = transparencyPassWanted(facts);
        ready_                = facts.pipelinesFinal;
        if (wanted_ && !ready_) ++deferred_;
        if (present()) ++presentFrames_;
        if (present() != wasPresent) ++version_;
    }

private:
    bool wanted_          = false;
    bool ready_           = false;
    u64  version_         = 0;
    u64  deferred_        = 0;
    u64  presentFrames_   = 0;
};

struct TransparencyGraphRefs {
    rg::TextureRef accumulation;
    rg::TextureRef hdr;
};

/// Declares "Transparency" (standalone raster pass, tile 32 x 16, explicit imageblock; creates the accumulation, reads the depth) and
/// "Transparency composite" (compute; reads the accumulation and the HDR, writes the next version of the same HDR).  Adds nothing and
/// returns {} while the state is not present.
inline TransparencyGraphRefs addTransparencyPasses(rg::RenderGraph& graph, const TransparencyPassState& state, rg::TextureRef hdr,
                                                   rg::TextureRef depth, rg::ExecuteFn raster, rg::ExecuteFn composite) {
    TransparencyGraphRefs refs;
    if (!state.present()) return refs;
    const rg::TextureDesc depthDesc = graph.resources().at(depth.resource).texture;
    graph.addPass(
        std::string(f16::pass::kTransparency), rg::PassType::Raster,
        [&](rg::PassBuilder& b) {
            b.setTileSize(OIT_TILE_WIDTH, OIT_TILE_HEIGHT);
            b.setStandalone();
            b.setExplicitImageblock(OIT_EXPLICIT_BYTES);
            const rg::TextureRef acc = b.createTexture("Transparent accumulation", {rg::Format::RGBA16Float, depthDesc.width, depthDesc.height});
            rg::ClearValue clear;
            clear.color[3]    = 1.0f;
            refs.accumulation = b.writeColor(acc, 0, rg::LoadIntent::Clear, clear);
            b.readDepth(depth);
            b.setProfileShaders("transparency_clear_rows,transparency_fullscreen_vs,transparency_resolve_fs");
        },
        std::move(raster));
    graph.addPass(
        std::string(f16::pass::kTransparencyComposite), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(refs.accumulation, rg::Usage::ShaderRead, rg::StageDispatch);
            b.read(hdr, rg::Usage::ShaderRead, rg::StageDispatch);
            refs.hdr = b.write(hdr, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setProfileShaders("transparency_composite");
        },
        std::move(composite));
    return refs;
}

} // namespace phosphor
