#pragma once
// F16 ticket 23: the portable rules of the opaque colour pyramid (R20 presence accounting, level parameters, capture extent, graph
// shape).  Everything the presence accounting and the graph shape depend on lives here, so that doctests exercise the code the engine
// runs (src/platform/metal/opaque_pyramid.{h,cpp} only adds the GPU objects).  Header-only, portable (phosphor_core): no Metal or Apple
// header.  Three translation units include it (the engine lane, the module, the linear capture): every function is inline and every
// member is defined in the class body.
#include "core/types.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/opaque_pyramid_math.h"
#include "rendergraph/render_graph.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace phosphor {

/// The request, the R20 presence (requested AND both pipelines final), the version that keys the frame graph, the geometry of the
/// chain, the bytes and the deferred-frame counter.  `update` is called once per frame, before the graph key is built.
class OpaquePyramidState {
public:
    /// Something asked for the pyramid (ticket 24's raster transport, --debug-opaque-pyramid).
    [[nodiscard]] bool requested() const { return requested_; }
    /// Both pipelines were final at the last update.
    [[nodiscard]] bool ready() const { return ready_; }
    /// The pass is in this frame's graph: requested && ready.
    [[nodiscard]] bool present() const { return requested_ && ready_; }
    /// +1 at every update that changes present(); starts at 0.  The graph-key member.
    [[nodiscard]] u64  version() const { return version_; }
    /// The level count and the level-0 size while present, else 0.
    [[nodiscard]] u32  levels() const { return present() ? opaquePyramidLevels(width_, height_) : 0u; }
    [[nodiscard]] u32  width() const { return present() ? width_ : 0u; }
    [[nodiscard]] u32  height() const { return present() ? height_ : 0u; }
    /// While present the RGBA16F texel bytes of the whole chain (the sum over the levels of width x height x 8, equal to the
    /// transient's rg::TextureDesc::estimatedBytes()), else 0.
    [[nodiscard]] u64  bytes() const {
        u64 total = 0;
        for (u32 level = 0; level < levels(); ++level)
            total += static_cast<u64>(opaquePyramidLevelSize(width_, level)) * opaquePyramidLevelSize(height_, level) * 8u;
        return total;
    }
    /// Updates with requested && !ready (frames without a pyramid although something asked for it).
    [[nodiscard]] u64  deferredFrames() const { return deferred_; }

protected:
    void update(bool requested, bool pipelinesFinal, u32 width, u32 height) {
        const bool wasPresent = present();
        requested_ = requested;
        ready_     = pipelinesFinal;
        width_     = width;
        height_    = height;
        if (requested_ && !ready_) ++deferred_;
        if (present() != wasPresent) ++version_;
    }

private:
    bool requested_ = false;
    bool ready_     = false;
    u32  width_ = 0, height_ = 0;
    u64  version_  = 0;
    u64  deferred_ = 0;
};

/// The parameter word of one reduce step (level >= 1: srcSize = the size of level - 1, dstSize = the size of `level`), or of level 0
/// (srcSize = dstSize = the level-0 size).  `width` x `height` is level 0.
[[nodiscard]] inline GPUOpaquePyramidParams opaquePyramidParam(u32 width, u32 height, u32 level, u32 corrupt) {
    GPUOpaquePyramidParams p{};
    p.srcSize[0] = level == 0 ? width : opaquePyramidLevelSize(width, level - 1);
    p.srcSize[1] = level == 0 ? height : opaquePyramidLevelSize(height, level - 1);
    p.dstSize[0] = opaquePyramidLevelSize(width, level);
    p.dstSize[1] = opaquePyramidLevelSize(height, level);
    p.dstLevel   = level;
    p.levels     = opaquePyramidLevels(width, height);
    p.corrupt    = corrupt;
    p.pad        = 0;
    return p;
}

struct OpaquePyramidExtent {
    u32 width = 0, height = 0;
};

/// The size of `level` of a pyramid whose level 0 is `width` x `height` (the extent of --capture-linear-level).  A level the chain does
/// not have throws std::invalid_argument (03's run-time refusal: the level count depends on the render size).
[[nodiscard]] inline OpaquePyramidExtent opaquePyramidCaptureExtent(u32 level, u32 width, u32 height) {
    const u32 levels = opaquePyramidLevels(width, height);
    if (level >= levels)
        throw std::invalid_argument("linear capture signal opaque-pyramid has no level " + std::to_string(level) + " at " + std::to_string(width) +
                                    "x" + std::to_string(height) + " (" + std::to_string(levels) + " levels)");
    return {opaquePyramidLevelSize(width, level), opaquePyramidLevelSize(height, level)};
}

/// Declares the pyramid pass and returns the written version of the mip chain.  When the state is not present nothing is added and the
/// ref is invalid.  The pass reads `source` (the colour, at StageDispatch) and reads the version of the pyramid it writes: the reduce
/// dispatches read the previous level, so the texture gets its ShaderRead usage; the graph has no per-level access (the Hi-Z
/// arrangement).  It has a side effect: in a timing run nothing reads the transient and the compiler would cull it.
inline rg::TextureRef addOpaquePyramidPass(rg::RenderGraph& graph, const OpaquePyramidState& state, rg::TextureRef source, rg::ExecuteFn build) {
    if (!state.present()) return {};
    rg::TextureRef pyramid;
    const u32      width  = state.width();
    const u32      height = state.height();
    const u32      levels = state.levels();
    graph.addPass(
        std::string(f16::pass::kOpaqueColourPyramid), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(source, rg::Usage::ShaderRead, rg::StageDispatch);
            pyramid = b.createTexture("Opaque colour pyramid", {rg::Format::RGBA16Float, width, height, 1, levels});
            pyramid = b.write(pyramid, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.read(pyramid, rg::Usage::ShaderRead, rg::StageDispatch);
            b.setSideEffect();
            b.setProfileShaders("opaque_pyramid_level0,opaque_pyramid_reduce");
        },
        std::move(build));
    return pyramid;
}

} // namespace phosphor
