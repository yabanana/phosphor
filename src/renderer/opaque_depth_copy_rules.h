#pragma once
// F16 ticket 23b: the portable rules of the opaque depth copy (directive A8: one owner of the pass, its kernel and its texture).
//
// Everything the R20 accounting, the graph shape and the readback check depend on lives here, so that doctests exercise the code the
// engine runs (src/platform/metal/opaque_depth_copy.{h,cpp} only adds the GPU objects).  Header-only, portable (phosphor_core): no
// Metal or Apple header.  Three translation units include it: every function is inline / constexpr and every member is defined in the
// class body.
#include "core/types.h"
#include "renderer/f16_names.h"
#include "rendergraph/render_graph.h"

#include <string>
#include <utility>

namespace phosphor {

/// The consumer mask, the R20 presence (requested AND pipeline final), the version that keys the frame graph, the bytes and the
/// deferred-frame counter.  `update` is called once per frame, before the graph key is built.
class OpaqueDepthCopyState {
public:
    /// The bits of the consumers: 27b RasterVolume, 28 Liquid, 35b SoftParticles, 34 ParticleCollision; this ticket sets Debug from
    /// --debug-opaque-depth.
    enum Consumer : u32 { RasterVolume = 1, Liquid = 2, SoftParticles = 4, ParticleCollision = 8, Debug = 16 };

    [[nodiscard]] u32  consumers() const { return consumers_; }
    /// A consumer bit is set.
    [[nodiscard]] bool requested() const { return consumers_ != 0; }
    /// The pipeline was final at the last update.
    [[nodiscard]] bool ready() const { return ready_; }
    /// The copy is in this frame's graph: requested && ready.
    [[nodiscard]] bool present() const { return requested() && ready_; }
    /// The check pass is in this frame's graph: present on a check frame.
    [[nodiscard]] bool checkPresent() const { return present() && checkFrame_; }
    /// +1 at every update that changes present() or checkPresent(); starts at 0.  The graph-key member.
    [[nodiscard]] u64  version() const { return version_; }
    /// width x height x 4 while present, else 0.
    [[nodiscard]] u64  bytes() const { return present() ? static_cast<u64>(width_) * height_ * 4u : 0u; }
    /// Updates with requested && !ready (frames without a copy although a consumer asked for it).
    [[nodiscard]] u64  deferredFrames() const { return deferred_; }
    [[nodiscard]] u32  width() const { return width_; }
    [[nodiscard]] u32  height() const { return height_; }

protected:
    void update(u32 consumers, bool pipelineFinal, bool checkFrame, u32 width, u32 height) {
        const bool wasPresent = present();
        const bool wasCheck   = checkPresent();
        consumers_  = consumers;
        ready_      = pipelineFinal;
        checkFrame_ = checkFrame;
        width_      = width;
        height_     = height;
        if (requested() && !ready_) ++deferred_;
        if (present() != wasPresent || checkPresent() != wasCheck) ++version_;
    }

private:
    u32  consumers_  = 0;
    bool ready_      = false;
    bool checkFrame_ = false;
    u32  width_ = 0, height_ = 0;
    u64  version_  = 0;
    u64  deferred_ = 0;
};

/// The check frames of --debug-opaque-depth N: N-1, 2N-1, ... of the 0-based presented-frame index (frames 3 and 7 for N = 4).
/// Period 0 has none.
[[nodiscard]] constexpr bool opaqueDepthCheckFrame(u64 frame, u32 period) { return period != 0 && (frame + 1) % period == 0; }

/// Declares the copy pass (and the check pass on a check frame) and returns the copy's written version.  When the state is not
/// present nothing is added and the ref is invalid.
///   source      the depth version the copy reads
///   finalDepth  the last depth version, compared with the copy by the check (the same version as `source` except under the
///               meshlet-depth corruption control)
/// The copy has a side effect: with only the Debug bit and no check frame nothing reads the transient and the compiler would cull it.
inline rg::TextureRef addOpaqueDepthCopyPasses(rg::RenderGraph& graph, const OpaqueDepthCopyState& state, rg::TextureRef source,
                                               rg::TextureRef finalDepth, rg::ExecuteFn copy, rg::ExecuteFn check) {
    if (!state.present()) return {};
    rg::TextureRef copied;
    const u32      width  = state.width();
    const u32      height = state.height();
    graph.addPass(
        std::string(f16::pass::kOpaqueDepthCopy), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(source, rg::Usage::ShaderRead, rg::StageDispatch);
            copied = b.createTexture("Opaque depth copy", {rg::Format::R32Float, width, height});
            copied = b.write(copied, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setSideEffect();
            b.setProfileShaders("opaque_depth_copy");
        },
        std::move(copy));
    if (state.checkPresent()) {
        graph.addPass(
            std::string(f16::pass::kOpaqueDepthCopyCheck), rg::PassType::Blit,
            [&](rg::PassBuilder& b) {
                b.read(finalDepth, rg::Usage::CopySrc, rg::StageBlit);
                b.read(copied, rg::Usage::CopySrc, rg::StageBlit);
                b.setSideEffect();
            },
            std::move(check));
    }
    return copied;
}

/// Number of words that differ, by bit pattern (never a float comparison: -0 vs +0 differ, equal NaN patterns match).
[[nodiscard]] inline u64 countWordMismatches(const u32* a, const u32* b, u64 count) {
    u64 mismatches = 0;
    for (u64 i = 0; i < count; ++i) mismatches += a[i] != b[i] ? 1u : 0u;
    return mismatches;
}

/// `DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 0 | PASS` (`| FAIL` when mismatches > 0).
[[nodiscard]] inline std::string formatOpaqueDepthCheck(u64 frame, u32 width, u32 height, u64 mismatches) {
    return "DEPTHCOPY frame " + std::to_string(frame) + " | texels " + std::to_string(width) + " x " + std::to_string(height) +
           " | mismatches " + std::to_string(mismatches) + " | " + (mismatches == 0 ? "PASS" : "FAIL");
}

/// `DEPTHCOPY frame 3 | absent`: a check frame on which the copy did not exist (pipeline not final yet); not counted as a check.
[[nodiscard]] inline std::string formatOpaqueDepthAbsent(u64 frame) { return "DEPTHCOPY frame " + std::to_string(frame) + " | absent"; }

} // namespace phosphor
