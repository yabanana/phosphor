#pragma once
// F16 ticket 23b (red stub): inert bodies, replaced by the real rules in the next commit.
#include "core/types.h"
#include "renderer/f16_names.h"
#include "rendergraph/render_graph.h"

#include <string>

namespace phosphor {

class OpaqueDepthCopyState {
public:
    enum Consumer : u32 { RasterVolume = 1, Liquid = 2, SoftParticles = 4, ParticleCollision = 8, Debug = 16 };

    [[nodiscard]] u32  consumers() const { return consumers_; }
    [[nodiscard]] bool requested() const { return consumers_ != 0; }
    [[nodiscard]] bool ready() const { return ready_; }
    [[nodiscard]] bool present() const { return requested() && ready_; }
    [[nodiscard]] bool checkPresent() const { return false; }
    [[nodiscard]] u64  version() const { return 0; }
    [[nodiscard]] u64  bytes() const { return 0; }
    [[nodiscard]] u64  deferredFrames() const { return 0; }
    [[nodiscard]] u32  width() const { return width_; }
    [[nodiscard]] u32  height() const { return height_; }

protected:
    void update(u32, bool, bool, u32, u32) {}

private:
    u32  consumers_ = 0;
    bool ready_     = false;
    u32  width_ = 0, height_ = 0;
};

inline constexpr bool opaqueDepthCheckFrame(u64, u32) { return false; }

inline rg::TextureRef addOpaqueDepthCopyPasses(rg::RenderGraph&, const OpaqueDepthCopyState&, rg::TextureRef, rg::TextureRef,
                                               rg::ExecuteFn, rg::ExecuteFn) {
    return {};
}

inline u64 countWordMismatches(const u32*, const u32*, u64) { return 0; }

inline std::string formatOpaqueDepthCheck(u64, u32, u32, u64) { return {}; }
inline std::string formatOpaqueDepthAbsent(u64) { return {}; }

} // namespace phosphor
