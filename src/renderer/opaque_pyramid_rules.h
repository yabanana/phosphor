#pragma once
// F16 ticket 23: the portable rules of the opaque colour pyramid (STUBS of the red commit: inert state, nothing added to the graph).
#include "core/types.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/opaque_pyramid_math.h"
#include "rendergraph/render_graph.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace phosphor {

class OpaquePyramidState {
public:
    [[nodiscard]] bool requested() const { return false; }
    [[nodiscard]] bool ready() const { return false; }
    [[nodiscard]] bool present() const { return false; }
    [[nodiscard]] u64  version() const { return 0; }
    [[nodiscard]] u32  levels() const { return 0; }
    [[nodiscard]] u32  width() const { return 0; }
    [[nodiscard]] u32  height() const { return 0; }
    [[nodiscard]] u64  bytes() const { return 0; }
    [[nodiscard]] u64  deferredFrames() const { return 0; }

protected:
    void update(bool, bool, u32, u32) {}
};

[[nodiscard]] inline GPUOpaquePyramidParams opaquePyramidParam(u32, u32, u32, u32) { return {}; }

struct OpaquePyramidExtent {
    u32 width = 0, height = 0;
};

[[nodiscard]] inline OpaquePyramidExtent opaquePyramidCaptureExtent(u32, u32, u32) { return {}; }

inline rg::TextureRef addOpaquePyramidPass(rg::RenderGraph&, const OpaquePyramidState&, rg::TextureRef, rg::ExecuteFn) { return {}; }

} // namespace phosphor
