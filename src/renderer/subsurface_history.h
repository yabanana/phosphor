#pragma once
// History of the subsurface walk accumulation (shaders/subsurface_accumulate.metal).
#include "renderer/gpu_types.h"
#ifndef __METAL_VERSION__
#include "renderer/history_registry.h"
#include <array>
#endif

namespace phosphor {

// Whether the reprojected history pixel may be blended: same material, view depth within the relative tolerance.
// `material` is nonzero, and a pixel that holds no history stores material 0.
inline bool sssHistoryAccepts(u32 storedMaterial, u32 material, float storedDepth, float depth, float tolerance) {
    const float bound = tolerance * depth;
    return storedMaterial == material && storedDepth - depth <= bound && depth - storedDepth <= bound;
}

#ifndef __METAL_VERSION__
/// One history per view.  A view owns the texture slots 2 * view and 2 * view + 1 and alternates between them.
class SubsurfaceHistories {
  public:
    static constexpr u32 Slots = 2 * HistoryRegistry::MaxViews;
    struct Frame {
        bool reset;            // the previous texture holds nothing this frame may reuse
        bool allocate;         // the view's two textures must be (re)created at this extent
        u32 previous, current; // texture slots read and written
    };
    /// Call once for every frame whose accumulation writes the view's history.
    Frame begin(u32 view, u32 width, u32 height, u64 lights, bool historyValid) {
        View &v = views_[view];
        const bool allocate = v.width != width || v.height != height;
        const bool reset = allocate || v.lights != lights || !historyValid;
        v = {width, height, lights, v.current ^ 1u};
        return {reset, allocate, 2 * view + (v.current ^ 1u), 2 * view + v.current};
    }

  private:
    struct View {
        u32 width = 0, height = 0;
        u64 lights = 0;
        u32 current = 0;
    };
    std::array<View, HistoryRegistry::MaxViews> views_{};
};
#endif

} // namespace phosphor
