#pragma once
// History of the subsurface walk accumulation (shaders/subsurface_accumulate.metal).
#include "renderer/gpu_types.h"
#ifndef __METAL_VERSION__
#include "renderer/history_registry.h"
#include <array>
#include <optional>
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
    /// Every frame of a view calls begin (the accumulation writes its history) or drop (it does not).
    Frame begin(u32 view, u32 width, u32 height, u64 lights, bool historyValid) {
        View &v = views_[view];
        const bool allocate = v.width != width || v.height != height;
        const bool reset = allocate || v.lights != lights || !historyValid;
        v = {width, height, lights, v.current ^ 1u};
        return {reset, allocate, 2 * view + (v.current ^ 1u), 2 * view + v.current};
    }
    /// The next begin resets: a camera cut or a scene change may have passed unseen.
    void drop(u32 view) { views_[view].lights.reset(); }

  private:
    struct View {
        u32 width = 0, height = 0;
        std::optional<u64> lights; // empty: the previous texture was not written
        u32 current = 0;
    };
    std::array<View, HistoryRegistry::MaxViews> views_{};
};
#endif

} // namespace phosphor
