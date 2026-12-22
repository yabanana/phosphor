#pragma once

#include "renderer/history_registry.h"
#include "renderer/render_modes.h"
#include "rendergraph/render_graph.h"

#include <optional>
#include <utility>

namespace phosphor {

// Full-size (one element per pixel) lighting buffers per frame slot and per drawn view.  A kind that is not listed here
// for a mode is bound as a single element.  A view's two buffers are the previous and the next one of its history.
struct LightingBufferPlan {
    struct Counts {
        u32 diReservoirs = 0, diSurfaces = 0, giReservoirs = 0;
    };
    Counts slot, view;
};

constexpr LightingBufferPlan lightingBufferPlan(DirectLightingMode direct, GiMode gi) {
    const bool di = direct == DirectLightingMode::ReSTIR;
    LightingBufferPlan plan;
    // ReSTIR: candidates and spatial per slot; the temporal pass writes into the view, and reads last frame's surfaces.
    plan.slot.diReservoirs = di ? 2 : 0;
    plan.slot.diSurfaces   = di ? 0 : 1;
    plan.view.diReservoirs = di ? 2 : 0;
    plan.view.diSurfaces   = di ? 2 : 0;
    // The radiance cache mode has candidates only; DDGI shades from the probe atlases.
    plan.slot.giReservoirs = gi == GiMode::ReSTIR ? 2 : gi == GiMode::Cache ? 1 : 0;
    plan.view.giReservoirs = gi == GiMode::ReSTIR ? 2 : 0;
    return plan;
}

// Surfaces kept per view are the same memory across frames, yet no graph output: only the temporal pass needs them for
// the next frame, and a graph without it must still cull the passes that write them.
constexpr rg::ImportFlags diSurfaceImport(const LightingBufferPlan& plan) {
    return plan.view.diSurfaces ? rg::ImportNone : rg::ImportPerFrame;
}

// The previous and next history storage of each view that has been drawn.
template <class T>
class ViewHistories {
  public:
    struct Pair {
        T previous, next;
    };
    // Once per prepared frame of `view`, before history.begin().  The view's first frame creates the pair and has no
    // history; later, a valid history means that the view's last frame wrote `next`, which becomes `previous`.
    template <class Make>
    void prepare(HistoryRegistry& history, u32 view, Make make) {
        auto& pair = views_.at(view);
        if (!pair) {
            pair.emplace(Pair{make(), make()});
            history.invalidate(view, "new history storage");
        } else if (history.get(view).valid) {
            std::swap(pair->previous, pair->next);
        }
    }
    [[nodiscard]] const Pair& at(u32 view) const { return views_.at(view).value(); }
    // Releases every view's pair: the next prepare() creates it again.
    template <class Release>
    void release(Release release) {
        for (auto& pair : views_) {
            if (!pair) continue;
            release(pair->previous);
            release(pair->next);
            pair.reset();
        }
    }

  private:
    std::array<std::optional<Pair>, HistoryRegistry::MaxViews> views_{};
};

} // namespace phosphor
