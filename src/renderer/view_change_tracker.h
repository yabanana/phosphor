#pragma once
#include "renderer/history_registry.h"
#include <cstring>

namespace phosphor {

// What changed for one view since that view was last observed.  Views are drawn on different frames, so a change must
// reach each of them when its own turn comes.
class ViewChangeTracker {
  public:
    struct Change {
        bool softChange, sameCamera;
    };

    Change observe(u32 view, u64 epoch, const float (&viewProjection)[16]) {
        Seen &seen = views_.at(view);
        const Change change{seen.epoch != epoch,
                            std::memcmp(seen.viewProjection.data(), viewProjection, sizeof(viewProjection)) == 0};
        seen = {epoch, std::to_array(viewProjection)};
        return change;
    }

  private:
    struct Seen { // the defaults, for a view not drawn yet, equal no epoch and no camera
        u64 epoch = ~u64{0};
        std::array<float, 16> viewProjection{};
    };
    std::array<Seen, HistoryRegistry::MaxViews> views_{};
};

} // namespace phosphor
