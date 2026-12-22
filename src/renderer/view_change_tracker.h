#pragma once
#include "renderer/history_registry.h"
#include <cstring>
#include <optional>

namespace phosphor {

// What changed for one view since that view was last observed.  Views are drawn on different frames, so a change or a
// one-frame reset must reach each of them when its own turn comes.
class ViewChangeTracker {
  public:
    struct Change {
        bool softChange, sameCamera, reset;
    };

    Change observe(u32 view, u64 epoch, const float (&viewProjection)[16], bool reset) {
        resets_ += reset;
        std::optional<Seen> &seen = views_.at(view);
        const Change change{!seen || seen->epoch != epoch,
                            seen && std::memcmp(seen->viewProjection.data(), viewProjection, sizeof(viewProjection)) == 0,
                            resets_ != (seen ? seen->resets : 0)};
        seen = Seen{epoch, resets_, std::to_array(viewProjection)};
        return change;
    }

  private:
    struct Seen {
        u64 epoch, resets;
        std::array<float, 16> viewProjection;
    };
    u64 resets_ = 0;
    std::array<std::optional<Seen>, HistoryRegistry::MaxViews> views_{};
};

} // namespace phosphor
