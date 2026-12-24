#pragma once
#include "renderer/history_registry.h"
#include <optional>

namespace phosphor {

// What changed for one view since that view was last observed.  Views are drawn on different frames, so a change or a
// one-frame reset must reach each of them when its own turn comes.
class ViewChangeTracker {
  public:
    struct Change {
        bool softChange, reset;
    };

    Change observe(u32 view, u64 epoch, bool reset) {
        resets_ += reset;
        std::optional<Seen> &seen = views_.at(view);
        const Change change{!seen || seen->epoch != epoch, !seen || seen->resets != resets_};
        seen = Seen{epoch, resets_};
        return change;
    }

  private:
    struct Seen {
        u64 epoch, resets;
    };
    u64 resets_ = 0;
    std::array<std::optional<Seen>, HistoryRegistry::MaxViews> views_{};
};

} // namespace phosphor
