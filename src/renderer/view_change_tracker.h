#pragma once
#include "renderer/history_registry.h"
#include <utility>

namespace phosphor {

// Views are drawn on different frames, so a change of the scene must reach each of them when its own turn comes.
class ViewChangeTracker {
  public:
    ViewChangeTracker() { seen_.fill(~u64{0}); } // a view not drawn yet has seen no epoch

    /// Whether `epoch` differs from the one that `view` observed last.
    bool observe(u32 view, u64 epoch) { return std::exchange(seen_.at(view), epoch) != epoch; }

  private:
    std::array<u64, HistoryRegistry::MaxViews> seen_;
};

} // namespace phosphor
