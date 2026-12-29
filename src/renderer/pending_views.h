#pragma once
#include "core/types.h"

namespace phosphor {

// The views that have not yet shown the last camera cut.  A frame shows one view and an iteration may
// show none, so a cut outlives the iteration that reports it: only a frame that will be shown takes it.
struct PendingViews {
    u32 bits = 0;

    constexpr void raise() { bits = ~0u; }
    [[nodiscard]] constexpr bool take(u32 view) {
        const u32 bit = 1u << view;
        const bool pending = (bits & bit) != 0u;
        bits &= ~bit;
        return pending;
    }
};

} // namespace phosphor
