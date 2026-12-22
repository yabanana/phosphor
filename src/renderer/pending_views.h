#pragma once
#include "core/types.h"

namespace phosphor {

// The views that have not yet shown the last camera cut.  A frame shows one view and an iteration may
// show none, so a cut outlives the iteration that reports it.
struct PendingViews {
    u32 bits = 0;

    constexpr void raise(u32 views) { bits = (1u << views) - 1u; }
    [[nodiscard]] constexpr bool pending(u32 view) const { return (bits >> view & 1u) != 0u; }
    constexpr void delivered(u32 view) { bits &= ~(1u << view); }
};

} // namespace phosphor
