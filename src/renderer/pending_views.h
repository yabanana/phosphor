#pragma once
#include "core/types.h"

namespace phosphor {

// The views that have not yet shown an event of one frame, a camera cut or a reset.  A frame shows one view and an
// iteration may show none, so the event outlives the iteration that reports it.
struct PendingViews {
    u32 bits = 0;

    constexpr void raise() { bits = ~0u; }
    [[nodiscard]] constexpr bool pending(u32 view) const { return (bits >> view & 1u) != 0u; }
    constexpr void delivered(u32 view) { bits &= ~(1u << view); }
};

} // namespace phosphor
