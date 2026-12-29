#pragma once

#include "core/types.h"

#include <string>
#include <string_view>

namespace phosphor {

/// The check frames of a --debug-* N: N-1, 2N-1, ... of the 0-based frame index (3 and 7 for N = 4).  N = 0 has none.
[[nodiscard]] constexpr bool isCheckFrame(u64 frame, u32 period) { return period != 0 && (frame + 1) % period == 0; }

/// The verdict line of a self-check that was requested and never ran, empty otherwise: a run that passes prints
/// nothing new (tools/visual_check.sh accepts a fixed list of lines).
inline std::string selfCheckMissingLine(std::string_view name, bool requested, u64 performed) {
    if (!requested || performed != 0) return {};
    return "SELF-CHECK " + std::string(name) + " | performed 0 | FAIL";
}

} // namespace phosphor
