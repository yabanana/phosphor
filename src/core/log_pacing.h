#pragma once

#include "core/types.h"

namespace phosphor {

/// Pacing of a log line for an event that can repeat every frame (F16 closure, OIT5 eighth review): occurrence n (counted from
/// 1) is logged when n <= first, then only when n is a power of two -- O(first + log2 n) lines.  The caller keeps the count and
/// reports the total at exit.
inline constexpr bool logOccurrence(u64 n, u64 first) { return n <= first || (n & (n - 1)) == 0; }

} // namespace phosphor
