#pragma once
// F16 ticket 03: the order in which the transparency bench (ticket 04) creates its blended instances (`--debug-oit-order`).
// One shared mesh and one bucket make it the slot order and the tie order of ticket 11's sort.  Portable, no includes beyond
// types, so `TestBenchParams` can carry it without the launcher header.

#include "core/types.h"

namespace phosphor {

enum class OitOrderKind : u8 { Forward, Reversed, Shuffle };

struct OitOrder {
    OitOrderKind kind = OitOrderKind::Forward;
    u32          seed = 0; // Shuffle only: the Fisher-Yates seed, 1 ... 2^32-1

    friend bool operator==(const OitOrder&, const OitOrder&) = default;
};

} // namespace phosphor
