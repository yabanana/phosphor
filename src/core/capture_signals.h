#pragma once
// F16 ticket 03: ids of the linear-capture signals added by F16 (`--capture-linear-signal`, `LaunchOptions::captureLinearSignal`).
// Ids 0-12 predate F16 and stay literals in the launcher; 13-20 are named here once.  Portable (phosphor_core): no Metal or
// Apple headers.  The names re-exported through renderer/f16_names.h.

#include "core/types.h"

namespace phosphor {

inline constexpr u32 CAPTURE_SIGNAL_OPAQUE         = 13; // the opaque colour pyramid's source HDR (first user: ticket 23)
inline constexpr u32 CAPTURE_SIGNAL_OPAQUE_PYRAMID = 14; // one pyramid level, `--capture-linear-level` (23)
inline constexpr u32 CAPTURE_SIGNAL_OPAQUE_DEPTH   = 15; // the opaque depth copy, R32F raw reverse-Z, scalar (23b)
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_ALBEDO   = 16; // GPUDISurface albedo after decals (38a)
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_NORMAL   = 17; // guide shading normal (38a)
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_MATERIAL = 18; // roughness, metallic, occlusion (38a)
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_EMISSION = 19; // the guide's packed emission (38a)
inline constexpr u32 CAPTURE_SIGNAL_RESOLVE_NORMAL = 20; // the resolve's shading normal (38a)

inline constexpr u32 CAPTURE_SIGNAL_F16_FIRST = CAPTURE_SIGNAL_OPAQUE;
inline constexpr u32 CAPTURE_SIGNAL_F16_LAST  = CAPTURE_SIGNAL_RESOLVE_NORMAL;

/// Signals stored as one channel (the linear capture writes them as a scalar plane).  Of ids 13-20 only the opaque depth copy.
[[nodiscard]] constexpr bool captureSignalIsScalarF16(u32 id) { return id == CAPTURE_SIGNAL_OPAQUE_DEPTH; }

} // namespace phosphor
