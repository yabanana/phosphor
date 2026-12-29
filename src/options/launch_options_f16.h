#pragma once
// The F16 rules between command-line options.
// Portable (phosphor_core).

#include "core/capture_signals.h"
#include "core/types.h"
#include "options/launch_options.h"

#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

struct Option;
using GivenOptions = std::vector<const Option*>; // the options written on the command line

// `--debug-opaque-depth-corrupt` (23b).
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_NONE          = 0;
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH = 1;

/// Every "refused when" row of the ticket's option table and every capture-signal refusal, on the fully parsed options.  Runs last in
/// `parseLaunchOptions`, so the launcher's implications (`--upscaler` and `--fog` force the visibility path) are already applied.
/// Each message names both options.  `given` tells an option written with its default value from one left out.
[[nodiscard]] bool validateF16Options(const LaunchOptions& o, const GivenOptions& given, std::string& error);

/// Whether `--material-toggle-every` is accepted for a transparency-bench scenario (ticket 04): only for a scenario whose base name (the
/// text before the first `/`) is one of the literal list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle` and
/// whose spec declares a toggle target (`TransparencyValidation::toggleTarget`).
[[nodiscard]] bool transparencyToggleAccepted(std::string_view scenario, bool hasToggleTarget);

} // namespace phosphor
