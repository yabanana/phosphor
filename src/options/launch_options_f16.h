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

/// Every "refused when" row of the ticket's option table and every capture-signal refusal, on the fully parsed options.  Runs last in
/// `parseLaunchOptions`, so the launcher's implications (`--upscaler` and `--fog` force the visibility path) are already applied.
/// Each message names both options.  `given` tells an option written with its default value from one left out.
[[nodiscard]] bool validateF16Options(const LaunchOptions& o, const GivenOptions& given, std::string& error);

} // namespace phosphor
