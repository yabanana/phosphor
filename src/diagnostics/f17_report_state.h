#pragma once
// F17 ticket 03b: the requested state of the `post` report object (schema 14).
// Portable (phosphor_core): doctests call it with parsed options; the engine call is added by ticket 07b.

#include "core/launch_options.h"
#include "core/launch_options_f17.h"
#include "core/types.h"
#include "diagnostics/bench_report.h"

#include <string>

namespace phosphor {

inline void fillF17ReportState(const LaunchOptions& o, PostReport& out) {
    (void)o;
    (void)out;
}

} // namespace phosphor
