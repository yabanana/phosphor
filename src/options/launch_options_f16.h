#pragma once
// The F16 rules between command-line options and the names of their capture signals and bench scenarios.
// Portable (phosphor_core).

#include "core/capture_signals.h"
#include "core/types.h"
#include "options/launch_options.h"

#include <optional>
#include <string>
#include <string_view>

namespace phosphor {

// `--debug-opaque-depth-corrupt` (23b).
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_NONE          = 0;
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH = 1;

/// The particle options written on the command line, whatever their value: `--particles off` refuses them.
struct GivenParticleOptions {
    bool capacity = false, sort = false;
};

/// Every "refused when" row of the ticket's option table and every capture-signal refusal, on the fully parsed options.  Runs last in
/// `parseLaunchOptions`, so the launcher's implications (`--upscaler`, `--fog`, `--lighting-denoise metalfx` force the visibility
/// path) are already applied.  Each message names both options.
[[nodiscard]] bool validateF16Options(const LaunchOptions& o, const GivenParticleOptions& given, std::string& error);

/// Capture-signal ids 13-20 by name (`opaque`, `opaque-pyramid`, `opaque-depth`, `guide-albedo`, `guide-normal`, `guide-material`,
/// `guide-emission`, `resolve-normal`) and back; the name of an id outside 13-20 is nullptr.
[[nodiscard]] std::optional<u32> f16CaptureSignalId(std::string_view name);
[[nodiscard]] const char*        f16CaptureSignalName(u32 id);
/// The ids 13-20 whose producer exists in this build (23b: 15; 23 adds 13 and 14, 38a 16-20).  An id without one still exits 1 before
/// the first frame (the capture guard of the engine).
[[nodiscard]] bool               f16CaptureSignalHasProducer(u32 id);

/// Whether `--material-toggle-every` is accepted for a transparency-bench scenario (ticket 04): only for a scenario whose base name (the
/// text before the first `/`) is one of the literal list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle` and
/// whose spec declares a toggle target (`TransparencyValidation::toggleTarget`).
[[nodiscard]] bool transparencyToggleAccepted(std::string_view scenario, bool hasToggleTarget);

} // namespace phosphor
