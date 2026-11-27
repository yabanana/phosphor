#pragma once
// F16 ticket 03: the command-line surface of F16 (parsing and validation behind `parseLaunchOptions`).
// Lane file: src/core/launch_options_f16.cpp (one section per lane).  Portable (phosphor_core).

#include "core/capture_signals.h"
#include "core/launch_options.h"
#include "core/types.h"

#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace phosphor {

// Host-side indices of the debug kinds that ticket 02 has no constant for (never GPU constants: the consumers 39 / 40 map them to
// 02's DECALS_DEBUG_* function-constant bits).  `--debug-decals-corrupt` in the order of the ticket's option table.
inline constexpr u32 DECAL_CORRUPT_NONE             = 0;
inline constexpr u32 DECAL_CORRUPT_MASK             = 1; // 37
inline constexpr u32 DECAL_CORRUPT_AFTER_GUIDES     = 2; // 38b1
inline constexpr u32 DECAL_CORRUPT_NO_OVERFLOW      = 3; // 38c
inline constexpr u32 DECAL_CORRUPT_QUAD_DERIVATIVES = 4; // 39
inline constexpr u32 DECAL_CORRUPT_NORMAL_LERP      = 5; // 40
inline constexpr u32 DECAL_CORRUPT_EMISSION_GUIDE   = 6; // 40
inline constexpr u32 DECAL_CORRUPT_ORDER            = 7; // 41
inline constexpr u32 DECAL_CORRUPT_ATTACH           = 8; // 41
inline constexpr u32 DECAL_CORRUPT_STALE            = 9; // 42
// `--debug-opaque-depth-corrupt` (23b).
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_NONE          = 0;
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH = 1;

enum class F16ParseResult : u8 { NotMine, Parsed, Failed };

/// How the lane parser reads the arguments after the option name; wraps the launcher's own `needValue` / `needCount` so the
/// error texts ("--x requires a value", "--x: expected a non-negative integer, got 'v'") stay the launcher's.
struct F16ArgReader {
    std::function<std::optional<std::string_view>()> value; // consumes the next argument; sets the error and returns nullopt when absent
    std::function<bool(u32&)>                        count; // consumes a non-negative integer; sets the error and returns false otherwise
};

/// Parse one F16 option.  NotMine: `arg` is not an F16 option (nothing consumed, `error` untouched).  Failed: `error` is set.
[[nodiscard]] F16ParseResult parseF16Option(std::string_view arg, F16ArgReader& reader, LaunchOptions& out, std::string& error);

/// Every "refused when" row of the ticket's option table and every capture-signal refusal, on the fully parsed options.  Runs last in
/// `parseLaunchOptions`, so the launcher's implications (`--upscaler`, `--fog`, `--lighting-denoise metalfx` force the visibility
/// path) are already applied.  Each message names both options.
[[nodiscard]] bool validateF16Options(const LaunchOptions& o, std::string& error);

/// Capture-signal ids 13-20 by name (`opaque`, `opaque-pyramid`, `opaque-depth`, `guide-albedo`, `guide-normal`, `guide-material`,
/// `guide-emission`, `resolve-normal`) and back; the name of an id outside 13-20 is nullptr.
[[nodiscard]] std::optional<u32> f16CaptureSignalId(std::string_view name);
[[nodiscard]] const char*        f16CaptureSignalName(u32 id);
/// The ids 13-20 whose producer exists in this build (23b: 15; 23 adds 13 and 14, 38a 16-20).  An id without one still exits 1 before
/// the first frame (the capture guard of the engine).
[[nodiscard]] bool               f16CaptureSignalHasProducer(u32 id);

/// Whether `--material-scenario` names a scenario of the transparency bench (ticket 04): the ten OIT rigs and their `/key=value`
/// forms, and the `pyr-checker` fixture of ticket 23 (valid, not one of the ten rigs).  False for every scenario of another
/// bench class.
[[nodiscard]] bool isTransparencyBenchScenario(std::string_view scenario);

/// Whether `--material-scenario` names a scenario of the particle bench (ticket 31a): `particles-pool`, `particles-pool-late`,
/// `particles-budget` and its `/bg=1`, `/n=1048576` forms.
[[nodiscard]] bool isParticleBenchScenario(std::string_view scenario);

/// Whether `--material-scenario` names a scenario of the decal bench (ticket 37): `decal-mask-64`, `decal-mask-near`,
/// `decal-mask-behind`, `decal-mask-appear`, `cost-decals` and `cost-decals/bg=1`.
[[nodiscard]] bool isDecalBenchScenario(std::string_view scenario);

/// Whether `--material-toggle-every` is accepted for a transparency-bench scenario (ticket 04): only for a scenario whose base name (the
/// text before the first `/`) is one of the literal list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle` and
/// whose spec declares a toggle target (`TransparencyValidation::toggleTarget`).
[[nodiscard]] bool transparencyToggleAccepted(std::string_view scenario, bool hasToggleTarget);

} // namespace phosphor
