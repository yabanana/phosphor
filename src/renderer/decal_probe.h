#pragma once

// F16 ticket 42: the host rules of the decal temporal probe (no Metal or Apple header).
//   * DecalStaleRows: the previous frame's decal table in fixed storage (`--debug-decals-corrupt stale`: frame n uploads the table of
//     frame n-1 and the tile masks are built from it).
//   * decalHistoryKeyDiagnostic: the test-only switch PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 (outcome B, the per-pixel decal history
//     key folded into the guides' material revision), refused at start-up wherever it cannot act (the 38a / 38b2 precedent).

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "core/types.h"
#include "renderer/gpu_types.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace phosphor {

/// The previous frame's table: the ticket's preallocated 64 x 128 B copy, no allocation per frame.  `remember` keeps the first
/// DECAL_MAX rows of what it is given; `reset` forgets them (a scene load).
class DecalStaleRows {
public:
    void reset() { count_ = 0; }
    void remember(std::span<const GPUDecal> rows) {
        count_ = static_cast<u32>(std::min<size_t>(rows.size(), rows_.size()));
        std::copy_n(rows.begin(), count_, rows_.begin());
    }
    [[nodiscard]] std::span<const GPUDecal> rows() const { return {rows_.data(), count_}; }

private:
    std::array<GPUDecal, DECAL_MAX> rows_{};
    u32                             count_ = 0;
};

/// The environment variable of the test-only switch.
inline constexpr char kDecalHistoryKeyDiagnostic[] = "PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY";

/// `value` is the environment variable (nullptr or empty = unset).  Unset -> false; any value other than "1" throws; "1" where the
/// decal module does not exist (the `initF16Decals` rule), without the direct-lighting module (the condition that creates
/// DirectLightingPasses: the key lives in the guides' material revision) or with `--debug-decals-corrupt after-guides` (the guides
/// kernel is served without DECALS) throws std::invalid_argument; else true.
[[nodiscard]] inline bool decalHistoryKeyDiagnostic(const char* value, const LaunchOptions& o) {
    if (value == nullptr || *value == '\0') return false;
    const std::string_view text(value);
    if (text != "1")
        throw std::invalid_argument(std::string("PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY must be 1 (got '") + value + "')");
    if (!o.visibility || !o.decals || o.tileResolve || o.adaptiveShading || o.graphScenario.has_value())
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 acts only where the decal module exists (--render-path "
                                    "visibility, --decals on, no --tile-resolve / --adaptive-shading / --graph-scenario)");
    const bool directLighting = o.directLighting != DirectLightingMode::Legacy || o.gi != GiMode::Off || o.reflections != ReflectionMode::Off ||
                                o.ao != AoMode::Off || o.lightingDenoise != LightingDenoiseMode::Off || o.fog;
    if (!directLighting)
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 requires the direct-lighting module (--lighting "
                                    "clustered|brute|restir, --gi, --reflections, --ao, --lighting-denoise or --fog): the key lives in the "
                                    "guides' material revision");
    if (o.debugDecalsCorrupt == DECAL_CORRUPT_AFTER_GUIDES)
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 is refused with --debug-decals-corrupt after-guides (the guides "
                                    "kernel is served without DECALS)");
    return true;
}

} // namespace phosphor
