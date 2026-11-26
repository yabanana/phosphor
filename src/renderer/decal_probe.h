#pragma once

// F16 ticket 42: the host rules of the decal temporal probe (no Metal or Apple header).
// RED STUBS (step 1): inert; the rules arrive in step 2.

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

class DecalStaleRows {
public:
    void reset() {}
    void remember(std::span<const GPUDecal>) {}
    [[nodiscard]] std::span<const GPUDecal> rows() const { return {}; }

private:
    std::array<GPUDecal, DECAL_MAX> rows_{};
    u32                             count_ = 0;
};
inline constexpr char kDecalHistoryKeyDiagnostic[] = "PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY";
[[nodiscard]] inline bool decalHistoryKeyDiagnostic(const char*, const LaunchOptions&) { return false; }

} // namespace phosphor
