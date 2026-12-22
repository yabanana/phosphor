#pragma once

#include "core/types.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace phosphor {

/// The whole text as a decimal unsigned 32-bit integer.
[[nodiscard]] inline std::optional<u32> readU32(std::string_view text) {
    u32 value = 0;
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return value;
}

/// The whole text as a finite number, with the syntax of std::strtof.
[[nodiscard]] inline std::optional<float> readFloat(std::string_view text) {
    const std::string copy(text); // strtof needs the terminator
    char* end = nullptr;
    const float value = std::strtof(copy.c_str(), &end);
    if (copy.empty() || end != copy.c_str() + copy.size() || !std::isfinite(value)) return std::nullopt;
    return value;
}

} // namespace phosphor
