#pragma once

#include "core/types.h"

#include <filesystem>
#include <string_view>

namespace phosphor {

/// Replaces the content of the file at `path` with `bytes`; false unless all of it reached the file.
[[nodiscard]] bool writeFile(const std::filesystem::path& path, std::string_view bytes);

/// Writes tightly packed 8-bit RGBA rows as a PNG; false unless the whole image reached the file.
[[nodiscard]] bool writePng(const std::filesystem::path& path, u32 width, u32 height, const u8* rgba);

} // namespace phosphor
