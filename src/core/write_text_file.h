#pragma once

#include <filesystem>
#include <fstream>
#include <string_view>

namespace phosphor {

/// Replaces the content of the file at `path` with `text`; false unless all of it reached the file.
[[nodiscard]] inline bool writeTextFile(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    out.close(); // a short write may only show when the buffer is flushed
    return out.good();
}

} // namespace phosphor
