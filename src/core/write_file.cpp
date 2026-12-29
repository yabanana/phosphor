#include "core/write_file.h"

#include <stb_image_write.h>

#include <fstream>
#include <string>

namespace phosphor {

bool writeFile(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << bytes;
    out.close(); // a short write may only show when the buffer is flushed
    return out.good();
}

bool writePng(const std::filesystem::path& path, u32 width, u32 height, const u8* rgba) {
    // Encoded in memory: stbi_write_png ignores a failed or short write of the file.
    std::string png;
    const auto append = [](void* out, void* data, int size) {
        static_cast<std::string*>(out)->append(static_cast<const char*>(data), static_cast<size_t>(size));
    };
    return stbi_write_png_to_func(append, &png, static_cast<int>(width), static_cast<int>(height), 4, rgba,
                                  static_cast<int>(width) * 4) &&
           writeFile(path, png);
}

} // namespace phosphor
