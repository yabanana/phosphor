#include "scene/gltf_contained_fs.h"

#include <tiny_gltf.h> // declarations only; the implementation lives in gltf_loader.cpp

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <stdexcept>

namespace phosphor {
namespace {

// Unlike tinygltf's own decoder it keeps a '+', which only HTML forms use for a space.
std::string percentDecoded(const std::string& uri) {
    std::string path;
    for (size_t i = 0; i < uri.size(); ++i) {
        const char* digits = uri.data() + i + 1;
        unsigned char byte = 0;
        if (uri[i] == '%' && i + 2 < uri.size() && std::from_chars(digits, digits + 2, byte, 16).ptr == digits + 2) {
            path += static_cast<char>(byte);
            i += 2;
        } else {
            path += uri[i];
        }
    }
    return path;
}

/// Throws unless `path`, relative to `directory` ("" = the current one), stays inside it.
void requireContained(const std::string& directory, const std::string& path) {
    namespace fs = std::filesystem;
    std::string slashes = path;
    std::replace(slashes.begin(), slashes.end(), '\\', '/');
    if (slashes.starts_with('/') || slashes.find(':', 1) == 1 || slashes.starts_with("file:") ||
        slashes.find("://") != std::string::npos)
        throw std::runtime_error("URI '" + path + "' is absolute or has a scheme");
    const fs::path segments = slashes;
    if (std::find(segments.begin(), segments.end(), "..") != segments.end())
        throw std::runtime_error("URI '" + path + "' contains a '..' segment");
    const fs::path base = fs::canonical("." / fs::path(directory)), resolved = fs::weakly_canonical(base / path);
    if (std::mismatch(base.begin(), base.end(), resolved.begin(), resolved.end()).first != base.end())
        throw std::runtime_error("URI '" + path + "' resolves outside the asset directory");
}

} // namespace

void containFileSystem(tinygltf::TinyGLTF& loader, const std::string& mainFile) {
    loader.SetURICallbacks({
        .encode = nullptr,
        .decode = [](const std::string& uri, std::string* path, void*) {
            *path = percentDecoded(uri);
            // tinygltf would open the name before the NUL.
            if (path->find('\0') != std::string::npos) throw std::runtime_error("URI '" + uri + "' contains a NUL byte");
            return true;
        },
        .user_data = nullptr,
    });

    // tinygltf opens only what FileExists has accepted, and asks for each URI in the directory of the main file, then in
    // the current one.
    const std::string directory = mainFile.substr(0, mainFile.find_last_of("/\\") + 1);
    loader.SetFsCallbacks({
        .FileExists = [directory](const std::string& path, void* user) {
            if (!path.starts_with(directory)) return false;
            requireContained(directory, path.substr(directory.size()));
            return tinygltf::FileExists(path, user);
        },
        .ExpandFilePath     = &tinygltf::ExpandFilePath,
        .ReadWholeFile      = &tinygltf::ReadWholeFile,
        .WriteWholeFile     = &tinygltf::WriteWholeFile,
        .GetFileSizeInBytes = &tinygltf::GetFileSizeInBytes,
        .user_data          = nullptr,
    });
}

} // namespace phosphor
