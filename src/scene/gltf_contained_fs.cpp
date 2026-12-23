#include "scene/gltf_contained_fs.h"

#include <tiny_gltf.h> // declarations only; the implementation lives in gltf_loader.cpp

#include <algorithm>
#include <charconv>
#include <filesystem>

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

/// Whether `path`, relative to `directory` ("" = the current one), stays inside it.  Writes `refusal` when it does not.
bool isContained(const std::string& directory, const std::string& path, std::string& refusal) {
    namespace fs = std::filesystem;
    std::string slashes = path;
    std::replace(slashes.begin(), slashes.end(), '\\', '/');
    if (slashes.starts_with('/') || slashes.find(':', 1) == 1 || slashes.starts_with("file:") ||
        slashes.find("://") != std::string::npos) {
        refusal = "URI '" + path + "' is absolute or has a scheme";
        return false;
    }
    const fs::path segments = slashes;
    if (std::find(segments.begin(), segments.end(), "..") != segments.end()) {
        refusal = "URI '" + path + "' contains a '..' segment";
        return false;
    }
    const fs::path base = fs::canonical("." / fs::path(directory)), resolved = fs::weakly_canonical(base / path);
    if (std::mismatch(base.begin(), base.end(), resolved.begin(), resolved.end()).first != base.end()) {
        refusal = "URI '" + path + "' resolves outside the asset directory";
        return false;
    }
    return true;
}

} // namespace

void containFileSystem(tinygltf::TinyGLTF& loader, const std::string& mainFile, std::string& refusal) {
    loader.SetURICallbacks({
        .encode = nullptr,
        .decode = [&refusal](const std::string& uri, std::string* path, void*) {
            *path = percentDecoded(uri);
            if (path->find('\0') == std::string::npos) return true;
            refusal = "URI '" + uri + "' contains a NUL byte"; // tinygltf would open the name before it
            return false;
        },
        .user_data = nullptr,
    });

    // tinygltf opens only what FileExists has accepted, and asks for each URI in the directory of the main file, then in
    // the current one.
    const std::string directory = mainFile.substr(0, mainFile.find_last_of("/\\") + 1);
    loader.SetFsCallbacks({
        .FileExists = [directory, &refusal](const std::string& path, void* user) {
            return path.starts_with(directory) && isContained(directory, path.substr(directory.size()), refusal) &&
                   tinygltf::FileExists(path, user);
        },
        .ExpandFilePath     = &tinygltf::ExpandFilePath,
        .ReadWholeFile      = &tinygltf::ReadWholeFile,
        .WriteWholeFile     = &tinygltf::WriteWholeFile,
        .GetFileSizeInBytes = &tinygltf::GetFileSizeInBytes,
        .user_data          = nullptr,
    });
}

} // namespace phosphor
