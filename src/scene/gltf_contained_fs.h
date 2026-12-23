#pragma once

#include <string>

namespace tinygltf {
class TinyGLTF;
} // namespace tinygltf

namespace phosphor {

/// Makes `loader` resolve every image and buffer URI of `mainFile` inside the directory of that file: decoded once,
/// then refused before anything is opened when it is absolute, has a scheme or a '..' segment, holds a NUL or leads
/// outside through a symlink.  A refusal is written to `refusal`, which must outlive the load; tinygltf only warns
/// about an image, so the caller checks `refusal` whatever the load returns.
void containFileSystem(tinygltf::TinyGLTF& loader, const std::string& mainFile, std::string& refusal);

} // namespace phosphor
