#pragma once

#include <string>

namespace tinygltf {
class TinyGLTF;
} // namespace tinygltf

namespace phosphor {

/// Makes `loader` resolve every image and buffer URI of `mainFile` inside the directory of that file: decoded once, then
/// refused before anything is opened when it is absolute, has a scheme or a '..' segment, holds a NUL or leads outside
/// through a symlink.  A refusal leaves the load as a std::runtime_error: tinygltf would only warn about an image.
void containFileSystem(tinygltf::TinyGLTF& loader, const std::string& mainFile);

} // namespace phosphor
