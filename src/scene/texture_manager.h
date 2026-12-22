#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"
#include <string>
#include <unordered_map>

namespace phosphor {

// ---------------------------------------------------------------------------
// TextureManager -- API-agnostic front end for bindless textures.
//
// Decoding, RGBA expansion, path de-duplication and the default textures live
// here; a graphics backend derives from it and implements createTexture(),
// which uploads tightly packed RGBA8 pixels and returns the bindless index.
// ---------------------------------------------------------------------------

class TextureManager {
public:
    virtual ~TextureManager() = default;

    TextureManager(const TextureManager&) = delete;
    TextureManager& operator=(const TextureManager&) = delete;

    /// Load a texture from disk. Returns its bindless index, or
    /// INVALID_TEXTURE_INDEX when there is none: the caller knows the slot and
    /// so its default. Loading the same path twice returns the cached index.
    u32 loadTexture(const std::string& path, bool sRGB = true);

    /// Load a texture from 8-bit pixels already in memory (1-4 components).
    /// Returns INVALID_TEXTURE_INDEX on failure.
    u32 loadTextureFromMemory(const u8* data, u32 width, u32 height, u32 components, bool sRGB = true);

    /// Create the four default 1x1 textures used as fallbacks (idempotent).
    ///   - white:  (255, 255, 255, 255) for base color / occlusion
    ///   - normal: (128, 128, 255, 255) for a flat tangent-space normal
    ///   - black:  (0, 0, 0, 255) for emissive
    ///   - MR:     (255, 255, 255, 255) so the metallic/roughness factors pass through
    void createDefaultTextures();

    u32 getDefaultWhite()  const { return defaultWhite_; }
    u32 getDefaultNormal() const { return defaultNormal_; }
    u32 getDefaultBlack()  const { return defaultBlack_; }
    u32 getDefaultMR()     const { return defaultMR_; }

    /// Number of textures created so far.
    [[nodiscard]] virtual u32 textureCount() const = 0;

protected:
    TextureManager() = default;

    /// Upload width * height RGBA8 pixels; return the bindless index, or
    /// INVALID_TEXTURE_INDEX on failure.
    virtual u32 createTexture(const u8* rgba, u32 width, u32 height, bool sRGB) = 0;

private:
    std::unordered_map<std::string, u32> loadedPaths_[2]; // one per colour space: [sRGB]
    bool defaultsCreated_ = false;
    u32 defaultWhite_  = 0;
    u32 defaultNormal_ = 0;
    u32 defaultBlack_  = 0;
    u32 defaultMR_     = 0;
};

} // namespace phosphor
