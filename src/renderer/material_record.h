#pragma once

// The GPUMaterial record of an authored material, for every path that builds one.

#include "renderer/gpu_types.h"
#include "renderer/material_description.h"

namespace phosphor {

/// The bindless index of each core slot.  The caller chooses them: what a slot without a texture binds differs by caller.
struct BaseTextures {
    u32 baseColor;
    u32 metallicRoughness;
    u32 normal;
    u32 occlusion;
    u32 emissive;
};

/// The record bits that come from the base material.
inline constexpr u32 BASE_FLAGS = MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND;

/// The record without extension data: the store allocates extension groups and transform blocks.
[[nodiscard]] inline GPUMaterial baseRecord(const BaseMaterial& b, const BaseTextures& textures) {
    const bool blend = b.alphaMode == MaterialAlphaMode::Blend;
    GPUMaterial g{};
    for (size_t i = 0; i < 4; ++i) g.baseColor[i] = b.baseColor[i];
    g.metallic             = b.metallic;
    g.roughness            = b.roughness;
    g.normalScale          = b.normalScale;
    g.occlusionStrength    = b.occlusionStrength;
    g.baseColorTex         = textures.baseColor;
    g.metallicRoughnessTex = textures.metallicRoughness;
    g.normalTex            = textures.normal;
    g.occlusionTex         = textures.occlusion;
    g.emissiveTex          = textures.emissive;
    for (size_t i = 0; i < 3; ++i) g.emissive[i] = b.emissive[i];
    g.alphaCutoff    = blend ? 0.0f : b.alphaCutoff; // blend wins: glTF gives a cutoff to MASK only
    g.flags          = (b.doubleSided ? MATERIAL_FLAG_DOUBLE_SIDED : 0u) | (b.unlit ? MATERIAL_FLAG_UNLIT : 0u) |
                       (blend ? MATERIAL_FLAG_BLEND : 0u);
    g.extensionIndex = MATERIAL_EXTENSION_INVALID;
    return g;
}

} // namespace phosphor
