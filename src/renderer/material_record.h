#pragma once

// The GPUMaterial record of an authored material, for every path that builds one.

#include "renderer/gpu_types.h"
#include "renderer/material_description.h"

#include <algorithm>

namespace phosphor {

/// The bindless index of each core slot.  The caller chooses them: what a slot without a texture binds differs
/// by caller.
struct BaseTextures {
    u32 baseColor         = INVALID_TEXTURE_INDEX;
    u32 metallicRoughness = INVALID_TEXTURE_INDEX;
    u32 normal            = INVALID_TEXTURE_INDEX;
    u32 occlusion         = INVALID_TEXTURE_INDEX;
    u32 emissive          = INVALID_TEXTURE_INDEX;
};

/// The bindings of a material.  A slot without a texture binds the default (an override that removes a texture must not
/// leave the old one bound), a texture that is not resolved yet keeps the current one.
[[nodiscard]] inline BaseTextures bindBaseTextures(const BaseMaterial& b, const BaseTextures& current,
                                                   const BaseTextures& defaults) {
    const auto slot = [](const MaterialTextureRef& ref, u32 bound, u32 fallback) {
        if (!ref.present()) return fallback;
        return ref.index != INVALID_TEXTURE_INDEX ? ref.index : bound;
    };
    return {
        .baseColor         = slot(b.baseColorTexture, current.baseColor, defaults.baseColor),
        .metallicRoughness = slot(b.metallicRoughnessTexture, current.metallicRoughness, defaults.metallicRoughness),
        .normal            = slot(b.normalTexture, current.normal, defaults.normal),
        .occlusion         = slot(b.occlusionTexture, current.occlusion, defaults.occlusion),
        .emissive          = slot(b.emissiveTexture, current.emissive, defaults.emissive)};
}

/// The record bits that come from the base material.
inline constexpr u32 BASE_FLAGS = MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND;

/// The record bits that only the material description decides.  MATERIAL_FLAG_SCENE_THICKNESS is not one of
/// them: setDescriptionFlags can set it, but a record that already carries it keeps it.
inline constexpr u32 DESCRIPTION_FLAGS = (MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT) |
                                         MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;

/// The transform flags of a material: MATERIAL_FLAG_TEXTURE_TRANSFORM for a PerSlot one (its direct users keep
/// their uvs untouched), and MATERIAL_FLAG_LAYER_TRANSFORM when it is a layer of a stack (PerSlot or uniform:
/// nothing bakes a layer).  A uniform material that is both used directly (baked into the uvs of its primitives)
/// and as a layer carries ONLY the layer bit: no double application.
[[nodiscard]] inline u32 ttFlagBits(bool layerTarget, const MaterialDescription& d) {
    const TextureTransformStatus st = analyzeTextureTransforms(d).status;
    const bool perSlot = st == TextureTransformStatus::PerSlot;
    return (perSlot ? MATERIAL_FLAG_TEXTURE_TRANSFORM : 0u) |
           (layerTarget && (perSlot || st == TextureTransformStatus::Uniform) ? MATERIAL_FLAG_LAYER_TRANSFORM : 0u);
}

/// Replaces the DESCRIPTION_FLAGS of a record and adds the thickness bit (nullptr = no description).  `library`
/// resolves the layers of a stack; `layerTarget`: the material is itself a layer of one.
inline void setDescriptionFlags(GPUMaterial& g, const MaterialDescription* d,
                                const std::vector<MaterialDescription>& library, bool layerTarget) {
    g.flags &= ~DESCRIPTION_FLAGS;
    if (!d) return;
    g.flags |= (storedFeatureMask(d, library) << MATERIAL_FEATURE_SHIFT) |
               (sceneDepthThickness(*d) ? MATERIAL_FLAG_SCENE_THICKNESS : 0u) | ttFlagBits(layerTarget, *d);
}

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
    // A description may author a negative emission (emissive strength); the GPU never gets one.
    for (size_t i = 0; i < 3; ++i) g.emissive[i] = std::max(0.0f, b.emissive[i]);
    g.alphaCutoff    = blend ? 0.0f : b.alphaCutoff; // blend wins: glTF gives a cutoff to MASK only
    g.flags          = (b.doubleSided ? MATERIAL_FLAG_DOUBLE_SIDED : 0u) | (b.unlit ? MATERIAL_FLAG_UNLIT : 0u) |
                       (blend ? MATERIAL_FLAG_BLEND : 0u);
    g.extensionIndex = MATERIAL_EXTENSION_INVALID;
    return g;
}

} // namespace phosphor
