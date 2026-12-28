#pragma once

// glTF material description parsing.
//
// tinygltf v2.9.7 keeps every KHR_materials_* extension as an unparsed
// `tinygltf::Value` tree (texture references inside extensions are plain Value
// objects, not TextureInfo).  This module converts those trees, plus the core
// material, into a MaterialDescription and the support-report input.
// Portable: no Metal, no GPU.

#include "core/types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"

#include <glm/glm.hpp>

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tinygltf {
struct Material;
class Model;
} // namespace tinygltf

namespace phosphor {

/// Maps a glTF texture index to a bindless texture index (the loader loads and
/// caches the image; tests pass an identity function).  `sRGB` selects the
/// colour space the specification defines for the slot.  Returning
/// INVALID_TEXTURE_INDEX means the texture cannot be resolved (index out of
/// range, no image): the slot stays empty and a warning is recorded.
using GltfTextureResolver = std::function<u32(int gltfTexture, bool sRGB)>;

struct GltfMaterialParse {
    MaterialDescription description;
    MaterialSourceInfo  info;
};

/// Convert one glTF material.  Textures are resolved base slots first
/// (baseColor, metallicRoughness, normal, occlusion, emissive), then the
/// extension slots.  Out-of-range values are kept as authored (validate()
/// reports them), except an index of refraction outside its domain, which
/// becomes the default (specular 1.5, iridescence 1.3).  That replacement,
/// malformed extension JSON, a negative emissiveStrength or texCoord and
/// unresolvable texture indices are noted in `info.warnings` (a negative
/// texCoord is read as UV set 0, an unresolvable texture as none).
[[nodiscard]] GltfMaterialParse parseGltfMaterial(const tinygltf::Material& material,
                                                  const GltfTextureResolver& resolve);

/// What the renderer does with the feature that a glTF extension encodes; none
/// for an extension the loader does not understand.
[[nodiscard]] std::optional<SupportLevel> extensionSupport(std::string_view name,
                                                           const MaterialSupportTable& table = currentSupportTable());

/// One required extension the loader cannot honour, with the reason.
struct RequiredExtensionProblem {
    std::string name;
    std::string reason;
};

/// glTF 2.0 section 3.2: an asset whose `extensionsRequired` lists an
/// extension that cannot be honoured should not be loaded.  An extension is
/// honoured only when its feature is rendered (implemented or approximated),
/// and a required KHR_texture_transform additionally needs every material to
/// sample a single UV set.  Returns the problems (empty = loadable).
[[nodiscard]] std::vector<RequiredExtensionProblem> unsupportedRequiredExtensions(
    const tinygltf::Model& model, const MaterialSupportTable& table = currentSupportTable());

/// Optional (`extensionsUsed` but not required) extensions the loader does not
/// understand, in file order.
[[nodiscard]] std::vector<std::string> unknownOptionalExtensions(const tinygltf::Model& model);

/// Apply the transform to the UV0 stream in place (uv' = T * R * S * uv).
void bakeUvTransform(const UvTransform& transform, std::vector<glm::vec2>& uvs);

/// The supplied tangent frame of uvs baked through `transform`, in place: the same texel axes the per-slot GPU path derives
/// (texXfRotateOn, shaders/texture_transform_core.h).  T = dP/du and B = -dP/dv = cross(N, T) * w (engine convention); with
/// uv' = M uv + o the axes are T' = inv00 T - inv10 B and B' = -inv01 T + inv11 B.  T' is orthogonalised against N and w' is the
/// side of B'.  A singular M, or a degenerate frame, leaves the tangent unchanged.  So does an empty
/// `normals`; otherwise `normals` and `tangents` have the same size.
void bakeTangentFrame(const UvTransform& transform, const std::vector<glm::vec3>& normals, std::vector<glm::vec4>& tangents);

} // namespace phosphor
