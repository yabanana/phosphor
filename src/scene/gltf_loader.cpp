// tinygltf implementation: define these before including the header.
// This translation unit also provides the stb_image implementation used by
// TextureManager, and lets tinygltf decode embedded images with it.
#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <tiny_gltf.h>

#include "scene/gltf_loader.h"
#include "scene/gltf_contained_fs.h"
#include "scene/gltf_material_extensions.h"
#include "scene/gltf_lights.h"
#include "scene/mesh_processing.h"
#include "scene/scene_builder.h"
#include "renderer/material_record.h"
#include "core/log.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace phosphor {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The element that a glTF index names, nullptr when the file has none (-1 is tinygltf's "absent").
template <typename T>
static const T* elementAt(const std::vector<T>& list, int index) {
    const auto at = static_cast<size_t>(index); // a negative index wraps past the end
    return at < list.size() ? &list[at] : nullptr;
}

struct AccessorView {
    const tinygltf::Accessor& accessor;
    const u8* data; // first element
    size_t stride;
};

/// The accessor and where its elements are, once all of them are known to lie inside their buffer view.
static std::optional<AccessorView> viewAccessor(const tinygltf::Model& model, int index, std::string& problem) {
    const tinygltf::Accessor* found = elementAt(model.accessors, index);
    if (!found) {
        problem = "accessor index out of range";
        return std::nullopt;
    }
    const tinygltf::Accessor& accessor = *found;
    const int componentSize = tinygltf::GetComponentSizeInBytes(static_cast<u32>(accessor.componentType));
    const int components = tinygltf::GetNumComponentsInType(static_cast<u32>(accessor.type));
    if (componentSize <= 0 || components <= 0) {
        problem = "unknown accessor type";
        return std::nullopt;
    }
    if (accessor.sparse.isSparse) {
        problem = "sparse accessor not supported";
        return std::nullopt;
    }
    const tinygltf::BufferView* view = elementAt(model.bufferViews, accessor.bufferView);
    const tinygltf::Buffer* buffer = view ? elementAt(model.buffers, view->buffer) : nullptr;
    if (!buffer) {
        problem = "no buffer view, or one without a buffer";
        return std::nullopt;
    }
    const size_t element = static_cast<size_t>(componentSize) * static_cast<size_t>(components);
    const size_t stride = view->byteStride ? view->byteStride : element;
    // Subtractions and a division, so that no value from the file can wrap the arithmetic.
    const size_t size = buffer->data.size();
    const bool viewInside = view->byteOffset <= size && view->byteLength <= size - view->byteOffset;
    const size_t available = viewInside && accessor.byteOffset <= view->byteLength ? view->byteLength - accessor.byteOffset : 0;
    if (accessor.count == 0 || element > available || accessor.count - 1 > (available - element) / stride) {
        problem = "empty or reading outside its buffer view";
        return std::nullopt;
    }
    return AccessorView{accessor, buffer->data.data() + view->byteOffset + accessor.byteOffset, stride};
}

/// Whether an attribute may be stored as normalised unsigned byte or short besides float.
enum class Integers { Refused, Normalised };

/// One `Vec` per element.  An element may have fewer components, down to `minComponents`; the missing ones are 1
/// (the alpha of a VEC3 colour).  Empty, with the reason, when the accessor cannot be read that way.
template <typename Vec>
static std::vector<Vec> readFloats(const tinygltf::Model& model, int accessorIdx, Integers integers,
                                   std::string& problem, int minComponents = Vec::length()) {
    const auto view = viewAccessor(model, accessorIdx, problem);
    if (!view) return {};
    const int components = view->accessor.type; // the tinygltf codes of VEC2..VEC4 are their component counts
    if (components < minComponents || components > Vec::length()) {
        problem = "wrong accessor type";
        return {};
    }
    const int type = view->accessor.componentType;
    const bool isFloat = type == TINYGLTF_COMPONENT_TYPE_FLOAT;
    const bool isNormalised = view->accessor.normalized && (type == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE ||
                                                            type == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT);
    if (!isFloat && !(integers == Integers::Normalised && isNormalised)) {
        problem = integers == Integers::Normalised ? "components must be float or normalised unsigned byte / short"
                                                   : "components must be float";
        return {};
    }
    const size_t size = type == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE ? 1 : 2;
    const float maximum = size == 1 ? 255.0f : 65535.0f;
    std::vector<Vec> out(view->accessor.count, Vec(1.0f));
    for (size_t i = 0; i < out.size(); ++i) {
        const u8* at = view->data + i * view->stride;
        if (isFloat) {
            std::memcpy(&out[i], at, static_cast<size_t>(components) * sizeof(float));
            continue;
        }
        for (int c = 0; c < components; ++c) {
            u16 value = 0; // glTF and the host are little-endian: a single byte lands in the low half
            std::memcpy(&value, at + static_cast<size_t>(c) * size, size);
            out[i][c] = static_cast<float>(value) / maximum;
        }
    }
    return out;
}

/// The indices of a primitive, all below `vertexCount`.  Empty, with the reason, otherwise.
static std::vector<u32> readIndices(const tinygltf::Model& model, int accessorIdx, u32 vertexCount,
                                    std::string& problem) {
    const auto view = viewAccessor(model, accessorIdx, problem);
    if (!view) return {};
    const int type = view->accessor.componentType;
    if (view->accessor.type != TINYGLTF_TYPE_SCALAR ||
        (type != TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE && type != TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT &&
         type != TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT)) {
        problem = "indices must be unsigned byte, short or int scalars";
        return {};
    }
    const auto size = static_cast<size_t>(tinygltf::GetComponentSizeInBytes(static_cast<u32>(type)));
    std::vector<u32> out(view->accessor.count, 0u);
    for (size_t i = 0; i < out.size(); ++i) {
        std::memcpy(&out[i], view->data + i * view->stride, size); // narrower indices land in the low bytes
        if (out[i] >= vertexCount) {
            problem = "index " + std::to_string(out[i]) + " outside the " + std::to_string(vertexCount) + " vertices";
            return {};
        }
    }
    return out;
}

/// Build a glm::mat4 from a glTF node's TRS or matrix fields.
static glm::mat4 nodeTransform(const tinygltf::Node& node) {
    if (node.matrix.size() == 16) {
        // Column-major, same as glm
        return glm::make_mat4(node.matrix.data());
    }

    glm::mat4 T{1.0f};
    glm::mat4 R{1.0f};
    glm::mat4 S{1.0f};

    if (node.translation.size() == 3) {
        T = glm::translate(glm::mat4{1.0f},
            glm::vec3{static_cast<float>(node.translation[0]),
                       static_cast<float>(node.translation[1]),
                       static_cast<float>(node.translation[2])});
    }
    if (node.rotation.size() == 4) {
        glm::quat q{static_cast<float>(node.rotation[3]),
                     static_cast<float>(node.rotation[0]),
                     static_cast<float>(node.rotation[1]),
                     static_cast<float>(node.rotation[2])};
        R = glm::mat4_cast(q);
    }
    if (node.scale.size() == 3) {
        S = glm::scale(glm::mat4{1.0f},
            glm::vec3{static_cast<float>(node.scale[0]),
                       static_cast<float>(node.scale[1]),
                       static_cast<float>(node.scale[2])});
    }

    return T * R * S;
}

/// The file as tinygltf reads it, with a default scene that exists.
static tinygltf::Model readModel(const std::string& path) {
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    std::string error, warning;
    containFileSystem(loader, path);
    const bool read = path.ends_with(".glb") ? loader.LoadBinaryFromFile(&model, &error, &warning, path)
                                             : loader.LoadASCIIFromFile(&model, &error, &warning, path);
    if (!warning.empty()) LOG_WARN("glTF warning (%s): %s", path.c_str(), warning.c_str());
    if (!read) throw std::runtime_error(error);

    // glTF 2.0 section 3.2: an asset requiring an extension we do not support
    // SHOULD NOT be loaded.
    if (const auto required = unsupportedRequiredExtensions(model); !required.empty()) {
        std::string names;
        for (const auto& n : required) names += (names.empty() ? "" : ", ") + n.name + " (" + n.reason + ")";
        throw std::runtime_error("requires extension(s) that cannot be honoured: " + names);
    }
    model.defaultScene = std::max(model.defaultScene, 0);
    if (!elementAt(model.scenes, model.defaultScene))
        throw std::runtime_error("scene " + std::to_string(model.defaultScene) + " does not exist (the file has " +
                                 std::to_string(model.scenes.size()) + ")");
    return model;
}

namespace {

/// One file on its way into the scene.  The caches keep an object that several nodes or primitives share single.
class GltfImport {
public:
    GltfImport(const tinygltf::Model& model, GpuScene& gpuScene, TextureManager& textures, ECS& ecs,
               PunctualLights lights, std::vector<EntityID>& entities)
        : model_(model), gpuScene_(gpuScene), textures_(textures), ecs_(ecs), lights_(lights), entities_(entities) {}

    /// Adds what the node and its descendants draw to the scene and the entities to the caller's list.
    void processNode(int nodeIndex, const glm::mat4& parentTransform);

private:
    /// A primitive: a draw has one material.
    struct Drawable {
        MeshHandle mesh;
        u32        material;
    };
    struct LoadedMaterial {
        MaterialDescription description;
        u32                 index = 0;
    };

    /// The primitives of a mesh that can be drawn; the others are reported and left out.
    const std::vector<Drawable>& drawables(const tinygltf::Mesh& mesh);
    std::optional<Drawable> processPrimitive(const tinygltf::Mesh& mesh, const tinygltf::Primitive& prim);
    /// nullptr: the implicit default of glTF.
    const LoadedMaterial& loadMaterial(const tinygltf::Material* authored);
    u32 processTexture(int textureIndex, bool sRGB);

    const tinygltf::Model& model_;
    GpuScene&              gpuScene_;
    TextureManager&        textures_;
    ECS&                   ecs_;
    PunctualLights         lights_;
    std::vector<EntityID>& entities_;
    std::vector<bool>      visited_ = std::vector<bool>(model_.nodes.size());
    std::unordered_map<const tinygltf::Mesh*, std::vector<Drawable>> drawables_;
    std::unordered_map<const tinygltf::Material*, LoadedMaterial>    materials_;
    std::unordered_map<u64, u32>                                     textureCache_;
};

// ---------------------------------------------------------------------------
// Node processing (recursive)
// ---------------------------------------------------------------------------

void GltfImport::processNode(int nodeIndex, const glm::mat4& parentTransform) {
    // glTF nodes form strict trees: an index met twice is a second parent or a cycle.
    const tinygltf::Node* found = elementAt(model_.nodes, nodeIndex);
    if (!found || visited_[static_cast<size_t>(nodeIndex)]) {
        LOG_WARN("glTF node %d skipped: out of range or already visited", nodeIndex);
        return;
    }
    visited_[static_cast<size_t>(nodeIndex)] = true;
    const tinygltf::Node& node = *found;

    glm::mat4 localTransform = nodeTransform(node);
    glm::mat4 worldTransform = parentTransform * localTransform;

    if (const tinygltf::Mesh* mesh = elementAt(model_.meshes, node.mesh)) {
        for (const Drawable& drawable : drawables(*mesh))
            entities_.push_back(spawn(ecs_, gpuScene_, {.mesh = drawable.mesh, .local = worldTransform, .material = LibraryMaterial{drawable.material}}));
    } else if (node.mesh != -1) {
        LOG_WARN("glTF node '%s' references mesh %d which does not exist", node.name.c_str(), node.mesh);
    }

    // KHR_lights_punctual: the light sits at the node origin and shines along its local -Z (extractLights).
    if (lights_ == PunctualLights::Import && node.light != -1) {
        const tinygltf::Light* light = elementAt(model_.lights, node.light);
        if (!light) {
            LOG_WARN("glTF node '%s' references light %d which does not exist", node.name.c_str(), node.light);
        } else {
            const auto converted = convertPunctualLight(*light);
            for (const std::string& w : converted.warnings) LOG_WARN("glTF node '%s': %s", node.name.c_str(), w.c_str());
            if (converted.valid) {
                if (converted.light.type == LightType::Spot) {
                    const FeatureSupportEntry& e = currentSupportTable().punctualLights;
                    LOG_INFO("KHR_lights_punctual: %s (%s): spot cone falloff is smoothstep(cosOuter, cosInner), the informative formula of the extension is t^2",
                             supportLevelName(e.level), e.approximation);
                }
                entities_.push_back(spawn(ecs_, worldTransform, converted.light));
            }
        }
    }

    // Recurse into children
    for (int childIdx : node.children) {
        processNode(childIdx, worldTransform);
    }
}

// ---------------------------------------------------------------------------
// Mesh processing
// ---------------------------------------------------------------------------

const std::vector<GltfImport::Drawable>& GltfImport::drawables(const tinygltf::Mesh& mesh) {
    const auto [found, first] = drawables_.try_emplace(&mesh);
    if (first)
        for (const tinygltf::Primitive& primitive : mesh.primitives)
            if (const auto drawable = processPrimitive(mesh, primitive)) found->second.push_back(*drawable);
    return found->second;
}

std::optional<GltfImport::Drawable> GltfImport::processPrimitive(const tinygltf::Mesh& mesh, const tinygltf::Primitive& prim) {
    if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1) {
        LOG_WARN("Skipping non-triangle primitive (mode=%d) in mesh '%s'",
                 prim.mode, mesh.name.c_str());
        return std::nullopt;
    }

    // Read the primitive into local streams (indices local to it), fill
    // what glTF allows to omit, then append to the mesh.
    GeometryStreams geom;

    // Positions (required)
    {
        auto posIt = prim.attributes.find("POSITION");
        if (posIt == prim.attributes.end()) {
            LOG_WARN("Primitive in mesh '%s' has no POSITION attribute, skipping",
                     mesh.name.c_str());
            return std::nullopt;
        }
        std::string problem;
        geom.positions = readFloats<glm::vec3>(model_, posIt->second, Integers::Refused, problem);
        if (geom.positions.empty()) {
            LOG_WARN("Mesh '%s': primitive skipped, POSITION unusable (%s)", mesh.name.c_str(), problem.c_str());
            return std::nullopt;
        }
    }
    const u32 vertexCount = static_cast<u32>(geom.positions.size());

    // Indices (generate sequential ones for non-indexed primitives)
    if (prim.indices >= 0) {
        std::string problem;
        geom.indices = readIndices(model_, prim.indices, vertexCount, problem);
        if (geom.indices.empty()) {
            LOG_WARN("Mesh '%s': primitive skipped, indices unusable (%s)", mesh.name.c_str(), problem.c_str());
            return std::nullopt;
        }
    } else {
        for (u32 i = 0; i < vertexCount; ++i) geom.indices.push_back(i);
    }
    if (const size_t extra = geom.indices.size() % 3; extra != 0) {
        LOG_WARN("Mesh '%s': incomplete last triangle dropped (%zu indices)", mesh.name.c_str(), geom.indices.size());
        geom.indices.resize(geom.indices.size() - extra);
    }
    if (geom.indices.empty()) return std::nullopt;

    // Fills an optional vertex stream.  False, with `out` untouched, when the attribute is absent or unusable.
    const auto readOptional = [&]<typename Vec>(const std::string& name, std::vector<Vec>& out, Integers integers,
                                                int minComponents = Vec::length()) {
        const auto attribute = prim.attributes.find(name);
        if (attribute == prim.attributes.end()) return false;
        std::string problem;
        auto values = readFloats<Vec>(model_, attribute->second, integers, problem, minComponents);
        if (problem.empty() && values.size() != vertexCount) problem = "vertex count differs from POSITION";
        if (!problem.empty()) {
            LOG_WARN("Mesh '%s': %s ignored (%s)", mesh.name.c_str(), name.c_str(), problem.c_str());
            return false;
        }
        out = std::move(values);
        return true;
    };

    // Normals (optional: flat normals are generated, as the spec requires)
    const bool hasNormals = readOptional("NORMAL", geom.normals, Integers::Refused);
    // Tangents (optional: MikkTSpace, as the spec recommends)
    const bool hasTangents = readOptional("TANGENT", geom.tangents, Integers::Refused);
    // UVs (optional)
    bool hasUVs = readOptional("TEXCOORD_0", geom.uvs, Integers::Normalised);
    if (!hasUVs) geom.uvs.assign(vertexCount, glm::vec2{0.0f});
    // COLOR_0, VEC3 or VEC4: base colour = factor x texture x COLOR_0.  Higher sets are ignored, like extra UV sets.
    readOptional("COLOR_0", geom.colors, Integers::Normalised, 3);

    const tinygltf::Material* authored = elementAt(model_.materials, prim.material);
    if (!authored && prim.material != -1)
        LOG_WARN("Mesh '%s': material %d does not exist, the default one is used", mesh.name.c_str(), prim.material);

    // KHR_texture_transform and texCoord (F15.1 ticket 22).  The engine has ONE UV stream per mesh (UV0), so the UV set that every
    // texture of the primitive's material samples (glTF texCoord, usually 0) is copied into UV0 when it is another one; a material
    // that mixes UV sets is reported unsupported and keeps UV0.  A transform shared by every texture of the material is baked into
    // UV0 (affine maps commute with interpolation: exact); anything else (slots that differ, transformed and plain slots mixed) is
    // evaluated per slot on the GPU from the material's transform block and leaves the UVs untouched.
    const LoadedMaterial& material = loadMaterial(authored);
    const auto analysis = analyzeTextureTransforms(material.description);
    if (analysis.status != TextureTransformStatus::Unsupported && analysis.uvSet != 0) {
        const std::string name = "TEXCOORD_" + std::to_string(analysis.uvSet);
        if (readOptional(name, geom.uvs, Integers::Normalised)) hasUVs = true;
    }
    if (hasUVs && analysis.status == TextureTransformStatus::Uniform) {
        bakeUvTransform(analysis.transform, geom.uvs);
        // Supplied tangents describe the ORIGINAL uvs: turn them into the axes of the baked ones, as the per-slot GPU path turns the
        // frame of a transformed normal slot (generated tangents come from the baked uvs and need nothing).
        if (hasNormals && hasTangents) bakeTangentFrame(analysis.transform, geom.normals, geom.tangents);
    }

    if (!hasNormals || !hasTangents) {
        completeGeometry(geom, hasNormals, hasTangents, hasUVs);
        LOG_INFO("Mesh '%s': generated%s%s (%zu vertices)", mesh.name.c_str(),
                 hasNormals ? "" : " flat normals", hasTangents ? "" : " MikkTSpace tangents",
                 geom.positions.size());
    }

    // KHR_materials_anisotropy needs a tangent frame at every vertex: supplied tangents that are degenerate (zero,
    // parallel to the normal, non-finite) and MikkTSpace results on degenerate UVs would shade it as strength 0.
    if (material.description.anisotropy) {
        if (const u32 repaired = repairTangentFrames(geom); repaired > 0)
            LOG_WARN("Mesh '%s': %u vertices had no usable tangent frame, a perpendicular of the normal was substituted "
                     "(KHR_materials_anisotropy)", mesh.name.c_str(), repaired);
    }

    return Drawable{gpuScene_.uploadMesh(geom.positions, geom.normals, geom.tangents, geom.uvs, geom.indices, geom.colors), material.index};
}

// ---------------------------------------------------------------------------
// Material processing
// ---------------------------------------------------------------------------

const GltfImport::LoadedMaterial& GltfImport::loadMaterial(const tinygltf::Material* authored) {
    const auto [found, first] = materials_.try_emplace(authored);
    LoadedMaterial& loaded = found->second;
    if (!first) return loaded;
    if (!authored) {
        loaded.index = gpuScene_.addMaterial(baseRecord({}, {}));
        return loaded;
    }

    const GltfMaterialParse parsed = parseGltfMaterial(*authored, [&](int textureIndex, bool sRGB) { return processTexture(textureIndex, sRGB); });
    const BaseMaterial& base = parsed.description.base;
    for (const std::string& w : parsed.info.warnings)
        LOG_WARN("glTF material '%s': %s", authored->name.c_str(), w.c_str());

    // A slot without a (resolvable) texture binds the documented default.
    auto textureOr = [](const MaterialTextureRef& ref, u32 fallback) {
        return ref.index != INVALID_TEXTURE_INDEX ? ref.index : fallback;
    };
    const u32 white = textures_.getDefaultWhite();

    const GPUMaterial gpu = baseRecord(base, {
        .baseColor         = textureOr(base.baseColorTexture, white),
        .metallicRoughness = textureOr(base.metallicRoughnessTexture, textures_.getDefaultMR()),
        .normal            = textureOr(base.normalTexture, textures_.getDefaultNormal()),
        .occlusion         = textureOr(base.occlusionTexture, white),
        // glTF: emissive = factor * texture, with a missing texture meaning 1.
        .emissive          = textureOr(base.emissiveTexture, white)});
    if (base.alphaMode == MaterialAlphaMode::Blend) {
        // The flag reaches the GPU; whether such a material is drawn opaque is reported by the engine per loaded scene.
        LOG_INFO("glTF material '%s': alphaMode BLEND", authored->name.c_str());
    }

    loaded = {parsed.description,
              gpuScene_.addMaterial(gpu, parsed.description, authored->name, buildSupportReport(parsed.description, parsed.info))};
    return loaded;
}

// ---------------------------------------------------------------------------
// Texture processing
// ---------------------------------------------------------------------------

/// The texels of a 16-bit image as 8-bit ones, each rounded to the nearest.
std::vector<u8> toUnorm8(const std::vector<u8>& bytes) {
    std::vector<u8> texels(bytes.size() / sizeof(u16));
    for (size_t i = 0; i < texels.size(); ++i) {
        u16 value;
        std::memcpy(&value, bytes.data() + i * sizeof(u16), sizeof(u16));
        texels[i] = static_cast<u8>((u32{value} * 255u + 32767u) / 65535u);
    }
    return texels;
}

u32 GltfImport::processTexture(int textureIndex, bool sRGB) {
    // Unresolvable textures (index out of range, no image that tinygltf could decode) are "no texture".
    const tinygltf::Texture* texture = elementAt(model_.textures, textureIndex);
    const tinygltf::Image* found = texture ? elementAt(model_.images, texture->source) : nullptr;
    if (!found || found->image.empty()) return INVALID_TEXTURE_INDEX;
    const tinygltf::Image& image = *found;

    const u64 key = (static_cast<u64>(textureIndex) << 1) | (sRGB ? 1u : 0u);
    auto it = textureCache_.find(key);
    if (it != textureCache_.end()) {
        return it->second;
    }

    const auto upload = [&](const std::vector<u8>& texels) {
        return textures_.loadTextureFromMemory(texels.data(), static_cast<u32>(image.width),
                                               static_cast<u32>(image.height), static_cast<u32>(image.component), sRGB);
    };
    return textureCache_[key] = image.bits == 16 ? upload(toUnorm8(image.image)) : upload(image.image);
}

} // namespace

std::vector<EntityID> loadGltf(const std::string& path, GpuScene& gpuScene, TextureManager& textures, ECS& ecs,
                               PunctualLights lights) {
    std::vector<EntityID> entities;
    try {
        const tinygltf::Model model = readModel(path);
        gpuScene.addAssetUnknownExtensions(unknownOptionalExtensions(model));
        // The documented texture defaults a material description falls back to when a
        // slot has no texture (also what an override that removes a texture binds).
        gpuScene.setBaseTextureDefaults(textures.getDefaultWhite(), textures.getDefaultMR(), textures.getDefaultNormal());

        GltfImport import(model, gpuScene, textures, ecs, lights, entities);
        for (const int node : elementAt(model.scenes, model.defaultScene)->nodes) import.processNode(node, glm::mat4{1.0f});

        LOG_INFO("%s", formatSupportSummary(gpuScene.materialSupport(), gpuScene.assetUnknownExtensions()).c_str());
        for (const auto& report : gpuScene.materialSupport())
            if (report.valid()) LOG_DEBUG("%s", formatSupportDetail(report).c_str());
        LOG_INFO("Loaded glTF: %s (%zu meshes, %zu materials, %zu textures)", path.c_str(), model.meshes.size(),
                 model.materials.size(), model.textures.size());
        return entities;
    } catch (const std::exception& reason) {
        for (const EntityID entity : entities) ecs.destroyEntity(entity);
        throw std::runtime_error("refusing to load glTF " + path + ": " + reason.what());
    }
}

} // namespace phosphor
