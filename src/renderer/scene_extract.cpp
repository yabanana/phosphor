#include "renderer/scene_extract.h"
#include "core/profile.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_extension_pack.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cstring>
#include <optional>

namespace phosphor {

namespace {

// Where the local -Z of a light points; none when the matrix flattens it.
std::optional<glm::vec3> lightDirection(const glm::mat4& matrix) {
    const glm::vec3 forward = glm::mat3(matrix) * glm::vec3(0.0f, 0.0f, -1.0f);
    if (glm::dot(forward, forward) == 0.0f) return std::nullopt;
    return glm::normalize(forward);
}

} // namespace

GPUMaterial toGPUMaterial(const MaterialComponent& mat) {
    GPUMaterial gm{};
    gm.baseColor[0]         = mat.baseColorFactor.r;
    gm.baseColor[1]         = mat.baseColorFactor.g;
    gm.baseColor[2]         = mat.baseColorFactor.b;
    gm.baseColor[3]         = mat.baseColorFactor.a;
    gm.metallic             = mat.metallicFactor;
    gm.roughness            = mat.roughnessFactor;
    gm.normalScale          = mat.normalScale;
    gm.occlusionStrength    = mat.occlusionStrength;
    gm.baseColorTex         = mat.baseColorTexIndex;
    gm.normalTex            = mat.normalTexIndex;
    gm.metallicRoughnessTex = mat.metallicRoughnessTexIndex;
    gm.occlusionTex         = mat.occlusionTexIndex;
    gm.emissiveTex          = mat.emissiveTexIndex;
    gm.emissive[0]          = mat.emissiveFactor.x;
    gm.emissive[1]          = mat.emissiveFactor.y;
    gm.emissive[2]          = mat.emissiveFactor.z;
    gm.alphaCutoff          = mat.blend ? 0.0f : mat.alphaCutoff; // blend wins: glTF (and validate()) give a cutoff to MASK only
    gm.flags                = (mat.doubleSided ? MATERIAL_FLAG_DOUBLE_SIDED : 0u) | (mat.blend ? MATERIAL_FLAG_BLEND : 0u);
    // F15.1: feature bits follow the extension; the extension group index is
    // assigned by SceneStore (the legacy FrameScene path has no extension buffer).
    if (mat.extension) gm.flags |= featureFlags(*mat.extension);
    gm.extensionIndex       = MATERIAL_EXTENSION_INVALID;
    return gm;
}

void extractLights(const ECS& ecs, std::vector<GPULight>& out) {
    const auto& transforms = ecs.getArray<TransformComponent>();
    const auto& lights     = ecs.getArray<LightComponent>();
    out.clear();
    out.reserve(lights.size());
    for (u32 i = 0; i < lights.size(); ++i) {
        const EntityID entity = lights.entities()[i];
        const auto& lc = lights.data()[i];

        glm::vec3 position{0.0f};
        glm::vec3 direction{0.0f, -1.0f, 0.0f};
        if (transforms.has(entity)) {
            const glm::mat4& matrix = transforms.get(entity).worldMatrix;
            position  = glm::vec3(matrix[3]);
            direction = lightDirection(matrix).value_or(direction);
        }

        GPULight gl{};
        gl.type           = static_cast<u32>(lc.type);
        gl.position[0]    = position.x;
        gl.position[1]    = position.y;
        gl.position[2]    = position.z;
        gl.direction[0]   = direction.x;
        gl.direction[1]   = direction.y;
        gl.direction[2]   = direction.z;
        gl.color[0]       = lc.color.r;
        gl.color[1]       = lc.color.g;
        gl.color[2]       = lc.color.b;
        gl.intensity      = lc.intensity;
        gl.range          = lc.range;
        gl.innerCone      = lc.innerConeAngle;
        gl.outerCone      = lc.outerConeAngle;
        gl.shadowMapIndex = lc.shadowMapIndex;
        out.push_back(gl);
    }
}

u32 unsupportedLights(const ECS& ecs) {
    const auto& transforms  = ecs.getArray<TransformComponent>();
    const auto& hierarchies = ecs.getArray<HierarchyComponent>();
    const auto& motions     = ecs.getArray<MotionComponent>();
    u32 count = 0;
    for (const EntityID entity : ecs.getArray<LightComponent>().entities()) {
        const TransformComponent* xform = transforms.tryGet(entity);
        if (hierarchies.has(entity) || motions.has(entity) || (xform && !lightDirection(xform->worldMatrix))) ++count;
    }
    return count;
}

bool selectTransparentLights(std::span<const GPULight> lights, glm::vec3 camera, u32 limit, u32 sunIn, bool dropSun,
                             std::vector<GPULight>& out, u32& sunOut) {
    out.clear();
    const u32 count = static_cast<u32>(lights.size());
    u32 dropped = 0xFFFFFFFFu;
    if (dropSun) {
        if (sunIn < count) {
            dropped = sunIn;
        } else {
            for (u32 i = 0; i < count; ++i) {
                if (lights[i].type == LIGHT_DIRECTIONAL) {
                    dropped = i;
                    break;
                }
            }
        }
    }
    u32 locals = 0;
    for (const GPULight& light : lights)
        if (light.type != LIGHT_DIRECTIONAL) ++locals;
    if (dropped == 0xFFFFFFFFu && locals <= limit) {
        sunOut = sunIn;
        return false;
    }
    sunOut = 0xFFFFFFFFu;
    for (u32 i = 0; i < count; ++i) {
        if (lights[i].type != LIGHT_DIRECTIONAL || i == dropped) continue;
        if (i == sunIn) sunOut = static_cast<u32>(out.size());
        out.push_back(lights[i]);
    }
    std::vector<std::pair<float, u32>> nearest; // (squared distance, list index): the pair order breaks ties by index
    nearest.reserve(locals);
    for (u32 i = 0; i < count; ++i) {
        if (lights[i].type == LIGHT_DIRECTIONAL || i == dropped) continue;
        const glm::vec3 d = glm::vec3(lights[i].position[0], lights[i].position[1], lights[i].position[2]) - camera;
        nearest.emplace_back(glm::dot(d, d), i);
    }
    std::sort(nearest.begin(), nearest.end());
    const size_t keep = std::min<size_t>(nearest.size(), limit);
    for (size_t k = 0; k < keep; ++k) {
        if (nearest[k].second == sunIn) sunOut = static_cast<u32>(out.size());
        out.push_back(lights[nearest[k].second]);
    }
    return true;
}


void extractFrameScene(ECS& ecs, const GpuScene& scene, FrameScene& out) {
    PH_ZONE("Scene extract");
    out.instances.clear();
    out.materials.clear();
    out.lights.clear();
    out.batches.clear();

    // Const access only: a read through a mutable reference would mark every
    // entity changed every frame (scene/ecs.h).
    const ECS& cecs = ecs;
    const auto& transforms = cecs.getArray<TransformComponent>();
    const auto& meshInsts  = cecs.getArray<MeshInstanceComponent>();
    const auto& materials  = cecs.getArray<MaterialComponent>();

    const auto& library = scene.materials();
    out.materials.assign(library.begin(), library.end());

    const u32 meshCount = scene.getMeshCount();
    out.instances.reserve(meshInsts.size());

    for (u32 i = 0; i < meshInsts.size(); ++i) {
        const EntityID entity = meshInsts.entities()[i];
        const auto& inst = meshInsts.data()[i];

        if (!inst.isVisible()) continue;
        if (!transforms.has(entity)) continue;
        if (inst.meshHandle >= meshCount) continue;

        const glm::mat4& world = transforms.get(entity).worldMatrix;
        GPUInstance gi{};
        std::memcpy(gi.modelMatrix, &world[0][0], sizeof(gi.modelMatrix));
        gi.meshIndex = inst.meshHandle;
        gi.flags     = inst.flags;
        if (glm::determinant(glm::mat3(world)) < 0.0f) gi.flags |= INSTANCE_FLAG_MIRRORED;

        if (materials.has(entity)) {
            gi.materialIndex = static_cast<u32>(out.materials.size());
            out.materials.push_back(toGPUMaterial(materials.get(entity)));
        } else {
            gi.materialIndex = inst.materialIndex;
        }
        out.instances.push_back(gi);
    }

    // Guarantee every instance references a valid material.
    if (out.materials.empty()) {
        out.materials.push_back(toGPUMaterial(MaterialComponent{}));
    }
    const u32 materialCount = static_cast<u32>(out.materials.size());
    for (auto& gi : out.instances) {
        if (gi.materialIndex >= materialCount) gi.materialIndex = 0;
    }

    auto cullClassOf = [&](const GPUInstance& gi) {
        if (out.materials[gi.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) return CullClass::None;
        return (gi.flags & INSTANCE_FLAG_MIRRORED) ? CullClass::BackMirrored : CullClass::Back;
    };

    // Sort by (mesh, cull class), stable: one 64-bit key per instance
    // (mesh | class | original index) computed once, then a permutation.
    const u32 count = static_cast<u32>(out.instances.size());
    out.sortKeys.resize(count);
    for (u32 i = 0; i < count; ++i) {
        const GPUInstance& gi = out.instances[i];
        out.sortKeys[i] = (static_cast<u64>(gi.meshIndex) << 32) |
                          (static_cast<u64>(cullClassOf(gi)) << 30) | i;
    }
    std::sort(out.sortKeys.begin(), out.sortKeys.end());
    out.unsorted.swap(out.instances);
    out.instances.resize(count);
    for (u32 i = 0; i < count; ++i) {
        const u64 key = out.sortKeys[i];
        out.instances[i] = out.unsorted[static_cast<u32>(key & 0x3FFFFFFFu)];
        const u32 mesh = static_cast<u32>(key >> 32);
        const auto cull = static_cast<CullClass>((key >> 30) & 0x3u);
        if (out.batches.empty() || out.batches.back().meshIndex != mesh || out.batches.back().cull != cull) {
            out.batches.push_back({mesh, i, 0, cull});
        }
        ++out.batches.back().instanceCount;
    }

    extractLights(cecs, out.lights);
}

ForwardWork forwardPassWork(const GpuScene& scene, const FrameScene& frame, u32 width, u32 height) {
    ForwardWork w;
    const auto& infos = scene.meshInfos();
    const u64 totalVertices = scene.vertices().size();
    for (const DrawBatch& b : frame.batches) {
        if (b.meshIndex >= infos.size()) continue;
        const GPUMeshInfo& info = infos[b.meshIndex];
        if (info.indexCount == 0) continue; // not drawn (SceneRenderer::encode skips it)
        const u64 end = b.meshIndex + 1 < infos.size() ? infos[b.meshIndex + 1].vertexOffset : totalVertices;
        const u64 meshVertices = end > info.vertexOffset ? end - info.vertexOffset : 0;
        ++w.draws;
        w.instances += b.instanceCount;
        w.indices += u64(info.indexCount) * b.instanceCount;
        w.vertices += meshVertices * b.instanceCount;
    }
    w.pixels = u64(width) * height;
    w.lights = static_cast<u32>(frame.lights.size());
    return w;
}

} // namespace phosphor
