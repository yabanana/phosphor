#include "frame_scene.h"
#include "renderer/gpu_scene.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cstring>

namespace phosphor {

void extractFrameScene(const ECS& ecs, const GpuScene& scene, FrameScene& out) {
    out.instances.clear();
    out.materials.clear();
    out.lights.clear();
    out.batches.clear();

    const auto& transforms = ecs.getArray<TransformComponent>();
    const auto& meshInsts  = ecs.getArray<MeshInstanceComponent>();
    const auto& materials  = ecs.getArray<MaterialComponent>();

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

        const glm::mat4& world = transforms.get(entity).local;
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

    extractLights(ecs, out.lights);
}

} // namespace phosphor
