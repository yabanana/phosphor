#pragma once

#include "renderer/meshlet_cull_reference.h"

namespace phosphor {

/// Every meshlet of every visible, valid slot < slotCount.  Class: double
/// sided material -> 2, else mirrored -> 1, else 0.  Regions in class order,
/// slots in increasing order inside a region, meshlets in order.
/// `sceneFlags` = F5 cull flags per slot (bit 0 = visible).
inline MeshletListRef buildCandidatesReference(std::span<const GPUInstance> instances, std::span<const GPUMeshInfo> meshes,
                                               std::span<const GPUMaterial> materials, std::span<const u32> sceneFlags,
                                               u32 slotCount) {
    MeshletListRef r;
    for (u32 c = 0; c < 3; ++c) {
        const u32 first = static_cast<u32>(r.list.size());
        for (u32 s = 0; s < slotCount; ++s) {
            if ((sceneFlags[s] & 1u) == 0u || (instances[s].flags & INSTANCE_FLAG_VALID) == 0u) continue;
            const bool doubleSided = (materials[instances[s].materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
            const u32 cls = doubleSided ? 2u : ((instances[s].flags & INSTANCE_FLAG_MIRRORED) != 0u ? 1u : 0u);
            if (cls != c) continue;
            const GPUMeshInfo& mesh = meshes[instances[s].meshIndex];
            for (u32 j = 0; j < mesh.meshletCount; ++j) r.list.push_back({s, mesh.meshletOffset + j});
        }
        r.ranges[c] = {first, static_cast<u32>(r.list.size()) - first, c, MESHLET_PHASE_A};
    }
    r.total = static_cast<u32>(r.list.size());
    return r;
}

} // namespace phosphor
