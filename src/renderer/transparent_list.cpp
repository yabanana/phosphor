#include "renderer/transparent_list.h"

#include "pipeline/forward_variants.generated.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_order_math.h"

#include <algorithm>
#include <numeric>

namespace phosphor {

pipe::PipelineDesc transparentCandidateKernelDesc(const char* kernel) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = kernel;
    d.functions = {kernel, "", ""};
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENT_LIST_BITS);
    return d;
}

MeshletSplitRef buildSplitCandidatesReference(std::span<const GPUInstance> instances, std::span<const GPUMeshInfo> meshes,
                                              std::span<const GPUMaterial> materials, std::span<const u32> sceneFlags,
                                              u32 slotCount, u32 transparencyBits) {
    MeshletSplitRef r;
    // Per slot: kept, class, transparent (the material record is read only for kept slots).
    struct Slot {
        bool kept = false, transparent = false;
        u32 cls = 0;
    };
    std::vector<Slot> slots(slotCount);
    for (u32 s = 0; s < slotCount; ++s) {
        if ((sceneFlags[s] & 1u) == 0u || (instances[s].flags & INSTANCE_FLAG_VALID) == 0u) continue;
        const u32 materialFlags = materials[instances[s].materialIndex].flags;
        slots[s].kept           = true;
        slots[s].cls            = candidateCullClass(instances[s].flags, materialFlags);
        slots[s].transparent    = candidateTransparent(materialFlags, transparencyBits);
    }
    auto append = [&](MeshletListRef& out, u32 s) {
        const GPUMeshInfo& mesh = meshes[instances[s].meshIndex];
        for (u32 j = 0; j < mesh.meshletCount; ++j) out.list.push_back({s, mesh.meshletOffset + j});
    };
    for (u32 c = 0; c < 3; ++c) {
        const u32 first = static_cast<u32>(r.opaque.list.size());
        for (u32 s = 0; s < slotCount; ++s)
            if (slots[s].kept && !slots[s].transparent && slots[s].cls == c) append(r.opaque, s);
        r.opaque.ranges[c] = {first, static_cast<u32>(r.opaque.list.size()) - first, c, MESHLET_PHASE_A};
    }
    r.opaque.total = static_cast<u32>(r.opaque.list.size());
    for (u32 s = 0; s < slotCount; ++s)
        if (slots[s].kept && slots[s].transparent) append(r.transparent, s);
    r.transparent.total     = static_cast<u32>(r.transparent.list.size());
    r.transparent.ranges[0] = {0, r.transparent.total, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
    return r;
}

// --- F16 ticket 11: the back-to-front order of the transparent list (RED STUBS) ---

TransparentOrderRef transparentOrderReference(const MeshletListRef&, std::span<const GPUInstance>, std::span<const GPUMeshInfo>,
                                              const GPUMeshletCullParams&) {
    return {};
}

MeshletListRef orderTransparentList(const TransparentOrderRef&, std::span<const GPUInstance>, std::span<const GPUMeshInfo>) {
    return {};
}

TransparentListFacts transparentListFacts(bool visibility, bool transparency, const SceneStore& store) {
    TransparentListFacts f;
    f.visibility         = visibility;
    f.transparency       = transparency;
    f.blendMaterials     = store.blendMaterialCount();
    f.heldBlendMaterials = store.heldBlendMaterialCount();
    f.blendedInstances   = store.blendedInstanceCount();
    return f;
}

bool transparentKernelsWanted(const TransparentListFacts& facts) {
    return facts.visibility && facts.transparency && u64{facts.blendMaterials} + u64{facts.heldBlendMaterials} > 0;
}

bool transparentListWanted(const TransparentListFacts& facts) {
    return facts.visibility && facts.transparency && facts.blendedInstances > 0;
}

bool transparentListRuns(const TransparentListFacts& facts, u32 debugMeshlets) {
    return transparentListWanted(facts); // F16 ticket 09b: 08's staging operand is deleted (the list runs on product frames; the second parameter no longer changes the result).
}

bool transparentFramesRegrow(bool allocated, u64 setCapacity, u32 setSlotCap, u64 baseCapacity, u32 baseSlotCap, bool listRuns) {
    const bool differs = setCapacity != baseCapacity || setSlotCap != baseSlotCap;
    return (allocated || listRuns) && differs;
}

bool overflowSkipRuns(bool listRan, u32 debugMeshlets) {
    return listRan && debugMeshlets > 0; // F16 ticket 13a staging: until 13b draws the transparent instances indexed, a product overflow frame keeps drawing them opaque (never lost); 13b deletes the second operand.
}

} // namespace phosphor
