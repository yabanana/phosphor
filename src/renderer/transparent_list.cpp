#include "renderer/transparent_list.h"

#include "pipeline/forward_variants.generated.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_order_math.h"
#include "renderer/transparent_cap_math.h"

#include <algorithm>
#include <numeric>

namespace phosphor {

bool transparencyBlendFormDesc(const pipe::PipelineDesc& desc) {
    for (u32 i = 0; i < desc.constantCount && i < desc.constants.size(); ++i)
        if (desc.constants[i].index == pipe::forward::gen::kTransparencyConstantIndex) return (desc.constants[i].bits & TRANSPARENCY_BLEND) != 0u;
    return false;
}

bool unionKeyedFormDesc(const pipe::PipelineDesc& desc) {
    if (transparencyBlendFormDesc(desc)) return false;
    for (u32 i = 0; i < desc.constantCount && i < desc.constants.size(); ++i) {
        const u16 index = desc.constants[i].index;
        if ((index == pipe::forward::gen::kMaterialFeaturesConstantIndex || index == pipe::forward::gen::kTextureTransformConstantIndex ||
             index == pipe::forward::gen::kVertexColorConstantIndex) &&
            desc.constants[i].bits != 0u)
            return true;
    }
    // Review round 2 (D2): the awaited forms selected by function, without a feature constant (unionOwnerFunctionForms).
    for (const std::string& f : desc.functions)
        for (const std::string_view name : unionOwnerFunctionForms())
            if (!f.empty() && f == name) return true;
    return false;
}

std::span<const std::string_view> unionOwnerFunctionForms() {
    static constexpr std::string_view kForms[] = {
        "shadow_temporal",               // TransmissionPipelines slot 1: a transmissive union's temporal shadow kernel (ShadowPasses)
        "shadow_sun_rt",                 // TransmissionPipelines slot 0 / sunGlass: the full sun kernel of transmitted casters
        "subsurface_walk_glass",         // the glass walk of a walk frame with transmitted casters (VisibilityRenderer)
        "visibility_alpha_tt_fs",        // MeshRenderer's visibility alpha raster of a texture-transform union
        "visibility_alpha_lit_tt_fs",    // (the lit-receiver form of it)
        "forward_shadow_receiver_tt_fs", // ShadowPasses' overflow receiver prepass of a texture-transform union
    };
    return kForms;
}

pipe::PipelineDesc transparentCandidateKernelDesc(const char* kernel, u32 listBits) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = kernel;
    d.functions = {kernel, "", ""};
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, listBits);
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

// --- F16 ticket 11: the back-to-front order of the transparent list ---

TransparentOrderRef transparentOrderReference(const MeshletListRef& transparent, std::span<const GPUInstance> instances,
                                              std::span<const GPUMeshInfo> meshes, const GPUMeshletCullParams& params) {
    TransparentOrderRef r;
    for (const GPUMeshletCandidate& c : transparent.list)
        if (r.slots.empty() || r.slots.back() != c.slot) r.slots.push_back(c.slot);
    const u32 count = static_cast<u32>(r.slots.size());
    r.overLimit     = transparentOrderOverLimit(count);
    r.slotOrder     = transparentOrderKeepsSlotOrder(count, params.flags);
    r.keys.reserve(r.slots.size());
    for (const u32 s : r.slots)
        r.keys.push_back(transparentOrderKey(instances[s].modelMatrix, meshes[instances[s].meshIndex].boundingSphere, params.viewProj));
    if (r.slotOrder) return r;
    std::vector<u32> index(r.slots.size());
    std::iota(index.begin(), index.end(), 0u);
    std::sort(index.begin(), index.end(), [&r](u32 a, u32 b) {
        return transparentOrderLess(r.keys[a], r.slots[a], r.keys[b], r.slots[b]);
    });
    TransparentOrderRef sorted;
    sorted.overLimit = r.overLimit;
    sorted.slotOrder = r.slotOrder;
    sorted.slots.reserve(index.size());
    sorted.keys.reserve(index.size());
    for (const u32 i : index) {
        sorted.slots.push_back(r.slots[i]);
        sorted.keys.push_back(r.keys[i]);
    }
    return sorted;
}

MeshletListRef orderTransparentList(const TransparentOrderRef& order, std::span<const GPUInstance> instances,
                                    std::span<const GPUMeshInfo> meshes) {
    MeshletListRef r;
    for (const u32 s : order.slots) {
        const GPUMeshInfo& mesh = meshes[instances[s].meshIndex];
        for (u32 j = 0; j < mesh.meshletCount; ++j) r.list.push_back({s, mesh.meshletOffset + j});
    }
    r.total     = static_cast<u32>(r.list.size());
    r.ranges[0] = {0, r.total, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
    return r;
}

TransparentAdmission transparentAdmission(std::span<const u32> triangles, u32 budget) {
    TransparentAdmission a;
    const u32 n = static_cast<u32>(triangles.size());
    a.first     = n;
    u32 suffix  = 0;
    for (u32 k = 0; k < n; ++k) {
        const u32 i = n - 1u - k; // from the end of the list (the nearest) to its front
        suffix      = transparentTriangleAdd(suffix, triangles[i]);
        if (a.first == i + 1u && transparentTriangleAdmitted(suffix, budget)) {
            a.first          = i;
            a.trianglesDrawn = suffix;
        }
    }
    a.instancesCapped = a.first;
    a.trianglesCapped = transparentTrianglesCapped(suffix, a.trianglesDrawn);
    return a;
}

std::vector<u32> transparentOrderTriangles(const TransparentOrderRef& order, std::span<const GPUInstance> instances,
                                           std::span<const GPUMeshInfo> meshes) {
    std::vector<u32> out;
    out.reserve(order.slots.size());
    for (const u32 slot : order.slots) out.push_back(transparentMeshTriangles(meshes[instances[slot].meshIndex].indexCount));
    return out;
}

TransparentOrderRef admittedTransparentOrder(const TransparentOrderRef& order, u32 first) {
    TransparentOrderRef out = order;
    const size_t cut        = std::min<size_t>(first, out.slots.size());
    out.slots.erase(out.slots.begin(), out.slots.begin() + static_cast<std::ptrdiff_t>(cut));
    out.keys.erase(out.keys.begin(), out.keys.begin() + static_cast<std::ptrdiff_t>(std::min(cut, out.keys.size())));
    return out;
}

TransparentListFacts transparentListFacts(bool visibility, bool transparency, const SceneStore& store) {
    TransparentListFacts f;
    f.visibility         = visibility;
    f.transparency       = transparency;
    f.blendMaterials     = store.blendMaterialCount();
    f.heldBlendMaterials = store.heldBlendMaterialCount();
    f.blendedInstances   = store.blendedInstanceCount();
    f.rasterTransportInstances = store.rasterTransportInstances();
    f.routeAll                 = store.transmissionRouteAll();
    f.pendingRasterTransportInstances = store.pendingRasterTransportInstances();
    f.heldRoutes                      = store.heldRouteMaterialCount() + store.heldPlacementCount(); // F16 R7 residual
    f.pendingRasterVolumeInstances    = store.pendingRasterVolumeInstances();
    f.heldFeatureUnion                = store.heldFeatureUnion();
    f.releasedUnion                   = store.releasedPipelineUnion(); // R7 residual review 4
    f.heldBlendPlacements             = store.heldBlendPlacementCount(); // R7 residual review 2
    return f;
}

u32 transparentHeldEdits(const TransparentListFacts& facts) { return facts.heldBlendMaterials + facts.heldRoutes; }

u32 transparentTargetUnion(const TransparentListFacts& facts, u32 pipelineUnion) {
    return transparentHeldEdits(facts) > 0u ? facts.releasedUnion : pipelineUnion; // R7 residual review 4: exact
}

bool transparentKernelsWanted(const TransparentListFacts& facts) {
    return facts.visibility && facts.transparency &&
           (u64{facts.blendMaterials} + u64{facts.heldBlendMaterials} + u64{facts.heldRoutes} > 0 || facts.rasterTransportInstances > 0);
}

bool transparentListWanted(const TransparentListFacts& facts) {
    return facts.visibility && facts.transparency && (facts.blendedInstances > 0 || facts.rasterTransportInstances > 0);
}

bool transparentListRuns(const TransparentListFacts& facts, u32 debugMeshlets) {
    return transparentListWanted(facts); // F16 ticket 09b: 08's staging operand is deleted (the list runs on product frames; the second parameter no longer changes the result).
}

u32 transparentListBits(const TransparentListFacts& facts) {
    return transparencyListBits(transparentKernelsWanted(facts), facts.rasterTransportInstances, facts.routeAll);
}

u32 transparentGateBits(const TransparentListFacts& facts) {
    return facts.visibility && facts.transparency
               ? transparencyListBits(true, facts.rasterTransportInstances + facts.pendingRasterTransportInstances, facts.routeAll)
               : 0u;
}

TransparentOrderBound transparentOrderBound(const SceneStore& store) {
    TransparentOrderBound b;
    b.slots = store.slotCapacity();
    b.frame = std::min(store.transparentCandidateInstances(), b.slots); // valid slots: never above the slot capacity
    // O(materials) only with a held delta (F16 R7 residual: route edits and placements too, OIT5's bound covers what they add)
    const u32 held = store.heldEditCount() > 0u ? store.heldBlendInstanceCount() + store.heldRouteInstanceCount() : 0u;
    b.capacity = static_cast<u32>(std::min<u64>(u64{b.frame} + held, b.slots));
    return b;
}

u32 transparentOrderIcbCommands(u32 have, u32 need, u32 slots) {
    const u32 cap = std::max(slots, 1u);
    const u32 n   = std::min(need, cap);
    if (have != 0u && n <= have) return have;
    const u64 grown = std::max<u64>(u64{n} + n / 2u, TRANSPARENT_ORDER_MIN_COMMANDS);
    return static_cast<u32>(std::min<u64>(grown, cap)); // >= n: n <= cap and grown >= n
}

u32 transparentOrderFrameCommands(u32 frameBound, u32 slotCount, bool shortControl) {
    const u32 commands = std::min(frameBound, slotCount);
    return shortControl ? std::min(commands, 1u) : commands;
}

std::array<u32, 2> transparentGateBitSets(bool routeAll) {
    return {transparencyListBits(true, 0u, routeAll), transparencyListBits(true, 1u, routeAll)};
}

bool transparentBlendReachable(const TransparentListFacts& facts) {
    return transparentKernelsWanted(facts) && facts.blendMaterials > 0u;
}

bool transparentGateNeedsBlendForms(const TransparentListFacts& facts) {
    return (transparentGateBits(facts) & TRANSPARENCY_RASTER_TRANSPORT) != 0u;
}

bool transparentBlendFormsWanted(const TransparentListFacts& facts) {
    return transparentGateNeedsBlendForms(facts) && transparentBlendFrameReachable(facts); // R7 residual review 2
}

bool transparentBlendFrameReachable(const TransparentListFacts& facts) {
    return u64{facts.blendMaterials} + u64{facts.heldBlendMaterials} + u64{facts.heldBlendPlacements} > 0u;
}

bool transparentFramesRegrow(bool allocated, u64 setCapacity, u32 setSlotCap, u64 baseCapacity, u32 baseSlotCap, bool listRuns) {
    const bool differs = setCapacity != baseCapacity || setSlotCap != baseSlotCap;
    return (allocated || listRuns) && differs;
}

u32 overflowSkipBits(bool listRan, bool control, u32 listBits) {
    return listRan && !control ? listBits : 0u;
}

bool overflowSkipRuns(bool listRan, u32 debugMeshlets) {
    return listRan; // F16 ticket 13b: 13a's staging operand is deleted (the Transparency pass draws the blended instances of an overflow frame indexed; the second parameter no longer changes the result).
}

} // namespace phosphor
