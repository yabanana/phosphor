#include "renderer/scene_store.h"

#include "core/log.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_extension_pack.h"
#include "renderer/raster_transport_math.h"
#include "renderer/transmission_route.h"
#include "renderer/transparent_candidates.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <utility>

namespace phosphor {

namespace {

constexpr u32 NONE         = ~0u;
constexpr u32 MIN_BUCKET   = 64;       // slots of the smallest bucket region

[[nodiscard]] u64 makeKey(CullClass c, u32 mesh) { return (u64(static_cast<u32>(c)) << 32) | mesh; }
[[nodiscard]] bool negDet(const glm::mat4& m) { return glm::determinant(glm::mat3(m)) < 0.0f; }
[[nodiscard]] bool isEmissive(const GPUMaterial& m) {
    return m.emissive[0] != 0.0f || m.emissive[1] != 0.0f || m.emissive[2] != 0.0f;
}
template <typename T>
[[nodiscard]] bool sameBytes(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }
template <typename T>
[[nodiscard]] bool isZero(const T& a) {
    const T z{};
    return std::memcmp(&a, &z, sizeof(T)) == 0;
}

void setIdentity(float* m) {
    std::memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

[[nodiscard]] u32 initialCapacity(u32 count) { return std::max(MIN_BUCKET, count + (count + 3) / 4); }

template <typename V>
void growVector(V& v, size_t n) {
    if (n > v.capacity()) v.reserve(std::max(n, v.capacity() * 2));
}

[[nodiscard]] std::string fmt(const char* f, ...) {
    char buf[320];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// Records shared by the incremental path and verifyAgainstEcs().
GPUTransformNode makeNode(const TransformComponent& xf, u32 parentSlot, u32 depth) {
    GPUTransformNode n{};
    std::memcpy(n.local, &xf.worldMatrix[0][0], sizeof(n.local));
    n.parentSlot = parentSlot;
    n.depth      = depth;
    return n;
}

GPUMotion makeMotion(const MotionComponent& m, const TransformComponent& xf) {
    GPUMotion g{};
    g.centre[0]   = m.centre.x;
    g.centre[1]   = m.centre.y;
    g.centre[2]   = m.centre.z;
    g.radius      = m.radius;
    g.cosPhase    = std::cos(m.phase);
    g.sinPhase    = std::sin(m.phase);
    g.height      = m.height;
    g.speedClass  = m.speedClass;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 3; ++r) g.base[c * 3 + r] = xf.worldMatrix[c][r];
    }
    return g;
}

} // namespace

struct SceneStore::Impl {
    // --- Decided (desired) state of an entity vs. where it is placed ----------
    struct Decision {
        bool want   = false; // belongs in the store
        bool neg    = false; // cumulative determinant sign along the chain is negative
        bool motion = false;
        u8   depth  = 0;
        u64  key    = 0;     // bucket key (class, mesh)
        [[nodiscard]] bool matrixOnGpu() const { return depth > 0 || motion; }
        bool operator==(const Decision& o) const {
            return want == o.want && neg == o.neg && motion == o.motion && depth == o.depth && key == o.key;
        }
    };

    struct Ent {
        Decision d;
        u32  slot = NONE;      // placed slot
        u32  bucket = NONE;    // bucket id (stable) of the placed slot
        u32  matSlot = NONE;   // persistent per-entity material (relative to the library)
        u32  parent = NONE;    // linked hierarchy parent (HierarchyComponent), placed or not
        u32  firstChild = NONE, nextSib = NONE, prevSib = NONE;
        u32  liveChildren = 0; // children currently in the store
        u32  motionPos = NONE; // index in motionSlots_
        u32  motionParentPos = NONE; // index in motionParents_
        u32  dpStamp = 0;      // dirty-parent dedupe (frame)
        u32  decStamp = 0;     // full-build decision memo
        bool queued = false;
        // F16 R7 residual (generalised routed hold): a placement whose material would add a routed form the routed half of the gate does
        // not cover (routeCovered): not inserted (heldMat NONE: a new or newly visible instance) or kept on the material it is drawn
        // with (heldMat: an instance moved to a routed material).  heldFlags / heldFeatures: the desired record's flags and pipeline bits.
        bool routeHeld = false;
        u32  heldMat = NONE, heldFlags = 0, heldFeatures = 0;
        u32  heldTarget = NONE; // R7 final review 2: the library material a held placement waits to draw (NONE: its own record)
        // R7 residual review 4: the placement brings its own record (a MaterialComponent: heldFlags is that record's), and the end-of-sync
        // release of the whole held set marked it (applyRouteHold applies it).
        bool heldOwn = false, release = false;
        // F16.46 (WP UNION): the held record is routed (every held placement before WP UNION); false for an own blended record held
        // because it moves the pipeline union (applyRouteHold): such a placement asks the BLEND half only, never the routed one.
        bool heldRouted = false;
        // F16.46 (WP UNION) review round 2: a held placement drawn with its kept own slot before a run-time rebuild keeps it through the
        // rebuild: applyRouteHold marks it, writeRecords allocates the slot and restores the drawn own record (restoreKept).
        bool keptBuild = false;
    };

    // --- Inputs of the current sync ---------------------------------------------
    const ComponentArray<TransformComponent>*    xf_  = nullptr;
    const ComponentArray<MeshInstanceComponent>* mi_  = nullptr;
    const ComponentArray<MaterialComponent>*     mat_ = nullptr;
    const ComponentArray<HierarchyComponent>*    hier_ = nullptr;
    const ComponentArray<MotionComponent>*       mot_ = nullptr;
    const GpuScene*                              scene_ = nullptr;
    const ECS *ecs_ = nullptr;
    std::unordered_map<u64, u8>                  warnedLayers_; // (material, dropped blocks): warned once

    // --- State ---------------------------------------------------------------------
    bool built_ = false;
    u64  geometryVersion_ = 0;
    u32  libRegion_ = 1;   // library materials (1 = the default when the library is empty)
    u32  meshCount_ = 0;
    u32  refusals_ = 0; // not in resetState(): a run-time rebuild keeps the count
    u32  frame_ = 0;
    u32  buildStamp_ = 0;

    std::vector<Ent> ent_;

    std::vector<GPUInstance>      instances_;
    std::vector<GPUTransformNode> nodes_;
    std::vector<GPUMotion>        motions_;
    std::vector<GPUMaterial>      materials_;
    // F15.1 extension buffer: groups of MATERIAL_EXT_RECORDS records; matGroup_[i] =
    // first record of material i's group (NONE: not extended).
    std::vector<GPUMaterialExtRecord> ext_;
    std::vector<u32>              extStamp_, matGroup_, extFree_; // extFree_: free group ids
    // F15.1 (ticket 22): per-slot texture-transform blocks (MATERIAL_TT_RECORDS = two adjacent groups): matTt_[i] = first record of material
    // i's block (NONE: none), ttFree_ = first group id of each free block; ttCount_ = live materials with the transform flag.
    std::vector<u32>              matTt_, ttFree_;
    std::vector<u8>               layerTarget_; // library material i is a layer of some stack (its transform is evaluated on the GPU even when uniform)
    u32 ttCount_ = 0;
    bool vertexColors_ = false; // F15 closure (COLOR_0): the GpuScene has a colour stream
    std::vector<GPUDeltaRecord>   extRecs_;
    std::vector<u32>              extDirty_;
    u32 extHigh_ = 0, extCap_ = 0;            // groups handed out / capacity (groups)
    u32 featureCount_[MATERIAL_FEATURE_COUNT] = {};
    // F16 R7 (cost row 7): featureCount_ over the APPLIED records that are not routed to the raster transport (visibilityFeatureUnion).
    u32 visFeatureCount_[MATERIAL_FEATURE_COUNT] = {};
    u64 editVersion_ = 0;                     // GpuScene::materialEditVersion mirrored
    bool extCapChanged_ = false;
    std::vector<u32>              slotEntity_;
    std::vector<u32>              instStamp_, nodeStamp_, motStamp_, rootStamp_, matStamp_;

    std::vector<SceneBucket>      buckets_;     // sorted by key
    std::vector<u32>              posIds_;      // position -> bucket id
    std::vector<u32>              idPos_;       // bucket id -> position
    std::unordered_map<u64, u32>  keyToId_;
    std::vector<GPUDrawBucket>    gpuBuckets_;
    std::vector<u32>              commandBuckets_;
    std::array<ClassRange, SCENE_CULL_CLASSES> classRanges_{};

    std::vector<u32> motionSlots_;
    std::vector<u32> motionParents_; // entities: motion roots with live children
    std::vector<u32> csrOffsets_, csrSlots_, csrScratch_, csrSlotsNew_, csrCursor_;
    std::vector<u32> dirtyRoots_;
    std::vector<u32> wholeRoots_; // wholeUploadRoots() scratch (sixth review item 2)
    std::vector<std::vector<u32>> holes_; // per bucket id: free slots inside [firstSlot, firstSlot + used)
    std::vector<u32> motionParentSlots_, motionParentScratch_;
    bool motionParentsDirty_ = true; // the set changed or one of its slots moved

    std::vector<GPUDeltaRecord> instRecs_, matRecs_, nodeRecs_, motRecs_;
    std::vector<u32> instDirty_, nodeDirty_, motDirty_, matDirty_;
    std::vector<u32> work_, dirtyParents_;

    std::vector<u32> matFree_;
    u32 matHigh_ = 0, matCap_ = 0;
    u32 liveCount_ = 0, emissiveCount_ = 0;
    // F16 (ticket 06): the BLEND flag.  Every count counts the APPLIED bit 4 of the mirror record (a held edit flips none).
    // blendCount_ = live materials with the bit (library included), blendedInstances_ = valid slots whose material has it,
    // heldCount_ = materials whose desired bit is held back while the gate is closed.  materialUses_ (valid slots per material)
    // and heldBlend_ are parallel to materials_.  blendGateOpen_ is a setting: it survives clear() and rebuilds.
    u32 blendCount_ = 0, blendedInstances_ = 0, heldCount_ = 0;
    std::vector<u32> materialUses_;
    std::vector<u8>  heldBlend_;
    bool blendGateOpen_ = true;
    u32  blendUnion_ = ~0u; // R7 residual review 4: setBlendGate's covered union (a setting, like the gate)
    bool routedGateOpen_ = true; // F16 R7 (third closing review, item 4): setRoutedBlendGate, a setting like blendGateOpen_
    // F16 R7 residual (generalised routed hold): what the routed half covers -- the pipeline feature union whose routed and BLEND forms it
    // found final, and whether the opaque depth copy is final (settings, like the gate).  heldRoute_ / heldBits_ are parallel to
    // materials_: a used material whose edit adds a routed form (routeFormAdded) without a new BLEND bit keeps its previous ROUTE_FORM_BITS
    // (heldRoute_); heldBits_ holds the desired ROUTE_FORM_BITS of every held record (heldBlend_ or heldRoute_), re-applied each sync.
    // heldEntities_: the held placements (Ent::routeHeld).  routeHoldEdits_ / routeHoldPlacements_: holds started by the routed rule
    // (material edits / placements), for the report; never reset.
    // R7 residual review 3: the texture-transform flags too -- routeFormAdded counts the pipeline union's texture-transform marker, so a
    // held edit must keep the flags that set it (else a transform-only edit holds nothing while the marker moves).
    static constexpr u32 ROUTE_FORM_BITS = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_TEXTURE_TRANSFORM |
                                           MATERIAL_FLAG_LAYER_TRANSFORM | (MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT);
    u32  routedUnion_ = ~0u;
    bool routedDepthCopy_ = true;
    std::vector<u8>  heldRoute_;
    std::vector<u32> heldBits_;
    // F16.46 (WP UNION) review round 3 (L1): setBlendNeverArrives -- the BLEND bit never reaches a record (no Transparency module: the
    // engine draws no BLEND form for the whole run, ticket 06).  stripBlend_ (parallel to materials_) marks the records whose desired BLEND
    // bit is stripped, stripCount_ counts them; nothing waits for it, so they are not held (heldBlend_ stays clear) and every other bit
    // of the record applies at once.  A setting, like the gate: kept across clear().
    bool blendNever_ = false;
    std::vector<u8> stripBlend_;
    u32 stripCount_ = 0;
    std::vector<u8> editedNow_; // review round 3 (N): sync()'s per-sync scratch of the materials edited in it (kept capacity)
    std::vector<u32> reapplyOwner_; // review round 4 (R4-1): sync()'s scratch, the owner of each own slot at the start of the sync
    // R7 residual review 6: a held edit that keeps its form (keepForm) is held WHOLE -- its applied record, extension group and transform
    // block keep their previous content (never the old flags with the new data); heldData_ holds the desired record and the content the
    // apply writes.  A group or block the desired record needs is allocated at the edit (the activation frame), referenced at the apply.
    struct HeldData {
        GPUMaterial           record{};
        MaterialExtGroup      ext{};
        TextureTransformBlock tt{};
        bool hasExt = false, hasTt = false;
    };
    std::unordered_map<u32, HeldData> heldData_;
    // R7 residual review 4: releasing_ = the end-of-sync release of the whole held set is re-applying the held records (setMaterial
    // applies them); building_ = build() is placing (the union is partial: a placement is covered by its own bits, see routeCovered).
    bool releasing_ = false, building_ = false;
    // F16.46 (WP UNION): writeRecords is applying the first record of an own material slot it has just allocated (its applied record is
    // the zeroed placeholder): setMaterial never keeps that placeholder whole (materialHold's union rule).
    bool freshOwn_ = false;
    // R7 residual review 2: what a run-time rebuild finds drawn (taken before build() resets the mirror; valid only while it builds): a
    // routed instance, a routed volume boundary, the pipeline union, and which library materials / entities' own records had BLEND
    // applied.  buildEntity_: the entity whose own record writeRecords applies during the build.
    // R7 residual review (second re-review, LOW): and every library material's drawn record with its extension and transform content
    // (restoreDrawn: a rebuild that holds a library edit whole keeps that record, not the stripped base).
    struct DrawnRecord {
        GPUMaterial           record{};
        MaterialExtGroup      ext{};
        TextureTransformBlock tt{};
    };
    struct BuildSnapshot {
        bool valid = false, routed = false, volume = false;
        u32  pipelineUnion = 0;
        std::vector<u8> libBlend, entBlend;
        std::vector<u32> entGen; // second re-review, LOW: the incarnation entBlend[e] belongs to (the drawn instance's generation)
        std::vector<DrawnRecord> libDrawn;
        std::vector<DrawnRecord> entDrawn; // final review, item 2: each entity's own drawn record (valid with entGen, like entBlend)
        std::vector<u8> libHeld, entHeld;  // F16.46 (WP UNION) review round 1: the record had a held delta (an own slot: valid with entGen)
        std::vector<u8> entKept;           // review round 2: a held placement drawn with its kept own slot (valid with entGen)
    };
    // R7 residual review 2 (second re-review, LOW): entity `e` had its own record drawn blended before this rebuild -- the same entity:
    // an id recycled in the rebuild's sync is a new entity and inherits nothing (its blended record is a new BLEND record).
    [[nodiscard]] bool entBlendedBefore(u32 e) const {
        return building_ && buildSnap_.valid && !debugIgnoreDrawn_ && e < buildSnap_.entBlend.size() && buildSnap_.entBlend[e] != 0 &&
               buildSnap_.entGen[e] != 0u && buildSnap_.entGen[e] == ecs_->incarnation(e);
    }
    BuildSnapshot buildSnap_;
    bool debugIgnoreDrawn_ = false; // R7 residual review 2's control (setDebugIgnoreDrawn)
    bool debugUnrouteHeld_ = false; // R7 residual review N1's control (setDebugUnrouteHeld)
    bool debugRebuildUnroute_ = false; // R7 final review 2's control (setDebugRebuildUnroute)
    u32 buildEntity_ = NONE;
    bool keepOwnSlot_ = false; // R7 final review: reconcile re-places the entity with its MaterialComponent (unplace keeps the own slot)
    u32 heldRouteCount_ = 0;
    std::vector<u32> heldEntities_;
    u64 routeHoldEdits_ = 0, routeHoldPlacements_ = 0;
    // R7 residual review 7: the held deltas a sync starts with (a material: index, own-slot owner and its incarnation, desired
    // ROUTE_FORM_BITS; a placement: entity, incarnation, held flags) and the count of those found applied at its end (never reset):
    // a hold ended by a destroy, a freed own slot or a revert (the applied form is not the desired one) is not an apply.
    struct HeldStart {
        u32  index = 0, owner = 0, incarnation = 0, flags = 0;
        u32  target = NONE, targetFlags = 0; // a placement: its target library material and that material's desired form
        bool entity = false;
    };
    std::vector<HeldStart> heldStart_;
    u64 heldApplied_ = 0;
    u32  ttDebugBits_ = 0u; // D10: TT_DEBUG_* bits of the negative control (a setting: survives clear() and rebuilds)
    // F16 (ticket 24): routing settings (kept across clear(), like the gate) and the counts of the APPLIED records.
    bool routingEnabled_ = false, routeAll_ = false;
    u32 rtInstances_ = 0, rtMaterials_ = 0;
    // F16 closure (OIT5, second review, item 1(b)): valid slots whose APPLIED material can be a transparent candidate under the routing
    // settings (candidateTransparentRouted): a bound of the transparent slots of any frame whatever its list bits or gate state
    // (transparentOrderBound).
    u32 tcInstances_ = 0;
    [[nodiscard]] bool transparentCandidate(const GPUMaterial& m) const {
        return candidateTransparentRouted(m.flags, routingEnabled_, routeAll_);
    }
    [[nodiscard]] bool routed(const GPUMaterial& m) const {
        return routingEnabled_ && rasterTransportMaterial(m.flags, m.extensionIndex, routeAll_);
    }
    // F16 (ticket 27b): valid slots whose APPLIED material is routed AND a volume boundary (renderer/raster_transport_math.h
    // rasterTransportVolumeBoundary: TRANSMISSION and VOLUME in the feature bits): the RasterVolume consumer of the opaque depth copy.
    u32 rvInstances_ = 0;
    [[nodiscard]] bool routedVolume(const GPUMaterial& m) const { return routed(m) && rasterTransportVolumeBoundary(m.flags); }
    // F16 (ticket 28): valid slots whose APPLIED material is routed AND a liquid (renderer/raster_transport_math.h rasterTransportLiquid):
    // the Liquid consumer of the opaque depth copy.
    u32 lqInstances_ = 0;
    [[nodiscard]] bool routedLiquid(const GPUMaterial& m) const { return routed(m) && rasterTransportLiquid(m.flags); }
    u32 depthCount_[SCENE_MAX_LEVELS] = {};
    u64 csrRebuilds_ = 0;
    u64 structureVersion_ = 0;

    bool structure_ = false, capacityChanged_ = false, matCapChanged_ = false;
    bool csrDirty_ = false, bucketsDirty_ = false, fullAll_ = false;
    bool fullRequested_ = false; // F16 closure (OIT5, third review item 1): requestFullUpload, consumed by the next sync
    SceneSyncStats stats_;

    // ========================================================================
    // helpers
    // ========================================================================
    void ensureEnt(u32 id) {
        if (id < ent_.size()) return;
        const size_t n = size_t(id) + 1;
        growVector(ent_, n);
        ent_.resize(n);
    }

    void enqueue(u32 e) {
        if (!ent_[e].queued) {
            ent_[e].queued = true;
            work_.push_back(e);
        }
    }

    void enqueueChildren(u32 e) {
        for (u32 c = ent_[e].firstChild; c != NONE; c = ent_[c].nextSib) enqueue(c);
    }

    void markInst(u32 s) { if (instStamp_[s] != frame_) { instStamp_[s] = frame_; instDirty_.push_back(s); } }
    void markNode(u32 s) { if (nodeStamp_[s] != frame_) { nodeStamp_[s] = frame_; nodeDirty_.push_back(s); } }
    void markMot(u32 s)  { if (motStamp_[s]  != frame_) { motStamp_[s]  = frame_; motDirty_.push_back(s); } }
    void markMat(u32 i)  { if (matStamp_[i]  != frame_) { matStamp_[i]  = frame_; matDirty_.push_back(i); } }

    void markDirtyParent(u32 p) {
        if (p == NONE) return;
        if (ent_[p].dpStamp != frame_) {
            ent_[p].dpStamp = frame_;
            dirtyParents_.push_back(p);
        }
    }

    // --- slot space ---------------------------------------------------------------
    void growSlots(u32 newEnd) {
        if (newEnd <= instances_.size()) return;
        growVector(instances_, newEnd);
        growVector(wholeRoots_, newEnd); // F16 closure (OIT5, seventh review item 5): reserved with the slots, from the load on
        growVector(nodes_, newEnd);
        growVector(motions_, newEnd);
        growVector(slotEntity_, newEnd);
        growVector(instStamp_, newEnd);
        growVector(nodeStamp_, newEnd);
        growVector(motStamp_, newEnd);
        growVector(rootStamp_, newEnd);
        instances_.resize(newEnd);
        nodes_.resize(newEnd);
        motions_.resize(newEnd);
        slotEntity_.resize(newEnd, NONE);
        instStamp_.resize(newEnd, 0);
        nodeStamp_.resize(newEnd, 0);
        motStamp_.resize(newEnd, 0);
        rootStamp_.resize(newEnd, 0);
        capacityChanged_ = true;
        csrDirty_        = true;
        structure_       = true;
    }

    [[nodiscard]] u32 slotEnd() const { return static_cast<u32>(instances_.size()); }

    // --- materials ------------------------------------------------------------------
    void growMaterials(u32 newCap) {
        if (newCap <= matCap_) return;
        const size_t n = size_t(libRegion_) + newCap;
        growVector(materials_, n);
        growVector(matStamp_, n);
        growVector(matGroup_, n);
        growVector(matTt_, n);
        growVector(materialUses_, n);
        growVector(heldBlend_, n);
        growVector(stripBlend_, n);
        growVector(heldRoute_, n);
        growVector(heldBits_, n);
        materials_.resize(n);
        matStamp_.resize(n, 0);
        matGroup_.resize(n, NONE);
        matTt_.resize(n, NONE);
        materialUses_.resize(n, 0u);
        heldBlend_.resize(n, u8{0});
        stripBlend_.resize(n, u8{0});
        heldRoute_.resize(n, u8{0});
        heldBits_.resize(n, 0u);
        matCap_        = newCap;
        matCapChanged_ = true;
        structure_     = true; // buffer re-sized: the host re-sends it (and rebinds)
    }

    void markExt(u32 r) { if (extStamp_[r] != frame_) { extStamp_[r] = frame_; extDirty_.push_back(r); } }

    void growExt(u32 newCapGroups) {
        if (newCapGroups <= extCap_) return;
        const size_t n = size_t(newCapGroups) * MATERIAL_EXT_RECORDS;
        growVector(ext_, n);
        growVector(extStamp_, n);
        ext_.resize(n);
        extStamp_.resize(n, 0);
        extCap_        = newCapGroups;
        extCapChanged_ = true;
        structure_     = true; // buffer re-sized: the host re-sends it
    }

    void setExt(u32 r, const GPUMaterialExtRecord& rec) {
        if (sameBytes(ext_[r], rec)) return;
        ext_[r] = rec;
        markExt(r);
    }

    u32 allocGroup() {
        if (!extFree_.empty()) {
            const u32 g = extFree_.back();
            extFree_.pop_back();
            return g * MATERIAL_EXT_RECORDS;
        }
        if (extHigh_ == extCap_) growExt(std::max<u32>(4u, extCap_ + extCap_ / 2)); // a counted structure change
        return (extHigh_++) * MATERIAL_EXT_RECORDS;
    }

    /// Library materials referenced as a layer by some library description: no primitive bakes a layer's own transform into a mesh.
    static std::vector<u8> layerTargets(const GpuScene& scene) {
        std::vector<u8> out(std::max<size_t>(1u, scene.materials().size()), 0);
        for (const MaterialDescription& d : scene.materialDescriptions())
            if (d.layers)
                for (const MaterialLayer& l : d.layers->layers)
                    if (l.materialIndex < out.size()) out[l.materialIndex] = 1;
        return out;
    }
    /// The transform flags of a material: MATERIAL_FLAG_TEXTURE_TRANSFORM for a PerSlot one (its direct users keep their uvs untouched), and
    /// MATERIAL_FLAG_LAYER_TRANSFORM when it is a layer of a stack (PerSlot or uniform: nothing bakes a layer).  A uniform material that is both
    /// used directly (baked into the uvs of its primitives) and as a layer carries ONLY the layer bit: no double application.
    static u32 ttFlagBits(bool layerTarget, const MaterialDescription& d) {
        const TextureTransformStatus st = analyzeTextureTransforms(d).status;
        const bool perSlot = st == TextureTransformStatus::PerSlot;
        return (perSlot ? MATERIAL_FLAG_TEXTURE_TRANSFORM : 0u) |
               (layerTarget && (perSlot || st == TextureTransformStatus::Uniform) ? MATERIAL_FLAG_LAYER_TRANSFORM : 0u);
    }
    bool ttNeeded(u32 idx, const MaterialDescription& d) const {
        return ttFlagBits(idx < layerTarget_.size() && layerTarget_[idx] != 0, d) != 0u;
    }
    u32 ttBits(u32 idx, const MaterialDescription* d) const {
        return d ? ttFlagBits(idx < layerTarget_.size() && layerTarget_[idx] != 0, *d) : 0u;
    }

    /// A transform block: MATERIAL_TT_GROUPS adjacent groups (the pair is reused through ttFree_, never split).
    u32 allocTtBlock() {
        static_assert(MATERIAL_TT_RECORDS == MATERIAL_TT_GROUPS * MATERIAL_EXT_RECORDS);
        if (!ttFree_.empty()) {
            const u32 g = ttFree_.back();
            ttFree_.pop_back();
            return g * MATERIAL_EXT_RECORDS;
        }
        if (extHigh_ + MATERIAL_TT_GROUPS > extCap_) growExt(std::max<u32>(extHigh_ + MATERIAL_TT_GROUPS, std::max<u32>(4u, extCap_ + extCap_ / 2)));
        const u32 g = extHigh_;
        extHigh_ += MATERIAL_TT_GROUPS;
        return g * MATERIAL_EXT_RECORDS;
    }

    void countFeatures(const GPUMaterial& m, int delta) {
        const u32 bits = materialFeatureBits(m);
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (bits & (1u << f)) featureCount_[f] = u32(int(featureCount_[f]) + delta);
        // F16 R7: a routed record never reaches the visibility buffer.  routed() reads the record itself (flags and extension group),
        // so the -1 of the old record and the +1 of the new one each see their own routing.
        if (routed(m)) return;
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (bits & (1u << f)) visFeatureCount_[f] = u32(int(visFeatureCount_[f]) + delta);
    }

    // F16 (ticket 06): a use of material m by a valid instance slot.  The blended-instance count follows the APPLIED bit.
    void addUse(u32 m) {
        ++materialUses_[m];
        if (materials_[m].flags & MATERIAL_FLAG_BLEND) ++blendedInstances_;
        if (transparentCandidate(materials_[m])) ++tcInstances_; // F16 closure (OIT5)
        if (routed(materials_[m])) { ++rtInstances_; if (materialUses_[m] == 1u) ++rtMaterials_; } // F16 (ticket 24)
        if (routedVolume(materials_[m])) ++rvInstances_; // F16 (ticket 27b)
        if (routedLiquid(materials_[m])) ++lqInstances_; // F16 (ticket 28)
    }
    // F16 closure (OIT5, third review item 2): every count that depends on the routing settings, from the applied records and the
    // valid uses (setTransmissionRouting after a build).
    void recountRouting() {
        tcInstances_ = rtInstances_ = rtMaterials_ = rvInstances_ = lqInstances_ = 0;
        for (u32 m = 0; m < materials_.size() && m < materialUses_.size(); ++m) {
            const u32 uses = materialUses_[m];
            if (uses == 0u) continue;
            const GPUMaterial& g = materials_[m];
            if (transparentCandidate(g)) tcInstances_ += uses;
            if (routed(g)) { rtInstances_ += uses; ++rtMaterials_; }
            if (routedVolume(g)) rvInstances_ += uses;
            if (routedLiquid(g)) lqInstances_ += uses;
        }
        // F16 R7: the visibility-path feature counters follow the routing too (a routed record never reaches the visibility buffer);
        // they count every record, referenced or not, as countFeatures does.
        std::memset(visFeatureCount_, 0, sizeof(visFeatureCount_));
        for (const GPUMaterial& g : materials_) {
            if (routed(g)) continue;
            const u32 bits = materialFeatureBits(g);
            for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f) visFeatureCount_[f] += (bits >> f) & 1u;
        }
    }
    void removeUse(u32 m) {
        --materialUses_[m];
        if (materials_[m].flags & MATERIAL_FLAG_BLEND) --blendedInstances_;
        if (transparentCandidate(materials_[m])) --tcInstances_; // F16 closure (OIT5)
        if (routed(materials_[m])) { --rtInstances_; if (materialUses_[m] == 0u) --rtMaterials_; } // F16 (ticket 24)
        if (routedVolume(materials_[m])) --rvInstances_; // F16 (ticket 27b)
        if (routedLiquid(materials_[m])) --lqInstances_; // F16 (ticket 28)
    }

    // F16 R7 residual (generalised routed hold): the pipeline-union bits a record brings (its feature bits and the texture-transform
    // marker, as pipelineFeatureUnion composes them).
    [[nodiscard]] static u32 pipelineFeatures(const GPUMaterial& m) {
        constexpr u32 ttAny = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;
        return materialFeatureBits(m) | ((m.flags & ttAny) != 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u);
    }
    // `in` adds a routed form to the record `cur`: routed while `cur` is not, a routed volume boundary (the opaque depth copy) while `cur`
    // is not one, or routed with pipeline bits `cur` lacks (a lit-pair union the routed half may not have found final).
    [[nodiscard]] bool routeFormAdded(const GPUMaterial& cur, const GPUMaterial& in) const {
        if (!routed(in)) return false;
        return !routed(cur) || (routedVolume(in) && !routedVolume(cur)) || (pipelineFeatures(in) & ~pipelineFeatures(cur)) != 0u;
    }
    // R7 residual review 4: the pipeline feature union of the counts (pipelineFeatureUnion's composition) with records replaced -- the
    // exact union after a delta or after the release of every held delta (lit pairs are keyed by the exact union: a subset is not enough).
    struct UnionCounts {
        u32 feature[MATERIAL_FEATURE_COUNT] = {};
        u32 tt = 0;
    };
    [[nodiscard]] UnionCounts unionCounts() const {
        UnionCounts c;
        std::memcpy(c.feature, featureCount_, sizeof(c.feature));
        c.tt = ttCount_;
        return c;
    }
    static void countRecord(UnionCounts& c, const GPUMaterial& m, int delta) {
        const u32 bits = materialFeatureBits(m);
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (bits & (1u << f)) c.feature[f] = u32(int(c.feature[f]) + delta);
        if (m.flags & (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) c.tt = u32(int(c.tt) + delta);
    }
    [[nodiscard]] u32 unionOf(const UnionCounts& c) const {
        u32 u = 0;
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (c.feature[f] > 0u) u |= 1u << f;
        return u | (c.tt > 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u) | (vertexColors_ ? FEATURE_UNION_VERTEX_COLOR : 0u);
    }
    // The union once record `from` is replaced by `to` (a material edit).
    [[nodiscard]] u32 unionReplacing(const GPUMaterial& from, const GPUMaterial& to) const {
        UnionCounts c = unionCounts();
        countRecord(c, from, -1);
        countRecord(c, to, +1);
        return unionOf(c);
    }
    // The union once every held delta applies (SceneStore::releasedPipelineUnion): the held records' desired records, the held placements'
    // own records (a fresh slot) and the own slots a held placement keeps only until it applies.
    [[nodiscard]] u32 releasedUnion() const {
        UnionCounts c = unionCounts();
        if (heldCount_ + heldRouteCount_ > 0u)
            for (u32 i = 0; i < materials_.size(); ++i)
                if (heldBlend_[i] || heldRoute_[i]) {
                    countRecord(c, materials_[i], -1);
                    countRecord(c, desiredRecord(i), +1);
                }
        for (const u32 e : heldEntities_) {
            const Ent& en = ent_[e];
            if (en.heldOwn) {
                GPUMaterial own{};
                own.flags = en.heldFlags;
                countRecord(c, own, +1);
            } else if (en.matSlot != NONE && en.heldMat == libRegion_ + en.matSlot) {
                // the kept own slot is freed at the apply.  F16.46 (WP UNION): with the record the loop above counted for it -- its desired
                // record when the slot's own edit is held too (subtracting the applied one mispredicted the union by that edit's bits, and a
                // half covering the predicted union released a delta that left another one: the remaining former KNOWN-OPEN class)
                const u32 m = en.heldMat;
                countRecord(c, (heldBlend_[m] || heldRoute_[m]) ? desiredRecord(m) : materials_[m], -1);
            }
        }
        return unionOf(c);
    }
    // The routed half of the gate covers routed record `in`, whose delta leaves the pipeline union `unionAfter`: open, the depth copy final
    // for a volume boundary, and `unionAfter` the union the half found final (setRoutedBlendGate; ~0u: every union).  R7 residual review
    // 4: the exact union, not a superset -- a lit pair is keyed by the exact union.  While building (the union is partial) the record's
    // own pipeline bits in the covered union.
    // R7 residual review 4: the BLEND gate covers a newly blended delta that leaves the union `unionAfter`: open, and `unionAfter` the union
    // whose forms the gate found final (setBlendGate; ~0u: every union; while building, the gate alone).
    // F16.46 (WP UNION): a delta that moves the pipeline union (unionAfter differs from the applied union) is covered on its own only when
    // every half that has forms drawn covers every union (~0u: the gate-off control, no module); otherwise it is held and applies only with
    // the end-of-sync release of the whole held set (releaseHeld), whose union each half with drawn forms covered.  The halves' covered
    // unions include the union-keyed owners' readiness (Engine::beginF16BlendSync); an individual apply under an exact union could be
    // followed, in the same sync, by another delta that moves the union away from it, and a union moved under drawn forms of the other
    // half needs that half's cover too.
    [[nodiscard]] bool movesUnion(u32 unionAfter) const { return unionAfter != unionOf(unionCounts()); }
    [[nodiscard]] bool blendCoversEvery() const { return blendGateOpen_ && blendUnion_ == ~0u; }
    [[nodiscard]] bool routedCoversEvery() const { return routedGateOpen_ && routedUnion_ == ~0u; }
    // F16.46 (WP UNION) review round 1, finding 1: a half is open for union `u` (or every union).  Both halves carry the union-keyed
    // owners' term (Engine::f16UnionCover), and those owners draw every frame -- opaque materials too -- so a held delta that moves the
    // union applies only under such a half, whatever forms are drawn (the counters say which halves must cover it too, not whether one must).
    [[nodiscard]] bool someHalfCovers(u32 u) const {
        return (blendGateOpen_ && (blendUnion_ == ~0u || blendUnion_ == u)) || (routedGateOpen_ && (routedUnion_ == ~0u || routedUnion_ == u));
    }
    // F16.46 (WP UNION) review round 1, finding 2: while building, record `in` brings pipeline bits the union drawn before the rebuild did
    // not have.  The union is partial during the build, so such a delta is never covered on its own by a half's exact union (only by
    // halves covering every union): it is held, with its drawn form kept, and applies with the end-of-sync release of the whole held set
    // (releaseHeld), whose exact union a half covers -- as without a rebuild.
    [[nodiscard]] bool growsBuildUnion(const GPUMaterial& in) const {
        return building_ && buildSnap_.valid && (pipelineFeatures(in) & ~buildSnap_.pipelineUnion) != 0u;
    }
    [[nodiscard]] bool buildGrowthCovered() const { return blendCoversEvery() && routedCoversEvery(); }
    // Entity `e` was drawn with its own record before the rebuild (the same incarnation): writeRecords restores that record.
    [[nodiscard]] bool ownDrawnBeforeBuild(u32 e) const {
        return building_ && buildSnap_.valid && e < buildSnap_.entGen.size() && buildSnap_.entGen[e] != 0u && buildSnap_.entGen[e] == ecs_->incarnation(e);
    }
    // Material `idx` had a held delta before the rebuild (an own slot: the entity being written, drawn with it before).
    [[nodiscard]] bool heldBeforeBuild(u32 idx) const {
        if (!building_ || !buildSnap_.valid) return false;
        if (idx < libRegion_) return idx < buildSnap_.libHeld.size() && buildSnap_.libHeld[idx] != 0;
        const u32 e = buildEntity_;
        return e != NONE && ownDrawnBeforeBuild(e) && e < buildSnap_.entHeld.size() && buildSnap_.entHeld[e] != 0;
    }
    // Review round 2: entity `e` (the same incarnation, still without a MaterialComponent) was a held placement drawn with its kept own
    // slot before the rebuild (a move from its own record to a library material the routed half did not cover).
    [[nodiscard]] bool keptBeforeBuild(u32 e) const {
        return ownDrawnBeforeBuild(e) && e < buildSnap_.entKept.size() && buildSnap_.entKept[e] != 0 && e < buildSnap_.entDrawn.size() && !mat_->has(e);
    }
    // F16.46 (WP UNION) review round 2: while building, the form a held-kind delta of material `idx` is compared with -- the record drawn
    // before the rebuild (drawnRecord), or, for a library material the rebuild adds (P1: nothing drawn, no drawn record), its stripped
    // base: the applied record build() starts it from (no feature bits, no transform marker, no BLEND), which setMaterial's keepForm
    // keeps applied.
    [[nodiscard]] const GPUMaterial* buildDrawnForm(u32 idx) const {
        if (const DrawnRecord* d = drawnRecord(idx)) return &d->record;
        if (building_ && buildSnap_.valid && idx < libRegion_ && idx >= buildSnap_.libDrawn.size() && idx < materials_.size()) return &materials_[idx];
        return nullptr;
    }
    // Review round 2 (P2, P1): while building, a delta of a held kind -- a BLEND add (`newlyBlend`) or a routed form added to the drawn
    // form -- that may move the union keeps the form and is held whole, unless both halves cover every union: the union is partial during
    // the build, so whether the delta moves it (either way: a shrink changes the served masks too -- a lobe-free mask keeping only marker
    // bits, exact lobes, a served slot) is known only at the end-of-sync release of the whole held set (releaseHeld), which applies it
    // under a half open for the exact union it leaves.  Review round 3 (V): "may move" is a bit new to the union drawn before the rebuild
    // or a bit of the drawn form the delta removes (round 2 held any difference); equal bits never move the union through the record.
    // `ownDrawn`: an entity's own record drawn before the rebuild -- also whenever its placement would wait for the delta (applyRouteHold:
    // a routed record the routed half does not cover, or a BLEND add the BLEND gate does not), whatever the bits: such a placement held
    // ("drawn late") freed the drawn own record, whose bits then left the union under closed halves (the randomized invariants, both
    // directions).  It keeps drawing that record instead, the delta held whole, as without a rebuild (materialHold on the drawn record:
    // the routed rule, N1).
    // The rebuild-unroute control (setDebugRebuildUnroute: the rebuild's restore without N1's term, the state before R7 final review 2)
    // keeps review round 1's growth-only form, which did not reach the routed liquid edited into a plain blended record it reproduces.
    [[nodiscard]] bool buildHoldsWhole(const GPUMaterial& drawn, const GPUMaterial& in, bool newlyBlend, bool ownDrawn) const {
        if (!building_ || buildGrowthCovered() || !(newlyBlend || routeFormAdded(drawn, in))) return false;
        if (debugRebuildUnroute_) return growsBuildUnion(in);
        // Review round 3 (V): a growth of the union drawn before the rebuild, or a bit the drawn form had and the delta removes -- whether
        // another record keeps it is known only at the end of the build.  A bit the delta adds that the drawn union has stays in the union
        // after the build (the record carries it): it cannot move the union, so ticket 22's strip applies (P1: a new index's lobe new to
        // the union grows it; P2: a lobe removed).
        if (growsBuildUnion(in) || removedBits(drawn, in)) return true;
        // (while building the covers below decide on the record's own bits: the union argument is not read)
        return ownDrawn && routed(in) && (!(routeCovered(in, 0u) || drawnCovered(in, 0u)) || (newlyBlend && !blendCovered(0u, &in)));
    }
    [[nodiscard]] bool blendCovered(u32 unionAfter, const GPUMaterial* rec = nullptr) const {
        if (!blendGateOpen_) return false;
        if (building_) return rec == nullptr || blendUnion_ == ~0u || !growsBuildUnion(*rec) || buildGrowthCovered(); // review round 1
        if (!movesUnion(unionAfter)) return blendUnion_ == ~0u || unionAfter == blendUnion_;
        return blendUnion_ == ~0u && (rtInstances_ == 0u || routedCoversEvery());
    }
    // R7 residual review 2: routed record `in`, whose delta leaves the union `unionAfter`, adds no form to what is drawn: a routed instance
    // is drawn (the list bits are routed already), a routed volume boundary too for a volume, and the union does not move -- whatever the
    // routed half's state (it may wait for forms this record never uses).  A rebuild compares with what was drawn before it.
    [[nodiscard]] bool drawnCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (debugIgnoreDrawn_) return false;
        if (building_)
            return buildSnap_.valid && buildSnap_.routed && (!routedVolume(in) || buildSnap_.volume) &&
                   (pipelineFeatures(in) & ~buildSnap_.pipelineUnion) == 0u;
        return rtInstances_ > 0u && (!routedVolume(in) || rvInstances_ > 0u) && unionAfter == unionOf(unionCounts());
    }
    // R7 residual review 2: a BLEND bit applied before a run-time rebuild is not a new one (the rebuild re-applies every record from a
    // stripped base): the BLEND gate never re-holds what was drawn blended.
    [[nodiscard]] bool blendedBeforeBuild(u32 idx) const {
        if (!building_ || !buildSnap_.valid || debugIgnoreDrawn_) return false;
        if (idx < libRegion_) return idx < buildSnap_.libBlend.size() && buildSnap_.libBlend[idx] != 0;
        return buildEntity_ != NONE && entBlendedBefore(buildEntity_);
    }
    [[nodiscard]] bool routeCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (!routedGateOpen_ || (routedVolume(in) && !routedDepthCopy_)) return false;
        if (building_) return routedUnion_ == ~0u || ((pipelineFeatures(in) & ~routedUnion_) == 0u && (!growsBuildUnion(in) || buildGrowthCovered()));
        // F16.46 (WP UNION): a delta that moves the union on its own only under every-union covers (blendCovered).
        if (!movesUnion(unionAfter)) return routedUnion_ == ~0u || unionAfter == routedUnion_;
        return routedUnion_ == ~0u && (blendCount_ == 0u || blendCoversEvery());
    }
    // Review round 3 (V): the pipeline bits (features and the texture-transform marker) record `from` has and `to` lacks.
    [[nodiscard]] static bool removedBits(const GPUMaterial& from, const GPUMaterial& to) {
        return (pipelineFeatures(from) & ~pipelineFeatures(to)) != 0u;
    }
    // Review round 3 (L1): `in` without MATERIAL_FLAG_BLEND when the bit never arrives (`scratch` holds the copy), else `in`.
    [[nodiscard]] const GPUMaterial& neverBlend(const GPUMaterial& in, GPUMaterial& scratch) const {
        if (!blendNever_ || (in.flags & MATERIAL_FLAG_BLEND) == 0u) return in;
        scratch = in;
        scratch.flags &= ~MATERIAL_FLAG_BLEND;
        return scratch;
    }
    // A held record's desired form: the applied record with the held ROUTE_FORM_BITS.
    [[nodiscard]] GPUMaterial desiredRecord(u32 idx) const {
        if (const auto it = heldData_.find(idx); it != heldData_.end()) return it->second.record; // R7 residual review 6: held whole
        GPUMaterial g = materials_[idx];
        g.flags = (g.flags & ~ROUTE_FORM_BITS) | heldBits_[idx];
        return g;
    }

    // The hold decision of an edit of material `idx` to `in` (setMaterial's rule, below).
    struct MaterialHold {
        bool hold = false, routeHold = false, keepForm = false;
    };
    [[nodiscard]] MaterialHold materialHold(u32 idx, const GPUMaterial& desired) const {
        // Review round 3 (L1): with BLEND never arriving the decision is the one of the record without the bit (setMaterial applies that
        // record): no BLEND add, so neither the BLEND gate nor any rule keyed by one (the union and bit rules below, the build's) holds it.
        GPUMaterial stripped;
        const GPUMaterial& in = neverBlend(desired, stripped);
        const GPUMaterial& cur = materials_[idx];
        const bool newlyBlend = (in.flags & MATERIAL_FLAG_BLEND) && !(cur.flags & MATERIAL_FLAG_BLEND) && !blendedBeforeBuild(idx);
        const bool added      = routeFormAdded(cur, in);
        MaterialHold h;
        if (releasing_) return h; // R7 residual review 4: the release of the whole held set (the set was found covered as one)
        const u32 after = unionReplacing(cur, in);
        h.routeHold = materialUses_[idx] > 0u && added && !routeCovered(in, after) && !drawnCovered(in, after);
        h.hold      = newlyBlend && (!blendCovered(after, &in) || h.routeHold);
        // R7 residual review N1: a held BLEND add also keeps the whole form when the drawn record is routed.  Stripping BLEND alone can
        // un-route it (a liquid edited into blended glass loses its scene thickness: TRANSMISSION | VOLUME would reach the visibility
        // buffer, the routed counts drop), although the edit adds no routed form (routeFormAdded: both routed, the same bits).
        h.keepForm  = h.routeHold || (h.hold && (added || (routed(cur) && !debugUnrouteHeld_)));
        // F16.46 (WP UNION): a held BLEND add whose other bits move the pipeline union (a new lobe or transform bit no other material has)
        // keeps the whole form too: stripping BLEND alone would apply those bits now, moving the union nothing found final under the
        // union-keyed owners (the release applies the whole record once both halves cover the union it leaves).  While building (the
        // union is partial and the applied record is the stripped base) the rule below decides instead; never on a fresh own slot at run
        // time (its applied record is the placeholder: such a placement is held by applyRouteHold instead).
        // Review round 2 (the second 100k soak): also when the strip REMOVES a pipeline bit of the applied record, whether or not the union
        // moves at the moment of the edit: another record holding that bit may leave later in the sync (an own slot applied by the held
        // re-apply, then freed by its entity's hide, seed 109135), and the bit left the union under closed halves.  Review round 3 (V):
        // only a removal -- a bit the strip adds that the union already has cannot move it later, the stripped record keeping it (ticket
        // 22's strip-only rule stays as wide as is safe; removedBits).
        if (h.hold && !h.keepForm && !building_ && !freshOwn_ && (after != unionOf(unionCounts()) || removedBits(cur, in)))
            h.keepForm = true;
        // F16.46 (WP UNION) review round 1, finding 2: while building, a delta of a held kind (a BLEND add, or a routed form added to the
        // drawn record) keeps the form drawn before (restoreDrawn) and stays held whole, as without a rebuild, unless both halves cover
        // every union: stripping BLEND alone applied the new lobe bits with the BLEND gate closed, and a route-held record applied whole
        // moved the union with both halves closed (its placements held).  A fresh own slot only when its entity's own record was drawn
        // (else applyRouteHold holds the placement).
        // Review round 2 (buildHoldsWhole): whenever its pipeline bits differ from the drawn form, not only when they grow the union
        // drawn before (P2: a held BLEND add that removes the last lobe applied as a shrink to a lobe-free marker mask, which no last
        // final superset serves), and a library material the rebuild adds against its stripped base (P1: blended or routed with a lobe
        // new to the union, its lobe bits applied with the BLEND part held).
        if (building_ && !h.keepForm) {
            if (const GPUMaterial* drawn = buildDrawnForm(idx); drawn != nullptr && buildHoldsWhole(*drawn, in, newlyBlend, idx >= libRegion_)) {
                h.keepForm = true;
                if (newlyBlend) h.hold = true;
                else h.routeHold = true;
            }
        }
        // F16.46 (WP UNION): a held route edit re-applied unchanged whose hold ended only because its material lost its last use (review
        // N2: an unused record never waits for the routed half) still waits when its apply moves the union under drawn forms whose half
        // does not cover every union: it applies with the whole held set (releaseHeld), whose union those halves cover.  Otherwise the
        // unused record's apply moved the union in a sync where another delta was covered for the union before it (the remaining former
        // KNOWN-OPEN class of the randomized invariants).
        // Review round 2: any routed form added to an unused record (not only a re-applied held one) that moves the union, in either
        // direction -- the union-keyed owners count every record, used or not (the randomized invariants, both directions: an unused
        // routed library material edited to other lobes shrank the union under closed halves).  Never a fresh own slot (its applied
        // record is the placeholder; applyRouteHold decides its placement).
        // Review round 3 (V): the bit condition is a removal, as for the run-time BLEND rule above (an added bit the union has stays in it).
        if (added && materialUses_[idx] == 0u && !h.hold && !building_ && !freshOwn_ && (after != unionOf(unionCounts()) || removedBits(cur, in)) &&
            !((blendCount_ == 0u || blendCoversEvery()) && (rtInstances_ == 0u || routedCoversEvery()) && someHalfCovers(after))) {
            h.routeHold = true;
            h.keepForm  = true;
        }
        return h;
    }
    // The content the mirror holds for material `idx` (its extension group and transform block): what a hold that becomes whole at a
    // re-apply keeps (R7 residual review N1: setMaterial without data -- the record was applied with that content, BLEND stripped).
    [[nodiscard]] HeldData mirrorContent(u32 idx) const {
        HeldData d;
        if (matGroup_[idx] != NONE) {
            d.hasExt = true;
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) d.ext[k] = ext_[matGroup_[idx] + k];
        }
        if (matTt_[idx] != NONE) {
            d.hasTt = true;
            for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) d.tt[k] = ext_[matTt_[idx] + k];
        }
        return d;
    }

    // `data`: the extension and transform content of `in` (applyRecord); kept in heldData_ while the edit is held whole.
    void setMaterial(u32 idx, const GPUMaterial& desired, const HeldData* data = nullptr) {
        // Review round 3 (L1): BLEND never arrives -- the record applies without the bit, which is remembered as stripped (not held: no
        // gate will open for it), so the rest of the edit applies now (ticket 06's contract: BLEND stripped for the run).
        const bool strip = blendNever_ && (desired.flags & MATERIAL_FLAG_BLEND) != 0u;
        if (strip != (stripBlend_[idx] != 0)) {
            stripBlend_[idx] = strip ? u8{1} : u8{0};
            stripCount_ = strip ? stripCount_ + 1u : stripCount_ - 1u;
        }
        GPUMaterial stripped;
        const GPUMaterial& in = neverBlend(desired, stripped);
        GPUMaterial& cur = materials_[idx];
        // BLEND gate (directive R7, driven by ticket 22): while it is closed an edit that would newly set bit 4 is held: the record
        // is stored (and uploaded) without the bit and remembered in heldBlend_.  An edit that removes the bit, or any edit of a
        // material that already has it applied, is never held.  The held state is settled BEFORE the no-change return, so an edit
        // back to opaque clears it and a held edit re-applied every sync stays a no-op.
        // F16 R7 (third closing review, item 4; residual review: generalised): an edit of a used material that would add a routed form
        // the routed half does not cover (transmission, a scene thickness or a volume added, a new BLEND bit on a transmissive record,
        // new pipeline bits on a routed one) is held too: the record keeps its previous ROUTE_FORM_BITS (BLEND, SCENE_THICKNESS, the
        // feature bits), so its instances keep their previous route and the feature union does not move; a held BLEND add stays in
        // heldBlend_, any other routed hold is heldRoute_.  An un-routing edit never adds a routed form: never held.
        // R7 residual review 1: whichever half holds it, an edit that adds a routed form keeps ALL its previous ROUTE_FORM_BITS (keepForm):
        // a newly blended record the BLEND gate holds while the routed half covers it would otherwise apply its other routed-form bits
        // (TRANSMISSION, a new lobe bit) without BLEND -- an unrouted record in the visibility buffer under a union nothing found final.
        // So no part of a held edit moves the feature union or the route; a BLEND add that adds no routed form and changes no pipeline
        // bit still strips BLEND only (F16.46 review round 2: one whose pipeline bits differ keeps the form, materialHold).
        // R7 residual review 6: and such an edit is held whole (heldData_): the old record with the new extension data would draw the
        // old lobes with the new (or default) parameters.
        const MaterialHold mh = materialHold(idx, in);
        const bool routeHold  = mh.routeHold;
        const bool hold       = mh.hold;
        const bool keepRoute  = routeHold && !hold;
        const bool keepForm   = mh.keepForm;
        if (routeHold && heldBlend_[idx] == 0 && heldRoute_[idx] == 0 && !heldBeforeBuild(idx)) ++routeHoldEdits_; // (a rebuild's re-hold: once)
        if (hold != (heldBlend_[idx] != 0)) {
            heldBlend_[idx] = hold ? u8{1} : u8{0};
            heldCount_ = hold ? heldCount_ + 1u : heldCount_ - 1u;
        }
        if (keepRoute != (heldRoute_[idx] != 0)) {
            heldRoute_[idx] = keepRoute ? u8{1} : u8{0};
            heldRouteCount_ = keepRoute ? heldRouteCount_ + 1u : heldRouteCount_ - 1u;
        }
        heldBits_[idx] = hold || keepRoute ? (in.flags & ROUTE_FORM_BITS) : 0u;
        if (keepForm) { // the applied record (and its extension content) stays as it is
            const auto [it, fresh] = heldData_.try_emplace(idx);
            HeldData& h = it->second;
            if (data) h = *data;
            else if (fresh) h = mirrorContent(idx); // R7 residual review N1: the desired content is the applied one
            h.record = in;
            // R7 final review, item 1: except the cull class -- a hold never holds DOUBLE_SIDED (no route form, no pipeline bit).  An
            // instance's bucket takes its cull class from the applied record of the material it is drawn with (decide(); review item 5
            // for a held placement: its previous material), so the applied record always carries the desired flag: a library flip
            // reaches here only inside the rebuild it forces (decide() runs after the library), an own slot's bucket follows its
            // MaterialComponent.  The release then changes no cull class.
            if ((cur.flags ^ in.flags) & MATERIAL_FLAG_DOUBLE_SIDED) {
                cur.flags ^= MATERIAL_FLAG_DOUBLE_SIDED;
                markMat(idx);
            }
            return;
        }
        heldData_.erase(idx);
        GPUMaterial gm = in;
        if (hold) gm.flags &= ~MATERIAL_FLAG_BLEND;
        if (sameBytes(cur, gm)) return;
        if ((cur.flags ^ gm.flags) & MATERIAL_FLAG_BLEND) {
            if (gm.flags & MATERIAL_FLAG_BLEND) { ++blendCount_; blendedInstances_ += materialUses_[idx]; }
            else                                { --blendCount_; blendedInstances_ -= materialUses_[idx]; }
        }
        if (transparentCandidate(cur) != transparentCandidate(gm)) { // F16 closure (OIT5): the applied record
            if (transparentCandidate(gm)) tcInstances_ += materialUses_[idx];
            else                                       tcInstances_ -= materialUses_[idx];
        }
        if (routed(cur) != routed(gm) && materialUses_[idx] > 0u) { // F16 (ticket 24): the routed count follows the applied record
            if (routed(gm)) { rtInstances_ += materialUses_[idx]; ++rtMaterials_; }
            else            { rtInstances_ -= materialUses_[idx]; --rtMaterials_; }
        }
        if (routedVolume(cur) != routedVolume(gm) && materialUses_[idx] > 0u) { // F16 (ticket 27b): the routed volume count follows the applied record
            if (routedVolume(gm)) rvInstances_ += materialUses_[idx];
            else                  rvInstances_ -= materialUses_[idx];
        }
        if (routedLiquid(cur) != routedLiquid(gm) && materialUses_[idx] > 0u) { // F16 (ticket 28): the liquid count follows the applied record
            if (routedLiquid(gm)) lqInstances_ += materialUses_[idx];
            else                  lqInstances_ -= materialUses_[idx];
        }
        if (isEmissive(cur)) --emissiveCount_;
        if (isEmissive(gm)) ++emissiveCount_;
        countFeatures(cur, -1);
        countFeatures(gm, +1);
        constexpr u32 ttAny = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;
        if (cur.flags & ttAny) --ttCount_;
        if (gm.flags & ttAny) ++ttCount_;
        cur = gm;
        markMat(idx);
    }

    /// Install material `idx` from its base record and optional extension data:
    /// feature bits from the description, the extension group allocated when the
    /// material first becomes extended (kept afterwards: toggling a feature
    /// rewrites records, never the group), records packed and diffed.
    void applyMaterial(u32 idx, GPUMaterial gm, const MaterialDescription* desc) {
        // Record 3 keeps the layers' blendable features apart from the stack's own.
        const u32 layerUnion = desc && desc->layers ? layerFeatureUnion(*desc->layers, scene_->materialDescriptions()) : 0u;
        const u32 mask = storedFeatureMask(desc, scene_->materialDescriptions());
        if (desc && desc->layers) { // what a stack loses is reported once (never silently)
            if (featureActive(*desc, MaterialFeature::Layers) && !(mask & MATERIAL_FEATURE_LAYERS) &&
                warnedLayers_.emplace((u64(idx) << 32) | MATERIAL_FEATURE_LAYERS, 1).second)
                LOG_WARN("SceneStore: material %u: a layer index is outside the material library; the stack is not applied", idx);
            u32 dropped = 0;
            for (size_t k = 0; k < desc->layers->layers.size() && k < MATERIAL_LAYER_MAX; ++k) {
                const u32 index = desc->layers->layers[k].materialIndex;
                if (index < scene_->materialDescriptions().size()) dropped |= layerUnblendableMask(scene_->materialDescriptions()[index]);
            }
            if (dropped != 0 && warnedLayers_.emplace((u64(idx) << 32) | dropped, 1).second)
                LOG_WARN("SceneStore: layer stack material %u: layer blocks 0x%x (transmission, volume or volumetric subsurface) cannot blend in parameter space and are not applied", idx, dropped);
        }
        u32 group = matGroup_[idx];
        if (group == NONE && mask != 0) {
            group = allocGroup();
            matGroup_[idx] = group;
        }
        HeldData data; // R7 residual review 6: written by applyRecord unless the edit is held whole
        if (group != NONE) {
            data.ext    = packMaterialExtensions(desc ? *desc : MaterialDescription{}, layerUnion);
            data.hasExt = true;
        }
        // F15.1 (ticket 22): the transform block of a PerSlot material (allocated on first need, kept, zeroed when the transforms go).
        const bool tt = desc && ttNeeded(idx, *desc);
        u32 block = matTt_[idx];
        if (tt && block == NONE) {
            block = allocTtBlock();
            matTt_[idx] = block;
        }
        if (block != NONE) {
            data.tt    = tt ? packTextureTransforms(*desc, true, ttDebugBits_) : TextureTransformBlock{};
            data.hasTt = true;
        }
        gm.flags = (gm.flags & ~(MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT)) | (mask << MATERIAL_FEATURE_SHIFT);
        if (desc && sceneDepthThickness(*desc)) gm.flags |= MATERIAL_FLAG_SCENE_THICKNESS; // F16 (ticket 28): a liquid (VolumeBlock::thicknessSource)
        gm.flags = (gm.flags & ~(MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) | ttBits(idx, desc);
        gm.textureTransformIndex = tt ? block : 0u;
        gm.extensionIndex = group == NONE ? MATERIAL_EXTENSION_INVALID : group;
        // R7 final review, item 2: a rebuild that restores an extended drawn record for a desired record without features keeps the
        // material's group (as without a rebuild: a group is kept once allocated); the desired record names it with its packed content.
        if (group == NONE && restoresDrawn(idx, gm)) {
            if (const DrawnRecord* s = drawnRecord(idx); s && s->record.extensionIndex != MATERIAL_EXTENSION_INVALID) {
                group          = allocGroup();
                matGroup_[idx] = group;
                data.ext       = packMaterialExtensions(desc ? *desc : MaterialDescription{}, layerUnion);
                data.hasExt    = true;
                gm.extensionIndex = group;
            }
        }
        applyRecord(idx, gm, data);
    }

    // R7 residual review 6: material `idx` to record `gm` with its extension / transform content: written now, or kept in heldData_ while
    // the edit is held whole (setMaterial's keepForm).
    void applyRecord(u32 idx, const GPUMaterial& gm, const HeldData& data) {
        const HeldData* use = &data;
        HeldData patched;
        if (restoreDrawn(idx, gm) && matTt_[idx] != NONE && !data.hasTt) { // the drawn record's block stays; the desired record needs none
            patched       = data;
            patched.hasTt = true;
            patched.tt    = TextureTransformBlock{}; // zeroed when the transforms go (applyMaterial's rule)
            use           = &patched;
        }
        if (!materialHold(idx, gm).keepForm) {
            if (use->hasExt)
                for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) setExt(matGroup_[idx] + k, use->ext[k]);
            if (use->hasTt)
                for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) setExt(matTt_[idx] + k, use->tt[k]);
        }
        setMaterial(idx, gm, use);
    }

    // R7 residual review (second re-review, LOW): a run-time rebuild starts every library record from a stripped base (no features, no
    // group, no transform block).  When the rebuild holds library material `idx`'s edit `gm` whole (keepForm against that base), the
    // record drawn before the rebuild is applied first, with its extension and transform content (re-pointed to the material's group and
    // block): the held material keeps its appearance and the union its bits, as without a rebuild.  The decision is then taken again
    // against that record (applyRecord).  Only a first build has nothing drawn (G3).  An entity's own slot (final review, item 2) only
    // when its placement is placed: a desired routed own record that is not covered holds the placement instead (applyRouteHold).
    // R7 final review (items 1 and 2): the restore is decided against the record drawn before the rebuild (the decision without a
    // rebuild): the edit is held whole against the stripped base (keepForm), or held and the drawn record routed (N1's term: the base is
    // never routed, so keepForm alone loses it -- a routed liquid edited into a plain blended material would apply minus BLEND, unrouted).
    // Entity own slots too (the same entity: entGen), in their fresh slot.  The held record then takes the DESIRED double-sided flag
    // (final review, item 1: setMaterial's keepForm rule, a hold never holds the cull class), so the buckets decide() builds from the
    // applied record stay right at the release.
    [[nodiscard]] DrawnRecord drawnOf(u32 idx) const {
        DrawnRecord d;
        d.record = materials_[idx];
        if (d.record.extensionIndex != MATERIAL_EXTENSION_INVALID)
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) d.ext[k] = ext_[d.record.extensionIndex + k];
        if (d.record.flags & (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM))
            for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) d.tt[k] = ext_[d.record.textureTransformIndex + k];
        return d;
    }
    [[nodiscard]] const DrawnRecord* drawnRecord(u32 idx) const {
        if (!building_ || !buildSnap_.valid) return nullptr;
        if (idx < libRegion_) return idx < buildSnap_.libDrawn.size() ? &buildSnap_.libDrawn[idx] : nullptr;
        const u32 e = buildEntity_;
        if (e == NONE || e >= buildSnap_.entDrawn.size() || e >= ent_.size() || ent_[e].matSlot == NONE || libRegion_ + ent_[e].matSlot != idx)
            return nullptr;
        if (buildSnap_.entGen[e] == 0u || buildSnap_.entGen[e] != ecs_->incarnation(e)) return nullptr; // not drawn, or another entity
        return &buildSnap_.entDrawn[e];
    }
    [[nodiscard]] bool restoresDrawn(u32 idx, const GPUMaterial& gm) const {
        const DrawnRecord* s = drawnRecord(idx);
        if (s == nullptr) return false;
        const MaterialHold h = materialHold(idx, gm);
        return h.keepForm || (h.hold && routed(s->record) && !debugUnrouteHeld_ && !debugRebuildUnroute_);
    }
    bool restoreDrawn(u32 idx, const GPUMaterial& gm) {
        if (!restoresDrawn(idx, gm)) return false;
        const DrawnRecord& s = *drawnRecord(idx);
        const bool ext = s.record.extensionIndex != MATERIAL_EXTENSION_INVALID;
        const bool tt  = (s.record.flags & (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) != 0u;
        if (ext && matGroup_[idx] == NONE) return false; // (applyMaterial keeps a group for a restored extended record)
        GPUMaterial rec = s.record;
        if (ext) {
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) setExt(matGroup_[idx] + k, s.ext[k]);
            rec.extensionIndex = matGroup_[idx];
        }
        if (tt) {
            if (matTt_[idx] == NONE) matTt_[idx] = allocTtBlock();
            for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) setExt(matTt_[idx] + k, s.tt[k]);
            rec.textureTransformIndex = matTt_[idx];
        } else {
            rec.textureTransformIndex = 0u;
        }
        const bool wasReleasing = releasing_;
        releasing_ = true; // applied as drawn: no hold decision
        setMaterial(idx, rec);
        releasing_ = wasReleasing;
        return true;
    }

    /// Library material `i` from the scene (base record + description, if any).
    void applyLibraryMaterial(u32 i) {
        const auto& lib = scene_->materials();
        const auto& desc = scene_->materialDescriptions();
        if (lib.empty()) {
            applyMaterial(0, toGPUMaterial(MaterialComponent{}), nullptr);
            return;
        }
        applyMaterial(i, lib[i], i < desc.size() ? &desc[i] : nullptr);
    }

    u32 allocMaterial() {
        if (!matFree_.empty()) {
            const u32 m = matFree_.back();
            matFree_.pop_back();
            return m;
        }
        if (matHigh_ == matCap_) growMaterials(std::max<u32>(64u, matCap_ + matCap_ / 2));
        return matHigh_++;
    }

    void freeMaterial(u32 e) {
        Ent& en = ent_[e];
        if (en.matSlot == NONE) return;
        const u32 idx = libRegion_ + en.matSlot;
        if (matGroup_[idx] != NONE) { // the group goes back to the pool, zeroed (verify checks it)
            const u32 g = matGroup_[idx];
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) setExt(g + k, GPUMaterialExtRecord{});
            extFree_.push_back(g / MATERIAL_EXT_RECORDS);
            matGroup_[idx] = NONE;
        }
        if (matTt_[idx] != NONE) {
            const u32 g = matTt_[idx];
            for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) setExt(g + k, GPUMaterialExtRecord{});
            ttFree_.push_back(g / MATERIAL_EXT_RECORDS);
            matTt_[idx] = NONE;
        }
        setMaterial(idx, GPUMaterial{});
        matFree_.push_back(en.matSlot);
        en.matSlot = NONE;
    }

    // --- hierarchy links (entity space) ---------------------------------------------
    void link(u32 e, u32 p) {
        Ent& en = ent_[e];
        Ent& pe = ent_[p];
        en.parent = p;
        en.prevSib = NONE;
        en.nextSib = pe.firstChild;
        if (pe.firstChild != NONE) ent_[pe.firstChild].prevSib = e;
        pe.firstChild = e;
    }

    void unlink(u32 e) {
        Ent& en = ent_[e];
        if (en.parent == NONE) return;
        if (en.prevSib != NONE) ent_[en.prevSib].nextSib = en.nextSib;
        else ent_[en.parent].firstChild = en.nextSib;
        if (en.nextSib != NONE) ent_[en.nextSib].prevSib = en.prevSib;
        en.parent = en.prevSib = en.nextSib = NONE;
    }

    void syncLink(u32 e) {
        const HierarchyComponent* h = hier_->tryGet(e);
        const u32 wp = h && h->parent.id() != e && ecs_->alive(h->parent) ? h->parent.id() : NONE;
        if (wp == ent_[e].parent) return;
        if (wp != NONE) ensureEnt(wp);
        if (ent_[e].parent != NONE) {
            const u32 old = ent_[e].parent;
            if (ent_[e].slot != NONE) adjustLive(old, -1);
            unlink(e);
        }
        if (wp != NONE) {
            link(e, wp);
            if (ent_[e].slot != NONE) adjustLive(wp, +1);
        }
    }

    // --- motion lists ---------------------------------------------------------------
    void removeMotionEntry(u32 e) {
        Ent& en = ent_[e];
        if (en.motionPos == NONE) return;
        const u32 pos = en.motionPos;
        const u32 lastSlot = motionSlots_.back();
        if (pos + 1 != motionSlots_.size()) {
            motionSlots_[pos] = lastSlot;
            ent_[slotEntity_[lastSlot]].motionPos = pos;
        }
        motionSlots_.pop_back();
        en.motionPos = NONE;
        structure_ = true;
    }

    void updateMotionParent(u32 e) {
        Ent& en = ent_[e];
        const bool want = en.slot != NONE && en.d.motion && en.liveChildren > 0;
        if (want && en.motionParentPos == NONE) {
            en.motionParentPos = static_cast<u32>(motionParents_.size());
            motionParents_.push_back(e);
            motionParentsDirty_ = true;
        } else if (!want && en.motionParentPos != NONE) {
            const u32 pos = en.motionParentPos;
            const u32 last = motionParents_.back();
            motionParents_[pos] = last;
            ent_[last].motionParentPos = pos;
            motionParents_.pop_back();
            motionParentsDirty_ = true;
            en.motionParentPos = NONE; // (if last == e this reset comes after the fix-up)
        }
    }

    void syncLists(u32 e) {
        Ent& en = ent_[e];
        const bool wantMotion = en.slot != NONE && en.d.motion;
        if (wantMotion && en.motionPos == NONE) {
            en.motionPos = static_cast<u32>(motionSlots_.size());
            motionSlots_.push_back(en.slot);
            structure_ = true;
        } else if (!wantMotion) {
            removeMotionEntry(e);
        }
        updateMotionParent(e);
    }

    void adjustLive(u32 p, int delta) {
        ent_[p].liveChildren = static_cast<u32>(static_cast<int>(ent_[p].liveChildren) + delta);
        updateMotionParent(p);
    }

    // --- decision ---------------------------------------------------------------------
    // Counts a refusal; true for the first one, the only one that is logged.
    [[nodiscard]] bool firstRefusal() { return refusals_++ == 0; }

    [[nodiscard]] Decision decide(u32 e) {
        Decision d;
        constexpr const char* kLater = "further refusals are only counted";
        const MeshInstanceComponent* mi = mi_->tryGet(e);
        const TransformComponent*    xf = xf_->tryGet(e);
        if (!mi || !xf || !mi->isVisible()) return d;
        if (mi->meshHandle >= meshCount_) {
            if (firstRefusal())
                LOG_WARN("SceneStore: entity %u uses mesh %u but the scene has %u: not drawn (%s)", e, mi->meshHandle, meshCount_, kLater);
            return d;
        }

        const HierarchyComponent* h = hier_->tryGet(e);
        bool neg = false;
        u32  depth = 0;
        if (h) {
            const u32 p = ent_[e].parent; // what syncLink accepted
            if (p == NONE) {
                LOG_WARN("SceneStore: entity %u has an invalid hierarchy parent %u, skipped", e, h->parent.id());
                return d;
            }
            const Ent& pe = ent_[p];
            if (!pe.d.want) {
                if (!mi_->has(p)) {
                    LOG_WARN("SceneStore: parent %u of entity %u is not an instance, skipped", p, e);
                } else if (!mi_->tryGet(p)->isVisible() && firstRefusal()) {
                    // The component, not pe.d: an incremental sync may reach a child before its parent is decided.
                    LOG_WARN("SceneStore: entity %u has an invisible parent %u: not drawn (%s)", e, p, kLater);
                }
                return d;
            }
            depth = pe.d.depth + 1u;
            if (depth >= SCENE_MAX_LEVELS) {
                LOG_ERROR("SceneStore: entity %u at hierarchy depth %u exceeds the maximum %u, skipped",
                          e, depth, SCENE_MAX_LEVELS - 1);
                return d;
            }
            neg = pe.d.neg != negDet(xf->worldMatrix); // worldMatrix holds the local matrix of a child
        } else {
            neg = negDet(xf->worldMatrix);
        }

        bool doubleSided;
        if (const MaterialComponent* mc = mat_->tryGet(e)) {
            doubleSided = mc->doubleSided;
        } else {
            const u32 idx = mi->materialIndex < libRegion_ ? mi->materialIndex : 0u;
            doubleSided = (materials_[idx].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
            if (mi->materialIndex != ~0u && mi->materialIndex >= libRegion_ && firstRefusal())
                LOG_WARN("SceneStore: entity %u uses library material %u but the library has %u: material 0 is drawn (%s)", e,
                         mi->materialIndex, libRegion_, kLater);
        }
        if (h && mot_->has(e) && firstRefusal())
            LOG_WARN("SceneStore: entity %u has a hierarchy parent: its MotionComponent is ignored (%s)", e, kLater);

        d.want   = true;
        d.neg    = neg;
        d.depth  = static_cast<u8>(depth);
        d.motion = !h && mot_->has(e);
        const CullClass cls = doubleSided ? CullClass::None : (neg ? CullClass::BackMirrored : CullClass::Back);
        d.key = makeKey(cls, mi->meshHandle);
        return d;
    }

    void decideRec(u32 e) {
        if (ent_[e].decStamp == buildStamp_) return;
        ent_[e].decStamp = buildStamp_;
        const u32 p = ent_[e].parent;
        if (p != NONE && mi_->has(p)) decideRec(p);
        Decision d = decide(e);
        applyRouteHold(e, d, NONE); // F16 R7 residual: a build places nothing the routed half does not cover (a load opens it: Engine)
        ent_[e].d = d;
    }

    // --- buckets ------------------------------------------------------------------------
    [[nodiscard]] static u64 keyOf(const SceneBucket& b) { return makeKey(b.cull, b.mesh); }

    u32 createBucket(u64 key, u32 capacity) {
        SceneBucket b;
        b.mesh      = static_cast<u32>(key & 0xFFFFFFFFu);
        b.cull      = static_cast<CullClass>(key >> 32);
        b.capacity  = capacity;
        b.firstSlot = slotEnd();
        growSlots(b.firstSlot + capacity);
        const auto it = std::lower_bound(buckets_.begin(), buckets_.end(), key,
                                         [](const SceneBucket& x, u64 k) { return keyOf(x) < k; });
        const u32 pos = static_cast<u32>(it - buckets_.begin());
        const u32 id  = static_cast<u32>(idPos_.size());
        buckets_.insert(it, b);
        posIds_.insert(posIds_.begin() + pos, id);
        idPos_.push_back(pos);
        holes_.emplace_back();
        for (u32 p = pos; p < posIds_.size(); ++p) idPos_[posIds_[p]] = p;
        keyToId_[key] = id;
        bucketsDirty_ = true;
        structure_    = true;
        return id;
    }

    // An entity's slot changed (swap-and-pop or relocation); the mirror
    // content is already in place.
    void afterMoved(u32 e, u32 newSlot) {
        Ent& en = ent_[e];
        en.slot = newSlot;
        if (en.motionParentPos != NONE) motionParentsDirty_ = true;
        if (en.motionPos != NONE) {
            motionSlots_[en.motionPos] = newSlot;
            structure_ = true;
        }
        if (en.d.depth > 0 || en.liveChildren > 0) csrDirty_ = true;
        if (en.d.depth > 0) markDirtyParent(en.parent); // its matrix is a placeholder in the new slot
        if (en.firstChild != NONE) enqueueChildren(e);  // their parentSlot changes
    }

    void relocate(u32 pos) {
        SceneBucket& b0 = buckets_[pos];
        // Only a full bucket without holes relocates: used == count here.
        const u32 oldFirst = b0.firstSlot, count = b0.used, newCap = std::max(b0.capacity * 2, MIN_BUCKET);
        const u32 newFirst = slotEnd();
        growSlots(newFirst + newCap); // may reallocate nothing referenced below (b0 is in buckets_)
        SceneBucket& b = buckets_[pos];
        for (u32 i = 0; i < count; ++i) {
            const u32 from = oldFirst + i, to = newFirst + i;
            instances_[to]  = instances_[from];
            nodes_[to]      = nodes_[from];
            motions_[to]    = motions_[from];
            slotEntity_[to] = slotEntity_[from];
            instances_[from] = GPUInstance{};
            nodes_[from]     = GPUTransformNode{};
            motions_[from]   = GPUMotion{};
            slotEntity_[from] = NONE;
        }
        b.firstSlot = newFirst;
        b.capacity  = newCap;
        for (u32 i = 0; i < count; ++i) afterMoved(slotEntity_[newFirst + i], newFirst + i);
        bucketsDirty_ = true;
        structure_    = true;
        LOG_DEBUG("SceneStore: bucket (mesh %u, class %u) relocated to slot %u, capacity %u",
                  b.mesh, static_cast<u32>(b.cull), newFirst, newCap);
    }

    void addToBucket(u32 e) {
        const u64 key = ent_[e].d.key;
        auto it = keyToId_.find(key);
        const u32 id = it != keyToId_.end() ? it->second : createBucket(key, MIN_BUCKET);
        u32 pos = idPos_[id];
        std::vector<u32>& holes = holes_[id];
        u32 slot;
        if (!holes.empty()) {
            slot = holes.back();
            holes.pop_back();
            ++buckets_[pos].count;
        } else {
            if (buckets_[pos].used == buckets_[pos].capacity) {
                relocate(pos);
                pos = idPos_[id];
            }
            SceneBucket& b = buckets_[pos];
            slot = b.firstSlot + b.used++;
            ++b.count;
        }
        slotEntity_[slot] = e;
        Ent& en = ent_[e];
        en.slot   = slot;
        en.bucket = id;
        if (en.d.depth > 0 || en.liveChildren > 0) csrDirty_ = true;
    }

    // Place a decided-wanted, unplaced entity.
    void place(u32 e) {
        addToBucket(e);
        Ent& en = ent_[e];
        ++liveCount_;
        ++depthCount_[en.d.depth];
        if (en.parent != NONE) adjustLive(en.parent, +1);
    }

    // Remove a placed entity from the store (uses its current decision).
    void unplace(u32 e) {
        removeMotionEntry(e);
        {
            Ent& en = ent_[e];
            if (en.motionParentPos != NONE) {
                const u32 pos = en.motionParentPos;
                const u32 last = motionParents_.back();
                motionParents_[pos] = last;
                ent_[last].motionParentPos = pos;
                motionParents_.pop_back();
                motionParentsDirty_ = true;
                en.motionParentPos = NONE;
            }
        }
        // F16 R7 residual: a held placement drawn with its own material slot (its MaterialComponent removed) keeps it until released.
        // R7 final review (found with item 1): so does an entity re-placed in the same reconcile with its MaterialComponent (a new bucket
        // key: a double-sided or mirror flip, another mesh) -- a fresh slot would lose the slot's applied record and held state (a whole
        // hold would keep the fresh slot's empty record).
        if (const Ent& held = ent_[e]; !(held.routeHeld && held.matSlot != NONE && held.heldMat == libRegion_ + held.matSlot) && !keepOwnSlot_)
            freeMaterial(e);
        Ent& en = ent_[e];
        if (en.parent != NONE) adjustLive(en.parent, -1);
        --depthCount_[en.d.depth];
        --liveCount_;
        if (en.d.depth > 0 || en.liveChildren > 0) csrDirty_ = true;

        // No other instance moves: the slot becomes a hole of its bucket
        // (zeroed: never valid, never culled in, degenerate if drawn).
        SceneBucket& b = buckets_[idPos_[en.bucket]];
        const u32 hole = en.slot;
        if (instances_[hole].flags & INSTANCE_FLAG_VALID) removeUse(instances_[hole].materialIndex); // F16 (ticket 06)
        instances_[hole]  = GPUInstance{};
        nodes_[hole]      = GPUTransformNode{};
        motions_[hole]    = GPUMotion{};
        slotEntity_[hole] = NONE;
        markInst(hole);
        markNode(hole);
        markMot(hole);
        if (hole + 1 == b.firstSlot + b.used) {
            --b.used; // the last used slot: no hole to remember
        } else {
            holes_[en.bucket].push_back(hole);
        }
        --b.count;
        en.slot   = NONE;
        en.bucket = NONE;
    }

    // --- records ------------------------------------------------------------------------
    void setInstance(u32 e, const GPUInstance& gi) {
        Ent& en = ent_[e];
        GPUInstance& cur = instances_[en.slot];
        if (sameBytes(cur, gi)) return;
        const bool matrixChanged = std::memcmp(cur.modelMatrix, gi.modelMatrix, sizeof(gi.modelMatrix)) != 0;
        if (cur.flags & INSTANCE_FLAG_VALID) removeUse(cur.materialIndex); // F16 (ticket 06): the slot's use of its material moves
        if (gi.flags & INSTANCE_FLAG_VALID) addUse(gi.materialIndex);
        cur = gi;
        markInst(en.slot);
        if (en.d.depth > 0) markDirtyParent(en.parent);      // placeholder overwrote the GPU world matrix
        else if (matrixChanged && en.liveChildren > 0) markDirtyParent(e); // root world changed
    }

    // Review round 2: own slot `idx` (just allocated) takes the drawn own record `s` of a kept held placement, with its extension and
    // transform content re-pointed to the slot's group and block (restoreDrawn's rule), applied as drawn (no hold decision).
    void restoreKept(u32 idx, const DrawnRecord& s) {
        GPUMaterial rec = s.record;
        if (rec.extensionIndex != MATERIAL_EXTENSION_INVALID) {
            if (matGroup_[idx] == NONE) matGroup_[idx] = allocGroup();
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) setExt(matGroup_[idx] + k, s.ext[k]);
            rec.extensionIndex = matGroup_[idx];
        }
        if (rec.flags & (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) {
            if (matTt_[idx] == NONE) matTt_[idx] = allocTtBlock();
            for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) setExt(matTt_[idx] + k, s.tt[k]);
            rec.textureTransformIndex = matTt_[idx];
        } else {
            rec.textureTransformIndex = 0u;
        }
        const bool wasReleasing = releasing_;
        releasing_ = true; // applied as drawn
        setMaterial(idx, rec);
        releasing_ = wasReleasing;
    }

    void writeRecords(u32 e) {
        Ent& en = ent_[e];
        const MeshInstanceComponent& mi = mi_->get(e);
        const TransformComponent&    xf = xf_->get(e);

        u32 matIdx;
        if (en.keptBuild) { // review round 2: a held placement's kept own slot through a run-time rebuild (applyRouteHold)
            en.keptBuild = false;
            en.matSlot   = allocMaterial();
            en.heldMat   = libRegion_ + en.matSlot;
            restoreKept(en.heldMat, buildSnap_.entDrawn[e]);
        }
        if (en.heldMat != NONE) {
            matIdx = en.heldMat; // F16 R7 residual: a held placement keeps the material it is drawn with (nothing allocated, applied or freed)
        } else if (const MaterialComponent* mc = mat_->tryGet(e)) {
            const bool fresh = en.matSlot == NONE;
            if (fresh) en.matSlot = allocMaterial();
            matIdx = libRegion_ + en.matSlot;
            releasing_   = en.release; // R7 residual review 4: a released placement's own record applies with the whole held set
            buildEntity_ = building_ ? e : NONE; // R7 residual review 2: its BLEND state before a rebuild
            freshOwn_    = fresh; // F16.46 (WP UNION)
            applyMaterial(matIdx, toGPUMaterial(*mc), mc->extension.get()); // (may grow materials_; no Ent reference is invalidated)
            releasing_   = false;
            buildEntity_ = NONE;
            freshOwn_    = false;
        } else {
            freeMaterial(e);
            matIdx = mi.materialIndex < libRegion_ ? mi.materialIndex : 0u;
        }

        GPUInstance gi{};
        if (!en.d.matrixOnGpu()) std::memcpy(gi.modelMatrix, &xf.worldMatrix[0][0], sizeof(gi.modelMatrix));
        else setIdentity(gi.modelMatrix);
        gi.generation = ecs_->incarnation(e);
        gi.meshIndex     = mi.meshHandle;
        gi.materialIndex = matIdx;
        gi.flags         = mi.flags | (en.d.neg ? INSTANCE_FLAG_MIRRORED : 0u) | INSTANCE_FLAG_VALID;
        setInstance(e, gi);

        GPUTransformNode nn{};
        if (en.d.depth > 0) nn = makeNode(xf, ent_[en.parent].slot, en.d.depth);
        {
            GPUTransformNode& cur = nodes_[en.slot];
            if (!sameBytes(cur, nn)) {
                // A new parent or a root <-> child change alters the CSR (a local-only edit does not).
                if (cur.parentSlot != nn.parentSlot || (cur.depth == 0) != (nn.depth == 0)) csrDirty_ = true;
                cur = nn;
                markNode(en.slot);
                if (en.d.depth > 0) markDirtyParent(en.parent);
            }
        }

        GPUMotion mm{};
        if (en.d.motion) mm = makeMotion(mot_->get(e), xf);
        {
            GPUMotion& cur = motions_[en.slot];
            if (!sameBytes(cur, mm)) {
                cur = mm;
                markMot(en.slot);
            }
        }
    }

    // --- reconcile one entity with the ECS -------------------------------------------------
    // F16 R7 residual (generalised routed hold): the record an entity's own material will get (applyMaterial's flags; a placeholder
    // extension index when it will have a group), without allocating anything.
    [[nodiscard]] GPUMaterial entityRecord(const MaterialComponent& mc) const {
        GPUMaterial g = toGPUMaterial(mc);
        const MaterialDescription* desc = mc.extension.get();
        const u32 mask = storedFeatureMask(desc, scene_->materialDescriptions());
        g.flags = (g.flags & ~(MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT)) | (mask << MATERIAL_FEATURE_SHIFT);
        if (desc && sceneDepthThickness(*desc)) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        g.flags = (g.flags & ~(MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) | (desc ? ttFlagBits(false, *desc) : 0u);
        g.extensionIndex = mask != 0u ? 0u : MATERIAL_EXTENSION_INVALID;
        return g;
    }

    // F16 R7 residual (generalised routed hold): a wanted placement whose material is routed and not the material the entity is drawn with
    // (`prevMat`, NONE when it is not drawn) is held while the routed half does not cover that record: a new or newly visible instance is
    // not inserted (nd.want false: its children wait with it), an instance moved to the material keeps the one it is drawn with.  Held
    // placements are reconciled again every sync (sync()).  Not reached for an entity drawn with its own material slot: an edit of that
    // material is a material edit (setMaterial's rule).
    void applyRouteHold(u32 e, Decision& nd, u32 prevMat) {
        Ent& en = ent_[e];
        bool hold = false, own = false, kept = false;
        GPUMaterial rec{};
        const bool release = en.release; // R7 residual review 4: the end-of-sync release of the whole held set (cleared by reconcile)
        u32 want = NONE;
        // F16.46 (WP UNION): an own record is decided without routing too (its union rule below).
        if (nd.want && (routingEnabled_ || mat_->has(e))) {
            if (const MaterialComponent* mc = mat_->tryGet(e)) {
                rec  = entityRecord(*mc);
                if (blendNever_) rec.flags &= ~MATERIAL_FLAG_BLEND; // review round 3 (L1): the record setMaterial applies
                want = en.matSlot != NONE ? libRegion_ + en.matSlot : NONE;
                own  = true;
            } else {
                const MeshInstanceComponent& mi = mi_->get(e);
                want = mi.materialIndex < libRegion_ ? mi.materialIndex : 0u;
                rec  = materials_[want];
            }
            // R7 residual review 1: an entity's own routed record that is blended is a new BLEND record (a fresh slot): held while the
            // BLEND gate is closed too, so it is placed only once both halves allow its whole form (never an unrouted opaque draw).
            // R7 residual review 4: the union this placement leaves -- its own record added (a fresh slot) or the own slot it is drawn with
            // freed (moved to a library material).
            UnionCounts after = unionCounts();
            if (own && want == NONE) countRecord(after, rec, +1);
            else if (!own && en.matSlot != NONE && prevMat == libRegion_ + en.matSlot) countRecord(after, materials_[prevMat], -1);
            const u32 unionAfter = unionOf(after);
            const bool wasBlend = entBlendedBefore(e); // review 2 (second re-review: the same incarnation)
            const bool newBlend = own && (rec.flags & MATERIAL_FLAG_BLEND) != 0u && !wasBlend && !blendCovered(unionAfter, &rec);
            // R7 residual review 2: never a placement whose routed form is already drawn under an unchanged union.
            const bool covered = routeCovered(rec, unionAfter) || drawnCovered(rec, unionAfter);
            // F16.46 (WP UNION): an own blended record that is not routed and moves the pipeline union (a fresh slot whose record brings a
            // bit no other material has, or the own slot a move frees) is held as a placement too: setMaterial cannot strip BLEND alone
            // from it without moving the union (materialHold's union rule), nor keep the fresh slot's placeholder.  It applies with the
            // whole held set (releaseHeld: the BLEND half covering the union it leaves).  While building, the rule below.  Once
            // held it stays held while its BLEND add is not covered, like a routed placement (another delta bringing its bits into the
            // union must not turn the held placement into a stripped record drawn in place of the material it was held on).
            // Review round 1, finding 2: while building, a record whose bits the union drawn before the rebuild lacks, unless the entity
            // was drawn with its own record (writeRecords restores it and materialHold holds the edit whole).
            const bool unionMoves = building_ ? growsBuildUnion(rec) && !ownDrawnBeforeBuild(e) : (en.routeHeld || unionAfter != unionOf(unionCounts()));
            const bool unionBlend = own && newBlend && !routed(rec) && unionMoves;
            // Review round 1, finding 2: an own record drawn before the rebuild whose desired record grows the union keeps drawing its drawn
            // record (writeRecords restores it, materialHold holds the edit whole): its placement is not held.  Review round 2: whenever
            // materialHold holds that edit whole (buildHoldsWhole: its pipeline bits differ from the drawn record, a shrink too).
            const bool restoresOwn = own && ownDrawnBeforeBuild(e) && e < buildSnap_.entDrawn.size() &&
                                     buildHoldsWhole(buildSnap_.entDrawn[e].record, rec, (rec.flags & MATERIAL_FLAG_BLEND) != 0u && !wasBlend, true);
            // Review round 2 (the 100k soak): a held placement drawn with its own slot whose target stopped being routed (a library edit)
            // still frees that slot when it applies; when the slot's bits then leave the union it stays held, and applies with the whole
            // held set under a half covering the union it leaves (releaseHeld) -- re-deciding it here freed the slot under closed halves.
            const bool heldFree = !own && !building_ && en.routeHeld && en.matSlot != NONE && prevMat == libRegion_ + en.matSlot &&
                                  unionAfter != unionOf(unionCounts());
            hold = !release && !(prevMat != NONE && prevMat == want) &&
                   ((routed(rec) && (!covered || newBlend) && !restoresOwn) || unionBlend || heldFree);
            // Review round 2: a held placement drawn with its kept own slot before the rebuild, still waiting for a routed library record,
            // stays held on that slot (restored by writeRecords), unless both halves cover every union.  Re-deciding it here placed it on
            // its library material once the rebuild found the routed form drawn (drawnCovered, the union partial) -- or held it drawn
            // late -- and either freed the kept own record, whose bits then left the union under closed halves (the randomized
            // invariants, both directions).  Its release frees the slot under a half open for the union that leaves (releaseHeld,
            // releasedUnion), as without a rebuild.  A target no longer routed keeps it too (the 100k soak: freeing the kept slot at the
            // rebuild moved the union under closed halves); the next sync's reconcile releases it when freeing the slot moves nothing
            // (heldFree), else the whole held set does.
            if (!release && !own && building_ && keptBeforeBuild(e) && !buildGrowthCovered()) hold = kept = true;
        }
        if (hold && !en.routeHeld) {
            heldEntities_.push_back(e);
            ++routeHoldPlacements_;
        } else if (!hold && en.routeHeld) {
            const auto it = std::find(heldEntities_.begin(), heldEntities_.end(), e);
            if (it != heldEntities_.end()) {
                *it = heldEntities_.back();
                heldEntities_.pop_back();
            }
        }
        // R7 residual review 5: a placement kept on the material it is drawn with takes that material's cull class (decide() took the
        // desired material's double-sided flag): the old material never draws with the new material's culling.
        if (hold && (prevMat != NONE || kept)) {
            const GPUMaterial& drawnWith = kept ? buildSnap_.entDrawn[e].record : materials_[prevMat]; // review round 2: the kept own record
            const bool ds = (drawnWith.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
            nd.key = makeKey(ds ? CullClass::None : (nd.neg ? CullClass::BackMirrored : CullClass::Back), static_cast<u32>(nd.key & 0xFFFFFFFFu));
        }
        en.routeHeld    = hold;
        en.heldMat      = hold ? prevMat : NONE;
        en.heldFlags    = hold ? rec.flags : 0u;
        en.heldFeatures = hold ? pipelineFeatures(rec) : 0u;
        en.heldTarget   = hold && !own ? want : NONE;
        en.heldOwn      = hold && own;
        en.heldRouted   = hold && routed(rec); // F16.46 (WP UNION)
        en.keptBuild    = kept;                // review round 2 (writeRecords sets heldMat)
        if (hold && prevMat == NONE && !kept) nd.want = false;
    }

    void reconcile(u32 e) {
        syncLink(e);
        Decision nd = decide(e);
        const Decision od = ent_[e].d;
        const u32 oldSlot = ent_[e].slot;
        const bool drawn  = oldSlot != NONE && (instances_[oldSlot].flags & INSTANCE_FLAG_VALID);
        // R7 final review 2, item 1: an id destroyed and created again in this sync (createEntity recycles ids LIFO) is a fresh entity --
        // the slot it finds is the previous incarnation's: removed whatever the key, its own material slot freed (with its held state),
        // and nothing is drawn for it yet (applyRouteHold's prevMat).  Only the same incarnation keeps what it draws.
        const bool fresh = drawn && instances_[oldSlot].generation != ecs_->incarnation(e);
        if (fresh) {
            // The previous incarnation leaves first, so the decisions below see the store without it (randomized invariants: deciding
            // the new placement while the dead one's own record still counted in the union, then freeing it, held the fresh slot's first
            // record whole on its zeroed placeholder -- a record naming group 0).  Its held placement state goes with it.
            Ent& old = ent_[e];
            if (old.routeHeld) {
                if (const auto it = std::find(heldEntities_.begin(), heldEntities_.end(), e); it != heldEntities_.end()) {
                    *it = heldEntities_.back();
                    heldEntities_.pop_back();
                }
                old.routeHeld = old.heldOwn = old.heldRouted = false;
                old.heldMat   = NONE;
                old.heldFlags = old.heldFeatures = 0u;
                old.heldTarget = NONE;
            }
            unplace(e); // its own material slot freed, with the slot's held state (freeMaterial)
        }
        const u32 prevMat = drawn && !fresh ? instances_[oldSlot].materialIndex : NONE;
        applyRouteHold(e, nd, prevMat);

        // R7 final review 2, item 2: an entity re-placed in this reconcile (a new bucket key) keeps drawing; its use of the material it is
        // drawn with is pinned until its new slot holds a use (setInstance), so no use count transiently reaches 0 -- materialHold's
        // routed rule (uses > 0), drawnCovered and every count then decide the entity's own edit as without the re-place.
        const u32 pin = nd.want && prevMat != NONE && ent_[e].slot != NONE && nd.key != od.key ? prevMat : NONE;
        if (pin != NONE) addUse(pin);
        if (ent_[e].slot != NONE && (!nd.want || nd.key != od.key)) {
            keepOwnSlot_ = nd.want && mat_->has(e); // R7 final review: re-placed now, its own slot kept (unplace; the same incarnation)
            unplace(e);
            keepOwnSlot_ = false;
        }
        ent_[e].d = nd;
        if (ent_[e].slot == NONE) {
            if (nd.want) place(e);
        } else if (od.depth != nd.depth) {
            --depthCount_[od.depth];
            ++depthCount_[nd.depth];
            csrDirty_ = true;
        }

        Ent& en = ent_[e];
        const bool kidsAffected = fresh || od.want != nd.want || od.neg != nd.neg || od.depth != nd.depth || oldSlot != en.slot;
        if (kidsAffected && en.firstChild != NONE) enqueueChildren(e);
        if (en.slot != NONE) {
            writeRecords(e);
            if (od.matrixOnGpu() && !en.d.matrixOnGpu()) {
                markInst(en.slot);
                if (en.liveChildren > 0) markDirtyParent(e);
            }
        }
        if (pin != NONE) removeUse(pin);
        syncLists(e);
        ent_[e].release = false; // R7 residual review 4
    }

    // --- full build -------------------------------------------------------------------------
    void resetState() {
        ent_.clear();
        instances_.clear(); nodes_.clear(); motions_.clear(); materials_.clear(); slotEntity_.clear();
        instStamp_.clear(); nodeStamp_.clear(); motStamp_.clear(); rootStamp_.clear(); matStamp_.clear();
        buckets_.clear(); posIds_.clear(); idPos_.clear(); keyToId_.clear(); holes_.clear();
        gpuBuckets_.clear(); commandBuckets_.clear(); classRanges_ = {};
        motionSlots_.clear(); motionParents_.clear(); motionParentSlots_.clear();
        motionParentsDirty_ = true;
        csrOffsets_.clear(); csrSlots_.clear();
        dirtyRoots_.clear();
        instRecs_.clear(); matRecs_.clear(); nodeRecs_.clear(); motRecs_.clear();
        instDirty_.clear(); nodeDirty_.clear(); motDirty_.clear(); matDirty_.clear();
        ext_.clear(); extStamp_.clear(); matGroup_.clear(); extFree_.clear(); matTt_.clear(); ttFree_.clear(); ttCount_ = 0; extRecs_.clear(); extDirty_.clear();
        extHigh_ = extCap_ = 0;
        std::memset(featureCount_, 0, sizeof(featureCount_));
        std::memset(visFeatureCount_, 0, sizeof(visFeatureCount_));
        work_.clear(); dirtyParents_.clear();
        matFree_.clear();
        matHigh_ = matCap_ = 0;
        liveCount_ = emissiveCount_ = 0;
        blendCount_ = blendedInstances_ = heldCount_ = 0; // blendGateOpen_ is a setting: kept
        rtInstances_ = rtMaterials_ = 0; // F16 (ticket 24): the routing settings are kept
        tcInstances_ = 0; // F16 closure (OIT5)
        rvInstances_ = 0; // F16 (ticket 27b)
        lqInstances_ = 0; // F16 (ticket 28)
        materialUses_.clear(); heldBlend_.clear();
        stripBlend_.clear(); stripCount_ = 0; // review round 3 (L1): blendNever_ is a setting: kept
        heldRoute_.clear(); heldBits_.clear(); heldData_.clear(); heldRouteCount_ = 0; heldEntities_.clear(); // F16 R7 residual (the counters are kept)
        std::memset(depthCount_, 0, sizeof(depthCount_));
        // F16 closure (OIT5, fifth review item 5): a pending whole-upload request belongs to the dropped mirror (a clear before a
        // bench switch, or a rebuild, which uploads everything anyway).
        fullRequested_ = false;
        built_ = false;
    }

    void build() {
        // R7 residual review 2: a run-time rebuild re-places what is drawn -- the snapshot of the mirror it replaces.
        buildSnap_ = BuildSnapshot{};
        if (built_) {
            buildSnap_.valid         = true;
            buildSnap_.routed        = rtInstances_ > 0u;
            buildSnap_.volume        = rvInstances_ > 0u;
            buildSnap_.pipelineUnion = unionOf(unionCounts());
            buildSnap_.libBlend.assign(std::min<size_t>(libRegion_, materials_.size()), u8{0});
            for (u32 i = 0; i < buildSnap_.libBlend.size(); ++i) buildSnap_.libBlend[i] = (materials_[i].flags & MATERIAL_FLAG_BLEND) ? u8{1} : u8{0};
            buildSnap_.libDrawn.resize(buildSnap_.libBlend.size()); // second re-review, LOW: the drawn records and their content
            for (u32 i = 0; i < buildSnap_.libDrawn.size(); ++i) buildSnap_.libDrawn[i] = drawnOf(i);
            buildSnap_.entBlend.assign(ent_.size(), u8{0});
            buildSnap_.entGen.assign(ent_.size(), 0u);
            for (u32 e = 0; e < ent_.size(); ++e)
                if (ent_[e].matSlot != NONE && libRegion_ + ent_[e].matSlot < materials_.size()) {
                    buildSnap_.entBlend[e] = (materials_[libRegion_ + ent_[e].matSlot].flags & MATERIAL_FLAG_BLEND) ? u8{1} : u8{0};
                    buildSnap_.entGen[e]   = ent_[e].slot != NONE ? instances_[ent_[e].slot].generation : 0u; // 0: not drawn
                    if (buildSnap_.entDrawn.size() < ent_.size()) buildSnap_.entDrawn.resize(ent_.size());
                    buildSnap_.entDrawn[e] = drawnOf(libRegion_ + ent_[e].matSlot); // final review, item 2
                    if (buildSnap_.entHeld.size() < ent_.size()) buildSnap_.entHeld.assign(ent_.size(), u8{0});
                    const u32 m = libRegion_ + ent_[e].matSlot;
                    buildSnap_.entHeld[e] = (heldBlend_[m] || heldRoute_[m]) ? u8{1} : u8{0};
                    if (buildSnap_.entKept.size() < ent_.size()) buildSnap_.entKept.assign(ent_.size(), u8{0});
                    buildSnap_.entKept[e] = (ent_[e].routeHeld && ent_[e].heldMat == m) ? u8{1} : u8{0}; // review round 2
                }
            buildSnap_.libHeld.assign(buildSnap_.libBlend.size(), u8{0});
            for (u32 i = 0; i < buildSnap_.libHeld.size(); ++i) buildSnap_.libHeld[i] = (heldBlend_[i] || heldRoute_[i]) ? u8{1} : u8{0};
        }
        building_ = true; // R7 residual review 4: cleared at the end of the build
        resetState();
        const auto& lib = scene_->materials();
        libRegion_ = std::max<u32>(1u, static_cast<u32>(lib.size()));
        meshCount_ = scene_->getMeshCount();
        geometryVersion_ = scene_->geometryVersion();
        editVersion_ = scene_->materialEditVersion();
        // Size the extension buffer for the extended materials of the scene (library and
        // entities) so the first sync is not a growth event; none: nothing allocated.
        u32 extended = 0;
        layerTarget_ = layerTargets(*scene_);
        {
            const auto& desc = scene_->materialDescriptions();
            for (u32 i = 0; i < lib.size() && i < desc.size(); ++i)
                extended += storedFeatureMask(&desc[i], desc) != 0 ? 1u : 0u;
            for (EntityID e : mat_->entities())
                if (const MaterialComponent* mc = mat_->tryGet(e);
                    mc && storedFeatureMask(mc->extension.get(), desc) != 0)
                    ++extended;
            for (u32 i = 0; i < lib.size() && i < desc.size(); ++i) extended += ttNeeded(i, desc[i]) ? MATERIAL_TT_GROUPS : 0u;
            for (EntityID e : mat_->entities())
                if (const MaterialComponent* mc = mat_->tryGet(e); mc && mc->extension && needsTextureTransformBlock(*mc->extension))
                    extended += MATERIAL_TT_GROUPS;
        }
        materials_.assign(lib.begin(), lib.end());
        if (materials_.empty()) materials_.push_back(toGPUMaterial(MaterialComponent{}));
        matStamp_.assign(materials_.size(), 0);
        matGroup_.assign(materials_.size(), NONE);
        matTt_.assign(materials_.size(), NONE);
        materialUses_.assign(materials_.size(), 0u);
        heldBlend_.assign(materials_.size(), u8{0});
        stripBlend_.assign(materials_.size(), u8{0});
        heldRoute_.assign(materials_.size(), u8{0});
        heldBits_.assign(materials_.size(), 0u);
        if (extended > 0) growExt(extended + extended / 4 + 1);
        // The store owns the feature bits, the extension index and the APPLIED BLEND bit of the library records: applyLibraryMaterial ->
        // setMaterial then counts every blended library material and applies the gate state at build (F16 ticket 06).
        for (u32 i = 0; i < materials_.size(); ++i) {
            GPUMaterial base = materials_[i];
            base.flags &= ~((MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT) | MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM |
                            MATERIAL_FLAG_BLEND);
            base.extensionIndex = MATERIAL_EXTENSION_INVALID;
            base.textureTransformIndex = 0;
            materials_[i] = base;
        }
        for (const GPUMaterial& m : materials_) emissiveCount_ += isEmissive(m) ? 1u : 0u;
        for (u32 i = 0; i < materials_.size(); ++i) applyLibraryMaterial(i);

        u32 maxId = 0;
        bool any = false;
        auto scan = [&](const auto& arr) {
            for (EntityID e : arr.entities()) { maxId = std::max(maxId, e); any = true; }
        };
        scan(*mi_); scan(*xf_); scan(*mat_); scan(*hier_); scan(*mot_);
        if (any) ensureEnt(maxId);

        for (EntityID e : hier_->entities()) syncLink(e);

        // Phase A: decisions, parents first.
        ++buildStamp_;
        for (EntityID e : mi_->entities()) decideRec(e);

        // Phase B: buckets (sorted by (class, mesh)), then slots in dense MeshInstance order.
        std::unordered_map<u64, u32> counts;
        u32 withMaterial = 0;
        for (EntityID e : mi_->entities()) {
            if (!ent_[e].d.want) continue;
            ++counts[ent_[e].d.key];
            if (mat_->has(e)) ++withMaterial;
        }
        std::vector<std::pair<u64, u32>> keys(counts.begin(), counts.end());
        std::sort(keys.begin(), keys.end());
        for (const auto& [key, n] : keys) createBucket(key, initialCapacity(n));
        growMaterials(withMaterial + withMaterial / 4);
        for (EntityID e : mi_->entities()) {
            if (ent_[e].d.want) place(e);
        }

        // Phase C: records and lists (every slot is known now).
        for (EntityID e : mi_->entities()) {
            if (ent_[e].slot == NONE) continue;
            writeRecords(e);
            syncLists(e);
        }
        building_  = false;
        buildSnap_ = BuildSnapshot{};
        built_   = true;
        fullAll_ = true;
        structure_ = true;
        bucketsDirty_ = true; // also for an empty scene: the class sentinels
        csrDirty_ = true;
    }

    // --- incremental ---------------------------------------------------------------------------
    void gather() {
        auto addAll = [&](const auto& arr) {
            const ComponentChanges ch = arr.changes();
            if (ch.all) {
                for (EntityID e : arr.entities()) { ensureEnt(e); enqueue(e); }
            }
            for (EntityID e : ch.added)   { ensureEnt(e); enqueue(e); }
            for (EntityID e : ch.removed) { ensureEnt(e); enqueue(e); }
            for (EntityID e : ch.changed) { ensureEnt(e); enqueue(e); }
        };
        addAll(*mi_);
        addAll(*hier_);
        addAll(*mot_);
        addAll(*xf_);
        addAll(*mat_);
    }

    void processWork() {
        for (size_t i = 0; i < work_.size(); ++i) {
            const u32 e = work_[i];
            ent_[e].queued = false;
            reconcile(e);
        }
        work_.clear();
    }

    // R7 residual review 4: after this sync's own deltas, the whole held set is applied at once when both halves cover the exact union it
    // leaves (releasedUnion: the union the engine found final, compared exactly -- a lit pair is keyed by the exact union), the depth copy
    // is final for a routed volume in it and the BLEND gate is open for a newly blended record in it; otherwise nothing of it is applied.
    // Individual held deltas are still re-decided at the start of a sync (each applied only when the exact union it leaves is covered), so
    // a partial apply never leaves a union nothing found final.
    void releaseHeld() {
        if (heldCount_ + heldRouteCount_ == 0u && heldEntities_.empty()) return;
        const u32 post = releasedUnion();
        bool needBlend = heldCount_ > 0u, needDepth = false;
        // R7 residual review N2: only a held record that is drawn (a used material) asks the routed half -- materialHold never holds an
        // unused one by the routed rule (routeHold needs uses), and the lanes request no routed form for it (no pending instance): an
        // unused record waiting here for the routed half would wait forever.  Every route hold (heldRoute_) is held whole (heldData_).
        // F16.46 (WP UNION): a record held whole only because its BLEND add moves the union (materialHold's union rule: neither the
        // applied nor the desired record is routed) and an own blended placement held for the same reason (Ent::heldRouted false) ask
        // the BLEND half only.
        bool needRoute = false;
        for (const auto& held : heldData_) {
            // Review round 2 (the third 100k soak): a route hold whose BLEND add the BLEND gate covered alone at the edit (the union the
            // record leaves unchanged then: not a held BLEND add) still brings a new BLEND bit with the release: the BLEND half covers the
            // union the release leaves too (seed 152528: the routed half covering it, the BLEND half the union before it).
            if ((held.second.record.flags & MATERIAL_FLAG_BLEND) != 0u && (materials_[held.first].flags & MATERIAL_FLAG_BLEND) == 0u) needBlend = true;
            if (materialUses_[held.first] == 0u || (!routed(held.second.record) && !routed(materials_[held.first]))) continue;
            needRoute = true;
            needDepth = needDepth || routedVolume(held.second.record);
        }
        for (const u32 e : heldEntities_) {
            const Ent& en = ent_[e];
            needBlend = needBlend || (en.heldOwn && (en.heldFlags & MATERIAL_FLAG_BLEND) != 0u);
            // F16.46 (WP UNION): a placement waiting for a library material whose own edit is held too lands on that material's desired
            // record (an unused held record skipped above: a routed volume boundary drawn without the depth copy otherwise).
            const u32 t = en.heldTarget;
            const u32 flags = t != NONE && (heldBlend_[t] || heldRoute_[t]) ? desiredRecord(t).flags : en.heldFlags;
            // Review round 2 (the 100k soak): the record it lands on decides the routed half, not the one it was held for -- a placement
            // held on its own slot (heldFree: its target unrouted then) whose target's held BLEND add routes it lands routed.
            const bool landsRouted =
                en.heldRouted || (t != NONE && routed(heldBlend_[t] || heldRoute_[t] ? desiredRecord(t) : materials_[t]));
            needRoute = needRoute || landsRouted;
            needDepth = needDepth || (landsRouted && rasterTransportVolumeBoundary(flags));
        }
        // F16.46 (WP UNION): a release that moves the pipeline union moves it under every drawn form too: the BLEND forms (lit pairs keyed
        // by the union) when a blended record is applied -- one this sync applied individually included -- and the routed forms when a
        // routed instance is drawn.  Each such half must cover the union the release leaves, whichever half the held deltas ask.
        if (post != unionOf(unionCounts())) {
            needBlend = needBlend || blendCount_ > 0u;
            needRoute = needRoute || rtInstances_ > 0u;
            if (!someHalfCovers(post)) return; // review round 1, finding 1: the union-keyed owners, whatever is drawn
        }
        if (needBlend && !(blendGateOpen_ && (blendUnion_ == ~0u || post == blendUnion_))) return;
        if (needRoute && !(routedGateOpen_ && (routedUnion_ == ~0u || post == routedUnion_) && (!needDepth || routedDepthCopy_))) return;
        releasing_ = true;
        for (u32 i = 0; i < materials_.size(); ++i) {
            if (!(heldBlend_[i] || heldRoute_[i])) continue;
            if (const auto it = heldData_.find(i); it != heldData_.end()) {
                const HeldData d = it->second;
                applyRecord(i, d.record, d);
            } else {
                setMaterial(i, desiredRecord(i));
            }
        }
        releasing_ = false;
        for (const u32 e : heldEntities_) {
            ent_[e].release = true;
            enqueue(e);
        }
        processWork();
    }

    // --- end of sync ---------------------------------------------------------------------------
    void rebuildBucketTables() {
        const auto& infos = scene_->meshInfos();
        gpuBuckets_.assign(buckets_.size(), GPUDrawBucket{});
        commandBuckets_.clear();
        u32 cmd = 0;
        u32 b = 0;
        for (u32 c = 0; c < SCENE_CULL_CLASSES; ++c) {
            classRanges_[c].firstCommand = cmd;
            for (; b < buckets_.size() && static_cast<u32>(buckets_[b].cull) == c; ++b) {
                SceneBucket& sb = buckets_[b];
                sb.command = cmd++;
                commandBuckets_.push_back(b);
                GPUDrawBucket& g = gpuBuckets_[b];
                g.firstSlot = sb.firstSlot;
                g.capacity  = sb.capacity;
                g.meshIndex = sb.mesh;
                g.cullClass = static_cast<u32>(sb.cull);
                g.command   = sb.command;
                if (sb.mesh < infos.size()) {
                    g.indexCount   = infos[sb.mesh].indexCount;
                    g.indexOffset  = infos[sb.mesh].indexOffset;
                    g.vertexOffset = infos[sb.mesh].vertexOffset;
                }
            }
            commandBuckets_.push_back(NONE); // sentinel
            ++cmd;
            classRanges_[c].commandCount = cmd - classRanges_[c].firstCommand;
        }
    }

    void rebuildCsr() {
        const u32 cap = slotEnd();
        csrScratch_.assign(size_t(cap) + 1, 0);
        for (u32 s = 0; s < cap; ++s) {
            if (slotEntity_[s] != NONE && nodes_[s].depth > 0) ++csrScratch_[nodes_[s].parentSlot + 1];
        }
        for (u32 s = 0; s < cap; ++s) csrScratch_[s + 1] += csrScratch_[s];
        csrCursor_.assign(csrScratch_.begin(), csrScratch_.end() - 1);
        std::vector<u32>& slots = csrSlotsNew_;
        slots.resize(csrScratch_[cap]);
        for (u32 s = 0; s < cap; ++s) {
            if (slotEntity_[s] != NONE && nodes_[s].depth > 0) slots[csrCursor_[nodes_[s].parentSlot]++] = s;
        }
        ++csrRebuilds_;
        stats_.csrRebuilt = true;
        if (csrScratch_ != csrOffsets_ || slots != csrSlots_) {
            csrOffsets_.swap(csrScratch_);
            csrSlots_.swap(slots);
            structure_ = true;
        }
    }

    template <typename Buf>
    void deltas(bool capChanged, const std::vector<u32>& dirty, const Buf& buf, std::vector<GPUDeltaRecord>& recs,
                bool& full, u32& count) {
        recs.clear();
        full = fullAll_ || capChanged || u64(dirty.size()) * 8 > buf.size();
        if (full) return;
        for (u32 s : dirty) {
            GPUDeltaRecord r{};
            r.slot = s;
            static_assert(sizeof(typename Buf::value_type) == sizeof(r.payload), "record payload size");
            std::memcpy(r.payload, &buf[s], sizeof(r.payload));
            recs.push_back(r);
        }
        count = static_cast<u32>(recs.size());
    }

    void finish(bool ownFull) {
        if (bucketsDirty_) rebuildBucketTables();
        if (csrDirty_) rebuildCsr();
        // F16 closure (OIT5, fourth review item 2): before the forced full flags are derived (ownFull = fullAll_ of this sync's own
        // build, before requestFullUpload's override).
        stats_.instancesOrMaterialsChanged =
            ownFull || capacityChanged_ || matCapChanged_ || !instDirty_.empty() || !matDirty_.empty();
        stats_.ownStructure = structure_ || ownFull; // fifth review item 3: what the engine counts as a structure change

        stats_.structure = structure_ || fullAll_;
        deltas(capacityChanged_, instDirty_, instances_, instRecs_, stats_.fullInstances, stats_.instanceRecords);
        deltas(capacityChanged_, nodeDirty_, nodes_, nodeRecs_, stats_.fullNodes, stats_.nodeRecords);
        deltas(capacityChanged_, motDirty_, motions_, motRecs_, stats_.fullMotions, stats_.motionRecords);
        deltas(matCapChanged_, matDirty_, materials_, matRecs_, stats_.fullMaterials, stats_.materialRecords);
        deltas(extCapChanged_, extDirty_, ext_, extRecs_, stats_.fullExtensions, stats_.extensionRecords);

        // Dirty roots (GPU queue 0): parents whose descendants must be recomputed.
        dirtyRoots_.clear();
        auto addRoot = [&](u32 slot) {
            if (rootStamp_[slot] != frame_) {
                rootStamp_[slot] = frame_;
                dirtyRoots_.push_back(slot);
            }
        };
        // Motion roots with children are expanded every frame from their own
        // persistent GPU queue (motionParentSlots): never listed here, so a
        // static CPU scene writes no queue 0 at all.
        const auto isMotionParent = [&](u32 e) { return ent_[e].motionParentPos != NONE; };
        if (stats_.fullInstances) {
            // The full copy overwrote every child's world matrix with its placeholder.
            for (u32 s = 0; s < slotEnd(); ++s) {
                const u32 e = slotEntity_[s];
                if (e != NONE && ent_[e].d.depth == 0 && ent_[e].liveChildren > 0 && !isMotionParent(e)) addRoot(s);
            }
        }
        for (u32 p : dirtyParents_) {
            if (ent_[p].slot != NONE && !isMotionParent(p)) addRoot(ent_[p].slot);
        }
        // Rebuilt only when the set changed or one of its slots moved
        // (swap-and-pop, relocation), then compared: O(1) in a steady frame.
        stats_.motionParentsChanged = false;
        if (motionParentsDirty_) {
            motionParentsDirty_ = false;
            motionParentScratch_.clear();
            for (u32 e : motionParents_) motionParentScratch_.push_back(ent_[e].slot);
            stats_.motionParentsChanged = motionParentScratch_ != motionParentSlots_;
            if (stats_.motionParentsChanged) motionParentSlots_.swap(motionParentScratch_);
        }
        if (stats_.forcedFull) stats_.motionParentsChanged = true; // F16 closure (OIT5): the queue of the last sync may never have arrived
        // Sixth review item 6: a rebuild (ownFull) compared the new set with the copy resetState had just emptied, so a set that
        // became empty in the rebuild was never re-sent and the GPU kept expanding the old slots: always re-send it (32 B + 4 B/slot).
        if (ownFull) stats_.motionParentsChanged = true;

        if (stats_.structure) ++structureVersion_;

        stats_.instances = liveCount_;
        stats_.slots     = slotEnd();
        stats_.buckets   = static_cast<u32>(buckets_.size());
        stats_.materials = static_cast<u32>(materials_.size());
        stats_.dirtyRoots = static_cast<u32>(dirtyRoots_.size());
        u64 bytes = u64(stats_.instanceRecords + stats_.materialRecords + stats_.extensionRecords + stats_.nodeRecords +
                        stats_.motionRecords) * sizeof(GPUDeltaRecord);
        if (stats_.fullInstances) bytes += u64(instances_.size()) * sizeof(GPUInstance);
        if (stats_.fullNodes)     bytes += u64(nodes_.size()) * sizeof(GPUTransformNode);
        if (stats_.fullMotions)   bytes += u64(motions_.size()) * sizeof(GPUMotion);
        if (stats_.motionParentsChanged) bytes += 32 + u64(motionParentSlots_.size()) * sizeof(u32);
        if (stats_.fullMaterials) bytes += u64(materials_.size()) * sizeof(GPUMaterial);
        if (stats_.fullExtensions) bytes += u64(ext_.size()) * sizeof(GPUMaterialExtRecord);
        if (stats_.structure) {
            bytes += u64(gpuBuckets_.size()) * sizeof(GPUDrawBucket) + u64(commandBuckets_.size()) * sizeof(u32) +
                     u64(csrOffsets_.size() + csrSlots_.size() + motionSlots_.size()) * sizeof(u32);
        }
        stats_.uploadBytes = bytes;
    }

    // R7 residual review 7: the held set at the start of a sync (before any of its changes).
    // R7 final review 2 (randomized invariants): the record a held placement will draw once applied -- its own desired record, or its
    // library material's DESIRED record (that material's own held edit may apply in the same sync: heldFlags is the record the hold was
    // decided against, the applied one).  An apply that draws this counts; a superseding edit that changes the target does not.
    [[nodiscard]] u32 placementTargetFlags(u32 e) const {
        const Ent& en = ent_[e];
        const u32 want = en.heldTarget; // the material the hold was decided for (a later move supersedes it: not an apply)
        if (want == NONE || want >= materials_.size()) return en.heldFlags;
        return heldBlend_[want] || heldRoute_[want] ? desiredRecord(want).flags : materials_[want].flags;
    }
    void snapshotHeld() {
        heldStart_.clear();
        if (heldCount_ + heldRouteCount_ == 0u && heldEntities_.empty()) return;
        std::vector<u32> slotOwner;
        for (u32 i = 0; i < materials_.size() && i < heldBlend_.size(); ++i) {
            if (!heldBlend_[i] && !heldRoute_[i]) continue;
            HeldStart h;
            h.index = i;
            h.owner = NONE;
            h.flags = desiredRecord(i).flags & ROUTE_FORM_BITS;
            if (i >= libRegion_) {
                if (slotOwner.empty()) {
                    slotOwner.assign(materials_.size(), NONE);
                    for (u32 e = 0; e < ent_.size(); ++e)
                        if (ent_[e].matSlot != NONE && libRegion_ + ent_[e].matSlot < slotOwner.size()) slotOwner[libRegion_ + ent_[e].matSlot] = e;
                }
                h.owner       = slotOwner[i];
                h.incarnation = h.owner != NONE ? ecs_->incarnation(h.owner) : 0u;
            }
            heldStart_.push_back(h);
        }
        for (const u32 e : heldEntities_) {
            HeldStart h;
            h.index       = e;
            h.incarnation = ecs_->incarnation(e);
            h.flags       = ent_[e].heldFlags & ROUTE_FORM_BITS;
            h.target      = ent_[e].heldTarget;
            h.targetFlags = placementTargetFlags(e) & ROUTE_FORM_BITS;
            h.entity      = true;
            heldStart_.push_back(h);
        }
    }
    // R7 residual review 7: at the end of a sync, every delta of the snapshot that now draws (a placement) or is (a material record) its
    // desired form counts as applied; a destroyed entity, a freed or reassigned own slot, a revert or a superseding edit does not.
    void countHeldApplied() {
        for (const HeldStart& h : heldStart_) {
            if (h.entity) {
                const u32 e = h.index;
                if (e >= ent_.size() || ecs_->incarnation(e) == 0u || ecs_->incarnation(e) != h.incarnation || !mi_->has(e)) continue;
                const Ent& en = ent_[e];
                if (en.routeHeld || en.slot == NONE || !(instances_[en.slot].flags & INSTANCE_FLAG_VALID)) continue;
                const u32 m = instances_[en.slot].materialIndex;
                if (m >= materials_.size() || (h.target != NONE && m != h.target)) continue; // another material: superseded
                // The record the hold was decided against, or (R7 final review 2, randomized invariants) the target's desired record when
                // the target's own held edit applied in the same sync; a superseding edit of the target matches neither.
                const u32 drawnForm = materials_[m].flags & ROUTE_FORM_BITS;
                if (drawnForm != h.flags && drawnForm != h.targetFlags) continue;
            } else {
                u32 i = h.index;
                if (h.owner != NONE || i >= libRegion_) {
                    if (h.owner == NONE || h.owner >= ent_.size() || ecs_->incarnation(h.owner) != h.incarnation || h.incarnation == 0u) continue;
                    if (ent_[h.owner].matSlot == NONE) continue;
                    // Second re-review, INFO: the owner's slot NOW -- a run-time rebuild reassigns the own slots (and a library of another
                    // size moves them), so the index the sync started with may name another slot.
                    i = libRegion_ + ent_[h.owner].matSlot;
                }
                if (i >= materials_.size() || heldBlend_[i] || heldRoute_[i]) continue;
                if ((materials_[i].flags & ROUTE_FORM_BITS) != h.flags) continue;
            }
            ++heldApplied_;
        }
        heldStart_.clear();
    }

    void sync(ECS& ecs, const GpuScene& scene) {
        ecs_ = &ecs;
        snapshotHeld(); // R7 residual review 7
        vertexColors_ = scene.hasVertexColors();
        const ECS& c = ecs; // const access: reading must not mark changes
        xf_   = &c.getArray<TransformComponent>();
        mi_   = &c.getArray<MeshInstanceComponent>();
        mat_  = &c.getArray<MaterialComponent>();
        hier_ = &c.getArray<HierarchyComponent>();
        mot_  = &c.getArray<MotionComponent>();
        scene_ = &scene;

        ++frame_;
        instRecs_.clear(); matRecs_.clear(); nodeRecs_.clear(); motRecs_.clear();
        instDirty_.clear(); nodeDirty_.clear(); motDirty_.clear(); matDirty_.clear();
        extRecs_.clear(); extDirty_.clear();
        dirtyParents_.clear();
        stats_ = SceneSyncStats{};
        structure_ = capacityChanged_ = matCapChanged_ = extCapChanged_ = csrDirty_ = bucketsDirty_ = fullAll_ = false;

        bool rebuild = !built_ || scene.geometryVersion() != geometryVersion_ ||
                       std::max<u32>(1u, static_cast<u32>(scene.materials().size())) != libRegion_;
        // A library edit that flips double-sided changes the cull class (bucket) of its
        // instances: rebuild (rare, an authoring-time edit).
        if (!rebuild && scene.materialEditVersion() != editVersion_) {
            const auto& lib = scene.materials();
            for (u32 i = 0; i < lib.size() && i < materials_.size(); ++i)
                if ((lib[i].flags ^ materials_[i].flags) & MATERIAL_FLAG_DOUBLE_SIDED) { rebuild = true; break; }
        }
        if (rebuild) {
            build();
        } else {
            // F16 (ticket 06): the gate opened since the last sync: apply every held BLEND edit now, so the material is marked dirty
            // in THIS sync and the counts move (a rebuild applies everything anyway).  Closing the gate never touches a record.
            // F16 R7 residual: every held record is re-applied with its desired ROUTE_FORM_BITS (setMaterial re-decides: a record the
            // gate still holds stays as it is) and every held placement is reconciled again (before this sync's own changes).
            // F16.46 (WP UNION) review round 2: except a held record whose material this sync edits (a library edit re-derives every
            // library record below; an own record whose MaterialComponent changed is re-applied by its reconcile): re-applying its stale
            // desired record first applied the held BLEND add under the union the sync started with, and the edit was then decided
            // against that record -- an edit of a blended record, never held -- so its new bits moved the union under the BLEND forms
            // nothing found final (the randomized invariants, both directions: a held BLEND add edited to other lobes in the sync the
            // BLEND gate opened for the current union).  The edit is decided against the record drawn at the start of the sync instead.
            std::vector<u8>& editedNow = editedNow_; // review round 3 (N): a member scratch (no allocation once grown)
            if (heldCount_ + heldRouteCount_ > 0) {
                editedNow.assign(materials_.size(), u8{0});
                if (scene.materialEditVersion() != editVersion_)
                    for (u32 i = 0; i < libRegion_ && i < editedNow.size(); ++i) editedNow[i] = 1;
                const ComponentChanges ch = mat_->changes();
                const auto mark = [&](EntityID e) {
                    if (e < ent_.size() && ent_[e].matSlot != NONE && libRegion_ + ent_[e].matSlot < editedNow.size()) editedNow[libRegion_ + ent_[e].matSlot] = 1;
                };
                if (ch.all)
                    for (u32 e = 0; e < ent_.size(); ++e) mark(e);
                for (EntityID e : ch.added) mark(e);
                for (EntityID e : ch.removed) mark(e);
                for (EntityID e : ch.changed) mark(e);
            }
            // Review round 4 (R4-1, fuzz seed 1041277): the owner of every held own record at the start of the sync -- the re-apply below
            // re-decides only a record whose owner still holds that slot after this sync's own changes.
            std::vector<u32>& heldOwner = reapplyOwner_;
            const bool heldAtStart = heldCount_ + heldRouteCount_ > 0;
            if (heldAtStart) {
                heldOwner.assign(materials_.size(), NONE);
                for (u32 e = 0; e < ent_.size(); ++e)
                    if (ent_[e].matSlot != NONE && libRegion_ + ent_[e].matSlot < heldOwner.size()) heldOwner[libRegion_ + ent_[e].matSlot] = e;
            }
            // A runtime edit of a library material (GpuScene::setMaterialDescription): re-derive
            // the library records; unchanged ones diff to nothing (O(library), only on an edit).
            if (scene.materialEditVersion() != editVersion_) {
                editVersion_ = scene.materialEditVersion();
                layerTarget_ = layerTargets(*scene_);
                for (u32 i = 0; i < libRegion_; ++i) applyLibraryMaterial(i);
                // F15.4: a stack's flags and record 3 carry the features of its layers, which live in the library: re-derive the entity stacks.
                for (EntityID e : mat_->entities()) {
                    const MaterialComponent* mc = mat_->tryGet(e);
                    if (mc && mc->extension && mc->extension->layers && e < ent_.size() && ent_[e].matSlot != NONE)
                        applyMaterial(libRegion_ + ent_[e].matSlot, toGPUMaterial(*mc), mc->extension.get());
                }
            }
            gather();
            processWork();
            // F16.46 (WP UNION) review round 4 (R4-1, fuzz seed 1041277): the per-delta re-apply of the held deltas comes AFTER this sync's
            // own changes, so each is decided on the final placements.  Taken first (before gather), an own held record was applied
            // under a cover of the union of that moment (its VOLUME back in the union), a held library BLEND add removing that bit was
            // then found covered through it and applied, and the same sync's unheld visibility toggle freed the own slot: the bit left
            // the union under no cover (BLEND open for the old union, routed closed).  A record whose owner changed its slot (freed,
            // reassigned) is not re-applied: the slot's delta, if any, was decided by this sync's reconcile.  The held placements are
            // reconciled after the re-apply (they land on the records it released).  Nothing runs while nothing is held.
            if (heldAtStart)
                for (u32 i = 0; i < materials_.size() && i < editedNow.size(); ++i) {
                    if (!(heldBlend_[i] || heldRoute_[i]) || editedNow[i] != 0) continue;
                    if (i >= libRegion_) {
                        const u32 e = heldOwner[i];
                        if (e == NONE || e >= ent_.size() || libRegion_ + ent_[e].matSlot != i || ent_[e].matSlot == NONE) continue;
                    }
                    if (const auto it = heldData_.find(i); it != heldData_.end()) {
                        const HeldData d = it->second; // R7 residual review 6: the whole desired record and its content
                        applyRecord(i, d.record, d);
                    } else {
                        setMaterial(i, desiredRecord(i));
                    }
                }
            if (!heldEntities_.empty()) {
                for (const u32 e : heldEntities_) enqueue(e);
                processWork();
            }
        }
        releaseHeld(); // R7 residual review 4: all held deltas at once, or none
        countHeldApplied(); // R7 residual review 7
        const bool ownFull = fullAll_;
        if (fullRequested_) { // F16 closure (OIT5, third review item 1): the previous sync's deltas never reached the GPU
            fullRequested_ = false;
            fullAll_ = true;
            stats_.forcedFull = true;
        }
        finish(ownFull);
        scene_ = nullptr;
    }

    // --- self check -----------------------------------------------------------------------------
    std::string verify(const ECS& ecs, const GpuScene& scene) const;
};

// ===========================================================================
// verifyAgainstEcs: expected state from the ECS alone, compared with the mirror
// ===========================================================================
std::string SceneStore::Impl::verify(const ECS& ecs, const GpuScene& scene) const {
    if (!built_) return "store was never synced";
    const auto& xf   = ecs.getArray<TransformComponent>();
    const auto& mi   = ecs.getArray<MeshInstanceComponent>();
    const auto& mat  = ecs.getArray<MaterialComponent>();
    const auto& hier = ecs.getArray<HierarchyComponent>();
    const auto& mot  = ecs.getArray<MotionComponent>();

    // Library.
    const auto& lib = scene.materials();
    std::vector<GPUMaterial> expLib(lib.begin(), lib.end());
    if (expLib.empty()) expLib.push_back(toGPUMaterial(MaterialComponent{}));
    const u32 libRegion = static_cast<u32>(expLib.size());
    if (libRegion != libRegion_) return fmt("library size %u != %u", libRegion, libRegion_);
    if (materials_.size() < libRegion) return "materials_ smaller than the library";
    // F15.1: extension groups in use (owner material -> checked below; unowned groups are zero).
    std::vector<u8> groupOwned(extHigh_, 0);
    const std::vector<u8> layerTargetsExp = layerTargets(scene); // F15.1 (ticket 22): layer sub-materials carry their transform block even when uniform
    // Expected record of a material: base data + feature bits of its description; the
    // extension index is allocation history, so it is taken from the mirror after
    // validating it (aligned, inside the used range, owned once, records equal the packing).
    const auto checkMaterial = [&](u32 idx, GPUMaterial exp, const MaterialDescription* desc) -> std::string {
        const u32 layerUnion = desc && desc->layers ? layerFeatureUnion(*desc->layers, scene.materialDescriptions()) : 0u;
        const u32 mask = storedFeatureMask(desc, scene.materialDescriptions());
        exp.flags = (exp.flags & ~(MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT)) | (mask << MATERIAL_FEATURE_SHIFT);
        if (desc && sceneDepthThickness(*desc)) exp.flags |= MATERIAL_FLAG_SCENE_THICKNESS; // F16 (ticket 28): as applyMaterial
        // F15.1 (ticket 22): the transform block (allocation history again: validated, then taken from the mirror).
        const bool tt = desc && needsTextureTransformBlock(*desc, idx < layerTargetsExp.size() && layerTargetsExp[idx] != 0);
        // R7 residual review 6: a record held whole keeps its previous record and content; its desired record and content are in heldData_
        // (checked against the description here), the mirror only for its references (the group and block it may name are its own).
        const auto heldWhole = heldData_.find(idx);
        const HeldData* whole = heldWhole != heldData_.end() ? &heldWhole->second : nullptr;
        if (whole && !(heldBlend_[idx] || heldRoute_[idx])) return fmt("material %u: held data without a hold", idx);
        {
            const u32 blk = matTt_[idx];
            if (blk != NONE) {
                if (blk % MATERIAL_EXT_RECORDS != 0 || blk / MATERIAL_EXT_RECORDS + MATERIAL_TT_GROUPS > extHigh_)
                    return fmt("material %u: bad transform block %u", idx, blk);
                const u32 g = blk / MATERIAL_EXT_RECORDS;
                for (u32 k = 0; k < MATERIAL_TT_GROUPS; ++k) {
                    if (groupOwned[g + k]) return fmt("material %u: transform block %u shared", idx, g);
                    groupOwned[g + k] = 1;
                }
                const TextureTransformBlock want = tt ? packTextureTransforms(*desc, true, ttDebugBits_) : TextureTransformBlock{};
                if (whole && !whole->hasTt) return fmt("material %u: held whole without its transform content", idx);
                TextureTransformBlock got{};
                for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k) got[k] = whole ? whole->tt[k] : ext_[blk + k];
                for (u32 k = 0; k < MATERIAL_TT_RECORDS; ++k)
                    if (!sameBytes(got[k], want[k])) return fmt("material %u: transform record %u differs", idx, k);
            } else if (tt) {
                return fmt("material %u: transform needed without a block", idx);
            }
            exp.flags = (exp.flags & ~(MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) |
                        (desc ? ttFlagBits(idx < layerTargetsExp.size() && layerTargetsExp[idx] != 0, *desc) : 0u);
            exp.textureTransformIndex = tt ? blk : 0u;
        }
        // Held whole: the desired record names the material's group (NONE: none); the mirror names it or none (allocated at the edit).
        const u32 got = whole ? (matGroup_[idx] == NONE ? MATERIAL_EXTENSION_INVALID : matGroup_[idx]) : materials_[idx].extensionIndex;
        if (whole) {
            const u32 applied = materials_[idx].extensionIndex;
            if (applied != MATERIAL_EXTENSION_INVALID && applied != matGroup_[idx]) return fmt("material %u: held record names a foreign group", idx);
            const u32 appliedTt = materials_[idx].textureTransformIndex;
            if (appliedTt != 0u && appliedTt != matTt_[idx]) return fmt("material %u: held record names a foreign transform block", idx);
            if (got != MATERIAL_EXTENSION_INVALID && !whole->hasExt) return fmt("material %u: held whole without its extension content", idx);
        }
        if (got == MATERIAL_EXTENSION_INVALID) {
            if (mask != 0) return fmt("material %u: active features without an extension group", idx);
            if (matGroup_[idx] != NONE) return fmt("material %u: group tracked but not in the record", idx);
        } else {
            if (got % MATERIAL_EXT_RECORDS != 0 || got / MATERIAL_EXT_RECORDS >= extHigh_ || matGroup_[idx] != got)
                return fmt("material %u: bad extension index %u", idx, got);
            const u32 g = got / MATERIAL_EXT_RECORDS;
            if (groupOwned[g]) return fmt("material %u: extension group %u shared", idx, g);
            groupOwned[g] = 1;
            const MaterialExtGroup want = packMaterialExtensions(desc ? *desc : MaterialDescription{}, layerUnion);
            for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k)
                if (!sameBytes(whole ? whole->ext[k] : ext_[got + k], want[k])) return fmt("material %u: extension record %u differs", idx, k);
        }
        exp.extensionIndex = got;
        // F16.46 (WP UNION) review round 3 (L1): a record whose BLEND never arrives is applied without the bit (stripped, not held).
        if (stripBlend_[idx]) {
            if (!blendNever_) return fmt("material %u: BLEND stripped without setBlendNeverArrives", idx);
            if (!(exp.flags & MATERIAL_FLAG_BLEND)) return fmt("material %u: BLEND stripped from a record without it", idx);
            exp.flags &= ~MATERIAL_FLAG_BLEND;
        } else if (blendNever_ && (exp.flags & MATERIAL_FLAG_BLEND)) {
            return fmt("material %u: a blended record not stripped while BLEND never arrives", idx);
        }
        // F16 (ticket 06): a held edit is stored without bit 4; the desired record must carry it.
        // F16 R7 residual: a held record (heldBlend_ or heldRoute_) carries the desired ROUTE_FORM_BITS in heldBits_ and its previous
        // ones in the mirror; a route hold's desired record adds a routed form to the applied one.
        if (heldBlend_[idx] || heldRoute_[idx]) {
            if (heldBlend_[idx] && heldRoute_[idx]) return fmt("material %u: held twice", idx);
            if (heldBlend_[idx] && !(exp.flags & MATERIAL_FLAG_BLEND)) return fmt("material %u: held blend edit without a blend record", idx);
            if ((exp.flags & ROUTE_FORM_BITS) != heldBits_[idx]) return fmt("material %u: held bits differ from the desired record", idx);
            if (heldRoute_[idx] && !routeFormAdded(materials_[idx], exp)) return fmt("material %u: route hold without a routed form added", idx);
            // R7 residual review 6: a hold that adds a routed form (a route hold, or a BLEND add that adds one) is held whole; N1: so is a
            // BLEND hold whose drawn record is routed (materialHold's keepForm).
            const bool keepsForm = heldRoute_[idx] || routeFormAdded(materials_[idx], exp) || (heldBlend_[idx] && routed(materials_[idx]));
            // F16.46 (WP UNION): a BLEND hold whose desired pipeline bits differ from the applied ones may also be held whole (materialHold's
            // union rule, decided against the union of that moment: whole when the delta moved the union or removed a pipeline bit -- review
            // rounds 2 and 3 --, stripped otherwise).
            const bool unionForm = heldBlend_[idx] && pipelineFeatures(exp) != pipelineFeatures(materials_[idx]);
            if (whole != nullptr ? !(keepsForm || unionForm) : keepsForm)
                return fmt("material %u: held whole iff it adds a routed form, its drawn record is routed or it moves the union", idx);
            if (whole) {
                if (!sameBytes(whole->record, exp)) return fmt("material %u: held desired record differs", idx);
                if ((materials_[idx].flags ^ exp.flags) & MATERIAL_FLAG_DOUBLE_SIDED) // R7 final review, item 1: never the cull class
                    return fmt("material %u: held record's double-sided flag differs from the desired one", idx);
                return {};
            }
            exp.flags = (exp.flags & ~ROUTE_FORM_BITS) | (materials_[idx].flags & ROUTE_FORM_BITS);
            if (heldBlend_[idx] && (exp.flags & MATERIAL_FLAG_BLEND)) return fmt("material %u: held blend edit applied", idx);
        } else if (heldBits_[idx] != 0u) {
            return fmt("material %u: held bits without a hold", idx);
        }
        if (!sameBytes(materials_[idx], exp)) return fmt("material %u differs", idx);
        return {};
    };
    {
        const auto& libDesc = scene.materialDescriptions();
        for (u32 i = 0; i < libRegion; ++i) {
            GPUMaterial exp = expLib[i];
            exp.flags &= ~((MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT) | MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM);
            if (const std::string err = checkMaterial(i, exp, i < libDesc.size() && !lib.empty() ? &libDesc[i] : nullptr);
                !err.empty())
                return "library " + err;
        }
    }
    const u32 meshCount = scene.getMeshCount();

    // Expected decisions (independent recursion over the ECS).
    struct Exp { bool want = false, neg = false, motion = false; u32 depth = 0, cls = 0, mesh = 0, parent = NONE; u8 st = 0; };
    u32 maxId = 0;
    for (EntityID e : mi.entities()) maxId = std::max(maxId, e);
    std::vector<Exp> ex(mi.size() ? size_t(maxId) + 1 : 0);
    std::function<void(EntityID)> expOf = [&](EntityID e) {
        Exp& x = ex[e];
        if (x.st) return;
        x.st = 1;
        const MeshInstanceComponent* m = mi.tryGet(e);
        const TransformComponent* t = xf.tryGet(e);
        if (!m || !t || !m->isVisible() || m->meshHandle >= meshCount) return;
        bool neg;
        u32 depth = 0;
        const HierarchyComponent* h = hier.tryGet(e);
        if (h) {
            const u32 p = h->parent.id();
            if (!ecs.alive(h->parent) || p == e || !mi.has(p)) return;
            expOf(p);
            if (!ex[p].want) return;
            depth = ex[p].depth + 1;
            if (depth >= SCENE_MAX_LEVELS) return;
            neg = ex[p].neg != negDet(t->worldMatrix);
            ex[e].parent = p;
        } else {
            neg = negDet(t->worldMatrix);
        }
        Exp& y = ex[e];
        bool ds;
        if (const MaterialComponent* mc = mat.tryGet(e)) ds = mc->doubleSided;
        else ds = (expLib[m->materialIndex < libRegion ? m->materialIndex : 0].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
        // R7 residual review 5: a held placement drawn with its previous material is in that material's cull class.
        if (e < ent_.size() && ent_[e].routeHeld && ent_[e].heldMat != NONE && ent_[e].heldMat < materials_.size())
            ds = (materials_[ent_[e].heldMat].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
        y.want = true;
        y.neg = neg;
        y.depth = depth;
        y.motion = !h && mot.has(e);
        y.cls = static_cast<u32>(ds ? CullClass::None : (neg ? CullClass::BackMirrored : CullClass::Back));
        y.mesh = m->meshHandle;
        // F16 R7 residual: a held placement not drawn yet (checked below) is not in the store; its children wait with it.
        if (e < ent_.size() && ent_[e].routeHeld && ent_[e].heldMat == NONE) y.want = false;
    };
    for (EntityID e : mi.entities()) expOf(e);

    // Buckets: order, regions, ownership.
    if (buckets_.size() != posIds_.size() || buckets_.size() != idPos_.size()) return "bucket id tables inconsistent";
    std::vector<u32> owner(slotEnd(), NONE);
    for (u32 p = 0; p < buckets_.size(); ++p) {
        const SceneBucket& b = buckets_[p];
        if (p > 0 && !(keyOf(buckets_[p - 1]) < keyOf(b))) return fmt("buckets not sorted at %u", p);
        if (idPos_[posIds_[p]] != p) return fmt("bucket id table wrong at %u", p);
        if (b.count > b.used || b.used > b.capacity) return fmt("bucket %u count > used > capacity", p);
        if (uint64_t(b.firstSlot) + b.capacity > slotEnd()) return fmt("bucket %u region beyond slot space", p);
        for (u32 s = b.firstSlot; s < b.firstSlot + b.capacity; ++s) {
            if (owner[s] != NONE) return fmt("slot %u owned by two buckets", s);
            owner[s] = p;
        }
    }
    // Command layout.
    {
        std::vector<u32> cmds;
        u32 b = 0;
        for (u32 c = 0; c < SCENE_CULL_CLASSES; ++c) {
            if (classRanges_[c].firstCommand != cmds.size()) return fmt("class %u range start wrong", c);
            for (; b < buckets_.size() && static_cast<u32>(buckets_[b].cull) == c; ++b) {
                if (buckets_[b].command != cmds.size()) return fmt("bucket %u command index wrong", b);
                cmds.push_back(b);
            }
            cmds.push_back(NONE);
            if (classRanges_[c].commandCount != cmds.size() - classRanges_[c].firstCommand) return fmt("class %u range size wrong", c);
        }
        if (cmds != commandBuckets_) return "command buckets differ";
        if (gpuBuckets_.size() != buckets_.size()) return "gpu buckets size";
        const auto& infos = scene.meshInfos();
        for (u32 p = 0; p < buckets_.size(); ++p) {
            const SceneBucket& sb = buckets_[p];
            const GPUDrawBucket& g = gpuBuckets_[p];
            if (g.firstSlot != sb.firstSlot || g.capacity != sb.capacity || g.meshIndex != sb.mesh ||
                g.cullClass != static_cast<u32>(sb.cull) || g.command != sb.command ||
                g.indexCount != infos[sb.mesh].indexCount || g.indexOffset != infos[sb.mesh].indexOffset ||
                g.vertexOffset != infos[sb.mesh].vertexOffset) {
                return fmt("gpu bucket %u differs", p);
            }
        }
    }

    // Slots: live ones have an owner entity, the rest are zero.
    u32 live = 0;
    for (u32 s = 0; s < slotEnd(); ++s) {
        const u32 o = owner[s];
        const bool inLive = o != NONE && s < buckets_[o].firstSlot + buckets_[o].used && slotEntity_[s] != NONE;
        if (inLive) {
            ++live;
            const u32 e = slotEntity_[s];
            if (e == NONE || e >= ent_.size() || ent_[e].slot != s) return fmt("slot %u: entity mapping broken", s);
            if (!(instances_[s].flags & INSTANCE_FLAG_VALID)) return fmt("live slot %u without VALID", s);
        } else {
            if (slotEntity_[s] != NONE) return fmt("slack slot %u has an entity", s);
            if (!isZero(instances_[s]) || !isZero(nodes_[s]) || !isZero(motions_[s])) return fmt("slack slot %u not zero", s);
        }
    }
    u32 expCount = 0;
    for (EntityID e : mi.entities()) expCount += ex[e].want ? 1u : 0u;
    if (live != expCount || live != liveCount_) return fmt("live instances %u / counter %u != expected %u", live, liveCount_, expCount);

    // Entities.
    std::vector<std::vector<u32>> expChildren(slotEnd());
    std::vector<u32> expMotion;
    std::vector<u8> matUsed(matCap_, 0);
    u32 expMaxDepth = 0;
    for (EntityID e : mi.entities()) {
        const Exp& x = ex[e];
        if (!x.want) {
            if (e < ent_.size() && ent_[e].slot != NONE) return fmt("entity %u in the store but not expected", e);
            continue;
        }
        if (e >= ent_.size() || ent_[e].slot == NONE) return fmt("entity %u missing from the store", e);
        const Ent& en = ent_[e];
        const u32 s = en.slot;
        const auto it = keyToId_.find(makeKey(static_cast<CullClass>(x.cls), x.mesh));
        if (it == keyToId_.end()) return fmt("entity %u: no bucket for its (class, mesh)", e);
        const SceneBucket& b = buckets_[idPos_[it->second]];
        if (s < b.firstSlot || s >= b.firstSlot + b.used) return fmt("entity %u: slot %u outside its bucket", e, s);
        if (slotEntity_[s] != e) return fmt("entity %u: slotEntity mismatch", e);

        const MeshInstanceComponent& m = mi.get(e);
        const TransformComponent& t = xf.get(e);
        u32 matIdx;
        if (en.routeHeld && en.heldMat != NONE) { // F16 R7 residual: drawn with the material it had (its desired one is checked below)
            if (en.heldMat >= materials_.size()) return fmt("entity %u: held material %u beyond the mirror", e, en.heldMat);
            if (en.matSlot != NONE) {
                if (en.matSlot >= matCap_ || matUsed[en.matSlot]) return fmt("entity %u: held material slot invalid or shared", e);
                if (en.heldMat != libRegion + en.matSlot) return fmt("entity %u: kept material slot %u is not the held material", e, en.matSlot);
                matUsed[en.matSlot] = 1;
                // The kept slot (its MaterialComponent removed while held) keeps its extension group and transform block until the
                // placement applies: owned here, as checkMaterial owns those of a live component.
                // R7 residual review 6: the material's group (a record held whole may not name it yet).
                if (const u32 got = matGroup_[en.heldMat]; got != NONE) {
                    const u32 g = got / MATERIAL_EXT_RECORDS;
                    const u32 named = materials_[en.heldMat].extensionIndex;
                    if (got % MATERIAL_EXT_RECORDS != 0 || g >= extHigh_ || (named != got && named != MATERIAL_EXTENSION_INVALID) || groupOwned[g])
                        return fmt("entity %u: kept material's extension group %u invalid or shared", e, g);
                    groupOwned[g] = 1;
                }
                if (const u32 blk = matTt_[en.heldMat]; blk != NONE) {
                    const u32 g = blk / MATERIAL_EXT_RECORDS;
                    if (blk % MATERIAL_EXT_RECORDS != 0 || g + MATERIAL_TT_GROUPS > extHigh_)
                        return fmt("entity %u: kept material's transform block %u invalid", e, blk);
                    for (u32 k = 0; k < MATERIAL_TT_GROUPS; ++k) {
                        if (groupOwned[g + k]) return fmt("entity %u: kept material's transform block %u shared", e, blk);
                        groupOwned[g + k] = 1;
                    }
                }
            }
            matIdx = en.heldMat;
        } else if (const MaterialComponent* mc = mat.tryGet(e)) {
            if (en.matSlot == NONE || en.matSlot >= matCap_) return fmt("entity %u: no persistent material", e);
            if (matUsed[en.matSlot]) return fmt("entity %u: material slot shared", e);
            matUsed[en.matSlot] = 1;
            matIdx = libRegion + en.matSlot;
            if (const std::string err = checkMaterial(matIdx, toGPUMaterial(*mc), mc->extension.get()); !err.empty())
                return fmt("entity %u: ", e) + err;
        } else {
            if (en.matSlot != NONE) return fmt("entity %u: stale per-entity material", e);
            matIdx = m.materialIndex < libRegion ? m.materialIndex : 0u;
        }
        const GPUInstance& gi = instances_[s];
        const u32 expFlags = m.flags | (x.neg ? INSTANCE_FLAG_MIRRORED : 0u) | INSTANCE_FLAG_VALID;
        if (gi.meshIndex != m.meshHandle || gi.materialIndex != matIdx || gi.flags != expFlags ||
            gi.generation != ecs.incarnation(e)) {
            return fmt("entity %u (slot %u): instance mesh/material/flags differ", e, s);
        }
        const bool computed = x.depth > 0 || x.motion; // matrix written by the GPU
        if (!computed && std::memcmp(gi.modelMatrix, &t.worldMatrix[0][0], sizeof(gi.modelMatrix)) != 0) {
            return fmt("entity %u (slot %u): model matrix differs from the ECS", e, s);
        }
        GPUTransformNode en2{};
        if (x.depth > 0) {
            const u32 ps = ent_[x.parent].slot;
            if (ps == NONE) return fmt("entity %u: parent %u not in the store", e, x.parent);
            en2 = makeNode(t, ps, x.depth);
            expChildren[ps].push_back(s);
            expMaxDepth = std::max(expMaxDepth, x.depth);
        }
        if (!sameBytes(nodes_[s], en2)) return fmt("entity %u (slot %u): node record differs", e, s);
        GPUMotion mm{};
        if (x.motion) {
            mm = makeMotion(mot.get(e), t);
            expMotion.push_back(s);
        }
        if (!sameBytes(motions_[s], mm)) return fmt("entity %u (slot %u): motion record differs", e, s);
    }

    // Materials: no stale per-entity records, emissive count.
    u32 emissive = 0;
    for (u32 i = 0; i < materials_.size(); ++i) {
        if (isEmissive(materials_[i])) ++emissive;
        if (i >= libRegion && !matUsed[i - libRegion] && !isZero(materials_[i])) return fmt("free material %u not zero", i);
    }
    if (emissive != emissiveCount_ || (emissive > 0) != (emissiveCount_ > 0)) return "emissive count differs";
    // F16 (ticket 06): the BLEND counts, by brute force over the materials and the valid slots.
    {
        if (materialUses_.size() != materials_.size() || heldBlend_.size() != materials_.size()) return "blend tables sized wrong";
        u32 blendMaterials = 0, blendedInstances = 0, held = 0;
        std::vector<u32> uses(materials_.size(), 0u);
        for (const GPUMaterial& m : materials_) blendMaterials += (m.flags & MATERIAL_FLAG_BLEND) ? 1u : 0u;
        for (const GPUInstance& gi : instances_) {
            if (!(gi.flags & INSTANCE_FLAG_VALID)) continue;
            if (gi.materialIndex >= materials_.size()) return fmt("instance with material %u beyond the library", gi.materialIndex);
            ++uses[gi.materialIndex];
            blendedInstances += (materials_[gi.materialIndex].flags & MATERIAL_FLAG_BLEND) ? 1u : 0u;
        }
        for (u8 h : heldBlend_) held += h ? 1u : 0u;
        if (blendMaterials != blendCount_) return "blend count differs";
        if (blendedInstances != blendedInstances_) return "blended instance count differs";
        if (uses != materialUses_) return "material use count differs";
        if (held != heldCount_) return "held blend count differs";
        // Review round 3 (L1): the stripped records, and nothing held while BLEND never arrives (no gate will open: a held delta would wait
        // for the whole run).  Routing is off without the Transparency module, so no routed rule holds either.
        if (stripBlend_.size() != materials_.size()) return "strip table sized wrong";
        u32 stripped = 0;
        for (u8 h : stripBlend_) stripped += h ? 1u : 0u;
        if (stripped != stripCount_) return "stripped blend count differs";
        if (blendNever_ && heldCount_ != 0u) return "BLEND never arrives, yet a BLEND add is held";
        if (blendNever_ && !routingEnabled_ && (heldRouteCount_ != 0u || !heldEntities_.empty() || !heldData_.empty()))
            return "BLEND never arrives and routing is off, yet a delta is held";
        // F16 R7 residual (generalised routed hold): the route holds and the held placements.
        if (heldRoute_.size() != materials_.size() || heldBits_.size() != materials_.size()) return "route hold tables sized wrong";
        u32 routeHeld = 0;
        for (u8 h : heldRoute_) routeHeld += h ? 1u : 0u;
        if (routeHeld != heldRouteCount_) return "held route count differs";
        u32 heldEnts = 0;
        for (u32 e = 0; e < ent_.size(); ++e) heldEnts += ent_[e].routeHeld ? 1u : 0u;
        if (heldEnts != heldEntities_.size()) return "held placement count differs";
        for (const u32 e : heldEntities_) {
            if (e >= ent_.size() || !ent_[e].routeHeld) return fmt("held placement %u not marked", e);
            const MeshInstanceComponent* m = mi.tryGet(e);
            if (!m || !xf.has(e) || !m->isVisible()) return fmt("held placement %u is not a visible instance", e);
            GPUMaterial want;
            if (const MaterialComponent* mc = mat.tryGet(e)) {
                want = toGPUMaterial(*mc);
                const MaterialDescription* desc = mc->extension.get();
                const u32 mask = storedFeatureMask(desc, scene.materialDescriptions());
                want.flags = (want.flags & ~(MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT)) | (mask << MATERIAL_FEATURE_SHIFT);
                if (desc && sceneDepthThickness(*desc)) want.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
                want.flags = (want.flags & ~(MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) | (desc ? ttFlagBits(false, *desc) : 0u);
                want.extensionIndex = mask != 0u ? 0u : MATERIAL_EXTENSION_INVALID;
            } else {
                want = materials_[m->materialIndex < libRegion ? m->materialIndex : 0u];
            }
            if (want.flags != ent_[e].heldFlags || pipelineFeatures(want) != ent_[e].heldFeatures)
                return fmt("held placement %u: desired record differs", e);
            // R7 residual review 4: coverage is decided against the exact union of the moment (the release of the whole set at the end of
            // the sync re-checks it); the held record is routed.
            // F16.46 (WP UNION): or an own blended record that moves the union (applyRouteHold's union rule).  Review round 2: or a
            // library placement held on the entity's own slot, whose freeing would move the union (applyRouteHold's heldFree).
            const bool heldOnOwnSlot = !ent_[e].heldOwn && ent_[e].matSlot != NONE && ent_[e].heldMat == libRegion_ + ent_[e].matSlot;
            if (!routed(want) && !(ent_[e].heldOwn && (want.flags & MATERIAL_FLAG_BLEND) != 0u) && !heldOnOwnSlot)
                return fmt("held placement %u: neither a routed record, an own blended one nor one held on its own slot", e);
            if (ent_[e].heldOwn != mat.has(e)) return fmt("held placement %u: own-record flag differs", e);
            const u32 slot = ent_[e].slot;
            if (ent_[e].heldMat == NONE ? slot != NONE : (slot == NONE || instances_[slot].materialIndex != ent_[e].heldMat))
                return fmt("held placement %u: drawn state differs", e);
        }
        // F16 (ticket 24): the raster-transport counts, by brute force over the valid slots.
        u32 rtInstances = 0, rtMaterials = 0;
        std::vector<u8> rtSeen(materials_.size(), 0);
        for (const GPUInstance& gi : instances_) {
            if (!(gi.flags & INSTANCE_FLAG_VALID) || !routed(materials_[gi.materialIndex])) continue;
            ++rtInstances;
            if (rtSeen[gi.materialIndex] == 0) {
                rtSeen[gi.materialIndex] = 1;
                ++rtMaterials;
            }
        }
        if (rtInstances != rtInstances_) return "raster-transport instance count differs";
        // F16 closure (OIT5, second review): the transparent-candidate count under the routing settings, by brute force over the valid
        // slots and straight from the predicate's clauses (blended, or transmissive and routable: scene thickness or route-all).
        u32 tcInstances = 0;
        for (const GPUInstance& gi : instances_) {
            if (!(gi.flags & INSTANCE_FLAG_VALID)) continue;
            const u32 f = materials_[gi.materialIndex].flags;
            const bool routable = routingEnabled_ && (f & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u &&
                                  ((f & MATERIAL_FLAG_SCENE_THICKNESS) != 0u || routeAll_);
            if ((f & MATERIAL_FLAG_BLEND) != 0u || routable) ++tcInstances;
        }
        if (tcInstances != tcInstances_) return "transparent-candidate instance count differs";
        if (rtMaterials != rtMaterials_) return "raster-transport material count differs";
        // F16 (ticket 27b): the routed volume count, by brute force over the valid slots.
        u32 rvInstances = 0;
        for (const GPUInstance& gi : instances_)
            if ((gi.flags & INSTANCE_FLAG_VALID) && routedVolume(materials_[gi.materialIndex])) ++rvInstances;
        if (rvInstances != rvInstances_) return "raster-volume instance count differs";
        // F16 (ticket 28): the liquid count, by brute force over the valid slots.
        u32 lqInstances = 0;
        for (const GPUInstance& gi : instances_)
            if ((gi.flags & INSTANCE_FLAG_VALID) && routedLiquid(materials_[gi.materialIndex])) ++lqInstances;
        if (lqInstances != lqInstances_) return "liquid instance count differs";
    }
    // F15.1: free and unowned extension groups are zero; the feature counters match the mirror.
    {
        std::vector<u8> freeSet(extHigh_, 0);
        for (u32 g : extFree_) {
            if (g >= extHigh_ || freeSet[g] || groupOwned[g]) return fmt("extension group %u: bad free list", g);
            freeSet[g] = 1;
        }
        for (u32 g : ttFree_) {
            if (g + MATERIAL_TT_GROUPS > extHigh_) return fmt("transform block %u: bad free list", g);
            for (u32 k = 0; k < MATERIAL_TT_GROUPS; ++k) {
                if (freeSet[g + k] || groupOwned[g + k]) return fmt("transform block %u: bad free list", g);
                freeSet[g + k] = 1;
            }
        }
        for (u32 g = 0; g < extHigh_; ++g) {
            if (!groupOwned[g] && !freeSet[g]) return fmt("extension group %u leaked", g);
            if (!groupOwned[g])
                for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k)
                    if (!isZero(ext_[g * MATERIAL_EXT_RECORDS + k])) return fmt("free extension group %u not zero", g);
        }
        if (ext_.size() != size_t(extCap_) * MATERIAL_EXT_RECORDS) return "extension buffer size";
        u32 counts[MATERIAL_FEATURE_COUNT] = {};
        for (const GPUMaterial& m : materials_) {
            const u32 bits = materialFeatureBits(m);
            for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f) counts[f] += (bits >> f) & 1u;
        }
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (counts[f] != featureCount_[f]) return fmt("feature %u count differs", f);
        // F16 R7: the visibility-path counters, the same brute force without the records routed to the raster transport.
        u32 visCounts[MATERIAL_FEATURE_COUNT] = {};
        for (const GPUMaterial& m : materials_) {
            if (routed(m)) continue;
            const u32 bits = materialFeatureBits(m);
            for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f) visCounts[f] += (bits >> f) & 1u;
        }
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (visCounts[f] != visFeatureCount_[f]) return fmt("visibility feature %u count differs", f);
    }

    // CSR.
    if (csrOffsets_.size() != size_t(slotEnd()) + 1) return "CSR offsets size";
    if (!csrOffsets_.empty() && csrOffsets_.back() != csrSlots_.size()) return "CSR slots size";
    for (u32 s = 0; s < slotEnd(); ++s) {
        if (csrOffsets_[s + 1] < csrOffsets_[s]) return "CSR offsets not monotonic";
        std::vector<u32> got(csrSlots_.begin() + csrOffsets_[s], csrSlots_.begin() + csrOffsets_[s + 1]);
        std::sort(got.begin(), got.end());
        std::sort(expChildren[s].begin(), expChildren[s].end());
        if (got != expChildren[s]) return fmt("CSR children of slot %u differ", s);
    }

    // Motion list.
    std::vector<u32> gotMotion = motionSlots_;
    std::sort(gotMotion.begin(), gotMotion.end());
    std::sort(expMotion.begin(), expMotion.end());
    if (gotMotion != expMotion) return "motion slot list differs";
    u32 maxDepth = 0;
    for (u32 d = 1; d < SCENE_MAX_LEVELS; ++d) {
        if (depthCount_[d] > 0) maxDepth = d;
    }
    if (maxDepth != expMaxDepth) return fmt("max depth %u != %u", maxDepth, expMaxDepth);
    return {};
}

// ===========================================================================
// Public API
// ===========================================================================

SceneStore::SceneStore() : impl_(std::make_unique<Impl>()) {}
SceneStore::~SceneStore() = default;

void SceneStore::clear() {
    impl_->resetState();
    impl_->refusals_ = 0;
    impl_->stats_ = SceneSyncStats{};
    impl_->csrRebuilds_ = 0;
    ++impl_->structureVersion_; // a rebuilt scene is a structure change for the host
}

void SceneStore::sync(ECS& ecs, const GpuScene& scene) { impl_->sync(ecs, scene); }
u32  SceneStore::refusals() const { return impl_->refusals_; }

std::span<const GPUInstance>      SceneStore::instances() const { return impl_->instances_; }
std::span<const GPUMaterial>      SceneStore::materials() const { return impl_->materials_; }
std::span<const GPUTransformNode> SceneStore::nodes() const { return impl_->nodes_; }
std::span<const GPUMotion>        SceneStore::motions() const { return impl_->motions_; }
std::span<const SceneBucket>      SceneStore::buckets() const { return impl_->buckets_; }
std::span<const GPUDrawBucket>    SceneStore::gpuBuckets() const { return impl_->gpuBuckets_; }
std::span<const u32>              SceneStore::commandBuckets() const { return impl_->commandBuckets_; }
std::array<SceneStore::ClassRange, SCENE_CULL_CLASSES> SceneStore::classRanges() const { return impl_->classRanges_; }
u32 SceneStore::commandCount() const { return static_cast<u32>(impl_->commandBuckets_.size()); }
u32 SceneStore::slotCapacity() const { return impl_->slotEnd(); }
u32 SceneStore::instanceCount() const { return impl_->liveCount_; }
std::span<const u32> SceneStore::motionSlots() const { return impl_->motionSlots_; }
std::span<const u32> SceneStore::childOffsets() const { return impl_->csrOffsets_; }
std::span<const u32> SceneStore::childSlots() const { return impl_->csrSlots_; }
std::span<const u32> SceneStore::dirtyRoots() const { return impl_->dirtyRoots_; }
std::span<const u32> SceneStore::wholeUploadRoots() const {
    Impl& m = *impl_;
    if (m.stats_.fullInstances) return m.dirtyRoots_; // the full copy listed every root with children (finish)
    m.wholeRoots_.assign(m.dirtyRoots_.begin(), m.dirtyRoots_.end());
    for (u32 s = 0; s < m.slotEnd(); ++s) {
        const u32 e = m.slotEntity_[s];
        if (e == NONE) continue;
        const Impl::Ent& en = m.ent_[e];
        // Motion parents: their own persistent queue expands them every frame.  rootStamp_ == frame_: already in dirtyRoots_.
        if (en.d.depth == 0 && en.liveChildren > 0 && en.motionParentPos == NONE && m.rootStamp_[s] != m.frame_)
            m.wholeRoots_.push_back(s);
    }
    return m.wholeRoots_;
}
std::span<const u32> SceneStore::motionParentSlots() const { return impl_->motionParentSlots_; }
u32 SceneStore::maxDepth() const {
    u32 d = 0;
    for (u32 i = 1; i < SCENE_MAX_LEVELS; ++i) {
        if (impl_->depthCount_[i] > 0) d = i;
    }
    return d;
}
bool SceneStore::hasEmissive() const { return impl_->emissiveCount_ > 0; }
void SceneStore::setBlendGate(bool open, u32 coveredUnion) {
    impl_->blendGateOpen_ = open;
    impl_->blendUnion_    = coveredUnion; // R7 residual review 4
}
u32 SceneStore::releasedPipelineUnion() const { return impl_->releasedUnion(); } // R7 residual review 4
void SceneStore::setRoutedBlendGate(bool open, u32 coveredUnion, bool coveredDepthCopy) { // F16 R7 (third closing review, item 4; residual)
    impl_->routedGateOpen_  = open;
    impl_->routedUnion_     = coveredUnion;
    impl_->routedDepthCopy_ = coveredDepthCopy;
}
bool SceneStore::transmissionRoutingEnabled() const { return impl_->routingEnabled_; }
void SceneStore::setTextureTransformDebug(u32 bits) { impl_->ttDebugBits_ = bits; }
u32 SceneStore::blendMaterialCount() const { return impl_->blendCount_; }
u32 SceneStore::blendedInstanceCount() const { return impl_->blendedInstances_; }
u32 SceneStore::heldBlendMaterialCount() const { return impl_->heldCount_; }
void SceneStore::setBlendNeverArrives(bool never) { // F16.46 (WP UNION) review round 3 (L1)
    if (impl_->blendNever_ == never) return;
    impl_->blendNever_ = never;
    if (impl_->built_) clear(); // every record is re-applied under the new setting by the next sync's build
}
bool SceneStore::blendNeverArrives() const { return impl_->blendNever_; }
u32 SceneStore::strippedBlendMaterialCount() const { return impl_->stripCount_; }
u32 SceneStore::strippedBlendInstanceCount() const {
    u32 n = 0;
    if (impl_->stripCount_ > 0u)
        for (size_t i = 0; i < impl_->stripBlend_.size(); ++i)
            if (impl_->stripBlend_[i]) n += impl_->materialUses_[i];
    return n;
}
u32 SceneStore::heldBlendInstanceCount() const {
    u32 n = 0;
    for (size_t i = 0; i < impl_->heldBlend_.size(); ++i)
        if (impl_->heldBlend_[i]) n += impl_->materialUses_[i];
    for (const u32 e : impl_->heldEntities_) // F16 R7 residual: a held placement of a blended record
        if ((impl_->ent_[e].heldFlags & MATERIAL_FLAG_BLEND) != 0u) ++n;
    return n;
}
// F16 R7 residual (generalised routed hold).
u32 SceneStore::heldRouteMaterialCount() const { return impl_->heldRouteCount_; }
u32 SceneStore::heldPlacementCount() const { return static_cast<u32>(impl_->heldEntities_.size()); }
u32 SceneStore::heldBlendPlacementCount() const { // R7 residual review 2
    u32 n = 0;
    for (const u32 e : impl_->heldEntities_) n += impl_->ent_[e].heldOwn && (impl_->ent_[e].heldFlags & MATERIAL_FLAG_BLEND) != 0u ? 1u : 0u;
    return n;
}
u32 SceneStore::heldEditCount() const { return impl_->heldCount_ + impl_->heldRouteCount_ + static_cast<u32>(impl_->heldEntities_.size()); }
bool SceneStore::materialHeld(u32 index) const { // R7 final review 2 (TEST)
    return index < impl_->heldBlend_.size() && (impl_->heldBlend_[index] != 0 || impl_->heldRoute_[index] != 0);
}
bool SceneStore::placementHeld(EntityID entity) const { return entity < impl_->ent_.size() && impl_->ent_[entity].routeHeld; }
std::string SceneStore::verifyPools() const { // R7 final review 2 (TEST): groups and transform blocks owned or free, exactly once
    const Impl& m = *impl_;
    std::vector<u8> state(m.extHigh_, 0); // 0 unseen, 1 owned, 2 free
    const auto mark = [&](u32 group, u32 count, u8 what, const char* who, u32 index) -> std::string {
        for (u32 g = group; g < group + count; ++g) {
            if (g >= state.size()) return fmt("pool: %s %u names group %u beyond the high-water mark %u", who, index, g, m.extHigh_);
            if (state[g] != 0) return fmt("pool: group %u %s twice (%s %u)", g, state[g] == what ? "listed" : "owned and free", who, index);
            state[g] = what;
        }
        return {};
    };
    for (u32 i = 0; i < m.matGroup_.size(); ++i)
        if (m.matGroup_[i] != NONE)
            if (std::string p = mark(m.matGroup_[i] / MATERIAL_EXT_RECORDS, 1u, 1u, "material group of", i); !p.empty()) return p;
    for (u32 i = 0; i < m.matTt_.size(); ++i)
        if (m.matTt_[i] != NONE)
            if (std::string p = mark(m.matTt_[i] / MATERIAL_EXT_RECORDS, MATERIAL_TT_GROUPS, 1u, "transform block of", i); !p.empty()) return p;
    for (const u32 g : m.extFree_)
        if (std::string p = mark(g, 1u, 2u, "free group", g); !p.empty()) return p;
    for (const u32 g : m.ttFree_)
        if (std::string p = mark(g, MATERIAL_TT_GROUPS, 2u, "free block", g); !p.empty()) return p;
    for (u32 g = 0; g < state.size(); ++g)
        if (state[g] == 0) return fmt("pool: group %u leaked (neither owned nor free)", g);
    return {};
}
u64 SceneStore::routeHoldEdits() const { return impl_->routeHoldEdits_; }
u64 SceneStore::heldAppliedCount() const { return impl_->heldApplied_; } // R7 residual review 7
void SceneStore::setDebugIgnoreDrawn(bool ignore) { impl_->debugIgnoreDrawn_ = ignore; } // R7 residual review 2's control
void SceneStore::setDebugUnrouteHeld(bool unroute) { impl_->debugUnrouteHeld_ = unroute; } // R7 residual review N1's control
void SceneStore::setDebugRebuildUnroute(bool unroute) { impl_->debugRebuildUnroute_ = unroute; } // R7 final review 2's control
u64 SceneStore::routeHoldPlacements() const { return impl_->routeHoldPlacements_; }
u32 SceneStore::heldFeatureUnion() const {
    const Impl& m = *impl_;
    u32 u = 0;
    if (m.heldCount_ + m.heldRouteCount_ > 0u)
        for (size_t i = 0; i < m.heldBits_.size(); ++i)
            if (m.heldBlend_[i] || m.heldRoute_[i]) { // R7 residual review 3: the texture-transform marker of the held flags too
                GPUMaterial desired{};
                desired.flags = m.heldBits_[i];
                u |= Impl::pipelineFeatures(desired);
            }
    for (const u32 e : m.heldEntities_) u |= m.ent_[e].heldFeatures;
    return u;
}
u32 SceneStore::heldRouteInstanceCount() const {
    const Impl& m = *impl_;
    u32 n = 0;
    if (m.heldRouteCount_ > 0u)
        for (size_t i = 0; i < m.heldRoute_.size(); ++i)
            if (m.heldRoute_[i] && !m.transparentCandidate(m.materials_[i])) n += m.materialUses_[i];
    for (const u32 e : m.heldEntities_) // blended ones: heldBlendInstanceCount
        if ((m.ent_[e].heldFlags & MATERIAL_FLAG_BLEND) == 0u) ++n;
    return n;
}
u32 SceneStore::pendingRasterVolumeInstances() const {
    const Impl& m = *impl_;
    if (!m.routingEnabled_) return 0;
    u32 n = 0;
    if (m.heldCount_ + m.heldRouteCount_ > 0u)
        for (size_t i = 0; i < m.heldBits_.size(); ++i)
            if ((m.heldBlend_[i] || m.heldRoute_[i]) && m.materialUses_[i] > 0u && !m.routedVolume(m.materials_[i]) && m.routedVolume(m.desiredRecord(static_cast<u32>(i))))
                n += m.materialUses_[i];
    for (const u32 e : m.heldEntities_) {
        const Impl::Ent& en = m.ent_[e];
        if (en.heldRouted && rasterTransportVolumeBoundary(en.heldFlags) && (en.heldMat == NONE || !m.routedVolume(m.materials_[en.heldMat]))) ++n;
    }
    return n;
}
void SceneStore::requestFullUpload() { impl_->fullRequested_ = true; } // F16 closure (OIT5, third review item 1)
bool SceneStore::fullUploadRequested() const { return impl_->fullRequested_; } // fifth review item 4
void SceneStore::setTransmissionRouting(bool enabled, bool routeAll) {
    if (impl_->routingEnabled_ == enabled && impl_->routeAll_ == routeAll) return;
    impl_->routingEnabled_ = enabled;
    impl_->routeAll_       = routeAll;
    impl_->recountRouting(); // F16 closure (OIT5, third review item 2): a change after a build recounts B and the routed counts
}
u32 SceneStore::rasterTransportInstances() const { return impl_->rtInstances_; }
u32 SceneStore::transparentCandidateInstances() const { return impl_->tcInstances_; } // F16 closure (OIT5, review R1)
u32 SceneStore::rasterTransportMaterials() const { return impl_->rtMaterials_; }
u32 SceneStore::rasterVolumeInstances() const { return impl_->rvInstances_; } // F16 (ticket 27b)
u32 SceneStore::liquidInstances() const { return impl_->lqInstances_; } // F16 (ticket 28)
bool SceneStore::routedToRasterTransport(u32 index) const {
    return index < impl_->materials_.size() && impl_->routed(impl_->materials_[index]);
}
bool SceneStore::transmissionRouteAll() const { return impl_->routingEnabled_ && impl_->routeAll_; }
u32 SceneStore::pendingRasterTransportInstances() const {
    const Impl& m = *impl_;
    if (m.heldCount_ + m.heldRouteCount_ + m.heldEntities_.size() == 0u || !m.routingEnabled_) return 0;
    u32 n = 0;
    for (size_t i = 0; i < m.heldBlend_.size(); ++i) { // F16 R7 residual: every held record, with its desired ROUTE_FORM_BITS
        if (!(m.heldBlend_[i] || m.heldRoute_[i]) || m.materialUses_[i] == 0u) continue;
        if (!m.routed(m.materials_[i]) && m.routed(m.desiredRecord(static_cast<u32>(i)))) n += m.materialUses_[i];
    }
    for (const u32 e : m.heldEntities_) { // a held placement's record is routed: pending unless drawn routed already
        const Impl::Ent& en = m.ent_[e];
        if (!en.heldRouted) continue; // F16.46 (WP UNION): an own blended placement held because it moves the union
        if (en.heldMat == NONE || !m.routed(m.materials_[en.heldMat])) ++n;
    }
    return n;
}
bool SceneStore::textureTransformInUse() const { return impl_->ttCount_ > 0; }
bool SceneStore::vertexColorInUse() const { return impl_->vertexColors_; }
u32 SceneStore::featureUnion() const {
    u32 u = 0;
    for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
        if (impl_->featureCount_[f] > 0) u |= 1u << f;
    return u;
}
u32 SceneStore::visibilityFeatureUnion() const {
    u32 u = 0;
    for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
        if (impl_->visFeatureCount_[f] > 0) u |= 1u << f;
    return u;
}
u32 SceneStore::lobeFeatureUnion(bool reflections, bool denoiser) const {
    const u32 all = featureUnion();
    if (reflections && denoiser && (all & LOBE_GUIDE_RESOLVED_FEATURES) != 0u) return all; // the specular denoiser's lobe kernels need the guide
    return visibilityFeatureUnion() != 0u ? all : 0u; // all or nothing: no specialisation the full union does not already request
}
bool SceneStore::volumetricSubsurface() const {
    if ((featureUnion() & MATERIAL_FEATURE_SUBSURFACE) == 0u) return false;
    for (const GPUMaterial& m : impl_->materials_) {
        if (!(materialFeatureBits(m) & MATERIAL_FEATURE_SUBSURFACE) || m.extensionIndex == MATERIAL_EXTENSION_INVALID ||
            size_t(m.extensionIndex) + 2 >= impl_->ext_.size())
            continue;
        GPUMaterialExt2 e2;
        std::memcpy(&e2, &impl_->ext_[m.extensionIndex + 2], sizeof(e2));
        if (e2.mode == 1u && (e2.weight > 0.0f || e2.weightTex != INVALID_TEXTURE_INDEX)) return true;
    }
    return false;
}
u32 SceneStore::extensionGroups() const { return impl_->extHigh_; }
u32 SceneStore::extensionGroupCapacity() const { return impl_->extCap_; }
std::span<const GPUMaterialExtRecord> SceneStore::extensions() const { return impl_->ext_; }

u32 SceneStore::slotOf(EntityID entity) const {
    return entity < impl_->ent_.size() ? impl_->ent_[entity].slot : NONE;
}
u32 SceneStore::materialIndexOf(EntityID entity) const {
    const u32 s = slotOf(entity);
    return s == NONE ? NONE : impl_->instances_[s].materialIndex;
}
u64 SceneStore::csrRebuildCount() const { return impl_->csrRebuilds_; }

std::span<const GPUDeltaRecord> SceneStore::instanceDeltas() const { return impl_->instRecs_; }
std::span<const GPUDeltaRecord> SceneStore::materialDeltas() const { return impl_->matRecs_; }
std::span<const GPUDeltaRecord> SceneStore::extensionDeltas() const { return impl_->extRecs_; }
bool SceneStore::materialsChanged() const {
    const SceneSyncStats& st = impl_->stats_;
    return st.fullMaterials || st.fullExtensions || !impl_->matRecs_.empty() || !impl_->extRecs_.empty();
}
std::span<const GPUDeltaRecord> SceneStore::nodeDeltas() const { return impl_->nodeRecs_; }
std::span<const GPUDeltaRecord> SceneStore::motionDeltas() const { return impl_->motRecs_; }
const SceneSyncStats& SceneStore::stats() const { return impl_->stats_; }
u64 SceneStore::structureVersion() const { return impl_->structureVersion_; }

std::string SceneStore::verifyAgainstEcs(const ECS& ecs, const GpuScene& scene) const {
    return impl_->verify(ecs, scene);
}

} // namespace phosphor
