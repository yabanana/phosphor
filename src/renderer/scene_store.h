#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_extract.h" // CullClass

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace phosphor {

class ECS;
class GpuScene;

// ---------------------------------------------------------------------------
// SceneStore -- CPU mirror of the persistent GPU scene (F5.1).  Portable.
//
// Instances live in stable SLOTS grouped by draw bucket = (cull class, mesh),
// buckets sorted by (class, mesh): the canonical draw order of both
// submission paths is (class, mesh, slot), so --gpu-driven off and on give
// the same image (D2).  Each bucket owns a contiguous slot region with
// capacity (25% slack, at least 64); a removal leaves a hole, an add takes a
// hole of the bucket or the next free slot of its region; a full region
// without holes relocates the bucket
// to the end of the slot space with twice the capacity (a STRUCTURE change,
// counted, never expected in measured frames).  Slack slots have
// GPUInstance::flags without INSTANCE_FLAG_VALID.  A removal leaves a HOLE
// (a zeroed slot, reused by the next add to the bucket) instead of moving
// another instance: churn moves no slot, so it never touches the motion list
// or the hierarchy CSR (no structure change, bytes proportional to changes).
//
// sync() consumes the ECS change lists (scene/ecs.h): its cost is
// O(changed), never O(instances), except the first sync after clear() (a
// full build) and structure changes.  It produces this frame's delta records
// (GPUDeltaRecord, applied by kernel scene_scatter) for the instance,
// material, node and motion buffers, or asks for a full copy of a buffer
// when more than 1/8 of it changed (D1: one memcpy beats scattered records).
//
// Materials: the GpuScene library first (indices unchanged), then one
// persistent material per entity with a MaterialComponent, allocated once
// (free list) and re-sent only when the component changes.
//
// Material extensions (F15.1): an extended material (one with an active
// feature) owns a fixed group of MATERIAL_EXT_RECORDS records in a separate
// buffer (extensions(), GPUMaterial::extensionIndex = first record, feature
// bits in GPUMaterial::flags).  The group is allocated when the material first
// becomes extended (a counted structure change, never per frame) and kept
// while the material lives, so toggling features rewrites records but never
// reallocates; its records are produced by packMaterialExtensions from the
// library description (GpuScene::materialDescriptions) or the entity's
// MaterialComponent::extension and travel as deltas exactly like materials.
// featureUnion() is the OR of the feature bits of the live materials; visibilityFeatureUnion() (F16 R7) leaves out the materials
// routed to the raster transport.
//
// Hierarchy (F5.2): an entity with a HierarchyComponent is a child: its
// slot has a GPUTransformNode (TransformComponent::local, parent slot,
// depth) and its world matrix is computed on the GPU; the store keeps the CSR
// child lists in slot space and, per frame, the dirty roots (queue 0): roots
// whose world matrix changed this frame (CPU delta or procedural motion) and
// that have children.  The cull class of a child comes from the product of the
// determinant signs along its chain (the CPU decides the bucket, the GPU never
// reads back).
//
// Motion (F5.6): roots with a MotionComponent get a GPUMotion record (base =
// TransformComponent::local) and are listed in motionSlots(); the
// GPU writes their world matrix every frame (scene_motion).
// ---------------------------------------------------------------------------

// Placeholders (F5.2/F5.6): the GPUInstance::modelMatrix of a child or of a
// motion root in the mirror (and in delta records / full copies) is the
// IDENTITY matrix; the GPU overwrites it (scene_hier_level / scene_motion).
// Whenever such a slot's record is written or moved, its parent is listed in
// dirtyRoots() (and a full instance copy lists every root with children).
// A slot that becomes a plain root is written even when its record equals the
// placeholder: the GPU still holds the matrix it computed.
// Empty buckets are kept (their ICB command draws nothing) so a bucket
// emptied and refilled does not change the command layout.

struct SceneBucket {
    u32       mesh = 0;
    CullClass cull = CullClass::Back;
    u32       firstSlot = 0;
    u32       capacity  = 0;
    u32       count     = 0; // live instances
    u32       used      = 0; // slots [firstSlot, firstSlot + used) hold the live instances and the
                             // holes left by removals (zeroed records, reused first): never drawn
    u32       command   = 0; // ICB command index
};

/// What one sync() produced (report "scene" object, panel).
struct SceneSyncStats {
    u32  instances       = 0; // live instances
    u32  slots           = 0; // slot capacity
    u32  buckets         = 0;
    u32  materials       = 0;
    u32  instanceRecords = 0; // delta records written this frame, per buffer
    u32  materialRecords = 0;
    u32  extensionRecords = 0; // extension delta records this frame
    u32  nodeRecords     = 0;
    u32  motionRecords   = 0;
    u32  dirtyRoots      = 0;
    bool fullInstances   = false; // whole buffer copied this frame
    bool fullMaterials   = false;
    bool fullExtensions  = false;
    bool fullNodes       = false;
    bool fullMotions     = false;
    bool structure       = false; // bucket table / CSR / motion list / capacity changed
    bool csrRebuilt      = false; // hierarchy-related slots moved: the CSR was recomputed (O(slots))
    bool motionParentsChanged = false; // motionParentSlots() differs from the previous sync
    bool forcedFull      = false; // F16 closure (OIT5, third review item 1): the whole mirror, requested by requestFullUpload()
    /// F16 closure (OIT5, fourth review item 2): this sync's OWN instance or material changes (a build, a capacity change, a dirty
    /// instance or material) -- false for a forced full that carries nothing new; the engine's RT proxy rescan reads it.  On a sync
    /// without a forced full it equals "fullInstances || fullMaterials || instance records || material records".
    bool instancesOrMaterialsChanged = false;
    /// F16 closure (OIT5, fifth review item 3): this sync's OWN structure change (bucket table / CSR / motion list / capacity, or
    /// its own build) -- `structure` without a forced full's override.  The engine counts it as a structure change, for an
    /// unacquired sync too, so scene.structure_changes does not depend on dropped drawables; `structure` (what consumers
    /// re-read) stays true on a forced full.
    bool ownStructure = false;
    u64  uploadBytes     = 0;     // bytes the CPU must write this frame (records + full copies + structure)

    /// The report and panel count scene deltas separately from extension uploads.
    [[nodiscard]] u32 deltaRecords() const { return instanceRecords + materialRecords + nodeRecords + motionRecords; }

    /// F16 closure (OIT5, fourth review item 2): this sync produced something the GPU must receive -- delta records, a full
    /// buffer, structure, the motion-parent queue or dirty roots.  An unacquired iteration requests the next full upload only
    /// then: a static scene behind a hidden window never forces one (no structure change, no history reset).
    [[nodiscard]] bool hasGpuWork() const {
        return instanceRecords + materialRecords + extensionRecords + nodeRecords + motionRecords > 0 || dirtyRoots > 0 ||
               fullInstances || fullMaterials || fullExtensions || fullNodes || fullMotions || structure || motionParentsChanged;
    }
};

/// F16 R7 (review finding 2): the lobe guide's existence is monotonic within a scene load.  Once the guide's union has been non-zero in an
/// epoch (DirectLightingPasses: the frame's scene epoch, which a scene load or rebuild changes) the guide stays allocated and its union is
/// featureUnion() (the pre-R7 configuration) until the epoch changes: a material routed at run time never releases the guide and never
/// switches its producers; a guide that appears at run time (0 -> non-zero) is the counted structure change of the host (allocation,
/// graph rebuild).  Portable: tests/test_visibility_feature_union.cpp.
struct LobeGuideLatch {
    /// The guide's union this frame without changing the state (`lobeUnion` = SceneStore::lobeFeatureUnion, `fullUnion` = featureUnion).
    [[nodiscard]] u32 peek(u32 lobeUnion, u32 fullUnion) const { return latched ? fullUnion : lobeUnion; }
    /// The frame's update: a new epoch drops the latch first; a non-zero union latches it.
    u32 update(u64 frameEpoch, u32 lobeUnion, u32 fullUnion) {
        if (frameEpoch != epoch) {
            epoch   = frameEpoch;
            latched = false;
        }
        const u32 u = peek(lobeUnion, fullUnion);
        if (u != 0u) latched = true;
        return u;
    }
    /// The guide stays allocated (even while its union is 0: every material lost its features at run time).
    [[nodiscard]] bool keepsGuide() const { return latched; }
    u64 epoch = ~0ull;
    bool latched = false;
};

/// F16 R7 (second review, finding 1): what DirectLightingPasses::reserveGuide does with the guide's backing this frame, from the latch's
/// union `mask`, LobeGuideLatch::keepsGuide(), the records the guide has (`capacity`, 0 = none) and the frame's backing `pixels`.
/// A latched guide whose union became 0 (every material lost its features at run time) is kept AND still grows with the backing: it stays
/// bound (DI_LOBE_GUIDE_BOUND, the forward receivers' slots 11/12 with the frame's width), so the receiver pack indexes it with the
/// new size (lobeGuide[y * width + x]).  Allocate (no backing yet) is the only case that can be a
/// run-time activation (the latch's 0 -> non-zero); Grow is a resize reallocation.  Portable: tests/test_visibility_feature_union.cpp.
enum class LobeGuideAction : u8 { Keep, Release, Allocate, Grow };
[[nodiscard]] inline LobeGuideAction lobeGuideAction(u32 mask, bool keepsGuide, u64 capacity, u64 pixels) {
    if (mask == 0u && !keepsGuide) return capacity != 0u ? LobeGuideAction::Release : LobeGuideAction::Keep;
    if (capacity == 0u) return mask != 0u ? LobeGuideAction::Allocate : LobeGuideAction::Keep; // latched, union gone before the first allocation
    return pixels > capacity ? LobeGuideAction::Grow : LobeGuideAction::Keep;
}

class SceneStore {
public:
    struct ClassRange {
        u32 firstCommand = 0;
        u32 commandCount = 0; // buckets of the class + 1 sentinel
    };

    SceneStore();
    ~SceneStore();
    SceneStore(const SceneStore&) = delete;
    SceneStore& operator=(const SceneStore&) = delete;

    /// Drop everything (bench switch); the next sync() rebuilds from the ECS.
    void clear();

    /// Apply this frame's ECS changes (then the caller clears the ECS change
    /// lists with ECS::endFrame()).  `scene` gives the mesh infos and the
    /// material library.
    void sync(const ECS& ecs, const GpuScene& scene);

    /// Refused references since the last clear(); the first one is logged.
    [[nodiscard]] u32 refusals() const;

    /// F16 closure (OIT5, third review item 1): the next sync() sends the whole mirror -- every full* flag, structure (bucket
    /// tables, CSR, motion list), the motion-parent queue and the dirty roots of every hierarchy -- as the first sync after a
    /// build does.  For a sync whose deltas never reached the GPU (Engine::frame without a drawable): the next sync clears
    /// them, so only a whole upload makes the GPU mirror equal to this one again.  One-off: the request is consumed by the next
    /// sync (stats().forcedFull), uploaded like any full upload (stats().structure, uploadBytes) but not an own structure
    /// change (stats().ownStructure: fifth review item 3).
    void requestFullUpload();
    /// F16 closure (OIT5, fifth review item 4): a whole upload is pending -- the next sync() is a forced full
    /// (RtProxyTransitionCheck defers its edit to a sync that takes the delta path).
    [[nodiscard]] bool fullUploadRequested() const;

    /// F16 (ticket 06, directive R7): the BLEND gate, open by default.  While it is closed an edit that would newly set
    /// MATERIAL_FLAG_BLEND on a material is held: the mirror record (and so the GPU record) stays without the bit and
    /// heldBlendMaterialCount() counts the material.  Opening the gate applies every held edit in the next sync() (the
    /// material is marked dirty in that sync).  Closing it never touches an applied record.  Materials present at a build
    /// follow the gate state at build.  The setting is kept across clear() and rebuilds; this stores the state only.
    /// R7 residual review 4: `coveredUnion` is the pipeline feature union whose forms the gate found final (~0u: every union): a newly
    /// blended delta applies only when the exact union it leaves is that one, and the held set only as a whole (releasedPipelineUnion).
    void setBlendGate(bool open, u32 coveredUnion = ~0u);
    /// R7 residual review 4: the exact pipeline feature union once every held delta applies (held records' desired records, held
    /// placements' own records, the own slots a held placement keeps until it applies): the union both halves are given as covered.
    /// pipelineFeatureUnion() while nothing is held.  A sync applies the held deltas all at once (when both halves cover this union, the
    /// depth copy is final for a routed volume and the BLEND gate is open for a newly blended record) or none of them at its end;
    /// before that, and after the sync's own changes, every held delta is also re-decided alone, applied only when the exact union it
    /// leaves is covered.
    [[nodiscard]] u32 releasedPipelineUnion() const;
    /// F16 R7 (third closing review, item 4; residual review: generalised): the routed half of the gate, open and covering everything by
    /// default.  `open`: the routed gate value's forms (kernels, lit pair, pyramid) and the TRANSPARENCY_BLEND ones are final
    /// for the pipeline feature union `coveredUnion`; `coveredDepthCopy`: the opaque depth copy's pipeline is final.  A routed record is
    /// covered when the half is open, the exact pipeline union its delta leaves is `coveredUnion` (R7 residual review 4; ~0u covers every
    /// union; a build compares the record's own bits, the union being partial) and, for a volume boundary, `coveredDepthCopy` holds.  Every sync delta that would add a routed form the half does not cover is held:
    ///   - an edit of a used material that would make it routed, a routed volume boundary, or give a routed record new pipeline bits
    ///     (transmission, a scene thickness or a volume added, a new BLEND bit on a transmissive record): the record keeps its previous
    ///     BLEND, SCENE_THICKNESS and feature bits (a new BLEND bit counts in heldBlendMaterialCount, any other edit in
    ///     heldRouteMaterialCount), so its instances keep their previous route and the feature union does not move;
    ///   - a placement on a routed record that is not the material the entity is drawn with (a new or newly visible instance, an entity
    ///     created with its own routed material, an instance moved to a routed material, a run-time rebuild): a new instance is not
    ///     inserted (its children wait with it), a moved one keeps its previous material (heldPlacementCount).
    /// R7 residual review 1: whichever half holds it, a held edit that adds a routed form keeps ALL its previous ROUTE_FORM_BITS (a new
    /// BLEND bit the closed BLEND gate holds included), and an entity's own blended routed record is not placed while the BLEND gate is
    /// closed: no part of a held edit moves the feature union or the route.  R7 residual review 6: such an edit is held whole (its record,
    /// extension group and transform block keep their previous content; the desired ones are written at the apply).
    /// Un-routing edits never add a routed form: never held.  Held deltas are re-decided every sync and pending
    /// (pendingRasterTransportInstances, pendingRasterVolumeInstances, heldFeatureUnion), so the gate bits become routed and the engine's
    /// lanes request the target's pipelines.  Stores the state only, a setting like setBlendGate (an engine load opens it: R7 residual).
    void setRoutedBlendGate(bool open, u32 coveredUnion = ~0u, bool coveredDepthCopy = true);
    /// F16 R7 (third closing review, item 4): setTransmissionRouting's `enabled`.
    [[nodiscard]] bool transmissionRoutingEnabled() const;

    /// F16 (ticket 24): transmission routing.  `enabled` (visibility path and --transparency on) makes the store count raster-transport
    /// instances (renderer/transmission_route.h rasterTransportMaterial on the APPLIED mirror record); `routeAll` is --transmission raster
    /// with the route on (the effective Raster transport).  A setting like the BLEND gate: kept across clear() and rebuilds; the counts
    /// follow every later instance and material write, and a change of the setting recounts them (transparentCandidateInstances
    /// included: F16 closure, OIT5 third review item 2).  Default: disabled (every count 0).
    void setTransmissionRouting(bool enabled, bool routeAll);

    /// Battery decision D10 (--debug-transparency-corrupt tt-gradient): TT_DEBUG_* bits OR-ed into the slot mask of every texture-transform
    /// block (packTextureTransforms), so the transformed branch of sampleSlot runs its injected defect.  A setting like the BLEND gate: kept
    /// across clear() and rebuilds, set before the build; default 0 (the product bytes).
    void setTextureTransformDebug(u32 bits);

    // --- Mirror (slot space; what the GPU buffers must hold) -------------------
    [[nodiscard]] std::span<const GPUInstance>      instances() const;  // slotCapacity()
    [[nodiscard]] std::span<const GPUMaterial>      materials() const;
    /// F15.1: extension records (extensionGroupCapacity() * MATERIAL_EXT_RECORDS).
    [[nodiscard]] std::span<const GPUMaterialExtRecord> extensions() const;
    [[nodiscard]] std::span<const GPUTransformNode> nodes() const;      // slotCapacity(); unused for roots
    [[nodiscard]] std::span<const GPUMotion>        motions() const;    // slotCapacity(); unused without motion
    [[nodiscard]] std::span<const SceneBucket>      buckets() const;    // sorted by (cull, mesh)
    [[nodiscard]] std::span<const GPUDrawBucket>    gpuBuckets() const; // same order, GPU layout
    /// Per ICB command: bucket index, or ~0u for the sentinel ending a class range.
    [[nodiscard]] std::span<const u32>              commandBuckets() const;
    [[nodiscard]] std::array<ClassRange, SCENE_CULL_CLASSES> classRanges() const;
    [[nodiscard]] u32 commandCount() const;
    [[nodiscard]] u32 slotCapacity() const;
    [[nodiscard]] u32 instanceCount() const;
    /// Slots whose world matrix the GPU computes from a GPUMotion.
    [[nodiscard]] std::span<const u32> motionSlots() const;
    // Evaluate the current mirror in slot order with exactly the phases sent to the GPU.
    void evaluateWorlds(std::span<const float, SCENE_MOTION_CLASSES * 2> phases, std::vector<float>& worlds) const;
    /// CSR of children in slot space: children of slot s are
    /// childSlots()[childOffsets()[s] .. childOffsets()[s + 1]).
    [[nodiscard]] std::span<const u32> childOffsets() const; // slotCapacity() + 1
    [[nodiscard]] std::span<const u32> childSlots() const;
    /// Parents whose descendants must be recomputed this frame because of a
    /// CPU change (GPU queue 0).  Motion roots with children are NOT listed:
    /// they move every frame and are expanded from motionParentSlots().
    [[nodiscard]] std::span<const u32> dirtyRoots() const;
    /// F16 closure (OIT5, sixth review item 2): queue 0 of a frame whose GPU instance buffer was just written whole by
    /// GpuSceneBuffers::loadAll (bench switch, reallocation, forced full, staging threshold), which overwrote every child's world
    /// matrix with its placeholder: dirtyRoots() followed by every other non-motion root with live children (slot order, no
    /// duplicate).  After a full instance copy dirtyRoots() already lists them all and is returned as is.  O(slots).
    [[nodiscard]] std::span<const u32> wholeUploadRoots() const;
    /// Slots of the motion roots that have children (a persistent GPU queue,
    /// re-sent only when stats().motionParentsChanged).
    [[nodiscard]] std::span<const u32> motionParentSlots() const;
    [[nodiscard]] u32 maxDepth() const; // 0 = no hierarchy
    /// True if any material is emissive (forward variant selection).
    [[nodiscard]] bool hasEmissive() const;
    /// F16 (ticket 06): live materials (library included) whose mirror record has MATERIAL_FLAG_BLEND applied.  For the support
    /// report and verify only: never a presence fact.
    [[nodiscard]] u32 blendMaterialCount() const;
    /// F16 (ticket 06): valid instance slots whose material has the BLEND bit applied.  THE presence fact of the transparency
    /// work ("referenced blended instances, not library entries"); a held edit (gate closed) counts nothing.
    [[nodiscard]] u32 blendedInstanceCount() const;
    /// F16 (ticket 06): materials whose BLEND edit is held back by the closed gate.
    [[nodiscard]] u32 heldBlendMaterialCount() const;
    /// F16.46 (WP UNION) review round 3 (L1): BLEND never arrives -- the engine has no Transparency module (--transparency off, the legacy
    /// forward path: ticket 06's whole-run rule, no BLEND form is ever drawn).  Every record then applies without MATERIAL_FLAG_BLEND at
    /// once, the rest of its edit included, and nothing waits for the bit: no delta is held for it (heldEditCount() stays 0 -- the gate
    /// states are not read for the bit, no union or bit rule keyed by a BLEND add holds a record or a placement; routing is off without
    /// the module, so no routed rule holds either; verify checks both).  The stripped records are counted apart
    /// (strippedBlendMaterialCount, strippedBlendInstanceCount: the report's held_blend_materials_last and the opaque-blend warning add
    /// them).  A setting kept across clear(); a change after a build clears the store (the next sync builds under it).  Off by default.
    void setBlendNeverArrives(bool never);
    [[nodiscard]] bool blendNeverArrives() const;
    [[nodiscard]] u32 strippedBlendMaterialCount() const;
    [[nodiscard]] u32 strippedBlendInstanceCount() const;
    /// F16 (ticket 06): valid instance slots that reference a held material (computed on demand).  F16 R7 residual: plus the held
    /// placements of a blended record.
    [[nodiscard]] u32 heldBlendInstanceCount() const;
    /// F16 R7 residual (setRoutedBlendGate): used materials whose routed edit (not a new BLEND bit) is held; held placements; their sum
    /// with heldBlendMaterialCount (THE held count of the engine: held frames, applies, the late rigs).
    [[nodiscard]] u32 heldRouteMaterialCount() const;
    [[nodiscard]] u32 heldPlacementCount() const;
    /// R7 residual review 2: the held placements whose own record is blended (a blended material that does not exist yet).
    [[nodiscard]] u32 heldBlendPlacementCount() const;
    [[nodiscard]] u32 heldEditCount() const;
    /// F16 R7 final review 2 (TEST: the randomized hold invariants): material `index`'s edit is held (a BLEND or routed hold); entity
    /// `entity` is a held placement (not drawn, or drawn with the material it was drawn with).
    [[nodiscard]] bool materialHeld(u32 index) const;
    [[nodiscard]] bool placementHeld(EntityID entity) const;
    /// F16 R7 final review 2 (TEST): the extension pool's balance -- every group and transform block handed out is owned by exactly one
    /// material or free exactly once (no leak, no double free, no shared group).  Empty when consistent, else the first problem.
    [[nodiscard]] std::string verifyPools() const;
    /// F16 R7 residual: the routed holds started so far (material edits, placements): the report's counters, never reset.
    [[nodiscard]] u64 routeHoldEdits() const;
    /// F16 R7 residual review 7: the held deltas (a BLEND or routed material edit, a placement) a sync started with and ended applied --
    /// the record, or the material the placement draws, carries the desired ROUTE_FORM_BITS -- summed over the run, never reset.  A hold
    /// ended by a destroy, a freed own slot, a revert or a superseding edit is not an apply (BlendGateCounters::sync).
    [[nodiscard]] u64 heldAppliedCount() const;
    /// F16 R7 residual review 2 (TEST, --debug-transparency-corrupt drawn-held): ignore what is drawn -- no drawn cover of a routed delta,
    /// a run-time rebuild re-holds every BLEND bit.  A setting (kept across clear() and rebuilds); false in every product run.
    void setDebugIgnoreDrawn(bool ignore);
    /// F16 R7 residual review N1 (TEST, --debug-transparency-corrupt held-unroute): a held BLEND add that adds no routed form strips BLEND
    /// alone even when the drawn record is routed (the state before the fix).  A setting (kept across clear() and rebuilds).
    void setDebugUnrouteHeld(bool unroute);
    /// F16 R7 final review 2 (TEST, --debug-transparency-corrupt rebuild-unroute): a run-time rebuild restores the drawn record only for
    /// an edit held whole against the stripped base (N1's routed term lost in a rebuild: the state before the fix).  A setting.
    void setDebugRebuildUnroute(bool unroute);
    [[nodiscard]] u64 routeHoldPlacements() const;
    /// F16 R7 residual: the pipeline bits (feature bits, texture-transform marker) of the held desired records and placements: the engine
    /// requests and waits for the routed and BLEND forms of pipelineFeatureUnion() | heldFeatureUnion().
    [[nodiscard]] u32 heldFeatureUnion() const;
    /// F16 R7 residual: instances a held route edit or a held placement of a record without BLEND adds to the transparent candidates
    /// (blended ones: heldBlendInstanceCount), for OIT5's order bound.
    [[nodiscard]] u32 heldRouteInstanceCount() const;
    /// F16 R7 residual: instances that become routed volume boundaries once the held deltas apply (the opaque depth copy's prewarm).
    [[nodiscard]] u32 pendingRasterVolumeInstances() const;
    /// F16 closure (OIT5, second review, item 1(b)): valid instance slots whose APPLIED material can be a transparent candidate under
    /// the routing settings (renderer/transparent_candidates.h candidateTransparentRouted: blended, or transmissive and routable).
    /// candidateTransparent implies that predicate for every list-bits value the routing settings produce, so this bounds the
    /// transparent slots of any frame whatever its kernels' bits or the gate (a held edit counts once applied); an unrouted
    /// transmissive instance is not counted.  O(1), checked by brute force in the consistency check (verifyAgainstEcs).
    [[nodiscard]] u32 transparentCandidateInstances() const;
    /// F16 (ticket 24): valid instance slots whose material is a raster-transport material (0 while routing is disabled).  THE presence
    /// fact of the routed path (list, Transparency pass, pyramid).
    [[nodiscard]] u32 rasterTransportInstances() const;
    /// F16 (ticket 24): raster-transport materials referenced by at least one valid instance slot (library or entity materials).
    [[nodiscard]] u32 rasterTransportMaterials() const;
    /// F16 (ticket 27b): valid instance slots whose material is a raster-transport material AND a volume boundary (TRANSMISSION and
    /// VOLUME in its applied feature bits; renderer/raster_transport_math.h rasterTransportVolumeBoundary); 0 while routing is disabled.
    /// THE presence fact of the RasterVolume consumer of the opaque depth copy (the foreground test of the volume raster transport).
    [[nodiscard]] u32 rasterVolumeInstances() const;
    /// F16 (ticket 28): valid instance slots whose material is a raster-transport material AND a liquid (MATERIAL_FLAG_SCENE_THICKNESS with
    /// the VOLUME feature bit in the applied record: renderer/raster_transport_math.h rasterTransportLiquid); 0 while routing is disabled.
    /// THE presence fact of the Liquid consumer of the opaque depth copy; a subset of rasterVolumeInstances() (a routed record carries
    /// TRANSMISSION), so 27b's serving rule and load prewarm cover every liquid.
    [[nodiscard]] u32 liquidInstances() const;
    /// F16 (ticket 24): material `index` of the mirror is a raster-transport material now (false while routing is disabled or beyond
    /// the mirror); referenced or not (the support report lists unreferenced library materials too).
    [[nodiscard]] bool routedToRasterTransport(u32 index) const;
    /// F16 (ticket 24): routing is enabled and routes every transmissive material (--transmission raster).
    [[nodiscard]] bool transmissionRouteAll() const;
    /// F16 (ticket 22): valid instance slots whose material is HELD by the BLEND gate and becomes a raster-transport material once the
    /// held bit is applied (routing enabled; renderer/transmission_route.h rasterTransportMaterial of the mirror record with
    /// MATERIAL_FLAG_BLEND set, and not routed now); 0 while routing is disabled or nothing is held.  Computed on demand.  F16 R7
    /// residual: every held record with its desired bits, plus the held placements not drawn routed.
    [[nodiscard]] u32 pendingRasterTransportInstances() const;
    /// F15.1: OR of the feature bits (MaterialFeature bit values, unshifted) of
    /// the live materials; 0 for a scene without features (Sponza, benches).
    [[nodiscard]] u32 featureUnion() const;
    /// F16 R7 (cost row 7): the visibility-path feature union -- the OR of the feature bits of the live materials whose instances can
    /// reach the visibility buffer: featureUnion() without the materials routed to the F16 raster transport (routedToRasterTransport:
    /// drawn by the Transparency pass, never resolved from the visibility buffer).  Maintained incrementally on the APPLIED records like
    /// featureUnion(), library materials counted referenced or not.  A material whose BLEND edit is held by the closed gate is not
    /// routed yet (pendingRasterTransportInstances counts its instances: they are still drawn into the visibility buffer) and keeps
    /// counting until the edit is applied; an edit that removes the BLEND bit counts again in the same sync.  Equal to featureUnion()
    /// while routing is disabled (--transparency off, forward path).  Like the routed counts, a change of setTransmissionRouting after a
    /// build recounts it from the applied records (F16 closure, OIT5 third review item 2).  The renderer reads it through
    /// lobeFeatureUnion(); the material resolve, RT hit shading, shadows, the specialisation of every lobe kernel and load-time decisions
    /// keep featureUnion().
    [[nodiscard]] u32 visibilityFeatureUnion() const;
    /// F16 R7: the union of the lobe guide (DirectLightingPasses reserves it; its guides kernel and DI receivers write it; the DI, reflection
    /// and denoiser lobe kernels read it), all or nothing: 0 when visibilityFeatureUnion() is 0 (no primary pixel needs a lobe: no guide),
    /// else featureUnion() (the pre-R7 configuration: a subset would only request specialisations the pipeline archive does not hold).
    /// The DI and reflection lobe kernels keep featureUnion() and serve WITHOUT the guide when this is 0 (every lobe neutral, exactly what
    /// the guide's featureless records gave them): the base kernels are not bit-identical to them on featureless pixels.  Except when the
    /// specular denoiser may run (`reflections`: --reflections not off, `denoiser`: --lighting-denoise not off) in a scene whose union
    /// resolves a lobe (LOBE_GUIDE_RESOLVED_FEATURES): featureUnion() always -- the denoiser's lobe-contract kernels read the guide for
    /// transmission whatever the pixel (shaders/denoise.metal) and cannot serve without it (DenoisePasses throws).
    [[nodiscard]] u32 lobeFeatureUnion(bool reflections, bool denoiser) const;
    /// F15.1 (ticket 22): a live material carries per-slot KHR_texture_transform data (MATERIAL_FLAG_TEXTURE_TRANSFORM): the scene's
    /// shading pipelines compile the transform (reserved constant TEXTURE_TRANSFORM); false for Sponza and every featureless scene.
    [[nodiscard]] bool textureTransformInUse() const;
    /// featureUnion() with FEATURE_UNION_TEXTURE_TRANSFORM or-ed in when textureTransformInUse(), FEATURE_UNION_VERTEX_COLOR when
    /// vertexColorInUse(): what FeaturePipelines::serve takes.
    [[nodiscard]] u32 pipelineFeatureUnion() const;
    /// F15 closure (COLOR_0): the synced GpuScene has a per-vertex colour stream.
    [[nodiscard]] bool vertexColorInUse() const;
    /// F15.1 (ticket 17): a live material carries the subsurface feature in VOLUMETRIC mode (record 2 mode 1) with a weight above 0 (or a
    /// weight texture): the scene needs the diffuse-irradiance target and the diffusion pass.
    [[nodiscard]] bool volumetricSubsurface() const;
    /// Extension groups handed out so far (live + free) and the capacity.
    [[nodiscard]] u32 extensionGroups() const;
    [[nodiscard]] u32 extensionGroupCapacity() const;

    /// Slot of an entity's instance (~0u: not in the store) and its GPU
    /// material index (the library index or its persistent per-entity one).
    [[nodiscard]] u32 slotOf(EntityID entity) const;
    [[nodiscard]] u32 materialIndexOf(EntityID entity) const;
    /// CSR rebuilds since clear() (hierarchy-related slot moves).
    [[nodiscard]] u64 csrRebuildCount() const;

    // --- This frame's deltas ----------------------------------------------------
    [[nodiscard]] std::span<const GPUDeltaRecord> instanceDeltas() const;
    [[nodiscard]] std::span<const GPUDeltaRecord> materialDeltas() const;
    [[nodiscard]] std::span<const GPUDeltaRecord> extensionDeltas() const;
    /// True when any material data changed this frame (base records or
    /// extension records, deltas or full copies): the single "material
    /// revision" test of every consumer that caches material-dependent state.
    [[nodiscard]] bool materialsChanged() const;
    // Shadow and GI revisions include procedural motion even on a sync without uploads.
    [[nodiscard]] bool instanceGeometryChanged() const;
    // The full CPU table also depends on child-local transforms.
    [[nodiscard]] bool worldsChanged() const;
    [[nodiscard]] std::span<const GPUDeltaRecord> nodeDeltas() const;
    [[nodiscard]] std::span<const GPUDeltaRecord> motionDeltas() const;
    [[nodiscard]] const SceneSyncStats& stats() const;
    /// Incremented whenever slot capacity, the bucket table, the command
    /// layout, the CSR or the motion list change (buffers re-sized/re-sent,
    /// render graph key).
    [[nodiscard]] u64 structureVersion() const;

    // --- Self-check -------------------------------------------------------------
    /// O(instances): rebuild the expected mirror from the ECS and compare (a
    /// change the ECS did not report -- a missed touch -- shows up here).
    /// Empty string = equal; otherwise the first difference.
    [[nodiscard]] std::string verifyAgainstEcs(const ECS& ecs, const GpuScene& scene) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace phosphor
