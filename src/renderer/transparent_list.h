#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 08 -- portable side of the transparent candidate list: the descriptors of the three kernels of
// shaders/meshlet_transparent.metal, the CPU reference of the split lists and the request / enable rules.
// ---------------------------------------------------------------------------

#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_cull_reference.h"

#include <array>
#include <span>
#include <string_view>
#include <vector>

namespace phosphor {

class SceneStore;

inline constexpr const char* KERNEL_MESHLET_TCAND_COUNT = "meshlet_tcand_count";
inline constexpr const char* KERNEL_MESHLET_TCAND_SCAN  = "meshlet_tcand_scan";
inline constexpr const char* KERNEL_MESHLET_TCAND_WRITE = "meshlet_tcand_write";

// F16 ticket 11: the three order kernels of shaders/meshlet_transparent_order.metal (transparentCandidateKernelDesc: constant 28 and the list bits).
inline constexpr const char* KERNEL_TRANSPARENT_ORDER_SORT   = "transparent_order_sort";
inline constexpr const char* KERNEL_TRANSPARENT_ORDER_PREFIX = "transparent_order_prefix";
inline constexpr const char* KERNEL_TRANSPARENT_ORDER_WRITE  = "transparent_order_write";

/// F16 R7 (third closing review, item 2): the pipelines --debug-pipeline-delay delays (PipelineCache::Options::publishDelayChosen):
/// a descriptor whose function constant 28 (TRANSPARENT_LIST_BITS, pipe::forward::gen::kTransparencyConstantIndex) carries
/// TRANSPARENCY_BLEND -- the overflow-skip twins of every list-bit value (overflowSkipDesc), the transparent kernels
/// (transparentCandidateKernelDesc) and the lit pair (transparency_pass_rules.h: listBits | TRANSPARENCY_FRAGMENT).  The pass
/// pipelines whose constant is TRANSPARENCY_FRAGMENT alone and every other pipeline are not delayed.
[[nodiscard]] bool transparencyBlendFormDesc(const pipe::PipelineDesc& desc);
/// F16.46 (WP UNION): the pipelines --debug-pipeline-delay N delays under --debug-pipeline-delay-scope union: a descriptor keyed by the
/// pipeline feature union -- a non-zero material-feature constant (22), the texture-transform (26) or vertex-colour (27) constant set
/// (pipe::forward::servedDesc) -- that is not a BLEND form (transparencyBlendFormDesc: the skip twins and the lit pair stay with the
/// blend scope).  So a held delta that moves the union is held by the feature-union owners' term alone (Engine::f16UnionCover).
/// Review round 2 (D2): and every other pipeline the owners' term waits for (renderer/union_owner_readiness.h) that carries no such
/// constant, selected by its function (unionOwnerFunctionForms): the transmission-dependent full kernels (shadow_temporal, shadow_sun_rt,
/// subsurface_walk_glass) and the texture-transform raster forms chosen by fragment function (the visibility alpha and overflow shadow
/// receiver variants; their vertex-colour forms carry constant 27).  Each name is used only by the form the owner awaits (the cheap
/// kernels and the plain variants have other functions).
[[nodiscard]] bool unionKeyedFormDesc(const pipe::PipelineDesc& desc);
[[nodiscard]] std::span<const std::string_view> unionOwnerFunctionForms();

/// Compute descriptor of one of the three kernels: the shape of mesh_renderer.cpp's kernelDesc plus exactly one function
/// constant, index 28 (TRANSPARENCY) = `listBits` (TRANSPARENT_LIST_BITS for a frame without a routed instance; ticket 24: the
/// frame's transparentListBits).
[[nodiscard]] pipe::PipelineDesc transparentCandidateKernelDesc(const char* kernel, u32 listBits = TRANSPARENCY_BLEND);

/// The two lists of a frame: `opaque` is the base list without the transparent slots (3 class regions), `transparent` the
/// transparent slots in one region (slot order, ranges[0] only).
struct MeshletSplitRef {
    MeshletListRef opaque, transparent;
};

/// A slot s < slotCount is KEPT when (sceneFlags[s] & 1) != 0 and its instance has INSTANCE_FLAG_VALID (the material record
/// is read only for kept slots); it is TRANSPARENT when candidateTransparent(material flags, transparencyBits).
/// `opaque`: for class c = 0, 1, 2 the kept non-transparent slots of that class in increasing slot order, every meshlet
/// {s, meshletOffset + j} (no cap, as the base reference), ranges[c] = {first, count, c, MESHLET_PHASE_A}.
/// `transparent`: the kept transparent slots in increasing slot order, same entries; ranges[0] = {0, total,
/// TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A}, ranges[1] and ranges[2] value-initialised.  With transparencyBits == 0 the
/// `opaque` result equals buildCandidatesReference and `transparent` is empty.
[[nodiscard]] MeshletSplitRef buildSplitCandidatesReference(std::span<const GPUInstance> instances,
                                                            std::span<const GPUMeshInfo> meshes,
                                                            std::span<const GPUMaterial> materials,
                                                            std::span<const u32> sceneFlags, u32 slotCount,
                                                            u32 transparencyBits);

/// F16 ticket 11: the order of a frame's transparent list (renderer/transparent_order_math.h, the rules the kernels run).
struct TransparentOrderRef {
    std::vector<u32> slots;     // the transparent slots in the order the list is written
    std::vector<u32> keys;      // transparentOrderKey of each entry of `slots`
    bool overLimit = false;     // more than TRANSPARENT_SORT_MAX slots: GPUTransparentCounters::unsortedRegions is 1
    bool slotOrder = false;     // the list keeps slot order (over the limit, or MESHLET_CULL_TRANSPARENT_UNSORTED)
};

/// The slots of a slot-ordered transparent list (buildSplitCandidatesReference(...).transparent: a slot's meshlets are
/// contiguous), once each, with their keys transparentOrderKey(instance model, mesh bounding sphere, params.viewProj), in
/// ascending (key, slot) order -- the farthest first, ties by scene-store slot -- unless
/// transparentOrderKeepsSlotOrder(slot count, params.flags), then in slot order.
[[nodiscard]] TransparentOrderRef transparentOrderReference(const MeshletListRef& transparent, std::span<const GPUInstance> instances,
                                                            std::span<const GPUMeshInfo> meshes,
                                                            const GPUMeshletCullParams& params);

/// The transparent list in `order.slots` order: every meshlet {s, meshletOffset + j} of each slot, ranges[0] = {0, total,
/// TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A} (the slot-ordered list's range: the same entries, permuted).
[[nodiscard]] MeshletListRef orderTransparentList(const TransparentOrderRef& order, std::span<const GPUInstance> instances,
                                                 std::span<const GPUMeshInfo> meshes);

/// F16 ticket 12: the counted cap of a frame's transparent list (decision 03; renderer/transparent_cap_math.h, the rules
/// transparent_order_prefix runs).  `first`: the first admitted entry (the entries [first, n) are drawn; n when none is); the three
/// counters as GPUTransparentCounters carries them (instancesCapped == first).
struct TransparentAdmission {
    u32 first = 0;
    u32 trianglesDrawn = 0, trianglesCapped = 0, instancesCapped = 0;
};

/// The admission of a list whose entries count `triangles` (submission order: the end is the nearest) against `budget`.
[[nodiscard]] TransparentAdmission transparentAdmission(std::span<const u32> triangles, u32 budget);

/// The triangles of each entry of `order.slots`: transparentMeshTriangles(meshes[instances[slot].meshIndex].indexCount).
[[nodiscard]] std::vector<u32> transparentOrderTriangles(const TransparentOrderRef& order, std::span<const GPUInstance> instances,
                                                         std::span<const GPUMeshInfo> meshes);

/// `order` without its entries before `first` (the admitted tail; overLimit and slotOrder kept).
[[nodiscard]] TransparentOrderRef admittedTransparentOrder(const TransparentOrderRef& order, u32 first);

/// The facts the request and enable rules read (three O(1) counts of SceneStore, ticket 06).
struct TransparentListFacts {
    bool visibility = false, transparency = false;
    u32 blendMaterials = 0, heldBlendMaterials = 0, blendedInstances = 0;
    u32 rasterTransportInstances = 0; // F16 ticket 24: SceneStore::rasterTransportInstances()
    bool routeAll = false;            // F16 ticket 24: SceneStore::transmissionRouteAll()
    u32 pendingRasterTransportInstances = 0; // F16 ticket 22: SceneStore::pendingRasterTransportInstances()
    // F16 R7 residual (generalised routed hold): SceneStore::heldRouteMaterialCount() + heldPlacementCount(),
    // pendingRasterVolumeInstances() and heldFeatureUnion().
    u32 heldRoutes = 0, pendingRasterVolumeInstances = 0, heldFeatureUnion = 0;
    u32 releasedUnion = 0; // R7 residual review 4: SceneStore::releasedPipelineUnion()
    u32 heldBlendPlacements = 0; // R7 residual review 2: SceneStore::heldBlendPlacementCount()
};

[[nodiscard]] TransparentListFacts transparentListFacts(bool visibility, bool transparency, const SceneStore& store);

/// Request rule: the three kernels are requested (and the lists allocated) when visibility and transparency are on and the
/// scene DECLARES or HOLDS a blended material (library included, never applied instances: a material that becomes blended
/// at run time must find its kernels final) or (ticket 24) has a live raster-transport instance.  The engine ANDs the kernels'
/// readiness (directive R20).
[[nodiscard]] bool transparentKernelsWanted(const TransparentListFacts& facts);

/// F16 R7 residual: the held deltas the lanes request for (a held BLEND edit, a held route edit, a held placement): heldBlendMaterials +
/// heldRoutes.  The kernels are wanted while one is held, like a held BLEND edit.
[[nodiscard]] u32 transparentHeldEdits(const TransparentListFacts& facts);

/// F16 R7 residual review 1: the pipeline feature union once every held delta applies -- the one union the lanes prewarm the lit pairs for
/// and both halves of the gate wait on (the BLEND gate's lit terms included: a held edit that adds a routed form applies nothing of it
/// while held, so the current union's pair would be one nothing requests).  R7 residual review 4: exact -- facts.releasedUnion
/// (SceneStore::releasedPipelineUnion) while a delta is held, else `pipelineUnion` (an edit removing a bit's last carrier while adding
/// another leaves a union that is not current | held).
[[nodiscard]] u32 transparentTargetUnion(const TransparentListFacts& facts, u32 pipelineUnion);

/// Enable rule: visibility and transparency are on and at least one valid instance references a material whose BLEND bit is
/// applied (applied bits only, directive R7) or (ticket 24) a live instance is routed to the raster transport.  The engine ANDs the kernels' readiness (directive R20).
[[nodiscard]] bool transparentListWanted(const TransparentListFacts& facts);

/// The list runs when wanted. F16 ticket 09b deleted 08's staging operand: debugMeshlets no longer changes the result (kept so that
/// the callers and 13a's tests compile unchanged).
[[nodiscard]] bool transparentListRuns(const TransparentListFacts& facts, u32 debugMeshlets);

/// F16 ticket 24: the list bits of the frame (renderer/transmission_route.h): transparencyListBits(transparentKernelsWanted(facts),
/// facts.rasterTransportInstances, facts.routeAll); 0 when the list machinery is not wanted, TRANSPARENT_LIST_BITS without a routed
/// instance.  Every list pipeline of the frame is requested and served with this value (the kernels, the skip twins, the draws).
[[nodiscard]] u32 transparentListBits(const TransparentListFacts& facts);

/// F16 ticket 22: the list bits the BLEND gate checks readiness for (renderer/blend_gate.h): the bits the frame carries once every held
/// BLEND edit is applied and the list machinery is wanted -- transparencyListBits(true, rasterTransportInstances +
/// pendingRasterTransportInstances, routeAll) on the visibility path with --transparency on, else 0.  It equals transparentListBits
/// whenever the machinery is wanted and no held edit becomes routed.
[[nodiscard]] u32 transparentGateBits(const TransparentListFacts& facts);

/// F16 closure (OIT5, review R1; second review items 1(b)/1(c), guard = detection, bound proven): the commands of the transparent order
/// ICB (MeshRenderer's, written by transparent_order_write and executed by 13b's indexed overflow draw), sized and executed on the
/// transparent instances instead of every scene-store slot.
///   frame     an upper bound of this frame's ordered pairs (transparent_order_write's `pairs`: kept valid slots with
///             candidateTransparent(applied material flags, list bits) that write meshlets): SceneStore::transparentCandidateInstances()
///             counts the valid slots whose applied material satisfies candidateTransparentRouted under the store's routing settings,
///             which candidateTransparent implies for every list-bits value those settings produce -- so it holds on every route (the
///             BLEND bit, a raster-transport material routed by the bits) whatever bits the frame's kernels run with, and a held BLEND
///             edit (stored without the bit) counts once applied.  The pairs are distinct slots, so pairs <= min(frame, slots).
///   capacity  frame + SceneStore::heldBlendInstanceCount(), clamped to `slots`: the order ICBs are allocated on it, so the gate's
///             opening, which applies the held edits, needs no allocation in the frame it flips (decision 11 / O7).
///   slots     SceneStore::slotCapacity(): no frame executes more commands (transparentOrderFrameCommands), so no allocation exceeds it.
/// The GPU detects a broken bound (transparentOrderShort: GPUTransparentCounters::orderShortfall, the report's
/// transparency.order_shortfall_frames, the self-checks); it never draws a partial list.
struct TransparentOrderBound {
    u32 frame    = 0;
    u32 capacity = 0;
    u32 slots    = 0;
};
[[nodiscard]] TransparentOrderBound transparentOrderBound(const SceneStore& store);

/// F16 closure (OIT5; second review item 1(c)): the commands of a (re)allocation of the order ICBs -- `have` while it covers `need`
/// clamped to `slots` (grow only), else need + need / 2, at least TRANSPARENT_ORDER_MIN_COMMANDS, never above `slots` (at least 1).
inline constexpr u32 TRANSPARENT_ORDER_MIN_COMMANDS = 64;
[[nodiscard]] u32 transparentOrderIcbCommands(u32 have, u32 need, u32 slots);

/// F16 closure (OIT5): the commands the frame writes and executes -- the bound's `frame` clamped to the frame's scene-store slots (the
/// pairs never exceed them); with `shortControl` (--debug-meshlets-corrupt ocount) at most one, so the GPU detection must fire on a
/// frame with two ordered pairs or more.
[[nodiscard]] u32 transparentOrderFrameCommands(u32 frameBound, u32 slotCount, bool shortControl);

/// F16 R7 (third review, finding 1): every non-zero value transparentGateBits (and transparentListBits) can take in a run with this
/// routeAll: TRANSPARENT_LIST_BITS without a routed instance and the routed form (with TRANSPARENCY_ROUTE_TRANSMISSIVE under routeAll).
/// A run-time BLEND, thickness or instance edit moves a frame between the two; 0 (no list) binds no list pipeline.
[[nodiscard]] std::array<u32, 2> transparentGateBitSets(bool routeAll);

/// F16 R7 (closing review, item 3): whether a frame can carry TRANSPARENCY_BLEND without a held edit at the LOAD -- the list machinery
/// is wanted and the scene declares a blended material (blendMaterials, library included).  transparentListBits gives TRANSPARENCY_BLEND
/// only with the kernels wanted and no routed instance: without a blended material, losing the last routed instance leaves no list
/// (bits 0).  The load prewarms the TRANSPARENCY_BLEND forms (skip twins, lit pair) only when this holds.  Second closing review, item 1:
/// reachability is dynamic after the load -- a material that becomes blended under routed gate bits is held by the BLEND gate until
/// those forms are final (transparentGateNeedsBlendForms), and the lane requests them while a blended material exists
/// (transparentBlendFormsWanted), so a later un-routing edit, never held, finds them final.
[[nodiscard]] bool transparentBlendReachable(const TransparentListFacts& facts);

/// F16 R7 (second closing review, item 1): the BLEND gate also needs the TRANSPARENCY_BLEND forms of the list pipelines (the skip twins
/// of every base the overflow owners may serve, the lit pair, the kernels) whenever the gate bits carry RASTER_TRANSPORT.  No edit that
/// un-routes is held (removing BLEND, transmission or scene thickness from a routed material, removing a routed instance): it takes the
/// bits to TRANSPARENCY_BLEND at once whenever a blended material exists.  The gate decides only the edits that newly set BLEND, i.e. the
/// moment a blended material comes to exist (routed or not: a routed blended material can itself be un-routed), so such an edit is held
/// until those forms are final, and the un-routing edits that follow find them final.
[[nodiscard]] bool transparentGateNeedsBlendForms(const TransparentListFacts& facts);

/// F16 R7 (second closing review, item 1): dynamic reachability -- the frame requests the TRANSPARENCY_BLEND forms (prewarm, never
/// waited for) when the gate needs them (transparentGateNeedsBlendForms) and a blended material exists, applied or held
/// (transparentBlendFrameReachable: R7 residual review 2 -- a held routed delta without BLEND no longer asks for them, the routed half
/// waits for them only when a BLEND frame is reachable).  A scene whose load waited for them (transparentBlendReachable) finds them cached.
[[nodiscard]] bool transparentBlendFormsWanted(const TransparentListFacts& facts);

/// F16 R7 residual review 2: a frame can carry TRANSPARENCY_BLEND -- a blended material exists, applied (library included) or held, or a
/// held placement brings its own blended record (blendMaterials + heldBlendMaterials + heldBlendPlacements > 0).  The routed half of the
/// gate waits for the TRANSPARENCY_BLEND forms only then: a scene without one (a liquid, --transmission raster) never draws them.
[[nodiscard]] bool transparentBlendFrameReachable(const TransparentListFacts& facts);

/// Growth rule of the transparent frame set inside MeshRenderer::prepareFrame, right after the base lists' ensureCapacity:
/// true when the set must be reallocated to follow the base capacities.  `allocated`: the set exists; `setCapacity` /
/// `setSlotCap`: what it was sized for; `baseCapacity` / `baseSlotCap`: the base lists' sizes now; `listRuns`: this frame
/// runs the list.  An allocated set follows the base in the SAME frame (whether or not the list runs), so a capacity growth
/// is one graph-key bump and one counted structure change; an unallocated set is only built when the list runs.
[[nodiscard]] bool transparentFramesRegrow(bool allocated, u64 setCapacity, u32 setSlotCap, u64 baseCapacity, u32 baseSlotCap,
                                           bool listRuns);

/// F16 ticket 13a: the three opaque indexed-overflow passes skip transparent instances on this frame.  `listRan` =
/// MeshRenderer::transparentListEnabled() after prepareFrame, i.e. the frame's blended instances left the opaque meshlet
/// list.  F16 ticket 13b deleted 13a's staging operand: the skip runs whenever the list ran (the Transparency pass draws the
/// blended instances of an overflow frame indexed); `debugMeshlets` no longer changes the result (kept so that the callers
/// and 13a's tests compile unchanged).
[[nodiscard]] bool overflowSkipRuns(bool listRan, u32 debugMeshlets);

/// GPUTemporalParams::overflowSkipBits of a frame: the instances forward_surface_vs drops, so that the transparent pass draws
/// them once.  `listRan` = MeshRenderer::transparentListEnabled(), `listBits` = the bits of the frame's transparent kernels,
/// `control` = --debug-transparency-corrupt overflow-opaque.
[[nodiscard]] u32 overflowSkipBits(bool listRan, bool control, u32 listBits);

} // namespace phosphor
