#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 08 -- rules shared by shaders/meshlet_transparent.metal and the CPU side (C++ and MSL, integer only).
//
//   cull class    candidateCullClass: double-sided material -> 2, else mirrored instance -> 1, else 0.  The same rule
//                 as shaders/meshlet.metal (slotClass) and renderer/meshlet_cull_reference.cpp; doctest T2 pins it.
//   transparent   candidateTransparent: the slot's material is blended (MATERIAL_FLAG_BLEND) and the constant 28 of the
//                 kernel (TRANSPARENT_LIST_BITS) carries TRANSPARENCY_BLEND, or (ticket 24) the material is a raster-transport
//                 candidate for the constant (renderer/transmission_route.h rasterTransportCandidate).
//   routed        candidateTransparentRouted (F16 closure, OIT5 second review, item 1(b)): blended, or transmissive where the CURRENT
//                 routing settings can route it -- implied by candidateTransparent for every list-bits value those settings produce
//                 (transparencyListBits), so the valid slots whose applied material has it bound the transparent slots of any frame
//                 (SceneStore::transparentCandidateInstances, the order ICB's commands; guard = detection, bound proven).
//   grids         candidateObjectGroups / candidateDirectGridX / candidateDirectGridY: the object grid (one group of
//                 MESHLET_OBJECT_GROUP candidates) and the direct 2D mesh grid (x <= MESHLET_DIRECT_GRID_X) of one draw.
//   overflow      candidateTransparentCapacity / candidateListsOverflow: the JOINT gate (either list over its capacity);
//                 the `tcount` corruption (corruptId == MESHLET_CORRUPT_TCOUNT) makes the transparent capacity 0.
//
// The base kernels of shaders/meshlet.metal are unchanged; these rules serve only shaders/meshlet_transparent.metal and
// the CPU side (renderer/transparent_list.cpp, renderer/meshlet_check.cpp).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transmission_route.h"

namespace phosphor {

#ifdef __METAL_VERSION__
using TcU64 = ulong;
#define PHOSPHOR_TC_FN static inline __attribute__((unused))
#else
using TcU64 = u64;
#define PHOSPHOR_TC_FN [[nodiscard]] inline constexpr
#endif

PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_LIST_BITS = TRANSPARENCY_BLEND; // the list bits of a frame without a routed instance (ticket 24: transparencyListBits)
PHOSPHOR_GPU_CONSTANT u32 MESHLET_CORRUPT_ID = 1;      // GPUMeshletCullParams::corruptId: --debug-meshlets-corrupt id
PHOSPHOR_GPU_CONSTANT u32 MESHLET_CORRUPT_TCOUNT = 2;  // tcount: only the new kernels ever see it
PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_RANGE_CLASS = 2; // informational class word of the one range (09b derives classes)
PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_ARGS_DIRECT = 3; // MB_T_ARGS: [0, 3) object grid, [3, 6) direct 2D mesh grid
PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_ARGS_WORDS = 6;
PHOSPHOR_GPU_CONSTANT u32 MESHLET_DIRECT_GRID_X = 32768; // largest x of a direct 2D mesh grid (meshlet.metal :156-161)
PHOSPHOR_GPU_CONSTANT u32 TRANSPARENT_GROUP_SUM_CHANNELS = 5; // MB_GROUP_SUMS words per slot group with the list

PHOSPHOR_TC_FN u32 candidateCullClass(u32 instanceFlags, u32 materialFlags) {
    return (materialFlags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u ? 2u
                                                              : ((instanceFlags & INSTANCE_FLAG_MIRRORED) != 0u ? 1u : 0u);
}
PHOSPHOR_TC_FN bool candidateTransparent(u32 materialFlags, u32 transparencyBits) {
    return ((transparencyBits & TRANSPARENCY_BLEND) != 0u && (materialFlags & MATERIAL_FLAG_BLEND) != 0u) ||
           rasterTransportCandidate(materialFlags, transparencyBits); // F16 ticket 24: the routed instances
}
// F16 closure (OIT5, second review, item 1(b)): the material can be a transparent candidate under the routing settings (SceneStore's
// setTransmissionRouting: `routingEnabled`, `routeAll` = the effective route-all).  The list bits a frame's kernels run with are
// transparencyListBits(wanted, rasterTransportInstances, routeAll): RASTER_TRANSPORT only with a routed instance (so only with routing
// enabled), ROUTE_TRANSMISSIVE only with routeAll; candidateTransparent under any of them implies this predicate (an unrouted
// transmissive material is never a candidate, so it never raises the bound).
PHOSPHOR_TC_FN bool candidateTransparentRouted(u32 materialFlags, bool routingEnabled, bool routeAll) {
    return (materialFlags & MATERIAL_FLAG_BLEND) != 0u ||
           (routingEnabled && transmissiveFeature(materialFlags) && ((materialFlags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u || routeAll));
}
PHOSPHOR_TC_FN u32 candidateObjectGroups(u32 count) { return (count + MESHLET_OBJECT_GROUP - 1u) / MESHLET_OBJECT_GROUP; }
PHOSPHOR_TC_FN u32 candidateDirectGridX(u32 count) { return count < MESHLET_DIRECT_GRID_X ? count : MESHLET_DIRECT_GRID_X; }
PHOSPHOR_TC_FN u32 candidateDirectGridY(u32 count) {
    return (count + (MESHLET_DIRECT_GRID_X - 1u)) / MESHLET_DIRECT_GRID_X;
}
PHOSPHOR_TC_FN u32 candidateTransparentCapacity(u32 capacity, u32 corruptId) {
    return corruptId == MESHLET_CORRUPT_TCOUNT ? 0u : capacity;
}
PHOSPHOR_TC_FN bool candidateTransparentOverflow(u32 transparentTotal, u32 transparentCapacity) {
    return transparentTotal > transparentCapacity;
}
PHOSPHOR_TC_FN bool candidateListsOverflow(TcU64 opaqueTotal, u32 transparentTotal, u32 capacity, u32 transparentCapacity) {
    return opaqueTotal > TcU64(capacity) || candidateTransparentOverflow(transparentTotal, transparentCapacity);
}

PHOSPHOR_STATIC_ASSERT(MESHLET_CORRUPT_TCOUNT == 2u, "tcount is corruptId 2");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_ARGS_WORDS == 2u * TRANSPARENT_ARGS_DIRECT, "object grid then direct grid");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_GROUP_SUM_CHANNELS == 5u, "02's MB_GROUP_SUMS layout with the list");
PHOSPHOR_STATIC_ASSERT(MESHLET_DIRECT_GRID_X == 32768u, "direct 2D mesh grid width");
PHOSPHOR_STATIC_ASSERT(TRANSPARENT_LIST_BITS == TRANSPARENCY_BLEND, "the list bits without a routed instance");

#undef PHOSPHOR_TC_FN

} // namespace phosphor
