#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 24 -- transmission routing (decision 07), shared by C++ and MSL (integer only).
//   transmissive       the transmission feature bit and a valid extension group (shaders/rt_scene.metal and, since F16 ticket 44a,
//                      shadow_math.h shadowCasterTransmissive).
//   raster transport   a transmissive material that is blended (MATERIAL_FLAG_BLEND), a liquid (MATERIAL_FLAG_SCENE_THICKNESS) or
//                      routed by --transmission raster (routeAll): out of the visibility buffer, drawn by the Transparency pass.
//   list bits          the value of the reserved constant TRANSPARENCY (28) of the list pipelines of one frame (candidate and order
//                      kernels, overflow-skip twins; the Transparency draws add TRANSPARENCY_FRAGMENT): 0 without the list, else
//                      TRANSPARENCY_BLEND, plus TRANSPARENCY_RASTER_TRANSPORT while a live instance is routed, plus
//                      TRANSPARENCY_ROUTE_TRANSMISSIVE with routeAll (bit 2 never without bit 1).
// The GPU clause reads the feature bit only: SceneStore sets a feature bit only together with an allocated extension group and
// keeps the group (scene_store.cpp applyMaterial), so on every material of the mirror the two forms agree (doctest R2).
// ---------------------------------------------------------------------------
#include "renderer/gpu_types.h"

namespace phosphor {

#ifdef __METAL_VERSION__
#define PHOSPHOR_TR_FN static inline __attribute__((unused))
#else
#define PHOSPHOR_TR_FN [[nodiscard]] inline constexpr
#endif

PHOSPHOR_TR_FN bool transmissiveFeature(u32 materialFlags) {
    return (materialFlags & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u;
}
PHOSPHOR_TR_FN bool transmissiveMaterial(u32 materialFlags, u32 extensionIndex) {
    return transmissiveFeature(materialFlags) && extensionIndex != MATERIAL_EXTENSION_INVALID;
}
PHOSPHOR_TR_FN bool rasterTransportMaterial(u32 materialFlags, u32 extensionIndex, bool routeAll) {
    return transmissiveMaterial(materialFlags, extensionIndex) &&
           ((materialFlags & (MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS)) != 0u || routeAll);
}
PHOSPHOR_TR_FN bool rasterTransportCandidate(u32 materialFlags, u32 transparencyBits) {
    return (transparencyBits & TRANSPARENCY_RASTER_TRANSPORT) != 0u && transmissiveFeature(materialFlags) &&
           ((materialFlags & (MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS)) != 0u ||
            (transparencyBits & TRANSPARENCY_ROUTE_TRANSMISSIVE) != 0u);
}
PHOSPHOR_TR_FN u32 transparencyListBits(bool listWanted, u32 rasterTransportInstances, bool routeAll) {
    return !listWanted ? 0u
           : rasterTransportInstances == 0u
               ? TRANSPARENCY_BLEND
               : (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT | (routeAll ? TRANSPARENCY_ROUTE_TRANSMISSIVE : 0u));
}

#undef PHOSPHOR_TR_FN

} // namespace phosphor
