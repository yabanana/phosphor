#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 24 -- transmission routing (decision 07), shared by C++ and MSL (integer only).
//   transmissive       the transmission feature bit and a valid extension group (shaders/rt_scene.metal, shadow_math.h without the
//                      alpha clause).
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

PHOSPHOR_TR_FN bool transmissiveFeature(u32) { return false; }
PHOSPHOR_TR_FN bool transmissiveMaterial(u32, u32) { return false; }
PHOSPHOR_TR_FN bool rasterTransportMaterial(u32, u32, bool) { return false; }
PHOSPHOR_TR_FN bool rasterTransportCandidate(u32, u32) { return false; }
PHOSPHOR_TR_FN u32 transparencyListBits(bool, u32, bool) { return 0u; }

#undef PHOSPHOR_TR_FN

} // namespace phosphor
