#pragma once
#include "decal_texture.h"
// F16 ticket 38b1: the parameter hook of shadeSurface, in the decal module only (shaders/material_passes_decals.metal defines
// PHOSPHOR_DECAL_MODULE; shaders/material_shading.h includes this file inside that block).  It COPIES the base parameters in and out
// of a DecalSurface: every arithmetic operation is in renderer/decal_apply.h, which the doctests of tests/test_decal_apply.cpp run on the
// CPU.  The frame block is FrameConstants::decalFrame (ticket 37): the rows, the tile masks and the tile grid of the render area.  A pixel
// no row covers returns before it writes anything, so it keeps the parameters of a frame without decals.
// F16 ticket 42: the hook returns the pixel's history key - 0 unless the frame block sets DECAL_FRAME_FLAG_HISTORY_KEY - which shadeSurface
// stores in ShadingResult::decalKey and the guides kernel folds into the material revision.
// F16 ticket 39: the hook calls the textured row loop decalApply with the analytic gradients (the frame block's ray basis and the plane of
// SurfaceInput::geometricNormal; no raster derivative) and the bindless texture table (decal_texture.h); it only copies the eye, the normal
// and the table.
// F16 ticket 41: the tile mask is first filtered by decalSlotMask (renderer/decal_apply.h): an attached decal decorates only the pixels of its
// instance, behind a frame flag that only a frame with an attached row sets.
static uint applyDecalParameters(thread const SurfaceInput& in, constant FrameConstants& frame, DecalTextureTable textures, thread float4& baseColor,
                                 thread float& roughness, thread float& metallic, thread float& occlusion) {
    if (frame.decalFrame == nullptr) return 0u;
    const device GPUDecalFrame& f = frame.decalFrame[0];
    const DecalMaskPair mask = decalSlotMask(f.decals, f.count, decalMaskAt(f.tileMasks, f.tilesX, f.tilesY, in.pixel.x, in.pixel.y), in.instanceSlot,
                                             (f.flags & DECAL_FRAME_FLAG_SLOT_TEST) != 0u); // F16 ticket 41: an attached decal decorates its instance only
    if (mask.lo == 0u && mask.hi == 0u) return 0u;
    DecalSurface s;
    s.r = baseColor.r;
    s.g = baseColor.g;
    s.b = baseColor.b;
    s.roughness = roughness;
    s.metallic = metallic;
    s.occlusion = occlusion;
    DecalVec3 p;
    p.x = in.worldPos.x;
    p.y = in.worldPos.y;
    p.z = in.worldPos.z;
    DecalVec3 n;
    n.x = in.geometricNormal.x;
    n.y = in.geometricNormal.y;
    n.z = in.geometricNormal.z;
    DecalVec3 eye;
    eye.x = frame.cameraPosition[0];
    eye.y = frame.cameraPosition[1];
    eye.z = frame.cameraPosition[2];
    const DecalPositionGradients g = decalFrameGradients(f, p, n, eye, in.pixel.x, in.pixel.y);
    DecalTextureFetch fetch;
    fetch.table = textures;
    const bool keyed = (f.flags & DECAL_FRAME_FLAG_HISTORY_KEY) != 0u;
    const DecalApplyResult r = decalApply(f.decals, f.count, mask, p, s, keyed, g, f.mipScale, fetch);
    if (r.applied == 0u) return 0u;
    baseColor.r = r.surface.r;
    baseColor.g = r.surface.g;
    baseColor.b = r.surface.b;
    roughness = r.surface.roughness;
    metallic = r.surface.metallic;
    occlusion = r.surface.occlusion;
    return r.key;
}
