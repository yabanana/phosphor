#pragma once
// F16 ticket 38b1: the parameter hook of shadeSurface, in the decal module only (shaders/material_passes_decals.metal defines
// PHOSPHOR_DECAL_MODULE; shaders/material_shading.h includes this file inside that block).  It COPIES the base parameters in and out
// of a DecalSurface: every arithmetic operation is in renderer/decal_apply.h, which the doctests of tests/test_decal_apply.cpp run on the
// CPU.  The frame block is FrameConstants::decalFrame (ticket 37): the rows, the tile masks and the tile grid of the render area.  A pixel
// no row covers returns before it writes anything, so it keeps the parameters of a frame without decals.
static void applyDecalParameters(thread const SurfaceInput& in, constant FrameConstants& frame, thread float4& baseColor,
                                 thread float& roughness, thread float& metallic, thread float& occlusion) {
    if (frame.decalFrame == nullptr) return;
    const device GPUDecalFrame& f = frame.decalFrame[0];
    const DecalMaskPair mask = decalMaskAt(f.tileMasks, f.tilesX, f.tilesY, in.pixel.x, in.pixel.y);
    if (mask.lo == 0u && mask.hi == 0u) return;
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
    const DecalApplyResult r = decalApplyConstant(f.decals, f.count, mask, p, s);
    if (r.applied == 0u) return;
    baseColor.r = r.surface.r;
    baseColor.g = r.surface.g;
    baseColor.b = r.surface.b;
    roughness = r.surface.roughness;
    metallic = r.surface.metallic;
    occlusion = r.surface.occlusion;
}
