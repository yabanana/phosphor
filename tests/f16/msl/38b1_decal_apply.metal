// F16 ticket 38b1: renderer/decal_apply.h as MSL in a translation unit of its own.  Syntax check only (ctest f16_38b1_msl_decal_apply,
// -Werror); this file is never part of the metallib.
#include <metal_stdlib>

#include "../../support/decal_constant_path.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(DecalSurface) == 24 && sizeof(GPUDecal) == 128 && DECAL_APPLY_CHANNELS == 29u, "decal_apply.h layouts");

kernel void decal_apply_syntax(const device GPUDecal* rows [[buffer(0)]], const device uint* masks [[buffer(1)]],
                               device float* out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const DecalMaskPair mask = decalMaskAt(masks, 4u, 4u, gid.x, gid.y);
    DecalSurface s;
    s.r = 0.5f;
    s.g = 0.5f;
    s.b = 0.5f;
    s.roughness = 0.8f;
    s.metallic = 0.0f;
    s.occlusion = 1.0f;
    DecalVec3 p;
    p.x = float(gid.x);
    p.y = float(gid.y);
    p.z = 0.0f;
    const DecalApplyResult applied = decalApplyConstant(rows, 8u, mask, p, s);
    const DecalSurface blended = decalBlendRow(rows[0], applied.surface);
    out[gid.x] = blended.r + blended.roughness + blended.metallic + blended.occlusion + float(applied.applied);
}
