// F16 ticket 42: the decal history key of renderer/decal_apply.h as MSL in a translation unit of its own.  Syntax check only (ctest
// f16_42_msl_decal_key, -Werror); this file is never part of the metallib.
#include <metal_stdlib>

#include "renderer/decal_apply.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(GPUDecal) == 128 && DECAL_FRAME_FLAG_HISTORY_KEY == 2u && DECAL_KEY_PRIME == 16777619u, "the key's inputs");

kernel void decal_key_syntax(const device GPUDecal* rows [[buffer(0)]], const device uint* masks [[buffer(1)]], device uint* out [[buffer(2)]],
                             uint2 pixel [[thread_position_in_grid]]) {
    const DecalMaskPair mask = decalMaskAt(masks, 4u, 4u, pixel.x, pixel.y);
    DecalSurface s;
    s.r = 0.5f;
    s.g = 0.5f;
    s.b = 0.5f;
    s.roughness = 0.8f;
    s.metallic = 0.0f;
    s.occlusion = 1.0f;
    DecalVec3 p;
    p.x = float(pixel.x);
    p.y = float(pixel.y);
    p.z = 0.0f;
    const DecalApplyResult plain = decalApplyConstant(rows, 8u, mask, p, s);
    const DecalApplyResult keyed = decalApplyConstant(rows, 8u, mask, p, s, true);
    const u32 rowKey = decalRowKey(rows[0], pixel.x);
    const u32 combined = decalKeyCombine(keyed.key, rowKey);
    const uint index = pixel.y * 4u + pixel.x;
    out[index] = decalMaterialRevision(plain.key ^ combined, keyed.key) + keyed.applied;
}
