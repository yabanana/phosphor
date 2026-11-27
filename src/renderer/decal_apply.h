#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 38b1 -- constant-decal application, shared by C++ (the doctests of tests/test_decal_apply.cpp) and MSL (the decal module,
// through shaders/decal_hook.h).  This file holds the ONLY decal arithmetic of the shader hook: the hook copies values in and out and
// calls decalApplyConstant.
//
// Per enabled channel, in table order: p = p * (1 - w) + d * w with w = opacity x baseColor.a (never `mix`: p + (d - p) w is not
// exact at w = 1).  At w = 1 the products are p * 0 = +0 and d * 1 = d, so the sum is d bit for bit (also under any contraction:
// fma(p, 0, d) = d), which is what the material path computes for a material carrying the same parameters (factor x 1.0).  Roughness
// is re-clamped to [0.04, 1] and metallic to [0, 1] after each blend (as material_shading.h does for the base parameters); occlusion
// and colour are not clamped.  The NORMAL and EMISSION channels change nothing here (ticket 40).
//
// A row is visited in ascending bit order of the tile mask (word 0 = rows 0-31, word 1 = rows 32-63), bounded by `count` and
// DECAL_MAX; the first set bit at or beyond the bound ends the loop.  Ticket 41 adds the attachment test inside the row loop.  A
// pixel that no row covers gets `applied == 0`: the hook then writes nothing, so a pixel outside every decal is the pixel of a frame
// without decals.
//
// F16 ticket 42: the decal history key of outcome B.  Under DECAL_FRAME_FLAG_HISTORY_KEY (the test-only switch
// PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1) decalApplyConstant also folds a hash of every covering row into `key`, which the guides kernel
// folds into the guide's materialRevision so that both history tests reject where a decal appeared, changed or moved.  Rows without an
// apply channel never key; ticket 39's texture alpha joins `w`; ticket 41's slot test precedes the box test.
// ---------------------------------------------------------------------------

#include "renderer/decal_layout.h"
#include "renderer/decal_math.h"
#include "renderer/gpu_types.h"
#ifdef __METAL_VERSION__
#define DECAL_APPLY_FN static __attribute__((unused))
#define DECAL_APPLY_DEV device
#define DECAL_APPLY_CTZ(x) metal::ctz(x)
#define DECAL_APPLY_CLAMP(x, lo, hi) metal::clamp((x), (lo), (hi))
#define DECAL_APPLY_BITS(x) as_type<u32>(x)
#define DECAL_APPLY_THREAD thread
#else
#include <bit>
#include <cmath>
#define DECAL_APPLY_FN inline
#define DECAL_APPLY_DEV
#define DECAL_APPLY_CTZ(x) static_cast<u32>(std::countr_zero(x))
#define DECAL_APPLY_CLAMP(x, lo, hi) std::fmin(std::fmax((x), (lo)), (hi))
#define DECAL_APPLY_BITS(x) std::bit_cast<u32>(x)
#define DECAL_APPLY_THREAD
#endif
namespace phosphor {
/// The channels this ticket applies (colour, roughness, metallic, occlusion).
PHOSPHOR_GPU_CONSTANT u32 DECAL_APPLY_CHANNELS =
    DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;
PHOSPHOR_GPU_CONSTANT float DECAL_ROUGHNESS_MIN = 0.04f;
/// The base parameters a decal changes.
struct DecalSurface {
    float r, g, b;
    float roughness, metallic, occlusion;
};
struct DecalApplyResult {
    DecalSurface surface;
    u32          applied;
    u32          key; // F16 ticket 42: the pixel's decal history key (0: no keyed row)
};
/// F16 ticket 39: one filtered texel, linear values (the sampler decodes sRGB).
struct DecalTexel {
    float r, g, b, a;
};
PHOSPHOR_GPU_CONSTANT u32 DECAL_ORM_CHANNELS = DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;
PHOSPHOR_GPU_CONSTANT u32 DECAL_KEY_BASIS = 2166136261u; // FNV-1a offset basis
PHOSPHOR_GPU_CONSTANT u32 DECAL_KEY_PRIME = 16777619u;   // FNV-1a prime
/// One FNV-1a step: fold the 32-bit `word` into the running hash `h`.
DECAL_APPLY_FN u32 decalKeyStep(u32 h, u32 word) {
    PHOSPHOR_FP_STRICT
    return (h ^ word) * DECAL_KEY_PRIME;
}
/// The murmur3 finaliser (avalanche); decalKeyFinal(0) == 0.
DECAL_APPLY_FN u32 decalKeyFinal(u32 h) {
    PHOSPHOR_FP_STRICT
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}
/// The key of one row: FNV-1a over the row index and then the 32 words of the row in declaration order (floats as their bit
/// patterns), finalised by the murmur3 mixer.  A row with DECAL_FLAG_ATTACHED (ticket 41) skips the 12 words of `worldToDecal`, so it
/// keeps its key while its instance moves (a change of its local transform is then not a revision: declared).
DECAL_APPLY_FN u32 decalRowKey(const DECAL_APPLY_DEV GPUDecal& d, u32 index) {
    PHOSPHOR_FP_STRICT
    u32 h = decalKeyStep(DECAL_KEY_BASIS, index);
    if ((d.flags & DECAL_FLAG_ATTACHED) == 0u)
        for (u32 i = 0u; i < 12u; ++i) h = decalKeyStep(h, DECAL_APPLY_BITS(d.worldToDecal[i]));
    for (u32 i = 0u; i < 4u; ++i) h = decalKeyStep(h, DECAL_APPLY_BITS(d.baseColor[i]));
    for (u32 i = 0u; i < 3u; ++i) h = decalKeyStep(h, DECAL_APPLY_BITS(d.emissive[i]));
    h = decalKeyStep(h, DECAL_APPLY_BITS(d.opacity));
    h = decalKeyStep(h, DECAL_APPLY_BITS(d.normalScale));
    h = decalKeyStep(h, DECAL_APPLY_BITS(d.roughness));
    h = decalKeyStep(h, DECAL_APPLY_BITS(d.metallic));
    h = decalKeyStep(h, DECAL_APPLY_BITS(d.occlusion));
    h = decalKeyStep(h, d.reserved[0]);
    h = decalKeyStep(h, d.reserved[1]);
    h = decalKeyStep(h, d.baseColorTex);
    h = decalKeyStep(h, d.normalTex);
    h = decalKeyStep(h, d.ormTex);
    h = decalKeyStep(h, d.emissiveTex);
    h = decalKeyStep(h, d.flags);
    h = decalKeyStep(h, d.instanceSlot);
    return decalKeyFinal(h);
}
/// Folds a row key into the pixel's key in visit order; never returns 0 (0 = "no keyed row").  Two different row sets collide with
/// probability 2^-31 (declared).
DECAL_APPLY_FN u32 decalKeyCombine(u32 key, u32 rowKey) {
    PHOSPHOR_FP_STRICT
    return decalKeyFinal(decalKeyStep(key, rowKey)) | 1u;
}
/// The guide's material revision: the epoch itself without a keyed row (key 0).
DECAL_APPLY_FN u32 decalMaterialRevision(u32 historyEpoch, u32 key) {
    PHOSPHOR_FP_STRICT
    return historyEpoch ^ key;
}
/// One row blended over `s` (the channels of `d.flags` only).
DECAL_APPLY_FN DecalSurface decalBlendRow(const DECAL_APPLY_DEV GPUDecal& d, DecalSurface s) {
    PHOSPHOR_FP_STRICT
    const float w = d.opacity * d.baseColor[3];
    const float k = 1.0f - w;
    if ((d.flags & DECAL_CHANNEL_BASE_COLOR) != 0u) {
        s.r = s.r * k + d.baseColor[0] * w;
        s.g = s.g * k + d.baseColor[1] * w;
        s.b = s.b * k + d.baseColor[2] * w;
    }
    if ((d.flags & DECAL_CHANNEL_ROUGHNESS) != 0u)
        s.roughness = DECAL_APPLY_CLAMP(s.roughness * k + d.roughness * w, DECAL_ROUGHNESS_MIN, 1.0f);
    if ((d.flags & DECAL_CHANNEL_METALLIC) != 0u)
        s.metallic = DECAL_APPLY_CLAMP(s.metallic * k + d.metallic * w, 0.0f, 1.0f);
    if ((d.flags & DECAL_CHANNEL_OCCLUSION) != 0u) s.occlusion = s.occlusion * k + d.occlusion * w;
    return s;
}
/// F16 ticket 39: (1, 1, 1, 1), the texel of a row without texture: the textured blend is then decalBlendRow bit for bit.
DECAL_APPLY_FN DecalTexel decalWhiteTexel() {
    PHOSPHOR_FP_STRICT
    DecalTexel t;
    t.r = 1.0f;
    t.g = 1.0f;
    t.b = 1.0f;
    t.a = 1.0f;
    return t;
}
/// F16 ticket 39: the fetch of decalApplyConstant: white for every index (the gradients are not read).
struct DecalWhiteTexels {
    DecalTexel sample(u32, DecalUv, DecalUv, DecalUv) const { return decalWhiteTexel(); }
};
// RED STUBS (F16 ticket 39, step 1): inert, replaced by the textured blend in step 2.
DECAL_APPLY_FN float decalRowWeight(const DECAL_APPLY_DEV GPUDecal& d, DecalTexel) {
    PHOSPHOR_FP_STRICT
    return d.opacity * d.baseColor[3];
}
DECAL_APPLY_FN DecalSurface decalBlendRowTexel(const DECAL_APPLY_DEV GPUDecal& d, DecalSurface s, DecalTexel, DecalTexel) {
    PHOSPHOR_FP_STRICT
    return decalBlendRow(d, s);
}
/// F16 ticket 39: gradients that decalUvGradients maps to one box per pixel (grazing 1, everything else zero).
DECAL_APPLY_FN DecalPositionGradients decalNoGradients() {
    PHOSPHOR_FP_STRICT
    DecalPositionGradients g;
    g.dPdx.x = 0.0f;
    g.dPdx.y = 0.0f;
    g.dPdx.z = 0.0f;
    g.dPdy = g.dPdx;
    g.normal = g.dPdx;
    g.grazing = 1u;
    return g;
}
/// F16 ticket 39: decalPositionGradients with the ray basis of the frame block `f` (ticket 37's writer: decalFrameBlock).
DECAL_APPLY_FN DecalPositionGradients decalFrameGradients(const DECAL_APPLY_DEV GPUDecalFrame& f, DecalVec3 p, DecalVec3 ng, DecalVec3 eye,
                                                          u32 px, u32 py) {
    PHOSPHOR_FP_STRICT
    DecalVec3 ray00, rayDx, rayDy;
    ray00.x = f.ray00[0];
    ray00.y = f.ray00[1];
    ray00.z = f.ray00[2];
    rayDx.x = f.rayDx[0];
    rayDx.y = f.rayDx[1];
    rayDx.z = f.rayDx[2];
    rayDy.x = f.rayDy[0];
    rayDy.y = f.rayDy[1];
    rayDy.z = f.rayDy[2];
    return decalPositionGradients(p, ng, px, py, eye, ray00, rayDx, rayDy);
}
DECAL_APPLY_FN DecalPositionGradients decalQuadGradients(DecalVec3, DecalVec3, u32, DecalVec3, u32) {
    PHOSPHOR_FP_STRICT
    return decalNoGradients();
}
DECAL_APPLY_FN DecalSurface decalFactorSurface(const DECAL_APPLY_DEV GPUMaterial&) {
    PHOSPHOR_FP_STRICT
    DecalSurface s;
    s.r = 0.0f;
    s.g = 0.0f;
    s.b = 0.0f;
    s.roughness = 0.0f;
    s.metallic = 0.0f;
    s.occlusion = 0.0f;
    return s;
}
/// The two mask words of the tile holding pixel (px, py); {0, 0} outside the tile grid.
DECAL_APPLY_FN DecalMaskPair decalMaskAt(const DECAL_APPLY_DEV u32* masks, u32 tilesX, u32 tilesY, u32 px, u32 py) {
    PHOSPHOR_FP_STRICT
    DecalMaskPair m;
    m.lo = 0u;
    m.hi = 0u;
    const u32 tx = px / DECAL_TILE, ty = py / DECAL_TILE;
    if (tx >= tilesX || ty >= tilesY) return m;
    const u32 first = DECAL_MASK_WORDS * (ty * tilesX + tx); // named: no product inside a subscript (tidy, as
                                                             // decal_mask.cpp:112)
    m.lo = masks[first];
    m.hi = masks[first + 1u];
    return m;
}
/// Every row of `mask` (ascending bit order) that has a channel of DECAL_APPLY_CHANNELS and contains `worldPos`, blended over `s` in
/// table order; `applied` counts them.  With `keyed`, every row that passed the box test with w = opacity x baseColor.a > 0 folds
/// decalRowKey(row, i) into `key` (decalKeyCombine, visit order); without it `key` stays 0.
DECAL_APPLY_FN DecalApplyResult decalApplyConstant(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask,
                                                   DecalVec3 worldPos, DecalSurface s, bool keyed = false) {
    PHOSPHOR_FP_STRICT
    DecalApplyResult out;
    out.surface = s;
    out.applied = 0u;
    out.key = 0u;
    const u32 n = count < DECAL_MAX ? count : DECAL_MAX;
    for (u32 word = 0u; word < DECAL_MASK_WORDS; ++word) {
        u32 bits = word == 0u ? mask.lo : mask.hi;
        for (u32 step = 0u; step < 32u && bits != 0u; ++step) {
            const u32 i = word * 32u + DECAL_APPLY_CTZ(bits);
            bits &= bits - 1u;
            if (i >= n) return out;
            const DECAL_APPLY_DEV GPUDecal& row = rows[i];
            if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue;
            if (!decalInside(decalLocal(row, worldPos))) continue;
            out.surface = decalBlendRow(row, out.surface);
            ++out.applied;
            if (keyed && row.opacity * row.baseColor[3] > 0.0f) out.key = decalKeyCombine(out.key, decalRowKey(row, i));
        }
    }
    return out;
}
// RED STUB (F16 ticket 39, step 1): the base loop, replaced by the template row loop in step 2.
template <typename Fetch>
DECAL_APPLY_FN DecalApplyResult decalApply(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask, DecalVec3 worldPos, DecalSurface s,
                                           bool keyed, DecalPositionGradients, float, DECAL_APPLY_THREAD const Fetch&) {
    PHOSPHOR_FP_STRICT
    return decalApplyConstant(rows, count, mask, worldPos, s, keyed);
}
PHOSPHOR_STATIC_ASSERT(sizeof(DecalSurface) == 24, "DecalSurface: six floats");
PHOSPHOR_STATIC_ASSERT(DECAL_APPLY_CHANNELS == 29u, "colour, roughness, metallic, occlusion");
PHOSPHOR_STATIC_ASSERT(DECAL_MASK_WORDS == 2u, "two mask words: rows 0-31, 32-63");
PHOSPHOR_STATIC_ASSERT(sizeof(GPUDecal) == 128, "decalRowKey hashes the 32 words of a row");
} // namespace phosphor
#undef DECAL_APPLY_FN
#undef DECAL_APPLY_DEV
#undef DECAL_APPLY_CTZ
#undef DECAL_APPLY_CLAMP
#undef DECAL_APPLY_BITS
#undef DECAL_APPLY_THREAD
