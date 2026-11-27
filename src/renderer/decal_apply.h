#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 38b1 -- constant-decal application, shared by C++ (the doctests of tests/test_decal_apply.cpp) and MSL (the decal module,
// through shaders/decal_hook.h).  This file holds the ONLY decal arithmetic of the shader hook: the hook copies values in and out and
// calls decalApply (ticket 39: the ONE textured row loop; decalApplyConstant is its white-texel wrapper).  The texture fetch itself is
// sampling, not arithmetic, and lives in shaders/decal_texture.h; the gradients are analytic (decal_math.h), never a raster derivative.
//
// Per enabled channel, in table order: p = p * (1 - w) + d * w with w = opacity x baseColor.a x texel.a (ticket 39; texel.a = 1 without a
// texture; never `mix`: p + (d - p) w is not exact at w = 1).  At w = 1 the products are p * 0 = +0 and d * 1 = d, so the sum is d bit for bit (also under any contraction:
// fma(p, 0, d) = d), which is what the material path computes for a material carrying the same parameters (factor x 1.0).  Roughness
// is re-clamped to [0.04, 1] and metallic to [0, 1] after each blend (as material_shading.h does for the base parameters); occlusion
// and colour are not clamped.  F16 ticket 40: the NORMAL and EMISSION rows are visited, sampled and summed into DecalApplyResult::shade by
// decalShadeRow; they change no base parameter, do not count in `applied` and never key.
//
// A row is visited in ascending bit order of the tile mask (word 0 = rows 0-31, word 1 = rows 32-63), bounded by `count` and
// DECAL_MAX; the first set bit at or beyond the bound ends the loop.  Ticket 41's slot test is decalSlotMask, applied by the hook to the tile mask
// before the row loop.  A
// pixel that no row covers gets `applied == 0`: the hook then writes nothing, so a pixel outside every decal is the pixel of a frame
// without decals.
//
// F16 ticket 42: the decal history key of outcome B.  Under DECAL_FRAME_FLAG_HISTORY_KEY (the test-only switch
// PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1) the row loop also folds a hash of every covering row into `key`, which the guides kernel
// folds into the guide's materialRevision so that both history tests reject where a decal appeared, changed or moved.  Rows without an
// apply channel never key; ticket 39's texture alpha joins `w`; ticket 41's slot test (decalSlotMask) precedes the box test, so a foreign slot's attached row neither blends nor keys.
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
/// F16 ticket 40: the channels a row is visited for: the four of DECAL_APPLY_CHANNELS, the normal and the emission.
PHOSPHOR_GPU_CONSTANT u32 DECAL_VISIT_CHANNELS = DECAL_APPLY_CHANNELS | DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_EMISSION;
PHOSPHOR_GPU_CONSTANT float DECAL_ROUGHNESS_MIN = 0.04f;
/// The base parameters a decal changes.
struct DecalSurface {
    float r, g, b;
    float roughness, metallic, occlusion;
};
/// F16 ticket 40: what the row loop gives shadeSurface besides the base parameters: the summed volume gradient of the normal rows, the summed
/// emission of the emission rows, and the summed projector axis of the normal rows (read only by the normal-lerp control).
struct DecalShade {
    DecalVec3 gradient, emission, axis;
};
struct DecalApplyResult {
    DecalSurface surface;
    u32          applied;
    u32          key; // F16 ticket 42: the pixel's decal history key (0: no keyed row)
    DecalShade   shade; // F16 ticket 40: the normal and emission sums (decalShadeRow)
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
/// F16 ticket 39: w = opacity x baseColor.a x texel.a (decision 09: the texture alpha joins w; ticket 42's key tests this w).
DECAL_APPLY_FN float decalRowWeight(const DECAL_APPLY_DEV GPUDecal& d, DecalTexel base) {
    PHOSPHOR_FP_STRICT
    return d.opacity * d.baseColor[3] * base.a;
}
/// F16 ticket 39: decalBlendRow with the row's texels: colour = baseColor.rgb x base.rgb, roughness = roughness x orm.g, metallic =
/// metallic x orm.b, occlusion = occlusion x orm.r (02's ORM layout), w = decalRowWeight.  Two white texels give decalBlendRow bit for bit.
DECAL_APPLY_FN DecalSurface decalBlendRowTexel(const DECAL_APPLY_DEV GPUDecal& d, DecalSurface s, DecalTexel base, DecalTexel orm) {
    PHOSPHOR_FP_STRICT
    const float w = decalRowWeight(d, base);
    const float k = 1.0f - w;
    if ((d.flags & DECAL_CHANNEL_BASE_COLOR) != 0u) {
        s.r = s.r * k + (d.baseColor[0] * base.r) * w;
        s.g = s.g * k + (d.baseColor[1] * base.g) * w;
        s.b = s.b * k + (d.baseColor[2] * base.b) * w;
    }
    if ((d.flags & DECAL_CHANNEL_ROUGHNESS) != 0u)
        s.roughness = DECAL_APPLY_CLAMP(s.roughness * k + (d.roughness * orm.g) * w, DECAL_ROUGHNESS_MIN, 1.0f);
    if ((d.flags & DECAL_CHANNEL_METALLIC) != 0u)
        s.metallic = DECAL_APPLY_CLAMP(s.metallic * k + (d.metallic * orm.b) * w, 0.0f, 1.0f);
    if ((d.flags & DECAL_CHANNEL_OCCLUSION) != 0u) s.occlusion = s.occlusion * k + (d.occlusion * orm.r) * w;
    return s;
}
/// F16 ticket 40: (0.5, 0.5, 1, 1), the normal texel of a row without normal texture: tangent-space (0, 0, 1), no bend.
DECAL_APPLY_FN DecalTexel decalFlatNormalTexel() {
    PHOSPHOR_FP_STRICT
    DecalTexel t;
    t.r = 0.5f;
    t.g = 0.5f;
    t.b = 1.0f;
    t.a = 1.0f;
    return t;
}
/// F16 ticket 40: a DecalShade of zeros (no normal and no emission row).
DECAL_APPLY_FN DecalShade decalNoShade() {
    PHOSPHOR_FP_STRICT
    DecalShade s;
    s.gradient.x = 0.0f;
    s.gradient.y = 0.0f;
    s.gradient.z = 0.0f;
    s.emission = s.gradient;
    s.axis = s.gradient;
    return s;
}
/// F16 ticket 40: row `d`'s share of the sums, with w = decalRowWeight(d, base) (decision 09: the decal alpha scales the gradient and the
/// emission): with DECAL_CHANNEL_NORMAL, gradient += decalNormalGradient(2 normal.rgb - 1, d) x w and axis += decalAxis(d, 2) x w; with
/// DECAL_CHANNEL_EMISSION, emission += (emissive x emission.rgb) x w.  A field of a channel the row does not carry is returned bit for bit.
DECAL_APPLY_FN DecalShade decalShadeRow(const DECAL_APPLY_DEV GPUDecal& d, DecalShade s, DecalTexel base, DecalTexel normal, DecalTexel emission) {
    PHOSPHOR_FP_STRICT
    const float w = decalRowWeight(d, base);
    if ((d.flags & DECAL_CHANNEL_NORMAL) != 0u) {
        DecalVec3 tn;
        tn.x = normal.r * 2.0f - 1.0f;
        tn.y = normal.g * 2.0f - 1.0f;
        tn.z = normal.b * 2.0f - 1.0f;
        const DecalVec3 g = decalNormalGradient(tn, d);
        const DecalVec3 z = decalAxis(d, 2u);
        s.gradient.x = s.gradient.x + g.x * w;
        s.gradient.y = s.gradient.y + g.y * w;
        s.gradient.z = s.gradient.z + g.z * w;
        s.axis.x = s.axis.x + z.x * w;
        s.axis.y = s.axis.y + z.y * w;
        s.axis.z = s.axis.z + z.z * w;
    }
    if ((d.flags & DECAL_CHANNEL_EMISSION) != 0u) {
        s.emission.x = s.emission.x + (d.emissive[0] * emission.r) * w;
        s.emission.y = s.emission.y + (d.emissive[1] * emission.g) * w;
        s.emission.z = s.emission.z + (d.emissive[2] * emission.b) * w;
    }
    return s;
}
/// F16 ticket 40 (DEC-4): the receiver's shading normal `n` (unit, after the material's normal map) bent by the decals' summed volume gradient
/// `g`: normalize(n / max(n . n0, DECAL_NORMAL_MIN_Z) + decalProjectGradient(g, n0)), n0 the unit shading normal before the material's map.
/// n / (n . n0) = n0 + the material's own surface gradient whatever tangent frame built n (that frame is orthogonal to n0): the decal ADDS to
/// the receiver's relief (decision 09).  `n` bit for bit when g is (0, 0, 0) or the sum has no length.
DECAL_APPLY_FN DecalVec3 decalBendNormal(DecalVec3 n, DecalVec3 n0, DecalVec3 g) {
    PHOSPHOR_FP_STRICT
    if (g.x == 0.0f && g.y == 0.0f && g.z == 0.0f) return n;
    const float c = decalDot(n, n0);
    const float k = 1.0f / (c > DECAL_NORMAL_MIN_Z ? c : DECAL_NORMAL_MIN_Z);
    const DecalVec3 t = decalProjectGradient(g, n0);
    DecalVec3 v;
    v.x = n.x * k + t.x;
    v.y = n.y * k + t.y;
    v.z = n.z * k + t.z;
    const float len = PHOSPHOR_SQRT(decalDot(v, v));
    if (!(len > 0.0f)) return n;
    const float inv = 1.0f / len;
    v.x = v.x * inv;
    v.y = v.y * inv;
    v.z = v.z * inv;
    return v;
}
/// F16 ticket 40, test only (--debug-decals-corrupt normal-lerp, DECALS bit 8): the "blend with the projector direction" practice DEC-4's
/// control must fail.  The decal's normal in world space t = normalize(s.gradient + s.axis) (one row: normalize(g.x X - g.y Y + Z), its
/// tangent-space normal through the projector frame), mixed into `n` with w = min(|s.axis|, 1): normalize(n (1 - w) + t w).  `n` bit for bit
/// when no normal row covers the pixel (s.axis zero).
DECAL_APPLY_FN DecalVec3 decalLerpNormal(DecalVec3 n, DecalShade s) {
    PHOSPHOR_FP_STRICT
    const float a = PHOSPHOR_SQRT(decalDot(s.axis, s.axis));
    if (!(a > 0.0f)) return n;
    const float w = a < 1.0f ? a : 1.0f;
    DecalVec3 t;
    t.x = s.gradient.x + s.axis.x;
    t.y = s.gradient.y + s.axis.y;
    t.z = s.gradient.z + s.axis.z;
    const float tl = PHOSPHOR_SQRT(decalDot(t, t));
    if (!(tl > 0.0f)) return n;
    const float ti = 1.0f / tl;
    const float k = 1.0f - w;
    DecalVec3 m;
    m.x = n.x * k + (t.x * ti) * w;
    m.y = n.y * k + (t.y * ti) * w;
    m.z = n.z * k + (t.z * ti) * w;
    const float ml = PHOSPHOR_SQRT(decalDot(m, m));
    if (!(ml > 0.0f)) return n;
    const float mi = 1.0f / ml;
    m.x = m.x * mi;
    m.y = m.y * mi;
    m.z = m.z * mi;
    return m;
}
/// F16 ticket 40 (DEC-7): `c` + `e` per channel (the decals' emission joins the colour); `c` bit for bit when `e` is (0, 0, 0).
DECAL_APPLY_FN DecalVec3 decalAddEmission(DecalVec3 c, DecalVec3 e) {
    PHOSPHOR_FP_STRICT
    if (e.x == 0.0f && e.y == 0.0f && e.z == 0.0f) return c;
    c.x = c.x + e.x;
    c.y = c.y + e.y;
    c.z = c.z + e.z;
    return c;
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
/// F16 ticket 39, test only (--debug-decals-corrupt quad-derivatives): the gradients a 2x2-quad difference gives: dP/dx = px - p (px the
/// world position of pixel (x ^ 1, y)), dP/dy = py - p; a partner whose valid flag is 0 gives 0 on its axis; normal 0, never grazing.
DECAL_APPLY_FN DecalPositionGradients decalQuadGradients(DecalVec3 p, DecalVec3 px, u32 pxValid, DecalVec3 py, u32 pyValid) {
    PHOSPHOR_FP_STRICT
    DecalPositionGradients g;
    g.dPdx.x = 0.0f;
    g.dPdx.y = 0.0f;
    g.dPdx.z = 0.0f;
    g.dPdy = g.dPdx;
    g.normal = g.dPdx;
    g.grazing = 0u;
    if (pxValid != 0u) {
        g.dPdx.x = px.x - p.x;
        g.dPdx.y = px.y - p.y;
        g.dPdx.z = px.z - p.z;
    }
    if (pyValid != 0u) {
        g.dPdy.x = py.x - p.x;
        g.dPdy.y = py.y - p.y;
        g.dPdy.z = py.z - p.z;
    }
    return g;
}
/// F16 ticket 39, test only: the factor-only base parameters of material `m` (shadeSurface's values for a material without textures,
/// material_shading.h:771-773): colour = baseColor.rgb, roughness = clamp(roughness, 0.04, 1), metallic = clamp(metallic, 0, 1), occlusion 1.
DECAL_APPLY_FN DecalSurface decalFactorSurface(const DECAL_APPLY_DEV GPUMaterial& m) {
    PHOSPHOR_FP_STRICT
    DecalSurface s;
    s.r = m.baseColor[0];
    s.g = m.baseColor[1];
    s.b = m.baseColor[2];
    s.roughness = DECAL_APPLY_CLAMP(m.roughness, DECAL_ROUGHNESS_MIN, 1.0f);
    s.metallic = DECAL_APPLY_CLAMP(m.metallic, 0.0f, 1.0f);
    s.occlusion = 1.0f;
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
/// F16 ticket 41: `mask` without the rows of attached decals (DECAL_FLAG_ATTACHED) whose instanceSlot is not `instanceSlot`, when
/// `slotTest` (GPUDecalFrame::flags DECAL_FRAME_FLAG_SLOT_TEST): an attached decal decorates only the pixels of its instance.  Rows
/// 0 .. n - 1 are visited in table order, n = min(count, DECAL_MAX) as in decalApply; a bit at or beyond n is never visited and is kept
/// (decalApply's loop ends there).  A removed row is never visited by decalApply: it neither blends nor keys (ticket 42: the slot test
/// precedes the box test).  Integer only, a plain bounded loop without a bit scan (39's T11 pins the row loop's single bit scan).
DECAL_APPLY_FN DecalMaskPair decalSlotMask(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask, u32 instanceSlot, bool slotTest) {
    PHOSPHOR_FP_STRICT
    DecalMaskPair out = mask;
    if (!slotTest) return out;
    const u32 n = count < DECAL_MAX ? count : DECAL_MAX;
    for (u32 i = 0u; i < n; ++i) {
        const u32 bit = 1u << (i & 31u);
        const u32 word = i < 32u ? out.lo : out.hi;
        if ((word & bit) == 0u) continue;
        const DECAL_APPLY_DEV GPUDecal& row = rows[i];
        if ((row.flags & DECAL_FLAG_ATTACHED) == 0u || row.instanceSlot == instanceSlot) continue;
        if (i < 32u)
            out.lo &= ~bit;
        else
            out.hi &= ~bit;
    }
    return out;
}
/// THE decal row loop (ticket 39; ticket 41's slot test is decalSlotMask, applied to the mask before this loop).  Every row of `mask` (ascending bit order)
/// that has a channel of DECAL_APPLY_CHANNELS and contains `worldPos`, blended over `s` in table order; `applied` counts them.  A row
/// whose base colour or ORM texture index is not INVALID_TEXTURE_INDEX gets its texels from `fetch.sample(index, uv, dx, dy)` with
/// uv = decal.xy + 0.5 and the analytic UV gradients of `g` (decalUvGradients, mipScale included): the base colour texture for every
/// covering row that has one, the ORM texture only when the row has a roughness, metallic or occlusion channel; a row without texture
/// uses the white texel and no fetch.  With `keyed`, every row that passed the box test with w = decalRowWeight > 0 (texture alpha
/// included) folds decalRowKey(row, i) into `key` (decalKeyCombine, visit order); without it `key` stays 0.
/// F16 ticket 40: a row with the normal or emission channel is visited too and its sums go to `shade` (decalShadeRow); they change no base
/// parameter, do not count in `applied` and never key.  The normal texture is sampled only for a row with the normal channel, the emissive
/// texture only for a row with the emission channel; without a texture the flat normal texel / the white texel and no fetch.
template <typename Fetch>
DECAL_APPLY_FN DecalApplyResult decalApply(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask, DecalVec3 worldPos, DecalSurface s,
                                           bool keyed, DecalPositionGradients g, float mipScale, DECAL_APPLY_THREAD const Fetch& fetch) {
    PHOSPHOR_FP_STRICT
    DecalApplyResult out;
    out.surface = s;
    out.applied = 0u;
    out.key = 0u;
    out.shade = decalNoShade();
    const u32 n = count < DECAL_MAX ? count : DECAL_MAX;
    for (u32 word = 0u; word < DECAL_MASK_WORDS; ++word) {
        u32 bits = word == 0u ? mask.lo : mask.hi;
        for (u32 step = 0u; step < 32u && bits != 0u; ++step) {
            const u32 i = word * 32u + DECAL_APPLY_CTZ(bits);
            bits &= bits - 1u;
            if (i >= n) return out;
            const DECAL_APPLY_DEV GPUDecal& row = rows[i];
            if ((row.flags & DECAL_VISIT_CHANNELS) == 0u) continue;
            const DecalVec3 local = decalLocal(row, worldPos);
            if (!decalInside(local)) continue;
            DecalTexel base = decalWhiteTexel();
            DecalTexel orm = decalWhiteTexel();
            DecalTexel normal = decalFlatNormalTexel();
            DecalTexel emission = decalWhiteTexel();
            const bool sampleOrm = row.ormTex != INVALID_TEXTURE_INDEX && (row.flags & DECAL_ORM_CHANNELS) != 0u;
            const bool sampleNormal = row.normalTex != INVALID_TEXTURE_INDEX && (row.flags & DECAL_CHANNEL_NORMAL) != 0u;
            const bool sampleEmission = row.emissiveTex != INVALID_TEXTURE_INDEX && (row.flags & DECAL_CHANNEL_EMISSION) != 0u;
            if (row.baseColorTex != INVALID_TEXTURE_INDEX || sampleOrm || sampleNormal || sampleEmission) {
                const DecalUv uv = decalUv(local);
                const DecalUvGradients dg = decalUvGradients(row, g, mipScale);
                if (row.baseColorTex != INVALID_TEXTURE_INDEX) base = fetch.sample(row.baseColorTex, uv, dg.dx, dg.dy);
                if (sampleOrm) orm = fetch.sample(row.ormTex, uv, dg.dx, dg.dy);
                if (sampleNormal) normal = fetch.sample(row.normalTex, uv, dg.dx, dg.dy);
                if (sampleEmission) emission = fetch.sample(row.emissiveTex, uv, dg.dx, dg.dy);
            }
            out.surface = decalBlendRowTexel(row, out.surface, base, orm);
            out.shade = decalShadeRow(row, out.shade, base, normal, emission);
            if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue; // F16 ticket 40: a normal / emission-only row neither counts nor keys
            ++out.applied;
            if (keyed && decalRowWeight(row, base) > 0.0f) out.key = decalKeyCombine(out.key, decalRowKey(row, i));
        }
    }
    return out;
}
/// The constant path (ticket 38b1): decalApply with the white fetch and no gradients.  A row without texture multiplies by the white
/// texel's 1.0f, which is exact, so this is the old constant loop bit for bit (any index: the white fetch ignores it).
/// F16 ticket 40: its white fetch hands a row with a normal texture the white texel (tangent-space (1, 1, 1)), so the constant path is the
/// evidence of the surface, `applied` and key only (no shader calls it).
DECAL_APPLY_FN DecalApplyResult decalApplyConstant(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask,
                                                   DecalVec3 worldPos, DecalSurface s, bool keyed = false) {
    PHOSPHOR_FP_STRICT
    const DecalWhiteTexels white{};
    return decalApply(rows, count, mask, worldPos, s, keyed, decalNoGradients(), 1.0f, white);
}
PHOSPHOR_STATIC_ASSERT(sizeof(DecalSurface) == 24, "DecalSurface: six floats");
PHOSPHOR_STATIC_ASSERT(DECAL_ORM_CHANNELS == 28u, "roughness, metallic, occlusion");
PHOSPHOR_STATIC_ASSERT(sizeof(DecalTexel) == 16, "DecalTexel: four floats");
PHOSPHOR_STATIC_ASSERT(DECAL_APPLY_CHANNELS == 29u, "colour, roughness, metallic, occlusion");
PHOSPHOR_STATIC_ASSERT(DECAL_VISIT_CHANNELS == 63u, "the six DECAL_CHANNEL_* bits");
PHOSPHOR_STATIC_ASSERT(sizeof(DecalShade) == 36, "three DecalVec3");
PHOSPHOR_STATIC_ASSERT(DECAL_MASK_WORDS == 2u, "two mask words: rows 0-31, 32-63");
PHOSPHOR_STATIC_ASSERT(sizeof(GPUDecal) == 128, "decalRowKey hashes the 32 words of a row");
} // namespace phosphor
#undef DECAL_APPLY_FN
#undef DECAL_APPLY_DEV
#undef DECAL_APPLY_CTZ
#undef DECAL_APPLY_CLAMP
#undef DECAL_APPLY_BITS
#undef DECAL_APPLY_THREAD
