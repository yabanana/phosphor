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
#else
#include <bit>
#include <cmath>
#define DECAL_APPLY_FN inline
#define DECAL_APPLY_DEV
#define DECAL_APPLY_CTZ(x) static_cast<u32>(std::countr_zero(x))
#define DECAL_APPLY_CLAMP(x, lo, hi) std::fmin(std::fmax((x), (lo)), (hi))
#define DECAL_APPLY_BITS(x) std::bit_cast<u32>(x)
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
// RED STUBS (ticket 42 step 1): the key maths arrives in step 2.
PHOSPHOR_GPU_CONSTANT u32 DECAL_KEY_BASIS = 2166136261u; // FNV-1a offset basis
PHOSPHOR_GPU_CONSTANT u32 DECAL_KEY_PRIME = 16777619u;   // FNV-1a prime
DECAL_APPLY_FN u32 decalKeyStep(u32, u32) { return 0u; }
DECAL_APPLY_FN u32 decalKeyFinal(u32) { return 0u; }
DECAL_APPLY_FN u32 decalRowKey(const DECAL_APPLY_DEV GPUDecal&, u32) { return 0u; }
DECAL_APPLY_FN u32 decalKeyCombine(u32, u32) { return 0u; }
DECAL_APPLY_FN u32 decalMaterialRevision(u32, u32) { return 0u; }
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
/// table order; `applied` counts them.
DECAL_APPLY_FN DecalApplyResult decalApplyConstant(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask,
                                                   DecalVec3 worldPos, DecalSurface s, [[maybe_unused]] bool keyed = false) {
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
        }
    }
    return out;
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
