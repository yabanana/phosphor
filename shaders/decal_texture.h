#pragma once
// F16 ticket 39: the texture fetch of the decal row loop (renderer/decal_apply.h: decalApply<Fetch>), in the decal module only (included by
// shaders/decal_hook.h, which shaders/material_shading.h includes inside the PHOSPHOR_DECAL_MODULE block).  The declared sampler of support id
// decal_textures_isotropic_trilinear: trilinear (linear filter, linear mip filter), NO anisotropy, clamp to edge so nothing wraps across the
// box border.  The gradients are the analytic ones of decal_math.h (decalUvGradients), passed explicitly: no raster derivative, no explicit
// level and no bias.  Sampling is not arithmetic; an sRGB texture is decoded by the sampler before filtering.  The table is the bindless
// texture table every site already binds (TextureHandle of material_shading.h).
constexpr sampler kDecalSampler(filter::linear, mip_filter::linear, address::clamp_to_edge);
typedef const device TextureHandle* DecalTextureTable;
struct DecalTextureFetch {
    DecalTextureTable table;
    DecalTexel sample(uint index, DecalUv uv, DecalUv dx, DecalUv dy) const {
        const float4 t = table[index].tex.sample(kDecalSampler, float2(uv.u, uv.v), gradient2d(float2(dx.u, dx.v), float2(dy.u, dy.v)));
        DecalTexel o;
        o.r = t.r;
        o.g = t.g;
        o.b = t.b;
        o.a = t.a;
        return o;
    }
};
