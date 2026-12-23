#pragma once
// F16.43 decision C (G43b): the sampling footprint and coverage alpha of the transparency surface fragments, one helper for all of
// them: transparency_burst_fs and transparency_unlit_fs call it directly, the six lit entry points (transparency_lit_fs, _fs_vc,
// _rt_fs, _rt_fs_vc, _csm_fs, _csm_fs_vc) through transparency_shading.h's overload.  MSL only; include after gpu_types.h and
// `using namespace metal`.
//
// The opaque alpha test of a frame is visibility_alpha_lit_* with lighting receivers (gradient2d(dfdx(uv) * exp2(mipBias), ...)) and
// visibility_alpha_* under legacy lighting (the implicit LOD with bias(mipBias): the F7/F8 forward-reference contract, which
// forward_fs's raw derivatives meet).  The backend evaluates the two forms differently at mip-boundary texels (G43: filtered alpha
// 2^-12 against 0), so a blended cut-out agrees with its opaque alpha test only when it samples its coverage alpha in the same form.
// The CPU sets TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT from the predicate that selects the opaque entry points (opaqueLightingReceivers,
// options/launch_options.h); --debug-transparency-corrupt footprint-lit forces it (the negative control of gate 43's legacy variant).
//
// Both configurations shade (every material sample) with the derivatives scaled by exp2(mipBias).  Under legacy lighting the coverage
// alpha is visibility_alpha_fs's expression: the base colour's alpha sampled with the implicit LOD and bias(mipBias) through the same
// sampler state, rounded to half, times the base colour factor.  Call it first, in uniform control flow and before any discard: the
// implicit sample takes the quad's derivatives.

struct TransparencyFootprint {
    float2 uvDx;     // dfdx(uv) * exp2(mipBias): the gradients of every shading sample
    float2 uvDy;     // dfdy(uv) * exp2(mipBias)
    bool   legacy;   // !(p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT): the opaque alpha test is visibility_alpha_*
    bool   own;      // `coverage` is the opaque alpha test's alpha (the lit fragments always; the unlit / burst ones under legacy only)
    float  coverage; // the opaque alpha test's alpha when `own` (0 otherwise)
};

// `uv` is the interpolated uv, `baseUv` the base colour slot's (uv: the unlit and burst fragments sample no transform).
template <typename Handle>
static TransparencyFootprint transparencyFootprint(constant GPUTransparencyParams& p, float2 uv, float2 baseUv, const device GPUMaterial& m,
                                                   const device Handle* textures) {
    TransparencyFootprint f;
    const float scale = exp2(p.mipBias);
    f.uvDx     = dfdx(uv) * scale;
    f.uvDy     = dfdy(uv) * scale;
    f.legacy   = (p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u;
    f.own      = f.legacy;
    f.coverage = 0.0f;
    if (f.legacy) {
        constexpr sampler sampling(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
        f.coverage = m.baseColor[3] * (m.baseColorTex == INVALID_TEXTURE_INDEX
                                           ? 1.0f
                                           : float(half(textures[m.baseColorTex].tex.sample(sampling, baseUv, bias(p.mipBias)).a)));
    }
    return f;
}

// The alpha a fragment cuts and blends with: the opaque alpha test's when the footprint owns it (times the vertex colour's alpha in the
// _vc fragments, as visibility_alpha_vc_fs / visibility_alpha_lit_vc_fs test it), the shaded alpha otherwise (the unlit and burst
// fragments in the explicit form: their shaded alpha is visibility_alpha_lit_fs's expression, and they draw no layer stack).
static float transparencyCoverage(TransparencyFootprint f, float shaded, float vertexAlpha = 1.0f) {
    return f.own ? f.coverage * vertexAlpha : shaded;
}

#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // the lit modules (transparency_shading.h, after material_shading.h: TextureHandle,
                                            // texXfForOn, layerCoverage and LayerAlphaGrad)
// F16.43 decision C (G43b) and G43b review item 1: the lit fragments' footprint and coverage, in both configurations the opaque alpha
// test's alpha computed here with that test's samplers, transform policy and derivatives, never shadeSurface's alpha:
//   - the base colour slot through its texture transform (texXfForOn: a runtime flag test, as visibility_alpha_tt_fs and
//     visibility_alpha_lit_tt_fs apply it; a material without one keeps uv, so visibility_alpha_fs / visibility_alpha_lit_fs), sampled
//     with max_anisotropy(8) and either bias(mipBias) (legacy: the implicit derivatives follow the transformed uv) or the transformed
//     exp2(mipBias)-scaled gradients (explicit), rounded to half, times the base colour factor;
//   - times visibilityStackAlpha's layer-stack factor (F15.4 ticket 23; 1 for any other material): layerCoverage with LayerAlphaGrad
//     (clamp-to-edge mask WITHOUT anisotropy, transforms always applied) at uv and the exp2(mipBias)-scaled raw gradients.  shadeSurface
//     resolves a stack with LayerRasterSamples (kMaskSampler, max_anisotropy(8); transforms only with kTextureTransform), so at a
//     grazing footprint its stack alpha can cross the cutoff where the opaque test's does not.
// --debug-transparency-corrupt stack-raster (explicit form only) hands the fragment shadeSurface's alpha again: the state before the fix.
// The first statement of every lit body.
static __attribute__((unused)) TransparencyFootprint transparencyFootprint(constant GPUTransparencyParams& p, float2 uv,
                                                                          const device GPUMaterial* materials, uint materialIndex,
                                                                          const device TextureHandle* textures,
                                                                          constant FrameConstants& frame) {
    const device GPUMaterial& m = materials[materialIndex];
    TransparencyFootprint f;
    const float scale = exp2(p.mipBias);
    f.uvDx   = dfdx(uv) * scale;
    f.uvDy   = dfdy(uv) * scale;
    f.legacy = (p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u;
    f.own    = f.legacy || p.corrupt != TRANSPARENCY_CORRUPT_STACK_RASTER;
    float2 baseUv = uv, baseDx = f.uvDx, baseDy = f.uvDy;
    const TexXf baseXf = texXfForOn(frame.materialExtensions, m.flags, m.textureTransformIndex);
    texXfUvOn(baseXf, TT_SLOT_BASE_COLOR, baseUv, baseDx, baseDy);
    // Battery decision D10's negative control (--debug-transparency-corrupt tt-gradient; the SceneStore sets the bit only for it):
    // sampleSlot's rule, the shifted uv with the gradients that did not go through the matrix, so the control reaches the coverage as
    // it reached shadeSurface's alpha before G43b review item 1 (G43b review round 2 item 4).  The legacy form samples with implicit
    // derivatives: the bit changes nothing there.
    if (texXfHasOn(baseXf, TT_SLOT_BASE_COLOR) && (baseXf.mask & TT_DEBUG_GRADIENT_UNTRANSFORMED) != 0u) {
        baseDx = f.uvDx;
        baseDy = f.uvDy;
    }
    constexpr sampler sampling(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    float alpha = 1.0f;
    if (m.baseColorTex != INVALID_TEXTURE_INDEX)
        alpha = float(half((f.legacy ? textures[m.baseColorTex].tex.sample(sampling, baseUv, bias(p.mipBias))
                                     : textures[m.baseColorTex].tex.sample(sampling, baseUv, gradient2d(baseDx, baseDy))).a));
    f.coverage = m.baseColor[3] * alpha;
    f.coverage *= layerCoverage<TextureHandle, LayerAlphaGrad>(m, materials, textures, uv, f.uvDx, f.uvDy, frame.materialExtensions);
    return f;
}
#endif
