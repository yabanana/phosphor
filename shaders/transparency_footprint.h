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
// core/launch_options.h); --debug-transparency-corrupt footprint-lit forces it (the negative control of gate 43's legacy variant).
//
// Both configurations shade (every material sample) with the derivatives scaled by exp2(mipBias).  Under legacy lighting the coverage
// alpha is visibility_alpha_fs's expression: the base colour's alpha sampled with the implicit LOD and bias(mipBias) through the same
// sampler state, rounded to half, times the base colour factor.  Call it first, in uniform control flow and before any discard: the
// implicit sample takes the quad's derivatives.

struct TransparencyFootprint {
    float2 uvDx;     // dfdx(uv) * exp2(mipBias): the gradients of every shading sample
    float2 uvDy;     // dfdy(uv) * exp2(mipBias)
    bool   legacy;   // !(p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT): the opaque alpha test is visibility_alpha_*
    float  coverage; // legacy only: the opaque alpha test's alpha (0 in the explicit form)
};

// `uv` is the interpolated uv, `baseUv` the base colour slot's (its texture transform applied by the lit overload; uv otherwise).
template <typename Handle>
static TransparencyFootprint transparencyFootprint(constant GPUTransparencyParams& p, float2 uv, float2 baseUv, const device GPUMaterial& m,
                                                   const device Handle* textures) {
    TransparencyFootprint f;
    const float scale = exp2(p.mipBias);
    f.uvDx     = dfdx(uv) * scale;
    f.uvDy     = dfdy(uv) * scale;
    f.legacy   = (p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u;
    f.coverage = 0.0f;
    if (f.legacy) {
        constexpr sampler sampling(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
        f.coverage = m.baseColor[3] * (m.baseColorTex == INVALID_TEXTURE_INDEX
                                           ? 1.0f
                                           : float(half(textures[m.baseColorTex].tex.sample(sampling, baseUv, bias(p.mipBias)).a)));
    }
    return f;
}

// The alpha a fragment cuts and blends with: the opaque alpha test's under legacy lighting (times the vertex colour's alpha in the _vc
// fragments, as visibility_alpha_vc_fs tests it), the shaded alpha in the explicit form.
static float transparencyCoverage(TransparencyFootprint f, float shaded, float vertexAlpha = 1.0f) {
    return f.legacy ? f.coverage * vertexAlpha : shaded;
}

#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // the lit modules (transparency_shading.h, after material_shading.h: TextureHandle,
                                            // texXfForOn, layerCoverage and LayerAlphaGrad)
// F16.43 decision C (G43b): the lit fragments' footprint and coverage (this header's first overload).  The base colour slot is
// sampled at its uv through the slot's texture transform (visibility_alpha_tt_fs's; unchanged for a material without one, so
// visibility_alpha_fs's uv), and under legacy lighting the coverage takes visibilityStackAlpha's layer-stack factor (F15.4 ticket 23;
// 1 for any other material): it is the opaque alpha test's alpha.  The first statement of every lit body.
static __attribute__((unused)) TransparencyFootprint transparencyFootprint(constant GPUTransparencyParams& p, float2 uv,
                                                                          const device GPUMaterial* materials, uint materialIndex,
                                                                          const device TextureHandle* textures,
                                                                          constant FrameConstants& frame) {
    const device GPUMaterial& m = materials[materialIndex];
    float2 baseUv = uv, noDx = float2(0.0f), noDy = float2(0.0f); // the implicit derivatives follow the transformed uv
    texXfUvOn(texXfForOn(frame.materialExtensions, m.flags, m.textureTransformIndex), TT_SLOT_BASE_COLOR, baseUv, noDx, noDy);
    TransparencyFootprint f = transparencyFootprint(p, uv, baseUv, m, textures);
    if (f.legacy)
        f.coverage *= layerCoverage<TextureHandle, LayerAlphaGrad>(m, materials, textures, uv, f.uvDx, f.uvDy, frame.materialExtensions);
    return f;
}
#endif
