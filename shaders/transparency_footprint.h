#pragma once
// The sampling footprint and coverage alpha of the lit body (shaders/transparency_lit_body.inc).  MSL only; include
// after material_shading.h (TextureHandle, texXfForOn, layerCoverage and LayerAlphaGrad).
//
// The opaque alpha test of a frame is visibility_alpha_lit_* with lighting receivers (gradient2d(dfdx(uv) *
// exp2(mipBias), ...)) and visibility_alpha_* under legacy lighting (the implicit LOD with bias(mipBias), which
// forward_fs's raw derivatives meet).  The backend evaluates the two forms differently at mip-boundary texels (a
// filtered alpha of 2^-12 against 0), so a blended cut-out agrees with its opaque alpha test only when it samples its
// coverage alpha in the same form.  The CPU sets TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT from the predicate that selects
// the opaque entry points (opaqueLightingReceivers, options/launch_options.h); --debug-transparency-corrupt
// footprint-lit forces it.

struct TransparencyFootprint {
    float2 uvDx;     // dfdx(uv) * exp2(mipBias): the gradients of every shading sample, in both forms
    float2 uvDy;     // dfdy(uv) * exp2(mipBias)
    float  coverage; // the opaque alpha test's alpha, without the vertex colour's
};

// Call it first, in uniform control flow and before any discard: the implicit sample takes the quad's derivatives.  The
// coverage is computed with the opaque alpha test's samplers, transform policy and derivatives, never shadeSurface's
// alpha:
//   - the base colour slot through its texture transform (texXfForOn: a runtime flag test, as visibility_alpha_tt_fs
//     and visibility_alpha_lit_tt_fs apply it), sampled with either bias(mipBias) (legacy: the implicit derivatives
//     follow the transformed uv) or the transformed exp2(mipBias)-scaled gradients (explicit), rounded to half, times
//     the base colour factor;
//   - times visibilityStackAlpha's layer-stack factor (1 for any other material): layerCoverage with LayerAlphaGrad
//     (clamp-to-edge mask WITHOUT anisotropy, transforms always applied) at uv and the exp2(mipBias)-scaled raw
//     gradients.  shadeSurface resolves a stack with LayerRasterSamples (kMaskSampler, max_anisotropy(8); transforms
//     only with kTextureTransform), so at a grazing footprint its stack alpha can cross the cutoff where the opaque
//     test's does not.
static TransparencyFootprint transparencyFootprint(constant GPUTransparencyParams& p, float2 uv,
                                                   const device GPUMaterial* materials, uint materialIndex,
                                                   const device TextureHandle* textures,
                                                   constant FrameConstants& frame) {
    const device GPUMaterial& m = materials[materialIndex];
    TransparencyFootprint f;
    const float scale = exp2(p.mipBias);
    f.uvDx = dfdx(uv) * scale;
    f.uvDy = dfdy(uv) * scale;
    const bool legacy = (p.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u;
    float2 baseUv = uv, baseDx = f.uvDx, baseDy = f.uvDy;
    const TexXf baseXf = texXfForOn(frame.materialExtensions, m.flags, m.textureTransformIndex);
    texXfUvOn(baseXf, TT_SLOT_BASE_COLOR, baseUv, baseDx, baseDy);
    // --debug-transparency-corrupt tt-gradient (the SceneStore sets the bit only for it): sampleSlot's rule, the
    // shifted uv with the gradients that did not go through the matrix.  The legacy form samples with implicit
    // derivatives: the bit changes nothing there.
    if (texXfHasOn(baseXf, TT_SLOT_BASE_COLOR) && (baseXf.mask & TT_DEBUG_GRADIENT_UNTRANSFORMED) != 0u) {
        baseDx = f.uvDx;
        baseDy = f.uvDy;
    }
    constexpr sampler sampling(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    float alpha = 1.0f;
    if (m.baseColorTex != INVALID_TEXTURE_INDEX)
        alpha = float(half((legacy ? textures[m.baseColorTex].tex.sample(sampling, baseUv, bias(p.mipBias))
                                   : textures[m.baseColorTex].tex.sample(sampling, baseUv,
                                                                         gradient2d(baseDx, baseDy))).a));
    f.coverage = m.baseColor[3] * alpha;
    f.coverage *= layerCoverage<TextureHandle, LayerAlphaGrad>(m, materials, textures, uv, f.uvDx, f.uvDy,
                                                               frame.materialExtensions);
    return f;
}
