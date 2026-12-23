#pragma once
// F15.1 (ticket 22): per-slot KHR_texture_transform.
//
// A material with MATERIAL_FLAG_TEXTURE_TRANSFORM owns a transform block in the extension buffer (renderer/gpu_types.h,
// GPUTextureTransformRecord): slot s at record s / 3.  uv' = M uv + o; the screen-space derivatives follow the linear part
// (dx' = M dx); a normal-like texel turns with the transformed UV (texXfRotate).  Everything is compiled out
// unless the pipeline sets the reserved constant TEXTURE_TRANSFORM (kTextureTransform, undefined => 0): the pipelines of every
// scene without such a material are the pre-ticket ones.
//
// Needs gpu_types.h, the generated forward_variants.generated.metal.h (kTextureTransform) and <metal_stdlib>.

#include "texture_transform_core.h"

// The "On" functions never reference kTextureTransform: an entry point that only exists for scenes with transforms (the *_tt_fs alpha
// tests) uses them, so its descriptor needs no function constant (metal-tt cannot lower an unspecialised descriptor whose function
// references one).  The plain names compile the transform in only when the pipeline sets the reserved constant.

static TexXf texXfFor(const device GPUMaterialExtRecord *extensions, uint flags, uint index) {
    return kTextureTransform != 0u ? texXfForOn(extensions, flags, index) : texXfNone();
}

// The block of a layer sub-material (valid for either bit of the flags): compiled out without the constant like texXfFor.
static TexXf texXfForLayer(const device GPUMaterialExtRecord *extensions, uint flags, uint index) {
    return kTextureTransform != 0u ? texXfForLayerOn(extensions, flags, index) : texXfNone();
}

static bool texXfHas(TexXf x, uint slot) {
    return kTextureTransform != 0u && texXfHasOn(x, slot);
}

// Unchanged when the feature is compiled out.
static float3 texXfRotate(TexXf x, uint slot, float3 tn) {
    return kTextureTransform != 0u ? texXfRotateOn(x, slot, tn) : tn;
}
