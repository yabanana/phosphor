// transparency_lit_csm_fs and its COLOR_0 twin, the lit fragments when the shadow mode is CSM without RT: the sun term takes the
// hard comparison with the cascade depth maps, under the opaque receiver's cascade choice, normal offset and bias (no PCSS
// filter, no cascade blend, no transmittance map).  Loops: the lit body's and the lookup's four-cascade search, both bounded.
// shadeSurface hands the transmitted weight of a Transparency-pass fragment to the row (material_shading.h).
#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "material_shading.h"
#pragma clang diagnostic pop
#include "transparency_shading.h"
#include "shadow_csm_lookup.h"

// The hard cascade lookup of one fragment: the geometric normal from the world-position derivatives (the interpolated normal where
// they are degenerate), the view depth of the reverse-Z infinite projection (clip w = 1 / position.w), csmSurfaceVisibility.
static float transparencyCsmVisibility(float3 worldPos, float3 dpdx, float3 dpdy, float3 shadingNormal, float viewDepth,
                                       constant GPUShadowParams& shadow, depth2d<float> map0, depth2d<float> map1,
                                       depth2d<float> map2, depth2d<float> map3) {
    float3 normal = cross(dpdx, dpdy);
    if (dot(normal, normal) < 1e-20f) normal = shadingNormal; // a degenerate derivative (the opaque receiver discards those)
    return csmSurfaceVisibility(worldPos, normalize(normal), viewDepth, shadow, map0, map1, map2, map3);
}

#define TL_SUN_CSM
#define TL_ENTRY transparency_lit_csm_fs
#include "transparency_lit_body.inc"

#define TL_SUN_CSM
#define TL_VERTEX_COLOR
#define TL_ENTRY transparency_lit_csm_fs_vc
#include "transparency_lit_body.inc"
