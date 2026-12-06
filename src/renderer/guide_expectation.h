#pragma once
// F16 closure (F78): the CPU expectation of the diffuse-albedo guide of a base-model material (no F15 feature bits, no vertex colour,
// no decal), the value the visibility resolve writes as baseColor (1 - metallic) envDiffuse (shaders/material_shading.h shadeSurface,
// out.diffuseAlbedo).  envDiffuse is the environment / GI diffuse weight:
//   ADR-0006 (aa58b66b):          1 - E_d, E_d = clamp(0.04 A + B, 0, 1) the split-sum albedo of the dielectric specular layer
//                                 (bsdfEnvDiffuseWeight / bsdfEnvSpecular of shaders/materials/bsdf.h, DFG table renderer/dfg_table.h);
//   ADR-0007 (--specular-ms on):  max(1 - (E_d + F_ms(0.04, 1) L(N.V)), 0), the dielectric layer's multiple-scattering lobe taken from
//                                 the diffuse complement (renderer/specular_ms.h, tables renderer/ms_table.h).
// Portable (phosphor_core, no Metal): src/platform/metal/visibility_check.cpp compares the GPU readback with it, tests/test_guide_expectation.cpp
// pins it against tools/f15_reference.py / tools/f15_ms.py.  `nv` is max(N.V, 1e-4) and `roughness` the clamped [0.04, 1] value, as in
// shadeSurface.
#include "renderer/dfg_table.h"
#include "renderer/ms_table.h"
#include "renderer/specular_ms.h"

namespace phosphor {

/// E_d: the directional albedo of the dielectric specular layer (f0 0.04, f90 1), clamped to [0, 1].
inline float guideEnvDielectric(float nv, float roughness) {
    const float e = 0.04f * dfgTableLookup(nv, roughness, 0u) + dfgTableLookup(nv, roughness, 1u);
    return e < 0.0f ? 0.0f : (e > 1.0f ? 1.0f : e);
}

/// F_ms(0.04, 1) L(nv): the energy the dielectric layer's multiple-scattering lobe returns in a unit environment (ADR-0007).
inline float guideDielectricMsLobe(float nv, float roughness) {
    return msFms(msFavg(0.04f, 1.0f), msLossAvgLookup(MsLogLossAvgTable, roughness)) * msLostLookup(MsLogLostTable, nv, roughness);
}

/// envDiffuse of a base-model material: the weight of baseColor (1 - metallic) in the diffuse guide.
inline float guideEnvDiffuseWeight(float nv, float roughness, bool specularMs) {
    const float dielectric = guideEnvDielectric(nv, roughness);
    if (!specularMs)
        return 1.0f - dielectric;
    const float weight = 1.0f - (dielectric + guideDielectricMsLobe(nv, roughness));
    return weight > 0.0f ? weight : 0.0f;
}

} // namespace phosphor
