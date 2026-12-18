#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 26 -- the arithmetic of the raster transport of thin-walled glass, shared by C++ (the doctests,
// tests/test_raster_transport.cpp) and MSL (shaders/transparency_shading.h, transparencyRowAt).  Scalars only, no glm.
//
//   level of detail   rasterTransportLod(roughness, ior, width0, levels) = clamp(log2(width0) * r' * clamp(2 ior - 2, 0, 1), 0,
//                     levels - 1), r' = (roughness - 0.04) / 0.96 (decision 07; step 3 of ticket 25's reference); 0 when levels is 0
//   luminance         rasterTransportLuminance(rgb) = dot(rgb, (0.2126, 0.7152, 0.0722)) (shaders/reflection_common.h:211)
//   coverage          rasterTransportCoverage(alpha, flags) = saturate(alpha) for a MATERIAL_FLAG_BLEND material, else 1 (R16)
//   cut-out           F16 ticket 26c: rasterTransportDiscard(alpha, cutoff, flags) = saturate(alpha) == 0 for a MATERIAL_FLAG_BLEND
//                     material (14a's rule), else alpha < cutoff (glTF MASK; OPAQUE has cutoff 0): transparencyCutOut's rule
//   row               rasterTransportRow(C, T_rgb, bgR, bg0, a): colour a (C + T_rgb bgR - t_l bg0), transmittance 1 - a (1 - t_l),
//                     t_l = luminance(T_rgb); over the opaque image H = bg0 with nothing else behind, the composite gives
//                     (1 - a) H + a (C + T_rgb bgR) (ticket 25, S11)
//   refraction        F16 ticket 27: rasterTransportRefract(i, n, eta) = GLSL refract (zero vector on total internal reflection);
//                     rasterTransportDirection(v, n, ior) = refract(-v, n, 1 / max(ior, 1)), -v when zero (decision 07)
//   exit point        F16 ticket 27: rasterTransportExit(position, direction, thickness) = position + normalize(direction) * thickness;
//                     rasterTransportClipUv(x, y, w) = clip coordinates to the render region's uv (v down)
//   volume boundary   F16 ticket 27: rasterTransportVolumeBoundary(flags) = TRANSMISSION and VOLUME in the feature bits (decision 07 5b)
//   foreground        F16 ticket 27b: rasterTransportOnScreen(u, v, clipW) (in front of the camera plane, uv in [0, 1)^2),
//                     rasterTransportTexel(u, v, width, height) (the region's integer texel), rasterTransportInFront(depthSample,
//                     depthFragment) = depthSample (1 - 1e-3) > depthFragment on raw reverse-Z depths (decision 07 item 4)
//   edge fade         F16 ticket 27b: rasterTransportEdgeWeight(u, v, clipW) = clamp(min(u, 1 - u, v, 1 - v) / 0.05, 0, 1), 0 unless
//                     clipW > 1e-6 (at or behind the camera plane, or a NaN clip w; decision 07 item 5)
//   liquid            F16 ticket 28: rasterTransportLiquid(flags) = MATERIAL_FLAG_SCENE_THICKNESS and the VOLUME feature bit;
//                     rasterTransportLiquidPath(viewDistance, depthFragment, depthOpaque, cosV, cosR) = min(s cosV / max(cosR, 0.1), 1e4)
//                     with s = viewDistance (depthFragment / depthOpaque - 1); s = 1e4 over the cleared depth 0 (decision 07, R17)
//   dispersion        F16 ticket 29: rasterTransportDispersionIor(ior, dispersion, channel) = the channel's index of refraction,
//                     halfSpread = (ior - 1) * 0.025 * dispersion: red max(ior - halfSpread, 1), green ior, blue ior + halfSpread
//                     (KHR_materials_dispersion implementation note; channel 0 red, 1 green, 2 blue)
//
// No fp-contract pragma: nothing here must match bit for bit (RAS-1 is judged at 0.5 % mean / 2 % p99).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_RAS_FN static __attribute__((unused))
#define PHOSPHOR_RAS_LOG2(x) metal::log2(x)
#define PHOSPHOR_RAS_CLAMP(x, lo, hi) metal::clamp(x, lo, hi)
#define PHOSPHOR_RAS_SQRT(x) metal::sqrt(x)
#define PHOSPHOR_RAS_MAX(a, b) metal::max(a, b)
#define PHOSPHOR_RAS_MIN(a, b) metal::min(a, b)
#else
#include <algorithm>
#include <cmath>
#define PHOSPHOR_RAS_FN [[nodiscard]] inline
#define PHOSPHOR_RAS_LOG2(x) std::log2(x)
#define PHOSPHOR_RAS_CLAMP(x, lo, hi) std::clamp(x, lo, hi)
#define PHOSPHOR_RAS_SQRT(x) std::sqrt(x)
#define PHOSPHOR_RAS_MAX(a, b) std::max(a, b)
#define PHOSPHOR_RAS_MIN(a, b) std::min(a, b)
#endif

namespace phosphor {

struct RasterTransportRgb {
    float r;
    float g;
    float b;
};

/// A raster-transport row before the half rounding: premultiplied, signed colour and the layer transmittance.
struct RasterTransportRow {
    float r;
    float g;
    float b;
    float t;
};

PHOSPHOR_RAS_FN float rasterTransportLod(float roughness, float ior, u32 width0, u32 levels) {
    if (levels == 0u || width0 == 0u) return 0.0f;
    const float remapped = (roughness - 0.04f) / 0.96f;
    const float iorScale = PHOSPHOR_RAS_CLAMP(2.0f * ior - 2.0f, 0.0f, 1.0f);
    return PHOSPHOR_RAS_CLAMP(PHOSPHOR_RAS_LOG2(float(width0)) * remapped * iorScale, 0.0f, float(levels - 1u));
}

PHOSPHOR_RAS_FN float rasterTransportLuminance(RasterTransportRgb c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }

PHOSPHOR_RAS_FN float rasterTransportCoverage(float alpha, u32 materialFlags) {
    return (materialFlags & MATERIAL_FLAG_BLEND) != 0u ? PHOSPHOR_RAS_CLAMP(alpha, 0.0f, 1.0f) : 1.0f;
}

/// F16 ticket 26c: the alpha cut-out of a lit Transparency fragment on a pipeline with TRANSPARENCY_RASTER_TRANSPORT (transparencyCutOut,
/// shaders/transparency_shading.h).  A blended material keeps 14a's rule (no coverage, no row at alpha <= 0); any other material
/// follows its glTF alphaMode: MASK is cut out below its cutoff, OPAQUE (cutoff 0, scene_extract.cpp) never.
PHOSPHOR_RAS_FN bool rasterTransportDiscard(float alpha, float alphaCutoff, u32 materialFlags) {
    return (materialFlags & MATERIAL_FLAG_BLEND) != 0u ? PHOSPHOR_RAS_CLAMP(alpha, 0.0f, 1.0f) == 0.0f : alpha < alphaCutoff;
}

PHOSPHOR_RAS_FN RasterTransportRow rasterTransportRow(RasterTransportRgb color, RasterTransportRgb weight, RasterTransportRgb bgR,
                                                      RasterTransportRgb bg0, float a) {
    const float tl = rasterTransportLuminance(weight);
    return RasterTransportRow{a * (color.r + weight.r * bgR.r - tl * bg0.r), a * (color.g + weight.g * bgR.g - tl * bg0.g),
                              a * (color.b + weight.b * bgR.b - tl * bg0.b), 1.0f - a * (1.0f - tl)};
}

/// F16 ticket 27: a point or a direction (scalars only, as RasterTransportRgb).
struct RasterTransportVec {
    float x;
    float y;
    float z;
};

/// F16 ticket 27: a uv of the render region (0..1, v down).
struct RasterTransportUv {
    float u;
    float v;
};

PHOSPHOR_RAS_FN float rasterTransportDot(RasterTransportVec a, RasterTransportVec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

/// GLSL refract(i, n, eta): the zero vector on total internal reflection.
PHOSPHOR_RAS_FN RasterTransportVec rasterTransportRefract(RasterTransportVec i, RasterTransportVec n, float eta) {
    const float c = rasterTransportDot(n, i);
    const float k = 1.0f - eta * eta * (1.0f - c * c);
    if (k < 0.0f) return RasterTransportVec{0.0f, 0.0f, 0.0f};
    const float s = eta * c + PHOSPHOR_RAS_SQRT(k);
    return RasterTransportVec{eta * i.x - s * n.x, eta * i.y - s * n.y, eta * i.z - s * n.z};
}

/// Decision 07's one refraction at the entry: refract(-v, n, 1 / max(ior, 1)), -v when that is the zero vector (v = towards the viewer).
PHOSPHOR_RAS_FN RasterTransportVec rasterTransportDirection(RasterTransportVec v, RasterTransportVec n, float ior) {
    const RasterTransportVec i{-v.x, -v.y, -v.z};
    const RasterTransportVec d = rasterTransportRefract(i, n, 1.0f / PHOSPHOR_RAS_MAX(ior, 1.0f));
    return rasterTransportDot(d, d) > 0.0f ? d : i;
}

/// The exit point from the thickness hint: position + normalize(direction) * thickness (position for a zero direction).
PHOSPHOR_RAS_FN RasterTransportVec rasterTransportExit(RasterTransportVec position, RasterTransportVec direction, float thickness) {
    const float lengthSquared = rasterTransportDot(direction, direction);
    if (!(lengthSquared > 0.0f)) return position;
    const float s = thickness / PHOSPHOR_RAS_SQRT(lengthSquared);
    return RasterTransportVec{position.x + direction.x * s, position.y + direction.y * s, position.z + direction.z * s};
}

/// Clip coordinates to the render region's uv (shaders/reflection_common.h:248): (x / w, y / w) * (0.5, -0.5) + 0.5.
PHOSPHOR_RAS_FN RasterTransportUv rasterTransportClipUv(float x, float y, float w) {
    return RasterTransportUv{x / w * 0.5f + 0.5f, y / w * -0.5f + 0.5f};
}

/// A volume boundary (decision 07 item 5b, KHR_materials_volume: doubleSided has no effect on it): the material's feature bits carry
/// TRANSMISSION and VOLUME (shadeSurface clears VOLUME without transmission).  Keyed on the bit, never on the thickness (directive R17).
PHOSPHOR_RAS_FN bool rasterTransportVolumeBoundary(u32 materialFlags) {
    const u32 both = MATERIAL_FEATURE_TRANSMISSION | MATERIAL_FEATURE_VOLUME;
    return ((materialFlags >> MATERIAL_FEATURE_SHIFT) & both) == both;
}

/// F16 ticket 27b: an integer texel of the render region (rasterTransportTexel).
struct RasterTransportTexel {
    u32 x;
    u32 y;
};

/// Ticket 25 step 5: the exit point is on screen -- in front of the camera plane (clipW > 1e-6) and its uv in [0, 1)^2.
PHOSPHOR_RAS_FN bool rasterTransportOnScreen(float u, float v, float clipW) {
    return clipW > 1e-6f && u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f;
}

/// The texel of an on-screen uv in the region's integer pixels (shaders/reflection_common.h:249-250), clamped to the last texel.
PHOSPHOR_RAS_FN RasterTransportTexel rasterTransportTexel(float u, float v, u32 width, u32 height) {
    return RasterTransportTexel{PHOSPHOR_RAS_MIN(u32(u * float(width)), width - 1u), PHOSPHOR_RAS_MIN(u32(v * float(height)), height - 1u)};
}

/// Decision 07 item 5 (directive R17): the edge fade inside the screen -- 0 unless clipW > 1e-6 (at or behind the camera plane, or a NaN
/// clip w: the NaN-safe form of rasterTransportExit's guard), else clamp(min(u, 1 - u, v, 1 - v) / 0.05, 0, 1): 0 off screen, 1 deeper
/// than 0.05 inside it.
PHOSPHOR_RAS_FN float rasterTransportEdgeWeight(float u, float v, float clipW) {
    if (!(clipW > 1e-6f)) return 0.0f;
    const float m = PHOSPHOR_RAS_MIN(PHOSPHOR_RAS_MIN(u, 1.0f - u), PHOSPHOR_RAS_MIN(v, 1.0f - v));
    return PHOSPHOR_RAS_CLAMP(m / 0.05f, 0.0f, 1.0f);
}

/// Decision 07 item 4 (directive R17): the opaque sample of raw reverse-Z depth `depthSample` lies in front of the fragment of raw depth
/// `depthFragment` by more than 1e-3 of the fragment's view depth (z = near / depth: z_sample < z_fragment * (1 - 1e-3)).
PHOSPHOR_RAS_FN bool rasterTransportInFront(float depthSample, float depthFragment) {
    return depthSample * (1.0f - 1e-3f) > depthFragment;
}

/// F16 ticket 28 (decision 07 "Liquids"): a liquid -- MATERIAL_FLAG_SCENE_THICKNESS (SceneStore, from VolumeBlock::thicknessSource)
/// together with the VOLUME feature bit (featureActive(Volume) holds for a scene-depth source at any thickness hint).
PHOSPHOR_RAS_FN bool rasterTransportLiquid(u32 materialFlags) {
    return (materialFlags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u && ((materialFlags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURE_VOLUME) != 0u;
}

/// F16 ticket 28 (decision 07 "Liquids", directive R17): the path length of a liquid from one lookup of the opaque depth copy at the
/// fragment's own pixel.  Reverse-Z infinite projection (z_view = near / depth): the view ray travels s = viewDistance (depthFragment /
/// depthOpaque - 1) from the surface to the opaque surface behind it (s = 1e4 over the cleared depth 0); through a layer whose plane gives
/// the cosines cosSurfaceView = |N_g . V| and cosSurfaceRefracted = |N_g . r| the refracted path is s cosSurfaceView /
/// max(cosSurfaceRefracted, 0.1), capped at 1e4 m: exact for a plane-parallel layer.
PHOSPHOR_RAS_FN float rasterTransportLiquidPath(float viewDistance, float depthFragment, float depthOpaque, float cosSurfaceView,
                                                float cosSurfaceRefracted) {
    const float s = depthOpaque > 0.0f ? viewDistance * (depthFragment / depthOpaque - 1.0f) : 1e4f;
    return PHOSPHOR_RAS_MIN(s * cosSurfaceView / PHOSPHOR_RAS_MAX(cosSurfaceRefracted, 0.1f), 1e4f);
}

/// F16 ticket 29 (KHR_materials_dispersion implementation note, research note A.1; dispersion = 20 / Abbe number): the index of
/// refraction of colour channel `channel` (0 red, 1 green, 2 blue) -- halfSpread = (ior - 1) * 0.025 * dispersion, red max(ior -
/// halfSpread, 1), green ior, blue ior + halfSpread.
PHOSPHOR_RAS_FN float rasterTransportDispersionIor(float ior, float dispersion, u32 channel) {
    const float halfSpread = (ior - 1.0f) * 0.025f * dispersion;
    if (channel == 0u) return PHOSPHOR_RAS_MAX(ior - halfSpread, 1.0f);
    return channel == 2u ? ior + halfSpread : ior;
}

} // namespace phosphor

#undef PHOSPHOR_RAS_FN
#undef PHOSPHOR_RAS_LOG2
#undef PHOSPHOR_RAS_CLAMP
#undef PHOSPHOR_RAS_SQRT
#undef PHOSPHOR_RAS_MAX
#undef PHOSPHOR_RAS_MIN
