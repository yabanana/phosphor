#pragma once
#include "renderer/gpu_types.h"
#ifdef __METAL_VERSION__
#define SHADOW_FN static __attribute__((unused))
#define SHADOW_AS constant
#define SHADOW_TAN(x) metal::tan(x)
#define SHADOW_SQRT(x) metal::sqrt(x)
#define SHADOW_ABS(x) metal::abs(x)
#define SHADOW_EXP(x) metal::precise::exp(x)
#define SHADOW_MAX(a,b) metal::max(a,b)
#else
#include <cmath>
#include <algorithm>
#define SHADOW_FN inline
#define SHADOW_AS
#define SHADOW_TAN(x) std::tan(x)
#define SHADOW_SQRT(x) std::sqrt(x)
#define SHADOW_ABS(x) std::abs(x)
#define SHADOW_EXP(x) std::exp(x)
#define SHADOW_MAX(a,b) std::max(a,b)
#endif
namespace phosphor {
// Directional/orthographic PCSS: distances are metres, output is metres.
// A perspective blocker-depth ratio is incorrect for sunlight.
SHADOW_FN float shadowPenumbraWorld(float receiverDistance, float blockerDistance, float angularRadius) {
    return SHADOW_MAX(0.0f, receiverDistance - blockerDistance) * SHADOW_TAN(angularRadius);
}
// Reverse-Z: a blocker is nearer the light, so has GREATER stored depth.
SHADOW_FN bool shadowDepthVisible(float receiverDepth, float storedDepth, float biasDepth) {
    return receiverDepth + biasDepth >= storedDepth;
}
// ---------------------------------------------------------------------------
// F16.46 (closure attempt 7, WP CSM): the receiver-plane depth of a CSM tap.
// The cascade map is orthographic: with the light basis (right, up, light) of makeShadowCascades, uv = (x, -y) * 0.5 / radius + 0.5 and the
// reverse-Z depth is (dot(light, p) - zMin) / depthRange, larger = nearer the sun.  A receiver on the plane with unit normal n (turned
// towards the sun, nLight = dot(n, light) > 0) changes its depth by -(nRight dx + nUp dy) / nLight per world distance (dx, dy) in the light
// plane, i.e. by (dzdu, dzdv) per unit of uv.  The depth map stores the depth of the SAME plane at the centre of the texel a nearest tap
// reads, so the depth to compare against that texel is the receiver's depth carried to the texel centre; comparing the receiver's depth at its
// own uv (and covering the difference with a texel-scaled bias) self-shadows a tilted receiver in bands along the texel grid: the centre
// texel is up to 0.7071 texel * slope nearer the sun than the receiver, the F15 bias covers 0.25 texel * slope, and every filter tap adds its
// radius * slope (docs/F16_HANDOFF.md, decision D11).  The cosine is clamped below `kShadowPlaneMinCosine`: a receiver edge-on to the sun
// (nLight -> 0) has an unbounded gradient and no light to shadow.
// ---------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT float kShadowPlaneMinCosine = 0.05f;
// The slope-scaled bias that stays on top of the carry, in texels of the cascade times the receiver's slope (sqrt(1 - nLight^2) / nLight, nLight >= 0.2):
// the carry is exact on a plane, but a nearest tap reads the depth at its texel centre of whatever surface is there, so a curved or creased receiver
// (concave: the neighbour rises above the tangent plane) is off by up to half a texel of lateral uncertainty times the slope.  0.5 removed the false
// umbra patches that 0.0 left on the ToyCar cloth (0.25, the F15 rule's value, left a few); the per-model corpus distance to the RT sun is in
// .scratch/f16/closure-a7/reports/CSM.md (k is a trade: more bias, fewer false umbra patches, more light leaking at contact).
PHOSPHOR_GPU_CONSTANT float kShadowPlaneSlopeBias = 0.5f;
/// Depth change per unit of uv along u: dz/du = -2 radius nRight / (nLight depthRange).
SHADOW_FN float shadowPlaneDzDu(float nRight, float nLight, float radius, float depthRange) {
    return -2.0f * radius * nRight / (SHADOW_MAX(nLight, kShadowPlaneMinCosine) * SHADOW_MAX(depthRange, 1e-6f));
}
/// Depth change per unit of uv along v (v grows towards -y of the light plane): dz/dv = +2 radius nUp / (nLight depthRange).
SHADOW_FN float shadowPlaneDzDv(float nUp, float nLight, float radius, float depthRange) {
    return 2.0f * radius * nUp / (SHADOW_MAX(nLight, kShadowPlaneMinCosine) * SHADOW_MAX(depthRange, 1e-6f));
}
/// The same two gradients of a receiver with unit normal (nx, ny, nz) (already turned towards the sun, nLight = its dot with the sun direction) in the
/// cascade `c`: right = (m[0], m[4], m[8]) * radius and up = (m[1], m[5], m[9]) * radius are the rows of its orthographic matrix (the unit light basis).
SHADOW_FN float shadowCascadePlaneDzDu(const SHADOW_AS GPUShadowCascade& c, float nx, float ny, float nz, float nLight) {
    const float nRight = (nx * c.viewProjection[0] + ny * c.viewProjection[4] + nz * c.viewProjection[8]) * c.radius;
    return shadowPlaneDzDu(nRight, nLight, c.radius, c.depthRange);
}
SHADOW_FN float shadowCascadePlaneDzDv(const SHADOW_AS GPUShadowCascade& c, float nx, float ny, float nz, float nLight) {
    const float nUp = (nx * c.viewProjection[1] + ny * c.viewProjection[5] + nz * c.viewProjection[9]) * c.radius;
    return shadowPlaneDzDv(nUp, nLight, c.radius, c.depthRange);
}
/// The receiver-plane test of one nearest tap: the receiver's depth carried by (du, dv) (the offset in uv from the receiver to the centre of
/// the texel read) against that texel's stored depth, with the caller's depth bias (biasWorld plus kShadowPlaneSlopeBias texel * slope).
SHADOW_FN bool shadowPlaneTapVisible(float receiverDepth, float dzdu, float dzdv, float du, float dv, float storedDepth, float biasDepth) {
    return shadowDepthVisible(receiverDepth + dzdu * du + dzdv * dv, storedDepth, biasDepth);
}
// A raw solar sample is Bernoulli, so an all-zero/all-one neighborhood is
// legitimate Monte Carlo noise, not a bound on the expected visibility.
// Geometry/revision checks reject stale history before this bounded mean.
SHADOW_FN float shadowTemporalMean(float previous, float observation, u32 samples) {
    return previous + (observation - previous) / float(SHADOW_MAX(samples, 1u));
}
// Sphere vs orthographic light volume. Each matrix row scales sphere radius;
// no camera-visible, distance or occlusion input is allowed in this predicate.
SHADOW_FN bool shadowCasterIntersects(const SHADOW_AS GPUShadowCascade& c,
                                     float x, float y, float z, float radius) {
    const SHADOW_AS float* m = c.viewProjection;
    const float px = m[0]*x + m[4]*y + m[8]*z + m[12];
    const float py = m[1]*x + m[5]*y + m[9]*z + m[13];
    const float pz = m[2]*x + m[6]*y + m[10]*z + m[14];
    const float rx = radius * SHADOW_SQRT(m[0]*m[0]+m[4]*m[4]+m[8]*m[8]);
    const float ry = radius * SHADOW_SQRT(m[1]*m[1]+m[5]*m[5]+m[9]*m[9]);
    const float rz = radius * SHADOW_SQRT(m[2]*m[2]+m[6]*m[6]+m[10]*m[10]);
    return SHADOW_ABS(px) <= 1.0f+rx && SHADOW_ABS(py) <= 1.0f+ry && pz >= -rz && pz <= 1.0f+rz;
}
// The same exact identity and geometric rejection contract is used by CPU
// oracle tests and the GPU. World-point rejection safely discards deforming
// surfaces when prior object transforms are unavailable.
template <typename History>
SHADOW_FN bool shadowHistoryMatches(const SHADOW_AS GPUShadowParams& p,
                                   GPUShadowSurface s, History h) {
    if (!s.valid || !h.valid || !(p.flags & SHADOW_FLAG_HISTORY_VALID) ||
        s.slot != h.slot || s.generation != h.generation || p.viewID != h.viewID ||
        p.lightID != h.lightID || p.lightRevision != h.lightRevision || p.sceneRevision != h.sceneRevision)
        return false;
    const float dx=s.position[0]-h.position[0], dy=s.position[1]-h.position[1], dz=s.position[2]-h.position[2];
    const float nd=s.geometricNormal[0]*h.geometricNormal[0]+s.geometricNormal[1]*h.geometricNormal[1]+
                   s.geometricNormal[2]*h.geometricNormal[2];
    return dx*dx+dy*dy+dz*dz <= p.temporalPositionThreshold*p.temporalPositionThreshold &&
           nd >= p.temporalNormalThreshold;
}
// ---------------------------------------------------------------------------
// F15.1 (ticket 15): the single-layer transmittance map of a CSM cascade.  Transmissive casters (KHR_materials_transmission, alpha-masked or
// not since F16 ticket 44a, as on the ray-traced path) stay out of the opaque depth maps and draw into one RGBA32Float map per
// cascade instead: the SUM over every crossed surface of the ln RGB transmittance of transmissionShadowSurfaceLn (additive blending, so the
// accumulation is order independent) and, in alpha, the NEAREST transmissive depth (max blending: reverse-Z, larger = nearer the light; 0 = none).
// A receiver farther from the light than that depth multiplies its visibility by exp(min(sum, 0)): the declared single-layer approximation (the
// nearest transmissive depth decides "behind"; every layer in the texel contributes its factor, like the ray-traced sum).
// Distances of the signed medium term are measured from the far plane of the cascade (the common origin): the entry and exit terms of a closed
// volume cancel the origin, so a receiver behind the whole volume gets exactly -sigma_t (t_exit - t_entry).
// ---------------------------------------------------------------------------
/// F16 ticket 44a (inherited defect D01): an alpha-masked transmissive material is a transmittance caster like any other, the rule of
/// rt_alpha_generic (shaders/rt_intersections.metal, F15 ticket 14 closure): the transmit fragment discards its texels below the cutoff
/// (shadowTransmitCutOut, shaders/shadows.metal), so a cut-out texel adds nothing (T = 1) and a kept one its glass terms.  `alphaCutoff` is
/// no longer read; the parameter stays so that the four callers keep their text.
SHADOW_FN bool shadowCasterTransmissive(u32 materialFlags, u32 extensionIndex, float alphaCutoff) {
    return (materialFlags & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u &&
           extensionIndex != MATERIAL_EXTENSION_INVALID;
}
/// F16 ticket 18b (decision 10): a blended caster (MATERIAL_FLAG_BLEND, glTF alphaMode BLEND) casts its coverage 1 - a into the CSM
/// transmittance map and is never in the CSM depth maps (shaders/shadows.metal, shaders/shadow_cache.metal); it is tested before
/// shadowCasterTransmissive (a blended AND transmissive caster is blended only).
SHADOW_FN bool shadowCasterCoverage(u32 materialFlags) { return (materialFlags & MATERIAL_FLAG_BLEND) != 0u; }
/// F16 ticket 18b: a blended caster activates the CSM transmittance map (shadow_passes.cpp fullCasterBounds) only with a positive base
/// alpha (GPUMaterial::baseColor[3], the first factor of its coverage a): with base alpha <= 0 (or NaN) every coverage is <= 0, it adds
/// nothing to the map and turns on no map (nor F15's receiver-plane bias); it still stays out of the depth maps (shadowCasterCoverage).
SHADOW_FN bool shadowCoverageActivates(u32 materialFlags, float baseAlpha) { return shadowCasterCoverage(materialFlags) && baseAlpha > 0.0f; }
/// F16 ticket 18b: GPUShadowParams::corruption.  The --debug-lighting-corrupt value 1..4 (the F10 / F15 shadow controls; its values above 4
/// belong to the lighting passes and leave 0 here, as before), else SHADOW_CORRUPT_BLEND_DEPTH for --debug-transparency-corrupt caster-opaque
/// on the cascaded path (the SHD-2 control: blended casters stay in the depth maps and skip the transmittance map), else SHADOW_CORRUPT_NONE.
SHADOW_FN u32 shadowCorruption(u32 debugLightingCorrupt, bool cascaded, u32 transparencyCorrupt) {
    if (debugLightingCorrupt != 0u && debugLightingCorrupt <= 4u) return debugLightingCorrupt;
    return cascaded && transparencyCorrupt == TRANSPARENCY_CORRUPT_CASTER_OPAQUE ? SHADOW_CORRUPT_BLEND_DEPTH : SHADOW_CORRUPT_NONE;
}
/// Distance along the light direction from the FAR plane of the cascade (reverse-Z depth 0) to a fragment of reverse-Z depth `z`: it grows
/// towards the light like the ray's own distance from a receiver below the volume (an entry surface, met first, has the smaller value).
SHADOW_FN float shadowTransmitDistance(float z, float depthRange) { return z * depthRange; }
/// True when the receiver lies behind the nearest transmissive surface of the texel (`nearestDepth` 0: no transmissive caster there).
SHADOW_FN bool shadowTransmittanceBehind(float receiverDepth, float nearestDepth, float biasDepth) {
    return nearestDepth > 0.0f && receiverDepth + biasDepth < nearestDepth;
}
/// Transmittance of one channel from the summed ln (a medium cannot amplify: T <= 1, like the ray-traced clamp).
SHADOW_FN float shadowTransmittanceOfLn(float ln) { return SHADOW_EXP(ln < 0.0f ? ln : 0.0f); }
/// Facing of a transmit-pass fragment: `frontFacing` is the rasteriser's (clockwise winding in the light view), `mirrored` the instance flag
/// (its world winding is reversed).  Returns true for an ENTRY surface (the ray from the receiver towards the light goes against the outward
/// normal: the surface faces away from the light, a back face in the light's view).
SHADOW_FN bool shadowTransmitEntry(bool frontFacing, bool mirrored) { return (frontFacing == mirrored) ? false : true; }
} // namespace phosphor
#undef SHADOW_FN
#undef SHADOW_AS
#undef SHADOW_TAN
#undef SHADOW_SQRT
#undef SHADOW_ABS
#undef SHADOW_EXP
#undef SHADOW_MAX
