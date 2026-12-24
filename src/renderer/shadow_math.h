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
#define SHADOW_FLOOR(x) metal::floor(x)
#define SHADOW_FINITE(x) metal::isfinite(x)
#define SHADOW_DEVICE device
#define SHADOW_THREAD thread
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
#define SHADOW_FLOOR(x) std::floor(x)
#define SHADOW_FINITE(x) std::isfinite(x)
#define SHADOW_DEVICE
#define SHADOW_THREAD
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
/// The receiver-plane test of one nearest tap: the receiver's depth raised by the plane's change over (du, dv) (the offset in uv from the receiver to
/// the centre of the texel read) against that texel's stored depth, with the caller's depth bias (the F15 bias: biasWorld plus a quarter texel * slope).
/// The carry is ONE-SIDED: a change that would lower the receiver is dropped.  Exact on a plane (a texel the plane descends to is below the receiver
/// already, one it ascends to is reached by the carry), and it can only turn a shadowed tap lit, never a lit one shadowed: so, per tap, it never darkens
/// a tap the F15 rule (the same bias, no carry) lit, which the two-sided carry did on curved receivers (the tangent plane extended over the filter disk
/// reads the concave neighbour above it as a blocker: ToyCar +0.037 code of mean distance to the RT sun).  Per pixel the PCSS penumbra estimate also
/// changes, because the self-blockers it no longer counts used to shrink the average blocker distance.
SHADOW_FN bool shadowPlaneTapVisible(float receiverDepth, float dzdu, float dzdv, float du, float dv, float storedDepth, float biasDepth) {
    return shadowDepthVisible(receiverDepth + SHADOW_MAX(dzdu * du + dzdv * dv, 0.0f), storedDepth, biasDepth);
}
/// Which tap rule a CSM frame uses is SCENE state, not receiver state: the F15.1 receiver-plane filter bias (`SHADOW_FLAG_TRANSMITTANCE_MAP` or
/// `SHADOW_FLAG_RECEIVER_PLANE_BIAS`: one feature caster anywhere selects it for every receiver) and the F16.46 carry (only without that bias; clear
/// `SHADOW_FLAG_PLANE_IGNORED`, the negative control, restores the F15 tap everywhere).  The scene-level answer flips at runtime (an async transmit
/// pipeline becoming visible, a streamed feature caster), and a history sample built under the other rule blends two rules, so the host keys the shadow
/// history on `shadowTapRuleKey` and the kernel takes the carry from `shadowPlaneCarryActive`: one definition for both.
PHOSPHOR_GPU_CONSTANT u32 kShadowTapRuleFlags = SHADOW_FLAG_TRANSMITTANCE_MAP | SHADOW_FLAG_RECEIVER_PLANE_BIAS | SHADOW_FLAG_PLANE_IGNORED;
SHADOW_FN u32 shadowTapRuleKey(u32 flags) { return flags & kShadowTapRuleFlags; }
SHADOW_FN bool shadowPlaneCarryActive(u32 flags) { return shadowTapRuleKey(flags) == 0u; }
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
// Distance in metres of a world point from the plane of a receiver.  Lateral distance does not count: a history
// sample of the same pixel lies anywhere inside its footprint, which grows with view distance.
SHADOW_FN float shadowPlaneDistance(GPUShadowSurface s, float x, float y, float z) {
    return SHADOW_ABS((x - s.position[0]) * s.geometricNormal[0] + (y - s.position[1]) * s.geometricNormal[1] +
                      (z - s.position[2]) * s.geometricNormal[2]);
}
// Weight of neighbour q in the solar filter around s: the variance of the centre opens it, a step off the plane of s
// closes it.
SHADOW_FN float shadowFilterWeight(const SHADOW_AS GPUShadowParams& p, GPUShadowSurface s, GPUShadowSurface q,
                                   float variance) {
    const float distance = shadowPlaneDistance(s, q.position[0], q.position[1], q.position[2]);
    const float strength = SHADOW_MAX(variance, 0.0f) * 16.0f;
    return SHADOW_EXP(-distance / SHADOW_MAX(p.temporalPositionThreshold * 4, 1e-5f)) *
           (0.125f + 0.375f * (strength < 1.0f ? strength : 1.0f));
}
// The same exact identity and geometric rejection contract is used by CPU
// oracle tests and the GPU. A history buffer belongs to one view and is reset
// when the sun appears, turns or disappears and when the casters or their
// materials change, so a record names only its surface: the mask of a frame
// without a sun is never mixed with that of a lit one. Without prior object
// transforms, a surface that leaves its own plane is rejected.
template <typename History>
SHADOW_FN bool shadowHistoryMatches(const SHADOW_AS GPUShadowParams& p,
                                   GPUShadowSurface s, History h) {
    if (!s.valid || !h.samples || !(p.flags & SHADOW_FLAG_HISTORY_VALID) ||
        s.slot != h.slot || s.generation != h.generation)
        return false;
    const float nd=s.geometricNormal[0]*h.geometricNormal[0]+s.geometricNormal[1]*h.geometricNormal[1]+
                   s.geometricNormal[2]*h.geometricNormal[2];
    return shadowPlaneDistance(s, h.position[0], h.position[1], h.position[2]) <= p.temporalPositionThreshold &&
           nd >= p.temporalNormalThreshold;
}
// Moves the accumulated fields of `mean` towards `tap` by t; the scalar record has no transmittance.
SHADOW_FN void shadowHistoryBlend(SHADOW_THREAD GPUShadowHistoryScalar& mean, GPUShadowHistoryScalar tap, float t) {
    mean.visibility += (tap.visibility - mean.visibility) * t;
    mean.secondMoment += (tap.secondMoment - mean.secondMoment) * t;
}
SHADOW_FN void shadowHistoryBlend(SHADOW_THREAD GPUShadowHistory& mean, GPUShadowHistory tap, float t) {
    mean.visibility += (tap.visibility - mean.visibility) * t;
    mean.secondMoment += (tap.secondMoment - mean.secondMoment) * t;
    for (int k = 0; k < 3; ++k) mean.transmittance[k] += (tap.transmittance[k] - mean.transmittance[k]) * t;
}
// Adds the observation `h`, which has no past yet, to the history read at its place: the mean of up to historyMaxSamples
// observations, exponential from then on.
template <typename History>
SHADOW_FN void shadowHistoryAccumulate(const SHADOW_AS GPUShadowParams& p, SHADOW_THREAD History& h, History prev) {
    h.samples = prev.samples < p.historyMaxSamples ? prev.samples + 1u : p.historyMaxSamples;
    shadowHistoryBlend(h, prev, 1.0f - 1.0f / float(h.samples));
}
// The history at (x, y), in pixels of the previous frame: the bilinear mean of the taps around it that match s.  The
// nearest pixel alone would drop the fraction of the camera motion every frame, and an accumulated shadow edge would
// lead or trail by several pixels.  The mean is updated incrementally so that equal taps come out bit for bit.  The
// sample count is not renormalised over the accepted taps: rejected weight lowers it, so a newly revealed pixel does
// not take a neighbour of small weight at full confidence.
template <typename History>
SHADOW_FN bool shadowHistoryRead(const SHADOW_AS GPUShadowParams& p, GPUShadowSurface s,
                                 const SHADOW_DEVICE History* previous, float x, float y, SHADOW_THREAD History& mean) {
    if (!(x >= 0 && y >= 0 && x < float(p.width) && y < float(p.height))) return false;
    const int left = int(SHADOW_FLOOR(x - 0.5f)), top = int(SHADOW_FLOOR(y - 0.5f));
    const float fx = x - 0.5f - float(left), fy = y - 0.5f - float(top);
    float total = 0, samples = 0;
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
        const int column = left + i, row = top + j;
        const float weight = (i ? fx : 1 - fx) * (j ? fy : 1 - fy);
        if (column < 0 || row < 0 || column >= int(p.width) || row >= int(p.height)) continue;
        History tap = previous[u32(row) * p.width + u32(column)];
        if (p.corruption == SHADOW_CORRUPT_HISTORY) tap.generation ^= 1u;
        if (!shadowHistoryMatches(p, s, tap) || !SHADOW_FINITE(tap.visibility) || !SHADOW_FINITE(tap.secondMoment))
            continue;
        total += weight;
        samples += weight * float(tap.samples);
        if (total == weight) mean = tap;
        else shadowHistoryBlend(mean, tap, weight / total);
    }
    mean.samples = u32(samples + 0.5f);
    return total > 0;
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
/// transmittance map and is never in the CSM depth maps (shaders/shadows.metal); it is tested before
/// shadowCasterTransmissive (a blended AND transmissive caster is blended only).
SHADOW_FN bool shadowCasterCoverage(u32 materialFlags) { return (materialFlags & MATERIAL_FLAG_BLEND) != 0u; }
/// F16 ticket 18b: a blended caster activates the CSM transmittance map (shadow_passes.cpp fullCasterBounds) only with a positive base
/// alpha (GPUMaterial::baseColor[3], the first factor of its coverage a): with base alpha <= 0 (or NaN) every coverage is <= 0, it adds
/// nothing to the map and turns on no map (nor F15's receiver-plane bias); it still stays out of the depth maps (shadowCasterCoverage).
SHADOW_FN bool shadowCoverageActivates(u32 materialFlags, float baseAlpha) { return shadowCasterCoverage(materialFlags) && baseAlpha > 0.0f; }
/// F16 ticket 18b: GPUShadowParams::corruption.  The --debug-lighting-corrupt value 1..3 (the F10 / F15 shadow controls; its values above 3
/// belong to the lighting passes and leave 0 here, as before), else SHADOW_CORRUPT_BLEND_DEPTH for --debug-transparency-corrupt caster-opaque
/// on the cascaded path (the SHD-2 control: blended casters stay in the depth maps and skip the transmittance map), else SHADOW_CORRUPT_NONE.
SHADOW_FN u32 shadowCorruption(u32 debugLightingCorrupt, bool cascaded, u32 transparencyCorrupt) {
    if (debugLightingCorrupt != 0u && debugLightingCorrupt <= SHADOW_CORRUPT_HISTORY) return debugLightingCorrupt;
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
#undef SHADOW_FLOOR
#undef SHADOW_FINITE
#undef SHADOW_DEVICE
#undef SHADOW_THREAD
