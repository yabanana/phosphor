#pragma once
// ---------------------------------------------------------------------------
// F16.46 (WP UNION) -- portable rules of the union-keyed pipelines (platform/metal/feature_pipelines.h serves them).
//
// A shading pipeline specialised by a pipeline feature union (MATERIAL_FEATURES = the lobe bits, plus the TEXTURE_TRANSFORM,
// VERTEX_COLOR and DECALS markers) is correct for every scene whose union it covers: a lobe compiled in that no material uses is dead
// code for that frame (the all-lobes pipeline is the reference that serves while a specialisation compiles), and the texture-transform
// code reads a material's transform block only when its record says so (shaders/texture_transform_core.h).  The vertex-colour and
// decal markers select bindings and functions: they must match.  So when a union shrinks at run time -- a removal or a revert that no
// gate can hold (the entity or the edit is gone), a scene load, a rebuild -- the last final pipeline of a slot keeps serving while the
// new specialisation compiles, instead of the union-0 base (no extension lobes).  Portable: no Metal or Apple header.
// ---------------------------------------------------------------------------
#include "core/types.h"
#include "renderer/gpu_types.h"

namespace phosphor {

/// Whether a pipeline specialised for `servedMask` serves a frame whose mask is `mask` with the right shading: its lobes include the
/// frame's, its texture-transform marker is set when the frame's is, and every other marker (vertex colour, decals) is equal.  Two
/// bindings follow the lobes, so they must agree: a lobe-free mask binds no lobe guide (a pipeline with lobes writes it: the visibility
/// resolve, the DI guide producers and receivers), so its pipeline has no lobe either; and `exactLobes` lists the bits whose resources
/// the caller sizes from the frame's mask (the specular denoiser's history carries the transmission endpoints only with TRANSMISSION).
[[nodiscard]] inline bool featureMaskServes(u32 servedMask, u32 mask, u32 exactLobes = 0u) {
    constexpr u32 superset = MATERIAL_FEATURES_ALL | FEATURE_UNION_TEXTURE_TRANSFORM;
    if ((servedMask & ~superset) != (mask & ~superset)) return false;
    const u32 servedLobes = servedMask & MATERIAL_FEATURES_ALL, lobes = mask & MATERIAL_FEATURES_ALL;
    if ((servedLobes == 0u) != (lobes == 0u) || (servedLobes & exactLobes) != (lobes & exactLobes)) return false;
    return (servedMask & mask & superset) == (mask & superset);
}

/// F16.46 (WP UNION) review round 2 (D1): whether the all-lobes reference of a mask whose lobes are `lobes` serves it for a caller whose
/// resources follow `exactLobes` (featureMaskServes' rule for the lobes; the markers ride along with the reference's request, and the
/// DECALS marker reaches serve() only once its specialisation is final -- ticket 38b1's readiness rule).
[[nodiscard]] inline bool allLobesServes(u32 lobes, u32 exactLobes) { return (MATERIAL_FEATURES_ALL & exactLobes) == (lobes & exactLobes); }

/// What FeaturePipelines::serve binds for a non-zero mask, in order: the specialisation when final, the all-lobes reference when
/// final and allLobesServes (review round 2, D1), (WP UNION) the slot's last final pipeline when featureMaskServes, the flexible fallback object of either (render pipelines
/// only), otherwise the union-0 base (a counted fallback use).  A final specialisation or reference that its owner does not accept yet
/// while a different last final pipeline serves (`specHeldBack` / `allHeldBack`: the overflow owners' skip twin of the new base is not
/// final on a frame whose skip runs) leaves the frame on the last final pipeline.
enum class FeatureServe : u8 { Spec, AllLobes, LastFinal, SpecFlexible, AllFlexible, Base };
struct FeatureServeState {
    bool specFinal = false, allFinal = false, allValid = false;
    // F16.46 (WP UNION) review round 2 (D1): the all-lobes reference agrees with the frame's mask on the caller's exact lobes
    // (allLobesServes): never bound otherwise, final or flexible -- the specular denoiser sizes its history from TRANSMISSION, and the
    // reference (TRANSMISSION compiled in) read and wrote the endpoint records past a history allocated without them.
    bool allServes = true;
    bool lastFinalServes = false; // the slot's last final pipeline is still final and featureMaskServes(its mask, mask)
    bool specAvailable = false, allAvailable = false;
    bool specHeldBack = false, allHeldBack = false; // final, not accepted by the owner yet, and a different last final pipeline serves
};
[[nodiscard]] inline FeatureServe featureServeChoice(const FeatureServeState& s) {
    if (s.specFinal && !(s.specHeldBack && s.lastFinalServes)) return FeatureServe::Spec;
    if (s.allValid && s.allServes && s.allFinal && !(s.allHeldBack && s.lastFinalServes)) return FeatureServe::AllLobes;
    if (s.lastFinalServes) return FeatureServe::LastFinal;
    if (s.specAvailable) return FeatureServe::SpecFlexible;
    if (s.allValid && s.allServes && s.allAvailable) return FeatureServe::AllFlexible;
    return FeatureServe::Base;
}

/// The union-keyed owners' readiness of one pipeline: final, never final (a failed compile -- the gate stops waiting, the frames serve
/// the counted fallback as before), or usable under --debug-flexible-pipelines (a final object never replaces the flexible one).  An
/// invalid handle (not requested yet) is not ready.
[[nodiscard]] inline bool unionPipelineReady(bool valid, bool isFinal, bool failed, bool fallbackOnlyUsable) {
    return valid && (isFinal || failed || fallbackOnlyUsable);
}

} // namespace phosphor
