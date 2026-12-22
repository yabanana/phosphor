#pragma once

// The site rules of decals, portable (phosphor_core): which DECALS handles a frame requests and when it is ready (all or nothing), and the
// DECALS twins of the resolve.  The engine (src/app/engine_f16_decals.cpp) feeds these functions with the frame's facts.

#include "core/types.h"
#include "pipeline/pipeline_desc.h"

#include <array>

namespace phosphor {

/// Whether the frame requests the guides kernel with DECALS: there is one and `--debug-decals-corrupt after-guides` is off.
[[nodiscard]] bool decalGuidesRequested(bool guidesKernel, u32 debugDecalsCorrupt);

/// The resolve is final, and the guides handles too when requested.
[[nodiscard]] bool decalSitesReady(bool requestGuides, bool resolveFinal, bool guidesFinal);

// ---- F16 ticket 38b2: the DECALS twins of the resolve ------------------------------------------------------------------------------

/// What decides which resolve pipelines can serve a frame (VisibilityRenderer::prepareFrame's inputs).
struct DecalResolveFacts {
    u32  featureUnion = 0;             // SceneStore::featureUnion()
    u32  markers = 0;                  // the FEATURE_UNION_TEXTURE_TRANSFORM / _VERTEX_COLOR bits of pipelineFeatureUnion()
    bool lighting = false;             // the lit resolve kernel
    bool binning = false;              // VisibilityRenderer's binning_ (never with tile / adaptive)
    bool forceAllLobes = false;        // --resolve-features all
    bool volumetricSubsurface = false; // SceneStore::volumetricSubsurface()
    bool subsurfaceAllowed = false;    // the last setSubsurface `allowed` (false before the first call)
    bool walkPossible = false;         // setSubsurfaceWalk received acceleration structures
};

/// One twin: the FeaturePipelines slot, the served mask and the constants of the union-0 base descriptor.
struct DecalTwinRequest {
    u32 slot = 0;         // 110 + so (generic dispatch), 100 + so + class (legacy class); so = 0, 50, 100
    u32 mask = 0;         // lobes | markers | FEATURE_UNION_DECALS
    i32 legacyClass = -1; // constant 21 (FC_RESOLVE_CLASS) of a legacy class, -1 for the generic dispatch
    u32 sss = 0;          // constant 23 (SSS_OUTPUT): 0 absent, 1 diffusion (so 50), 2 RT walk (so 100)
};

inline constexpr u32 kMaxDecalResolveTwins = 15; // three slot offsets x (the generic dispatch + four legacy classes)

struct DecalTwinRequests {
    std::array<DecalTwinRequest, kMaxDecalResolveTwins> items{};
    u32 count = 0;
};

/// Every DECALS twin of the resolve the frame can be served by (a superset of what prepareFrame picks): the generic dispatch at every slot
/// offset the frame can take (0 without volumetric subsurface or before setSubsurface allowed it, 50 with it, 100 with it and a walk) and,
/// when the legacy classes resolve the frame (binning, featureless or --resolve-features all), the four class pipelines per offset.  The
/// feature bins are not listed (binPipeline requests them directly).
[[nodiscard]] DecalTwinRequests decalResolveTwins(const DecalResolveFacts& facts);

/// The union-0 descriptor prepareFrame's lambdas build for that slot: Compute, `visibility_[lit_]resolve`, constant 21 (class) then 23 (sss).
[[nodiscard]] pipe::PipelineDesc decalResolveBase(const DecalTwinRequest& request, bool lighting);

/// The test-only control of the binning comparison (the legacy classes are served without DECALS on a decorated frame).
inline constexpr char kDecalClassNoMarkerDiagnostic[] = "PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER";

/// What decides whether that control can act.
struct DecalClassNoMarkerFacts {
    bool visibility = false, decals = false, tileResolve = false, adaptiveShading = false, graphScenario = false,
         materialBinning = false;
};

/// `value` is the environment variable (nullptr or empty = unset): unset -> false, "1" -> true, any other value or "1" where it cannot act
/// throws std::invalid_argument (as the 38a guide-capture control).
[[nodiscard]] bool decalClassNoMarker(const char* value, const DecalClassNoMarkerFacts& facts);

/// F16 ticket 38c (directive R27): the fragment of the DI receiver pipeline (DirectLightingPasses slot 201) for a served mask:
/// forward_di_receiver_fs for the decal-only mask FEATURE_UNION_DECALS (a scene without features reserves no lobe guide buffer 11), else
/// the guide receiver of F15 (its no-raster-order-group control under --debug-lobe-guide-no-rog): every mask without the decal marker
/// keeps the descriptor it had before ticket 38c.
[[nodiscard]] const char* receiverFragment(u32 servedMask, bool noRog);

} // namespace phosphor
