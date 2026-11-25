#pragma once

// F16 ticket 38b1: the site rules of constant decals, portable (phosphor_core).  Which frames the engine can decorate with the
// base-module resolve and the guides kernel, which DECALS handles it requests, and when a frame is ready (directive R20: all or
// nothing).  The engine lane (src/app/engine_f16_decals.cpp) feeds these functions with the frame's facts; the doctests run the same
// code.  Ticket 38b2 lifts the exact-module and binning rules, ticket 38c adds the raster sites.

#include "core/types.h"

namespace phosphor {

struct LaunchOptions;
class SceneStore;

/// What the site rules depend on.
struct DecalSiteFacts {
    bool rows = false;            // the frame's decal table has a row (DecalPasses::hasRows)
    u32  featureUnion = 0;        // SceneStore::featureUnion(): material features resolve in the exact module (38b2)
    bool materialBinning = false; // --material-binning on: class pipelines (38b2)
    bool exactModuleAll = false;  // --debug-material-module exact-all: the exact module for every scene (38b2)
    bool guides = false;          // the guides kernel runs (DirectLightingPasses exists)
    bool afterGuides = false;     // --debug-decals-corrupt after-guides: the guides kernel is served without DECALS
};

/// What the engine does about the facts.
struct DecalSitePlan {
    bool supported = false;       // ticket 38b1 decorates the frame once the requested handles are final
    bool requestResolve = false;  // the generic resolve with DECALS (VisibilityRenderer::requestDecalResolve)
    bool requestGuides = false;   // the guides kernel with DECALS (DirectLightingPasses::requestDecalGuides)
};

/// The facts of a frame: `rows` and `guides` come from the engine, the rest from the store and the options
/// (`debugDecalsCorrupt == DECAL_CORRUPT_AFTER_GUIDES` gives `afterGuides`).
[[nodiscard]] DecalSiteFacts decalSiteFacts(bool rows, const SceneStore& store, const LaunchOptions& options, bool guides);

/// supported = rows and no material feature and no binning and no exact-all module; the resolve is requested when supported; the
/// guides kernel when supported, present and not the after-guides negative control.
[[nodiscard]] DecalSitePlan decalSitePlan(const DecalSiteFacts& facts);

/// supported, and every requested handle is final (a handle that is not requested does not count).
[[nodiscard]] bool decalSitesReady(const DecalSitePlan& plan, bool resolveFinal, bool guidesFinal);

/// nullptr unless a decal row exists and the plan is not supported; then the first matching reason, in the order: material features,
/// material binning, exact-all module.
[[nodiscard]] const char* decalSiteUnsupportedReason(const DecalSiteFacts& facts);

} // namespace phosphor
