#include "renderer/decal_sites.h"

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "renderer/scene_store.h"

namespace phosphor {

DecalSiteFacts decalSiteFacts(bool rows, const SceneStore& store, const LaunchOptions& options, bool guides) {
    DecalSiteFacts facts;
    facts.rows = rows;
    facts.featureUnion = store.featureUnion();
    facts.materialBinning = options.materialBinning;
    facts.exactModuleAll = options.debugMaterialModuleAll;
    facts.guides = guides;
    facts.afterGuides = options.debugDecalsCorrupt == DECAL_CORRUPT_AFTER_GUIDES;
    return facts;
}

DecalSitePlan decalSitePlan(const DecalSiteFacts& facts) {
    DecalSitePlan plan;
    plan.supported = facts.rows && facts.featureUnion == 0u && !facts.materialBinning && !facts.exactModuleAll;
    plan.requestResolve = plan.supported;
    plan.requestGuides = plan.supported && facts.guides && !facts.afterGuides;
    return plan;
}

bool decalSitesReady(const DecalSitePlan& plan, bool resolveFinal, bool guidesFinal) {
    return plan.supported && (!plan.requestResolve || resolveFinal) && (!plan.requestGuides || guidesFinal);
}

const char* decalSiteUnsupportedReason(const DecalSiteFacts& facts) {
    if (!facts.rows || decalSitePlan(facts).supported) return nullptr;
    if (facts.featureUnion != 0u) return "the scene has material features (exact-module resolve)";
    if (facts.materialBinning) return "--material-binning on (class pipelines)";
    return "--debug-material-module exact-all (exact-module resolve)";
}

// Red stubs (F16 ticket 38b2): replaced at step 2.
DecalTwinRequests decalResolveTwins(const DecalResolveFacts& /*facts*/) { return {}; }

pipe::PipelineDesc decalResolveBase(const DecalTwinRequest& /*request*/, bool /*lighting*/) { return {}; }

bool decalClassNoMarker(const char* /*value*/, const LaunchOptions& /*options*/) { return false; }

} // namespace phosphor
