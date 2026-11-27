#include "renderer/decal_sites.h"

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "pipeline/material_classes.generated.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "renderer/visibility_layout.h"

#include <stdexcept>
#include <string>
#include <string_view>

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
    plan.supported = facts.rows; // F16 ticket 38b2: feature scenes, binning and exact-all are decorated
    plan.requestResolve = plan.supported;
    plan.requestGuides = plan.supported && facts.guides && !facts.afterGuides;
    return plan;
}

bool decalSitesReady(const DecalSitePlan& plan, bool resolveFinal, bool guidesFinal) {
    return plan.supported && (!plan.requestResolve || resolveFinal) && (!plan.requestGuides || guidesFinal);
}

const char* decalSiteUnsupportedReason(const DecalSiteFacts& /*facts*/) {
    return nullptr; // F16 ticket 38b2 lifted every rule; kept for the reasons a later ticket may add
}

// ---- F16 ticket 38b2 ------------------------------------------------------------------------------------------------------------------

namespace {
constexpr u16 kResolveClassConstant = 21; // FC_RESOLVE_CLASS
static_assert(kMaxDecalResolveTwins == 3u * (1u + VISIBILITY_CLASSES), "three slot offsets x (the generic dispatch + the legacy classes)");
} // namespace

DecalTwinRequests decalResolveTwins(const DecalResolveFacts& facts) {
    DecalTwinRequests out;
    // Mirrors VisibilityRenderer::prepareFrame: the lobes the resolve is specialised with, the markers, then DECALS.
    const u32 lobes = facts.forceAllLobes && facts.featureUnion != 0u ? MATERIAL_FEATURES_ALL : facts.featureUnion;
    const u32 mask = lobes | facts.markers | FEATURE_UNION_DECALS;
    const bool subsurface = lobes != 0u && facts.volumetricSubsurface;
    // The legacy classes resolve the frame when binning is on and no feature bin does (featureless, or all lobes forced).
    const bool classes = facts.binning && (facts.featureUnion == 0u || facts.forceAllLobes);
    // The slot offsets the frame can take (a superset of what prepareFrame picks that frame: the walk may turn on inside it, and
    // setSubsurface runs after the lane).
    std::array<u32, 3> offsets{};
    u32 offsetCount = 0;
    if (!subsurface || !facts.subsurfaceAllowed) offsets[offsetCount++] = 0u;
    if (subsurface) offsets[offsetCount++] = 50u;
    if (subsurface && facts.walkPossible) offsets[offsetCount++] = 100u;
    for (u32 i = 0; i < offsetCount; ++i) {
        const u32 so = offsets[i];
        const u32 sss = so == 100u ? 2u : (so == 50u ? 1u : 0u);
        out.items[out.count++] = DecalTwinRequest{110u + so, mask, -1, sss};
        if (!classes) continue;
        for (u32 c = 0; c < VISIBILITY_CLASSES; ++c) out.items[out.count++] = DecalTwinRequest{100u + so + c, mask, static_cast<i32>(c), sss};
    }
    return out;
}

pipe::PipelineDesc decalResolveBase(const DecalTwinRequest& request, bool lighting) {
    const std::string name = lighting ? "visibility_lit_resolve" : "visibility_resolve";
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    if (request.legacyClass >= 0) d.constant(kResolveClassConstant, pipe::ConstantType::UInt, static_cast<u32>(request.legacyClass));
    if (request.sss != 0u) d.constant(pipe::matclass::gen::kSssOutputConstantIndex, pipe::ConstantType::UInt, request.sss);
    return d;
}

bool decalClassNoMarker(const char* value, const LaunchOptions& options) {
    if (value == nullptr || *value == '\0') return false;
    const std::string_view text(value);
    if (text != "1")
        throw std::invalid_argument(std::string("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER must be 1 (got '") + value + "')");
    if (!options.visibility || !options.decals || options.tileResolve || options.adaptiveShading || options.graphScenario.has_value())
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER=1 acts only where the decal module exists (--render-path visibility, "
                                    "--decals on, no --tile-resolve / --adaptive-shading / --graph-scenario)");
    if (!options.materialBinning)
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER=1 requires --material-binning on (it serves the legacy class "
                                    "pipelines without DECALS)");
    return true;
}

const char* receiverFragment(u32 servedMask, bool noRog) {
    (void)servedMask; // the decal-only rule arrives with the ticket's implementation step
    return noRog ? "forward_di_receiver_guide_norog_fs" : "forward_di_receiver_guide_fs";
}

} // namespace phosphor
