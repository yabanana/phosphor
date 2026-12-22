#include "renderer/decal_sites.h"

#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "pipeline/material_classes.generated.h"
#include "renderer/gpu_types.h"
#include "renderer/union_owner_readiness.h"
#include "renderer/visibility_layout.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace phosphor {

bool decalGuidesRequested(bool guidesKernel, const LaunchOptions& options) {
    return guidesKernel && options.debugDecalsCorrupt != DECAL_CORRUPT_AFTER_GUIDES;
}

bool decalSitesReady(bool requestGuides, bool resolveFinal, bool guidesFinal) { return resolveFinal && (!requestGuides || guidesFinal); }

// ---- F16 ticket 38b2 ------------------------------------------------------------------------------------------------------------------

namespace {
constexpr u16 kResolveClassConstant = 21; // FC_RESOLVE_CLASS
static_assert(kMaxDecalResolveTwins == 3u * (1u + VISIBILITY_CLASSES), "three slot offsets x (the generic dispatch + the legacy classes)");
} // namespace

DecalTwinRequests decalResolveTwins(const DecalResolveFacts& facts) {
    DecalTwinRequests out;
    using namespace union_owners;
    const VisibilityMasks masks = visibilityMasks({.forceAllLobes = facts.forceAllLobes, .decalsApplied = true}, facts.featureUnion | facts.markers);
    const bool subsurface = masks.lobes != 0u && facts.volumetricSubsurface;
    // The legacy classes resolve the frame when binning is on and no feature bin does (featureless, or all lobes forced).
    const bool classes = facts.binning && (facts.featureUnion == 0u || facts.forceAllLobes);
    // The SSS_OUTPUT forms the frame can take (a superset of what prepareFrame picks that frame: the walk may turn on inside it, and
    // setSubsurface runs after the lane).
    std::array<u32, 3> forms{};
    u32 formCount = 0;
    if (!subsurface || !facts.subsurfaceAllowed) forms[formCount++] = 0u;
    if (subsurface) forms[formCount++] = 1u;
    if (subsurface && facts.walkPossible) forms[formCount++] = 2u;
    for (u32 i = 0; i < formCount; ++i) {
        const u32 sss = forms[i], so = visibilitySssOffset(sss);
        out.items[out.count++] = DecalTwinRequest{kVisibilityResolveSlot + so, masks.decalShade, -1, sss};
        if (!classes) continue;
        for (u32 c = 0; c < VISIBILITY_CLASSES; ++c)
            out.items[out.count++] = DecalTwinRequest{kVisibilityClassSlot + so + c, masks.decalShade, static_cast<i32>(c), sss};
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
    if (servedMask == FEATURE_UNION_DECALS) return "forward_di_receiver_fs";
    return noRog ? "forward_di_receiver_guide_norog_fs" : "forward_di_receiver_guide_fs";
}

} // namespace phosphor
