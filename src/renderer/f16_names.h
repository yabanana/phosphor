#pragma once
// F16 names (.scratch/f16/b0-spec.md §4.6): the render-graph pass names that F16 adds.
// Runners, budget rows (`tools/f16_band.py --pass`), triage and plans read these exact strings,
// so a pass is named here once and referenced by constant at the use site, never by a literal.
// Constants owned by ticket 02 (function-constant indices, TRANSPARENCY bits, buffer slots) and
// ticket 03 (capture-signal and corruption ids) are re-exported here by #include when those
// tickets land; this header never defines a second copy of them.
// Portable (phosphor_core): no Metal or Apple headers.
#include "core/capture_signals.h"
#include "renderer/oit_layout.h"
#include "renderer/transparency_bindings.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace phosphor::f16 {

namespace pass {
inline constexpr std::string_view kDecalRows = "Decal rows";
inline constexpr std::string_view kDecalTileMask = "Decal tile mask";
inline constexpr std::string_view kDecalMaskSnapshot = "Decal mask snapshot"; // ticket 37, --debug-decals
inline constexpr std::string_view kOpaqueDepthCopy = "Opaque depth copy";
inline constexpr std::string_view kOpaqueDepthCopyCheck = "Opaque depth copy check"; // ticket 23b, --debug-opaque-depth
inline constexpr std::string_view kOpaqueColourPyramid = "Opaque colour pyramid";
inline constexpr std::string_view kParticleStep = "Particle step";
inline constexpr std::string_view kParticleOrder = "Particle order";
inline constexpr std::string_view kParticleLighting = "Particle lighting";
inline constexpr std::string_view kTransparency = "Transparency";
inline constexpr std::string_view kTransparencyComposite = "Transparency composite";
inline constexpr std::string_view kImageblockProbe = "Imageblock probe"; // ticket 07, --debug-imageblock
inline constexpr std::string_view kGuideCapture = "Guide capture signal"; // ticket 38a, --capture-linear-signal guide-*
inline constexpr std::string_view kTransparencyLagCopy = "Transparency lag copy"; // ticket 20b, --debug-transparency-corrupt lag
inline constexpr std::string_view kFogExportSnapshot = "Fog export snapshot"; // ticket 17, --export-fog
} // namespace pass

// Every F16 pass name, for runners and the uniqueness check below.
inline constexpr std::array<std::string_view, 15> kPassNames{
    pass::kDecalRows,      pass::kDecalTileMask,    pass::kOpaqueDepthCopy,
    pass::kOpaqueColourPyramid, pass::kParticleStep, pass::kParticleOrder,
    pass::kParticleLighting, pass::kTransparency,   pass::kTransparencyComposite,
    pass::kImageblockProbe, pass::kOpaqueDepthCopyCheck, pass::kGuideCapture, pass::kDecalMaskSnapshot,
    pass::kTransparencyLagCopy,
    pass::kFogExportSnapshot, // F16 ticket 17
};

namespace detail {
constexpr bool namesUniqueAndNonEmpty() {
    for (std::size_t i = 0; i < kPassNames.size(); ++i) {
        if (kPassNames[i].empty()) return false;
        for (std::size_t j = i + 1; j < kPassNames.size(); ++j)
            if (kPassNames[i] == kPassNames[j]) return false;
    }
    return true;
}
} // namespace detail
static_assert(detail::namesUniqueAndNonEmpty(), "F16 pass names must be unique and non-empty");

} // namespace phosphor::f16
