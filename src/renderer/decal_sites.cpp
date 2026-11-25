#include "renderer/decal_sites.h"

// F16 ticket 38b1, RED STUB: value-initialised results (the portable commit replaces them).
namespace phosphor {

DecalSiteFacts decalSiteFacts(bool, const SceneStore&, const LaunchOptions&, bool) { return {}; }
DecalSitePlan decalSitePlan(const DecalSiteFacts&) { return {}; }
bool decalSitesReady(const DecalSitePlan&, bool, bool) { return false; }
const char* decalSiteUnsupportedReason(const DecalSiteFacts&) { return nullptr; }

} // namespace phosphor
