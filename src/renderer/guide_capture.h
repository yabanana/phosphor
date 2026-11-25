#pragma once
// F16 ticket 38a: portable rules of the guide capture (--capture-linear-signal guide-albedo|guide-normal|guide-material|
// guide-emission): the signal predicate and kernel selector, the order of the capture pass relative to the indexed-overflow pack
// (and the PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE control), the graph pass declaration and the FILE.surfaces path.  No Metal or Apple header.
#include "core/capture_signals.h"
#include "core/launch_options.h"
#include "core/types.h"
#include "renderer/f16_names.h"
#include "rendergraph/render_graph.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace phosphor {

enum class GuideCaptureOrder : u8 { None, AfterPack, BeforePack };

inline constexpr char kGuideCaptureDiagnostic[] = "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE";

[[nodiscard]] constexpr bool isGuideCaptureSignal(u32) { return false; }

[[nodiscard]] constexpr u32 guideCaptureField(u32) { return 0; }

[[nodiscard]] inline GuideCaptureOrder guideCaptureOrder(const LaunchOptions&, const char*) { return GuideCaptureOrder::None; }

inline rg::TextureRef addGuideCapturePass(rg::RenderGraph&, rg::BufferRef, u32, u32, rg::ExecuteFn) { return {}; }

[[nodiscard]] inline std::string lobeGuideSurfacesPath(const std::string&) { return {}; }

} // namespace phosphor
