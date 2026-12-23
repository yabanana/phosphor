#pragma once
// F16 ticket 38a: portable rules of the guide capture (--capture-linear-signal guide-albedo|guide-normal|guide-material|
// guide-emission): the signal predicate and kernel selector, the order of the capture pass relative to the indexed-overflow pack
// (and the PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE control), the graph pass declaration and the FILE.surfaces path.  No Metal or Apple header.
#include "core/capture_signals.h"
#include "core/types.h"
#include "renderer/f16_names.h"
#include "rendergraph/render_graph.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace phosphor {

/// None: no guide capture.  AfterPack: the capture reads the surfaces the lighting consumes (after "Indexed DI receiver pack").
/// BeforePack: the negative control (PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack), the record before the pack.
enum class GuideCaptureOrder : u8 { None, AfterPack, BeforePack };

inline constexpr char kGuideCaptureDiagnostic[] = "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE";

/// Ids 16-19 (a pass); 20 (resolve-normal) is the resolve's own target and needs none.
[[nodiscard]] constexpr bool isGuideCaptureSignal(u32 id) { return id >= CAPTURE_SIGNAL_GUIDE_ALBEDO && id <= CAPTURE_SIGNAL_GUIDE_EMISSION; }

/// The kernel's selector: 0 albedo, 1 shading normal, 2 material, 3 emission.
[[nodiscard]] constexpr u32 guideCaptureField(u32 id) { return id - CAPTURE_SIGNAL_GUIDE_ALBEDO; }

/// `signal`, `capture` and `sequence` are --capture-linear-signal, --capture-linear and --capture-linear-sequence.  `diagnostic` is the
/// value of PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE (nullptr or empty = unset); misuse throws std::invalid_argument.
[[nodiscard]] inline GuideCaptureOrder guideCaptureOrder(u32 signal, std::string_view capture, std::string_view sequence,
                                                         const char* diagnostic) {
    const bool requested = isGuideCaptureSignal(signal) && (!capture.empty() || !sequence.empty());
    const bool set = diagnostic != nullptr && *diagnostic != '\0';
    if (!set) return requested ? GuideCaptureOrder::AfterPack : GuideCaptureOrder::None;
    if (std::strcmp(diagnostic, "pre-pack") != 0)
        throw std::invalid_argument(std::string("PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE must be pre-pack (got '") + diagnostic + "')");
    if (!requested)
        throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack requires --capture-linear-signal "
                                    "guide-albedo|guide-normal|guide-material|guide-emission and a linear capture (--capture-linear or "
                                    "--capture-linear-sequence)");
    return GuideCaptureOrder::BeforePack;
}

/// Declares the compute pass "Guide capture signal": reads the DI surfaces (the version the caller passes), writes a transient
/// RGBA32Float texture of the render extent (returned).  No side effect: the pass is live only while the linear capture reads its
/// texture, and a culled pass is never encoded and gets no memory.
inline rg::TextureRef addGuideCapturePass(rg::RenderGraph& graph, rg::BufferRef surfaces, u32 width, u32 height, rg::ExecuteFn encode) {
    rg::TextureRef out{};
    graph.addPass(std::string(f16::pass::kGuideCapture), rg::PassType::Compute,
                  [&](rg::PassBuilder& b) {
                      b.read(surfaces, rg::Usage::ShaderRead, rg::StageDispatch);
                      out = b.createTexture("Guide capture texture", {rg::Format::RGBA32Float, width, height});
                      out = b.write(out, rg::Usage::ShaderWrite, rg::StageDispatch);
                      b.setProfileShaders("di_guide_capture");
                  },
                  std::move(encode));
    return out;
}

/// `--debug-lobe-guide-dump FILE` also writes FILE.surfaces: the frame's DI surfaces (count x sizeof(GPUDISurface) bytes).
[[nodiscard]] inline std::string lobeGuideSurfacesPath(const std::string& dump) { return dump + ".surfaces"; }

} // namespace phosphor
