#pragma once
// F16 ticket 03: the requested / effective state of the F16 report objects and the GpuMemory accumulator.
// Portable (phosphor_core): the engine fills `F16SceneFacts` and calls fillF16ReportState once per report; doctests call it with
// parsed options.  Counters stay at zero here (each belongs to the ticket named in the report table of ticket 03), except the two
// presence counters of ticket 06 (`blended_instances_last`, `held_blend_materials_last`), which come from F16SceneFacts.

#include "core/memory/memory_budget.h"
#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "options/launch_options.h"

#include <array>
#include <string>
#include <string_view>

namespace phosphor {

/// What the engine knows that the options do not say.
struct F16SceneFacts {
    bool visibilityPath = false;  // the run uses the visibility path (the F16 modules exist only there)
    bool rtActive = false;        // acceleration structures serve the frame (`effectiveTransmission`'s argument, not the --rt option)
    bool emittersPresent = false; // the scene has particle emitters: reserved for the pool counters of ticket 31a, not read by the state
    u32  blendedInstances = 0;    // F16 ticket 06: SceneStore::blendedInstanceCount() (f16FactsFromOptions leaves it 0)
    // F16 ticket 06: SceneStore::heldBlendMaterialCount() (f16FactsFromOptions leaves it 0); F16.46 (WP UNION) review round 3 (L1): plus
    // strippedBlendMaterialCount() -- without the Transparency module the BLEND bit is stripped for the run, not held.
    u32  heldBlendMaterials = 0;
};

/// The facts an options-only caller (doctests, tools) can derive: the visibility path of the launcher and `--rt on` as RT-active.
[[nodiscard]] F16SceneFacts f16FactsFromOptions(const LaunchOptions& options);

/// Why a run has no decals, "" when it has them: the option off, the forward path, or an option that owns the shading of the surface.
[[nodiscard]] std::string_view decalsInactiveReason(const LaunchOptions& options, bool visibilityPath);

/// Set `present`, `requested`, `effective`, `reason`, `transmission_*`, the particle `sort` / `capacity`, `decals.inactive_reason` and the
/// `support` / `approximation` strings of the particles and decals objects.  On the forward path the three objects are emitted with
/// `effective: false` and reason "forward path".  Reason precedence (a run reports its most specific cause): the option off, then
/// (particles) transparency off, then the forward path, then (decals) tile resolve, then adaptive shading.
void fillF16ReportState(const LaunchOptions& options, const F16SceneFacts& facts, BenchReport& report);

/// F16 ticket 06: the engine's once-per-loaded-scene warning that blended materials are drawn opaque.  Returns "" when `instances` is 0
/// (`SceneStore::blendedInstanceCount() + heldBlendInstanceCount() + strippedBlendInstanceCount()`: with the gate closed the instances are
/// held, not applied; without the Transparency module their BLEND bit is stripped, F16.46 review round 3) or when
/// the transparency object's reason is empty (the blended instances are composited).  Otherwise exactly
/// `blended materials rendered opaque: <N> instance(s) (<cause>)`, with cause `--transparency off` for reason "off" and
/// `legacy forward path` for reason "forward path" (the option wins when both hold, as in fillF16ReportState).
[[nodiscard]] std::string f16OpaqueBlendWarning(const LaunchOptions& options, bool visibilityPath, u32 instances);

/// Last value and maximum of GpuMemory per category over the measured frames (one `sample` per category per measured frame).
struct F16MemorySamples {
    std::array<MemoryCategoryReport, MEMORY_CATEGORY_COUNT> categories{};

    void sample(MemoryCategory category, u64 bytes, u32 count);
    void fill(MemoryReport& out) const { out.categories = categories; }
};

} // namespace phosphor
