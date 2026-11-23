#pragma once
// F16 ticket 03: the requested / effective state of the F16 report objects and the GpuMemory accumulator.
// Portable (phosphor_core): the engine fills `F16SceneFacts` and calls fillF16ReportState once per report; doctests call it with
// parsed options.  Counters stay at zero here: each belongs to the ticket named in the report table of ticket 03.

#include "core/launch_options.h"
#include "core/memory/memory_budget.h"
#include "core/types.h"
#include "diagnostics/bench_report.h"

#include <array>

namespace phosphor {

/// What the engine knows that the options do not say.
struct F16SceneFacts {
    bool visibilityPath = false;  // the run uses the visibility path (the F16 modules exist only there)
    bool rtActive = false;        // acceleration structures serve the frame (`effectiveTransmission`'s argument, not the --rt option)
    bool emittersPresent = false; // the scene has particle emitters: reserved for the pool counters of ticket 31a, not read by the state
};

/// The facts an options-only caller (doctests, tools) can derive: the visibility path of the launcher and `--rt on` as RT-active.
[[nodiscard]] F16SceneFacts f16FactsFromOptions(const LaunchOptions& options);

/// Set `present`, `requested`, `effective`, `reason`, `transmission_*`, the particle `sort` / `capacity`, `decals.inactive_reason` and the
/// `support` / `approximation` strings of the particles and decals objects.  On the forward path the three objects are emitted with
/// `effective: false` and reason "forward path".  Reason precedence (a run reports its most specific cause): the option off, then
/// (particles) transparency off, then the forward path, then (decals) tile resolve, then adaptive shading.
void fillF16ReportState(const LaunchOptions& options, const F16SceneFacts& facts, BenchReport& report);

/// JSON key of a memory category in the report (`memory.categories.<key>`): the enum's identifier, not the display name of
/// `memoryCategoryName` (which has spaces).
[[nodiscard]] const char* f16MemoryCategoryKey(MemoryCategory category);

/// Last value and maximum of GpuMemory per category over the measured frames (one `sample` per category per measured frame).
struct F16MemorySamples {
    std::array<MemoryCategoryReport, MEMORY_CATEGORY_COUNT> categories{};

    void sample(MemoryCategory category, u64 bytes, u32 count);
    void fill(MemoryReport& out) const { out.categories = categories; }
};

} // namespace phosphor
