#pragma once

#include "core/types.h"
#include "diagnostics/bench_report.h"

#include <span>
#include <string>
#include <vector>

namespace phosphor {

namespace rg {
struct PassNode;
struct TimingPlan;
}

// ---------------------------------------------------------------------------
// PassTimings -- per-unit GPU times from resolved timestamps.
//
// One "unit" is a timed interval of rg::TimingPlan (a render group, or one
// compute pass).  The executor resolves the timestamps of a completed frame
// (raw ticks, 0 = entry never written) and records, per unit, which query
// holds its start (the previous unit's end on the same queue, or a
// commit-start query) -- see rg::TimingPlan for the layout.
//
// Two consumers:
//   * the rolling window (last kWindow frames, average and maximum) for the
//     Pass Timings panel and the overlay;
//   * the measured frames of a benchmark run (addFrame's `measured`),
//     summarised into BenchReport::passes.
// configure() and reserveMeasure() allocate; addFrame() does not within what
// they reserved (O7).
// ---------------------------------------------------------------------------

/// Duration in ms of every unit of one frame: end tick - start tick, where
/// ticks[] holds the frame's resolved queries and unit u ends at query u.
/// startQuery[u] is the end of a unit recorded before u, or a commit start
/// (>= unitCount).  The start is the LATEST tick on the unit's chain (its start
/// query, that query's unit's start, ... back to a commit start): the GPU may
/// overlap a unit with independent earlier work, so an earlier unit can end
/// after its successor, and the next unit must not count that interval again.
/// A unit is invalid (valid[u] = false, ms 0) if the start or end tick is 0 or
/// end < start (fully overlapped).  `tickNs` = ns per tick
/// (1e9 / MTL::Device::queryTimestampFrequency()).  Never allocates.
void computeUnitTimes(const u64* ticks, const u32* startQuery, u32 unitCount, double tickNs, float* outMs, bool* outValid);

class PassTimings {
public:
    static constexpr u32 kWindow = 60;

    struct UnitStats {
        float avgMs   = 0.0f;
        float maxMs   = 0.0f;
        u32   samples = 0;  // valid samples in the window
    };

    /// Reset for a new plan of the graph's `passes`: what the statistics show is
    /// copied; windows and measured frames cleared.
    void configure(const rg::TimingPlan& plan, std::span<const rg::PassNode> passes);

    struct RtTimes {
        float update = 0, probe = 0;
        u32 updateParts = 0;
        bool probeValid = false;
    };
    /// One resolved frame: `ms`/`valid` have unitCount() entries.  `frameSpanMs`
    /// = graphics queue span of the frame (first commit start to last unit end),
    /// negative if unknown.  A `measured` frame is kept for the report.
    RtTimes addFrame(const float* ms, const bool* valid, float frameSpanMs, bool measured);

    [[nodiscard]] u32 unitCount() const { return static_cast<u32>(units_.size()); }
    [[nodiscard]] const std::string& unitName(u32 unit) const { return units_[unit].name; }
    [[nodiscard]] const std::string& unitQueue(u32 unit) const { return units_[unit].queue; }
    [[nodiscard]] bool unitFused(u32 unit) const { return units_[unit].passes.size() > 1; }
    [[nodiscard]] u64  unitDramBytes(u32 unit) const { return units_[unit].dramBytes; }
    [[nodiscard]] UnitStats rolling(u32 unit) const;
    /// Sum over the units of their window averages (valid samples only).
    [[nodiscard]] float rollingSumMs() const;
    [[nodiscard]] float rollingSpanMs() const;

    /// Room for `frames` measured frames of the current units.
    void reserveMeasure(u32 frames);
    /// Measured frames kept since the last configure().
    [[nodiscard]] u32 measuredFrames() const { return static_cast<u32>(measuredSum_.size()); }
    /// Per-unit summaries of the measured frames (TimingSummary nearest rank,
    /// invalid samples skipped) plus the per-frame sum.
    void summarize(std::vector<PassReport>& out, TimingSummary& sum, TimingSummary& span) const;
    /// The measured frames as CSV, one row per frame in measurement
    /// order: "frame,span_ms,sum_ms" then one column per unit (header = unit
    /// names, quoted); an invalid sample is an empty field.
    [[nodiscard]] std::string framesCsv() const;

private:
    enum class RtUnit { Other, Update, Probe };
    struct Unit {
        RtUnit rt = RtUnit::Other;
        std::string name;
        std::string queue;           // "graphics" / "async"
        u64         dramBytes = 0;
        std::vector<std::string> passes;
        std::vector<std::string> shaders;
        float window[kWindow] = {}; // ms, NaN = invalid
    };
    std::vector<Unit> units_;
    float spanWindow_[kWindow] = {}; // negative = unknown
    u32   windowCount_ = 0;        // frames in the window (<= kWindow)
    u32   windowHead_  = 0;        // next slot

    std::vector<float> measuredMs_;    // [frame * units + unit], NaN = invalid
    std::vector<float> measuredSum_;
    std::vector<float> measuredSpan_;
};

} // namespace phosphor
