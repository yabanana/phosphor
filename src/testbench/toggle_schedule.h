#pragma once
// ---------------------------------------------------------------------------
// The flips of the run-time activation rig (`activation-toggle`): the pane's material flips at the updates N, 2N, 3N, ...  A flip that
// comes due while an edit is still held waits until that edit has applied, so a slow first activation (a cold compile of its pipelines
// under CPU contention, measured at 1985 ms against a 150-frame period) is never cut by the next flip.  With fast compiles the held edit
// applies within a few frames, no flip is ever due while one is held, and every flip keeps its frame.  Flips stay on the N grid: a later
// flip that comes due while an earlier one still waits fires on a following update, in order.  The wait is bounded: after `bound`
// updates the flip fires anyway and says so (the engine prints `ACTIVATION RIG TIMEOUT ...` and exits 1); a flip still due when the run
// ends is reported the same way (pending()).
// ---------------------------------------------------------------------------
#include "testbench/testbench.h"

#include <optional>

namespace phosphor {

/// The updates (frames) one flip may wait for a held edit before it fires anyway.
inline constexpr u32 ActivationToggleWaitBound = 900;

class ActivationToggleSchedule {
public:
    /// `every`: the period N, at least 1 when update() is called.
    explicit ActivationToggleSchedule(u32 every, u32 bound = ActivationToggleWaitBound) : every_(every), bound_(bound) {}

    /// The update of index `update` (0-based); `held`: an edit was still held after the previous sync.
    BenchEvents update(u32 update, bool held) {
        if ((update + 1) % every_ == 0) ++due_;
        if (due_ == 0) return {};
        if (held && waited_ < bound_) {
            ++waited_;
            return {};
        }
        const BenchEvents flip{.toggled = true, .timedOutAfter = held ? waited_ : 0u};
        --due_;
        waited_ = 0;
        return flip;
    }
    /// The updates a flip that is due has waited without firing (read once the run is over: its schedule was cut).
    [[nodiscard]] std::optional<u32> pending() const { return due_ > 0 ? std::optional(waited_) : std::nullopt; }

private:
    u32 every_, bound_;
    u32 due_ = 0, waited_ = 0;
};

} // namespace phosphor
