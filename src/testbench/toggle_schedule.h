#pragma once
// ---------------------------------------------------------------------------
// F16.46 (WP EXCL review, coordinator decision of 2026-12-07): the flip schedule of the run-time activation rig (`activation-toggle`,
// ticket 22).  The pane's material flips at the updates N, 2N, 3N, ... (MaterialValidation's schedule).  A flip that comes due while a
// gated BLEND edit is still held (SceneStore::heldBlendMaterialCount() > 0 after the previous sync, handed over by the engine before
// every update) waits until that edit has applied, so a slow first activation (a cold compile of its pipelines under CPU contention,
// measured at 1985 ms against a 150-frame period) is never cut by the next flip.  With fast compiles the held edit applies within a few
// frames, no flip is ever due while one is held, and every flip keeps its frame.  Flips stay on the N grid: a later flip that comes due
// while an earlier one still waits fires on a following update, in order.  The wait is bounded: after `bound` updates the flip fires
// anyway and takeTimeout() reports it once (the engine prints `ACTIVATION RIG TIMEOUT ...` and exits 1); a flip still due when the run
// ends is reported the same way (pending()).  Portable: no Metal or Apple header.
// ---------------------------------------------------------------------------
#include "core/types.h"

#include <utility>

namespace phosphor {

/// The updates (frames) one flip may wait for a held BLEND edit before it fires anyway (the coordinator's bound).
inline constexpr u32 ActivationToggleWaitBound = 900;

class ActivationToggleSchedule {
public:
    explicit ActivationToggleSchedule(u32 every = 0, u32 bound = ActivationToggleWaitBound) : every_(every), bound_(bound) {}

    /// One bench update; `held`: a gated BLEND edit was still held after the previous sync.  True when a flip fires in this update.
    bool update(bool held) {
        if (every_ == 0) return false;
        if (++updates_ % every_ == 0) ++due_;
        if (due_ == 0) return false;
        if (held && waited_ < bound_) {
            ++waited_;
            return false;
        }
        if (held) timeout_ = waited_; // the bound: the flip fires anyway, reported once by takeTimeout()
        --due_;
        waited_ = 0;
        return true;
    }
    /// The updates a flip waited before the bound released it, 0 when none did since the last call.  Reading clears it.
    u32 takeTimeout() { return std::exchange(timeout_, 0u); }
    /// True when a flip is due but has not fired (read once the run is over: its schedule was cut); `waited` is the updates it waited.
    [[nodiscard]] bool pending(u32& waited) const {
        waited = waited_;
        return due_ > 0;
    }

private:
    u32 every_ = 0, bound_ = 0;
    u32 updates_ = 0, due_ = 0, waited_ = 0, timeout_ = 0;
};

} // namespace phosphor
