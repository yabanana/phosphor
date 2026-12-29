#pragma once

#include "testbench/testbench.h"

namespace phosphor {

/// The steps of a bench run, numbered and timed as the engine does.  The other facts of `step` keep what the test writes.
struct BenchClock {
    BenchStep step;

    const BenchStep& advance(float dt) {
        step.update = updates_++;
        step.before = step.now;
        step.now += dt;
        step.dt = dt;
        return step;
    }

private:
    u32 updates_ = 0;
};

} // namespace phosphor
