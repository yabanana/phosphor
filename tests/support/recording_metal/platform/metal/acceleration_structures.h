#pragma once
#include "recording_metal.h"

namespace phosphor {
class AccelerationStructures {
  public:
    bool ready = false;
    [[nodiscard]] bool active() const { return ready; }
    void               declareTraceReads(rg::PassBuilder&) const {}
};
} // namespace phosphor
