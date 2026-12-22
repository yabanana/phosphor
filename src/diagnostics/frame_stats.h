#pragma once

#include "core/types.h"
#include "core/timer.h"
#include <array>

namespace phosphor {

// ---------------------------------------------------------------------------
// FrameStats -- CPU/GPU frame timing history for the diagnostic UI.
// ---------------------------------------------------------------------------

class FrameStats {
public:
    static constexpr u32 HISTORY_SIZE = 300; // ~5 seconds at 60 fps

    /// Primary update path: frame time (the Timer delta, shown as "Frame") and GPU time.
    void update(const Timer& timer, float gpuMs) {
        cpuMs_ = timer.getDeltaTime() * 1000.0f;
        fps_   = timer.getFPS();

        cpuHistory_[writeIndex_] = cpuMs_;
        gpuHistory_[writeIndex_] = gpuMs;
        writeIndex_ = (writeIndex_ + 1) % HISTORY_SIZE;
        if (sampleCount_ < HISTORY_SIZE) ++sampleCount_;
    }

    [[nodiscard]] float getCpuMs()  const { return cpuMs_; }
    [[nodiscard]] float getFPS()    const { return fps_; }

    [[nodiscard]] const std::array<float, HISTORY_SIZE>& getCpuHistory() const { return cpuHistory_; }
    [[nodiscard]] const std::array<float, HISTORY_SIZE>& getGpuHistory() const { return gpuHistory_; }
    [[nodiscard]] u32 getSampleCount() const { return sampleCount_; }

private:
    float cpuMs_ = 0.0f;
    float fps_   = 0.0f;

    std::array<float, HISTORY_SIZE> cpuHistory_{};
    std::array<float, HISTORY_SIZE> gpuHistory_{};
    u32 writeIndex_  = 0;
    u32 sampleCount_ = 0;
};

} // namespace phosphor
