#pragma once

#include "core/types.h"

#include <algorithm>
#include <array>

namespace phosphor {

// ---------------------------------------------------------------------------
// FrameStats -- history of frame and GPU times for the diagnostic UI.
// ---------------------------------------------------------------------------

class FrameStats {
public:
    static constexpr u32 HISTORY_SIZE = 300; // ~5 seconds at 60 fps

    /// Time from the previous frame to this one, and time of the last frame the GPU completed.
    void update(float frameMs, float gpuMs) {
        frameHistory_[frames_ % HISTORY_SIZE] = frameMs;
        gpuHistory_[frames_ % HISTORY_SIZE] = gpuMs;
        ++frames_;
    }

    /// The last frame.
    [[nodiscard]] float lastFrameMs() const { return frames_ == 0 ? 0.0f : frameHistory_[(frames_ - 1) % HISTORY_SIZE]; }

    /// Mean over the last 60 frames.
    [[nodiscard]] float meanFPS() const {
        const u32 samples = std::min(getSampleCount(), 60u);
        float ms = 0.0f;
        for (u32 i = 1; i <= samples; ++i) ms += frameHistory_[(frames_ - i) % HISTORY_SIZE];
        return ms > 0.0f ? 1000.0f * static_cast<float>(samples) / ms : 0.0f;
    }

    [[nodiscard]] const std::array<float, HISTORY_SIZE>& frameHistory() const { return frameHistory_; }
    [[nodiscard]] const std::array<float, HISTORY_SIZE>& getGpuHistory() const { return gpuHistory_; }
    [[nodiscard]] u32 getSampleCount() const { return static_cast<u32>(std::min<u64>(frames_, HISTORY_SIZE)); }

private:
    std::array<float, HISTORY_SIZE> frameHistory_{};
    std::array<float, HISTORY_SIZE> gpuHistory_{};
    u64 frames_ = 0;
};

} // namespace phosphor
