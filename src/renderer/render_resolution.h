#pragma once

#include "options/launch_options.h"
#include <algorithm>
#include <cmath>

namespace phosphor {

class RenderResolution {
public:
    struct Extent {
        u32 width, height;
        [[nodiscard]] bool fitsHiZ() const { return width <= 8192 && height <= 8192; }
    };

    // The fixed scale is also the starting point of dynamic resolution.
    explicit RenderResolution(float scale = 1.0f) : scale_(scale) {}

    [[nodiscard]] Extent extent(u32 width, u32 height, u32 presented, const LaunchOptions& options) const {
        float scale = scale_;
        if (options.referenceScale > 1) {
            scale = static_cast<float>(options.referenceScale);
        } else if (options.resolutionScript) {
            constexpr float scales[] = {1.0f, 0.75f, 0.5f, 0.875f};
            scale = scales[(presented / options.resolutionScript) % 4];
        }
        // Round up so an odd output never needs more than 2x reconstruction.
        const auto scaled = [scale](u32 pixels) {
            return std::max(32u, static_cast<u32>(std::ceil(static_cast<float>(pixels) * scale)));
        };
        return {scaled(width), scaled(height)};
    }

    // The script overrides dynamic resolution for the whole run. Sample only on a delivered step.
    void adapt(u32 presented, const LaunchOptions& options, auto gpuTime) {
        if (!options.dynamicResolution || options.resolutionScript || !presented || presented % 30 != 0) return;
        const float ms = gpuTime();
        if (ms > options.drsBudget * 1.1f)
            scale_ = std::max(0.5f, scale_ - 0.0625f);
        else if (ms > 0 && ms < options.drsBudget * 0.8f)
            scale_ = std::min(1.0f, scale_ + 0.0625f);
    }

private:
    float scale_;
};

} // namespace phosphor
