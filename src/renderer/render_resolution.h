#pragma once

#include "options/launch_options.h"

#include <algorithm>
#include <cmath>

namespace phosphor {

class RenderResolution {
public:
    struct Extent {
        u32 width, height;
        bool operator==(const Extent&) const = default;
        [[nodiscard]] bool fitsHiZ() const { return width <= 8192 && height <= 8192; }
    };

    struct Size {
        Extent drawable, render;
        bool operator==(const Size&) const = default;

        [[nodiscard]] Extent backing() const {
            return {std::max(drawable.width, render.width), std::max(drawable.height, render.height)};
        }
    };

    // The fixed scale is also the starting point of dynamic resolution.
    explicit RenderResolution(float scale = 1.0f) : scale_(scale) {}

    // Reserving capture buffers at scene load must not advance the feedback controller.
    [[nodiscard]] Extent extent(Extent drawable, u32 presented, const LaunchOptions& options) const {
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
        return {scaled(drawable.width), scaled(drawable.height)};
    }

    // A script controls the entire run, so no feedback sample can influence its output.
    [[nodiscard]] Size acquire(Extent drawable, u32 presented, const LaunchOptions& options, auto gpuTime) {
        if (options.dynamicResolution && !options.resolutionScript && presented > 0 && presented % 30 == 0) {
            const float ms = gpuTime();
            if (ms > options.drsBudget * 1.1f)
                scale_ = std::max(0.5f, scale_ - 0.0625f);
            else if (ms > 0 && ms < options.drsBudget * 0.8f)
                scale_ = std::min(1.0f, scale_ + 0.0625f);
        }
        return {drawable, extent(drawable, presented, options)};
    }

private:
    float scale_;
};

} // namespace phosphor
