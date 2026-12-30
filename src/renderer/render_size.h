#pragma once

#include "core/types.h"
#include <algorithm>

namespace phosphor {

struct RenderSize {
    struct Extent {
        u32 width, height;
        bool operator==(const Extent&) const = default;
        [[nodiscard]] bool fitsHiZ() const { return width <= 8192 && height <= 8192; }
    };

    Extent drawable, render;
    bool operator==(const RenderSize&) const = default;

    [[nodiscard]] Extent backing() const {
        return {std::max(drawable.width, render.width), std::max(drawable.height, render.height)};
    }

    // Decals sync before acquisition. Until the first graph, reserve the largest reference target.
    [[nodiscard]] Extent decalCapacity(Extent window, u32 referenceScale) const {
        if (drawable.width) return backing();
        const auto scale = std::max(1u, referenceScale);
        return {std::max(32u, window.width * scale), std::max(32u, window.height * scale)};
    }
};

} // namespace phosphor
