#pragma once

// DecalStaleRows: the previous frame's decal table in fixed storage (`--debug-decals-corrupt stale`: frame n uploads the table of frame n-1
// and the tile masks are built from it).

#include "core/types.h"
#include "renderer/gpu_types.h"

#include <algorithm>
#include <array>
#include <span>

namespace phosphor {

/// The previous frame's table: the ticket's preallocated 64 x 128 B copy, no allocation per frame.  `remember` keeps the first
/// DECAL_MAX rows of what it is given; `reset` forgets them (a scene load).
class DecalStaleRows {
public:
    void reset() { count_ = 0; }
    void remember(std::span<const GPUDecal> rows) {
        count_ = static_cast<u32>(std::min<size_t>(rows.size(), rows_.size()));
        std::copy_n(rows.begin(), count_, rows_.begin());
    }
    [[nodiscard]] std::span<const GPUDecal> rows() const { return {rows_.data(), count_}; }

private:
    std::array<GPUDecal, DECAL_MAX> rows_{};
    u32                             count_ = 0;
};

} // namespace phosphor
