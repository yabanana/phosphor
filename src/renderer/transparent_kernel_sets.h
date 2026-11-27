#pragma once
// ---------------------------------------------------------------------------
// F16 ticket 22c -- the list-kernel handle sets of every list-bits value requested in a run.  MeshRenderer keeps one set per value:
// 08's three candidate kernels and 11's three order kernels, in the order of MeshRenderer::prewarmTransparentKernels' names.  The BLEND
// gate's kernel readiness (MeshRenderer::transparentKernelsReadyFor) reads here the set of gate bits that are not the current bits: a
// retarget replaces the current handles and the set it replaced stays known, so a later flip back to those bits finds its handles (the
// PipelineCache dedupes by descriptor key: a retarget to known bits returns exactly these handles).  Remembering requests nothing.
// Portable: no Metal or Apple header.
// ---------------------------------------------------------------------------
#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/gpu_types.h"

#include <array>

namespace phosphor {

class TransparentKernelSets {
public:
    /// One set: KERNEL_MESHLET_TCAND_COUNT, _SCAN, _WRITE, KERNEL_TRANSPARENT_ORDER_SORT, _PREFIX, _WRITE (renderer/transparent_list.h).
    using Set = std::array<pipe::PipelineHandle, 6>;
    /// List bits combine TRANSPARENCY_BLEND, TRANSPARENCY_RASTER_TRANSPORT and TRANSPARENCY_ROUTE_TRANSMISSIVE (gpu_types.h).
    static constexpr u32 kBitsValues = 8;
    static_assert((TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT | TRANSPARENCY_ROUTE_TRANSMISSIVE) < kBitsValues);

    TransparentKernelSets() {
        for (Set& s : sets_) s.fill(pipe::INVALID_PIPELINE);
    }

    /// Remembers `set` as the handles of `listBits` (the last call for a value wins); nothing for 0 or a value out of range.
    void remember(u32 listBits, const Set& set) {
        if (listBits == 0u || listBits >= kBitsValues) return;
        sets_[listBits] = set;
    }

    /// The remembered set of `listBits`; nullptr for 0, a value out of range or a value never remembered.
    [[nodiscard]] const Set* find(u32 listBits) const {
        if (listBits == 0u || listBits >= kBitsValues || sets_[listBits][0] == pipe::INVALID_PIPELINE) return nullptr;
        return &sets_[listBits];
    }

private:
    std::array<Set, kBitsValues> sets_{};
};

} // namespace phosphor
