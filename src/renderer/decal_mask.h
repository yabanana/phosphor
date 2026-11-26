#pragma once

// F16.4 (ticket 37): the portable side of the decal tile-mask pass.  Everything the presence rule, the frame block, the graph shape,
// the CPU twin of the two kernels and the `--debug-decals` check depend on lives here, so that doctests run the code the engine
// runs (src/platform/metal/decal_passes.{h,cpp} only adds the GPU objects).  Portable (phosphor_core): no Metal or Apple header.

#include "core/types.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/f16_names.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <span>
#include <string>

namespace phosphor {

/// Presence (directive R20), the version that keys the frame graph and the mask capacity.
///   present   rows > 0 and every pipeline of the pass is final (the caller folds `--decals`, `--tile-resolve` and
///             `--adaptive-shading` into the existence of the module)
///   version   +1 whenever present() flips and whenever the mask capacity changes; starts at 0 (the GraphKey member)
class DecalPassState {
public:
    /// Once per frame, before the graph key is built.  rows > 0 with unfinished pipelines counts a deferred frame.
    void update(u32 rows, bool pipelinesFinal) {
        const bool wasPresent = present_;
        present_ = rows > 0 && pipelinesFinal;
        if (rows > 0 && !pipelinesFinal) ++deferred_;
        if (present_ != wasPresent) ++version_;
    }
    /// The mask words of one frame slot.  A different value changes the sizes of the graph's imports.
    void setCapacity(u32 words) {
        if (words == capacityWords_) return;
        capacityWords_ = words;
        ++version_;
    }
    /// Scene load: not present; capacity and totals are kept.
    void reset() {
        if (present_) ++version_;
        present_ = false;
    }

    [[nodiscard]] bool present() const { return present_; }
    [[nodiscard]] u64  version() const { return version_; }
    [[nodiscard]] u64  deferredFramesTotal() const { return deferred_; }
    [[nodiscard]] u32  capacityWords() const { return capacityWords_; }

private:
    bool present_       = false;
    u64  version_       = 0;
    u64  deferred_      = 0;
    u32  capacityWords_ = 0;
};

/// The inputs of one frame block.  `viewProjection` is FrameConstants::viewProjection (column-major).
struct DecalFrameInputs {
    u64                  rowsAddress = 0, masksAddress = 0;
    u32                  count = 0, width = 0, height = 0;
    float                mipBias = 0.0f;
    bool                 corruptMask = false;
    bool                 historyKey = false; // F16 ticket 42: GPUDecalFrame::flags bit 1 (DECAL_FRAME_FLAG_HISTORY_KEY)
    std::array<float, 16> viewProjection{};
};

/// The frame block: both addresses, the count, the tile grid of the render size, the flags (bit 0 DECAL_FRAME_FLAG_CORRUPT_MASK, bit 1
/// DECAL_FRAME_FLAG_HISTORY_KEY of ticket 42), the size, mipScale = exp2(mipBias) and the
/// ray basis of decalRayBasis(inverse(viewProjection)) (one double inverse per frame).
[[nodiscard]] GPUDecalFrame decalFrameBlock(const DecalFrameInputs& inputs);

/// Layout of the shared readback buffer of `--debug-decals`: the mask words, the 64 rectangles, the counter words.
struct DecalReadbackLayout {
    u64 masksOffset = 0, rectsOffset = 0, counterOffset = 0, bytes = 0;
};
[[nodiscard]] DecalReadbackLayout decalReadbackLayout(u32 capacityWords);

/// What the graph declaration needs: the presence, the debug snapshot and the byte sizes of the imports.
struct DecalGraphShape {
    bool present = false, snapshot = false;
    u64  maskBytes = 0, rectBytes = 0, counterBytes = 0, readbackBytes = 0;
};
/// The written versions of the pass's resources (invalid when the pass is absent; `readback` only with a snapshot).
struct DecalGraphRefs {
    rg::BufferRef masks, rects, counters, readback;
};
/// Declares "Decal tile mask" (compute) and, with `snapshot`, "Decal mask snapshot" (blit) right after it.  Nothing is added, and no
/// resource imported, unless `shape.present`.  The counters are an output import: the pass stays live until a consumer reads the masks.
DecalGraphRefs addDecalMaskPasses(rg::RenderGraph& graph, const DecalGraphShape& shape, rg::ExecuteFn mask, rg::ExecuteFn snapshot);

/// The CPU mirror of the two kernels, statement for statement.  `rects` holds DECAL_MAX entries, `masks` decalMaskWords(width, height)
/// words (std::invalid_argument otherwise); `counter` = tiles whose stored mask is non-zero.
void decalMasksOnCpu(std::span<const GPUDecal> rows, const std::array<float, 16>& viewProjection, u32 width, u32 height, bool corruptMask,
                     std::span<DecalTileRect> rects, std::span<u32> masks, u32& counter);

/// The margin band of a rectangle (directive R23): false for an empty rectangle; otherwise true for the tiles at Chebyshev distance
/// <= 1 from the rectangle's border ring, inside or outside.
[[nodiscard]] bool decalBandContains(const DecalTileRect& rect, u32 tx, u32 ty);

struct DecalCheckInput {
    std::span<const GPUDecal> rows;
    std::array<float, 16>     viewProjection{};
    std::array<float, 3>      eye{};
    float                     nearPlane = 0.0f;
    u32                       width = 0, height = 0;
    std::span<const u32>      masks;
    u32                       counter = 0;
};

struct DecalCheckResult {
    u64 missing = 0, outsideBand = 0, band = 0, nonZeroTiles = 0;
    u32 counter = 0;
    /// missing == 0, outsideBand == 0 and the counter equals the number of non-zero masks.
    [[nodiscard]] bool pass() const;
};

/// Checks (a) superset of the exact coverage (renderer/decal_coverage.h), (b) agreement with the CPU twin outside the band,
/// (c) counter == non-zero masks.  std::invalid_argument when `masks` does not hold decalMaskWords(width, height) words.
[[nodiscard]] DecalCheckResult checkDecalMasks(const DecalCheckInput& input);

/// `DECALS check frame 3 | PASS missing 0 outside-band 0 band 5 counter 120 nonzero 120` (`| FAIL` when the check fails).
[[nodiscard]] std::string formatDecalCheck(u64 frame, const DecalCheckResult& result);
/// `DECALS check frame 3 | absent`: a check frame on which the pass was not in the graph; not counted as a check.
[[nodiscard]] std::string formatDecalAbsent(u64 frame);

} // namespace phosphor
