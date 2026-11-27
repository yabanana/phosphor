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
    /// F16 ticket 41: the "Decal rows" pass is present (callers pass present() && an attached row); +1 on every flip.
    void setRowsPresent(bool on) {
        if (on == rowsPresent_) return;
        rowsPresent_ = on;
        ++version_;
    }
    /// Scene load: not present; capacity and totals are kept.
    void reset() {
        if (present_) ++version_;
        present_ = false;
        rowsPresent_ = false;
    }

    [[nodiscard]] bool present() const { return present_; }
    [[nodiscard]] bool rowsPresent() const { return rowsPresent_; }
    [[nodiscard]] u64  version() const { return version_; }
    [[nodiscard]] u64  deferredFramesTotal() const { return deferred_; }
    [[nodiscard]] u32  capacityWords() const { return capacityWords_; }

private:
    bool present_       = false;
    bool rowsPresent_   = false; // F16 ticket 41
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
    bool                 slotTest = false;   // F16 ticket 41: GPUDecalFrame::flags bit 2 (DECAL_FRAME_FLAG_SLOT_TEST)
    std::array<float, 16> viewProjection{};
};

/// The frame block: both addresses, the count, the tile grid of the render size, the flags (bit 0 DECAL_FRAME_FLAG_CORRUPT_MASK, bit 1
/// DECAL_FRAME_FLAG_HISTORY_KEY of ticket 42, bit 2 DECAL_FRAME_FLAG_SLOT_TEST of ticket 41), the size, mipScale = exp2(mipBias) and the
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
    /// F16 ticket 41: `rows` adds the compute pass "Decal rows" before the mask pass (it reads `sceneData`, the version "Scene transforms"
    /// wrote, and writes "Decal rows (resolved)" of `resolvedBytes`); with `snapshot` the snapshot also copies the resolved rows into
    /// "Decal rows readback" of `rowsReadbackBytes`.
    bool          rows = false;
    u64           resolvedBytes = 0, rowsReadbackBytes = 0;
    rg::BufferRef sceneData{}; // F16 ticket 41
};
/// The written versions of the pass's resources (invalid when the pass is absent; `readback` only with a snapshot).
struct DecalGraphRefs {
    rg::BufferRef masks, rects, counters, readback;
    rg::BufferRef resolved, rowsReadback; // F16 ticket 41
};
/// Declares "Decal tile mask" (compute) and, with `snapshot`, "Decal mask snapshot" (blit) right after it.  Nothing is added, and no
/// resource imported, unless `shape.present`.  The counters are an output import: the pass stays live until a consumer reads the masks.
/// With `shape.rows` (ticket 41) the compute pass "Decal rows" comes first.
DecalGraphRefs addDecalMaskPasses(rg::RenderGraph& graph, const DecalGraphShape& shape, rg::ExecuteFn mask, rg::ExecuteFn snapshot,
                                  rg::ExecuteFn rows = {});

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

/// F16 ticket 41: the CPU twin of decal_rows_resolve: out[i] = decalResolveRow(rows[i], instance) for every attached row, where `instance` is
/// instances[slot] with its modelMatrix replaced by worlds[16 slot .. 16 slot + 15] (referenceWorlds of the frame); every other row is copied.
/// std::invalid_argument when out.size() != rows.size(), std::logic_error for an attached slot outside `instances` or `worlds`.  Returns the
/// rejected rows.
u32 decalResolveRowsOnCpu(std::span<const GPUDecal> rows, std::span<const GPUInstance> instances, std::span<const float> worlds,
                          std::span<GPUDecal> out);
struct DecalRowsCheck {
    u64 attached = 0, mismatched = 0;
    u32 rejected = 0, counter = 0;
    /// mismatched == 0 and the GPU counter equals the twin's rejected rows.
    [[nodiscard]] bool pass() const { return mismatched == 0 && counter == rejected; }
};
/// F16 ticket 41: `resolved` (the readback of "Decal rows (resolved)") against the twin of `uploaded`: a twin row that is attached and not
/// rejected matches when its 12 matrix words are within 1e-5 x max(1, |twin|) of the twin's and its other 80 bytes are equal; every other
/// row matches when its 128 bytes are equal.  `counter` = the word DECAL_COUNTER_ROWS_REJECTED.  std::invalid_argument when the spans differ in size.
[[nodiscard]] DecalRowsCheck checkDecalRows(std::span<const GPUDecal> uploaded, std::span<const GPUDecal> resolved,
                                            std::span<const GPUInstance> instances, std::span<const float> worlds, u32 counter);
/// `DECALS rows frame 3 | PASS attached 1 mismatched 0 rejected 0 counter 0` (`| FAIL` when the check fails).
[[nodiscard]] std::string formatDecalRowsCheck(u64 frame, const DecalRowsCheck& result);

} // namespace phosphor
