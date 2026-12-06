#pragma once

#include "platform/metal/metal_context.h"
#include "platform/metal/pipeline_cache.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace phosphor {
class MetalGraphExecutor;

// F10/F12 reference comparison readback. The source is a linear signal before
// tonemapping/upscaling/UI: radiance or dimensionless shadow visibility in R.
// GPU float4 readback preserves values
// from RGBA16Float or RGBA32Float; PFM writes only RGB, as linear float32.
// Explicit scalar captures accept R16Float/R32Float/R8Unorm (the MetalFX reactive mask) or the R channel of
// RGBA16Float/RGBA32Float storage, and replicate R to RGB.
// Scalar values retain their own units (e.g. dimensionless AO), never radiance.
class LinearCapture {
  public:
    struct Config {
        std::string path;
        std::string sequence;
        u64 frame = 0;
        u32 every = 1;
        // F15.3 (ticket 13): > 0 averages the single capture over the N frames ENDING at `frame` (CPU float64 sum, one
        // PFM of the mean at the end): the converged image of a static scene under a one-sample-per-pixel transport.
        u32 accumulate = 0;
        bool scalar = false;
        // F16 ticket 23 (--capture-linear-signal opaque-pyramid): the source is a mip chain read at mip `level` by
        // capture_linear_hdr_level; prepareFrame receives the level-0 extent and the capture is sized at the level.
        bool levelSource = false;
        u32 level = 0;
        // Optional source-control witness, evaluated only AFTER completion.
        std::function<std::string(u32)> completedMetadata;
    };
    LinearCapture(MetalContext& context, PipelineCache& pipelines, Config config);
    ~LinearCapture();
    LinearCapture(const LinearCapture&) = delete;
    LinearCapture& operator=(const LinearCapture&) = delete;

    // F16 closure (rule O7): sizes the readback buffers of the drained slots the capture will record in (renderer/capture_slot_rules.h: the
    // slots of the not-yet-written single window, the slots of the sequence's frames) for a linear source of `width` x `height` (the level
    // extent of a level source) before the first frame, so a capture never allocates inside the measured frames of a `--warmup 0` run (a
    // sequence took one buffer per slot at frames 0-2, a single capture at the frames before its window).  A slot the capture never uses
    // keeps no buffer.  No capture configured: nothing.  A later change of the extent still grows at prepareFrame.  Call with the GPU idle
    // or before the first frame.
    void reserve(u32 width, u32 height);
    // Call after the slot is reusable and consume(slot) drained its old tag.
    // Dimensions are the active linear source extent, not the output drawable.
    void prepareFrame(u32 slot, u64 index, u32 width, u32 height,const std::string& metadata={});
    void addToGraph(rg::RenderGraph& graph, rg::TextureRef linearHdr);
    void bindFrame(MetalGraphExecutor& executor);
    // Call only after frameEvent reached captured index+1, BEFORE scene reload
    // or slot reuse. Returns false with no pending tag. Early reads, a missed
    // consume, malformed input and output failures throw; none are hidden.
    bool consume(u32 slot);
    // Include in the graph key. Changes when active toggles or active extent
    // changes. The capture pass is absent on nonmatching frames.
    [[nodiscard]] u64 version() const { return version_; }
    [[nodiscard]] bool active() const { return active_; } // F16 ticket 23b: this frame captures (set by prepareFrame)

  private:
    struct Slot {
        MTL::Buffer* readback = nullptr;
        MTL4::ArgumentTable* table = nullptr;
        u64 capacityPixels = 0, index = 0;
        u32 width = 0, height = 0;
        bool pending = false, single = false, sequence = false;
        std::vector<float> rgb;
        std::string metadata;
    };
    void growSlot(Slot& slot, u64 pixels); // the readback of `slot` holds at least `pixels` RGBA32Float pixels (the slot is drained)
    MetalContext& context_;
    PipelineCache& pipelines_;
    Config config_;
    std::array<Slot, METAL_FRAMES_IN_FLIGHT> slots_{};
    pipe::PipelineHandle pipeline_ = pipe::INVALID_PIPELINE;
    rg::BufferRef readbackRef_{};
    u64 version_ = 1;
    u32 currentSlot_ = 0, currentWidth_ = 0, currentHeight_ = 0;
    MTL::GPUAddress extentAddress_ = 0;
    bool active_ = false, prepared_ = false, singleWritten_ = false;
    std::vector<double> sum_;     // accumulate > 0: running sum of the frames captured so far
    u64 accumulated_ = 0, lastAccumulated_ = 0;
};
} // namespace phosphor
