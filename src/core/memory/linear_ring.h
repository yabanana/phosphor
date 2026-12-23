#pragma once

#include "core/types.h"

#include <optional>
#include <vector>

namespace phosphor {

// ---------------------------------------------------------------------------
// LinearRing -- per-frame linear suballocation in a ring of `capacity` bytes
// shared by `framesInFlight` frames.
//
// Each frame bump-allocates after the previous frame's data; nothing is freed
// individually.  When a frame begins, the one `framesInFlight` frames before it
// has finished on the GPU -- the caller guarantees this, as
// MetalContext::beginFrame() does -- so its bytes become reusable.
// Allocations never straddle the end of the ring.  Offsets only; the owner
// maps them onto a buffer.
// ---------------------------------------------------------------------------

class LinearRing {
public:
    struct Stats {
        u64 capacity       = 0;
        u64 inFlightBytes  = 0; // bytes held by frames not yet recycled
        u64 frameBytes     = 0; // bytes allocated by the current frame
        u64 peakFrameBytes = 0;
        u32 overflows      = 0; // allocations that did not fit
    };

    /// `framesInFlight` is at least 1.
    LinearRing(u64 capacity, u32 framesInFlight);

    /// Start the next frame: recycles the bytes of the frame
    /// `framesInFlight` frames before it.  Close it with endFrame() before
    /// starting another one.
    void beginFrame();

    /// Offset of `size` bytes aligned to `alignment` (a power of two), or
    /// nullopt if the ring cannot hold it without overwriting frames in flight.
    [[nodiscard]] std::optional<u64> allocate(u64 size, u64 alignment);

    /// Close the current frame; its bytes stay reserved until recycled.
    /// Bytes allocated before the next beginFrame() belong to that next frame.
    void endFrame();

    /// Drop everything (only when no frame is in flight on the GPU).
    void reset();

    /// Change the capacity; implies reset() (only with the GPU idle).
    void resize(u64 capacity);

    [[nodiscard]] u64   capacity() const { return capacity_; }
    [[nodiscard]] Stats stats() const;

private:
    u64 capacity_ = 0;
    // Monotonic byte positions: physical offset = position % capacity.
    u64 head_ = 0;
    // Head at endFrame(), newest first: [0] is the current frame, back() the last one known to be finished.
    std::vector<u64> ends_;
    u64 peakFrameBytes_ = 0;
    u32 overflows_ = 0;
};

} // namespace phosphor
