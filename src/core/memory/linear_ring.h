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

    LinearRing(u64 capacity, u32 framesInFlight);

    /// Start the next frame: recycles the bytes of the frame
    /// `framesInFlight` frames before it.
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
    /// Position where the frame `back` frames before the current one ended.
    [[nodiscard]] u64 endOf(size_t back) const { return ends_[(current_ + ends_.size() - back) % ends_.size()]; }
    /// First byte still reserved: the end of the last frame known to be finished.
    [[nodiscard]] u64 tail() const { return endOf(ends_.size() - 1); }

    u64 capacity_ = 0;
    // Monotonic byte positions: physical offset = position % capacity.
    u64 head_ = 0;
    std::vector<u64> ends_; // head at endFrame() of the current frame and of the framesInFlight before it
    size_t current_ = 0;    // index of the current frame in ends_
    u64 peakFrameBytes_ = 0;
    u32 overflows_ = 0;
};

} // namespace phosphor
