#include "core/memory/linear_ring.h"

#include <algorithm>

namespace phosphor {

LinearRing::LinearRing(u64 capacity, u32 framesInFlight)
    : capacity_(capacity), ends_(size_t{framesInFlight} + 1, 0) {}

void LinearRing::reset() {
    head_ = 0;
    std::fill(ends_.begin(), ends_.end(), 0);
}

void LinearRing::resize(u64 capacity) {
    capacity_ = capacity;
    reset();
}

void LinearRing::beginFrame() {
    std::shift_right(ends_.begin(), ends_.end(), 1);
}

std::optional<u64> LinearRing::allocate(u64 size, u64 alignment) {
    if (size == 0 || size > capacity_ || alignment == 0 || (alignment & (alignment - 1)) != 0) {
        ++overflows_;
        return std::nullopt;
    }
    // Align the physical offset (the capacity need not be a multiple of the
    // alignment), and never straddle the end of the ring: skip to the next
    // lap, whose offset 0 satisfies any alignment.
    u64 lapStart = head_ - head_ % capacity_;
    u64 offset = (head_ - lapStart + alignment - 1) & ~(alignment - 1);
    if (offset + size > capacity_) {
        lapStart += capacity_;
        offset = 0;
    }
    const u64 pos = lapStart + offset;
    if (pos + size - ends_.back() > capacity_) {
        ++overflows_;
        return std::nullopt;
    }
    head_ = pos + size;
    return offset;
}

void LinearRing::endFrame() {
    ends_[0] = head_;
    peakFrameBytes_ = std::max(peakFrameBytes_, head_ - ends_[1]);
}

LinearRing::Stats LinearRing::stats() const {
    Stats s;
    s.capacity       = capacity_;
    s.inFlightBytes  = head_ - ends_.back();
    s.frameBytes     = head_ - ends_[1];
    s.peakFrameBytes = std::max(peakFrameBytes_, s.frameBytes);
    s.overflows      = overflows_;
    return s;
}

} // namespace phosphor
