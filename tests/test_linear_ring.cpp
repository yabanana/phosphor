#include "core/memory/linear_ring.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <deque>
#include <random>
#include <vector>

using namespace phosphor;

TEST_CASE("linear ring: bump allocation with alignment") {
    LinearRing r(1000, 3);
    r.beginFrame();
    CHECK(r.allocate(10, 1) == 0u);
    CHECK(r.allocate(10, 256) == 256u);
    CHECK(r.allocate(1, 4) == 268u);
    r.endFrame();
    CHECK(r.stats().frameBytes == 269u);
    CHECK(r.stats().overflows == 0);
}

TEST_CASE("linear ring: frames in flight are protected until they are recycled") {
    LinearRing r(300, 2);
    r.beginFrame();
    REQUIRE(r.allocate(100, 1));
    r.endFrame();
    r.beginFrame();
    REQUIRE(r.allocate(100, 1));
    r.endFrame();
    // Frame 0 is done, frame 1 is still in flight.
    r.beginFrame();
    CHECK(r.stats().inFlightBytes == 100u);
    CHECK(r.allocate(100, 1) == 200u);
    // Next allocation would overwrite frame 1: wraps to 0 (frame 0's bytes), fits.
    CHECK(r.allocate(100, 1) == 0u);
    CHECK_FALSE(r.allocate(1, 1).has_value()); // only frame 1's bytes are left
    CHECK(r.stats().overflows == 1);
    r.endFrame();
}

TEST_CASE("linear ring: allocations never straddle the end and stay aligned") {
    LinearRing r(1000, 1);
    r.beginFrame();
    REQUIRE(r.allocate(900, 1));
    r.endFrame();
    r.beginFrame(); // single frame in flight: previous frame recycled
    // 100 bytes left at the end: a 200-byte request goes to the next lap.
    CHECK(r.allocate(200, 64) == 0u);
    CHECK(r.allocate(10, 256) == 256u);
    r.endFrame();
}

TEST_CASE("linear ring: rejects impossible requests") {
    LinearRing r(128, 2);
    r.beginFrame();
    CHECK_FALSE(r.allocate(0, 1));
    CHECK_FALSE(r.allocate(129, 1));
    CHECK_FALSE(r.allocate(8, 3));
    CHECK(r.stats().overflows == 3);
}

TEST_CASE("linear ring: bytes taken between two frames belong to the next one") {
    LinearRing r(100, 1);
    r.beginFrame();
    REQUIRE(r.allocate(40, 1) == 0u);
    r.endFrame();
    REQUIRE(r.allocate(30, 1) == 40u);
    r.beginFrame(); // recycles the 40 bytes of frame 0, not the 30 taken after it
    CHECK(r.stats().inFlightBytes == 30u);
    CHECK(r.allocate(40, 1) == 0u);
    CHECK_FALSE(r.allocate(1, 1).has_value());
    r.endFrame();
}

TEST_CASE("linear ring: randomized frames never overlap live data") {
    // Model: every allocation of the last `inFlight` frames is live, and a
    // frame holds the bytes from the end of the previous frame to its own end.
    constexpr u64 capacity = 1 << 16;
    constexpr u32 inFlight = 3;
    LinearRing r(capacity, inFlight);
    std::mt19937 rng(1234);
    struct Range { u64 begin, end; };
    struct Frame { std::vector<Range> ranges; u64 bytes = 0; };
    std::deque<Frame> frames;
    u64 cursor = 0; // physical end of the last allocation
    u64 peak = 0;
    u32 refused = 0;

    for (u64 f = 0; f < 5000; ++f) {
        r.beginFrame();
        if (frames.size() == inFlight) frames.pop_front();
        Frame current;
        u64 held = 0;
        for (const Frame& frame : frames) held += frame.bytes;
        CHECK(r.stats().inFlightBytes == held);
        const int count = static_cast<int>(rng() % 24);
        for (int i = 0; i < count; ++i) {
            const u64 size = 1 + rng() % 4000;
            const u64 align = u64{1} << (rng() % 9);
            const auto off = r.allocate(size, align);
            if (!off) {
                // Only when the free bytes cannot absorb the padding too.
                REQUIRE(capacity - held < 2 * size + align);
                ++refused;
                continue;
            }
            REQUIRE(*off % align == 0);
            REQUIRE(*off + size <= capacity);
            const Range mine{*off, *off + size};
            for (const Frame& frame : frames)
                for (const Range& other : frame.ranges) REQUIRE((mine.end <= other.begin || other.end <= mine.begin));
            for (const Range& other : current.ranges) REQUIRE((mine.end <= other.begin || other.end <= mine.begin));
            const u64 taken = (mine.end + capacity - cursor) % capacity;
            cursor = mine.end % capacity;
            current.ranges.push_back(mine);
            current.bytes += taken;
            held += taken;
            REQUIRE(r.stats().inFlightBytes == held);
            REQUIRE(r.stats().frameBytes == current.bytes);
            REQUIRE(r.stats().peakFrameBytes == std::max(peak, current.bytes)); // the open frame counts too
        }
        r.endFrame();
        peak = std::max(peak, current.bytes);
        CHECK(r.stats().peakFrameBytes == peak);
        frames.push_back(std::move(current));
    }
    CHECK(refused > 0);
    CHECK(r.stats().overflows == refused);
}

TEST_CASE("linear ring: resize resets") {
    LinearRing r(100, 2);
    r.beginFrame();
    REQUIRE(r.allocate(80, 1));
    r.endFrame();
    r.resize(1000);
    // The ends recorded before the resize must not come back as the tail of a later frame.
    r.beginFrame();
    CHECK(r.stats().inFlightBytes == 0u);
    CHECK(r.allocate(100, 1) == 0u);
    r.endFrame();
    r.beginFrame();
    CHECK(r.stats().inFlightBytes == 100u);
    CHECK(r.allocate(900, 1) == 100u);
}
