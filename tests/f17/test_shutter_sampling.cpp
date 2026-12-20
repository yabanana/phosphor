#include <doctest/doctest.h>

#include "renderer/post/shutter_sampling.h"

using namespace phosphor;

TEST_CASE("F17 31: offsets are symmetric about the frame time") {
    const u32 counts[] = {1u, 4u, 5u, 64u};
    const float shutters[] = {0.5f, 1.0f};
    for (u32 count : counts) {
        for (float s : shutters) {
            for (u32 index = 0; index < count; ++index) {
                CHECK(shutterSampleOffset(index, count, s) == -shutterSampleOffset(count - 1u - index, count, s));
            }
        }
    }
    CHECK(shutterSampleOffset(2, 5, 0.5f) == 0.0f);
}

TEST_CASE("F17 31: the strata span the shutter interval") {
    CHECK(shutterSampleOffset(0, 4, 0.5f) == -0.1875f);
    CHECK(shutterSampleOffset(1, 4, 0.5f) == -0.0625f);
    CHECK(shutterSampleOffset(2, 4, 0.5f) == 0.0625f);
    CHECK(shutterSampleOffset(3, 4, 0.5f) == 0.1875f);
    const u32 counts[] = {4u, 64u};
    for (u32 count : counts) {
        CHECK(shutterSampleOffset(0, count, 0.5f) - shutterStratumWidth(count, 0.5f) / 2 == -0.25f);
        CHECK(shutterSampleOffset(count - 1u, count, 0.5f) + shutterStratumWidth(count, 0.5f) / 2 == 0.25f);
    }
}

TEST_CASE("F17 31: offsets increase by one stratum") {
    for (u32 index = 0; index < 63u; ++index) {
        CHECK(shutterSampleOffset(index + 1u, 64, 0.5f) - shutterSampleOffset(index, 64, 0.5f) == 0.0078125f);
    }
}

TEST_CASE("F17 31: degenerate counts") {
    CHECK(shutterSampleOffset(0, 1, 0.5f) == 0.0f);
    CHECK(shutterSampleOffset(0, 0, 0.5f) == 0.0f);
    CHECK(shutterStratumWidth(0, 0.5f) == 0.0f);
}
