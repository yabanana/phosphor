#include "diagnostics/self_check.h"

#include <doctest/doctest.h>

#include <vector>

using phosphor::isCheckFrame;
using phosphor::selfCheckMissingLine;
using phosphor::u64;

TEST_CASE("a check every N frames runs at the end of each N, and never for N = 0") {
    std::vector<u64> frames;
    for (u64 f = 0; f < 8; ++f)
        if (isCheckFrame(f, 4)) frames.push_back(f);
    CHECK(frames == std::vector<u64>{3, 7});
    for (u64 f = 0; f < 1000; ++f) CHECK_FALSE(isCheckFrame(f, 0));
    for (u64 f = 0; f < 10; ++f) CHECK(isCheckFrame(f, 1));
    for (u64 f = 0; f < 384; ++f) CHECK_FALSE(isCheckFrame(f, 1000));
    CHECK(isCheckFrame(999, 1000));
}

TEST_CASE("RF 42: a requested self-check that performed nothing is a FAIL line") {
    CHECK(selfCheckMissingLine("gpu-scene", true, 0) == "SELF-CHECK gpu-scene | performed 0 | FAIL");
}

TEST_CASE("RF 42: a self-check that ran, or was not requested, adds no line") {
    CHECK(selfCheckMissingLine("gpu-scene", true, 3).empty());
    CHECK(selfCheckMissingLine("gpu-scene", false, 0).empty());
    CHECK(selfCheckMissingLine("gpu-scene", false, 3).empty());
}
