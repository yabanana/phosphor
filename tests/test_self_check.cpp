#include "diagnostics/self_check.h"

#include <doctest/doctest.h>

using phosphor::selfCheckMissingLine;

TEST_CASE("RF 42: a requested self-check that performed nothing is a FAIL line") {
    CHECK(selfCheckMissingLine("gpu-scene", true, 0) == "SELF-CHECK gpu-scene | performed 0 | FAIL");
}

TEST_CASE("RF 42: a self-check that ran, or was not requested, adds no line") {
    CHECK(selfCheckMissingLine("gpu-scene", true, 3).empty());
    CHECK(selfCheckMissingLine("gpu-scene", false, 0).empty());
    CHECK(selfCheckMissingLine("gpu-scene", false, 3).empty());
}
