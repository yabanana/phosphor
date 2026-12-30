#include "core/capture_signals.h"

#include <doctest/doctest.h>

#include <string_view>

using namespace phosphor;

TEST_CASE("RF 72: every capture signal has one row, and an unknown name has none") {
    struct Row {
        u32              id;
        std::string_view name;
        bool             scalar, pyramidLevel, finalPipelines;
    };
    constexpr Row rows[] = {
        {0, "hdr", false, false, false},
        {1, "indirect-diffuse", false, false, false},
        {2, "direct", false, false, false},
        {3, "shadow", true, false, false},
        {4, "shadow-position", false, false, false},
        {5, "shadow-normal", false, false, false},
        {6, "specular", false, false, true},
        {7, "ao", true, false, true},
        {8, "indirect-diffuse-filtered", false, false, true},
        {9, "ao-filtered", true, false, true},
        {10, "specular-filtered", false, false, true},
        {11, "cloud-transmittance", false, false, true},
        {12, "reactive", true, false, true},
        {13, "opaque", false, false, true},
        {14, "opaque-pyramid", false, true, true},
        {15, "opaque-depth", true, false, true},
        {16, "guide-albedo", false, false, true},
        {17, "guide-normal", false, false, true},
        {18, "guide-material", false, false, true},
        {19, "guide-emission", false, false, true},
        {20, "resolve-normal", false, false, true},
        {21, "post-input", false, false, true},
        {22, "post-dof", false, false, true},
        {23, "post-motion-blur", false, false, true},
        {24, "post-bloom", false, false, true},
        {25, "post-coc", false, false, true},
        {26, "post-blur-vector", false, false, true},
        {27, "post-blur-tiles", false, false, true},
        {28, "post-display", false, false, true},
    };
    CHECK(std::size(rows) == CAPTURE_SIGNALS.size());
    for (const Row& row : rows) {
        CAPTURE(row.id);
        REQUIRE(row.id < CAPTURE_SIGNALS.size());
        const CaptureSignal& signal = CAPTURE_SIGNALS[row.id];
        CHECK(signal.name == row.name);
        CHECK(signal.scalar == row.scalar);
        CHECK(signal.pyramidLevel == row.pyramidLevel);
        CHECK(signal.finalPipelines == row.finalPipelines);
        CHECK(captureSignalId(row.name) == row.id);
    }
    CHECK_FALSE(captureSignalId("bogus").has_value());
}
