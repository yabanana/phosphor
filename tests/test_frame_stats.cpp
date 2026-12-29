#include "diagnostics/frame_stats.h"

#include <doctest/doctest.h>

using namespace phosphor;

TEST_CASE("the frame rate is the mean of the last 60 frames, or of the ones there are") {
    FrameStats stats;
    CHECK(stats.meanFPS() == 0.0f);
    CHECK(stats.lastFrameMs() == 0.0f);
    CHECK(stats.getSampleCount() == 0);
    stats.update(10.0f, 4.0f);
    stats.update(30.0f, 5.0f);
    CHECK(stats.meanFPS() == doctest::Approx(50.0f)); // two frames in 40 ms, not the mean of 100 and 33
    CHECK(stats.lastFrameMs() == 30.0f);
    for (int i = 0; i < 59; ++i) stats.update(20.0f, 0.0f);
    CHECK(stats.meanFPS() == doctest::Approx(1000.0f * 60 / (30 + 59 * 20)));
    stats.update(20.0f, 0.0f);
    CHECK(stats.meanFPS() == doctest::Approx(50.0f)); // the slow frame has left the window
}

TEST_CASE("the frame history keeps the last frames in a ring") {
    FrameStats stats;
    for (u32 i = 0; i < FrameStats::HISTORY_SIZE + 2; ++i) stats.update(static_cast<float>(i), static_cast<float>(i) * 0.5f);
    CHECK(stats.getSampleCount() == FrameStats::HISTORY_SIZE);
    CHECK(stats.frameHistory()[1] == static_cast<float>(FrameStats::HISTORY_SIZE + 1));
    CHECK(stats.frameHistory()[2] == 2.0f);
    CHECK(stats.getGpuHistory()[1] == static_cast<float>(FrameStats::HISTORY_SIZE + 1) * 0.5f);
    CHECK(stats.lastFrameMs() == static_cast<float>(FrameStats::HISTORY_SIZE + 1));
}

TEST_CASE("frames that took no measurable time give no frame rate") {
    FrameStats stats;
    stats.update(0.0f, 0.0f);
    CHECK(stats.meanFPS() == 0.0f);
}
