#include "renderer/pending_views.h"

#include <doctest/doctest.h>

#include <array>

using namespace phosphor;

TEST_CASE("rf.32.second_view: one view takes the cut once and leaves it to the others") {
    PendingViews cut;
    cut.raise();
    CHECK(cut.take(0));
    CHECK_FALSE(cut.take(0));
    CHECK(cut.take(1));
}

TEST_CASE("pending views: each view shows a cut on its first delivered frame after it, and only there") {
    constexpr int Iterations = 6;
    for (u32 views = 1; views <= 4; ++views) {
        // Two bits per iteration: the script cuts; the frame is delivered.
        for (u32 sequence = 0; sequence < 1u << 2 * Iterations; ++sequence) {
            CAPTURE(views);
            CAPTURE(sequence);
            PendingViews cut;
            std::array<int, 4> shownAt{-1, -1, -1, -1};
            int cutAt = -1;
            u32 delivered = 0;
            for (int i = 0; i < Iterations; ++i) {
                if ((sequence >> 2 * i & 1u) != 0u) {
                    cut.raise();
                    cutAt = i;
                }
                if ((sequence >> 2 * i & 2u) == 0u)
                    continue;
                const u32 view = delivered++ % views;
                REQUIRE(cut.take(view) == (cutAt > shownAt[view]));
                shownAt[view] = i;
            }
        }
    }
}
