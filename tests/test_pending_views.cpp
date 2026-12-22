#include "renderer/pending_views.h"

#include <doctest/doctest.h>

#include <array>

using namespace phosphor;

TEST_CASE("rf.32.dropped_iteration: reading a cut does not consume it") {
    PendingViews cut;
    cut.raise(1);
    CHECK(cut.pending(0)); // this iteration delivers no frame
    CHECK(cut.pending(0));
}

TEST_CASE("rf.32.second_view: delivering one view leaves the cut pending for the others") {
    PendingViews cut;
    cut.raise(2);
    cut.delivered(0);
    CHECK_FALSE(cut.pending(0));
    CHECK(cut.pending(1));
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
                    cut.raise(views);
                    cutAt = i;
                }
                if ((sequence >> 2 * i & 2u) == 0u)
                    continue;
                const u32 view = delivered++ % views;
                REQUIRE(cut.pending(view) == (cutAt > shownAt[view]));
                cut.delivered(view);
                shownAt[view] = i;
            }
        }
    }
}
