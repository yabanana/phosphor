#include "renderer/lighting_buffers.h"

#include <doctest/doctest.h>

#include <vector>

using namespace phosphor;

namespace {

constexpr u32 kFrameSlots = 3; // METAL_FRAMES_IN_FLIGHT

// Full-size buffers of one kind over the whole engine with `views` drawn views.
u32 total(const LightingBufferPlan& plan, u32 LightingBufferPlan::Counts::* kind, u32 views) {
    return kFrameSlots * (plan.slot.*kind) + views * (plan.view.*kind);
}

constexpr auto kDi      = &LightingBufferPlan::Counts::diReservoirs;
constexpr auto kSurface = &LightingBufferPlan::Counts::diSurfaces;
constexpr auto kGi      = &LightingBufferPlan::Counts::giReservoirs;

} // namespace

TEST_CASE("rf.95.plan_per_mode") {
    using Direct = DirectLightingMode;
    const auto restir = lightingBufferPlan(Direct::ReSTIR, GiMode::Off);
    CHECK(total(restir, kDi, 1) == 8); // 6 slot + 2 view
    CHECK(total(restir, kSurface, 1) == 2);
    for (const Direct mode : {Direct::Legacy, Direct::Clustered, Direct::BruteForce}) {
        CAPTURE(static_cast<int>(mode));
        const auto plan = lightingBufferPlan(mode, GiMode::Off);
        CHECK(total(plan, kDi, 1) == 0);
        CHECK(total(plan, kSurface, 1) == 3); // one per slot
        CHECK(plan.view.diSurfaces == 0);
    }
    CHECK(total(lightingBufferPlan(Direct::ReSTIR, GiMode::ReSTIR), kGi, 1) == 8);
    const auto cache = lightingBufferPlan(Direct::ReSTIR, GiMode::Cache);
    CHECK(total(cache, kGi, 1) == 3);
    CHECK(cache.view.giReservoirs == 0);
    CHECK(total(lightingBufferPlan(Direct::ReSTIR, GiMode::DDGI), kGi, 1) == 0);
    CHECK(total(lightingBufferPlan(Direct::ReSTIR, GiMode::Off), kGi, 1) == 0);
}

TEST_CASE("rf.95.unused_view_owns_nothing") {
    HistoryRegistry    history;
    ViewHistories<int> views;
    int                made = 0;
    const auto         make = [&] { return made++; };
    const float        matrix[16]{};
    for (u64 frame = 1; frame <= 3; ++frame) {
        views.prepare(history, 0, make);
        history.begin(0, {8, 8, 8, 8}, 0);
        history.write(0, frame, matrix);
    }
    CHECK(made == 2); // one previous/next pair
    for (u32 view = 1; view < HistoryRegistry::MaxViews; ++view) CHECK_THROWS((void)views.at(view));
    int released = 0;
    views.release([&](int) { ++released; });
    CHECK(released == 2);
    CHECK_THROWS((void)views.at(0));
}

// Every sequence of six frames over two views: whenever a frame may reuse history, `previous` holds the last write
// of that view.
TEST_CASE("rf.95.previous_is_the_last_write") {
    enum Kind : u32 { Write, Skip, Resize, Grow, Kinds };
    constexpr u32 kViews = 2, kFrames = 6, kActions = kViews * Kinds;
    u32           sequences = 1;
    for (u32 i = 0; i < kFrames; ++i) sequences *= kActions;
    const float matrix[16]{};
    u64         reused = 0, stale = 0;
    for (u32 sequence = 0; sequence < sequences; ++sequence) {
        HistoryRegistry                history;
        ViewHistories<u32>             views;
        std::vector<u32>               contents; // frame written in each buffer ever made
        std::array<u32, kViews>        lastWrite{}, width{8, 8};
        const auto                     make = [&] {
            contents.push_back(0);
            return u32(contents.size() - 1);
        };
        for (u32 frame = 1, code = sequence; frame <= kFrames; ++frame, code /= kActions) {
            const u32  view = code % kViews;
            const Kind kind = Kind(code % kActions / kViews);
            if (kind == Grow) views.release([](u32) {});
            // A frame without lighting writes no history and drops it for every view.
            if (kind == Skip)
                for (u32 v = 0; v < kViews; ++v) history.invalidate(v, "skip");
            if (kind == Resize) width[view] ^= 1;
            views.prepare(history, view, make);
            const auto pair = views.at(view);
            if (!history.begin(view, {width[view], 8, 8, 8}, 0).reset) {
                ++reused;
                stale += contents[pair.previous] != lastWrite[view];
            }
            if (kind == Skip) continue;
            contents[pair.next] = lastWrite[view] = frame;
            history.write(view, frame, matrix);
        }
    }
    CHECK(reused > 0);
    CHECK(stale == 0);
}
