#include "renderer/view_history.h"

#include <doctest/doctest.h>
#include <cmath>
#include <string_view>

using namespace phosphor;

namespace {
using Cut = ViewHistory::Cut;
constexpr ViewHistory::Frame frame{{640, 360, 1280, 720}, 1, 0.125f, false, true};
constexpr float projection[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
} // namespace

TEST_CASE("rf.74a.cut") {
    ViewHistory views;
    const ViewHistory::Camera origin{.time = 1};
    const auto first = views.begin(0, origin, frame);
    CHECK(first.cut == Cut::None);
    CHECK(first.reset);
    CHECK(first.dt == frame.dt);
    views.publish(0, origin, projection);

    SUBCASE("distance is strict") {
        ViewHistory::Camera camera{.position = {4, 0, 0}};
        CHECK(views.begin(0, camera, frame).cut == Cut::None);
        camera.position.x = std::nextafter(4.0f, 5.0f);
        CHECK(views.begin(0, camera, frame).cut == Cut::Motion);
    }
    SUBCASE("angle is strict") {
        const auto turn = [](float cosine) {
            return ViewHistory::Camera{.front = {std::sqrt(1.0f - cosine * cosine), 0, -cosine}};
        };
        CHECK(views.begin(0, turn(0.9063f), frame).cut == Cut::None);
        CHECK(views.begin(0, turn(std::nextafter(0.9063f, 0.0f)), frame).cut == Cut::Motion);
    }
    SUBCASE("cuts are classified before a simultaneous resize") {
        auto resized = frame;
        resized.extent.inputWidth++;
        const auto result = views.begin(0, {.position = {5, 0, 0}}, resized);
        CHECK(result.cut == Cut::Motion);
        CHECK(result.reset);
        CHECK(std::string_view(views.get(0).resetReason) == "camera cut");
    }
}

TEST_CASE("rf.74a.lost") {
    ViewHistory views;
    const ViewHistory::Camera a{.time = 3};
    const ViewHistory::Camera b{.position = {20, 0, 0}, .time = 4};
    CHECK(views.begin(0, a, frame).reset);
    views.publish(0, a, projection);
    CHECK(views.begin(1, b, frame).cut == Cut::None);
    float other[16] = {7};
    views.publish(1, b, other);

    // Preparation without submission must not move the camera used for the next comparison.
    CHECK_FALSE(views.begin(0, {.position = {3, 0, 0}, .time = 5}, frame).reset);
    const auto resumed = views.begin(0, {.position = {-3, 0, 0}, .time = 6}, frame);
    CHECK(resumed.cut == Cut::None);
    CHECK(resumed.dt == 3.0f);
    CHECK(views.get(0).previousViewProjection[0] == 1.0f);
    CHECK(views.get(1).previousViewProjection[0] == 7.0f);
    CHECK_FALSE(views.begin(1, b, frame).reset);

    views.requestCut(); // No drawable. No begin until the next acquisition.
    CHECK(views.begin(0, b, frame).cut == Cut::Explicit);
    views.publish(0, b, projection);
    CHECK(views.begin(0, b, frame).cut == Cut::None);
    CHECK(views.begin(1, b, frame).cut == Cut::Explicit);
}

TEST_CASE("view history: invalidation, zero time and scene changes") {
    ViewHistory views;
    CHECK(views.begin(0, {}, frame).reset);
    views.publish(0, {}, projection);
    const ViewHistory::Camera later{.time = 2};
    CHECK(views.begin(0, later, frame).dt == frame.dt);
    views.invalidate(0, "pose buffer");
    const auto generation = views.get(0).generation;
    views.invalidate(0, "second reset");
    CHECK(views.get(0).generation == generation);
    CHECK(std::string_view(views.get(0).resetReason) == "pose buffer");
    CHECK(views.begin(0, {.position = {9, 0, 0}}, frame).cut == Cut::None);
    views.publish(0, later, projection);
    views.requestCut();
    views.switchScene();
    CHECK_FALSE(views.get(0).valid);
    CHECK(views.get(0).generation == generation + 1);
    CHECK(std::string_view(views.get(0).resetReason) == "bench switch");
    const auto next = views.begin(0, {.time = 10}, frame);
    CHECK(next.cut == Cut::None);
    CHECK(next.dt == frame.dt);
}

TEST_CASE("view history: the forward path reports a cut without starting Hi-Z") {
    ViewHistory views;
    auto forward = frame;
    forward.trackHiZ = false;
    views.requestCut();
    const auto result = views.begin(0, {}, forward);
    CHECK(result.cut == Cut::Explicit);
    CHECK_FALSE(result.reset);
    CHECK(views.get(0).generation == 0);
    CHECK(views.begin(0, {}, forward).cut == Cut::None);
}

TEST_CASE("view history: an explicit reset preserves the camera interval and leaves other views alone") {
    ViewHistory views;
    for (u32 view : {0u, 1u}) {
        const ViewHistory::Camera camera{.time = 1.0 + view};
        CHECK(views.begin(view, camera, frame).reset);
        views.publish(view, camera, projection);
    }
    auto reset = frame;
    reset.reset = true;
    const auto decision = views.begin(0, {.time = 4}, reset);
    CHECK(decision.cut == Cut::None);
    CHECK(decision.reset);
    CHECK(decision.dt == 3.0f);
    CHECK(std::string_view(views.get(0).resetReason) == "explicit reset");
    CHECK_FALSE(views.begin(1, {.time = 5}, frame).reset);
}
