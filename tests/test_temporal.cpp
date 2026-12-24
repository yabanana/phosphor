#include "renderer/temporal_worker_layout.h"
#include "renderer/history_registry.h"
#include "renderer/subsurface_history.h"
#include "renderer/exposure.h"
#include <doctest/doctest.h>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
using namespace phosphor;
TEST_CASE("rf.58.history.resets") {
    HistoryRegistry registry;
    const HistoryRegistry::Extent extent{640, 360, 1280, 720};
    const float matrix[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    CHECK(registry.begin(0, extent, 1).reset);
    registry.write(0, matrix);
    CHECK_FALSE(registry.begin(0, extent, 1).reset);
    CHECK(registry.begin(1, extent, 1).reset);
    CHECK(registry.get(0).sample == 1);
    CHECK(registry.get(1).sample == 0);
    registry.write(0, matrix);
    CHECK(registry.begin(0, {800, 450, 1280, 720}, 1).reset);
    registry.write(0, matrix);
    CHECK(registry.begin(0, {800, 450, 1280, 720}, 1, true).reset);
    registry.write(0, matrix);
    const auto written = registry.begin(0, {800, 450, 1280, 720}, 1);
    CHECK_FALSE(written.reset);
    registry.invalidate(0, "lost");
    const auto lost = registry.begin(0, {800, 450, 1280, 720}, 1);
    CHECK(lost.reset);
    CHECK(lost.generation == written.generation + 1);
    CHECK(registry.get(0).sample == 0);
    CHECK_THROWS(registry.begin(0, {}, 1));
}
// A record keeps one witness of its history because of this: a frame that reads history has the key, the extent and the generation of the
// frame that wrote it.  Every sequence of four frames, over two views, two keys, two extents, a cut, an explicit reset and a dropped frame.
TEST_CASE("a frame that is not a reset continues the content that its view wrote last") {
    constexpr u32 Events = 8 * 2, Frames = 4;
    const float   matrix[16]{};
    const auto    extent = [](bool wide) { return HistoryRegistry::Extent{wide ? 8u : 4u, 4, 8, 4}; };
    u32           wrong = 0, read = 0;
    for (u32 sequence = 0; sequence < Events * Events * Events * Events; ++sequence) {
        HistoryRegistry                                          registry;
        std::array<std::optional<std::tuple<u64, bool, u64>>, 2> written{};
        u64                                                      key  = 1;
        bool                                                     wide = false;
        for (u32 frame = 0, events = sequence; frame < Frames; ++frame, events /= Events) {
            const u32 view = events % 2, event = events % Events / 2;
            if (event == 1 || event == 2) key ^= 3;
            if (event == 3 || event == 7) wide = !wide;
            const auto decision = registry.begin(view, extent(wide), key, event == 4, event == 5);
            const auto current  = std::tuple(key, wide, decision.generation);
            if (!decision.reset) ++read, wrong += written[view] != current;
            if (event == 2 || event == 6 || event == 7) continue; // the frame is dropped before its passes run
            registry.write(view, matrix);
            written[view] = current;
        }
    }
    CHECK(read > 1000);
    CHECK(wrong == 0);
}
TEST_CASE("rf.18.view-reads-its-own-history") {
    SubsurfaceHistories histories;
    std::array<u32, SubsurfaceHistories::Slots> writer{};
    for (u32 frame = 0; frame < 8; ++frame) {
        CAPTURE(frame);
        const u32 view = frame % 2;
        const auto h = histories.begin(view, 1280, 720, 7, true);
        CHECK(h.reset == (frame < 2));
        CHECK(h.allocate == (frame < 2));
        CHECK(h.previous != h.current);
        if (!h.reset)
            CHECK(writer[h.previous] == view);
        writer[h.current] = view;
    }
    CHECK(histories.begin(0, 1280, 720, 7, false).reset);
    CHECK_FALSE(histories.begin(1, 1280, 720, 7, true).reset);
    // one axis at a time
    for (const auto [width, height] : {std::pair{1280u, 800u}, std::pair{800u, 800u}}) {
        const auto resized = histories.begin(0, width, height, 7, true);
        CHECK(resized.reset);
        CHECK(resized.allocate);
    }
}
TEST_CASE("rf.18.light-change-resets-every-view") {
    SubsurfaceHistories histories;
    for (u32 view = 0; view < 2; ++view)
        histories.begin(view, 1280, 720, 7, true);
    for (u32 view = 0; view < 2; ++view) {
        CAPTURE(view);
        CHECK(histories.begin(view, 1280, 720, 8, true).reset);
    }
    for (u32 view = 0; view < 2; ++view)
        CHECK_FALSE(histories.begin(view, 1280, 720, 8, true).reset);
}
TEST_CASE("the subsurface history follows what defines a light, not where the engine keeps it") {
    GPULight sun{}, lamp{};
    sun.type = LIGHT_DIRECTIONAL;
    lamp.type = LIGHT_POINT;
    const auto of = [](GPULight a, GPULight b) { return subsurfaceLightsSignature(std::array{a, b}); };
    const u64 base = of(sun, lamp);
    CHECK(of(lamp, sun) != base);
    CHECK(subsurfaceLightsSignature(std::array{sun}) != base);
    const auto moved = [&](auto field) {
        GPULight s = sun, l = lamp;
        field(s);
        field(l);
        return std::pair{of(s, lamp) != base, of(sun, l) != base}; // {directional, point}
    };
    using Changes = std::pair<bool, bool>;
    for (int axis = 0; axis < 3; ++axis) {
        CAPTURE(axis);
        CHECK(moved([&](GPULight& l) { l.position[axis] = 1.0f; }) == Changes{false, true}); // a directional light follows the camera
        CHECK(moved([&](GPULight& l) { l.direction[axis] = 1.0f; }) == Changes{true, true});
        CHECK(moved([&](GPULight& l) { l.color[axis] = 1.0f; }) == Changes{true, true});
    }
    CHECK(moved([](GPULight& l) { l.type = LIGHT_SPOT; }) == Changes{true, true});
    CHECK(moved([](GPULight& l) { l.intensity = 1.0f; }) == Changes{true, true});
    CHECK(moved([](GPULight& l) { l.range = 1.0f; }) == Changes{true, true});
    CHECK(moved([](GPULight& l) { l.innerCone = 1.0f; }) == Changes{true, true});
    CHECK(moved([](GPULight& l) { l.outerCone = 1.0f; }) == Changes{true, true});
    CHECK(moved([](GPULight& l) { l.shadowMapIndex = 1u; }) == Changes{false, false});
    CHECK(moved([](GPULight& l) { l.pad = 1u; }) == Changes{false, false});
}
TEST_CASE("rf.18.a-frame-without-accumulation-drops-the-history") {
    SubsurfaceHistories histories;
    for (u32 view = 0; view < 2; ++view)
        histories.begin(view, 1280, 720, 7, true);
    histories.drop(0);
    const auto h = histories.begin(0, 1280, 720, 7, true);
    CHECK(h.reset);
    CHECK_FALSE(h.allocate);
    CHECK_FALSE(histories.begin(1, 1280, 720, 7, true).reset);
}
TEST_CASE("rf.18.material-is-part-of-acceptance") {
    CHECK(sssHistoryAccepts(3, 3, 10.0f, 10.5f, 0.1f));
    CHECK_FALSE(sssHistoryAccepts(3, 4, 10.0f, 10.0f, 0.1f));
    CHECK_FALSE(sssHistoryAccepts(3, 3, 10.0f, 12.0f, 0.1f));
    CHECK_FALSE(sssHistoryAccepts(3, 3, 12.0f, 10.0f, 0.1f));
}
TEST_CASE("Halton jitter is bounded, deterministic and independent of frame slots") {
    CHECK(temporalJitter(0)[0] == 0.0f);
    CHECK(temporalJitter(0)[1] == doctest::Approx(-1.0 / 6));
    for (u32 i = 0; i < 100; ++i) {
        const auto j = temporalJitter(i);
        CHECK(j[0] >= -0.5f);
        CHECK(j[0] < 0.5f);
        CHECK(j[1] >= -0.5f);
        CHECK(j[1] < 0.5f);
        CHECK(j == temporalJitter(i + 16));
    }
}
TEST_CASE("exposure rejects invalid luminance and adapts consistently in real time") {
    CHECK(exposureBin(0) == 0);
    CHECK(exposureBin(-1) == 0);
    CHECK(exposureBin(std::numeric_limits<float>::quiet_NaN()) == 0);
    std::array<u32, ExposureBins> h{};
    CHECK(exposureTarget(h) == 1);
    h[exposureBin(0.18f)] = 10000;
    CHECK(exposureTarget(h) == doctest::Approx(1).epsilon(0.05));
    h[255] = 1;
    CHECK(exposureTarget(h) == doctest::Approx(1).epsilon(0.05));
    float e30 = 1, e60 = 1;
    for (u32 i = 0; i < 30; ++i)
        e30 = adaptExposure(e30, 0.25f, 1.0f / 30);
    for (u32 i = 0; i < 60; ++i)
        e60 = adaptExposure(e60, 0.25f, 1.0f / 60);
    CHECK(e30 == doctest::Approx(e60).epsilon(0.00001));
    CHECK(adaptExposure(1, 2, 0) == 1);
}

TEST_CASE("raster jitter uses explicit right-down pixel displacement") {
    const float base[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float result[16];
    applyRasterJitter(result, base, 0.25f, -0.125f, 800, 600);
    const float x = (result[12] / result[15] * 0.5f + 0.5f) * 800;
    const float y = (0.5f - result[13] / result[15] * 0.5f) * 600;
    CHECK(x == doctest::Approx(400.0f + 0.25f));
    CHECK(y == doctest::Approx(300.0f - 0.125f));
}

TEST_CASE("Temporal IPC layout keeps planes and frame slots disjoint and rejects malformed requests") {
    using namespace temporal_worker;
    for (const auto size :
         {std::array<u32, 2>{641, 361}, std::array<u32, 2>{1920, 1080}, std::array<u32, 2>{8192, 8192}}) {
        const auto l = makeLayout(size[0], size[1]);
        CHECK(valid(l));
        CHECK(l.mappedBytes == Slots * l.slotBytes);
        for (u32 i = 0; i < Planes; ++i) {
            CHECK(l.rows[i] % 256 == 0);
            const auto end = l.offsets[i] + l.rows[i] * (i == Exposure ? 1 : l.height);
            CHECK(end <= (i + 1 < Planes ? l.offsets[i + 1] : l.slotBytes));
        }
        Request r;
        r.ticket = 1;
        r.inputWidth = (l.width + 1) / 2;
        r.inputHeight = (l.height + 1) / 2;
        CHECK(valid(r, l));
        r.slot = Slots;
        CHECK_FALSE(valid(r, l));
        r.slot = 0;
        r.inputWidth = l.width + 1;
        CHECK_FALSE(valid(r, l));
        r.inputWidth = l.width;
        r.jitterX = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(valid(r, l));
        r.jitterX = 0;
        r.delayMs = 2001;
        CHECK_FALSE(valid(r, l));
        r.delayMs = 0;
        r.version = Version + 1;
        CHECK_FALSE(valid(r, l));
        auto corrupt = l;
        ++corrupt.rows[0];
        CHECK_FALSE(valid(corrupt));
        corrupt = l;
        corrupt.mappedBytes = 0;
        CHECK_FALSE(valid(corrupt));
    }
    CHECK_THROWS(makeLayout(0, 1080));
    CHECK_THROWS(makeLayout(1920, 9000));
}
