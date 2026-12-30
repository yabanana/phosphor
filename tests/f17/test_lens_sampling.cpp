#include <doctest/doctest.h>

#include "renderer/post/lens_sampling.h"
#include "renderer/post/post_settings.h"

#include <cmath>

using namespace phosphor;

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr double kSampleTol = 2e-6, kPixelTol = 5e-3, kMatTol = 1e-6;
constexpr double kShiftRadiusPx = 12.693859122611588; // radius at 6 m, from the fixture command of ticket 21

struct Fixture {
    float fovY = 20.0f * kPi / 180.0f;
    float f = lensFocalLength(20.0f * kPi / 180.0f, 0.024f);
    float rho = 0.0f;
    float proj[16] = {};
    Fixture() {
        rho = lensEffectiveApertureRadius(f, 1.4f, 3.0f);
        const float g = 1.0f / std::tan(fovY / 2.0f), aspect = 1920.0f / 1080.0f, nearPlane = 0.05f;
        proj[0] = g / aspect;
        proj[5] = g;
        proj[11] = -1.0f;
        proj[14] = nearPlane;
    }
};

void identity(float m[16]) {
    for (int i = 0; i < 16; ++i)
        m[i] = (i % 5 == 0) ? 1.0f : 0.0f;
}

// Pixel of world point w (w component 1) through proj * view; x right, y down.
post_f2 pixel(const float proj[16], const float view[16], const float w[3]) {
    float v[4], c[4];
    for (int r = 0; r < 4; ++r)
        v[r] = view[0 * 4 + r] * w[0] + view[1 * 4 + r] * w[1] + view[2 * 4 + r] * w[2] + view[3 * 4 + r];
    for (int r = 0; r < 4; ++r) {
        c[r] = 0.0f;
        for (int k = 0; k < 4; ++k)
            c[r] += proj[k * 4 + r] * v[k];
    }
    return post_f2{(c[0] / c[3] * 0.5f + 0.5f) * 1920.0f, (0.5f - c[1] / c[3] * 0.5f) * 1080.0f};
}

void lensMatrixFor(const Fixture &fx, u32 i, const float view[16], float out[16]) {
    const post_f2 p = lensApertureSample(i, 64, 0, 0.0f);
    lensViewMatrix(out, view, lensOriginOffset(p, fx.rho), 3.0f);
}

const double kCircle[4][2] = {{0.088388, 0.000000}, {-0.112886, -0.103413}, {-0.157781, 0.303797}, {0.916976, -0.389028}};
const u32 kIdx[4] = {0, 1, 7, 63};
} // namespace

TEST_CASE("F17 21: circular aperture samples match the literals") {
    for (int k = 0; k < 4; ++k) {
        const post_f2 p = lensApertureSample(kIdx[k], 64, 0, 0.0f);
        CHECK(std::fabs(double(p.x) - kCircle[k][0]) <= kSampleTol);
        CHECK(std::fabs(double(p.y) - kCircle[k][1]) <= kSampleTol);
    }
}

TEST_CASE("F17 21: the circle is filled uniformly in area") {
    int inner = 0;
    for (u32 i = 0; i < 64; ++i) {
        const post_f2 p = lensApertureSample(i, 64, 0, 0.0f);
        if (std::sqrt(double(p.x) * p.x + double(p.y) * p.y) < 0.5)
            ++inner;
    }
    CHECK(inner == 16);
}

TEST_CASE("F17 21: hexagon samples match the literals and stay inside the polygon") {
    const double lit[4][2] = {{0.088388, 0.000000}, {-0.098883, -0.093895}, {-0.156590, 0.296464}, {0.805260, -0.330521}};
    for (int k = 0; k < 4; ++k) {
        const post_f2 p = lensApertureSample(kIdx[k], 64, 6, 0.0f);
        CHECK(std::fabs(double(p.x) - lit[k][0]) <= kSampleTol);
        CHECK(std::fabs(double(p.y) - lit[k][1]) <= kSampleTol);
    }
    const double bound = std::cos(3.14159265358979323846 / 6.0) + 1e-5;
    for (u32 i = 0; i < 256; ++i) {
        const post_f2 p = lensApertureSample(i, 256, 6, 0.0f);
        for (int k = 0; k < 6; ++k) {
            const double a = 3.14159265358979323846 / 6.0 + k * 3.14159265358979323846 / 3.0;
            CHECK(double(p.x) * std::cos(a) + double(p.y) * std::sin(a) <= bound);
        }
    }
}

TEST_CASE("F17 21: the focus plane does not move") {
    const Fixture fx;
    float view[16], out[16];
    identity(view);
    lensMatrixFor(fx, 63, view, out);
    CHECK(std::fabs(double(out[12]) - -0.022804880316426513) <= kMatTol);
    CHECK(std::fabs(double(out[13]) - -0.00967500073921939) <= kMatTol);
    CHECK(std::fabs(double(out[8]) - -0.007601626772142171) <= kMatTol);
    const float w[3] = {0.4f, -0.3f, -3.0f};
    const post_f2 base = pixel(fx.proj, view, w);
    for (u32 i = 0; i < 64; ++i) {
        lensMatrixFor(fx, i, view, out);
        const post_f2 q = pixel(fx.proj, out, w);
        CHECK(std::fabs(double(q.x - base.x)) <= kPixelTol);
        CHECK(std::fabs(double(q.y - base.y)) <= kPixelTol);
    }
}

TEST_CASE("F17 21: a point at 6 m shifts by half the circle of confusion times the sample") {
    const Fixture fx;
    float view[16], out[16];
    identity(view);
    const float w[3] = {0.5f, 0.2f, -6.0f};
    const post_f2 base = pixel(fx.proj, view, w);
    for (int k = 0; k < 4; ++k) {
        lensMatrixFor(fx, kIdx[k], view, out);
        const post_f2 q = pixel(fx.proj, out, w);
        CHECK(std::fabs(double(q.x - base.x) - kShiftRadiusPx * kCircle[k][0]) <= kPixelTol);
        CHECK(std::fabs(double(q.y - base.y) - kShiftRadiusPx * kCircle[k][1]) <= kPixelTol);
    }
}

TEST_CASE("F17 21: sample 7 moves a point at 6 m down on the image") {
    const Fixture fx;
    float view[16], out[16];
    identity(view);
    const float w[3] = {0.5f, 0.2f, -6.0f};
    const post_f2 base = pixel(fx.proj, view, w);
    lensMatrixFor(fx, 7, view, out);
    const post_f2 q = pixel(fx.proj, out, w);
    CHECK(std::fabs(double(q.y - base.y) - 3.856) <= kPixelTol);
}

TEST_CASE("F17 21: a rotated and translated view is read by columns") {
    const Fixture fx;
    float view[16] = {};
    view[2] = 1.0f;
    view[5] = 1.0f;
    view[8] = -1.0f;
    view[15] = 1.0f;
    view[12] = 0.3f;
    view[13] = -0.1f;
    view[14] = 0.25f;
    float out[16];
    lensMatrixFor(fx, 63, view, out);
    CHECK(std::fabs(double(out[0]) - -0.007602) <= kMatTol);
    CHECK(std::fabs(double(out[1]) - -0.003225) <= kMatTol);
    CHECK(std::fabs(double(out[8]) - -1.0) <= kMatTol);
    CHECK(std::fabs(double(out[12]) - 0.275295) <= kMatTol);
    CHECK(std::fabs(double(out[13]) - -0.110481) <= kMatTol);
    const float w[3] = {-6.25f, 0.3f, -0.2f};
    const post_f2 base = pixel(fx.proj, view, w);
    CHECK(std::fabs(double(base.x) - 1215.207682) <= kPixelTol);
    CHECK(std::fabs(double(base.y) - 437.916927) <= kPixelTol);
    const int ks[2] = {2, 3};
    for (int k : ks) {
        lensMatrixFor(fx, kIdx[k], view, out);
        const post_f2 q = pixel(fx.proj, out, w);
        CHECK(std::fabs(double(q.x - base.x) - kShiftRadiusPx * kCircle[k][0]) <= kPixelTol);
        CHECK(std::fabs(double(q.y - base.y) - kShiftRadiusPx * kCircle[k][1]) <= kPixelTol);
    }
}

TEST_CASE("F17 21: rotated pentagon samples match the literals") {
    const double lit[4][2] = {{0.087046, 0.015348}, {-0.090277, -0.112384}, {-0.176634, 0.219745}, {0.817054, -0.163075}};
    for (int k = 0; k < 4; ++k) {
        const post_f2 p = lensApertureSample(kIdx[k], 64, 5, 0.17453292f);
        CHECK(std::fabs(double(p.x) - lit[k][0]) <= kSampleTol);
        CHECK(std::fabs(double(p.y) - lit[k][1]) <= kSampleTol);
    }
    CHECK(lensApertureSample(0, 64, 5, 0.17453292f).y > 0.0f);
}
