#include <doctest/doctest.h>

#include "renderer/post/post_common_math.h"

#include <cmath>
#include <limits>

using namespace phosphor;

namespace {
constexpr double kLumTol = 9.5367431640625e-07, kPreTol = 0.000244140625, kOutTol = 9.5367431640625e-07,
                 kMacroTol = 7.62939453125e-06;
} // namespace

TEST_CASE("F17 05: luminance weighs each channel by its Rec. 709 weight") {
    CHECK(std::fabs(double(postLuminance(post_f3{1.0f, 1.0f, 1.0f})) - 1.0) <= kLumTol);
    CHECK(std::fabs(double(postLuminance(post_f3{1.0f, 0.0f, 0.0f})) - 0.2126) <= kLumTol);
    CHECK(std::fabs(double(postLuminance(post_f3{0.0f, 1.0f, 0.0f})) - 0.7152) <= kLumTol);
    CHECK(std::fabs(double(postLuminance(post_f3{0.0f, 0.0f, 1.0f})) - 0.0722) <= kLumTol);
}

TEST_CASE("F17 05: pre-exposure scales every channel") {
    const post_f3 r = postPreExpose(post_f3{1e6f, 2e6f, 4e6f}, 1e-4f);
    CHECK(std::fabs(double(r.x) - 100.0) <= kPreTol);
    CHECK(std::fabs(double(r.y) - 200.0) <= kPreTol);
    CHECK(std::fabs(double(r.z) - 400.0) <= kPreTol);
}

TEST_CASE("F17 05: output pixel centre maps into render coordinates") {
    const post_f2 a = postOutputToRender(post_f2{0.0f, 0.0f}, post_f2{0.5f, 0.5f});
    CHECK(std::fabs(double(a.x) - 0.25) <= kOutTol);
    CHECK(std::fabs(double(a.y) - 0.25) <= kOutTol);
    const post_f2 b = postOutputToRender(post_f2{3.0f, 1.0f}, post_f2{0.5f, 0.25f});
    CHECK(std::fabs(double(b.x) - 1.75) <= kOutTol);
    CHECK(std::fabs(double(b.y) - 0.375) <= kOutTol);
}

TEST_CASE("F17 05: a NaN is recognised by its bit pattern, an infinity is not") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(postIsNaN(nan));
    CHECK(postIsNaN(-nan));
    CHECK_FALSE(postIsNaN(inf));
    CHECK_FALSE(postIsNaN(-inf));
    CHECK_FALSE(postIsNaN(0.0f));
    CHECK_FALSE(postIsNaN(1.0f));
}

TEST_CASE("F17 05: the seven POST_ float macros compute their standard functions") {
    CHECK(std::fabs(double(POST_MAX(2.0f, 3.0f)) - 3.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_MIN(3.0f, 2.0f)) - 2.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_CLAMP(-1.0f, 0.0f, 1.0f)) - 0.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_CLAMP(5.0f, 0.0f, 1.0f)) - 1.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_FLOOR(-1.5f)) - (-2.0)) <= kMacroTol);
    CHECK(std::fabs(double(POST_LOG2(8.0f)) - 3.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_EXP2(3.0f)) - 8.0) <= kMacroTol);
    CHECK(std::fabs(double(POST_SQRT(16.0f)) - 4.0) <= kMacroTol);
}
