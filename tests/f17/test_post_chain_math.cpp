// F17 ticket 06: the pre-exposure write of the post chain (flag bits, clamp to the half range, NaN, identity-offset control).
#include <doctest/doctest.h>

#include "renderer/post/post_chain_math.h"

#include <cmath>
#include <limits>

using namespace phosphor;

namespace {
constexpr double kTol = 1e-7;
bool near(float got, double want) { return std::fabs(double(got) - want) <= kTol * (1.0 + std::fabs(want)); }
} // namespace

TEST_CASE("F17 06: pre-exposure of an in-range value is the plain product") {
    const post_f3 v = postChainPreExposed(post_f3{2.0f, 4.0f, 8.0f}, 0.5f, POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(near(v.x, 1.0));
    CHECK(near(v.y, 2.0));
    CHECK(near(v.z, 4.0));
}

TEST_CASE("F17 06: pre-exposed radiance is clamped to the finite half range") {
    const post_f3 a = postChainPreExposed(post_f3{1000000.0f, 100.0f, -1.0f}, 0.25f, POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(near(a.x, 65504.0));
    CHECK(near(a.y, 25.0));
    CHECK(near(a.z, 0.0));
    const float inf = std::numeric_limits<float>::infinity();
    const post_f3 b = postChainPreExposed(post_f3{inf, -inf, 4.0f}, 0.25f, POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(near(b.x, 65504.0));
    CHECK(near(b.y, 0.0));
    CHECK(near(b.z, 1.0));
}

TEST_CASE("F17 06: a NaN channel is written as 0") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const post_f3 v = postChainPreExposed(post_f3{nan, 4.0f, 8.0f}, 0.25f, POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(v.x == 0.0f);
    CHECK(near(v.y, 1.0));
    CHECK(near(v.z, 2.0));
}

TEST_CASE("F17 06: the identity-offset control adds 1/255 to every channel") {
    const post_f3 off = postChainPreExposed(post_f3{0.5f, 0.5f, 0.5f}, 0.125f, POST_CHAIN_FLAG_PRE_EXPOSED);
    CHECK(near(off.x, 0.0625));
    CHECK(near(off.y, 0.0625));
    CHECK(near(off.z, 0.0625));
    const post_f3 on = postChainPreExposed(post_f3{0.5f, 0.5f, 0.5f}, 0.125f,
                                           POST_CHAIN_FLAG_PRE_EXPOSED | POST_CHAIN_FLAG_IDENTITY_OFFSET);
    CHECK(near(on.x, 0.06642157));
    CHECK(near(on.y, 0.06642157));
    CHECK(near(on.z, 0.06642157));
}
