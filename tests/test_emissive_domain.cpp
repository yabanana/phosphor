#include <doctest/doctest.h>
#include "renderer/emissive_domain.h"
#include "renderer/reservoir.h"
#include "renderer/history_registry.h"
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <random>
using namespace phosphor;
namespace {
using World = std::array<float, 16>;
World world(const glm::mat4& m) {
    World out;
    std::copy_n(glm::value_ptr(m), 16, out.begin());
    return out;
}
World columns(glm::vec3 x, glm::vec3 y, glm::vec3 z) { return world(glm::mat4(glm::mat3(x, y, z))); }
World scale(float x, float y, float z) { return columns({x, 0, 0}, {0, y, 0}, {0, 0, z}); }
GPUEmissiveSurface triangle(u32 slot = 0) {
    GPUEmissiveSurface e{};
    e.valid = 1; e.instanceSlot = slot; e.instanceGeneration = 1; e.p1[0] = 1; e.p2[1] = 1;
    return e;
}
double worldArea(const GPUEmissiveSurface& e, const World& m) {
    const glm::dmat3 linear{glm::mat3(glm::make_mat4(m.data()))};
    const glm::dvec3 a(glm::make_vec3(e.p0)), b(glm::make_vec3(e.p1)), c(glm::make_vec3(e.p2));
    return 0.5 * glm::length(glm::cross(linear * (b - a), linear * (c - a)));
}
// Whether an emitter that moves from one matrix to the other leaves its area domain.
bool leaves(const World& from, const World& to) {
    const auto e = triangle();
    di::EmissiveDomainTracker tracker;
    CHECK(tracker.update(std::span(&e, 1), from));
    return tracker.update(std::span(&e, 1), to);
}
}
TEST_CASE("F11 emissive area oracle and domain reject uniform scale and area-changing shear") {
    const auto e = triangle();
    const World original = scale(1, 1, 1), twice = scale(2, 2, 2);
    const World shear = columns({1, 0, 0}, {0, 1, 1}, {0, 0, 1}), planar = columns({1, 0, 0}, {0.5f, 1, 0}, {0, 0, 1});
    CHECK(worldArea(e, original) == doctest::Approx(0.5));
    CHECK(worldArea(e, twice) == doctest::Approx(2));
    CHECK(worldArea(e, shear) == doctest::Approx(std::sqrt(2.0) * 0.5));
    CHECK(leaves(original, twice));
    CHECK(leaves(original, shear));
    CHECK(worldArea(e, planar) == doctest::Approx(0.5));
    CHECK(leaves(original, planar)); // the area is kept, the metric is not
    CHECK(leaves(scale(3, 5, 1), columns({3, 0, 0}, {3, 4, 0}, {0, 0, 1}))); // every axis keeps its length
}
TEST_CASE("a still emitter keeps its area domain when its matrix is singular, and a changed one leaves it") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(leaves(scale(1, 0, 1), scale(1, 0, 1)));
    CHECK_FALSE(leaves(scale(0, 0, 0), scale(0, 0, 0)));
    CHECK(leaves(scale(1, nan, 1), scale(1, nan, 1)));
    // Same metric, other facing.
    CHECK(leaves(scale(1, 1, 1), scale(-1, 1, 1)));
    CHECK(leaves(scale(1, 0, 1), scale(-1, 0, 1)));
    CHECK_FALSE(leaves(scale(-1, 1, 1), scale(1, -1, 1)));
}
TEST_CASE("the area domain covers every emissive instance and no other") {
    const std::array emitters{GPUEmissiveSurface{}, triangle(2), triangle(2), triangle(0)};
    std::array<World, 3> worlds{scale(1, 1, 1), scale(1, 1, 1), scale(1, 1, 1)};
    di::EmissiveDomainTracker tracker;
    const auto update = [&] { return tracker.update(emitters, std::span(worlds[0].data(), 3 * 16)); };
    CHECK(update());
    CHECK_FALSE(update());
    for (const u32 slot : {0u, 2u}) {
        worlds[slot] = scale(2, 1, 1);
        CHECK(update());
        CHECK_FALSE(update());
    }
    worlds[1] = scale(2, 1, 1);
    CHECK_FALSE(update());
}
TEST_CASE("a kept area domain keeps the world area of every triangle") {
    std::mt19937 random(25);
    std::uniform_real_distribution<float> value(-2, 2);
    const auto vector = [&] { return glm::vec3(value(random), value(random), value(random)); };
    u32 kept = 0;
    for (u32 i = 0; i < 4000; ++i) {
        // Signed permutations are the rotations and mirrors that a float matrix holds exactly.
        const glm::mat3 linear(vector(), random() % 4 ? vector() : glm::vec3(0), vector());
        glm::mat3 turn(0);
        const u32 first = random() % 3, step = 1 + random() % 2;
        for (u32 k = 0; k < 3; ++k) turn[k][(first + k * step) % 3] = random() % 2 ? 1.0f : -1.0f;
        const World from = world(glm::mat4(linear)), to = world(glm::translate(glm::mat4(1), vector()) * glm::mat4(turn * linear));
        const bool singular = linear[1] == glm::vec3(0), mirrored = glm::determinant(turn) < 0;
        if (from == to) continue;
        const bool left = leaves(from, to);
        if (singular || mirrored) CHECK((left || turn * linear == linear));
        if (left) continue;
        ++kept;
        auto e = triangle();
        for (float* p : {e.p0, e.p1, e.p2}) std::copy_n(glm::value_ptr(vector()), 3, p);
        CHECK(worldArea(e, to) == doctest::Approx(worldArea(e, from)).epsilon(1e-9));
    }
    CHECK(kept > 1000);
}
TEST_CASE("F11 rigid emitter mapping keeps domain while scale rejects previous reservoir epoch") {
    const World original = scale(1, 1, 1), scaled = scale(2, 2, 2);
    World rigid = columns({0, 0, -1}, {0, 1, 0}, {1, 0, 0}); rigid[12] = 11; rigid[14] = -8;
    CHECK_FALSE(leaves(original, rigid));
    CHECK(leaves(rigid, scaled));
    HistoryRegistry history;auto first=history.begin(0,{1,1,1,1},1);history.write(0,original.data());
    auto reset=history.begin(0,{1,1,1,1},2);CHECK(reset.reset);CHECK(reset.generation!=first.generation);
    GPUDIReservoir old{};old.valid=1;old.M=1;old.target=1;old.normalization=0.5;old.weightSum=0.5;
    old.historyEpoch=first.generation;old.lightID=7;old.lightGeneration=1;
    GPUDIParams p{};p.historyEpoch=reset.generation;
    GPUSampledLight light{};light.id=7;light.generation=1;
    CHECK_FALSE(di::reusable(old,p,light));
    // Negative oracle: reusing old W on a 4x area domain returns only 1/4 of
    // its correct constant-integrand integral. A fresh proposal has W=Anew.
    const double wrong=old.normalization,correct=worldArea(triangle(),scaled);
    CHECK(wrong/correct==doctest::Approx(0.25));CHECK(wrong!=doctest::Approx(correct));
}
