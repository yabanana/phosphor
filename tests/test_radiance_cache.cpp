#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <optional>
#include <random>
#include <vector>

#include <metal_stdlib>

#include "gi_cache_common.h"

namespace {

const float3 kUp(0, 0, 1);

void add(float3 point, float3 normal, float3 L, GPUProbeGridParams& p, std::vector<GPURadianceCacheEntry>& lanes) {
    giCacheStore({{point.x, point.y, point.z}, {normal.x, normal.y, normal.z}, {L.x, L.y, L.z}}, p, lanes.data());
}

// A cache whose cells are 1 m wide. A small table makes every key compete for the same lanes.
struct Cache {
    GPUProbeGridParams p{};
    std::vector<GPURadianceCacheEntry> lanes;

    explicit Cache(u32 capacity, u32 window) : lanes(capacity) {
        for (float& s : p.spacing) s = 4.0f;
        p.cacheCapacity = capacity;
        p.cacheProbeLimit = window;
        p.cacheMaxAge = 60;
        p.cacheGeneration = 7;
        p.frameIndex = 1000;
    }
    void store(float x, float value, float3 normal = kUp, int samples = 8) {
        for (int i = 0; i < samples; ++i) add(float3(x, 0.5f, 0.5f), normal, float3(value), p, lanes);
    }
    void sample(float x, float value, float3 normal = kUp) { store(x, value, normal, 1); }
    std::optional<float> read(float x, float3 normal = kUp) {
        float3 L;
        if (!giCacheLookup(float3(x, 0.5f, 0.5f), normal, p, lanes.data(), L)) return std::nullopt;
        return L.x;
    }
    u32 current() {
        u32 n = 0;
        for (const auto& e : lanes) n += giCacheCurrent(e, p);
        return n;
    }
    const GPURadianceCacheEntry* find(const GPURadianceCacheEntry& key) {
        for (const auto& e : lanes)
            if (giCacheCurrent(e, p) && giCacheSame(e, key)) return &e;
        return nullptr;
    }
};

} // namespace

TEST_CASE("radiance cache: an entry answers only for its own cell and side") {
    Cache c(4, 4);
    c.store(0.5f, 1.0f);
    c.store(-0.5f, 2.0f);
    c.store(1.5f, 3.0f);
    c.store(0.5f, 4.0f, -kUp);
    CHECK(c.read(0.9f) == 1.0f);
    CHECK(c.read(-0.5f) == 2.0f);
    CHECK(c.read(1.1f) == 3.0f);
    CHECK(c.read(0.5f, -kUp) == 4.0f);
    CHECK_FALSE(c.read(2.5f));
    CHECK_FALSE(c.read(1.5f, -kUp));
}

TEST_CASE("radiance cache: every axis and every side has its own entry, and an entry keeps its colour") {
    Cache c(64, 64);
    c.p.spacing[0] = 8.0f, c.p.spacing[2] = 16.0f; // the smallest spacing makes the cell
    const float3 at[] = {{0.5f, 0.5f, 0.5f}, {1.5f, 0.5f, 0.5f}, {0.5f, 1.5f, 0.5f}, {0.5f, 0.5f, 1.5f}};
    const float3 side[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    const auto colour = [](int i, int k) { return float3(float(i), float(k), float(10 * i + k)); };
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 6; ++k)
            for (int n = 0; n < 8; ++n) add(at[i], side[k], colour(i, k), c.p, c.lanes);
    CHECK(c.current() == 24u);
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 6; ++k) {
            float3 L;
            REQUIRE(giCacheLookup(at[i], side[k], c.p, c.lanes.data(), L));
            CHECK(all(L == colour(i, k)));
        }
}

TEST_CASE("radiance cache: an entry lives for cacheMaxAge frames of its own generation") {
    Cache c(8, 8);
    c.store(0.5f, 1.0f);
    c.p.frameIndex += c.p.cacheMaxAge;
    CHECK(c.read(0.5f) == 1.0f);
    c.p.reset = 1;
    CHECK_FALSE(c.read(0.5f));
    c.p.reset = 0;
    ++c.p.cacheGeneration;
    CHECK_FALSE(c.read(0.5f));
    --c.p.cacheGeneration;
    ++c.p.frameIndex;
    CHECK_FALSE(c.read(0.5f));
    c.store(0.5f, 5.0f); // the expired value does not enter the new mean
    CHECK(c.read(0.5f) == 5.0f);
}

TEST_CASE("radiance cache: the value is the mean of its samples, from the eighth on, the last 64 of them once it is old") {
    Cache c(8, 8);
    for (int v = 1; v <= 8; ++v) {
        CHECK_FALSE(c.read(0.5f));
        c.sample(0.5f, float(v));
    }
    CHECK(*c.read(0.5f) == doctest::Approx(4.5f));
    c.store(1.5f, 1.0f, kUp, 500);
    c.sample(1.5f, 0.0f);
    CHECK(*c.read(1.5f) == doctest::Approx(1.0f - 1.0f / 64));
}

TEST_CASE("radiance cache: a full window gives up its oldest entry, and a dead one first") {
    Cache c(4, 4);
    for (int i = 0; i < 4; ++i, ++c.p.frameIndex) c.store(0.5f + float(i), 1.0f + float(i));
    c.store(0.5f, 1.0f); // now the second is the oldest
    ++c.p.frameIndex;
    c.store(10.5f, 9.0f);
    CHECK(c.read(10.5f) == 9.0f);
    CHECK_FALSE(c.read(1.5f));
    CHECK(c.read(0.5f) == 1.0f);
    CHECK(c.read(2.5f) == 3.0f);
    CHECK(c.read(3.5f) == 4.0f);

    for (auto& e : c.lanes)
        if (e.lastFrame == c.p.frameIndex) --e.generation; // the youngest entry dies
    c.store(20.5f, 8.0f);
    CHECK(c.current() == 4u);
    CHECK(c.read(0.5f) == 1.0f);
    CHECK(c.read(2.5f) == 3.0f);
    CHECK(c.read(3.5f) == 4.0f);
}

TEST_CASE("radiance cache: samples that are not finite, not positive or not on a surface change nothing") {
    Cache c(8, 8);
    const float nan = std::nanf("");
    c.store(0.5f, -1.0f);
    c.store(0.5f, INFINITY);
    c.store(0.5f, nan);
    c.store(nan, 1.0f);
    c.store(3e9f, 1.0f);
    c.store(-3e9f, 1.0f);
    c.store(0.5f, 1.0f, float3(0.0f));
    CHECK(c.current() == 0u);
}

TEST_CASE("radiance cache: random traffic never mixes keys, duplicates a key or leaves its window") {
    Cache c(16, 4);
    std::mt19937 rng(56);
    struct Mean {
        double value = 0;
        u32 samples = 0, lastFrame = 0;
    };
    std::map<std::array<u32, 4>, Mean> model;
    u32 hits = 0, young = 0, evicted = 0;
    for (int step = 0; step < 200000; ++step) {
        if (rng() % 8 == 0) c.p.frameIndex += rng() % 40;
        if (rng() % 2000 == 0) {
            ++c.p.cacheGeneration;
            model.clear();
        }
        const float x = float(rng() % 8) - 3.5f;
        const float3 normal = rng() % 2 ? kUp : -kUp;
        GPURadianceCacheEntry key;
        REQUIRE(giCacheKey(float3(x, 0.5f, 0.5f), normal, c.p, key));
        const std::array<u32, 4> id{key.cellX, key.cellY, key.cellZ, key.normalBin};
        auto known = model.find(id);
        if (known != model.end() && c.p.frameIndex - known->second.lastFrame > c.p.cacheMaxAge) {
            model.erase(known);
            known = model.end();
        }
        const auto* const found = c.find(key);
        const auto got = c.read(x, normal);
        REQUIRE(got.has_value() == (found && found->samples >= 8u));
        if (found) {
            REQUIRE(known != model.end());
            REQUIRE(found->samples == known->second.samples);
            REQUIRE(found->radiance[0] == doctest::Approx(known->second.value).epsilon(1e-4));
            if (got) REQUIRE(*got == found->radiance[0]);
            ++(got ? hits : young);
        } else if (known != model.end()) {
            model.erase(known); // another key of the window took the lane
            ++evicted;
        }
        const float value = float(rng() % 1000);
        c.sample(x, value, normal);
        Mean& m = model[id];
        m.samples = std::min(m.samples + 1, 64u);
        m.value += (double(value) - m.value) / m.samples;
        m.lastFrame = c.p.frameIndex;

        std::map<std::array<u32, 4>, u32> live;
        for (u32 lane = 0; lane < c.lanes.size(); ++lane) {
            const auto& e = c.lanes[lane];
            if (!giCacheCurrent(e, c.p)) continue;
            REQUIRE(++live[{e.cellX, e.cellY, e.cellZ, e.normalBin}] == 1u);
            const u32 start = giCacheHash(e) % 16, offset = (lane + 16 - start) % 16;
            REQUIRE(offset < 4u);
            if (!found && giCacheSame(e, key)) // a new entry takes the nearest free lane
                for (u32 i = 0; i < offset; ++i) REQUIRE(giCacheCurrent(c.lanes[(start + i) % 16], c.p));
        }
        REQUIRE(live[id] == 1u);
    }
    CHECK(hits > 10000);
    CHECK(young > 10000);
    CHECK(evicted > 1000);
}
