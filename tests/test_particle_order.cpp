// F16 ticket 32: the particle depth ordering -- the order maths, the reference sort, the CPU stand-in of the five kernels, the check field,
// the dump, the graph pass, the orbit rig and the launcher (portable doctests, no GPU).  Every literal is typed from the ticket or from
// brief 32, never produced by the code under test.

#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_check.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"
#include "renderer/particle_order_math.h"
#include "renderer/particle_order_reference.h"
#include "renderer/particle_step_control.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "testbench/particle_validation.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;
namespace fs = std::filesystem;

namespace {

constexpr u32 kNone = 0xffffffffu;

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// ---- views, params and pools --------------------------------------------------------------------------------------------------------

// The camera of the pool rig, aimed as Engine::aimCamera aims a non-orbit setup (the two lines below).
std::array<float, 16> viewFrom(const glm::vec3& position, const glm::vec3& target) {
    Camera          camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    const glm::vec3 dir = glm::normalize(target - position);
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
    std::array<float, 16> view{};
    std::memcpy(view.data(), &camera.getView()[0][0], sizeof(float) * 16);
    return view;
}

// The orbit of the ticket: radius 8 m at height 2 m around (0, 1, 0), one revolution in 600 frames, positions computed in double.
std::array<float, 16> orbitView(u32 frame) {
    glm::vec3 position(0.0f);
    glm::vec3 target(0.0f);
    ParticleValidation::orbitCamera(frame, false, position, target);
    return viewFrom(position, target);
}

GPUParticleParams paramsOf(const std::array<float, 16>& view, u32 capacity) {
    GPUParticleParams p{};
    p.capacity = capacity;
    fillParticleOrderParams(p, view.data(), 0.05f);
    return p;
}

// viewRow = (0, 0, -1, 8): the depth of a particle at (x, y, z) is 8 - z.
GPUParticleParams linearParams(u32 capacity) {
    GPUParticleParams p{};
    p.capacity = capacity;
    p.viewRow[2] = -1.0f;
    p.viewRow[3] = 8.0f;
    p.nearPlane = 0.05f;
    p.sortSlices = 1024u;
    p.flags = PARTICLE_PARAM_SORT;
    return p;
}

GPUParticle at(float x, float y, float z) {
    GPUParticle p;
    std::memset(&p, 0, sizeof(p));
    p.position[0] = x;
    p.position[1] = y;
    p.position[2] = z;
    return p;
}

// Positions from particleUnit (no <random> engine): z in [-6, 6) (depth 2 .. 14), or eight distinct depths (1 .. 8) only.
std::vector<GPUParticle> synthetic(u32 n, u32 seed, bool eightDepths) {
    std::vector<GPUParticle> pool;
    pool.reserve(n);
    for (u32 i = 0; i < n; ++i) {
        const float x = particleUnit(seed, i, 0u) * 12.0f - 6.0f;
        const float y = particleUnit(seed, i, 1u) * 12.0f - 6.0f;
        float       z = particleUnit(seed, i, 2u) * 12.0f - 6.0f;
        if (eightDepths) z = 7.0f - std::floor(particleUnit(seed, i, 3u) * 8.0f);
        pool.push_back(at(x, y, z));
    }
    return pool;
}

// ---- the five kernels in CPU form (shaders/particle_order.metal, index arithmetic exactly as written there) -------------------------------

struct OrderStandIn {
    u32              capacity;
    u32              groupCount;
    std::vector<u32> keys, rank, hist, header, order;

    explicit OrderStandIn(u32 cap)
        : capacity(cap), groupCount((cap + 1023u) >> 10), keys(cap, 0u), rank(cap, 0u),
          hist(static_cast<size_t>((cap + 1023u) >> 10) * 1024u, 0u), header(PARTICLE_ORDER_HEADER_WORDS, 0u), order(cap, kNone) {
        header[PARTICLE_ORDER_HEADER_MIN] = kNone; // a fresh buffer is in the cleared state
    }

    void clearKernel() {
        std::fill(hist.begin(), hist.end(), 0u);
        header[PARTICLE_ORDER_HEADER_MIN] = kNone;
        header[PARTICLE_ORDER_HEADER_MAX] = 0u;
    }

    [[nodiscard]] u32 shiftOf(const GPUParticleParams& p) const {
        return particleSliceShift(header[PARTICLE_ORDER_HEADER_MIN], header[PARTICLE_ORDER_HEADER_MAX], p.sortSlices);
    }

    void run(std::span<const GPUParticle> pool, const GPUParticleParams& params, bool clear) {
        GPUParticleParams p = params;
        p.capacity = capacity;
        const u32 alive = std::min<u32>(static_cast<u32>(pool.size()), p.capacity);
        if (clear) clearKernel();
        // particle_order_keys
        for (u32 tid = 0; tid < alive; ++tid) {
            const u32 key = particleOrderKey(pool[tid], p);
            keys[tid] = key;
            header[PARTICLE_ORDER_HEADER_MIN] = std::min(header[PARTICLE_ORDER_HEADER_MIN], key);
            header[PARTICLE_ORDER_HEADER_MAX] = std::max(header[PARTICLE_ORDER_HEADER_MAX], key);
        }
        // particle_order_count
        const u32 keyMin = header[PARTICLE_ORDER_HEADER_MIN];
        const u32 shift = shiftOf(p);
        for (u32 gid = 0; gid < groupCount; ++gid) {
            std::array<u32, 1024> slices{};
            for (u32 lid = 0; lid < 1024u; ++lid) {
                const u32 tid = gid * 1024u + lid;
                slices[lid] = tid < alive ? particleSlice(keys[tid], keyMin, shift) : PARTICLE_ORDER_NO_SLICE;
            }
            for (u32 lid = 0; lid < 1024u; ++lid) {
                const u32 tid = gid * 1024u + lid;
                if (tid >= alive) continue;
                const u32 s = slices[lid];
                u32       r = 0u;
                for (u32 j = 0u; j < lid && j < 1024u; ++j) r += slices[j] == s ? 1u : 0u;
                rank[tid] = r;
                ++hist[static_cast<size_t>(gid) * 1024u + s];
            }
        }
        // particle_order_scan: thread t works on slice 1023 - t; the slice bases are the exclusive prefix over t
        std::array<u32, 1024> totals{};
        for (u32 t = 0; t < 1024u; ++t) {
            const u32 s = PARTICLE_SORT_SLICES - 1u - t;
            u32       total = 0u;
            for (u32 g = 0u; g < groupCount && g < PARTICLE_MAX_GROUPS; ++g) {
                const u32 h = hist[static_cast<size_t>(g) * PARTICLE_SORT_SLICES + s];
                hist[static_cast<size_t>(g) * PARTICLE_SORT_SLICES + s] = total;
                total += h;
            }
            totals[t] = total;
        }
        u32 running = 0u;
        for (u32 t = 0; t < 1024u; ++t) {
            header[PARTICLE_ORDER_HEADER_BASE + (PARTICLE_SORT_SLICES - 1u - t)] = running;
            running += totals[t];
        }
        // particle_order_write: positions >= alive are skipped, as the kernel's guard
        for (u32 tid = 0; tid < alive; ++tid) {
            const u32 gid = tid >> 10;
            const u32 s = particleSlice(keys[tid], keyMin, shift);
            const u32 pos = header[PARTICLE_ORDER_HEADER_BASE + s] + hist[static_cast<size_t>(gid) * 1024u + s] + rank[tid];
            if (pos < alive) order[pos] = tid;
        }
    }
};

// True when the stand-in (cleared) gives the reference's order and bounds.
bool standInMatchesReference(u32 capacity, std::span<const GPUParticle> pool, const GPUParticleParams& params) {
    OrderStandIn standIn(capacity);
    standIn.run(pool, params, true);
    const ParticleOrderReference ref = particleOrderReference(pool, params);
    if (ref.order.size() != pool.size()) return false;
    for (size_t i = 0; i < pool.size(); ++i)
        if (standIn.order[i] != ref.order[i]) return false;
    return standIn.header[PARTICLE_ORDER_HEADER_MIN] == ref.keyMin && standIn.header[PARTICLE_ORDER_HEADER_MAX] == ref.keyMax;
}

} // namespace

// ---- a: the maths ---------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 a: order maths") {
    CHECK(particleViewDepth(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 3.0f, 0.05f) == 5.0f);
    CHECK(particleViewDepth(0.0f, 0.0f, -1.0f, 8.0f, 0.0f, 0.0f, 8.0f, 0.05f) == 0.05f); // the clamp
    CHECK(particleDepthKey(5.0f) == 0x40a00000u);
    CHECK(particleDepthKey(1.0f) == 0x3f800000u);
    bool increasing = true;
    u32  previous = particleDepthKey(0.05f);
    for (int i = 1; i <= 10000; ++i) {
        const u32 key = particleDepthKey(0.05f + static_cast<float>(i) * 0.37f);
        if (key <= previous) increasing = false;
        previous = key;
    }
    CHECK(increasing);

    CHECK(particleSliceShift(5u, 5u, 1024u) == 0u);
    CHECK(particleSliceShift(0u, 1023u, 1024u) == 0u);
    CHECK(particleSliceShift(0u, 1024u, 1024u) == 1u);
    CHECK(particleSliceShift(0u, 2047u, 1024u) == 1u);
    CHECK(particleSliceShift(0u, 2048u, 1024u) == 2u);
    CHECK(particleSliceShift(0u, 0xffffffffu, 1024u) == 22u);
    CHECK(particleSliceShift(10u, 3u, 1024u) == 0u);
    CHECK(particleSliceShift(0u, 1u, 2u) == 0u);
    CHECK(particleSliceShift(0u, 2u, 2u) == 1u);
    CHECK(particleSliceShift(0u, 4u, 2u) == 2u);
    CHECK(particleSlice(1034u, 10u, 1u) == 512u);

    GPUParticleParams p{};
    p.viewRow[0] = 0.5f;
    p.viewRow[1] = 0.25f;
    p.viewRow[2] = -1.0f;
    p.viewRow[3] = 8.0f;
    p.nearPlane = 0.05f;
    CHECK(particleOrderKey(at(2.0f, 4.0f, 3.0f), p) == 0x40e00000u); // 7.0 = ((0.5 * 2 + 0.25 * 4) - 3) + 8
    CHECK(particleOrderKey(at(4.0f, 2.0f, 3.0f), p) == 0x40f00000u); // 7.5
}

// ---- b: the reference -----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 b: the reference sort") {
    const ParticleRigRun run = runParticleRig("particles-pool", 600);
    REQUIRE(run.pool.size() == 4096u);
    const GPUParticleParams params = paramsOf(viewFrom(glm::vec3(0.0f, 2.0f, 8.0f), glm::vec3(0.0f, 1.0f, 0.0f)), 4096u);
    const ParticleOrderReference ref = particleOrderReference(run.pool, params);
    REQUIRE(ref.order.size() == 4096u);

    std::vector<u32> keys;
    keys.reserve(run.pool.size());
    for (const GPUParticle& q : run.pool) keys.push_back(particleOrderKey(q, params));
    const u32 keyMin = *std::min_element(keys.begin(), keys.end());
    const u32 keyMax = *std::max_element(keys.begin(), keys.end());
    CHECK(ref.keyMin == keyMin);
    CHECK(ref.keyMax == keyMax);
    const u32 shift = particleSliceShift(keyMin, keyMax, 1024u);
    CHECK(ref.shift == shift);

    std::vector<u32> sorted = ref.order;
    std::sort(sorted.begin(), sorted.end());
    bool permutation = true;
    for (size_t i = 0; i < sorted.size(); ++i)
        if (sorted[i] != static_cast<u32>(i)) permutation = false;
    CHECK(permutation);

    bool nonIncreasing = true;
    bool stable = true;
    for (size_t i = 1; i < ref.order.size(); ++i) {
        const u32 a = particleSlice(keys[ref.order[i - 1]], keyMin, shift);
        const u32 b = particleSlice(keys[ref.order[i]], keyMin, shift);
        if (b > a) nonIncreasing = false;
        if (a == b && ref.order[i] < ref.order[i - 1]) stable = false;
    }
    CHECK(nonIncreasing);
    CHECK(stable);
    CHECK(ref.slices > 1u);
    const ParticleOrderReference front = particleOrderReference(run.pool, params, ParticleOrderDirection::FrontToBack);
    CHECK(front.order != ref.order);
}

TEST_CASE("F16 32 b: stability, two depths, empty and single pools") {
    const GPUParticleParams params = linearParams(4096u);
    // 2048 particles at one position: the identity, one slice, the FrontToBack reference equal.
    const std::vector<GPUParticle> same(2048, at(1.0f, 2.0f, 3.0f));
    const ParticleOrderReference one = particleOrderReference(same, params);
    REQUIRE(one.order.size() == 2048u);
    bool identity = true;
    for (size_t i = 0; i < one.order.size(); ++i)
        if (one.order[i] != static_cast<u32>(i)) identity = false;
    CHECK(identity);
    CHECK(one.slices == 1u);
    CHECK(particleOrderReference(same, params, ParticleOrderDirection::FrontToBack).order == one.order);

    // Two depths alternating: depth 4 (z = 4) is the far group, depth 2 (z = 6) the near one; both in pool order.
    std::vector<GPUParticle> alternating;
    alternating.reserve(8);
    for (u32 i = 0; i < 8; ++i) alternating.push_back(at(0.0f, 0.0f, i % 2 == 0 ? 4.0f : 6.0f));
    const ParticleOrderReference two = particleOrderReference(alternating, params);
    CHECK(two.order == std::vector<u32>{0, 2, 4, 6, 1, 3, 5, 7});
    CHECK(two.slices == 2u);

    const ParticleOrderReference empty = particleOrderReference(std::span<const GPUParticle>{}, params);
    CHECK(empty.order.empty());
    CHECK(empty.keyMin == 0xffffffffu);
    CHECK(empty.keyMax == 0u);
    const std::vector<GPUParticle> single{at(0.0f, 0.0f, 1.0f)};
    CHECK(particleOrderReference(single, params).order == std::vector<u32>{0});
}

// ---- c: the stand-in of the kernels -----------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 c: the stand-in equals the reference on the pool rig along the orbit") {
    u32  checked = 0;
    bool allEqual = true;
    (void)runParticleRig("particles-pool", 600, 0, [&](u64 n, const ParticleResim& sim) {
        const u64 step = n + 1;
        if (step % 60 != 0) return;
        const GPUParticleParams params = paramsOf(orbitView(static_cast<u32>(step)), 4096u);
        if (!standInMatchesReference(4096u, sim.pool(), params)) allEqual = false;
        ++checked;
    });
    CHECK(checked == 10u);
    CHECK(allEqual);
}

TEST_CASE("F16 32 c: the stand-in equals the reference on synthetic pools") {
    for (const u32 capacity : {4096u, 65536u}) {
        for (const u32 n : {0u, 1u, 1023u, 1024u, 1025u, 4096u}) {
            for (const bool eight : {false, true}) {
                CAPTURE(capacity);
                CAPTURE(n);
                CAPTURE(eight);
                const std::vector<GPUParticle> pool = synthetic(n, 7u + n, eight);
                CHECK(standInMatchesReference(capacity, pool, linearParams(capacity)));
            }
        }
    }
}

TEST_CASE("F16 32 c: no-clear, the stale histogram changes the order across groups") {
    const ParticleRigRun run = runParticleRig("particles-pool", 600);
    REQUIRE(run.pool.size() == 4096u);
    const GPUParticleParams params = paramsOf(viewFrom(glm::vec3(0.0f, 2.0f, 8.0f), glm::vec3(0.0f, 1.0f, 0.0f)), 4096u);
    const ParticleOrderReference ref = particleOrderReference(run.pool, params);

    OrderStandIn cleared(4096u);
    cleared.run(run.pool, params, true);
    std::fill(cleared.order.begin(), cleared.order.end(), kNone);
    cleared.run(run.pool, params, true);
    CHECK(std::equal(ref.order.begin(), ref.order.end(), cleared.order.begin()));

    OrderStandIn stale(4096u);
    stale.run(run.pool, params, false);
    std::fill(stale.order.begin(), stale.order.end(), kNone);
    stale.run(run.pool, params, false);
    CHECK_FALSE(std::equal(ref.order.begin(), ref.order.end(), stale.order.begin()));

    // One group: no stale cross-group offset, the slice bases are rewritten by the scan.
    const std::span<const GPUParticle> first(run.pool.data(), 1024);
    const ParticleOrderReference refOne = particleOrderReference(first, params);
    OrderStandIn oneGroup(1024u);
    oneGroup.run(first, params, false);
    std::fill(oneGroup.order.begin(), oneGroup.order.end(), kNone);
    oneGroup.run(first, params, false);
    CHECK(std::equal(refOne.order.begin(), refOne.order.end(), oneGroup.order.begin()));
}

// ---- e: the params ----------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 e: fillParticleOrderParams writes four words and nothing else") {
    const ParticleStepControl control(3);
    const GPUParticleParams   before = control.params(4096u, 77u);
    const std::array<float, 16> view{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
    GPUParticleParams           after = before;
    fillParticleOrderParams(after, view.data(), 0.05f);
    CHECK(after.viewRow[0] == -3.0f);
    CHECK(after.viewRow[1] == -7.0f);
    CHECK(after.viewRow[2] == -11.0f);
    CHECK(after.viewRow[3] == -15.0f);
    CHECK(after.nearPlane == 0.05f);
    CHECK(after.sortSlices == 1024u);
    CHECK(after.flags == PARTICLE_PARAM_SORT);
    CHECK(after.sortNear == 0.0f);
    CHECK(after.sortFar == 0.0f);

    GPUParticleParams restored = after;
    std::memcpy(restored.viewRow, before.viewRow, sizeof(before.viewRow));
    restored.nearPlane = before.nearPlane;
    restored.sortSlices = before.sortSlices;
    restored.flags = before.flags;
    CHECK(std::memcmp(&restored, &before, sizeof(GPUParticleParams)) == 0);

    GPUParticleParams withFlag = before;
    withFlag.flags = PARTICLE_PARAM_GI;
    fillParticleOrderParams(withFlag, view.data(), 0.05f);
    CHECK(withFlag.flags == (PARTICLE_PARAM_GI | PARTICLE_PARAM_SORT));
}

// ---- f: compare and format ---------------------------------------------------------------------------------------------------------------

namespace {

// Depths 1, 4, 2, 4, 1 (z = 7, 4, 6, 4, 7 under linearParams): keys 0x3f800000 .. 0x40800000, shift 15, slices 0, 512, 256, 512, 0.
std::vector<GPUParticle> fivePool() {
    return {at(0.0f, 0.0f, 7.0f), at(0.0f, 0.0f, 4.0f), at(0.0f, 0.0f, 6.0f), at(0.0f, 0.0f, 4.0f), at(0.0f, 0.0f, 7.0f)};
}

constexpr u32 kKeyMin = 0x3f800000u; // 1.0f
constexpr u32 kKeyMax = 0x40800000u; // 4.0f

ParticleCheckResult passingBase() {
    ParticleCheckResult r;
    r.frame = 599;
    r.step = 600;
    return r;
}

} // namespace

TEST_CASE("F16 32 f: compare and format") {
    const std::vector<GPUParticle> pool = fivePool();
    const GPUParticleParams        params = linearParams(4096u);
    // BackToFront: slice 512 = {1, 3}, slice 256 = {2}, slice 0 = {0, 4}; FrontToBack = {0, 4, 2, 1, 3}.
    const std::vector<u32> good{1, 3, 2, 0, 4};

    const ParticleOrderCheck ok = compareParticleOrder(good, kKeyMin, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(ok.checked);
    CHECK_FALSE(ok.identity);
    CHECK(ok.compared == 5u);
    CHECK(ok.mismatches == 0u);
    CHECK(ok.boundsOk);
    CHECK(ok.slices == 3u);
    CHECK(ok.controlMismatches == 4u);
    CHECK(ok.pass());
    CHECK(formatParticleSortField(ok) == "sort ok (slices 3, control 4)");

    const std::vector<u32> swapped{3, 1, 2, 0, 4};
    const ParticleOrderCheck swap = compareParticleOrder(swapped, kKeyMin, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(swap.mismatches == 2u);
    CHECK(swap.firstMismatch == 0u);
    CHECK_FALSE(swap.pass());
    CHECK(formatParticleSortField(swap) == "sort FAIL (2 of 5, first 0; slices 3, control 4)");

    const std::vector<u32> late{1, 3, 2, 4, 0};
    const ParticleOrderCheck lateSwap = compareParticleOrder(late, kKeyMin, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(formatParticleSortField(lateSwap) == "sort FAIL (2 of 5, first 3; slices 3, control 4)");

    const ParticleOrderCheck bounds = compareParticleOrder(good, kKeyMin + 1u, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(bounds.mismatches == 0u);
    CHECK_FALSE(bounds.boundsOk);
    CHECK_FALSE(bounds.pass());
    CHECK(formatParticleSortField(bounds) ==
          "sort FAIL (bounds gpu 1065353217 1082130432 cpu 1065353216 1082130432; slices 3, control 4)");
    const ParticleOrderCheck both = compareParticleOrder(swapped, kKeyMin + 1u, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(formatParticleSortField(both) ==
          "sort FAIL (2 of 5, first 0; bounds gpu 1065353217 1082130432 cpu 1065353216 1082130432; slices 3, control 4)");

    // A short list: the missing positions are mismatches.
    const std::vector<u32> shortList{1, 3, 2};
    const ParticleOrderCheck shortCheck = compareParticleOrder(shortList, kKeyMin, kKeyMax, pool, params, ParticleOrderMode::Sorted);
    CHECK(shortCheck.mismatches == 2u);
    CHECK(shortCheck.firstMismatch == 3u);

    // Identity: against order[i] = i; no bounds, no control.
    const std::vector<u32> identity{0, 1, 2, 3, 4};
    const ParticleOrderCheck idOk = compareParticleOrder(identity, 0u, 0u, pool, params, ParticleOrderMode::Identity);
    CHECK(idOk.checked);
    CHECK(idOk.identity);
    CHECK(idOk.pass());
    CHECK(formatParticleSortField(idOk) == "sort ok (identity)");
    const std::vector<u32> notIdentity{1, 0, 2, 3, 4};
    const ParticleOrderCheck idBad = compareParticleOrder(notIdentity, 0u, 0u, pool, params, ParticleOrderMode::Identity);
    CHECK_FALSE(idBad.pass());
    CHECK(formatParticleSortField(idBad) == "sort FAIL (2 of 5, first 0; identity)");

    // None: not checked.
    const ParticleOrderCheck none = compareParticleOrder(good, kKeyMin, kKeyMax, pool, params, ParticleOrderMode::None);
    CHECK_FALSE(none.checked);
    CHECK(none.pass());

    // The check line.
    const ParticleCheckResult base = passingBase();
    CHECK(formatParticleCheckLine(base, ok) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | sort ok (slices 3, control 4) | PASS");
    CHECK(formatParticleCheckLine(base, none) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS");
    CHECK(formatParticleCheckLine(base, ParticleOrderCheck{}) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS");
    const std::string sortFail = formatParticleCheckLine(base, swap);
    CHECK(sortFail == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | sort FAIL (2 of 5, first 0; slices 3, control 4) | FAIL");
    ParticleCheckResult failing = base;
    failing.orderMismatches = 1;
    failing.compared = 10;
    const std::string baseFail = formatParticleCheckLine(failing, ok);
    CHECK(baseFail.size() > 7);
    CHECK(baseFail.substr(baseFail.size() - 7) == " | FAIL");
    CHECK(baseFail.find("sort ok (slices 3, control 4)") != std::string::npos);
}

// ---- g: the launch rule ------------------------------------------------------------------------------------------------------------------

namespace {

std::vector<std::string> rigBase(const std::string& scene, const std::string& frames, const std::string& warmup, const std::string& n,
                                 bool sortOn) {
    std::vector<std::string> a{"--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
                               "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off",
                               "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
                               "--resolution", "1280x720", "--frames", frames, "--warmup", warmup, "--fixed-timestep", "--no-ui",
                               "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096"};
    if (sortOn) {
        a.emplace_back("--particle-sort");
        a.emplace_back("on");
    }
    a.emplace_back("--debug-particles");
    a.push_back(n);
    a.emplace_back("--debug-particles-dump");
    a.emplace_back("/tmp/f16-32/dump");
    return a;
}

std::vector<std::string> finish(std::vector<std::string> args, const std::vector<std::string>& tokens) {
    args.insert(args.end(), tokens.begin(), tokens.end());
    args.emplace_back("--report");
    args.emplace_back("/tmp/f16-32/report.json");
    return args;
}

void replaceValue(std::vector<std::string>& args, const std::string& flag, const std::string& value) {
    const auto it = std::find(args.begin(), args.end(), flag);
    REQUIRE(it != args.end());
    *(it + 1) = value;
}

void removeOption(std::vector<std::string>& args, const std::string& flag, bool hasValue) {
    const auto it = std::find(args.begin(), args.end(), flag);
    REQUIRE(it != args.end());
    args.erase(it, it + (hasValue ? 2 : 1));
}

std::vector<std::string> noSortRig() {
    std::vector<std::string> args = rigBase("particles-pool", "600", "0", "600", false);
    return finish(args, {});
}

} // namespace

TEST_CASE("F16 32 g: particleOrderMode through the launcher") {
    LaunchOptions options;
    std::string   error;
    REQUIRE_MESSAGE(parseArgs(noSortRig(), options, error), error);
    CHECK(particleOrderMode(options) == ParticleOrderMode::Sorted); // F16 ticket 33b: owner decision E3, the staging of ticket 32 R2 is gone

    std::vector<std::string> on = rigBase("particles-pool", "600", "0", "600", true);
    LaunchOptions            sorted;
    REQUIRE_MESSAGE(parseArgs(finish(on, {}), sorted, error), error);
    CHECK(particleOrderMode(sorted) == ParticleOrderMode::Sorted);

    std::vector<std::string> off = finish(rigBase("particles-pool", "600", "0", "600", true), {});
    replaceValue(off, "--particle-sort", "off");
    LaunchOptions identity;
    REQUIRE_MESSAGE(parseArgs(off, identity, error), error);
    CHECK(particleOrderMode(identity) == ParticleOrderMode::Identity);
}

// ---- h: the graph pass ---------------------------------------------------------------------------------------------------------------------

namespace {

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

} // namespace

TEST_CASE("F16 32 h: the Particle order pass declaration") {
    rg::RenderGraph g;
    rg::BufferRef   pool = g.importBuffer("Particle pool current", {196608}, rg::ImportContentsDefined | rg::ImportOutput);
    rg::BufferRef   state = g.importBuffer("Particle state", {16}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef lists = g.importBuffer("Particle order lists", {69640}, rg::ImportContentsDefined | rg::ImportOutput);
    g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        pool = b.write(pool, rg::Usage::ShaderWrite, rg::StageDispatch);
        state = b.write(state, rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    const rg::BufferRef written = declareParticleOrderPass(g, pool, state, lists, {});
    REQUIRE(g.passes().size() == 2u);
    CHECK(written.valid());

    const int index = passIndex(g, "Particle order");
    REQUIRE(index >= 0);
    CHECK(std::string(f16::pass::kParticleOrder) == "Particle order");
    const rg::PassNode& p = g.passes()[static_cast<size_t>(index)];
    CHECK(p.type == rg::PassType::Compute);
    CHECK_FALSE(p.sideEffect); // F16 ticket 33b: the Transparency pass reads the list (the import is an output: never culled)
    REQUIRE(p.reads.size() == 2u);
    CHECK(p.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[0].stages == rg::StageDispatch);
    CHECK(p.reads[0].resource == pool.resource);
    CHECK(p.reads[1].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[1].stages == rg::StageDispatch);
    CHECK(p.reads[1].resource == state.resource);
    REQUIRE(p.writes.size() == 1u);
    CHECK(p.writes[0].usage == rg::Usage::ShaderWrite);
    CHECK(p.writes[0].stages == rg::StageDispatch);
    CHECK(p.writes[0].resource == written.resource);
    CHECK(p.profileShaders == std::vector<std::string>{"particle_order_clear", "particle_order_keys", "particle_order_count",
                                                       "particle_order_scan", "particle_order_write"});

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 position = c.position(static_cast<u32>(index));
    REQUIRE(position != ~0u);
    const rg::PassBarriers* pb = barriersAt(c, position);
    REQUIRE(pb != nullptr);
    bool found = false;
    for (const rg::Barrier& b : pb->barriers) {
        // Two adjacent compute passes share one encoder: the barrier is encoder scope (the engine's case; barrier_plan.h).
        if (b.scope != rg::BarrierScope::Encoder || b.afterStages != rg::StageDispatch || b.beforeStages != rg::StageDispatch) continue;
        const bool hasPool = std::find(b.resources.begin(), b.resources.end(), pool.resource) != b.resources.end();
        const bool hasState = std::find(b.resources.begin(), b.resources.end(), state.resource) != b.resources.end();
        if (hasPool && hasState) found = true;
    }
    CHECK(found);
}

TEST_CASE("F16 32 h: the Particle order pass after another encoder gets a queue barrier Dispatch to Dispatch") {
    rg::RenderGraph g;
    rg::BufferRef   pool = g.importBuffer("Particle pool current", {196608}, rg::ImportContentsDefined | rg::ImportOutput);
    rg::BufferRef   state = g.importBuffer("Particle state", {16}, rg::ImportContentsDefined | rg::ImportOutput);
    const rg::BufferRef lists = g.importBuffer("Particle order lists", {69640}, rg::ImportContentsDefined | rg::ImportOutput);
    g.addPass("Particle step", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        pool = b.write(pool, rg::Usage::ShaderWrite, rg::StageDispatch);
        state = b.write(state, rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    // A raster pass between the two: the order pass starts a new compute encoder.
    g.addPass("raster", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        (void)b.writeDepth(b.createTexture("depth", {rg::Format::Depth32Float, 64, 64, 1, 1, 1}), rg::LoadIntent::Clear);
        b.setSideEffect();
    }, {});
    (void)declareParticleOrderPass(g, pool, state, lists, {});
    const int index = passIndex(g, "Particle order");
    REQUIRE(index >= 0);
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 position = c.position(static_cast<u32>(index));
    REQUIRE(position != ~0u);
    const rg::PassBarriers* pb = barriersAt(c, position);
    REQUIRE(pb != nullptr);
    bool found = false;
    for (const rg::Barrier& b : pb->barriers) {
        if (b.scope != rg::BarrierScope::Queue || b.afterStages != rg::StageDispatch || b.beforeStages != rg::StageDispatch) continue;
        const bool hasPool = std::find(b.resources.begin(), b.resources.end(), pool.resource) != b.resources.end();
        const bool hasState = std::find(b.resources.begin(), b.resources.end(), state.resource) != b.resources.end();
        if (hasPool && hasState) found = true;
    }
    CHECK(found);
}

// ---- i: the layout --------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 i: the layout of Particle order lists") {
    const ParticleOrderLayout small = particleOrderLayout(4096u);
    CHECK(small.order == 0u);
    CHECK(small.keys == 16384u);
    CHECK(small.rank == 32768u);
    CHECK(small.hist == 49152u);
    CHECK(small.header == 65536u);
    CHECK(small.bytes == 69640u);
    const ParticleOrderLayout big = particleOrderLayout(65536u);
    CHECK(big.order == 0u);
    CHECK(big.keys == 262144u);
    CHECK(big.rank == 524288u);
    CHECK(big.hist == 786432u);
    CHECK(big.header == 1048576u);
    CHECK(big.bytes == 1052680u);
}

// ---- j: the orbit rig (the field; the camera arrives with the rig itself) --------------------------------------------------------------------

TEST_CASE("F16 32 j: the /orbit=1 field of particles-pool") {
    for (const char* good : {"particles-pool/orbit=1", "particles-pool/orbit=1/pause=1", "particles-pool/pause=1/orbit=1"})
        CHECK_MESSAGE(ParticleValidation::validScenario(good), good);
    for (const char* bad : {"particles-pool/orbit=0", "particles-pool/orbit", "particles-pool/orbit=1/orbit=1", "particles-pool-late/orbit=1",
                            "particles-budget/orbit=1"})
        CHECK_MESSAGE(!ParticleValidation::validScenario(bad), bad);
}

namespace {

bool near(const glm::vec3& a, const glm::vec3& b) { return glm::length(a - b) < 1e-5f; }

} // namespace

TEST_CASE("F16 32 j: the orbit camera") {
    glm::vec3 position(0.0f);
    glm::vec3 target(0.0f);
    ParticleValidation::orbitCamera(0, false, position, target);
    CHECK(near(position, glm::vec3(0.0f, 2.0f, 8.0f)));
    CHECK(near(target, glm::vec3(0.0f, 1.0f, 0.0f)));
    ParticleValidation::orbitCamera(150, false, position, target);
    CHECK(near(position, glm::vec3(8.0f, 2.0f, 0.0f)));
    ParticleValidation::orbitCamera(300, false, position, target);
    CHECK(near(position, glm::vec3(0.0f, 2.0f, -8.0f)));
    CHECK(near(target, glm::vec3(0.0f, 1.0f, 0.0f)));

    // The pause window: frames 400-430 give frame 400's camera, 431 gives 401's.
    glm::vec3 held(0.0f);
    glm::vec3 unused(0.0f);
    ParticleValidation::orbitCamera(400, true, held, unused);
    for (u32 f = 400; f <= 430; ++f) {
        ParticleValidation::orbitCamera(f, true, position, target);
        CHECK(near(position, held));
    }
    ParticleValidation::orbitCamera(431, true, position, target);
    ParticleValidation::orbitCamera(401, false, held, unused);
    CHECK(near(position, held));
    CHECK(ParticleValidation::orbitFrame(399, true) == 399u);
    CHECK(ParticleValidation::orbitFrame(500, false) == 500u);

    // The bench: a camera on the orbit rigs only (updates_ is the 0-based frame, 0 before the first update).
    ParticleValidation orbit("particles-pool/orbit=1");
    glm::vec3 p(0.0f);
    glm::vec3 t(0.0f);
    bool      cut = true;
    CHECK(orbit.scriptedCamera(0.0, p, t, cut));
    CHECK_FALSE(cut);
    CHECK(near(p, glm::vec3(0.0f, 2.0f, 8.0f)));
    ParticleValidation plain("particles-pool");
    CHECK_FALSE(plain.scriptedCamera(0.0, p, t, cut));
    ParticleValidation paused("particles-pool/pause=1");
    CHECK_FALSE(paused.scriptedCamera(0.0, p, t, cut));

    // The CPU run does not depend on the camera.
    const ParticleRigRun a = runParticleRig("particles-pool/orbit=1", 600);
    const ParticleRigRun b = runParticleRig("particles-pool", 600);
    REQUIRE(a.pool.size() == b.pool.size());
    CHECK(std::memcmp(a.pool.data(), b.pool.data(), a.pool.size() * sizeof(GPUParticle)) == 0);
}

// ---- k: the launcher ---------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 32 k: the launcher accepts the rig commands") {
    struct Rig {
        const char*              name;
        std::vector<std::string> args;
        ParticleOrderMode        mode;
    };
    auto orbit = [](const std::vector<std::string>& tokens = {}) {
        return finish(rigBase("particles-pool/orbit=1", "600", "0", "60", true), tokens);
    };
    std::vector<Rig> rigs;
    rigs.push_back({"orbit", orbit(), ParticleOrderMode::Sorted});
    rigs.push_back({"still", finish(rigBase("particles-pool/orbit=1/pause=1", "630", "0", "10", true), {}), ParticleOrderMode::Sorted});
    rigs.push_back({"overflow", orbit({"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}), ParticleOrderMode::Sorted});
    rigs.push_back({"apple9", orbit({"--force-family", "apple9"}), ParticleOrderMode::Sorted});
    {
        std::vector<std::string> rt = orbit();
        replaceValue(rt, "--rt", "on");
        rigs.push_back({"rt", rt, ParticleOrderMode::Sorted});
    }
    rigs.push_back({"async", orbit({"--debug-async-compute"}), ParticleOrderMode::Sorted});
    rigs.push_back({"transients", orbit({"--debug-graph-transients"}), ParticleOrderMode::Sorted});
    rigs.push_back({"late", finish(rigBase("particles-pool-late", "472", "128", "1", true), {}), ParticleOrderMode::Sorted});
    {
        std::vector<std::string> lateAsync = finish(rigBase("particles-pool-late", "472", "128", "60", true), {});
        removeOption(lateAsync, "--pipeline-sync", false);
        rigs.push_back({"late-async", lateAsync, ParticleOrderMode::Sorted});
    }
    {
        std::vector<std::string> budget = finish(rigBase("particles-budget", "384", "128", "300", true), {});
        replaceValue(budget, "--resolution", "1920x1080");
        replaceValue(budget, "--particle-capacity", "65536");
        rigs.push_back({"budget", budget, ParticleOrderMode::Sorted});
    }
    {
        std::vector<std::string> off = finish(rigBase("particles-pool", "600", "0", "600", true), {"--dump-graph", "/tmp/f16-32/graph.dot"});
        replaceValue(off, "--particle-sort", "off");
        rigs.push_back({"sort-off", off, ParticleOrderMode::Identity});
    }
    {
        std::vector<std::string> def = finish(rigBase("particles-pool", "600", "0", "600", true), {"--dump-graph", "/tmp/f16-32/graph.dot"});
        removeOption(def, "--particle-sort", true);
        rigs.push_back({"default", def, ParticleOrderMode::Sorted}); // F16 ticket 33b: sorting is on by default (owner decision E3)
    }
    for (const Rig& rig : rigs) {
        CAPTURE(rig.name);
        LaunchOptions options;
        std::string   error;
        const bool    ok = parseArgs(rig.args, options, error);
        CHECK_MESSAGE(ok, error);
        if (ok) {
            CHECK(options.debugParticles != 0u);
            CHECK(particleOrderMode(options) == rig.mode);
        }
    }
}

// ---- l: the dump ---------------------------------------------------------------------------------------------------------------------------

namespace {

std::vector<unsigned char> bytesOf(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("F16 32 l: the order dump") {
    const fs::path folder = fs::temp_directory_path() / "f16-32-order-dump-test";
    fs::remove_all(folder);
    std::string error;
    const std::vector<u32> words{1u, 0x01020304u, 0xffffffffu};
    REQUIRE(writeParticleOrderDump(folder.string(), "order-7", words, error));
    CHECK(error.empty());
    const std::vector<unsigned char> expected{1, 0, 0, 0, 4, 3, 2, 1, 255, 255, 255, 255};
    CHECK(bytesOf(folder / "order-7.bin") == expected);

    REQUIRE(writeParticleOrderDump(folder.string(), "order-8", std::span<const u32>{}, error));
    REQUIRE(fs::exists(folder / "order-8.bin"));
    CHECK(fs::file_size(folder / "order-8.bin") == 0u);

    // An unwritable directory: a path below a regular file.
    const fs::path blocker = folder / "blocker";
    {
        std::ofstream out(blocker, std::ios::binary);
        out << "x";
    }
    std::string failure;
    CHECK_FALSE(writeParticleOrderDump((blocker / "sub").string(), "order-9", words, failure));
    CHECK(failure.rfind("cannot create ", 0) == 0);
    fs::remove_all(folder);
}

// ---- d: the kernel text ---------------------------------------------------------------------------------------------------------------------

namespace {

std::string readFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Local copy of 31b's stripper: removes comments, string and character literals and preprocessor lines.
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool   lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

std::vector<std::string> identifiers(const std::string& code) {
    std::vector<std::string> ids;
    std::string              current;
    for (const char c : code) {
        if (isIdentChar(c)) {
            current += c;
        } else if (!current.empty()) {
            ids.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) ids.push_back(current);
    return ids;
}

std::string collapse(const std::string& s) {
    std::string out;
    bool        space = false;
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            space = !out.empty();
            continue;
        }
        if (space) out += ' ';
        space = false;
        out += c;
    }
    return out;
}

// The stripped, collapsed text from the first `kernel void` to the end.
std::string kernelText(const std::string& source) {
    const std::string code = stripNonCode(source);
    const size_t      at = code.find("kernel void");
    return at == std::string::npos ? std::string() : collapse(code.substr(at));
}

// The pinned text of brief 32 item 3 (comments omitted: the comparison is on the stripped code).
constexpr const char* kPinned = R"METAL(
kernel void particle_order_clear(constant GPUParticleParams& p [[buffer(0)]], device uint* hist [[buffer(6)]],
                                 device uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    const uint groupCount = (p.capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    if (tid < groupCount * PARTICLE_SORT_SLICES) hist[tid] = 0u;
    if (tid == 0u) {
        header[PARTICLE_ORDER_HEADER_MIN] = 0xffffffffu;
        header[PARTICLE_ORDER_HEADER_MAX] = 0u;
    }
}

kernel void particle_order_keys(constant GPUParticleParams& p [[buffer(0)]], const device GPUParticle* pool [[buffer(1)]],
                                const device uint* state [[buffer(2)]], device uint* keys [[buffer(4)]],
                                device atomic_uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    const bool valid = tid < alive;
    const uint key   = valid ? particleOrderKey(pool[tid], p) : 0u;
    if (valid) keys[tid] = key;
    const uint lo = simd_min(valid ? key : 0xffffffffu);
    const uint hi = simd_max(valid ? key : 0u);
    if (lane == 0u && lo <= hi) {
        atomic_fetch_min_explicit(&header[PARTICLE_ORDER_HEADER_MIN], lo, memory_order_relaxed);
        atomic_fetch_max_explicit(&header[PARTICLE_ORDER_HEADER_MAX], hi, memory_order_relaxed);
    }
}

kernel void particle_order_count(constant GPUParticleParams& p [[buffer(0)]], const device uint* state [[buffer(2)]],
                                 const device uint* keys [[buffer(4)]], device uint* rank [[buffer(5)]],
                                 device atomic_uint* hist [[buffer(6)]], const device uint* header [[buffer(7)]],
                                 uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint slices[1024];
    const uint alive  = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    const uint keyMin = header[PARTICLE_ORDER_HEADER_MIN];
    const uint shift  = particleSliceShift(keyMin, header[PARTICLE_ORDER_HEADER_MAX], p.sortSlices);
    const uint s      = tid < alive ? particleSlice(keys[tid], keyMin, shift) : PARTICLE_ORDER_NO_SLICE;
    slices[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < alive) {
        uint r = 0u;
        for (uint j = 0u; j < lid && j < 1024u; ++j) r += slices[j] == s ? 1u : 0u;
        rank[tid] = r;
        atomic_fetch_add_explicit(&hist[gid * PARTICLE_SORT_SLICES + s], 1u, memory_order_relaxed);
    }
}

kernel void particle_order_scan(constant GPUParticleParams& p [[buffer(0)]], device uint* hist [[buffer(6)]],
                                device uint* header [[buffer(7)]], uint t [[thread_position_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    const uint groupCount = (p.capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
    const uint s          = PARTICLE_SORT_SLICES - 1u - t;
    uint total            = 0u;
    for (uint g = 0u; g < groupCount && g < PARTICLE_MAX_GROUPS; ++g) {
        const uint h = hist[g * PARTICLE_SORT_SLICES + s];
        hist[g * PARTICLE_SORT_SLICES + s] = total;
        total += h;
    }
    const uint excl = simd_prefix_exclusive_sum(total);
    if (lane == 31u) sums[sg] = excl + total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[lane] = simd_prefix_exclusive_sum(sums[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    header[PARTICLE_ORDER_HEADER_BASE + s] = sums[sg] + excl;
}

kernel void particle_order_write(constant GPUParticleParams& p [[buffer(0)]], const device uint* state [[buffer(2)]],
                                 device uint* order [[buffer(3)]], const device uint* keys [[buffer(4)]],
                                 const device uint* rank [[buffer(5)]], const device uint* hist [[buffer(6)]],
                                 const device uint* header [[buffer(7)]], uint tid [[thread_position_in_grid]],
                                 uint gid [[threadgroup_position_in_grid]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    if (tid >= alive) return;
    const uint keyMin = header[PARTICLE_ORDER_HEADER_MIN];
    const uint shift  = particleSliceShift(keyMin, header[PARTICLE_ORDER_HEADER_MAX], p.sortSlices);
    const uint s      = particleSlice(keys[tid], keyMin, shift);
    const uint pos    = header[PARTICLE_ORDER_HEADER_BASE + s] + hist[gid * PARTICLE_SORT_SLICES + s] + rank[tid];
    if (pos < alive) order[pos] = tid;
}
)METAL";

// Item 3's rules on the stripped file.
std::vector<std::string> orderViolations(const std::string& source) {
    const std::string        code = stripNonCode(source);
    std::vector<std::string> found;
    if (code.find('/') != std::string::npos) found.emplace_back("operator /");
    const std::vector<std::string> ids = identifiers(code);
    for (const char* word : {"float", "half", "double", "fast", "precise", "while", "do"})
        if (std::find(ids.begin(), ids.end(), word) != ids.end()) found.push_back(std::string("word ") + word);
    for (const char* field : {"position", "velocity", "age", "lifetime", "size"}) {
        const std::regex access(std::string("\\.[ \\t\\r\\n]*") + field + "\\b");
        if (std::regex_search(code, access)) found.push_back(std::string("field .") + field);
    }
    if (std::count(ids.begin(), ids.end(), "for") != 2) found.emplace_back("the number of for loops is not 2");
    std::vector<std::string> names;
    const std::regex         declaration("kernel[ \\t\\r\\n]+void[ \\t\\r\\n]+([A-Za-z0-9_]+)");
    for (auto it = std::sregex_iterator(code.begin(), code.end(), declaration); it != std::sregex_iterator(); ++it) names.push_back((*it)[1]);
    if (names != std::vector<std::string>{"particle_order_clear", "particle_order_keys", "particle_order_count", "particle_order_scan",
                                          "particle_order_write"})
        found.emplace_back("the kernel names");
    // No return before the simd_* calls of keys and scan: every lane reaches them.
    for (const char* kernel : {"particle_order_keys", "particle_order_scan"}) {
        const size_t begin = code.find(std::string("kernel void ") + kernel);
        if (begin == std::string::npos) continue;
        const size_t end = code.find("kernel void ", begin + 1);
        const std::string body = code.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        const size_t      simd = body.find("simd_");
        const size_t      ret = body.find("return");
        if (simd == std::string::npos || (ret != std::string::npos && ret < simd)) found.push_back(std::string("return before simd in ") + kernel);
    }
    return found;
}

} // namespace

TEST_CASE("F16 32 d: the kernel text is the brief's, and obeys the kernel rules") {
    const std::string source = readFile(fs::path(PHOSPHOR_SOURCE_DIR) / "shaders/particle_order.metal");
    REQUIRE_FALSE(source.empty());
    const std::string pinned = collapse(stripNonCode(kPinned));
    CHECK(kernelText(source) == pinned);
    const std::vector<std::string> found = orderViolations(source);
    for (const std::string& violation : found) MESSAGE("shaders/particle_order.metal: " << violation);
    CHECK(found.empty());

    // Canaries: a changed histogram index, a division and a float are each flagged.
    std::string        wrongHist = source;
    const std::string  from = "+ hist[gid * PARTICLE_SORT_SLICES + s] + rank";
    const size_t       at = wrongHist.find(from);
    REQUIRE(at != std::string::npos);
    wrongHist.replace(at, from.size(), "+ hist[s] + rank");
    CHECK(kernelText(wrongHist) != pinned);
    CHECK_FALSE(orderViolations(source + "\nstatic uint canary(uint a) { return a / 2u; }\n").empty());
    CHECK_FALSE(orderViolations(source + "\nstatic float canary;\n").empty());
}
