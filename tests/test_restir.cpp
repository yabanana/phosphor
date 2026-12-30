#include "support/source_text.h"
#include <doctest/doctest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/history_registry.h"
#include "renderer/light_sampling.h"

using namespace metal;
using namespace phosphor;

namespace {
// The parameters as MSL declares them: their GPU addresses are pointers.
struct DiParams : GPUDIParams {
    const GPUMaterialExtRecord* materialExtensions = nullptr;
    const float4* vertexColors = nullptr;
};
constant uint GI_SLOT_ESCAPED = ~0u; // of shaders/gi_common.h
} // namespace

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // the shaders define more functions than the tests call
#pragma clang diagnostic ignored "-Wunknown-attributes"
#define GPUDIParams DiParams
#define GPUVertexColorPtr const float4*
#include "restir_di.metal"
#include "restir_gi.metal"
#undef GPUDIParams
#undef GPUVertexColorPtr
#pragma clang diagnostic pop

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN(), kInfinity = std::numeric_limits<float>::infinity();

// ---------------------------------------------------------------------------------------------------------------------
// Direct light
// ---------------------------------------------------------------------------------------------------------------------

// A receiver at the origin that faces +Z and is seen from there.
GPUDISurface receiver() {
    GPUDISurface s{};
    s.depth = 4; s.geometricNormal[2] = s.shadingNormal[2] = s.viewDirection[2] = 1;
    s.roughness = 1; s.albedo[0] = s.albedo[1] = s.albedo[2] = 1;
    s.instanceSlot = 5; s.instanceGeneration = 8; s.materialRevision = 9; s.valid = 1;
    return s;
}
constexpr float kFloor = 1e-6f;
constexpr u32   kEpoch = 7; // not 0, so that a reservoir that does not get the epoch of its frame is not reused
float targetOf(const GPUSampledLight& light) {
    return diTarget(receiver(), diSampleLight(light, float2(0.5f), float3(0)), kFloor, {});
}
// A lamp above the receiver whose target there is `target`.
GPUSampledLight lamp(u32 id, float target) {
    GPUSampledLight l{};
    l.id = id; l.generation = 3; l.type = LIGHT_POINT; l.position[2] = 2; l.range = 1e8f;
    l.emission[0] = l.emission[1] = l.emission[2] = 1;
    const float scale = target / targetOf(l);
    for (float& e : l.emission) e = scale;
    return l;
}
// The proposal of the lamp `id`, which is also its index.
GPUDIReservoir proposal(u32 id, float target) {
    GPUDIReservoir r{};
    r.lightIndex = r.lightID = id; r.lightGeneration = 3; r.u = 0.2f; r.v = 0.7f; r.target = target;
    return r;
}
bool chosen(const GPUDIReservoir& r) { return r.valid; }
u32 errors(const GPUDIReservoir& r) { return r.pad[0]; }
// One reservoir of `count` equal proposals of the lamp `id`, finalised.
GPUDIReservoir proposals(u32 id, float target, float weight, u32 count) {
    GPUDIReservoir r{};
    r.historyEpoch = kEpoch;
    diStream(r, proposal(id, target), weight * float(count), count, 0);
    diFinalize(r);
    return r;
}

// The host side of the resampling kernels over one image. Without lights every candidate is empty.
struct Image {
    DiParams p{};
    std::vector<GPUSampledLight> lights;
    std::vector<GPUAliasEntry> alias;
    std::vector<GPUDISurface> surfaces, previousSurfaces;
    std::vector<GPUDIReservoir> fresh, history, output;
    std::vector<float4> motion;
    std::vector<uint> ranks{0};

    Image(uint width, uint height, std::vector<GPUSampledLight> set) : lights(std::move(set)) {
        const uint count = width * height;
        p.width = width; p.height = height; p.lightCount = uint(lights.size()); p.historyEpoch = kEpoch;
        p.candidateCount = 4; p.spatialCount = 4; p.spatialRadius = 2; p.maxHistoryM = 64;
        p.flags = DI_ENABLE_TEMPORAL | DI_ENABLE_SPATIAL | DI_USE_STBN;
        p.stbnWidth = p.stbnHeight = p.stbnFrames = p.stbnDimensions = 1;
        p.depthRelativeThreshold = 0.02f; p.normalThreshold = 0.95f; p.targetFloor = kFloor;
        std::vector<double> weights;
        for (const auto& l : lights) weights.push_back(di::powerWeight(l));
        alias = di::aliasTable(weights);
        surfaces.assign(count, receiver());
        previousSurfaces = surfaces;
        fresh.resize(count); history.resize(count); output.resize(count);
        motion.assign(count, float4(0));
    }
    void candidates() {
        for (uint i = 0; i < fresh.size(); ++i)
            restir_di_candidates(p, surfaces.data(), lights.data(), alias.data(), fresh.data(), ranks.data(), nullptr, nullptr, nullptr,
                                 nullptr, i);
    }
    void temporal() {
        for (uint i = 0; i < output.size(); ++i)
            restir_di_temporal(p, surfaces.data(), lights.data(), fresh.data(), history.data(), previousSurfaces.data(), output.data(),
                               ranks.data(), nullptr, nullptr, nullptr, {motion.data(), p.width}, nullptr, i);
    }
    void spatial(const std::vector<GPUDIReservoir>& input) {
        for (uint i = 0; i < output.size(); ++i)
            restir_di_spatial(p, surfaces.data(), lights.data(), input.data(), output.data(), ranks.data(), nullptr, nullptr, nullptr,
                              nullptr, i);
    }
};

TEST_CASE("F11 RIS normalization counts zero contribution proposals and detects missing M") {
    // Exhaustively average all two-proposal streams and reservoir-selection
    // outcomes. Independent discrete integral is 0+10, including dark support.
    const std::array<double, 2> f{0, 10}, pHat{0.1, 10}, q{0.5, 0.5};
    double expectation = 0, wrongNormalization = 0;
    for (u32 a = 0; a < 2; ++a) for (u32 b = 0; b < 2; ++b) {
        const double wa = pHat[a] / q[a], wb = pHat[b] / q[b], total = wa + wb;
        for (u32 selected = 0; selected < 2; ++selected) {
            GPUDIReservoir r{};
            diStream(r, proposal(a, float(pHat[a])), float(wa), 1, 0);
            diStream(r, proposal(b, float(pHat[b])), float(wb), 1, selected == 1 ? 0 : 0.999999f);
            diFinalize(r);
            REQUIRE(chosen(r));
            CHECK(r.M == 2);
            const double probability = q[a] * q[b] * (selected == 0 ? wa : wb) / total;
            const u32 light = selected == 0 ? a : b;
            CHECK(r.lightID == light);
            expectation += probability * f[light] * r.normalization;
            wrongNormalization += probability * f[light] * r.normalization * r.M;
        }
    }
    CHECK(expectation == doctest::Approx(10).epsilon(1e-5));
    CHECK(wrongNormalization == doctest::Approx(20).epsilon(1e-5)); // negative control MUST disagree
}

TEST_CASE("F11 merging re-evaluates target at receiver and preserves W with capped multiplicity") {
    Image image(1, 1, {lamp(0, 8)});
    image.p.maxHistoryM = 3;
    image.history[0] = proposals(0, 4, 4, 10); // its target was 4 where it was drawn
    CHECK(image.history[0].normalization == doctest::Approx(1));
    image.temporal();
    const auto& r = image.output[0];
    REQUIRE(chosen(r));
    CHECK(r.M == 3);
    CHECK(r.target == doctest::Approx(8));
    CHECK(r.weightSum == doctest::Approx(24));
    CHECK(r.normalization == doctest::Approx(1));
    // Wrong formula using the source target would yield 0.5 instead of 1.
    CHECK(4 * image.history[0].normalization * 3 / (3 * 8) == doctest::Approx(0.5));
}

TEST_CASE("F11 reservoir input rejects NaN overflow and invalid random without corrupting stream") {
    GPUDIReservoir r{};
    const auto c = proposal(0, 1);
    diStream(r, c, kInfinity, 1, 0.5f);
    diStream(r, c, -1, 1, 0.5f);
    diStream(r, c, 1, 1, 1);
    diStream(r, c, 1, 0, 0.5f);
    CHECK(r.M == 0); CHECK(r.weightSum == 0);
    CHECK(errors(r) == DI_ERROR_WEIGHT);
    r = {};
    diStream(r, c, 1, 1, 0);
    CHECK(errors(r) == 0);
    r.M = ~0u;
    diStream(r, c, 1, 1, 0);
    CHECK(r.weightSum == 1);
    CHECK(errors(r) == DI_ERROR_WEIGHT);
    // The reservoir keeps its error, so nothing it holds is used.
    diFinalize(r);
    CHECK_FALSE(chosen(r));

    // A sum that overflows is an error and leaves the stream as it was: the state check reads the stored sum.
    r = {};
    diStream(r, c, 3e38f, 1, 0);
    CHECK_FALSE(diStream(r, c, 3e38f, 1, 0));
    CHECK(r.M == 1);
    CHECK(r.weightSum == 3e38f);
    CHECK(errors(r) == DI_ERROR_WEIGHT);

    // A lamp so near that its radiance overflows at the receiver.
    Image image(1, 1, {lamp(0, 1)});
    image.lights[0].position[2] = 1e-3f;
    for (float& e : image.lights[0].emission) e = 3e38f;
    image.history[0] = proposals(0, 1, 1, 1);
    image.temporal();
    CHECK(errors(image.output[0]) == DI_ERROR_WEIGHT);
    CHECK(image.output[0].M == 0);
}

TEST_CASE("F11 history rejects deleted lights, other epochs and mismatched geometry") {
    // The history is accepted as it is and refused after any one of the changes.
    const auto merged = [](auto change) {
        Image image(1, 1, {lamp(0, 1)});
        image.fresh[0] = proposals(0, 1, 1, 4);
        image.history[0] = proposals(0, 1, 1, 16);
        change(image);
        image.temporal();
        CHECK(errors(image.output[0]) == 0);
        return image.output[0].M;
    };
    CHECK(merged([](Image&) {}) == 20);
    CHECK(merged([](Image& i) { i.p.flags |= DI_RESET_HISTORY; }) == 4);
    CHECK(merged([](Image& i) { ++i.lights[0].generation; }) == 4);
    CHECK(merged([](Image& i) { ++i.lights[0].id; }) == 4);
    CHECK(merged([](Image& i) { i.p.lightCount = 0; }) == 4);
    CHECK(merged([](Image& i) { ++i.p.historyEpoch; }) == 4);
    // Every surface carries the epoch of its frame.
    CHECK(merged([](Image& i) { ++i.surfaces[0].materialRevision; }) == 4);
    CHECK(merged([](Image& i) { ++i.surfaces[0].instanceGeneration; }) == 4);
    CHECK(merged([](Image& i) { ++i.surfaces[0].instanceSlot; }) == 4);
    CHECK(merged([](Image& i) { i.previousSurfaces[0].valid = 0; }) == 4);
    CHECK(merged([](Image& i) { i.surfaces[0].depth += 1; }) == 4);
    CHECK(merged([](Image& i) { i.surfaces[0].geometricNormal[2] = -1; }) == 4);
    CHECK(merged([](Image& i) { i.surfaces[0].position[2] = 0.2f; }) == 4);
    CHECK(merged([](Image& i) { i.surfaces[0].position[0] = kNaN; }) == 4);
    // A black history is counted. One that also has an error is not black, and neither is one whose weight overflowed.
    CHECK(merged([](Image& i) { i.history[0] = proposals(~0u, 0, 0, 16); }) == 20);
    CHECK(merged([](Image& i) { i.history[0] = proposals(~0u, 0, 0, 16); --i.history[0].historyEpoch; }) == 4);
    CHECK(merged([](Image& i) { i.history[0] = proposals(~0u, 0, 0, 16); i.history[0].pad[0] = DI_ERROR_ALIAS; }) == 4);
    CHECK(merged([](Image& i) { i.history[0] = proposals(0, 1e-10f, 1e29f, 16); }) == 4);

    // A neighbour may be another instance.
    Image image(2, 1, {lamp(0, 1)});
    ++image.surfaces[1].instanceGeneration;
    CHECK(diCompatible(image.surfaces[0], image.surfaces[1], image.p, false));
    CHECK_FALSE(diCompatible(image.surfaces[0], image.surfaces[1], image.p, true));
    image.spatial({proposals(0, 1, 1, 4), proposals(0, 1, 1, 4)});
    CHECK(image.output[0].M + image.output[1].M > 8);
}

TEST_CASE("F11 motion history uses input pixels and rejects invalid reprojection") {
    // Every history pixel holds another number of black proposals, so the merged count names the pixel that was read.
    Image image(8, 4, {});
    for (u32 i = 0; i < 32; ++i) image.history[i] = proposals(0, 0, 0, i + 1);
    const auto read = [&](u32 x, u32 y, float motionX, float motionY) {
        const u32 index = y * 8 + x;
        image.motion.assign(32, float4(0));
        image.motion[index] = float4(motionX, motionY, 0, 0);
        image.temporal();
        return int(image.output[index].M) - 1; // -1: none
    };
    CHECK(read(3, 2, 1, -1) == 12);
    CHECK(read(3, 2, -0.49f, 0) == 19);
    CHECK(read(3, 2, -0.51f, 0) == 18);
    CHECK(read(0, 0, -1, 0) == -1);
    CHECK(read(7, 3, 1, 0) == -1);
    CHECK(read(3, 2, kNaN, 0) == -1);
    CHECK(read(3, 2, 0, kInfinity) == -1);
}

// Whatever raises the epoch also makes the frame drop its history, and the surfaces carry the epoch.
TEST_CASE("the epoch of the direct-light history covers the scene, its light and geometry") {
    const auto host = test::source::compactCode("src/platform/metal/direct_lighting_passes.cpp");
    CHECK(test::source::eachOnce(host, {
        "if(emissiveDomain.update(lightScene.emitters,scene.worldMatrices()))++sceneSignal;",
        "if(s.stats().structure||s.materialsChanged())++sceneSignal;",
        "constu64revision=f.scene+sceneSignal+(rt?rt->geometryRevision():0)+lightScene.revision;",
        "history.begin(f.view,{f.width,f.height,f.backingWidth,f.backingHeight},revision,f.cut,f.reset);",
        "params.historyEpoch=history.get(f.view).generation;",
        "|(decision.reset?DI_RESET_HISTORY:0u);",
    }));
    // The denoiser compares the surfaces of two frames, so both passes that write them carry the epoch.
    CHECK(test::source::countOf(test::source::compactCode("shaders/visibility_resolve.metal"), "guide.materialRevision=di.historyEpoch;") == 1);
    CHECK(test::source::countOf(test::source::compactCode("shaders/lighting_guides.metal"), "out.materialRevision=p.historyEpoch;") == 1);
}

TEST_CASE("F11 valid empty proposal histories preserve Bernoulli mean and detect drop-zero bias") {
    double correct = 0, oldRule = 0;
    for (const bool a : {false, true}) for (const bool b : {false, true}) {
        Image image(1, 1, {lamp(0, 1)});
        const auto sample = [](bool positive) { return positive ? proposals(0, 1, 1, 1) : proposals(~0u, 0, 0, 1); };
        image.fresh[0] = sample(a);
        image.history[0] = sample(b);
        image.temporal();
        correct += image.output[0].normalization / 4.0;
        oldRule += (chosen(image.history[0]) ? image.output[0] : image.fresh[0]).normalization / 4.0;
    }
    CHECK(correct == doctest::Approx(0.5)); CHECK(oldRule == doctest::Approx(0.625));
}

TEST_CASE("F11 poisoned empty history is not a counted zero proposal") {
    GPUDIReservoir r{};
    r.historyEpoch = kEpoch;
    diStream(r, {}, 0, 1, 0);
    r.target = kNaN;
    diFinalize(r);
    CHECK_FALSE(chosen(r)); CHECK(errors(r) != 0);
    Image image(1, 1, {lamp(0, 1)});
    image.history[0] = r;
    image.temporal();
    CHECK(image.output[0].M == 0);
}

TEST_CASE("a light whose weight overflowed stays unusable when more proposals make its quotient finite") {
    Image image(1, 1, {lamp(0, 1)});
    image.fresh[0] = proposals(0, 1e-10f, 1e29f, 1);
    CHECK_FALSE(chosen(image.fresh[0]));
    CHECK(errors(image.fresh[0]) == 0);
    image.history[0] = proposals(~0u, 0, 0, 64);
    image.temporal();
    const auto& r = image.output[0];
    CHECK(r.M == 65);
    CHECK(r.weightSum == 1e29f);
    CHECK(std::isfinite(r.weightSum / float(r.M) / 1e-10f));
    CHECK_FALSE(chosen(r));
    CHECK(r.normalization == 0);
}

TEST_CASE("a proposal on a black or degenerate light is counted, a corrupt light table is an error") {
    Image image(1, 1, {lamp(0, 1), lamp(1, 1)});
    image.lights[0].type = DI_LIGHT_RECTANGLE; // without area
    for (float& e : image.lights[1].emission) e = 0;
    image.candidates();
    CHECK(image.fresh[0].M == image.p.candidateCount);
    CHECK(errors(image.fresh[0]) == 0);
    for (auto& entry : image.alias) entry.selectionPdf = 0;
    image.candidates();
    CHECK(errors(image.fresh[0]) == DI_ERROR_ALIAS);
    CHECK_FALSE(chosen(image.fresh[0]));
}

TEST_CASE("a pixel without a receiver keeps no reservoir") {
    Image image(4, 4, {lamp(0, 1)});
    image.surfaces[5].valid = 0;
    image.candidates();
    image.history = image.fresh;
    image.history[5] = image.fresh[0];
    image.temporal();
    CHECK(image.output[5].M == 0); CHECK_FALSE(chosen(image.output[5]));
    CHECK(image.output[6].M == 2 * image.p.candidateCount);
    const auto temporal = image.output;
    image.spatial(temporal);
    CHECK(image.output[5].M == 0); CHECK_FALSE(chosen(image.output[5]));
    CHECK(image.output[6].M > temporal[6].M);
}

TEST_CASE("a pixel merges a neighbour once and never itself, and stores a finalised reservoir") {
    Image image(2, 1, {lamp(0, 2)});
    u32 merged = 0;
    for (u32 frame = 0; frame < 64; ++frame) {
        image.p.frameIndex = frame;
        image.spatial({proposals(0, 1, 1, 4), proposals(0, 1, 1, 8)});
        const auto &a = image.output[0], &b = image.output[1];
        CAPTURE(frame);
        REQUIRE((a.M == 4 || a.M == 12)); REQUIRE((b.M == 8 || b.M == 12));
        merged += a.M == 12;
        for (const auto& r : image.output) REQUIRE(r.normalization == doctest::Approx(double(r.weightSum) / r.M / r.target));
    }
    CHECK(merged > 0);
}

TEST_CASE("without a mask every pixel draws white noise of its own") {
    // bench/f9_spike/s8_engine_di.cpp runs the light walk without one.
    DiParams p{};
    const std::vector<uint> ranks(64);
    std::vector<float> drawn;
    for (uint x = 0; x < ranks.size(); ++x) drawn.push_back(diRandom(uint2(x, 0), 40, p, ranks.data()));
    std::ranges::sort(drawn);
    CHECK(drawn.front() >= 0);
    CHECK(drawn.back() < 1);
    CHECK(std::ranges::adjacent_find(drawn) == drawn.end());
}

TEST_CASE("rf.24.static_history_has_no_period") {
    // Static image after a reset: each pixel merges its own history, then its neighbours, and every pixel is as old as the others.
    constexpr u32 side = 4, frames = 70;
    Image image(side, side, {lamp(0, 1)});
    std::vector<GPUDIReservoir> temporal;
    for (u32 frame = 0; frame < frames; ++frame) {
        image.p.frameIndex = frame;
        image.candidates();
        image.temporal();
        temporal = image.output;
        CAPTURE(frame);
        // Equal weights: only M depends on what the history rules accept.
        for (const auto& r : temporal)
            REQUIRE(r.M == image.p.candidateCount + std::min(frame * image.p.candidateCount, image.p.maxHistoryM));
        image.spatial(temporal);
        for (const auto& r : image.output) REQUIRE((r.M - temporal[0].M) % std::min(temporal[0].M, image.p.maxHistoryM) == 0);
        image.history = temporal;
    }
}

TEST_CASE("rf.24.m_cap_bounds_old_mass") {
    // A saturated history keeps its old sample through 40 frames of fresh proposals of equal target. Each merge counts
    // at most cap old proposals, so the probability of that path falls geometrically.
    constexpr u32 cap = 64, fresh = 8, frames = 40;
    Image image(1, 1, {lamp(0, 1), lamp(1, 1)});
    image.p.maxHistoryM = cap;
    const float target = targetOf(image.lights[0]);
    image.history[0] = proposals(1, target, target, cap);
    double survival = 1;
    for (u32 frame = 0; frame < frames; ++frame) {
        GPUDIReservoir r{};
        r.historyEpoch = kEpoch;
        diStream(r, proposal(0, target), target * fresh, fresh, 0);
        const double freshWeight = r.weightSum;
        diMerge(r, image.history[0], receiver(), image.lights[1], image.p, 0, nullptr, nullptr, nullptr, {});
        survival *= (r.weightSum - freshWeight) / r.weightSum;
        diFinalize(r);
        REQUIRE(r.lightID == 1);
        image.history[0] = r;
    }
    CHECK(survival == doctest::Approx(std::pow(double(cap) / (cap + fresh), frames)).epsilon(1e-5));

    image.history[0] = proposals(~0u, 0, 0, 3 * cap);
    image.temporal();
    CHECK(image.output[0].M == cap);
}

TEST_CASE("rf.24.iid_reuse_stays_unbiased") {
    // Five frames, one fresh proposal/frame with weights1 or3, equal probability.
    // Same receiver/support, capM2. The scalar integral is exactly2.
    // Enumerate ALL proposal and selection outcomes, no random seed.
    // Negative control: a history dropped only when its old sample won is biased,
    // 182666318/91265265 instead of2 at frame4.
    Image image(1, 1, {lamp(0, 0.5f), lamp(1, 1.5f)});
    image.p.maxHistoryM = 2;
    const auto expectation = [&](bool dropAfterOldWins) {
        struct State { GPUDIReservoir r; double probability; bool drop; };
        std::vector<State> states{{{}, 1.0, false}};
        for (u32 frame = 0; frame < 5; ++frame) {
            std::vector<State> next;
            for (const auto& state : states) for (const u32 light : {0u, 1u}) {
                const float weight = light ? 3 : 1;
                const auto fresh = proposals(light, weight * 0.5f, weight, 1);
                if (!state.r.M || state.drop) { next.push_back({fresh, state.probability * 0.5, false}); continue; }
                const u32 m = std::min(state.r.M, 2u);
                const double oldWeight = double(state.r.target) * state.r.normalization * m;
                const double chooseOld = oldWeight / (oldWeight + weight);
                for (const bool selectedOld : {false, true}) {
                    auto merged = fresh;
                    diMerge(merged, state.r, receiver(), image.lights[state.r.lightIndex], image.p, selectedOld ? 0 : 0.999999f, nullptr,
                            nullptr, nullptr, {});
                    diFinalize(merged);
                    next.push_back({merged, state.probability * 0.5 * (selectedOld ? chooseOld : 1 - chooseOld), dropAfterOldWins && selectedOld});
                }
            }
            states = std::move(next);
        }
        double mean = 0, probability = 0;
        for (const auto& state : states) { mean += state.probability * state.r.target * state.r.normalization; probability += state.probability; }
        CHECK(probability == doctest::Approx(1)); return mean;
    };
    CHECK(expectation(false) == doctest::Approx(2).epsilon(1e-6));
    CHECK(expectation(true) == doctest::Approx(182666318.0 / 91265265.0).epsilon(1e-6));
    CHECK(expectation(true) > 2.001); // Negative old policy must lose the energy gate.
}

TEST_CASE("a history of another area domain is dropped, its weight would lose energy") {
    HistoryRegistry history;
    const std::array<float, 16> projection{};
    const auto first = history.begin(0, {1, 1, 1, 1}, 1);
    history.write(0, projection.data());
    CHECK_FALSE(history.begin(0, {1, 1, 1, 1}, 1).reset);
    const auto next = history.begin(0, {1, 1, 1, 1}, 2);
    CHECK(next.reset); CHECK(next.generation != first.generation);
    // W is the area of a constant emitter: kept while the emitter doubles its sides, it returns 1/4 of the integral.
    const auto side = [](float scale) {
        GPUSampledLight l{};
        l.type = DI_LIGHT_TRIANGLE; l.axisU[0] = l.axisV[1] = scale;
        return 1 / diSampleLight(l, float2(0.5f), float3(0, 0, -1)).pdfArea;
    };
    CHECK(side(1) == doctest::Approx(0.5));
    CHECK(side(1) / side(2) == doctest::Approx(0.25));
}

// ---------------------------------------------------------------------------------------------------------------------
// Indirect light
// ---------------------------------------------------------------------------------------------------------------------

const float3 kUp(0, 1, 0);

// What gi_candidates writes for a path from the origin to a surface two units above that faces it.
GPUGiReservoir path(float radiance) {
    GPUGiReservoir r{};
    r.position[1] = 2; r.normal[1] = -1; r.sourceNormal[1] = 1;
    r.radiance[0] = r.radiance[1] = r.radiance[2] = radiance;
    r.slot = 0; r.instanceGeneration = 4; r.M = 1; r.flags = GI_SAMPLE_VALID | GI_PROPOSAL_VALID;
    r.proposalArea = 1 / (M_PI_F * 4); // cosine density at the receiver, facing emitter, distance 2
    r.target = diLuminance(giAreaIntegrand(float3(0), kUp, r));
    r.weightSum = r.target / r.proposalArea;
    giReservoirFinalize(r);
    return r;
}
// `count` equal paths with a chosen target and weight.
GPUGiReservoir paths(float target, float weight, u32 count = 1) {
    auto r = path(1);
    r.M = count; r.flags = GI_SAMPLE_VALID | GI_PROPOSAL_VALID; r.target = target; r.weightSum = weight * float(count);
    giReservoirFinalize(r);
    return r;
}
float radianceOf(const GPUGiReservoir& r) { return giAreaIntegrand(float3(0), kUp, r).x * r.W; }
GPUInstance hitInstance() {
    GPUInstance i{};
    i.generation = 4; i.flags = INSTANCE_FLAG_VALID;
    return i;
}
GPUProbeGridParams oneInstance() {
    GPUProbeGridParams p{};
    p.slotCount = 1;
    return p;
}

TEST_CASE("F12 fresh cosine path oracle transforms PDF from solid angle to area once") {
    const auto r = path(2);
    CHECK(radianceOf(r) == doctest::Approx(2));
    auto wrong = path(2);
    wrong.weightSum = wrong.target * M_PI_F;
    giReservoirFinalize(wrong);
    CHECK(std::abs(radianceOf(wrong) - 2) > 1); // negative omitted area Jacobian
    // Behind the receiver, behind the emitter, on the receiver.
    CHECK(giAreaIntegrand(float3(0), -kUp, r).x == 0);
    CHECK(giAreaIntegrand(float3(0, 4, 0), -kUp, r).x == 0);
    CHECK(giAreaIntegrand(float3(0, 2, 0), kUp, r).x == 0);
}

TEST_CASE("F12 zero-proposal history preserves the IID two-sample Bernoulli mean") {
    // Independent exact expectation: four equally probable outcomes of two
    // Bernoulli(0.5) samples. The empirical two-sample estimator is (a+b)/2.
    // This test enumerates outcomes rather than reproducing a shader RNG.
    double correctedMean = 0, oldMean = 0;
    const auto value = [](const GPUGiReservoir& r) { return r.flags & GI_SAMPLE_VALID ? r.target * r.W : 0; };
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        const auto first = paths(float(a), float(a)), source = paths(float(b), float(b));
        REQUIRE(first.M == 1); REQUIRE(source.M == 1);
        auto merged = first;
        giReservoirMerge(merged, source, float(b), true, 0); giReservoirFinalize(merged);
        REQUIRE(merged.M == 2);
        CHECK(value(merged) == doctest::Approx(double(a + b) / 2));
        correctedMean += value(merged) / 4;
        oldMean += value(source.flags & GI_SAMPLE_VALID ? merged : first) / 4;
    }
    CHECK(correctedMean == doctest::Approx(0.5));
    CHECK(oldMean == doctest::Approx(0.625)); // negative old discard-zero-source rule

    const auto zero = paths(0, 0);
    CHECK((zero.flags & GI_SAMPLE_VALID) == 0); CHECK((zero.flags & GI_PROPOSAL_VALID) != 0); CHECK(zero.W == 0);
    auto corrupt = zero; corrupt.weightSum = kInfinity; giReservoirFinalize(corrupt);
    CHECK(corrupt.flags == 0); // Do not reinterpret numeric poison as valid zero.
    GPUGiReservoir destination{};
    giReservoirMerge(destination, corrupt, 0, false, 0); CHECK(destination.M == 0);
    corrupt = path(1); corrupt.W = kNaN;
    giReservoirMerge(destination, corrupt, 1, true, 0); CHECK(destination.M == 0);
    giReservoirMerge(destination, path(1), kInfinity, true, 0);
    CHECK(destination.M == 1); CHECK(destination.weightSum == 0);
}

TEST_CASE("F12 reservoir zero-contribution paths count and bounded history rejects a foreign view epoch") {
    auto r = path(1);
    giReservoirMerge(r, paths(0, 0), 0, true, 0); giReservoirFinalize(r);
    CHECK(r.M == 2); CHECK(radianceOf(r) == doctest::Approx(0.5));
    GPUGiReservoir merged{};
    giReservoirMerge(merged, r, r.target, false, 0); CHECK(merged.M == 2); CHECK(merged.weightSum == 0); // blocked
    giReservoirMerge(merged, r, r.target, true, 0); giReservoirFinalize(merged); CHECK(merged.M == 4);

    auto p = oneInstance();
    const auto instance = hitInstance();
    const auto zero = paths(0, 0);
    CHECK(giReusable(r, p, &instance)); CHECK(giReusable(zero, p, &instance));
    auto other = p; ++other.viewRevision;
    CHECK_FALSE(giReusable(r, other, &instance)); CHECK_FALSE(giReusable(zero, other, &instance));
    other = p; other.reset = 1; CHECK_FALSE(giReusable(r, other, &instance));
    CHECK_FALSE(giReusable({}, p, &instance));
    // A selected endpoint needs its instance, a counted zero proposal and an escaped path do not.
    auto gone = instance; ++gone.generation;
    CHECK_FALSE(giReusable(r, p, &gone)); CHECK(giReusable(zero, p, &gone));
    gone = instance; gone.flags = 0; CHECK_FALSE(giReusable(r, p, &gone));
    auto escaped = r; escaped.slot = 1; CHECK_FALSE(giReusable(escaped, p, &instance));
    escaped.slot = GI_SLOT_ESCAPED; CHECK(giReusable(escaped, p, &instance));
}

TEST_CASE("rf.24a.static_history_has_no_period") {
    // Static image after a reset: each pixel merges its own history, then four neighbours, and every pixel is as old as the others.
    constexpr u32 pixels = 16, frames = 70, neighbours = 4;
    auto p = oneInstance();
    const auto instance = hitInstance();
    // Equal weights: only M depends on what the history rules accept.
    const auto merge = [&](GPUGiReservoir& r, const GPUGiReservoir& source) {
        if (giReusable(source, p, &instance)) giReservoirMerge(r, source, source.target, true, 0.5f);
    };
    std::vector<GPUGiReservoir> history(pixels), temporal(pixels);
    for (u32 frame = 0; frame < frames; ++frame) {
        for (u32 x = 0; x < pixels; ++x) {
            auto r = path(1);
            merge(r, history[x]); giReservoirFinalize(r);
            temporal[x] = r;
        }
        for (u32 x = 0; x < pixels; ++x) {
            auto r = temporal[x];
            for (u32 k = 1; k <= neighbours; ++k) merge(r, temporal[(x + k) % pixels]);
            CAPTURE(frame);
            if (frame >= GI_HISTORY_M_CAP) REQUIRE(r.M == 1 + (1 + neighbours) * GI_HISTORY_M_CAP);
        }
        history = temporal;
    }
}

TEST_CASE("rf.24a.reset_is_forgotten") {
    // A saturated history keeps its old sample through 32 frames of fresh proposals of equal target. The probability of
    // that path is the share of the mass that is older than those frames.
    auto history = paths(1, 1, 64);
    double survival = 1;
    for (u32 frame = 0; frame < 32; ++frame) {
        auto r = paths(1, 1);
        const double freshWeight = r.weightSum;
        giReservoirMerge(r, history, history.target, true, 0);
        survival *= (r.weightSum - freshWeight) / r.weightSum;
        giReservoirFinalize(r); history = r;
    }
    CHECK(survival < 0.15);
}

TEST_CASE("rf.24a.iid_reuse_stays_unbiased") {
    // Five frames, each with fresh proposals of weight 1 or 3 that make up half the cap, equal probability, same receiver
    // and support. The integral is exactly 2. All proposal and selection outcomes are enumerated, no random seed.
    // Negative control: a history dropped only when its old sample won is biased, 182666318/91265265 at frame 4.
    constexpr u32 count = GI_HISTORY_M_CAP / 2;
    const auto expectation = [](bool dropAfterOldWins) {
        struct State { GPUGiReservoir r; double probability; bool drop; };
        std::vector<State> states{{{}, 1.0, false}};
        for (u32 frame = 0; frame < 5; ++frame) {
            std::vector<State> next;
            for (const auto& state : states) for (const float weight : {1.f, 3.f}) {
                const auto fresh = paths(weight * 0.5f, weight, count);
                if (!state.r.M || state.drop) { next.push_back({fresh, state.probability * 0.5, false}); continue; }
                const u32 m = std::min(state.r.M, 2 * count);
                const double oldWeight = double(state.r.target) * state.r.W * m;
                const double chooseOld = oldWeight / (oldWeight + weight * count);
                for (const bool selectedOld : {false, true}) {
                    auto merged = fresh;
                    giReservoirMerge(merged, state.r, state.r.target, true, selectedOld ? 0.f : 0.999999f);
                    giReservoirFinalize(merged);
                    next.push_back({merged, state.probability * 0.5 * (selectedOld ? chooseOld : 1 - chooseOld), dropAfterOldWins && selectedOld});
                }
            }
            states = std::move(next);
        }
        double mean = 0, probability = 0;
        for (const auto& state : states) { mean += state.probability * state.r.target * state.r.W; probability += state.probability; }
        CHECK(probability == doctest::Approx(1)); return mean;
    };
    CHECK(expectation(false) == doctest::Approx(2).epsilon(1e-6));
    CHECK(expectation(true) == doctest::Approx(182666318.0 / 91265265.0).epsilon(1e-6));
}

} // namespace
