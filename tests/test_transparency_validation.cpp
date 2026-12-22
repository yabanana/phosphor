// F16 ticket 04: the transparency validation bench.  Every fixture number below is typed from the ticket
// (.scratch/f16/issues/04-validation-bench-and-runner.md, "Fixtures"); the coverage numbers marked "computed for this ticket" are
// recomputed here from the plane equations in double precision, by code that is independent of the bench's own generator.
#include <doctest/doctest.h>
#include "core/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/raster_transport_math.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/material_validation.h"
#include "testbench/transmission_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/particle_validation.h"
#include "testbench/scenario_catalogue.h"
#include "null_texture_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

constexpr std::array<const char*, 10> kNames{"oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4",
                                             "oit-planes-6", "oit-planes-8", "oit-quads", "oit-absorbers", "oit-occluded"};

// --- the ticket's plane table (P0..P7), typed literally --------------------------------------------------------------------
struct PlaneRow {
    float colour[3];
    float alpha, yaw, pitch;
};
constexpr PlaneRow kTable[8] = {
    {{4.0f, 0.5f, 0.25f}, 0.25f, +25, 0},     {{0.25f, 3.0f, 0.5f}, 0.5f, -25, 0},      {{0.5f, 0.25f, 2.0f}, 0.75f, 0, +20},
    {{1.0f, 1.0f, 1.0f}, 0.375f, 0, -20},     {{2.0f, 2.0f, 0.125f}, 0.3125f, +12, +12}, {{0.125f, 2.0f, 2.0f}, 0.625f, -12, -12},
    {{3.0f, 0.125f, 3.0f}, 0.1875f, +30, -8}, {{0.625f, 0.625f, 0.625f}, 0.875f, -30, +8}};

// --- independent double-precision geometry ---------------------------------------------------------------------------------
using dvec3 = glm::dvec3;

struct PlaneD {
    dvec3 n, u, v;
    double half;
};

PlaneD planeD(double yawDegrees, double pitchDegrees, double half) {
    const double pi = 3.14159265358979323846;
    const double y = yawDegrees * pi / 180.0, p = pitchDegrees * pi / 180.0;
    const glm::dmat3 ry(dvec3(std::cos(y), 0, -std::sin(y)), dvec3(0, 1, 0), dvec3(std::sin(y), 0, std::cos(y)));
    const glm::dmat3 rx(dvec3(1, 0, 0), dvec3(0, std::cos(p), std::sin(p)), dvec3(0, -std::sin(p), std::cos(p)));
    const glm::dmat3 r = ry * rx;
    return {r * dvec3(0, 0, 1), r * dvec3(1, 0, 0), r * dvec3(0, 1, 0), half};
}

std::vector<PlaneD> planes(u32 count, double half) {
    std::vector<PlaneD> out(count, planeD(0.0, 0.0, half));
    for (u32 i = 0; i < count; ++i) out[i] = planeD(kTable[i].yaw, kTable[i].pitch, half);
    return out;
}

double pixelSize() { return 2.0 * std::tan(30.0 * 3.14159265358979323846 / 180.0) / 720.0; } // metres per pixel at depth 1
dvec3 camera() { return {0.0, 1.0, 5.0}; }
dvec3 centre() { return {0.0, 1.0, 0.0}; }
dvec3 pixelDirection(u32 x, u32 y) { return {(double(x) + 0.5 - 640.0) * pixelSize(), -(double(y) + 0.5 - 360.0) * pixelSize(), -1.0}; }

struct RigStats {
    u64 covered = 0, hist[10] = {}, tie = 0, tieBackdrop = 0, exactTie = 0;
    u32 minCount = 1000, maxCount = 0;
};

// Per pixel: the fragments are the plane hits inside the quad and in front of the backdrop (view depth t < 8 m).
RigStats analysePlanes(const std::vector<PlaneD>& set) {
    RigStats s;
    for (u32 y = 0; y < 720; ++y)
        for (u32 x = 0; x < 1280; ++x) {
            const dvec3 dir = pixelDirection(x, y);
            double depths[8];
            u32 n = 0;
            bool backdropTie = false;
            for (const PlaneD& p : set) {
                const double denominator = glm::dot(p.n, dir);
                if (denominator == 0.0) continue;
                const double t = glm::dot(p.n, centre() - camera()) / denominator; // view depth: dir.z = -1
                if (!(t > 0.0)) continue;
                const dvec3 d = camera() + t * dir - centre();
                if (std::abs(glm::dot(p.u, d)) > p.half || std::abs(glm::dot(p.v, d)) > p.half) continue;
                if (t < 8.0) {
                    // A plane-backdrop tie: a fragment that passes the depth test within 1e-5 relative of the backdrop (z-fights with it).
                    if (8.0 - t <= 1e-5 * 8.0) backdropTie = true;
                    depths[n++] = t;
                }
            }
            bool tie = false, exact = false;
            for (u32 i = 0; i < n; ++i)
                for (u32 j = i + 1; j < n; ++j) {
                    const double m = std::max(depths[i], depths[j]), gap = std::abs(depths[i] - depths[j]);
                    tie = tie || gap <= 1e-5 * m;
                    exact = exact || gap <= std::ldexp(1.0, -22) * m;
                }
            s.covered += n > 0;
            s.hist[n] += 1;
            s.tie += tie;
            s.exactTie += exact;
            s.tieBackdrop += backdropTie;
            s.minCount = std::min(s.minCount, n);
            s.maxCount = std::max(s.maxCount, n);
        }
    return s;
}

// Per-pixel rectangle counts of the quads [0, count) (integer arithmetic: the edges are multiples of 16 px).
struct QuadStats {
    u64 covered = 0, above4 = 0;
    u32 maxCount = 0;
};
QuadStats analyseQuads(const std::vector<TransparencyQuad>& quads, u32 count) {
    std::vector<int> grid(static_cast<size_t>(721) * 1281, 0);
    auto at = [&](i32 x, i32 y) -> int& { return grid[static_cast<size_t>(y) * 1281 + static_cast<size_t>(x)]; };
    for (u32 q = 0; q < count; ++q) {
        at(quads[q].x0, quads[q].y0) += 1;
        at(quads[q].x1, quads[q].y0) -= 1;
        at(quads[q].x0, quads[q].y1) -= 1;
        at(quads[q].x1, quads[q].y1) += 1;
    }
    QuadStats s;
    for (i32 y = 0; y < 720; ++y)
        for (i32 x = 0; x < 1281; ++x) {
            if (x > 0) at(x, y) += at(x - 1, y);
            if (y > 0) at(x, y) += at(x, y - 1) - (x > 0 ? at(x - 1, y - 1) : 0);
            if (x < 1280) {
                const int n = at(x, y);
                s.covered += n > 0;
                s.above4 += n > 4;
                s.maxCount = std::max<u32>(s.maxCount, static_cast<u32>(n));
            }
        }
    return s;
}

// The Fisher-Yates permutation of the ticket's generator, a second implementation (the bench's is in the .cpp).
std::vector<u32> shuffled(u32 count, u32 seed) {
    u32 s = seed;
    auto r = [&](u32 n) {
        s = s * 1664525u + 1013904223u;
        return (s >> 16) % n;
    };
    std::vector<u32> p(count);
    for (u32 i = 0; i < count; ++i) p[i] = i;
    for (u32 i = count; i-- > 1;) std::swap(p[i], p[r(i + 1)]);
    return p;
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

// Index of a named library material (the test fails when the bench did not create it).
u32 libraryIndex(const GpuScene& scene, const std::string& name) {
    const std::optional<u32> index = scene.findMaterial(name);
    REQUIRE_MESSAGE(index.has_value(), name);
    return index.value_or(0);
}

// SceneStore slots of the blended instances in creation order; true when they increase strictly.
bool slotsFollowCreation(World& w, const TransparencyValidation& bench) {
    w.store.sync(w.ecs, w.scene);
    u32 previous = 0;
    bool first = true;
    for (EntityID e : bench.blended()) {
        const u32 slot = w.store.slotOf(e);
        REQUIRE(slot != ~0u);
        if (!first && slot <= previous) return false;
        previous = slot;
        first = false;
    }
    return true;
}

} // namespace

TEST_CASE("F16 04: the bench lists exactly the ten declared names, a separate class from the material and transmission scenarios") {
    const auto names = TransparencyValidation::scenarios();
    REQUIRE(names.size() == 10);
    for (size_t i = 0; i < names.size(); ++i) {
        CHECK(names[i] == kNames[i]);
        CHECK(TransparencyValidation::validScenario(kNames[i]));
        CHECK_FALSE(MaterialValidation::validScenario(kNames[i]));
        CHECK_FALSE(TransmissionValidation::validScenario(kNames[i]));
        CHECK(TransparencyValidation::environmentRadiance(kNames[i]) == 0.0f);
        CHECK(materialScenario(kNames[i]).environment == 0.0f);
        CHECK(TransparencyValidation::toggleTarget(kNames[i]).empty());
    }
    CHECK_FALSE(TransparencyValidation::validScenario("base-grid-sun"));
    CHECK_FALSE(TransparencyValidation::validScenario("oit-planes-5"));
    CHECK_FALSE(TransparencyValidation::validScenario("oit-test-environment")); // only while a ScopedTestEnvironment is alive
    CHECK_THROWS(TransparencyValidation{"unknown"});
    CHECK(MaterialValidation::scenarios().size() == 95); // the material bench is unchanged
}

TEST_CASE("F16 04: name[/key=value] fields are parsed, unknown or misplaced fields refused") {
    for (const char* ok : {"oit-quads/order=sorted", "oit-quads/order=front", "oit-absorbers/order=sorted", "oit-absorbers/order=front",
                           "oit-planes-4/dup=1", "oit-planes-4/bg=1", "oit-planes-4/light=1", "oit-planes-1/light=1", "oit-planes-4/light=1/bg=1",
                           "oit-planes-4/bg=1/light=1", "oit-occluded/bg=1", "oit-occluded/dup=1", "oit-backdrop/bg=1", "oit-quads/bg=1"}) {
        CAPTURE(ok);
        CHECK(TransparencyValidation::validScenario(ok));
    }
    for (const char* bad : {"oit-planes-6/light=1", "oit-planes-8/light=1", "oit-quads/light=1", "oit-occluded/light=1", "oit-planes-4/order=sorted",
                            "oit-quads/dup=1", "oit-planes-4/dup=0", "oit-planes-4/dup=1/dup=1", "oit-planes-4/", "oit-planes-4/foo=1",
                            "oit-planes-4/dup", "oit-planes-4//dup=1", "oit-quads/order=back", "oit-quads/order=sorted/order=front", "oit-planes-5/bg=1",
                            "oit-backdrop/dup=1", "oit-planes-4/dup=1/light=1", "oit-planes-1/light=1/dup=1", "oit-planes-4/light=1/order=sorted"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
        CHECK_THROWS(TransparencyValidation::spec(bad));
    }
    const TransparencyScenarioSpec s = TransparencyValidation::spec("oit-planes-4/dup=1/bg=1");
    CHECK(s.base == "oit-planes-4");
    CHECK(s.planes == 4);
    CHECK(s.dup);
    CHECK(s.bg);
    CHECK_FALSE(s.light);
    CHECK(s.planeHalfExtent == 20.0f);
}

TEST_CASE("F16 04: the plane table is the ticket's, and every rig lists what the ticket says") {
    const auto table = TransparencyValidation::planeTable();
    REQUIRE(table.size() == 8);
    for (size_t i = 0; i < 8; ++i) {
        CAPTURE(i);
        for (int c = 0; c < 3; ++c) CHECK(table[i].colour[c] == kTable[i].colour[c]);
        CHECK(table[i].alpha == kTable[i].alpha);
        CHECK(table[i].yawDegrees == kTable[i].yaw);
        CHECK(table[i].pitchDegrees == kTable[i].pitch);
    }
    struct Row {
        const char* name;
        u32 planes, quads;
        bool absorbers, occluder;
    };
    for (const Row& r : {Row{"oit-backdrop", 0, 0, false, false}, Row{"oit-planes-1", 1, 0, false, false}, Row{"oit-planes-2", 2, 0, false, false},
                         Row{"oit-planes-3", 3, 0, false, false}, Row{"oit-planes-4", 4, 0, false, false}, Row{"oit-planes-6", 6, 0, false, false},
                         Row{"oit-planes-8", 8, 0, false, false}, Row{"oit-quads", 0, 64, false, false}, Row{"oit-absorbers", 0, 32, true, false},
                         Row{"oit-occluded", 4, 0, false, true}}) {
        CAPTURE(r.name);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(r.name);
        CHECK(s.planes == r.planes);
        CHECK(s.quads == r.quads);
        CHECK(s.absorbers == r.absorbers);
        CHECK(s.occluder == r.occluder);
        CHECK(s.environment == 0.0f);
        CHECK(s.pointLights.empty());
        CHECK(TransparencyValidation::listing(s).size() == r.planes + r.quads);
    }
    CHECK(TransparencyValidation::listing(TransparencyValidation::spec("oit-planes-4/dup=1")) == std::vector<u32>{0, 1, 2, 3, 0});
    CHECK(TransparencyValidation::listing(TransparencyValidation::spec("oit-planes-4/bg=1")).empty());
    // The camera and the image: 1280x720, (0, 1, 5) looking at (0, 1, 0), 60 degrees; the backdrop at view depth 8 m, 44 x 24 cells of 0.4 m.
    CHECK(TransparencyValidation::ImageWidth == 1280);
    CHECK(TransparencyValidation::ImageHeight == 720);
    CHECK(TransparencyValidation::FovDegrees == 60.0f);
    CHECK(TransparencyValidation::CameraZ - TransparencyValidation::BackdropZ == 8.0f);
    CHECK(TransparencyValidation::CheckerColumns == 44);
    CHECK(TransparencyValidation::CheckerRows == 24);
    CHECK(TransparencyValidation::CellSize == 0.4f);
    CHECK(TransparencyValidation::backdropColour(0, 0) == glm::vec3(0.75f, 0.25f, 0.125f));
    CHECK(TransparencyValidation::backdropColour(1, 0) == glm::vec3(0.125f, 0.25f, 1.0f));
    CHECK(TransparencyValidation::backdropColour(1, 1) == glm::vec3(0.75f, 0.25f, 0.125f));
    const TransparencyQuad o = TransparencyValidation::occluderQuad();
    CHECK(o.x0 == 320);
    CHECK(o.y0 == 160);
    CHECK(o.x1 == 960);
    CHECK(o.y1 == 560);
    CHECK(o.distance == 4.5f);
    CHECK(o.colour == glm::vec3(0.5f));
}

TEST_CASE("F16 04: the generated quads reproduce Q0, Q1 and the fragment statistics of the ticket; seed 8 does not reproduce Q0") {
    const std::vector<TransparencyQuad> quads = TransparencyValidation::generateQuads(7);
    REQUIRE(quads.size() == 64);
    CHECK(quads[0].x0 == 512);
    CHECK(quads[0].y0 == 192);
    CHECK(quads[0].x1 == 608);
    CHECK(quads[0].y1 == 416);
    CHECK(quads[0].alpha == 0.0625f);
    CHECK(quads[0].distance == doctest::Approx(5.35).epsilon(1e-6));
    CHECK(quads[1].x0 == 432);
    CHECK(quads[1].y0 == 144);
    CHECK(quads[1].x1 == 928);
    CHECK(quads[1].y1 == 464);
    CHECK(quads[1].alpha == 0.5625f);
    CHECK(quads[1].distance == doctest::Approx(4.05).epsilon(1e-6));
    // Negative control: another seed is another stream.
    const std::vector<TransparencyQuad> other = TransparencyValidation::generateQuads(8);
    CHECK_FALSE((other[0].x0 == 512 && other[0].y0 == 192 && other[0].x1 == 608 && other[0].y1 == 416 && other[0].alpha == 0.0625f));
    for (const TransparencyQuad& q : quads) {
        CHECK(q.x0 % 16 == 0);
        CHECK(q.y0 % 16 == 0);
        CHECK(q.x1 % 16 == 0);
        CHECK(q.y1 % 16 == 0);
        CHECK(q.x1 > q.x0);
        CHECK(q.y1 > q.y0);
        CHECK(q.x1 <= 1280);
        CHECK(q.y1 <= 720);
        for (float c : {q.colour.x, q.colour.y, q.colour.z}) CHECK((c >= 1.0f / 16.0f && c <= 63.0f / 16.0f));
        CHECK((q.alpha >= 1.0f / 16.0f && q.alpha <= 15.0f / 16.0f));
        CHECK((q.distance >= 3.0f && q.distance <= 3.0f + 0.05f * 63.0f + 1e-4f));
    }
    // The distances are the permutation of 3.0 + 0.05 k.
    std::vector<int> seen(64, 0);
    for (const TransparencyQuad& q : quads) seen[static_cast<size_t>(std::lround((q.distance - 3.0f) / 0.05f))] += 1;
    for (int n : seen) CHECK(n == 1);
    // At most 15 fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered; the first 32 quads give at most 8 with 10.1 % above 4.
    const QuadStats all = analyseQuads(quads, 64), half = analyseQuads(quads, 32);
    CHECK(all.maxCount <= 15);
    CHECK(std::lround(1000.0 * double(all.above4) / 921600.0) == 436);
    CHECK(std::lround(1000.0 * double(all.covered) / 921600.0) == 882);
    CHECK(half.maxCount <= 8);
    CHECK(std::lround(1000.0 * double(half.above4) / 921600.0) == 101);
    // The world rectangle of a pixel rectangle: m = 2 d tan(fov / 2) / 720, X = (x - 640) m, Y = 1 - (y - 360) m, Z = 5 - d.
    const TransparencyValidation::WorldRect r = TransparencyValidation::quadWorldRect(quads[1]);
    const double m = 2.0 * 4.05 * std::tan(30.0 * 3.14159265358979323846 / 180.0) / 720.0;
    CHECK(r.centre.x == doctest::Approx(0.5 * ((432 - 640) + (928 - 640)) * m).epsilon(1e-5));
    CHECK(r.centre.y == doctest::Approx(1.0 - 0.5 * ((144 - 360) + (464 - 360)) * m).epsilon(1e-5));
    CHECK(r.centre.z == doctest::Approx(5.0 - 4.05).epsilon(1e-5));
    CHECK(r.size.x == doctest::Approx((928 - 432) * m).epsilon(1e-5));
    CHECK(r.size.y == doctest::Approx((464 - 144) * m).epsilon(1e-5));
}

TEST_CASE("F16 04: plane coverage, fragment counts and tie bands equal the ticket's numbers (recomputed in double precision)") {
    struct Row {
        u32 count;
        u64 covered;
        u32 minCount, maxCount;
        u64 tie, tieBackdrop;
    };
    // Rows: planes, covered pixels, minimum / maximum fragments over all pixels, tie-band pixels, plane-backdrop tie pixels.
    for (const Row& row : {Row{1, 821520, 0, 1, 0, 0}, Row{2, 921600, 1, 2, 0, 0}, Row{3, 921600, 1, 3, 36, 0}, Row{4, 921600, 2, 4, 36, 0},
                           Row{6, 921600, 5, 6, 188, 0}, Row{8, 921600, 5, 8, 370, 8}}) {
        CAPTURE(row.count);
        const RigStats s = analysePlanes(planes(row.count, 20.0));
        CHECK(s.covered == row.covered);
        CHECK(s.maxCount == row.maxCount);
        CHECK(s.tie == row.tie);
        CHECK(s.tieBackdrop == row.tieBackdrop);
        if (row.count == 1) CHECK(s.hist[1] == 821520); // 100 080 px on the far side are behind the backdrop
        if (row.count >= 6) CHECK(s.minCount >= 5);      // overflow everywhere
        if (row.count <= 4) CHECK(s.exactTie == 0);      // float32 exact-tie candidates (two depths within 2^-22 relative)
    }
    // P0 and P1 cover 821 520 px, P6 and P7 752 400 px, P2 to P5 the whole screen.
    CHECK(analysePlanes({planeD(+25, 0, 20)}).covered == 821520);
    CHECK(analysePlanes({planeD(-25, 0, 20)}).covered == 821520);
    CHECK(analysePlanes({planeD(+30, -8, 20)}).covered == 752400);
    CHECK(analysePlanes({planeD(-30, +8, 20)}).covered == 752400);
    for (int i = 2; i <= 5; ++i) CHECK(analysePlanes({planeD(kTable[i].yaw, kTable[i].pitch, 20)}).covered == 921600);
}

TEST_CASE("F16 04: the lit variant covers 308 408 px, one point light, no segment from the light to the backdrop crosses a plane") {
    const TransparencyScenarioSpec s = TransparencyValidation::spec("oit-planes-4/light=1");
    CHECK(s.light);
    CHECK(s.planeHalfExtent == 2.0f);
    REQUIRE(s.pointLights.size() == 1);
    CHECK(s.pointLights[0].position == glm::vec3(0.0f, 1.0f, -1.5f));
    CHECK(s.pointLights[0].intensity == 20.0f);
    CHECK(s.pointLights[0].range == 100.0f);
    CHECK(s.environment == 0.0f);
    const std::vector<PlaneD> lit = planes(4, 2.0);
    const RigStats stats = analysePlanes(lit);
    CHECK(stats.covered == 308408);
    CHECK(stats.hist[1] == 24944);
    CHECK(stats.hist[2] == 70684);
    CHECK(stats.hist[3] == 53748);
    CHECK(stats.hist[4] == 159032);

    // The segment test: from the light to every backdrop pixel centre against the four plane quads.
    const dvec3 light(0.0, 1.0, -1.5);
    auto crossings = [&](const std::vector<PlaneD>& set) {
        u64 found = 0;
        for (u32 y = 0; y < 720; ++y)
            for (u32 x = 0; x < 1280; ++x) {
                const dvec3 backdropPoint = camera() + 8.0 * pixelDirection(x, y);
                const dvec3 d = backdropPoint - light;
                for (const PlaneD& p : set) {
                    const double denominator = glm::dot(p.n, d);
                    if (denominator == 0.0) continue;
                    const double t = glm::dot(p.n, centre() - light) / denominator;
                    if (!(t > 0.0 && t < 1.0)) continue;
                    const dvec3 q = light + t * d - centre();
                    if (std::abs(glm::dot(p.u, q)) <= p.half && std::abs(glm::dot(p.v, q)) <= p.half) {
                        ++found;
                        break;
                    }
                }
            }
        return found;
    };
    CHECK(crossings(lit) == 0);
    // Negative control: with the half extent left at 20 m the planes P0 / P1 pass in front of the backdrop and cross the segments.
    CHECK(crossings(planes(4, 20.0)) > 0);
    // Every plane point has z >= -0.845 m and the light lies behind the viewer-facing side (N.L < 0 on every plane point).
    for (const PlaneD& p : lit) {
        for (double a : {-p.half, p.half})
            for (double b : {-p.half, p.half}) {
                const dvec3 point = centre() + a * p.u + b * p.v;
                CHECK(point.z >= -0.8453);
                const dvec3 facing = p.n.z > 0.0 ? p.n : -p.n;
                CHECK(glm::dot(facing, light - point) < 0.0);
            }
    }
    // The backdrop faces the light everywhere: N.L > 0 for the backdrop normal (0, 0, 1) at every backdrop pixel centre (the segment test
    // above does not imply it: it tests plane crossings only).
    u64 notFacing = 0;
    for (u32 y = 0; y < 720; ++y)
        for (u32 x = 0; x < 1280; ++x) {
            const dvec3 backdropPoint = camera() + 8.0 * pixelDirection(x, y);
            notFacing += glm::dot(dvec3(0.0, 0.0, 1.0), light - backdropPoint) <= 0.0;
        }
    CHECK(notFacing == 0);
}

TEST_CASE("F16 04: library materials are lowered unlit with MATERIAL_FLAG_BLEND on the blended records; the lit variant keeps the base colour") {
    {
        World w;
        TransparencyValidation bench("oit-planes-2");
        bench.setup(w.ecs, w.scene, w.textures);
        const u32 plane0 = libraryIndex(w.scene, "oit-plane-0"), plane1 = libraryIndex(w.scene, "oit-plane-1"), back = libraryIndex(w.scene, "oit-backdrop-a");
        const GPUMaterial& g = w.scene.materials()[plane0];
        CHECK(g.baseColor[0] == 0.0f);
        CHECK(g.baseColor[1] == 0.0f);
        CHECK(g.baseColor[2] == 0.0f);
        CHECK(g.baseColor[3] == 0.25f);
        CHECK(g.emissive[0] == 4.0f);
        CHECK(g.emissive[1] == 0.5f);
        CHECK(g.emissive[2] == 0.25f);
        CHECK((g.flags & MATERIAL_FLAG_UNLIT) != 0);
        CHECK((g.flags & MATERIAL_FLAG_BLEND) != 0);
        CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
        CHECK(w.scene.materials()[plane1].baseColor[3] == 0.5f);
        const GPUMaterial& b = w.scene.materials()[back];
        CHECK((b.flags & MATERIAL_FLAG_UNLIT) != 0);
        CHECK((b.flags & MATERIAL_FLAG_BLEND) == 0);
        CHECK((b.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
        CHECK(b.baseColor[3] == 1.0f);
        CHECK(b.emissive[0] == 0.75f);
        CHECK(w.scene.materialDescriptions()[plane0].base.unlit);
        CHECK(bench.blended().size() == 2);
        CHECK(bench.backdrop().size() == 44 * 24);
        bench.teardown(w.ecs, w.scene);
        CHECK(bench.blended().empty());
    }
    {
        World w;
        TransparencyValidation bench("oit-planes-4/light=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const GPUMaterial& g = w.scene.materials()[libraryIndex(w.scene, "oit-plane-0")];
        CHECK(g.baseColor[0] == 1.0f); // 4 / 4
        CHECK(g.baseColor[1] == 0.125f);
        CHECK(g.baseColor[2] == 0.0625f);
        CHECK(g.baseColor[3] == 0.25f);
        CHECK(g.emissive[0] == 0.0f);
        CHECK(g.roughness == 1.0f);
        CHECK(g.metallic == 0.0f);
        CHECK((g.flags & MATERIAL_FLAG_UNLIT) == 0);
        CHECK((g.flags & MATERIAL_FLAG_BLEND) != 0);
        CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
        const GPUMaterial& b = w.scene.materials()[libraryIndex(w.scene, "oit-backdrop-a")];
        CHECK(b.baseColor[0] == 0.75f);
        CHECK(b.baseColor[1] == 0.25f);
        CHECK(b.baseColor[2] == 0.125f);
        CHECK((b.flags & MATERIAL_FLAG_UNLIT) == 0);
        CHECK((b.flags & MATERIAL_FLAG_BLEND) == 0);
        // One point light, created after every instance; it takes no SceneStore slot, so the slot order of the planes is unchanged.
        REQUIRE(bench.pointLight() != INVALID_ENTITY);
        CHECK(bench.pointLight() > bench.blended().back());
        const LightComponent& light = w.ecs.getComponent<LightComponent>(bench.pointLight());
        CHECK(light.type == LightType::Point);
        CHECK(light.intensity == 20.0f);
        CHECK(light.range == 100.0f);
        CHECK(slotsFollowCreation(w, bench));
        CHECK(w.store.slotOf(bench.pointLight()) == ~0u);
        // The plane scale is the 2 m half extent.
        const TransformComponent& t = w.ecs.getComponent<TransformComponent>(bench.blended()[0]);
        CHECK(t.scale.x == 4.0f);
        CHECK(t.scale.y == 4.0f);
    }
    {
        World w; // an unlit rig: planes of half extent 20 m, no light
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        CHECK(bench.pointLight() == INVALID_ENTITY);
        CHECK(w.ecs.getComponent<TransformComponent>(bench.blended()[0]).scale.x == 40.0f);
    }
}

TEST_CASE("F16 04: the blended instances of a rig share one mesh and their SceneStore slots follow the creation order of every --debug-oit-order") {
    std::vector<OitOrder> orders = {{OitOrderKind::Forward, 0}, {OitOrderKind::Reversed, 0}};
    for (u32 seed = 1; seed <= 5; ++seed) orders.push_back({OitOrderKind::Shuffle, seed});
    for (const OitOrder& order : orders) {
        CAPTURE(static_cast<int>(order.kind));
        CAPTURE(order.seed);
        World w;
        TransparencyValidation bench("oit-planes-4", order);
        bench.setup(w.ecs, w.scene, w.textures);
        // The creation order is the permutation of the ticket's generator, computed by a second implementation here.
        std::vector<u32> expected = {0, 1, 2, 3};
        if (order.kind == OitOrderKind::Reversed) expected = {3, 2, 1, 0};
        if (order.kind == OitOrderKind::Shuffle) {
            const std::vector<u32> p = shuffled(4, order.seed);
            expected = {p[0], p[1], p[2], p[3]};
        }
        const std::span<const u32> listing = bench.blendedListing();
        REQUIRE(listing.size() == 4);
        for (size_t i = 0; i < 4; ++i) CHECK(listing[i] == expected[i]);
        CHECK(slotsFollowCreation(w, bench));
        for (EntityID e : bench.blended()) CHECK(w.ecs.getComponent<MeshInstanceComponent>(e).meshHandle == bench.meshHandle());
    }
    // Negative control: P2 on a second mesh lands in another bucket and breaks the creation order (forward and reversed).
    for (const OitOrder& order : {OitOrder{OitOrderKind::Forward, 0}, OitOrder{OitOrderKind::Reversed, 0}}) {
        World w;
        TransparencyValidation bench("oit-planes-4", order);
        bench.setup(w.ecs, w.scene, w.textures);
        const MeshData quad = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
        const u32 second = w.scene.uploadMesh(quad.positions, quad.normals, quad.tangents, quad.uvs, quad.indices);
        for (size_t i = 0; i < bench.blended().size(); ++i)
            if (bench.blendedListing()[i] == 2) w.ecs.getComponent<MeshInstanceComponent>(bench.blended()[i]).meshHandle = second;
        CHECK_FALSE(slotsFollowCreation(w, bench));
    }
    // The duplicated P0 is a fifth instance (P0 twice), still one bucket.
    World w;
    TransparencyValidation dup("oit-planes-4/dup=1", {OitOrderKind::Reversed, 0});
    dup.setup(w.ecs, w.scene, w.textures);
    CHECK(dup.blended().size() == 5);
    CHECK(slotsFollowCreation(w, dup));
}

TEST_CASE("F16 04: the quad rigs create the listing back to front (sorted), front to back (front) or as generated") {
    const std::vector<TransparencyQuad> quads = TransparencyValidation::generateQuads(7);
    auto distances = [&](const char* name) {
        std::vector<float> d;
        for (u32 i : TransparencyValidation::listing(TransparencyValidation::spec(name))) d.push_back(quads[i].distance);
        return d;
    };
    const std::vector<float> generated = distances("oit-quads"), sorted = distances("oit-quads/order=sorted"), front = distances("oit-quads/order=front");
    REQUIRE(generated.size() == 64);
    CHECK_FALSE(std::is_sorted(generated.begin(), generated.end()));
    CHECK_FALSE(std::is_sorted(generated.begin(), generated.end(), std::greater<float>()));
    CHECK(std::is_sorted(sorted.begin(), sorted.end(), std::greater<float>()));
    CHECK(std::is_sorted(front.begin(), front.end()));
    CHECK(distances("oit-absorbers").size() == 32);
    CHECK(distances("oit-absorbers/order=sorted").size() == 32);
    // The absorbers have colour 0 (alpha kept) and are Q0..Q31.
    World w;
    TransparencyValidation bench("oit-absorbers");
    bench.setup(w.ecs, w.scene, w.textures);
    CHECK(bench.blended().size() == 32);
    const GPUMaterial& g = w.scene.materials()[libraryIndex(w.scene, "oit-quad-0")];
    CHECK(g.emissive[0] == 0.0f);
    CHECK(g.emissive[1] == 0.0f);
    CHECK(g.emissive[2] == 0.0f);
    CHECK(g.baseColor[3] == 0.0625f);
    CHECK((g.flags & MATERIAL_FLAG_BLEND) != 0);
}

namespace {
// World corners of an instance of the unit quad (+-0.5, +-0.5, 0) as the bench created it (TransformComponent in the ECS).
std::vector<glm::dvec3> instanceCorners(const ECS& ecs, EntityID e) {
    const TransformComponent& t = ecs.getComponent<TransformComponent>(e);
    std::vector<glm::dvec3> corners;
    for (float sx : {-0.5f, 0.5f})
        for (float sy : {-0.5f, 0.5f}) corners.emplace_back(t.position + t.rotation * (t.scale * glm::vec3(sx, sy, 0.0f)));
    return corners;
}

// The test's independent plane model: the corners C +- h u +- h v, and the normal, from R = Ry(yaw) Rx(pitch) (or Rx Ry for the control).
struct PlaneModel {
    std::vector<dvec3> corners;
    dvec3 normal;
};
PlaneModel planeModel(double yawDegrees, double pitchDegrees, double half, bool swapped) {
    const double pi = 3.14159265358979323846, y = yawDegrees * pi / 180.0, p = pitchDegrees * pi / 180.0;
    const glm::dmat3 ry(dvec3(std::cos(y), 0, -std::sin(y)), dvec3(0, 1, 0), dvec3(std::sin(y), 0, std::cos(y)));
    const glm::dmat3 rx(dvec3(1, 0, 0), dvec3(0, std::cos(p), std::sin(p)), dvec3(0, -std::sin(p), std::cos(p)));
    const glm::dmat3 r = swapped ? rx * ry : ry * rx;
    PlaneModel m;
    m.normal = r * dvec3(0, 0, 1);
    for (double a : {-half, half})
        for (double b : {-half, half}) m.corners.push_back(centre() + a * (r * dvec3(1, 0, 0)) + b * (r * dvec3(0, 1, 0)));
    return m;
}

// Largest distance from a model corner to the nearest instance corner.
double cornerError(const std::vector<dvec3>& model, const std::vector<glm::dvec3>& instance) {
    double worst = 0.0;
    for (const dvec3& c : model) {
        double nearest = 1e30;
        for (const glm::dvec3& i : instance) nearest = std::min(nearest, glm::length(c - i));
        worst = std::max(worst, nearest);
    }
    return worst;
}

void checkPlanes(const char* scenario, u32 count, double half) {
    World w;
    TransparencyValidation bench(scenario);
    bench.setup(w.ecs, w.scene, w.textures);
    REQUIRE(bench.blended().size() == count);
    for (size_t i = 0; i < bench.blended().size(); ++i) {
        const u32 plane = bench.blendedListing()[i];
        CAPTURE(scenario);
        CAPTURE(plane);
        const PlaneModel model = planeModel(kTable[plane].yaw, kTable[plane].pitch, half, false);
        CHECK(cornerError(model.corners, instanceCorners(w.ecs, bench.blended()[i])) < 1e-5);
        const TransformComponent& t = w.ecs.getComponent<TransformComponent>(bench.blended()[i]);
        const glm::dvec3 n(t.rotation * glm::vec3(0.0f, 0.0f, 1.0f));
        CHECK(glm::length(n - model.normal) < 1e-6);
        // Control: the rotation composed as Rx Ry is another plane when yaw and pitch are both non-zero (P4 to P7).
        if (plane >= 4) {
            const PlaneModel wrong = planeModel(kTable[plane].yaw, kTable[plane].pitch, half, true);
            CHECK(cornerError(wrong.corners, instanceCorners(w.ecs, bench.blended()[i])) > 1e-5);
            CHECK(glm::length(n - wrong.normal) > 1e-6);
        }
    }
}
} // namespace

TEST_CASE("F16 04: the bench's plane instances are the test's independent plane model, as created on the ECS") {
    checkPlanes("oit-planes-8", 8, 20.0);
    checkPlanes("oit-planes-4/light=1", 4, 2.0);
}

TEST_CASE("F16 04: the bench's quad instances are the world rectangles of the ticket's formula (Q0, Q1, Q63)") {
    World w;
    TransparencyValidation bench("oit-quads");
    bench.setup(w.ecs, w.scene, w.textures);
    REQUIRE(bench.blended().size() == 64);
    const std::vector<TransparencyQuad> quads = TransparencyValidation::generateQuads(7);
    const double tanHalf = std::tan(30.0 * 3.14159265358979323846 / 180.0);
    for (u32 q : {0u, 1u, 63u}) {
        CAPTURE(q);
        REQUIRE(bench.blendedListing()[q] == q); // generated order, forward creation
        const TransformComponent& t = w.ecs.getComponent<TransformComponent>(bench.blended()[q]);
        const double d = quads[q].distance, m = 2.0 * d * tanHalf / 720.0;
        const double xa = (quads[q].x0 - 640.0) * m, xb = (quads[q].x1 - 640.0) * m;
        const double ya = 1.0 - (quads[q].y0 - 360.0) * m, yb = 1.0 - (quads[q].y1 - 360.0) * m;
        CHECK(t.position.x == doctest::Approx(0.5 * (xa + xb)).epsilon(1e-5));
        CHECK(t.position.y == doctest::Approx(0.5 * (ya + yb)).epsilon(1e-5));
        CHECK(t.position.z == doctest::Approx(5.0 - d).epsilon(1e-5));
        CHECK(t.scale.x == doctest::Approx(xb - xa).epsilon(1e-5));
        CHECK(t.scale.y == doctest::Approx(ya - yb).epsilon(1e-5));
        CHECK(t.scale.z == 1.0f);
        CHECK(glm::length(t.rotation * glm::vec3(0.0f, 0.0f, 1.0f) - glm::vec3(0.0f, 0.0f, 1.0f)) < 1e-6f); // facing +Z
        // Control: the rectangle of the next quad's distance (a different m) disagrees.
        const double other = 2.0 * (d + 0.05) * tanHalf / 720.0;
        CHECK(std::abs((xb - xa) / m * other - (xb - xa)) > 1e-5);
    }
}

TEST_CASE("F16 04: oit-occluded adds the opaque quad and /bg=1 omits every blended primitive") {
    World w;
    TransparencyValidation bench("oit-occluded");
    bench.setup(w.ecs, w.scene, w.textures);
    REQUIRE(bench.occluder() != INVALID_ENTITY);
    CHECK(bench.blended().size() == 4);
    const GPUMaterial& g = w.scene.materials()[libraryIndex(w.scene, "oit-occluder")];
    CHECK((g.flags & MATERIAL_FLAG_BLEND) == 0);
    CHECK(g.emissive[0] == 0.5f);
    CHECK(g.baseColor[3] == 1.0f);
    World bgWorld;
    TransparencyValidation bg("oit-occluded/bg=1");
    bg.setup(bgWorld.ecs, bgWorld.scene, bgWorld.textures);
    CHECK(bg.blended().empty());
    CHECK(bg.occluder() != INVALID_ENTITY);
    CHECK(bg.backdrop().size() == 44 * 24);
}

TEST_CASE("F16 04: environment rule (R11), a rig declaring an environment refuses --reflections off with --lighting-denoise off") {
    CHECK(materialScenario("oit-planes-4").environment == 0.0f);
    {
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs({"--bench", "2", "--material-scenario", "oit-planes-4", "--reflections", "off", "--lighting-denoise", "off"}, o, error);
        CAPTURE(error);
        CHECK(ok);
    }
    {
        TransparencyValidation::ScopedTestEnvironment guard(0.5f);
        CHECK(TransparencyValidation::validScenario("oit-test-environment"));
        CHECK(TransparencyValidation::scenarios().size() == 10); // the test rig is not one of the ten
        CHECK(TransparencyValidation::environmentRadiance("oit-test-environment") == 0.5f);
        CHECK(materialScenario("oit-test-environment").environment == 0.5f);
        LaunchOptions refused;
        std::string error;
        CHECK_FALSE(parseArgs({"--bench", "2", "--material-scenario", "oit-test-environment", "--reflections", "off", "--lighting-denoise", "off"}, refused, error));
        CHECK(error.find("--lighting-denoise custom") != std::string::npos);
        LaunchOptions accepted;
        error.clear();
        const bool ok = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", "oit-test-environment", "--render-path", "visibility",
                                   "--lighting", "clustered", "--rt", "on", "--reflections", "off", "--lighting-denoise", "custom"},
                                  accepted, error);
        CAPTURE(error);
        CHECK(ok);
        // Negative control: the same chain without the TransparencyValidation line reports 0 for the rig, so the launcher rule
        // (environment > 0) would accept --lighting-denoise off (the test above fails).
        auto chainWithoutTransparency = [](std::string_view s) {
            if (TransmissionValidation::validScenario(s)) return TransmissionValidation::environmentRadiance(s);
            return MaterialValidation::validScenario(s) ? MaterialValidation::spec(s).environment : 0.0f;
        };
        CHECK(chainWithoutTransparency("oit-test-environment") == 0.0f);
    }
    CHECK_FALSE(TransparencyValidation::validScenario("oit-test-environment"));
    // An F15 transmission scenario (environment 0.5) behaves as before.
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs({"--bench", "2", "--material-scenario", "transmission-rtoff", "--reflections", "off", "--lighting-denoise", "off"}, o, error));
    CHECK(error.find("--lighting-denoise custom") != std::string::npos);
    LaunchOptions ok;
    error.clear();
    const bool accepted = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", "transmission-rtoff", "--render-path", "visibility",
                                     "--lighting", "clustered", "--rt", "on", "--reflections", "off", "--lighting-denoise", "custom"},
                                    ok, error);
    CAPTURE(error);
    CHECK(accepted);
}

namespace {
// The keys of every tools/f16_keys/*.py between `# f16-keys begin` and `# f16-keys end`: (name, kind, scene or empty).
struct RunnerKey {
    std::string name, kind, scene;
};
std::vector<RunnerKey> runnerKeys() {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(std::string(PHOSPHOR_SOURCE_DIR) + "/tools/f16_keys"))
        if (entry.path().extension() == ".py") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    std::vector<RunnerKey> keys;
    const std::regex line(R"re(^\s*"([^"]+)": \{.*"kind": "([a-z0-9-]+)".*"scene": (None|"([^"]*)"))re");
    for (const auto& file : files) {
        std::ifstream in(file);
        std::string text;
        bool inside = false;
        while (std::getline(in, text)) {
            if (text.rfind("# f16-keys begin", 0) == 0) inside = true;
            else if (text.rfind("# f16-keys end", 0) == 0) inside = false;
            else if (inside) {
                std::smatch m;
                if (std::regex_search(text, m, line)) keys.push_back({m[1], m[2], m[4].matched ? m[4].str() : std::string()});
            }
        }
    }
    return keys;
}
} // namespace

TEST_CASE("F16 04: the bench and the runner registry (tools/f16_keys/*.py) list the same OIT scenes") {
    const std::vector<RunnerKey> keys = runnerKeys();
    REQUIRE(keys.size() > 60); // every key of the 39 ids and the pending rows is one line of the registry
    std::set<std::string> runnerBases, benchBases;
    for (const std::string_view name : TransparencyValidation::scenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : ParticleValidation::scenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : TransparencyValidation::litScenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : TransparencyValidation::litVariantScenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : TransparencyValidation::litShadowScenarios()) benchBases.insert(std::string(name));
    benchBases.insert(std::string(TransparencyValidation::PartialRenderRig)); // F16 ticket 12 (brief 12b): the partial-render rig, not one of the ten names
    for (const std::string_view name : TransparencyValidation::rasterScenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : TransparencyValidation::rasterVolumeScenarios()) benchBases.insert(std::string(name)); // F16 ticket 27
    for (const std::string_view name : TransparencyValidation::giRoomScenarios()) benchBases.insert(std::string(name));
    for (const std::string_view name : TransparencyValidation::cullScenarios()) benchBases.insert(std::string(name)); // F16 ticket 19 (brief 19b): the cull rigs
    benchBases.insert(std::string(TransparencyValidation::RasterThinOverlap)); // F16 ticket 26 (brief 26a1): not one of the four raster rigs
    benchBases.insert(std::string(TransparencyValidation::RouteGlass));        // F16 ticket 26 (brief 26a1): route-glass@model, route-glass@m1
    benchBases.insert(std::string(TransparencyValidation::RouteMixed));        // F16 ticket 26 (brief 26a1): route-mixed@m1
    for (const std::string_view name : TransparencyValidation::fogScenarios()) benchBases.insert(std::string(name)); // F16 ticket 17
    for (const std::string_view name : TransparencyValidation::rasterExitScenarios()) benchBases.insert(std::string(name)); // F16 ticket 27b
    for (const std::string_view name : TransparencyValidation::rasterLiquidScenarios()) benchBases.insert(std::string(name)); // F16 ticket 28
    for (const std::string_view name : TransparencyValidation::rasterDispersionScenarios()) benchBases.insert(std::string(name)); // F16 ticket 29
    size_t withScene = 0;
    for (const RunnerKey& key : keys) {
        // Kinds without a bench scene, placeholders and the cost rigs of ticket 45 do not name one.
        if (key.kind == "ctest" || key.kind == "script" || key.kind == "absence" || key.kind == "gltf-scene" || key.kind == "clip" ||
            key.kind == "vc-asset" || key.kind == "pending" || key.name.rfind("pending:", 0) == 0 || key.name.rfind("cost-", 0) == 0)
            continue;
        if (key.scene.empty()) continue; // no bench scene yet ("scene": None): listed, never captured
        CAPTURE(key.name);
        CAPTURE(key.scene);
        CHECK((TransparencyValidation::validScenario(key.scene) || ParticleValidation::validScenario(key.scene))); // `/k=v` forms resolve; the `@variant` of a key name is not part of a scene
        runnerBases.insert(key.scene.substr(0, key.scene.find('/')));
        ++withScene;
    }
    CHECK(withScene == 281); // twelve gate keys (ten with a capture of their own, OIT-2 and OIT-3 over them) and thirteen support captures, nine of 31a (six count keys, three particles-budget captures), three overflow-view captures of ticket 10 and three captures of ticket 11 (the unsorted arm, two sort-limit rigs) and sixteen keys of 13b (six ovf-pair keys, ten support captures) and nine lit keys of ticket 14a (seven captures, lit-grid / lit-limit over them) and nine keys of ticket 14b (six bench captures, lit-features / lit-textured / lit-textured-tt over them) and six lit-shadow keys of ticket 15a (five captures, lit-shadow@rt over four of them) and six keys of ticket 12 (five fixture captures and the forced-Apple9 over-cap capture) and twenty-eight raster-transport keys of ticket 25b (each with a capture of its own) and seven lit-shadow keys of ticket 15b (six captures, lit-shadow@csm over five of them) and eleven gi-room keys of ticket 16 (nine captures, gi-room@gi and gi-room@gi@rt over four each) and twenty keys of ticket 26 (brief 26a1: nine support captures, ten keys with a capture of their own and route-mixed@m1-roi over two of them) and sixteen fog keys of ticket 17 (twelve captures; fog-pane, fog-pane@fog2, fog-pane-csm and fog-pane-400 over them) and one report-only fogged raster-glass key of ticket 26b (ras-thin-smooth@fog) and thirty keys of ticket 19 (brief 19b: the keys of tools/f16_keys/19.py with a bench scene; its three vc-asset keys name the glTF plane, not a bench scene) and thirteen raster-volume keys of ticket 27 (each with a capture of its own) and seventeen exit keys of ticket 27b (each with a capture of its own) and ten liquid keys of ticket 28 (each with a capture of its own) and seventeen dispersion keys of ticket 29 (the sixteen keys of tools/f16_keys/29.py and the dispersive liquid row of tools/f16_keys/28.py, each with a capture of its own; the two RAS-6 rows of tools/f16_keys/04.py keep no scene) and eight keys of ticket 19 (brief 19c: tools/f16_keys/19c.py, the three ovf-lit reruns and their five support captures; the rigs and fog-pane-bg@fog stay 15b's, 16's and 17's keys) and two keys of ticket 27 (grazing: ras-thin-smooth/grazing=1@opaque and the report-only ras-thin-smooth/grazing=1@report, each with a capture of its own) and two keys of the closure round (27c case iv: the soft emitter's support capture ras-foreground/emitter=soft@opaque and ras-foreground@emitter-soft, each with a capture of its own) and nine list captures of ticket 11 (F16 closure OIT5: the seven oit-planes-4 orders and the two oit-quads orders that oit-planes-4@lists reads; the lists key itself names no scene)
    CHECK(runnerBases == benchBases);
    // Negative control: a runner scene the bench does not know is not valid.
    CHECK_FALSE(TransparencyValidation::validScenario("oit-planes-5"));
    CHECK(runnerBases.count("oit-planes-5") == 0);
}

// --- F16 14a1: the lit rigs of ticket 14a (numbers typed from the brief and the ticket) -----------------------------------------------
#include "renderer/scene_extract.h"
#include <cstring>

namespace {
struct LitRow {
    const char* name;
    TransparencyScenarioSpec::Lit lit;
    bool blend;
    float alpha;
    u32 lights;
};
constexpr LitRow kLitRows[6] = {
    {"lit-grid-opaque", TransparencyScenarioSpec::Lit::Grid, false, 1.0f, 0},
    {"lit-grid-alpha1", TransparencyScenarioSpec::Lit::Grid, true, 1.0f, 0},
    {"lit-grid-half", TransparencyScenarioSpec::Lit::Grid, true, 0.5f, 0},
    {"lit-limit-12", TransparencyScenarioSpec::Lit::Limit, true, 1.0f, 12},
    {"lit-limit-8ref", TransparencyScenarioSpec::Lit::Limit, true, 1.0f, 8},
    {"lit-limit-7ref", TransparencyScenarioSpec::Lit::Limit, true, 1.0f, 7},
};

// The hue k / 12 colours of the limit rig's point lights (the brief's table).
constexpr float kLitHue[12][3] = {{1, 0, 0}, {1, 0.5f, 0}, {1, 1, 0}, {0.5f, 1, 0}, {0, 1, 0}, {0, 1, 0.5f},
                                  {0, 1, 1}, {0, 0.5f, 1}, {0, 0, 1}, {0.5f, 0, 1}, {1, 0, 1}, {1, 0, 0.5f}};

std::vector<GPULight> litLights(World& w) {
    w.store.sync(w.ecs, w.scene);
    std::vector<GPULight> lights;
    extractLights(w.ecs, lights);
    return lights;
}

// The instance whose transform position equals `at` (exact), or INVALID_ENTITY.
EntityID instanceAt(World& w, glm::vec3 at) {
    const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
    for (u32 i = 0; i < instances.size(); ++i) {
        const EntityID e = instances.entities()[i];
        if (std::as_const(w.ecs).getComponent<TransformComponent>(e).position == at) return e;
    }
    return INVALID_ENTITY;
}

u32 instanceCount(World& w) { return std::as_const(w.ecs).getArray<MeshInstanceComponent>().size(); }
} // namespace

TEST_CASE("F16 14a1 R1: the lit rigs are bench scenes outside the ten OIT names") {
    const auto lit = TransparencyValidation::litScenarios();
    REQUIRE(lit.size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        CAPTURE(kLitRows[i].name);
        CHECK(lit[i] == kLitRows[i].name);
        CHECK(TransparencyValidation::validScenario(kLitRows[i].name));
        CHECK(TransparencyValidation::spec(kLitRows[i].name).base == kLitRows[i].name); // RB11: not kAll[0]
        const TransparencyScenarioSpec s = TransparencyValidation::spec(kLitRows[i].name);
        CHECK(s.lit == kLitRows[i].lit);
        CHECK(s.litBlend == kLitRows[i].blend);
        CHECK(s.litAlpha == kLitRows[i].alpha);
        CHECK(s.litLights == kLitRows[i].lights);
        CHECK(s.route.empty());
        CHECK(s.toggleTarget.empty());
        CHECK(s.environment == 0.0f);
        const auto ten = TransparencyValidation::scenarios();
        CHECK(std::find(ten.begin(), ten.end(), lit[i]) == ten.end());
    }
    CHECK(TransparencyValidation::validScenario("lit-grid-half/bg=1"));
    CHECK(TransparencyValidation::spec("lit-grid-half/bg=1").base == "lit-grid-half");
    CHECK(TransparencyValidation::spec("lit-grid-half/bg=1").bg);
    for (const char* bad : {"lit-grid-alpha1/bg=1", "lit-grid-opaque/light=1", "lit-limit-12/bg=1", "lit-limit-9", "lit-grid", "lit-grid-half/bg=0",
                            "lit-grid-half/bg=1/bg=1", "lit-grid-half/"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10);
    // Control: the ten and 24's route rigs keep their own stable bases.
    CHECK(TransparencyValidation::spec("oit-backdrop").base == "oit-backdrop");
    CHECK(TransparencyValidation::spec("route-glass").base == "route-glass");
    CHECK(TransparencyValidation::spec("oit-backdrop").lit == TransparencyScenarioSpec::Lit::None);
}

TEST_CASE("F16 14a1 R2: lit-grid builds 35 single-sided spheres, the back plane, four lights in order and the camera") {
    for (const char* name : {"lit-grid-alpha1", "lit-grid-opaque", "lit-grid-half"}) {
        CAPTURE(name);
        World w;
        TransparencyValidation bench(name);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 36);
        CHECK(bench.blended().size() == (std::string_view(name) == "lit-grid-opaque" ? 0u : 35u));
        const EntityID sphere = instanceAt(w, {1.0f, 2.0f, 0.0f}); // row 2, column 4
        REQUIRE(sphere != INVALID_ENTITY);
        const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(sphere).materialIndex;
        CHECK(index == libraryIndex(w.scene, "lit-sphere-2-4"));
        const GPUMaterial& g = w.scene.materials()[index];
        CHECK(g.roughness == 0.7f);
        CHECK(g.metallic == 0.5f);
        CHECK(g.baseColor[0] == 0.8f);
        CHECK(g.baseColor[1] == 0.35f);
        CHECK(g.baseColor[2] == 0.15f);
        CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
        CHECK((g.flags & MATERIAL_FLAG_UNLIT) == 0);
        CHECK(((g.flags & MATERIAL_FLAG_BLEND) != 0) == (std::string_view(name) != "lit-grid-opaque"));
        CHECK(g.baseColor[3] == (std::string_view(name) == "lit-grid-half" ? 0.5f : 1.0f));
        const EntityID plane = instanceAt(w, {0.0f, 2.0f, -2.0f});
        REQUIRE(plane != INVALID_ENTITY);
        const GPUMaterial& p = w.scene.materials()[libraryIndex(w.scene, "lit-back-plane")];
        CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(plane).materialIndex == libraryIndex(w.scene, "lit-back-plane"));
        CHECK((p.flags & MATERIAL_FLAG_BLEND) == 0);
        CHECK(p.baseColor[0] == 0.2f);
        CHECK(p.baseColor[1] == 0.2f);
        CHECK(p.baseColor[2] == 0.2f);
        const std::vector<GPULight> lights = litLights(w);
        REQUIRE(lights.size() == 4);
        CHECK(lights[0].type == 0);
        CHECK(lights[1].type == 1);
        CHECK(lights[2].type == 1);
        CHECK(lights[3].type == 2);
        CHECK(lights[0].intensity == 3.0f);
        CHECK(lights[1].intensity == 20.0f);
        CHECK(lights[2].intensity == 20.0f);
        CHECK(lights[3].intensity == 40.0f);
        CHECK(lights[3].outerCone == glm::radians(30.0f));
        CHECK(lights[3].innerCone == glm::radians(20.0f));
        const glm::vec3 expected = -glm::normalize(glm::vec3(-0.8f, 0.35f, -0.3f));
        for (int c = 0; c < 3; ++c) CHECK(std::abs(lights[0].direction[c] - expected[c]) < 1e-6f);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 2.0f, 5.5f));
        CHECK(camera.target == glm::vec3(0.0f, 2.0f, 0.0f));
        CHECK(camera.distance == 5.5f);
        bench.teardown(w.ecs, w.scene);
        CHECK(instanceCount(w) == 0);
        CHECK(litLights(w).empty());
    }
    // Control: /bg=1 omits the spheres, keeps the plane and the four lights.
    World w;
    TransparencyValidation bench("lit-grid-half/bg=1");
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    CHECK(instanceCount(w) == 1);
    CHECK(bench.blended().empty());
    CHECK(litLights(w).size() == 4);
}

TEST_CASE("F16 14a1 R3: lit-limit-N builds the pane and N point lights in increasing camera distance") {
    std::vector<GPULight> records[3];
    const u32 counts[3] = {12, 8, 7};
    const char* names[3] = {"lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"};
    for (int s = 0; s < 3; ++s) {
        CAPTURE(names[s]);
        World w;
        TransparencyValidation bench(names[s]);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 1);
        REQUIRE(bench.blended().size() == 1);
        const GPUMaterial& g = w.scene.materials()[std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.blended()[0]).materialIndex];
        CHECK((g.flags & MATERIAL_FLAG_BLEND) != 0);
        CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
        CHECK(g.roughness == 0.5f);
        CHECK(g.baseColor[0] == 0.8f);
        CHECK(g.metallic == 0.0f);
        records[s] = litLights(w);
        REQUIRE(records[s].size() == counts[s]);
        float previous = -1.0f;
        for (u32 k = 0; k < counts[s]; ++k) {
            const GPULight& l = records[s][k];
            CHECK(l.type == 1);
            CHECK(l.position[0] == (k % 2 == 1 ? -1.0f : 1.0f) * 0.3f * float(k + 1));
            CHECK(l.position[1] == 1.5f);
            CHECK(l.position[2] == 1.0f);
            CHECK(l.intensity == 5.0f);
            CHECK(l.range == 10.0f);
            CHECK(l.color[0] == kLitHue[k][0]);
            CHECK(l.color[1] == kLitHue[k][1]);
            CHECK(l.color[2] == kLitHue[k][2]);
            const float d2 = l.position[0] * l.position[0] + (l.position[1] - 1.5f) * (l.position[1] - 1.5f) + (l.position[2] - 4.0f) * (l.position[2] - 4.0f);
            CHECK(d2 > previous);
            previous = d2;
        }
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.5f, 4.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.5f, 0.0f));
    }
    CHECK(std::memcmp(records[0].data(), records[1].data(), 7 * sizeof(GPULight)) == 0);
    CHECK(std::memcmp(records[0].data(), records[2].data(), 7 * sizeof(GPULight)) == 0);
    CHECK(std::memcmp(records[0].data(), records[1].data(), 8 * sizeof(GPULight)) == 0); // the ticket's "same eight GPULight records"
    // Control: record 7 of lit-limit-12 differs from record 6.
    CHECK(std::memcmp(&records[0][7], &records[0][6], sizeof(GPULight)) != 0);
}

// --- F16 14b1: the lit variant rigs of ticket 14b (numbers typed from the brief and the ticket) ---------------------------------------
#include "renderer/material_description.h"

namespace {
struct VariantRow {
    const char* name;
    bool blend;
    TransparencyScenarioSpec::LitMaterials materials;
};
constexpr VariantRow kVariantRows[4] = {
    {"lit-features-opaque", false, TransparencyScenarioSpec::LitMaterials::Features},
    {"lit-features-alpha1", true, TransparencyScenarioSpec::LitMaterials::Features},
    {"lit-textured-opaque", false, TransparencyScenarioSpec::LitMaterials::Textured},
    {"lit-textured-alpha1", true, TransparencyScenarioSpec::LitMaterials::Textured},
};

const MaterialDescription& descriptionOf(World& w, const char* name) {
    return w.scene.materialDescriptions()[libraryIndex(w.scene, name)];
}

// Red channel of texel (x, y) of an RGBA8 checker image of side LitCheckerSide.
u8 texelRed(const std::vector<u8>& rgba, u32 x, u32 y) {
    return rgba[(static_cast<size_t>(y) * TransparencyValidation::LitCheckerSide + x) * 4u];
}

void buildVariant(World& w, TransparencyValidation& bench) {
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
}
} // namespace

TEST_CASE("F16 14b1 R4: the lit variant rigs are bench scenes outside the ten and the six lit rigs") {
    const auto variants = TransparencyValidation::litVariantScenarios();
    REQUIRE(variants.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        CAPTURE(kVariantRows[i].name);
        CHECK(variants[i] == kVariantRows[i].name);
        CHECK(TransparencyValidation::validScenario(kVariantRows[i].name));
        CHECK(TransparencyValidation::spec(kVariantRows[i].name).base == kVariantRows[i].name);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(kVariantRows[i].name);
        CHECK(s.lit == TransparencyScenarioSpec::Lit::Grid);
        CHECK(s.litBlend == kVariantRows[i].blend);
        CHECK(s.litMaterials == kVariantRows[i].materials);
        CHECK(s.litAlpha == 1.0f);
        CHECK(s.litLights == 0u);
        const auto ten = TransparencyValidation::scenarios();
        const auto lit = TransparencyValidation::litScenarios();
        CHECK(std::find(ten.begin(), ten.end(), variants[i]) == ten.end());
        CHECK(std::find(lit.begin(), lit.end(), variants[i]) == lit.end());
    }
    CHECK(TransparencyValidation::validScenario("lit-textured-alpha1/tt-twin=1"));
    const TransparencyScenarioSpec twin = TransparencyValidation::spec("lit-textured-alpha1/tt-twin=1");
    CHECK(twin.base == "lit-textured-alpha1");
    CHECK(twin.litTtTwin);
    CHECK_FALSE(twin.litTtPlain);
    CHECK(TransparencyValidation::validScenario("lit-textured-alpha1/tt-plain=1"));
    const TransparencyScenarioSpec plain = TransparencyValidation::spec("lit-textured-alpha1/tt-plain=1");
    CHECK(plain.litTtPlain);
    CHECK_FALSE(plain.litTtTwin);
    // D10 (closure round): the two scenes of the transformed-gradient twin.
    CHECK(TransparencyValidation::validScenario("lit-textured-alpha1/xf-candidate=1"));
    CHECK(TransparencyValidation::validScenario("lit-textured-alpha1/xf-twin=1"));
    const TransparencyScenarioSpec xfc = TransparencyValidation::spec("lit-textured-alpha1/xf-candidate=1");
    CHECK(xfc.base == "lit-textured-alpha1");
    CHECK(xfc.litXfCandidate);
    CHECK_FALSE(xfc.litXfTwin);
    CHECK_FALSE(xfc.litTtTwin);
    const TransparencyScenarioSpec xft = TransparencyValidation::spec("lit-textured-alpha1/xf-twin=1");
    CHECK(xft.litXfTwin);
    CHECK_FALSE(xft.litXfCandidate);
    for (const char* bad : {"lit-textured-opaque/tt-twin=1", "lit-features-alpha1/tt-twin=1", "lit-textured-alpha1/tt-twin=1/tt-plain=1",
                            "lit-textured-alpha1/tt-twin=0", "lit-textured-alpha1/bg=1", "lit-features", "lit-textured-half",
                            "lit-textured-opaque/xf-candidate=1", "lit-features-alpha1/xf-twin=1", "lit-textured-alpha1/xf-twin=0",
                            "lit-textured-alpha1/xf-candidate=1/xf-twin=1", "lit-textured-alpha1/xf-candidate=1/tt-twin=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
    }
    // Controls: the ten and the six lit rigs keep their lists, and a 14a rig keeps its base materials.
    CHECK(TransparencyValidation::litScenarios().size() == 6);
    CHECK(TransparencyValidation::scenarios().size() == 10);
    CHECK(TransparencyValidation::spec("lit-grid-alpha1").litMaterials == TransparencyScenarioSpec::LitMaterials::Base);
}

TEST_CASE("F16 14b1 R5: lit-features builds specular-grid-sun's 25 spheres on the grid's columns 1..5") {
    for (const char* name : {"lit-features-alpha1", "lit-features-opaque"}) {
        CAPTURE(name);
        const bool blend = std::string_view(name) == "lit-features-alpha1";
        World w;
        TransparencyValidation bench(name);
        buildVariant(w, bench);
        CHECK(instanceCount(w) == 26);
        CHECK(instanceAt(w, {-3.0f, 0.0f, 0.0f}) == INVALID_ENTITY);
        CHECK(instanceAt(w, {3.0f, 4.0f, 0.0f}) == INVALID_ENTITY);
        const MaterialDescription& a = descriptionOf(w, "lit-sphere-4-3"); // the sphere at (0, 4, 0)
        REQUIRE(a.specular.has_value());
        const SpecularBlock sa = a.specular.value_or(SpecularBlock{});
        CHECK(sa.ior == 1.33f);
        CHECK(sa.specularFactor == 0.5f);
        CHECK(sa.specularColor[0] == 2.0f);
        CHECK(sa.specularColor[1] == 2.0f);
        CHECK(sa.specularColor[2] == 2.0f);
        CHECK(a.base.metallic == 1.0f);
        CHECK(a.base.roughness == 0.35f);
        CHECK(a.base.baseColor[0] == 0.8f);
        CHECK(a.base.baseColor[1] == 0.35f);
        CHECK(a.base.baseColor[2] == 0.15f);
        CHECK(a.base.baseColor[3] == 1.0f);
        CHECK((a.base.alphaMode == MaterialAlphaMode::Blend) == blend);
        CHECK((a.base.alphaMode == MaterialAlphaMode::Opaque) == !blend);
        const MaterialDescription& b = descriptionOf(w, "lit-sphere-1-1"); // the sphere at (-2, 1, 0)
        REQUIRE(b.specular.has_value());
        const SpecularBlock sb = b.specular.value_or(SpecularBlock{});
        CHECK(sb.ior == 0.0f);
        CHECK(sb.specularFactor == 0.5f);
        CHECK(sb.specularColor[0] == 1.0f);
        CHECK(sb.specularColor[1] == 1.0f);
        CHECK(sb.specularColor[2] == 1.0f);
        CHECK(b.base.metallic == 0.0f);
        CHECK(w.store.featureUnion() == MATERIAL_FEATURE_SPECULAR_IOR);
        CHECK(litLights(w).size() == 4);
    }
    // Control: lit-grid carries no material feature and its 35 spheres.
    World w;
    TransparencyValidation bench("lit-grid-alpha1");
    buildVariant(w, bench);
    CHECK(w.store.featureUnion() == 0u);
    CHECK(instanceCount(w) == 36);
}

TEST_CASE("F16 14b1 R6: lit-textured carries the checker, the default normal and the per-slot transform on column 0") {
    {
        World w;
        TransparencyValidation bench("lit-textured-alpha1");
        buildVariant(w, bench);
        CHECK(instanceCount(w) == 36);
        REQUIRE(w.textures.uploads.size() == 5);
        const auto& checker = w.textures.uploads[4];
        CHECK(checker.width == 512u);
        CHECK(checker.height == 512u);
        CHECK_FALSE(checker.sRGB);
        CHECK(checker.rgba[0] == 51);
        CHECK(checker.rgba[1] == 51);
        CHECK(checker.rgba[2] == 51);
        CHECK(checker.rgba[3] == 255);
        CHECK(texelRed(checker.rgba, 32, 0) == 230);
        CHECK(texelRed(checker.rgba, 32, 32) == 51);
        CHECK(texelRed(checker.rgba, 511, 511) == 51);
        const MaterialDescription& c0 = descriptionOf(w, "lit-sphere-2-0");
        CHECK(c0.base.baseColorTexture.index == 4u);
        CHECK(c0.base.normalTexture.index == 1u);
        REQUIRE(c0.base.baseColorTexture.transform.has_value());
        const UvTransform t = c0.base.baseColorTexture.transform.value_or(UvTransform{});
        CHECK(t.offset[0] == 0.0625f);
        CHECK(t.offset[1] == 0.0f);
        CHECK(t.rotation == 0.0f);
        CHECK(t.scale[0] == 1.0f);
        CHECK(t.scale[1] == 1.0f);
        CHECK(analyzeTextureTransforms(c0).status == TextureTransformStatus::PerSlot);
        const MaterialDescription& c1 = descriptionOf(w, "lit-sphere-2-1");
        CHECK_FALSE(c1.base.baseColorTexture.transform.has_value());
        CHECK(analyzeTextureTransforms(c1).status == TextureTransformStatus::None);
        CHECK(w.store.textureTransformInUse());
    }
    {
        World w;
        TransparencyValidation bench("lit-textured-alpha1/tt-twin=1");
        buildVariant(w, bench);
        REQUIRE(w.textures.uploads.size() == 6);
        CHECK(texelRed(w.textures.uploads[5].rgba, 0, 0) == 230);
        CHECK(texelRed(w.textures.uploads[5].rgba, 32, 0) == 51);
        const MaterialDescription& c0 = descriptionOf(w, "lit-sphere-2-0");
        CHECK(c0.base.baseColorTexture.index == 5u);
        // D10: the twin's column 0 takes one whole texture period, so it is sampled on the transformed branch like the candidate.
        REQUIRE(c0.base.baseColorTexture.transform.has_value());
        CHECK(c0.base.baseColorTexture.transform->offset[0] == TransparencyValidation::LitTtTwinPeriod);
        CHECK(c0.base.baseColorTexture.transform->offset[1] == 0.0f);
        CHECK(analyzeTextureTransforms(c0).status == TextureTransformStatus::PerSlot);
        CHECK_FALSE(descriptionOf(w, "lit-sphere-2-1").base.baseColorTexture.transform.has_value());
        CHECK(w.store.textureTransformInUse());
    }
    {
        // D10: the candidate's column 0 goes through scale 2, a quarter turn and an offset on the base colour slot only (a per-slot transform, so the
        // transformed branch of sampleSlot runs with a matrix that is not the identity); no texture of its own.
        World w;
        TransparencyValidation bench("lit-textured-alpha1/xf-candidate=1");
        buildVariant(w, bench);
        CHECK(w.textures.uploads.size() == 5);
        const MaterialDescription& c0 = descriptionOf(w, "lit-sphere-2-0");
        CHECK(c0.base.baseColorTexture.index == 4u);
        REQUIRE(c0.base.baseColorTexture.transform.has_value());
        const UvTransform& t = *c0.base.baseColorTexture.transform;
        CHECK(t.scale[0] == TransparencyValidation::LitXfScale);
        CHECK(t.scale[1] == TransparencyValidation::LitXfScale);
        CHECK(t.rotation == TransparencyValidation::LitXfRotation);
        CHECK(t.offset[0] == TransparencyValidation::LitXfCandidateOffset);
        CHECK(t.offset[1] == 0.0f);
        CHECK(analyzeTextureTransforms(c0).status == TextureTransformStatus::PerSlot);
        CHECK_FALSE(descriptionOf(w, "lit-sphere-2-1").base.baseColorTexture.transform.has_value());
        CHECK(w.store.textureTransformInUse());
    }
    {
        // D10: the twin's column 0 carries the pre-baked checker (a sixth texture) under an offset-only transform, so it is sampled on the transformed
        // branch too, with an identity linear part.
        World w;
        TransparencyValidation bench("lit-textured-alpha1/xf-twin=1");
        buildVariant(w, bench);
        REQUIRE(w.textures.uploads.size() == 6);
        const MaterialDescription& c0 = descriptionOf(w, "lit-sphere-2-0");
        CHECK(c0.base.baseColorTexture.index == 5u);
        REQUIRE(c0.base.baseColorTexture.transform.has_value());
        const UvTransform& t = *c0.base.baseColorTexture.transform;
        CHECK(t.scale[0] == 1.0f);
        CHECK(t.scale[1] == 1.0f);
        CHECK(t.rotation == 0.0f);
        CHECK(t.offset[0] == 0.0f);
        CHECK(t.offset[1] == TransparencyValidation::LitXfTwinOffsetV);
        CHECK(analyzeTextureTransforms(c0).status == TextureTransformStatus::PerSlot);
        CHECK(w.store.textureTransformInUse());
    }
    {
        World w;
        TransparencyValidation bench("lit-textured-alpha1/tt-plain=1");
        buildVariant(w, bench);
        CHECK(w.textures.uploads.size() == 5);
        const MaterialDescription& c0 = descriptionOf(w, "lit-sphere-2-0");
        CHECK(c0.base.baseColorTexture.index == 4u);
        CHECK_FALSE(c0.base.baseColorTexture.transform.has_value());
        CHECK_FALSE(w.store.textureTransformInUse());
    }
    {
        World w;
        TransparencyValidation bench("lit-textured-opaque");
        buildVariant(w, bench);
        const GPUMaterial& g = w.scene.materials()[libraryIndex(w.scene, "lit-sphere-2-3")];
        CHECK((g.flags & MATERIAL_FLAG_BLEND) == 0);
    }
    // D10: the pre-baked checker is the plain checker looked up through uv' = M uv (M = [[0, -2], [2, 0]]), typed here from that matrix at every texel centre,
    // and the offsets of the pair differ by exactly one checker period after the matrix (so the pair is equal, not shifted).
    {
        const std::vector<u8> plainTexels = TransparencyValidation::litChecker(false);
        const std::vector<u8> bakedTexels = TransparencyValidation::litXfTwinChecker();
        REQUIRE(bakedTexels.size() == plainTexels.size());
        u32 mismatches = 0, dark = 0;
        for (u32 y = 0; y < 512; ++y)
            for (u32 x = 0; x < 512; ++x) {
                const double u = (x + 0.5) / 512.0, v = (y + 0.5) / 512.0;
                const double mu = -2.0 * v, mv = 2.0 * u; // M z
                const int tx = int(std::floor(mu * 512.0)) & 511, ty = int(std::floor(mv * 512.0)) & 511;
                const u8 want = plainTexels[(size_t(ty) * 512 + size_t(tx)) * 4];
                const u8 got = bakedTexels[(size_t(y) * 512 + size_t(x)) * 4];
                if (want != got) ++mismatches;
                if (got == 51) ++dark;
            }
        CHECK(mismatches == 0u);
        CHECK(dark == 512u * 512u / 2u); // a checker: half of the texels
        CHECK(bakedTexels != plainTexels);
        const double twinShift = double(TransparencyValidation::LitXfTwinOffsetV) * 2.0; // M * (0, offsetV) = (-2 offsetV, 0)
        const double period    = 2.0 * 32.0 / 512.0;                                    // two cells of the plain checker, in uv
        const double delta     = double(TransparencyValidation::LitXfCandidateOffset) + twinShift;
        CHECK(std::fabs(delta / period - std::round(delta / period)) < 1e-6);
        CHECK(std::round(delta / period) == 1.0);
    }
    const std::vector<u8> plainChecker = TransparencyValidation::litChecker(false);
    CHECK(plainChecker.size() == 1048576);
    CHECK(texelRed(plainChecker, 64, 0) == 51);
    CHECK(texelRed(TransparencyValidation::litChecker(true), 0, 0) == 230);
    // Control: a 14a grid registers no texture of its own.
    World w;
    TransparencyValidation bench("lit-grid-alpha1");
    buildVariant(w, bench);
    CHECK(w.textures.uploads.size() == 4);
}

// --- F16 15a1: the lit-shadow rigs of ticket 15a (numbers typed from the brief and the ticket) -----------------------------------------
namespace {
struct ShadowRow {
    const char* name;
    bool blend;
    float alpha;
};
constexpr ShadowRow kShadowRows[3] = {
    {"lit-shadow-opaque", false, 1.0f},
    {"lit-shadow-alpha1", true, 1.0f},
    {"lit-shadow-half", true, 0.5f},
};

// The world position of `p` projected onto the plane y = paneY along `towardSun` (p - L (p.y - paneY) / L.y), in double precision.
std::array<double, 3> projectOntoPane(std::array<double, 3> p, std::array<double, 3> towardSun, double paneY) {
    const double k = (p[1] - paneY) / towardSun[1];
    return {p[0] - towardSun[0] * k, paneY, p[2] - towardSun[2] * k};
}
} // namespace

TEST_CASE("F16 15a1 R1: the lit-shadow rigs are bench scenes outside the ten OIT names and the lit rigs") {
    const auto shadow = TransparencyValidation::litShadowScenarios();
    REQUIRE(shadow.size() == 3);
    const auto ten = TransparencyValidation::scenarios();
    const auto lit = TransparencyValidation::litScenarios();
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(kShadowRows[i].name);
        CHECK(shadow[i] == kShadowRows[i].name);
        CHECK(TransparencyValidation::validScenario(kShadowRows[i].name));
        const TransparencyScenarioSpec s = TransparencyValidation::spec(kShadowRows[i].name);
        CHECK(s.base == kShadowRows[i].name);
        CHECK(s.lit == TransparencyScenarioSpec::Lit::Shadow);
        CHECK(s.litBlend == kShadowRows[i].blend);
        CHECK(s.litAlpha == kShadowRows[i].alpha);
        CHECK(s.environment == 0.0f);
        CHECK(std::find(ten.begin(), ten.end(), shadow[i]) == ten.end());
        CHECK(std::find(lit.begin(), lit.end(), shadow[i]) == lit.end());
    }
    CHECK(TransparencyValidation::validScenario("lit-shadow-half/bg=1"));
    CHECK(TransparencyValidation::spec("lit-shadow-half/bg=1").base == "lit-shadow-half");
    CHECK(TransparencyValidation::spec("lit-shadow-half/bg=1").bg);
    for (const char* bad : {"lit-shadow-alpha1/bg=1", "lit-shadow-opaque/light=1", "lit-shadow-half/bg=2", "lit-shadow", "lit-shadow-half/bg=1/bg=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
    }
    // Control: the clause displaces neither the lit rigs nor the ten.
    CHECK(TransparencyValidation::spec("lit-grid-half").base == "lit-grid-half");
    CHECK(TransparencyValidation::spec("oit-backdrop").base == "oit-backdrop");
}

TEST_CASE("F16 15a1 R2: lit-shadow builds the floor, the pane, three opaque casters, the sun and the camera") {
    for (const char* name : {"lit-shadow-opaque", "lit-shadow-alpha1", "lit-shadow-half"}) {
        CAPTURE(name);
        const bool blended = std::string_view(name) != "lit-shadow-opaque";
        World w;
        TransparencyValidation bench(name);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 5);
        CHECK(bench.blended().size() == (blended ? 1u : 0u));
        const EntityID pane = instanceAt(w, {0.0f, 0.5f, 0.0f});
        REQUIRE(pane != INVALID_ENTITY);
        const u32 paneIndex = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(pane).materialIndex;
        CHECK(paneIndex == libraryIndex(w.scene, "lit-shadow-pane"));
        const GPUMaterial& p = w.scene.materials()[paneIndex];
        CHECK(p.baseColor[0] == 0.8f);
        CHECK(p.baseColor[1] == 0.8f);
        CHECK(p.baseColor[2] == 0.8f);
        CHECK(p.roughness == 0.6f);
        CHECK(p.metallic == 0.0f);
        CHECK((p.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
        CHECK(((p.flags & MATERIAL_FLAG_BLEND) != 0) == blended);
        CHECK(p.baseColor[3] == (std::string_view(name) == "lit-shadow-half" ? 0.5f : 1.0f));
        const EntityID floor = instanceAt(w, {0.0f, 0.0f, 0.0f});
        REQUIRE(floor != INVALID_ENTITY);
        const u32 floorIndex = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(floor).materialIndex;
        CHECK(floorIndex == libraryIndex(w.scene, "lit-shadow-floor"));
        const GPUMaterial& f = w.scene.materials()[floorIndex];
        CHECK(f.baseColor[0] == 0.5f);
        CHECK(f.roughness == 1.0f);
        CHECK((f.flags & MATERIAL_FLAG_BLEND) == 0);
        for (const glm::vec3 at : {glm::vec3(-0.6f, 0.85f, 0.0f), glm::vec3(-1.4f, 0.76f, 0.8f), glm::vec3(1.2f, 1.1f, 0.3f)}) {
            const EntityID caster = instanceAt(w, at);
            REQUIRE(caster != INVALID_ENTITY);
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(caster).materialIndex;
            CHECK(index == libraryIndex(w.scene, "lit-shadow-caster"));
            const GPUMaterial& c = w.scene.materials()[index];
            CHECK(c.baseColor[0] == 0.3f);
            CHECK((c.flags & MATERIAL_FLAG_BLEND) == 0);
        }
        for (const EntityID e : {floor, pane}) {
            const glm::vec3 normal = std::as_const(w.ecs).getComponent<TransformComponent>(e).rotation * glm::vec3(0.0f, 0.0f, 1.0f);
            CHECK(std::abs(normal.x) < 1e-6f);
            CHECK(std::abs(normal.y - 1.0f) < 1e-6f);
            CHECK(std::abs(normal.z) < 1e-6f);
        }
        const std::vector<GPULight> lights = litLights(w);
        REQUIRE(lights.size() == 1);
        CHECK(lights[0].type == 0);
        CHECK(lights[0].intensity == 3.0f);
        const glm::vec3 expected = -glm::normalize(glm::vec3(0.35f, 0.85f, 0.4f));
        for (int c = 0; c < 3; ++c) CHECK(std::abs(lights[0].direction[c] - expected[c]) < 1e-6f);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 3.2f, 4.2f));
        CHECK(camera.target == glm::vec3(0.0f, 0.5f, 0.0f));
        CHECK(camera.distance == 4.993f);
    }
    // Control: the /bg=1 twin has no pane.
    World w;
    TransparencyValidation bench("lit-shadow-half/bg=1");
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    CHECK(instanceCount(w) == 4);
    CHECK(bench.blended().empty());
    CHECK(instanceAt(w, {0.0f, 0.5f, 0.0f}) == INVALID_ENTITY);
    CHECK(litLights(w).size() == 1);
}

TEST_CASE("F16 15a1 R3: the pane shadows of the three casters (ticket geometry)") {
    World w;
    TransparencyValidation bench("lit-shadow-alpha1");
    bench.setup(w.ecs, w.scene, w.textures);
    const std::vector<GPULight> lights = litLights(w);
    REQUIRE(lights.size() == 1);
    // L = minus the sun record's direction (the direction towards the sun).
    const std::array<double, 3> L{-double(lights[0].direction[0]), -double(lights[0].direction[1]), -double(lights[0].direction[2])};
    const EntityID pane = instanceAt(w, {0.0f, 0.5f, 0.0f});
    REQUIRE(pane != INVALID_ENTITY);
    const double paneY = double(std::as_const(w.ecs).getComponent<TransformComponent>(pane).position.y);
    // The bar's centre line end points, the plate's centre, the sphere's centre.
    const std::array<double, 3> bar0 = projectOntoPane({-0.6, 0.85, -1.5}, L, paneY);
    const std::array<double, 3> bar1 = projectOntoPane({-0.6, 0.85, 1.5}, L, paneY);
    CHECK(std::abs(bar0[0] - (-0.744)) < 0.002);
    CHECK(std::abs(bar0[2] - (-1.665)) < 0.002);
    CHECK(std::abs(bar1[0] - (-0.744)) < 0.002);
    CHECK(std::abs(bar1[2] - 1.335) < 0.002);
    const std::array<double, 3> plate = projectOntoPane({-1.4, 0.76, 0.8}, L, paneY);
    CHECK(std::abs(plate[0] - (-1.507)) < 0.002);
    CHECK(std::abs(plate[1] - 0.5) < 0.002);
    CHECK(std::abs(plate[2] - 0.678) < 0.002);
    const std::array<double, 3> sphere = projectOntoPane({1.2, 1.1, 0.3}, L, paneY);
    CHECK(std::abs(sphere[0] - 0.953) < 0.002);
    CHECK(std::abs(sphere[2] - 0.018) < 0.002);
    // The umbra extents: the projections of the built casters' eight box corners (position +- scale / 2).
    auto extents = [&](glm::vec3 at) {
        const EntityID e = instanceAt(w, at);
        REQUIRE(e != INVALID_ENTITY);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
        std::array<double, 4> box{1e9, -1e9, 1e9, -1e9}; // x min, x max, z min, z max
        for (int corner = 0; corner < 8; ++corner) {
            const std::array<double, 3> p{double(t.position.x) + ((corner & 1) ? 0.5 : -0.5) * double(t.scale.x),
                                          double(t.position.y) + ((corner & 2) ? 0.5 : -0.5) * double(t.scale.y),
                                          double(t.position.z) + ((corner & 4) ? 0.5 : -0.5) * double(t.scale.z)};
            const std::array<double, 3> q = projectOntoPane(p, L, paneY);
            box[0] = std::min(box[0], q[0]);
            box[1] = std::max(box[1], q[0]);
            box[2] = std::min(box[2], q[2]);
            box[3] = std::max(box[3], q[2]);
        }
        return box;
    };
    const std::array<double, 4> barBox = extents({-0.6f, 0.85f, 0.0f});
    CHECK(std::abs(barBox[0] - (-0.885)) < 0.002);
    CHECK(std::abs(barBox[1] - (-0.603)) < 0.002);
    CHECK(std::abs(barBox[2] - (-1.712)) < 0.002);
    CHECK(std::abs(barBox[3] - 1.382) < 0.002);
    const std::array<double, 4> plateBox = extents({-1.4f, 0.76f, 0.8f});
    CHECK(std::abs(plateBox[0] - (-2.011)) < 0.002);
    CHECK(std::abs(plateBox[1] - (-1.003)) < 0.002);
    CHECK(std::abs(plateBox[2] - 0.173) < 0.002);
    CHECK(std::abs(plateBox[3] - 1.182) < 0.002);
    // TOLERANCE CHECK (not a control of code under test): a sun with its x and z components swapped moves the plate's centre by more than
    // 0.01 in x, so the 0.002 tolerance separates the rig's sun from a mirrored one.
    const std::array<double, 3> mirrored = projectOntoPane({-1.4, 0.76, 0.8}, {L[2], L[1], L[0]}, paneY);
    CHECK(std::abs(mirrored[0] - (-1.507)) > 0.01);
    // Control of code under test: the /bg=1 bench has no pane to read the height from.
    World w2;
    TransparencyValidation noPane("lit-shadow-half/bg=1");
    noPane.setup(w2.ecs, w2.scene, w2.textures);
    CHECK(instanceAt(w2, {0.0f, 0.5f, 0.0f}) == INVALID_ENTITY);
}

// --- F16 25b: the raster-transport rigs of ticket 25b (numbers typed from the brief and the ticket) ----------------------------------
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace {
struct RasPane {
    const char* name;
    glm::vec3 position, scale, base;
    float alpha, roughness, transmission, ior;
    bool blend;
};
constexpr std::array<const char*, 4> kRasNames{"ras-thin-smooth", "ras-thin-rough", "ras-blended-pane", "ras-budget-pane"};
// The ticket's tables, typed again (tint = (0.9, 0.55, 0.25)).
constexpr std::array<RasPane, 4> kRasSmooth{{
    {"ras-p0", {-0.65f, 1.65f, 0.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 1.0f, 0.0f, 1.0f, 1.5f, false},
    {"ras-p1", {0.65f, 1.65f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.0f, 1.0f, 1.5f, false},
    {"ras-p2", {-0.65f, 0.35f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.0f, 0.5f, 1.5f, false},
    {"ras-p3", {0.65f, 0.35f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.0f, 1.0f, 1.33f, false},
}};
constexpr std::array<RasPane, 4> kRasRough{{
    {"ras-p0", {-0.65f, 1.65f, 0.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 1.0f, 0.2f, 1.0f, 1.5f, false},
    {"ras-p1", {0.65f, 1.65f, 0.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 1.0f, 0.5f, 1.0f, 1.5f, false},
    {"ras-p2", {-0.65f, 0.35f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.2f, 1.0f, 1.33f, false},
    {"ras-p3", {0.65f, 0.35f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.5f, 0.5f, 1.5f, false},
}};
constexpr std::array<RasPane, 2> kRasBlended{{
    {"ras-b0", {-0.65f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 0.5f, 0.2f, 1.0f, 1.5f, true},
    {"ras-b1", {0.65f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 0.5f, 0.5f, 1.0f, 1.5f, true},
}};
constexpr std::array<RasPane, 1> kRasBudget{{
    {"ras-budget-glass", {-2.055f, 1.0f, 0.0f}, {4.11f, 4.62f, 1.0f}, {1.0f, 1.0f, 1.0f}, 1.0f, 0.2f, 1.0f, 1.5f, false},
}};

// The base arguments of the common set R11 (the runner's base command plus `R11_EXTRA`, tools/f16_keys/25b.py).
std::vector<std::string> rasBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "custom", "--specular-ms", "on", "--post", "--upscaler", "native", "--transmission", "raster",
            "--pipeline-sync", "--lighting-seed", "1", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep"};
}

// Replace the value of an existing option, or append the pair.
void rasSet(std::vector<std::string>& args, const std::string& option, const std::string& value) {
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == option) {
            args[i + 1] = value;
            return;
        }
    args.push_back(option);
    args.push_back(value);
}

bool near(float a, float b) { return std::abs(a - b) < 1e-5f; }
} // namespace

TEST_CASE("F16 25b R1: the raster rigs are bench scenes outside the ten and the lit lists") {
    const auto raster = TransparencyValidation::rasterScenarios();
    REQUIRE(raster.size() == 4);
    for (size_t i = 0; i < 4; ++i) CHECK(raster[i] == kRasNames[i]);
    for (const char* name : kRasNames) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
        CHECK(TransparencyValidation::validScenario(std::string(name) + "/mirror=1"));
        const TransparencyScenarioSpec s = TransparencyValidation::spec(name);
        CHECK(s.base == name);
        CHECK(s.raster == name);
        CHECK_FALSE(s.mirror);
        CHECK_FALSE(s.untinted);
        CHECK_FALSE(s.grazing); // F16 ticket 27 (grazing)
        CHECK(TransparencyValidation::spec(std::string(name) + "/mirror=1").mirror);
        CHECK(TransparencyValidation::environmentRadiance(name) == 0.5f);
        CHECK(materialScenario(name).environment == 0.5f);
        for (const std::string_view other : TransparencyValidation::scenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litVariantScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litShadowScenarios()) CHECK(other != name);
    }
    for (const char* valid : {"ras-budget-pane/bg=1", "ras-thin-smooth/untinted=1", "ras-thin-smooth/untinted=1/mirror=1",
                              "ras-thin-smooth/mirror=1/untinted=1", "ras-thin-smooth/grazing=1", "ras-thin-smooth/grazing=1/untinted=1",
                              "ras-thin-smooth/untinted=1/grazing=1", "ras-thin-smooth/mirror=1/grazing=1"}) { // F16 ticket 27 (grazing): any order
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
        CHECK(TransparencyValidation::environmentRadiance(valid) == 0.5f);
        CHECK(materialScenario(valid).environment == 0.5f);
    }
    for (const char* refused : {"ras-thin-rough/untinted=1", "ras-thin-smooth/bg=1", "ras-budget-pane/bg=1/mirror=1", "ras-budget-pane/mirror=1/bg=1",
                                "ras-thin-smooth/mirror=1/mirror=1", "ras-thin-smooth/mirror=0", "ras-budget-pane/bg=1/bg=1", "ras-thin",
                                "ras-volume",
                                // F16 ticket 27 (grazing): /grazing=1 is ras-thin-smooth's, once, with its exact value
                                "ras-thin-smooth/grazing=1/grazing=1", "ras-thin-smooth/grazing=1/untinted=1/grazing=1", "ras-thin-smooth/grazing=0",
                                "ras-thin-smooth/grazing", "ras-thin-smooth/grazing=1/", "ras-thin-rough/grazing=1", "ras-blended-pane/grazing=1",
                                "ras-budget-pane/grazing=1", "ras-thin-overlap/grazing=1", "ras-volume-slab/grazing=1", "pyr-checker/grazing=1"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    const TransparencyScenarioSpec twin = TransparencyValidation::spec("ras-budget-pane/bg=1");
    CHECK(twin.base == "ras-budget-pane");
    CHECK(twin.bg);
    CHECK(TransparencyValidation::spec("ras-thin-smooth/untinted=1").untinted);
    CHECK(TransparencyValidation::spec("ras-thin-smooth/untinted=1").base == "ras-thin-smooth");
    CHECK(TransparencyValidation::spec("ras-thin-smooth/untinted=1/mirror=1").mirror);
    // Controls: the existing rigs keep their stable views and environments.
    CHECK(TransparencyValidation::spec("route-glass").base == "route-glass");
    CHECK(TransparencyValidation::spec("lit-shadow-half").base == "lit-shadow-half");
    CHECK(TransparencyValidation::environmentRadiance("pyr-checker") == 0.0f);
}

TEST_CASE("F16 25b R2: the raster rigs build the emissive checker, the glass panes and the camera") {
    struct Rig {
        const char* scenario;
        u32 instances;
    };
    for (const Rig& rig : {Rig{"ras-thin-smooth", 388}, Rig{"ras-thin-rough", 388}, Rig{"ras-blended-pane", 386}, Rig{"ras-budget-pane", 385},
                           Rig{"ras-budget-pane/bg=1", 384}}) {
        CAPTURE(rig.scenario);
        World w;
        TransparencyValidation bench(rig.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == rig.instances);
        CHECK(bench.backdrop().size() == 384);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.0f, 4.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.0f, 0.0f));
        CHECK(camera.distance == 4.0f);
        CHECK_FALSE(camera.orbit);
    }
    {
        World w;
        TransparencyValidation bench("ras-thin-smooth");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        REQUIRE(bench.backdrop().size() == 384);
        auto cell = [&](size_t index) -> const TransformComponent& {
            return std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[index]);
        };
        auto material = [&](size_t index) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.backdrop()[index]).materialIndex; };
        const u32 bright = libraryIndex(w.scene, "ras-checker-bright"), dim = libraryIndex(w.scene, "ras-checker-dim");
        struct Cell {
            size_t index;
            float x, y;
            u32 material;
        };
        for (const Cell& c : {Cell{0, -4.6f, -1.0f, bright}, Cell{1, -4.2f, -1.0f, dim}, Cell{24, -4.6f, -0.6f, dim}, Cell{383, 4.6f, 5.0f, bright}}) {
            CAPTURE(c.index);
            CHECK(near(cell(c.index).position.x, c.x));
            CHECK(near(cell(c.index).position.y, c.y));
            CHECK(near(cell(c.index).position.z, -3.0f));
            CHECK(near(cell(c.index).scale.x, 0.4f));
            CHECK(near(cell(c.index).scale.y, 0.4f));
            CHECK(near(cell(c.index).scale.z, 1.0f));
            CHECK(material(c.index) == c.material);
        }
        struct Checker {
            const char* name;
            float radiance;
        };
        for (const Checker& c : {Checker{"ras-checker-bright", 2.0f}, Checker{"ras-checker-dim", 1.0f}}) {
            CAPTURE(c.name);
            const u32 index = libraryIndex(w.scene, c.name);
            const MaterialDescription& d = w.scene.materialDescriptions()[index];
            CHECK(d.base.baseColor == std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f});
            CHECK(d.base.metallic == 0.0f);
            CHECK(d.base.roughness == 1.0f);
            CHECK(d.base.emissive == std::array<float, 3>{c.radiance, c.radiance, c.radiance});
            CHECK_FALSE(d.base.unlit);
            CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
            CHECK((w.scene.materials()[index].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
            CHECK((w.scene.materials()[index].flags & MATERIAL_FLAG_BLEND) == 0);
        }
    }
    {
        World w;
        TransparencyValidation bench("ras-budget-pane");
        bench.setup(w.ecs, w.scene, w.textures);
        REQUIRE(bench.backdrop().size() == 384);
        const TransformComponent& first = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[0]);
        const TransformComponent& last = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[383]);
        CHECK(near(first.position.x, -9.2f));
        CHECK(near(first.position.y, -2.0f));
        CHECK(near(first.position.z, -3.0f));
        CHECK(near(last.position.x, 9.2f));
        CHECK(near(last.position.y, 10.0f));
        CHECK(near(first.scale.x, 0.8f));
        CHECK(near(first.scale.y, 0.8f));
        CHECK(near(first.scale.z, 1.0f));
    }
    auto checkPanes = [](const char* scenario, const RasPane* panes, size_t count, bool untinted) {
        CAPTURE(scenario);
        World w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        for (size_t k = 0; k < count; ++k) {
            const RasPane& pane = panes[k];
            CAPTURE(pane.name);
            const EntityID e = instanceAt(w, pane.position);
            REQUIRE(e != INVALID_ENTITY);
            CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.x, pane.scale.x));
            CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.y, pane.scale.y));
            CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.z, pane.scale.z));
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, pane.name));
            const MaterialDescription& d = w.scene.materialDescriptions()[index];
            const glm::vec3 base = untinted ? glm::vec3(1.0f) : pane.base;
            CHECK(d.base.baseColor == std::array<float, 4>{base.x, base.y, base.z, pane.alpha});
            CHECK(d.base.roughness == pane.roughness);
            CHECK(d.base.metallic == 0.0f);
            CHECK(d.base.doubleSided);
            CHECK(d.transmission.value_or(TransmissionBlock{}).factor == pane.transmission);
            CHECK(d.specular.has_value());
            CHECK(d.specular.value_or(SpecularBlock{}).ior == pane.ior);
            CHECK_FALSE(d.volume.has_value());
            const GPUMaterial& g = w.scene.materials()[index];
            CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
            CHECK(((g.flags & MATERIAL_FLAG_BLEND) != 0) == pane.blend);
            CHECK((g.flags & MATERIAL_FLAG_UNLIT) == 0);
        }
    };
    checkPanes("ras-thin-smooth", kRasSmooth.data(), kRasSmooth.size(), false);
    checkPanes("ras-thin-rough", kRasRough.data(), kRasRough.size(), false);
    checkPanes("ras-blended-pane", kRasBlended.data(), kRasBlended.size(), false);
    checkPanes("ras-budget-pane", kRasBudget.data(), kRasBudget.size(), false);
    checkPanes("ras-thin-smooth/untinted=1", kRasSmooth.data(), kRasSmooth.size(), true);
    // Control: the /bg=1 twin has no glass at the budget pane's position.
    World w;
    TransparencyValidation bg("ras-budget-pane/bg=1");
    bg.setup(w.ecs, w.scene, w.textures);
    CHECK(instanceAt(w, {-2.055f, 1.0f, 0.0f}) == INVALID_ENTITY);
}

TEST_CASE("F16 25b R3: /mirror=1 mirrors the first pane in its local space (M * S)") {
    struct Rig {
        const char* scenario;
        glm::vec3 position, size;
    };
    for (const Rig& rig : {Rig{"ras-thin-smooth/mirror=1", {-0.65f, 1.65f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                           Rig{"ras-blended-pane/mirror=1", {-0.65f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                           Rig{"ras-budget-pane/mirror=1", {-2.055f, 1.0f, 0.0f}, {4.11f, 4.62f, 1.0f}}}) {
        CAPTURE(rig.scenario);
        World w;
        TransparencyValidation bench(rig.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        const EntityID first = instanceAt(w, rig.position);
        REQUIRE(first != INVALID_ENTITY);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(first);
        CHECK(t.position == rig.position);
        const glm::mat4 expected = glm::translate(glm::mat4(1.0f), rig.position) * glm::mat4_cast(glm::quat(1.0f, 0.0f, 0.0f, 0.0f)) *
                                   glm::scale(glm::mat4(1.0f), rig.size) * glm::scale(glm::mat4(1.0f), glm::vec3(-1.0f, 1.0f, 1.0f));
        for (int column = 0; column < 4; ++column)
            for (int row = 0; row < 4; ++row) CHECK(std::abs(t.worldMatrix[column][row] - expected[column][row]) < 1e-6f);
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e = instances.entities()[i];
            if (std::find(bench.backdrop().begin(), bench.backdrop().end(), e) != bench.backdrop().end()) continue;
            const bool flagged = (w.store.instances()[w.store.slotOf(e)].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flagged == (e == first));
        }
    }
    // Control: without the field no pane carries the flag.
    World w;
    TransparencyValidation plain("ras-thin-smooth");
    plain.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    u32 flagged = 0;
    const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
    for (u32 i = 0; i < instances.size(); ++i)
        if ((w.store.instances()[w.store.slotOf(instances.entities()[i])].flags & INSTANCE_FLAG_MIRRORED) != 0u) ++flagged;
    CHECK(flagged == 0);
}

TEST_CASE("F16 27 (grazing): /grazing=1 yaws every pane of ras-thin-smooth to about 80 degrees of incidence and changes nothing else") {
    struct Pane {
        const char* name;
        glm::vec3 position;
        float yawSign; // +1 right of the camera axis (x > 0), -1 left of it
    };
    const std::array<Pane, 4> panes{{{"ras-p0", {-0.65f, 1.65f, 0.0f}, -1.0f},
                                     {"ras-p1", {0.65f, 1.65f, 0.0f}, +1.0f},
                                     {"ras-p2", {-0.65f, 0.35f, 0.0f}, -1.0f},
                                     {"ras-p3", {0.65f, 0.35f, 0.0f}, +1.0f}}};
    World w, plain;
    TransparencyValidation bench("ras-thin-smooth/grazing=1"), control("ras-thin-smooth");
    bench.setup(w.ecs, w.scene, w.textures);
    control.setup(plain.ecs, plain.scene, plain.textures);
    w.store.sync(w.ecs, w.scene);
    plain.store.sync(plain.ecs, plain.scene);
    CHECK(TransparencyValidation::spec("ras-thin-smooth/grazing=1").grazing);
    CHECK(TransparencyValidation::spec("ras-thin-smooth/grazing=1").base == "ras-thin-smooth");
    CHECK(instanceCount(w) == 388);
    CHECK(instanceCount(w) == instanceCount(plain));
    CHECK(bench.backdrop().size() == 384);
    CHECK(TransparencyValidation::RasterGrazingYawDegrees == 70.6f);
    // Same camera as the plain rig: (0, 1, 4) -> (0, 1, 0), 60 degrees vertical field of view, 16:9.
    const CameraSetup camera = bench.getDefaultCamera();
    CHECK(camera.position == control.getDefaultCamera().position);
    CHECK(camera.position == glm::vec3(0.0f, 1.0f, 4.0f));
    const float tanHalf = std::tan(glm::radians(30.0f)), aspect = 16.0f / 9.0f;
    // The incidence of the view ray on the pane plane for a given signed yaw (degrees), from the engine's own rotation convention.
    auto incidenceOf = [&](const Pane& pane, float yawDegrees) {
        const glm::vec3 normal = glm::angleAxis(glm::radians(yawDegrees), glm::vec3(0.0f, 1.0f, 0.0f)) * glm::vec3(0.0f, 0.0f, 1.0f);
        return glm::degrees(std::acos(glm::dot(normal, glm::normalize(camera.position - pane.position))));
    };
    for (const Pane& pane : panes) {
        CAPTURE(pane.name);
        const EntityID e = instanceAt(w, pane.position); // positions unchanged (exact match)
        REQUIRE(e != INVALID_ENTITY);
        const EntityID plainEntity = instanceAt(plain, pane.position);
        REQUIRE(plainEntity != INVALID_ENTITY);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
        const TransformComponent& p = std::as_const(plain.ecs).getComponent<TransformComponent>(plainEntity);
        // Sizes unchanged, the plain rig's pane keeps the identity rotation.
        CHECK(t.scale == p.scale);
        CHECK(t.scale == glm::vec3(1.0f, 1.0f, 1.0f));
        const glm::vec3 plainNormal = p.rotation * glm::vec3(0.0f, 0.0f, 1.0f);
        CHECK(near(plainNormal.x, 0.0f));
        CHECK(near(plainNormal.z, 1.0f));
        // A pure yaw about the pane's own Y axis of the documented size and sign.
        const float yaw = glm::radians(TransparencyValidation::RasterGrazingYawDegrees);
        const glm::vec3 normal = t.rotation * glm::vec3(0.0f, 0.0f, 1.0f);
        const glm::vec3 up = t.rotation * glm::vec3(0.0f, 1.0f, 0.0f);
        CHECK(near(normal.x, pane.yawSign * std::sin(yaw)));
        CHECK(near(normal.y, 0.0f));
        CHECK(near(normal.z, std::cos(yaw)));
        CHECK(near(up.x, 0.0f));
        CHECK(near(up.y, 1.0f));
        CHECK(near(up.z, 0.0f));
        // The normal swings away from the camera axis (its x has the sign of the pane's x) and the incidence is about 80 degrees.
        CHECK((normal.x > 0.0f) == (pane.position.x > 0.0f));
        const float incidence = incidenceOf(pane, pane.yawSign * TransparencyValidation::RasterGrazingYawDegrees);
        CHECK(incidence > 79.5f);
        CHECK(incidence < 80.5f);
        // Negative control: the opposite sign (turning towards the camera) gives 61.8 degrees, not about 80: the test measures the sign.
        CHECK(incidenceOf(pane, -pane.yawSign * TransparencyValidation::RasterGrazingYawDegrees) < 70.0f);
        // Every corner of the turned pane is inside the frame in front of the camera.
        for (const float cx : {-0.5f, 0.5f})
            for (const float cy : {-0.5f, 0.5f}) {
                const glm::vec3 corner = t.position + t.rotation * glm::vec3(cx * t.scale.x, cy * t.scale.y, 0.0f);
                const float depth = camera.position.z - corner.z;
                CHECK(depth > 3.0f);
                CHECK(std::abs(corner.x - camera.position.x) / depth < tanHalf * aspect);
                CHECK(std::abs(corner.y - camera.position.y) / depth < tanHalf);
            }
        // The material of the pane is the plain rig's (same description and flags, same library index).
        const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
        CHECK(index == libraryIndex(w.scene, pane.name));
        CHECK(index == std::as_const(plain.ecs).getComponent<MeshInstanceComponent>(plainEntity).materialIndex);
        const MaterialDescription& d = w.scene.materialDescriptions()[index];
        const MaterialDescription& pd = plain.scene.materialDescriptions()[index];
        CHECK(d.base.baseColor == pd.base.baseColor);
        CHECK(d.base.roughness == pd.base.roughness);
        CHECK(d.base.doubleSided == pd.base.doubleSided);
        CHECK(d.transmission.value_or(TransmissionBlock{}).factor == pd.transmission.value_or(TransmissionBlock{}).factor);
        CHECK(d.specular.value_or(SpecularBlock{}).ior == pd.specular.value_or(SpecularBlock{}).ior);
        CHECK(w.scene.materials()[index].flags == plain.scene.materials()[index].flags);
    }
    // Each turned pane stays on its side of the camera axis (its nearest x edge is 0.4 m or more from it): no two panes meet.
    for (const Pane& pane : panes) {
        const float halfWidth = 0.5f * std::cos(glm::radians(TransparencyValidation::RasterGrazingYawDegrees));
        CHECK(std::abs(pane.position.x) - halfWidth > 0.4f);
    }
    // /grazing=1 with /untinted=1 turns the same panes (white base colour); /grazing=1/mirror=1 keeps the mirrored first pane.
    for (const char* scenario : {"ras-thin-smooth/grazing=1/untinted=1", "ras-thin-smooth/grazing=1/mirror=1"}) {
        CAPTURE(scenario);
        World v;
        TransparencyValidation variant(scenario);
        variant.setup(v.ecs, v.scene, v.textures);
        const EntityID e = instanceAt(v, panes[1].position);
        REQUIRE(e != INVALID_ENTITY);
        const glm::vec3 normal = std::as_const(v.ecs).getComponent<TransformComponent>(e).rotation * glm::vec3(0.0f, 0.0f, 1.0f);
        CHECK(near(normal.x, std::sin(glm::radians(TransparencyValidation::RasterGrazingYawDegrees))));
    }
}

TEST_CASE("F16 25b R4: the common arguments (R11) are accepted, --lighting-denoise off is refused, the reference sets parse") {
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    std::string error;
    CAPTURE(error);
    CHECK(parse(rasBase("ras-thin-smooth"), error));
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--lighting-denoise", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--lighting-denoise custom") != std::string::npos);
    }
    {
        std::vector<std::string> args = rasBase("ras-blended-pane");
        rasSet(args, "--transmission", "auto");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--lighting-denoise", "off");
        rasSet(args, "--transmission", "rt");
        rasSet(args, "--rt", "on");
        rasSet(args, "--reflections", "rt");
        rasSet(args, "--reflection-samples", "8");
        rasSet(args, "--frames", "128");
        rasSet(args, "--capture-linear", "/tmp/r.pfm");
        rasSet(args, "--capture-linear-frame", "127");
        rasSet(args, "--capture-linear-accumulate", "112");
        rasSet(args, "--lighting-seed", "2");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--transmission", "rt");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--transmission rt requires --rt on") != std::string::npos);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--debug-material-module", "fast");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--transparency", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--transmission raster is refused with --transparency off") != std::string::npos);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        for (const char* token : {"--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off",
                                  "--fog-homogeneous", "--debug-lighting", "1"})
            args.emplace_back(token);
        std::vector<std::string> withOracle = args;
        withOracle.emplace_back("--volume-oracle");
        withOracle.emplace_back("/tmp/oracle");
        error.clear();
        CHECK(parse(withOracle, error));
        CAPTURE(error);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("Homogeneous fog requires") != std::string::npos);
    }
    {
        std::vector<std::string> args = rasBase("ras-budget-pane/bg=1");
        rasSet(args, "--resolution", "1920x1080");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
}

// F16 15b1 (runner side of ticket 15b): the acceptance of the ticket's cascade claim.
#include "renderer/shadow_settings.h"

TEST_CASE("F16 15b1 C1: the lit-shadow pane lies in cascade 0, below the opaque blend region") {
    const ShadowSettings defaults;
    CHECK(defaults.distance == 120.0f);
    CHECK(defaults.splitLambda == 0.6f);
    // The engine's camera near plane (src/app/engine.cpp:462; the shadow camera takes it, engine.cpp:1903).
    const float nearPlane = 0.05f;
    const std::array<float, 5> splits = shadowCascadeSplits(nearPlane, defaults.distance, defaults.splitLambda);
    CHECK(splits[1] > 12.22f);
    CHECK(splits[1] < 12.23f);
    // makeShadowCascades' assignment (src/renderer/shadow_settings.cpp:106).
    std::array<GPUShadowCascade, 4> cascades{};
    for (size_t i = 0; i < cascades.size(); ++i) {
        cascades[i].splitNear = splits[i];
        cascades[i].splitFar = splits[i + 1];
    }
    // The opaque blend region starts at splitFar - (splitFar - splitNear) * 0.1 (shaders/shadows.metal:540).
    const float blendStart = cascades[0].splitFar - (cascades[0].splitFar - cascades[0].splitNear) * 0.1f;
    CHECK(blendStart > 11.0f);
    CHECK(blendStart < 11.01f);

    const glm::vec3 position(0.0f, TransparencyValidation::LitShadowCameraY, TransparencyValidation::LitShadowCameraZ);
    const glm::vec3 target(0.0f, TransparencyValidation::LitShadowPaneY, 0.0f);
    const glm::vec3 forward = glm::normalize(target - position);
    const float h = TransparencyValidation::LitShadowPaneSide / 2.0f;
    const float signs[2] = {-1.0f, 1.0f};
    for (const float sx : signs) {
        for (const float sz : signs) {
            const glm::vec3 corner(sx * h, TransparencyValidation::LitShadowPaneY, sz * h);
            const float depth = glm::dot(corner - position, forward);
            CAPTURE(depth);
            CHECK(depth > 3.3f);
            CHECK(depth < 6.7f);
            CHECK(shadowCascadeIndex(depth, cascades) == 0u);
            CHECK(depth < blendStart);
        }
    }
    // Controls (code under test): the blend region exists inside cascade 0, cascade 1 follows, the shadow distance ends.
    CHECK(11.5f > blendStart);
    CHECK(shadowCascadeIndex(11.5f, cascades) == 0u);
    CHECK(shadowCascadeIndex(12.3f, cascades) == 1u);
    CHECK(shadowCascadeIndex(130.0f, cascades) == ~0u);
}

// --- F16 16b: the gi-room rigs of ticket 16 (numbers typed from the brief and the ticket) -------------------------------------------------
namespace {
struct GiRoomRow {
    const char* name;
    bool blend;
    float alpha;
};
constexpr GiRoomRow kGiRoomRows[3] = {
    {"gi-room-opaque", false, 1.0f},
    {"gi-room-alpha1", true, 1.0f},
    {"gi-room-half", true, 0.5f},
};

// The five walls of ticket 18a's room, typed again: centre, size, base colour, library material name.
struct GiWallRow {
    glm::vec3 centre, size, base;
    const char* material;
};
constexpr GiWallRow kGiWalls[5] = {
    {{0.0f, -0.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f}, "gi-room-floor"},
    {{0.0f, 3.05f, -0.05f}, {4.2f, 0.1f, 4.1f}, {0.7f, 0.7f, 0.7f}, "gi-room-ceiling"},
    {{0.0f, 1.5f, -2.05f}, {4.2f, 3.0f, 0.1f}, {0.7f, 0.7f, 0.7f}, "gi-room-back"},
    {{-2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.8f, 0.1f, 0.1f}, "gi-room-left"},
    {{2.05f, 1.5f, 0.0f}, {0.1f, 3.0f, 4.0f}, {0.1f, 0.8f, 0.1f}, "gi-room-right"},
};

// The three patches: centre, world normal, edge direction e1 (the quad's local X).
struct GiPatchRow {
    glm::vec3 centre, normal, edge;
};
constexpr GiPatchRow kGiPatches[3] = {
    {{0.0f, 2.7f, 0.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 2.7f, 0.0f}, {-0.6f, -0.8f, 0.0f}, {0.8f, -0.6f, 0.0f}},
    {{1.0f, 2.7f, 0.0f}, {0.6f, -0.8f, 0.0f}, {0.8f, 0.6f, 0.0f}},
};

bool near3(glm::vec3 a, glm::vec3 b, float tolerance) {
    return std::abs(a.x - b.x) < tolerance && std::abs(a.y - b.y) < tolerance && std::abs(a.z - b.z) < tolerance;
}
} // namespace

TEST_CASE("F16 16b R1: the gi-room rigs are bench scenes outside the ten OIT names and the lit lists") {
    const auto rooms = TransparencyValidation::giRoomScenarios();
    REQUIRE(rooms.size() == 3);
    const auto ten = TransparencyValidation::scenarios();
    const auto lit = TransparencyValidation::litScenarios();
    const auto shadow = TransparencyValidation::litShadowScenarios();
    const auto raster = TransparencyValidation::rasterScenarios();
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(kGiRoomRows[i].name);
        CHECK(rooms[i] == kGiRoomRows[i].name);
        CHECK(TransparencyValidation::validScenario(kGiRoomRows[i].name));
        const TransparencyScenarioSpec s = TransparencyValidation::spec(kGiRoomRows[i].name);
        CHECK(s.base == kGiRoomRows[i].name);
        CHECK(s.lit == TransparencyScenarioSpec::Lit::GiRoom);
        CHECK(s.litBlend == kGiRoomRows[i].blend);
        CHECK(s.litAlpha == kGiRoomRows[i].alpha);
        CHECK(s.environment == 0.0f);
        CHECK(std::find(ten.begin(), ten.end(), rooms[i]) == ten.end());
        CHECK(std::find(lit.begin(), lit.end(), rooms[i]) == lit.end());
        CHECK(std::find(shadow.begin(), shadow.end(), rooms[i]) == shadow.end());
        CHECK(std::find(raster.begin(), raster.end(), rooms[i]) == raster.end());
    }
    CHECK(TransparencyValidation::validScenario("gi-room-half/bg=1"));
    CHECK(TransparencyValidation::spec("gi-room-half/bg=1").base == "gi-room-half");
    CHECK(TransparencyValidation::spec("gi-room-half/bg=1").bg);
    for (const char* bad : {"gi-room-alpha1/bg=1", "gi-room-opaque/light=1", "gi-room-half/bg=2", "gi-room", "gi-room-half/bg=1/bg=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
    }
    // Control: the clause displaces neither the lit-shadow rigs nor the ten.
    CHECK(TransparencyValidation::spec("lit-shadow-half").base == "lit-shadow-half");
    CHECK(TransparencyValidation::spec("oit-backdrop").base == "oit-backdrop");
}

TEST_CASE("F16 16b R2: gi-room builds the five room walls, three patches, the sun and the camera") {
    for (const GiRoomRow& row : kGiRoomRows) {
        CAPTURE(row.name);
        World w;
        TransparencyValidation bench(row.name);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 8);
        CHECK(bench.blended().size() == (row.blend ? 3u : 0u));
        for (const GiWallRow& wall : kGiWalls) {
            CAPTURE(wall.material);
            const EntityID e = instanceAt(w, wall.centre);
            REQUIRE(e != INVALID_ENTITY);
            CHECK(near3(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale, wall.size, 1e-6f));
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, wall.material));
            const GPUMaterial& m = w.scene.materials()[index];
            CHECK(std::abs(m.baseColor[0] - wall.base.x) < 1e-6f);
            CHECK(std::abs(m.baseColor[1] - wall.base.y) < 1e-6f);
            CHECK(std::abs(m.baseColor[2] - wall.base.z) < 1e-6f);
            CHECK(m.roughness == 1.0f);
            CHECK(m.metallic == 0.0f);
            CHECK((m.flags & MATERIAL_FLAG_BLEND) == 0);
            CHECK((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
        }
        for (const GiPatchRow& patch : kGiPatches) {
            CAPTURE(patch.centre.x);
            const EntityID e = instanceAt(w, patch.centre);
            REQUIRE(e != INVALID_ENTITY);
            const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
            CHECK(near3(t.scale, {0.5f, 0.5f, 1.0f}, 1e-6f));
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, "gi-room-patch"));
            const GPUMaterial& m = w.scene.materials()[index];
            CHECK(m.baseColor[0] == 0.8f);
            CHECK(m.baseColor[1] == 0.8f);
            CHECK(m.baseColor[2] == 0.8f);
            CHECK(m.baseColor[3] == row.alpha);
            CHECK(m.roughness == 1.0f);
            CHECK(m.metallic == 0.0f);
            CHECK((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
            CHECK(((m.flags & MATERIAL_FLAG_BLEND) != 0) == row.blend);
            CHECK(near3(t.rotation * glm::vec3(0.0f, 0.0f, 1.0f), patch.normal, 1e-6f));
            CHECK(near3(t.rotation * glm::vec3(1.0f, 0.0f, 0.0f), patch.edge, 1e-6f));
        }
        const std::vector<GPULight> lights = litLights(w);
        REQUIRE(lights.size() == 1);
        CHECK(lights[0].type == 0);
        CHECK(lights[0].intensity == 3.0f);
        const glm::vec3 expected = -glm::normalize(glm::vec3(0.0f, 0.35f, 0.94f));
        for (int c = 0; c < 3; ++c) CHECK(std::abs(lights[0].direction[c] - expected[c]) < 1e-6f);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 0.4f, 3.5f));
        CHECK(camera.target == glm::vec3(0.0f, 2.2f, 0.0f));
        CHECK(camera.distance == 3.936f);
    }
    // Control: the /bg=1 twin has no patch.
    World w;
    TransparencyValidation bench("gi-room-half/bg=1");
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    CHECK(instanceCount(w) == 5);
    CHECK(bench.blended().empty());
    CHECK(instanceAt(w, {0.0f, 2.7f, 0.0f}) == INVALID_ENTITY);
    CHECK(litLights(w).size() == 1);
}

TEST_CASE("F16 16b R3: the patches face the camera, away from the sun, inside the room (ticket geometry)") {
    World w;
    TransparencyValidation bench("gi-room-alpha1");
    bench.setup(w.ecs, w.scene, w.textures);
    const std::vector<GPULight> lights = litLights(w);
    REQUIRE(lights.size() == 1);
    const glm::vec3 L(-lights[0].direction[0], -lights[0].direction[1], -lights[0].direction[2]);
    const glm::vec3 camera(0.0f, 0.4f, 3.5f);
    const float expectedNL[3] = {-0.3489f, -0.2792f, -0.2792f};
    const float expectedFacing[3] = {2.3f, 1.24f, 1.24f};
    const float expectedTop[3] = {2.7f, 2.85f, 2.85f};
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        const EntityID e = instanceAt(w, kGiPatches[i].centre);
        REQUIRE(e != INVALID_ENTITY);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
        const glm::vec3 n = t.rotation * glm::vec3(0.0f, 0.0f, 1.0f);
        const glm::vec3 e1 = t.rotation * glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 e2 = t.rotation * glm::vec3(0.0f, 1.0f, 0.0f);
        const float nl = glm::dot(n, L);
        CHECK(nl < 0.0f);
        CHECK(std::abs(nl - expectedNL[i]) < 1e-3f);
        const float facing = glm::dot(n, camera - t.position);
        CHECK(facing > 0.0f);
        CHECK(std::abs(facing - expectedFacing[i]) < 1e-3f);
        float top = -1e9f;
        for (const float s1 : {-0.25f, 0.25f}) {
            for (const float s2 : {-0.25f, 0.25f}) {
                const glm::vec3 corner = t.position + s1 * e1 + s2 * e2;
                CHECK(corner.x > -2.0f);
                CHECK(corner.x < 2.0f);
                CHECK(corner.y > 0.0f);
                CHECK(corner.y < 3.0f);
                CHECK(corner.z > -2.0f);
                CHECK(corner.z < 2.0f);
                top = std::max(top, corner.y);
            }
        }
        CHECK(std::abs(top - expectedTop[i]) < 1e-5f);
    }
    // Control of code under test: the /bg=1 bench has no patch to read.
    World w2;
    TransparencyValidation noPatch("gi-room-half/bg=1");
    noPatch.setup(w2.ecs, w2.scene, w2.textures);
    for (const GiPatchRow& patch : kGiPatches) CHECK(instanceAt(w2, patch.centre) == INVALID_ENTITY);
}

TEST_CASE("F16 16b R4: the launcher accepts the frozen capture options and refuses their broken forms") {
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    const std::vector<std::string> base = {"--scene", "procedural", "--bench", "2", "--material-scenario", "gi-room-alpha1", "--render-path",
                                           "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "off", "--lighting", "clustered",
                                           "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
                                           "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
                                           "--frames", "256", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
                                           "--pipeline-sync", "--transparency", "on", "--lighting-seed", "1", "--atmosphere", "off", "--fog",
                                           "off", "--clouds", "off"};
    std::string error;
    CHECK(parse(base, error));
    CAPTURE(error);
    {
        std::vector<std::string> args = base;
        args.emplace_back("--debug-transparency-corrupt");
        args.emplace_back("gi-normal");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = base;
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--shadows") args[i + 1] = "rt";
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = base;
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--lighting") args[i + 1] = "legacy";
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("GI requires --lighting") != std::string::npos);
    }
    {
        std::vector<std::string> args = base;
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--rt") args[i + 1] = "off";
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK_FALSE(error.empty());
    }
    {
        std::vector<std::string> args = base;
        args.emplace_back("--debug-transparency-corrupt");
        args.emplace_back("gi-normal");
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--gi") args[i + 1] = "off";
        // With --gi off, "--gi-grid" is refused first ("GI volume controls require --gi", launch_options.cpp:1413): drop it so the
        // corrupt option's own refusal (launch_options_f16.cpp:234) is the one under test.
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("GI volume controls require --gi") != std::string::npos);
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--gi-grid") args.erase(args.begin() + static_cast<std::ptrdiff_t>(i), args.begin() + static_cast<std::ptrdiff_t>(i) + 2);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--debug-transparency-corrupt gi-normal requires --gi") != std::string::npos);
    }
}

// --- F16 26a1: ras-thin-overlap and the argument sets of ticket 26's variant keys (numbers typed from the brief) --------------------------
TEST_CASE("F16 26a1 R1: ras-thin-overlap is a raster bench scene outside the four raster rigs") {
    for (const char* valid : {"ras-thin-overlap", "ras-thin-overlap/back=1", "ras-thin-overlap/mirror=1"}) {
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
        CHECK(TransparencyValidation::environmentRadiance(valid) == 0.5f);
        CHECK(materialScenario(valid).environment == 0.5f);
    }
    for (const char* refused : {"ras-thin-overlap/back=1/back=1", "ras-thin-overlap/back=0", "ras-thin-smooth/back=1",
                                "ras-thin-overlap/back=1/mirror=1", "ras-thin-overlap/mirror=1/back=1", "ras-thin-overlap/bg=1",
                                "ras-thin-overlap/untinted=1"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    const auto raster = TransparencyValidation::rasterScenarios();
    REQUIRE(raster.size() == 4);
    for (const std::string_view name : raster) CHECK(name != "ras-thin-overlap");
    const TransparencyScenarioSpec overlap = TransparencyValidation::spec("ras-thin-overlap");
    CHECK(overlap.base == "ras-thin-overlap");
    CHECK(overlap.raster == "ras-thin-overlap");
    CHECK_FALSE(overlap.rasterBack);
    CHECK(TransparencyValidation::spec("ras-thin-overlap/back=1").rasterBack);
    // Control: the field is not set on the existing rigs.
    CHECK_FALSE(TransparencyValidation::spec("ras-thin-smooth").rasterBack);
}

TEST_CASE("F16 26a1 R2: ras-thin-overlap builds ras-thin-smooth's panes and the copy of ras-p1 behind them") {
    // The copy of ras-p1 (the brief's item 1): same description as ras-p1, centred at (1.45, 1.65, -0.3), unit size.
    const RasPane copy{"ras-p1-copy", {1.45f, 1.65f, -0.3f}, {1.0f, 1.0f, 1.0f}, {0.9f, 0.55f, 0.25f}, 1.0f, 0.0f, 1.0f, 1.5f, false};
    auto checkGlass = [](World& w, const RasPane& pane) {
        CAPTURE(pane.name);
        const EntityID e = instanceAt(w, pane.position);
        REQUIRE(e != INVALID_ENTITY);
        CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.x, pane.scale.x));
        CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.y, pane.scale.y));
        CHECK(near(std::as_const(w.ecs).getComponent<TransformComponent>(e).scale.z, pane.scale.z));
        const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
        CHECK(index == libraryIndex(w.scene, pane.name));
        const MaterialDescription& d = w.scene.materialDescriptions()[index];
        CHECK(d.base.baseColor == std::array<float, 4>{pane.base.x, pane.base.y, pane.base.z, pane.alpha});
        CHECK(d.base.roughness == pane.roughness);
        CHECK(d.base.metallic == 0.0f);
        CHECK(d.base.doubleSided);
        CHECK(d.transmission.value_or(TransmissionBlock{}).factor == pane.transmission);
        CHECK(d.specular.has_value());
        CHECK(d.specular.value_or(SpecularBlock{}).ior == pane.ior);
        CHECK_FALSE(d.volume.has_value());
        const GPUMaterial& g = w.scene.materials()[index];
        CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0);
        CHECK(((g.flags & MATERIAL_FLAG_BLEND) != 0) == pane.blend);
        CHECK((g.flags & MATERIAL_FLAG_UNLIT) == 0);
    };
    struct Rig {
        const char* scenario;
        u32 instances;
        bool panes;
    };
    for (const Rig& rig : {Rig{"ras-thin-overlap", 389, true}, Rig{"ras-thin-overlap/back=1", 385, false}}) {
        CAPTURE(rig.scenario);
        World w;
        TransparencyValidation bench(rig.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == rig.instances); // 384 backdrop cells + the panes + the copy
        CHECK(bench.backdrop().size() == 384);
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.0f, 4.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.0f, 0.0f));
        CHECK(camera.distance == 4.0f);
        CHECK_FALSE(camera.orbit);
        checkGlass(w, copy);
        for (const RasPane& pane : kRasSmooth) {
            if (rig.panes) checkGlass(w, pane);
            else CHECK(instanceAt(w, pane.position) == INVALID_ENTITY);
        }
    }
    // Control: ras-thin-smooth has no copy.
    World w;
    TransparencyValidation smooth("ras-thin-smooth");
    smooth.setup(w.ecs, w.scene, w.textures);
    CHECK(instanceAt(w, {1.45f, 1.65f, -0.3f}) == INVALID_ENTITY);
}

TEST_CASE("F16 26a1 R3: the argument sets of ticket 26's variant keys parse") {
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    auto plus = [](const std::string& scenario, std::initializer_list<const char*> tokens) {
        std::vector<std::string> args = rasBase(scenario);
        for (const char* token : tokens) args.emplace_back(token);
        return args;
    };
    std::string error;
    CAPTURE(error);
    error.clear();
    CHECK(parse(plus("ras-thin-rough", {"--force-family", "apple9"}), error));
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth"); // ras-thin-smooth@rt: RT_EXTRA of the key module
        rasSet(args, "--rt", "on");
        rasSet(args, "--shadows", "rt");
        rasSet(args, "--lighting", "restir");
        rasSet(args, "--reflections", "rt");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        std::vector<std::string> args = rasBase("ras-blended-pane"); // ras-blended-pane@rt
        rasSet(args, "--transmission", "auto");
        rasSet(args, "--rt", "on");
        error.clear();
        CHECK(parse(args, error));
    }
    error.clear();
    CHECK(parse(plus("ras-thin-rough", {"--debug-async-compute"}), error));
    error.clear();
    CHECK(parse(plus("ras-thin-rough", {"--debug-graph-transients"}), error));
    for (const char* scenario : {"ras-thin-smooth/mirror=1", "ras-thin-overlap", "ras-thin-overlap/back=1", "route-glass"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(rasBase(scenario), error));
    }
    for (const char* scenario : {"route-mixed", "route-glass"}) { // the M1 pair and the route-glass@model capture under --transmission auto
        CAPTURE(scenario);
        std::vector<std::string> args = rasBase(scenario);
        rasSet(args, "--transmission", "auto");
        error.clear();
        CHECK(parse(args, error));
    }
    error.clear();
    CHECK(parse(plus("ras-thin-rough", {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}), error)); // the runner's forcing
    // Controls: the RT options are refused with --rt off, and a field the bench refuses is refused by the launcher.
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--shadows", "rt");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("RT sun, local visibility and GI require --rt on") != std::string::npos);
    }
    {
        std::vector<std::string> args = rasBase("ras-thin-smooth");
        rasSet(args, "--reflections", "rt");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("RT reflections/AO/probe capture require --rt on") != std::string::npos);
    }
    error.clear();
    CHECK_FALSE(parse(rasBase("ras-thin-overlap/back=1/mirror=1"), error));
    CHECK_FALSE(error.empty());
}

// --- F16 27: the volume rigs of ticket 27 (numbers typed from the brief and the ticket) -----------------------------------------------------
namespace {
// ras-volume-slab's two slabs (the brief's B1): library material, centre, yaw, roughness and ior.
struct VolumeSlabRow {
    const char* name;
    glm::vec3 position;
    float yawDegrees, roughness, ior;
};
constexpr std::array<VolumeSlabRow, 2> kVolumeSlabs{{
    {"ras-slab-0", {-0.75f, 1.0f, 0.0f}, 25.0f, 0.0f, 1.5f},
    {"ras-slab-1", {0.75f, 1.0f, 0.0f}, -35.0f, 0.3f, 1.33f},
}};

// ras-absorption's six slabs k = 3 r + c (the ticket's Fixture): centre, attenuation colour by row, attenuation distance by column.
struct AbsorptionRow {
    glm::vec3 position;
    std::array<float, 3> colour;
    float distance;
};
constexpr std::array<AbsorptionRow, 6> kAbsorptionRows{{
    {{-0.8f, 0.6f, 0.0f}, {0.5f, 0.75f, 1.0f}, 0.05f},
    {{0.0f, 0.6f, 0.0f}, {0.5f, 0.75f, 1.0f}, 0.1f},
    {{0.8f, 0.6f, 0.0f}, {0.5f, 0.75f, 1.0f}, 0.3f},
    {{-0.8f, 1.4f, 0.0f}, {1.0f, 0.65f, 0.4f}, 0.05f},
    {{0.0f, 1.4f, 0.0f}, {1.0f, 0.65f, 0.4f}, 0.1f},
    {{0.8f, 1.4f, 0.0f}, {1.0f, 0.65f, 0.4f}, 0.3f},
}};

// Ticket 27's predicate (src/renderer/raster_transport_math.h) on the feature bits a description lowers to.
bool volumeBoundaryOf(const MaterialDescription& d) { return rasterTransportVolumeBoundary(featureMask(d) << MATERIAL_FEATURE_SHIFT); }

bool sameMatrix(const glm::mat4& a, const glm::mat4& b) {
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row)
            if (std::abs(a[column][row] - b[column][row]) >= 1e-6f) return false;
    return true;
}

// The camera of the raster rigs: (0, 1, 4) towards (0, 1, 0), distance 4, not an orbit.
void checkVolumeCamera(const TransparencyValidation& bench) {
    const CameraSetup camera = bench.getDefaultCamera();
    CHECK(camera.position == glm::vec3(0.0f, 1.0f, 4.0f));
    CHECK(camera.target == glm::vec3(0.0f, 1.0f, 0.0f));
    CHECK(camera.distance == 4.0f);
    CHECK_FALSE(camera.orbit);
}
} // namespace

TEST_CASE("F16 27 R1: the volume rigs are bench scenes outside the ten, the lit lists and the thin raster rigs") {
    const auto volume = TransparencyValidation::rasterVolumeScenarios();
    REQUIRE(volume.size() == 2);
    CHECK(volume[0] == "ras-volume-slab");
    CHECK(volume[1] == "ras-absorption");
    for (const char* valid : {"ras-volume-slab", "ras-volume-slab/double-sided=1", "ras-volume-slab/mirror=1", "ras-volume-slab/double-sided=1/mirror=1",
                              "ras-volume-slab/mirror=1/double-sided=1", "ras-absorption", "ras-absorption/clear=1", "ras-budget-pane/thickness=0.05",
                              "ras-budget-pane/thickness=0.05/mirror=1"}) {
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
    }
    for (const char* refused : {"ras-volume-slab/clear=1", "ras-absorption/double-sided=1", "ras-absorption/mirror=1",
                                "ras-volume-slab/double-sided=1/double-sided=1", "ras-volume-slab/double-sided=0", "ras-absorption/clear=1/clear=1",
                                "ras-budget-pane/thickness=0.05/bg=1", "ras-budget-pane/bg=1/thickness=0.05",
                                "ras-budget-pane/thickness=0.05/thickness=0.05", "ras-thin-smooth/thickness=0.05", "ras-budget-pane/thickness=0.1",
                                "ras-volume", "ras-volume-slab/mirror=1/mirror=1"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    for (const std::string_view name : volume) {
        CAPTURE(std::string(name));
        for (const std::string_view other : TransparencyValidation::scenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litVariantScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litShadowScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::rasterScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::fogScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::cullScenarios()) CHECK(other != name);
    }
    struct Field {
        const char* scenario;
        const char* rig;
        bool doubleSided, mirror, clear;
        float environment;
    };
    for (const Field& f : {Field{"ras-volume-slab", "ras-volume-slab", false, false, false, 0.5f},
                           Field{"ras-volume-slab/double-sided=1", "ras-volume-slab", true, false, false, 0.5f},
                           Field{"ras-volume-slab/mirror=1", "ras-volume-slab", false, true, false, 0.5f},
                           Field{"ras-volume-slab/double-sided=1/mirror=1", "ras-volume-slab", true, true, false, 0.5f},
                           Field{"ras-volume-slab/mirror=1/double-sided=1", "ras-volume-slab", true, true, false, 0.5f},
                           Field{"ras-absorption", "ras-absorption", false, false, false, 0.0f},
                           Field{"ras-absorption/clear=1", "ras-absorption", false, false, true, 0.0f}}) {
        CAPTURE(f.scenario);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(f.scenario);
        CHECK(s.base == f.rig);
        CHECK(s.rasterVolume == f.rig);
        CHECK(s.raster.empty()); // the volume rigs take no branch of the thin raster rigs
        CHECK(s.volumeDoubleSided == f.doubleSided);
        CHECK(s.mirror == f.mirror);
        CHECK(s.absorptionClear == f.clear);
        CHECK(s.budgetThickness == 0.0f);
        CHECK(TransparencyValidation::environmentRadiance(f.scenario) == f.environment);
        CHECK(materialScenario(f.scenario).environment == f.environment);
    }
    CHECK(TransparencyValidation::spec("ras-budget-pane/thickness=0.05").budgetThickness == 0.05f);
    CHECK(TransparencyValidation::spec("ras-budget-pane/thickness=0.05").base == "ras-budget-pane");
    CHECK(TransparencyValidation::spec("ras-budget-pane/thickness=0.05").raster == "ras-budget-pane");
    CHECK(TransparencyValidation::spec("ras-budget-pane/thickness=0.05/mirror=1").mirror);
    CHECK(TransparencyValidation::spec("ras-budget-pane").budgetThickness == 0.0f);
    // Controls: the four thin raster rigs keep their list and set none of the volume fields.
    CHECK(TransparencyValidation::rasterScenarios().size() == 4);
    CHECK(TransparencyValidation::spec("ras-thin-smooth").rasterVolume.empty());
    CHECK_FALSE(TransparencyValidation::spec("ras-thin-smooth").volumeDoubleSided);
    CHECK_FALSE(TransparencyValidation::spec("ras-thin-smooth").absorptionClear);
}

TEST_CASE("F16 27 R2: ras-volume-slab builds the checker and two yawed single-sided volume slabs") {
    struct Rig {
        const char* scenario;
        bool doubleSided0, mirror0;
    };
    for (const Rig& rig : {Rig{"ras-volume-slab", false, false}, Rig{"ras-volume-slab/double-sided=1", true, false},
                           Rig{"ras-volume-slab/mirror=1", false, true}}) {
        CAPTURE(rig.scenario);
        World w;
        TransparencyValidation bench(rig.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 386); // 384 backdrop cells + two slabs
        REQUIRE(bench.backdrop().size() == 384);
        checkVolumeCamera(bench);
        auto cell = [&](size_t index) -> const TransformComponent& {
            return std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[index]);
        };
        auto cellMaterial = [&](size_t index) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.backdrop()[index]).materialIndex; };
        const u32 bright = libraryIndex(w.scene, "ras-checker-bright"), dim = libraryIndex(w.scene, "ras-checker-dim");
        struct Cell {
            size_t index;
            float x, y;
            u32 material;
        };
        for (const Cell& c : {Cell{0, -4.6f, -1.0f, bright}, Cell{1, -4.2f, -1.0f, dim}, Cell{24, -4.6f, -0.6f, dim}, Cell{383, 4.6f, 5.0f, bright}}) {
            CAPTURE(c.index);
            CHECK(near(cell(c.index).position.x, c.x));
            CHECK(near(cell(c.index).position.y, c.y));
            CHECK(near(cell(c.index).position.z, -3.0f));
            CHECK(near(cell(c.index).scale.x, 0.4f));
            CHECK(near(cell(c.index).scale.y, 0.4f));
            CHECK(cellMaterial(c.index) == c.material);
        }
        for (size_t k = 0; k < kVolumeSlabs.size(); ++k) {
            const VolumeSlabRow& slab = kVolumeSlabs[k];
            CAPTURE(slab.name);
            const EntityID e = instanceAt(w, slab.position);
            REQUIRE(e != INVALID_ENTITY);
            const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
            glm::mat4 expected = glm::translate(glm::mat4(1.0f), slab.position) *
                                 glm::mat4_cast(glm::angleAxis(glm::radians(slab.yawDegrees), glm::vec3(0.0f, 1.0f, 0.0f))) *
                                 glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, 1.0f, 0.2f));
            if (k == 0 && rig.mirror0) expected = expected * glm::scale(glm::mat4(1.0f), glm::vec3(-1.0f, 1.0f, 1.0f)); // the local M * S of /mirror=1
            CHECK(sameMatrix(t.worldMatrix, expected));
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, slab.name));
            const MaterialDescription& d = w.scene.materialDescriptions()[index];
            const bool doubleSided = k == 0 && rig.doubleSided0;
            CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
            CHECK(d.base.metallic == 0.0f);
            CHECK(d.base.roughness == slab.roughness);
            CHECK(d.base.doubleSided == doubleSided);
            CHECK_FALSE(d.base.unlit);
            CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
            CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
            CHECK(d.specular.has_value());
            CHECK(d.specular.value_or(SpecularBlock{}).ior == slab.ior);
            CHECK(d.volume.has_value());
            CHECK(d.volume.value_or(VolumeBlock{}).thickness == 1.0f);
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{1.0f, 1.0f, 1.0f});
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == DESCRIPTION_INFINITY);
            CHECK(featureActive(d, MaterialFeature::Volume));
            CHECK(volumeBoundaryOf(d)); // 27's predicate fires on these rigs
            const GPUMaterial& g = w.scene.materials()[index];
            CHECK(((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0) == doubleSided);
            CHECK((g.flags & MATERIAL_FLAG_BLEND) == 0);
        }
        // Only the mirrored slab's instance slot carries INSTANCE_FLAG_MIRRORED (none on the plain rigs).
        const EntityID first = instanceAt(w, kVolumeSlabs[0].position);
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e = instances.entities()[i];
            if (std::find(bench.backdrop().begin(), bench.backdrop().end(), e) != bench.backdrop().end()) continue;
            const bool flagged = (w.store.instances()[w.store.slotOf(e)].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flagged == (rig.mirror0 && e == first));
        }
    }
    // Control: a thin pane of the raster rigs has no volume block, so 27's predicate does not fire on it.
    World w;
    TransparencyValidation thin("ras-thin-smooth");
    thin.setup(w.ecs, w.scene, w.textures);
    const MaterialDescription& pane = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-p0")];
    CHECK_FALSE(volumeBoundaryOf(pane));
}

TEST_CASE("F16 27 R3: ras-absorption builds the emissive backdrop and six attenuating slabs") {
    for (const bool clear : {false, true}) {
        const char* scenario = clear ? "ras-absorption/clear=1" : "ras-absorption";
        CAPTURE(scenario);
        World w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 7); // the backdrop quad and six slabs
        REQUIRE(bench.backdrop().size() == 1);
        checkVolumeCamera(bench);
        const TransformComponent& quad = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[0]);
        CHECK(near(quad.position.x, 0.0f));
        CHECK(near(quad.position.y, 1.0f));
        CHECK(near(quad.position.z, -3.0f));
        CHECK(near(quad.scale.x, 10.0f));
        CHECK(near(quad.scale.y, 8.0f));
        CHECK(near(quad.scale.z, 1.0f));
        const u32 backdropIndex = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.backdrop()[0]).materialIndex;
        CHECK(backdropIndex == libraryIndex(w.scene, "ras-absorption-backdrop"));
        const MaterialDescription& backdrop = w.scene.materialDescriptions()[backdropIndex];
        CHECK(backdrop.base.emissive == std::array<float, 3>{1.0f, 1.0f, 1.0f});
        CHECK(backdrop.base.baseColor == std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f});
        for (size_t k = 0; k < kAbsorptionRows.size(); ++k) {
            const AbsorptionRow& row = kAbsorptionRows[k];
            std::string name("ras-abs-");
            name += std::to_string(k);
            CAPTURE(name);
            const EntityID e = instanceAt(w, row.position);
            REQUIRE(e != INVALID_ENTITY);
            const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
            CHECK(near(t.scale.x, 0.6f));
            CHECK(near(t.scale.y, 0.6f));
            CHECK(near(t.scale.z, 0.1f));
            CHECK(t.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, name));
            const MaterialDescription& d = w.scene.materialDescriptions()[index];
            CHECK(d.base.roughness == 0.0f);
            CHECK(d.base.metallic == 0.0f);
            CHECK_FALSE(d.base.doubleSided);
            CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
            CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
            CHECK(d.specular.has_value());
            CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
            CHECK(d.volume.has_value());
            CHECK(d.volume.value_or(VolumeBlock{}).thickness == 1.0f);
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == row.colour);
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == (clear ? DESCRIPTION_INFINITY : row.distance));
            CHECK(featureActive(d, MaterialFeature::Volume));
            CHECK(volumeBoundaryOf(d));
        }
    }
    CHECK(TransparencyValidation::environmentRadiance("ras-absorption") == 0.0f);
}

TEST_CASE("F16 27 R4: the budget glass's /thickness=0.05 and the argument sets of the volume keys") {
    {
        World w;
        TransparencyValidation bench("ras-budget-pane/thickness=0.05");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        CHECK(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == 0.05f);
        CHECK(featureActive(d, MaterialFeature::Volume));
    }
    {
        // Control: ras-budget-pane carries no volume block.
        World w;
        TransparencyValidation bench("ras-budget-pane");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        CHECK_FALSE(d.volume.has_value());
        CHECK_FALSE(featureActive(d, MaterialFeature::Volume));
    }
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    std::string error;
    CAPTURE(error);
    for (const char* scenario : {"ras-volume-slab", "ras-volume-slab/double-sided=1", "ras-volume-slab/mirror=1", "ras-absorption",
                                 "ras-absorption/clear=1"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(rasBase(scenario), error));
    }
    {
        // ras-volume-slab@rt: RT_EXTRA of tools/f16_keys/27.py replaces --rt off, --shadows off, --lighting legacy and --reflections off.
        std::vector<std::string> args = rasBase("ras-volume-slab");
        rasSet(args, "--rt", "on");
        rasSet(args, "--shadows", "rt");
        rasSet(args, "--lighting", "restir");
        rasSet(args, "--reflections", "rt");
        error.clear();
        CHECK(parse(args, error));
        // Control: the same with --rt off kept is refused.
        rasSet(args, "--rt", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("RT reflections/AO/probe capture require --rt on") != std::string::npos);
    }
    {
        // ras-volume-slab@fog: FOG_EXTRA and a per-capture --volume-oracle directory.
        std::vector<std::string> args = rasBase("ras-volume-slab");
        for (const char* token : {"--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off",
                                  "--fog-homogeneous", "--debug-lighting", "1"})
            args.emplace_back(token);
        std::vector<std::string> withOracle = args;
        withOracle.emplace_back("--volume-oracle");
        withOracle.emplace_back("/tmp/oracle");
        error.clear();
        CHECK(parse(withOracle, error));
        CAPTURE(error);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("Homogeneous fog requires") != std::string::npos);
    }
    {
        // The runner's forcing of the indexed overflow path (--variant overflow).
        std::vector<std::string> args = rasBase("ras-volume-slab");
        rasSet(args, "--debug-meshlets", "1");
        rasSet(args, "--debug-meshlets-corrupt", "count");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // ras-budget-pane/thickness=0.05@load-raster: the cost variant at 1920x1080.
        std::vector<std::string> args = rasBase("ras-budget-pane/thickness=0.05");
        rasSet(args, "--resolution", "1920x1080");
        error.clear();
        CHECK(parse(args, error));
    }
}

// --- F16 17b: the fog-pane rigs of ticket 17 (numbers typed from the brief and the ticket) -------------------------------------------------
namespace {
constexpr std::array<const char*, 4> kFogNames{"fog-pane", "fog-pane-bg", "fog-pane-black", "fog-pane-400"};

// What each rig builds: ground, back wall (not for the far-pane rigs), parked quad, then the panes of the rig.
struct FogRig {
    const char* scenario;
    u32 instances;
    u32 blended;
    bool wall, paneAB, farPane;
};
constexpr std::array<FogRig, 5> kFogRigs{{
    {"fog-pane", 5, 2, true, true, false},
    {"fog-pane-bg", 3, 0, true, false, false},
    {"fog-pane-black", 5, 0, true, true, false},
    {"fog-pane-400", 3, 1, false, false, true},
    {"fog-pane-400/opaque=1", 3, 0, false, false, true},
}};

// Pane A and pane B of fog-pane: centre and world size (the quad's XY plane, facing +z).
struct FogPaneRow {
    glm::vec3 centre, size;
};
constexpr std::array<FogPaneRow, 2> kFogPanes{{
    {{-7.0f, 3.5f, -20.0f}, {10.0f, 6.0f, 1.0f}},
    {{22.0f, 8.0f, -60.0f}, {24.0f, 14.0f, 1.0f}},
}};

u32 fogMaterialIndexOf(World& w, EntityID e) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex; }
const GPUMaterial& fogMaterialOf(World& w, EntityID e) { return w.scene.materials()[fogMaterialIndexOf(w, e)]; }
const TransformComponent& fogTransformOf(World& w, EntityID e) { return std::as_const(w.ecs).getComponent<TransformComponent>(e); }

// The ticket's single capture command (its "Commands") with --export-fog d/fog and --volume-oracle d/oracle.
std::vector<std::string> fogBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off",
            "--fog-homogeneous", "--volume-oracle", "d/oracle", "--debug-lighting", "1", "--post", "--upscaler", "native", "--transparency", "on",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
            "--lighting-seed", "1", "--pipeline-sync", "--export-fog", "d/fog", "--capture-linear", "d/engine.pfm", "--capture-linear-frame", "127",
            "--capture-linear-signal", "hdr", "--report", "d/report.json"};
}

// Remove `option` (and its value when `withValue`) from `args`.
void fogDrop(std::vector<std::string>& args, const std::string& option, bool withValue) {
    for (size_t i = 0; i < args.size(); ++i)
        if (args[i] == option) {
            args.erase(args.begin() + static_cast<std::ptrdiff_t>(i), args.begin() + static_cast<std::ptrdiff_t>(i + (withValue ? 2u : 1u)));
            return;
        }
}
} // namespace

TEST_CASE("F16 17b R1: the fog-pane rigs are bench scenes outside the ten OIT names and the other lists") {
    const auto fog = TransparencyValidation::fogScenarios();
    REQUIRE(fog.size() == 4);
    const auto ten = TransparencyValidation::scenarios();
    const auto lit = TransparencyValidation::litScenarios();
    const auto shadow = TransparencyValidation::litShadowScenarios();
    const auto raster = TransparencyValidation::rasterScenarios();
    for (size_t i = 0; i < 4; ++i) {
        CAPTURE(kFogNames[i]);
        CHECK(fog[i] == kFogNames[i]);
        CHECK(TransparencyValidation::validScenario(kFogNames[i]));
        const TransparencyScenarioSpec s = TransparencyValidation::spec(kFogNames[i]);
        CHECK(s.base == kFogNames[i]);
        CHECK(s.fog == kFogNames[i]);
        CHECK_FALSE(s.fogOpaque);
        CHECK(s.environment == 0.0f);
        CHECK(TransparencyValidation::environmentRadiance(kFogNames[i]) == 0.0f);
        CHECK(std::find(ten.begin(), ten.end(), fog[i]) == ten.end());
        CHECK(std::find(lit.begin(), lit.end(), fog[i]) == lit.end());
        CHECK(std::find(shadow.begin(), shadow.end(), fog[i]) == shadow.end());
        CHECK(std::find(raster.begin(), raster.end(), fog[i]) == raster.end());
    }
    CHECK(TransparencyValidation::validScenario("fog-pane-400/opaque=1"));
    CHECK(TransparencyValidation::spec("fog-pane-400/opaque=1").fogOpaque);
    CHECK(TransparencyValidation::spec("fog-pane-400/opaque=1").fog == "fog-pane-400");
    CHECK(TransparencyValidation::spec("fog-pane-400/opaque=1").base == "fog-pane-400");
    for (const char* refused : {"fog-pane/opaque=1", "fog-pane-bg/bg=1", "fog-pane-400/opaque=2", "fog-pane-40", "fog-pane-400/opaque=1/opaque=1",
                                "fog-pane-400/"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10);
    // Control: the pane-room and the ten keep their own stable bases and carry no fog field.
    CHECK(TransparencyValidation::spec("pane-room").fog.empty());
    CHECK(TransparencyValidation::spec("oit-backdrop").fog.empty());
    CHECK(TransparencyValidation::spec("oit-backdrop").base == "oit-backdrop");
}

TEST_CASE("F16 17b R2: fog-pane builds the ground, the wall, the parked quad and the panes") {
    for (const FogRig& rig : kFogRigs) {
        CAPTURE(rig.scenario);
        World w;
        TransparencyValidation bench(rig.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == rig.instances);
        CHECK(bench.blended().size() == rig.blended);
        // The ground: 400 m square at the origin, world normal +Y, lit grey 0.5, roughness 1, metallic 0, opaque.
        const EntityID ground = instanceAt(w, {0.0f, 0.0f, 0.0f});
        REQUIRE(ground != INVALID_ENTITY);
        CHECK(near3(fogTransformOf(w, ground).scale, {400.0f, 400.0f, 1.0f}, 1e-6f));
        CHECK(near3(fogTransformOf(w, ground).rotation * glm::vec3(0.0f, 0.0f, 1.0f), {0.0f, 1.0f, 0.0f}, 1e-6f));
        CHECK(fogMaterialIndexOf(w, ground) == libraryIndex(w.scene, "fog-pane-ground"));
        const GPUMaterial& groundMaterial = fogMaterialOf(w, ground);
        CHECK(groundMaterial.baseColor[0] == 0.5f);
        CHECK(groundMaterial.baseColor[1] == 0.5f);
        CHECK(groundMaterial.baseColor[2] == 0.5f);
        CHECK(groundMaterial.baseColor[3] == 1.0f);
        CHECK(groundMaterial.roughness == 1.0f);
        CHECK(groundMaterial.metallic == 0.0f);
        CHECK((groundMaterial.flags & MATERIAL_FLAG_BLEND) == 0);
        CHECK((groundMaterial.flags & MATERIAL_FLAG_UNLIT) == 0);
        // The back wall: 200 x 60 m at z = -120 facing +z, lit grey 0.6; absent from the far-pane rigs.
        const EntityID wall = instanceAt(w, {0.0f, 30.0f, -120.0f});
        if (rig.wall) {
            REQUIRE(wall != INVALID_ENTITY);
            CHECK(near3(fogTransformOf(w, wall).scale, {200.0f, 60.0f, 1.0f}, 1e-6f));
            CHECK(near3(fogTransformOf(w, wall).rotation * glm::vec3(0.0f, 0.0f, 1.0f), {0.0f, 0.0f, 1.0f}, 1e-6f));
            CHECK(fogMaterialIndexOf(w, wall) == libraryIndex(w.scene, "fog-pane-wall"));
            const GPUMaterial& wallMaterial = fogMaterialOf(w, wall);
            CHECK(wallMaterial.baseColor[0] == 0.6f);
            CHECK(wallMaterial.baseColor[1] == 0.6f);
            CHECK(wallMaterial.baseColor[2] == 0.6f);
            CHECK(wallMaterial.roughness == 1.0f);
            CHECK((wallMaterial.flags & MATERIAL_FLAG_BLEND) == 0);
        } else {
            CHECK(wall == INVALID_ENTITY);
        }
        // The parked quad (every rig): 1 m unlit opaque grey 0.5 behind the camera.
        const EntityID parked = instanceAt(w, {0.0f, 1.7f, 50.0f});
        REQUIRE(parked != INVALID_ENTITY);
        CHECK(near3(fogTransformOf(w, parked).scale, {1.0f, 1.0f, 1.0f}, 1e-6f));
        CHECK(fogMaterialIndexOf(w, parked) == libraryIndex(w.scene, "fog-pane-parked"));
        const GPUMaterial& parkedMaterial = fogMaterialOf(w, parked);
        CHECK((parkedMaterial.flags & MATERIAL_FLAG_UNLIT) != 0);
        CHECK((parkedMaterial.flags & MATERIAL_FLAG_BLEND) == 0);
        CHECK(parkedMaterial.emissive[0] == 0.5f);
        CHECK(parkedMaterial.emissive[1] == 0.5f);
        CHECK(parkedMaterial.emissive[2] == 0.5f);
        // Panes A and B: unlit blended alpha 0.5 (fog-pane), opaque unlit black (fog-pane-black), absent otherwise.
        const bool blendPanes = std::string_view(rig.scenario) == "fog-pane";
        for (const FogPaneRow& pane : kFogPanes) {
            CAPTURE(pane.centre.x);
            const EntityID e = instanceAt(w, pane.centre);
            if (!rig.paneAB) {
                CHECK(e == INVALID_ENTITY);
                continue;
            }
            REQUIRE(e != INVALID_ENTITY);
            CHECK(near3(fogTransformOf(w, e).scale, pane.size, 1e-6f));
            CHECK(near3(fogTransformOf(w, e).rotation * glm::vec3(0.0f, 0.0f, 1.0f), {0.0f, 0.0f, 1.0f}, 1e-6f));
            CHECK(fogMaterialIndexOf(w, e) == libraryIndex(w.scene, blendPanes ? "fog-pane-pane" : "fog-pane-black"));
            const GPUMaterial& m = fogMaterialOf(w, e);
            CHECK((m.flags & MATERIAL_FLAG_UNLIT) != 0);
            CHECK(((m.flags & MATERIAL_FLAG_BLEND) != 0) == blendPanes);
            CHECK(m.emissive[0] == (blendPanes ? 0.9f : 0.0f));
            CHECK(m.emissive[1] == (blendPanes ? 0.3f : 0.0f));
            CHECK(m.emissive[2] == (blendPanes ? 0.1f : 0.0f));
            if (blendPanes) {
                CHECK(m.baseColor[0] == 0.0f);
                CHECK(m.baseColor[1] == 0.0f);
                CHECK(m.baseColor[2] == 0.0f);
                CHECK(m.baseColor[3] == 0.5f);
                CHECK((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0);
            }
        }
        // The far pane of the fog-pane-400 rigs: 120 x 60 m at (0, 30, -400), blended (alpha 0.5) or, with /opaque=1, opaque.
        const EntityID farPane = instanceAt(w, {0.0f, 30.0f, -400.0f});
        if (rig.farPane) {
            REQUIRE(farPane != INVALID_ENTITY);
            CHECK(near3(fogTransformOf(w, farPane).scale, {120.0f, 60.0f, 1.0f}, 1e-6f));
            CHECK(near3(fogTransformOf(w, farPane).rotation * glm::vec3(0.0f, 0.0f, 1.0f), {0.0f, 0.0f, 1.0f}, 1e-6f));
            const bool farBlend = rig.blended == 1;
            CHECK(fogMaterialIndexOf(w, farPane) == libraryIndex(w.scene, farBlend ? "fog-pane-far" : "fog-pane-far-opaque"));
            const GPUMaterial& m = fogMaterialOf(w, farPane);
            CHECK((m.flags & MATERIAL_FLAG_UNLIT) != 0);
            CHECK(((m.flags & MATERIAL_FLAG_BLEND) != 0) == farBlend);
            CHECK(m.emissive[0] == 0.9f);
            CHECK(m.emissive[1] == 0.3f);
            CHECK(m.emissive[2] == 0.1f);
            CHECK(m.baseColor[3] == (farBlend ? 0.5f : 1.0f));
        } else {
            CHECK(farPane == INVALID_ENTITY);
        }
        CHECK(litLights(w).empty()); // no light: the atmosphere module inserts the physical sun
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.7f, 0.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.7f, -1.0f));
        CHECK(camera.distance == 1.0f);
        CHECK_FALSE(camera.orbit);
        bench.teardown(w.ecs, w.scene);
        CHECK(instanceCount(w) == 0);
    }
    // Control: fog-pane-bg has no pane.
    World w;
    TransparencyValidation bg("fog-pane-bg");
    bg.setup(w.ecs, w.scene, w.textures);
    CHECK(instanceAt(w, {-7.0f, 3.5f, -20.0f}) == INVALID_ENTITY);
    CHECK(instanceAt(w, {22.0f, 8.0f, -60.0f}) == INVALID_ENTITY);
    CHECK(bg.blended().empty());
}

TEST_CASE("F16 17b R3: the launcher accepts the frozen capture options and refuses their broken forms") {
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    const std::vector<std::string> base = fogBase("fog-pane");
    std::string error;
    CHECK(parse(base, error));
    CAPTURE(error);
    {
        std::vector<std::string> args = base; // FOG-1's control capture
        args.emplace_back("--debug-transparency-corrupt");
        args.emplace_back("fog-opaque-depth");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = base; // the CSM froxel source rerun (fog-pane-csm)
        rasSet(args, "--rt", "off");
        rasSet(args, "--shadows", "csm");
        rasSet(args, "--lighting", "legacy");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        std::vector<std::string> args = base;
        fogDrop(args, "--volume-oracle", true);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("Homogeneous fog requires --fog on and --volume-oracle") != std::string::npos);
    }
    {
        std::vector<std::string> args = base; // --lighting brute needs --rt on
        rasSet(args, "--rt", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK_FALSE(error.empty());
    }
    {
        std::vector<std::string> args = base; // --export-fog needs --fog on (--fog-homogeneous dropped: its own refusal comes first)
        rasSet(args, "--fog", "off");
        fogDrop(args, "--fog-homogeneous", false);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--export-fog requires --fog on") != std::string::npos);
    }
    {
        std::vector<std::string> args = base; // the control needs --fog on (the three options that would refuse first are dropped)
        args.emplace_back("--debug-transparency-corrupt");
        args.emplace_back("fog-opaque-depth");
        rasSet(args, "--fog", "off");
        fogDrop(args, "--fog-homogeneous", false);
        fogDrop(args, "--volume-oracle", true);
        fogDrop(args, "--export-fog", true);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--debug-transparency-corrupt fog-opaque-depth requires --fog on") != std::string::npos);
    }
}

// --- F16 27b: the exit rigs, the toggle rig and the emitter variant of ticket 27b (numbers typed from the brief and the ticket) ---------------
#include "core/launch_options_f16.h"

namespace {
// B4's `APP` (tools/f16_raster_toggle_check.py), token for token: the ticket's activation command without its frame and report options.
std::vector<std::string> toggleApp(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "custom", "--post", "--upscaler", "native", "--transmission", "auto"};
}

// The world matrix of a slab of the exit rigs, built here from the ticket's numbers: translate * yaw about +Y * scale.
glm::mat4 exitSlabMatrix(glm::vec3 position, float yawDegrees, glm::vec3 size) {
    return glm::translate(glm::mat4(1.0f), position) *
           glm::mat4_cast(glm::angleAxis(glm::radians(yawDegrees), glm::vec3(0.0f, 1.0f, 0.0f))) * glm::scale(glm::mat4(1.0f), size);
}

// The pixel column of a world point seen by the bench's camera (the footprint rule of R6): lookAt, the 60 degree perspective of the image,
// near 0.05, far 100, pixel x = (clip.x / clip.w + 1) * 0.5 * ImageWidth.
float exitPixelX(const TransparencyValidation& bench, glm::vec3 point) {
    const CameraSetup camera     = bench.getDefaultCamera();
    const glm::mat4   view       = glm::lookAt(camera.position, camera.target, glm::vec3(0.0f, 1.0f, 0.0f));
    const float       aspect     = static_cast<float>(TransparencyValidation::ImageWidth) / static_cast<float>(TransparencyValidation::ImageHeight);
    const glm::mat4   projection = glm::perspective(glm::radians(TransparencyValidation::FovDegrees), aspect, 0.05f, 100.0f);
    const glm::vec4   clip       = projection * view * glm::vec4(point, 1.0f);
    return (clip.x / clip.w + 1.0f) * 0.5f * static_cast<float>(TransparencyValidation::ImageWidth);
}
} // namespace

TEST_CASE("F16 27b R1: the exit rigs and the toggle rig are bench scenes outside every list but their own") {
    const auto exits = TransparencyValidation::rasterExitScenarios();
    REQUIRE(exits.size() == 2);
    CHECK(exits[0] == "ras-foreground");
    CHECK(exits[1] == "ras-offscreen");
    for (const char* valid : {"ras-foreground", "ras-offscreen", "ras-foreground/mirror=1", "ras-foreground/emitter=1", "ras-volume-toggle",
                              "ras-volume-toggle/state=opaque", "ras-volume-toggle/state=blend", "ras-volume-toggle/state=absent",
                              "ras-foreground/emitter=soft"}) {
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
        CHECK(TransparencyValidation::environmentRadiance(valid) == 0.5f);
        CHECK(materialScenario(valid).environment == 0.5f);
    }
    for (const char* refused : {"ras-offscreen/mirror=1", "ras-foreground/mirror=1/mirror=1", "ras-foreground/mirror=0", "ras-volume-toggle/state=half",
                                "ras-volume-toggle/state=blend/state=opaque", "ras-volume-toggle/mirror=1", "ras-fore",
                                "ras-foreground/emitter=1/emitter=1", "ras-foreground/emitter=1/mirror=1", "ras-foreground/mirror=1/emitter=1",
                                "ras-foreground/emitter=0", "ras-offscreen/emitter=1", "ras-volume-toggle/emitter=1",
                                "ras-foreground/emitter=soft/emitter=soft", "ras-foreground/emitter=soft/emitter=1", "ras-foreground/emitter=1/emitter=soft",
                                "ras-foreground/emitter=soft/mirror=1", "ras-foreground/mirror=1/emitter=soft", "ras-foreground/emitter=hard",
                                "ras-offscreen/emitter=soft", "ras-volume-toggle/emitter=soft"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    for (const char* name : {"ras-foreground", "ras-offscreen", "ras-volume-toggle"}) {
        CAPTURE(name);
        for (const std::string_view other : TransparencyValidation::scenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litVariantScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::litShadowScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::giRoomScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::rasterScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::rasterVolumeScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::fogScenarios()) CHECK(other != name);
        for (const std::string_view other : TransparencyValidation::cullScenarios()) CHECK(other != name);
    }
    for (const std::string_view other : exits) CHECK(other != "ras-volume-toggle"); // a script rig, not listed
    // The toggle target: only the plain ras-volume-toggle declares one.
    CHECK(TransparencyValidation::toggleTarget("ras-volume-toggle") == TransparencyValidation::RasterVolumeToggleTarget);
    for (const char* none : {"ras-volume-toggle/state=opaque", "ras-volume-toggle/state=blend", "ras-volume-toggle/state=absent", "ras-foreground",
                             "ras-offscreen", "ras-foreground/emitter=1"}) {
        CAPTURE(none);
        CHECK(TransparencyValidation::toggleTarget(none).empty());
    }
    CHECK(transparencyToggleAccepted("ras-volume-toggle", !TransparencyValidation::toggleTarget("ras-volume-toggle").empty()));
    CHECK_FALSE(transparencyToggleAccepted("ras-volume-toggle/state=blend", !TransparencyValidation::toggleTarget("ras-volume-toggle/state=blend").empty()));
    // The resolved fields.
    struct Field {
        const char* scenario;
        const char* exitRig;
        bool mirror, emitter;
        const char* state;
    };
    for (const Field& f : {Field{"ras-foreground", "ras-foreground", false, false, ""}, Field{"ras-foreground/mirror=1", "ras-foreground", true, false, ""},
                           Field{"ras-foreground/emitter=1", "ras-foreground", false, true, ""}, Field{"ras-offscreen", "ras-offscreen", false, false, ""},
                           Field{"ras-volume-toggle", "ras-volume-toggle", false, false, ""},
                           Field{"ras-volume-toggle/state=opaque", "ras-volume-toggle", false, false, "opaque"},
                           Field{"ras-volume-toggle/state=blend", "ras-volume-toggle", false, false, "blend"},
                           Field{"ras-volume-toggle/state=absent", "ras-volume-toggle", false, false, "absent"}}) {
        CAPTURE(f.scenario);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(f.scenario);
        CHECK(s.base == f.exitRig);
        CHECK(s.rasterExit == f.exitRig);
        CHECK(s.mirror == f.mirror);
        CHECK(s.rasterEmitter == f.emitter);
        CHECK(s.toggleState == f.state);
        CHECK(s.raster.empty());       // the exit rigs take no branch of the thin raster rigs
        CHECK(s.rasterVolume.empty()); // nor of the volume rigs
    }
    // F16 closure (27c case iv): the soft variant is the emitter variant plus the soft flag; the others never carry it.
    for (const char* scenario : {"ras-foreground", "ras-foreground/mirror=1", "ras-foreground/emitter=1", "ras-offscreen"})
        CHECK_FALSE(TransparencyValidation::spec(scenario).rasterEmitterSoft);
    const TransparencyScenarioSpec soft = TransparencyValidation::spec("ras-foreground/emitter=soft");
    CHECK(soft.base == "ras-foreground");
    CHECK(soft.rasterExit == "ras-foreground");
    CHECK(soft.rasterEmitter);
    CHECK(soft.rasterEmitterSoft);
    CHECK_FALSE(soft.mirror);
    CHECK(TransparencyValidation::toggleTarget("ras-foreground/emitter=soft").empty());
    // Controls: the earlier lists and fields are untouched.
    CHECK(TransparencyValidation::rasterScenarios().size() == 4);
    CHECK(TransparencyValidation::rasterVolumeScenarios().size() == 2);
    CHECK(TransparencyValidation::spec("ras-thin-smooth").rasterExit.empty());
}

TEST_CASE("F16 27b R2: ras-foreground builds the narrow checker, the emissive post and one yawed slab") {
    const glm::vec3 slabAt(0.0f, 1.0f, 0.0f);
    const glm::mat4 plain = exitSlabMatrix(slabAt, 40.0f, glm::vec3(2.0f, 1.2f, 0.1f));
    for (const bool mirror : {false, true}) {
        const char* scenario = mirror ? "ras-foreground/mirror=1" : "ras-foreground";
        CAPTURE(scenario);
        World w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 386); // 384 checker cells, the post and the slab
        REQUIRE(bench.backdrop().size() == 385); // the cells and the post
        checkVolumeCamera(bench);
        auto cell = [&](size_t index) -> const TransformComponent& {
            return std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[index]);
        };
        auto cellMaterial = [&](size_t index) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.backdrop()[index]).materialIndex; };
        const u32 bright = libraryIndex(w.scene, "ras-checker-bright"), dim = libraryIndex(w.scene, "ras-checker-dim");
        struct Cell {
            size_t index;
            float x, y;
            u32 material;
        };
        for (const Cell& c : {Cell{0, -4.6f, -1.0f, bright}, Cell{1, -4.2f, -1.0f, dim}, Cell{24, -4.6f, -0.6f, dim}, Cell{383, 4.6f, 5.0f, bright}}) {
            CAPTURE(c.index);
            CHECK(near(cell(c.index).position.x, c.x));
            CHECK(near(cell(c.index).position.y, c.y));
            CHECK(near(cell(c.index).position.z, -3.0f));
            CHECK(near(cell(c.index).scale.x, 0.4f));
            CHECK(near(cell(c.index).scale.y, 0.4f));
            CHECK(cellMaterial(c.index) == c.material);
        }
        // The post: an opaque emissive box at (0.2, 1, 1), in the backdrop list.
        const EntityID post = instanceAt(w, glm::vec3(0.2f, 1.0f, 1.0f));
        REQUIRE(post != INVALID_ENTITY);
        CHECK(std::find(bench.backdrop().begin(), bench.backdrop().end(), post) != bench.backdrop().end());
        const TransformComponent& postTransform = std::as_const(w.ecs).getComponent<TransformComponent>(post);
        CHECK(near(postTransform.scale.x, 0.15f));
        CHECK(near(postTransform.scale.y, 1.6f));
        CHECK(near(postTransform.scale.z, 0.15f));
        CHECK(postTransform.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        const u32 postIndex = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(post).materialIndex;
        CHECK(postIndex == libraryIndex(w.scene, "ras-post"));
        const MaterialDescription& postDescription = w.scene.materialDescriptions()[postIndex];
        CHECK(postDescription.base.emissive == std::array<float, 3>{4.0f, 4.0f, 4.0f});
        CHECK(postDescription.base.baseColor == std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f});
        CHECK(postDescription.base.alphaMode == MaterialAlphaMode::Opaque);
        // The slab: translate * yaw 40 degrees * scale (2.0, 1.2, 0.1); /mirror=1 multiplies the local scale (-1, 1, 1), the position kept.
        const EntityID slab = instanceAt(w, slabAt);
        REQUIRE(slab != INVALID_ENTITY);
        const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(slab);
        const glm::mat4 expected = mirror ? plain * glm::scale(glm::mat4(1.0f), glm::vec3(-1.0f, 1.0f, 1.0f)) : plain;
        CHECK(sameMatrix(t.worldMatrix, expected));
        const u32 slabIndex = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(slab).materialIndex;
        CHECK(slabIndex == libraryIndex(w.scene, "ras-fg-slab"));
        const MaterialDescription& d = w.scene.materialDescriptions()[slabIndex];
        CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
        CHECK(d.base.metallic == 0.0f);
        CHECK(d.base.roughness == 0.15f);
        CHECK_FALSE(d.base.doubleSided);
        CHECK_FALSE(d.base.unlit);
        CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
        CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
        CHECK(d.specular.has_value());
        CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
        CHECK(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == 5.0f);
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{1.0f, 1.0f, 1.0f});
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == DESCRIPTION_INFINITY);
        CHECK(volumeBoundaryOf(d)); // 27's predicate fires: the slab is a routed volume
        // Only the mirrored slab's slot carries INSTANCE_FLAG_MIRRORED (the post and the cells never do).
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e = instances.entities()[i];
            const bool flagged = (w.store.instances()[w.store.slotOf(e)].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flagged == (mirror && e == slab));
        }
    }
    // Control: 27a1's ras-slab-0 keeps its volume thickness 1.0 (the default parameter of addVolumeGlass), the foreground slab has 5.0.
    World w;
    TransparencyValidation volume("ras-volume-slab");
    volume.setup(w.ecs, w.scene, w.textures);
    const MaterialDescription& slab0 = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-slab-0")];
    CHECK(slab0.volume.value_or(VolumeBlock{}).thickness == 1.0f);
    CHECK(slab0.volume.value_or(VolumeBlock{}).thickness != 5.0f);
}

TEST_CASE("F16 27b R3: ras-offscreen builds the wide checker and the far slab") {
    World w;
    TransparencyValidation bench("ras-offscreen");
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    CHECK(instanceCount(w) == 385); // 384 cells and the slab
    REQUIRE(bench.backdrop().size() == 384);
    checkVolumeCamera(bench);
    const TransformComponent& first = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[0]);
    const TransformComponent& last  = std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[383]);
    CHECK(near(first.position.x, -9.2f));
    CHECK(near(first.position.y, -2.0f));
    CHECK(near(first.position.z, -3.0f));
    CHECK(near(last.position.x, 9.2f));
    CHECK(near(last.position.y, 10.0f));
    CHECK(near(last.position.z, -3.0f));
    CHECK(near(first.scale.x, 0.8f));
    CHECK(near(first.scale.y, 0.8f));
    const EntityID slab = instanceAt(w, glm::vec3(3.2f, 1.0f, -0.3f));
    REQUIRE(slab != INVALID_ENTITY);
    const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(slab);
    CHECK(sameMatrix(t.worldMatrix, exitSlabMatrix(glm::vec3(3.2f, 1.0f, -0.3f), -105.0f, glm::vec3(2.0f, 1.6f, 0.05f))));
    const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(slab).materialIndex;
    CHECK(index == libraryIndex(w.scene, "ras-off-slab"));
    const MaterialDescription& d = w.scene.materialDescriptions()[index];
    CHECK(d.volume.has_value());
    CHECK(d.volume.value_or(VolumeBlock{}).thickness == 40.0f);
    CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == DESCRIPTION_INFINITY);
    CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
    CHECK(d.base.roughness == 0.0f);
    CHECK_FALSE(d.base.doubleSided);
    CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
    CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
    CHECK(volumeBoundaryOf(d));
    // The visible face: R_y(-105 deg) (0, 0, 1) = (-0.9659258, 0, -0.2588190) faces the camera at an incidence of about 68 degrees.
    const glm::vec3 normal = glm::normalize(glm::vec3(t.worldMatrix * glm::vec4(0.0f, 0.0f, 1.0f, 0.0f)));
    CHECK(std::abs(normal.x - (-0.9659258f)) < 1e-6f);
    CHECK(std::abs(normal.y) < 1e-6f);
    CHECK(std::abs(normal.z - (-0.2588190f)) < 1e-6f);
    const CameraSetup camera = bench.getDefaultCamera();
    const float facing = glm::dot(normal, glm::normalize(camera.position - t.position));
    CHECK(facing > 0.0f);
    CHECK(std::abs(glm::degrees(std::acos(facing)) - 68.3f) < 0.5f);
    // Control: the foreground slab's thickness factor is 5, not 40.
    World other;
    TransparencyValidation foreground("ras-foreground");
    foreground.setup(other.ecs, other.scene, other.textures);
    CHECK(other.scene.materialDescriptions()[libraryIndex(other.scene, "ras-fg-slab")].volume.value_or(VolumeBlock{}).thickness != 40.0f);
}

TEST_CASE("F16 27b R4: ras-volume-toggle is ras-volume-slab with an entity material on slab 0") {
    World plain, toggle;
    TransparencyValidation slabs("ras-volume-slab"), toggled("ras-volume-toggle");
    slabs.setup(plain.ecs, plain.scene, plain.textures);
    toggled.setup(toggle.ecs, toggle.scene, toggle.textures);
    plain.store.sync(plain.ecs, plain.scene);
    toggle.store.sync(toggle.ecs, toggle.scene);
    REQUIRE(instanceCount(plain) == 386);
    CHECK(instanceCount(toggle) == 386);
    const auto& plainInstances  = std::as_const(plain.ecs).getArray<MeshInstanceComponent>();
    const auto& toggleInstances = std::as_const(toggle.ecs).getArray<MeshInstanceComponent>();
    for (u32 i = 0; i < plainInstances.size() && i < toggleInstances.size(); ++i) {
        CAPTURE(i);
        const glm::mat4& a = std::as_const(plain.ecs).getComponent<TransformComponent>(plainInstances.entities()[i]).worldMatrix;
        const glm::mat4& b = std::as_const(toggle.ecs).getComponent<TransformComponent>(toggleInstances.entities()[i]).worldMatrix;
        CHECK(sameMatrix(a, b));
    }
    const glm::vec3 slab0At(-0.75f, 1.0f, 0.0f);
    const EntityID  slab0 = instanceAt(toggle, slab0At);
    REQUIRE(slab0 != INVALID_ENTITY);
    const MaterialComponent& entity = std::as_const(toggle.ecs).getComponent<MaterialComponent>(slab0);
    CHECK_FALSE(entity.blend);
    CHECK_FALSE(entity.doubleSided);
    REQUIRE(entity.extension != nullptr);
    const MaterialDescription& d       = *entity.extension;
    const MaterialDescription& library = toggle.scene.materialDescriptions()[libraryIndex(toggle.scene, "ras-slab-0")];
    for (const MaterialDescription* description : {&d, &library}) {
        CHECK(description->transmission.value_or(TransmissionBlock{}).factor == 1.0f);
        CHECK(description->specular.has_value());
        CHECK(description->specular.value_or(SpecularBlock{}).ior == 1.5f);
        CHECK(description->volume.has_value());
        CHECK(description->volume.value_or(VolumeBlock{}).thickness == 1.0f);
        CHECK(description->volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{1.0f, 1.0f, 1.0f});
        CHECK(description->volume.value_or(VolumeBlock{}).attenuationDistance == DESCRIPTION_INFINITY);
    }
    // The static references: /state=opaque and /state=blend keep slab 0 (blend false / true), /state=absent has 385 instances and no entity material.
    for (const bool blend : {false, true}) {
        World w;
        TransparencyValidation bench(blend ? "ras-volume-toggle/state=blend" : "ras-volume-toggle/state=opaque");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 386);
        const EntityID e = instanceAt(w, slab0At);
        REQUIRE(e != INVALID_ENTITY);
        CHECK(std::as_const(w.ecs).getComponent<MaterialComponent>(e).blend == blend);
    }
    {
        World w;
        TransparencyValidation bench("ras-volume-toggle/state=absent");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 385);
        CHECK(std::as_const(w.ecs).getArray<MaterialComponent>().size() == 0u);
        CHECK(instanceAt(w, slab0At) == INVALID_ENTITY);
    }
    // With toggleEvery = 20 the bench's update flips slab 0's blend at the 20th and the 40th call (the schedule of 22 and 24: N, 2N, ...).
    {
        World w;
        TransparencyValidation bench("ras-volume-toggle", OitOrder{}, 20);
        bench.setup(w.ecs, w.scene, w.textures);
        const EntityID e = instanceAt(w, slab0At);
        REQUIRE(e != INVALID_ENTITY);
        for (u32 call = 1; call <= 45; ++call) {
            CAPTURE(call);
            bench.update(0.0f, w.ecs);
            CHECK(bench.takeToggleEvent() == (call == 20 || call == 40));
            CHECK(std::as_const(w.ecs).getComponent<MaterialComponent>(e).blend == (call >= 20 && call < 40));
        }
    }
    // Control: ras-volume-slab has no MaterialComponent on slab 0, and without a toggle interval the toggle rig never flips.
    const EntityID plainSlab0 = instanceAt(plain, slab0At);
    REQUIRE(plainSlab0 != INVALID_ENTITY);
    CHECK_FALSE(std::as_const(plain.ecs).getArray<MaterialComponent>().has(plainSlab0));
    for (u32 call = 1; call <= 45; ++call) toggled.update(0.0f, toggle.ecs);
    CHECK_FALSE(toggled.takeToggleEvent());
    CHECK_FALSE(std::as_const(toggle.ecs).getComponent<MaterialComponent>(slab0).blend);
}

TEST_CASE("F16 27b R5: the argument sets of the keys and the toggle command parse") {
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    std::string error;
    CAPTURE(error);
    for (const char* scenario : {"ras-foreground", "ras-foreground/mirror=1", "ras-foreground/emitter=1", "ras-foreground/emitter=soft", "ras-offscreen"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(rasBase(scenario), error));
    }
    {
        // The runner's --validate extra (tools/f16_check.py:378) on the emitter variant.
        std::vector<std::string> args = rasBase("ras-foreground/emitter=1");
        args.emplace_back("--no-pipeline-archive");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // ras-foreground@rt: RT_EXTRA of tools/f16_keys/27b.py.
        std::vector<std::string> args = rasBase("ras-foreground");
        rasSet(args, "--rt", "on");
        rasSet(args, "--shadows", "rt");
        rasSet(args, "--lighting", "restir");
        rasSet(args, "--reflections", "rt");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // ras-offscreen@atmosphere: ATMOSPHERE_EXTRA (accepted without RT).
        std::vector<std::string> args = rasBase("ras-offscreen");
        rasSet(args, "--atmosphere", "on");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // ras-foreground@depth: the opaque-depth signal.
        std::vector<std::string> args = rasBase("ras-foreground");
        rasSet(args, "--capture-linear-signal", "opaque-depth");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // The runner's forcing of the indexed overflow path (--variant overflow).
        std::vector<std::string> args = rasBase("ras-foreground");
        rasSet(args, "--debug-meshlets", "1");
        rasSet(args, "--debug-meshlets-corrupt", "count");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // The activation command of tools/f16_raster_toggle_check.py: APP and the toggle interval.
        std::vector<std::string> args = toggleApp("ras-volume-toggle");
        args.emplace_back("--material-toggle-every");
        args.emplace_back("20");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // A static reference has no toggle target: the same with /state=blend is refused, naming the option; without the interval it parses.
        std::vector<std::string> args = toggleApp("ras-volume-toggle/state=blend");
        error.clear();
        CHECK(parse(args, error));
        args.emplace_back("--material-toggle-every");
        args.emplace_back("20");
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("--material-toggle-every") != std::string::npos);
    }
}

TEST_CASE("F16 27b R6: ras-foreground/emitter=1 adds one 33a unlit hard emitter left of the slab (brief 27b R16's device check)") {
    {
        World w;
        TransparencyValidation bench("ras-foreground/emitter=1");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 386); // an emitter entity takes no SceneStore slot: the counts of R2
        CHECK(bench.backdrop().size() == 385);
        const EntityID slab = instanceAt(w, glm::vec3(0.0f, 1.0f, 0.0f));
        REQUIRE(slab != INVALID_ENTITY);
        const TransformComponent& slabTransform = std::as_const(w.ecs).getComponent<TransformComponent>(slab);
        CHECK(sameMatrix(slabTransform.worldMatrix, exitSlabMatrix(glm::vec3(0.0f, 1.0f, 0.0f), 40.0f, glm::vec3(2.0f, 1.2f, 0.1f))));
        const ECS& cecs = w.ecs;
        const ComponentArray<ParticleEmitterComponent>& emitters = cecs.getArray<ParticleEmitterComponent>();
        REQUIRE(emitters.size() == 1u);
        const EntityID emitterEntity = emitters.entities()[0];
        const ParticleEmitterComponent& c = emitters.get(emitterEntity);
        const TransformComponent& transform = cecs.getComponent<TransformComponent>(emitterEntity);
        CHECK(transform.position == glm::vec3(-2.0f, 1.0f, 0.0f));
        CHECK(transform.rotation == glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        CHECK(c.shape == EMITTER_SHAPE_BOX);
        CHECK(c.shapeExtent == glm::vec3(0.3f, 0.3f, 0.0f));
        CHECK(c.velocity == glm::vec3(0.0f, 0.0f, 0.0f));
        CHECK(c.spreadAngle == 0.0f);
        CHECK(c.rate == 120.0f);
        CHECK(c.lifetimeMin == 60.0f);
        CHECK(c.lifetimeMax == 60.0f);
        CHECK(c.gravityScale == 0.0f);
        CHECK(c.drag == 0.0f);
        CHECK(c.sizeStart == 0.2f);
        CHECK(c.sizeEnd == 0.2f);
        CHECK(c.speedJitter == 0.0f);
        CHECK(c.sizeJitter == 0.0f);
        CHECK(c.colorStart == glm::vec4(4.0f, 0.5f, 0.5f, 0.6f));
        CHECK(c.colorEnd == glm::vec4(4.0f, 0.5f, 0.5f, 0.6f));
        CHECK(c.softDistance == 0.0f);
        CHECK(c.flags == 0u); // alpha, unlit, hard: neither additive nor lit nor depth-colliding
        CHECK((c.flags & (EMITTER_FLAG_ADDITIVE | EMITTER_FLAG_LIT | EMITTER_FLAG_COLLIDE_DEPTH)) == 0u);
        CHECK(c.seed == 21u);
        // The footprint: the particles span pixels outside the slab's projection (the glass mask) and inside the image, in front of the checker.
        float slabLeft = 1.0e30f;
        for (const float sx : {-0.5f, 0.5f})
            for (const float sy : {-0.5f, 0.5f})
                for (const float sz : {-0.5f, 0.5f})
                    slabLeft = std::min(slabLeft, exitPixelX(bench, glm::vec3(slabTransform.worldMatrix * glm::vec4(sx, sy, sz, 1.0f))));
        const float reach        = c.shapeExtent.x + c.sizeStart;
        const float emitterLeft  = exitPixelX(bench, glm::vec3(transform.position.x - reach, transform.position.y, transform.position.z));
        const float emitterRight = exitPixelX(bench, glm::vec3(transform.position.x + reach, transform.position.y, transform.position.z));
        CAPTURE(slabLeft);
        CAPTURE(emitterLeft);
        CAPTURE(emitterRight);
        CHECK(emitterLeft > 0.0f);
        CHECK(emitterRight + 64.0f < slabLeft);
        CHECK(transform.position.z > TransparencyValidation::BackdropZ);
        bench.teardown(w.ecs, w.scene);
        CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    }
    // Control: plain ras-foreground has no emitter.
    World control;
    TransparencyValidation plain("ras-foreground");
    plain.setup(control.ecs, control.scene, control.textures);
    const ECS& cecs = control.ecs;
    CHECK(cecs.getArray<ParticleEmitterComponent>().size() == 0u);
    plain.teardown(control.ecs, control.scene);
}

TEST_CASE("F16 27c iv S1: ras-foreground/emitter=soft is the emitter rig with a soft-fade distance of 6 m, nothing else changed") {
    // The hard emitter's component, field by field (the R6 case above), against the soft variant's: only softDistance differs.
    auto emitterOf = [](const char* scenario, size_t& instances) {
        World w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        instances = instanceCount(w);
        const ECS& cecs = w.ecs;
        const ComponentArray<ParticleEmitterComponent>& emitters = cecs.getArray<ParticleEmitterComponent>();
        REQUIRE(emitters.size() == 1u);
        const EntityID entity = emitters.entities()[0];
        ParticleEmitterComponent component = emitters.get(entity);
        const glm::vec3 position = cecs.getComponent<TransformComponent>(entity).position;
        bench.teardown(w.ecs, w.scene);
        return std::pair<ParticleEmitterComponent, glm::vec3>{component, position};
    };
    size_t hardInstances = 0, softInstances = 0;
    const auto hard = emitterOf("ras-foreground/emitter=1", hardInstances);
    const auto soft = emitterOf("ras-foreground/emitter=soft", softInstances);
    CHECK(hardInstances == 386);
    CHECK(softInstances == hardInstances); // the emitter takes no SceneStore slot
    CHECK(hard.first.softDistance == 0.0f);
    CHECK(soft.first.softDistance == 6.0f);
    CHECK(soft.first.softDistance == TransparencyValidation::ForegroundEmitterSoftDistance);
    // The control of the comparison: with the soft distance copied across, every other field is equal (a stray change of the soft variant shows).
    ParticleEmitterComponent equalised = soft.first;
    equalised.softDistance = hard.first.softDistance;
    CHECK(std::memcmp(&equalised, &hard.first, sizeof(ParticleEmitterComponent)) == 0);
    CHECK(soft.second == hard.second);
    CHECK(soft.first.flags == 0u); // alpha, unlit, soft by distance only: neither additive nor lit nor depth-colliding
    // The fade reaches the footprint: the emitter plane sits less than the soft distance in front of the checker.
    CHECK(soft.second.z - TransparencyValidation::BackdropZ < soft.first.softDistance);
    CHECK(soft.second.z - TransparencyValidation::BackdropZ > 0.0f);
}

// --- F16 28 (brief 28a1): the liquid rig and the budget liquid of ticket 28 (numbers typed from the brief and the ticket) --------------------
namespace {
// The world matrix of a plane or box of the liquid rig, built here from the ticket's numbers: translate * scale.
glm::mat4 liquidMatrix(glm::vec3 position, glm::vec3 size) {
    return glm::translate(glm::mat4(1.0f), position) * glm::scale(glm::mat4(1.0f), size);
}

// The base arguments of the liquid keys (tools/f16_keys/28.py): 25b's R11 base with `--transmission auto` (a liquid is routed in every mode).
std::vector<std::string> liquidBase(const std::string& scenario) {
    std::vector<std::string> args = rasBase(scenario);
    rasSet(args, "--transmission", "auto");
    return args;
}
} // namespace

TEST_CASE("F16 28 R1: the liquid rig is a bench scene outside the ten, the lit lists and the other raster lists") {
    const auto liquid = TransparencyValidation::rasterLiquidScenarios();
    REQUIRE(liquid.size() == 1);
    CHECK(liquid[0] == "ras-liquid-flat-bed");
    for (const char* valid : {"ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0", "ras-liquid-flat-bed/mirror=1", "ras-budget-pane/liquid=1",
                              "ras-budget-pane/liquid=1/mirror=1"}) {
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
    }
    for (const char* refused : {"ras-liquid-flat-bed/hint=0/mirror=1", "ras-liquid-flat-bed/mirror=1/hint=0", "ras-liquid-flat-bed/hint=1",
                                "ras-liquid-flat-bed/hint=0/hint=0", "ras-liquid-flat-bed/mirror=1/mirror=1", "ras-liquid-flat-bed/dispersion=1",
                                "ras-budget-pane/liquid=1/bg=1", "ras-budget-pane/bg=1/liquid=1", "ras-budget-pane/liquid=1/liquid=1",
                                "ras-budget-pane/liquid=1/thickness=0.05", "ras-thin-smooth/liquid=1", "ras-liquid"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    const std::string_view name = "ras-liquid-flat-bed";
    for (const std::string_view other : TransparencyValidation::scenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litVariantScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litShadowScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::giRoomScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::cullScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::fogScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterVolumeScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterExitScenarios()) CHECK(other != name);
    // The resolved fields of the three liquid forms.
    struct Field {
        const char* scenario;
        bool hintZero, mirror;
    };
    for (const Field& f : {Field{"ras-liquid-flat-bed", false, false}, Field{"ras-liquid-flat-bed/hint=0", true, false},
                           Field{"ras-liquid-flat-bed/mirror=1", false, true}}) {
        CAPTURE(f.scenario);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(f.scenario);
        CHECK(s.base == "ras-liquid-flat-bed");
        CHECK(s.rasterLiquid == "ras-liquid-flat-bed");
        CHECK(s.liquidHintZero == f.hintZero);
        CHECK(s.mirror == f.mirror);
        CHECK_FALSE(s.budgetLiquid);
        CHECK(s.raster.empty());       // the liquid rig takes no branch of the thin raster rigs
        CHECK(s.rasterVolume.empty()); // nor of the volume rigs
        CHECK(s.rasterExit.empty());   // nor of the exit rigs
        CHECK(TransparencyValidation::environmentRadiance(f.scenario) == 0.5f);
    }
    // The budget liquid is a field of 25b's rig: the rig stays raster, the field sets budgetLiquid.
    const TransparencyScenarioSpec budget = TransparencyValidation::spec("ras-budget-pane/liquid=1");
    CHECK(budget.budgetLiquid);
    CHECK(budget.raster == "ras-budget-pane");
    CHECK(budget.rasterLiquid.empty());
    CHECK_FALSE(TransparencyValidation::spec("ras-budget-pane").budgetLiquid);
    // Controls: the earlier lists and fields are untouched.
    CHECK(TransparencyValidation::rasterScenarios().size() == 4);
    CHECK(TransparencyValidation::spec("ras-thin-smooth").rasterLiquid.empty());
}

TEST_CASE("F16 28 R2: ras-liquid-flat-bed builds the textured unlit bed and the scene-depth water") {
    struct Form {
        const char* scenario;
        bool hintZero, mirror;
    };
    for (const Form& form : {Form{"ras-liquid-flat-bed", false, false}, Form{"ras-liquid-flat-bed/hint=0", true, false},
                             Form{"ras-liquid-flat-bed/mirror=1", false, true}}) {
        CAPTURE(form.scenario);
        World w;
        TransparencyValidation bench(form.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.setTransmissionRouting(true, false);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 2); // the bed and the water
        // The camera: (0, 3, 2) towards (0, 0, -1), distance sqrt(18), not an orbit.
        const CameraSetup camera = bench.getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 3.0f, 2.0f));
        CHECK(camera.target == glm::vec3(0.0f, 0.0f, -1.0f));
        CHECK(std::abs(camera.distance - 4.2426407f) < 1e-5f);
        CHECK_FALSE(camera.orbit);
        // The bed: the plane at (0, -0.5, -2), scale (12, 1, 12), unlit, base colour texture lowered onto the emission path.
        const EntityID bed = instanceAt(w, glm::vec3(0.0f, -0.5f, -2.0f));
        REQUIRE(bed != INVALID_ENTITY);
        const MeshInstanceComponent& bedInstance = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bed);
        CHECK(sameMatrix(std::as_const(w.ecs).getComponent<TransformComponent>(bed).worldMatrix,
                         liquidMatrix(glm::vec3(0.0f, -0.5f, -2.0f), glm::vec3(12.0f, 1.0f, 12.0f))));
        CHECK(bedInstance.materialIndex == libraryIndex(w.scene, "ras-liquid-bed"));
        const MaterialDescription& bedDescription = w.scene.materialDescriptions()[bedInstance.materialIndex];
        CHECK(bedDescription.base.emissive == std::array<float, 3>{1.0f, 1.0f, 1.0f});
        CHECK(bedDescription.base.baseColor[0] == 0.0f);
        CHECK(bedDescription.base.baseColor[1] == 0.0f);
        CHECK(bedDescription.base.baseColor[2] == 0.0f);
        CHECK(bedDescription.base.baseColor[3] == 1.0f);
        CHECK(bedDescription.base.metallic == 0.0f);
        CHECK(bedDescription.base.roughness == 1.0f);
        CHECK_FALSE(bedDescription.base.doubleSided);
        CHECK(bedDescription.base.unlit);
        CHECK(bedDescription.base.alphaMode == MaterialAlphaMode::Opaque);
        size_t bedUploads = 0, bedUpload = 0;
        for (size_t k = 0; k < w.textures.uploads.size(); ++k)
            if (w.textures.uploads[k].width == 1024u && w.textures.uploads[k].height == 1024u) {
                ++bedUploads;
                bedUpload = k;
            }
        REQUIRE(bedUploads == 1);
        CHECK(bedDescription.base.emissiveTexture.index == static_cast<u32>(bedUpload));
        const test::NullTextureManager::Upload& upload = w.textures.uploads[bedUpload];
        CHECK(upload.sRGB);
        REQUIRE(upload.rgba.size() == static_cast<size_t>(1024) * 1024 * 4);
        struct Texel {
            u32 i, j;
            u8 value;
        };
        for (const Texel& texel : {Texel{0, 0, 203}, Texel{529, 495, 243}, Texel{100, 900, 196}}) { // the sRGB bytes of 0.6 + 0.3 sin sin
            CAPTURE(texel.i);
            CAPTURE(texel.j);
            const size_t at = (static_cast<size_t>(texel.j) * 1024 + texel.i) * 4;
            CHECK(upload.rgba[at] == texel.value);
            CHECK(upload.rgba[at + 1] == texel.value);
            CHECK(upload.rgba[at + 2] == texel.value);
            CHECK(upload.rgba[at + 3] == 255);
        }
        // The water: the plane (or, /hint=0, the closed box) over the footprint x in [-2.4, 2.4], z in [-4, 0.5].
        const glm::vec3 waterAt   = form.hintZero ? glm::vec3(0.0f, -0.225f, -1.75f) : glm::vec3(0.0f, 0.0f, -1.75f);
        const glm::vec3 waterSize = form.hintZero ? glm::vec3(4.8f, 0.45f, 4.5f) : glm::vec3(form.mirror ? -4.8f : 4.8f, 1.0f, 4.5f);
        const EntityID  water     = instanceAt(w, waterAt);
        REQUIRE(water != INVALID_ENTITY);
        const MeshInstanceComponent& waterInstance = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(water);
        CHECK(sameMatrix(std::as_const(w.ecs).getComponent<TransformComponent>(water).worldMatrix, liquidMatrix(waterAt, waterSize)));
        CHECK((waterInstance.meshHandle != bedInstance.meshHandle) == form.hintZero); // the box is the cube, the plane shares the bed's mesh
        const u32 waterIndex = waterInstance.materialIndex;
        CHECK(waterIndex == libraryIndex(w.scene, form.hintZero ? "ras-liquid-water-0" : "ras-liquid-water"));
        const MaterialDescription& d = w.scene.materialDescriptions()[waterIndex];
        CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
        CHECK(d.base.metallic == 0.0f);
        CHECK(d.base.roughness == 0.0f);
        CHECK(d.base.doubleSided == form.hintZero); // RB13: only the closed box is double-sided
        CHECK_FALSE(d.base.unlit);
        CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
        CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
        CHECK(d.specular.has_value());
        CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.33f);
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == (form.hintZero ? 0.0f : 0.05f));
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{0.25f, 0.6f, 0.8f});
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == 1.0f);
        CHECK(d.volume.value_or(VolumeBlock{}).thicknessSource == ThicknessSource::SceneDepth);
        CHECK(sceneDepthThickness(d));
        CHECK(featureActive(d, MaterialFeature::Volume)); // active at any thickness for a scene-depth source (hint 0 included)
        // After the sync: the applied record carries the liquid flag and the feature bits; one routed liquid.
        const std::span<const GPUMaterial> applied = w.store.materials();
        REQUIRE(waterIndex < applied.size());
        const u32 flags = applied[waterIndex].flags;
        CHECK((flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u);
        CHECK(((flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURE_VOLUME) != 0u);
        CHECK(((flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURE_TRANSMISSION) != 0u);
        CHECK(((flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u) == form.hintZero); // the plain rig's record is single-sided (the control of the box)
        CHECK(rasterTransportVolumeBoundary(flags)); // 27's rule discards the box's back faces whatever doubleSided says
        CHECK(w.store.liquidInstances() == 1u);
        CHECK(w.store.rasterTransportInstances() == 1u);
        // Only the mirrored water's slot carries INSTANCE_FLAG_MIRRORED.
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e       = instances.entities()[i];
            const bool     flagged = (w.store.instances()[w.store.slotOf(e)].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flagged == (form.mirror && e == water));
        }
    }
    // Control: no material of ras-thin-smooth has a scene-depth thickness source.
    World w;
    TransparencyValidation thin("ras-thin-smooth");
    thin.setup(w.ecs, w.scene, w.textures);
    REQUIRE(!w.scene.materialDescriptions().empty());
    for (const MaterialDescription& description : w.scene.materialDescriptions()) CHECK_FALSE(sceneDepthThickness(description));
}

TEST_CASE("F16 28 R3: the budget glass's /liquid=1 and the argument sets of the liquid keys") {
    {
        World w;
        TransparencyValidation bench("ras-budget-pane/liquid=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == 0.0f);
        CHECK(d.volume.value_or(VolumeBlock{}).thicknessSource == ThicknessSource::SceneDepth);
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{0.25f, 0.6f, 0.8f});
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == 1.0f);
        CHECK(sceneDepthThickness(d));
    }
    {
        // Control: ras-budget-pane carries no volume block.
        World w;
        TransparencyValidation bench("ras-budget-pane");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        CHECK_FALSE(d.volume.has_value());
        CHECK_FALSE(sceneDepthThickness(d));
    }
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    std::string error;
    CAPTURE(error);
    for (const char* scenario : {"ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0", "ras-liquid-flat-bed/mirror=1"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(liquidBase(scenario), error));
    }
    {
        // ras-liquid-flat-bed@rt: RT_EXTRA of tools/f16_keys/28.py replaces --rt off, --shadows off and --lighting legacy (--transmission auto stays).
        std::vector<std::string> args = liquidBase("ras-liquid-flat-bed");
        rasSet(args, "--rt", "on");
        rasSet(args, "--shadows", "rt");
        rasSet(args, "--lighting", "restir");
        error.clear();
        CHECK(parse(args, error));
        // Control: the same with --rt off kept is refused.
        rasSet(args, "--rt", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
    }
    {
        // ras-liquid-flat-bed@fog: FOG_EXTRA and a per-capture --volume-oracle directory.
        std::vector<std::string> args = liquidBase("ras-liquid-flat-bed");
        for (const char* token : {"--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off",
                                  "--fog-homogeneous", "--debug-lighting", "1"})
            args.emplace_back(token);
        std::vector<std::string> withOracle = args;
        withOracle.emplace_back("--volume-oracle");
        withOracle.emplace_back("/tmp/oracle");
        error.clear();
        CHECK(parse(withOracle, error));
        CAPTURE(error);
        error.clear();
        CHECK_FALSE(parse(args, error));
        CHECK(error.find("Homogeneous fog requires") != std::string::npos);
    }
    {
        // ras-liquid-flat-bed@transparency-off: the liquid then goes through the F15 routing (--transmission auto is accepted).
        std::vector<std::string> args = liquidBase("ras-liquid-flat-bed");
        rasSet(args, "--transparency", "off");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
    {
        // The runner's forcing of the indexed overflow path (--variant overflow).
        std::vector<std::string> args = liquidBase("ras-liquid-flat-bed/hint=0");
        rasSet(args, "--debug-meshlets", "1");
        rasSet(args, "--debug-meshlets-corrupt", "count");
        error.clear();
        CHECK(parse(args, error));
    }
    {
        // ras-budget-pane/liquid=1@load-raster: the cost variant at 1920x1080 (25b's R11 base, --transmission raster).
        std::vector<std::string> args = rasBase("ras-budget-pane/liquid=1");
        rasSet(args, "--resolution", "1920x1080");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
}

// --- F16 29a1: the dispersion rig, the budget glass's /dispersion=1 and the liquid's /dispersion=20 of ticket 29 (numbers typed from the brief and the ticket) ---
namespace {
// ras-dispersion's two slabs (the ticket's Fixture): library material, centre and dispersion; both are yawed 40 degrees and scaled (1.0, 1.2, 0.1).
struct DispersionSlabRow {
    const char* name;
    glm::vec3 position;
    float dispersion;
};
constexpr std::array<DispersionSlabRow, 2> kDispersionSlabs{{
    {"ras-dispersion-0", {-0.75f, 1.0f, 0.0f}, 20.0f},
    {"ras-dispersion-1", {0.75f, 1.0f, 0.0f}, 1.0f},
}};
constexpr std::array<float, 3> kDispersionScale{1.0f, 1.2f, 0.1f};
} // namespace

TEST_CASE("F16 29a1 R1: the dispersion rig is a bench scene outside the other lists") {
    const auto dispersion = TransparencyValidation::rasterDispersionScenarios();
    REQUIRE(dispersion.size() == 1);
    CHECK(dispersion[0] == "ras-dispersion");
    for (const char* valid : {"ras-dispersion", "ras-dispersion/dispersion=0", "ras-dispersion/mirror=1", "ras-dispersion/mirror=1/dispersion=0",
                              "ras-dispersion/dispersion=0/mirror=1", "ras-budget-pane/thickness=0.05/dispersion=1",
                              "ras-budget-pane/dispersion=1/thickness=0.05", "ras-liquid-flat-bed/dispersion=20",
                              "ras-liquid-flat-bed/hint=0/dispersion=20", "ras-liquid-flat-bed/dispersion=20/hint=0"}) {
        CAPTURE(valid);
        CHECK(TransparencyValidation::validScenario(valid));
    }
    for (const char* refused : {"ras-dispersion/dispersion=20", "ras-dispersion/dispersion=0/dispersion=0", "ras-dispersion/mirror=1/mirror=1",
                                "ras-dispersion/bg=1", "ras-dispersion/dispersion=1", "ras-budget-pane/dispersion=1",
                                "ras-budget-pane/thickness=0.05/dispersion=1/bg=1", "ras-budget-pane/thickness=0.05/dispersion=1/dispersion=1",
                                "ras-budget-pane/liquid=1/dispersion=1", "ras-thin-smooth/dispersion=1", "ras-volume-slab/dispersion=0",
                                "ras-liquid-flat-bed/mirror=1/dispersion=20", "ras-liquid-flat-bed/dispersion=20/mirror=1",
                                "ras-liquid-flat-bed/dispersion=20/dispersion=20", "ras-liquid-flat-bed/dispersion=1",
                                "ras-liquid-flat-bed/hint=0/dispersion=20/hint=0", "ras-dispersions"}) {
        CAPTURE(refused);
        CHECK_FALSE(TransparencyValidation::validScenario(refused));
    }
    const std::string_view name = "ras-dispersion";
    for (const std::string_view other : TransparencyValidation::scenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litVariantScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::litShadowScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::giRoomScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::cullScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::fogScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterVolumeScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterExitScenarios()) CHECK(other != name);
    for (const std::string_view other : TransparencyValidation::rasterLiquidScenarios()) CHECK(other != name);
    // The resolved fields of the rig's three forms.
    struct Field {
        const char* scenario;
        bool mirror;
        float dispersion0, dispersion1;
    };
    for (const Field& f : {Field{"ras-dispersion", false, 20.0f, 1.0f}, Field{"ras-dispersion/dispersion=0", false, 0.0f, 0.0f},
                           Field{"ras-dispersion/mirror=1", true, 20.0f, 1.0f}, Field{"ras-dispersion/mirror=1/dispersion=0", true, 0.0f, 0.0f}}) {
        CAPTURE(f.scenario);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(f.scenario);
        CHECK(s.base == "ras-dispersion");
        CHECK(s.rasterVolume == "ras-dispersion");
        CHECK(s.raster.empty());       // the rig takes no branch of the thin raster rigs
        CHECK(s.rasterExit.empty());   // nor of the exit rigs
        CHECK(s.rasterLiquid.empty()); // nor of the liquid rig
        CHECK(s.mirror == f.mirror);
        CHECK(s.dispersion0 == f.dispersion0);
        CHECK(s.dispersion1 == f.dispersion1);
        CHECK(s.budgetDispersion == 0.0f);
        CHECK(s.liquidDispersion == 0.0f);
        CHECK(s.environment == 0.5f);
        CHECK(TransparencyValidation::environmentRadiance(f.scenario) == 0.5f);
        CHECK(materialScenario(f.scenario).environment == 0.5f);
    }
    // The budget glass: /dispersion=1 needs /thickness=0.05's volume block.
    const TransparencyScenarioSpec budget = TransparencyValidation::spec("ras-budget-pane/thickness=0.05/dispersion=1");
    CHECK(budget.budgetDispersion == 1.0f);
    CHECK(budget.budgetThickness == 0.05f);
    CHECK(budget.raster == "ras-budget-pane");
    CHECK(budget.rasterVolume.empty());
    CHECK(TransparencyValidation::spec("ras-budget-pane/dispersion=1/thickness=0.05").budgetDispersion == 1.0f);
    CHECK(TransparencyValidation::spec("ras-budget-pane/thickness=0.05").budgetDispersion == 0.0f);
    CHECK(TransparencyValidation::spec("ras-budget-pane").budgetDispersion == 0.0f);
    // The liquid: /dispersion=20 alone or with /hint=0 (either order), on the unchanged liquid rig.
    for (const char* scenario : {"ras-liquid-flat-bed/dispersion=20", "ras-liquid-flat-bed/hint=0/dispersion=20", "ras-liquid-flat-bed/dispersion=20/hint=0"}) {
        CAPTURE(scenario);
        const TransparencyScenarioSpec s = TransparencyValidation::spec(scenario);
        CHECK(s.liquidDispersion == 20.0f);
        CHECK(s.rasterLiquid == "ras-liquid-flat-bed");
        CHECK(s.base == "ras-liquid-flat-bed");
        CHECK_FALSE(s.mirror);
        CHECK(s.dispersion0 == 0.0f);
        CHECK(s.dispersion1 == 0.0f);
        CHECK(s.budgetDispersion == 0.0f);
    }
    CHECK_FALSE(TransparencyValidation::spec("ras-liquid-flat-bed/dispersion=20").liquidHintZero);
    CHECK(TransparencyValidation::spec("ras-liquid-flat-bed/hint=0/dispersion=20").liquidHintZero);
    CHECK(TransparencyValidation::spec("ras-liquid-flat-bed/dispersion=20/hint=0").liquidHintZero);
    CHECK(TransparencyValidation::spec("ras-liquid-flat-bed").liquidDispersion == 0.0f);
    CHECK(TransparencyValidation::spec("ras-liquid-flat-bed/hint=0").liquidDispersion == 0.0f);
    // Controls: the other lists and rigs keep their lists and set none of the dispersion fields.
    CHECK(TransparencyValidation::rasterScenarios().size() == 4);
    CHECK(TransparencyValidation::rasterVolumeScenarios().size() == 2);
    CHECK(TransparencyValidation::rasterLiquidScenarios().size() == 1);
    const TransparencyScenarioSpec slab = TransparencyValidation::spec("ras-volume-slab");
    CHECK(slab.dispersion0 == 0.0f);
    CHECK(slab.dispersion1 == 0.0f);
    CHECK(slab.budgetDispersion == 0.0f);
    CHECK(slab.liquidDispersion == 0.0f);
}

TEST_CASE("F16 29a1 R2: ras-dispersion builds the checker and two yawed dispersive slabs") {
    struct Form {
        const char* scenario;
        bool zero, mirror;
    };
    for (const Form& form : {Form{"ras-dispersion", false, false}, Form{"ras-dispersion/dispersion=0", true, false},
                             Form{"ras-dispersion/mirror=1", false, true}}) {
        CAPTURE(form.scenario);
        World w;
        TransparencyValidation bench(form.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(instanceCount(w) == 386); // 384 backdrop cells + two slabs
        REQUIRE(bench.backdrop().size() == 384);
        checkVolumeCamera(bench); // ras-volume-slab's camera: (0, 1, 4) towards (0, 1, 0)
        auto cell = [&](size_t index) -> const TransformComponent& {
            return std::as_const(w.ecs).getComponent<TransformComponent>(bench.backdrop()[index]);
        };
        auto cellMaterial = [&](size_t index) { return std::as_const(w.ecs).getComponent<MeshInstanceComponent>(bench.backdrop()[index]).materialIndex; };
        const u32 bright = libraryIndex(w.scene, "ras-checker-bright"), dim = libraryIndex(w.scene, "ras-checker-dim");
        struct Cell {
            size_t index;
            float x, y;
            u32 material;
        };
        for (const Cell& c : {Cell{0, -4.6f, -1.0f, bright}, Cell{1, -4.2f, -1.0f, dim}, Cell{24, -4.6f, -0.6f, dim}, Cell{383, 4.6f, 5.0f, bright}}) {
            CAPTURE(c.index);
            CHECK(near(cell(c.index).position.x, c.x));
            CHECK(near(cell(c.index).position.y, c.y));
            CHECK(near(cell(c.index).position.z, -3.0f));
            CHECK(near(cell(c.index).scale.x, 0.4f));
            CHECK(near(cell(c.index).scale.y, 0.4f));
            CHECK(cellMaterial(c.index) == c.material);
        }
        for (size_t k = 0; k < kDispersionSlabs.size(); ++k) {
            const DispersionSlabRow& slab = kDispersionSlabs[k];
            CAPTURE(slab.name);
            const EntityID e = instanceAt(w, slab.position);
            REQUIRE(e != INVALID_ENTITY);
            const TransformComponent& t = std::as_const(w.ecs).getComponent<TransformComponent>(e);
            // translate * yaw 40 degrees * scale; /mirror=1 scales slab 0 by -1 in its local X (the position kept).
            const float sx = k == 0 && form.mirror ? -kDispersionScale[0] : kDispersionScale[0];
            const glm::mat4 expected = glm::translate(glm::mat4(1.0f), slab.position) *
                                       glm::mat4_cast(glm::angleAxis(glm::radians(40.0f), glm::vec3(0.0f, 1.0f, 0.0f))) *
                                       glm::scale(glm::mat4(1.0f), glm::vec3(sx, kDispersionScale[1], kDispersionScale[2]));
            CHECK(sameMatrix(t.worldMatrix, expected));
            float minimum = 1e9f;
            for (int column = 0; column < 3; ++column) {
                const float length = glm::length(glm::vec3(t.worldMatrix[column]));
                CHECK(near(length, kDispersionScale[static_cast<size_t>(column)])); // scale columns of length 1.0, 1.2, 0.1
                minimum = std::min(minimum, length);
            }
            const u32 index = std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex;
            CHECK(index == libraryIndex(w.scene, slab.name));
            const MaterialDescription& d = w.scene.materialDescriptions()[index];
            CHECK(d.base.baseColor == std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f});
            CHECK(d.base.metallic == 0.0f);
            CHECK(d.base.roughness == 0.0f);
            CHECK_FALSE(d.base.doubleSided);
            CHECK_FALSE(d.base.unlit);
            CHECK(d.base.alphaMode == MaterialAlphaMode::Opaque);
            CHECK(d.transmission.value_or(TransmissionBlock{}).factor == 1.0f);
            CHECK(d.specular.has_value());
            CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.5f);
            REQUIRE(d.volume.has_value());
            CHECK(d.volume.value_or(VolumeBlock{}).thickness == 5.0f);
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{1.0f, 1.0f, 1.0f});
            CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == DESCRIPTION_INFINITY);
            CHECK(d.volume.value_or(VolumeBlock{}).dispersion == (form.zero ? 0.0f : slab.dispersion));
            CHECK(near(d.volume.value_or(VolumeBlock{}).thickness * minimum, 0.5f)); // the world hint: 5 x min(1.0, 1.2, 0.1) = 0.5 m
            CHECK(featureActive(d, MaterialFeature::Volume));
            CHECK(volumeBoundaryOf(d)); // 27's predicate fires: the slabs are volume boundaries
            const GPUMaterial& g = w.scene.materials()[index];
            CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
            CHECK((g.flags & MATERIAL_FLAG_BLEND) == 0u);
        }
        // Only slab 0's instance slot carries INSTANCE_FLAG_MIRRORED, and only with /mirror=1 (the cells never do).
        const EntityID first = instanceAt(w, kDispersionSlabs[0].position);
        const auto& instances = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const EntityID e = instances.entities()[i];
            const bool flagged = (w.store.instances()[w.store.slotOf(e)].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            CHECK(flagged == (form.mirror && e == first));
        }
    }
    // Control: ras-volume-slab's slabs carry no dispersion (existing rigs build byte-identical scenes).
    World w;
    TransparencyValidation plain("ras-volume-slab");
    plain.setup(w.ecs, w.scene, w.textures);
    for (const char* name : {"ras-slab-0", "ras-slab-1"}) {
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, name)];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).dispersion == 0.0f);
    }
}

TEST_CASE("F16 29a1 R3: the budget glass's /dispersion=1 and the liquid's /dispersion=20") {
    {
        World w;
        TransparencyValidation bench("ras-budget-pane/thickness=0.05/dispersion=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == 0.05f);
        CHECK(d.volume.value_or(VolumeBlock{}).dispersion == 1.0f);
        CHECK(featureActive(d, MaterialFeature::Volume));
    }
    // Controls: the plain budget variants carry no dispersion (the thick glass 0, the thin glass no volume block, the liquid glass 0).
    {
        World w;
        TransparencyValidation bench("ras-budget-pane/thickness=0.05");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == 0.05f);
        CHECK(d.volume.value_or(VolumeBlock{}).dispersion == 0.0f);
    }
    {
        World w;
        TransparencyValidation bench("ras-budget-pane");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        CHECK_FALSE(d.volume.has_value());
    }
    {
        World w;
        TransparencyValidation bench("ras-budget-pane/liquid=1");
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, "ras-budget-glass")];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).dispersion == 0.0f);
    }
    // The liquid: the water carries 20 with the field and 0 without; ras-liquid-water for /dispersion=20, ras-liquid-water-0 for /hint=0.
    struct Water {
        const char* scenario;
        const char* material;
        float thickness, dispersion;
    };
    for (const Water& water : {Water{"ras-liquid-flat-bed/dispersion=20", "ras-liquid-water", 0.05f, 20.0f},
                               Water{"ras-liquid-flat-bed/hint=0/dispersion=20", "ras-liquid-water-0", 0.0f, 20.0f},
                               Water{"ras-liquid-flat-bed/dispersion=20/hint=0", "ras-liquid-water-0", 0.0f, 20.0f},
                               Water{"ras-liquid-flat-bed", "ras-liquid-water", 0.05f, 0.0f},
                               Water{"ras-liquid-flat-bed/hint=0", "ras-liquid-water-0", 0.0f, 0.0f}}) {
        CAPTURE(water.scenario);
        World w;
        TransparencyValidation bench(water.scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        const MaterialDescription& d = w.scene.materialDescriptions()[libraryIndex(w.scene, water.material)];
        REQUIRE(d.volume.has_value());
        CHECK(d.volume.value_or(VolumeBlock{}).dispersion == water.dispersion);
        CHECK(d.volume.value_or(VolumeBlock{}).thickness == water.thickness);
        CHECK(d.volume.value_or(VolumeBlock{}).thicknessSource == ThicknessSource::SceneDepth); // the scene depth source is kept
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationColor == std::array<float, 3>{0.25f, 0.6f, 0.8f});
        CHECK(d.volume.value_or(VolumeBlock{}).attenuationDistance == 1.0f);
        CHECK(d.specular.value_or(SpecularBlock{}).ior == 1.33f);
        CHECK(sceneDepthThickness(d));
        // The other water material of the rig does not exist: one water per form.
        CHECK_FALSE(w.scene.findMaterial(std::string(water.material) == "ras-liquid-water" ? "ras-liquid-water-0" : "ras-liquid-water").has_value());
    }
    // The argument sets of the dispersion keys (tools/f16_keys/29.py), through the launcher's parser.
    auto parse = [](const std::vector<std::string>& args, std::string& error) {
        LaunchOptions o;
        return parseArgs(args, o, error);
    };
    std::string error;
    CAPTURE(error);
    for (const char* scenario : {"ras-dispersion", "ras-dispersion/dispersion=0", "ras-dispersion/mirror=1", "ras-budget-pane/thickness=0.05/dispersion=1"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(rasBase(scenario), error));
    }
    for (const char* scenario : {"ras-liquid-flat-bed/dispersion=20", "ras-liquid-flat-bed/hint=0/dispersion=20"}) {
        CAPTURE(scenario);
        error.clear();
        CHECK(parse(liquidBase(scenario), error));
    }
    {
        // ras-dispersion@rt (key 3): 27.py's RT_EXTRA replaces --rt off, --shadows off, --lighting legacy and --reflections off.
        std::vector<std::string> args = rasBase("ras-dispersion");
        rasSet(args, "--rt", "on");
        rasSet(args, "--shadows", "rt");
        rasSet(args, "--lighting", "restir");
        rasSet(args, "--reflections", "rt");
        error.clear();
        CHECK(parse(args, error));
        // Control: the same with --rt off kept is refused.
        rasSet(args, "--rt", "off");
        error.clear();
        CHECK_FALSE(parse(args, error));
    }
    {
        // ras-dispersion@rt-transport (key 11) and its support capture (key 10): RT_TRANSPORT_EXTRA of tools/f16_keys/29.py on the rig's base.
        std::vector<std::string> args = rasBase("ras-dispersion/dispersion=0");
        rasSet(args, "--transmission", "rt");
        rasSet(args, "--rt", "on");
        rasSet(args, "--reflections", "rt");
        rasSet(args, "--frames", "128");
        rasSet(args, "--capture-linear", "/tmp/f16-29a1/engine.pfm");
        rasSet(args, "--capture-linear-frame", "127");
        rasSet(args, "--capture-linear-accumulate", "112");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
        // Controls: --transmission rt without --rt on, and an accumulation longer than the frames up to the capture frame, are refused.
        std::vector<std::string> noRt = args;
        rasSet(noRt, "--rt", "off");
        rasSet(noRt, "--reflections", "off"); // so that the transmission rule, not the RT reflections rule, is the one that refuses
        error.clear();
        CHECK_FALSE(parse(noRt, error));
        CHECK(error.find("--transmission rt requires --rt on") != std::string::npos);
        std::vector<std::string> tooLong = args;
        rasSet(tooLong, "--capture-linear-accumulate", "129");
        error.clear();
        CHECK_FALSE(parse(tooLong, error));
    }
    {
        // ras-dispersion@probes (key 13) and its support capture (key 12): PROBES_EXTRA of tools/f16_keys/29.py.
        std::vector<std::string> args = rasBase("ras-dispersion/dispersion=0");
        rasSet(args, "--transmission", "probes");
        rasSet(args, "--rt", "off");
        rasSet(args, "--reflections", "probes");
        rasSet(args, "--lighting-denoise", "off");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
        // Control: probes is refused with --rt on.
        rasSet(args, "--rt", "on");
        error.clear();
        CHECK_FALSE(parse(args, error));
    }
    {
        // ras-budget-pane/thickness=0.05/dispersion=1@load-raster: the cost variant at 1920x1080 (25b's R11 base, --transmission raster).
        std::vector<std::string> args = rasBase("ras-budget-pane/thickness=0.05/dispersion=1");
        rasSet(args, "--resolution", "1920x1080");
        error.clear();
        CHECK(parse(args, error));
        CAPTURE(error);
    }
}

TEST_CASE("rf.75b.spec_table") {
    using T = TransparencyValidation;
    using S = TransparencyScenarioSpec;
    struct Row {
        std::string_view name;
        bool (*holds)(const S&);
    };
    const Row rows[] = {
        {"oit-planes-6", [](const S& s) { return s.base == "oit-planes-6" && s.planes == 6 && s.quads == 0 && !s.occluder && s.planeHalfExtent == 20.0f && s.pointLights.empty(); }},
        {"oit-occluded", [](const S& s) { return s.planes == 4 && s.occluder; }},
        {"oit-quads/order=sorted", [](const S& s) { return s.quads == T::QuadCount && s.quadOrder == S::QuadOrder::Sorted; }},
        {"oit-quads/n=64", [](const S& s) { return s.quads == 64 && s.latticeQuads; }},
        {"oit-absorbers/order=front", [](const S& s) { return s.quads == T::QuadCount / 2 && s.absorbers && s.quadOrder == S::QuadOrder::Front; }},
        {"oit-planes-2/light=1/bg=1", [](const S& s) { return s.light && s.bg && s.planeHalfExtent == 2.0f && s.pointLights.size() == 1; }},
        {"pyr-checker", [](const S& s) { return s.base == "pyr-checker" && s.pyramidChecker; }},
        {"pane-room/bg=1", [](const S& s) { return s.base == "pane-room" && s.paneRoom && s.bg && !s.clipOrbit; }},
        {"clip-blend-orbit", [](const S& s) { return s.base == "clip-blend-orbit" && s.paneRoom && s.clipOrbit && !s.clipGlass; }},
        {"clip-glass-orbit", [](const S& s) { return s.base == "clip-glass-orbit" && s.paneRoom && s.clipOrbit && s.clipGlass; }},
        {"fog-pane-400/opaque=1", [](const S& s) { return s.base == "fog-pane-400" && s.fog == "fog-pane-400" && s.fogOpaque; }},
        {"route-glass/mirror=1", [](const S& s) { return s.route == "route-glass" && s.mirror && s.environment == T::RouteEnvironment && s.toggleTarget.empty(); }},
        {"route-toggle/routed=1/blend=1/thin=1", [](const S& s) { return s.routeRouted && s.routeBlend && s.routeThin && s.toggleTarget == T::RouteToggleTarget; }},
        {"route-toggle/strip=1", [](const S& s) { return s.routeStrip; }},
        {"route-toggle/solo=1", [](const S& s) { return s.routeSolo; }},
        {"route-toggle/declared=1/late=1", [](const S& s) { return s.routeLate && s.routeLateDeclared; }},
        {"route-toggle/hold=nb-glass", [](const S& s) { return s.routeHold == "nb-glass"; }},
        {"lit-grid-half/bg=1", [](const S& s) { return s.lit == S::Lit::Grid && s.litBlend && s.litAlpha == 0.5f && s.bg; }},
        {"lit-grid-opaque", [](const S& s) { return s.lit == S::Lit::Grid && !s.litBlend; }},
        {"lit-limit-12", [](const S& s) { return s.lit == S::Lit::Limit && s.litBlend && s.litLights == 12; }},
        {"lit-limit-8ref", [](const S& s) { return s.litLights == 8; }},
        {"lit-limit-7ref", [](const S& s) { return s.litLights == 7; }},
        {"lit-features-opaque", [](const S& s) { return s.lit == S::Lit::Grid && !s.litBlend && s.litMaterials == S::LitMaterials::Features; }},
        {"lit-textured-alpha1/tt-twin=1", [](const S& s) { return s.litBlend && s.litMaterials == S::LitMaterials::Textured && s.litTtTwin; }},
        {"lit-textured-alpha1/tt-plain=1", [](const S& s) { return s.litTtPlain; }},
        {"lit-textured-alpha1/xf-candidate=1", [](const S& s) { return s.litXfCandidate; }},
        {"lit-textured-alpha1/xf-twin=1", [](const S& s) { return s.litXfTwin; }},
        {"lit-shadow-half", [](const S& s) { return s.lit == S::Lit::Shadow && s.litBlend && s.litAlpha == 0.5f; }},
        {"lit-shadow-opaque", [](const S& s) { return s.lit == S::Lit::Shadow && !s.litBlend; }},
        {"gi-room-half/bg=1", [](const S& s) { return s.lit == S::Lit::GiRoom && s.litBlend && s.litAlpha == 0.5f && s.bg; }},
        {"gi-room-opaque", [](const S& s) { return s.lit == S::Lit::GiRoom && !s.litBlend; }},
        {"ras-thin-smooth/untinted=1/grazing=1/mirror=1", [](const S& s) { return s.raster == "ras-thin-smooth" && s.untinted && s.grazing && s.mirror && s.environment == T::RasterEnvironment; }},
        {"ras-thin-overlap/back=1", [](const S& s) { return s.raster == "ras-thin-overlap" && s.rasterBack; }},
        {"ras-budget-pane/dispersion=1/thickness=0.05", [](const S& s) { return s.budgetThickness == T::RasterBudgetThickness && s.budgetDispersion == T::BudgetDispersion; }},
        {"ras-budget-pane/liquid=1", [](const S& s) { return s.budgetLiquid && s.budgetThickness == 0.0f && s.budgetDispersion == 0.0f; }},
        {"ras-budget-pane/bg=1", [](const S& s) { return s.bg; }},
        {"ras-volume-slab/mirror=1/double-sided=1", [](const S& s) { return s.rasterVolume == "ras-volume-slab" && s.mirror && s.volumeDoubleSided && s.environment == T::RasterEnvironment; }},
        {"ras-absorption/clear=1", [](const S& s) { return s.rasterVolume == "ras-absorption" && s.absorptionClear && s.environment == 0.0f; }},
        {"ras-foreground/emitter=soft", [](const S& s) { return s.rasterExit == "ras-foreground" && s.rasterEmitter && s.rasterEmitterSoft && s.environment == T::RasterEnvironment; }},
        {"ras-foreground/mirror=1", [](const S& s) { return s.mirror; }},
        {"ras-offscreen", [](const S& s) { return s.rasterExit == "ras-offscreen" && s.toggleTarget.empty(); }},
        {"ras-volume-toggle", [](const S& s) { return s.rasterExit == "ras-volume-toggle" && s.toggleTarget == T::RasterVolumeToggleTarget; }},
        {"ras-volume-toggle/state=blend", [](const S& s) { return s.toggleState == "blend" && s.toggleTarget.empty(); }},
        {"ras-liquid-flat-bed/hint=0/dispersion=20", [](const S& s) { return s.rasterLiquid == "ras-liquid-flat-bed" && s.liquidHintZero && s.liquidDispersion == T::LiquidDispersion; }},
        {"ras-liquid-flat-bed/mirror=1", [](const S& s) { return s.mirror && s.liquidDispersion == 0.0f && s.environment == T::RasterEnvironment; }},
        {"ras-dispersion/mirror=1", [](const S& s) { return s.rasterVolume == "ras-dispersion" && s.mirror && s.dispersion0 == T::Dispersion0 && s.dispersion1 == T::Dispersion1; }},
        {"ras-dispersion/dispersion=0", [](const S& s) { return s.dispersion0 == 0.0f && s.dispersion1 == 0.0f && s.environment == T::RasterEnvironment; }},
        {"oit-partial-render", [](const S& s) { return s.partialRender && s.partialBursts == T::BurstCount && s.partialFar && s.partialNear && !s.partialParticles; }},
        {"oit-partial-render/over=1/particles=1", [](const S& s) { return s.partialBursts == T::BurstCount + 1 && s.partialParticles; }},
        {"oit-partial-render/no-far=1", [](const S& s) { return s.partialBursts == T::BurstCount && !s.partialFar && s.partialNear; }},
        {"oit-partial-render/bursts=0", [](const S& s) { return s.partialBursts == 0 && s.partialFar; }},
        {"oit-partial-render/bg=1", [](const S& s) { return s.partialBursts == 0 && !s.partialFar && !s.partialNear; }},
        {"cost-quad64/env=0", [](const S& s) { return s.cost == "cost-quad64" && s.environment == 0.0f; }},
        {"cost-glass-pane/volume=1", [](const S& s) { return s.costVolume && s.environment == T::CostEnvironment; }},
        {"cost-particles/n=1048576", [](const S& s) { return s.costBigPool; }},
        {"activation-toggle/grow=1", [](const S& s) { return s.activation == "activation-toggle" && s.activationGrow && s.toggleTarget == T::ActivationToggleTarget; }},
        {"activation-toggle/declared=1", [](const S& s) { return s.declared; }},
        {"activation-toggle/state=absent", [](const S& s) { return s.state == "absent" && s.toggleTarget.empty(); }},
        {"tiny-quad/bg=1", [](const S& s) { return s.activation == "tiny-quad" && s.bg && s.toggleTarget.empty(); }},
        {"cull-classes/toggle=1", [](const S& s) { return s.cull == S::Cull::Classes && s.cullToggle && !s.cullQ5Single; }},
        {"cull-classes/q5-single=1", [](const S& s) { return s.cullQ5Single; }},
        {"cull-lit-alpha1/normal-tex=1", [](const S& s) { return s.cull == S::Cull::Lit && s.cullLitBlend && s.cullNormalTex; }},
        {"cull-lit-opaque", [](const S& s) { return s.cull == S::Cull::Lit && !s.cullLitBlend; }},
        {"cull-mixed-overflow/bg=1", [](const S& s) { return s.cull == S::Cull::Mixed && s.bg; }},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        REQUIRE(T::validScenario(row.name));
        const S s = T::spec(row.name);
        CHECK(s.name == row.name);
        CHECK(row.holds(s));
    }
}

TEST_CASE("rf.75b.refused_fields") {
    for (const std::string_view name : {
        "route-toggle/late=1/blend=1", "route-toggle/late=1/thin=1", "route-toggle/declared=1",
        "route-toggle/strip=1/thin=1", "route-toggle/solo=1/routed=1", "route-toggle/solo=1/strip=1",
        "route-toggle/hold=trans/blend=1", "route-toggle/hold=trans/hold=own", "route-toggle/solo=1/late=1",
        "route-toggle/hold=trans/late=1", "route-toggle/hold=trans/strip=1", "route-toggle/hold=x",
        "route-toggle/mirror=1", "route-mixed/mirror=1", "route-glass/blend=1", "route-glass/mirror=1/mirror=1",
        "ras-budget-pane/mirror=1/bg=1", "ras-thin-overlap/back=1/mirror=1", "ras-budget-pane/thickness=0.05/bg=1",
        "ras-budget-pane/liquid=1/bg=1", "ras-budget-pane/liquid=1/thickness=0.05", "ras-budget-pane/dispersion=1",
        "ras-thin-rough/untinted=1", "ras-absorption/mirror=1", "ras-volume-slab/clear=1", "ras-foreground/state=blend",
        "ras-offscreen/mirror=1", "ras-liquid-flat-bed/mirror=1/hint=0", "ras-dispersion/dispersion=0/dispersion=0",
        "oit-partial-render/bursts=0/over=1",
        "cost-quad64/volume=1", "cost-glass-pane/volume=1/bg=1", "cost-particles/bg=1/n=1048576",
        "activation-toggle/bg=1", "activation-toggle/state=x", "tiny-quad/declared=1",
        "cull-lit-opaque/bg=1", "cull-mixed-overflow/toggle=1",
        "oit-quads/n=0", "oit-quads/n=01", "oit-quads/n=99999", "oit-quads/n=64/order=sorted", "oit-planes-4/n=64",
        "pyr-checker/bg=1", "clip-glass-orbit/bg=1", "fog-pane/opaque=1", "lit-limit-12/bg=1"}) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
        CHECK_THROWS_AS((void)TransparencyValidation::spec(name), std::invalid_argument);
    }
}

TEST_CASE("rf.75b.parsed_once") {
    CHECK_NOTHROW(TransparencyValidation("ras-volume-toggle", {}, 60));
    CHECK_THROWS_AS(TransparencyValidation("ras-volume-toggle/state=blend", {}, 60), std::invalid_argument);
    const TransparencyValidation bench("ras-volume-toggle/state=blend");
    CHECK(bench.scenario() == "ras-volume-toggle/state=blend");
}
