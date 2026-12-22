// F16 ticket 39 (engine side): textured decals with analytic gradients.  Portable doctests (no GPU): the gradient maths of decal_math.h, the
// textured blend and the one row loop of decal_apply.h, the rigs and procedural textures of the decal bench, the descriptor of the
// quad-derivative control, the launcher, and the source scans of the decal module.  Every literal is typed from the ticket or the brief
// (.scratch/f16/briefs/39.md), never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// --- cameras (the engine's: Camera(radians(60), aspect, 0.05, 1000), aimed as Engine::aimCamera) ------------------------------------

void aim(Camera& camera, glm::vec3 position, glm::vec3 dir) {
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
}

glm::dmat4 viewProjectionOf(const Camera& camera) { return glm::dmat4(camera.getProjection() * camera.getView()); }

std::array<float, 16> floatsOf(const glm::mat4& m) {
    std::array<float, 16> out{};
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) out[c * 4 + r] = m[static_cast<int>(c)][static_cast<int>(r)];
    return out;
}

// The frame block of the writer (decalFrameBlock) for a 1280 x 720 render area and the camera's matrix (the floats of
// getProjection() * getView(), jitter included when set).
GPUDecalFrame frameOfMatrix(const glm::mat4& viewProjection) {
    DecalFrameInputs in;
    in.width = 1280;
    in.height = 720;
    in.viewProjection = floatsOf(viewProjection);
    return decalFrameBlock(in);
}

GPUDecalFrame frameOf(const Camera& camera) { return frameOfMatrix(camera.getProjection() * camera.getView()); }

DecalVec3 vecOf(const float (&a)[3]) { return {a[0], a[1], a[2]}; }
DecalVec3 vecOf(glm::vec3 v) { return {v.x, v.y, v.z}; }
glm::dvec3 dv(DecalVec3 v) { return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)}; }

// The stage camera of the decal family: (0, 2.5, 4) towards (0, 0.5, 0).
void aimStage(Camera& camera) {
    aim(camera, {0.0f, 2.5f, 4.0f}, glm::normalize(glm::vec3(0.0f, 0.5f, 0.0f) - glm::vec3(0.0f, 2.5f, 4.0f)));
}

// --- T1 / T3 samples: a plane through P seen by a pixel, in the domain of review R19 -------------------------------------------------

struct PlaneSample {
    DecalVec3 p{}, eye{}, ng{}, ray00{}, rayDx{}, rayDy{}, forward{};
    glm::dvec3 n{0.0};
    u32        x = 0, y = 0;
};

glm::dvec3 rayAt(const PlaneSample& s, double x, double y) { return dv(s.ray00) + x * dv(s.rayDx) + y * dv(s.rayDy); }

// `cameras` cameras x `perCamera` samples: position in [-5, 5]^3, yaw in [-180, 180], pitch in [-60, 60] degrees; pixel x in [0, 1279],
// y in [0, 719]; depth t in [0.5, 50]; a unit normal with |n . D / |D|| >= 0.1 (at most 64 draws, then the sample is skipped); ng = n k sign,
// k = 10^U(-4, 2).
std::vector<PlaneSample> planeSamples(u32 seed, u32 cameras, u32 perCamera) {
    std::mt19937 rng = seededRng(seed);
    std::uniform_real_distribution<float> position(-5.0f, 5.0f), yaw(-180.0f, 180.0f), pitch(-60.0f, 60.0f), depth(0.5f, 50.0f), exponent(-4.0f, 2.0f),
        unit(0.0f, 1.0f);
    std::uniform_int_distribution<u32> pixelX(0, 1279), pixelY(0, 719);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<PlaneSample> out;
    out.reserve(static_cast<size_t>(cameras) * perCamera);
    for (u32 c = 0; c < cameras; ++c) {
        Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
        const float yawRad = glm::radians(yaw(rng)), pitchRad = glm::radians(pitch(rng));
        const glm::vec3 eye{position(rng), position(rng), position(rng)};
        aim(camera, eye, {std::cos(pitchRad) * std::cos(yawRad), std::sin(pitchRad), std::cos(pitchRad) * std::sin(yawRad)});
        const GPUDecalFrame frame = frameOf(camera);
        for (u32 i = 0; i < perCamera; ++i) {
            PlaneSample s;
            s.ray00 = vecOf(frame.ray00);
            s.rayDx = vecOf(frame.rayDx);
            s.rayDy = vecOf(frame.rayDy);
            s.eye = vecOf(eye);
            s.forward = vecOf(camera.getFront());
            s.x = pixelX(rng);
            s.y = pixelY(rng);
            const double t = static_cast<double>(depth(rng));
            const glm::dvec3 point = dv(s.eye) + t * rayAt(s, static_cast<double>(s.x), static_cast<double>(s.y));
            s.p = {static_cast<float>(point.x), static_cast<float>(point.y), static_cast<float>(point.z)};
            const glm::dvec3 view = glm::normalize(point - dv(s.eye));
            bool found = false;
            for (u32 draw = 0; draw < 64 && !found; ++draw) {
                const glm::dvec3 v{gauss(rng), gauss(rng), gauss(rng)};
                const glm::dvec3 n = v / glm::length(v);
                if (std::abs(glm::dot(n, view)) >= 0.1) {
                    s.n = n;
                    found = true;
                }
            }
            const float k = std::pow(10.0f, exponent(rng));
            const float sign = unit(rng) < 0.5f ? -1.0f : 1.0f;
            s.ng = {static_cast<float>(s.n.x) * k * sign, static_cast<float>(s.n.y) * k * sign, static_cast<float>(s.n.z) * k * sign};
            if (found) out.push_back(s);
        }
    }
    return out;
}

DecalPositionGradients gradientsOf(const PlaneSample& s, DecalVec3 ng) {
    return decalPositionGradients(s.p, ng, s.x, s.y, s.eye, s.ray00, s.rayDx, s.rayDy);
}

struct RefGradients {
    glm::dvec3 dx{0.0}, dy{0.0};
};

// The reference (double): the plane through P with the unit normal n, the rays of the same float basis at (x +- 0.5, y) and (x, y +- 0.5),
// central differences of the hits.
RefGradients tiltedReference(const PlaneSample& s) {
    const glm::dvec3 eye = dv(s.eye);
    const double     num = glm::dot(s.n, dv(s.p) - eye);
    const auto hit = [&](double x, double y) {
        const glm::dvec3 r = rayAt(s, x, y);
        return eye + r * (num / glm::dot(s.n, r));
    };
    const double fx = static_cast<double>(s.x), fy = static_cast<double>(s.y);
    RefGradients ref;
    ref.dx = hit(fx + 0.5, fy) - hit(fx - 0.5, fy);
    ref.dy = hit(fx, fy + 0.5) - hit(fx, fy - 0.5);
    return ref;
}

double relativeGap(glm::dvec3 a, glm::dvec3 b) { return glm::length(a - b) / glm::length(b); }

double worstError(const DecalPositionGradients& g, const RefGradients& ref) {
    return std::max(relativeGap(dv(g.dPdx), ref.dx), relativeGap(dv(g.dPdy), ref.dy));
}

// --- the textured blend and the loop ---------------------------------------------------------------------------------------------

DecalSurface typedSurface() {
    DecalSurface s{};
    s.r = 0.5f;
    s.g = 0.5f;
    s.b = 0.5f;
    s.roughness = 0.75f;
    s.metallic = 0.0f;
    s.occlusion = 1.0f;
    return s;
}

// The typed row of T5 / T6: baseColor (1, 1, 1, 1), roughness = metallic = occlusion = 1, opacity 1, a box of size (2, 2, 2) at the origin.
GPUDecal typedRow(u32 flags, u32 baseTex, u32 ormTex) {
    GPUDecal d{};
    d.worldToDecal[0] = 0.5f;
    d.worldToDecal[5] = 0.5f;
    d.worldToDecal[10] = 0.5f;
    for (float& c : d.baseColor) c = 1.0f;
    d.opacity = 1.0f;
    d.roughness = 1.0f;
    d.metallic = 1.0f;
    d.occlusion = 1.0f;
    d.flags = flags;
    d.baseColorTex = baseTex;
    d.ormTex = ormTex;
    d.normalTex = INVALID_TEXTURE_INDEX;
    d.emissiveTex = INVALID_TEXTURE_INDEX;
    d.instanceSlot = 0xFFFFFFFFu;
    return d;
}

bool sameSurfaceBits(const DecalSurface& a, const DecalSurface& b) {
    return std::bit_cast<u32>(a.r) == std::bit_cast<u32>(b.r) && std::bit_cast<u32>(a.g) == std::bit_cast<u32>(b.g) &&
           std::bit_cast<u32>(a.b) == std::bit_cast<u32>(b.b) && std::bit_cast<u32>(a.roughness) == std::bit_cast<u32>(b.roughness) &&
           std::bit_cast<u32>(a.metallic) == std::bit_cast<u32>(b.metallic) && std::bit_cast<u32>(a.occlusion) == std::bit_cast<u32>(b.occlusion);
}

bool sameResultBits(const DecalApplyResult& a, const DecalApplyResult& b) {
    return sameSurfaceBits(a.surface, b.surface) && a.applied == b.applied && a.key == b.key;
}

// 38b1's decalApplyConstant (src/renderer/decal_apply.h at the base of ticket 39), VERBATIM with the C++ spellings of the header's macros.
DecalApplyResult baseLoop(const GPUDecal* rows, u32 count, DecalMaskPair mask, DecalVec3 worldPos, DecalSurface s, bool keyed) {
    PHOSPHOR_FP_STRICT
    DecalApplyResult out;
    out.surface = s;
    out.applied = 0u;
    out.key = 0u;
    const u32 n = count < DECAL_MAX ? count : DECAL_MAX;
    for (u32 word = 0u; word < DECAL_MASK_WORDS; ++word) {
        u32 bits = word == 0u ? mask.lo : mask.hi;
        for (u32 step = 0u; step < 32u && bits != 0u; ++step) {
            const u32 i = word * 32u + static_cast<u32>(std::countr_zero(bits));
            bits &= bits - 1u;
            if (i >= n) return out;
            const GPUDecal& row = rows[i];
            if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue;
            if (!decalInside(decalLocal(row, worldPos))) continue;
            out.surface = decalBlendRow(row, out.surface);
            ++out.applied;
            if (keyed && row.opacity * row.baseColor[3] > 0.0f) out.key = decalKeyCombine(out.key, decalRowKey(row, i));
        }
    }
    return out;
}

// A test-local fetch that records its calls and returns a typed texel per index: 7 = base (0.75, 0.25, 1, baseAlpha), 9 = ORM (0.5, 0.625, 1, 1).
struct RecordedCall {
    u32     index;
    DecalUv uv, dx, dy;
};
struct RecordingFetch {
    std::vector<RecordedCall>* calls;
    float                      baseAlpha;
    DecalTexel sample(u32 index, DecalUv uv, DecalUv dx, DecalUv dy) const {
        calls->push_back({index, uv, dx, dy});
        if (index == 7u) return {0.75f, 0.25f, 1.0f, baseAlpha};
        return {0.5f, 0.625f, 1.0f, 1.0f};
    }
};

// A fetch that returns a non-white texel and counts its calls.
struct CountingFetch {
    std::size_t* calls;
    DecalTexel sample(u32, DecalUv, DecalUv, DecalUv) const {
        ++*calls;
        return {0.25f, 0.5f, 0.75f, 0.5f};
    }
};

GPUDecal randomRow(std::mt19937& rng, bool anyIndex) {
    std::uniform_real_distribution<float> unit(0.0f, 1.0f), scale(0.2f, 1.5f), shift(-0.5f, 0.5f);
    std::uniform_int_distribution<u32> flags(0, 63), any(0u, 0xFFFFFFFFu), pick(0, 2);
    GPUDecal d{};
    d.worldToDecal[0] = scale(rng) * (unit(rng) < 0.5f ? -1.0f : 1.0f);
    d.worldToDecal[3] = shift(rng);
    d.worldToDecal[5] = scale(rng);
    d.worldToDecal[7] = shift(rng);
    d.worldToDecal[10] = scale(rng);
    d.worldToDecal[11] = shift(rng);
    for (float& c : d.baseColor) c = unit(rng);
    d.opacity = unit(rng);
    d.roughness = unit(rng);
    d.metallic = unit(rng);
    d.occlusion = unit(rng);
    d.flags = flags(rng);
    d.baseColorTex = INVALID_TEXTURE_INDEX;
    d.ormTex = INVALID_TEXTURE_INDEX;
    d.normalTex = INVALID_TEXTURE_INDEX; // F16 ticket 40: no row of the random cases has a texture
    d.emissiveTex = INVALID_TEXTURE_INDEX;
    if (anyIndex) {
        const u32 a = pick(rng), b = pick(rng);
        d.baseColorTex = a == 0u ? 0u : (a == 1u ? INVALID_TEXTURE_INDEX : any(rng));
        d.ormTex = b == 0u ? 0u : (b == 1u ? INVALID_TEXTURE_INDEX : any(rng));
    }
    return d;
}

// A bench set up on a CPU scene, its decal table extracted as the engine does (the helper of tests/test_decal_overflow.cpp).
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name, 0) {
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
};

std::vector<GPUInstance> validInstances(const SceneStore& store) {
    std::vector<GPUInstance> out;
    for (const GPUInstance& i : store.instances())
        if ((i.flags & INSTANCE_FLAG_VALID) != 0u) out.push_back(i);
    return out;
}

} // namespace

// ---- T1 (red): the gradients against finite differences ----------------------------------------------------------------------------

TEST_CASE("F16 39 T1: decalPositionGradients against central differences of the exact ray-plane hits, and the plane-term control") {
    const std::vector<PlaneSample> samples = planeSamples(39, 100, 100);
    CHECK(samples.size() == 10000u);
    double worst = 0.0, worstControl = 0.0;
    u32    grazing = 0;
    for (const PlaneSample& s : samples) {
        const RefGradients ref = tiltedReference(s);
        const DecalPositionGradients g = gradientsOf(s, s.ng);
        worst = std::max(worst, worstError(g, ref));
        grazing += g.grazing;
        // Control (through the code under test): the camera's forward axis as the normal; rayDx and rayDy are orthogonal to it, so the plane
        // term vanishes and the gradient is that of the wrong plane.
        worstControl = std::max(worstControl, worstError(gradientsOf(s, s.forward), ref));
    }
    CHECK(worst <= 1.0e-3);
    CHECK(grazing == 0u);
    CHECK(worstControl > 1.0e-3);
}

// ---- T2: the pixel-centre convention through the writer ------------------------------------------------------------------------------

TEST_CASE("F16 39 T2: the ray basis of decalFrameBlock passes through the pixel centre (17, 9); a corner basis does not") {
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aim(camera, {1.0f, 2.0f, 3.0f}, glm::normalize(glm::vec3(0.3f, -0.2f, -1.0f)));
    const glm::mat4 vp = camera.getProjection() * camera.getView();
    const glm::dvec3 eye(camera.getPosition());
    const double xNdc = 2.0 * 17.5 / 1280.0 - 1.0, yNdc = 1.0 - 2.0 * 9.5 / 720.0;
    const glm::dvec4 h = glm::inverse(glm::dmat4(vp)) * glm::dvec4(xNdc, yNdc, 0.25, 1.0);
    const glm::dvec3 q = glm::dvec3(h.x, h.y, h.z) / h.w;
    // |normalize(Q - eye) x normalize(r)| for the ray 17 rayDx + 9 rayDy + ray00 of a frame block.
    const auto miss = [&](const GPUDecalFrame& block) {
        const glm::dvec3 r = dv(vecOf(block.ray00)) + 17.0 * dv(vecOf(block.rayDx)) + 9.0 * dv(vecOf(block.rayDy));
        return glm::length(glm::cross(glm::normalize(q - eye), glm::normalize(r)));
    };
    CHECK(miss(frameOfMatrix(vp)) <= 1.0e-6);
    // Control: an NDC translation by (+1/W, -1/H) pre-multiplied makes the rays point at the pixel CORNERS (x, y) instead of the centres.
    const glm::mat4 shifted = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f / 1280.0f, -1.0f / 720.0f, 0.0f)) * vp;
    CHECK(miss(frameOfMatrix(shifted)) > 1.0e-6);
}

// ---- T3 (red): the normal -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 39 T3: the facing unit normal, the scale and sign invariance of the gradients, the typed normals") {
    const std::vector<PlaneSample> samples = planeSamples(393, 10, 100);
    REQUIRE(samples.size() == 1000u);
    double worstUnit = 0.0, worstScale = 0.0;
    u32    facingViolations = 0;
    for (const PlaneSample& s : samples) {
        const DecalPositionGradients g = gradientsOf(s, s.ng);
        worstUnit = std::max(worstUnit, std::abs(1.0 - glm::length(dv(g.normal))));
        if (glm::dot(dv(g.normal), dv(s.p) - dv(s.eye)) > 0.0) ++facingViolations;
        for (const float scale : {-1.0f, 1.0e-4f, 1.0e4f}) {
            const DecalVec3 scaled{s.ng.x * scale, s.ng.y * scale, s.ng.z * scale};
            const DecalPositionGradients other = gradientsOf(s, scaled);
            worstScale = std::max({worstScale, relativeGap(dv(other.dPdx), dv(g.dPdx)), relativeGap(dv(other.dPdy), dv(g.dPdy))});
        }
    }
    CHECK(worstUnit <= 1.0e-6);
    CHECK(facingViolations == 0u);
    CHECK(worstScale <= 1.0e-5);

    // Typed: P = (0, 0, 0), eye = (0, 2.5, 4); the raster form (away from the eye) and the facing form both give (0, 1, 0).
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aimStage(camera);
    const GPUDecalFrame frame = frameOf(camera);
    const DecalVec3 origin{0.0f, 0.0f, 0.0f}, eye{0.0f, 2.5f, 4.0f};
    for (const DecalVec3 ng : {DecalVec3{0.0f, -3.0f, 0.0f}, DecalVec3{0.0f, 0.25f, 0.0f}}) {
        CAPTURE(ng.y);
        const DecalPositionGradients g = decalPositionGradients(origin, ng, 0, 0, eye, vecOf(frame.ray00), vecOf(frame.rayDx), vecOf(frame.rayDy));
        CHECK(g.normal.x == 0.0f);
        CHECK(g.normal.y == 1.0f);
        CHECK(g.normal.z == 0.0f);
    }
}

// ---- T4 (red): grazing and the UV gradients -----------------------------------------------------------------------------------------

TEST_CASE("F16 39 T4: the grazing rule and decalUvGradients") {
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aimStage(camera);
    const GPUDecalFrame frame = frameOf(camera);
    const DecalVec3 ray00 = vecOf(frame.ray00), rayDx = vecOf(frame.rayDx), rayDy = vecOf(frame.rayDy);
    const DecalVec3 origin{0.0f, 0.0f, 0.0f}, eye{0.0f, 2.5f, 4.0f};
    const auto grazingAt = [&](DecalVec3 p, DecalVec3 ng) { return decalPositionGradients(p, ng, 0, 0, eye, ray00, rayDx, rayDy); };
    const auto isZero = [](const DecalPositionGradients& g) {
        return g.dPdx.x == 0.0f && g.dPdx.y == 0.0f && g.dPdx.z == 0.0f && g.dPdy.x == 0.0f && g.dPdy.y == 0.0f && g.dPdy.z == 0.0f;
    };
    const float quietNan = std::numeric_limits<float>::quiet_NaN();
    for (const DecalVec3 ng : {DecalVec3{1.0f, 0.0f, 0.0f}, DecalVec3{0.0f, 0.0f, 0.0f}, DecalVec3{quietNan, 0.0f, 0.0f}}) {
        const DecalPositionGradients g = grazingAt(origin, ng);
        CHECK(g.grazing == 1u);
        CHECK(isZero(g));
    }
    const DecalPositionGradients atEye = grazingAt(eye, DecalVec3{0.0f, 1.0f, 0.0f});
    CHECK(atEye.grazing == 1u);
    CHECK(isZero(atEye));

    // n = u sqrt(1 - c^2) + D^ c in double, u = (1, 0, 0) orthogonal to D = (0, -2.5, -4): the threshold is c = 1e-4.
    const glm::dvec3 dir = glm::normalize(glm::dvec3(0.0, -2.5, -4.0));
    for (const double c : {2.0e-4, 5.0e-5}) {
        CAPTURE(c);
        const glm::dvec3 n = glm::dvec3(1.0, 0.0, 0.0) * std::sqrt(1.0 - c * c) + dir * c;
        const DecalPositionGradients g = grazingAt(origin, DecalVec3{static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)});
        CHECK(g.grazing == (c > 1.0e-4 ? 0u : 1u));
    }

    // decalUvGradients of a grazing g is one box per pixel WITHOUT mipScale.
    const GPUDecal row = typedRow(DECAL_CHANNEL_BASE_COLOR, INVALID_TEXTURE_INDEX, INVALID_TEXTURE_INDEX);
    DecalPositionGradients none{};
    none.grazing = 1u;
    for (const float mipScale : {0.5f, 2.0f}) {
        const DecalUvGradients dg = decalUvGradients(row, none, mipScale);
        CHECK(dg.dx.u == 1.0f);
        CHECK(dg.dx.v == 0.0f);
        CHECK(dg.dy.u == 0.0f);
        CHECK(dg.dy.v == 1.0f);
    }

    // Typed rows (0.5, 0, 0, 0), (0, 0.25, 0, 0), (0, 0, 1, 0); power-of-two scalings of the same floats are exact.
    GPUDecal scaled{};
    scaled.worldToDecal[0] = 0.5f;
    scaled.worldToDecal[5] = 0.25f;
    scaled.worldToDecal[10] = 1.0f;
    DecalPositionGradients g{};
    g.dPdx = {0.1f, 0.2f, 0.3f};
    g.dPdy = {-0.4f, 0.8f, 0.0f};
    g.grazing = 0u;
    const DecalUvGradients dg = decalUvGradients(scaled, g, 2.0f);
    CHECK(dg.dx.u == 0.1f);
    CHECK(dg.dx.v == 0.1f);
    CHECK(dg.dy.u == -0.4f);
    CHECK(dg.dy.v == 0.4f);
}

TEST_CASE("F16 39 T4: the UV gradients of D1 of decal-textured at the pixel of its centre agree with central differences") {
    const Rig rig("decal-textured");
    REQUIRE(rig.table.rows.size() == 4u);
    const GPUDecal& row = rig.table.rows[1];
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    aimStage(camera);
    const GPUDecalFrame frame = frameOf(camera);
    const glm::dvec4 clip = viewProjectionOf(camera) * glm::dvec4(0.0, 0.0, 0.5, 1.0);
    const u32 px = static_cast<u32>(std::floor((clip.x / clip.w * 0.5 + 0.5) * 1280.0));
    const u32 py = static_cast<u32>(std::floor((0.5 - clip.y / clip.w * 0.5) * 720.0));
    PlaneSample s;
    s.ray00 = vecOf(frame.ray00);
    s.rayDx = vecOf(frame.rayDx);
    s.rayDy = vecOf(frame.rayDy);
    const glm::dvec3 eye(camera.getPosition());
    // The floor plane y = 0: the double hit of the ray of (x, y), and the decal uv of the hit.
    const auto hit = [&](double x, double y) {
        const glm::dvec3 r = rayAt(s, x, y);
        return eye + r * (-eye.y / r.y);
    };
    const auto uvOf = [&](glm::dvec3 p) {
        const auto local = [&](size_t r) {
            return static_cast<double>(row.worldToDecal[r * 4]) * p.x + static_cast<double>(row.worldToDecal[r * 4 + 1]) * p.y +
                   static_cast<double>(row.worldToDecal[r * 4 + 2]) * p.z + static_cast<double>(row.worldToDecal[r * 4 + 3]);
        };
        return glm::dvec2(local(0) + 0.5, local(1) + 0.5);
    };
    const double fx = static_cast<double>(px), fy = static_cast<double>(py);
    const glm::dvec2 refDx = uvOf(hit(fx + 0.5, fy)) - uvOf(hit(fx - 0.5, fy));
    const glm::dvec2 refDy = uvOf(hit(fx, fy + 0.5)) - uvOf(hit(fx, fy - 0.5));
    const glm::dvec3 centre = hit(fx, fy);
    const DecalVec3 p{static_cast<float>(centre.x), static_cast<float>(centre.y), static_cast<float>(centre.z)};
    const DecalPositionGradients g = decalFrameGradients(frame, p, DecalVec3{0.0f, 1.0f, 0.0f}, vecOf(camera.getPosition()), px, py);
    CHECK(g.grazing == 0u);
    const DecalUvGradients dg = decalUvGradients(row, g, 1.0f);
    CHECK(glm::length(glm::dvec2(static_cast<double>(dg.dx.u), static_cast<double>(dg.dx.v)) - refDx) / glm::length(refDx) <= 1.0e-3);
    CHECK(glm::length(glm::dvec2(static_cast<double>(dg.dy.u), static_cast<double>(dg.dy.v)) - refDy) / glm::length(refDy) <= 1.0e-3);
}

// ---- T5 (red): the textured blend ---------------------------------------------------------------------------------------------------

TEST_CASE("F16 39 T5: decalBlendRowTexel with white texels is decalBlendRow bit for bit; the typed textured result") {
    std::mt19937 rng = seededRng(395);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::uniform_int_distribution<u32> flags(0, 63);
    const DecalTexel white{1.0f, 1.0f, 1.0f, 1.0f};
    u32 differing = 0;
    for (u32 i = 0; i < 10000; ++i) {
        GPUDecal d{};
        for (float& c : d.baseColor) c = unit(rng);
        d.opacity = unit(rng);
        d.roughness = unit(rng);
        d.metallic = unit(rng);
        d.occlusion = unit(rng);
        d.flags = flags(rng);
        DecalSurface s{};
        s.r = unit(rng);
        s.g = unit(rng);
        s.b = unit(rng);
        s.roughness = unit(rng);
        s.metallic = unit(rng);
        s.occlusion = unit(rng);
        if (!sameSurfaceBits(decalBlendRowTexel(d, s, white, white), decalBlendRow(d, s))) ++differing;
    }
    CHECK(differing == 0u);

    const GPUDecal d = typedRow(DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION,
                                INVALID_TEXTURE_INDEX, INVALID_TEXTURE_INDEX);
    const DecalTexel base{0.75f, 0.25f, 1.0f, 0.5f}, orm{0.5f, 0.625f, 1.0f, 1.0f};
    const DecalSurface r = decalBlendRowTexel(d, typedSurface(), base, orm);
    CHECK(r.r == 0.625f);
    CHECK(r.g == 0.375f);
    CHECK(r.b == 0.75f);
    CHECK(r.roughness == 0.6875f);
    CHECK(r.metallic == 0.5f);
    CHECK(r.occlusion == 0.75f);
    CHECK(decalRowWeight(d, base) == 0.5f);
    // Alpha 0: the row changes nothing (the alpha-edge identity on the CPU).
    const DecalSurface untouched = decalBlendRowTexel(d, typedSurface(), DecalTexel{0.75f, 0.25f, 1.0f, 0.0f}, orm);
    CHECK(sameSurfaceBits(untouched, typedSurface()));
}

// ---- T6 (red): the loop ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 39 T6: decalApply fetches per row and channel, keys on the texel alpha, and decalApplyConstant is the base loop") {
    constexpr u32 kFour = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;
    const DecalMaskPair one{1u, 0u};
    const DecalVec3 point{0.5f, -0.25f, 0.0f};
    DecalPositionGradients g{};
    g.dPdx = {0.01f, 0.0f, 0.0f};
    g.dPdy = {0.0f, 0.02f, 0.0f};
    g.grazing = 0u;
    const auto run = [&](const GPUDecal& row, float baseAlpha, bool keyed, std::vector<RecordedCall>& calls) {
        const RecordingFetch fetch{&calls, baseAlpha};
        return decalApply(&row, 1u, one, point, typedSurface(), keyed, g, 0.5f, fetch);
    };
    {
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(typedRow(kFour, 7u, 9u), 0.5f, false, calls);
        REQUIRE(calls.size() == 2u);
        CHECK(calls[0].index == 7u);
        CHECK(calls[1].index == 9u);
        for (const RecordedCall& c : calls) {
            CHECK(std::abs(c.uv.u - 0.75f) < 1.0e-7f);
            CHECK(std::abs(c.uv.v - 0.375f) < 1.0e-7f);
            CHECK(std::abs(c.dx.u - 0.0025f) < 1.0e-7f);
            CHECK(std::abs(c.dx.v - 0.0f) < 1.0e-7f);
            CHECK(std::abs(c.dy.u - 0.0f) < 1.0e-7f);
            CHECK(std::abs(c.dy.v - 0.005f) < 1.0e-7f);
        }
        CHECK(r.surface.r == 0.625f);
        CHECK(r.surface.g == 0.375f);
        CHECK(r.surface.b == 0.75f);
        CHECK(r.surface.roughness == 0.6875f);
        CHECK(r.surface.metallic == 0.5f);
        CHECK(r.surface.occlusion == 0.75f);
        CHECK(r.applied == 1u);
    }
    {
        std::vector<RecordedCall> calls;
        (void)run(typedRow(DECAL_CHANNEL_BASE_COLOR, 7u, 9u), 0.5f, false, calls);
        REQUIRE(calls.size() == 1u);
        CHECK(calls[0].index == 7u);
    }
    {
        std::vector<RecordedCall> calls;
        (void)run(typedRow(kFour, INVALID_TEXTURE_INDEX, 9u), 0.5f, false, calls);
        REQUIRE(calls.size() == 1u);
        CHECK(calls[0].index == 9u);
    }
    {
        std::vector<RecordedCall> calls;
        CHECK(run(typedRow(kFour, 7u, 9u), 0.5f, true, calls).key != 0u);
        const DecalApplyResult clear = run(typedRow(kFour, 7u, 9u), 0.0f, true, calls);
        CHECK(clear.key == 0u);
        CHECK(clear.applied == 1u);
        CHECK(sameSurfaceBits(clear.surface, typedSurface()));
    }

    // The constant path against the base loop: 10 000 random cases each.
    std::mt19937 rng = seededRng(396);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f), coordinate(-1.0f, 1.0f);
    std::uniform_int_distribution<u32> word(0u, 0xFFFFFFFFu), count(0u, 70u);
    std::uniform_int_distribution<int> coin(0, 1);
    std::size_t calls = 0;
    const CountingFetch counting{&calls};
    u32 firstDiffering = 0, secondDiffering = 0;
    for (u32 pass = 0; pass < 2; ++pass) {
        for (u32 i = 0; i < 10000; ++i) {
            std::vector<GPUDecal> rows;
            rows.reserve(DECAL_MAX);
            for (u32 k = 0; k < DECAL_MAX; ++k) rows.push_back(randomRow(rng, pass == 1u));
            const DecalMaskPair mask{word(rng), word(rng)};
            const u32 n = count(rng);
            const DecalVec3 p{coordinate(rng), coordinate(rng), coordinate(rng)};
            DecalSurface s{};
            s.r = unit(rng);
            s.g = unit(rng);
            s.b = unit(rng);
            s.roughness = unit(rng);
            s.metallic = unit(rng);
            s.occlusion = unit(rng);
            const bool keyed = coin(rng) == 1;
            DecalPositionGradients gr{};
            gr.dPdx = {coordinate(rng), coordinate(rng), coordinate(rng)};
            gr.dPdy = {coordinate(rng), coordinate(rng), coordinate(rng)};
            gr.grazing = word(rng) & 1u;
            const float mip = unit(rng) * 4.0f;
            const DecalApplyResult expected = baseLoop(rows.data(), n, mask, p, s, keyed);
            if (pass == 0u) {
                if (!sameResultBits(decalApply(rows.data(), n, mask, p, s, keyed, gr, mip, counting), expected)) ++firstDiffering;
            } else {
                if (!sameResultBits(decalApplyConstant(rows.data(), n, mask, p, s, keyed), expected)) ++secondDiffering;
            }
        }
    }
    CHECK(firstDiffering == 0u);
    CHECK(calls == 0u);
    CHECK(secondDiffering == 0u);
}

// ---- T7 (red): the quad gradients and the factor-only surface --------------------------------------------------------------------------

TEST_CASE("F16 39 T7: decalQuadGradients and decalFactorSurface") {
    const DecalPositionGradients g = decalQuadGradients({1.0f, 2.0f, 3.0f}, {1.5f, 2.0f, 3.0f}, 1u, {1.0f, 2.0f, 4.0f}, 1u);
    CHECK(g.dPdx.x == 0.5f);
    CHECK(g.dPdx.y == 0.0f);
    CHECK(g.dPdx.z == 0.0f);
    CHECK(g.dPdy.x == 0.0f);
    CHECK(g.dPdy.y == 0.0f);
    CHECK(g.dPdy.z == 1.0f);
    CHECK(g.grazing == 0u);
    const DecalPositionGradients invalid = decalQuadGradients({1.0f, 2.0f, 3.0f}, {1.5f, 2.0f, 3.0f}, 0u, {1.0f, 2.0f, 4.0f}, 1u);
    CHECK(invalid.dPdx.x == 0.0f);
    CHECK(invalid.dPdx.y == 0.0f);
    CHECK(invalid.dPdx.z == 0.0f);

    GPUMaterial m{};
    m.baseColor[0] = 0.2f;
    m.baseColor[1] = 0.4f;
    m.baseColor[2] = 0.6f;
    m.baseColor[3] = 1.0f;
    m.roughness = 0.01f;
    m.metallic = 1.5f;
    const DecalSurface clamped = decalFactorSurface(m);
    CHECK(clamped.r == 0.2f);
    CHECK(clamped.g == 0.4f);
    CHECK(clamped.b == 0.6f);
    CHECK(clamped.roughness == 0.04f);
    CHECK(clamped.metallic == 1.0f);
    CHECK(clamped.occlusion == 1.0f);
    m.roughness = 0.5f;
    m.metallic = 0.25f;
    const DecalSurface plain = decalFactorSurface(m);
    CHECK(plain.roughness == 0.5f);
    CHECK(plain.metallic == 0.25f);
    CHECK(plain.occlusion == 1.0f);
}

// ---- T8 (red): the rigs and the procedural textures --------------------------------------------------------------------------------

namespace {

bool nearQuat(glm::quat a, glm::quat b) {
    return std::abs(a.w - b.w) <= 1.0e-6f && std::abs(a.x - b.x) <= 1.0e-6f && std::abs(a.y - b.y) <= 1.0e-6f && std::abs(a.z - b.z) <= 1.0e-6f;
}

struct ExpectedDecal {
    glm::vec3 centre, size;
    glm::quat rotation;
};

// The four decals of the family (item 8 (e)): D0 .. D3.
std::array<ExpectedDecal, 4> expectedDecals(float shiftY) {
    const glm::vec3 shift(0.0f, shiftY, 0.0f);
    const glm::quat x = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    return {{{glm::vec3(1.8f, 0.0f, 3.2f) + shift, {3.2f, 3.2f, 0.6f}, x},
             {glm::vec3(0.0f, 0.0f, 0.5f) + shift, {2.0f, 2.0f, 0.6f}, glm::angleAxis(glm::radians(20.0f), glm::vec3(0.0f, 1.0f, 0.0f)) * x},
             {glm::vec3(-1.5f, 0.0f, -1.2f) + shift, {3.0f, 3.0f, 0.6f}, x},
             {glm::vec3(2.2f, 0.3f, 0.5f) + shift, {1.6f, 1.6f, 1.4f}, x}}};
}

void checkTexturedSpec(const std::string& name, bool mirrored, float shiftY) {
    const DecalScenarioSpec spec = DecalValidation::spec(name);
    CAPTURE(name);
    CHECK(spec.stage);
    CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
    CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
    CHECK(spec.environment == 0.0f);
    CHECK(spec.receiverBox);
    CHECK(spec.mirroredFloor == mirrored);
    CHECK_FALSE(spec.sphere);
    CHECK_FALSE(spec.pointLight);
    CHECK_FALSE(spec.tex);
    CHECK(spec.decalTextures == DecalTextureSet::Procedural);
    REQUIRE(spec.decals.size() == 4u);
    const std::array<ExpectedDecal, 4> expected = expectedDecals(shiftY);
    for (size_t i = 0; i < 4; ++i) {
        CAPTURE(i);
        const DecalRigDecal& d = spec.decals[i];
        CHECK(d.centre == expected[i].centre);
        CHECK(d.size == expected[i].size);
        CHECK(nearQuat(d.rotation, expected[i].rotation));
        CHECK(d.component.sortOrder == static_cast<i32>(i));
        CHECK(d.component.baseColorFactor == glm::vec4(1.0f));
        CHECK(d.component.roughness == 1.0f);
        CHECK(d.component.metallic == 1.0f);
        CHECK(d.component.occlusion == 1.0f);
        CHECK(d.component.opacity == 1.0f);
        CHECK(d.component.channels == 29u);
    }
}

using Texel = std::array<u8, 4>;

Texel texelAt(const test::NullTextureManager::Upload& upload, size_t x, size_t y) {
    const size_t at = (y * 256u + x) * 4u;
    return {upload.rgba[at], upload.rgba[at + 1], upload.rgba[at + 2], upload.rgba[at + 3]};
}

} // namespace

TEST_CASE("F16 39 T8: the decal bench lists the seven textured rigs after decal-toggle") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 ticket 41: its eighteen rigs follow; 40's twelve follow
    constexpr std::array<std::string_view, 7> kNew{"decal-textured",          "decal-textured-mirrored",  "decal-textured-away",
                                                   "decal-textured-unlit",    "decal-textured-clustered", "decal-textured-1x1-unlit",
                                                   "decal-textured-1x1-restir"};
    for (size_t i = 0; i < kNew.size(); ++i) {
        const std::string text(kNew[i]);
        CAPTURE(text);
        CHECK(names[29 + i] == kNew[i]);
        CHECK(DecalValidation::validScenario(text));
        CHECK(materialScenario(text).family == ScenarioFamily::Decal);
    }
    CHECK(DecalValidation::validScenario("cost-decals/tex=1"));
    for (const char* bad : {"cost-decals/tex=2", "cost-decals/tex", "decal-textured/tex=1", "cost-decals/bg=1/tex=1", "cost-decals/x=1"}) {
        CAPTURE(bad);
        CHECK_FALSE(DecalValidation::validScenario(bad));
    }
}

TEST_CASE("F16 39 T8: the specs of the textured rigs") {
    checkTexturedSpec("decal-textured", false, 0.0f);
    checkTexturedSpec("decal-textured-unlit", false, 0.0f);
    checkTexturedSpec("decal-textured-clustered", false, 0.0f);
    checkTexturedSpec("decal-textured-mirrored", true, 0.0f);
    checkTexturedSpec("decal-textured-away", false, -50.0f);

    for (const char* name : {"decal-textured-1x1-unlit", "decal-textured-1x1-restir"}) {
        const DecalScenarioSpec spec = DecalValidation::spec(name);
        CAPTURE(name);
        CHECK(spec.stage);
        CHECK(spec.sphere);
        CHECK(spec.sphereCentre == glm::vec3(0.0f, 1.2f, 0.0f));
        CHECK_FALSE(spec.sphereDecalParameters);
        CHECK_FALSE(spec.pointLight);
        CHECK_FALSE(spec.receiverBox);
        CHECK_FALSE(spec.tex);
        CHECK(spec.decalTextures == DecalTextureSet::White1x1);
        REQUIRE(spec.decals.size() == 1u);
        CHECK(spec.decals[0].centre == glm::vec3(0.0f, 1.2f, 0.0f));
        CHECK(spec.decals[0].size == glm::vec3(1.1f, 1.1f, 1.1f));
        CHECK(spec.decals[0].component.baseColorFactor == glm::vec4(0.8f, 0.2f, 0.1f, 1.0f));
        CHECK(spec.decals[0].component.roughness == 0.35f);
        CHECK(spec.decals[0].component.metallic == 0.0f);
        CHECK(spec.decals[0].component.occlusion == 1.0f);
        CHECK(spec.decals[0].component.channels == 29u);
        CHECK(spec.decals[0].component.opacity == 1.0f);
    }

    const DecalScenarioSpec cost = DecalValidation::spec("cost-decals");
    const DecalScenarioSpec texCost = DecalValidation::spec("cost-decals/tex=1");
    CHECK(texCost.room);
    CHECK(texCost.tex);
    CHECK_FALSE(texCost.bg);
    CHECK(texCost.decalTextures == DecalTextureSet::Procedural);
    REQUIRE(texCost.decals.size() == 64u);
    REQUIRE(cost.decals.size() == 64u);
    for (size_t i = 0; i < 64; ++i) {
        CHECK(texCost.decals[i].centre == cost.decals[i].centre);
        CHECK(texCost.decals[i].size == cost.decals[i].size);
        CHECK(texCost.decals[i].component.channels == cost.decals[i].component.channels);
        CHECK(texCost.decals[i].component.baseColorFactor == cost.decals[i].component.baseColorFactor);
        CHECK(texCost.decals[i].component.sortOrder == cost.decals[i].component.sortOrder);
    }

    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 ticket 41: its eighteen rigs follow; 40's twelve follow
    for (size_t i = 0; i < 29; ++i) {
        const std::string text(names[i]);
        CAPTURE(text);
        const DecalScenarioSpec spec = DecalValidation::spec(text);
        CHECK(spec.decalTextures == DecalTextureSet::None);
        CHECK_FALSE(spec.receiverBox);
        CHECK_FALSE(spec.tex);
    }
    CHECK(cost.decalTextures == DecalTextureSet::None);
}

TEST_CASE("F16 39 T8: decal-textured through the real store, its procedural textures and the 1x1 rigs") {
    const Rig rig("decal-textured");
    const std::vector<GPUInstance> instances = validInstances(rig.store);
    REQUIRE(instances.size() == 3u);
    CHECK(instances[2].modelMatrix[0] == 1.0f);
    CHECK(instances[2].modelMatrix[5] == 0.5f);
    CHECK(instances[2].modelMatrix[10] == 1.0f);
    CHECK(instances[2].modelMatrix[12] == 2.2f);
    CHECK(instances[2].modelMatrix[13] == 0.25f);
    CHECK(instances[2].modelMatrix[14] == 0.3f);

    REQUIRE(rig.textures.uploads.size() == 6u);
    const test::NullTextureManager::Upload& t1 = rig.textures.uploads[4];
    const test::NullTextureManager::Upload& t2 = rig.textures.uploads[5];
    CHECK(t1.width == 256u);
    CHECK(t1.height == 256u);
    CHECK(t1.sRGB);
    CHECK(t2.width == 256u);
    CHECK(t2.height == 256u);
    CHECK_FALSE(t2.sRGB);
    REQUIRE(t1.rgba.size() == 256u * 256u * 4u);
    REQUIRE(t2.rgba.size() == 256u * 256u * 4u);
    CHECK(texelAt(t1, 0, 0) == Texel{130, 125, 128, 0});
    CHECK(texelAt(t1, 40, 100) == Texel{191, 64, 128, 255});
    CHECK(texelAt(t1, 137, 61) == Texel{66, 189, 128, 255});
    CHECK(texelAt(t1, 200, 31) == Texel{140, 115, 128, 14});
    CHECK(texelAt(t1, 244, 128) == Texel{115, 140, 128, 95});
    CHECK(texelAt(t2, 5, 250) == Texel{130, 201, 0, 255});
    CHECK(texelAt(t2, 128, 128) == Texel{191, 128, 255, 255});
    CHECK(texelAt(t2, 137, 61) == Texel{196, 88, 255, 255});
    CHECK(texelAt(t2, 255, 255) == Texel{255, 204, 255, 255});

    REQUIRE(rig.table.rows.size() == 4u);
    const std::array<ExpectedDecal, 4> expected = expectedDecals(0.0f);
    for (size_t i = 0; i < 4; ++i) {
        CAPTURE(i);
        const GPUDecal& row = rig.table.rows[i];
        CHECK(row.baseColorTex == 4u);
        CHECK(row.ormTex == 5u);
        const DecalVec3 local = decalLocal(row, vecOf(expected[i].centre));
        CHECK(std::abs(local.x) <= 1.0e-5f);
        CHECK(std::abs(local.y) <= 1.0e-5f);
        CHECK(std::abs(local.z) <= 1.0e-5f);
    }

    const Rig white("decal-textured-1x1-restir");
    REQUIRE(white.textures.uploads.size() == 6u);
    for (size_t i = 4; i < 6; ++i) {
        CAPTURE(i);
        CHECK(white.textures.uploads[i].width == 1u);
        CHECK(white.textures.uploads[i].height == 1u);
        CHECK(white.textures.uploads[i].sRGB == (i == 4));
        CHECK(white.textures.uploads[i].rgba == std::vector<u8>{255, 255, 255, 255});
    }
    REQUIRE(white.table.rows.size() == 1u);
    CHECK(white.table.rows[0].baseColorTex == 4u);
    CHECK(white.table.rows[0].ormTex == 5u);

    const Rig cost("cost-decals/tex=1");
    REQUIRE(cost.table.rows.size() == 64u);
    CHECK(cost.textures.uploads.size() == 6u);
    for (const GPUDecal& row : cost.table.rows) {
        CHECK(row.baseColorTex == 4u);
        CHECK(row.ormTex == 5u);
    }

    // Controls: the rigs without textures upload the four default textures and their rows carry no index.
    for (const char* name : {"cost-decals", "decal-footprint"}) {
        const Rig plain(name);
        CAPTURE(name);
        CHECK(plain.textures.uploads.size() == 4u);
        REQUIRE_FALSE(plain.table.rows.empty());
        for (const GPUDecal& row : plain.table.rows) {
            CHECK(row.baseColorTex == INVALID_TEXTURE_INDEX);
            CHECK(row.ormTex == INVALID_TEXTURE_INDEX);
        }
    }
}

// ---- T11: source scans ---------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string trimmed(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r") - first + 1);
}

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed.
std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    bool        inString = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            stripped += c;
            inString = c != '"';
        } else if (c == '"') {
            inString = true;
            stripped += c;
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            stripped += '\n';
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            ++i;
            stripped += ' ';
        } else {
            stripped += c;
        }
    }
    std::vector<std::string> out;
    std::istringstream       in(stripped);
    std::string              line;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// A whole-word occurrence count.
size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

size_t countOf(const std::string& text, const std::string& part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

std::string joined(const std::vector<std::string>& lines) {
    std::string out;
    for (const std::string& l : lines) {
        out += l;
        out += '\n';
    }
    return out;
}

size_t linesEqual(const std::vector<std::string>& lines, std::string_view wanted) {
    return static_cast<size_t>(std::count_if(lines.begin(), lines.end(), [&](const std::string& l) { return std::string_view(l) == wanted; }));
}

// (a) the problems of a decal_hook.h text.
std::vector<std::string> hookTextureProblems(const std::string& text) {
    std::vector<std::string> found;
    const std::vector<std::string> lines = codeLines(text);
    const std::string code = joined(lines);
    if (linesEqual(lines, "#include \"decal_texture.h\"") != 1) found.emplace_back("the include");
    if (countOf(code, "DecalTextureTable textures") != 1) found.emplace_back("the table parameter");
    if (countOf(code, "decalFrameGradients(f, p, n, eye, in.pixel.x, in.pixel.y)") != 1) found.emplace_back("the gradients call");
    if (countOf(code, "fetch.table = textures;") != 1) found.emplace_back("the table copy");
    if (countOf(code, "decalApplyConstant(") != 0) found.emplace_back("the constant call");
    return found;
}

constexpr std::string_view kSamplerLine = "constexpr sampler kDecalSampler(filter::linear, mip_filter::linear, address::clamp_to_edge);";
constexpr std::string_view kSampleLine = "const float4 t = table[index].tex.sample(kDecalSampler, float2(uv.u, uv.v), gradient2d(float2(dx.u, dx.v), float2(dy.u, dy.v)));";

// (b) the problems of a decal_texture.h text.
std::vector<std::string> textureFileProblems(const std::string& text) {
    std::vector<std::string> found;
    const std::vector<std::string> lines = codeLines(text);
    const std::string code = joined(lines);
    if (linesEqual(lines, kSamplerLine) != 1) found.emplace_back("the sampler line");
    if (linesEqual(lines, kSampleLine) != 1) found.emplace_back("the sample line");
    if (countOf(code, ".sample(") != 1) found.emplace_back("sample count");
    for (const char* word : {"max_anisotropy", "bias", "level", "dfdx", "dfdy", "fwidth"})
        if (wordCount(code, word) != 0) found.emplace_back(word);
    return found;
}

// (d) the problems of a decal_math.h / decal_apply.h text; `oneLoop` also demands DECAL_APPLY_CTZ( once outside its #define lines.
std::vector<std::string> derivativeProblems(const std::string& text, bool oneLoop) {
    std::vector<std::string> found;
    const std::vector<std::string> lines = codeLines(text);
    const std::string code = joined(lines);
    for (const char* word : {"dfdx", "dfdy", "fwidth", "quad_shuffle", "log2", "level", "bias"})
        if (wordCount(code, word) != 0) found.emplace_back(word);
    if (oneLoop) {
        std::string outside;
        for (const std::string& l : lines)
            if (l.rfind("#define", 0) != 0) outside += l + '\n';
        if (countOf(outside, "DECAL_APPLY_CTZ(") != 1) found.emplace_back("loop count");
    }
    return found;
}

} // namespace

TEST_CASE("F16 39 T11: the hook, the texture file and the maths headers hold the declared texture text") {
    const std::string hook = readSource("shaders/decal_hook.h");
    CHECK(hookTextureProblems(hook).empty());
    // Canaries: the include missing, the 38b1 call.
    CHECK_FALSE(hookTextureProblems(std::string(hook).replace(hook.find("#include \"decal_texture.h\""), 26, "#include \"other.h\"  ")).empty());
    CHECK_FALSE(hookTextureProblems(std::string(hook).replace(hook.find("decalApply(f.decals"), 11, "decalApplyConstant(")).empty());

    const std::string texture = readSource("shaders/decal_texture.h");
    CHECK(textureFileProblems(texture).empty());
    CHECK_FALSE(textureFileProblems(std::string(texture).replace(texture.find("clamp_to_edge);"), 15, "clamp_to_edge, max_anisotropy(8));")).empty());
    CHECK_FALSE(textureFileProblems(texture + "const float4 u = table[index].tex.sample(kDecalSampler, float2(0.0f), bias(0.5));\n").empty());

    const std::string math = readSource("src/renderer/decal_math.h");
    const std::string apply = readSource("src/renderer/decal_apply.h");
    CHECK(derivativeProblems(math, false).empty());
    CHECK(derivativeProblems(apply, true).empty());
    // Canaries.
    const std::string twoLoops = apply + "static u32 g = DECAL_APPLY_CTZ(bits);\n";
    CHECK_FALSE(derivativeProblems(twoLoops, true).empty());
    CHECK_FALSE(derivativeProblems(apply + "const float lod = log2(rho);\n", true).empty());
    CHECK_FALSE(derivativeProblems(apply + "t.sample(s, uv, level(lod));\n", true).empty());
    CHECK_FALSE(derivativeProblems(apply + "t.sample(s, uv, bias(0.5f));\n", true).empty());
    CHECK_FALSE(derivativeProblems(math + "float a = dfdx(p.x) + fwidth(p.y);\n", false).empty());
}

// ---- T10: the descriptor of the quad-derivative control -------------------------------------------------------------------------------

namespace {

// Sets the test-only debug bits and restores 0 when the scope ends.
class DecalDebugBitsGuard {
public:
    explicit DecalDebugBitsGuard(u32 bits) { pipe::forward::setDecalDebugBits(bits); }
    ~DecalDebugBitsGuard() { pipe::forward::setDecalDebugBits(0u); }
    DecalDebugBitsGuard(const DecalDebugBitsGuard&) = delete;
    DecalDebugBitsGuard& operator=(const DecalDebugBitsGuard&) = delete;
};

pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

// The Render shape of 38c's indexed-overflow pair.
pipe::PipelineDesc rasterPair() {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Render;
    d.label = "pair";
    d.functions = {"forward_surface_vs", "forward_surface_lit_fs", ""};
    d.indirectCommandBuffers = true;
    d.output(0, rg::Format::RGBA16Float).output(1, rg::Format::R32Uint);
    d.constant(22, pipe::ConstantType::UInt, 2u).constant(26, pipe::ConstantType::UInt, 1u);
    return d;
}

// The value of constant 29 (0xFFFFFFFF when absent) and how many constants carry the index 29.
u32 constant29(const pipe::PipelineDesc& d) {
    u32 bits = 0xFFFFFFFFu;
    for (u32 i = 0; i < d.constantCount; ++i)
        if (d.constants[i].index == 29) bits = d.constants[i].bits;
    return bits;
}

u32 constantsNamed29(const pipe::PipelineDesc& d) {
    u32 n = 0;
    for (u32 i = 0; i < d.constantCount; ++i) n += d.constants[i].index == 29 ? 1u : 0u;
    return n;
}

} // namespace

TEST_CASE("F16 39 T10: the debug bits reach constant 29 of the guides-kernel twin only") {
    const pipe::PipelineDesc guides = computeDesc("material_lighting_guides");
    {
        const pipe::PipelineDesc plain = pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS);
        CHECK(plain.functions[0] == "phx_decal::material_lighting_guides");
        CHECK(constant29(plain) == 1u);
        CHECK(pipe::forward::decalDebugBits() == 0u);
    }
    {
        const DecalDebugBitsGuard guard(DECALS_DEBUG_QUAD_DERIVATIVES);
        CHECK(pipe::forward::decalDebugBits() == 512u);
        const pipe::PipelineDesc twin = pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS);
        CHECK(twin.functions[0] == "phx_decal::material_lighting_guides");
        CHECK(constant29(twin) == 513u);
        // The resolve and the raster pair keep constant 29 = 1.
        const pipe::PipelineDesc resolve = pipe::forward::servedDesc(computeDesc("visibility_lit_resolve"), FEATURE_UNION_DECALS);
        CHECK(resolve.functions[0] == "phx_decal::visibility_lit_resolve");
        CHECK(constant29(resolve) == 1u);
        const pipe::PipelineDesc pair = pipe::forward::servedDesc(rasterPair(), FEATURE_UNION_DECALS);
        CHECK(pair.functions[0] == "phx_decal::forward_surface_vs");
        CHECK(constant29(pair) == 1u);
        // An existing constant 29 = 0x100 is REPLACED in place by 513 (the count is unchanged).
        pipe::PipelineDesc carrying = guides;
        carrying.constant(29, pipe::ConstantType::UInt, 0x100u);
        const pipe::PipelineDesc replaced = pipe::forward::withDecals(carrying);
        CHECK(constant29(replaced) == 513u);
        CHECK(constantsNamed29(replaced) == 1u);
        CHECK(replaced.constantCount == carrying.constantCount);
    }
    // After the scope: back to 1.
    CHECK(pipe::forward::decalDebugBits() == 0u);
    CHECK(constant29(pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS)) == 1u);
}

// ---- T11 (c) / (e): the control block and the lane ---------------------------------------------------------------------------------------

namespace {

constexpr auto kQuadBlock = std::to_array<std::string_view>({
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 39: --debug-decals-corrupt quad-derivatives (DECALS bit 9, test only): 2x2-quad UV differences",
    "if ((kDecals & DECALS_DEBUG_QUAD_DERIVATIVES) != 0u && frame.decalFrame != nullptr) {",
    "const device GPUDecalFrame& qf = frame.decalFrame[0];",
    "const uint2 quadX = uint2(min(pixel.x ^ 1u, p.width - 1u), pixel.y);",
    "const uint2 quadY = uint2(pixel.x, min(pixel.y ^ 1u, p.height - 1u));",
    "const GPUShadowSurface sx = geometry[quadX.y * p.width + quadX.x];",
    "const GPUShadowSurface sy = geometry[quadY.y * p.width + quadY.x];",
    "const DecalVec3 qp = {surface.worldPos.x, surface.worldPos.y, surface.worldPos.z};",
    "const DecalVec3 qx = {sx.position[0], sx.position[1], sx.position[2]};",
    "const DecalVec3 qy = {sy.position[0], sy.position[1], sy.position[2]};",
    "const DecalPositionGradients qg = decalQuadGradients(qp, qx, sx.valid, qy, sy.valid);",
    "DecalTextureFetch qfetch;",
    "qfetch.table = textures;",
    "const DecalApplyResult qr = decalApply(qf.decals, qf.count, decalMaskAt(qf.tileMasks, qf.tilesX, qf.tilesY, pixel.x, pixel.y), qp,",
    "decalFactorSurface(materials[instance.materialIndex]), false, qg, qf.mipScale, qfetch);",
    "if (qr.applied != 0u) {",
    "guide.albedo[0] = qr.surface.r;",
    "guide.albedo[1] = qr.surface.g;",
    "guide.albedo[2] = qr.surface.b;",
    "guide.roughness = qr.surface.roughness;",
    "guide.metallic = qr.surface.metallic;",
    "guide.pad[0] = as_type<uint>(qr.surface.occlusion);",
    "output[index] = guide;",
    "}",
    "}",
    "#endif"});

std::vector<std::string> trimmedLines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream       in(text);
    std::string              line;
    while (std::getline(in, line)) out.push_back(trimmed(line));
    return out;
}

std::string joinLines(const std::vector<std::string>& lines) { return joined(lines); }

std::vector<size_t> blockStarts(const std::vector<std::string>& lines) {
    std::vector<size_t> out;
    for (size_t at = 0; at + kQuadBlock.size() <= lines.size(); ++at)
        if (std::equal(kQuadBlock.begin(), kQuadBlock.end(), lines.begin() + static_cast<std::ptrdiff_t>(at))) out.push_back(at);
    return out;
}

// The index of the first line at or after `from` that starts with `prefix` (lines.size() when none).
size_t firstStarting(const std::vector<std::string>& lines, const std::string& prefix, size_t from) {
    for (size_t i = from; i < lines.size(); ++i)
        if (lines[i].rfind(prefix, 0) == 0) return i;
    return lines.size();
}

// (c) the block exactly once, inside the body of material_lighting_guides and after its `output[index]=guide;`.
bool quadBlockOk(const std::string& text) {
    const std::vector<std::string> lines = trimmedLines(text);
    const std::vector<size_t> starts = blockStarts(lines);
    if (starts.size() != 1) return false;
    const size_t kernelAt = firstStarting(lines, "kernel void material_lighting_guides(", 0);
    if (kernelAt == lines.size()) return false;
    const size_t nextKernel = firstStarting(lines, "kernel void ", kernelAt + 1);
    size_t guideAt = lines.size();
    for (size_t i = kernelAt; i < nextKernel; ++i)
        if (lines[i] == "output[index]=guide;") {
            guideAt = i;
            break;
        }
    return guideAt != lines.size() && starts[0] > guideAt && starts[0] < nextKernel;
}

// A copy of `lines` without the block, the block put back before line `at` of the stripped copy.
std::vector<std::string> blockMovedTo(const std::vector<std::string>& lines, size_t blockAt, size_t at) {
    std::vector<std::string> out = lines;
    out.erase(out.begin() + static_cast<std::ptrdiff_t>(blockAt), out.begin() + static_cast<std::ptrdiff_t>(blockAt + kQuadBlock.size()));
    out.insert(out.begin() + static_cast<std::ptrdiff_t>(at), kQuadBlock.begin(), kQuadBlock.end());
    return out;
}

constexpr std::string_view kSetBitsLine = "pipe::forward::setDecalDebugBits(quadDerivatives ? DECALS_DEBUG_QUAD_DERIVATIVES : 0u);";

// (e) the setDecalDebugBits line once, inside Engine::initF16Decals, after the early return.
bool lanePlacementOk(const std::string& text) {
    const std::vector<std::string> lines = trimmedLines(text);
    if (linesEqual(lines, kSetBitsLine) != 1) return false;
    const size_t begin = firstStarting(lines, "void Engine::initF16Decals()", 0);
    if (begin == lines.size()) return false;
    const size_t end = firstStarting(lines, "void Engine::", begin + 1);
    size_t early = lines.size();
    for (size_t i = begin; i < end; ++i)
        if (lines[i].find("options_.adaptiveShading) return;") != std::string::npos) {
            early = i;
            break;
        }
    if (early == lines.size()) return false;
    const size_t at = static_cast<size_t>(std::find(lines.begin(), lines.end(), std::string(kSetBitsLine)) - lines.begin());
    return at > early && at < end;
}

} // namespace

TEST_CASE("F16 39 T11: the quad-derivative block sits in the guides kernel after the guide write, the lane sets the bits after the early return") {
    const std::string resolve = readSource("shaders/visibility_resolve.metal");
    CHECK(quadBlockOk(resolve));
    const std::vector<std::string> lines = trimmedLines(resolve);
    const std::vector<size_t> starts = blockStarts(lines);
    REQUIRE(starts.size() == 1u);
    const size_t guideKernel = firstStarting(lines, "kernel void material_lighting_guides(", 0);
    size_t guideAt = lines.size();
    for (size_t i = guideKernel; i < lines.size() && guideAt == lines.size(); ++i)
        if (lines[i] == "output[index]=guide;") guideAt = i;
    REQUIRE(guideAt < lines.size());
    // Canaries: the block before the guide write; the block in visibility_resolve; the block without #endif; the condition on DECALS_APPLY.
    CHECK_FALSE(quadBlockOk(joinLines(blockMovedTo(lines, starts[0], guideAt))));
    CHECK_FALSE(quadBlockOk(joinLines(blockMovedTo(lines, starts[0], firstStarting(lines, "kernel void visibility_resolve(", 0) + 1))));
    std::vector<std::string> noEndif = lines;
    noEndif.erase(noEndif.begin() + static_cast<std::ptrdiff_t>(starts[0] + kQuadBlock.size() - 1));
    CHECK_FALSE(quadBlockOk(joinLines(noEndif)));
    std::string wrongCondition = resolve;
    wrongCondition.replace(wrongCondition.find("DECALS_DEBUG_QUAD_DERIVATIVES) != 0u"), 36, "DECALS_APPLY) != 0u");
    CHECK_FALSE(quadBlockOk(wrongCondition));

    const std::string lane = readSource("src/app/engine_f16_decals.cpp");
    CHECK(lanePlacementOk(lane));
    const std::vector<std::string> laneLines = trimmedLines(lane);
    const size_t setAt = static_cast<size_t>(std::find(laneLines.begin(), laneLines.end(), std::string(kSetBitsLine)) - laneLines.begin());
    size_t early = laneLines.size();
    for (size_t i = 0; i < laneLines.size() && early == laneLines.size(); ++i)
        if (laneLines[i].find("options_.adaptiveShading) return;") != std::string::npos) early = i;
    REQUIRE(setAt < laneLines.size());
    REQUIRE(early < laneLines.size());
    std::vector<std::string> before = laneLines;
    before.erase(before.begin() + static_cast<std::ptrdiff_t>(setAt));
    before.insert(before.begin() + static_cast<std::ptrdiff_t>(early), std::string(kSetBitsLine));
    CHECK_FALSE(lanePlacementOk(joinLines(before)));
}

// ---- T9: the launcher ----------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

// The modes of 38b1's runner (tools/f16_decal_check.py): U legacy lighting, C clustered, R restir.
std::vector<std::string> modeArgs(char mode) {
    if (mode == 'U')
        return {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    if (mode == 'C')
        return {"--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
}

// The frozen command: the base, the mode, the extras (appended; an option already present has its value replaced) and the capture tail.
std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2 : 1;
    }
    const std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal, "--report", "out/report.json"};
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

} // namespace

TEST_CASE("F16 39 T9: the launcher accepts every command of the runner side and refuses the two misuses") {
    for (const char* signal : {"hdr", "guide-albedo", "guide-material", "shadow-position"}) expectAccepted(frozenCommand("decal-textured", 'R', signal, {}), signal);
    const std::vector<std::vector<std::string>> extras = {{"--debug-decals-corrupt", "quad-derivatives"},
                                                          {"--export-reference", "out/snap", "--export-reference-frame", "127"},
                                                          {"--force-family", "apple9"},
                                                          {"--debug-async-compute"},
                                                          {"--debug-graph-transients"},
                                                          {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"},
                                                          {"--debug-decals-corrupt", "no-overflow"},
                                                          {"--debug-decals-corrupt", "no-overflow", "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}};
    for (const std::vector<std::string>& extra : extras) {
        expectAccepted(frozenCommand("decal-textured", 'R', "guide-albedo", extra), "R extras");
        expectAccepted(frozenCommand("decal-textured-away", 'R', "hdr", extra), "R away extras");
    }
    expectAccepted(frozenCommand("decal-textured", 'R', "shadow-position", {"--export-reference", "out/snap", "--export-reference-frame", "127"}), "shadow-position export");
    for (const char* scenario : {"decal-textured-mirrored", "decal-textured-1x1-restir"}) expectAccepted(frozenCommand(scenario, 'R', "guide-albedo", {}), scenario);
    expectAccepted(frozenCommand("decal-textured-clustered", 'C', "guide-albedo", {}), "C clustered");
    expectAccepted(frozenCommand("decal-textured-unlit", 'U', "hdr", {}), "U unlit");
    expectAccepted(frozenCommand("decal-textured-unlit", 'U', "hdr", {"--post", "--upscaler", "temporal"}), "U temporal");
    expectAccepted(frozenCommand("decal-textured-1x1-unlit", 'U', "hdr", {}), "U 1x1");
    // The budget command of ticket 37 (Commands, budget) with the tex=1 arm.
    expectAccepted({"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
                    "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
                    "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
                    "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync",
                    "--material-scenario", "cost-decals/tex=1", "--report", "out/report.json"},
                   "cost tex");

    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs(frozenCommand("decal-textured", 'R', "hdr", {"--debug-decals-corrupt", "quad-derivatives", "--decals", "off"}), o, error));
    CHECK(error.find("--debug-decals-corrupt") != std::string::npos);
    LaunchOptions u;
    std::string uError;
    CHECK_FALSE(parseArgs(frozenCommand("decal-textured-unlit", 'U', "shadow-position", {}), u, uError));
    CHECK(uError.find("Receiver guide capture requires a lighting producer") != std::string::npos);
}
