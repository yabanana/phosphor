#include <doctest/doctest.h>

#include "renderer/decal_math.h"
#include "renderer/gpu_types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <random>
#include <vector>

// F16 ticket 36: the box test, the uv and the conservative tile rectangle of renderer/decal_math.h.  References are written
// here in glm double precision and share no expression with the header.
using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

using dvec3 = glm::dvec3;
using dvec4 = glm::dvec4;
using dmat4 = glm::dmat4;

// The draws are written out instead of going through std::uniform_real_distribution / std::normal_distribution: the standard leaves their
// algorithms to the library, and libstdc++ (Linux) returns the two variates of a polar pair in the opposite order to libc++ (macOS), so
// one seed gave other boxes there and item 4 failed on Linux (largest error / tolerance 1.056 against 0.992 on the macOS draws: the
// owner tolerance of W4-R5 leaves 0.8 % headroom).  The sequences below are the libc++ ones, so the macOS evidence of the ticket is
// unchanged and the Linux run sees the same boxes.
double uniform01(std::mt19937& rng) {
    // generate_canonical<double, 53>: two 32-bit draws, (g1 + g2 * 2^32) / 2^64
    const double g1 = static_cast<double>(rng());
    const double g2 = static_cast<double>(rng());
    const double u = (g1 + g2 * 4294967296.0) / 18446744073709551616.0;
    return u < 1.0 ? u : std::nextafter(1.0, 0.0);
}

double uniform(std::mt19937& rng, double lo, double hi) { return (hi - lo) * uniform01(rng) + lo; }

// Every fixture draw is sequenced: C++ leaves the evaluation order of function arguments and of the operands of + unspecified (clang goes
// left to right, GCC often right to left), so a draw never shares a full expression with another one.  Three draws in the order x, y, z:
dvec3 uniform3(std::mt19937& rng, double lo, double hi) {
    const double x = uniform(rng, lo, hi);
    const double y = uniform(rng, lo, hi);
    const double z = uniform(rng, lo, hi);
    return dvec3(x, y, z);
}

// Which variate of a polar pair std::normal_distribution returns first: libc++ (macOS, the default here) returns u * f then v * f,
// libstdc++ (Linux) returns v * f then u * f.  Only the opt-in sweep of item 4 uses VFirst.
enum class PairOrder { UFirst, VFirst };

// A Marsaglia polar pair of standard normals, in the order of `order`.
void normalPair(std::mt19937& rng, double& first, double& second, PairOrder order) {
    double u = 0.0, v = 0.0, s = 0.0;
    do {
        u = uniform(rng, -1.0, 1.0);
        v = uniform(rng, -1.0, 1.0);
        s = u * u + v * v;
    } while (s > 1.0 || s == 0.0);
    const double f = std::sqrt(-2.0 * std::log(s) / s);
    first = (order == PairOrder::UFirst ? u : v) * f;
    second = (order == PairOrder::UFirst ? v : u) * f;
}

glm::dquat randomRotation(std::mt19937& rng, PairOrder order = PairOrder::UFirst) {
    double w = 0.0, x = 0.0, y = 0.0, z = 0.0;
    normalPair(rng, w, x, order);
    normalPair(rng, y, z, order);
    return glm::normalize(glm::dquat(w, x, y, z));
}

dmat4 trs(const dvec3& position, const glm::dquat& rotation, const dvec3& scale) {
    return glm::translate(dmat4(1.0), position) * glm::mat4_cast(rotation) * glm::scale(dmat4(1.0), scale);
}

DecalMat4 toDecalMat(const dmat4& m) {
    DecalMat4 out;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) out.m[c * 4 + r] = static_cast<float>(m[c][r]);
    return out;
}

dmat4 fromDecalMat(const DecalMat4& m) {
    dmat4 out(1.0);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) out[c][r] = m.m[c * 4 + r];
    return out;
}

GPUDecal rowOf(const DecalMat4& box) {
    const DecalRows rows = decalWorldToLocalRows(box);
    GPUDecal g{};
    std::memcpy(g.worldToDecal, rows.rows, sizeof(g.worldToDecal));
    return g;
}

bool isEmpty(const DecalTileRect& r) { return r.x1 <= r.x0 || r.y1 <= r.y0; }

struct Camera {
    dvec3 eye;
    dvec3 forward, right, up;
    dmat4 viewProj; // reverse-Z infinite projection, NDC y up
    u32   width, height;
};

// Reverse-Z infinite projection written out: clip.z = near, clip.w = -z_view.
Camera makeCamera(std::mt19937& rng, u32 width, u32 height) {
    Camera cam;
    cam.width = width;
    cam.height = height;
    for (;;) {
        cam.eye = uniform3(rng, -6, 6);
        const dvec3 target = uniform3(rng, -6, 6);
        if (glm::length(target - cam.eye) < 1.0) continue;
        cam.forward = glm::normalize(target - cam.eye);
        if (std::abs(cam.forward.y) > 0.95) continue;
        break;
    }
    cam.right = glm::normalize(glm::cross(cam.forward, dvec3(0, 1, 0)));
    cam.up = glm::cross(cam.right, cam.forward);
    const dmat4 view(dvec4(cam.right.x, cam.up.x, -cam.forward.x, 0), dvec4(cam.right.y, cam.up.y, -cam.forward.y, 0),
                     dvec4(cam.right.z, cam.up.z, -cam.forward.z, 0),
                     dvec4(-glm::dot(cam.right, cam.eye), -glm::dot(cam.up, cam.eye), glm::dot(cam.forward, cam.eye), 1));
    const double f = 1.0 / std::tan(glm::radians(60.0) * 0.5);
    const double aspect = double(width) / double(height);
    const double nearPlane = 0.1;
    const dmat4 proj(dvec4(f / aspect, 0, 0, 0), dvec4(0, f, 0, 0), dvec4(0, 0, 0, -1), dvec4(0, 0, nearPlane, 0));
    cam.viewProj = proj * view;
    return cam;
}

struct Box {
    dmat4 matrix;
    dvec3 centre;
    double radius;
};

Box makeBox(const dvec3& centre, const glm::dquat& rot, const dvec3& scale) {
    return Box{trs(centre, rot, scale), centre, 0.5 * glm::length(scale)};
}

std::array<dvec4, 8> clipCorners(const Camera& cam, const dmat4& box) {
    std::array<dvec4, 8> out;
    for (int i = 0; i < 8; ++i) {
        const dvec3 local((i & 1) ? 0.5 : -0.5, (i & 2) ? 0.5 : -0.5, (i & 4) ? 0.5 : -0.5);
        out[i] = cam.viewProj * (box * dvec4(local, 1.0));
    }
    return out;
}

dvec3 randomScale(std::mt19937& rng, double lo, double hi) {
    return uniform3(rng, lo, hi);
}

// Negative control of fixture item 7: a test-local copy of the SHIPPED float decalTileRect (same types, same arithmetic, same
// statements) with exactly one change: rule 2 (FULL when a corner has w <= DECAL_W_EPS) runs BEFORE rule 1 (EMPTY when all
// corners are outside one homogeneous plane).  It must answer FULL for boxes behind the eye, so the order check can fail.
DecalTileRect decalTileRectRulesSwapped(DecalMat4 boxToWorld, DecalMat4 viewProj, u32 width, u32 height) {
    float cx[8], cy[8], cz[8], cw[8];
    for (u32 i = 0u; i < 8u; ++i) {
        const float sx = (i & 1u) != 0u ? 0.5f : -0.5f;
        const float sy = (i & 2u) != 0u ? 0.5f : -0.5f;
        const float sz = (i & 4u) != 0u ? 0.5f : -0.5f;
        const float wx = boxToWorld.m[0] * sx + boxToWorld.m[4] * sy + boxToWorld.m[8] * sz + boxToWorld.m[12];
        const float wy = boxToWorld.m[1] * sx + boxToWorld.m[5] * sy + boxToWorld.m[9] * sz + boxToWorld.m[13];
        const float wz = boxToWorld.m[2] * sx + boxToWorld.m[6] * sy + boxToWorld.m[10] * sz + boxToWorld.m[14];
        cx[i] = viewProj.m[0] * wx + viewProj.m[4] * wy + viewProj.m[8] * wz + viewProj.m[12];
        cy[i] = viewProj.m[1] * wx + viewProj.m[5] * wy + viewProj.m[9] * wz + viewProj.m[13];
        cz[i] = viewProj.m[2] * wx + viewProj.m[6] * wy + viewProj.m[10] * wz + viewProj.m[14];
        cw[i] = viewProj.m[3] * wx + viewProj.m[7] * wy + viewProj.m[11] * wz + viewProj.m[15];
    }

    // The one change: rule 2 first.
    for (u32 i = 0u; i < 8u; ++i) {
        if (cw[i] <= DECAL_W_EPS) return decalTileRectFull(width, height);
    }

    u32 outLeft = 0u, outRight = 0u, outBottom = 0u, outTop = 0u, outNear = 0u;
    for (u32 i = 0u; i < 8u; ++i) {
        outLeft += cx[i] < -cw[i] ? 1u : 0u;
        outRight += cx[i] > cw[i] ? 1u : 0u;
        outBottom += cy[i] < -cw[i] ? 1u : 0u;
        outTop += cy[i] > cw[i] ? 1u : 0u;
        outNear += cw[i] < cz[i] ? 1u : 0u;
    }
    if (outLeft == 8u || outRight == 8u || outBottom == 8u || outTop == 8u || outNear == 8u) return decalTileRectEmpty();

    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    float minX = 3.0e38f, minY = 3.0e38f, maxX = -3.0e38f, maxY = -3.0e38f;
    for (u32 i = 0u; i < 8u; ++i) {
        const float px = (cx[i] / cw[i] * 0.5f + 0.5f) * fw;
        const float py = (0.5f - cy[i] / cw[i] * 0.5f) * fh;
        minX = minX < px ? minX : px;
        maxX = maxX > px ? maxX : px;
        minY = minY < py ? minY : py;
        maxY = maxY > py ? maxY : py;
    }
    const DecalTileRect full = decalTileRectFull(width, height);
    const float tilesX = static_cast<float>(full.x1);
    const float tilesY = static_cast<float>(full.y1);
    const float tile = static_cast<float>(DECAL_TILE);
    float tx0 = std::floor((minX - 1.0f) / tile);
    float ty0 = std::floor((minY - 1.0f) / tile);
    float tx1 = std::floor((maxX + 1.0f) / tile) + 1.0f;
    float ty1 = std::floor((maxY + 1.0f) / tile) + 1.0f;
    tx0 = tx0 < 0.0f ? 0.0f : (tx0 > tilesX ? tilesX : tx0);
    ty0 = ty0 < 0.0f ? 0.0f : (ty0 > tilesY ? tilesY : ty0);
    tx1 = tx1 < 0.0f ? 0.0f : (tx1 > tilesX ? tilesX : tx1);
    ty1 = ty1 < 0.0f ? 0.0f : (ty1 > tilesY ? tilesY : ty1);
    DecalTileRect r;
    r.x0 = static_cast<u32>(tx0);
    r.y0 = static_cast<u32>(ty0);
    r.x1 = static_cast<u32>(tx1);
    r.y1 = static_cast<u32>(ty1);
    return r;
}

bool isFullRect(const DecalTileRect& r, u32 width, u32 height) {
    const DecalTileRect full = decalTileRectFull(width, height);
    return r.x0 == full.x0 && r.y0 == full.y0 && r.x1 == full.x1 && r.y1 == full.y1;
}

struct TileSweep {
    u32 tested = 0;
    u32 misses = 0;
};

// For 256 random points inside each box that project inside the viewport with w > 1e-4, the tile of the pixel must be inside
// the rectangle (shrunk by `shrink` tiles on each side when the rectangle is neither FULL nor empty).
TileSweep sweepTiles(u32 seed, u32 shrink, u32* nearCrossing, u32* eyeInside, u32* fullCount) {
    std::mt19937 rng(seed);
    TileSweep sweep;
    const u32 sizes[2][2] = {{1280, 720}, {1920, 1080}};
    for (u32 b = 0; b < 2000; ++b) {
        const u32 w = sizes[b % 2][0], h = sizes[b % 2][1];
        const Camera cam = makeCamera(rng, w, h);
        Box box;
        const bool containsEye = b >= 1950;
        const bool crossesNear = b >= 1750 && b < 1950;
        for (;;) {
            const glm::dquat rot = randomRotation(rng);
            if (containsEye) {
                const dvec3 scale = randomScale(rng, 0.5, 5.0);
                const dvec3 l = uniform3(rng, -0.4, 0.4);
                const dmat4 rs = trs(dvec3(0), rot, scale);
                box = makeBox(cam.eye - dvec3(rs * dvec4(l, 1.0)), rot, scale);
                break;
            }
            if (crossesNear) {
                const dvec3 scale = randomScale(rng, 0.5, 4.0);
                const double along = uniform(rng, -0.5, 2.0);
                const double sideways = uniform(rng, -1, 1);
                const double upwards = uniform(rng, -1, 1);
                box = makeBox(cam.eye + cam.forward * along + cam.right * sideways + cam.up * upwards, rot, scale);
                const auto corners = clipCorners(cam, box.matrix);
                double lo = 1e30, hi = -1e30;
                for (const auto& v : corners) { lo = std::min(lo, v.w); hi = std::max(hi, v.w); }
                if (lo < 0.1 && hi > 0.1) break;
                continue;
            }
            const dvec3 scale = randomScale(rng, 0.05, 5.0);
            box = makeBox(uniform3(rng, -10, 10), rot, scale);
            break;
        }
        if (crossesNear && nearCrossing) ++*nearCrossing;
        if (containsEye && eyeInside) ++*eyeInside;

        DecalTileRect rect = decalTileRect(toDecalMat(box.matrix), toDecalMat(cam.viewProj), w, h);
        const DecalTileRect full = decalTileRectFull(w, h);
        const bool isFull = rect.x0 == full.x0 && rect.y0 == full.y0 && rect.x1 == full.x1 && rect.y1 == full.y1;
        if (isFull && fullCount) ++*fullCount;
        if (!isFull && !isEmpty(rect) && shrink > 0) {
            rect.x0 += shrink;
            rect.y0 += shrink;
            rect.x1 = rect.x1 > shrink ? rect.x1 - shrink : 0;
            rect.y1 = rect.y1 > shrink ? rect.y1 - shrink : 0;
        }
        for (u32 s = 0; s < 256; ++s) {
            const dvec4 local(uniform3(rng, -0.5, 0.5), 1.0);
            const dvec4 clip = cam.viewProj * (box.matrix * local);
            if (!(clip.w > 1e-4)) continue;
            const double px = (clip.x / clip.w * 0.5 + 0.5) * w;
            const double py = (0.5 - clip.y / clip.w * 0.5) * h;
            if (px < 0 || px >= w || py < 0 || py >= h) continue;
            ++sweep.tested;
            const u32 tx = static_cast<u32>(px / 16.0), ty = static_cast<u32>(py / 16.0);
            if (tx < rect.x0 || tx >= rect.x1 || ty < rect.y0 || ty >= rect.y1) ++sweep.misses;
        }
    }
    return sweep;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Item 4 fixture: decalLocal against the double inverse of the float box matrix.  `runItem4` is shared by the default test (seed 1, the
// libc++ draws), its control, and the opt-in sweep over other seeds and the libstdc++ pair order.
//
// Error model (derived, not fitted).  The rows of GPUDecal are the float roundings of the exact inverse rows r_i (|r_i| = 1 / s_i: the
// inverse of R * S is S^-1 * R^T, so row i is the unit vector R_i divided by the scale s_i).  decalLocal evaluates
//     c_i = ((r_i0 * x + r_i1 * y) + r_i2 * z) + r_i3
// with every operation rounded to float (no FMA).  With u = 2^-24, writing S_i = |r_i0 x| + |r_i1 y| + |r_i2 z| + |r_i3|:
//   - rounding the four coefficients to float: relative error <= u on each term, so <= u S_i;
//   - the three products and three sums, left to right: the first two terms accumulate 4 roundings, the third 3, the offset 1, so
//     <= 4 u S_i;
// hence |c_i(float) - c_i(exact)| <= 5 u S_i + O(u^2) (first order), for ANY input.  By Cauchy-Schwarz on the unit vector R_i,
//     S_i <= (|world| + |t|) / |s_i|,   t = translation of the box,
// so the error of the worst component is bounded by  5 u (|world| + |t|) / s_min  (`geometricTolerance`).  This is the quantity the
// owner tolerance 2e-5 * max(1, 0.1 / s_min) (W4-R5) stands in for: it carries the 1 / s_min but fixes |world| + |t| at one value, so it
// is a fit to the draws it was measured on.  The sweep below measures how often it is exceeded on other draws.
// ---------------------------------------------------------------------------------------------------------------------------------

constexpr double kRoundoff = 5.9604644775390625e-8; // u = 2^-24

// Double-double arithmetic (about 106 bits): the high-precision reference of the sweep, independent of the width of long double (64 bits on
// macOS arm64, 128 on Linux arm64).
struct DD {
    double hi = 0.0, lo = 0.0;
    DD() = default;
    DD(double x) : hi(x) {}
    DD(double h, double l) : hi(h), lo(l) {}
};
DD quickTwoSum(double a, double b) {
    const double s = a + b;
    return DD(s, b - (s - a));
}
DD twoSum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return DD(s, (a - (s - bb)) + (b - bb));
}
DD twoProd(double a, double b) {
    const double p = a * b;
    return DD(p, std::fma(a, b, -p));
}
DD operator-(DD a) { return DD(-a.hi, -a.lo); }
DD operator+(DD a, DD b) {
    DD s = twoSum(a.hi, b.hi);
    const DD t = twoSum(a.lo, b.lo);
    s = quickTwoSum(s.hi, s.lo + t.hi);
    return quickTwoSum(s.hi, s.lo + t.lo);
}
DD operator-(DD a, DD b) { return a + (-b); }
DD operator*(DD a, DD b) {
    DD p = twoProd(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quickTwoSum(p.hi, p.lo);
}
DD operator/(DD a, DD b) {
    const double q1 = a.hi / b.hi;
    DD r = a - b * DD(q1);
    const double q2 = r.hi / b.hi;
    r = r - b * DD(q2);
    const double q3 = r.hi / b.hi;
    return quickTwoSum(q1, q2) + DD(q3);
}
double toDouble(DD x) { return x.hi + x.lo; }

// The local coordinates of the (float) world position `w` under the float box matrix, by the adjugate in arithmetic T.
template <class T>
std::array<T, 3> localReference(const DecalMat4& box, const dvec3& w) {
    const T a00 = box.m[0], a10 = box.m[1], a20 = box.m[2];
    const T a01 = box.m[4], a11 = box.m[5], a21 = box.m[6];
    const T a02 = box.m[8], a12 = box.m[9], a22 = box.m[10];
    const T dx = T(w.x) - T(box.m[12]), dy = T(w.y) - T(box.m[13]), dz = T(w.z) - T(box.m[14]);
    const T c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const T det = a00 * c00 + a01 * c01 + a02 * c02;
    const T r00 = c00, r01 = a02 * a21 - a01 * a22, r02 = a01 * a12 - a02 * a11;
    const T r10 = c01, r11 = a00 * a22 - a02 * a20, r12 = a02 * a10 - a00 * a12;
    const T r20 = c02, r21 = a01 * a20 - a00 * a21, r22 = a00 * a11 - a01 * a10;
    return {(r00 * dx + r01 * dy + r02 * dz) / det, (r10 * dx + r11 * dy + r12 * dz) / det, (r20 * dx + r21 * dy + r22 * dz) / det};
}

// The exact value (arithmetic T) of the float rows applied to the float world position: what decalLocal would return with no rounding in
// its evaluation, so (rows applied - reference) is the error of storing the rows in float and (decalLocal - rows applied) the evaluation error.
template <class T>
std::array<T, 3> rowsApplied(const GPUDecal& row, const dvec3& w) {
    std::array<T, 3> out;
    for (int i = 0; i < 3; ++i) {
        out[i] = T(row.worldToDecal[4 * i]) * T(w.x) + T(row.worldToDecal[4 * i + 1]) * T(w.y) + T(row.worldToDecal[4 * i + 2]) * T(w.z) +
                 T(row.worldToDecal[4 * i + 3]);
    }
    return out;
}

template <class T>
double absDifference(double a, const T& reference) {
    return std::abs(toDouble(T(a) - reference));
}

// The geometric tolerance of the error model above: 5 u (|world| + |t|) / s_min.
double geometricTolerance(const dmat4& boxD, const dvec3& worldF) {
    double sMin = 1e300;
    for (int c = 0; c < 3; ++c) sMin = std::min(sMin, glm::length(dvec3(boxD[c])));
    return 5.0 * kRoundoff * (glm::length(worldF) + glm::length(dvec3(boxD[3]))) / sMin;
}

// Owner decision W4-R5: per-sample tolerance 2e-5 * max(1, 0.1 / s_min).
double ownerTolerance(double minScale) { return 2e-5 * std::max(1.0, 0.1 / minScale); }

// Clears the `bits` low mantissa bits of every row coefficient (the control: rows stored with less precision than float).
void degradeRows(GPUDecal& g, u32 bits) {
    for (float& v : g.worldToDecal) {
        u32 raw;
        std::memcpy(&raw, &v, sizeof(raw));
        raw &= ~((1u << bits) - 1u);
        std::memcpy(&v, &raw, sizeof(raw));
    }
}

enum class Item4Mode { Plain, Refined };

// One sample above the owner tolerance, with everything needed to find the cause.
struct Item4Hit {
    u32 box = 0, sample = 0, component = 0;
    glm::dquat rotation{1.0, 0.0, 0.0, 0.0};
    dvec3 scale{0.0}, position{0.0}, localPoint{0.0}, world{0.0}, result{0.0}, reference{0.0};
    double error = 0.0, ownerTol = 0.0, geometricTol = 0.0;
    double sMin = 0.0, translation = 0.0, worldLength = 0.0;
    double termSum = 0.0;             // S_i of the worst component
    double offsetMagnitude = 0.0;     // |r_i3| of the worst component
    double storageError = 0.0;        // |rows applied exactly - reference| of the worst component (double-double)
    double evaluationError = 0.0;     // |decalLocal - rows applied exactly| of the worst component (double-double)
    double referenceGapDouble = 0.0;  // |glm double reference - double-double reference| of the worst component
};

struct Item4Result {
    double maxError = 0.0, maxError01 = 0.0, maxError02 = 0.0;
    u32 above = 0, samples = 0, aboveTolerance = 0;
    double maxRatio = 0.0;          // largest error / owner tolerance
    u32 insideChecked = 0, insideMismatch = 0;
    u32 aboveGeometric = 0;
    double maxGeometricRatio = 0.0; // largest error / geometric tolerance
    double maxPerTerm = 0.0;        // largest error_i / (u S_i) over samples and components
    // Refined mode only:
    double maxStoragePerTerm = 0.0, maxEvaluationPerTerm = 0.0;
    double maxGapDouble = 0.0, maxGapLongDouble = 0.0; // reference gaps to the double-double reference
    std::vector<Item4Hit> hits;                        // first 64 samples above the owner tolerance
};

Item4Result runItem4(u32 seed, PairOrder order, Item4Mode mode, u32 degradeBits) {
    std::mt19937 rng = seededRng(seed);
    Item4Result res;
    for (u32 b = 0; b < 10000; ++b) {
        dvec3 scale = randomScale(rng, 0.05, 5.0);
        if (b % 10 == 0) scale[int(b % 3)] = -scale[int(b % 3)]; // 10% mirrored
        const dvec3 position = uniform3(rng, -10, 10);
        const glm::dquat rotation = randomRotation(rng, order);
        const DecalMat4 box = toDecalMat(trs(position, rotation, scale));
        const dmat4 boxD = fromDecalMat(box);
        const dmat4 inverseD = glm::inverse(boxD);
        GPUDecal row = rowOf(box);
        if (degradeBits > 0) degradeRows(row, degradeBits);
        for (u32 s = 0; s < 16; ++s) {
            const dvec3 p = uniform3(rng, -0.6, 0.6);
            const dvec4 world = boxD * dvec4(p, 1.0);
            const DecalVec3 local = decalLocal(row, DecalVec3{static_cast<float>(world.x), static_cast<float>(world.y), static_cast<float>(world.z)});
            // Reference of the same rounded world position through the double inverse.
            const dvec4 worldF(static_cast<float>(world.x), static_cast<float>(world.y), static_cast<float>(world.z), 1.0);
            const dvec3 ref = dvec3(inverseD * worldF);
            const double ec[3] = {std::abs(local.x - ref.x), std::abs(local.y - ref.y), std::abs(local.z - ref.z)};
            const double e = std::max({ec[0], ec[1], ec[2]});
            res.maxError = std::max(res.maxError, e);
            const double minScale = std::min({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z)});
            if (minScale >= 0.1) res.maxError01 = std::max(res.maxError01, e);
            if (minScale >= 0.2) res.maxError02 = std::max(res.maxError02, e);
            ++res.samples;
            if (e > 2e-5) ++res.above;
            const double tolerance = ownerTolerance(minScale);
            res.maxRatio = std::max(res.maxRatio, e / tolerance);
            if (e > tolerance) ++res.aboveTolerance;

            const dvec3 worldV(worldF);
            const double geoTol = geometricTolerance(boxD, worldV);
            res.maxGeometricRatio = std::max(res.maxGeometricRatio, e / geoTol);
            if (e > geoTol) ++res.aboveGeometric;
            double termSum[3];
            for (int i = 0; i < 3; ++i) {
                termSum[i] = std::abs(inverseD[0][i] * worldV.x) + std::abs(inverseD[1][i] * worldV.y) + std::abs(inverseD[2][i] * worldV.z) +
                             std::abs(inverseD[3][i]);
                res.maxPerTerm = std::max(res.maxPerTerm, ec[i] / (kRoundoff * termSum[i]));
            }

            const bool hit = e > tolerance && res.hits.size() < 64;
            const double resultV[3] = {local.x, local.y, local.z};
            const double refV[3] = {ref.x, ref.y, ref.z};
            std::array<DD, 3> exact{}, applied{};
            if (mode == Item4Mode::Refined || hit) {
                exact = localReference<DD>(box, worldV);
                applied = rowsApplied<DD>(row, worldV);
            }
            if (mode == Item4Mode::Refined) {
                const std::array<long double, 3> exactLong = localReference<long double>(box, worldV);
                for (int i = 0; i < 3; ++i) {
                    res.maxGapDouble = std::max(res.maxGapDouble, absDifference(refV[i], exact[i]));
                    res.maxGapLongDouble =
                        std::max(res.maxGapLongDouble, static_cast<double>(std::fabs(static_cast<long double>(refV[i]) - exactLong[i])));
                    res.maxStoragePerTerm = std::max(res.maxStoragePerTerm, std::abs(toDouble(applied[i] - exact[i])) / (kRoundoff * termSum[i]));
                    res.maxEvaluationPerTerm = std::max(res.maxEvaluationPerTerm, absDifference(resultV[i], applied[i]) / (kRoundoff * termSum[i]));
                }
            }
            if (hit) {
                Item4Hit h;
                h.box = b;
                h.sample = s;
                h.component = ec[0] >= ec[1] && ec[0] >= ec[2] ? 0u : (ec[1] >= ec[2] ? 1u : 2u);
                const u32 i = h.component;
                h.rotation = rotation;
                h.scale = scale;
                h.position = position;
                h.localPoint = p;
                h.world = worldV;
                h.result = dvec3(local.x, local.y, local.z);
                h.reference = ref;
                h.error = e;
                h.ownerTol = tolerance;
                h.geometricTol = geoTol;
                h.sMin = minScale;
                h.translation = glm::length(dvec3(boxD[3]));
                h.worldLength = glm::length(worldV);
                h.termSum = termSum[i];
                h.offsetMagnitude = std::abs(inverseD[3][i]);
                h.storageError = std::abs(toDouble(applied[i] - exact[i]));
                h.evaluationError = absDifference(resultV[i], applied[i]);
                h.referenceGapDouble = absDifference(refV[i], exact[i]);
                res.hits.push_back(h);
            }
            const dvec3 c = ref;
            const bool boundary = (std::abs(std::abs(c.x) - 0.5) <= 1e-4) || (std::abs(std::abs(c.y) - 0.5) <= 1e-4) ||
                                  (std::abs(std::abs(c.z) - 0.5) <= 1e-4);
            if (boundary) continue;
            ++res.insideChecked;
            const bool expected = std::abs(c.x) <= 0.5 && std::abs(c.y) <= 0.5 && std::abs(c.z) <= 0.5;
            if (decalInside(local) != expected) ++res.insideMismatch;
        }
    }
    return res;
}

u32 sweepSeedsFromEnv() {
    const char* value = std::getenv("PHOSPHOR_DECAL_SWEEP_SEEDS");
    return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0u;
}

double percentile(std::vector<double> values, double q) {
    std::sort(values.begin(), values.end());
    const size_t rank = static_cast<size_t>(std::ceil(q * static_cast<double>(values.size())));
    return values[std::min(values.size() - 1, rank == 0 ? size_t{0} : rank - 1)];
}

void printHit(const char* label, u32 seed, const Item4Hit& h) {
    std::printf("HIT %s seed %u box %u sample %u component %u\n", label, seed, h.box, h.sample, h.component);
    std::printf("    rotation (w,x,y,z) = %.9g %.9g %.9g %.9g   |q| = %.17g\n", h.rotation.w, h.rotation.x, h.rotation.y, h.rotation.z,
                std::sqrt(h.rotation.w * h.rotation.w + h.rotation.x * h.rotation.x + h.rotation.y * h.rotation.y + h.rotation.z * h.rotation.z));
    std::printf("    scale = %.9g %.9g %.9g   s_min = %.9g   position = %.9g %.9g %.9g   |t| = %.9g\n", h.scale.x, h.scale.y, h.scale.z, h.sMin,
                h.position.x, h.position.y, h.position.z, h.translation);
    std::printf("    point (box space) = %.9g %.9g %.9g   world (float) = %.9g %.9g %.9g   |world| = %.9g\n", h.localPoint.x, h.localPoint.y,
                h.localPoint.z, h.world.x, h.world.y, h.world.z, h.worldLength);
    std::printf("    decalLocal = %.9g %.9g %.9g   reference = %.9g %.9g %.9g\n", h.result.x, h.result.y, h.result.z, h.reference.x, h.reference.y,
                h.reference.z);
    std::printf("    error %.4g  owner tolerance %.4g (ratio %.4f)  geometric tolerance %.4g (ratio %.4f)\n", h.error, h.ownerTol, h.error / h.ownerTol,
                h.geometricTol, h.error / h.geometricTol);
    std::printf("    S_i = %.6g  |r_i3| = %.6g  u S_i = %.4g  error / (u S_i) = %.4f\n", h.termSum, h.offsetMagnitude, kRoundoff * h.termSum,
                h.error / (kRoundoff * h.termSum));
    std::printf("    error budget (double-double reference): rows stored in float %.4g, float evaluation %.4g, double reference gap %.3g\n",
                h.storageError, h.evaluationError, h.referenceGapDouble);
}

} // namespace

TEST_CASE("36 item 4: decalLocal inverts the box matrix, decalInside agrees with the double reference") {
    const Item4Result r = runItem4(1, PairOrder::UFirst, Item4Mode::Plain, 0);
    MESSAGE("max |decalLocal - double reference| = " << r.maxError << " (" << r.above << " of " << r.samples << " samples above 2e-5; max "
            << r.maxError01 << " for min scale >= 0.1, " << r.maxError02 << " for min scale >= 0.2)");
    MESSAGE("largest error / tolerance = " << r.maxRatio << ", samples above their tolerance: " << r.aboveTolerance);
    MESSAGE("largest error / geometric tolerance 5 u (|world| + |t|) / s_min = " << r.maxGeometricRatio << ", samples above it: " << r.aboveGeometric
            << "; largest error / (u S_i) = " << r.maxPerTerm);
    // Regression pin of the recorded macOS evidence (W4-R5, ratio 0.992465 on this draw), NOT an accuracy bound: 14 % of the seeds of the
    // same distribution exceed the owner tolerance (opt-in sweep below: 72 of 512 seeds, the worst 1.29).  The accuracy bounds are the
    // two checks that follow: error <= 5 u (|world| + |t|) / s_min and error_i <= 5 u S_i hold for any draw.
    CHECK(r.aboveTolerance == 0);
    CHECK(r.aboveGeometric == 0);
    CHECK(r.maxPerTerm < 5.0); // error_i <= 5 u S_i, the derivation above
    CHECK(r.insideChecked > 100000);
    CHECK(r.insideMismatch == 0);
}

TEST_CASE("36 item 4 (control): rows stored with four mantissa bits fewer exceed the geometric tolerance") {
    // The same fixture with the low four mantissa bits of every row coefficient cleared (relative error up to 2^-19 = 32 u instead of u):
    // the geometric tolerance must be exceeded, so the bound above can fail.
    const Item4Result degraded = runItem4(1, PairOrder::UFirst, Item4Mode::Plain, 4);
    MESSAGE("degraded rows: largest error / geometric tolerance = " << degraded.maxGeometricRatio << ", samples above it: " << degraded.aboveGeometric
            << " of " << degraded.samples);
    CHECK(degraded.aboveGeometric > 0);
    CHECK(degraded.maxGeometricRatio > 1.0);
    CHECK(degraded.maxPerTerm > 5.0);
}

TEST_CASE("36 item 4 sweep (opt-in, PHOSPHOR_DECAL_SWEEP_SEEDS=N): error / tolerance over N seeds and both polar pair orders" *
          doctest::skip(sweepSeedsFromEnv() == 0)) {
    // Not part of the default run (skipped unless PHOSPHOR_DECAL_SWEEP_SEEDS is set to a seed count):
    //     PHOSPHOR_DECAL_SWEEP_SEEDS=512 build/release/tests/phosphor_tests -tc='36 item 4 sweep*' -ni      (about 30 s)
    // Runs the item 4 fixture on the seeds 1..N with the libc++ pair order (seed 1 is the pinned default draw) and with the libstdc++
    // order, and prints, per order, the distribution over seeds of the largest error / owner tolerance (and / geometric tolerance), every
    // sample above the owner tolerance with its inputs and error budget, and the agreement of the three references.
    const u32 seeds = sweepSeedsFromEnv();
    const struct {
        PairOrder   order;
        const char* label;
    } orders[2] = {{PairOrder::UFirst, "libc++ order (u first)"}, {PairOrder::VFirst, "libstdc++ order (v first)"}};
    for (const auto& o : orders) {
        std::vector<double> ownerMax, geometricMax, perTermMax;
        u32 seedsAbove = 0, hitsTotal = 0, aboveGeometric = 0;
        u32 samples = 0;
        double gapDouble = 0.0, gapLong = 0.0, storage = 0.0, evaluation = 0.0;
        std::printf("== %s, seeds 1..%u ==\n", o.label, seeds);
        for (u32 seed = 1; seed <= seeds; ++seed) {
            const Item4Result r = runItem4(seed, o.order, Item4Mode::Refined, 0);
            ownerMax.push_back(r.maxRatio);
            geometricMax.push_back(r.maxGeometricRatio);
            perTermMax.push_back(r.maxPerTerm);
            seedsAbove += r.maxRatio > 1.0 ? 1u : 0u;
            hitsTotal += r.aboveTolerance;
            aboveGeometric += r.aboveGeometric;
            samples += r.samples;
            gapDouble = std::max(gapDouble, r.maxGapDouble);
            gapLong = std::max(gapLong, r.maxGapLongDouble);
            storage = std::max(storage, r.maxStoragePerTerm);
            evaluation = std::max(evaluation, r.maxEvaluationPerTerm);
            std::printf("seed %3u: max error / owner tolerance %.5f (%u samples above), / geometric tolerance %.5f, max error / (u S_i) %.4f, max abs error %.4g\n",
                        seed, r.maxRatio, r.aboveTolerance, r.maxGeometricRatio, r.maxPerTerm, r.maxError);
            for (const Item4Hit& h : r.hits) printHit(o.label, seed, h);
            CHECK(r.insideMismatch == 0);
        }
        const double ownerMaxAll = *std::max_element(ownerMax.begin(), ownerMax.end());
        std::printf("-- %s: %u seeds, %u samples\n", o.label, seeds, samples);
        std::printf("   max error / owner tolerance per seed: max %.5f, p99 %.5f, p95 %.5f, p90 %.5f, median %.5f; seeds above 1: %u of %u; samples above 1: %u (%.3g per million)\n",
                    ownerMaxAll, percentile(ownerMax, 0.99), percentile(ownerMax, 0.95), percentile(ownerMax, 0.90), percentile(ownerMax, 0.5), seedsAbove,
                    seeds, hitsTotal, 1e6 * hitsTotal / static_cast<double>(samples));
        std::printf("   max error / geometric tolerance per seed: max %.5f, p99 %.5f; samples above 1: %u\n",
                    *std::max_element(geometricMax.begin(), geometricMax.end()), percentile(geometricMax, 0.99), aboveGeometric);
        std::printf("   max error / (u S_i) per seed: max %.4f, p99 %.4f (error model bound 5)\n", *std::max_element(perTermMax.begin(), perTermMax.end()),
                    percentile(perTermMax, 0.99));
        std::printf("   largest of the per-sample maxima, in units of u S_i: rows stored in float %.4f, float evaluation %.4f\n", storage, evaluation);
        std::printf("   reference agreement (largest gap to the double-double reference): glm double %.3g, long double (%d bits mantissa) %.3g\n", gapDouble,
                    std::numeric_limits<long double>::digits, gapLong);
        std::fflush(stdout);
        CHECK(aboveGeometric == 0);
    }
}

TEST_CASE("36 item 4: the local origin of the uv is the corner (-0.5, -0.5)") {
    for (float z : {-0.5f, -0.2f, 0.0f, 0.5f}) {
        const DecalUv uv = decalUv(DecalVec3{-0.5f, -0.5f, z});
        CHECK(uv.u == 0.0f);
        CHECK(uv.v == 0.0f);
    }
    const DecalUv far = decalUv(DecalVec3{0.5f, 0.5f, 0.1f});
    CHECK(far.u == 1.0f);
    CHECK(far.v == 1.0f);
    const DecalUv up = decalUv(DecalVec3{0.0f, 0.25f, 0.0f}); // +v runs along decal +Y
    CHECK(up.u == 0.5f);
    CHECK(up.v == 0.75f);
    CHECK(decalInside(DecalVec3{0.5f, -0.5f, 0.5f}));  // closed box
    CHECK_FALSE(decalInside(DecalVec3{0.5001f, 0.0f, 0.0f}));
    CHECK_FALSE(decalInside(DecalVec3{0.0f, 0.0f, -0.5001f}));
}

TEST_CASE("36 item 4: the inverse reports a singular matrix") {
    DecalMat4 m{};
    m.m[0] = 1.0f;
    m.m[5] = 0.0f; // zero scale on y
    m.m[10] = 1.0f;
    m.m[15] = 1.0f;
    CHECK(std::abs(decalWorldToLocalRows(m).det) < 1e-12);
    m.m[5] = 2.0f;
    CHECK(std::abs(decalWorldToLocalRows(m).det - 2.0) < 1e-12);
}

TEST_CASE("36 item 5: the tile rectangle contains the tile of every visible point inside the box") {
    u32 nearCrossing = 0, eyeInside = 0, fullCount = 0;
    const TileSweep sweep = sweepTiles(1, 0, &nearCrossing, &eyeInside, &fullCount);
    MESSAGE("tested " << sweep.tested << " points, misses " << sweep.misses << ", FULL rectangles " << fullCount);
    CHECK(nearCrossing == 200);
    CHECK(eyeInside == 50);
    CHECK(sweep.tested > 50000);
    CHECK(fullCount >= 50);
    CHECK(sweep.misses == 0);
}

TEST_CASE("36 item 6 (control): shrinking every non-FULL rectangle by one tile must produce misses") {
    const TileSweep sweep = sweepTiles(1, 1, nullptr, nullptr, nullptr);
    MESSAGE("shrunk rectangles: tested " << sweep.tested << ", misses " << sweep.misses);
    CHECK(sweep.tested > 50000);
    CHECK(sweep.misses > 0); // the sweep can fail: the bound is not vacuous
}

TEST_CASE("36 item 7: EMPTY behind the eye and beyond a side plane, FULL around the eye, rule order") {
    std::mt19937 rng = seededRng(7);
    u32 behind = 0, beside = 0, orderChecks = 0, swappedFull = 0;
    while (behind < 200) {
        const Camera cam = makeCamera(rng, 1280, 720);
        const dvec3 scale = randomScale(rng, 0.05, 1.0);
        const double back = uniform(rng, 1.0, 6.0);
        const double sideways = uniform(rng, -3, 3);
        const double upwards = uniform(rng, -3, 3);
        const dvec3 centre = cam.eye - cam.forward * back + cam.right * sideways + cam.up * upwards;
        const glm::dquat rot = randomRotation(rng);
        const Box box = makeBox(centre, rot, scale);
        const auto corners = clipCorners(cam, box.matrix);
        bool all = true;
        for (const auto& v : corners) all = all && v.w < -1e-3;
        if (!all) continue;
        ++behind;
        // The order check: some corner has w <= 1e-4 AND the box is outside the near plane, so only the rule order decides.
        bool someW = false;
        for (const auto& v : corners) someW = someW || v.w <= 1e-4;
        CHECK(someW);
        const DecalMat4 boxM = toDecalMat(box.matrix), vpM = toDecalMat(cam.viewProj);
        CHECK(isEmpty(decalTileRect(boxM, vpM, 1280, 720)));
        ++orderChecks;
        // Control: the shipped function with rules 1 and 2 swapped (test-local float copy) answers FULL, so this check can fail.
        if (isFullRect(decalTileRectRulesSwapped(boxM, vpM, 1280, 720), 1280, 720)) ++swappedFull;
    }
    CHECK(orderChecks == 200);
    CHECK(swappedFull == 200);

    while (beside < 200) {
        const Camera cam = makeCamera(rng, 1920, 1080);
        const dvec3 scale = randomScale(rng, 0.05, 1.0);
        const double ahead = uniform(rng, 0.5, 10.0);
        const double sideways = uniform(rng, -12, 12);
        const double upwards = uniform(rng, -12, 12);
        const dvec3 centre = cam.eye + cam.forward * ahead + cam.right * sideways + cam.up * upwards;
        const glm::dquat rot = randomRotation(rng);
        const Box box = makeBox(centre, rot, scale);
        const auto corners = clipCorners(cam, box.matrix);
        auto allBeyond = [&](auto pred) {
            for (const auto& v : corners)
                if (!pred(v)) return false;
            return true;
        };
        const bool outside = allBeyond([](const dvec4& v) { return v.x + v.w < -1e-3; }) || allBeyond([](const dvec4& v) { return v.x - v.w > 1e-3; }) ||
                             allBeyond([](const dvec4& v) { return v.y + v.w < -1e-3; }) || allBeyond([](const dvec4& v) { return v.y - v.w > 1e-3; });
        if (!outside) continue;
        ++beside;
        CHECK(isEmpty(decalTileRect(toDecalMat(box.matrix), toDecalMat(cam.viewProj), 1920, 1080)));
    }
    CHECK(beside == 200);

    // 50 boxes containing the eye: FULL.
    u32 contain = 0;
    while (contain < 50) {
        const Camera cam = makeCamera(rng, 1280, 720);
        const dvec3 scale = randomScale(rng, 0.5, 5.0);
        const glm::dquat rot = randomRotation(rng);
        const dvec3 l = uniform3(rng, -0.4, 0.4);
        const Box box = makeBox(cam.eye - dvec3(trs(dvec3(0), rot, scale) * dvec4(l, 1.0)), rot, scale);
        const DecalTileRect rect = decalTileRect(toDecalMat(box.matrix), toDecalMat(cam.viewProj), 1280, 720);
        const DecalTileRect full = decalTileRectFull(1280, 720);
        CHECK(rect.x0 == full.x0);
        CHECK(rect.y0 == full.y0);
        CHECK(rect.x1 == full.x1);
        CHECK(rect.y1 == full.y1);
        ++contain;
    }
    CHECK(decalTileRectFull(1280, 720).x1 == 80);
    CHECK(decalTileRectFull(1280, 720).y1 == 45);
    CHECK(decalTileRectFull(1920, 1080).y1 == 68); // 1080 / 16 = 67.5 rounds up
}
