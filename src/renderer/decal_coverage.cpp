#include "renderer/decal_coverage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace phosphor {

namespace {

constexpr u32 kTile = 16;

// Pixel range [lo, hi] (inclusive) of one axis, clamped to the render area.
struct PixelRange {
    i64 lo = 0, hi = 0;
};

PixelRange clampRange(double lo, double hi, u32 extent) {
    const i64 last = static_cast<i64>(extent) - 1;
    const auto clampTo = [&](double v) { return static_cast<i64>(std::clamp(v, 0.0, static_cast<double>(last))); };
    return {clampTo(std::floor(lo) - 32.0), clampTo(std::ceil(hi) + 32.0)};
}

} // namespace

u64 decalCoverage(const GPUDecal& row, const DecalCoverageView& view, std::span<u8> tiles) {
    const u32 tilesX = (view.width + kTile - 1u) / kTile;
    const u32 tilesY = (view.height + kTile - 1u) / kTile;
    if (tiles.size() != static_cast<size_t>(tilesX) * tilesY)
        throw std::invalid_argument("decalCoverage: the tile array does not match the render size");
    if (view.width == 0 || view.height == 0) return 0;

    // decal_r(P) = dot(A_r, P) + b_r.
    std::array<std::array<double, 3>, 3> a{};
    std::array<double, 3> b{};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) a[r][c] = static_cast<double>(row.worldToDecal[4 * r + c]);
        b[r] = static_cast<double>(row.worldToDecal[4 * r + 3]);
    }
    glm::dmat3 aMat(1.0); // column-major: aMat[c][r] = a[r][c]
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 3; ++c) aMat[static_cast<int>(c)][static_cast<int>(r)] = a[r][c];
    const double det = glm::determinant(aMat);

    PixelRange xs{0, static_cast<i64>(view.width) - 1};
    PixelRange ys{0, static_cast<i64>(view.height) - 1};
    if (det != 0.0 && std::isfinite(det)) {
        const glm::dmat3 m = glm::inverse(aMat);
        bool behind = false;
        double minX = std::numeric_limits<double>::max(), maxX = std::numeric_limits<double>::lowest();
        double minY = minX, maxY = maxX;
        for (u32 i = 0; i < 8; ++i) {
            const glm::dvec3 local((i & 1u) != 0 ? 0.5 : -0.5, (i & 2u) != 0 ? 0.5 : -0.5, (i & 4u) != 0 ? 0.5 : -0.5);
            const glm::dvec3 world = m * (local - glm::dvec3(b[0], b[1], b[2]));
            const glm::dvec4 clip = view.viewProjection * glm::dvec4(world, 1.0);
            if (!(clip.w > 0.0)) {
                behind = true;
                break;
            }
            const double px = (clip.x / clip.w * 0.5 + 0.5) * static_cast<double>(view.width);
            const double py = (0.5 - clip.y / clip.w * 0.5) * static_cast<double>(view.height);
            minX = std::min(minX, px);
            maxX = std::max(maxX, px);
            minY = std::min(minY, py);
            maxY = std::max(maxY, py);
        }
        if (!behind && std::isfinite(minX) && std::isfinite(maxX) && std::isfinite(minY) && std::isfinite(maxY)) {
            xs = clampRange(minX, maxX, view.width);
            ys = clampRange(minY, maxY, view.height);
        }
    }

    const glm::dmat4 inverseViewProjection = glm::inverse(view.viewProjection);
    std::array<glm::dvec3, 3> planes{};
    std::array<double, 3> planeOffset{};
    for (size_t r = 0; r < 3; ++r) {
        planes[r] = glm::dvec3(a[r][0], a[r][1], a[r][2]);
        planeOffset[r] = glm::dot(planes[r], view.eye) + b[r];
    }

    u64 covered = 0;
    for (i64 y = ys.lo; y <= ys.hi; ++y) {
        const double yNdc = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(view.height);
        for (i64 x = xs.lo; x <= xs.hi; ++x) {
            const double xNdc = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(view.width) - 1.0;
            const glm::dvec4 h = inverseViewProjection * glm::dvec4(xNdc, yNdc, 0.0, 1.0);
            const glm::dvec3 d(h.x, h.y, h.z);
            double tEnter = -std::numeric_limits<double>::infinity();
            double tExit = std::numeric_limits<double>::infinity();
            bool miss = false;
            for (size_t r = 0; r < 3; ++r) {
                const double s = glm::dot(planes[r], d);
                if (std::abs(s) < 1e-300) {
                    if (std::abs(planeOffset[r]) > 0.5) {
                        miss = true;
                        break;
                    }
                    continue;
                }
                double t0 = (-0.5 - planeOffset[r]) / s;
                double t1 = (0.5 - planeOffset[r]) / s;
                if (t0 > t1) std::swap(t0, t1);
                tEnter = std::max(tEnter, t0);
                tExit = std::min(tExit, t1);
            }
            if (miss || !(tEnter <= tExit) || !(tExit > view.nearPlane)) continue;
            ++covered;
            const size_t tile = static_cast<size_t>(y / kTile) * tilesX + static_cast<size_t>(x / kTile);
            tiles[tile] = static_cast<u8>(1);
        }
    }
    return covered;
}

} // namespace phosphor
