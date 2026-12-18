#include "renderer/decal_mask.h"

#include "renderer/decal_coverage.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace phosphor {

namespace {

glm::dmat4 toDouble(const std::array<float, 16>& m) {
    glm::dmat4 out(1.0);
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) out[static_cast<int>(c)][static_cast<int>(r)] = static_cast<double>(m[c * 4 + r]);
    return out;
}

DecalMat4 toDecalMat(const std::array<float, 16>& m) {
    DecalMat4 out{};
    for (size_t i = 0; i < 16; ++i) out.m[i] = m[i];
    return out;
}

u32 tileCount(u32 pixels) { return (pixels + DECAL_TILE - 1u) / DECAL_TILE; }

bool rectHas(const DecalTileRect& r, u32 tx, u32 ty) { return tx >= r.x0 && tx < r.x1 && ty >= r.y0 && ty < r.y1; }

} // namespace

GPUDecalFrame decalFrameBlock(const DecalFrameInputs& in) {
    GPUDecalFrame block{};
    block.decals    = in.rowsAddress;
    block.tileMasks = in.masksAddress;
    block.count     = in.count;
    block.tilesX    = tileCount(in.width);
    block.tilesY    = tileCount(in.height);
    block.flags     = (in.corruptMask ? DECAL_FRAME_FLAG_CORRUPT_MASK : 0u) | (in.historyKey ? DECAL_FRAME_FLAG_HISTORY_KEY : 0u) |
                      (in.slotTest ? DECAL_FRAME_FLAG_SLOT_TEST : 0u);
    block.width     = in.width;
    block.height    = in.height;
    block.mipScale  = std::exp2(in.mipBias);
    const DecalRayBasis ray = decalRayBasis(glm::inverse(toDouble(in.viewProjection)), in.width, in.height);
    for (size_t i = 0; i < 3; ++i) {
        block.ray00[i] = ray.ray00[i];
        block.rayDx[i] = ray.rayDx[i];
        block.rayDy[i] = ray.rayDy[i];
    }
    return block;
}

DecalReadbackLayout decalReadbackLayout(u32 capacityWords) {
    DecalReadbackLayout layout;
    layout.masksOffset   = 0;
    layout.rectsOffset   = static_cast<u64>(capacityWords) * 4u;
    layout.counterOffset = layout.rectsOffset + static_cast<u64>(DECAL_MAX) * sizeof(DecalTileRect);
    layout.bytes         = layout.counterOffset + static_cast<u64>(DECAL_COUNTER_WORDS) * 4u;
    return layout;
}

DecalGraphRefs addDecalMaskPasses(rg::RenderGraph& graph, const DecalGraphShape& shape, rg::ExecuteFn mask, rg::ExecuteFn snapshot,
                                  rg::ExecuteFn rows) {
    DecalGraphRefs refs;
    if (!shape.present) return refs;
    refs.masks    = graph.importBuffer("Decal tile masks", {shape.maskBytes}, rg::ImportPerFrame);
    refs.rects    = graph.importBuffer("Decal tile rects", {shape.rectBytes}, rg::ImportPerFrame);
    refs.counters = graph.importBuffer("Decal counters", {shape.counterBytes}, rg::ImportPerFrame | rg::ImportOutput);
    if (shape.rows) { // F16 ticket 41: "Decal rows" resolves the attached rows before the masks are built from them
        refs.resolved = graph.importBuffer("Decal rows (resolved)", {shape.resolvedBytes}, rg::ImportPerFrame);
        graph.addPass(
            std::string(f16::pass::kDecalRows), rg::PassType::Compute,
            [&](rg::PassBuilder& b) {
                if (shape.sceneData.valid()) b.read(shape.sceneData, rg::Usage::ShaderRead, rg::StageDispatch);
                refs.resolved = b.write(refs.resolved, rg::Usage::ShaderWrite, rg::StageDispatch);
                refs.counters = b.write(refs.counters, rg::Usage::ShaderWrite, rg::StageDispatch);
                b.setProfileShaders("decal_rows_resolve");
            },
            std::move(rows));
    }
    graph.addPass(
        std::string(f16::pass::kDecalTileMask), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            if (refs.resolved.valid()) b.read(refs.resolved, rg::Usage::ShaderRead, rg::StageDispatch); // F16 ticket 41
            refs.rects   = b.write(refs.rects, rg::Usage::ShaderWrite, rg::StageDispatch);
            refs.masks    = b.write(refs.masks, rg::Usage::ShaderWrite, rg::StageDispatch);
            refs.counters = b.write(refs.counters, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setProfileShaders("decal_rects,decal_tile_mask");
        },
        std::move(mask));
    if (shape.snapshot) {
        refs.readback = graph.importBuffer("Decal mask readback", {shape.readbackBytes}, rg::ImportPerFrame | rg::ImportOutput);
        if (refs.resolved.valid()) refs.rowsReadback = graph.importBuffer("Decal rows readback", {shape.rowsReadbackBytes}, rg::ImportPerFrame | rg::ImportOutput);
        graph.addPass(
            std::string(f16::pass::kDecalMaskSnapshot), rg::PassType::Blit,
            [&](rg::PassBuilder& b) {
                b.read(refs.masks, rg::Usage::CopySrc, rg::StageBlit);
                b.read(refs.rects, rg::Usage::CopySrc, rg::StageBlit);
                b.read(refs.counters, rg::Usage::CopySrc, rg::StageBlit);
                if (refs.resolved.valid()) {
                    b.read(refs.resolved, rg::Usage::CopySrc, rg::StageBlit);
                    refs.rowsReadback = b.write(refs.rowsReadback, rg::Usage::CopyDst, rg::StageBlit);
                }
                refs.readback = b.write(refs.readback, rg::Usage::CopyDst, rg::StageBlit);
            },
            std::move(snapshot));
    }
    return refs;
}

void decalMasksOnCpu(std::span<const GPUDecal> rows, const std::array<float, 16>& viewProjection, u32 width, u32 height, bool corruptMask,
                     std::span<DecalTileRect> rects, std::span<u32> masks, u32& counter) {
    if (rects.size() != DECAL_MAX) throw std::invalid_argument("decalMasksOnCpu: the rectangle span must hold DECAL_MAX entries");
    if (masks.size() != decalMaskWords(width, height)) throw std::invalid_argument("decalMasksOnCpu: the mask span does not match the render size");
    const DecalMat4 viewProj = toDecalMat(viewProjection);
    const u32 count = static_cast<u32>(std::min<size_t>(rows.size(), DECAL_MAX));
    // decal_rects
    for (u32 i = 0; i < DECAL_MAX; ++i)
        rects[i] = i < count ? decalTileRect(decalBoxToWorld(rows[i]), viewProj, width, height) : decalTileRectEmpty();
    // decal_tile_mask
    const u32 tilesX = tileCount(width), tilesY = tileCount(height);
    counter = 0;
    for (u32 ty = 0; ty < tilesY; ++ty) {
        for (u32 tx = 0; tx < tilesX; ++tx) {
            const u32 index = ty * tilesX + tx;
            DecalMaskPair m = decalTileMaskOf(rects.data(), count, tx, ty);
            if (corruptMask) m = decalCorruptMask(index, m);
            const size_t word = static_cast<size_t>(DECAL_MASK_WORDS) * static_cast<size_t>(index);
            masks[word]      = m.lo;
            masks[word + 1u] = m.hi;
            if ((m.lo | m.hi) != 0u) ++counter;
        }
    }
}

bool decalBandContains(const DecalTileRect& r, u32 tx, u32 ty) {
    if (r.x1 <= r.x0 || r.y1 <= r.y0) return false;
    const i64 x = tx, y = ty;
    const i64 x0 = r.x0, y0 = r.y0, x1 = r.x1, y1 = r.y1;
    const bool outer = x >= x0 - 1 && x < x1 + 1 && y >= y0 - 1 && y < y1 + 1;
    const bool inner = x >= x0 + 2 && x < x1 - 2 && y >= y0 + 2 && y < y1 - 2;
    return outer && !inner;
}

bool DecalCheckResult::pass() const { return missing == 0 && outsideBand == 0 && counter == nonZeroTiles; }

DecalCheckResult checkDecalMasks(const DecalCheckInput& in) {
    if (in.masks.size() != decalMaskWords(in.width, in.height)) throw std::invalid_argument("checkDecalMasks: the masks do not match the render size");
    const u32 tilesX = tileCount(in.width), tilesY = tileCount(in.height);
    const size_t tiles = static_cast<size_t>(tilesX) * tilesY;
    const u32 rows = static_cast<u32>(std::min<size_t>(in.rows.size(), DECAL_MAX));

    DecalCheckResult result;
    result.counter = in.counter;
    const auto bitSet = [&](size_t tile, u32 row) {
        const u32 word = in.masks[DECAL_MASK_WORDS * tile + (row >= 32u ? 1u : 0u)];
        return ((word >> (row & 31u)) & 1u) != 0u;
    };

    // (c) the non-zero tiles, and every bit of a row that does not exist.
    for (size_t t = 0; t < tiles; ++t) {
        const u32 lo = in.masks[DECAL_MASK_WORDS * t], hi = in.masks[DECAL_MASK_WORDS * t + 1u];
        if ((lo | hi) != 0u) ++result.nonZeroTiles;
        for (u32 row = rows; row < DECAL_MAX; ++row)
            if (bitSet(t, row)) ++result.outsideBand;
    }

    DecalCoverageView view;
    view.viewProjection = toDouble(in.viewProjection);
    view.eye            = glm::dvec3(static_cast<double>(in.eye[0]), static_cast<double>(in.eye[1]), static_cast<double>(in.eye[2]));
    view.nearPlane      = static_cast<double>(in.nearPlane);
    view.width          = in.width;
    view.height         = in.height;
    const DecalMat4 viewProj = toDecalMat(in.viewProjection);

    std::vector<u8> covered(tiles);
    for (u32 row = 0; row < rows; ++row) {
        // (a) every tile that holds a covered pixel centre carries the bit.
        std::fill(covered.begin(), covered.end(), static_cast<u8>(0));
        (void)decalCoverage(in.rows[row], view, covered);
        for (size_t t = 0; t < tiles; ++t)
            if (covered[t] != 0 && !bitSet(t, row)) ++result.missing;
        // (b) the CPU twin, compared outside the margin band.
        const DecalTileRect twin = decalTileRect(decalBoxToWorld(in.rows[row]), viewProj, in.width, in.height);
        for (u32 ty = 0; ty < tilesY; ++ty) {
            for (u32 tx = 0; tx < tilesX; ++tx) {
                const size_t t = static_cast<size_t>(ty) * tilesX + tx;
                if (bitSet(t, row) == rectHas(twin, tx, ty)) continue;
                if (decalBandContains(twin, tx, ty))
                    ++result.band;
                else
                    ++result.outsideBand;
            }
        }
    }
    return result;
}

std::string formatDecalCheck(u64 frame, const DecalCheckResult& r) {
    return "DECALS check frame " + std::to_string(frame) + " | " + (r.pass() ? "PASS" : "FAIL") + " missing " + std::to_string(r.missing) +
           " outside-band " + std::to_string(r.outsideBand) + " band " + std::to_string(r.band) + " counter " + std::to_string(r.counter) +
           " nonzero " + std::to_string(r.nonZeroTiles);
}

std::string formatDecalAbsent(u64 frame) { return "DECALS check frame " + std::to_string(frame) + " | absent"; }

namespace {

// F16 ticket 41: the twin of one row of decal_rows_resolve (one GPUInstance copy on the stack per attached row).
GPUDecal resolveOneRow(const GPUDecal& row, std::span<const GPUInstance> instances, std::span<const float> worlds, bool& rejected) {
    rejected = false;
    if ((row.flags & DECAL_FLAG_ATTACHED) == 0u) return row;
    const size_t slot = row.instanceSlot;
    const size_t first = slot * 16u;
    if (slot >= instances.size() || first + 16u > worlds.size())
        throw std::logic_error("decal rows: an attached row names a slot outside the instance or world arrays");
    GPUInstance instance = instances[slot];
    std::copy_n(worlds.begin() + static_cast<std::ptrdiff_t>(first), 16, instance.modelMatrix);
    const DecalResolvedRow resolved = decalResolveRow(row, instance);
    rejected = resolved.rejected != 0u;
    return resolved.row;
}

} // namespace

u32 decalResolveRowsOnCpu(std::span<const GPUDecal> rows, std::span<const GPUInstance> instances, std::span<const float> worlds,
                          std::span<GPUDecal> out) {
    if (out.size() != rows.size()) throw std::invalid_argument("decalResolveRowsOnCpu: the output span must match the rows");
    u32 rejected = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        bool rowRejected = false;
        out[i] = resolveOneRow(rows[i], instances, worlds, rowRejected);
        rejected += rowRejected ? 1u : 0u;
    }
    return rejected;
}

DecalRowsCheck checkDecalRows(std::span<const GPUDecal> uploaded, std::span<const GPUDecal> resolved, std::span<const GPUInstance> instances,
                              std::span<const float> worlds, u32 counter) {
    if (uploaded.size() != resolved.size()) throw std::invalid_argument("checkDecalRows: the spans differ in size");
    DecalRowsCheck result;
    result.counter = counter;
    constexpr size_t kMatrixBytes = 12u * sizeof(float);
    for (size_t i = 0; i < uploaded.size(); ++i) {
        bool rejected = false;
        const GPUDecal twin = resolveOneRow(uploaded[i], instances, worlds, rejected);
        const bool attached = (uploaded[i].flags & DECAL_FLAG_ATTACHED) != 0u;
        result.attached += attached ? 1u : 0u;
        result.rejected += rejected ? 1u : 0u;
        bool match = false;
        if (attached && !rejected) {
            match = std::memcmp(reinterpret_cast<const char*>(&twin) + kMatrixBytes, reinterpret_cast<const char*>(&resolved[i]) + kMatrixBytes,
                                sizeof(GPUDecal) - kMatrixBytes) == 0;
            for (size_t k = 0; match && k < 12u; ++k) {
                const double want = static_cast<double>(twin.worldToDecal[k]);
                const double got = static_cast<double>(resolved[i].worldToDecal[k]);
                match = std::fabs(got - want) <= 1e-5 * std::max(1.0, std::fabs(want));
            }
        } else {
            match = std::memcmp(&twin, &resolved[i], sizeof(GPUDecal)) == 0;
        }
        result.mismatched += match ? 0u : 1u;
    }
    return result;
}

std::string formatDecalRowsCheck(u64 frame, const DecalRowsCheck& r) {
    return "DECALS rows frame " + std::to_string(frame) + " | " + (r.pass() ? "PASS" : "FAIL") + " attached " + std::to_string(r.attached) +
           " mismatched " + std::to_string(r.mismatched) + " rejected " + std::to_string(r.rejected) + " counter " + std::to_string(r.counter);
}

} // namespace phosphor
