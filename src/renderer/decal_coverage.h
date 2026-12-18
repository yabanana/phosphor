#pragma once

// F16.4 (ticket 37): the exact per-pixel coverage of one decal box, check (a) of `--debug-decals`.
//
// Written from the specification of the ticket, independent of the shared GPU/CPU maths of the mask kernels: this file and its
// source include none of that code and call none of its functions (a gate of the ticket scans both).  Double precision
// throughout.  Portable (phosphor_core), no Metal.

#include "core/types.h"
#include "renderer/gpu_types.h"

#include <glm/glm.hpp>

#include <span>

namespace phosphor {

/// The camera of a check: the (jittered) view-projection that rasterised the frame (reverse-Z infinite projection, NDC y up), the
/// camera position, the near plane and the render size.
struct DecalCoverageView {
    glm::dmat4 viewProjection{1.0};
    glm::dvec3 eye{0.0};
    double     nearPlane = 0.0;
    u32        width = 0, height = 0;
};

/// The pixels of the render area whose centre ray meets the box of `row` with a ray parameter beyond the near plane.  The pixel
/// centre (x + 0.5, y + 0.5) has the NDC coordinates (2 (x + 0.5) / width - 1, 1 - 2 (y + 0.5) / height); its world-space ray is
/// the direction xyz of inverse(viewProjection) * (x_ndc, y_ndc, 0, 1) from `eye` (NDC depth 0 is the plane at infinity, so the
/// ray parameter is the view depth).  The box is the unit cube [-0.5, 0.5]^3 of the row's inverse affine map; each pixel is tested
/// by the slab method against the three row planes.
///
/// Candidate pixels: the whole render area when a box corner has w <= 0 or the row is singular, else the pixel rectangle of the
/// eight projected corners grown by 32 pixels (clamped).  Sets tiles[ty * tilesX + tx] = 1 (tiles of 16 x 16 pixels,
/// tilesX = ceil(width / 16)) for every tile that holds a covered pixel centre and returns the number of covered pixel centres.
/// Throws std::invalid_argument when `tiles` does not hold ceil(width / 16) * ceil(height / 16) entries.
u64 decalCoverage(const GPUDecal& row, const DecalCoverageView& view, std::span<u8> tiles);

} // namespace phosphor
