#pragma once

// ---------------------------------------------------------------------------
// F16.4 (ticket 36) -- decal projection maths shared by C++ (renderer/decal_scene.cpp, the unit tests) and MSL (first
// shader consumer: ticket 37).  Scalars only, no glm.  The conventions of cull_math.h apply: every function starts with
// PHOSPHOR_FP_STRICT (no FMA, no reassociation) and the host never assumes bit equality at a decision boundary (the GPU may
// still reassociate; the tile rectangle divides by w, so a GPU/CPU comparison keeps a one-tile margin band at the rectangle
// borders).
//
// Box: the unit cube [-0.5, 0.5]^3 in decal space; GPUDecal::worldToDecal holds the three rows of the inverse affine matrix
// of the box, decal_r = dot(row_r.xyz, P) + row_r.w.  The decal projects along its local Z; uv = decal.xy + 0.5 (the engine's
// top-left UV origin: +v runs along decal +Y).
//
// Tile rectangle (decalTileRect), the three rules in THIS order:
//   1 EMPTY when the eight clip-space corners all lie outside one of the five homogeneous frustum planes (left x >= -w,
//     right x <= w, bottom y >= -w, top y <= w, near w >= z: the reverse-Z infinite projection's near plane, z_clip = near),
//     tested without division, so it is valid for corners with w <= 0 (behind the eye).  The box is the convex hull of its
//     corners: all corners outside one half-space puts the whole box outside.
//   2 Otherwise FULL (every tile of the viewport) when any corner has w <= DECAL_W_EPS (the box crosses the eye plane).
//   3 Otherwise the screen bounding rectangle of the eight projected corners, padded by one pixel, in tiles, clamped to the
//     viewport.
// Rule 1 comes before rule 2: a box behind the eye has every corner at w <= DECAL_W_EPS AND outside the near plane.
// Pixel convention: NDC y up, pixel (0, 0) at the top left: px = (x/w * 0.5 + 0.5) W, py = (0.5 - y/w * 0.5) H.
//
// First MSL consumer: shaders/decals.metal (ticket 37).
//
// F16 ticket 39: decalFacingNormal / decalPositionGradients / decalUvGradients give the analytic per-pixel UV gradients of a decal from the
// ray basis of the frame block and the plane of the geometric normal; no raster derivative is used anywhere in this header.
//
// F16 ticket 41 adds the attached-row resolve (first MSL consumer: decal_rows_resolve in shaders/decals.metal; CPU twin
// decalResolveRowsOnCpu, renderer/decal_mask.h).
//
// F16 ticket 40 adds decalAxis, decalNormalGradient and decalProjectGradient (the decal normal as a volume gradient, decision 09).
// ---------------------------------------------------------------------------

#include "renderer/cull_math.h"

// cull_math.h undefines its function-linkage and address-space macros at its end (the FP_STRICT / SQRT / MAX / ABS macros stay),
// so this header defines its own with the same meaning and undefines them at its end.
#ifdef __METAL_VERSION__
#define DECAL_FN static __attribute__((unused))
#define DECAL_DEV device
#define DECAL_FLOOR(x) metal::floor(x)
#else
#define DECAL_FN inline
#define DECAL_DEV
#define DECAL_FLOOR(x) std::floor(x)
#endif

namespace phosphor {

/// Corners with a clip w at or below this value put the box on the eye plane (rule 2).
PHOSPHOR_GPU_CONSTANT float DECAL_W_EPS = 1.0e-4f;

/// `--debug-decals-corrupt mask` (ticket 37): the non-zero masks of the tiles whose linear index is a multiple of this lose a bit.
PHOSPHOR_GPU_CONSTANT u32 DECAL_CORRUPT_TILE_STRIDE = 7u;

struct DecalVec3 {
    float x, y, z;
};

struct DecalUv {
    float u, v;
};

/// Column-major 4x4 matrix (the layout of glm::mat4 and of the engine's matrices), by value so it works in every address space.
struct DecalMat4 {
    float m[16];
};

/// Tile ranges [x0, x1) x [y0, y1); empty when x1 <= x0 or y1 <= y0.
struct DecalTileRect {
    u32 x0, y0, x1, y1;
};

/// The 64-bit mask of one tile: low word = rows 0-31, high word = rows 32-63.
struct DecalMaskPair {
    u32 lo, hi;
};

/// Decal-space coordinates of the world position `p`.
DECAL_FN DecalVec3 decalLocal(const DECAL_DEV GPUDecal& d, DecalVec3 p) {
    PHOSPHOR_FP_STRICT
    DecalVec3 c;
    c.x = d.worldToDecal[0] * p.x + d.worldToDecal[1] * p.y + d.worldToDecal[2] * p.z + d.worldToDecal[3];
    c.y = d.worldToDecal[4] * p.x + d.worldToDecal[5] * p.y + d.worldToDecal[6] * p.z + d.worldToDecal[7];
    c.z = d.worldToDecal[8] * p.x + d.worldToDecal[9] * p.y + d.worldToDecal[10] * p.z + d.worldToDecal[11];
    return c;
}

/// Closed box test: |c| <= 0.5 on the three axes.
DECAL_FN bool decalInside(DecalVec3 c) {
    PHOSPHOR_FP_STRICT
    return PHOSPHOR_ABS(c.x) <= 0.5f && PHOSPHOR_ABS(c.y) <= 0.5f && PHOSPHOR_ABS(c.z) <= 0.5f;
}

/// uv = decal.xy + 0.5.
DECAL_FN DecalUv decalUv(DecalVec3 c) {
    PHOSPHOR_FP_STRICT
    DecalUv uv;
    uv.u = c.x + 0.5f;
    uv.v = c.y + 0.5f;
    return uv;
}

DECAL_FN DecalTileRect decalTileRectEmpty() {
    PHOSPHOR_FP_STRICT
    DecalTileRect r;
    r.x0 = 0u;
    r.y0 = 0u;
    r.x1 = 0u;
    r.y1 = 0u;
    return r;
}

/// Every tile of a `width` x `height` viewport (tiles of DECAL_TILE pixels).
DECAL_FN DecalTileRect decalTileRectFull(u32 width, u32 height) {
    PHOSPHOR_FP_STRICT
    DecalTileRect r;
    r.x0 = 0u;
    r.y0 = 0u;
    r.x1 = (width + DECAL_TILE - 1u) / DECAL_TILE;
    r.y1 = (height + DECAL_TILE - 1u) / DECAL_TILE;
    return r;
}

/// Conservative tile rectangle of the box `boxToWorld` (the unit cube [-0.5, 0.5]^3 transformed) under the column-major
/// view-projection `viewProj` (reverse-Z infinite projection) for a `width` x `height` viewport; the rules are in the header
/// comment.  A bound, not the exact footprint.
DECAL_FN DecalTileRect decalTileRect(DecalMat4 boxToWorld, DecalMat4 viewProj, u32 width, u32 height) {
    PHOSPHOR_FP_STRICT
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

    // Rule 1: all eight corners outside one homogeneous plane (no division).
    u32 outLeft = 0u, outRight = 0u, outBottom = 0u, outTop = 0u, outNear = 0u;
    for (u32 i = 0u; i < 8u; ++i) {
        outLeft += cx[i] < -cw[i] ? 1u : 0u;
        outRight += cx[i] > cw[i] ? 1u : 0u;
        outBottom += cy[i] < -cw[i] ? 1u : 0u;
        outTop += cy[i] > cw[i] ? 1u : 0u;
        outNear += cw[i] < cz[i] ? 1u : 0u;
    }
    if (outLeft == 8u || outRight == 8u || outBottom == 8u || outTop == 8u || outNear == 8u) return decalTileRectEmpty();

    // Rule 2: a corner on or behind the eye plane makes the projection unusable: every tile.
    for (u32 i = 0u; i < 8u; ++i) {
        if (cw[i] <= DECAL_W_EPS) return decalTileRectFull(width, height);
    }

    // Rule 3: bounding rectangle of the projected corners, one pixel of padding, in tiles, clamped to the viewport.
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
    float tx0 = DECAL_FLOOR((minX - 1.0f) / tile);
    float ty0 = DECAL_FLOOR((minY - 1.0f) / tile);
    float tx1 = DECAL_FLOOR((maxX + 1.0f) / tile) + 1.0f;
    float ty1 = DECAL_FLOOR((maxY + 1.0f) / tile) + 1.0f;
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

/// The box matrix (column-major, the unit cube [-0.5, 0.5]^3 to world) of a row: the inverse of the row's affine map, in float, by the
/// adjugate (the formulas of decalWorldToLocalRows).  Used by the rectangle kernel and its CPU twin, which hold only the rows.
DECAL_FN DecalMat4 decalBoxToWorld(const DECAL_DEV GPUDecal& d) {
    PHOSPHOR_FP_STRICT
    const float a00 = d.worldToDecal[0], a01 = d.worldToDecal[1], a02 = d.worldToDecal[2];
    const float a10 = d.worldToDecal[4], a11 = d.worldToDecal[5], a12 = d.worldToDecal[6];
    const float a20 = d.worldToDecal[8], a21 = d.worldToDecal[9], a22 = d.worldToDecal[10];
    const float b0 = d.worldToDecal[3], b1 = d.worldToDecal[7], b2 = d.worldToDecal[11];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    const float inv = 1.0f / det;
    const float i00 = c00 * inv, i01 = (a02 * a21 - a01 * a22) * inv, i02 = (a01 * a12 - a02 * a11) * inv;
    const float i10 = c01 * inv, i11 = (a00 * a22 - a02 * a20) * inv, i12 = (a02 * a10 - a00 * a12) * inv;
    const float i20 = c02 * inv, i21 = (a01 * a20 - a00 * a21) * inv, i22 = (a00 * a11 - a01 * a10) * inv;
    DecalMat4 m;
    m.m[0] = i00;
    m.m[1] = i10;
    m.m[2] = i20;
    m.m[3] = 0.0f;
    m.m[4] = i01;
    m.m[5] = i11;
    m.m[6] = i21;
    m.m[7] = 0.0f;
    m.m[8] = i02;
    m.m[9] = i12;
    m.m[10] = i22;
    m.m[11] = 0.0f;
    m.m[12] = -(i00 * b0 + i01 * b1 + i02 * b2);
    m.m[13] = -(i10 * b0 + i11 * b1 + i12 * b2);
    m.m[14] = -(i20 * b0 + i21 * b1 + i22 * b2);
    m.m[15] = 1.0f;
    return m;
}

/// The mask of the tile (tx, ty): bit i is set when row i's tile rectangle holds the tile; only the first DECAL_MAX rectangles are
/// read.  Integer only.
DECAL_FN DecalMaskPair decalTileMaskOf(const DECAL_DEV DecalTileRect* rects, u32 count, u32 tx, u32 ty) {
    PHOSPHOR_FP_STRICT
    DecalMaskPair m;
    m.lo = 0u;
    m.hi = 0u;
    const u32 n = count < DECAL_MAX ? count : DECAL_MAX;
    for (u32 i = 0u; i < n; ++i) {
        const DecalTileRect r = rects[i];
        if (tx >= r.x0 && tx < r.x1 && ty >= r.y0 && ty < r.y1) {
            if (i < 32u)
                m.lo |= 1u << i;
            else
                m.hi |= 1u << (i - 32u);
        }
    }
    return m;
}

/// The `--debug-decals-corrupt mask` control: the mask of every tile whose linear index is a multiple of DECAL_CORRUPT_TILE_STRIDE
/// loses its lowest set bit (of the low word, else of the high word); the other masks are unchanged.  Deterministic, so the parallel
/// kernel and its CPU mirror agree.
DECAL_FN DecalMaskPair decalCorruptMask(u32 tileIndex, DecalMaskPair m) {
    PHOSPHOR_FP_STRICT
    if (tileIndex % DECAL_CORRUPT_TILE_STRIDE != 0u) return m;
    if (m.lo != 0u)
        m.lo &= m.lo - 1u;
    else if (m.hi != 0u)
        m.hi &= m.hi - 1u;
    return m;
}

/// F16 ticket 39: |n . D| below this fraction of |D| (n the unit normal, D = P - eye) is a grazing view of the plane.
PHOSPHOR_GPU_CONSTANT float DECAL_GRAZING_COS = 1.0e-4f;

/// F16 ticket 39: the world-position gradients per pixel of the surface a pixel shows.
struct DecalPositionGradients {
    DecalVec3 dPdx, dPdy; // d(world position) per pixel along +x and +y (y down); zero when grazing
    DecalVec3 normal;     // the unit geometric normal facing the eye (dot(normal, P - eye) <= 0); zero for a degenerate input
    u32       grazing;    // 1: no usable plane (grazing view, zero or non-finite normal, P at the eye)
};

/// F16 ticket 39: the UV gradients of one decal per pixel (mipScale included).
struct DecalUvGradients {
    DecalUv dx, dy;
};

DECAL_FN float decalDot(DecalVec3 a, DecalVec3 b) {
    PHOSPHOR_FP_STRICT
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/// F16 ticket 39 (ticket 38c R4): `n` scaled to unit length and flipped to face the eye (dot(result, d) <= 0, d = P - eye); (0, 0, 0)
/// when |n| is 0 or (on the CPU; the fast module keeps nnan / ninf) not finite.  The resolve's cross(w1 - w0, w2 - w0) and the raster
/// cross(dfdx, dfdy) give the same normal.
DECAL_FN DecalVec3 decalFacingNormal(DecalVec3 n, DecalVec3 d) {
    PHOSPHOR_FP_STRICT
    DecalVec3 out;
    out.x = 0.0f;
    out.y = 0.0f;
    out.z = 0.0f;
    const float len = PHOSPHOR_SQRT(decalDot(n, n));
    if (!(len > 0.0f && len <= 3.0e38f)) return out;
    const float inv = (decalDot(n, d) > 0.0f ? -1.0f : 1.0f) / len;
    out.x = n.x * inv;
    out.y = n.y * inv;
    out.z = n.z * inv;
    return out;
}

/// F16 ticket 39: the gradients of the plane through `p` with normal `ng` (any length, any orientation) seen through 02's pixel-centre
/// rays r = ray00 + px rayDx + py rayDy (no half-pixel term), D = p - eye, n = decalFacingNormal(ng, D):
///   s = (D . r) / (r . r),  dP/dx = s rayDx - D (n . (s rayDx)) / (n . D),  the same for y.
/// Grazing (gradients zero, `grazing` 1) unless |D| > 0 and |n . D| >= DECAL_GRAZING_COS |D| (a zero normal is grazing; a non-finite one
/// too on the CPU - the fast decal module keeps nnan / ninf, so on the GPU the inputs are finite by construction, never tested there).
/// No raster derivative is used anywhere in these functions.
DECAL_FN DecalPositionGradients decalPositionGradients(DecalVec3 p, DecalVec3 ng, u32 px, u32 py, DecalVec3 eye, DecalVec3 ray00,
                                                       DecalVec3 rayDx, DecalVec3 rayDy) {
    PHOSPHOR_FP_STRICT
    DecalPositionGradients g;
    g.dPdx.x = 0.0f;
    g.dPdx.y = 0.0f;
    g.dPdx.z = 0.0f;
    g.dPdy = g.dPdx;
    g.grazing = 1u;
    DecalVec3 d;
    d.x = p.x - eye.x;
    d.y = p.y - eye.y;
    d.z = p.z - eye.z;
    g.normal = decalFacingNormal(ng, d);
    const float lenD = PHOSPHOR_SQRT(decalDot(d, d));
    const float nd = decalDot(g.normal, d);
    if (!(lenD > 0.0f && PHOSPHOR_ABS(nd) >= DECAL_GRAZING_COS * lenD)) return g;
    const float fx = static_cast<float>(px);
    const float fy = static_cast<float>(py);
    DecalVec3 r;
    r.x = ray00.x + fx * rayDx.x + fy * rayDy.x;
    r.y = ray00.y + fx * rayDx.y + fy * rayDy.y;
    r.z = ray00.z + fx * rayDx.z + fy * rayDy.z;
    const float s = decalDot(d, r) / decalDot(r, r);
    DecalVec3 ax, ay;
    ax.x = s * rayDx.x;
    ax.y = s * rayDx.y;
    ax.z = s * rayDx.z;
    ay.x = s * rayDy.x;
    ay.y = s * rayDy.y;
    ay.z = s * rayDy.z;
    const float kx = decalDot(g.normal, ax) / nd;
    const float ky = decalDot(g.normal, ay) / nd;
    g.dPdx.x = ax.x - d.x * kx;
    g.dPdx.y = ax.y - d.y * kx;
    g.dPdx.z = ax.z - d.z * kx;
    g.dPdy.x = ay.x - d.x * ky;
    g.dPdy.y = ay.y - d.y * ky;
    g.dPdy.z = ay.z - d.z * ky;
    g.grazing = 0u;
    return g;
}

/// F16 ticket 39: the UV gradients of row `d`: (row0.xyz . dP, row1.xyz . dP) x mipScale (uv = decal.xy + 0.5: the translation drops out);
/// one box per pixel, dx = (1, 0) and dy = (0, 1) WITHOUT mipScale (the coarsest level of a square texture), when `g` is grazing.
DECAL_FN DecalUvGradients decalUvGradients(const DECAL_DEV GPUDecal& d, DecalPositionGradients g, float mipScale) {
    PHOSPHOR_FP_STRICT
    DecalUvGradients out;
    out.dx.u = 1.0f;
    out.dx.v = 0.0f;
    out.dy.u = 0.0f;
    out.dy.v = 1.0f;
    if (g.grazing != 0u) return out;
    out.dx.u = (d.worldToDecal[0] * g.dPdx.x + d.worldToDecal[1] * g.dPdx.y + d.worldToDecal[2] * g.dPdx.z) * mipScale;
    out.dx.v = (d.worldToDecal[4] * g.dPdx.x + d.worldToDecal[5] * g.dPdx.y + d.worldToDecal[6] * g.dPdx.z) * mipScale;
    out.dy.u = (d.worldToDecal[0] * g.dPdy.x + d.worldToDecal[1] * g.dPdy.y + d.worldToDecal[2] * g.dPdy.z) * mipScale;
    out.dy.v = (d.worldToDecal[4] * g.dPdy.x + d.worldToDecal[5] * g.dPdy.y + d.worldToDecal[6] * g.dPdy.z) * mipScale;
    return out;
}

/// F16 ticket 41: the six DECAL_CHANNEL_* bits (decalResolveRow clears them on a rejected row).
PHOSPHOR_GPU_CONSTANT u32 DECAL_CHANNELS_ALL = 63u;

/// F16 ticket 41: three affine rows (the layout of GPUDecal::worldToDecal) and, for an inverse, the determinant of the inverted matrix.
struct DecalAffine {
    float r[12];
    float det;
};

/// F16 ticket 41: the inverse of the affine part of the column-major matrix `m` as three rows, in float by the adjugate (the formulas of
/// decalWorldToLocalRows), and the determinant of its 3x3 part.  The rows are zero when !(|det| >= 1e-12).
DECAL_FN DecalAffine decalInverseAffine(DecalMat4 m) {
    PHOSPHOR_FP_STRICT
    const float a00 = m.m[0], a10 = m.m[1], a20 = m.m[2];
    const float a01 = m.m[4], a11 = m.m[5], a21 = m.m[6];
    const float a02 = m.m[8], a12 = m.m[9], a22 = m.m[10];
    const float tx = m.m[12], ty = m.m[13], tz = m.m[14];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    DecalAffine out;
    for (u32 k = 0; k < 12u; ++k) out.r[k] = 0.0f;
    out.det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(PHOSPHOR_ABS(out.det) >= 1.0e-12f)) return out;
    const float inv = 1.0f / out.det;
    const float i00 = c00 * inv, i01 = (a02 * a21 - a01 * a22) * inv, i02 = (a01 * a12 - a02 * a11) * inv;
    const float i10 = c01 * inv, i11 = (a00 * a22 - a02 * a20) * inv, i12 = (a02 * a10 - a00 * a12) * inv;
    const float i20 = c02 * inv, i21 = (a01 * a20 - a00 * a21) * inv, i22 = (a00 * a11 - a01 * a10) * inv;
    out.r[0] = i00;
    out.r[1] = i01;
    out.r[2] = i02;
    out.r[3] = -(i00 * tx + i01 * ty + i02 * tz);
    out.r[4] = i10;
    out.r[5] = i11;
    out.r[6] = i12;
    out.r[7] = -(i10 * tx + i11 * ty + i12 * tz);
    out.r[8] = i20;
    out.r[9] = i21;
    out.r[10] = i22;
    out.r[11] = -(i20 * tx + i21 * ty + i22 * tz);
    return out;
}

/// F16 ticket 41: `local` after `inverse` (three affine rows each): out(P) = local(inverse(P)), every sum left to right; det = inverse.det.
DECAL_FN DecalAffine decalComposeRows(DecalAffine local, DecalAffine inverse) {
    PHOSPHOR_FP_STRICT
    DecalAffine out;
    for (u32 row = 0u; row < 3u; ++row) {
        const u32 base = 4u * row;
        const float l0 = local.r[base], l1 = local.r[base + 1u], l2 = local.r[base + 2u], l3 = local.r[base + 3u];
        for (u32 col = 0u; col < 4u; ++col) out.r[base + col] = l0 * inverse.r[col] + l1 * inverse.r[4u + col] + l2 * inverse.r[8u + col];
        out.r[base + 3u] = out.r[base + 3u] + l3;
    }
    out.det = inverse.det;
    return out;
}

/// F16 ticket 41: a row and whether the resolve rejected it.
struct DecalResolvedRow {
    GPUDecal row;
    u32      rejected;
};

/// F16 ticket 41: the world-space row of an attached decal (kernel decal_rows_resolve and its CPU twin).  `row.worldToDecal` maps instance
/// space to decal space; the result maps world space to decal space: decalComposeRows(row, decalInverseAffine(instance.modelMatrix)).  An
/// instance without INSTANCE_FLAG_VALID or with a singular matrix keeps the matrix words, loses the DECAL_CHANNELS_ALL bits and sets
/// `rejected`.  Every other word is copied.
DECAL_FN DecalResolvedRow decalResolveRow(GPUDecal row, const DECAL_DEV GPUInstance& instance) {
    PHOSPHOR_FP_STRICT
    DecalResolvedRow out;
    out.row = row;
    out.rejected = 0u;
    DecalMat4 m;
    for (u32 k = 0u; k < 16u; ++k) m.m[k] = instance.modelMatrix[k];
    const DecalAffine inverse = decalInverseAffine(m);
    if ((instance.flags & INSTANCE_FLAG_VALID) == 0u || !(PHOSPHOR_ABS(inverse.det) >= 1.0e-12f)) {
        out.row.flags = row.flags & ~DECAL_CHANNELS_ALL;
        out.rejected = 1u;
        return out;
    }
    DecalAffine local;
    for (u32 k = 0u; k < 12u; ++k) local.r[k] = row.worldToDecal[k];
    local.det = 1.0f;
    const DecalAffine world = decalComposeRows(local, inverse);
    for (u32 k = 0u; k < 12u; ++k) out.row.worldToDecal[k] = world.r[k];
    return out;
}

/// F16 ticket 40: below this tangent-space z a decal normal texel keeps a bounded gradient (the rule of layer_blend.h:151); also the floor of the
/// receiver term n . n0 of decalBendNormal (renderer/decal_apply.h).
PHOSPHOR_GPU_CONSTANT float DECAL_NORMAL_MIN_Z = 1.0e-3f;

/// F16 ticket 40: the unit world direction of row `r` (0, 1 or 2) of `d.worldToDecal`: the decal's local x, y or z axis (a row is
/// axis_r / size_r); (0, 0, 0) for a row without length.
DECAL_FN DecalVec3 decalAxis(const DECAL_DEV GPUDecal& d, u32 r) {
    PHOSPHOR_FP_STRICT
    const u32 at = 4u * r;
    DecalVec3 a;
    a.x = d.worldToDecal[at];
    a.y = d.worldToDecal[at + 1u];
    a.z = d.worldToDecal[at + 2u];
    const float len = PHOSPHOR_SQRT(decalDot(a, a));
    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
    a.x = a.x * inv;
    a.y = a.y * inv;
    a.z = a.z * inv;
    return a;
}

/// F16 ticket 40 (DEC-4): the volume gradient of the tangent-space normal `tn` of decal `d`: g = (tn.x, tn.y) / max(tn.z, DECAL_NORMAL_MIN_Z)
/// x normalScale, G = g.x X - g.y Y with X = decalAxis(d, 0), Y = decalAxis(d, 1).  uv = decal.xy + 0.5: +u runs along X and the glTF
/// bitangent (towards decreasing v) along -Y, so the convention n ~ N + g.x T + g.y B of layer_blend.h:29-34 becomes n ~ N + G.  A flat texel
/// (0, 0, 1) gives (0, 0, 0).
DECAL_FN DecalVec3 decalNormalGradient(DecalVec3 tn, const DECAL_DEV GPUDecal& d) {
    PHOSPHOR_FP_STRICT
    const float z = tn.z > DECAL_NORMAL_MIN_Z ? tn.z : DECAL_NORMAL_MIN_Z;
    const float gx = (tn.x / z) * d.normalScale;
    const float gy = (tn.y / z) * d.normalScale;
    const DecalVec3 x = decalAxis(d, 0u);
    const DecalVec3 y = decalAxis(d, 1u);
    DecalVec3 g;
    g.x = gx * x.x - gy * y.x;
    g.y = gx * x.y - gy * y.y;
    g.z = gx * x.z - gy * y.z;
    return g;
}

/// F16 ticket 40: g - n0 (n0 . g), the part of the volume gradient `g` tangent to the surface of unit normal `n0` (Mikkelsen 2020, Listing 8).
DECAL_FN DecalVec3 decalProjectGradient(DecalVec3 g, DecalVec3 n0) {
    PHOSPHOR_FP_STRICT
    const float k = decalDot(n0, g);
    DecalVec3 t;
    t.x = g.x - n0.x * k;
    t.y = g.y - n0.y * k;
    t.z = g.z - n0.z * k;
    return t;
}

#ifndef __METAL_VERSION__
/// Three rows (4 floats each) of the inverse affine matrix of the column-major box matrix, computed in double, and the
/// determinant of its 3x3 part (the caller rejects |det| < 1e-12; the rows are zero then).  C++ only.
struct DecalRows {
    float  rows[12];
    double det;
};

inline DecalRows decalWorldToLocalRows(DecalMat4 mat) {
    PHOSPHOR_FP_STRICT
    const double a00 = mat.m[0], a10 = mat.m[1], a20 = mat.m[2];   // column 0
    const double a01 = mat.m[4], a11 = mat.m[5], a21 = mat.m[6];   // column 1
    const double a02 = mat.m[8], a12 = mat.m[9], a22 = mat.m[10];  // column 2
    const double tx = mat.m[12], ty = mat.m[13], tz = mat.m[14];
    DecalRows out{};
    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a12 * a20 - a10 * a22;
    const double c02 = a10 * a21 - a11 * a20;
    out.det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(std::fabs(out.det) >= 1.0e-12)) return out;
    const double inv = 1.0 / out.det;
    // Inverse of the 3x3 part (adjugate / det), row r of the result in i[r][0..2].
    const double i[3][3] = {
        {c00 * inv, (a02 * a21 - a01 * a22) * inv, (a01 * a12 - a02 * a11) * inv},
        {c01 * inv, (a00 * a22 - a02 * a20) * inv, (a02 * a10 - a00 * a12) * inv},
        {c02 * inv, (a01 * a20 - a00 * a21) * inv, (a00 * a11 - a01 * a10) * inv},
    };
    for (int r = 0; r < 3; ++r) {
        out.rows[r * 4 + 0] = static_cast<float>(i[r][0]);
        out.rows[r * 4 + 1] = static_cast<float>(i[r][1]);
        out.rows[r * 4 + 2] = static_cast<float>(i[r][2]);
        out.rows[r * 4 + 3] = static_cast<float>(-(i[r][0] * tx + i[r][1] * ty + i[r][2] * tz));
    }
    return out;
}
#endif

} // namespace phosphor

#undef DECAL_FN
#undef DECAL_DEV
#undef DECAL_FLOOR
