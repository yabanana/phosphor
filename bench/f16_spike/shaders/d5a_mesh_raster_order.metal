// F16-D5a: MLAB insertion from a MESH pipeline (no object stage) into the explicit imageblock of F16-S2.  A MEASUREMENT TOOL.
//
// The imageblock, the insertion, the tile kernel and the resolve are the S2 ones (s23_mlab.h, format F1K4: half4 + float
// depth, 4 rows, 48 B, every member in raster order group 0).  Only the geometry stage differs: one mesh threadgroup emits one
// screen-space quad (2 triangles).  Threadgroup (x, y) of the 2D grid draws tile x of the plane order[first + y]; a plane is
// split into tilesX * tilesY tiles (each its own threadgroup), a rectangle plane (PlaneParams.flags & 2, the dense quads of S2
// case a) is one quad in threadgroup x = 0.  The host defines MLAB_NO_ROG for the control library (see s23_mlab.h).
#include "s23_mlab.h"

MLAB_INSTANTIATE(k4, IbF1<4>)

struct D5Args {
    uint first;  // index into `order` of the plane drawn by threadgroup row 0
    uint tilesX; // tiles of a full-screen plane along x
    uint tilesY;
    uint pad;
};

struct D5Vert {
    float4 position [[position]];
    uint plane [[flat]]; // index into the plane array (the fragment reads its PlaneParams)
};

using D5Mesh = metal::mesh<D5Vert, void, 4, 2, topology::triangle>;

[[mesh]] void d5a_mesh(D5Mesh out, uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                       constant PlaneParams* planes [[buffer(0)]], constant D5Args& a [[buffer(1)]],
                       constant uint* order [[buffer(2)]]) {
    const uint plane = order[a.first + tg.y];
    const PlaneParams pp = planes[plane];
    const bool rect = (pp.flags & 2u) != 0u;
    const uint tiles = a.tilesX * a.tilesY;
    if ((rect && tg.x != 0u) || (!rect && tg.x >= tiles)) { // threadgroup without a quad
        if (tid == 0u) out.set_primitive_count(0u);
        return;
    }
    float4 r; // x0, y0, x1, y1 in pixels
    if (rect) {
        r = float4(pp.x0, pp.y0, pp.x1, pp.y1);
    } else {
        const uint tx = tg.x % a.tilesX, ty = tg.x / a.tilesX;
        const float tw = pp.vw / float(a.tilesX), th = pp.vh / float(a.tilesY);
        r = float4(float(tx) * tw, float(ty) * th, float(tx + 1u) * tw, float(ty + 1u) * th);
    }
    if (tid == 0u) out.set_primitive_count(2u);
    if (tid < 4u) {
        const float2 px = float2((tid & 1u) ? r.z : r.x, (tid & 2u) ? r.w : r.y);
        D5Vert v;
        v.position = float4(px.x / pp.vw * 2.0f - 1.0f, 1.0f - px.y / pp.vh * 2.0f, pp.d, 1.0f);
        v.plane = plane;
        out.set_vertex(tid, v);
    }
    if (tid < 2u) { // corners {0, 1, 2} and {2, 1, 3}, the same quad as mlab_vs
        out.set_index(tid * 3u + 0u, tid == 0u ? 0u : 2u);
        out.set_index(tid * 3u + 1u, 1u);
        out.set_index(tid * 3u + 2u, tid == 0u ? 2u : 3u);
    }
}

fragment InsOut_k4 d5a_ins(IbF1<4> in [[imageblock_data]], D5Vert f [[stage_in]], constant PlaneParams* planes [[buffer(0)]]) {
    bool drop;
    InsOut_k4 o;
    o.ib = mlab_fragment(in, f.position.xy, planes[f.plane], drop);
    if (drop) discard_fragment();
    return o;
}

// Order probe: NOT order independent on purpose.  Row 0 is overwritten by every fragment (colour and transmittance), so the
// final row is the one of the LAST fragment that ran its read-modify-write on the pixel.  With raster order groups the
// fragments of one pixel run in primitive order, so the image is "the last submitted plane wins"; the host compares it with
// exactly that CPU reference (and, as the control, with the depth-sorted reference, which it must not match).
fragment InsOut_k4 d5a_over(IbF1<4> in [[imageblock_data]], D5Vert f [[stage_in]], constant PlaneParams* planes [[buffer(0)]]) {
    const PlaneParams pp = planes[f.plane];
    Lay<4> L;
    IbTraits<IbF1<4>>::load(&in, L);
    L.c[0] = float3(pp.cr, pp.cg, pp.cb) * pp.alpha;
    L.t[0] = 1.0f - pp.alpha;
    IbTraits<IbF1<4>>::store(&in, L);
    InsOut_k4 o;
    o.ib = in;
    return o;
}
