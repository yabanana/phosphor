// F16-D5b: a fragment function that (a) declares the explicit MLAB imageblock and inserts a row and (b) traces one shadow ray per
// fragment against a TLAS through an alpha-test intersection function table, run from a MESH pipeline (and, as the fallback
// information, from a VERTEX pipeline).  A MEASUREMENT TOOL, not engine code.
//
// The fragment is the same function for both pipeline kinds: it reads only [[position]], so it is compatible with the
// mesh stage's output and with the vertex stage's.  The row it inserts encodes the visibility: premultiplied colour
// 0.5 * vis, transmittance 0.5, depth 0.5; after the resolve over a black background the red channel is 0.5 * vis
// (exact in half float).  The fragment also writes vis (1 lit, 2 shadowed) to a buffer, so the comparison with the CPU
// reference does not depend on the imageblock round trip alone.
#include "s23_mlab.h"

#include <metal_raytracing>
using namespace metal::raytracing;

MLAB_INSTANTIATE(k4, IbF1<4>)

struct D5bParams {
    float sun[3]; // ray direction (not normalised), pointing up from the ground
    float extent; // the screen covers the ground square [-extent, extent]^2
    float originY; // height of the ray origin above the ground plane y = 0
    float tmax;
    uint width, height;
};

// ---- intersection functions (linked into the fragment stage through the StaticLinkingDescriptor) -----------------------
// Buffers come from the intersection function table: 0 = 64x64 alpha mask (uchar), 1 = per-triangle UVs (3 x float2).
[[intersection(triangle, triangle_data, instancing)]] bool d5b_alpha_test(uint prim [[primitive_id]], float2 bary [[barycentric_coord]],
                                                                          const device uchar* mask [[buffer(0)]],
                                                                          const device float2* uvs [[buffer(1)]]) {
    const float2 uv = uvs[prim * 3u] * (1.0f - bary.x - bary.y) + uvs[prim * 3u + 1u] * bary.x + uvs[prim * 3u + 2u] * bary.y;
    const int tx = clamp(int(floor(uv.x * 64.0f)), 0, 63), ty = clamp(int(floor(uv.y * 64.0f)), 0, 63);
    return mask[ty * 64 + tx] >= 128; // accept (opaque texel) or reject (alpha 0)
}

// Negative control: accepts every candidate hit, i.e. the alpha test is absent.
[[intersection(triangle, triangle_data, instancing)]] bool d5b_alpha_all(uint prim [[primitive_id]]) {
    (void)prim;
    return true;
}

// ---- geometry stages --------------------------------------------------------------------------------------------------------
struct D5bVOut {
    float4 position [[position]];
};

vertex D5bVOut d5b_vs(uint vid [[vertex_id]]) {
    D5bVOut o;
    o.position = float4((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f, 0.5f, 1.0f);
    return o;
}

using D5bMesh = metal::mesh<D5bVOut, void, 4, 2, topology::triangle>;

// One threadgroup: a full-screen quad (two triangles, corners {0,1,2} and {2,1,3}).
[[mesh]] void d5b_mesh(D5bMesh out, uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) out.set_primitive_count(2u);
    if (tid < 4u) {
        D5bVOut v;
        v.position = float4((tid & 1u) ? 1.0f : -1.0f, (tid & 2u) ? 1.0f : -1.0f, 0.5f, 1.0f);
        out.set_vertex(tid, v);
    }
    if (tid < 2u) {
        out.set_index(tid * 3u + 0u, tid == 0u ? 0u : 2u);
        out.set_index(tid * 3u + 1u, 1u);
        out.set_index(tid * 3u + 2u, tid == 0u ? 2u : 3u);
    }
}

// ---- fragment: imageblock row insertion + one any-hit shadow ray ---------------------------------------------------------
fragment InsOut_k4 d5b_fs(IbF1<4> in [[imageblock_data]], float4 pos [[position]], constant D5bParams& prm [[buffer(0)]],
                          instance_acceleration_structure as [[buffer(1)]],
                          intersection_function_table<triangle_data, instancing> ift [[buffer(2)]], device uchar* visOut [[buffer(3)]]) {
    const float x = -prm.extent + 2.0f * prm.extent * pos.x / float(prm.width);
    const float z = -prm.extent + 2.0f * prm.extent * pos.y / float(prm.height);
    intersector<triangle_data, instancing> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.accept_any_intersection(true);
    const ray r(float3(x, prm.originY, z), float3(prm.sun[0], prm.sun[1], prm.sun[2]), 1e-3f, prm.tmax);
    const auto hit = isect.intersect(r, as, 0xFFu, ift);
    const bool shadowed = hit.type == intersection_type::triangle;
    const float vis = shadowed ? 0.0f : 1.0f;
    if (pos.x < float(prm.width) && pos.y < float(prm.height)) visOut[uint(pos.y) * prm.width + uint(pos.x)] = shadowed ? 2 : 1;
    Lay<4> L;
    IbTraits<IbF1<4>>::load(&in, L);
    mlab_insert(L, float3(vis * 0.5f), 0.5f, 0.5f);
    IbTraits<IbF1<4>>::store(&in, L);
    InsOut_k4 o;
    o.ib = in;
    return o;
}
