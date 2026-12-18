// F16-S4: what happens to an EXPLICIT imageblock when the tiler's parameter buffer fills up and the GPU
// does a partial render (flushes the tiles mid-pass)?  See s4_partial_render.cpp.
//
// Pass (2048x2048 RGBA16Float, tile 16x16, explicit imageblock S4Ib = 12 floats = 48 B):
//   s4_clear   tile kernel: every entry = 32.0
//   s4_store   fragment   : entry[j] = V1(x,y,j)                      (V1 in 0..63, integers)
//   s4_burst_* N small triangles with 16 float4 varyings (the B-12 geometry), colour write mask 0,
//              the fragment function consumes the varyings and neither reads nor writes the imageblock
//   s4_combine fragment   : entry[j] = entry[j] * 0.5 + V2(x,y,j)     (V2 in 0..63, integers; exact in float)
//   s4_resolve fragment   : colour = (sum of 3 entries) x 4 channels  (exact in RGBA16Float: <= 283.5, step 0.5)
// Colour-attachment-only variant: s4_col_store writes V1(x,y,c) to channel c, s4_col_combine reads
// [[color(0)]] (programmable blending) and writes prev * 0.5 + V2(x,y,c).
#include <metal_stdlib>
using namespace metal;

struct S4Params {
    uint count;
    uint zero; // 0 at run time
    uint pad0, pad1;
};

// 12 scalar members, each with its own raster order group (S1: arrays/nested structs do not compile or do not order draws)
struct S4Ib {
    float m0 [[raster_order_group(0)]]; float m1 [[raster_order_group(0)]]; float m2 [[raster_order_group(0)]];
    float m3 [[raster_order_group(0)]]; float m4 [[raster_order_group(0)]]; float m5 [[raster_order_group(0)]];
    float m6 [[raster_order_group(0)]]; float m7 [[raster_order_group(0)]]; float m8 [[raster_order_group(0)]];
    float m9 [[raster_order_group(0)]]; float m10 [[raster_order_group(0)]]; float m11 [[raster_order_group(0)]];
};

struct S4IbOut {
    S4Ib ib [[imageblock_data]];
};

inline float s4_v1(uint x, uint y, uint j) { return float((x * 7u + y * 13u + j * 5u) & 63u); }
inline float s4_v2(uint x, uint y, uint j) { return float((x * 3u + y * 11u + j * 17u) & 63u); }

struct S4VOut {
    float4 pos [[position]];
};
vertex S4VOut s4_vs_full(uint vid [[vertex_id]]) {
    const float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    S4VOut o;
    o.pos = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return o;
}

kernel void s4_clear(imageblock<S4Ib, imageblock_layout_explicit> ib, ushort2 tid [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock S4Ib* mine = ib.data(tid);
    threadgroup_imageblock float* mp = (threadgroup_imageblock float*)mine;
    for (uint j = 0; j < 12u; ++j) mp[j] = 32.0f;
}

fragment S4IbOut s4_store(float4 pos [[position]]) {
    const uint x = uint(pos.x), y = uint(pos.y);
    S4IbOut o;
    thread float* op = (thread float*)&o.ib;
    for (uint j = 0; j < 12u; ++j) op[j] = s4_v1(x, y, j);
    return o;
}

fragment S4IbOut s4_combine(S4Ib in [[imageblock_data]], float4 pos [[position]]) {
    const uint x = uint(pos.x), y = uint(pos.y);
    S4IbOut o;
    const thread float* ip = (const thread float*)&in;
    thread float* op = (thread float*)&o.ib;
    for (uint j = 0; j < 12u; ++j) op[j] = ip[j] * 0.5f + s4_v2(x, y, j);
    return o;
}

fragment float4 s4_resolve(S4Ib in [[imageblock_data]]) {
    const thread float* ip = (const thread float*)&in;
    return float4(ip[0] + ip[1] + ip[2], ip[3] + ip[4] + ip[5], ip[6] + ip[7] + ip[8], ip[9] + ip[10] + ip[11]);
}

// ---- colour-attachment-only variant (programmable blending) -----------------------------------------
fragment float4 s4_col_store(float4 pos [[position]]) {
    const uint x = uint(pos.x), y = uint(pos.y);
    return float4(s4_v1(x, y, 0), s4_v1(x, y, 1), s4_v1(x, y, 2), s4_v1(x, y, 3));
}
fragment float4 s4_col_combine(float4 prev [[color(0)]], float4 pos [[position]]) {
    const uint x = uint(pos.x), y = uint(pos.y);
    return prev * 0.5f + float4(s4_v2(x, y, 0), s4_v2(x, y, 1), s4_v2(x, y, 2), s4_v2(x, y, 3));
}

// ---- burst: the B-12 geometry (right triangles with 3.5 px legs = 6 pixels, hashed over the target) --
inline uint s4_hash(uint x) {
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

inline float2 s4_origin(uint tri) {
    const uint h = s4_hash(tri);
    return float2(float(4 + (h & 2047u) % 2040u), float(4 + ((h >> 11) & 2047u) % 2040u));
}

inline float4 s4_var(uint tri, uint k) {
    return float4(float(s4_hash(tri * 16u + k) & 1023u), float(k), float(tri & 1023u), 1.0f);
}

#ifndef S4_NV
#define S4_NV 16 // float4 varyings per vertex (the task: 16 = the B-12 geometry)
#endif
#define S4_CAT2(a, b) a##b
#define S4_CAT(a, b) S4_CAT2(a, b)
#define S4_M1 float4 v0;
#define S4_S1 o.v0 = s4_var(tri, 0u);
#define S4_C1 a += in.v0.x + in.v0.y * in.v0.z;
#define S4_M2 S4_M1 float4 v1;
#define S4_S2 S4_S1 o.v1 = s4_var(tri, 1u);
#define S4_C2 S4_C1 a += in.v1.x + in.v1.y * in.v1.z;
#define S4_M3 S4_M2 float4 v2;
#define S4_S3 S4_S2 o.v2 = s4_var(tri, 2u);
#define S4_C3 S4_C2 a += in.v2.x + in.v2.y * in.v2.z;
#define S4_M4 S4_M3 float4 v3;
#define S4_S4 S4_S3 o.v3 = s4_var(tri, 3u);
#define S4_C4 S4_C3 a += in.v3.x + in.v3.y * in.v3.z;
#define S4_M5 S4_M4 float4 v4;
#define S4_S5 S4_S4 o.v4 = s4_var(tri, 4u);
#define S4_C5 S4_C4 a += in.v4.x + in.v4.y * in.v4.z;
#define S4_M6 S4_M5 float4 v5;
#define S4_S6 S4_S5 o.v5 = s4_var(tri, 5u);
#define S4_C6 S4_C5 a += in.v5.x + in.v5.y * in.v5.z;
#define S4_M7 S4_M6 float4 v6;
#define S4_S7 S4_S6 o.v6 = s4_var(tri, 6u);
#define S4_C7 S4_C6 a += in.v6.x + in.v6.y * in.v6.z;
#define S4_M8 S4_M7 float4 v7;
#define S4_S8 S4_S7 o.v7 = s4_var(tri, 7u);
#define S4_C8 S4_C7 a += in.v7.x + in.v7.y * in.v7.z;
#define S4_M9 S4_M8 float4 v8;
#define S4_S9 S4_S8 o.v8 = s4_var(tri, 8u);
#define S4_C9 S4_C8 a += in.v8.x + in.v8.y * in.v8.z;
#define S4_M10 S4_M9 float4 v9;
#define S4_S10 S4_S9 o.v9 = s4_var(tri, 9u);
#define S4_C10 S4_C9 a += in.v9.x + in.v9.y * in.v9.z;
#define S4_M11 S4_M10 float4 v10;
#define S4_S11 S4_S10 o.v10 = s4_var(tri, 10u);
#define S4_C11 S4_C10 a += in.v10.x + in.v10.y * in.v10.z;
#define S4_M12 S4_M11 float4 v11;
#define S4_S12 S4_S11 o.v11 = s4_var(tri, 11u);
#define S4_C12 S4_C11 a += in.v11.x + in.v11.y * in.v11.z;
#define S4_M13 S4_M12 float4 v12;
#define S4_S13 S4_S12 o.v12 = s4_var(tri, 12u);
#define S4_C13 S4_C12 a += in.v12.x + in.v12.y * in.v12.z;
#define S4_M14 S4_M13 float4 v13;
#define S4_S14 S4_S13 o.v13 = s4_var(tri, 13u);
#define S4_C14 S4_C13 a += in.v13.x + in.v13.y * in.v13.z;
#define S4_M15 S4_M14 float4 v14;
#define S4_S15 S4_S14 o.v14 = s4_var(tri, 14u);
#define S4_C15 S4_C14 a += in.v14.x + in.v14.y * in.v14.z;
#define S4_M16 S4_M15 float4 v15;
#define S4_S16 S4_S15 o.v15 = s4_var(tri, 15u);
#define S4_C16 S4_C15 a += in.v15.x + in.v15.y * in.v15.z;
#define S4_M17 S4_M16 float4 v16;
#define S4_S17 S4_S16 o.v16 = s4_var(tri, 16u);
#define S4_C17 S4_C16 a += in.v16.x + in.v16.y * in.v16.z;
#define S4_M18 S4_M17 float4 v17;
#define S4_S18 S4_S17 o.v17 = s4_var(tri, 17u);
#define S4_C18 S4_C17 a += in.v17.x + in.v17.y * in.v17.z;
#define S4_M19 S4_M18 float4 v18;
#define S4_S19 S4_S18 o.v18 = s4_var(tri, 18u);
#define S4_C19 S4_C18 a += in.v18.x + in.v18.y * in.v18.z;
#define S4_M20 S4_M19 float4 v19;
#define S4_S20 S4_S19 o.v19 = s4_var(tri, 19u);
#define S4_C20 S4_C19 a += in.v19.x + in.v19.y * in.v19.z;
#define S4_M21 S4_M20 float4 v20;
#define S4_S21 S4_S20 o.v20 = s4_var(tri, 20u);
#define S4_C21 S4_C20 a += in.v20.x + in.v20.y * in.v20.z;
#define S4_M22 S4_M21 float4 v21;
#define S4_S22 S4_S21 o.v21 = s4_var(tri, 21u);
#define S4_C22 S4_C21 a += in.v21.x + in.v21.y * in.v21.z;
#define S4_M23 S4_M22 float4 v22;
#define S4_S23 S4_S22 o.v22 = s4_var(tri, 22u);
#define S4_C23 S4_C22 a += in.v22.x + in.v22.y * in.v22.z;
#define S4_M24 S4_M23 float4 v23;
#define S4_S24 S4_S23 o.v23 = s4_var(tri, 23u);
#define S4_C24 S4_C23 a += in.v23.x + in.v23.y * in.v23.z;
#define S4_M25 S4_M24 float4 v24;
#define S4_S25 S4_S24 o.v24 = s4_var(tri, 24u);
#define S4_C25 S4_C24 a += in.v24.x + in.v24.y * in.v24.z;
#define S4_M26 S4_M25 float4 v25;
#define S4_S26 S4_S25 o.v25 = s4_var(tri, 25u);
#define S4_C26 S4_C25 a += in.v25.x + in.v25.y * in.v25.z;
#define S4_M27 S4_M26 float4 v26;
#define S4_S27 S4_S26 o.v26 = s4_var(tri, 26u);
#define S4_C27 S4_C26 a += in.v26.x + in.v26.y * in.v26.z;
#define S4_M28 S4_M27 float4 v27;
#define S4_S28 S4_S27 o.v27 = s4_var(tri, 27u);
#define S4_C28 S4_C27 a += in.v27.x + in.v27.y * in.v27.z;
#define S4_M29 S4_M28 float4 v28;
#define S4_S29 S4_S28 o.v28 = s4_var(tri, 28u);
#define S4_C29 S4_C28 a += in.v28.x + in.v28.y * in.v28.z;
#define S4_M30 S4_M29 float4 v29;
#define S4_S30 S4_S29 o.v29 = s4_var(tri, 29u);
#define S4_C30 S4_C29 a += in.v29.x + in.v29.y * in.v29.z;
#define S4_M31 S4_M30 float4 v30;
#define S4_S31 S4_S30 o.v30 = s4_var(tri, 30u);
#define S4_C31 S4_C30 a += in.v30.x + in.v30.y * in.v30.z;
#define S4_M32 S4_M31 float4 v31;
#define S4_S32 S4_S31 o.v31 = s4_var(tri, 31u);
#define S4_C32 S4_C31 a += in.v31.x + in.v31.y * in.v31.z;

struct S4BurstOut {
    float4 pos [[position]];
    uint tri [[flat]];
    S4_CAT(S4_M, S4_NV)
};

vertex S4BurstOut s4_vs_burst(uint vid [[vertex_id]]) {
    S4BurstOut o;
    const uint tri = vid / 3, corner = vid % 3;
    const float2 org = s4_origin(tri);
    const float2 c = org + float2(corner == 1 ? 3.5f : 0.0f, corner == 2 ? 3.5f : 0.0f);
    o.pos = float4(c.x * (1.0f / 1024.0f) - 1.0f, 1.0f - c.y * (1.0f / 1024.0f), 0.5f, 1.0f);
    o.tri = tri;
    S4_CAT(S4_S, S4_NV)
    return o;
}

// The varyings are consumed through a device-memory side effect the compiler cannot remove (the runtime zero is
// never set), so the vertex outputs are really produced and stored.
inline float s4_consume(S4BurstOut in) {
    float a = 0;
    S4_CAT(S4_C, S4_NV)
    return a;
}

// colour write mask none (the pipeline discards the result)
fragment float4 s4_fs_burst(S4BurstOut in [[stage_in]], constant S4Params& p [[buffer(0)]], device uint* sink [[buffer(1)]]) {
    const float a = s4_consume(in);
    if ((as_type<uint>(a) & p.zero) != 0u) sink[0] = in.tri;
    return float4(a);
}

// programmable blending: reads colour(0) and writes it back unchanged (the colour attachment is read and written
// like in B-12, but nothing new is written)
fragment float4 s4_fs_burst_pb(S4BurstOut in [[stage_in]], float4 prev [[color(0)]], constant S4Params& p [[buffer(0)]],
                               device uint* sink [[buffer(1)]]) {
    const float a = s4_consume(in);
    if ((as_type<uint>(a) & p.zero) != 0u) sink[0] = in.tri;
    return prev;
}
