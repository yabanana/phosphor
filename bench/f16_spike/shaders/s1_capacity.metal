// F16-S1: explicit imageblock capacity next to real attachments, in FRAGMENT functions.
//
// One master explicit imageblock struct per size (IbK = K 32-bit scalar members, each carrying its own
// [[raster_order_group(0)]]).  Measured: a nested struct or array member carrying the group does NOT order
// consecutive draws on the M5 Max (see the "ordering control" at the end and s1_capacity.cpp), and
// `uint d[K] [[raster_order_group(0)]]` does not compile ("attribute cannot be applied to types").
// The sequence in one render pass (see s1_capacity.cpp):
//   1. tile kernel  s1_init_K   : writes hash(px,py,j) into the imageblock entry of every pixel
//                                 and marks marks[0][pixel] = 0xA0A0A0A0 (device memory: it ran);
//   2. full-screen draw s1_upd_K: FRAGMENT function, reads its entry, checks it against the
//                                 pattern, writes e*3+j+1 back, marks[1][pixel] = 0xB0B00000 | ok;
//   3. full-screen draw s1_resN_K: FRAGMENT function, reads the entry, folds it to a 32-bit
//                                 checksum c and exports it to the colour attachments
//                                 (c split into 11/11/10 bits, exact in RGBA16Float; the low byte
//                                 as a unorm to attachment 1 when there is one),
//                                 marks[2][pixel] = 0xC0C0C0C0.
// With -DS1_ALIAS the explicit imageblock of every function is aliased onto the implicit
// imageblock starting at colour attachment 1 ([[alias_implicit_imageblock_color(1)]]).
#include <metal_stdlib>
using namespace metal;

struct S1Params {
    uint width;
    uint zero; // 0 at run time
    uint pad0, pad1;
};

inline uint s1_hash(uint x, uint y, uint j) {
    uint h = x * 73856093u ^ y * 19349663u ^ (j * 83492791u + 1u);
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

struct S1VOut {
    float4 pos [[position]];
};
vertex S1VOut s1_vs(uint vid [[vertex_id]]) {
    const float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    S1VOut o;
    o.pos = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return o;
}

#ifdef S1_ALIAS
// the explicit imageblock aliases the implicit one starting at colour(1).  The compiler REJECTS a function that also
// declares a colour(1) parameter ("has index 1 but 's1_upd_2' has color attachment parameter with index 1"): the
// aliased attachment must be one the function does not declare (the pipeline still has it).
#define S1_IBATTR [[imageblock_data, alias_implicit_imageblock_color(1)]]
#define S1_KALIAS [[alias_implicit_imageblock_color(1)]]
#define S1_UPD_EXTRA
#else
#define S1_IBATTR [[imageblock_data]]
#define S1_KALIAS
#define S1_UPD_EXTRA
#endif

#define S1_M(i) uint m##i [[raster_order_group(0)]];
#define S1_MEM_1 S1_M(0)
#define S1_MEM_2 S1_MEM_1 S1_M(1)
#define S1_MEM_3 S1_MEM_2 S1_M(2)
#define S1_MEM_4 S1_MEM_3 S1_M(3)
#define S1_MEM_5 S1_MEM_4 S1_M(4)
#define S1_MEM_6 S1_MEM_5 S1_M(5)
#define S1_MEM_7 S1_MEM_6 S1_M(6)
#define S1_MEM_8 S1_MEM_7 S1_M(7)
#define S1_MEM_9 S1_MEM_8 S1_M(8)
#define S1_MEM_10 S1_MEM_9 S1_M(9)
#define S1_MEM_11 S1_MEM_10 S1_M(10)
#define S1_MEM_12 S1_MEM_11 S1_M(11)
#define S1_MEM_13 S1_MEM_12 S1_M(12)
#define S1_MEM_14 S1_MEM_13 S1_M(13)
#define S1_MEM_15 S1_MEM_14 S1_M(14)
#define S1_MEM_16 S1_MEM_15 S1_M(15)

#define S1_DEFINE(K)                                                                                                  \
    struct Ib##K {                                                                                                    \
        S1_MEM_##K                                                                                                    \
    };                                                                                                                \
    struct Upd##K {                                                                                                   \
        Ib##K ib S1_IBATTR;                                                                                           \
    };                                                                                                                \
    struct Res1_##K {                                                                                                 \
        float4 c0 [[color(0)]];                                                                                       \
    };                                                                                                                \
    struct Res2_##K {                                                                                                 \
        float4 c0 [[color(0)]];                                                                                       \
        float4 c1 [[color(1)]];                                                                                       \
    };                                                                                                                \
    kernel void s1_init_##K(imageblock<Ib##K, imageblock_layout_explicit> ib S1_KALIAS, device uint* marks [[buffer(0)]], \
                            constant S1Params& p [[buffer(1)]], ushort2 tid [[thread_position_in_threadgroup]],      \
                            ushort2 tg [[threadgroup_position_in_grid]], ushort2 tsz [[threads_per_threadgroup]]) {   \
        const uint px = uint(tg.x) * tsz.x + tid.x, py = uint(tg.y) * tsz.y + tid.y;                                  \
        threadgroup_imageblock Ib##K* mine = ib.data(tid);                                                            \
        threadgroup_imageblock uint* mp = (threadgroup_imageblock uint*)mine;                                         \
        for (uint j = 0; j < K; ++j) mp[j] = s1_hash(px, py, j) + p.zero;                                             \
        marks[py * p.width + px] = 0xA0A0A0A0u;                                                                       \
    }                                                                                                                 \
    fragment Upd##K s1_upd_##K(Ib##K in S1_IBATTR, float4 pos [[position]], device uint* marks [[buffer(0)]],           \
                               constant S1Params& p [[buffer(1)]] S1_UPD_EXTRA) {                                     \
        const uint px = uint(pos.x), py = uint(pos.y);                                                                \
        const thread uint* ip = (const thread uint*)&in;                                                              \
        uint ok = 1u;                                                                                                 \
        Upd##K o;                                                                                                     \
        thread uint* op = (thread uint*)&o.ib;                                                                        \
        for (uint j = 0; j < K; ++j) {                                                                                \
            const uint e = ip[j];                                                                                     \
            ok &= uint(e == s1_hash(px, py, j));                                                                      \
            op[j] = e * 3u + j + 1u;                                                                                  \
        }                                                                                                             \
        marks[p.width * p.width + py * p.width + px] = 0xB0B00000u | ok;                                              \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment Res1_##K s1_res1_##K(Ib##K in S1_IBATTR, float4 pos [[position]],                                         \
                                  device uint* marks [[buffer(0)]], constant S1Params& p [[buffer(1)]]) {             \
        const uint px = uint(pos.x), py = uint(pos.y);                                                                \
        const thread uint* ip = (const thread uint*)&in;                                                              \
        uint c = 0u;                                                                                                  \
        for (uint j = 0; j < K; ++j) c = c * 31u + ip[j];                                                             \
        Res1_##K o;                                                                                                   \
        o.c0 = float4(float(c & 2047u), float((c >> 11) & 2047u), float(c >> 22), 1.0f);                              \
        marks[2u * p.width * p.width + py * p.width + px] = 0xC0C0C0C0u;                                              \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment Res2_##K s1_res2_##K(Ib##K in S1_IBATTR, float4 pos [[position]],                                         \
                                  device uint* marks [[buffer(0)]], constant S1Params& p [[buffer(1)]]) {             \
        const uint px = uint(pos.x), py = uint(pos.y);                                                                \
        const thread uint* ip = (const thread uint*)&in;                                                              \
        uint c = 0u;                                                                                                  \
        for (uint j = 0; j < K; ++j) c = c * 31u + ip[j];                                                             \
        Res2_##K o;                                                                                                   \
        o.c0 = float4(float(c & 2047u), float((c >> 11) & 2047u), float(c >> 22), 1.0f);                              \
        o.c1 = float4(float(c & 255u) * (1.0f / 255.0f), 0.0f, 0.0f, 1.0f);                                           \
        marks[2u * p.width * p.width + py * p.width + px] = 0xC0C0C0C0u;                                              \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment Res1_##K s1_resU1_##K(Ib##K in S1_IBATTR, float4 pos [[position]],                                        \
                                   device uint* marks [[buffer(0)]], constant S1Params& p [[buffer(1)]]) {            \
        const uint px = uint(pos.x), py = uint(pos.y);                                                                \
        const thread uint* ip = (const thread uint*)&in;                                                              \
        uint c = 0u;                                                                                                  \
        for (uint j = 0; j < K; ++j) c = c * 31u + ip[j];                                                             \
        Res1_##K o;                                                                                                   \
        o.c0 = float4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24)) * (1.0f / 255.0f); \
        marks[2u * p.width * p.width + py * p.width + px] = 0xC0C0C0C0u;                                              \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment Res2_##K s1_resU2_##K(Ib##K in S1_IBATTR, float4 pos [[position]],                                        \
                                   device uint* marks [[buffer(0)]], constant S1Params& p [[buffer(1)]]) {            \
        const uint px = uint(pos.x), py = uint(pos.y);                                                                \
        const thread uint* ip = (const thread uint*)&in;                                                              \
        uint c = 0u;                                                                                                  \
        for (uint j = 0; j < K; ++j) c = c * 31u + ip[j];                                                             \
        Res2_##K o;                                                                                                   \
        o.c0 = float4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24)) * (1.0f / 255.0f); \
        o.c1 = o.c0;                                                                                                  \
        marks[2u * p.width * p.width + py * p.width + px] = 0xC0C0C0C0u;                                              \
        return o;                                                                                                     \
    }

S1_DEFINE(2)
S1_DEFINE(3)
S1_DEFINE(4)
S1_DEFINE(5)
S1_DEFINE(6)
S1_DEFINE(7)
S1_DEFINE(8)
S1_DEFINE(9)
S1_DEFINE(10)
S1_DEFINE(11)
S1_DEFINE(12)
S1_DEFINE(13)
S1_DEFINE(14)
S1_DEFINE(15)
S1_DEFINE(16)

// ---- ordering control (K = 2): the same sequence with the words in a nested struct that carries the group
#ifndef S1_ALIAS
struct NestedWords {
    uint w[2];
};
struct IbN {
    NestedWords d [[raster_order_group(0)]];
};
struct UpdN {
    IbN ib [[imageblock_data]];
};
kernel void s1_init_N(imageblock<IbN, imageblock_layout_explicit> ib, device uint* marks [[buffer(0)]],
                      constant S1Params& p [[buffer(1)]], ushort2 tid [[thread_position_in_threadgroup]],
                      ushort2 tg [[threadgroup_position_in_grid]], ushort2 tsz [[threads_per_threadgroup]]) {
    const uint px = uint(tg.x) * tsz.x + tid.x, py = uint(tg.y) * tsz.y + tid.y;
    threadgroup_imageblock IbN* mine = ib.data(tid);
    for (uint j = 0; j < 2u; ++j) mine->d.w[j] = s1_hash(px, py, j) + p.zero;
    marks[py * p.width + px] = 0xA0A0A0A0u;
}
fragment UpdN s1_upd_N(IbN in [[imageblock_data]], float4 pos [[position]], device uint* marks [[buffer(0)]],
                       constant S1Params& p [[buffer(1)]]) {
    const uint px = uint(pos.x), py = uint(pos.y);
    uint ok = 1u;
    UpdN o;
    for (uint j = 0; j < 2u; ++j) {
        const uint e = in.d.w[j];
        ok &= uint(e == s1_hash(px, py, j));
        o.ib.d.w[j] = e * 3u + j + 1u;
    }
    marks[p.width * p.width + py * p.width + px] = 0xB0B00000u | ok;
    return o;
}
struct ResN {
    float4 c0 [[color(0)]];
};
fragment ResN s1_res1_N(IbN in [[imageblock_data]], float4 pos [[position]], device uint* marks [[buffer(0)]],
                        constant S1Params& p [[buffer(1)]]) {
    const uint px = uint(pos.x), py = uint(pos.y);
    uint c = 0u;
    for (uint j = 0; j < 2u; ++j) c = c * 31u + in.d.w[j];
    ResN o;
    o.c0 = float4(float(c & 2047u), float((c >> 11) & 2047u), float(c >> 22), 1.0f);
    marks[2u * p.width * p.width + py * p.width + px] = 0xC0C0C0C0u;
    return o;
}
#endif
