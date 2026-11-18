#pragma once
// F16-S2/S3 shared MSL: Multi-Layer Alpha Blending (MLAB) on the tile.  A MEASUREMENT TOOL, not engine code.
//
// Per pixel an explicit imageblock holds K layers sorted FRONT TO BACK (reverse-Z: larger z = nearer).  A layer is
// premultiplied colour c (RGB), transmittance t = 1 - alpha and depth z.  An empty layer is c = 0, t = 1, z = 0
// (the far plane); it is the identity of the merge below, so "empty" needs no flag.
//
// Insertion (mlab_insert): the fragment is inserted by depth (insertion sort over the K layers; a fragment with a depth
// equal to a stored one goes BEHIND it).  The K+1 sorted layers do not fit: the two FARTHEST are merged into one,
//     c = c_near + t_near * c_far,   t = t_near * t_far,   z = z_near
// (the merged layer keeps the depth of the nearer one).  This is the MLAB rule of Salvi & Vaidyanathan 2014 as
// stated in the task: .scratch/f16/research/oit-algorithms.md has NO section on MLAB, so the paper itself was not
// consulted here and this rule is the task's.
// Resolve (mlab_resolve): composite front to back over the colour attachment value: out = c0 + t0 * (c1 + t1 * (... + B)).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#ifdef MLAB_NO_ROG
#define MLAB_ROG
#else
#define MLAB_ROG [[raster_order_group(0)]]
#endif

// ---- shared with the C++ side (scalars only; slot stride 256 B) -------------------------------------------------
struct PlaneParams {
    float a, b, d, alpha;   // analytic depth z = fma(b, y, fma(a, x, d)) at the pixel centre; alpha
    float cr, cg, cb, pad0; // colour (HDR); alpha is applied in the shader (premultiply)
    uint iters;             // dummy iterations before the imageblock access (skewed cost)
    uint flags;             // 1: odd planes discard an 8-pixel checker, 2: the vertex shader draws the rect
    uint plane;             // index of the plane
    uint pad1;
    float x0, y0, x1, y1;   // rect in pixels (flags & 2)
    float vw, vh, pad2, pad3; // viewport size in pixels
};

template <int K> struct Lay {
    float3 c[K];
    float t[K];
    float z[K];
};

// ---- the three layer formats (explicit imageblocks, every member in raster order group 0) ------------------------
template <int K> struct IbF1 { // h4f: half4 (rgb, t) + float z : 12 B / layer
    half4 c MLAB_ROG [K];
    float z MLAB_ROG [K];
};
template <int K> struct IbF2 { // packed: rgb9e5 + float z + r8unorm t : 9 B / layer
    rgb9e5<float3> c MLAB_ROG [K];
    float z MLAB_ROG [K];
    r8unorm<float> t MLAB_ROG [K];
};
template <int K> struct IbF3 { // h4h: half4 (rgb, t) as 4 halves + half z : 10 B / layer
    half c MLAB_ROG [4 * K];
    half z MLAB_ROG [K];
};

template <typename IB> struct IbTraits;
template <int K> struct IbTraits<IbF1<K>> {
    static constant constexpr int N = K;
    template <typename P> static void load(P p, thread Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            const half4 h = p->c[i];
            L.c[i] = float3(h.xyz);
            L.t[i] = float(h.w);
            L.z[i] = p->z[i];
        }
    }
    template <typename P> static void store(P p, thread const Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            p->c[i] = half4(half3(L.c[i]), half(L.t[i]));
            p->z[i] = L.z[i];
        }
    }
};
template <int K> struct IbTraits<IbF2<K>> {
    static constant constexpr int N = K;
    template <typename P> static void load(P p, thread Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            L.c[i] = float3(p->c[i]);
            L.t[i] = float(p->t[i]);
            L.z[i] = p->z[i];
        }
    }
    template <typename P> static void store(P p, thread const Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            p->c[i] = L.c[i];
            p->t[i] = clamp(L.t[i], 0.0f, 1.0f);
            p->z[i] = L.z[i];
        }
    }
};
template <int K> struct IbTraits<IbF3<K>> {
    static constant constexpr int N = K;
    template <typename P> static void load(P p, thread Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            L.c[i] = float3(float(p->c[4 * i]), float(p->c[4 * i + 1]), float(p->c[4 * i + 2]));
            L.t[i] = float(p->c[4 * i + 3]);
            L.z[i] = float(p->z[i]);
        }
    }
    template <typename P> static void store(P p, thread const Lay<K>& L) {
        for (int i = 0; i < K; ++i) {
            p->c[4 * i] = half(L.c[i].x);
            p->c[4 * i + 1] = half(L.c[i].y);
            p->c[4 * i + 2] = half(L.c[i].z);
            p->c[4 * i + 3] = half(L.t[i]);
            p->z[i] = half(L.z[i]);
        }
    }
};

template <int K> inline void mlab_empty(thread Lay<K>& L) {
    for (int i = 0; i < K; ++i) {
        L.c[i] = float3(0.0f);
        L.t[i] = 1.0f;
        L.z[i] = 0.0f;
    }
}

template <int K> inline void mlab_insert(thread Lay<K>& L, float3 c, float t, float z) {
    for (int i = 0; i < K; ++i) {
        const bool swap_in = z > L.z[i];
        const float3 oc = L.c[i];
        const float ot = L.t[i], oz = L.z[i];
        L.c[i] = swap_in ? c : oc;
        L.t[i] = swap_in ? t : ot;
        L.z[i] = swap_in ? z : oz;
        c = swap_in ? oc : c;
        t = swap_in ? ot : t;
        z = swap_in ? oz : z;
    }
    // (c, t, z) is now the farthest of the K+1 layers: merge it into the farthest stored one (which keeps its depth).
    L.c[K - 1] = L.c[K - 1] + L.t[K - 1] * c;
    L.t[K - 1] = L.t[K - 1] * t;
}

template <int K> inline float3 mlab_resolve(thread const Lay<K>& L, float3 bg) {
    float3 col = bg;
    for (int i = K - 1; i >= 0; --i) col = L.c[i] + L.t[i] * col;
    return col;
}

// ---- vertex shader: full-screen triangle (3 vertices) or a rectangle (6 vertices, flags & 2) -----------------------
struct MlabVOut {
    float4 pos [[position]];
};

vertex MlabVOut mlab_vs(uint vid [[vertex_id]], constant PlaneParams& pp [[buffer(0)]]) {
    MlabVOut o;
    float2 p;
    if (pp.flags & 2u) {
        const uint corner[6] = {0, 1, 2, 2, 1, 3};
        const uint k = corner[vid];
        const float2 px = float2((k & 1u) ? pp.x1 : pp.x0, (k & 2u) ? pp.y1 : pp.y0);
        p = float2(px.x / pp.vw * 2.0f - 1.0f, 1.0f - px.y / pp.vh * 2.0f);
    } else {
        p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);
    }
    o.pos = float4(p, pp.d, 1.0f);
    return o;
}

fragment float4 mlab_opaque_fs(constant PlaneParams& pp [[buffer(0)]]) { return float4(pp.cr, pp.cg, pp.cb, 1.0f); }

// Fixed-function premultiplied blending baseline (src One, dst OneMinusSrcAlpha).
fragment float4 mlab_blend_fs(constant PlaneParams& pp [[buffer(0)]]) {
    return float4(float3(pp.cr, pp.cg, pp.cb) * pp.alpha, pp.alpha);
}

// The body of an insertion fragment: dummy cost, analytic depth, insert, optional discard flag.
template <typename IB> inline IB mlab_fragment(IB in, float2 pxy, constant PlaneParams& pp, thread bool& drop) {
    constexpr int K = IbTraits<IB>::N;
    float acc = pxy.x;
    for (uint i = 0; i < pp.iters; ++i) acc = acc * 1.0001f + 0.25f;
    Lay<K> L;
    IbTraits<IB>::load(&in, L);
    const float z = fma(pp.b, pxy.y, fma(pp.a, pxy.x, pp.d));
    const float a = pp.alpha;
    float3 c = float3(pp.cr, pp.cg, pp.cb) * a;
    if (acc < 0.0f) c.x += 1.0f; // never true; keeps the dummy loop alive
    mlab_insert(L, c, 1.0f - a, z);
    IbTraits<IB>::store(&in, L);
    drop = (pp.flags & 1u) && (pp.plane & 1u) && ((((uint)pxy.x >> 3) + ((uint)pxy.y >> 3)) & 1u);
    return in;
}

template <typename IB> inline IB mlab_fragment_lean(IB in, constant PlaneParams& pp) {
    constexpr int K = IbTraits<IB>::N;
    Lay<K> L;
    IbTraits<IB>::load(&in, L);
    const float a = pp.alpha;
    mlab_insert(L, float3(pp.cr, pp.cg, pp.cb) * a, 1.0f - a, pp.d);
    IbTraits<IB>::store(&in, L);
    return in;
}

template <typename IB> inline float4 mlab_resolve_fragment(IB in, float4 bg) {
    constexpr int K = IbTraits<IB>::N;
    Lay<K> L;
    IbTraits<IB>::load(&in, L);
    return float4(mlab_resolve(L, bg.xyz), bg.w);
}

// Kernels and fragments for one layer format.  init: tile kernel (all pixels empty); ins: insertion fragment (S2,
// analytic depth, cost skew, discard); insE: the same with [[early_fragment_tests]]; lean: S3 insertion with the
// constant depth of the plane; res: resolve over [[color(0)]].
#define MLAB_INSTANTIATE(SFX, IBT)                                                                                    \
    struct InsOut_##SFX {                                                                                             \
        IBT ib [[imageblock_data]];                                                                                   \
    };                                                                                                                \
    kernel void mlab_init_##SFX(imageblock<IBT, imageblock_layout_explicit> ib,                                       \
                                ushort2 tid [[thread_position_in_threadgroup]]) {                                     \
        Lay<IbTraits<IBT>::N> L;                                                                                      \
        mlab_empty(L);                                                                                                \
        threadgroup_imageblock IBT* p = ib.data(tid);                                                                 \
        IbTraits<IBT>::store(p, L);                                                                                   \
    }                                                                                                                 \
    fragment InsOut_##SFX mlab_ins_##SFX(IBT in [[imageblock_data]], float4 pos [[position]],                         \
                                         constant PlaneParams& pp [[buffer(0)]]) {                                    \
        bool drop;                                                                                                    \
        InsOut_##SFX o;                                                                                               \
        o.ib = mlab_fragment(in, pos.xy, pp, drop);                                                                   \
        if (drop) discard_fragment();                                                                                 \
        return o;                                                                                                     \
    }                                                                                                                 \
    [[early_fragment_tests]] fragment InsOut_##SFX mlab_insE_##SFX(IBT in [[imageblock_data]],                        \
                                                                   float4 pos [[position]],                           \
                                                                   constant PlaneParams& pp [[buffer(0)]]) {          \
        bool drop;                                                                                                    \
        InsOut_##SFX o;                                                                                               \
        o.ib = mlab_fragment(in, pos.xy, pp, drop);                                                                   \
        if (drop) discard_fragment();                                                                                 \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment InsOut_##SFX mlab_lean_##SFX(IBT in [[imageblock_data]], constant PlaneParams& pp [[buffer(0)]]) {       \
        InsOut_##SFX o;                                                                                               \
        o.ib = mlab_fragment_lean(in, pp);                                                                            \
        return o;                                                                                                     \
    }                                                                                                                 \
    fragment float4 mlab_res_##SFX(IBT in [[imageblock_data]], float4 bg [[color(0)]]) {                              \
        return mlab_resolve_fragment(in, bg);                                                                         \
    }
