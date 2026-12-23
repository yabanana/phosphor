#pragma once
#include <metal_stdlib>
using namespace metal;

inline uint giHash(uint x) { x ^= x>>16; x *= 0x7feb352du; x ^= x>>15; x *= 0x846ca68bu; return x^(x>>16); }
inline float giSign(float x) { return x < 0.0f ? -1.0f : 1.0f; }
inline float2 giOctEncode(float3 d) {
    d /= max(abs(d.x)+abs(d.y)+abs(d.z),1e-20f);
    return d.z<0.0f ? float2((1.0f-abs(d.y))*giSign(d.x),(1.0f-abs(d.x))*giSign(d.y)) : float2(d.x,d.y);
}
