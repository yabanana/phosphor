#pragma once

// ---------------------------------------------------------------------------
// F17 ticket 05 -- the prelude of every shared post kernel header: one source compiled by C++ (doctest) and by MSL
// (shaders/post_*.metal).  It defines POST_FN, the vector types post_f2/3/4, the POST_ float macros and POST_FLOAT_BITS.
// The MSL spellings are qualified with metal:: because a header is compiled BEFORE the using-directive of its shader
// file.  fp_strict.h is included so that a later F17 header can mark a function PHOSPHOR_FP_STRICT without defining the
// macro itself.  Like every F17 shared header, the types live inside namespace phosphor in both languages (u32 exists
// in MSL only there).
// ---------------------------------------------------------------------------
#include "renderer/gpu_types.h"
#include "renderer/fp_strict.h"

#ifdef __METAL_VERSION__
#define POST_FN static inline __attribute__((unused))
#define POST_MAX(a, b) metal::max((a), (b))
#define POST_MIN(a, b) metal::min((a), (b))
#define POST_CLAMP(x, lo, hi) metal::clamp((x), (lo), (hi))
#define POST_FLOOR(x) metal::floor(x)
#define POST_LOG2(x) metal::log2(x)
#define POST_EXP2(x) metal::exp2(x)
#define POST_SQRT(x) metal::sqrt(x)
#define POST_FLOAT_BITS(x) as_type<uint>(x)
#else
#include <bit>
#include <cmath>
#define POST_FN inline
#define POST_MAX(a, b) std::fmax((a), (b))
#define POST_MIN(a, b) std::fmin((a), (b))
#define POST_CLAMP(x, lo, hi) std::fmin(std::fmax((x), (lo)), (hi))
#define POST_FLOOR(x) std::floor(x)
#define POST_LOG2(x) std::log2(x)
#define POST_EXP2(x) std::exp2(x)
#define POST_SQRT(x) std::sqrt(x)
#define POST_FLOAT_BITS(x) std::bit_cast<u32>(x)
#endif

namespace phosphor {
#ifdef __METAL_VERSION__
typedef float2 post_f2;
typedef float3 post_f3;
typedef float4 post_f4;
#else
struct post_f2 { float x, y; };
struct post_f3 { float x, y, z; };
struct post_f4 { float x, y, z, w; };

inline post_f2 operator+(post_f2 a, post_f2 b) { return post_f2{a.x + b.x, a.y + b.y}; }
inline post_f2 operator-(post_f2 a, post_f2 b) { return post_f2{a.x - b.x, a.y - b.y}; }
inline post_f2 operator*(post_f2 a, post_f2 b) { return post_f2{a.x * b.x, a.y * b.y}; }
inline post_f2 operator+(post_f2 a, float s) { return post_f2{a.x + s, a.y + s}; }
inline post_f2 operator-(post_f2 a, float s) { return post_f2{a.x - s, a.y - s}; }
inline post_f2 operator*(post_f2 a, float s) { return post_f2{a.x * s, a.y * s}; }
inline post_f2 operator*(float s, post_f2 a) { return post_f2{s * a.x, s * a.y}; }

inline post_f3 operator+(post_f3 a, post_f3 b) { return post_f3{a.x + b.x, a.y + b.y, a.z + b.z}; }
inline post_f3 operator-(post_f3 a, post_f3 b) { return post_f3{a.x - b.x, a.y - b.y, a.z - b.z}; }
inline post_f3 operator*(post_f3 a, post_f3 b) { return post_f3{a.x * b.x, a.y * b.y, a.z * b.z}; }
inline post_f3 operator+(post_f3 a, float s) { return post_f3{a.x + s, a.y + s, a.z + s}; }
inline post_f3 operator-(post_f3 a, float s) { return post_f3{a.x - s, a.y - s, a.z - s}; }
inline post_f3 operator*(post_f3 a, float s) { return post_f3{a.x * s, a.y * s, a.z * s}; }
inline post_f3 operator*(float s, post_f3 a) { return post_f3{s * a.x, s * a.y, s * a.z}; }

inline post_f4 operator+(post_f4 a, post_f4 b) { return post_f4{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline post_f4 operator-(post_f4 a, post_f4 b) { return post_f4{a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline post_f4 operator*(post_f4 a, post_f4 b) { return post_f4{a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
inline post_f4 operator+(post_f4 a, float s) { return post_f4{a.x + s, a.y + s, a.z + s, a.w + s}; }
inline post_f4 operator-(post_f4 a, float s) { return post_f4{a.x - s, a.y - s, a.z - s, a.w - s}; }
inline post_f4 operator*(post_f4 a, float s) { return post_f4{a.x * s, a.y * s, a.z * s, a.w * s}; }
inline post_f4 operator*(float s, post_f4 a) { return post_f4{s * a.x, s * a.y, s * a.z, s * a.w}; }
#endif
} // namespace phosphor
