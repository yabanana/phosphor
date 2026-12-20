#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
using namespace metal;
using namespace phosphor;

// Spelling check of the MSL column of the prelude macros (ticket 05): each expansion, as text, must equal the contract.
#define POST_PROBE_STR_(...) #__VA_ARGS__
#define POST_PROBE_STR(...) POST_PROBE_STR_(__VA_ARGS__)
template <int N, int M>
constexpr bool postProbeSpelledAs(const constant char (&got)[N], const constant char (&want)[M]) {
    if (N != M)
        return false;
    for (int i = 0; i < N; ++i)
        if (got[i] != want[i])
            return false;
    return true;
}
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FN), "static inline __attribute__((unused))"), "POST_FN");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_MAX(a, b)), "metal::max((a), (b))"), "POST_MAX");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_MIN(a, b)), "metal::min((a), (b))"), "POST_MIN");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_CLAMP(x, lo, hi)), "metal::clamp((x), (lo), (hi))"), "POST_CLAMP");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FLOOR(x)), "metal::floor(x)"), "POST_FLOOR");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_LOG2(x)), "metal::log2(x)"), "POST_LOG2");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_EXP2(x)), "metal::exp2(x)"), "POST_EXP2");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_SQRT(x)), "metal::sqrt(x)"), "POST_SQRT");
static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FLOAT_BITS(x)), "as_type<uint>(x)"), "POST_FLOAT_BITS");

kernel void post_common_probe(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    const u32 bits = POST_FLOAT_BITS(1.0f) & POST_FLOAT_ABS_MASK; // u32 and a u32 constant of a shared header, in MSL
    const float m = POST_CLAMP(POST_FLOOR(POST_SQRT(POST_EXP2(POST_LOG2(4.0f)))), POST_MIN(0.0f, 1.0f), POST_MAX(2.0f, 3.0f));
    if (tid == 0) {
        out[0] = (postIsNaN(1.0f) || bits == 0u) ? 0.0f : postLuminance(float3(1.0f));
        out[1] = m; // the MSL column of the seven POST_ float macros
    }
}
