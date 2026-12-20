#pragma once
// F17 (ticket 41): parser of the .cube look-table text format and the RGBA16Float packing of its table.
// C++ only (never included by a shader), portable, header-only.
#include "core/types.h"
#include <bit>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

inline constexpr u32 CUBE_LUT_MIN_SIZE = 2;
inline constexpr u32 CUBE_LUT_MAX_SIZE = 65; // the largest table the engine loads (engine policy; [R126] allows 256)

struct CubeLut {
    u32 size = 0;                            // N, entries per axis
    float domainMin[3] = {0.0f, 0.0f, 0.0f}; // input domain of each component ([R126] §5.6)
    float domainMax[3] = {1.0f, 1.0f, 1.0f};
    std::vector<float> rgb; // 3 * N^3 floats, any finite values ([R126] §5.7), entry (r, g, b) starts at 3 * cubeLutIndex(N, r, g, b)

    bool unitDomain() const {
        return domainMin[0] == 0.0f && domainMin[1] == 0.0f && domainMin[2] == 0.0f && domainMax[0] == 1.0f &&
               domainMax[1] == 1.0f && domainMax[2] == 1.0f;
    }
};

inline u64 cubeLutIndex(u32 size, u32 r, u32 g, u32 b) {
    (void)size; (void)r; (void)g; (void)b;
    return 0;
}
inline bool cubeLutEngineSize(u32 size) {
    (void)size;
    return false;
}
inline bool parseCubeLut(std::string_view text, CubeLut &out, std::string &error) {
    (void)text; (void)out; (void)error;
    return false;
}
inline u16 cubeLutHalf(float value) {
    (void)value;
    return 0;
}
inline void cubeLutPackRgba16f(const CubeLut &lut, std::vector<u16> &out) {
    (void)lut; (void)out;
}

} // namespace phosphor
