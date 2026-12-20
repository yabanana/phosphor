#pragma once
// F17 (ticket 41): parser of the .cube look-table text format and the RGBA16Float packing of its table.
// C++ only (never included by a shader), portable, header-only.
#include "core/types.h"
#include <bit>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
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
    return u64(r) + u64(size) * (u64(g) + u64(size) * u64(b));
}
inline bool cubeLutEngineSize(u32 size) {
    return size == 17 || size == 33 || size == 65;
}

namespace cube_lut_detail {

inline bool isBlank(char c) {
    return c == ' ' || c == '\t';
}

// A number: only the characters 0123456789+-.eE, consumed entirely by std::strtof, finite as a float.
inline bool parseNumber(std::string_view token, float &value) {
    if (token.empty()) return false;
    for (char c : token) {
        const bool ok = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E';
        if (!ok) return false;
    }
    const std::string copy(token);
    char *end = nullptr;
    const float v = std::strtof(copy.c_str(), &end);
    if (end != copy.c_str() + copy.size() || !std::isfinite(v)) return false;
    value = v;
    return true;
}

inline bool parseThree(const std::vector<std::string_view> &tokens, size_t first, float (&v)[3]) {
    if (tokens.size() != first + 3) return false;
    for (size_t i = 0; i < 3; ++i)
        if (!parseNumber(tokens[first + i], v[i])) return false;
    return true;
}

inline bool domainValid(const CubeLut &lut) {
    for (int c = 0; c < 3; ++c)
        if (!(lut.domainMin[c] < lut.domainMax[c])) return false;
    return true;
}

inline bool fail(CubeLut &out, std::string &error, std::string message) {
    out = CubeLut{};
    error = std::move(message);
    return false;
}

} // namespace cube_lut_detail

inline bool parseCubeLut(std::string_view text, CubeLut &out, std::string &error) {
    using namespace cube_lut_detail;
    out = CubeLut{};
    error.clear();
    if (text.size() >= 3 && text[0] == char(0xEF) && text[1] == char(0xBB) && text[2] == char(0xBF)) text.remove_prefix(3);

    CubeLut lut;
    bool haveTitle = false, haveSize = false, haveMin = false, haveMax = false;
    bool tableStarted = false;
    u64 total = 0, count = 0;
    const auto startTable = [&]() -> const char * {
        if (!haveSize) return "cube: missing LUT_3D_SIZE";
        if (!domainValid(lut)) return "cube: DOMAIN_MIN must be below DOMAIN_MAX in every component";
        tableStarted = true;
        total = u64(lut.size) * lut.size * lut.size;
        lut.rgb.reserve(size_t(3 * total));
        return nullptr;
    };

    size_t pos = 0;
    for (u64 lineNo = 1;; ++lineNo) {
        const size_t nl = text.find('\n', pos);
        std::string_view line = text.substr(pos, nl == std::string_view::npos ? std::string_view::npos : nl - pos);
        const bool last = nl == std::string_view::npos;
        pos = last ? text.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        while (!line.empty() && isBlank(line.front())) line.remove_prefix(1);
        while (!line.empty() && isBlank(line.back())) line.remove_suffix(1);
        if (!line.empty() && line.front() != '#') {
            std::vector<std::string_view> tokens;
            size_t i = 0;
            while (i < line.size()) {
                while (i < line.size() && isBlank(line[i])) ++i;
                const size_t start = i;
                while (i < line.size() && !isBlank(line[i])) ++i;
                if (i > start) tokens.push_back(line.substr(start, i - start));
            }
            const std::string_view key = tokens[0];
            const char c0 = key[0];
            const bool numeric = (c0 >= '0' && c0 <= '9') || c0 == '+' || c0 == '-' || c0 == '.';
            const std::string where = "cube: line " + std::to_string(lineNo) + ": ";
            if (!numeric) {
                if (tableStarted) return fail(out, error, where + "keyword after the table data");
                if (key == "LUT_1D_SIZE") return fail(out, error, where + "LUT_1D_SIZE is not supported (3D tables only)");
                bool *seen = key == "TITLE"         ? &haveTitle
                             : key == "LUT_3D_SIZE" ? &haveSize
                             : key == "DOMAIN_MIN"  ? &haveMin
                             : key == "DOMAIN_MAX"  ? &haveMax
                                                    : nullptr;
                if (!seen) return fail(out, error, where + "unknown keyword " + std::string(key));
                if (*seen) return fail(out, error, where + "duplicate " + std::string(key));
                *seen = true;
                if (key == "LUT_3D_SIZE") {
                    bool ok = tokens.size() == 2 && tokens[1].size() >= 1 && tokens[1].size() <= 3;
                    u32 n = 0;
                    if (ok)
                        for (char d : tokens[1]) {
                            if (d < '0' || d > '9') ok = false;
                            else n = n * 10 + u32(d - '0');
                        }
                    if (!ok || n < CUBE_LUT_MIN_SIZE || n > CUBE_LUT_MAX_SIZE)
                        return fail(out, error, where + "LUT_3D_SIZE expects one integer in [2, 65]");
                    lut.size = n;
                } else if (key != "TITLE") {
                    float v[3];
                    if (!parseThree(tokens, 1, v))
                        return fail(out, error, where + std::string(key) + " expects three finite numbers");
                    for (int c = 0; c < 3; ++c) (key == "DOMAIN_MIN" ? lut.domainMin : lut.domainMax)[c] = v[c];
                }
            } else {
                if (!tableStarted)
                    if (const char *message = startTable()) return fail(out, error, message);
                float v[3];
                if (!parseThree(tokens, 0, v)) return fail(out, error, where + "a table line expects three finite numbers");
                if (count < total) lut.rgb.insert(lut.rgb.end(), v, v + 3);
                ++count;
            }
        }
        if (last) break;
    }
    if (!tableStarted)
        if (const char *message = startTable()) return fail(out, error, message);
    if (count != total)
        return fail(out, error, "cube: expected " + std::to_string(total) + " table lines, found " + std::to_string(count));
    out = std::move(lut);
    return true;
}
// IEEE 754 binary16 word of `value`, rounded to nearest, ties to even; magnitudes of 65520 or more (and infinities and NaN)
// saturate to the largest finite half with the sign.
inline u16 cubeLutHalf(float value) {
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = (bits >> 16) & 0x8000u;
    const u32 mag = bits & 0x7fffffffu;
    if (mag >= 0x477ff000u) return u16(sign | 0x7bffu);
    if (mag < 0x33000001u) return u16(sign);
    const int e = int(mag >> 23) - 127;
    const u32 m = (mag & 0x7fffffu) | 0x800000u;
    u32 shift, h;
    if (e >= -14) {
        shift = 13;
        h = (u32(e + 15) << 10) + ((m >> 13) & 0x3ffu);
    } else {
        shift = u32(13 + (-14 - e));
        h = m >> shift;
    }
    const u32 rem = m & ((1u << shift) - 1u);
    const u32 halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (h & 1u))) h += 1;
    return u16(sign | h);
}

// 4 * N^3 words, entry k as (r, g, b, 1.0): the memory order of an N x N x N 3D texture (x red, y green, z blue).
inline void cubeLutPackRgba16f(const CubeLut &lut, std::vector<u16> &out) {
    const size_t entries = size_t(lut.size) * lut.size * lut.size;
    out.resize(4 * entries);
    for (size_t k = 0; k < entries; ++k) {
        out[4 * k] = cubeLutHalf(lut.rgb[3 * k]);
        out[4 * k + 1] = cubeLutHalf(lut.rgb[3 * k + 1]);
        out[4 * k + 2] = cubeLutHalf(lut.rgb[3 * k + 2]);
        out[4 * k + 3] = 0x3c00;
    }
}

} // namespace phosphor
