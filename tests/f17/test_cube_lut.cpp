#include <doctest/doctest.h>

#include "renderer/post/cube_lut.h"

#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// 14 lines, each ending with '\n'; line 6 is empty; the table lines are lines 7 to 14.
const std::string kIdentity2 = R"(# identity, two entries per axis
TITLE "identity 2"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0

0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
)";

// The 24 floats of lines 7 to 14 of kIdentity2, red fastest.
const float kIdentityTable[24] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1};

using LineEdits = std::vector<std::pair<int, std::string>>; // (line number of kIdentity2, text without '\n')

std::vector<std::string> identityLines() {
    std::vector<std::string> lines;
    std::string current;
    for (char c : kIdentity2) {
        if (c == '\n') {
            lines.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    return lines;
}

const std::string *find(const LineEdits &edits, int line) {
    for (const auto &e : edits)
        if (e.first == line) return &e.second;
    return nullptr;
}

std::string edit(const LineEdits &replace = {}, const LineEdits &insertAfter = {}, const std::vector<int> &remove = {},
                 const char *append = nullptr) {
    const std::vector<std::string> lines = identityLines();
    std::string out;
    for (int i = 1; i <= int(lines.size()); ++i) {
        bool removed = false;
        for (int r : remove) removed = removed || r == i;
        if (!removed) {
            const std::string *rep = find(replace, i);
            out += (rep ? *rep : lines[size_t(i - 1)]) + "\n";
        }
        if (const std::string *ins = find(insertAfter, i)) out += *ins + "\n";
    }
    if (append) out += std::string(append) + "\n";
    return out;
}

std::string replaceAllNewlines(const std::string &text, const char *with) {
    std::string out;
    for (char c : text) {
        if (c == '\n') out += with;
        else out.push_back(c);
    }
    return out;
}

const std::string kSeven = edit({}, {}, {14});
const std::string kNine = edit({}, {}, {}, "1 1 1");
const std::string kNoSize = edit({}, {}, {3});
const std::string kOutside = edit({{8, "1.5 0 0"}, {13, "0 1 -0.25"}});
const std::string kCrlf = replaceAllNewlines(kIdentity2, "\r\n");
const std::string kOneD = edit({{3, "LUT_1D_SIZE 2"}});
const std::string kUnknown = edit({}, {{3, "LUT_3D_INPUT_RANGE 0.0 1.0"}});
const std::string kSizeOne = edit({{3, "LUT_3D_SIZE 1"}});
const std::string kSize66 = edit({{3, "LUT_3D_SIZE 66"}});
const std::string kSizeFloat = edit({{3, "LUT_3D_SIZE 2.0"}});
const std::string kInverted = edit({{4, "DOMAIN_MIN 1.0 0.0 0.0"}});
const std::string kWide = edit({{4, "DOMAIN_MIN -1 -1 -1"}, {5, "DOMAIN_MAX 2 2 2"}});
const std::string kBom = std::string("\xEF\xBB\xBF") + kIdentity2;
const std::string kQuote = edit({}, {{3, "\"look\" 1"}});
const std::string kHex = edit({{8, "0x1p-1 0 0"}});
const std::string kMixed = edit({}, {{8, "  # comment"}, {10, ""}});
const std::string kDupTitle = edit({}, {{2, "TITLE \"again\""}});
const std::string kDupSize = edit({}, {{3, "LUT_3D_SIZE 2"}});
const std::string kDomainTwo = edit({{4, "DOMAIN_MIN 0.0 0.0"}});
const std::string kDomainFour = edit({{5, "DOMAIN_MAX 1.0 1.0 1.0 1.0"}});
const std::string kDomainWord = edit({{4, "DOMAIN_MIN 0.0 0.0 zero"}});
const std::string kDomainHuge = edit({{5, "DOMAIN_MAX 1.0 1.0 1e39"}});
const std::string kHuge = edit({{8, "1e39 0 0"}});
const std::string kTwoCr = edit({{8, "1 0 0\r\r"}});
const std::string kTwoNumbers = edit({{8, "1 0"}});
const std::string kFloatMax = edit({{8, "3.4e38 0 0"}});
const std::string kLateTitle = edit({}, {}, {}, "TITLE \"late\"");
const std::string kSizeLate = edit({}, {}, {3}, "LUT_3D_SIZE 2");
const std::string kHeaderOnly = edit({}, {}, {7, 8, 9, 10, 11, 12, 13, 14});
const std::string kInvertedHeader = edit({{4, "DOMAIN_MIN 1.0 0.0 0.0"}}, {}, {7, 8, 9, 10, 11, 12, 13, 14});
const std::string kSize65 = edit({{3, "LUT_3D_SIZE 65"}});
const std::string kSizePlus = edit({{3, "LUT_3D_SIZE +2"}});
const std::string kSize02 = edit({{3, "LUT_3D_SIZE 02"}});
const std::string kLower = edit({{2, "title \"identity 2\""}});
const std::string kDupMin = edit({}, {{5, "DOMAIN_MIN 0.0"}});
const std::string kDupMax = edit({}, {{5, "DOMAIN_MAX 1.0 1.0 1.0"}});
const std::string kTabs = edit({{3, "LUT_3D_SIZE\t2"}, {8, "\t1\t0  0 \t"}});

bool refusedWith(const std::string &text, const char *message) {
    CubeLut lut;
    std::string error;
    const bool ok = parseCubeLut(text, lut, error);
    return !ok && error.find(message) != std::string::npos;
}

bool sameTableAsIdentity(const std::string &text, u32 expectedSize = 2) {
    CubeLut lut;
    std::string error;
    if (!parseCubeLut(text, lut, error) || !error.empty() || lut.size != expectedSize || lut.rgb.size() != 24) return false;
    for (int i = 0; i < 24; ++i)
        if (lut.rgb[size_t(i)] != kIdentityTable[i]) return false;
    return true;
}

} // namespace

TEST_CASE("F17 41: a two-per-axis identity parses with the red index fastest") {
    CubeLut lut;
    std::string error;
    REQUIRE(parseCubeLut(kIdentity2, lut, error));
    CHECK(error.empty());
    CHECK(lut.size == 2);
    CHECK(lut.rgb.size() == 24);
    CHECK(lut.unitDomain());
    for (u32 b = 0; b < 2; ++b)
        for (u32 g = 0; g < 2; ++g)
            for (u32 r = 0; r < 2; ++r) {
                const size_t at = size_t(3 * cubeLutIndex(2, r, g, b));
                REQUIRE(at + 2 < lut.rgb.size());
                CHECK(lut.rgb[at] == float(r));
                CHECK(lut.rgb[at + 1] == float(g));
                CHECK(lut.rgb[at + 2] == float(b));
            }
    // entries (1, 0, 0), (0, 1, 0) and (0, 0, 1) at the literal positions of the table
    CHECK(lut.rgb[3] == 1.0f);
    CHECK(lut.rgb[4] == 0.0f);
    CHECK(lut.rgb[5] == 0.0f);
    CHECK(lut.rgb[6] == 0.0f);
    CHECK(lut.rgb[7] == 1.0f);
    CHECK(lut.rgb[8] == 0.0f);
    CHECK(lut.rgb[12] == 0.0f);
    CHECK(lut.rgb[13] == 0.0f);
    CHECK(lut.rgb[14] == 1.0f);
    CHECK(cubeLutIndex(2, 1, 0, 0) == 1);
    CHECK(cubeLutIndex(2, 0, 1, 0) == 2);
    CHECK(cubeLutIndex(2, 0, 0, 1) == 4);
    CHECK(cubeLutIndex(17, 16, 16, 16) == 4912);
}

TEST_CASE("F17 41: a wrong number of table lines is refused") {
    CHECK(refusedWith(kSeven, "cube: expected 8 table lines, found 7"));
    CHECK(refusedWith(kNine, "cube: expected 8 table lines, found 9"));
}

TEST_CASE("F17 41: a missing LUT_3D_SIZE is refused") {
    CHECK(refusedWith(kNoSize, "cube: missing LUT_3D_SIZE"));
}

TEST_CASE("F17 41: table values outside the domain are accepted unchanged") {
    CubeLut lut;
    std::string error;
    REQUIRE(parseCubeLut(kOutside, lut, error));
    CHECK(error.empty());
    REQUIRE(lut.rgb.size() == 24);
    CHECK(lut.rgb[3] == 1.5f);
    CHECK(lut.rgb[20] == -0.25f);
}

TEST_CASE("F17 41: comments, blank lines, CRLF, TITLE and DOMAIN lines are accepted") {
    CHECK(sameTableAsIdentity(kIdentity2));
    CHECK(sameTableAsIdentity(kCrlf));
    CHECK(sameTableAsIdentity(kWide));
    CHECK(sameTableAsIdentity(kBom));
    CHECK(sameTableAsIdentity(kMixed));
    CHECK(sameTableAsIdentity(kSize02));
    CubeLut lut;
    std::string error;
    REQUIRE(parseCubeLut(kWide, lut, error));
    CHECK(!lut.unitDomain());
    CHECK(lut.domainMin[0] == -1.0f);
    CHECK(lut.domainMax[2] == 2.0f);
    REQUIRE(parseCubeLut(kSize02, lut, error));
    CHECK(lut.size == 2);
}

TEST_CASE("F17 41: LUT_1D_SIZE, unknown keywords, bad sizes and inverted domains are refused") {
    CHECK(refusedWith(kOneD, "cube: line 3: LUT_1D_SIZE is not supported (3D tables only)"));
    CHECK(refusedWith(kUnknown, "cube: line 4: unknown keyword LUT_3D_INPUT_RANGE"));
    CHECK(refusedWith(kQuote, "cube: line 4: unknown keyword \"look\""));
    CHECK(refusedWith(kSizeOne, "cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]"));
    CHECK(refusedWith(kSize66, "cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]"));
    CHECK(refusedWith(kSizeFloat, "cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]"));
    CHECK(refusedWith(kInverted, "cube: DOMAIN_MIN must be below DOMAIN_MAX in every component"));
    CHECK(refusedWith(kHex, "cube: line 8: a table line expects three finite numbers"));
    CHECK(refusedWith(kSizePlus, "cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]"));
    CHECK(refusedWith(kSize65, "cube: expected 274625 table lines, found 8"));
    CHECK(refusedWith(kLower, "cube: line 2: unknown keyword title"));
}

TEST_CASE("F17 41: half conversion rounds to nearest even and saturates") {
    CHECK(cubeLutHalf(0.0f) == 0x0000);
    CHECK(cubeLutHalf(1.0f) == 0x3c00);
    CHECK(cubeLutHalf(0.5f) == 0x3800);
    CHECK(cubeLutHalf(0.03125f) == 0x2800);
    CHECK(cubeLutHalf(0.1f) == 0x2e66);
    CHECK(cubeLutHalf(0.7f) == 0x399a);
    CHECK(cubeLutHalf(2.0f) == 0x4000);
    CHECK(cubeLutHalf(65504.0f) == 0x7bff);
    CHECK(cubeLutHalf(-0.25f) == 0xb400);
    CHECK(cubeLutHalf(1e-8f) == 0x0000);
    CHECK(cubeLutHalf(5.9604644775390625e-08f) == 0x0001); // 2^-24
    CHECK(cubeLutHalf(1.00048828125f) == 0x3c00);          // 1 + 2^-11, exact tie, even
    CHECK(cubeLutHalf(1.00146484375f) == 0x3c02);          // 1 + 3 * 2^-11, exact tie, even
    CHECK(cubeLutHalf(1.0e6f) == 0x7bff);
    CHECK(cubeLutHalf(-65520.0f) == 0xfbff);
    CHECK(cubeLutHalf(std::numeric_limits<float>::infinity()) == 0x7bff);
    CHECK(cubeLutHalf(std::numeric_limits<float>::quiet_NaN()) == 0x7bff);
}

TEST_CASE("F17 41: packing writes size^3 RGBA words in table order with alpha one") {
    CubeLut lut;
    std::string error;
    REQUIRE(parseCubeLut(kIdentity2, lut, error));
    std::vector<u16> words;
    cubeLutPackRgba16f(lut, words);
    REQUIRE(words.size() == 32);
    const u16 first[4] = {0, 0, 0, 0x3c00};
    const u16 second[4] = {0x3c00, 0, 0, 0x3c00};
    const u16 last[4] = {0x3c00, 0x3c00, 0x3c00, 0x3c00};
    for (int i = 0; i < 4; ++i) {
        CHECK(words[size_t(i)] == first[i]);
        CHECK(words[size_t(4 + i)] == second[i]);
        CHECK(words[size_t(28 + i)] == last[i]);
    }
}

TEST_CASE("F17 41: only 17, 33 and 65 are engine sizes") {
    CHECK(cubeLutEngineSize(17));
    CHECK(cubeLutEngineSize(33));
    CHECK(cubeLutEngineSize(65));
    CHECK(!cubeLutEngineSize(2));
    CHECK(!cubeLutEngineSize(9));
    CHECK(!cubeLutEngineSize(16));
    CHECK(!cubeLutEngineSize(32));
    CHECK(!cubeLutEngineSize(64));
    CHECK(!cubeLutEngineSize(66));
}

TEST_CASE("F17 41: duplicate keywords are refused") {
    CHECK(refusedWith(kDupTitle, "cube: line 3: duplicate TITLE"));
    CHECK(refusedWith(kDupSize, "cube: line 4: duplicate LUT_3D_SIZE"));
    CHECK(refusedWith(kDupMin, "cube: line 6: duplicate DOMAIN_MIN"));
    CHECK(refusedWith(kDupMax, "cube: line 6: duplicate DOMAIN_MAX"));
}

TEST_CASE("F17 41: bad DOMAIN lines are refused") {
    CHECK(refusedWith(kDomainTwo, "cube: line 4: DOMAIN_MIN expects three finite numbers"));
    CHECK(refusedWith(kDomainFour, "cube: line 5: DOMAIN_MAX expects three finite numbers"));
    CHECK(refusedWith(kDomainWord, "cube: line 4: DOMAIN_MIN expects three finite numbers"));
    CHECK(refusedWith(kDomainHuge, "cube: line 5: DOMAIN_MAX expects three finite numbers"));
}

TEST_CASE("F17 41: table numbers are finite 32-bit floats separated by spaces and tabs only") {
    CHECK(refusedWith(kHuge, "cube: line 8: a table line expects three finite numbers"));
    CHECK(refusedWith(kTwoCr, "cube: line 8: a table line expects three finite numbers"));
    CHECK(refusedWith(kTwoNumbers, "cube: line 8: a table line expects three finite numbers"));
    CubeLut lut;
    std::string error;
    REQUIRE(parseCubeLut(kFloatMax, lut, error));
    CHECK(error.empty());
    REQUIRE(lut.rgb.size() == 24);
    CHECK(lut.rgb[3] == 3.4e38f);
    CHECK(sameTableAsIdentity(kTabs));
}

TEST_CASE("F17 41: a keyword after the table and a table line before the size are refused") {
    CHECK(refusedWith(kLateTitle, "cube: line 15: keyword after the table data"));
    CHECK(refusedWith(kSizeLate, "cube: missing LUT_3D_SIZE"));
}

TEST_CASE("F17 41: an empty text and a header without table lines are refused") {
    CHECK(refusedWith(std::string(), "cube: missing LUT_3D_SIZE"));
    CHECK(refusedWith(kHeaderOnly, "cube: expected 8 table lines, found 0"));
    CHECK(refusedWith(kInvertedHeader, "cube: DOMAIN_MIN must be below DOMAIN_MAX in every component"));
}

TEST_CASE("F17 41: parseCubeLut resets out and error on entry") {
    CubeLut out;
    std::string error;
    out.size = 5;
    out.rgb.assign(3, 1.0f);
    out.domainMin[0] = -1.0f;
    error = "stale";
    CHECK(!parseCubeLut(kSeven, out, error));
    CHECK(error == "cube: expected 8 table lines, found 7");
    CHECK(out.size == 0);
    CHECK(out.rgb.empty());
    CHECK(out.domainMin[0] == 0.0f);

    out.size = 5;
    out.rgb.assign(3, 1.0f);
    out.domainMin[0] = -1.0f;
    error = "stale";
    CHECK(parseCubeLut(kIdentity2, out, error));
    CHECK(error.empty());
    CHECK(out.size == 2);
    CHECK(out.rgb.size() == 24);
    CHECK(out.domainMin[0] == 0.0f);
}
