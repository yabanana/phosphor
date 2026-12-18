// F16 ticket 10: the blending-array overflow mark (src/renderer/oit_rows.h), the resolve's counters and the overflow view
// (src/renderer/oit_composite_math.h, shaders/transparency.metal), the accounting and graph shape (transparency_pass_rules.h) and
// the source scans of the module, the lane and the hooks.  M1-M4 the mark, C1-C3 constants / predicates / count to mark, D1-D2 the
// overflow view through 09a's composite and the parameter word, H1-H2 the counter accounting and the graph, O4 / O5 the OIT-4 / OIT-5
// previews through the real 04 rigs, P1-P5 the source scans.  Every expected value is typed from the ticket, decisions 01 / 02 / 12,
// the existing doctests or the brief (.scratch/f16/briefs/10.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "renderer/transparency_bindings.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "testbench/transparency_validation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparency_draw.cpp) --------------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines.  Newlines are kept.
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

// Index of the delimiter that closes the one at `open` (`open` is a '(' or a '{'), or npos.
size_t matching(const std::string& s, size_t open) {
    const char o = s[open];
    const char c = o == '(' ? ')' : '}';
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == o) ++depth;
        if (s[i] == c && --depth == 0) return i;
    }
    return std::string::npos;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// `text` with the FIRST `from` replaced by `to`; unchanged when `from` is absent (a canary that finds nothing changes nothing).
std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    return text.substr(0, at) + to + text.substr(at + from.size());
}

std::string trimmed(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r");
    return line.substr(first, last - first + 1);
}

// The trimmed lines of `text` whose first non-blank character is '#', or that start with `using namespace` when `withUsing`.
std::vector<std::string> directiveLines(const std::string& text, bool withUsing) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (t.empty()) continue;
        if (t[0] == '#' || (withUsing && t.rfind("using namespace", 0) == 0)) lines.push_back(t);
    }
    return lines;
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

// Comments, strings and preprocessor lines removed, then every whitespace character removed.
std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

// Body (between the braces) of the function whose whitespace-free head ends in '{'; empty when absent.
std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

// Every needle occurs exactly once in `hay`, and in the given order.
bool inOrderOnce(const std::string& hay, const std::vector<std::string>& needles) {
    size_t previous = 0;
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
        const size_t at = hay.find(n);
        if (at < previous) return false;
        previous = at + n.size();
    }
    return true;
}

bool eachOnce(const std::string& hay, const std::vector<std::string>& needles) {
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
    }
    return true;
}

// `code` with the one occurrence of `from` replaced by `to` (the anchor is required to exist exactly once).
std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- row helpers (copies of tests/test_oit_rows.cpp) -------------------------------------------------------------------------------
// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

u32 bitsOf(float v) { return std::bit_cast<u32>(v); }

// The model of MSL's half(x): round to nearest even, the result as a float.
float toHalf(float x) {
    const u32 bits = std::bit_cast<u32>(x);
    const u32 sign = bits & 0x80000000u;
    const float a  = std::bit_cast<float>(bits & 0x7FFFFFFFu);
    if (!(a < std::numeric_limits<float>::infinity())) return x;
    if (a >= 65520.0f) return std::bit_cast<float>(sign | 0x7F800000u);
    const int e   = a == 0.0f ? -14 : std::max(-14, std::ilogb(a));
    const float q = std::ldexp(1.0f, e - 10);
    const float r = std::nearbyint(a / q) * q;
    return std::bit_cast<float>(sign | std::bit_cast<u32>(r));
}

OitRow row(float r, float g, float b, float t, float z) { return OitRow{r, g, b, t, z}; }

OitRows emptyRows() { return OitRows{oitEmptyRow(), oitEmptyRow(), oitEmptyRow(), oitEmptyRow()}; }

void checkRow(const OitRow& got, const OitRow& want) {
    CHECK(got.r == want.r);
    CHECK(got.g == want.g);
    CHECK(got.b == want.b);
    CHECK(got.t == want.t);
    CHECK(got.z == want.z);
}

// The five rows of 09b's R3 / R4.
OitRow rowA() { return row(1.0f, 0.0f, 0.0f, 0.5f, 0.8f); }
OitRow rowB() { return row(0.0f, 1.0f, 0.0f, 0.5f, 0.6f); }
OitRow rowC() { return row(0.0f, 0.0f, 1.0f, 0.5f, 0.4f); }
OitRow rowD() { return row(0.5f, 0.25f, 0.125f, 0.75f, 0.3f); }
OitRow rowE() { return row(0.25f, 0.5f, 1.0f, 0.25f, 0.2f); }

// A, B, C, D, E inserted in that order into four empty rows.
OitRows five() {
    OitRows rows                  = emptyRows();
    const std::array<OitRow, 5> f = {rowA(), rowB(), rowC(), rowD(), rowE()};
    for (const OitRow& fragment : f) rows = oitInsert(rows, fragment);
    return rows;
}

// 09b's oitInsert (base text, before ticket 10), without the pragma: compares against the SIGNED z3.
OitRows oitInsertBefore10(OitRows rows, OitRow f) {
    OitRows out  = rows;
    OitRow carry = f;
    const bool in0 = oitInFront(carry.z, rows.r0.z);
    out.r0         = in0 ? carry : rows.r0;
    carry          = in0 ? rows.r0 : carry;
    const bool in1 = oitInFront(carry.z, rows.r1.z);
    out.r1         = in1 ? carry : rows.r1;
    carry          = in1 ? rows.r1 : carry;
    const bool in2 = oitInFront(carry.z, rows.r2.z);
    out.r2         = in2 ? carry : rows.r2;
    carry          = in2 ? rows.r2 : carry;
    const bool in3 = oitInFront(carry.z, rows.r3.z);
    out.r3         = in3 ? carry : rows.r3;
    carry          = in3 ? rows.r3 : carry;
    out.r3         = oitMergeRows(out.r3, carry);
    return out;
}

OitRow storedRow(const OitRow& x) {
    return OitRow{toHalf(oitHalfRange(x.r)), toHalf(oitHalfRange(x.g)), toHalf(oitHalfRange(x.b)), toHalf(x.t), x.z};
}

// The fragment's write-back (09b's D6 i): r, g, b, t go through half, z is unchanged.
OitRows stored(const OitRows& rows) { return OitRows{storedRow(rows.r0), storedRow(rows.r1), storedRow(rows.r2), storedRow(rows.r3)}; }

// 09a's resolve: the four sums of the rows.
OitAccum sumsOf(const OitRows& r) {
    OitAccum a = oitResolveBegin();
    a          = oitResolveStep(a, r.r0.r, r.r0.g, r.r0.b, r.r0.t);
    a          = oitResolveStep(a, r.r1.r, r.r1.g, r.r1.b, r.r1.t);
    a          = oitResolveStep(a, r.r2.r, r.r2.g, r.r2.b, r.r2.t);
    a          = oitResolveStep(a, r.r3.r, r.r3.g, r.r3.b, r.r3.t);
    return a;
}

bool sameBits(const OitRow& x, const OitRow& y) { return std::memcmp(&x, &y, sizeof(OitRow)) == 0; }

// --- H helpers (copies of tests/test_transparency_pass.cpp) ------------------------------------------------------------------------
struct CountersUnderTest : TransparencyPassState {
    using TransparencyPassState::recordCounters;
    using TransparencyPassState::update;
};

TransparencyFrameFacts facts(bool effective, u32 blended, bool listRuns, bool final) {
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = blended;
    f.listRuns         = listRuns;
    f.pipelinesFinal   = final;
    return f;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

struct StandIn {
    rg::TextureRef depth;
    rg::TextureRef hdr;
    rg::BufferRef counters;
    TransparencyGraphRefs refs;
};

// 09a's stand-in graph (RGBA16Float HDR 960 x 540, Depth32Float 1280 x 720); with `withCounters` the draw refs carry the import.
StandIn buildStandIn(rg::RenderGraph& g, const TransparencyPassState& state, bool withCounters) {
    StandIn s;
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        rg::ClearValue depthClear;
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, depthClear);
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA16Float, 960, 540}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    if (withCounters) {
        s.counters   = importTransparencyCounters(g);
        draw.counters = s.counters;
    }
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

int resourceNamed(const rg::RenderGraph& g, const std::string& name) {
    const auto& resources = g.resources();
    for (size_t i = 0; i < resources.size(); ++i)
        if (resources[i].name == name) return static_cast<int>(i);
    return -1;
}

bool sameBarriers(const rg::CompiledGraph& a, const rg::CompiledGraph& b) {
    if (a.barriers.size() != b.barriers.size()) return false;
    for (size_t i = 0; i < a.barriers.size(); ++i) {
        const rg::PassBarriers& x = a.barriers[i];
        const rg::PassBarriers& y = b.barriers[i];
        if (x.position != y.position || x.barriers.size() != y.barriers.size()) return false;
        for (size_t k = 0; k < x.barriers.size(); ++k) {
            if (x.barriers[k].scope != y.barriers[k].scope || x.barriers[k].afterStages != y.barriers[k].afterStages ||
                x.barriers[k].beforeStages != y.barriers[k].beforeStages || x.barriers[k].aliasing != y.barriers[k].aliasing)
                return false;
        }
    }
    return true;
}

} // namespace

// ===== M1-M4: the mark ====================================================================================================================

TEST_CASE("F16 10 M1: oitRowDepth is |z| and keeps the sign of a zero") {
    CHECK(oitRowDepth(0.5f) == 0.5f);
    CHECK(oitRowDepth(-0.5f) == 0.5f);
    CHECK(oitRowDepth(0.0f) == 0.0f);
    CHECK_FALSE(std::signbit(oitRowDepth(0.0f)));
    CHECK(std::signbit(oitRowDepth(-0.0f)));
    CHECK(oitRowDepth(-0x1p-149f) == 0x1p-149f);
}

TEST_CASE("F16 10 M2: the mark comes with the fifth fragment, whatever the order") {
    // Row 3 is checked after every prefix (the empty row bit for bit until the fourth fragment, no mark and no -0 before the fifth) and every
    // arrival order must end on the bits of the first.  The number of orders visited is std::next_permutation's, not a property of the engine, so
    // it is not asserted (review of the closure round: such a count cannot fail); that the every-order comparison CAN fail is shown by M2b.
    const std::array<OitRow, 4> four = {rowA(), rowB(), rowC(), rowD()};
    std::array<size_t, 4> i4         = {0, 1, 2, 3};
    OitRows first4{};
    bool    haveFirst4 = false;
    do {
        OitRows rows = emptyRows();
        for (size_t k = 0; k < 4; ++k) {
            rows = oitInsert(rows, four[i4[k]]);
            if (k < 3) CHECK(sameBits(rows.r3, oitEmptyRow())); // fewer than four fragments: row 3 is still the empty row
        }
        CHECK(rows.r3.z == 0.3f);
        CHECK_FALSE(std::signbit(rows.r3.z));
        if (!haveFirst4) {
            first4     = rows;
            haveFirst4 = true;
        } else {
            CHECK(std::memcmp(&rows, &first4, sizeof(OitRows)) == 0); // every order ends on the bits of the first
        }
    } while (std::next_permutation(i4.begin(), i4.end()));

    const std::array<OitRow, 5> all = {rowA(), rowB(), rowC(), rowD(), rowE()};
    std::array<size_t, 5> i5        = {0, 1, 2, 3, 4};
    OitRows first5{};
    bool    haveFirst5 = false;
    do {
        OitRows rows = emptyRows();
        for (size_t k = 0; k < 5; ++k) {
            rows = oitInsert(rows, all[i5[k]]);
            // The mark is set by the fifth insertion and by no earlier one.
            CHECK((rows.r3.z < 0.0f) == (k == 4));
            CHECK((std::signbit(rows.r3.z) != 0) == (k == 4));
        }
        checkRow(rows.r0, rowA());
        checkRow(rows.r1, rowB());
        checkRow(rows.r2, rowC());
        CHECK(rows.r3.r == 0.6875f);
        CHECK(rows.r3.g == 0.625f);
        CHECK(rows.r3.b == 0.875f);
        CHECK(rows.r3.t == 0.1875f);
        CHECK(rows.r3.z == -0.3f);
        if (!haveFirst5) {
            first5     = rows;
            haveFirst5 = true;
        } else {
            CHECK(std::memcmp(&rows, &first5, sizeof(OitRows)) == 0);
        }
    } while (std::next_permutation(i5.begin(), i5.end()));
}

namespace {
// The number of arrival orders of the four fragments whose final rows differ from the first order's, for an insertion `insert(rows, fragment, k)`.
template <class Insert>
u32 ordersEndingElsewhere(const std::array<OitRow, 4>& fragments, Insert insert) {
    std::array<size_t, 4> idx = {0, 1, 2, 3};
    OitRows               first{};
    bool                  haveFirst  = false;
    u32                   differing  = 0;
    do {
        OitRows rows = emptyRows();
        for (size_t k = 0; k < 4; ++k) rows = insert(rows, fragments[idx[k]], k);
        if (!haveFirst) {
            first     = rows;
            haveFirst = true;
        } else if (std::memcmp(&rows, &first, sizeof(OitRows)) != 0) {
            ++differing;
        }
    } while (std::next_permutation(idx.begin(), idx.end()));
    return differing;
}
} // namespace

TEST_CASE("F16 10 M2b: control: an insertion that keeps the arrival order is order-dependent, so the every-order comparison of M2 can fail") {
    const std::array<OitRow, 4> four = {rowA(), rowB(), rowC(), rowD()};
    // The engine's insertion ends every order on the same rows (that is M2) ...
    CHECK(ordersEndingElsewhere(four, [](const OitRows& rows, const OitRow& f, size_t) { return oitInsert(rows, f); }) == 0u);
    // ... and the stand-in that writes the k-th arrival into row k (no sorting, the defect M2 exists to catch) does not: the same predicate fails on it.
    const u32 standIn = ordersEndingElsewhere(four, [](OitRows rows, const OitRow& f, size_t k) {
        (k == 0 ? rows.r0 : k == 1 ? rows.r1 : k == 2 ? rows.r2 : rows.r3) = f;
        return rows;
    });
    CHECK(standIn > 0u);
}

TEST_CASE("F16 10 M3: the mark is sticky through a shift and the comparisons read |z3|") {
    SUBCASE("a: a nearer fragment shifts the marked row") {
        const OitRows r = oitInsert(five(), row(0.5f, 0.5f, 0.5f, 0.5f, 0.5f));
        checkRow(r.r0, rowA());
        checkRow(r.r1, rowB());
        checkRow(r.r2, row(0.5f, 0.5f, 0.5f, 0.5f, 0.5f));
        checkRow(r.r3, row(0.34375f, 0.3125f, 1.4375f, 0.09375f, -0.4f));
    }
    SUBCASE("b: a fragment farther than |z3| merges into the marked row") {
        const OitRow g  = row(1.0f, 1.0f, 1.0f, 0.5f, 0.05f);
        const OitRows r = oitInsert(five(), g);
        checkRow(r.r2, rowC());
        checkRow(r.r3, row(0.875f, 0.8125f, 1.0625f, 0.09375f, -0.3f));
        // Control: the base insertion compares against the signed z3 and puts G in front of the marked row.
        const OitRows wrong = oitInsertBefore10(five(), g);
        CHECK(wrong.r3.r == 1.34375f);
    }
    SUBCASE("c: equal to |z3| goes in front of the stored row (R57)") {
        const OitRows r = oitInsert(five(), row(0.25f, 0.0f, 0.0f, 0.5f, 0.3f));
        checkRow(r.r3, row(0.59375f, 0.3125f, 0.4375f, 0.09375f, -0.3f));
        // Control: just behind 0.3f the fragment merges the other way.
        const OitRows behind = oitInsert(five(), row(0.25f, 0.0f, 0.0f, 0.5f, 0x1.333332p-2f));
        checkRow(behind.r3, row(0.734375f, 0.625f, 0.875f, 0.09375f, -0.3f));
    }
}

TEST_CASE("F16 10 M4: the mark changes no colour, transmittance or |z| of any row, bit for bit (20 000 random streams)") {
    std::mt19937 rng = seededRng(10);
    std::uniform_real_distribution<float> depth(1e-3f, 1.0f);
    std::uniform_real_distribution<float> colour(0.0f, 4.0f);
    std::uniform_real_distribution<float> alphaDist(1.0f / 64.0f, 1.0f);
    const std::array<float, 3> pool = {0.5f, 0.25f, 0.125f};
    u32 sets = 0, markedSets = 0, tieSets = 0, multi = 0, wrongSets = 0;
    u32 badHigh = 0, badLow = 0, badDepth = 0, badSign = 0, badSums = 0, badDebug = 0;
    for (u32 set = 0; set < 20000u; ++set) {
        const u32 n     = 1u + static_cast<u32>(rng() % 12u);
        const bool ties = rng() % 4u == 0u;
        OitRows rows    = emptyRows();
        OitRows base    = emptyRows();
        bool wrongDiffers = false;
        for (u32 k = 0; k < n; ++k) {
            const float z  = ties ? pool[rng() % 3u] : depth(rng);
            const float a  = alphaDist(rng);
            const float c0 = colour(rng);
            const float c1 = colour(rng);
            const float c2 = colour(rng);
            const OitRow f = row(toHalf(a * c0), toHalf(a * c1), toHalf(a * c2), toHalf(1.0f - a), z);
            const OitRows next  = oitInsert(rows, f);
            const OitRows wrong = oitInsertBefore10(rows, f);
            if (wrong.r3.r != next.r3.r || wrong.r3.g != next.r3.g || wrong.r3.b != next.r3.b || wrong.r3.t != next.r3.t)
                wrongDiffers = true;
            rows = stored(next);
            base = stored(oitInsertBefore10(base, f));
        }
        ++sets;
        if (n > 4u) ++markedSets;
        if (ties) ++tieSets;
        if (n >= 6u) {
            ++multi;
            if (wrongDiffers) ++wrongSets;
        }
        if (!sameBits(rows.r0, base.r0) || !sameBits(rows.r1, base.r1) || !sameBits(rows.r2, base.r2)) ++badHigh;
        if (bitsOf(rows.r3.r) != bitsOf(base.r3.r) || bitsOf(rows.r3.g) != bitsOf(base.r3.g) ||
            bitsOf(rows.r3.b) != bitsOf(base.r3.b) || bitsOf(rows.r3.t) != bitsOf(base.r3.t))
            ++badLow;
        if (bitsOf(oitRowDepth(rows.r3.z)) != bitsOf(base.r3.z)) ++badDepth;
        if (std::signbit(rows.r3.z) != (n > 4u)) ++badSign;
        const OitAccum sumsNew  = sumsOf(rows);
        const OitAccum sumsBase = sumsOf(base);
        if (std::memcmp(&sumsNew, &sumsBase, sizeof(OitAccum)) != 0) ++badSums;
        if (oitDebugRows(rows.r0.z, rows.r1.z, rows.r2.z, rows.r3.z) != oitDebugRows(base.r0.z, base.r1.z, base.r2.z, base.r3.z))
            ++badDebug;
    }
    MESSAGE("M4: sets " << sets << ", with n > 4: " << markedSets << ", tie sets: " << tieSets << ", with n >= 6: " << multi
                        << ", control (signed z3 comparison differs): " << wrongSets);
    MESSAGE("M4 mismatches: rows 0-2 " << badHigh << ", row 3 colour " << badLow << ", |z3| " << badDepth << ", sign " << badSign
                                      << ", resolve sums " << badSums << ", rows view " << badDebug);
    // The streams must exercise what the equalities below compare: n is uniform in 1 ... 12, so about 2/3 of the sets overflow (n > 4)
    // and about 7/12 carry n >= 6, and one set in four draws its depths from three equal values.  A generator that drifts (n capped,
    // no ties) would pass every equality vacuously; the bounds are the 6-sigma envelope of those fractions over 20 000 sets.
    CHECK(sets == 20000u);
    CHECK(markedSets >= 12900u);
    CHECK(markedSets <= 13800u);
    CHECK(tieSets >= 4630u);
    CHECK(tieSets <= 5370u);
    CHECK(multi >= 11240u);
    CHECK(multi <= 12100u);
    CHECK(badHigh == 0u);
    CHECK(badLow == 0u);
    CHECK(badDepth == 0u);
    CHECK(badSign == 0u);
    CHECK(badSums == 0u);
    CHECK(badDebug == 0u);
    CHECK(wrongSets * 2u >= multi);
}

// ===== C1-C3, D1, D2: constants, predicates, the view =====================================================================================

TEST_CASE("F16 10 C1: the constants") {
    CHECK(OIT_DEBUG_OVERFLOW == 2u);
    CHECK(OIT_DEBUG_OVERFLOW == static_cast<u32>(OitDebug::Overflow));
    CHECK(OIT_COUNTER_COVERED == 0u);
    CHECK(OIT_COUNTER_OVERFLOW == 1u);
    CHECK(OIT_COUNTER_WORDS == 4u);
    CHECK(TF_COUNTERS == 16u);
}

TEST_CASE("F16 10 C2: the counted predicates and the view value") {
    CHECK(oitPixelCovered(0.5f) == 1u);
    CHECK(oitPixelCovered(0.0f) == 0u);
    CHECK(oitPixelCovered(-0.0f) == 0u);
    CHECK(oitPixelCovered(-0.3f) == 1u);
    CHECK(oitPixelMarked(-0.3f) == 1u);
    CHECK(oitPixelMarked(0.3f) == 0u);
    CHECK(oitPixelMarked(0.0f) == 0u);
    CHECK(oitPixelMarked(-0.0f) == 0u);
    CHECK(oitPixelMarked(-0x1p-149f) == 1u);
    CHECK(oitDebugOverflow(-0.3f) == 1.0f);
    CHECK(oitDebugOverflow(0.3f) == 0.0f);
}

TEST_CASE("F16 10 C3: the count of fragments gives covered at one and marked above four, ties included") {
    for (u32 n = 0; n <= 15u; ++n) {
        for (int variant = 0; variant < 3; ++variant) {
            OitRows rows = emptyRows();
            for (u32 j = 0; j < n; ++j) {
                // variant 0: increasing k, 1: decreasing k, 2: every fragment at z = 0.5 (exact ties)
                const u32 k    = variant == 1 ? n - 1u - j : j;
                const float z  = variant == 2 ? 0.5f : static_cast<float>(k + 1u) / 16.0f;
                rows           = oitInsert(rows, row(0.0f, 0.0f, 0.0f, 0.5f, z));
            }
            CHECK(oitPixelCovered(rows.r0.z) == (n >= 1u ? 1u : 0u));
            CHECK(oitPixelMarked(rows.r3.z) == (n > 4u ? 1u : 0u));
            CHECK(oitDebugOverflow(rows.r3.z) == (n > 4u ? 1.0f : 0.0f));
        }
    }
}

TEST_CASE("F16 10 D1: the overflow view through 09a's composite is the mask") {
    struct Hdr {
        float r, g, b, a;
    };
    const std::array<Hdr, 4> hdrs = {Hdr{0.3f, 7.5f, 1.0e4f, 1.0f}, Hdr{0.0f, 0.0f, 0.0f, 1.0f}, Hdr{65504.0f, 2.0f, 0.5f, 0.0f},
                                     Hdr{-5.0f, 0.25f, 3.0f, 0.5f}};
    const std::array<float, 4> z3s = {-0.3f, 0.3f, 0.0f, -0.0f};
    for (const float z3 : z3s) {
        const float m  = oitDebugOverflow(z3);
        const float ar = toHalf(m);
        const float ag = 0.0f;
        const float ab = toHalf(m);
        const float at = 0.0f;
        CHECK_FALSE(oitCompositeIdentity(ar, ag, ab, at));
        for (const Hdr& h : hdrs) {
            const float r = oitCompositeChannel(h.r, at, ar);
            const float g = oitCompositeChannel(h.g, at, ag);
            const float b = oitCompositeChannel(h.b, at, ab);
            // (1, 0, 1) for the marked z3 (-0.3f), (0, 0, 0) for the three others.
            const float want = z3 == -0.3f ? 1.0f : 0.0f;
            CHECK(r == want);
            CHECK(g == 0.0f);
            CHECK(b == want);
            CHECK_FALSE(std::signbit(r));
            CHECK_FALSE(std::signbit(g));
            CHECK_FALSE(std::signbit(b));
        }
    }
    // Control: the normal resolve of four cleared rows is the identity, the composite would not write.
    const OitAccum cleared = sumsOf(emptyRows());
    CHECK(oitCompositeIdentity(cleared.r, cleared.g, cleared.b, cleared.t));
    // W9-W11 residue: the view fixes the accumulated transmittance at 0 (the resolve writes (m, 0, m, 0)), so every case above is
    // independent of the HDR term whatever the composite does with it.  The composite itself must still blend the HDR in: with the
    // same mask values and a transmittance of one half the result is max(0.5 hdr + m, 0), typed here (a composite that dropped the
    // term would give the mask for every transmittance).
    struct Blend {
        float hdr, mask, want;
    };
    for (const Blend b : {Blend{7.5f, 1.0f, 4.75f}, Blend{1.0e4f, 0.0f, 5000.0f}, Blend{0.3f, 1.0f, 1.15f}, Blend{-5.0f, 0.0f, 0.0f}, Blend{-1.0f, 1.0f, 0.5f}}) {
        CAPTURE(b.hdr);
        CAPTURE(b.mask);
        CHECK(oitCompositeChannel(b.hdr, 0.5f, b.mask) == b.want);
        CHECK(oitCompositeChannel(b.hdr, 0.0f, b.mask) == (b.mask > 0.0f ? b.mask : 0.0f));
    }
}

TEST_CASE("F16 10 D2: the parameter word carries the debug mode") {
    TransparencyFrameParams f;
    f.debugMode = static_cast<u32>(OitDebug::Overflow);
    CHECK(transparencyParams(f).debugMode == 2u);
    f.debugMode = static_cast<u32>(OitDebug::Rows);
    CHECK(transparencyParams(f).debugMode == 1u);
}

// ===== H1, H2: the accounting and the graph ================================================================================================

TEST_CASE("F16 10 H1: recordCounters keeps the last values and the maximum") {
    TransparencyReport rep;
    rep.coveredPixelsLast  = 7;
    rep.overflowPixelsLast = 7;
    rep.overflowPixelsMax  = 7;
    CountersUnderTest s;
    s.fill(rep);
    CHECK(rep.coveredPixelsLast == 0u);
    CHECK(rep.overflowPixelsLast == 0u);
    CHECK(rep.overflowPixelsMax == 0u);

    struct Step {
        bool counted;
        u32 covered, overflow;
        u64 wantCovered, wantOverflow, wantMax;
    };
    const std::array<Step, 4> steps = {Step{true, 812544u, 401920u, 812544u, 401920u, 401920u},
                                       Step{true, 921600u, 921600u, 921600u, 921600u, 921600u},
                                       Step{true, 821520u, 0u, 821520u, 0u, 921600u}, Step{false, 5u, 7u, 0u, 0u, 921600u}};
    for (const Step& st : steps) {
        s.recordCounters(st.counted, st.covered, st.overflow);
        TransparencyReport out;
        out.coveredPixelsLast  = 7;
        out.overflowPixelsLast = 7;
        out.overflowPixelsMax  = 7;
        s.fill(out);
        CHECK(out.coveredPixelsLast == st.wantCovered);
        CHECK(out.overflowPixelsLast == st.wantOverflow);
        CHECK(out.overflowPixelsMax == st.wantMax);
        CHECK(s.coveredPixelsLast() == st.wantCovered);
        CHECK(s.overflowPixelsLast() == st.wantOverflow);
        CHECK(s.overflowPixelsMax() == st.wantMax);
    }
}

TEST_CASE("F16 10 H2: the counter import and the resolve's write in the graph") {
    CountersUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());

    rg::RenderGraph g;
    const StandIn s = buildStandIn(g, state, true);
    REQUIRE(s.refs.hdr.valid());
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);

    // Control: the same function without the counters.
    rg::RenderGraph g0;
    const StandIn s0 = buildStandIn(g0, state, false);
    REQUIRE(s0.refs.hdr.valid());
    const rg::CompiledGraph c0 = rg::compile(g0);
    REQUIRE(c0.ok);

    const int raster = passIndex(g, "Transparency");
    const int comp   = passIndex(g, "Transparency composite");
    REQUIRE(raster >= 0);
    REQUIRE(comp >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    REQUIRE(t.writes.size() == 2);
    CHECK(t.writes[0].resource == s.refs.accumulation.resource);
    CHECK(t.writes[0].usage == rg::Usage::ColorAttachment);
    CHECK(t.writes[1].resource == s.counters.resource);
    CHECK(t.writes[1].version == 1u);
    CHECK(t.writes[1].usage == rg::Usage::ShaderWrite);
    CHECK(t.writes[1].stages == rg::StageFragment);
    REQUIRE(t.reads.size() == 1);
    CHECK(t.reads[0].resource == s.depth.resource);
    CHECK(s.refs.counters == rg::BufferRef{s.counters.resource, 1u});

    const int imp = resourceNamed(g, "Transparency counters");
    REQUIRE(imp >= 0);
    const rg::ResourceNode& node = g.resources()[static_cast<size_t>(imp)];
    // W9-W11 residue: node.name == "Transparency counters" after a lookup by that name was a tautology.  The name is reached here
    // through the raster pass's own write access (the id the pass declares), and exactly one resource carries it (one import).
    CHECK(g.resources().at(t.writes[1].resource).name == "Transparency counters");
    size_t named = 0;
    for (const rg::ResourceNode& other : g.resources())
        if (other.name == "Transparency counters") ++named;
    CHECK(named == 1u);
    CHECK(node.kind == rg::ResourceKind::Buffer);
    CHECK(node.imported);
    CHECK(node.importFlags == (rg::ImportPerFrame | rg::ImportOutput));
    CHECK(node.buffer.size == 16u);
    CHECK(static_cast<u32>(imp) == s.counters.resource);

    const rg::PassNode& k = g.passes()[static_cast<size_t>(comp)];
    CHECK(k.reads.size() == 2);
    CHECK(k.writes.size() == 1);
    CHECK(sameBarriers(c, c0));

    // Control: without the counters one write, no counters ref, no such resource.
    const int raster0 = passIndex(g0, "Transparency");
    REQUIRE(raster0 >= 0);
    CHECK(g0.passes()[static_cast<size_t>(raster0)].writes.size() == 1);
    CHECK_FALSE(s0.refs.counters.valid());
    CHECK(resourceNamed(g0, "Transparency counters") < 0);
}

// ===== O4, O5: the OIT-4 / OIT-5 previews =================================================================================================

namespace {

struct Percentile {
    double p99  = 0.0;
    double maxE = 0.0;
};

double lumaOf(double r, double g, double b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

// Decision 12: e = |Y - Y_ref| / max(Y_ref, 0.05 * mean(Y_ref)); the 99th percentile at index floor(0.99 (n - 1)).
Percentile errorStats(const std::vector<double>& y, const std::vector<double>& yRef) {
    Percentile out;
    REQUIRE(y.size() == yRef.size());
    REQUIRE(!y.empty());
    double sum = 0.0;
    for (const double v : yRef) sum += v;
    const double floorY = 0.05 * (sum / static_cast<double>(yRef.size()));
    std::vector<double> e;
    e.reserve(y.size());
    for (size_t i = 0; i < y.size(); ++i) e.push_back(std::fabs(y[i] - yRef[i]) / std::max(yRef[i], floorY));
    std::sort(e.begin(), e.end());
    out.p99  = e[static_cast<size_t>(std::floor(0.99 * static_cast<double>(e.size() - 1)))];
    out.maxE = e.back();
    return out;
}

struct RigPreview {
    u64 covered = 0, marked = 0, rowsMinusOne = 0, roiPixels = 0;
    // The same three counts from the geometry alone (W9-W11 residue): 256 pixels per 16 x 16 block times the blocks whose quads
    // covering the block number n >= 1 (covered), n >= 4 (row 3 occupied) and n > 4 (overflow), no row insertion involved.
    u64 coveredByCount = 0, markedByCount = 0, rowsMinusOneByCount = 0;
    Percentile engine;
    Percentile control; // the reference without the first listed quad (OIT-4 only)
};

struct BlockQuad {
    u32 index = 0;
    float distance = 0.0f;
};

// One rig at full resolution: per 16 x 16 block the quads covering it, in listing order, inserted through oitInsert and stored.
// The ROI is the blocks with roiMin <= n <= roiMax covering quads.  withControl: the control reference leaves out order[0].
RigPreview previewRig(const char* name, u32 roiMin, u32 roiMax, bool withControl) {
    const TransparencyScenarioSpec spec            = TransparencyValidation::spec(name);
    const std::vector<TransparencyQuad> quads      = TransparencyValidation::generateQuads(TransparencyValidation::QuadSeed);
    const std::vector<u32> order                   = TransparencyValidation::listing(spec);
    REQUIRE(!order.empty());
    const u32 skipped = order[0];

    const double width   = static_cast<double>(TransparencyValidation::ImageWidth);
    const double height  = static_cast<double>(TransparencyValidation::ImageHeight);
    const double tanHalf = std::tan(static_cast<double>(TransparencyValidation::FovDegrees) * 3.14159265358979323846 / 360.0);
    const double cell    = static_cast<double>(TransparencyValidation::CellSize);
    const double tBack   = static_cast<double>(TransparencyValidation::CameraZ) - static_cast<double>(TransparencyValidation::BackdropZ);
    const double eyeY    = static_cast<double>(TransparencyValidation::CameraY);

    RigPreview out;
    std::vector<double> yEngine, yRef, yControl;
    for (u32 by = 0; by < TransparencyValidation::ImageHeight; by += 16u) {
        for (u32 bx = 0; bx < TransparencyValidation::ImageWidth; bx += 16u) {
            std::vector<BlockQuad> covering;
            for (const u32 qi : order) {
                const TransparencyQuad& q = quads[qi];
                if (q.x0 <= static_cast<i32>(bx) && static_cast<i32>(bx) < q.x1 && q.y0 <= static_cast<i32>(by) &&
                    static_cast<i32>(by) < q.y1)
                    covering.push_back(BlockQuad{qi, q.distance});
            }
            OitRows rows = emptyRows();
            for (const BlockQuad& bq : covering) {
                const TransparencyQuad& q = quads[bq.index];
                const glm::vec3 c         = spec.absorbers ? glm::vec3(0.0f) : q.colour;
                const OitRow f = row(toHalf(q.alpha * c.x), toHalf(q.alpha * c.y), toHalf(q.alpha * c.z), toHalf(1.0f - q.alpha),
                                     0.05f / q.distance);
                rows           = stored(oitInsert(rows, f));
            }
            out.covered += u64{256} * oitPixelCovered(rows.r0.z);
            out.marked += u64{256} * oitPixelMarked(rows.r3.z);
            out.rowsMinusOne += u64{256} * oitRowOccupied(rows.r3.z);

            const u32 n = static_cast<u32>(covering.size());
            if (n >= 1u) out.coveredByCount += 256u;
            if (n >= 4u) out.rowsMinusOneByCount += 256u;
            if (n > 4u) out.markedByCount += 256u;
            if (n < roiMin || n > roiMax) continue;

            const OitAccum sums = sumsOf(rows);
            const float accR    = toHalf(sums.r);
            const float accG    = toHalf(sums.g);
            const float accB    = toHalf(sums.b);
            const float accT    = toHalf(sums.t);
            const bool identity = oitCompositeIdentity(accR, accG, accB, accT);

            std::vector<BlockQuad> farToNear = covering;
            std::stable_sort(farToNear.begin(), farToNear.end(),
                             [](const BlockQuad& a, const BlockQuad& b) { return a.distance > b.distance; });

            for (u32 py = by; py < by + 16u; ++py) {
                for (u32 px = bx; px < bx + 16u; ++px) {
                    const double ndcX = (static_cast<double>(px) + 0.5) / width * 2.0 - 1.0;
                    const double ndcY = 1.0 - (static_cast<double>(py) + 0.5) / height * 2.0;
                    const double xb   = ndcX * tanHalf * width / height * tBack;
                    const double yb   = eyeY + ndcY * tanHalf * tBack;
                    const double col  = std::floor((xb + 0.5 * cell * TransparencyValidation::CheckerColumns) / cell);
                    const double rw   = std::floor((yb - eyeY + 0.5 * cell * TransparencyValidation::CheckerRows) / cell);
                    REQUIRE(col >= 0.0);
                    REQUIRE(col < TransparencyValidation::CheckerColumns);
                    REQUIRE(rw >= 0.0);
                    REQUIRE(rw < TransparencyValidation::CheckerRows);
                    const glm::vec3 bg = TransparencyValidation::backdropColour(static_cast<u32>(col), static_cast<u32>(rw));

                    const float eR = toHalf(identity ? bg.x : oitCompositeChannel(bg.x, accT, accR));
                    const float eG = toHalf(identity ? bg.y : oitCompositeChannel(bg.y, accT, accG));
                    const float eB = toHalf(identity ? bg.z : oitCompositeChannel(bg.z, accT, accB));
                    yEngine.push_back(lumaOf(double{eR}, double{eG}, double{eB}));

                    std::array<double, 3> ref  = {double{bg.x}, double{bg.y}, double{bg.z}};
                    std::array<double, 3> ctrl = ref;
                    for (const BlockQuad& bq : farToNear) {
                        const TransparencyQuad& q = quads[bq.index];
                        const glm::vec3 c         = spec.absorbers ? glm::vec3(0.0f) : q.colour;
                        const double a            = double{q.alpha};
                        const std::array<double, 3> cc = {double{c.x}, double{c.y}, double{c.z}};
                        for (size_t ch = 0; ch < 3; ++ch) {
                            ref[ch] = a * cc[ch] + (1.0 - a) * ref[ch];
                            if (bq.index != skipped) ctrl[ch] = a * cc[ch] + (1.0 - a) * ctrl[ch];
                        }
                    }
                    yRef.push_back(lumaOf(ref[0], ref[1], ref[2]));
                    if (withControl) yControl.push_back(lumaOf(ctrl[0], ctrl[1], ctrl[2]));
                }
            }
        }
    }
    out.roiPixels = yEngine.size();
    REQUIRE(!yEngine.empty());
    out.engine = errorStats(yEngine, yRef);
    if (withControl) out.control = errorStats(yEngine, yControl);
    return out;
}

} // namespace

TEST_CASE("F16 10 O4: OIT-4 on the absorber rig in its three orders") {
    const std::array<const char*, 3> rigs = {"oit-absorbers", "oit-absorbers/order=sorted", "oit-absorbers/order=front"};
    for (const char* rig : rigs) {
        const RigPreview p = previewRig(rig, 1u, 8u, true);
        MESSAGE("O4 " << std::string(rig) << ": covered " << p.covered << ", marked " << p.marked << ", rows-minus-one " << p.rowsMinusOne << ", ROI "
                      << p.roiPixels << ", p99 " << p.engine.p99 << ", max " << p.engine.maxE << ", control p99 " << p.control.p99
                      << ", control max " << p.control.maxE);
        CHECK(p.covered == 744960u);
        CHECK(p.marked == 92928u);
        CHECK(p.rowsMinusOne == 182528u);
        // The literals above are the ticket's counts; these equalities derive the same three numbers from the quad counts per block, so
        // the mark (n > 4) and row 3's occupancy (n >= 4) are told apart by the geometry, not by comparing two literals.
        CHECK(p.covered == p.coveredByCount);
        CHECK(p.marked == p.markedByCount);
        CHECK(p.rowsMinusOne == p.rowsMinusOneByCount);
        CHECK(p.engine.maxE <= 0.005);
        CHECK(p.control.maxE > 0.005);
    }
}

TEST_CASE("F16 10 O5: OIT-5 on the quad rig sorted and front, and the unsorted arm") {
    const std::array<const char*, 2> rigs = {"oit-quads/order=sorted", "oit-quads/order=front"};
    for (const char* rig : rigs) {
        const RigPreview p = previewRig(rig, 5u, 64u, false);
        MESSAGE("O5 " << std::string(rig) << ": covered " << p.covered << ", marked " << p.marked << ", rows-minus-one " << p.rowsMinusOne << ", ROI "
                      << p.roiPixels << ", p99 " << p.engine.p99 << ", max " << p.engine.maxE);
        CHECK(p.covered == 812544u);
        CHECK(p.marked == 401920u);
        CHECK(p.rowsMinusOne == 507648u);
        CHECK(p.covered == p.coveredByCount);
        CHECK(p.marked == p.markedByCount);
        CHECK(p.rowsMinusOne == p.rowsMinusOneByCount);
        CHECK(p.engine.p99 <= 0.005);
    }
    // The declared unsorted arm: the generated order does not reach the bound.
    const RigPreview generated = previewRig("oit-quads", 5u, 64u, false);
    MESSAGE("O5 oit-quads (generated order): covered " << generated.covered << ", marked " << generated.marked << ", ROI "
                                                      << generated.roiPixels << ", p99 " << generated.engine.p99 << ", max "
                                                      << generated.engine.maxE);
    CHECK(generated.engine.p99 > 0.005);
}

// ===== P1-P5: the source scans ============================================================================================================

namespace {

bool resolveCodeOk(const std::string& code) {
    const std::string head = std::string("fragmenthalf4transparency_resolve_fs(OitBlendingArrayib[[imageblock_data]],") +
                             "constantGPUTransparencyParams&p[[buffer(17)]],deviceatomic_uint*counters[[buffer(16)]]){";
    if (countOf(code, head) != 1) return false;
    const std::string body = bodyAfter(code, head);
    if (body.empty()) return false;
    const std::vector<std::string> ordered = {
        "constboollive=!simd_is_helper_thread();",
        "constuintcovered=live?oitPixelCovered(ib.z0):0u;",
        "constuintmarked=live?oitPixelMarked(ib.z3):0u;",
        "constuintcoveredSum=simd_sum(covered);",
        "constuintmarkedSum=simd_sum(marked);",
        "constuintliveBefore=simd_prefix_exclusive_sum(live?1u:0u);",
        "if(live&&liveBefore==0u){",
        "if(coveredSum!=0u)atomic_fetch_add_explicit(&counters[OIT_COUNTER_COVERED],coveredSum,memory_order_relaxed);",
        "if(markedSum!=0u)atomic_fetch_add_explicit(&counters[OIT_COUNTER_OVERFLOW],markedSum,memory_order_relaxed);",
        "if(p.debugMode==OIT_DEBUG_ROWS){",
        "if(p.debugMode==OIT_DEBUG_OVERFLOW){",
        "constfloatm=oitDebugOverflow(ib.z3);",
        "returnhalf4(half(m),0.0h,half(m),0.0h);",
        "OitAccuma=oitResolveBegin();"};
    if (!inOrderOnce(body, ordered)) return false;
    return countOf(code, "atomic_fetch_add_explicit(") == 2 && countOf(code, "memory_order_") == 2 && countOf(code, "simd_sum(") == 2 &&
           countOf(code, "simd_prefix_exclusive_sum(") == 1 && countOf(code, "simd_is_helper_thread()") == 1;
}

bool resolveDirectivesOk(const std::string& raw) {
    const std::vector<std::string> want = {"#include <metal_stdlib>", "#include \"renderer/gpu_types.h\"",
                                           "#include \"renderer/oit_layout.h\"", "#include \"renderer/transparency_bindings.h\"",
                                           "#include \"renderer/oit_composite_math.h\"",
                                           "#include \"fog_lookup.h\""}; // F16 ticket 17: the composite's fog-opaque-depth control
    return directiveLines(raw, false) == want;
}

} // namespace

TEST_CASE("F16 10 P1: the resolve counts every pixel in every debug mode and draws the mask") {
    const std::string raw  = repoText("shaders/transparency.metal");
    const std::string code = codeOf("shaders/transparency.metal");
    CHECK(resolveCodeOk(code));
    CHECK(resolveDirectivesOk(raw));

    // Canaries on edited copies of the real text.
    CHECK_FALSE(resolveCodeOk(replaceOnce(damage(code, "constboollive=!simd_is_helper_thread();", ""), "OitAccuma=oitResolveBegin();",
                                          "OitAccuma=oitResolveBegin();constboollive=!simd_is_helper_thread();")));
    CHECK_FALSE(resolveCodeOk(damage(code, "!simd_is_helper_thread()", "true")));
    CHECK_FALSE(resolveCodeOk(damage(code, "coveredSum,memory_order_relaxed);", "coveredSum,memory_order_seq_cst);")));
    CHECK_FALSE(resolveCodeOk(damage(code, "oitPixelMarked(ib.z3)", "oitPixelMarked(ib.z2)")));
    CHECK_FALSE(resolveDirectivesOk(damage(raw, "    if (live && liveBefore == 0u) {", "#ifdef COUNT_GUARD\n    if (live && liveBefore == 0u) {")));
}

namespace {

const char* const INSERT_HEAD = "PHOSPHOR_OIT_ROWS_FNOitRowsoitInsert(OitRowsrows,OitRowf){";
const char* const DEPTH_HEAD  = "PHOSPHOR_OIT_ROWS_FNfloatoitRowDepth(floatz){";

std::string insertBodyWanted() {
    return std::string("PHOSPHOR_FP_STRICTconstboolmarked=rows.r3.z<0.0f;rows.r3.z=oitRowDepth(rows.r3.z);OitRowsout=rows;OitRowcarry=f;") +
           "constboolin0=oitInFront(carry.z,rows.r0.z);out.r0=in0?carry:rows.r0;carry=in0?rows.r0:carry;" +
           "constboolin1=oitInFront(carry.z,rows.r1.z);out.r1=in1?carry:rows.r1;carry=in1?rows.r1:carry;" +
           "constboolin2=oitInFront(carry.z,rows.r2.z);out.r2=in2?carry:rows.r2;carry=in2?rows.r2:carry;" +
           "constboolin3=oitInFront(carry.z,rows.r3.z);out.r3=in3?carry:rows.r3;carry=in3?rows.r3:carry;" +
           "constbooloverflow=carry.z!=0.0f;out.r3=oitMergeRows(out.r3,carry);" +
           "out.r3.z=(marked||overflow)?-out.r3.z:out.r3.z;returnout;";
}

bool rowsCodeOk(const std::string& code) {
    if (countOf(code, INSERT_HEAD) != 1 || countOf(code, DEPTH_HEAD) != 1) return false;
    return bodyAfter(code, INSERT_HEAD) == insertBodyWanted() && bodyAfter(code, DEPTH_HEAD) == "PHOSPHOR_FP_STRICTreturnz<0.0f?-z:z;";
}

} // namespace

TEST_CASE("F16 10 P2: the row insertion text") {
    const std::string code = codeOf("src/renderer/oit_rows.h");
    CHECK(rowsCodeOk(code));
    CHECK_FALSE(rowsCodeOk(damage(code, "(marked||overflow)", "(overflow)")));
    CHECK_FALSE(rowsCodeOk(damage(code, "rows.r3.z=oitRowDepth(rows.r3.z);", "")));
    CHECK_FALSE(rowsCodeOk(damage(code, "carry.z!=0.0f", "carry.z!=1.0f")));
}

namespace {

bool compositeCodeOk(const std::string& code) {
    return eachOnce(code, {"PHOSPHOR_OIT_FNu32oitPixelCovered(floatz0){PHOSPHOR_FP_STRICTreturnoitRowOccupied(z0);}",
                           "PHOSPHOR_OIT_FNu32oitPixelMarked(floatz3){PHOSPHOR_FP_STRICTreturnz3<0.0f?1u:0u;}",
                           "PHOSPHOR_OIT_FNfloatoitDebugOverflow(floatz3){PHOSPHOR_FP_STRICTreturnfloat(oitPixelMarked(z3));}"});
}

bool compositeDirectivesOk(const std::string& raw) {
    const std::vector<std::string> want = {"#pragma once",
                                           "#include \"renderer/fp_strict.h\"",
                                           "#include \"renderer/gpu_types.h\"",
                                           "#ifdef __METAL_VERSION__",
                                           "#define PHOSPHOR_OIT_FN static __attribute__((unused))",
                                           "#else",
                                           "#define PHOSPHOR_OIT_FN [[nodiscard]] inline",
                                           "#endif",
                                           "#undef PHOSPHOR_OIT_FN"};
    return directiveLines(raw, false) == want;
}

} // namespace

TEST_CASE("F16 10 P3: the resolve maths text") {
    const std::string raw  = repoText("src/renderer/oit_composite_math.h");
    const std::string code = codeOf("src/renderer/oit_composite_math.h");
    CHECK(compositeCodeOk(code));
    CHECK(compositeDirectivesOk(raw));
    CHECK_FALSE(compositeCodeOk(damage(code, "z3<0.0f", "z3<=0.0f")));
    const std::string guarded = replaceOnce(damage(raw, "    return z3 < 0.0f ? 1u : 0u;", "#ifdef __METAL_VERSION__\n    return z3 < 0.0f ? 1u : 0u;"),
                                            "    return z3 < 0.0f ? 1u : 0u;", "    return z3 < 0.0f ? 1u : 0u;\n#endif");
    CHECK_FALSE(compositeDirectivesOk(guarded));
}

namespace {

const char* const LOOP = "for(MTL::Buffer*&b:counters_)b=context_.memory().newBuffer(static_cast<u64>(OIT_COUNTER_WORDS)*sizeof(u32),"
                         "MTL::ResourceStorageModeShared,MemoryCategory::Other,);";

bool moduleCodeOk(const std::string& code, const std::string& raw) {
    const std::string raster = bodyAfter(code, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
    if (!inOrderOnce(raster, {"rasterTable_->setAddress(paramsAddress_,TF_PARAMS);", "if(!counters_[frameSlot_])throwstd::logic_error(",
                              "rasterTable_->setAddress(counters_[frameSlot_]->gpuAddress(),TF_COUNTERS);",
                              "enc->setArgumentTable(rasterTable_,MTL::RenderStageTile|MTL::RenderStageVertex|MTL::RenderStageFragment);"}))
        return false;
    if (countOf(code, "newBuffer(") != 1) return false;
    const std::string request = bodyAfter(code, "voidTransparencyPasses::requestAll(boolloading){if(handles_.empty()){");
    if (countOf(request, LOOP) != 1 || countOf(raw, "\"Transparency counters\"") != 1) return false;
    const std::string bind = bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){");
    if (!inOrderOnce(bind, {"frameSlot_=slot;", "counted_[slot]=present();", "if(!present())return;",
                            "std::memset(counters_[slot]->contents(),0,counters_[slot]->length());",
                            "executor.bindBuffer(countersRef_,counters_[slot]);"}))
        return false;
    const std::string consume = bodyAfter(code, "voidTransparencyPasses::consume(u32slot){");
    if (!inOrderOnce(consume, {"constboolcounted=counted_[slot]&&counters_[slot]!=nullptr;", "counted_[slot]=false;", "recordCounters(counted,"}))
        return false;
    const std::string dtor = bodyAfter(code, "TransparencyPasses::~TransparencyPasses(){");
    if (countOf(dtor, "for(MTL::Buffer*&b:counters_)context_.memory().release(b,MemoryCategory::Other);") != 1) return false;
    const std::string graph = bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                              "rg::TextureRefdepth,constTransparencyDrawRefs&draw){");
    return inOrderOnce(graph, {"TransparencyDrawRefsreads=draw;", "reads.counters=present()?importTransparencyCounters(graph):rg::BufferRef{};",
                               "countersRef_=reads.counters;", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"});
}

} // namespace

TEST_CASE("F16 10 P4: the module creates, zeroes, binds and reads the per-slot counters") {
    const std::string raw  = repoText("src/platform/metal/transparency_passes.cpp");
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    CHECK(moduleCodeOk(code, raw));
    CHECK_FALSE(moduleCodeOk(damage(code, "rasterTable_->setAddress(counters_[frameSlot_]->gpuAddress(),TF_COUNTERS);", ""), raw));
    const std::string moved =
        damage(damage(code, LOOP, ""), "pipelines_(pipelines){}", std::string("pipelines_(pipelines){") + LOOP + "}");
    CHECK_FALSE(moduleCodeOk(moved, raw));
    CHECK_FALSE(moduleCodeOk(damage(code, "std::memset(counters_[slot]->contents(),0,counters_[slot]->length());", ""), raw));
    CHECK_FALSE(moduleCodeOk(damage(code, "counted_[slot]=false;", ""), raw));
    CHECK_FALSE(moduleCodeOk(damage(code, "encodeComposite(ctx);},reads);", "encodeComposite(ctx);},draw);"), raw));
}

namespace {

bool hooksCodeOk(const std::string& engine, const std::string& lane) {
    if (countOf(engine, "bindF16Decals();bindF16Transparency(frame.slot);") != 1) return false;
    if (countOf(engine, "consumeF16Decals(slot);consumeF16Transparency(slot);") != 1) return false;
    if (!inOrderOnce(engine, {"prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);", "bindF16Transparency(frame.slot);",
                              "graphExecutor_->execute(frame);"}))
        return false;
    return eachOnce(lane, {"voidEngine::bindF16Transparency(u32slot){if(transparency_)transparency_->bindFrame(*graphExecutor_,slot);}",
                           "voidEngine::consumeF16Transparency(u32slot){if(transparency_)transparency_->consume(slot);}"});
}

} // namespace

TEST_CASE("F16 10 P5: the hooks and the lane") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string lane   = codeOf("src/app/engine_f16_oit.cpp");
    CHECK(hooksCodeOk(engine, lane));
    const std::string earlier = damage(damage(engine, "bindF16Decals();bindF16Transparency(frame.slot);", "bindF16Decals();"),
                                       "prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);",
                                       "bindF16Transparency(frame.slot);prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);");
    CHECK_FALSE(hooksCodeOk(earlier, lane));
    CHECK_FALSE(hooksCodeOk(damage(engine, "consumeF16Decals(slot);consumeF16Transparency(slot);", "consumeF16Decals(slot);"), lane));
}
