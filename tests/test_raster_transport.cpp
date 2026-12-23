// F16 ticket 26: the raster transport of thin-walled glass, engine side (brief .scratch/f16/briefs/26.md).  Thirteen cases, no GPU:
//   M1-M4  the shared arithmetic (src/renderer/raster_transport_math.h): the level-of-detail table of ticket 25's S2, the luminance weights
//          and the coverage rule, the row over the opaque image against ticket 25's S11 closed form, two stacked tinted rows;
//   S1, S2 the serving rule's pyramid term and the parameter word's pyramidLevels (offset 112);
//   G1     the "Transparency" pass reads the opaque colour pyramid at the Fragment stage behind a Dispatch -> Fragment barrier;
//   P1-P6  the source scans: the two blocks of shaders/material_shading.h, the module define and the header's #error, the row call of every
//          lit body, the raster row and the pyramid sample, the host statements (serving rule, gate term, read, binding) and the lanes.
// Every expected value is typed from ticket 25 / decision 07 / brief 26, never produced by the code under test.
#include <doctest/doctest.h>

#include "options/launch_options.h" // F16.43 decision C: opaqueLightingReceivers
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/opaque_pyramid_rules.h"
#include "renderer/raster_transport_math.h"
#include "renderer/transmission_route.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_lit_rt.cpp) -------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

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

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

std::vector<std::string> identifiers(const std::string& code) {
    std::vector<std::string> ids;
    std::string current;
    for (const char c : code) {
        if (isIdentChar(c)) {
            current += c;
        } else if (!current.empty()) {
            ids.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) ids.push_back(current);
    return ids;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

size_t countIdent(const std::string& code, const std::string& name) {
    const std::vector<std::string> ids = identifiers(code);
    return static_cast<size_t>(std::count(ids.begin(), ids.end(), name));
}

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

std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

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

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- graph helpers (15a's R3 pattern) -------------------------------------------------------------------------------------------------
struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
};

TransparencyFrameFacts presentFacts() {
    TransparencyFrameFacts f;
    f.effective        = true;
    f.blendedInstances = 1;
    f.listRuns         = true;
    f.pipelinesFinal   = true;
    return f;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

// The reads of the Transparency pass on `resource` whose stages are exactly `stages`.
u32 readsAt(const rg::PassNode& pass, u32 resource, rg::Stages stages) {
    u32 n = 0;
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource && a.usage == rg::Usage::ShaderRead && a.stages == stages) ++n;
    return n;
}

} // namespace

// ===== M: the shared arithmetic ===================================================================================================

TEST_CASE("F16 26 M1: rasterTransportLod equals ticket 25's S2 table (W0 = 1280, 11 levels)") {
    CHECK(rasterTransportLod(0.04f, 1.5f, 1280u, 11u) == 0.0f);
    CHECK(std::fabs(rasterTransportLod(0.2f, 1.5f, 1280u, 11u) - 1.7203f) <= 5e-5f);
    CHECK(std::fabs(rasterTransportLod(0.5f, 1.5f, 1280u, 11u) - 4.9459f) <= 5e-5f);
    CHECK(std::fabs(rasterTransportLod(0.5f, 1.33f, 1280u, 11u) - 3.2643f) <= 5e-5f);
    CHECK(rasterTransportLod(1.0f, 1.5f, 1280u, 11u) == 10.0f); // the clamp
    // Controls (code under test): the clamp follows `levels`, ior 1 does not blur, no pyramid means no blur.
    CHECK(rasterTransportLod(0.5f, 1.5f, 1280u, 4u) == 3.0f);
    CHECK(rasterTransportLod(0.5f, 1.0f, 1280u, 11u) == 0.0f);
    CHECK(rasterTransportLod(0.5f, 1.5f, 1280u, 0u) == 0.0f);
}

TEST_CASE("F16 26 M2: the luminance weights and the coverage rule") {
    CHECK(rasterTransportLuminance(RasterTransportRgb{1.0f, 0.0f, 0.0f}) == 0.2126f);
    CHECK(rasterTransportLuminance(RasterTransportRgb{0.0f, 1.0f, 0.0f}) == 0.7152f);
    CHECK(rasterTransportLuminance(RasterTransportRgb{0.0f, 0.0f, 1.0f}) == 0.0722f);
    CHECK(rasterTransportCoverage(0.5f, MATERIAL_FLAG_BLEND) == 0.5f);
    CHECK(rasterTransportCoverage(1.7f, MATERIAL_FLAG_BLEND) == 1.0f);
    CHECK(rasterTransportCoverage(-0.2f, MATERIAL_FLAG_BLEND) == 0.0f);
    CHECK(rasterTransportCoverage(0.5f, 0u) == 1.0f);
    CHECK(rasterTransportCoverage(0.5f, MATERIAL_FLAG_DOUBLE_SIDED) == 1.0f);
}

TEST_CASE("F16 26 M3: the row over the opaque image is ticket 25's S11 closed form for a = 1, 0.5, 0") {
    const RasterTransportRgb h{0.8f, 1.2f, 2.0f};
    const RasterTransportRgb c{0.05f, 0.04f, 0.03f};
    const RasterTransportRgb t{0.54f, 0.33f, 0.15f};
    const RasterTransportRgb bgR{1.1f, 0.9f, 1.6f};
    const RasterTransportRow r1 = rasterTransportRow(c, t, bgR, h, 1.0f);
    CHECK(std::fabs(oitCompositeChannel(h.r, r1.t, r1.r) - 0.644f) <= 1e-6f);
    CHECK(std::fabs(oitCompositeChannel(h.g, r1.t, r1.g) - 0.337f) <= 1e-6f);
    CHECK(std::fabs(oitCompositeChannel(h.b, r1.t, r1.b) - 0.27f) <= 1e-6f);
    CHECK(std::fabs(r1.t - 0.36165f) <= 1e-6f);
    const RasterTransportRow rHalf = rasterTransportRow(c, t, bgR, h, 0.5f);
    CHECK(std::fabs(oitCompositeChannel(h.r, rHalf.t, rHalf.r) - 0.722f) <= 1e-6f);
    CHECK(std::fabs(oitCompositeChannel(h.g, rHalf.t, rHalf.g) - 0.7685f) <= 1e-6f);
    CHECK(std::fabs(oitCompositeChannel(h.b, rHalf.t, rHalf.b) - 1.135f) <= 1e-6f);
    const RasterTransportRow r0 = rasterTransportRow(c, t, bgR, h, 0.0f);
    CHECK(oitCompositeChannel(h.r, r0.t, r0.r) == 0.8f);
    CHECK(oitCompositeChannel(h.g, r0.t, r0.g) == 1.2f);
    CHECK(oitCompositeChannel(h.b, r0.t, r0.b) == 2.0f);
    // The levels-0 row of review F4 (i): bg0 = bgR = 0, the untinted, unblurred scalar row.
    const RasterTransportRgb zero{0.0f, 0.0f, 0.0f};
    const RasterTransportRow s1 = rasterTransportRow(c, t, zero, zero, 1.0f);
    CHECK(s1.r == 0.05f);
    CHECK(s1.g == 0.04f);
    CHECK(s1.b == 0.03f);
    CHECK(std::fabs(s1.t - 0.36165f) <= 1e-6f);
    const RasterTransportRow sHalf = rasterTransportRow(c, t, zero, zero, 0.5f);
    CHECK(sHalf.r == 0.025f);
    CHECK(sHalf.g == 0.02f);
    CHECK(sHalf.b == 0.015f);
    CHECK(std::fabs(sHalf.t - 0.680825f) <= 1e-6f);
    // Controls (code under test): coverage ignored (the a = 1 row stands for the a = 0.5 pixel), and a wrong bg0 (twice the image).
    CHECK(std::fabs(oitCompositeChannel(h.r, r1.t, r1.r) - 0.722f) > 0.01f);
    const RasterTransportRgb twice{1.6f, 2.4f, 4.0f};
    const RasterTransportRow wrong = rasterTransportRow(c, t, bgR, twice, 1.0f);
    CHECK(std::fabs(oitCompositeChannel(h.r, wrong.t, wrong.r) - 0.644f) > 0.01f);
}

TEST_CASE("F16 26 M4: two stacked tinted rows go negative before the composite clamp (ras-thin-overlap's declared approximation)") {
    const RasterTransportRgb h{0.0f, 0.0f, 4.0f};
    const RasterTransportRgb c{0.0f, 0.0f, 0.0f};
    const RasterTransportRgb t{0.9f, 0.1f, 0.05f};
    const RasterTransportRow f   = rasterTransportRow(c, t, h, h, 1.0f);
    const OitAccum           one = oitResolveStep(oitResolveBegin(), f.r, f.g, f.b, f.t);
    CHECK(std::fabs(oitCompositeChannel(4.0f, one.t, one.b) - 0.2f) <= 1e-6f);
    const OitAccum two = oitResolveStep(one, f.r, f.g, f.b, f.t);
    CHECK(4.0f * two.t + two.b < -0.5f);
    CHECK(oitCompositeChannel(4.0f, two.t, two.b) == 0.0f);
}

// ===== S: the serving rule's term and the parameter word ==========================================================================

namespace {

// The bits of the function constant 28 of a descriptor (the list can hold other constants before or after it).
u32 constant28(const pipe::PipelineDesc& d) {
    for (u32 i = 0; i < d.constantCount; ++i)
        if (d.constants[i].index == 28) return d.constants[i].bits;
    return 0xFFFFFFFFu;
}

} // namespace

TEST_CASE("F16 26 S1: the pyramid term of the serving rule and of the gate") {
    CHECK_FALSE(transparencyNeedsPyramid(0u));
    CHECK_FALSE(transparencyNeedsPyramid(1u)); // TRANSPARENCY_BLEND
    CHECK(transparencyNeedsPyramid(3u));
    CHECK(transparencyNeedsPyramid(7u));
    CHECK(transparencyNeedsPyramid(transparencyListBits(true, 1u, false))); // 3
    CHECK(transparencyNeedsPyramid(transparencyListBits(true, 1u, true)));  // 7
    CHECK_FALSE(transparencyNeedsPyramid(transparencyListBits(true, 0u, true))); // 1
    // Control: the descriptors that sample the pyramid carry the bit.
    const u32 bits28Routed = constant28(transparencyLitMeshDesc(0u, 3u));
    const u32 bits28Plain  = constant28(transparencyLitMeshDesc(0u, 1u));
    CHECK(bits28Routed == 11u);
    CHECK(bits28Plain == 9u);
    CHECK(transparencyNeedsPyramid(bits28Routed & ~TRANSPARENCY_FRAGMENT));
    CHECK_FALSE(transparencyNeedsPyramid(bits28Plain & ~TRANSPARENCY_FRAGMENT));
}

TEST_CASE("F16 26 S2: the parameter word carries pyramidLevels at offset 112") {
    TransparencyFrameParams f;
    f.width         = 1920;
    f.height        = 1080;
    f.regionWidth   = 1280;
    f.regionHeight  = 720;
    f.pyramidLevels = 11;
    GPUTransparencyParams e{};
    e.width         = 1920;
    e.height        = 1080;
    e.regionWidth   = 1280;
    e.regionHeight  = 720;
    e.rows          = 4;
    e.sunIndex      = 0xFFFFFFFFu;
    e.pyramidLevels = 11u;
    const GPUTransparencyParams p = transparencyParams(f);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    u32 word = 0;
    std::memcpy(&word, reinterpret_cast<const unsigned char*>(&p) + 112, sizeof word);
    CHECK(word == 11u);
    // Control (code under test): without the level count the word carries 0 at 112 and differs from the expected word.
    f.pyramidLevels = 0;
    const GPUTransparencyParams q = transparencyParams(f);
    u32 zeroWord                  = 1;
    std::memcpy(&zeroWord, reinterpret_cast<const unsigned char*>(&q) + 112, sizeof zeroWord);
    CHECK(zeroWord == 0u);
    CHECK(std::memcmp(&q, &e, sizeof e) != 0);
}

TEST_CASE("F16.43: the parameter word carries the frame's mipBias at offset 140") {
    TransparencyFrameParams f;
    f.width        = 1920;
    f.height       = 1080;
    f.regionWidth  = 1280;
    f.regionHeight = 720;
    f.mipBias      = -0.5849625f; // log2(1280 / 1920)
    GPUTransparencyParams e{};
    e.width        = 1920;
    e.height       = 1080;
    e.regionWidth  = 1280;
    e.regionHeight = 720;
    e.rows         = 4;
    e.sunIndex     = 0xFFFFFFFFu;
    e.mipBias      = -0.5849625f;
    const GPUTransparencyParams p = transparencyParams(f);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    float word = 0.0f;
    std::memcpy(&word, reinterpret_cast<const unsigned char*>(&p) + 140, sizeof word);
    CHECK(word == -0.5849625f);
    // The lit word keeps it (transparencyLitParams starts from transparencyParams' word).
    CHECK(transparencyLitParams(p, f, 0u).mipBias == -0.5849625f);
    // Control (code under test): without the copy the word carries 0 at 140 and differs from the expected word.
    f.mipBias = 0.0f;
    const GPUTransparencyParams q = transparencyParams(f);
    float zeroWord                = 1.0f;
    std::memcpy(&zeroWord, reinterpret_cast<const unsigned char*>(&q) + 140, sizeof zeroWord);
    CHECK(zeroWord == 0.0f);
    CHECK(std::memcmp(&q, &e, sizeof e) != 0);
}

TEST_CASE("F16.43: Engine::frame hands the frame's temporal.mipBias to prepareF16Transparency, as to prepareF16Decals") {
    const std::string frame = codeOf("src/app/engine.cpp");
    const std::string body  = bodyAfter(codeOf("src/app/engine_f16_oit.cpp"),
                                        "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    CHECK(countOf(frame, "prepareF16Decals(constants,frame.slot,renderWidth,renderHeight,temporal.mipBias);") == 1);
    CHECK(countOf(frame, "prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);") == 1);
    CHECK_FALSE(body.empty());
    CHECK(countOf(body, "params.mipBias=mipBias;") == 1);
    CHECK(countOf(body, "mipBias()") == 0); // no read of PostProcessor::mipBias: no dependence on the call order
}

// ----- F16.43 decision C (G43b): the transparency fragments' sampling footprint follows the lighting configuration -----------------
// The opaque alpha test is visibility_alpha_lit_* (explicit gradient2d(dfdx(uv) * exp2(mipBias), ...)) with lighting receivers and
// visibility_alpha_* (implicit LOD + bias(mipBias), the F7/F8 forward-reference contract) without; the transparency fragments read
// TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT, set by the CPU from the same predicate, through one helper (shaders/transparency_footprint.h).

TEST_CASE("F16.43 C: the parameter word's explicit-footprint bit follows the lighting configuration; footprint-lit forces it") {
    CHECK(TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT == 1024u); // typed: the next free bit of GPUTransparencyParams::flags
    CHECK(TRANSPARENCY_CORRUPT_FOOTPRINT_LIT == 17u);      // typed: the next index of ticket 03's corrupt table
    CHECK(TRANSPARENCY_CORRUPT_STACK_RASTER == 18u);       // G43b review item 1: the next one
    TransparencyFrameParams f;
    f.width = f.regionWidth = 640;
    f.height = f.regionHeight = 360;
    CHECK((transparencyParams(f).flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u); // legacy lighting: the implicit form
    f.explicitFootprint = true;
    const GPUTransparencyParams lit = transparencyParams(f);
    CHECK((lit.flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) != 0u);
    CHECK((transparencyLitParams(lit, f, 0u).flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) != 0u); // the lit word keeps it
    CHECK((lit.flags & ~TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u);                            // and it is the only bit it adds
    // The negative control of the legacy variant of gate 43: footprint-lit forces the explicit form under legacy lighting.
    f.explicitFootprint = false;
    f.corrupt           = TRANSPARENCY_CORRUPT_FOOTPRINT_LIT;
    CHECK((transparencyParams(f).flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) != 0u);
    f.corrupt = TRANSPARENCY_CORRUPT_BLEND_GATE_OFF; // no other corrupt value touches it
    CHECK((transparencyParams(f).flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u);
    f.corrupt = TRANSPARENCY_CORRUPT_STACK_RASTER; // G43b review item 1: the shader reads it from p.corrupt; the word's bit is unchanged
    CHECK((transparencyParams(f).flags & TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT) == 0u);
    CHECK(transparencyParams(f).corrupt == TRANSPARENCY_CORRUPT_STACK_RASTER);
}

TEST_CASE("F16.43 C: opaqueLightingReceivers is MeshRenderer's alpha-test predicate; the engine feeds both consumers from it") {
    LaunchOptions o; // the defaults are legacy lighting
    CHECK_FALSE(opaqueLightingReceivers(o));
    const auto receives = [](void (*edit)(LaunchOptions&)) {
        LaunchOptions x;
        edit(x);
        return opaqueLightingReceivers(x);
    };
    CHECK(receives([](LaunchOptions& x) { x.shadows = ShadowMode::CSM; }));
    CHECK(receives([](LaunchOptions& x) { x.shadows = ShadowMode::RT; }));
    CHECK(receives([](LaunchOptions& x) { x.directLighting = DirectLightingMode::ReSTIR; }));
    CHECK(receives([](LaunchOptions& x) { x.gi = GiMode::DDGI; }));
    CHECK(receives([](LaunchOptions& x) { x.reflections = ReflectionMode::Probes; }));
    CHECK(receives([](LaunchOptions& x) { x.ao = AoMode::GTAO; }));
    CHECK(receives([](LaunchOptions& x) { x.lightingDenoise = LightingDenoiseMode::Custom; }));
    CHECK(receives([](LaunchOptions& x) { x.atmosphere = true; }));
    CHECK(receives([](LaunchOptions& x) { x.fog = true; }));
    CHECK(receives([](LaunchOptions& x) { x.clouds = true; }));
    // One predicate, two consumers: the opaque alpha-test selection and the transparency word.
    const std::string engine = codeOf("src/app/engine.cpp");
    CHECK(countOf(engine, "mo.lightingReceivers=opaqueLightingReceivers(options_);") == 1);
    CHECK(countOf(engine, "mo.lightingReceivers=options_.") == 0);
    const std::string body = bodyAfter(codeOf("src/app/engine_f16_oit.cpp"),
                                       "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    CHECK(countOf(body, "params.explicitFootprint=opaqueLightingReceivers(options_);") == 1);
}

namespace {

// The eight transparency surface fragments: the six production lit entry points, the debug burst (--debug-oit-burst) and
// transparency_unlit_fs (referenced by no pipeline descriptor, kept in step all the same).
struct SurfaceEntry {
    const char* file;
    const char* name;
};
constexpr SurfaceEntry kSurfaceEntries[] = {
    {"shaders/transparency_lit.metal", "transparency_lit_fs"},           {"shaders/transparency_lit_vc.metal", "transparency_lit_fs_vc"},
    {"shaders/transparency_lit_rt.metal", "transparency_lit_rt_fs"},     {"shaders/transparency_lit_rt.metal", "transparency_lit_rt_fs_vc"},
    {"shaders/transparency_lit_csm.metal", "transparency_lit_csm_fs"},   {"shaders/transparency_lit_csm.metal", "transparency_lit_csm_fs_vc"},
    {"shaders/transparency_burst.metal", "transparency_burst_fs"},       {"shaders/transparency_draw.metal", "transparency_unlit_fs"},
};

// The body of `fragment <type> name(...)` in whitespace-free code: after the parameter list's closing parenthesis.
std::string fragmentBody(const std::string& code, const std::string& name) {
    const size_t at = code.find(name + "(");
    if (at == std::string::npos) return {};
    const size_t args = code.find('(', at);
    const size_t argsEnd = matching(code, args);
    if (argsEnd == std::string::npos || argsEnd + 1 >= code.size() || code[argsEnd + 1] != '{') return {};
    const size_t close = matching(code, argsEnd + 1);
    return close == std::string::npos ? std::string{} : code.substr(argsEnd + 2, close - argsEnd - 2);
}

// The helper is the body's first statement (after the lit fragments' texture macro), its result is the only source of the uv
// derivatives and the coverage, and the body samples no derivative or bias of its own.
bool usesFootprintHelper(const std::string& body) {
    const std::string head = "constTransparencyFootprintfootprint=transparencyFootprint(";
    const std::string macro = "TRANSPARENCY_FRAGMENT_TEXTURES;";
    const size_t first = body.rfind(macro, 0) == 0 ? macro.size() : 0;
    return !body.empty() && body.compare(first, head.size(), head) == 0 && countOf(body, "transparencyFootprint(") == 1 &&
           countOf(body, "transparencyCoverage(footprint,") == 1 && countOf(body, "dfdx(in.uv)") == 0 && countOf(body, "dfdy(in.uv)") == 0 &&
           countOf(body, "exp2(p.mipBias)") == 0 && countOf(body, "bias(") == 0;
}

// The body of a visibility alpha-test entry point of shaders/meshlet.metal.
std::string alphaTestBody(const std::string& code, const std::string& name) { return fragmentBody(code, "fragmentuint" + name); }

} // namespace

TEST_CASE("F16.43 C: every transparency surface fragment takes its footprint and coverage from the one helper") {
    for (const SurfaceEntry& entry : kSurfaceEntries) {
        const std::string name = entry.name;
        CAPTURE(name);
        CHECK(usesFootprintHelper(fragmentBody(codeOf(entry.file), "fragmentOitOut" + name)));
    }
    // Control: the 748b66d7 form (the fragment scales its own derivatives) fails the predicate.
    const std::string lit = fragmentBody(codeOf("shaders/transparency_lit.metal"), "fragmentOitOuttransparency_lit_fs");
    REQUIRE(usesFootprintHelper(lit));
    CHECK_FALSE(usesFootprintHelper(replaceOnce(lit, "constfloat2uvDx=footprint.uvDx;", "constfloat2uvDx=dfdx(in.uv)*exp2(p.mipBias);")));
    // The coverage argument of each entry: the shaded alpha of the lit bodies (times COLOR_0's alpha in the _vc twins, as
    // visibility_alpha_vc_fs tests it), the factor x texture alpha of the burst and unlit fragments.
    for (const SurfaceEntry& entry : kSurfaceEntries) {
        const std::string name = entry.name;
        CAPTURE(name);
        const std::string body = fragmentBody(codeOf(entry.file), "fragmentOitOut" + name);
        const bool vc  = name.size() > 3 && name.compare(name.size() - 3, 3, "_vc") == 0;
        const bool lit = name.rfind("transparency_lit", 0) == 0;
        const char* const call = !lit ? "transparencyCoverage(footprint,m.baseColor[3]*float(baseTex.a))"
                                 : vc ? "value.alpha=transparencyCoverage(footprint,value.alpha,in.color.a);"
                                      : "value.alpha=transparencyCoverage(footprint,value.alpha);";
        CHECK(countOf(body, call) == 1);
        CHECK(countOf(body, lit ? "transparencyFootprint(p,in.uv,materials,in.materialIndex,textures,frame);"
                                : "transparencyFootprint(p,in.uv,in.uv,materials[in.materialIndex],textures);") == 1);
    }
}

TEST_CASE("F16.43 C: the helper samples the legacy coverage like visibility_alpha_fs and the explicit form like the _lit tests") {
    // G43b review item 1: the lit overload computes the opaque alpha test's alpha in BOTH forms (never shadeSurface's alpha, whose layer
    // stack resolves with LayerRasterSamples); the unlit / burst overload keeps the shaded alpha in the explicit form (no stack there).
    const std::string helper = codeOf("shaders/transparency_footprint.h");
    const std::string meshlet = codeOf("shaders/meshlet.metal");
    const std::string sampler = "constexprsamplersampling(filter::linear,mip_filter::linear,address::repeat,max_anisotropy(8));";
    // Legacy: the base colour's alpha with the implicit LOD and bias(mipBias), half-rounded, times the factor (visibility_alpha_fs).
    const std::string legacy = "m.baseColor[3]*(m.baseColorTex==INVALID_TEXTURE_INDEX?1.0f:float(half(textures[m.baseColorTex].tex.sample("
                               "sampling,baseUv,bias(p.mipBias)).a)))";
    const std::string opaque = "material.baseColor[3]*(material.baseColorTex==INVALID_TEXTURE_INDEX?1.0f:float(half(textures[material."
                               "baseColorTex].tex.sample(sampling,in.vert.uv,bias(temporal.mipBias)).a)))";
    CHECK(countOf(helper, sampler) == 2); // the unlit / burst overload's legacy sample and the lit overload's two forms
    CHECK(countOf(helper, legacy) == 1);
    CHECK(countOf(helper, "(p.flags&TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT)==0u") == 2);
    // Both configurations shade with the derivatives scaled by exp2(mipBias) (the _lit tests' footprint and 748b66d7's form).
    CHECK(countOf(helper, "constfloatscale=exp2(p.mipBias);") == 2);
    CHECK(countOf(helper, "f.uvDx=dfdx(uv)*scale;") == 2);
    CHECK(countOf(helper, "f.uvDy=dfdy(uv)*scale;") == 2);
    CHECK(countOf(helper, "returnf.own?f.coverage*vertexAlpha:shaded;") == 1);
    CHECK(countOf(helper, "f.own=f.legacy;") == 1);                                           // unlit / burst: legacy only
    CHECK(countOf(helper, "f.own=f.legacy||p.corrupt!=TRANSPARENCY_CORRUPT_STACK_RASTER;") == 1); // lit: always, but the control
    // The lit overload's base alpha: the legacy sample (visibility_alpha_tt_fs) or the transformed explicit gradients
    // (visibility_alpha_lit_tt_fs), half-rounded, times the factor.
    CHECK(countOf(helper, "alpha=float(half((f.legacy?textures[m.baseColorTex].tex.sample(sampling,baseUv,bias(p.mipBias)):textures[m."
                          "baseColorTex].tex.sample(sampling,baseUv,gradient2d(baseDx,baseDy))).a));") == 1);
    CHECK(countOf(helper, "f.coverage=m.baseColor[3]*alpha;") == 1);
    // The lit overload: the base colour slot through its texture transform (visibility_alpha_tt_fs's statement) and the layer-stack
    // factor of visibilityStackAlpha (LayerAlphaGrad at the scaled derivatives of the interpolated uv).
    CHECK(countOf(helper, "constTexXfbaseXf=texXfForOn(frame.materialExtensions,m.flags,m.textureTransformIndex);") == 1);
    CHECK(countOf(helper, "texXfUvOn(baseXf,TT_SLOT_BASE_COLOR,baseUv,baseDx,baseDy);") == 1);
    // G43b review round 2 item 4: battery decision D10's control (tt-gradient) reaches the lit coverage with sampleSlot's rule.
    const std::string d10 = "if(texXfHasOn(baseXf,TT_SLOT_BASE_COLOR)&&(baseXf.mask&TT_DEBUG_GRADIENT_UNTRANSFORMED)!=0u){baseDx=f.uvDx;"
                            "baseDy=f.uvDy;}";
    CHECK(countOf(helper, d10) == 1);
    CHECK(countOf(codeOf("shaders/material_shading.h"), "if((xf.mask&TT_DEBUG_GRADIENT_UNTRANSFORMED)!=0u){dx2=dx;dy2=dy;}") == 1);
    CHECK(countOf(alphaTestBody(meshlet, "visibility_alpha_lit_tt_fs"), "texXfUvOn(texXfForOn(frame.materialExtensions,material.flags,"
                                                                      "material.textureTransformIndex),TT_SLOT_BASE_COLOR,uv,uvDx,uvDy);") == 1);
    CHECK(countOf(alphaTestBody(meshlet, "visibility_alpha_tt_fs"), "texXfUvOn(texXfForOn(frame.materialExtensions,material.flags,"
                                                                  "material.textureTransformIndex),TT_SLOT_BASE_COLOR,uv,noDx,noDy);") == 1);
    CHECK(countOf(helper, "f.coverage*=layerCoverage<TextureHandle,LayerAlphaGrad>(m,materials,textures,uv,f.uvDx,f.uvDy,"
                          "frame.materialExtensions);") == 1);
    CHECK(countOf(meshlet, "layerCoverage<VisibilityTextureHandle,LayerAlphaGrad>(materials[materialIndex],materials,textures,uv,dfdx(uv)*"
                           "scale,dfdy(uv)*scale,temporal.materialExtensions);") == 1);
    // The opaque side of the contract (the F7/F8 forward-reference form, kept by the revert of 402e1e35): the legacy alpha tests sample
    // with bias(temporal.mipBias), the _lit ones with the explicit footprint.
    for (const char* name : {"visibility_alpha_fs", "visibility_alpha_vc_fs"}) {
        const std::string body = alphaTestBody(meshlet, name);
        CAPTURE(std::string(name));
        CHECK(countOf(body, sampler) == 1);
        CHECK(countOf(body, opaque) == 1);
        CHECK(countOf(body, "gradient2d(") == 0);
    }
    for (const char* name : {"visibility_alpha_tt_fs", "visibility_alpha_tt_vc_fs"}) {
        const std::string body = alphaTestBody(meshlet, name);
        CAPTURE(std::string(name));
        CHECK(countOf(body, "sample(sampling,uv,bias(temporal.mipBias))") == 1);
        CHECK(countOf(body, "gradient2d(") == 0);
    }
    for (const char* name : {"visibility_alpha_lit_fs", "visibility_alpha_lit_vc_fs", "visibility_alpha_lit_tt_fs", "visibility_alpha_lit_tt_vc_fs"}) {
        const std::string body = alphaTestBody(meshlet, name);
        CAPTURE(std::string(name));
        CHECK(countOf(body, "exp2(temporal.mipBias)") == 1);
        CHECK(countOf(body, "gradient2d(uvDx,uvDy)") == 1);
        CHECK(countOf(body, "bias(temporal.mipBias)") == 0);
    }
    // Control: the explicit form in a legacy alpha test (402e1e35) fails the legacy pin.
    const std::string plain = alphaTestBody(meshlet, "visibility_alpha_fs");
    CHECK(countOf(replaceOnce(plain, "bias(temporal.mipBias)", "gradient2d(uvDx,uvDy)"), opaque) == 0);
}

TEST_CASE("F16.43 (G43b item 3): the overflow fallback's legacy cut is visibility_alpha_*'s implicit form") {
    // forward_surface_fs is the indexed overflow fallback of legacy lighting only (fallbackDesc takes forward_surface_lit_fs with a
    // lighting receiver, VisibilityRenderer's flag being opaqueLightingReceivers); its cut uses the implicit alpha, not shadeSurface's.
    const std::string inc  = codeOf("shaders/forward_surface.inc");
    const std::string head = "fragmentForwardSurfaceOutputSFV_NAME(forward_surface_fs)";
    const size_t      at   = inc.find(head);
    REQUIRE(at != std::string::npos);
    const size_t args = at + head.size();
    REQUIRE(inc[args] == '(');
    const size_t argsEnd = matching(inc, args);
    REQUIRE(argsEnd != std::string::npos);
    REQUIRE(inc[argsEnd + 1] == '{');
    const std::string body = inc.substr(argsEnd + 2, matching(inc, argsEnd + 1) - argsEnd - 2);
    CHECK(countOf(body, "texXfUvOn(texXfForOn(frame.materialExtensions,alphaMaterial.flags,alphaMaterial.textureTransformIndex),"
                        "TT_SLOT_BASE_COLOR,alphaUv,alphaNoDx,alphaNoDy);") == 1);
    CHECK(countOf(body, "float(half(textures[alphaMaterial.baseColorTex].tex.sample(alphaSampling,alphaUv,bias(temporal.mipBias)).a))") == 1);
    CHECK(countOf(body, "alpha*=layerCoverage<TextureHandle,LayerAlphaGrad>(alphaMaterial,materials,textures,in.uv,dfdx(in.uv)*exp2("
                        "temporal.mipBias),dfdy(in.uv)*exp2(temporal.mipBias),temporal.materialExtensions);") == 1);
    CHECK(countOf(body, "shadeSurface(surface,frame,materials,lights,textures,false);") == 1);
    CHECK(countOf(body, "if(alpha<alphaMaterial.alphaCutoff)discard_fragment();") == 1);
    CHECK(countOf(body, "value.alpha<") == 0);
    // The lit twin is unchanged: with receivers the opaque test is visibility_alpha_lit_* (the explicit form shadeSurface samples).
    const std::string lit = inc.substr(inc.find("fragmentForwardLitSurfaceOutputSFV_NAME(forward_surface_lit_fs)"));
    CHECK(countOf(lit.substr(0, lit.find("fragment", 8)), "bias(temporal.mipBias)") == 0);
    CHECK(countOf(repoText("src/platform/metal/visibility_renderer.cpp"),
                  "d.functions[1] = lighting_ ? \"forward_surface_lit_fs\" : \"forward_surface_fs\";") == 1); // raw text: codeOf drops literals
    CHECK(countOf(codeOf("src/app/engine.cpp"), "options_.tileResolve,options_.adaptiveShading,opaqueLightingReceivers(options_));") == 1);
    // Control: the explicit form in the fallback's cut (the state before item 3) fails the pin.
    CHECK(countOf(replaceOnce(body, "bias(temporal.mipBias)", "gradient2d(alphaNoDx,alphaNoDy)"),
                  "float(half(textures[alphaMaterial.baseColorTex].tex.sample(alphaSampling,alphaUv,bias(temporal.mipBias)).a))") == 0);
}

// ===== G: the graph ===============================================================================================================

namespace {

struct PyramidUnderTest : OpaquePyramidState {
    using OpaquePyramidState::update;
};

// The stand-in frame of G1: the opaque raster pass (depth, IDs), a compute pass that creates the HDR, the pyramid pass, the Transparency
// passes (with or without the pyramid read) and a post pass.
rg::TextureRef buildPyramidGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool readPyramid) {
    rg::TextureRef depth;
    rg::TextureRef hdr;
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        depth = b.writeDepth(depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(depth, rg::Usage::ShaderRead, rg::StageDispatch);
        hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    PyramidUnderTest pyramidState;
    pyramidState.update(true, true, 1280u, 720u);
    const rg::TextureRef pyramid = addOpaquePyramidPass(g, pyramidState, hdr, {});
    TransparencyDrawRefs draw;
    if (readPyramid) draw.pyramid = pyramid;
    const TransparencyGraphRefs refs = addTransparencyPasses(g, state, hdr, depth, {}, {}, draw);
    const rg::TextureRef finalHdr    = refs.hdr.valid() ? refs.hdr : hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return pyramid;
}

// Some barrier of the compiled frame lists `resource` and releases the Fragment stage (`afterDispatch`: and waits for a Dispatch producer).
bool fragmentBarrierListing(const rg::CompiledGraph& c, u32 resource, bool afterDispatch) {
    for (const rg::PassBarriers& pb : c.barriers)
        for (const rg::Barrier& b : pb.barriers) {
            if ((b.beforeStages & rg::StageFragment) == 0) continue;
            if (afterDispatch && (b.afterStages & rg::StageDispatch) == 0) continue;
            if (std::find(b.resources.begin(), b.resources.end(), resource) != b.resources.end()) return true;
        }
    return false;
}

} // namespace

TEST_CASE("F16 26 G1: the Transparency pass reads the pyramid at the Fragment stage behind a Dispatch -> Fragment barrier") {
    StateUnderTest state;
    state.update(presentFacts());
    REQUIRE(state.present());
    rg::RenderGraph g;
    const rg::TextureRef pyramid = buildPyramidGraph(g, state, true);
    REQUIRE(pyramid.valid());
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int raster = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    CHECK(readsAt(t, pyramid.resource, rg::StageFragment) == 1u);
    CHECK(fragmentBarrierListing(c, pyramid.resource, true));
    // Control (code under test): without the read, no Transparency read of the pyramid and no barrier that lists it for the Fragment stage.
    rg::RenderGraph g2;
    const rg::TextureRef pyramid2 = buildPyramidGraph(g2, state, false);
    REQUIRE(pyramid2.valid());
    const rg::CompiledGraph c2 = rg::compile(g2);
    REQUIRE(c2.ok);
    const int raster2 = passIndex(g2, "Transparency");
    REQUIRE(raster2 >= 0);
    const rg::PassNode& t2 = g2.passes()[static_cast<size_t>(raster2)];
    CHECK(readsAt(t2, pyramid2.resource, rg::StageFragment) == 0u);
    CHECK_FALSE(fragmentBarrierListing(c2, pyramid2.resource, false));
}

// ===== P: the source scans ========================================================================================================

namespace {

using SourceFiles = std::vector<std::pair<std::string, std::string>>;

const char* const DEFINE_LINE = "#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1";

// S1: the member block and the ambient block of shaders/material_shading.h (the `#else` line is the base line).
const char* const MEMBER_BLOCK =
    "#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // F16 ticket 26: the transmitted environment weight of a Transparency-pass fragment (lit modules only)\n"
    "    float3 transmittedWeight = float3(0.0f);\n"
    "#endif";
const char* const BASE_LINE =
    "    if (!omitSpecularAmbient && transOn && transFactor > 0.0f && lobeIor >= 1.0f) color += (physicalGI ? environment : hemisphere(transDirection)) * transWeight;";
const char* const HAND_OVER_KEY =
    "(kTransparency & (TRANSPARENCY_FRAGMENT | TRANSPARENCY_RASTER_TRANSPORT)) == (TRANSPARENCY_FRAGMENT | TRANSPARENCY_RASTER_TRANSPORT)";
const char* const AMBIENT_BLOCK =
    "#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // F16 ticket 26 (directive N6, review F11): a raster-transport Transparency-pass fragment hands the transmitted weight to its row\n"
    "    if (!omitSpecularAmbient && transOn && transFactor > 0.0f && lobeIor >= 1.0f) {\n"
    "        if ((kTransparency & (TRANSPARENCY_FRAGMENT | TRANSPARENCY_RASTER_TRANSPORT)) == (TRANSPARENCY_FRAGMENT | TRANSPARENCY_RASTER_TRANSPORT)) out.transmittedWeight = transWeight;\n"
    "        else color += (physicalGI ? environment : hemisphere(transDirection)) * transWeight;\n"
    "    }\n"
    "#else\n"
    "    if (!omitSpecularAmbient && transOn && transFactor > 0.0f && lobeIor >= 1.0f) color += (physicalGI ? environment : hemisphere(transDirection)) * transWeight;\n"
    "#endif";

bool materialShadingOk(const std::string& raw) {
    const std::string precedingLine = std::string("    if(!omitSpecularAmbient)color += ambientSpecular * occlusion;\n") + AMBIENT_BLOCK;
    const size_t structAt           = raw.find("struct ShadingResult {");
    const size_t memberAt           = raw.find(MEMBER_BLOCK);
    const size_t closeAt            = raw.find("\n};", structAt);
    return countOf(raw, MEMBER_BLOCK) == 1 && countOf(raw, AMBIENT_BLOCK) == 1 && countOf(raw, "PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE") == 3 &&
           countOf(raw, "transmittedWeight") == 2 && countIdent(stripNonCode(raw), "transmittedWeight") == 2 && countOf(raw, BASE_LINE) == 1 &&
           structAt != std::string::npos && memberAt != std::string::npos && closeAt != std::string::npos && structAt < memberAt &&
           memberAt < closeAt && countOf(raw, precedingLine) == 1 && countOf(raw, HAND_OVER_KEY) == 1;
}

SourceFiles shaderSources() {
    SourceFiles files;
    const std::filesystem::path                 dir = std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders";
    const std::filesystem::directory_iterator entries(dir);
    for (const std::filesystem::directory_entry& entry : entries) {
        if (!entry.is_regular_file()) continue;
        const std::string extension = entry.path().extension().string();
        if (extension != ".metal" && extension != ".h" && extension != ".inc") continue;
        files.emplace_back(entry.path().filename().string(), readFile(entry.path()));
    }
    std::sort(files.begin(), files.end());
    return files;
}

SourceFiles withRaw(const SourceFiles& files, const std::string& name, const std::string& raw) {
    SourceFiles copy = files;
    for (std::pair<std::string, std::string>& file : copy)
        if (file.first == name) file.second = raw;
    return copy;
}

const std::string* rawOf(const SourceFiles& files, const std::string& name) {
    for (const std::pair<std::string, std::string>& file : files)
        if (file.first == name) return &file.second;
    return nullptr;
}

const char* const INCLUDE_LINE = "#include \"transparency_shading.h\"";

bool includesTransparencyShading(const std::string& raw) { return raw.find(INCLUDE_LINE) != std::string::npos; }

bool includersOk(const SourceFiles& files) {
    std::vector<std::string> includers;
    for (const std::pair<std::string, std::string>& file : files) {
        const bool includes = includesTransparencyShading(file.second);
        if (includes) {
            includers.push_back(file.first);
            const std::vector<std::string> directives = directiveLines(file.second, false);
            if (directives.empty() || directives[0] != DEFINE_LINE) return false;
        }
        // F16.43 decision C: transparency_footprint.h (included by transparency_shading.h) guards its lit overload with the define.
        if (file.second.find("PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE") != std::string::npos && !includes && file.first != "material_shading.h" &&
            file.first != "transparency_shading.h" && file.first != "transparency_footprint.h")
            return false;
    }
    if (includers.size() < 4) return false;
    for (const char* moduleName : {"transparency_lit.metal", "transparency_lit_vc.metal", "transparency_lit_rt.metal", "transparency_lit_csm.metal"})
        if (std::find(includers.begin(), includers.end(), moduleName) == includers.end()) return false;
    const std::string* header = rawOf(files, "transparency_shading.h");
    if (header == nullptr) return false;
    const std::string block =
        "#ifndef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE\n"
        "#error \"F16 ticket 26: a lit Transparency module defines PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE before including material_shading.h\"\n"
        "#endif";
    return countOf(*header, block) == 1 && countOf(*header, "#include \"raster_transport.h\"") == 1 &&
           // Battery fix F3: texture 7 is read from the TF_TEXTURES handle table, right after cascade 3 (TRANSPARENCY_FRAGMENT_TEXTURES).
           countOf(noWs(*header), "depth2d<float>cascade3=surfaceTextures.cascade3;\\__attribute__((unused))texture2d<float>pyramid=surfaceTextures.pyramid;") == 1;
}

// P3: the row call of a lit body, whitespace-free, and its raw two-line form (the continuation starts under `transparencyRowAt(`).
const char* const CALL_NEEDLE =
    "constTransparencyRowrow=transparencyRowAt(value,pyramid,uint2(in.position.xy),p.regionWidth,p.regionHeight,p.pyramidLevels,materials[in.materialIndex].flags,fogOn,fogLT,rasterTransportDispersion(frame,materials[in.materialIndex]),in.normal,opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));";

std::string rawCall() {
    return std::string("    const TransparencyRow row = transparencyRowAt(value, pyramid, uint2(in.position.xy), p.regionWidth, p.regionHeight, p.pyramidLevels,\n") +
           std::string(50, ' ') + "materials[in.materialIndex].flags, fogOn, fogLT,\n" + std::string(50, ' ') +
           "rasterTransportDispersion(frame, materials[in.materialIndex]),\n" + std::string(50, ' ') +
           "in.normal, opaqueDepth, in.position.z,\n" + std::string(50, ' ') +
           "rasterTransportFallback(p), in.worldPos, rasterTransportView(frame));";
}

bool rowCallsOk(const SourceFiles& files, const std::string& headerCode) {
    size_t entries = 0;
    for (const std::pair<std::string, std::string>& file : files) {
        if (!includesTransparencyShading(file.second)) continue;
        const std::string code  = noWs(stripNonCode(file.second));
        const size_t      heads = countOf(code, "fragmentOitOuttransparency_lit");
        if (heads != countOf(code, CALL_NEEDLE) || countOf(code, "transparencyRow(value)") != 0) return false;
        entries += heads;
    }
    return entries >= 6 && countOf(headerCode, "returntransparencyRow(value);") == 1;
}

// P4: the raster row and the pyramid sample, whitespace-free.
const char* const ROW_AT_HEAD =
    "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,uint2pixel,uintwidth,uintheight,uintlevels,uintmaterialFlags,boolfogOn,float4fog,floatdispersion,float3vertexNormal,texture2d<float>opaqueDepth,floatfragmentDepth,RasterTransportFallbackfallback,float3worldPos,RasterTransportViewview){";
const char* const ROW_AT_BODY =
    "if((kTransparency&TRANSPARENCY_RASTER_TRANSPORT)==0u){if(fogOn)returntransparencyRowFog(value,fog);returntransparencyRow(value);}constfloata=rasterTransportCoverage(value.alpha,materialFlags);if(!lobeHas(value.lobes.features,MATERIAL_FEATURE_TRANSMISSION)||all(value.transmittedWeight==float3(0.0f))){ShadingResultcovered=value;covered.alpha=a;if(fogOn)returntransparencyRowFog(covered,fog);returntransparencyRow(covered);}constfloat3bg0=levels!=0u?pyramid.read(pixel,0u).rgb:float3(0.0f);constboolliquid=levels!=0u&&rasterTransportLiquid(materialFlags);constfloatliquidDepth=liquid?opaqueDepth.read(pixel,0u).x:0.0f;constfloatliquidPath=liquid?rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,value.lobes.ior,view):0.0f;if(liquid)value.transmittedWeight*=bsdfVolumeAbsorption(float3(value.lobes.attenuationColor[0],value.lobes.attenuationColor[1],value.lobes.attenuationColor[2]),value.lobes.attenuationDistance,liquidPath);constboolthick=lobeHas(value.lobes.features,MATERIAL_FEATURE_VOLUME)&&value.lobes.volumeThickness>0.0f;constbooldispersive=(thick||liquid)&&dispersion>0.0f;constfloat3dispersiveThickness=dispersive&&liquid?float3(rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,rasterTransportDispersionIor(value.lobes.ior,dispersion,0u),view),liquidPath,rasterTransportLiquidThickness(fragmentDepth,liquidDepth,worldPos,vertexNormal,value.normal,rasterTransportDispersionIor(value.lobes.ior,dispersion,2u),view)):float3(value.lobes.volumeThickness);constfloat3bgR=levels==0u?float3(0.0f):dispersive?transparencyDispersiveBackground(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,dispersion,dispersiveThickness,value.roughness,view,pixel,width,height,levels,fragmentDepth,fallback):liquid?transparencyLiquidBackground(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,value.roughness,liquidPath,view,pixel,width,height,levels,fragmentDepth,fallback):thick?rasterTransportVolume(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,value.lobes.volumeThickness,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),view,pixel,width,height,fragmentDepth,transparencyFallbackRadiance(worldPos,value.normal,value.lobes.ior,view,fallback)):rasterTransportThin(pyramid,pixel,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),width,height);constRasterTransportRowrow=rasterTransportRow(RasterTransportRgb{value.color.r,value.color.g,value.color.b},RasterTransportRgb{value.transmittedWeight.r,value.transmittedWeight.g,value.transmittedWeight.b},RasterTransportRgb{bgR.r,bgR.g,bgR.b},RasterTransportRgb{bg0.r,bg0.g,bg0.b},a);constfloattl=rasterTransportLuminance(RasterTransportRgb{value.transmittedWeight.r,value.transmittedWeight.g,value.transmittedWeight.b});constfloat3colour=fogOn?transparencyFog(value.color,a,tl,fog)+a*(value.transmittedWeight*bgR-tl*bg0):float3(row.r,row.g,row.b);returnTransparencyRow{half3(half(oitHalfRange(colour.r)),half(oitHalfRange(colour.g)),half(oitHalfRange(colour.b))),half(row.t)};"; // F16 tickets 26c, 17, 27, 27b, 28 and 29
const char* const THIN_HEAD =
    "static__attribute__((unused))float3rasterTransportThin(texture2d<float>pyramid,uint2pixel,floatlod,uintwidth,uintheight){";
const char* const THIN_BODY =
    "if(lod==0.0f)returnpyramid.read(pixel,0u).rgb;constfloat2uv=(float2(pixel)+0.5f)/float2(float(width),float(height));returnpyramid.sample(kRasterTransportSampler,uv,level(lod)).rgb;";
const char* const SAMPLER_LINE = "constexprsamplerkRasterTransportSampler(filter::linear,mip_filter::linear,address::clamp_to_edge);";

bool rasterRowOk(const std::string& shadingCode, const std::string& pyramidCode) {
    return bodyAfter(shadingCode, ROW_AT_HEAD) == ROW_AT_BODY && bodyAfter(pyramidCode, THIN_HEAD) == THIN_BODY &&
           countOf(pyramidCode, SAMPLER_LINE) == 1;
}

// P5: the host statements (all `codeOf` strings, whitespace-free; cmake raw).
struct HostCode {
    std::string lit;
    std::string passes;
    std::string rules;
    std::string raster;
    std::string header;
    std::string cmake;
};

bool hostOk(const HostCode& h) {
    const std::string litReady    = bodyAfter(h.lit, "boolTransparencyPasses::litReady()const{");
    const std::string litReadyFor = bodyAfter(h.lit, "boolTransparencyPasses::litReadyFor(u32featureUnion,u32listBits)const{");
    const std::string encode      = bodyAfter(h.passes, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
    const std::string addToGraph  = bodyAfter(
        h.passes,
        "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,rg::TextureRefdepth,constTransparencyDrawRefs&draw){");
    const std::string moments = "if(draw.gi.moments.valid())b.read(draw.gi.moments,rg::Usage::ShaderRead,rg::StageFragment);";
    const std::string read    = "if(draw.pyramid.valid())b.read(draw.pyramid,rg::Usage::ShaderRead,rg::StageFragment);";
    const size_t      readAt  = h.rules.find(read);
    return inOrderOnce(litReady, {"if(burst_&&!(pipelines_.isFinal(burstMesh_)&&pipelines_.render(burstMesh_)!=nullptr))returnfalse;",
                                  "if(!rasterTransportServable())returnfalse;", "returnpipelines_.isFinal(pair->mesh)"}) &&
           inOrderOnce(litReadyFor, {"constu32mask=transparencyLitMask(featureUnion);", "if(!rasterTransportReadyFor(listBits))returnfalse;",
                                     "constLitPipelines*known=findPair(mask,listBits);"}) &&
           inOrderOnce(encode, {"dispatchThreadsPerTile(", "if(drawEncoded())bindRasterTransport(ctx);", "if(drawEncoded())encodeTransparentDraws(enc);"}) &&
           inOrderOnce(addToGraph, {"declareSunRayReads(reads);", "declareSunCsmReads(reads);", "declareRasterTransportRead(reads);", "giRefs_=giReads();",
                                    "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}) &&
           countOf(h.passes, "bindRasterTransport(") == 1 && countOf(h.passes, "declareRasterTransportRead(") == 1 &&
           inOrderOnce(h.rules, {moments, read}) && readAt < h.rules.find("b.setProfileShaders(") &&
           eachOnce(h.rules, {"[[nodiscard]]inlinebooltransparencyNeedsPyramid(u32listBits){return(listBits&TRANSPARENCY_RASTER_TRANSPORT)!=0u;}",
                              "u32pyramidLevels=0;", "p.pyramidLevels=f.pyramidLevels;", "rg::TextureRefpyramid;"}) &&
           bodyAfter(h.raster, "boolTransparencyPasses::rasterTransportServable()const{") ==
               "return!transparencyNeedsPyramid(listBits_)||(pyramid_!=nullptr&&pyramid_->present());" &&
           bodyAfter(h.raster, "boolTransparencyPasses::rasterTransportReadyFor(u32listBits)const{") ==
               "return!transparencyNeedsPyramid(listBits)||(pyramid_!=nullptr&&pyramid_->pipelinesGateReady());" && // review round 3 (LIT)
           bodyAfter(h.raster, "voidTransparencyPasses::declareRasterTransportRead(TransparencyDrawRefs&reads){") ==
               "reads.pyramid=present()&&pyramid_!=nullptr&&pyramid_->present()?pyramid_->texture():rg::TextureRef{};pyramidRef_=reads.pyramid;" &&
           bodyAfter(h.raster, "voidTransparencyPasses::bindRasterTransport(rg::PassContext&ctx)const{") ==
               "if(transparencyNeedsPyramid(listBits_)&&!pyramidRef_.valid())throwstd::logic_error();MTL::Texture*texture=pyramidRef_.valid()?static_cast<MTL::Texture*>(ctx.texture(pyramidRef_)):litColour_;if(texture==nullptr||rasterTable_==nullptr||indexedTable_==nullptr)throwstd::logic_error();bindSurfaceTexture(rasterTable_,texture,TF_TEX_PYRAMID);bindSurfaceTexture(indexedTable_,texture,TF_TEX_PYRAMID);" && // battery fix F3
           eachOnce(h.header, {"classOpaquePyramid;", "voidsetPyramidSource(constOpaquePyramid*pyramid){pyramid_=pyramid;}",
                               "boolrasterTransportServable()const;", "boolrasterTransportReadyFor(u32listBits)const;",
                               "voiddeclareRasterTransportRead(TransparencyDrawRefs&reads);", "voidbindRasterTransport(rg::PassContext&ctx)const;",
                               "constOpaquePyramid*pyramid_=nullptr;", "rg::TextureRefpyramidRef_;"}) &&
           countOf(h.cmake, "src/platform/metal/transparency_passes_raster.cpp") == 1;
}

// P6: the lanes and the pyramid module.
struct LaneCode {
    std::string glass;
    std::string oit;
    std::string pyramid;
};

bool lanesOk(const LaneCode& l) {
    const std::string initGlass    = bodyAfter(l.glass, "voidEngine::initF16Glass(){");
    const std::string prepareGlass = bodyAfter(l.glass, "voidEngine::prepareF16Glass(u32renderWidth,u32renderHeight){");
    const std::string load         = bodyAfter(l.oit, "voidEngine::loadF16TransparentList(){");
    const std::string prepareOit   = bodyAfter(l.oit, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    const std::string prepareFrame = bodyAfter(l.pyramid, "voidOpaquePyramid::prepareFrame(u32width,u32height,u32corrupt){");
    const std::string startOfFrame = "constboolfinal=pipelinesFinal();update(requested_,final,width,height);";
    return inOrderOnce(initGlass, {"opaquePyramid_=std::make_unique<OpaquePyramid>(*context_,*pipelines_);",
                                   "if(transparency_&&opaquePyramid_)transparency_->setPyramidSource(opaquePyramid_.get());"}) &&
           inOrderOnce(prepareGlass, {"opaquePyramid_->setRequested(options_.debugOpaquePyramid||(store_&&store_->rasterTransportInstances()>0u));",
                                      "if(store_&&store_->pendingRasterTransportInstances()>0u)opaquePyramid_->prewarm(false);",
                                      "opaquePyramid_->prepareFrame(renderWidth,renderHeight,options_.debugOpaquePyramidCorrupt);"}) &&
           countOf(load, "if(opaquePyramid_&&transparentKernelsWanted(facts)&&facts.rasterTransportInstances+facts.pendingRasterTransportInstances>0u)opaquePyramid_->prewarm(true);") == 1 &&
           inOrderOnce(prepareOit, {"params.gi=transparency_->giLookup();", "params.pyramidLevels=opaquePyramid_?opaquePyramid_->levels():0u;",
                                    "transparency_->prepareFrame(facts,params);"}) &&
           bodyAfter(l.pyramid, "voidOpaquePyramid::prewarm(boolloading){") ==
               "if(level0_==pipe::INVALID_PIPELINE)level0_=pipelines_.request(kernelDesc(),loading);if(reduce_==pipe::INVALID_PIPELINE)reduce_=pipelines_.request(kernelDesc(),loading);if(!loading)return;pipelines_.waitReady(level0_);pipelines_.waitReady(reduce_);" &&
           bodyAfter(l.pyramid, "boolOpaquePyramid::pipelinesFinal()const{") ==
               "returnlevel0_!=pipe::INVALID_PIPELINE&&reduce_!=pipe::INVALID_PIPELINE&&pipelines_.isFinal(level0_)&&pipelines_.isFinal(reduce_);" &&
           prepareFrame.rfind(startOfFrame, 0) == 0;
}

} // namespace

TEST_CASE("F16 26 P1: material_shading.h holds exactly the two blocks of S1") {
    const std::string raw = repoText("shaders/material_shading.h");
    CHECK(materialShadingOk(raw));
    // Canaries (code under test): each damaged copy must fail.
    CHECK_FALSE(materialShadingOk(damage(raw, HAND_OVER_KEY, "(kTransparency & TRANSPARENCY_RASTER_TRANSPORT) != 0u"))); // edit-on-bit1
    CHECK_FALSE(materialShadingOk(damage(raw, HAND_OVER_KEY, "(kTransparency & TRANSPARENCY_FRAGMENT) != 0u")));        // bit 3 alone (F11)
    CHECK_FALSE(materialShadingOk(damage(raw, "* transWeight;\n#endif", "* transWeight * 1.0f;\n#endif")));
    CHECK_FALSE(materialShadingOk(damage(raw, "#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE // F16 ticket 26: the transmitted",
                                         "#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE_X // F16 ticket 26: the transmitted")));
}

TEST_CASE("F16 26 P2: every includer of transparency_shading.h defines the module first; the header refuses one that does not") {
    const SourceFiles files = shaderSources();
    CHECK(includersOk(files));
    // Canaries (code under test): a lit module without its define, the CSM module without its define, an extra includer, the header
    // without its #error line.
    const std::string defineLine = std::string(DEFINE_LINE) + "\n";
    for (const char* moduleName : {"transparency_lit.metal", "transparency_lit_csm.metal"}) {
        const std::string* raw = rawOf(files, moduleName);
        REQUIRE(raw != nullptr);
        CHECK_FALSE(includersOk(withRaw(files, moduleName, replaceOnce(*raw, defineLine, ""))));
    }
    SourceFiles extra = files;
    extra.emplace_back("x.metal", "#include \"transparency_shading.h\"\n");
    CHECK_FALSE(includersOk(extra));
    const std::string* header = rawOf(files, "transparency_shading.h");
    REQUIRE(header != nullptr);
    const std::string errorLine =
        "#error \"F16 ticket 26: a lit Transparency module defines PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE before including material_shading.h\"\n";
    CHECK_FALSE(includersOk(withRaw(files, "transparency_shading.h", replaceOnce(*header, errorLine, ""))));
}

TEST_CASE("F16 26 P3: every lit body inserts transparencyRowAt's row") {
    const SourceFiles files      = shaderSources();
    const std::string headerCode = codeOf("shaders/transparency_shading.h");
    CHECK(rowCallsOk(files, headerCode));
    // Canaries (code under test; replaceOnce replaces the first call): the RT module and the CSM module with a plain row.
    const std::string plain = "    const TransparencyRow row = transparencyRow(value);";
    for (const char* moduleName : {"transparency_lit_rt.metal", "transparency_lit_csm.metal"}) {
        const std::string* raw = rawOf(files, moduleName);
        REQUIRE(raw != nullptr);
        CHECK_FALSE(rowCallsOk(withRaw(files, moduleName, replaceOnce(*raw, rawCall(), plain)), headerCode));
    }
}

TEST_CASE("F16 26 P4: the raster row and the pyramid sample") {
    const std::string shading = codeOf("shaders/transparency_shading.h");
    const std::string pyramid = codeOf("shaders/raster_transport.h");
    CHECK(rasterRowOk(shading, pyramid));
    // Canaries (code under test): lod-zero, coverage-ignored and the F4 (i) guard removed.
    CHECK_FALSE(rasterRowOk(damage(shading, "rasterTransportThin(pyramid,pixel,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),", "rasterTransportThin(pyramid,pixel,0.0f,"), pyramid));
    CHECK_FALSE(rasterRowOk(damage(shading, "rasterTransportCoverage(value.alpha,materialFlags)", "1.0f"), pyramid));
    CHECK_FALSE(rasterRowOk(damage(shading, "levels!=0u?pyramid.read(pixel,0u).rgb:float3(0.0f)", "pyramid.read(pixel,0u).rgb"), pyramid));
}

TEST_CASE("F16 26 P5: the serving rule, the gate term, the read and the binding sit where the brief puts them") {
    HostCode h;
    h.lit    = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    h.passes = codeOf("src/platform/metal/transparency_passes.cpp");
    h.rules  = codeOf("src/renderer/transparency_pass_rules.h");
    h.raster = codeOf("src/platform/metal/transparency_passes_raster.cpp");
    h.header = codeOf("src/platform/metal/transparency_passes.h");
    h.cmake  = repoText("cmake/App.cmake");
    CHECK(hostOk(h));
    // Canaries (code under test): the litReadyFor line removed; the binding moved after the draw call.
    HostCode noTerm = h;
    noTerm.lit      = damage(h.lit, "if(!rasterTransportReadyFor(listBits))returnfalse;", "");
    CHECK_FALSE(hostOk(noTerm));
    HostCode late = h;
    late.passes   = damage(h.passes, "if(drawEncoded())bindRasterTransport(ctx);if(drawEncoded())encodeTransparentDraws(enc);",
                           "if(drawEncoded())encodeTransparentDraws(enc);if(drawEncoded())bindRasterTransport(ctx);");
    CHECK_FALSE(hostOk(late));
}

TEST_CASE("F16 26 P6: the lanes and the pyramid module") {
    LaneCode l;
    l.glass   = codeOf("src/app/engine_f16_glass.cpp");
    l.oit     = codeOf("src/app/engine_f16_oit.cpp");
    l.pyramid = codeOf("src/platform/metal/opaque_pyramid.cpp");
    CHECK(lanesOk(l));
    // Canaries (code under test): a held edit would block the frame; the parameter word loses its level count.
    LaneCode blocking = l;
    blocking.glass    = damage(l.glass, "opaquePyramid_->prewarm(false);", "opaquePyramid_->prewarm(true);");
    CHECK_FALSE(lanesOk(blocking));
    LaneCode noLevels = l;
    noLevels.oit      = damage(l.oit, "params.pyramidLevels=opaquePyramid_?opaquePyramid_->levels():0u;", "");
    CHECK_FALSE(lanesOk(noLevels));
}

// ===== F16 ticket 26c: the two defects of 26's correctness review ====================================================================
// D1: a routed MASK or OPAQUE transmissive material reaches the Transparency pass (transmission_route.h), so every lit body cuts a fragment
// out through transparencyCutOut (shaders/transparency_shading.h): 14a's a == 0 rule on a pipeline whose constant 28 lacks
// TRANSPARENCY_RASTER_TRANSPORT, the glTF alpha mode (rasterTransportDiscard) on one that carries it; transparencyRowAt's row of a fragment
// without a transmitted weight takes the alpha mode's coverage (residue R10).  D2: a signed raster row is clamped at both ends before every
// half conversion (oitHalfRange, and the resolve's oitResolveHalfRange).  Expected values and texts are typed from brief 26c.
namespace {

const char* const CUT_NEEDLE =
    "if(transparencyCutOut(value.alpha,materials[in.materialIndex].alphaCutoff,materials[in.materialIndex].flags))discard_fragment();";
const char* const CUT_RAW = "    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, "
                            "materials[in.materialIndex].flags)) discard_fragment();";
const char* const OLD_CUT_NEEDLE = "if(saturate(value.alpha)==0.0f)discard_fragment();";
const char* const OLD_CUT_RAW =
    "    if (saturate(value.alpha) == 0.0f) discard_fragment(); // as the unlit fragment's a == 0: no coverage, no row";
const char* const SHADE_END      = "float3(p.environment[0],p.environment[1],p.environment[2]),p.sunAngularRadius);";
const char* const ROW_START      = "constTransparencyRowrow=transparencyRowAt(";
const char* const LIT_HEAD       = "fragmentOitOuttransparency_lit";
const char* const CUT_HEAD       = "static__attribute__((unused))booltransparencyCutOut(floatalpha,floatalphaCutoff,uintmaterialFlags){";
const char* const CUT_KEY        = "if((kTransparency&TRANSPARENCY_RASTER_TRANSPORT)==0u)returnsaturate(alpha)==0.0f;";
const char* const CUT_BODY       = "if((kTransparency&TRANSPARENCY_RASTER_TRANSPORT)==0u)returnsaturate(alpha)==0.0f;"
                                   "returnrasterTransportDiscard(alpha,alphaCutoff,materialFlags);";
const char* const DISCARD_HEAD = "PHOSPHOR_RAS_FNboolrasterTransportDiscard(floatalpha,floatalphaCutoff,u32materialFlags){";
const char* const DISCARD_BODY =
    "return(materialFlags&MATERIAL_FLAG_BLEND)!=0u?PHOSPHOR_RAS_CLAMP(alpha,0.0f,1.0f)==0.0f:alpha<alphaCutoff;";
const char* const HALF_RANGE_BODY = "PHOSPHOR_FP_STRICTreturnx<65504.0f?(x>-65504.0f?x:-65504.0f):65504.0f;";
const char* const RESOLVE_HEAD = "fragmenthalf4transparency_resolve_fs(OitBlendingArrayib[[imageblock_data]],"
                                 "constantGPUTransparencyParams&p[[buffer(17)]],deviceatomic_uint*counters[[buffer(16)]]){";
const char* const RESOLVE_RETURN =
    "returnhalf4(half(oitResolveHalfRange(a.r)),half(oitResolveHalfRange(a.g)),half(oitResolveHalfRange(a.b)),half(a.t));";
const char* const ROW_KEY      = "if((kTransparency&TRANSPARENCY_RASTER_TRANSPORT)==0u)";
const char* const ROW_COVERAGE = "constfloata=rasterTransportCoverage(value.alpha,materialFlags);";
const char* const ROW_NO_WEIGHT =
    "if(!lobeHas(value.lobes.features,MATERIAL_FEATURE_TRANSMISSION)||all(value.transmittedWeight==float3(0.0f))){";
const char* const ROW_COVERED   = "ShadingResultcovered=value;covered.alpha=a;";
const char* const ROW_FALLBACK  = "returntransparencyRow(covered);";
const char* const ROW_RASTER_A  = "RasterTransportRgb{bg0.r,bg0.g,bg0.b},a);";
const char* const ROW_UNCOVERED = "returntransparencyRow(value);";

// `text` with its LAST occurrence of `from` replaced by `to`; the scan REQUIREs one.
std::string replaceLast(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.rfind(from);
    REQUIRE(at != std::string::npos);
    return text.substr(0, at) + to + text.substr(at + from.size());
}

// C2: every lit body cuts out with transparencyCutOut after its shadeSurface call and before its row (in order, not adjacent: ticket 17
// inserts its fog block between the two), 14a's a == 0 line is gone from every lit module, the keyed helper is the shared header's text
// and the alpha-mode rule is the shared arithmetic's text.
bool cutOutsOk(const SourceFiles& files, const std::string& shadingCode, const std::string& mathCode) {
    size_t entries = 0;
    for (const std::pair<std::string, std::string>& file : files) {
        if (!includesTransparencyShading(file.second)) continue;
        const std::string code  = noWs(stripNonCode(file.second));
        const size_t      heads = countOf(code, LIT_HEAD);
        if (heads == 0 || countOf(code, CUT_NEEDLE) != heads || countOf(code, OLD_CUT_NEEDLE) != 0) return false;
        size_t head = code.find(LIT_HEAD);
        for (size_t i = 0; i < heads; ++i) {
            const size_t next  = code.find(LIT_HEAD, head + 1);
            const size_t shade = code.find(SHADE_END, head);
            const size_t cut   = code.find(CUT_NEEDLE, head);
            const size_t row   = code.find(ROW_START, head);
            if (shade == std::string::npos || cut == std::string::npos || row == std::string::npos) return false;
            if (!(shade < cut && cut < row && row < next)) return false;
            head = next;
        }
        entries += heads;
    }
    return entries >= 6 && countOf(shadingCode, CUT_HEAD) == 1 && bodyAfter(shadingCode, CUT_HEAD) == CUT_BODY &&
           bodyAfter(mathCode, DISCARD_HEAD) == DISCARD_BODY;
}

// C2 (raw text): the code-form scans drop preprocessor lines, so a helper under an inserted `#ifdef __METAL_VERSION__` would still match;
// no preprocessor line lies inside the shared arithmetic's namespace.
bool namespaceDirectivesOk(const std::string& raw) {
    std::istringstream in(raw);
    std::string        line;
    bool               inside = false;
    bool               opened = false;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (t == "namespace phosphor {") {
            inside = true;
            opened = true;
        } else if (t == "} // namespace phosphor") {
            inside = false;
        } else if (inside && !t.empty() && t[0] == '#') {
            return false;
        }
    }
    return opened && !inside;
}

// C3: oitHalfRange (every row write) and the resolve's oitResolveHalfRange clamp both ends with the same selects, and the resolve
// converts its three colour sums through it.
bool halfRangesOk(const std::string& rowsCode, const std::string& compositeCode, const std::string& resolveCode) {
    return bodyAfter(rowsCode, "PHOSPHOR_OIT_ROWS_FNfloatoitHalfRange(floatx){") == HALF_RANGE_BODY &&
           bodyAfter(compositeCode, "PHOSPHOR_OIT_FNfloatoitResolveHalfRange(floatx){") == HALF_RANGE_BODY &&
           countOf(bodyAfter(resolveCode, RESOLVE_HEAD), RESOLVE_RETURN) == 1 && countOf(resolveCode, "returnhalf4(half(a.r),") == 0;
}

// C5: transparencyRowAt (26's ROW_AT_HEAD): the key alone returns 14a's row (the only transparencyRow(value) of the body, before the
// coverage); on a raster-transport pipeline a fragment without a transmitted weight takes transparencyRow at the alpha mode's coverage
// `a`, the same `a` as the raster row (residue R10).  Needles, not the whole body: ticket 17 adds its fog inside the same branches.
bool fallbackCoverageOk(const std::string& shadingCode) {
    const std::string body = bodyAfter(shadingCode, ROW_AT_HEAD);
    return inOrderOnce(body, {ROW_KEY, ROW_UNCOVERED, ROW_COVERAGE, ROW_NO_WEIGHT, ROW_COVERED, ROW_FALLBACK, ROW_RASTER_A});
}

} // namespace

TEST_CASE("F16 26c C1: rasterTransportDiscard cuts a fragment out by its glTF alpha mode") {
    // Blended: 14a's rule (no coverage, no row at alpha <= 0), the cutoff ignored.
    CHECK(rasterTransportDiscard(0.0f, 0.0f, MATERIAL_FLAG_BLEND));
    CHECK(rasterTransportDiscard(-0.25f, 0.0f, MATERIAL_FLAG_BLEND));
    CHECK_FALSE(rasterTransportDiscard(0.25f, 0.5f, MATERIAL_FLAG_BLEND));
    CHECK_FALSE(rasterTransportDiscard(1.5f, 0.0f, MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS));
    // MASK (cutoff > 0): cut out below the cutoff, kept at and above it (glTF: alpha >= cutoff is opaque).
    CHECK(rasterTransportDiscard(0.25f, 0.5f, 0u));
    CHECK(rasterTransportDiscard(0.0f, 0.5f, MATERIAL_FLAG_DOUBLE_SIDED));
    CHECK_FALSE(rasterTransportDiscard(0.5f, 0.5f, 0u));
    CHECK_FALSE(rasterTransportDiscard(0.75f, 0.5f, MATERIAL_FLAG_SCENE_THICKNESS));
    // OPAQUE (cutoff 0): never cut out by its alpha, alpha 0 included.
    CHECK_FALSE(rasterTransportDiscard(0.0f, 0.0f, 0u));
    CHECK_FALSE(rasterTransportDiscard(0.25f, 0.0f, MATERIAL_FLAG_SCENE_THICKNESS));
    // Blended identity: for every alpha and cutoff the decision is 14a's saturate(alpha) == 0, i.e. alpha <= 0.
    const std::vector<float> alphas = {-1.0f, -0.0f, 0.0f, 0x1p-24f, 0.5f, 1.0f, 2.0f};
    for (const float alpha : alphas) {
        CHECK(rasterTransportDiscard(alpha, 0.0f, MATERIAL_FLAG_BLEND) == (alpha <= 0.0f));
        CHECK(rasterTransportDiscard(alpha, 0.5f, MATERIAL_FLAG_BLEND) == (alpha <= 0.0f));
    }
    // Controls (code under test): the flag alone decides OPAQUE alpha 0 (14a's rule cut it out) and MASK alpha 0.25 (14a's rule kept it).
    CHECK(rasterTransportDiscard(0.0f, 0.0f, MATERIAL_FLAG_BLEND) != rasterTransportDiscard(0.0f, 0.0f, 0u));
    CHECK(rasterTransportDiscard(0.25f, 0.5f, MATERIAL_FLAG_BLEND) != rasterTransportDiscard(0.25f, 0.5f, 0u));
}

TEST_CASE("F16 26c C2: every lit body cuts out with the keyed transparencyCutOut between shadeSurface and its row") {
    const SourceFiles files       = shaderSources();
    const std::string shadingCode = codeOf("shaders/transparency_shading.h");
    const std::string mathRaw     = repoText("src/renderer/raster_transport_math.h");
    const std::string mathCode    = codeOf("src/renderer/raster_transport_math.h");
    CHECK(cutOutsOk(files, shadingCode, mathCode));
    CHECK(namespaceDirectivesOk(mathRaw));
    // Canaries (code under test): the RT module's second body back on 14a's line; the lit module's cut-out moved after its row; the CSM
    // module keeping 14a's line beside the cut-out; the helper without its key (bit-0 pipelines would leave 14a's code); the alpha-mode
    // rule without its MASK / OPAQUE branch; the rule under a preprocessor guard.
    const std::string* rt  = rawOf(files, "transparency_lit_rt.metal");
    const std::string* lit = rawOf(files, "transparency_lit.metal");
    const std::string* csm = rawOf(files, "transparency_lit_csm.metal");
    REQUIRE(rt != nullptr);
    REQUIRE(lit != nullptr);
    REQUIRE(csm != nullptr);
    CHECK_FALSE(cutOutsOk(withRaw(files, "transparency_lit_rt.metal", replaceLast(*rt, CUT_RAW, OLD_CUT_RAW)), shadingCode, mathCode));
    const std::string moved = damage(damage(*lit, std::string(CUT_RAW) + "\n", ""), "    float skew = in.position.x;",
                                     std::string(CUT_RAW) + "\n    float skew = in.position.x;");
    CHECK_FALSE(cutOutsOk(withRaw(files, "transparency_lit.metal", moved), shadingCode, mathCode));
    REQUIRE(countOf(*csm, CUT_RAW) == 2);
    const std::string both = std::string(CUT_RAW) + "\n" + OLD_CUT_RAW;
    CHECK_FALSE(cutOutsOk(withRaw(files, "transparency_lit_csm.metal", replaceOnce(*csm, CUT_RAW, both)), shadingCode, mathCode));
    CHECK_FALSE(cutOutsOk(files, damage(shadingCode, CUT_KEY, ""), mathCode));
    CHECK_FALSE(cutOutsOk(files, shadingCode, damage(mathCode, ":alpha<alphaCutoff;", ":false;")));
    CHECK_FALSE(namespaceDirectivesOk(damage(mathRaw, "PHOSPHOR_RAS_FN bool rasterTransportDiscard(",
                                             "#ifdef __METAL_VERSION__\nPHOSPHOR_RAS_FN bool rasterTransportDiscard(")));
}

TEST_CASE("F16 26c C3: the row writes and the resolve clamp a signed channel at both ends of the half range") {
    const std::string rows      = codeOf("src/renderer/oit_rows.h");
    const std::string composite = codeOf("src/renderer/oit_composite_math.h");
    const std::string resolve   = codeOf("shaders/transparency.metal");
    CHECK(halfRangesOk(rows, composite, resolve));
    // Canaries (code under test): oitHalfRange back to the upper clamp alone; the resolve converting the raw sums; the resolve's clamp
    // without its lower bound.
    CHECK_FALSE(halfRangesOk(damage(rows, "(x>-65504.0f?x:-65504.0f)", "x"), composite, resolve));
    CHECK_FALSE(halfRangesOk(rows, composite, damage(resolve, RESOLVE_RETURN, "returnhalf4(half(a.r),half(a.g),half(a.b),half(a.t));")));
    CHECK_FALSE(halfRangesOk(rows, damage(composite, "(x>-65504.0f?x:-65504.0f)", "x"), resolve));
}

TEST_CASE("F16 26c C5: transparencyRowAt's row without a transmitted weight keeps the alpha mode's coverage (residue R10)") {
    const std::string shading = codeOf("shaders/transparency_shading.h");
    CHECK(fallbackCoverageOk(shading));
    // Canaries (code under test): the fallback back on 14a's saturate(alpha) coverage (covered.alpha not set; the row of `value`); the
    // raster row not taking the same `a`; the key's own return removed (each anchor survives ticket 17's fog statements).
    CHECK_FALSE(fallbackCoverageOk(damage(shading, ROW_COVERED, "ShadingResultcovered=value;")));
    CHECK_FALSE(fallbackCoverageOk(damage(shading, ROW_FALLBACK, ROW_UNCOVERED)));
    CHECK_FALSE(fallbackCoverageOk(damage(shading, ROW_RASTER_A, "RasterTransportRgb{bg0.r,bg0.g,bg0.b},1.0f);")));
    CHECK_FALSE(fallbackCoverageOk(damage(shading, ROW_UNCOVERED, "")));
}
