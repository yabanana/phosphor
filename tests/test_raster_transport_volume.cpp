// F16 ticket 27: raster transport through volumes, engine side -- the exit point of a thick fragment and the volume boundary.
// M1-M5 the arithmetic of src/renderer/raster_transport_math.h (refraction, the direction of decision 07, the exit point, the clip to
// uv map, the volume-boundary predicate), P1-P3 the source scans of shaders/raster_transport.h, shaders/transparency_shading.h and the
// four lit Transparency modules (every body ORs the volume boundary into its facing discard and hands the exit inputs to its row).
// Every expected value is typed from ticket 25, decision 07 or brief 27 (.scratch/f16/briefs/27.md); none is produced by the code
// under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_types.h"
#include "renderer/raster_transport_math.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_lit_rt.cpp) ---------------------------------------------------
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

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- the includers of shaders/transparency_shading.h ------------------------------------------------------------------------------
using CodeList = std::vector<std::pair<std::string, std::string>>;

// (file name, raw text) of every shaders/*.metal file that includes shaders/transparency_shading.h, sorted by name.
CodeList litIncluders() {
    CodeList files;
    const std::filesystem::path root = std::filesystem::path(PHOSPHOR_SOURCE_DIR "/shaders");
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".metal") continue;
        std::string text = readFile(entry.path());
        if (text.find("#include \"transparency_shading.h\"") == std::string::npos) continue;
        files.emplace_back(entry.path().filename().string(), std::move(text));
    }
    std::sort(files.begin(), files.end());
    return files;
}

// E4 a: the facing discard of a lit body ORs the volume boundary (whitespace-free code); 14a's single-sided form must be gone.
constexpr const char* FACING_27 =
    "if(((materials[in.materialIndex].flags&MATERIAL_FLAG_DOUBLE_SIDED)==0u||transparencyVolumeBoundary(materials[in.materialIndex].flags))&&!front)discard_fragment();";
constexpr const char* FACING_14A = "if((materials[in.materialIndex].flags&MATERIAL_FLAG_DOUBLE_SIDED)==0u&&!front)discard_fragment();";
constexpr const char* FACING_14A_HEAD = "if((materials[in.materialIndex].flags&MATERIAL_FLAG_DOUBLE_SIDED)==0u&&!front)";
// E4 b: the row call carries the exit inputs as its last two arguments.
constexpr const char* CALL_SUFFIX = ",in.worldPos,rasterTransportView(frame));";
constexpr const char* CALL_PREFIX = "constTransparencyRowrow=transparencyRowAt(value,pyramid,";
constexpr const char* FRAGMENT_ENTRY = "fragmentOitOuttransparency_lit";

// Each (name, code) pair: as many facing statements, call suffixes and call prefixes as fragment entries, no 14a facing form; at least
// six fragment entries over the list.
bool bodiesOk(const CodeList& codes) {
    size_t entries = 0;
    for (const auto& file : codes) {
        const std::string& code = file.second;
        const size_t fragments  = countOf(code, FRAGMENT_ENTRY);
        entries += fragments;
        if (countOf(code, FACING_27) != fragments) return false;
        if (countOf(code, CALL_SUFFIX) != fragments) return false;
        if (countOf(code, CALL_PREFIX) != fragments) return false;
        if (countOf(code, FACING_14A_HEAD) != 0u) return false;
    }
    return entries >= 6u;
}
} // namespace

// ===== M: the arithmetic ==========================================================================================================

TEST_CASE("F16 27 M1: rasterTransportRefract equals the closed form at 0 and 30 degrees (ior 1.33, 1.5) and is zero on total internal reflection") {
    const RasterTransportVec n{0.0f, 0.0f, 1.0f};
    const float tol = 1e-6f;
    const auto incident = [](float a) { return RasterTransportVec{-std::sin(a), 0.0f, -std::cos(a)}; };

    const RasterTransportVec normal133 = rasterTransportRefract(incident(0.0f), n, 1.0f / 1.33f);
    CHECK(std::fabs(normal133.x - 0.0f) <= tol);
    CHECK(std::fabs(normal133.y - 0.0f) <= tol);
    CHECK(std::fabs(normal133.z - (-1.0f)) <= tol);
    const RasterTransportVec normal15 = rasterTransportRefract(incident(0.0f), n, 1.0f / 1.5f);
    CHECK(std::fabs(normal15.x - 0.0f) <= tol);
    CHECK(std::fabs(normal15.y - 0.0f) <= tol);
    CHECK(std::fabs(normal15.z - (-1.0f)) <= tol);

    const float thirty = 0.5235988f;
    const RasterTransportVec slanted15 = rasterTransportRefract(incident(thirty), n, 1.0f / 1.5f);
    CHECK(std::fabs(slanted15.x - (-0.3333333f)) <= tol);
    CHECK(std::fabs(slanted15.y - 0.0f) <= tol);
    CHECK(std::fabs(slanted15.z - (-0.9428090f)) <= tol);
    const RasterTransportVec slanted133 = rasterTransportRefract(incident(thirty), n, 1.0f / 1.33f);
    CHECK(std::fabs(slanted133.x - (-0.3759398f)) <= tol);
    CHECK(std::fabs(slanted133.y - 0.0f) <= tol);
    CHECK(std::fabs(slanted133.z - (-0.9266441f)) <= tol);

    // Control: 60 degrees with eta 1.5 has k = 1 - 2.25 (1 - 0.25) = -0.6875, the zero vector.
    const RasterTransportVec reflected = rasterTransportRefract(incident(1.0471976f), n, 1.5f);
    CHECK(reflected.x == 0.0f);
    CHECK(reflected.y == 0.0f);
    CHECK(reflected.z == 0.0f);
}

TEST_CASE("F16 27 M2: rasterTransportDirection refracts -V with 1 / max(ior, 1)") {
    const RasterTransportVec n{0.0f, 0.0f, 1.0f};
    const float tol = 1e-6f;
    const float a   = 0.5235988f;
    const RasterTransportVec v{std::sin(a), 0.0f, std::cos(a)};

    const RasterTransportVec d15 = rasterTransportDirection(v, n, 1.5f);
    CHECK(std::fabs(d15.x - (-0.3333333f)) <= tol);
    CHECK(std::fabs(d15.y - 0.0f) <= tol);
    CHECK(std::fabs(d15.z - (-0.9428090f)) <= tol);

    // ior below 1 and ior 1 are eta 1: the incident direction -V.
    const RasterTransportVec d08 = rasterTransportDirection(v, n, 0.8f);
    CHECK(std::fabs(d08.x - (-0.5f)) <= tol);
    CHECK(std::fabs(d08.y - 0.0f) <= tol);
    CHECK(std::fabs(d08.z - (-0.8660254f)) <= tol);
    const RasterTransportVec d10 = rasterTransportDirection(v, n, 1.0f);
    CHECK(std::fabs(d10.x - (-0.5f)) <= tol);
    CHECK(std::fabs(d10.y - 0.0f) <= tol);
    CHECK(std::fabs(d10.z - (-0.8660254f)) <= tol);
    // The -V fallback (27's R9; the 27 merge review's finding 3): a NaN normal makes the refracted vector NaN, whose squared length is not
    // greater than 0, so the incident direction -V comes back (std::nanf: the C++ build has no fast maths).
    const RasterTransportVec dNan = rasterTransportDirection(v, RasterTransportVec{std::nanf(""), 0.0f, 1.0f}, 1.5f);
    CHECK(std::fabs(dNan.x - (-0.5f)) <= tol);
    CHECK(std::fabs(dNan.y - 0.0f) <= tol);
    CHECK(std::fabs(dNan.z - (-0.8660254f)) <= tol);

    // Control: the ior matters (-0.3759 for 1.33 against -0.3333 for 1.5).
    const RasterTransportVec d133 = rasterTransportDirection(v, n, 1.33f);
    CHECK(std::fabs(d133.x - d15.x) > 0.04f);
}

TEST_CASE("F16 27 M3: rasterTransportExit walks the normalised direction by the thickness") {
    const RasterTransportVec p{0.0f, 1.0f, 0.0f};
    const RasterTransportVec n{0.0f, 0.0f, 1.0f};
    const float tol = 1e-6f;
    const float a   = 0.5235988f;
    const RasterTransportVec v{std::sin(a), 0.0f, std::cos(a)};

    const RasterTransportVec d15 = rasterTransportDirection(v, n, 1.5f);
    const RasterTransportVec e15 = rasterTransportExit(p, d15, 0.2f);
    CHECK(std::fabs(e15.x - (-0.0666667f)) <= tol);
    CHECK(std::fabs(e15.y - 1.0f) <= tol);
    CHECK(std::fabs(e15.z - (-0.1885618f)) <= tol);

    const RasterTransportVec d133 = rasterTransportDirection(v, n, 1.33f);
    const RasterTransportVec e133 = rasterTransportExit(p, d133, 0.1f);
    CHECK(std::fabs(e133.x - (-0.0375940f)) <= tol);
    CHECK(std::fabs(e133.y - 1.0f) <= tol);
    CHECK(std::fabs(e133.z - (-0.0926644f)) <= tol);

    // A non-unit direction is normalised: {0, 0, -2} with thickness 0.1 steps by 0.1 exactly.
    const RasterTransportVec longer = rasterTransportExit(p, RasterTransportVec{0.0f, 0.0f, -2.0f}, 0.1f);
    CHECK(longer.x == 0.0f);
    CHECK(longer.y == 1.0f);
    CHECK(longer.z == -0.1f);

    // Thickness 0 and the zero direction stay at the position.
    const RasterTransportVec flat = rasterTransportExit(p, d15, 0.0f);
    CHECK(flat.x == 0.0f);
    CHECK(flat.y == 1.0f);
    CHECK(flat.z == 0.0f);
    const RasterTransportVec still = rasterTransportExit(p, RasterTransportVec{0.0f, 0.0f, 0.0f}, 0.2f);
    CHECK(still.x == 0.0f);
    CHECK(still.y == 1.0f);
    CHECK(still.z == 0.0f);

    // Control: the thickness scales the step (0.4 against 0.2 moves z by 0.1886 more).
    const RasterTransportVec e15Thick = rasterTransportExit(p, d15, 0.4f);
    CHECK(std::fabs(e15Thick.z - e15.z) > 0.18f);
}

TEST_CASE("F16 27 M4: rasterTransportClipUv maps clip coordinates to the region (v down)") {
    const RasterTransportUv centre = rasterTransportClipUv(0.0f, 0.0f, 1.0f);
    CHECK(centre.u == 0.5f);
    CHECK(centre.v == 0.5f);
    const RasterTransportUv topRight = rasterTransportClipUv(1.0f, 1.0f, 1.0f);
    CHECK(topRight.u == 1.0f);
    CHECK(topRight.v == 0.0f);
    const RasterTransportUv bottomLeft = rasterTransportClipUv(-1.0f, -1.0f, 2.0f);
    CHECK(bottomLeft.u == 0.25f);
    CHECK(bottomLeft.v == 0.75f);
    const RasterTransportUv deep = rasterTransportClipUv(0.5f, -0.25f, 4.0f);
    CHECK(deep.u == 0.5625f);
    CHECK(deep.v == 0.53125f);

    // Control: the y flip -- clip y = +0.5 lies in the upper half of the image: v 0.25 (a mapping without the flip gives 0.75).
    const RasterTransportUv flip = rasterTransportClipUv(0.0f, 0.5f, 1.0f);
    CHECK(flip.v == 0.25f);
}

TEST_CASE("F16 27 M5: rasterTransportVolumeBoundary needs TRANSMISSION and VOLUME in the feature bits") {
    const u32 both = (MATERIAL_FEATURE_TRANSMISSION | MATERIAL_FEATURE_VOLUME) << MATERIAL_FEATURE_SHIFT;
    CHECK(rasterTransportVolumeBoundary(both));
    CHECK(rasterTransportVolumeBoundary(both | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_BLEND));
    CHECK_FALSE(rasterTransportVolumeBoundary(MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT));
    CHECK_FALSE(rasterTransportVolumeBoundary(MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT));
    CHECK_FALSE(rasterTransportVolumeBoundary(0u));
    CHECK_FALSE(rasterTransportVolumeBoundary(MATERIAL_FLAG_DOUBLE_SIDED));

    // Control (the shift matters): the unshifted feature bits (= 96) are flag bits, not features.
    CHECK_FALSE(rasterTransportVolumeBoundary(MATERIAL_FEATURE_TRANSMISSION | MATERIAL_FEATURE_VOLUME));
}

// ===== P: the source scans ========================================================================================================

TEST_CASE("F16 27 P1: raster_transport.h holds the view, the exit uv and the volume sample") {
    const std::string code = codeOf("shaders/raster_transport.h");

    struct Function {
        const char* head;
        const char* body;
    };
    const std::array<Function, 4> functions = {{
        {"static__attribute__((unused))RasterTransportViewrasterTransportView(constantFrameConstants&frame){",
         "constantfloat*m=frame.viewProjection;returnRasterTransportView{float4x4(float4(m[0],m[1],m[2],m[3]),float4(m[4],m[5],m[6],m[7]),float4(m[8],m[9],m[10],m[11]),float4(m[12],m[13],m[14],m[15])),float3(frame.cameraPosition[0],frame.cameraPosition[1],frame.cameraPosition[2])};"},
        {"static__attribute__((unused))RasterTransportVecrasterTransportVecOf(float3v){", "returnRasterTransportVec{v.x,v.y,v.z};"},
        {"static__attribute__((unused))float2rasterTransportExitUv(float3P,float3N,float3V,floatior,floatthickness,float4x4viewProjection,threadfloat&clipW){",
         "constRasterTransportVecd=rasterTransportDirection(rasterTransportVecOf(V),rasterTransportVecOf(N),ior);constRasterTransportVece=rasterTransportExit(rasterTransportVecOf(P),d,thickness);constfloat4clip=viewProjection*float4(e.x,e.y,e.z,1.0f);clipW=clip.w;constRasterTransportUvuv=rasterTransportClipUv(clip.x,clip.y,clip.w);returnfloat2(uv.u,uv.v);"},
        {"static__attribute__((unused))float3rasterTransportVolume(texture2d<float>pyramid,texture2d<float>opaqueDepth,float3worldPos,float3normal,floatior,floatthickness,floatlod,RasterTransportViewview,uint2pixel,uintwidth,uintheight,floatfragmentDepth,float3fallback){",
         "floatclipW=0.0f;constfloat2uv=rasterTransportExitUv(worldPos,normal,normalize(view.eye-worldPos),ior,thickness,view.viewProjection,clipW);if(rasterTransportOnScreen(uv.x,uv.y,clipW)){constRasterTransportTexeltexel=rasterTransportTexel(uv.x,uv.y,width,height);if(rasterTransportInFront(opaqueDepth.read(uint2(texel.x,texel.y),0u).x,fragmentDepth))returnrasterTransportThin(pyramid,pixel,lod,width,height);}constfloatw=rasterTransportEdgeWeight(uv.x,uv.y,clipW);if(!(w>0.0f))returnfallback;constfloat3sampled=pyramid.sample(kRasterTransportSampler,clamp(uv,0.0f,1.0f),level(lod)).rgb;returnw>=1.0f?sampled:w*sampled+(1.0f-w)*fallback;"},
    }};

    const auto viewOk = [&functions](const std::string& c) {
        if (countOf(c, "structRasterTransportView{float4x4viewProjection;float3eye;};") != 1u) return false;
        for (const Function& fn : functions) {
            if (bodyAfter(c, fn.head) != fn.body) return false;
        }
        if (countIdent(c, "loadMatrix") != 0u) return false;
        return countOf(c, "constexprsamplerkRasterTransportSampler(filter::linear,mip_filter::linear,address::clamp_to_edge);") == 1u;
    };
    CHECK(viewOk(code));

    // Canaries: the off-screen / behind-camera return removed (27b R7: an undefined uv would reach the sampler), the view vector reversed.
    CHECK_FALSE(viewOk(damage(code, "if(!(w>0.0f))returnfallback;constfloat3sampled=", "constfloat3sampled=")));
    CHECK_FALSE(viewOk(damage(code, "normalize(view.eye-worldPos)", "normalize(worldPos-view.eye)")));
}

TEST_CASE("F16 27 P2: transparencyRowAt samples the exit point for a thick volume fragment and keeps 26's thin arm") {
    const std::string code = codeOf("shaders/transparency_shading.h");

    const char* const rowHeadA = "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,";
    const char* const rowHeadB = ",float3worldPos,RasterTransportViewview){";
    const char* const thick    = "constboolthick=lobeHas(value.lobes.features,MATERIAL_FEATURE_VOLUME)&&value.lobes.volumeThickness>0.0f;";
    const char* const armVolume =
        "thick?rasterTransportVolume(pyramid,opaqueDepth,worldPos,value.normal,value.lobes.ior,value.lobes.volumeThickness,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),view,pixel,width,height,fragmentDepth,transparencyFallbackRadiance(worldPos,value.normal,value.lobes.ior,view,fallback)):";
    const char* const armThin = "rasterTransportThin(pyramid,pixel,rasterTransportLod(value.roughness,value.lobes.ior,width,levels),width,height)";
    const std::string arm     = std::string(armVolume) + armThin;
    const char* const boundaryHead = "static__attribute__((unused))booltransparencyVolumeBoundary(uintmaterialFlags){";
    const char* const boundaryBody = "return(kTransparency&TRANSPARENCY_RASTER_TRANSPORT)!=0u&&rasterTransportVolumeBoundary(materialFlags);";

    const auto shadingOk = [&](const std::string& c) {
        if (!inOrderOnce(c, {rowHeadA, rowHeadB})) return false;
        const std::string body = bodyAfter(c, rowHeadB);
        if (!inOrderOnce(body, {thick, arm})) return false;
        if (countOf(body, "?bg0:") != 0u) return false;
        return bodyAfter(c, boundaryHead) == boundaryBody;
    };
    CHECK(shadingOk(code));

    // Canaries: 26's interim bg0 arm back, the bits-9 identity (the constant 28 test) lost.
    CHECK_FALSE(shadingOk(damage(code, armVolume, "lobeHas(value.lobes.features,MATERIAL_FEATURE_VOLUME)?bg0:")));
    CHECK_FALSE(shadingOk(damage(code, "(kTransparency&TRANSPARENCY_RASTER_TRANSPORT)!=0u&&rasterTransportVolumeBoundary",
                                 "rasterTransportVolumeBoundary")));
}

TEST_CASE("F16 27 P3: every lit body ORs the volume boundary into its facing discard and passes the exit inputs to its row") {
    const CodeList includers = litIncluders();
    REQUIRE(includers.size() >= 4u);
    for (const char* name : {"transparency_lit.metal", "transparency_lit_vc.metal", "transparency_lit_rt.metal", "transparency_lit_csm.metal"}) {
        const bool found = std::any_of(includers.begin(), includers.end(), [name](const auto& file) { return file.first == name; });
        CHECK(found);
    }

    CodeList codes;
    codes.reserve(includers.size());
    for (const auto& file : includers) codes.emplace_back(file.first, noWs(stripNonCode(file.second)));
    CHECK(bodiesOk(codes));

    // Canaries (replaceOnce: the RT and CSM modules hold each needle twice, damage would refuse): one RT facing statement back to 14a's
    // form; one CSM call without the exit inputs.
    CodeList rtDamaged = codes;
    for (auto& file : rtDamaged) {
        if (file.first == "transparency_lit_rt.metal") file.second = replaceOnce(file.second, FACING_27, FACING_14A);
    }
    CHECK_FALSE(bodiesOk(rtDamaged));

    CodeList csmDamaged = codes;
    for (auto& file : csmDamaged) {
        if (file.first == "transparency_lit_csm.metal") file.second = replaceOnce(file.second, CALL_SUFFIX, ");");
    }
    CHECK_FALSE(bodiesOk(csmDamaged));
}
