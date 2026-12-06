// F16 ticket 15b: the CSM pair of the lit Transparency fragment (the hard comparison of each transparent fragment with the CSM cascade
// depth maps, --shadows csm without RT).  R1-R3 the portable pieces (the CSM descriptors, the CSM bit of the parameter word, the cascade
// reads of the "Transparency" pass), P1-P5 the source scans of the shader module, the lookup header against the live opaque kernel, the
// host code (transparency_passes{,_lit,_csm}.cpp, the module header, pipeline_cache.cpp) and the lane.  Every expected value is typed
// from the ticket, decisions 06 / 12, brief 15a's interface or this brief (.scratch/f16/briefs/15b.md); none is produced by the code
// under test.  No GPU.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_types.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_draw.cpp) -------------------------------------------------------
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

} // namespace

TEST_CASE("F16 15b R1: the CSM pair's descriptors are the lit pair's with the CSM fragment") {
    const pipe::PipelineDesc m = transparencyLitCsmMeshDesc(0u);
    CHECK(m.kind == pipe::PipelineKind::Mesh);
    CHECK(m.label == "Transparency lit csm");
    CHECK(m.functions[0] == "transparency_object");
    CHECK(m.functions[1] == "transparency_mesh");
    CHECK(m.functions[2] == "transparency_lit_csm_fs");
    CHECK(m.linkedFunctions.empty());
    CHECK(m.mesh == pipe::MeshPipelineLimits{32, 128, 384, 32});
    CHECK(m.colorCount == 1u);
    CHECK(m.color[0].format == rg::Format::RGBA16Float);
    CHECK(m.imageblockSampleLength == 56u);
    CHECK_FALSE(m.indirectCommandBuffers);
    REQUIRE(m.constantCount == 1u);
    CHECK(m.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(m.allowsFlexibleFallback(true));
    const pipe::PipelineDesc x = transparencyLitCsmIndexedDesc(0u);
    CHECK(x.kind == pipe::PipelineKind::Render);
    CHECK(x.label == "Transparency lit csm indexed");
    CHECK(x.functions[0] == "transparency_vs");
    CHECK(x.functions[1] == "transparency_lit_csm_fs");
    CHECK(x.functions[2].empty());
    CHECK(x.linkedFunctions.empty());
    CHECK(x.indirectCommandBuffers);
    CHECK(x.imageblockSampleLength == 56u);
    REQUIRE(x.constantCount == 1u);
    CHECK(x.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(x.allowsFlexibleFallback(true));
    // A feature union and ticket 24's routed bits: constant 28 = 7 | 8 = 15, constant 22 = the lobe union (14a's L1 / L2 values).
    const pipe::PipelineDesc f = transparencyLitCsmMeshDesc(MATERIAL_FEATURE_SPECULAR_IOR, 7u);
    REQUIRE(f.constantCount == 2u);
    CHECK(f.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 15});
    CHECK(f.constants[1] == pipe::FunctionConstant{22, pipe::ConstantType::UInt, 1});
    // Every other field is the lit descriptor's: the CSM descriptor with its fragment renamed back has the lit descriptor's canonical
    // string (code under test on both sides; the label is not part of the key).
    pipe::PipelineDesc backMesh = transparencyLitCsmMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 3u);
    backMesh.functions[2] = "transparency_lit_fs";
    CHECK(pipe::canonicalString(backMesh) == pipe::canonicalString(transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 3u)));
    pipe::PipelineDesc backIndexed = transparencyLitCsmIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 3u);
    backIndexed.functions[1] = "transparency_lit_fs";
    CHECK(pipe::canonicalString(backIndexed) == pipe::canonicalString(transparencyLitIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 3u)));
    // Controls (code under test): the CSM pair never shares a key with the lit pair (14a) or the RT pair (15a).
    CHECK(pipe::pipelineKey(m) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    CHECK(pipe::pipelineKey(m) != pipe::pipelineKey(transparencyLitRtMeshDesc(0u)));
    CHECK(pipe::pipelineKey(x) != pipe::pipelineKey(transparencyLitIndexedDesc(0u)));
    CHECK(pipe::pipelineKey(x) != pipe::pipelineKey(transparencyLitRtIndexedDesc(0u)));
    // A suffix of the lit fragment is kept (14b's `_vc` twin): the rename touches the prefix only.
    pipe::PipelineDesc vc = transparencyLitMeshDesc(0u);
    vc.functions[2] = "transparency_lit_fs_vc";
    CHECK(transparencyLitCsmDesc(vc, "Transparency lit csm").functions[2] == "transparency_lit_csm_fs_vc");
    // 14b's vertex-colour marker (0x40000000, FEATURE_UNION_VERTEX_COLOR): the CSM pair inherits servedDesc's _vc stages and
    // VERTEX_COLOR (27) = 1 (14b's report "Frozen for 14b1 / 15a"), the fragment renamed to its CSM _vc twin.
    const pipe::PipelineDesc mvc = transparencyLitCsmMeshDesc(0x40000000u);
    CHECK(mvc.label == "Transparency lit csm");
    CHECK(mvc.functions[0] == "transparency_object");
    CHECK(mvc.functions[1] == "transparency_mesh_vc");
    CHECK(mvc.functions[2] == "transparency_lit_csm_fs_vc");
    REQUIRE(mvc.constantCount == 2u);
    CHECK(mvc.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK(mvc.constants[1] == pipe::FunctionConstant{27, pipe::ConstantType::UInt, 1});
    const pipe::PipelineDesc xvc = transparencyLitCsmIndexedDesc(0x40000000u);
    CHECK(xvc.label == "Transparency lit csm indexed");
    CHECK(xvc.functions[0] == "transparency_vs_vc");
    CHECK(xvc.functions[1] == "transparency_lit_csm_fs_vc");
    CHECK(xvc.functions[2].empty());
    REQUIRE(xvc.constantCount == 2u);
    CHECK(xvc.constants[1] == pipe::FunctionConstant{27, pipe::ConstantType::UInt, 1});
    // Control (code under test): renamed back, the _vc CSM descriptor is 14b's _vc lit descriptor.
    pipe::PipelineDesc backVc = transparencyLitCsmIndexedDesc(0x40000000u);
    backVc.functions[1] = "transparency_lit_fs_vc";
    CHECK(pipe::canonicalString(backVc) == pipe::canonicalString(transparencyLitIndexedDesc(0x40000000u)));
}

TEST_CASE("F16 15b R2: the CSM bit of the parameter word and the visibility control") {
    TransparencyFrameParams f;
    f.width               = 1280;
    f.height              = 720;
    f.regionWidth         = 1280;
    f.regionHeight        = 720;
    f.sunIndex            = 0;
    f.sunAngularRadius    = 0.00465f;
    f.sunCsm              = true;
    f.shadowParamsAddress = 0x10000u; // bound at TF_SHADOW by the module, never part of the word
    GPUTransparencyParams e{};
    e.width            = 1280;
    e.height           = 720;
    e.regionWidth      = 1280;
    e.regionHeight     = 720;
    e.rows             = 4;
    e.flags            = 2; // TRANSPARENCY_PARAM_SUN_CSM (ticket 02)
    e.lightLimit       = 8;
    e.sunIndex         = 0;
    e.sunAngularRadius = 0.00465f;
    const GPUTransparencyParams p = transparencyLitParams(transparencyParams(f), f, 0u);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // --debug-transparency-corrupt visibility (4, ticket 03): the bit is cleared, the corrupt word carried (LIT-2's control).
    f.corrupt = 4;
    e.flags   = 0;
    e.corrupt = 4;
    const GPUTransparencyParams v = transparencyLitParams(transparencyParams(f), f, 0u);
    CHECK(std::memcmp(&v, &e, sizeof v) == 0);
    // The sun switch of 14a (3) keeps the bit; the physical-GI copy composes with it.
    f.corrupt    = 3;
    f.physicalGI = true;
    CHECK(transparencyLitParams(transparencyParams(f), f, 0u).flags == 130u);
    // Control (code under test): without the CSM lookup the bit is clear (the lit pair, 14a's word).
    f.sunCsm     = false;
    f.physicalGI = false;
    f.corrupt    = 0;
    CHECK(transparencyLitParams(transparencyParams(f), f, 0u).flags == 0u);
}

namespace {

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

// One cascade render pass of the stand-in frame: it creates its map and stores it as the depth attachment (StageFragment), as
// ShadowPasses' "CSM cascade N" does.
rg::TextureRef addCascade(rg::RenderGraph& g, const char* pass, const char* map, rg::BufferRef data) {
    rg::TextureRef out;
    g.addPass(pass, rg::PassType::Raster, [&](rg::PassBuilder& b) {
        out = b.writeDepth(b.createTexture(map, {rg::Format::Depth32Float, 1024, 1024}), rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(data, rg::Usage::ShaderRead, rg::StageVertex);
    }, {});
    return out;
}

// The stand-in frame of R3: the scene data (compute), four cascade render passes, the opaque raster pass (depth), the opaque CSM
// visibility kernel reading the maps at Dispatch, a compute pass that creates the HDR, the Transparency passes with or without the
// four maps in TransparencyDrawRefs::cascadeMaps, and a post pass.
std::array<rg::TextureRef, 4> buildCsmGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool csm) {
    rg::BufferRef data;
    rg::TextureRef depth;
    rg::TextureRef hdr;
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    const std::array<rg::TextureRef, 4> maps = {addCascade(g, "CSM cascade 0", "CSM depth 0", data),
                                                addCascade(g, "CSM cascade 1", "CSM depth 1", data),
                                                addCascade(g, "CSM cascade 2", "CSM depth 2", data),
                                                addCascade(g, "CSM cascade 3", "CSM depth 3", data)};
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        depth = b.writeDepth(depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(data, rg::Usage::ShaderRead, rg::StageVertex);
    }, {});
    g.addPass("CSM PCSS visibility", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        for (const rg::TextureRef& map : maps) b.read(map, rg::Usage::ShaderRead, rg::StageDispatch);
        (void)b.write(b.createTexture("Sun visibility raw", {rg::Format::RGBA16Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(depth, rg::Usage::ShaderRead, rg::StageDispatch);
        hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData = data;
    if (csm) draw.cascadeMaps = maps;
    const TransparencyGraphRefs refs = addTransparencyPasses(g, state, hdr, depth, {}, {}, draw);
    const rg::TextureRef finalHdr    = refs.hdr.valid() ? refs.hdr : hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return maps;
}

// The reads of the Transparency pass on `resource` whose stages are exactly `stages`.
u32 readsAt(const rg::PassNode& pass, u32 resource, rg::Stages stages) {
    u32 n = 0;
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource && a.usage == rg::Usage::ShaderRead && a.stages == stages) ++n;
    return n;
}

// A queue barrier right before the pass at `position` names `resource`, waits for the Fragment stage and releases the Fragment stage.
bool fragmentBarrierBefore(const rg::CompiledGraph& c, u32 position, u32 resource) {
    for (const rg::PassBarriers& pb : c.barriers) {
        if (pb.position != position) continue;
        for (const rg::Barrier& b : pb.barriers)
            if (b.scope == rg::BarrierScope::Queue && !b.aliasing && (b.afterStages & rg::StageFragment) != 0 &&
                (b.beforeStages & rg::StageFragment) != 0 && std::find(b.resources.begin(), b.resources.end(), resource) != b.resources.end())
                return true;
    }
    return false;
}

} // namespace

TEST_CASE("F16 15b R3: the CSM pair reads the four cascade maps at the Fragment stage of the Transparency pass") {
    StateUnderTest state;
    state.update(presentFacts());
    REQUIRE(state.present());
    rg::RenderGraph g;
    const std::array<rg::TextureRef, 4> maps = buildCsmGraph(g, state, true);
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int raster = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    const u32 position    = c.position(static_cast<u32>(raster));
    for (const rg::TextureRef& map : maps) {
        CHECK(readsAt(t, map.resource, rg::StageFragment) == 1u);
        CHECK(fragmentBarrierBefore(c, position, map.resource)); // the depth attachments stored earlier, sampled here
    }
    CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_object", "transparency_mesh",
                                                       "transparency_lit_csm_fs", "transparency_vs", "transparency_fullscreen_vs",
                                                       "transparency_resolve_fs"});
    // Control (code under test): without the maps the pass reads none and no barrier before it names one.
    rg::RenderGraph g2;
    const std::array<rg::TextureRef, 4> maps2 = buildCsmGraph(g2, state, false);
    const rg::CompiledGraph c2 = rg::compile(g2);
    REQUIRE(c2.ok);
    const int raster2 = passIndex(g2, "Transparency");
    REQUIRE(raster2 >= 0);
    const rg::PassNode& t2 = g2.passes()[static_cast<size_t>(raster2)];
    const u32 position2    = c2.position(static_cast<u32>(raster2));
    CHECK(readsAt(t2, maps2[0].resource, rg::StageFragment) == 0u);
    CHECK_FALSE(fragmentBarrierBefore(c2, position2, maps2[0].resource));
    CHECK(t2.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_fullscreen_vs", "transparency_resolve_fs"});
}

// ===== P: the source scans ========================================================================================================

namespace {

const char* const LIT_FS_HEAD    = "fragmentOitOuttransparency_lit_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){";
const char* const LIT_FS_VC_HEAD = "fragmentOitOuttransparency_lit_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){";
const char* const CSM_FS_HEAD    = "fragmentOitOuttransparency_lit_csm_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){";
const char* const CSM_FS_VC_HEAD = "fragmentOitOuttransparency_lit_csm_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){";
const char* const VC_STAGE_IN    = "structTransparencyVertexOutVC{";
const char* const HELPER_HEAD =
    "staticfloattransparencyCsmVisibility(float3worldPos,float3dpdx,float3dpdy,float3shadingNormal,floatviewDepth,"
    "constantGPUShadowParams&shadow,depth2d<float>map0,depth2d<float>map1,depth2d<float>map2,depth2d<float>map3){";
// The module's helper (the brief's item S1): the derivative normal with the degenerate fallback, then the header's lookup.
const char* const HELPER_BODY =
    "float3normal=cross(dpdx,dpdy);if(dot(normal,normal)<1e-20f)normal=shadingNormal;"
    "returncsmSurfaceVisibility(worldPos,normalize(normal),viewDepth,shadow,map0,map1,map2,map3);";
// The three edits that turn transparency_lit_fs's body into transparency_lit_csm_fs's, and 14b's transparency_lit_fs_vc's into
// transparency_lit_csm_fs_vc's (the brief's item S1; the first and the third are brief 15a's edits).
const char* const EDIT_DPDX_FROM = "constfloat2uvDy=dfdy(in.uv)*footprint;"; // F16.43: the footprint-scaled derivatives
const char* const EDIT_DPDX_TO   =
    "constfloat2uvDy=dfdy(in.uv)*footprint;constfloat3dpdx=dfdx(in.worldPos);constfloat3dpdy=dfdy(in.worldPos);";
const char* const EDIT_VIS_FROM  = "&&!front)discard_fragment();";
const char* const EDIT_VIS_TO =
    "&&!front)discard_fragment();constfloatsunVisibility=(p.flags&TRANSPARENCY_PARAM_SUN_CSM)!=0u?transparencyCsmVisibility(in.worldPos,"
    "dpdx,dpdy,in.normal,1.0f/in.position.w,shadow,cascade0,cascade1,cascade2,cascade3):1.0f;";
const char* const EDIT_SHADE_FROM = "textures,false,float3(1.0f),p.sunIndex,";
const char* const EDIT_SHADE_TO   = "textures,false,float3(sunVisibility),p.sunIndex,";

// A base fragment's body with the three edits; empty when an edit's anchor is not there exactly once.
std::string csmTwinBody(const std::string& baseModule, const char* baseHead) {
    std::string body = bodyAfter(baseModule, baseHead);
    if (body.empty() || countOf(body, EDIT_DPDX_FROM) != 1 || countOf(body, EDIT_VIS_FROM) != 1 || countOf(body, EDIT_SHADE_FROM) != 1)
        return {};
    body = replaceOnce(body, EDIT_DPDX_FROM, EDIT_DPDX_TO);
    body = replaceOnce(body, EDIT_VIS_FROM, EDIT_VIS_TO);
    return replaceOnce(body, EDIT_SHADE_FROM, EDIT_SHADE_TO);
}

// P1: each CSM body is its base body with the three edits (14a's and 14b's modules are read live: a change of transparency_lit_fs or
// transparency_lit_fs_vc breaks this pin until the CSM twin follows, as brief 15a's P1 does for the RT twin); the _vc stage-in is
// 14b's struct member for member; the module's helper.
bool csmModuleOk(const std::string& csmModule, const std::string& litModule, const std::string& vcModule) {
    const std::string expected   = csmTwinBody(litModule, LIT_FS_HEAD);
    const std::string expectedVc = csmTwinBody(vcModule, LIT_FS_VC_HEAD);
    const std::string stageIn    = bodyAfter(vcModule, VC_STAGE_IN);
    return !expected.empty() && !expectedVc.empty() && !stageIn.empty() && countOf(csmModule, CSM_FS_HEAD) == 1 &&
           bodyAfter(csmModule, CSM_FS_HEAD) == expected && countOf(csmModule, CSM_FS_VC_HEAD) == 1 &&
           bodyAfter(csmModule, CSM_FS_VC_HEAD) == expectedVc && countOf(csmModule, VC_STAGE_IN) == 1 &&
           bodyAfter(csmModule, VC_STAGE_IN) == stageIn && countOf(csmModule, HELPER_HEAD) == 1 &&
           bodyAfter(csmModule, HELPER_HEAD) == HELPER_BODY;
}

std::string replaceAll(std::string text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
    return text;
}

const char* const OPAQUE_MATRIX_HEAD = "staticfloat4x4shadowMatrix(constantfloat*m){";
const char* const OPAQUE_TAP_HEAD =
    "staticfloatshadowMapRead(depth2d<float,access::sample>map0,depth2d<float,access::sample>map1,depth2d<float,access::sample>map2,"
    "depth2d<float,access::sample>map3,float2uv,uintcascade){";
const char* const OPAQUE_PCSS_HEAD =
    "staticfloatshadowPcss(float3point,float3normal,uintcascade,constantGPUShadowParams&p,depth2d<float,access::sample>map0,"
    "depth2d<float,access::sample>map1,depth2d<float,access::sample>map2,depth2d<float,access::sample>map3,uintseed){";
const char* const OPAQUE_SEARCH = "for(uintc=0;c<4;++c)if(s.viewDepth>=p.cascades[c].splitNear&&s.viewDepth<=p.cascades[c].splitFar)";
const char* const BIAS_STMT     = "constfloatbias=(c.biasWorld+c.texelWorld*slope*0.25f)/max(c.depthRange,1e-6f);";
const char* const MATRIX_HEAD   = "inlinefloat4x4csmLookupMatrix(constantfloat*m){";
const char* const TAP_HEAD =
    "inlinefloatcsmLookupTap(depth2d<float,access::sample>map0,depth2d<float,access::sample>map1,depth2d<float,access::sample>map2,"
    "depth2d<float,access::sample>map3,float2uv,uintcascade){";
const char* const CASCADE_HEAD =
    "inlinefloatcsmCascadeVisibility(float3point,float3normal,uintcascade,constantGPUShadowParams&p,depth2d<float,access::sample>map0,"
    "depth2d<float,access::sample>map1,depth2d<float,access::sample>map2,depth2d<float,access::sample>map3){";
const char* const SURFACE_HEAD =
    "inlinefloatcsmSurfaceVisibility(float3worldPos,float3geometricNormal,floatviewDepth,constantGPUShadowParams&shadow,"
    "depth2d<float>m0,depth2d<float>m1,depth2d<float>m2,depth2d<float>m3){";
const char* const HARD_TAP = "returnshadowDepthVisible(clip.z,csmLookupTap(map0,map1,map2,map3,uv,cascade),bias)?1.0f:0.0f;";

// P2: the lookup header against the LIVE opaque kernel (shaders/shadows.metal): the matrix and the nearest tap are shadowMatrix's and
// shadowMapRead's bodies; the cascade visibility is shadowPcss's statements up to its bias (receiver point, projection, clip test,
// slope-scaled bias; the matrix helper renamed) followed by one hard comparison; the cascade search is shadow_csm_pcss's, behind
// SHADOW_FLAG_LIGHT_VALID, 1 outside every cascade.
bool lookupOk(const std::string& header, const std::string& opaque) {
    const std::string matrix = bodyAfter(opaque, OPAQUE_MATRIX_HEAD);
    const std::string tap    = bodyAfter(opaque, OPAQUE_TAP_HEAD);
    const std::string pcss   = bodyAfter(opaque, OPAQUE_PCSS_HEAD);
    const size_t bias        = pcss.find(BIAS_STMT);
    if (matrix.empty() || tap.empty() || bias == std::string::npos || countOf(opaque, OPAQUE_SEARCH) != 1) return false;
    const std::string cascade =
        replaceOnce(pcss.substr(0, bias + std::string(BIAS_STMT).size()), "shadowMatrix(", "csmLookupMatrix(") + HARD_TAP;
    const std::string search =
        "if((shadow.flags&SHADOW_FLAG_LIGHT_VALID)==0u)return1.0f;" +
        replaceAll(replaceAll(OPAQUE_SEARCH, "s.viewDepth", "viewDepth"), "p.cascades", "shadow.cascades") +
        "returncsmCascadeVisibility(worldPos,geometricNormal,c,shadow,m0,m1,m2,m3);return1.0f;";
    return countOf(header, MATRIX_HEAD) == 1 && bodyAfter(header, MATRIX_HEAD) == matrix && countOf(header, TAP_HEAD) == 1 &&
           bodyAfter(header, TAP_HEAD) == tap && countOf(header, CASCADE_HEAD) == 1 && bodyAfter(header, CASCADE_HEAD) == cascade &&
           countOf(header, SURFACE_HEAD) == 1 && bodyAfter(header, SURFACE_HEAD) == search;
}

// P3: preprocessor lines and counted tokens of the module and of the header (raw text for the directives, code for the tokens): two
// fragments, one struct, 09b's two skew loops and the lookup's one search loop, four taps in the header (one per cascade, one per
// lookup), no transmittance map, no PCSS filter, no fog rule, no ray.
bool csmScanOk(const std::string& rawModule, const std::string& rawHeader) {
    const std::vector<std::string> moduleLines = {"#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1", // F16 ticket 26
                                                  "#pragma clang diagnostic push", "#pragma clang diagnostic ignored \"-Wunused-function\"",
                                                  "#include \"material_shading.h\"", "#pragma clang diagnostic pop",
                                                  "#include \"transparency_shading.h\"", "#include \"shadow_csm_lookup.h\""};
    const std::vector<std::string> headerLines = {"#pragma once", "#include \"renderer/shadow_math.h\""};
    if (directiveLines(rawModule, false) != moduleLines || directiveLines(rawHeader, false) != headerLines) return false;
    const std::string m = stripNonCode(rawModule);
    const std::string h = stripNonCode(rawHeader);
    if (countIdent(m, "fragment") != 2 || countIdent(m, "vertex") != 0 || countIdent(m, "kernel") != 0 || countIdent(m, "struct") != 1)
        return false;
    if (countIdent(m, "for") != 2 || countIdent(m, "while") != 0 || countIdent(m, "do") != 0 || countOf(m, "discard_fragment()") != 6 ||
        countOf(m, "oitInsert(") != 2)
        return false;
    if (countIdent(h, "for") != 1 || countIdent(h, "while") != 0 || countIdent(h, "do") != 0 || countIdent(h, "inline") != 4 ||
        countOf(h, ".sample(") != 4 || countIdent(h, "static") != 0)
        return false;
    const std::array<const char*, 9> moduleTokens = {"texture2d", "receiverOwn", "shadowPcss", "shadowDisk", "fogCsm", "rtTrace",
                                                     "TRANSPARENCY_PARAM_SUN_RT", "raster_order_group", "threadgroup_barrier"};
    for (const char* token : moduleTokens)
        if (m.find(token) != std::string::npos) return false;
    const std::array<const char*, 10> headerTokens = {"ransmit", "texture2d", "receiverOwn", "shadowPcss", "shadowDisk", "pcssFilterSamples",
                                                      "pcssSearchSamples", "fogCsm", "mix(", "rtTrace"};
    for (const char* token : headerTokens)
        if (h.find(token) != std::string::npos) return false;
    return true;
}

// P4: the module's statements, each a needle of its own in order after brief 15a's statement of the same role (the trio rule of the
// 15b review: never pinned by adjacency to another ticket's statement), and the CSM translation unit.
const char* const DECLARE_BODY =
    "csmRefs_={};if(sunCsm()&&present()){for(constrg::TextureRef&map:reads.cascadeMaps)if(!map.valid())throwstd::logic_error();"
    "csmRefs_=reads.cascadeMaps;}reads.cascadeMaps=csmRefs_;";
const char* const PREPARE_BODY =
    "csmMaps_={};if(!sunCsm()||!drawEncoded())return;for(u32i=0;i<4u;++i){if(!csmRefs_[i].valid())throwstd::logic_error();"
    "csmMaps_[i]=executor.texture(csmRefs_[i].resource);if(csmMaps_[i]==nullptr)throwstd::logic_error();}";
const char* const BIND_BODY =
    "if(!sunCsm())return;if(table==nullptr||shadowParams_==0||csmMaps_[0]==nullptr||csmMaps_[1]==nullptr||csmMaps_[2]==nullptr||"
    "csmMaps_[3]==nullptr)throwstd::logic_error();table->setAddress(shadowParams_,TF_SHADOW);"
    "bindSurfaceTexture(table,csmMaps_[0],TF_TEX_CASCADE0);bindSurfaceTexture(table,csmMaps_[1],TF_TEX_CASCADE1);" // battery fix F3
    "bindSurfaceTexture(table,csmMaps_[2],TF_TEX_CASCADE2);bindSurfaceTexture(table,csmMaps_[3],TF_TEX_CASCADE3);";

bool moduleOk(const std::string& code, const std::string& csm) {
    if (!inOrderOnce(bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                     "rg::TextureRefdepth,constTransparencyDrawRefs&draw){"),
                     {"declareSunRayReads(reads);", "declareSunCsmReads(reads);", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(rasterTable_);", "bindSunRaySlots(rasterTable_,false);", "bindSunCsmSlots(rasterTable_);",
                      "enc->setRenderPipelineState(lit);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(indexedTable_);", "bindSunRaySlots(indexedTable_,true);", "bindSunCsmSlots(indexedTable_);",
                      "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){"),
                     {"if(!present())return;", "prepareSunRay(slot);", "prepareSunCsm(executor);"}))
        return false;
    if (countOf(code, "bindSunCsmSlots(") != 2 || countOf(code, "prepareSunCsm(") != 1 || countOf(code, "declareSunCsmReads(") != 1) return false;
    return bodyAfter(csm, "voidTransparencyPasses::declareSunCsmReads(TransparencyDrawRefs&reads){") == DECLARE_BODY &&
           bodyAfter(csm, "voidTransparencyPasses::prepareSunCsm(constMetalGraphExecutor&executor){") == PREPARE_BODY &&
           bodyAfter(csm, "voidTransparencyPasses::bindSunCsmSlots(MTL4::ArgumentTable*table)const{") == BIND_BODY;
}

// P5: requestLit and 22's prewarmLit request the CSM pair while the lookup is on (the branch before brief 15a's RT branch of the same
// if / else chain); the header's switch and members; SPECULAR_MS for the CSM fragment; the lane sets the switch once, hands the bit over
// every frame and the maps at the graph build (each lane statement a needle of its own, in order).
const char* const REQUEST_SELECT =
    "if(sunCsm()){pair.mesh=pipelines_.request(transparencyLitCsmMeshDesc(litMask_,listBits_),loading);"
    "pair.indexed=pipelines_.request(transparencyLitCsmIndexedDesc(litMask_,listBits_),loading);}elseif(sunRay()){";
const char* const PREWARM_SELECT =
    "if(sunCsm()){pair.mesh=pipelines_.request(transparencyLitCsmMeshDesc(mask,listBits));"
    "pair.indexed=pipelines_.request(transparencyLitCsmIndexedDesc(mask,listBits));}elseif(sunRay()){";

bool hostOk(const std::string& lit, const std::string& header, const std::string& rawCache, const std::string& lane) {
    if (!inOrderOnce(bodyAfter(lit, "voidTransparencyPasses::requestLit(boolloading,u32featureUnion){"),
                     {"pair.bits=listBits_;", REQUEST_SELECT, "lit_.push_back(pair);"}))
        return false;
    if (!inOrderOnce(bodyAfter(lit, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){"),
                     {"pair.bits=listBits;", PREWARM_SELECT, "lit_.push_back(pair);"}))
        return false;
    if (!eachOnce(header, {"voidsetSunCsm(boolon){sunCsm_=on;}", "boolsunCsm()const{returnsunCsm_&&rt_==nullptr;}", "boolsunCsm_=false;",
                           "std::array<rg::TextureRef,4>csmRefs_{};", "std::array<MTL::Texture*,4>csmMaps_{};"}))
        return false;
    const std::string head = "static constexpr const char* names[] = {";
    const size_t at        = rawCache.find(head);
    if (at == std::string::npos || countOf(rawCache, head) != 1) return false;
    const size_t end = rawCache.find("};", at);
    if (end == std::string::npos || countOf(rawCache.substr(at, end - at), "\"transparency_lit_csm_fs\"") != 1 ||
        countOf(rawCache, "\"transparency_lit_csm_fs\"") != 1)
        return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::initF16Oit(){"),
                     {"transparency_->setSunRaySource(rt_.get());",
                      "if(transparency_&&!rt_&&options_.shadows==ShadowMode::CSM)transparency_->setSunCsm(true);"}))
        return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){"),
                     {"params.sunRay=transparency_->sunRay();", "params.sunCsm=transparency_->sunCsm();",
                      "transparency_->prepareFrame(facts,params);"}))
        return false;
    return inOrderOnce(bodyAfter(lane, "voidEngine::addF16TransparencyPasses(){"),
                       {"draw.sceneLists=renderer_->frameListsRef();",
                        "if(shadows_&&transparency_->sunCsm())draw.cascadeMaps=shadows_->readResources().maps;",
                        "visibility_->replaceColor(transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw));"});
}

} // namespace

TEST_CASE("F16 15b P1: transparency_lit_csm_fs and its _vc twin are 14a's and 14b's lit fragments with one hard cascade lookup") {
    const std::string csm = codeOf("shaders/transparency_lit_csm.metal");
    const std::string lit = codeOf("shaders/transparency_lit.metal");
    const std::string vc  = codeOf("shaders/transparency_lit_vc.metal");
    REQUIRE(csm.find("transparency_lit_csm_fs(") != std::string::npos);
    CHECK(csmModuleOk(csm, lit, vc));
    // Canaries: the visibility not applied (the first fragment); the view depth taken from position.z; the RT bit; the interpolated
    // normal always (no derivative normal).
    REQUIRE(countOf(csm, "float3(sunVisibility)") == 2);
    CHECK_FALSE(csmModuleOk(replaceOnce(csm, "float3(sunVisibility)", "float3(1.0f)"), lit, vc));
    REQUIRE(countOf(csm, "1.0f/in.position.w") == 4); // F16 ticket 17: 15b's two visibility view depths and 17's two fog view depths
    CHECK_FALSE(csmModuleOk(replaceOnce(csm, "1.0f/in.position.w", "in.position.z"), lit, vc));
    REQUIRE(countOf(csm, "TRANSPARENCY_PARAM_SUN_CSM") == 2);
    CHECK_FALSE(csmModuleOk(replaceOnce(csm, "TRANSPARENCY_PARAM_SUN_CSM", "TRANSPARENCY_PARAM_SUN_RT"), lit, vc));
    CHECK_FALSE(csmModuleOk(damage(csm, "float3normal=cross(dpdx,dpdy);", "float3normal=shadingNormal;"), lit, vc));
    // Canaries of the _vc twin: the colour not handed over; its stage-in drifting from 14b's.
    CHECK_FALSE(csmModuleOk(damage(csm, "surface.vertexColor=in.color;", ""), lit, vc));
    CHECK_FALSE(csmModuleOk(damage(csm, "uintmirrored[[flat]];", "uintmirrored;"), lit, vc));
    // Canaries: 14a's or 14b's fragment changed without its CSM twin (kept in step).
    CHECK_FALSE(csmModuleOk(csm, damage(lit, "skew=skew*1.0001f+0.25f;", "skew=skew*1.0002f+0.25f;"), vc));
    CHECK_FALSE(csmModuleOk(csm, lit, damage(vc, "surface.vertexColor=in.color;", "surface.vertexColor=in.color*2.0f;")));
}

TEST_CASE("F16 15b P2: the lookup header is the opaque CSM receiver's rule with one hard tap (live shaders/shadows.metal)") {
    const std::string header = codeOf("shaders/shadow_csm_lookup.h");
    const std::string opaque = codeOf("shaders/shadows.metal");
    REQUIRE(header.find(CASCADE_HEAD) != std::string::npos);
    CHECK(lookupOk(header, opaque));
    // Canaries (directive S6): no normal offset; the normal not turned towards the sun; the bias in world units; fogCsm's point rule
    // (no cascade search by view depth); a widened comparison; no sun gate.
    CHECK_FALSE(lookupOk(damage(header, "constfloat3receiver=point+normal*c.normalBiasWorld;", "constfloat3receiver=point;"), opaque));
    CHECK_FALSE(lookupOk(damage(header, "if(dot(normal,light)<0)normal=-normal;", ""), opaque));
    CHECK_FALSE(lookupOk(damage(header, BIAS_STMT, "constfloatbias=c.biasWorld+c.texelWorld*slope*0.25f;"), opaque));
    CHECK_FALSE(lookupOk(damage(header, "if(viewDepth>=shadow.cascades[c].splitNear&&viewDepth<=shadow.cascades[c].splitFar)", ""), opaque));
    CHECK_FALSE(lookupOk(damage(header, HARD_TAP, "returnshadowDepthVisible(clip.z,csmLookupTap(map0,map1,map2,map3,uv,cascade),bias*2.0f)?1.0f:0.0f;"),
                         opaque));
    CHECK_FALSE(lookupOk(damage(header, "if((shadow.flags&SHADOW_FLAG_LIGHT_VALID)==0u)return1.0f;", ""), opaque));
    // Canaries: the opaque kernel changed without the copies following (its nearest sampler; its first receiver statement).
    CHECK_FALSE(lookupOk(header, damage(opaque, "filter::nearest,address::clamp_to_edge);switch(cascade)",
                                        "filter::linear,address::clamp_to_edge);switch(cascade)")));
    const std::string firstFrom = std::string(OPAQUE_PCSS_HEAD) + "constGPUShadowCascadec=p.cascades[cascade];";
    const std::string firstTo   = std::string(OPAQUE_PCSS_HEAD) + "constGPUShadowCascadec=p.cascades[cascade+1u];";
    CHECK_FALSE(lookupOk(header, damage(opaque, firstFrom, firstTo)));
}

TEST_CASE("F16 15b P3: the CSM module's and the lookup header's preprocessor lines and counted tokens") {
    const std::string module = repoText("shaders/transparency_lit_csm.metal");
    const std::string header = repoText("shaders/shadow_csm_lookup.h");
    REQUIRE_FALSE(module.empty());
    REQUIRE_FALSE(header.empty());
    CHECK(csmScanOk(module, header));
    REQUIRE(countOf(module, "    rows = oitInsert(rows, f);") == 2);
    CHECK_FALSE(csmScanOk(replaceOnce(module, "    rows = oitInsert(rows, f);", "#ifdef CSM_GUARD\n    rows = oitInsert(rows, f);\n#endif"), header));
    // Canaries: a transmittance-map read (decision 06 excludes it); a second tap (a filter).
    const std::string transmit = header + "\ninline float csmTransmit(texture2d<float> t) { return t.read(uint2(0)).x; }\n";
    const std::string second   = header + "\ninline float csmSecond(depth2d<float> m) { constexpr sampler s; return m.sample(s, float2(0.5f)); }\n";
    CHECK_FALSE(csmScanOk(module, transmit));
    CHECK_FALSE(csmScanOk(module, second));
}

TEST_CASE("F16 15b P4: the module binds the CSM slots after 15a's, resolves the maps in bindFrame and declares their reads") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string csm  = codeOf("src/platform/metal/transparency_passes_csm.cpp");
    REQUIRE(csm.find("voidTransparencyPasses::bindSunCsmSlots(") != std::string::npos);
    CHECK(moduleOk(code, csm));
    CHECK_FALSE(moduleOk(damage(code, "bindSunCsmSlots(rasterTable_);", ""), csm));
    CHECK_FALSE(moduleOk(damage(code, "bindSunCsmSlots(indexedTable_);", ""), csm));
    CHECK_FALSE(moduleOk(damage(code, "prepareSunCsm(executor);", ""), csm));
    CHECK_FALSE(moduleOk(damage(code, "declareSunCsmReads(reads);", ""), csm));
    // Canary: the CSM slots bound before 14a's dummies (bindLitSlots would overwrite the four maps).
    CHECK_FALSE(moduleOk(damage(damage(code, "bindSunCsmSlots(rasterTable_);", ""), "bindLitSlots(rasterTable_);",
                                "bindSunCsmSlots(rasterTable_);bindLitSlots(rasterTable_);"),
                         csm));
    // Canaries: the maps read without the pass present; resolved without a draw; TF_SHADOW not rebound; two cascades swapped.
    CHECK_FALSE(moduleOk(code, damage(csm, "if(sunCsm()&&present()){", "if(sunCsm()){")));
    CHECK_FALSE(moduleOk(code, damage(csm, "if(!sunCsm()||!drawEncoded())return;", "if(!sunCsm())return;")));
    CHECK_FALSE(moduleOk(code, damage(csm, "table->setAddress(shadowParams_,TF_SHADOW);", "")));
    CHECK_FALSE(moduleOk(code, damage(csm, "bindSurfaceTexture(table,csmMaps_[1],TF_TEX_CASCADE1);",
                                      "bindSurfaceTexture(table,csmMaps_[2],TF_TEX_CASCADE1);")));
}

TEST_CASE("F16 15b P5: requestLit requests the CSM pair while the lookup is on; the switch, SPECULAR_MS and the lane") {
    const std::string lit      = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    const std::string header   = codeOf("src/platform/metal/transparency_passes.h");
    const std::string rawCache = repoText("src/platform/metal/pipeline_cache.cpp");
    const std::string lane     = codeOf("src/app/engine_f16_oit.cpp");
    REQUIRE(lit.find("transparencyLitCsmMeshDesc(") != std::string::npos);
    CHECK(hostOk(lit, header, rawCache, lane));
    CHECK_FALSE(hostOk(damage(lit, "transparencyLitCsmMeshDesc(litMask_,listBits_)", "transparencyLitMeshDesc(litMask_,listBits_)"), header,
                       rawCache, lane));
    // Canaries: 22's prewarm requesting the lit pair under CSM (the gate would open on a pair the frame does not draw); both switches
    // on together; the lane setting the switch with RT on; the maps not handed over; SPECULAR_MS missing; the bit not handed over.
    CHECK_FALSE(hostOk(damage(lit, "transparencyLitCsmMeshDesc(mask,listBits)", "transparencyLitMeshDesc(mask,listBits)"), header, rawCache,
                       lane));
    CHECK_FALSE(hostOk(lit, damage(header, "boolsunCsm()const{returnsunCsm_&&rt_==nullptr;}", "boolsunCsm()const{returnsunCsm_;}"),
                       rawCache, lane));
    CHECK_FALSE(hostOk(lit, header, rawCache,
                       damage(lane, "if(transparency_&&!rt_&&options_.shadows==ShadowMode::CSM)",
                              "if(transparency_&&options_.shadows==ShadowMode::CSM)")));
    CHECK_FALSE(hostOk(lit, header, rawCache,
                       damage(lane, "if(shadows_&&transparency_->sunCsm())draw.cascadeMaps=shadows_->readResources().maps;", "")));
    REQUIRE(countOf(rawCache, ", \"transparency_lit_csm_fs\"") == 1);
    CHECK_FALSE(hostOk(lit, header, replaceOnce(rawCache, ", \"transparency_lit_csm_fs\"", ""), lane));
    CHECK_FALSE(hostOk(lit, header, rawCache, damage(lane, "params.sunCsm=transparency_->sunCsm();", "")));
}
