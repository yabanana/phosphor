// F16 ticket 15a: the RT pair of the lit Transparency fragment (one lite any-hit shadow ray towards the sun centre per transparent
// fragment).  R1-R3 the portable pieces (the RT descriptors, the sun-ray bit of the parameter word, the trace reads of the
// "Transparency" pass), P1-P8 the source scans of the shader module and the host code (shaders/transparency_lit_rt.metal,
// pipeline_cache.cpp, rt_consumer, gpu_memory, transparency_passes{,_lit,_rt}.cpp, acceleration_structures, the lane).  Every
// expected value is typed from the ticket, decision 06 / 12, 14b's report or the brief (.scratch/f16/briefs/15a.md); none is
// produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_types.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <algorithm>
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

// ===== R: the portable pieces =====================================================================================================

TEST_CASE("F16 15a R1: the RT pair's descriptors are the lit pair's with the RT fragment and rt_alpha_lite linked") {
    const pipe::PipelineDesc m = transparencyLitRtMeshDesc(0u);
    CHECK(m.kind == pipe::PipelineKind::Mesh);
    CHECK(m.label == "Transparency lit rt");
    CHECK(m.functions[0] == "transparency_object");
    CHECK(m.functions[1] == "transparency_mesh");
    CHECK(m.functions[2] == "transparency_lit_rt_fs");
    CHECK(m.linkedFunctions == std::vector<std::string>{"rt_alpha_lite"});
    CHECK(m.mesh == pipe::MeshPipelineLimits{32, 128, 384, 32});
    CHECK(m.colorCount == 1u);
    CHECK(m.color[0].format == rg::Format::RGBA16Float);
    CHECK(m.imageblockSampleLength == 56u);
    CHECK_FALSE(m.indirectCommandBuffers);
    REQUIRE(m.constantCount == 1u);
    CHECK(m.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(m.allowsFlexibleFallback(true));
    const pipe::PipelineDesc x = transparencyLitRtIndexedDesc(0u);
    CHECK(x.kind == pipe::PipelineKind::Render);
    CHECK(x.label == "Transparency lit rt indexed");
    CHECK(x.functions[0] == "transparency_vs");
    CHECK(x.functions[1] == "transparency_lit_rt_fs");
    CHECK(x.functions[2].empty());
    CHECK(x.linkedFunctions == std::vector<std::string>{"rt_alpha_lite"});
    CHECK(x.indirectCommandBuffers);
    CHECK(x.imageblockSampleLength == 56u);
    REQUIRE(x.constantCount == 1u);
    CHECK(x.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(x.allowsFlexibleFallback(true));
    // A feature union and ticket 24's routed bits: constant 28 = 7 | 8 = 15, constant 22 = the lobe union (14a's L1 / L2 values).
    const pipe::PipelineDesc f = transparencyLitRtMeshDesc(MATERIAL_FEATURE_SPECULAR_IOR, 7u);
    REQUIRE(f.constantCount == 2u);
    CHECK(f.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 15});
    CHECK(f.constants[1] == pipe::FunctionConstant{22, pipe::ConstantType::UInt, 1});
    // Every other field is the lit descriptor's: the RT descriptor with its fragment renamed back and no linked function has the lit
    // descriptor's canonical string (code under test on both sides; the label is not part of the key).
    pipe::PipelineDesc backMesh = transparencyLitRtMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 3u);
    backMesh.functions[2] = "transparency_lit_fs";
    backMesh.linkedFunctions.clear();
    CHECK(pipe::canonicalString(backMesh) == pipe::canonicalString(transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT, 3u)));
    pipe::PipelineDesc backIndexed = transparencyLitRtIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 3u);
    backIndexed.functions[1] = "transparency_lit_fs";
    backIndexed.linkedFunctions.clear();
    CHECK(pipe::canonicalString(backIndexed) == pipe::canonicalString(transparencyLitIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 3u)));
    // Controls (code under test): the linked function alone selects another pipeline (the key hashes it for mesh and render kinds);
    // the RT pair and the lit pair never share a key.
    pipe::PipelineDesc unlinked = transparencyLitRtMeshDesc(0u);
    unlinked.linkedFunctions.clear();
    CHECK(pipe::pipelineKey(unlinked) != pipe::pipelineKey(m));
    CHECK(pipe::pipelineKey(m) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    CHECK(pipe::pipelineKey(x) != pipe::pipelineKey(transparencyLitIndexedDesc(0u)));
    // A suffix of the lit fragment is kept (a later `_vc` twin, ticket 14b): the rename touches the prefix only.
    pipe::PipelineDesc vc = transparencyLitMeshDesc(0u);
    vc.functions[2] = "transparency_lit_fs_vc";
    CHECK(transparencyLitRtDesc(vc, "Transparency lit rt").functions[2] == "transparency_lit_rt_fs_vc");
    // 14b's vertex-colour marker (0x40000000, FEATURE_UNION_VERTEX_COLOR): the RT pair inherits servedDesc's _vc stages and
    // VERTEX_COLOR (27) = 1 (14b's report "Frozen for 14b1 / 15a"; 14b's V2 values), the fragment renamed to its RT _vc twin.
    const pipe::PipelineDesc mvc = transparencyLitRtMeshDesc(0x40000000u);
    CHECK(mvc.label == "Transparency lit rt");
    CHECK(mvc.functions[0] == "transparency_object");
    CHECK(mvc.functions[1] == "transparency_mesh_vc");
    CHECK(mvc.functions[2] == "transparency_lit_rt_fs_vc");
    CHECK(mvc.linkedFunctions == std::vector<std::string>{"rt_alpha_lite"});
    REQUIRE(mvc.constantCount == 2u);
    CHECK(mvc.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK(mvc.constants[1] == pipe::FunctionConstant{27, pipe::ConstantType::UInt, 1});
    const pipe::PipelineDesc xvc = transparencyLitRtIndexedDesc(0x40000000u);
    CHECK(xvc.label == "Transparency lit rt indexed");
    CHECK(xvc.functions[0] == "transparency_vs_vc");
    CHECK(xvc.functions[1] == "transparency_lit_rt_fs_vc");
    CHECK(xvc.functions[2].empty());
    CHECK(xvc.linkedFunctions == std::vector<std::string>{"rt_alpha_lite"});
    REQUIRE(xvc.constantCount == 2u);
    CHECK(xvc.constants[1] == pipe::FunctionConstant{27, pipe::ConstantType::UInt, 1});
    // Control (code under test): renamed back and unlinked, the _vc RT descriptor is 14b's _vc lit descriptor.
    pipe::PipelineDesc backVc = transparencyLitRtIndexedDesc(0x40000000u);
    backVc.functions[1] = "transparency_lit_fs_vc";
    backVc.linkedFunctions.clear();
    CHECK(pipe::canonicalString(backVc) == pipe::canonicalString(transparencyLitIndexedDesc(0x40000000u)));
}

TEST_CASE("F16 15a R2: the sun-ray bit of the parameter word and the visibility control") {
    TransparencyFrameParams f;
    f.width               = 1280;
    f.height              = 720;
    f.regionWidth         = 1280;
    f.regionHeight        = 720;
    f.sunIndex            = 0;
    f.sunAngularRadius    = 0.00465f;
    f.sunRay              = true;
    f.shadowParamsAddress = 0x10000u; // bound at TF_SHADOW by the module, never part of the word
    GPUTransparencyParams e{};
    e.width            = 1280;
    e.height           = 720;
    e.regionWidth      = 1280;
    e.regionHeight     = 720;
    e.rows             = 4;
    e.flags            = 1; // TRANSPARENCY_PARAM_SUN_RT (ticket 02)
    e.lightLimit       = 8;
    e.sunIndex         = 0;
    e.sunAngularRadius = 0.00465f;
    const GPUTransparencyParams p = transparencyLitParams(transparencyParams(f), f, 0u);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // --debug-transparency-corrupt visibility (4, ticket 03): the bit is cleared, the corrupt word carried (LIT-2's control).
    f.corrupt  = 4;
    e.flags    = 0;
    e.corrupt  = 4;
    const GPUTransparencyParams v = transparencyLitParams(transparencyParams(f), f, 0u);
    CHECK(std::memcmp(&v, &e, sizeof v) == 0);
    // The sun switch of 14a (3) keeps the bit; the physical-GI copy composes with it.
    f.corrupt    = 3;
    f.physicalGI = true;
    CHECK(transparencyLitParams(transparencyParams(f), f, 0u).flags == 129u);
    // Control (code under test): without the sun ray the bit is clear (the lit pair, 14a's word).
    f.sunRay     = false;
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

struct TraceGraph {
    rg::AccelerationStructureRef tlas;
    rg::BufferRef data;
};

// The stand-in frame of R3: the scene data (compute), "RT TLAS" (the build writes the TLAS at the AS stage), the opaque raster pass
// (depth), a compute pass that creates the HDR, the Transparency passes with or without the RT pair's trace reads (the TLAS and the
// scene data at Fragment, the reads AccelerationStructures::declareTraceReads makes), and a post pass.
TraceGraph buildTraceGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool trace) {
    TraceGraph s;
    rg::TextureRef depth;
    rg::TextureRef hdr;
    s.tlas = g.importAccelerationStructure("RT TLAS", 8192, rg::ImportPerFrame);
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("RT TLAS", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageAccelerationStructure);
        s.tlas = b.write(s.tlas, rg::Usage::ShaderWrite, rg::StageAccelerationStructure);
    }, {});
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        depth = b.writeDepth(depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(s.data, rg::Usage::ShaderRead, rg::StageVertex);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(depth, rg::Usage::ShaderRead, rg::StageDispatch);
        hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData = s.data;
    if (trace) {
        const rg::AccelerationStructureRef tlas = s.tlas;
        const rg::BufferRef data                = s.data;
        draw.traceReads = [tlas, data](rg::PassBuilder& b) {
            b.read(tlas, rg::Usage::ShaderRead, rg::StageFragment);
            b.read(data, rg::Usage::ShaderRead, rg::StageFragment);
        };
    }
    const TransparencyGraphRefs refs = addTransparencyPasses(g, state, hdr, depth, {}, {}, draw);
    const rg::TextureRef finalHdr    = refs.hdr.valid() ? refs.hdr : hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// The reads of the Transparency pass on `resource` whose stages are exactly `stages`.
u32 readsAt(const rg::PassNode& pass, u32 resource, rg::Stages stages) {
    u32 n = 0;
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource && a.usage == rg::Usage::ShaderRead && a.stages == stages) ++n;
    return n;
}

// Some barrier of the compiled frame waits for the AS build and releases the Fragment stage.
bool fragmentWaitsForTheBuild(const rg::CompiledGraph& c) {
    for (const rg::PassBarriers& pb : c.barriers)
        for (const rg::Barrier& b : pb.barriers)
            if ((b.afterStages & rg::StageAccelerationStructure) != 0 && (b.beforeStages & rg::StageFragment) != 0) return true;
    return false;
}

} // namespace

TEST_CASE("F16 15a R3: the trace reads of the RT pair are declared at the Fragment stage of the Transparency pass") {
    StateUnderTest state;
    state.update(presentFacts());
    REQUIRE(state.present());
    rg::RenderGraph g;
    const TraceGraph s = buildTraceGraph(g, state, true);
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int raster = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    CHECK(readsAt(t, s.tlas.resource, rg::StageFragment) == 1u);
    CHECK(readsAt(t, s.data.resource, rg::StageFragment) == 1u); // the scene data a second time, at Fragment only (accepted)
    CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_object", "transparency_mesh",
                                                       "transparency_lit_rt_fs", "transparency_vs", "transparency_fullscreen_vs",
                                                       "transparency_resolve_fs"});
    CHECK(fragmentWaitsForTheBuild(c));
    // Control (code under test): without the trace reads the pass reads no TLAS and no barrier waits for the build at Fragment.
    rg::RenderGraph g2;
    const TraceGraph s2 = buildTraceGraph(g2, state, false);
    const rg::CompiledGraph c2 = rg::compile(g2);
    REQUIRE(c2.ok);
    const int raster2 = passIndex(g2, "Transparency");
    REQUIRE(raster2 >= 0);
    const rg::PassNode& t2 = g2.passes()[static_cast<size_t>(raster2)];
    CHECK(readsAt(t2, s2.tlas.resource, rg::StageFragment) == 0u);
    CHECK_FALSE(fragmentWaitsForTheBuild(c2));
    CHECK(t2.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_fullscreen_vs", "transparency_resolve_fs"});
}

// ===== P: the source scans ========================================================================================================

namespace {

const char* const LIT_FS_HEAD    = "fragmentOitOuttransparency_lit_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){";
const char* const LIT_FS_VC_HEAD = "fragmentOitOuttransparency_lit_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){";
const char* const RT_FS_HEAD =
    "fragmentOitOuttransparency_lit_rt_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut),"
    "constdeviceGPUInstance*instances[[buffer(MR_INSTANCES)]],instance_acceleration_structuretlas[[buffer(TF_TLAS)]],"
    "intersection_function_table<triangle_data,instancing>ift[[buffer(TF_IFT)]]){";
const char* const RT_FS_VC_HEAD =
    "fragmentOitOuttransparency_lit_rt_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC),"
    "constdeviceGPUInstance*instances[[buffer(MR_INSTANCES)]],instance_acceleration_structuretlas[[buffer(TF_TLAS)]],"
    "intersection_function_table<triangle_data,instancing>ift[[buffer(TF_IFT)]]){";
const char* const VC_STAGE_IN = "structTransparencyVertexOutVC{";
const char* const RAY_HEAD =
    "staticfloattransparencySunVisibility(float3worldPos,float3dpdx,float3dpdy,float3shadingNormal,constantGPUShadowParams&shadow,"
    "instance_acceleration_structuretlas,intersection_function_table<triangle_data,instancing>ift,constdeviceGPUInstance*instances){";
// The ray (the brief's item S1): the opaque kernel's origin rule (shadow_sun_rt), the sun centre, the lite any-hit ray.
const char* const RAY_BODY =
    "if((shadow.flags&SHADOW_FLAG_LIGHT_VALID)==0u)return1.0f;"
    "constfloat3towardSun=normalize(float3(shadow.lightDirection[0],shadow.lightDirection[1],shadow.lightDirection[2]));"
    "float3normal=cross(dpdx,dpdy);if(dot(normal,normal)<1e-20f)normal=shadingNormal;normal=normalize(normal);"
    "if(dot(normal,towardSun)<0.0f)normal=-normal;constfloat3origin=rtOffsetRay(worldPos,normal);GPURtRayray{};"
    "ray.ox=origin.x;ray.oy=origin.y;ray.oz=origin.z;ray.tmin=0.0f;ray.dx=towardSun.x;ray.dy=towardSun.y;ray.dz=towardSun.z;"
    "ray.tmax=shadow.maxTraceDistance;ray.mask=RT_MASK_SHADOW;ray.type=RT_PROBE_SHADOW;ray.coneWidth=0.0f;RtPayloadLitepayload{};"
    "constGPURtHithit=rtTrace(ray,tlas,ift,instances,shadow.slotCount,payload);returnhit.hit!=0u?0.0f:1.0f;";
// The three edits that turn transparency_lit_fs's body into transparency_lit_rt_fs's, and 14b's transparency_lit_fs_vc's into
// transparency_lit_rt_fs_vc's (the brief's item S1): the visibility right after the facing discard.
const char* const EDIT_DPDX_FROM = "constfloat2uvDy=footprint.uvDy;"; // F16.43 decision C: the helper's derivatives
const char* const EDIT_DPDX_TO   =
    "constfloat2uvDy=footprint.uvDy;constfloat3dpdx=dfdx(in.worldPos);constfloat3dpdy=dfdy(in.worldPos);";
const char* const EDIT_VIS_FROM  = "&&!front)discard_fragment();";
const char* const EDIT_VIS_TO =
    "&&!front)discard_fragment();constfloatsunVisibility=(p.flags&TRANSPARENCY_PARAM_SUN_RT)!=0u?transparencySunVisibility(in.worldPos,"
    "dpdx,dpdy,in.normal,shadow,tlas,ift,instances):1.0f;";
const char* const EDIT_SHADE_FROM = "textures,false,float3(1.0f),p.sunIndex,";
const char* const EDIT_SHADE_TO   = "textures,false,float3(sunVisibility),p.sunIndex,";

// A base fragment's body with the three edits; empty when an edit's anchor is not there exactly once.
std::string rtTwinBody(const std::string& baseModule, const char* baseHead) {
    std::string body = bodyAfter(baseModule, baseHead);
    if (body.empty() || countOf(body, EDIT_DPDX_FROM) != 1 || countOf(body, EDIT_VIS_FROM) != 1 || countOf(body, EDIT_SHADE_FROM) != 1)
        return {};
    body = replaceOnce(body, EDIT_DPDX_FROM, EDIT_DPDX_TO);
    body = replaceOnce(body, EDIT_VIS_FROM, EDIT_VIS_TO);
    return replaceOnce(body, EDIT_SHADE_FROM, EDIT_SHADE_TO);
}

// P1: each RT body is its base body with the three edits (14a's and 14b's modules are read live: a change of transparency_lit_fs or
// transparency_lit_fs_vc breaks this pin until the RT twin follows); the _vc stage-in is 14b's struct member for member; the ray
// function's body.
bool rtModuleOk(const std::string& rtModule, const std::string& litModule, const std::string& vcModule) {
    const std::string expected   = rtTwinBody(litModule, LIT_FS_HEAD);
    const std::string expectedVc = rtTwinBody(vcModule, LIT_FS_VC_HEAD);
    const std::string stageIn    = bodyAfter(vcModule, VC_STAGE_IN);
    return !expected.empty() && !expectedVc.empty() && !stageIn.empty() && countOf(rtModule, RT_FS_HEAD) == 1 &&
           bodyAfter(rtModule, RT_FS_HEAD) == expected && countOf(rtModule, RT_FS_VC_HEAD) == 1 &&
           bodyAfter(rtModule, RT_FS_VC_HEAD) == expectedVc && countOf(rtModule, VC_STAGE_IN) == 1 &&
           bodyAfter(rtModule, VC_STAGE_IN) == stageIn && countOf(rtModule, RAY_HEAD) == 1 && bodyAfter(rtModule, RAY_HEAD) == RAY_BODY;
}

// P2: each entry's parameters: 14a's frozen signature (on 14b's _vc stage-in for the twin), then the instances (rtTrace's argument),
// the TLAS and the table at 02's slots.
bool rtSignatureOk(const std::string& rtModule) {
    return countOf(rtModule, RT_FS_HEAD) == 1 && countOf(rtModule, RT_FS_VC_HEAD) == 1 && countOf(rtModule, "[[buffer(TF_TLAS)]]") == 2 &&
           countOf(rtModule, "[[buffer(TF_IFT)]]") == 2 && countOf(rtModule, "[[buffer(MR_INSTANCES)]]") == 2;
}

// P3: preprocessor lines and counted tokens of the module (raw text).
bool rtModuleScanOk(const std::string& raw) {
    const std::vector<std::string> expected = {"#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1", // F16 ticket 26
                                               "#pragma clang diagnostic push", "#pragma clang diagnostic ignored \"-Wunused-function\"",
                                               "#include \"material_shading.h\"", "#include \"rt_common.h\"",
                                               "#pragma clang diagnostic pop", "#include \"transparency_shading.h\""};
    if (directiveLines(raw, false) != expected) return false;
    const std::string s = stripNonCode(raw);
    if (countIdent(s, "fragment") != 2 || countIdent(s, "vertex") != 0 || countIdent(s, "kernel") != 0) return false;
    if (countIdent(s, "struct") != 1 || countOf(s, "[[mesh]]") != 0 || countOf(s, "[[object]]") != 0) return false;
    if (countIdent(s, "for") != 2 || countIdent(s, "while") != 0 || countIdent(s, "do") != 0) return false;
    if (countOf(s, "discard_fragment()") != 6 || countOf(s, "oitInsert(") != 2 || countIdent(s, "constant") != 2) return false;
    if (countIdent(s, "RtPayloadLite") != 1 || countIdent(s, "RtPayload") != 0) return false;
    for (const char* token : {"RT_PROBE_SHADOW_TRANSMITTED", "shadowSolarSample", "shadowUniform", "lightDirection[3]", "raster_order_group",
                              "threadgroup_barrier", "PHOSPHOR_EXACT_MODULE", "PHOSPHOR_DECAL_MODULE", "PHOSPHOR_ANISO_TABLE_DATA"})
        if (raw.find(token) != std::string::npos) return false;
    return true;
}

const char* const LINK_HEAD = "MTL4::StaticLinkingDescriptor*fragmentLinking(constpipe::PipelineDesc&desc,MTL::Library*library){";
const char* const LINK_BODY =
    "if(desc.linkedFunctions.empty())returnnullptr;std::vector<NS::Object*>functions;functions.reserve(desc.linkedFunctions.size());"
    "for(constauto&name:desc.linkedFunctions)functions.push_back(desc.constantCount?functionDescriptor(name,desc,library):"
    "libraryFunctionDescriptor(name,library));auto*link=MTL4::StaticLinkingDescriptor::alloc()->init();"
    "link->setFunctionDescriptors(NS::Array::array(functions.data(),functions.size()));"
    "for(auto*function:functions)function->release();returnlink;";
const char* const LINK_USE =
    "if(MTL4::StaticLinkingDescriptor*link=fragmentLinking(desc,library)){d->setFragmentStaticLinkingDescriptor(link);link->release();}";
const char* const RESOLVE_HEAD =
    "voidPipelineCache::resolve(pipe::PipelineHandlehandle,constpipe::PipelineDesc&desc,u32generation,MTL::Library*library,"
    "boolallowFallback){";

// P4: the cache links the fragment stage of mesh and render pipelines with the compute rule and never archives a linked pipeline;
// SPECULAR_MS reaches the RT fragment.
bool cacheOk(const std::string& code, const std::string& raw) {
    if (countOf(code, LINK_HEAD) != 1 || bodyAfter(code, LINK_HEAD) != LINK_BODY) return false;
    if (countOf(code, LINK_USE) != 2 || countOf(code, "setFragmentStaticLinkingDescriptor(") != 2) return false;
    const std::string mesh = bodyAfter(code, "if(desc.kind==pipe::PipelineKind::Mesh){");
    if (!inOrderOnce(mesh, {"d->setFragmentFunctionDescriptor(fs);", "fs->release();", LINK_USE, "setColorOutputs(d->colorAttachments(),desc);"}))
        return false;
    const size_t render = code.find("MTL4::RenderPipelineDescriptor*d=MTL4::RenderPipelineDescriptor::alloc()->init();");
    if (render == std::string::npos) return false;
    const std::string tail = code.substr(render, code.find("returnd;", render) - render);
    if (!inOrderOnce(tail, {"d->setFragmentFunctionDescriptor(fs);", "fs->release();", LINK_USE, "setColorOutputs(d->colorAttachments(),desc);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, RESOLVE_HEAD),
                     {"constboollinkedCompute=desc.kind==pipe::PipelineKind::Compute&&!desc.linkedFunctions.empty();",
                      "constboollinked=!desc.linkedFunctions.empty();", "if(serializer_||linked)done.archive=pipe::ArchiveOutcome::NotTried;",
                      "if(linkedCompute)LOG_INFO(", "if(linked&&!linkedCompute)LOG_INFO(", "if(archive_&&!options_.fallbackOnly&&!linked){"}))
        return false;
    const std::string head = "static constexpr const char* names[] = {";
    const size_t at        = raw.find(head);
    if (at == std::string::npos || countOf(raw, head) != 1) return false;
    const size_t end = raw.find("};", at);
    return end != std::string::npos && countOf(raw.substr(at, end - at), "\"transparency_lit_rt_fs\"") == 1 &&
           countOf(raw, "\"transparency_lit_rt_fs\"") == 1;
}

// P5: the module's five statements: the shadow parameters every frame, the trace reads while present (after ticket 33b's drawn import),
// the bindings of both draws after 14a's (the mesh draw's right after it), the per-slot tables from bindFrame after the slot's buffers.
bool moduleOk(const std::string& code) {
    if (countOf(bodyAfter(code, "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){"),
                "paramsAddress_=present()?lighting::upload(context_,prepareLights(word)):0;shadowParams_=params.shadowParamsAddress;") != 1)
        return false;
    if (!inOrderOnce(bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                     "rg::TextureRefdepth,constTransparencyDrawRefs&draw){"),
                     {"countersRef_=reads.counters;", "particleDrawnRef_=reads.particleDrawn;declareSunRayReads(reads);",
                      "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(rasterTable_);bindSunRaySlots(rasterTable_,false);", "enc->setRenderPipelineState(lit);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(indexedTable_);", "bindSunRaySlots(indexedTable_,true);", "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){"),
                     {"if(!present())return;", "executor.bindBuffer(countersRef_,counters_[slot]);prepareSunRay(slot);"}))
        return false;
    return countOf(code, "bindSunRaySlots(") == 2 && countOf(code, "prepareSunRay(") == 1 && countOf(code, "declareSunRayReads(") == 1 &&
           countOf(code, "shadowParams_=") == 1;
}

const char* const REQUEST_SELECT =
    "if(sunRay()){pair.mesh=pipelines_.request(transparencyLitRtMeshDesc(litMask_,listBits_),loading);"
    "pair.indexed=pipelines_.request(transparencyLitRtIndexedDesc(litMask_,listBits_),loading);}"
    "else{pair.mesh=pipelines_.request(transparencyLitMeshDesc(litMask_,listBits_),loading);"
    "pair.indexed=pipelines_.request(transparencyLitIndexedDesc(litMask_,listBits_),loading);}";
const char* const PREWARM_SELECT =
    "if(sunRay()){pair.mesh=pipelines_.request(transparencyLitRtMeshDesc(mask,listBits));"
    "pair.indexed=pipelines_.request(transparencyLitRtIndexedDesc(mask,listBits));}"
    "else{pair.mesh=pipelines_.request(transparencyLitMeshDesc(mask,listBits));"
    "pair.indexed=pipelines_.request(transparencyLitIndexedDesc(mask,listBits));}";
// F16.46 (WP UNION): the pair the frame draws (servedLitPipelines: a final superset while the exact pair compiles after a union shrink).
const char* const CREATE_BODY =
    "if(rt_==nullptr)return;constLitPipelines*pair=servedLitPipelines();"
    "if(pair==nullptr||pipelines_.render(pair->mesh)==nullptr||pipelines_.render(pair->indexed)==nullptr)return;"
    "if(!rtMesh_)rtMesh_=std::make_unique<RtRenderConsumer>(context_,pipelines_,*rt_);"
    "if(!rtIndexed_)rtIndexed_=std::make_unique<RtRenderConsumer>(context_,pipelines_,*rt_);"
    "rtMesh_->createTables(pair->mesh);rtIndexed_->createTables(pair->indexed);";
const char* const PREPARE_BODY =
    "if(rt_==nullptr||!drawEncoded())return;createSunRayTables();constLitPipelines*pair=servedLitPipelines();"
    "if(pair==nullptr||!rtMesh_||!rtIndexed_)throwstd::logic_error();rtMesh_->prepare(slot,pair->mesh);"
    "rtIndexed_->prepare(slot,pair->indexed);";
const char* const BIND_BODY =
    "if(rt_==nullptr)return;constRtRenderConsumer*consumer=indexed?rtIndexed_.get():rtMesh_.get();"
    "if(table==nullptr||consumer==nullptr||shadowParams_==0)throwstd::logic_error();table->setAddress(shadowParams_,TF_SHADOW);"
    "consumer->bind(table,TF_TLAS,TF_IFT);";
const char* const READS_BODY =
    "if(rt_==nullptr||!present()||!rt_->active())return;constAccelerationStructures*rt=rt_;"
    "reads.traceReads=[rt](rg::PassBuilder&b){rt->declareTraceReads(b,rg::StageFragment);};";

// P6: requestLit and 22's prewarmLit select the RT pair while the sun ray is on, requestLit ends by creating its tables; the RT
// translation unit; the header's switch and members.
bool hostOk(const std::string& lit, const std::string& rt, const std::string& header) {
    const std::string request = bodyAfter(lit, "voidTransparencyPasses::requestLit(boolloading,u32featureUnion){");
    if (!inOrderOnce(request, {"pair.bits=listBits_;", REQUEST_SELECT, "lit_.push_back(pair);",
                               "if(burst_&&loading)pipelines_.waitReady(burstMesh_);createSunRayTables();"}))
        return false;
    if (!inOrderOnce(bodyAfter(lit, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){"),
                     {"pair.bits=listBits;", PREWARM_SELECT, "lit_.push_back(pair);"}))
        return false;
    if (countOf(lit, "createSunRayTables();") != 1) return false;
    if (bodyAfter(rt, "voidTransparencyPasses::createSunRayTables(){") != CREATE_BODY) return false;
    if (bodyAfter(rt, "voidTransparencyPasses::prepareSunRay(u32slot){") != PREPARE_BODY) return false;
    if (bodyAfter(rt, "voidTransparencyPasses::bindSunRaySlots(MTL4::ArgumentTable*table,boolindexed)const{") != BIND_BODY) return false;
    if (bodyAfter(rt, "voidTransparencyPasses::declareSunRayReads(TransparencyDrawRefs&reads)const{") != READS_BODY) return false;
    return eachOnce(header, {"voidsetSunRaySource(AccelerationStructures*rt){rt_=rt;}", "boolsunRay()const{returnrt_!=nullptr;}",
                             "voidcreateSunRayTables();", "AccelerationStructures*rt_=nullptr;", "MTL::GPUAddressshadowParams_=0;",
                             "std::unique_ptr<RtRenderConsumer>rtMesh_;", "std::unique_ptr<RtRenderConsumer>rtIndexed_;"});
}

// F16 R7 (third review): the tables of every pipeline seen in the cache generation are kept (the pattern of RtConsumer).
const char* const RENDER_TABLE_OF_HEAD = "MTL::IntersectionFunctionTable*RtRenderConsumer::tableOf(u32slot,MTL::RenderPipelineState*pipeline)const{";
const char* const RENDER_TABLE_OF_BODY = "for(constauto&t:tables_.at(slot))if(t.pipeline==pipeline)returnt.table;returnnullptr;";
const char* const RENDER_CREATE_BODY =
    "auto*pipeline=pipelines_.render(handle);if(!pipeline)throwstd::runtime_error();if(generation_!=pipelines_.generation()){"
    "for(auto&list:tables_){for(auto&t:list)context_.memory().release(t.table,MemoryCategory::RayTracing);list.clear();}"
    "current_.fill(nullptr);generation_=pipelines_.generation();}for(u32s=0;s<tables_.size();++s){if(tableOf(s,pipeline))continue;"
    "auto*function=pipeline->functionHandle(NS::String::string(,NS::UTF8StringEncoding),MTL::RenderStageFragment);"
    "if(!function)throwstd::runtime_error();auto*created=context_.memory().newIntersectionFunctionTable(pipeline,MTL::RenderStageFragment,1,"
    "MemoryCategory::RayTracing,);if(!created)throwstd::runtime_error();created->setFunction(function,0);"
    "tables_[s].push_back({created,pipeline});}";
const char* const RENDER_PREPARE_BODY =
    "slot_=slot;auto*table=generation_==pipelines_.generation()?tableOf(slot,pipelines_.render(handle)):nullptr;"
    "if(!table)throwstd::logic_error();current_[slot]=table;"
    "constautor=rt_.traceResources(slot);if(!r.tlas||!r.params)throwstd::logic_error();"
    "table->setBuffer(r.materials,0,0);table->setBuffer(r.textures,0,1);table->setBuffer(r.vertices,0,2);"
    "table->setBuffer(r.indices,0,3);table->setBuffer(r.instances,0,4);table->setBuffer(r.meshes,0,5);"
    "table->setBuffer(r.params,0,6);table->setBuffer(r.extensions,0,7);";
const char* const RENDER_BIND_BODY =
    "constautor=rt_.traceResources(slot_);if(!r.tlas||!current_[slot_])throwstd::logic_error();"
    "table->setResource(r.tlas->gpuResourceID(),asBinding);table->setResource(current_[slot_]->gpuResourceID(),iftBinding);";
const char* const MEMORY_HEAD =
    "MTL::IntersectionFunctionTable*GpuMemory::newIntersectionFunctionTable(MTL::RenderPipelineState*pipeline,MTL::RenderStagesstage,"
    "u32count,MemoryCategorycategory,constchar*label){";
const char* const MEMORY_BODY =
    "auto*descriptor=MTL::IntersectionFunctionTableDescriptor::alloc()->init();descriptor->setFunctionCount(count);"
    "auto*table=pipeline->newIntersectionFunctionTable(descriptor,stage);descriptor->release();if(!table)returnnullptr;"
    "table->setLabel(str(label));context_.makeResident(table,residencyClass(category));account(table,category);returntable;";

// P7: the render consumer (the F16-S5 sequence: every slot's table at createTables, the buffers at prepare) and the render overload of
// GpuMemory's table.
bool consumerOk(const std::string& consumer, const std::string& rawConsumer, const std::string& memory, const std::string& memoryHeader) {
    if (countOf(consumer, RENDER_TABLE_OF_HEAD) != 1 || bodyAfter(consumer, RENDER_TABLE_OF_HEAD) != RENDER_TABLE_OF_BODY) return false;
    if (bodyAfter(consumer, "voidRtRenderConsumer::createTables(pipe::PipelineHandlehandle){") != RENDER_CREATE_BODY) return false;
    if (bodyAfter(consumer, "voidRtRenderConsumer::prepare(u32slot,pipe::PipelineHandlehandle){") != RENDER_PREPARE_BODY) return false;
    if (bodyAfter(consumer, "voidRtRenderConsumer::bind(MTL4::ArgumentTable*table,u32asBinding,u32iftBinding)const{") != RENDER_BIND_BODY)
        return false;
    if (countOf(rawConsumer, "NS::String::string(\"rt_alpha_lite\", NS::UTF8StringEncoding), MTL::RenderStageFragment)") != 1) return false;
    if (countOf(memory, MEMORY_HEAD) != 1 || bodyAfter(memory, MEMORY_HEAD) != MEMORY_BODY) return false;
    return countOf(memoryHeader, "MTL::IntersectionFunctionTable*newIntersectionFunctionTable(MTL::RenderPipelineState*pipeline,"
                                 "MTL::RenderStagesstage,u32count,MemoryCategorycategory,constchar*label);") == 1;
}

const char* const TRACE_HEAD = "voidAccelerationStructures::declareTraceReads(rg::PassBuilder&b,rg::Stagesstages)const{";
const char* const TRACE_BODY =
    "usingnamespacerg;if(!impl_->enabled||!impl_->tlas.valid())throwstd::logic_error();b.read(impl_->tlas,Usage::ShaderRead,stages);"
    "for(autoref:impl_->blasRefs)if(ref.valid())b.read(ref,Usage::ShaderRead,stages);"
    "b.read(impl_->renderer.dataRef(),Usage::ShaderRead,stages);b.read(impl_->vertexRef,Usage::ShaderRead,stages);"
    "b.read(impl_->indexRef,Usage::ShaderRead,stages);b.read(impl_->meshTableRef,Usage::ShaderRead,stages);";

// P8: the trace reads take the consumer's stages (default Dispatch: every existing caller unchanged); the lane sets the source once
// and hands the shadow parameters and the switch over every frame.
bool traceAndLaneOk(const std::string& rtCode, const std::string& rtHeader, const std::string& lane) {
    if (countOf(rtCode, TRACE_HEAD) != 1 || bodyAfter(rtCode, TRACE_HEAD) != TRACE_BODY) return false;
    if (countOf(rtHeader, "voiddeclareTraceReads(rg::PassBuilder&,rg::Stagesstages=rg::StageDispatch)const;") != 1) return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::initF16Oit(){"),
                     {"if(transparency_)transparency_->setIndexedSource(renderer_.get());",
                      "if(transparency_&&options_.shadows!=ShadowMode::Off)transparency_->setSunRaySource(rt_.get());"}))
        return false;
    return inOrderOnce(bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){"),
                       {"if(shadows_&&visibility_){", "params.shadowParamsAddress=shadows_->readResources().params;}",
                        "params.sunRay=transparency_->sunRay();", "transparency_->prepareFrame(facts,params);"});
}

} // namespace

TEST_CASE("F16 15a P1: transparency_lit_rt_fs and its _vc twin are 14a's and 14b's lit fragments with one lite sun ray") {
    const std::string rt  = codeOf("shaders/transparency_lit_rt.metal");
    const std::string lit = codeOf("shaders/transparency_lit.metal");
    const std::string vc  = codeOf("shaders/transparency_lit_vc.metal");
    REQUIRE(rt.find("transparency_lit_rt_fs(") != std::string::npos);
    CHECK(rtModuleOk(rt, lit, vc));
    // Canaries: the visibility not applied (the first fragment, transparency_lit_rt_fs); the origin not turned towards the sun (acne);
    // no offset; a primary ray (no any-hit).
    REQUIRE(countOf(rt, "float3(sunVisibility)") == 2);
    CHECK_FALSE(rtModuleOk(replaceOnce(rt, "float3(sunVisibility)", "float3(1.0f)"), lit, vc));
    CHECK_FALSE(rtModuleOk(damage(rt, "if(dot(normal,towardSun)<0.0f)normal=-normal;", ""), lit, vc));
    CHECK_FALSE(rtModuleOk(damage(rt, "rtOffsetRay(worldPos,normal)", "worldPos"), lit, vc));
    CHECK_FALSE(rtModuleOk(damage(rt, "ray.type=RT_PROBE_SHADOW;", "ray.type=RT_PROBE_PRIMARY;"), lit, vc));
    // Canaries of the _vc twin: the colour not handed over; its stage-in drifting from 14b's.
    CHECK_FALSE(rtModuleOk(damage(rt, "surface.vertexColor=in.color;", ""), lit, vc));
    CHECK_FALSE(rtModuleOk(damage(rt, "uintmirrored[[flat]];", "uintmirrored;"), lit, vc));
    // Canaries: 14a's or 14b's fragment changed without its RT twin, 14b's stage-in changed without the copy (kept in step).
    CHECK_FALSE(rtModuleOk(rt, damage(lit, "skew=skew*1.0001f+0.25f;", "skew=skew*1.0002f+0.25f;"), vc));
    CHECK_FALSE(rtModuleOk(rt, lit, damage(vc, "surface.vertexColor=in.color;", "surface.vertexColor=in.color*2.0f;")));
    CHECK_FALSE(rtModuleOk(rt, lit, damage(vc, "floatvolumeScale[[flat]];float4color;}", "floatvolumeScale[[flat]];float4color;uintpad;}")));
}

TEST_CASE("F16 15a P2: the RT entry takes 14a's signature, the instances, the TLAS and the table at 02's slots") {
    const std::string rt = codeOf("shaders/transparency_lit_rt.metal");
    REQUIRE(rt.find("transparency_lit_rt_fs(") != std::string::npos);
    CHECK(rtSignatureOk(rt));
    REQUIRE(countOf(rt, "ift[[buffer(TF_IFT)]]") == 2);
    CHECK_FALSE(rtSignatureOk(replaceOnce(rt, "ift[[buffer(TF_IFT)]]", "ift[[buffer(TF_TLAS)]]")));
    REQUIRE(countOf(rt, "instances[[buffer(MR_INSTANCES)]]") == 2);
    CHECK_FALSE(rtSignatureOk(replaceOnce(rt, "instances[[buffer(MR_INSTANCES)]]", "instances[[buffer(MR_VERTICES)]]")));
    CHECK_FALSE(rtSignatureOk(damage(rt, "TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)", "TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)")));
}

TEST_CASE("F16 15a P3: the RT module's preprocessor lines and counted tokens") {
    const std::string raw = repoText("shaders/transparency_lit_rt.metal");
    REQUIRE_FALSE(raw.empty());
    CHECK(rtModuleScanOk(raw));
    REQUIRE(countOf(raw, "    rows = oitInsert(rows, f);") == 2);
    CHECK_FALSE(rtModuleScanOk(replaceOnce(raw, "    rows = oitInsert(rows, f);", "#ifdef RT_GUARD\n    rows = oitInsert(rows, f);\n#endif")));
    REQUIRE(countOf(raw, "    RtPayloadLite payload{};") == 1);
    CHECK_FALSE(rtModuleScanOk(replaceOnce(raw, "    RtPayloadLite payload{};", "    RtPayload payload{};")));
    CHECK_FALSE(rtModuleScanOk(raw + "\nconstant float kRtTable[2] = {0.0f, 1.0f};\n"));
}

TEST_CASE("F16 15a P4: the cache links the fragment stage of mesh and render pipelines and never archives a linked pipeline") {
    const std::string raw  = repoText("src/platform/metal/pipeline_cache.cpp");
    const std::string code = codeOf("src/platform/metal/pipeline_cache.cpp");
    REQUIRE(code.find(LINK_HEAD) != std::string::npos);
    CHECK(cacheOk(code, raw));
    CHECK_FALSE(cacheOk(damage(code, std::string("fs->release();") + LINK_USE + "d->setMaxTotalThreadsPerMeshThreadgroup(",
                               "fs->release();d->setMaxTotalThreadsPerMeshThreadgroup("), raw));
    CHECK_FALSE(cacheOk(damage(code, std::string("fs->release();") + LINK_USE + "setColorOutputs(d->colorAttachments(),desc);if(desc.indirectCommandBuffers)",
                               "fs->release();setColorOutputs(d->colorAttachments(),desc);if(desc.indirectCommandBuffers)"), raw));
    CHECK_FALSE(cacheOk(damage(code, "if(archive_&&!options_.fallbackOnly&&!linked){", "if(archive_&&!options_.fallbackOnly&&!linkedCompute){"), raw));
    CHECK_FALSE(cacheOk(damage(code, std::string(LINK_HEAD) + "if(desc.linkedFunctions.empty())returnnullptr;",
                               std::string(LINK_HEAD) + "returnnullptr;"), raw));
    REQUIRE(countOf(raw, ", \"transparency_lit_rt_fs\"") == 1);
    CHECK_FALSE(cacheOk(code, replaceOnce(raw, ", \"transparency_lit_rt_fs\"", "")));
}

TEST_CASE("F16 15a P5: the module binds the RT slots after 14a's, prepares the tables in bindFrame and declares the trace reads") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::encodeTransparentDraws(") != std::string::npos);
    CHECK(moduleOk(code));
    CHECK_FALSE(moduleOk(damage(code, "bindSunRaySlots(rasterTable_,false);", "")));
    CHECK_FALSE(moduleOk(damage(code, "bindSunRaySlots(indexedTable_,true);", "")));
    CHECK_FALSE(moduleOk(damage(damage(code, "prepareSunRay(slot);", ""), "if(!present())return;", "prepareSunRay(slot);if(!present())return;")));
    CHECK_FALSE(moduleOk(damage(code, "declareSunRayReads(reads);", "")));
    CHECK_FALSE(moduleOk(damage(code, "shadowParams_=params.shadowParamsAddress;", "")));
}

TEST_CASE("F16 15a P6: requestLit requests the RT pair while the sun ray is on; the tables, bindings and reads of the RT pair") {
    const std::string lit    = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    const std::string rt     = codeOf("src/platform/metal/transparency_passes_rt.cpp");
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    REQUIRE(rt.find("voidTransparencyPasses::prepareSunRay(") != std::string::npos);
    CHECK(hostOk(lit, rt, header));
    CHECK_FALSE(hostOk(damage(lit, "transparencyLitRtMeshDesc(litMask_,listBits_)", "transparencyLitMeshDesc(litMask_,listBits_)"), rt, header));
    // Canaries: 22's prewarm requesting the lit pair under RT (the gate would open on a pair the frame does not draw); no tables at the
    // load's wait (review F7); the tables of the burst pipeline.
    CHECK_FALSE(hostOk(damage(lit, "transparencyLitRtMeshDesc(mask,listBits)", "transparencyLitMeshDesc(mask,listBits)"), rt, header));
    CHECK_FALSE(hostOk(damage(lit, "createSunRayTables();", ""), rt, header));
    CHECK_FALSE(hostOk(lit, damage(rt, "rtMesh_->createTables(pair->mesh);", "rtMesh_->createTables(litMeshHandle());"), header));
    CHECK_FALSE(hostOk(lit, damage(rt, "rtMesh_->prepare(slot,pair->mesh);", "rtMesh_->prepare(slot,litMeshHandle());"), header));
    CHECK_FALSE(hostOk(lit, damage(rt, "table->setAddress(shadowParams_,TF_SHADOW);", ""), header));
    CHECK_FALSE(hostOk(lit, damage(rt, "rt->declareTraceReads(b,rg::StageFragment);", "rt->declareTraceReads(b);"), header));
    CHECK_FALSE(hostOk(lit, damage(rt, "||!present()||!rt_->active())return;", "||!present())return;"), header));
    CHECK_FALSE(hostOk(lit, rt, damage(header, "boolsunRay()const{returnrt_!=nullptr;}", "boolsunRay()const{returnfalse;}")));
}

TEST_CASE("F16 15a P7: the render consumer and GpuMemory's render-pipeline table") {
    const std::string consumer     = codeOf("src/platform/metal/rt_consumer.cpp");
    const std::string rawConsumer  = repoText("src/platform/metal/rt_consumer.cpp");
    const std::string memory       = codeOf("src/platform/metal/gpu_memory.cpp");
    const std::string memoryHeader = codeOf("src/platform/metal/gpu_memory.h");
    REQUIRE(consumer.find("voidRtRenderConsumer::prepare(") != std::string::npos);
    CHECK(consumerOk(consumer, rawConsumer, memory, memoryHeader));
    // Canaries: no table recreation after a shader reload (the generation); a prepare on stale tables; one table set per slot; the
    // table of the vertex stage.
    CHECK_FALSE(consumerOk(damage(consumer, "pipelines_.render(handle);if(!pipeline)throwstd::runtime_error();if(generation_!=pipelines_.generation()){",
                                  "pipelines_.render(handle);if(!pipeline)throwstd::runtime_error();if(false){"),
                           rawConsumer, memory, memoryHeader));
    CHECK_FALSE(consumerOk(damage(consumer, "auto*table=generation_==pipelines_.generation()?tableOf(slot,pipelines_.render(handle)):nullptr;",
                                  "auto*table=tableOf(slot,pipelines_.render(handle));"),
                           rawConsumer, memory, memoryHeader));
    // F16 R7 (third review): one table set per slot again (a pipeline change would allocate in the frame that alternates the pairs).
    CHECK_FALSE(consumerOk(damage(consumer, "if(tableOf(s,pipeline))continue;", "if(!tables_[s].empty())continue;"),
                           rawConsumer, memory, memoryHeader));
    CHECK_FALSE(consumerOk(damage(consumer, "for(constauto&t:tables_.at(slot))if(t.pipeline==pipeline)returnt.table;", "for(constauto&t:tables_.at(slot))returnt.table;"),
                           rawConsumer, memory, memoryHeader));
    CHECK_FALSE(consumerOk(damage(consumer, "MTL::RenderStageFragment,1,MemoryCategory::RayTracing,);",
                                  "MTL::RenderStageVertex,1,MemoryCategory::RayTracing,);"), rawConsumer, memory, memoryHeader));
    CHECK_FALSE(consumerOk(consumer, replaceOnce(rawConsumer, "NS::String::string(\"rt_alpha_lite\", NS::UTF8StringEncoding), MTL::RenderStageFragment)",
                                                 "NS::String::string(\"rt_alpha_generic\", NS::UTF8StringEncoding), MTL::RenderStageFragment)"),
                           memory, memoryHeader));
    CHECK_FALSE(consumerOk(consumer, rawConsumer, damage(memory, "pipeline->newIntersectionFunctionTable(descriptor,stage);",
                                                         "pipeline->newIntersectionFunctionTable(descriptor,MTL::RenderStageVertex);"),
                           memoryHeader));
}

TEST_CASE("F16 15a P8: declareTraceReads takes the consumer's stages; the lane sets the source and the frame's switch") {
    const std::string rtCode   = codeOf("src/platform/metal/acceleration_structures.cpp");
    const std::string rtHeader = codeOf("src/platform/metal/acceleration_structures.h");
    const std::string lane     = codeOf("src/app/engine_f16_oit.cpp");
    REQUIRE(rtCode.find(TRACE_HEAD) != std::string::npos);
    CHECK(traceAndLaneOk(rtCode, rtHeader, lane));
    CHECK_FALSE(traceAndLaneOk(damage(rtCode, "b.read(impl_->tlas,Usage::ShaderRead,stages);", "b.read(impl_->tlas,Usage::ShaderRead,StageDispatch);"),
                               rtHeader, lane));
    CHECK_FALSE(traceAndLaneOk(rtCode, damage(rtHeader, "rg::Stagesstages=rg::StageDispatch", "rg::Stagesstages=rg::StageFragment"), lane));
    CHECK_FALSE(traceAndLaneOk(rtCode, rtHeader, damage(lane, "if(transparency_&&options_.shadows!=ShadowMode::Off)transparency_->setSunRaySource(rt_.get());",
                                                        "if(transparency_)transparency_->setSunRaySource(rt_.get());")));
    CHECK_FALSE(traceAndLaneOk(rtCode, rtHeader, damage(lane, "params.sunRay=transparency_->sunRay();", "")));
}

// ===== F16 ticket 15a2: the two defects of 15a's correctness review ==================================================================
// C1 / C2: the RT indexed pipeline runs inside the F5 ICBs (13b's encodeIcb executes the Scene ICB for the overflow draw and the
// transparent ICB under directive S7), so both ICB descriptors set supportRayTracing in the runs that select the RT pair, and only
// there.  C3: a pending shader reload can commit between requestLit (which made the intersection function tables) and bindFrame (the
// capture frame's waitAllFinal), so prepareSunRay remakes the tables first; and the edited files without a directive pin of their own
// keep only #pragma once / #include lines (raw text).  Expected texts are typed from brief 15a2 (items 1-5).
namespace {

const char* const ICB_DESC_ALLOC = "MTL::IndirectCommandBufferDescriptor*d=MTL::IndirectCommandBufferDescriptor::alloc()->init();";
const char* const ICB_LAST_LIMIT = "d->setMaxFragmentBufferBindCount(0);";
const char* const ICB_RT_LINE    = "if(icbRayTracing_)d->setSupportRayTracing(true);";
const char* const LANE_SUN_RAY   = "if(transparency_&&options_.shadows!=ShadowMode::Off)transparency_->setSunRaySource(rt_.get());";
const char* const LANE_ICB_RT    = "if(transparency_&&renderer_&&mesh_&&transparency_->sunRay())renderer_->setIcbRayTracing(true);";
const char* const LANE_EARLY_RET = "if(options_.debugImageblock==0)return;";
const char* const FIRST_BENCH    = "switchTestBench(options_.bench?static_cast<TestBenchType>(*options_.bench):TestBenchType::TorusDemo);";
const char* const CAPTURE_WAIT   = "if(captures_->pngDue()&&!options_.debugFlexiblePipelines)pipelines_->waitAllFinal();";

// The text of the `nth` (0-based) ICB descriptor block: from its allocation to the first `d->release();` after it.
std::string icbDescriptorBlock(const std::string& code, size_t nth) {
    size_t from = 0;
    size_t at   = std::string::npos;
    for (size_t i = 0; i <= nth; ++i) {
        at = code.find(ICB_DESC_ALLOC, from);
        if (at == std::string::npos) return {};
        from = at + std::strlen(ICB_DESC_ALLOC);
    }
    const size_t end = code.find("d->release();", at);
    if (end == std::string::npos) return {};
    return code.substr(at, end - at);
}

// `text` with its `nth` (0-based) occurrence of `from` replaced by `to`; the scan REQUIREs that occurrence.
std::string replaceNthOf(const std::string& text, const std::string& from, const std::string& to, size_t nth) {
    size_t at = text.find(from);
    for (size_t i = 0; i < nth && at != std::string::npos; ++i) at = text.find(from, at + from.size());
    REQUIRE(at != std::string::npos);
    return text.substr(0, at) + to + text.substr(at + from.size());
}

// C1: both descriptor blocks set supportRayTracing under the run's flag right after their last limit and before their ICB
// allocations; no unconditional setter; the flag is read only there (never reset: run-constant, kept across clear()).
bool icbRayTracingOk(const std::string& code) {
    if (countOf(code, ICB_DESC_ALLOC) != 2) return false;
    const std::string limitThenFlag = std::string(ICB_LAST_LIMIT) + ICB_RT_LINE;
    for (size_t i = 0; i < 2; ++i) {
        if (!inOrderOnce(icbDescriptorBlock(code, i), {limitThenFlag, "newIndirectCommandBuffer(d,"})) return false;
    }
    return countOf(code, "setSupportRayTracing(") == 2 && countOf(code, "icbRayTracing_") == 2;
}

// C2: the switch (GpuSceneBuffers, SceneRenderer's forwarder) and the lane: set once in initF16Oit, after the sun-ray source (sunRay()
// reads it) and before the imageblock early return (every run without --debug-imageblock takes it), exactly when the RT pair is
// selected and the transparent draw can encode (mesh_); initF16Oit runs after the renderer exists and before the first scene build.
bool icbSwitchOk(const std::string& buffersHeader, const std::string& sceneHeader, const std::string& lane, const std::string& engine) {
    if (!eachOnce(buffersHeader, {"voidsetIcbRayTracing(boolon){icbRayTracing_=on;}", "boolicbRayTracing_=false;"})) return false;
    if (countOf(sceneHeader, "voidsetIcbRayTracing(boolon){buffers_.setIcbRayTracing(on);}") != 1) return false;
    if (countOf(lane, "setIcbRayTracing(") != 1) return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::initF16Oit(){"), {LANE_SUN_RAY, LANE_ICB_RT, LANE_EARLY_RET})) return false;
    if (!inOrderOnce(engine, {"renderer_=std::make_unique<SceneRenderer>(", "initF16Oit();", FIRST_BENCH})) return false;
    return countOf(engine, "renderer_->loadScene(") == 1 &&
           countOf(bodyAfter(engine, "voidEngine::switchTestBench(TestBenchTypetype){"), "renderer_->loadScene(*store_);") == 1;
}

// C3: prepareSunRay remakes the tables right after its early return, before both prepares; the reason: the capture frame's
// waitAllFinal lies between the lane's prepare and its bind, and waitAllFinal drains the cache (a pending reload commits there).
bool prepareRemakesOk(const std::string& rt, const std::string& engine, const std::string& cache) {
    const std::string body = bodyAfter(rt, "voidTransparencyPasses::prepareSunRay(u32slot){");
    if (body.rfind("if(rt_==nullptr||!drawEncoded())return;createSunRayTables();", 0) != 0) return false;
    if (!inOrderOnce(body, {"createSunRayTables();", "rtMesh_->prepare(slot,pair->mesh);", "rtIndexed_->prepare(slot,pair->indexed);"}))
        return false;
    if (!inOrderOnce(engine, {"prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);", CAPTURE_WAIT, "bindF16Transparency(frame.slot);"}))
        return false;
    return bodyAfter(cache, "voidPipelineCache::waitAllFinal(){").find("if(queue_)queue_->waitIdle();drain();") != std::string::npos;
}

// C3 (raw text): the code-form scans strip preprocessor lines only, so a needle under an inserted `#if 0` would still match them; the
// edited files that no other pin scans for directives (13b's P0 covers gpu_scene_buffers.cpp and engine_f16_oit.cpp) keep only
// `#pragma once` and `#include` lines.
bool includesOnly(const std::string& raw) {
    const std::vector<std::string> lines = directiveLines(raw, false);
    for (const std::string& line : lines) {
        if (line != "#pragma once" && line.rfind("#include", 0) != 0) return false;
    }
    return true;
}

} // namespace

TEST_CASE("F16 15a2 C1: both ICB descriptors support ray tracing under the run's flag, and only under it") {
    const std::string code = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    REQUIRE(countOf(code, ICB_DESC_ALLOC) == 2);
    CHECK(icbRayTracingOk(code));
    // Canaries: the transparent ICB set without it (directive S7's draw); the Scene ICB with an unconditional setter (every run's
    // descriptor changes); the flag reset at clear() (a bench switch would drop it).
    CHECK_FALSE(icbRayTracingOk(replaceNthOf(code, ICB_RT_LINE, "", 1)));
    CHECK_FALSE(icbRayTracingOk(replaceNthOf(code, ICB_RT_LINE, "d->setSupportRayTracing(true);", 0)));
    CHECK_FALSE(icbRayTracingOk(damage(code, "tIcbCap_=0;", "tIcbCap_=0;icbRayTracing_=false;")));
}

TEST_CASE("F16 15a2 C2: the lane sets the ICB switch once, after the sun-ray source and before the first scene build") {
    const std::string buffersHeader = codeOf("src/platform/metal/gpu_scene_buffers.h");
    const std::string sceneHeader   = codeOf("src/platform/metal/scene_renderer.h");
    const std::string lane          = codeOf("src/app/engine_f16_oit.cpp");
    const std::string engine        = codeOf("src/app/engine.cpp");
    REQUIRE(countOf(lane, LANE_SUN_RAY) == 1);
    CHECK(icbSwitchOk(buffersHeader, sceneHeader, lane, engine));
    // Canaries: the switch set before the source (sunRay() is still false there: never set); set in every run with the module (the
    // descriptors of runs without the RT pair change); set without the mesh_ term (the draw's precondition dropped); set after the
    // imageblock early return (only imageblock runs would set it); the setter ignoring its argument; the module initialised after the
    // first scene build (the first ICBs would miss the flag).
    CHECK_FALSE(icbSwitchOk(buffersHeader, sceneHeader,
                            damage(damage(lane, LANE_ICB_RT, ""), LANE_SUN_RAY, std::string(LANE_ICB_RT) + LANE_SUN_RAY), engine));
    CHECK_FALSE(icbSwitchOk(buffersHeader, sceneHeader,
                            damage(lane, LANE_ICB_RT, "if(transparency_&&renderer_)renderer_->setIcbRayTracing(true);"), engine));
    CHECK_FALSE(icbSwitchOk(
        buffersHeader, sceneHeader,
        damage(lane, LANE_ICB_RT, "if(transparency_&&renderer_&&transparency_->sunRay())renderer_->setIcbRayTracing(true);"), engine));
    CHECK_FALSE(icbSwitchOk(buffersHeader, sceneHeader,
                            damage(damage(lane, LANE_ICB_RT, ""), LANE_EARLY_RET, std::string(LANE_EARLY_RET) + LANE_ICB_RT), engine));
    CHECK_FALSE(icbSwitchOk(damage(buffersHeader, "{icbRayTracing_=on;}", "{icbRayTracing_=true;}"), sceneHeader, lane, engine));
    CHECK_FALSE(icbSwitchOk(buffersHeader, sceneHeader, lane,
                            damage(damage(engine, "initF16Oit();", ""), FIRST_BENCH, std::string(FIRST_BENCH) + "initF16Oit();")));
}

TEST_CASE("F16 15a2 C3: prepareSunRay remakes the RT pair's tables before preparing them (a reload committed by the capture wait)") {
    const std::string rt     = codeOf("src/platform/metal/transparency_passes_rt.cpp");
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string cache  = codeOf("src/platform/metal/pipeline_cache.cpp");
    REQUIRE(rt.find("voidTransparencyPasses::prepareSunRay(u32slot){") != std::string::npos);
    CHECK(prepareRemakesOk(rt, engine, cache));
    // Canaries: 15a's body (the stale tables reach RtRenderConsumer::prepare, which throws); the remake after the prepares; the
    // capture wait moved before the lane's prepare (then requestLit would remake the tables and the pin's reason is gone).
    CHECK_FALSE(prepareRemakesOk(damage(rt, "return;createSunRayTables();", "return;"), engine, cache));
    CHECK_FALSE(prepareRemakesOk(damage(damage(rt, "return;createSunRayTables();", "return;"), "rtIndexed_->prepare(slot,pair->indexed);",
                                        "rtIndexed_->prepare(slot,pair->indexed);createSunRayTables();"),
                                 engine, cache));
    CHECK_FALSE(prepareRemakesOk(rt, damage(damage(engine, CAPTURE_WAIT, ""), "prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);",
                                            std::string(CAPTURE_WAIT) + "prepareF16Transparency(renderWidth,renderHeight,temporal.mipBias);"),
                                 cache));
    const std::vector<const char*> rawFiles = {"src/platform/metal/transparency_passes_rt.cpp", "src/platform/metal/gpu_scene_buffers.h",
                                               "src/platform/metal/scene_renderer.h"};
    for (const char* file : rawFiles) CHECK(includesOnly(repoText(file)));
    // Canary: the remake under `#if 0` (prepareRemakesOk still holds on that text: stripNonCode drops the directive line only).
    CHECK_FALSE(includesOnly(damage(repoText("src/platform/metal/transparency_passes_rt.cpp"), "    createSunRayTables();",
                                    "#if 0\n    createSunRayTables();")));
}
