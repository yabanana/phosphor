// F16 ticket 17: fog on transparent fragments, engine side.  F1-F3 the portable pieces (the parameter word's fog bit and its control, the
// froxel reads of the "Transparency" pass at the Fragment stage and of the composite under the fog-opaque-depth control, the --export-fog
// file writer), P1-P6 the source scans of the shared lookup header and the fog kernels, the six lit bodies, the shared row header, the
// composite, the host code, the lane, the build list, the atmosphere accessor and the export hooks (shaders/fog_lookup.h,
// shaders/fog.metal, shaders/transparency_lit{,_vc,_rt,_csm}.metal, shaders/transparency_shading.h, shaders/transparency.metal,
// transparency_pass_rules.h, transparency_passes{,_fog}.cpp, transparency_passes.h, engine_f16_oit.cpp, cmake/App.cmake,
// atmosphere_passes.{h,cpp}, fog_export.cpp, f16_names.h).  Every expected value is typed from the ticket, decisions 05 / 12 or the
// brief (.scratch/f16/briefs/17.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/fog_export_files.h"
#include "renderer/gpu_types.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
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

// --- graph helpers (verbatim copies of tests/test_overflow_indexed.cpp) -------------------------------------------------------------
struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
    using TransparencyPassState::updateDraw;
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

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

// A Queue barrier at `position` whose producer side includes `after` and whose consumer side includes `before`.
bool hasQueueBarrier(const rg::CompiledGraph& c, u32 position, rg::Stages after, rg::Stages before) {
    const rg::PassBarriers* pb = barriersAt(c, position);
    if (!pb) return false;
    for (const rg::Barrier& b : pb->barriers)
        if (b.scope == rg::BarrierScope::Queue && (b.afterStages & after) != 0 && (b.beforeStages & before) != 0) return true;
    return false;
}

// --- F2 stand-in -----------------------------------------------------------------------------------------------------------------
// 16's buildGiGraph with the two producers of the froxel fog ("Froxel temporal source" writes the filtered injection, "Froxel exponential
// front-to-back integration" reads it and writes the integrated prefix; stand-in sizes: the graph does not read them) instead of the
// DDGI ones.  Mode 0: the Transparency pass receives no fog refs; mode 1: the two buffers (the lit fragments' reads); mode 2: the two
// buffers and the scene depth (FOG-1's fog-opaque-depth control: the composite's reads).
struct FogGraph {
    rg::BufferRef data, lists, cells, integrated;
    rg::TextureRef depth, hdr;
    TransparencyGraphRefs refs;
};

FogGraph buildFogGraph(rg::RenderGraph& g, const TransparencyPassState& state, int mode) {
    FogGraph s;
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Meshlet candidates", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageDispatch);
        s.lists = b.write(b.createBuffer("Meshlet frame lists", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(s.data, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
        b.read(s.lists, rg::Usage::IndirectArgs, rg::StageObject | rg::StageMesh);
    }, {});
    g.addPass("Froxel temporal source", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.cells = b.write(b.createBuffer("Filtered froxel injection", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Froxel exponential front-to-back integration", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.cells, rg::Usage::ShaderRead, rg::StageDispatch);
        s.integrated = b.write(b.createBuffer("Integrated froxel volume", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData  = s.data;
    draw.frameLists = s.lists;
    if (mode == 1) draw.fog = TransparencyFogRefs{s.integrated, s.cells, {}};
    if (mode == 2) draw.fog = TransparencyFogRefs{s.integrated, s.cells, s.depth};
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// The pass's reads of `resource`: how many, and the first one.
size_t readsOf(const rg::PassNode& pass, u32 resource) {
    return static_cast<size_t>(std::count_if(pass.reads.begin(), pass.reads.end(), [&](const rg::Access& a) { return a.resource == resource; }));
}

const rg::Access* firstRead(const rg::PassNode& pass, u32 resource) {
    for (const rg::Access& a : pass.reads)
        if (a.resource == resource) return &a;
    return nullptr;
}

// --- P: the source scans ---------------------------------------------------------------------------------------------------------
// A copy of `s` with one member replaced (a canary's input).
template <typename T>
T with(const T& s, std::string T::*member, const std::string& text) {
    T d = s;
    d.*member = text;
    return d;
}

bool endsWith(const std::string& body, const std::string& needle) {
    return body.size() >= needle.size() && body.compare(body.size() - needle.size(), needle.size(), needle) == 0;
}

bool bodyIs(const std::string& code, const char* head, const std::string& body) { return countOf(code, head) == 1 && bodyAfter(code, head) == body; }

// P1: fog.metal's moved helpers (the compact F14 style, byte for byte), the lookup's blend and the opaque view depth, each equal to
// fog_apply's own statements (declared duplication: moving the call changes fog_apply's AIR).
const char* const SLICE_HEAD  = "static__attribute__((unused))floatfogSlice(floatnormalized,constantGPUFogParams&p){";
const char* const SLICE_BODY  = "returnp.nearDistance*pow(p.farDistance/p.nearDistance,saturate(normalized));";
const char* const INDEX_HEAD  = "static__attribute__((unused))uintfogIndex(uint3c,constantGPUFogParams&p){";
const char* const INDEX_BODY  = "return(c.z*p.gridY+c.y)*p.gridX+c.x;";
const char* const RAY_HEAD    = "static__attribute__((unused))float3fogRay(uint2cell,constantGPUFogParams&p){";
const char* const RAY_BODY    = "returnatmoPixelRay(cell,uint2(p.gridX,p.gridY),p.inverseViewProjection,atmoVec(p.cameraPosition));";
const char* const PREFIX_HEAD = "static__attribute__((unused))GPUFogIntegratedfogPrefix(uint2column,floatviewDepth,constantGPUFogParams&p,"
                                "constdeviceGPUFogIntegrated*integrated,constdeviceGPUFogCell*cells){";
const char* const PREFIX_BODY =
    "float3L=0;floatT=1;constfloat3ray=fogRay(column,p);constfloatviewCos=max(1e-5f,-(atmoMatrix(p.view)*float4(ray,0)).z);"
    "if(viewDepth>p.nearDistance){constuintz=min(uint(log(viewDepth/p.nearDistance)/log(p.farDistance/p.nearDistance)*p.gridZ),p.gridZ-1u);"
    "if(z>0){constGPUFogIntegratedprevious=integrated[fogIndex(uint3(column,z-1),p)];"
    "L=float3(previous.radiance[0],previous.radiance[1],previous.radiance[2]);T=previous.transmittance;}"
    "constGPUFogCellcell=cells[fogIndex(uint3(column,z),p)];constfloatds=max(0.0f,(viewDepth-fogSlice(float(z)/p.gridZ,p))/viewCos);"
    "constfloatsegment=exp(-cell.extinction*ds),factor=volumeIntegralFactor(cell.extinction,ds);"
    "L+=T*float3(cell.source[0],cell.source[1],cell.source[2])*factor;T*=segment;}"
    "GPUFogIntegratedout{};out.radiance[0]=L.x;out.radiance[1]=L.y;out.radiance[2]=L.z;out.transmittance=T;returnout;";
const char* const LOOKUP_HEAD = "static__attribute__((unused))float4fogLookup(uint2pixel,floatviewDepth,constantGPUFogParams&p,"
                                "constdeviceGPUFogIntegrated*integrated,constdeviceGPUFogCell*cells){";
const char* const BLEND =
    "constfloat2coordinate=(float2(pixel)+0.5f)/float2(p.outputWidth,p.outputHeight)*float2(p.gridX,p.gridY)-0.5f;"
    "constint2base=int2(floor(coordinate));constfloat2f=fract(coordinate);float3L=0;floatT=0;"
    "for(uintcorner=0;corner<4;++corner){constuint2bit(corner&1u,(corner>>1u)&1u);"
    "constuint2column=uint2(clamp(base+int2(bit),int2(0),int2(p.gridX-1,p.gridY-1)));"
    "constfloatweight=(bit.x?f.x:1-f.x)*(bit.y?f.y:1-f.y);constGPUFogIntegratedvalue=fogPrefix(column,viewDepth,p,integrated,cells);"
    "L+=weight*float3(value.radiance[0],value.radiance[1],value.radiance[2]);T+=weight*value.transmittance;}";
const char* const VIEW_HEAD = "static__attribute__((unused))floatfogOpaqueViewDepth(uint2pixel,texture2d<float,access::read>depth,"
                              "constantGPUFogParams&p){";
const char* const VIEW_DEPTH =
    "constfloat3camera=atmoVec(p.cameraPosition);"
    "constfloat3ray=atmoPixelRay(pixel,uint2(p.outputWidth,p.outputHeight),p.inverseViewProjection,camera);"
    "constfloatviewCos=max(1e-5f,-(atmoMatrix(p.view)*float4(ray,0)).z);"
    "constfloatrayDistance=atmoOpaqueDistance(pixel,uint2(p.outputWidth,p.outputHeight),depth,p.inverseViewProjection,camera,p.farDistance/viewCos);"
    "constfloatviewDepth=min(p.farDistance,rayDistance*viewCos);";
const char* const OPAQUE_ROW_HEAD =
    "static__attribute__((unused))half4fogOpaqueRow(half4accumulated,uint2pixel,texture2d<float,access::read>depth,"
    "constantGPUFogParams&p,constdeviceGPUFogIntegrated*integrated,constdeviceGPUFogCell*cells){";
const char* const OPAQUE_ROW_BODY =
    "if(pixel.x>=p.outputWidth||pixel.y>=p.outputHeight)returnaccumulated;"
    "constfloat4fog=fogLookup(pixel,fogOpaqueViewDepth(pixel,depth,p),p,integrated,cells);"
    "constfloat3colour=float3(accumulated.rgb)*fog.w+(1.0f-float(accumulated.a))*fog.xyz;returnhalf4(half3(colour),accumulated.a);";
const char* const APPLY_HEAD =
    "kernelvoidfog_apply(constantGPUFogParams&p[[buffer(0)]],constdeviceGPUFogIntegrated*integrated[[buffer(1)]],"
    "constdeviceGPUFogCell*cells[[buffer(2)]],texture2d<float,access::read>scene[[texture(2)]],"
    "texture2d<float,access::read>depth[[texture(3)]],texture2d<float,access::write>output[[texture(4)]],"
    "uint2pixel[[thread_position_in_grid]]){";
const char* const FOG_INCLUDE =
    "#include \"fog_lookup.h\" // F16 ticket 17: fogSlice, fogIndex, fogRay and fogPrefix (moved verbatim, shared with the Transparency pass)";

bool lookupOk(const std::string& lookup, const std::string& fog, const std::string& rawFog) {
    if (!bodyIs(lookup, SLICE_HEAD, SLICE_BODY) || !bodyIs(lookup, INDEX_HEAD, INDEX_BODY) || !bodyIs(lookup, RAY_HEAD, RAY_BODY) ||
        !bodyIs(lookup, PREFIX_HEAD, PREFIX_BODY))
        return false;
    if (!bodyIs(lookup, LOOKUP_HEAD, std::string(BLEND) + "returnfloat4(L,T);") ||
        !bodyIs(lookup, VIEW_HEAD, std::string(VIEW_DEPTH) + "returnviewDepth;") || !bodyIs(lookup, OPAQUE_ROW_HEAD, OPAQUE_ROW_BODY))
        return false;
    for (const char* moved : {"staticfloatfogSlice(", "staticuintfogIndex(", "staticfloat3fogRay(", "staticGPUFogIntegratedfogPrefix("})
        if (countOf(fog, moved) != 0) return false;
    return countOf(fog, APPLY_HEAD) == 1 && inOrderOnce(bodyAfter(fog, APPLY_HEAD), {VIEW_DEPTH, BLEND}) && countOf(rawFog, FOG_INCLUDE) == 1;
}

// P2: the six lit bodies -- the fog block right after 26c's cut-out statement and before 26's row call, which takes fogOn and fogLT.
const char* const LIT_HEAD    = "fragmentOitOuttransparency_lit_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){";
const char* const LIT_VC_HEAD = "fragmentOitOuttransparency_lit_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){";
const char* const RT_HEAD =
    "fragmentOitOuttransparency_lit_rt_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut),"
    "constdeviceGPUInstance*instances[[buffer(MR_INSTANCES)]],instance_acceleration_structuretlas[[buffer(TF_TLAS)]],"
    "intersection_function_table<triangle_data,instancing>ift[[buffer(TF_IFT)]]){";
const char* const RT_VC_HEAD =
    "fragmentOitOuttransparency_lit_rt_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC),"
    "constdeviceGPUInstance*instances[[buffer(MR_INSTANCES)]],instance_acceleration_structuretlas[[buffer(TF_TLAS)]],"
    "intersection_function_table<triangle_data,instancing>ift[[buffer(TF_IFT)]]){";
const char* const CSM_HEAD    = "fragmentOitOuttransparency_lit_csm_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){";
const char* const CSM_VC_HEAD = "fragmentOitOuttransparency_lit_csm_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){";
// 26c's cut-out statement (tests/test_raster_transport.cpp: CUT_RAW whitespace-free), typed again here.
const char* const CUT_NEEDLE =
    "if(transparencyCutOut(value.alpha,materials[in.materialIndex].alphaCutoff,materials[in.materialIndex].flags))discard_fragment();";
const char* const FOG_BLOCK =
    "constboolfogOn=(p.flags&TRANSPARENCY_PARAM_FOG)!=0u;"
    "constfloat4fogLT=fogOn?fogLookup(uint2(in.position.xy),min(fog.farDistance,1.0f/in.position.w),fog,fogIntegrated,fogCells)"
    ":float4(0.0f,0.0f,0.0f,1.0f);";
const char* const FOG_CALL = "materials[in.materialIndex].flags,fogOn,fogLT,rasterTransportDispersion(frame,materials[in.materialIndex]),in.normal,opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));";

struct LitModules {
    std::string lit, vc, rt, csm;
};

bool fogBodyOk(const std::string& module, const char* head) {
    return countOf(module, head) == 1 &&
           inOrderOnce(bodyAfter(module, head), {CUT_NEEDLE, FOG_BLOCK, "constTransparencyRowrow=transparencyRowAt(", FOG_CALL});
}

bool litBodiesOk(const LitModules& m) {
    if (!fogBodyOk(m.lit, LIT_HEAD) || !fogBodyOk(m.vc, LIT_VC_HEAD) || !fogBodyOk(m.rt, RT_HEAD) || !fogBodyOk(m.rt, RT_VC_HEAD) ||
        !fogBodyOk(m.csm, CSM_HEAD) || !fogBodyOk(m.csm, CSM_VC_HEAD))
        return false;
    return countOf(m.lit, "fogLookup(") == 1 && countOf(m.vc, "fogLookup(") == 1 && countOf(m.rt, "fogLookup(") == 2 &&
           countOf(m.csm, "fogLookup(") == 2;
}

// P3: the shared header's fog row (whitespace-free code of shaders/transparency_shading.h) and its directive lines (raw text).
const char* const FOG_FN_HEAD =
    "static__attribute__((unused))float3transparencyFog(float3C,floata,floattransmittedWeight,float4fog){";
const char* const FOG_FN_BODY = "returna*(C*fog.w+(1.0f-transmittedWeight)*fog.xyz);";
const char* const ROW_FOG_HEAD =
    "static__attribute__((unused))TransparencyRowtransparencyRowFog(ShadingResultvalue,float4fog){";
const char* const ROW_FOG_BODY =
    "constfloat3premul=transparencyFog(value.color,saturate(value.alpha),0.0f,fog);"
    "returnTransparencyRow{half3(half(oitHalfRange(premul.r)),half(oitHalfRange(premul.g)),half(oitHalfRange(premul.b))),"
    "transparencyRow(value).transmittance};";
const char* const ROW_AT_HEAD =
    "static__attribute__((unused))TransparencyRowtransparencyRowAt(ShadingResultvalue,texture2d<float>pyramid,uint2pixel,uintwidth,"
    "uintheight,uintlevels,uintmaterialFlags,boolfogOn,float4fog,floatdispersion,float3vertexNormal,texture2d<float>opaqueDepth,floatfragmentDepth,"
    "RasterTransportFallbackfallback,float3worldPos,RasterTransportViewview){";
const char* const ROW_AT_KEY =
    "if((kTransparency&TRANSPARENCY_RASTER_TRANSPORT)==0u){if(fogOn)returntransparencyRowFog(value,fog);returntransparencyRow(value);}";
const char* const ROW_AT_COVERED =
    "covered.alpha=a;if(fogOn)returntransparencyRowFog(covered,fog);returntransparencyRow(covered);}";
const char* const ROW_AT_RASTER =
    "constfloattl=rasterTransportLuminance(RasterTransportRgb{value.transmittedWeight.r,value.transmittedWeight.g,value.transmittedWeight.b});"
    "constfloat3colour=fogOn?transparencyFog(value.color,a,tl,fog)+a*(value.transmittedWeight*bgR-tl*bg0):float3(row.r,row.g,row.b);"
    "returnTransparencyRow{half3(half(oitHalfRange(colour.r)),half(oitHalfRange(colour.g)),half(oitHalfRange(colour.b))),half(row.t)};";

bool headerOk(const std::string& hdr, const std::string& raw) {
    if (bodyAfter(hdr, FOG_FN_HEAD) != FOG_FN_BODY || bodyAfter(hdr, ROW_FOG_HEAD) != ROW_FOG_BODY) return false;
    if (!inOrderOnce(bodyAfter(hdr, ROW_AT_HEAD), {ROW_AT_KEY, ROW_AT_COVERED, ROW_AT_RASTER})) return false;
    // The directive lines: fog_lookup.h once, right after raster_transport.h (the last include of 26); no `constant` in the header code.
    const std::vector<std::string> directives = directiveLines(raw, false);
    const std::string fogLine                 = "#include \"fog_lookup.h\"";
    const auto raster                         = std::find_if(directives.begin(), directives.end(),
                                                             [](const std::string& d) { return d.rfind("#include \"raster_transport.h\"", 0) == 0; });
    if (std::count(directives.begin(), directives.end(), fogLine) != 1 || raster == directives.end() || std::next(raster) == directives.end() ||
        *std::next(raster) != fogLine)
        return false;
    return countIdent(stripNonCode(raw), "constant") == 0 && countOf(hdr, "half(1.0f-a)") == 1 &&
           countOf(hdr, "returntransparencyRow(value);") == 1 && countOf(hdr, "returntransparencyRow(covered);") == 1;
}

// P4: the composite's control (whitespace-free code of shaders/transparency.metal, and its raw directive lines).
const char* const COMPOSITE_HEAD =
    "kernelvoidtransparency_composite(texture2d<float,access::read_write>hdr[[texture(0)]],texture2d<half,access::read>acc[[texture(1)]],"
    "texture2d<float,access::read>reactiveIn[[texture(3)]],texture2d<float,access::write>reactiveOut[[texture(4)]],"
    "constantGPUTransparencyParams&params[[buffer(17)]],texture2d<float,access::read>depth[[texture(2)]],"
    "constantGPUFogParams&fog[[buffer(23)]],constdeviceGPUFogIntegrated*fogIntegrated[[buffer(24)]],"
    "constdeviceGPUFogCell*fogCells[[buffer(25)]],uint2gid[[thread_position_in_grid]]){";
const char* const COMPOSITE_READ =
    "consthalf4accumulated=(params.flags&TRANSPARENCY_PARAM_LAG_RESET)!=0u?half4(0.0h,0.0h,0.0h,1.0h):acc.read(gid);"
    "consthalf4c=params.corrupt==TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH?fogOpaqueRow(accumulated,gid,depth,fog,fogIntegrated,fogCells):accumulated;";

bool compositeOk(const std::string& code, const std::string& raw) {
    if (countOf(code, COMPOSITE_HEAD) != 1) return false;
    if (!inOrderOnce(bodyAfter(code, COMPOSITE_HEAD), {COMPOSITE_READ, "constfloatt=float(c.a);", "if(oitCompositeIdentity(r,g,b,t))return;", "hdr.write("}))
        return false;
    const std::vector<std::string> directives = directiveLines(raw, false);
    return countOf(code, "acc.read(") == 1 &&
           countOf(code, "TF_COMPOSITE_DEPTH==2&&TF_FOG_PARAMS==23&&TF_FOG_INTEGRATED==24&&TF_FOG_CELLS==25") == 1 && !directives.empty() &&
           directives.back() == "#include \"fog_lookup.h\"";
}

// P5: the rules, the module, the fog translation unit, the header, the lane and the build list.
const char* const FOG_READS =
    "if(draw.fog.integrated.valid())b.read(draw.fog.integrated,rg::Usage::ShaderRead,rg::StageFragment);"
    "if(draw.fog.cells.valid())b.read(draw.fog.cells,rg::Usage::ShaderRead,rg::StageFragment);";
const char* const FOG_COMPOSITE_READS =
    "if(draw.fog.opaqueDepth.valid()){b.read(draw.fog.opaqueDepth,rg::Usage::ShaderRead,rg::StageDispatch);"
    "if(draw.fog.integrated.valid())b.read(draw.fog.integrated,rg::Usage::ShaderRead,rg::StageDispatch);"
    "if(draw.fog.cells.valid())b.read(draw.fog.cells,rg::Usage::ShaderRead,rg::StageDispatch);}";

const char* const READS_HEAD =
    "voidTransparencyPasses::declareFogReads(TransparencyDrawRefs&reads,rg::TextureRefdepth){";
const char* const READS_BODY =
    "fogRefs_={};if(fog_!=nullptr&&present()){constAtmospherePasses::ReadResourcesr=fog_->readResources();"
    "if(!r.fogIntegratedRef.valid()||!r.fogCellsRef.valid()||!depth.valid())throwstd::logic_error();"
    "fogRefs_.integrated=r.fogIntegratedRef;fogRefs_.cells=r.fogCellsRef;fogRefs_.opaqueDepth=fogControl_?depth:rg::TextureRef{};}"
    "reads.fog=fogRefs_;";
const char* const PREPARE_HEAD = "voidTransparencyPasses::prepareFog(){";
const char* const PREPARE_BODY =
    "fogParams_=0;fogIntegrated_=0;fogCells_=0;if(fog_==nullptr){fogParams_=lighting::upload(context_,GPUFogParams{});"
    "fogIntegrated_=fogParams_;fogCells_=fogParams_;return;}constAtmospherePasses::ReadResourcesr=fog_->readResources();"
    "if(r.fogParams==0||r.fogIntegrated==nullptr||r.fogCells==nullptr||!fogRefs_.integrated.valid()||!fogRefs_.cells.valid())"
    "throwstd::logic_error();fogParams_=r.fogParams;fogIntegrated_=r.fogIntegrated->gpuAddress();fogCells_=r.fogCells->gpuAddress();";
const char* const SLOTS_HEAD = "voidTransparencyPasses::bindFogSlots(MTL4::ArgumentTable*table)const{";
const char* const SLOTS_BODY =
    "if(fog_==nullptr)return;if(table==nullptr||fogParams_==0||fogIntegrated_==0||fogCells_==0)throwstd::logic_error();"
    "table->setAddress(fogParams_,TF_FOG_PARAMS);table->setAddress(fogIntegrated_,TF_FOG_INTEGRATED);"
    "table->setAddress(fogCells_,TF_FOG_CELLS);";
const char* const COMPOSITE_FOG_HEAD =
    "voidTransparencyPasses::bindCompositeFog(rg::PassContext&ctx,MTL::Texture*standIn)const{";
const char* const COMPOSITE_FOG_BODY =
    "MTL::Texture*depth=fogRefs_.opaqueDepth.valid()?static_cast<MTL::Texture*>(ctx.texture(fogRefs_.opaqueDepth)):standIn;"
    "if(depth==nullptr||fogParams_==0||fogIntegrated_==0||fogCells_==0)throwstd::logic_error();"
    "compositeTable_->setTexture(depth->gpuResourceID(),TF_COMPOSITE_DEPTH);compositeTable_->setAddress(fogParams_,TF_FOG_PARAMS);"
    "compositeTable_->setAddress(fogIntegrated_,TF_FOG_INTEGRATED);compositeTable_->setAddress(fogCells_,TF_FOG_CELLS);";

struct HostTexts {
    std::string rules, module, fogUnit, header, lane, rawCmake;
};

bool rulesOk(const std::string& rules) {
    if (!eachOnce(rules, {"structTransparencyFogRefs{rg::BufferRefintegrated;rg::BufferRefcells;rg::TextureRefopaqueDepth;};",
                          "TransparencyFogRefsfog;", "boolfog=false;",
                          "if(f.fog&&f.corrupt!=TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH)p.flags|=TRANSPARENCY_PARAM_FOG;"}))
        return false;
    if (countOf(rules, FOG_READS) != 1 || countOf(rules, FOG_COMPOSITE_READS) != 1) return false;
    const size_t particle     = rules.find("refs.particleDrawn=b.write(draw.particleDrawn");
    const size_t firstProfile = rules.find("b.setProfileShaders(");
    const size_t hdrWrite     = rules.find("refs.hdr=b.write(hdr,");
    const size_t lastProfile  = rules.rfind("b.setProfileShaders(");
    if (particle == std::string::npos || firstProfile == std::string::npos || hdrWrite == std::string::npos || lastProfile == std::string::npos)
        return false;
    const size_t reads  = rules.find(FOG_READS);
    const size_t creads = rules.find(FOG_COMPOSITE_READS);
    return particle < reads && reads < firstProfile && hdrWrite < creads && creads < lastProfile;
}

bool moduleOk(const std::string& code) {
    if (!inOrderOnce(bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                     "rg::TextureRefdepth,constTransparencyDrawRefs&draw){"),
                     {"declareSunCsmReads(reads);", "declareFogReads(reads,depth);", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(rasterTable_);", "bindFogSlots(rasterTable_);", "enc->setRenderPipelineState(lit);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(indexedTable_);", "bindFogSlots(indexedTable_);", "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    const std::string frame = bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){");
    if (!inOrderOnce(frame, {"if(!present())return;", "prepareFog();"}) || !endsWith(frame, "prepareFog();")) return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeComposite(rg::PassContext&ctx)const{"),
                     {"compositeTable_->setTexture(reactiveOut->gpuResourceID(),TF_COMPOSITE_REACTIVE_OUT);", "bindCompositeFog(ctx,acc);",
                      "lighting::dispatch("}))
        return false;
    return countOf(code, "bindFogSlots(") == 2 && countOf(code, "prepareFog(") == 1 && countOf(code, "declareFogReads(") == 1 &&
           countOf(code, "bindCompositeFog(") == 1;
}

bool fogUnitOk(const std::string& code) {
    if (!bodyIs(code, READS_HEAD, READS_BODY) || !bodyIs(code, PREPARE_HEAD, PREPARE_BODY) || !bodyIs(code, SLOTS_HEAD, SLOTS_BODY) ||
        !bodyIs(code, COMPOSITE_FOG_HEAD, COMPOSITE_FOG_BODY))
        return false;
    if (countOf(code, "static_assert(sizeof(GPUFogParams)>=sizeof(GPUFogIntegrated)&&sizeof(GPUFogParams)>=sizeof(GPUFogCell),);") != 1)
        return false;
    for (const char* banned : {"newBuffer(", "newTexture(", "pipelines_.request(", "requestLit(", "prewarmLit(", "paramsAddress_"})
        if (countOf(code, banned) != 0) return false;
    return true;
}

bool headerDeclaresOk(const std::string& header) {
    return eachOnce(header, {"classAtmospherePasses;",
                             "voidsetFogSource(constAtmospherePasses*fog,boolopaqueDepthControl){fog_=fog;fogControl_=fog!=nullptr&&opaqueDepthControl;}",
                             "boolfogRows()const{returnfog_!=nullptr;}", "voiddeclareFogReads(TransparencyDrawRefs&reads,rg::TextureRefdepth);",
                             "voidprepareFog();", "voidbindFogSlots(MTL4::ArgumentTable*table)const;",
                             "voidbindCompositeFog(rg::PassContext&ctx,MTL::Texture*standIn)const;", "constAtmospherePasses*fog_=nullptr;",
                             "boolfogControl_=false;", "TransparencyFogRefsfogRefs_;"});
}

bool laneOk(const std::string& lane, const std::string& rawCmake) {
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::initF16Oit(){"),
                     {"transparency_->setSunCsm(true);",
                      "if(transparency_&&atmosphere_&&options_.fog)transparency_->setFogSource(atmosphere_.get(),"
                      "options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH);"}))
        return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){"),
                     {"params.sunCsm=transparency_->sunCsm();", "params.fog=transparency_->fogRows();", "transparency_->prepareFrame(facts,params);"}))
        return false;
    return countOf(lane, "setFogSource(") == 1 && countOf(rawCmake, "    src/platform/metal/transparency_passes_fog.cpp\n") == 1 &&
           countOf(rawCmake, "    src/platform/metal/fog_export.cpp\n") == 1;
}

bool hostOk(const HostTexts& t) {
    return rulesOk(t.rules) && moduleOk(t.module) && fogUnitOk(t.fogUnit) && headerDeclaresOk(t.header) && laneOk(t.lane, t.rawCmake);
}

// P6: the atmosphere accessor (the filtered injection, not the fresh one) and the export hooks.
struct AtmosphereTexts {
    std::string header, source, exportUnit, names;
};

const char* const ACCESSOR_FOG =
    "if(impl_->options.fog){constauto&slot=impl_->slots.at(impl_->frame.slot);out.fogIntegratedRef=impl_->fogIntegratedRef;"
    "out.fogCellsRef=impl_->fogFilteredRef;out.fogIntegrated=slot.fogIntegrated;out.fogCells=slot.fogFiltered;"
    "out.fogParams=impl_->fogAddress;}";
const char* const EXPORT_CREATE =
    "if(o.fog&&!o.exportFog.empty())fogExport=std::make_unique<FogExport>(c,o.exportFog,fogExportFrame(o.warmup,o.frames,"
    "!o.captureLinear.empty(),o.captureLinearFrame),fogCells);";

bool atmosphereOk(const AtmosphereTexts& t) {
    if (!eachOnce(t.header, {"rg::BufferReffogIntegratedRef{},fogCellsRef{};", "MTL::Buffer*fogIntegrated=nullptr,*fogCells=nullptr;",
                             "MTL::GPUAddressfogParams=0;"}))
        return false;
    if (!eachOnce(t.source, {ACCESSOR_FOG, "std::unique_ptr<FogExport>fogExport;", EXPORT_CREATE,
                             "if(fogExport&&fogExport->prepare(f.slot,f.index,fogParams))++graphVersion;",
                             "if(fogExport)fogExport->addToGraph(graph,fogIntegratedRef,fogFilteredRef);",
                             "if(fogExport)fogExport->bindFrame(executor);", "if(impl_->fogExport)impl_->fogExport->consume(slot);"}))
        return false;
    if (!eachOnce(t.exportUnit, {"if(context_.frameEvent()->signaledValue()<=frame_)throwstd::logic_error();", "requested_=!done_&&frameIndex==frame_;",
                                 "encoder->copyFromBuffer(sourceIntegrated,0,integrated_,0,integrated_->length());",
                                 "encoder->copyFromBuffer(sourceCells,0,cellsCopy_,0,cellsCopy_->length());",
                                 "std::string(f16::pass::kFogExportSnapshot)"}))
        return false;
    return eachOnce(t.names, {"std::array<std::string_view,15>kPassNames{", "pass::kFogExportSnapshot,"});
}

} // namespace

// ===== F: the portable pieces =====================================================================================================

TEST_CASE("F16 17 F1: the parameter word carries TRANSPARENCY_PARAM_FOG exactly when the lit fragments fog their rows") {
    TransparencyFrameParams f;
    f.width            = 1920;
    f.height           = 1080;
    f.regionWidth      = 1280;
    f.regionHeight     = 720;
    f.environment      = {0.25f, 0.5f, 0.75f};
    f.sunAngularRadius = 0.00465f;
    f.fog              = true;
    const GPUTransparencyParams p = transparencyLitParams(transparencyParams(f), f, 1u);
    GPUTransparencyParams e{};
    e.width            = 1920;
    e.height           = 1080;
    e.regionWidth      = 1280;
    e.regionHeight     = 720;
    e.rows             = 4;
    e.flags            = 8; // TRANSPARENCY_PARAM_FOG (ticket 02)
    e.lightLimit       = 8;
    e.sunIndex         = 1;
    e.environment[0]   = 0.25f;
    e.environment[1]   = 0.5f;
    e.environment[2]   = 0.75f;
    e.sunAngularRadius = 0.00465f;
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // With the resolve's physical-GI copy (128) and 15a's sun ray (1): 137.
    f.physicalGI = true;
    f.sunRay     = true;
    CHECK(transparencyLitParams(transparencyParams(f), f, 1u).flags == 137u);
    // Control 1 (FOG-1's control): fog-opaque-depth clears the bit (the rows are unfogged, the composite fogs at the opaque depth) and the
    // option word carries 6.
    f.physicalGI = false;
    f.sunRay     = false;
    f.corrupt    = TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH;
    const GPUTransparencyParams control = transparencyLitParams(transparencyParams(f), f, 1u);
    CHECK(control.flags == 0u);
    CHECK(control.corrupt == 6u);
    // Control 2 (code under test): without the switch the bit is clear and the word differs (fog off: 14a's word).
    f.corrupt = TRANSPARENCY_CORRUPT_NONE;
    f.fog     = false;
    const GPUTransparencyParams q = transparencyLitParams(transparencyParams(f), f, 1u);
    CHECK(q.flags == 0u);
    CHECK(std::memcmp(&q, &e, sizeof q) != 0);
}

TEST_CASE("F16 17 F2: the Transparency pass reads the froxel buffers at the Fragment stage; the composite reads them with the depth only under "
          "the control") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    SUBCASE("mode 1: the lit fragments' reads") {
        rg::RenderGraph g;
        const FogGraph s          = buildFogGraph(g, state, 1);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        const u32 position    = c.position(static_cast<u32>(raster));
        CHECK(t.reads.size() == 5); // depth, scene data, frame lists + the two of ticket 17
        for (const u32 resource : {s.integrated.resource, s.cells.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(t, resource) == 1);
            const rg::Access* a = firstRead(t, resource);
            REQUIRE(a != nullptr);
            CHECK(a->usage == rg::Usage::ShaderRead);
            CHECK(a->stages == rg::StageFragment);
        }
        CHECK(firstRead(t, s.integrated.resource)->version == s.integrated.version);
        CHECK(firstRead(t, s.cells.resource)->version == s.cells.version);
        // The producers are compute passes: the queue barrier before the raster pass is Dispatch -> Fragment.
        CHECK(hasQueueBarrier(c, position, rg::StageDispatch, rg::StageFragment));
        const int composite = passIndex(g, "Transparency composite");
        REQUIRE(composite >= 0);
        CHECK(g.passes()[static_cast<size_t>(composite)].reads.size() == 2); // the accumulation and the HDR: no fog without the control
    }
    SUBCASE("mode 2: under the control the composite reads the depth and both buffers at the Dispatch stage") {
        rg::RenderGraph g;
        const FogGraph s          = buildFogGraph(g, state, 2);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        CHECK(t.reads.size() == 5);
        for (const u32 resource : {s.integrated.resource, s.cells.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(t, resource) == 1);
            const rg::Access* a = firstRead(t, resource);
            REQUIRE(a != nullptr);
            CHECK(a->stages == rg::StageFragment);
        }
        const int composite = passIndex(g, "Transparency composite");
        REQUIRE(composite >= 0);
        const rg::PassNode& k = g.passes()[static_cast<size_t>(composite)];
        CHECK(k.reads.size() == 5); // the accumulation, the HDR, the depth and the two buffers
        for (const u32 resource : {s.depth.resource, s.integrated.resource, s.cells.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(k, resource) == 1);
            const rg::Access* a = firstRead(k, resource);
            REQUIRE(a != nullptr);
            CHECK(a->stages == rg::StageDispatch);
        }
    }
    SUBCASE("control: without the refs nothing of ticket 17 is declared") {
        rg::RenderGraph g;
        const FogGraph s          = buildFogGraph(g, state, 0);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        CHECK(t.reads.size() == 3);
        for (const u32 resource : {s.integrated.resource, s.cells.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(t, resource) == 0);
        }
        const int composite = passIndex(g, "Transparency composite");
        REQUIRE(composite >= 0);
        CHECK(g.passes()[static_cast<size_t>(composite)].reads.size() == 2);
    }
}

TEST_CASE("F16 17 F3: --export-fog writes the three files of one frame") {
    // The exported frame: the --capture-linear frame when one is requested, else the last frame of the run (warm-up included).
    CHECK(fogExportFrame(0u, 128u, true, 127u) == 127u);
    CHECK(fogExportFrame(0u, 128u, false, 0u) == 127u);
    CHECK(fogExportFrame(120u, 8u, false, 0u) == 127u);
    CHECK(fogExportFrame(0u, 128u, true, 5u) == 5u);
    GPUFogParams p{};
    p.gridX        = 2;
    p.gridY        = 1;
    p.gridZ        = 3;
    p.nearDistance = 0.1f;
    p.farDistance  = 500.0f;
    p.outputWidth  = 1280;
    p.outputHeight = 720;
    for (size_t i = 0; i < 16; ++i) {
        p.view[i]                  = 0.5f * static_cast<float>(i);
        p.inverseViewProjection[i] = 1.0f + 0.25f * static_cast<float>(i);
    }
    p.cameraPosition[0] = 0.0f;
    p.cameraPosition[1] = 1.7f;
    p.cameraPosition[2] = 0.0f;
    std::array<GPUFogIntegrated, 6> integrated{};
    std::array<GPUFogCell, 6> cells{};
    for (size_t k = 0; k < 6; ++k) {
        const float record           = static_cast<float>(k);
        integrated[k].radiance[0]    = 0.125f * record;
        integrated[k].radiance[1]    = 0.25f * record;
        integrated[k].radiance[2]    = 0.375f * record;
        integrated[k].transmittance  = 1.0f - 0.0625f * record;
        cells[k].extinction          = 0.01f * (record + 1.0f);
        cells[k].valid               = 1u;
        cells[k].viewDepth           = record;
    }
    const std::filesystem::path directory = std::filesystem::path(PHOSPHOR_BINARY_DIR) / "f16-test-17" / "export";
    const std::string error               = writeFogExport(directory, p, 127u, integrated, cells);
    CHECK(error.empty());
    // integrated.bin: 6 records of 16 bytes; cells.bin: 6 records of 48 bytes; their bytes are the input arrays'.
    std::string expectedIntegrated(sizeof integrated, '\0');
    std::memcpy(expectedIntegrated.data(), integrated.data(), sizeof integrated);
    std::string expectedCells(sizeof cells, '\0');
    std::memcpy(expectedCells.data(), cells.data(), sizeof cells);
    const std::string integratedBytes = readFile(directory / "integrated.bin");
    const std::string cellBytes       = readFile(directory / "cells.bin");
    CHECK(integratedBytes.size() == 96u);
    CHECK(cellBytes.size() == 288u);
    CHECK(integratedBytes == expectedIntegrated);
    CHECK(cellBytes == expectedCells);
    const nlohmann::json j = nlohmann::json::parse(readFile(directory / "params.json"), nullptr, false);
    REQUIRE_FALSE(j.is_discarded());
    CHECK(j.at("schema").get<std::string>() == "phos.f16-fog-export.v1");
    CHECK(j.at("frame").get<u64>() == 127u);
    CHECK(j.at("gridX").get<u32>() == 2u);
    CHECK(j.at("gridY").get<u32>() == 1u);
    CHECK(j.at("gridZ").get<u32>() == 3u);
    CHECK(j.at("outputWidth").get<u32>() == 1280u);
    CHECK(j.at("outputHeight").get<u32>() == 720u);
    CHECK(j.at("nearDistance").get<float>() == 0.1f);
    CHECK(j.at("farDistance").get<float>() == 500.0f);
    CHECK(j.at("view").at(3).get<float>() == 1.5f);
    CHECK(j.at("inverseViewProjection").at(15).get<float>() == 4.75f);
    CHECK(j.at("cameraPosition").at(1).get<float>() == 1.7f);
    CHECK(j.at("integratedStride").get<u32>() == 16u);
    CHECK(j.at("cellStride").get<u32>() == 48u);
    CHECK(j.at("index").get<std::string>() == "(z * gridY + y) * gridX + x");
    // Control (code under test): five integrated records for a grid of six cells are refused.
    const std::string refused = writeFogExport(directory, p, 127u, std::span<const GPUFogIntegrated>(integrated).first(5u), cells);
    CHECK_FALSE(refused.empty());
}

// ===== P: the source scans ========================================================================================================

TEST_CASE("F16 17 P1: fog_lookup.h holds fog.metal's helpers verbatim; fog_apply keeps its blend and view depth equal to fogLookup's and "
          "fogOpaqueViewDepth's") {
    const std::string lookup = codeOf("shaders/fog_lookup.h");
    const std::string fog    = codeOf("shaders/fog.metal");
    const std::string rawFog = repoText("shaders/fog.metal");
    REQUIRE(lookup.find(LOOKUP_HEAD) != std::string::npos);
    CHECK(lookupOk(lookup, fog, rawFog));
    // Canaries: the pixel-centre rule of the lookup dropped (the copies drift); the last-slice clamp of fogPrefix dropped; fogOpaqueRow
    // without the (1 - T_total) weight of the in-scattered term; fog_apply's own blend changed (its copy drifts).
    CHECK_FALSE(lookupOk(damage(lookup, "+0.5f)/float2(p.outputWidth", ")/float2(p.outputWidth"), fog, rawFog));
    CHECK_FALSE(lookupOk(damage(lookup, "p.gridZ-1u);", "p.gridZ);"), fog, rawFog));
    CHECK_FALSE(lookupOk(damage(lookup, "(1.0f-float(accumulated.a))*fog.xyz", "fog.xyz"), fog, rawFog));
    CHECK_FALSE(lookupOk(lookup, damage(fog, "T+=weight*value.transmittance;}", "T+=value.transmittance;}"), rawFog));
}

TEST_CASE("F16 17 P2: the six lit bodies fog their rows at their own pixel and view depth") {
    LitModules m;
    m.lit = codeOf("shaders/transparency_lit.metal");
    m.vc  = codeOf("shaders/transparency_lit_vc.metal");
    m.rt  = codeOf("shaders/transparency_lit_rt.metal");
    m.csm = codeOf("shaders/transparency_lit_csm.metal");
    REQUIRE(m.lit.find(LIT_HEAD) != std::string::npos);
    CHECK(litBodiesOk(m));
    // Canaries: the view depth not clamped to the far distance; pixel centres applied twice; the froxel buffers swapped; the row call
    // handed fogOn false; the second CSM fragment (the _vc one) without its block.
    CHECK_FALSE(litBodiesOk(with(m, &LitModules::lit, damage(m.lit, "min(fog.farDistance,1.0f/in.position.w)", "1.0f/in.position.w"))));
    CHECK_FALSE(litBodiesOk(with(m, &LitModules::lit, damage(m.lit, "fogLookup(uint2(in.position.xy),", "fogLookup(uint2(in.position.xy+0.5f),"))));
    CHECK_FALSE(litBodiesOk(with(m, &LitModules::lit, damage(m.lit, "fog,fogIntegrated,fogCells)", "fog,fogCells,fogIntegrated)"))));
    CHECK_FALSE(litBodiesOk(with(m, &LitModules::lit, damage(m.lit, "flags,fogOn,fogLT,", "flags,false,fogLT,"))));
    REQUIRE(countOf(m.csm, FOG_BLOCK) == 2);
    const size_t second          = m.csm.rfind(FOG_BLOCK);
    const std::string csmNoSecond = m.csm.substr(0, second) + m.csm.substr(second + std::strlen(FOG_BLOCK));
    CHECK_FALSE(litBodiesOk(with(m, &LitModules::csm, csmNoSecond)));
}

TEST_CASE("F16 17 P3: the shared header's fog row") {
    const std::string raw = repoText("shaders/transparency_shading.h");
    const std::string hdr = noWs(stripNonCode(raw));
    REQUIRE(hdr.find(ROW_AT_HEAD) != std::string::npos);
    CHECK(headerOk(hdr, raw));
    // Canaries: the transmitted weight ignored; the fragment's colour not attenuated; the blended row unfogged; 26c's zero-weight row
    // unfogged; the zero-weight row fogged at saturate(alpha) instead of the alpha mode's coverage (residue R10); the raster row unfogged.
    CHECK_FALSE(headerOk(damage(hdr, "(1.0f-transmittedWeight)*fog.xyz", "fog.xyz"), raw));
    CHECK_FALSE(headerOk(damage(hdr, "C*fog.w+", "C+"), raw));
    CHECK_FALSE(headerOk(damage(hdr, "if(fogOn)returntransparencyRowFog(value,fog);", ""), raw));
    CHECK_FALSE(headerOk(damage(hdr, "if(fogOn)returntransparencyRowFog(covered,fog);", ""), raw));
    CHECK_FALSE(headerOk(damage(hdr, "returntransparencyRowFog(covered,fog);", "returntransparencyRowFog(value,fog);"), raw));
    CHECK_FALSE(headerOk(damage(hdr, "colour=fogOn?", "colour=false?"), raw));
}

TEST_CASE("F16 17 P4: the composite fogs the transparent colour at the opaque depth only under the control") {
    const std::string raw  = repoText("shaders/transparency.metal");
    const std::string code = noWs(stripNonCode(raw));
    REQUIRE(code.find(COMPOSITE_HEAD) != std::string::npos);
    CHECK(compositeOk(code, raw));
    // Canaries: the wrong switch; no opaque depth (the accumulation handed instead); a second read of the accumulation.
    CHECK_FALSE(compositeOk(damage(code, "params.corrupt==TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH?", "params.corrupt==TRANSPARENCY_CORRUPT_GI_NORMAL?"), raw));
    CHECK_FALSE(compositeOk(damage(code, "fogOpaqueRow(accumulated,gid,depth,", "fogOpaqueRow(accumulated,gid,acc,"), raw));
    CHECK_FALSE(compositeOk(damage(code, ":accumulated;", ":acc.read(gid);"), raw));
}

TEST_CASE("F16 17 P5: the rules, the module and the lane declare, bind and switch the fog") {
    HostTexts t;
    t.rules    = codeOf("src/renderer/transparency_pass_rules.h");
    t.module   = codeOf("src/platform/metal/transparency_passes.cpp");
    t.fogUnit  = codeOf("src/platform/metal/transparency_passes_fog.cpp");
    t.header   = codeOf("src/platform/metal/transparency_passes.h");
    t.lane     = codeOf("src/app/engine_f16_oit.cpp");
    t.rawCmake = repoText("cmake/App.cmake");
    REQUIRE(t.fogUnit.find("TransparencyPasses::bindFogSlots(") != std::string::npos);
    CHECK(hostOk(t));
    // Canaries: the mesh draw's binding removed; the graph reads not declared; the cells taken from the wrong ref; the fog-off stand-in
    // replaced by the 144-byte parameter word (the hazard R10 removes); the parameter word's bit never handed over.
    CHECK_FALSE(hostOk(with(t, &HostTexts::module, damage(t.module, "bindFogSlots(rasterTable_);", ""))));
    CHECK_FALSE(hostOk(with(t, &HostTexts::module, damage(t.module, "declareFogReads(reads,depth);", ""))));
    CHECK_FALSE(hostOk(with(t, &HostTexts::fogUnit, damage(t.fogUnit, "fogRefs_.cells=r.fogCellsRef;", "fogRefs_.cells=r.fogIntegratedRef;"))));
    CHECK_FALSE(hostOk(with(t, &HostTexts::fogUnit, damage(t.fogUnit, "fogParams_=lighting::upload(context_,GPUFogParams{});", "fogParams_=paramsAddress_;"))));
    CHECK_FALSE(hostOk(with(t, &HostTexts::lane, damage(t.lane, "params.fog=transparency_->fogRows();", ""))));
}

TEST_CASE("F16 17 P6: the atmosphere accessor hands the filtered cells over and the export hooks run on the exported frame") {
    AtmosphereTexts t;
    t.header     = codeOf("src/platform/metal/atmosphere_passes.h");
    t.source     = codeOf("src/platform/metal/atmosphere_passes.cpp");
    t.exportUnit = codeOf("src/platform/metal/fog_export.cpp");
    t.names      = codeOf("src/renderer/f16_names.h");
    REQUIRE(t.exportUnit.find("FogExport::consume(") != std::string::npos);
    CHECK(atmosphereOk(t));
    // Canaries: the FRESH injection handed over (the ticket's "the fresh instead of the filtered cell buffer"), in the ref and in the
    // buffer; the export read without the completion test.
    CHECK_FALSE(atmosphereOk(with(t, &AtmosphereTexts::source, damage(t.source, "out.fogCellsRef=impl_->fogFilteredRef;", "out.fogCellsRef=impl_->fogFreshRef;"))));
    CHECK_FALSE(atmosphereOk(with(t, &AtmosphereTexts::source, damage(t.source, "out.fogCells=slot.fogFiltered;", "out.fogCells=slot.fogFresh;"))));
    CHECK_FALSE(atmosphereOk(with(t, &AtmosphereTexts::exportUnit,
                                  damage(t.exportUnit, "if(context_.frameEvent()->signaledValue()<=frame_)throwstd::logic_error();", ""))));
}
