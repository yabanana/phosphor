// F16 ticket 16: the DDGI irradiance of the lit transparent fragments.  G1-G2 the portable pieces (the parameter word's GI bit, the
// DDGI reads of the "Transparency" pass at the Fragment stage), P1-P4 the source scans of the shader modules and their shared header,
// the host code, the lane and the build list (shaders/transparency_lit{,_vc,_rt,_csm}.metal, shaders/transparency_shading.h,
// shaders/gi_common.h, transparency_passes{,_gi}.cpp, transparency_passes.h, transparency_pass_rules.h, engine_f16_oit.cpp,
// cmake/App.cmake).  Every expected value is typed from the ticket, decisions 06 / 12 or the brief (.scratch/f16/briefs/16.md); none
// is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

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

// A queue barrier right before the pass at `position` names `resource` (rg::Barrier::resources), waits for the Dispatch stage and
// releases the Fragment stage.
bool dispatchBarrierNames(const rg::CompiledGraph& c, u32 position, u32 resource) {
    const rg::PassBarriers* pb = barriersAt(c, position);
    if (pb == nullptr) return false;
    for (const rg::Barrier& b : pb->barriers)
        if (b.scope == rg::BarrierScope::Queue && !b.aliasing && (b.afterStages & rg::StageDispatch) != 0 &&
            (b.beforeStages & rg::StageFragment) != 0 && std::find(b.resources.begin(), b.resources.end(), resource) != b.resources.end())
            return true;
    return false;
}

// --- G2 stand-in -----------------------------------------------------------------------------------------------------------------
// 13b's buildListsGraph without the frame lists and the Hi-Z, plus the two GiPasses producers of the lookup's resources (stand-in
// sizes: the graph does not read them).  With `withGi` the Transparency pass receives them as draw.gi.
struct GiGraph {
    rg::BufferRef data, lists, states;
    rg::TextureRef depth, irradiance, moments, hdr;
    TransparencyGraphRefs refs;
};

GiGraph buildGiGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool withGi) {
    GiGraph s;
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
    g.addPass("DDGI classify and relocate", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.states = b.write(b.createBuffer("DDGI states", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("DDGI irradiance and moments atlases", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.states, rg::Usage::ShaderRead, rg::StageDispatch);
        s.irradiance = b.write(b.createTexture("DDGI current irradiance", {rg::Format::RGBA32Float, 64, 64}), rg::Usage::ShaderWrite,
                               rg::StageDispatch);
        s.moments = b.write(b.createTexture("DDGI current distance", {rg::Format::RG32Float, 64, 64}), rg::Usage::ShaderWrite,
                            rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData  = s.data;
    draw.frameLists = s.lists;
    if (withGi) draw.gi = TransparencyGiRefs{s.states, s.irradiance, s.moments};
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
// The ticket's lookup (the brief's items S2-S5): the geometric normal from the world-position derivatives in uniform control flow,
// turned towards the camera (forward_surface.inc's rule), -N under the gi-normal control, giIrradiance of the current atlas (true), and
// the shadeSurface arguments useGI = gi, indirectIrradiance = E.
const char* const GI_GEOMETRY = "constfloat3giGeometric=cross(dfdx(in.worldPos),dfdy(in.worldPos));";
const char* const GI_BLOCK =
    "constboolgi=(p.flags&TRANSPARENCY_PARAM_GI)!=0u;float3giE=float3(0.0f);"
    "if(gi){constfloat3eye(frame.cameraPosition[0],frame.cameraPosition[1],frame.cameraPosition[2]);float3giNormal=giGeometric;"
    "if(dot(giNormal,eye-in.worldPos)<0.0f)giNormal=-giNormal;if(p.corrupt==TRANSPARENCY_CORRUPT_GI_NORMAL)giNormal=-giNormal;"
    "giE=giIrradiance(in.worldPos,giNormal,probeGrid,probeStates,irradiance,moments,true);}";
const char* const GI_SHADE = "p.sunIndex,false,float3(0.0f),gi,giE,false,(p.flags&TRANSPARENCY_PARAM_PHYSICAL_GI)!=0u,false,";
// gi_common.h's lookup, frozen (ticket 16: called unchanged; F16-S5, decision 06).
const char* const GI_LOOKUP_HEAD =
    "inlinefloat3giIrradiance(float3point,float3normal,constantGPUProbeGridParams&p,constdeviceGPUProbeState*states,"
    "texture2d<float>irradiance,texture2d<float>moments,boolcurrentAtlas=false){";

// P1: one fragment body carries the lookup: the derivatives after uvDy's, the block after the facing discard, E into shadeSurface.
bool fragmentGiOk(const std::string& module, const char* head) {
    const std::string body = bodyAfter(module, head);
    return countOf(module, head) == 1 &&
           inOrderOnce(body, {"constfloat2uvDy=footprint.uvDy;", GI_GEOMETRY, "&&!front)discard_fragment();", GI_BLOCK,
                              "ShadingResultvalue=", GI_SHADE}); // F16.43 decision C: the helper's derivatives, the coverage after
}

// P1's inputs: the four lit modules (code, whitespace-free) and their raw text, the shared header (raw) and gi_common.h (code).
struct ShaderTexts {
    std::string lit, vc, rt, csm;
    std::string rawLit, rawVc, rawRt, rawCsm, rawHeader;
    std::string giCommon;
};

// A copy of `s` with one member replaced (a canary's input).
ShaderTexts with(const ShaderTexts& s, std::string ShaderTexts::*member, const std::string& text) {
    ShaderTexts d = s;
    d.*member     = text;
    return d;
}

// P1: the six lit fragments (lit, _vc, RT and its _vc twin, CSM and its _vc twin), their giIrradiance count, the include and the
// frozen lookup.
bool shadersOk(const ShaderTexts& s) {
    if (!fragmentGiOk(s.lit, LIT_HEAD) || !fragmentGiOk(s.vc, LIT_VC_HEAD) || !fragmentGiOk(s.rt, RT_HEAD) || !fragmentGiOk(s.rt, RT_VC_HEAD) ||
        !fragmentGiOk(s.csm, CSM_HEAD) || !fragmentGiOk(s.csm, CSM_VC_HEAD))
        return false;
    if (countIdent(stripNonCode(s.rawLit), "giIrradiance") != 1 || countIdent(stripNonCode(s.rawVc), "giIrradiance") != 1 ||
        countIdent(stripNonCode(s.rawRt), "giIrradiance") != 2 || countIdent(stripNonCode(s.rawCsm), "giIrradiance") != 2)
        return false;
    const std::vector<std::string> directives = directiveLines(s.rawHeader, false);
    // Battery fix F3 appended the twelfth directive, TRANSPARENCY_FRAGMENT_TEXTURES (the TF_TEXTURES handles under the frozen names);
    // F16.43 decision C inserted transparency_footprint.h after fog_lookup.h (the eleventh).
    if (directives.size() != 13 || directives[0] != "#pragma once" || directives[6] != "#include \"renderer/transparency_bindings.h\"" ||
        directives[7].rfind("#include \"gi_common.h\"", 0) != 0 || directives[10].rfind("#include \"transparency_footprint.h\"", 0) != 0 ||
        directives[11].rfind("#define TRANSPARENCY_FRAGMENT_ARGS", 0) != 0 ||
        directives[12].rfind("#define TRANSPARENCY_FRAGMENT_TEXTURES", 0) != 0)
        return false;
    return countOf(s.giCommon, GI_LOOKUP_HEAD) == 1;
}

const char* const READS_HEAD   = "TransparencyGiRefsTransparencyPasses::giReads()const{";
const char* const READS_BODY   = "if(gi_==nullptr||!present())return{};constGiPasses::ReadResourcesr=gi_->readResources();"
                                 "if(!r.stateRef.valid()||!r.irradiance.valid()||!r.moments.valid())throwstd::logic_error();"
                                 "returnTransparencyGiRefs{r.stateRef,r.irradiance,r.moments};";
const char* const PREPARE_HEAD = "voidTransparencyPasses::prepareGi(MetalGraphExecutor&executor){";
const char* const PREPARE_BODY =
    "if(gi_==nullptr||!drawEncoded())return;constGiPasses::ReadResourcesr=gi_->readResources();"
    "if(r.states==nullptr||r.params==0||!giRefs_.irradiance.valid()||!giRefs_.moments.valid())throwstd::logic_error();"
    "giParams_=r.params;giStates_=r.states->gpuAddress();giIrradiance_=executor.texture(giRefs_.irradiance.resource);"
    "giMoments_=executor.texture(giRefs_.moments.resource);if(giIrradiance_==nullptr||giMoments_==nullptr)throwstd::logic_error();";
const char* const BIND_HEAD = "voidTransparencyPasses::bindGiSlots(MTL4::ArgumentTable*table)const{";
const char* const BIND_BODY =
    "if(gi_==nullptr)return;if(table==nullptr||giParams_==0||giStates_==0||giIrradiance_==nullptr||giMoments_==nullptr)"
    "throwstd::logic_error();table->setAddress(giParams_,TF_PROBE_GRID);table->setAddress(giStates_,TF_PROBE_STATES);"
    "bindSurfaceTexture(table,giIrradiance_,TF_TEX_IRRADIANCE);bindSurfaceTexture(table,giMoments_,TF_TEX_MOMENTS);"; // battery fix F3

// P2: the module's statements, each a needle of its own in order after the sibling statements of 15a and 15b (the trio rule: never
// pinned by adjacency to another ticket's statement): the reads before the passes are declared, the bindings of both draws after
// 14a's dummies and every sun-visibility binding, the per-frame resources in bindFrame; the GI translation unit (no allocation, no
// request) and the header.
bool hostOk(const std::string& code, const std::string& gi, const std::string& header) {
    if (!inOrderOnce(bodyAfter(code, "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,"
                                     "rg::TextureRefdepth,constTransparencyDrawRefs&draw){"),
                     {"countersRef_=reads.counters;", "declareSunRayReads(reads);", "declareSunCsmReads(reads);", "giRefs_=giReads();",
                      "reads.gi=giRefs_;", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(rasterTable_);", "bindSunRaySlots(rasterTable_,false);", "bindSunCsmSlots(rasterTable_);",
                      "bindGiSlots(rasterTable_);", "enc->setRenderPipelineState(lit);"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{"),
                     {"bindLitSlots(indexedTable_);", "bindSunRaySlots(indexedTable_,true);", "bindSunCsmSlots(indexedTable_);",
                      "bindGiSlots(indexedTable_);", "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (!inOrderOnce(bodyAfter(code, "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){"),
                     {"if(!present())return;", "prepareSunRay(slot);", "prepareSunCsm(executor);", "prepareGi(executor);"}))
        return false;
    if (countOf(code, "bindGiSlots(") != 2 || countOf(code, "prepareGi(") != 1 || countOf(code, "giReads(") != 1) return false;
    if (bodyAfter(gi, READS_HEAD) != READS_BODY || bodyAfter(gi, PREPARE_HEAD) != PREPARE_BODY || bodyAfter(gi, BIND_HEAD) != BIND_BODY)
        return false;
    for (const char* banned : {"newBuffer(", "newTexture(", "pipelines_.request(", "requestLit(", "prewarmLit("})
        if (countOf(gi, banned) != 0) return false;
    return eachOnce(header, {"classGiPasses;", "voidsetGiSource(constGiPasses*gi){gi_=gi;}", "boolgiLookup()const{returngi_!=nullptr;}",
                             "TransparencyGiRefsgiReads()const;", "voidprepareGi(MetalGraphExecutor&executor);",
                             "voidbindGiSlots(MTL4::ArgumentTable*table)const;", "constGiPasses*gi_=nullptr;", "TransparencyGiRefsgiRefs_;"});
}

// P3: the lane sets the source once (after 15a's and 15b's switches) and hands the switch over every frame (after theirs); the
// translation unit is built.
bool laneOk(const std::string& lane, const std::string& rawCmake) {
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::initF16Oit(){"),
                     {"transparency_->setSunRaySource(rt_.get());", "transparency_->setSunCsm(true);",
                      "if(transparency_&&gi_)transparency_->setGiSource(gi_.get());"}))
        return false;
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){"),
                     {"params.sunRay=transparency_->sunRay();", "params.sunCsm=transparency_->sunCsm();",
                      "params.gi=transparency_->giLookup();", "transparency_->prepareFrame(facts,params);"}))
        return false;
    return countOf(lane, "setGiSource(") == 1 && countOf(rawCmake, "    src/platform/metal/transparency_passes_gi.cpp\n") == 1;
}

// P4: the portable header: the refs struct and member, the switch and its bit, the three Fragment reads inside the Transparency pass
// (after 33b's particle write, before 15a's trace reads and before the first profile list).
const char* const GI_READS = "if(draw.gi.states.valid())b.read(draw.gi.states,rg::Usage::ShaderRead,rg::StageFragment);"
                             "if(draw.gi.irradiance.valid())b.read(draw.gi.irradiance,rg::Usage::ShaderRead,rg::StageFragment);"
                             "if(draw.gi.moments.valid())b.read(draw.gi.moments,rg::Usage::ShaderRead,rg::StageFragment);";

bool rulesOk(const std::string& rules) {
    if (!eachOnce(rules, {"structTransparencyGiRefs{rg::BufferRefstates;rg::TextureRefirradiance;rg::TextureRefmoments;};",
                          "TransparencyGiRefsgi;", "boolgi=false;", "if(f.gi)p.flags|=TRANSPARENCY_PARAM_GI;"}))
        return false;
    if (!inOrderOnce(rules, {"if(draw.particleDrawn.valid())refs.particleDrawn=b.write(draw.particleDrawn,rg::Usage::ShaderWrite,rg::StageMesh);",
                             GI_READS, "if(draw.traceReads){draw.traceReads(b);"}))
        return false;
    return rules.find(GI_READS) < rules.find("b.setProfileShaders(");
}

} // namespace

// ===== G: the portable pieces =====================================================================================================

TEST_CASE("F16 16 G1: the parameter word carries TRANSPARENCY_PARAM_GI exactly when the lit fragments look up the DDGI irradiance") {
    TransparencyFrameParams f;
    f.width            = 1920;
    f.height           = 1080;
    f.regionWidth      = 1280;
    f.regionHeight     = 720;
    f.environment      = {0.25f, 0.5f, 0.75f};
    f.sunAngularRadius = 0.00465f;
    f.gi               = true;
    const GPUTransparencyParams p = transparencyLitParams(transparencyParams(f), f, 1u);
    GPUTransparencyParams e{};
    e.width            = 1920;
    e.height           = 1080;
    e.regionWidth      = 1280;
    e.regionHeight     = 720;
    e.rows             = 4;
    e.flags            = 4; // TRANSPARENCY_PARAM_GI (ticket 02)
    e.lightLimit       = 8;
    e.sunIndex         = 1;
    e.environment[0]   = 0.25f;
    e.environment[1]   = 0.5f;
    e.environment[2]   = 0.75f;
    e.sunAngularRadius = 0.00465f;
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // With the resolve's physical-GI copy (128) and 15a's sun ray (1): 133.
    f.physicalGI = true;
    f.sunRay     = true;
    CHECK(transparencyLitParams(transparencyParams(f), f, 1u).flags == 133u);
    // The gi-normal control negates the normal in the fragment: the bit stays, the option word carries 5.
    f.physicalGI = false;
    f.sunRay     = false;
    f.corrupt    = TRANSPARENCY_CORRUPT_GI_NORMAL;
    const GPUTransparencyParams control = transparencyLitParams(transparencyParams(f), f, 1u);
    CHECK(control.flags == 4u);
    CHECK(control.corrupt == 5u);
    // Control (code under test): without the switch the bit is clear and the word differs (GI off: 14a's word).
    f.corrupt = TRANSPARENCY_CORRUPT_NONE;
    f.gi      = false;
    const GPUTransparencyParams q = transparencyLitParams(transparencyParams(f), f, 1u);
    CHECK(q.flags == 0u);
    CHECK(std::memcmp(&q, &e, sizeof q) != 0);
}

TEST_CASE("F16 16 G2: the Transparency pass reads the DDGI states and this frame's atlases at the Fragment stage") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    SUBCASE("with the lookup's refs") {
        rg::RenderGraph g;
        const GiGraph s = buildGiGraph(g, state, true);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        const u32 position    = c.position(static_cast<u32>(raster));
        CHECK(t.reads.size() == 6); // depth, scene data, frame lists + the three of ticket 16
        for (const u32 resource : {s.states.resource, s.irradiance.resource, s.moments.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(t, resource) == 1);
            const rg::Access* a = firstRead(t, resource);
            REQUIRE(a != nullptr);
            CHECK(a->usage == rg::Usage::ShaderRead);
            CHECK(a->stages == rg::StageFragment);
            // The producers are compute passes: the queue barrier before the raster pass names the resource, Dispatch -> Fragment.
            CHECK(dispatchBarrierNames(c, position, resource));
        }
        CHECK(firstRead(t, s.states.resource)->version == s.states.version);
        CHECK(firstRead(t, s.irradiance.resource)->version == s.irradiance.version);
        CHECK(firstRead(t, s.moments.resource)->version == s.moments.version);
        // 09b's reads keep their stages.
        CHECK(firstRead(t, s.data.resource)->stages == (rg::StageObject | rg::StageMesh | rg::StageFragment));
        CHECK(hasQueueBarrier(c, position, rg::StageDispatch, rg::StageFragment));
    }
    SUBCASE("control: without the refs nothing of ticket 16 is declared and no barrier names its resources") {
        rg::RenderGraph g;
        const GiGraph s = buildGiGraph(g, state, false);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        const u32 position    = c.position(static_cast<u32>(raster));
        CHECK(t.reads.size() == 3);
        for (const u32 resource : {s.states.resource, s.irradiance.resource, s.moments.resource}) {
            CAPTURE(resource);
            CHECK(readsOf(t, resource) == 0);
            CHECK_FALSE(dispatchBarrierNames(c, position, resource));
        }
    }
}

// ===== P: the source scans ========================================================================================================

TEST_CASE("F16 16 P1: the six lit fragments look up the DDGI irradiance at the geometric normal, current atlas, as the opaque path") {
    ShaderTexts s;
    s.rawLit    = repoText("shaders/transparency_lit.metal");
    s.rawVc     = repoText("shaders/transparency_lit_vc.metal");
    s.rawRt     = repoText("shaders/transparency_lit_rt.metal");
    s.rawCsm    = repoText("shaders/transparency_lit_csm.metal");
    s.rawHeader = repoText("shaders/transparency_shading.h");
    s.lit       = noWs(stripNonCode(s.rawLit));
    s.vc        = noWs(stripNonCode(s.rawVc));
    s.rt        = noWs(stripNonCode(s.rawRt));
    s.csm       = noWs(stripNonCode(s.rawCsm));
    s.giCommon  = codeOf("shaders/gi_common.h");
    REQUIRE(s.lit.find(LIT_HEAD) != std::string::npos);
    CHECK(shadersOk(s));
    // Canaries: the shading normal instead of the geometric one; a stale atlas (currentAtlas false); no orientation towards the camera;
    // E computed but not handed over (useGI false); the gi-normal control dropped.
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::lit, damage(s.lit, "float3giNormal=giGeometric;", "float3giNormal=in.normal;"))));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::lit, damage(s.lit, "irradiance,moments,true);}", "irradiance,moments,false);}"))));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::lit, damage(s.lit, "if(dot(giNormal,eye-in.worldPos)<0.0f)giNormal=-giNormal;", ""))));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::lit, damage(s.lit, "float3(0.0f),gi,giE,false,", "float3(0.0f),false,giE,false,"))));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::lit, damage(s.lit, "if(p.corrupt==TRANSPARENCY_CORRUPT_GI_NORMAL)giNormal=-giNormal;", ""))));
    // Canaries of the twins: the _vc fragment without the lookup; the second RT fragment (the _vc one) without it; the first CSM
    // fragment without it.
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::vc, damage(s.vc, GI_BLOCK, ""))));
    REQUIRE(countOf(s.rt, GI_BLOCK) == 2);
    const size_t second          = s.rt.rfind(GI_BLOCK);
    const std::string rtNoSecond = s.rt.substr(0, second) + s.rt.substr(second + std::strlen(GI_BLOCK));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::rt, rtNoSecond)));
    REQUIRE(countOf(s.csm, GI_BLOCK) == 2);
    const size_t first           = s.csm.find(GI_BLOCK);
    const std::string csmNoFirst = s.csm.substr(0, first) + s.csm.substr(first + std::strlen(GI_BLOCK));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::csm, csmNoFirst)));
    // Canaries: the include removed from the shared header; gi_common.h's lookup changed (it is called unchanged).
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::rawHeader, damage(s.rawHeader, "#include \"gi_common.h\"", "// gi_common.h"))));
    CHECK_FALSE(shadersOk(with(s, &ShaderTexts::giCommon, damage(s.giCommon, "boolcurrentAtlas=false){", "boolcurrentAtlas=true){"))));
}

TEST_CASE("F16 16 P2: the module declares the reads, binds the DDGI slots in both draws and takes this frame's atlases") {
    const std::string code   = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string gi     = codeOf("src/platform/metal/transparency_passes_gi.cpp");
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    REQUIRE(gi.find("TransparencyPasses::bindGiSlots(") != std::string::npos);
    CHECK(hostOk(code, gi, header));
    CHECK_FALSE(hostOk(damage(code, "bindGiSlots(rasterTable_);", ""), gi, header));
    CHECK_FALSE(hostOk(damage(code, "bindGiSlots(indexedTable_);", ""), gi, header));
    CHECK_FALSE(hostOk(damage(code, "reads.gi=giRefs_;", ""), gi, header));
    CHECK_FALSE(hostOk(damage(code, "prepareGi(executor);", ""), gi, header));
    // Canary: the DDGI slots bound before 14a's dummies (bindLitSlots would overwrite the four slots).
    CHECK_FALSE(hostOk(damage(damage(code, "bindGiSlots(rasterTable_);", ""), "bindLitSlots(rasterTable_);",
                              "bindGiSlots(rasterTable_);bindLitSlots(rasterTable_);"),
                       gi, header));
    // Canaries: the moments atlas bound at the irradiance slot; the reads declared without the presence test (an absent pass);
    // the previous atlas instead of the current one (never resolved: a binding of another resource).
    CHECK_FALSE(hostOk(code, damage(gi, "bindSurfaceTexture(table,giMoments_,TF_TEX_MOMENTS);",
                                    "bindSurfaceTexture(table,giIrradiance_,TF_TEX_MOMENTS);"), header));
    CHECK_FALSE(hostOk(code, damage(gi, "if(gi_==nullptr||!present())return{};", "if(gi_==nullptr)return{};"), header));
    CHECK_FALSE(hostOk(code, damage(gi, "giIrradiance_=executor.texture(giRefs_.irradiance.resource);",
                                    "giIrradiance_=executor.texture(giRefs_.moments.resource);"), header));
    CHECK_FALSE(hostOk(code, gi, damage(header, "voidsetGiSource(constGiPasses*gi){gi_=gi;}", "voidsetGiSource(constGiPasses*gi){}")));
}

TEST_CASE("F16 16 P3: the lane sets the GI source once and hands the switch over every frame") {
    const std::string lane  = codeOf("src/app/engine_f16_oit.cpp");
    const std::string cmake = repoText("cmake/App.cmake");
    REQUIRE(lane.find("voidEngine::initF16Oit(){") != std::string::npos);
    CHECK(laneOk(lane, cmake));
    CHECK_FALSE(laneOk(damage(lane, "params.gi=transparency_->giLookup();", ""), cmake));
    CHECK_FALSE(laneOk(damage(lane, "if(transparency_&&gi_)transparency_->setGiSource(gi_.get());", ""), cmake));
    CHECK_FALSE(laneOk(lane, damage(cmake, "    src/platform/metal/transparency_passes_gi.cpp\n", "")));
}

TEST_CASE("F16 16 P4: the portable header declares the refs, the switch, its bit and the three Fragment reads") {
    const std::string rules = codeOf("src/renderer/transparency_pass_rules.h");
    REQUIRE(rules.find("structTransparencyGiRefs{") != std::string::npos);
    CHECK(rulesOk(rules));
    CHECK_FALSE(rulesOk(damage(rules, "if(f.gi)p.flags|=TRANSPARENCY_PARAM_GI;", "")));
    CHECK_FALSE(rulesOk(damage(rules, "b.read(draw.gi.moments,rg::Usage::ShaderRead,rg::StageFragment);",
                               "b.read(draw.gi.moments,rg::Usage::ShaderRead,rg::StageDispatch);")));
}
