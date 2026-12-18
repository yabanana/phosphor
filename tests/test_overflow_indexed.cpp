// F16 ticket 13b: the indexed overflow draw of the Transparency pass and the every-frame transparent ICB (directive S7), on the CPU.
// I1 the indexed pipeline descriptor and its request, I2 the unstaging of 13a's operand through the real rules and SceneStore, I3 the
// graph reads of the draw, I4 the no-double-draw rule R16, P0-P4 source scans of the host code.  Every expected value is typed from the
// ticket, decisions 01 / 02 / 12, the existing doctests or the brief (.scratch/f16/briefs/13b.md); none is produced by the code under
// test.  No GPU, no shader.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_list.h"
#include "rendergraph/render_graph.h"
#include "scene/ecs.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- helpers (copies of tests/test_transparency_draw.cpp) --------------------------------------------------------------------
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

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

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

struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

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

// `code` with the `nth` (0-based) occurrence of `from` replaced by `to` (the anchor is required to occur more than `nth` times).
std::string replaceNth(const std::string& code, const std::string& from, const std::string& to, size_t nth) {
    REQUIRE(countOf(code, from) > nth);
    size_t at = code.find(from);
    for (size_t i = 0; i < nth; ++i) at = code.find(from, at + from.size());
    return code.substr(0, at) + to + code.substr(at + from.size());
}

// The needle at the very start of `body`.
bool startsWith(const std::string& body, const std::string& needle) { return body.rfind(needle, 0) == 0; }

// The needle at the very end of `body`.
bool endsWith(const std::string& body, const std::string& needle) {
    return body.size() >= needle.size() && body.compare(body.size() - needle.size(), needle.size(), needle) == 0;
}

// --- I3 stand-in ---------------------------------------------------------------------------------------------------------------
// Adapted from 09b's buildDrawGraph: one more compute pass "Draw build" right after "Scene update" reads the scene data and writes
// "Scene frame lists"; with `withLists` the Transparency pass receives that buffer as draw.sceneLists.
struct ListsGraph {
    rg::BufferRef data, lists, sceneLists;
    rg::TextureRef depth, hiz, hdr;
    TransparencyGraphRefs refs;
};

// F16 closure (OIT5, review R4; second review item 3): `indexedDraw` declares the indexed draw; `withLists` passes the F5 lists.  The
// rules require both together (addTransparencyPasses refuses one without the other).
ListsGraph buildListsGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool withLists, bool indexedDraw) {
    ListsGraph s;
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Draw build", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageDispatch);
        s.sceneLists = b.write(b.createBuffer("Scene frame lists", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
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
    g.addPass("Hi-Z final", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hiz = b.write(b.createTexture("Hi-Z history", {rg::Format::R32Float, 640, 360}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData  = s.data;
    draw.frameLists = s.lists;
    draw.hiz        = s.hiz;
    if (withLists) draw.sceneLists = s.sceneLists;
    draw.indexedDraw = indexedDraw; // F16 closure (OIT5, review R4): the engine's pass holds the indexed draw with the F5 lists
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}
// The engine's form: the indexed draw exactly with the F5 lists.
ListsGraph buildListsGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool withLists) {
    return buildListsGraph(g, state, withLists, withLists);
}

// --- source-scan predicates ----------------------------------------------------------------------------------------------------
// P0: every preprocessor line (first non-blank character '#') of the RAW text is an #include line.
bool onlyIncludes(const std::string& raw) {
    std::istringstream in(raw);
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (!t.empty() && t[0] == '#' && t.rfind("#include", 0) != 0) return false;
    }
    return true;
}

const char* const ICB_HEAD =
    "voidSceneRenderer::encodeIcb(MTL4::RenderCommandEncoder*enc,MTL::RenderPipelineState*pipeline,MTL::DepthStencilState*depth,"
    "MTL4::ArgumentTable*table,MTL::Viewportviewport,booltransparentIcb)const{";
const char* const ICB_DECL      = "MTL::IndirectCommandBuffer*icb=transparentIcb?fs.tIcb:fs.icb;";
const char* const ICB_VIEWPORT  = "if(metal_state::setViewport(enc,viewport))++n;";
const char* const ICB_EXECUTE   = "enc->executeCommandsInBuffer(icb,NS::Range::Make(r.firstCommand,r.commandCount));";
const char* const BIND_HEAD     = "voidSceneRenderer::bindIcbInputs(MTL4::ArgumentTable*table)const{";
const char* const BIND_TEXTURES = "table->setAddress(textureTable_,BindTextures);";
const char* const READY_HEAD    = "boolSceneRenderer::icbReady(booltransparentIcb)const{";
const char* const READY_GUARD   = "frame_.mode!=GpuDrivenMode::On||!kernelsReady()";

bool encodeIcbOk(const std::string& code) {
    const std::string body = bodyAfter(code, ICB_HEAD);
    if (body.empty()) return false;
    if (countOf(body, "setFrontFacingWinding") != 0 || countOf(body, "setCullMode") != 0 ||
        countOf(body, "executeCommandsInBuffer(") != 1)
        return false;
    return inOrderOnce(body, {"if(!pipeline||!table||!icbReady(transparentIcb))return;", ICB_DECL, "enc->setRenderPipelineState(pipeline);",
                              "if(depth&&metal_state::setDepthStencil(enc,depth))++n;",
                              "enc->setArgumentTable(table,MTL::RenderStageVertex|MTL::RenderStageFragment);", ICB_VIEWPORT,
                              "for(u32c=0;c<SCENE_CULL_CLASSES;++c){", "if(r.commandCount==0)continue;", ICB_EXECUTE});
}

bool bindInputsOk(const std::string& code) {
    const std::string body = bodyAfter(code, BIND_HEAD);
    if (body.empty() || countOf(body, "BindLights") != 0) return false;
    return eachOnce(body, {",BindFrame);", ",BindVertices);", ",BindInstances);", ",BindMaterials);", ",BindTextures);", ",BindVisible);"});
}

bool icbReadyOk(const std::string& code) {
    const std::string body = bodyAfter(code, READY_HEAD);
    return !body.empty() && body.find(READY_GUARD) != std::string::npos &&
           body.find("returntransparentIcb?fs.tIcb!=nullptr:fs.icb!=nullptr;") != std::string::npos;
}

const char* const DRAW_HEAD = "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{";
const char* const R16_STMT  = "if(!indexedOverflowAllowed_&&!indexedEveryFrame_)return;";
const char* const BIND_STMT = "scene_->bindIcbInputs(indexedTable_);";
const char* const PARAMS_STMT = "indexedTable_->setAddress(paramsAddress_,TF_PARAMS);";
const char* const ENCODE_ICB  = "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,";
const char* const REBIND      = "enc->setArgumentTable(rasterTable_,MTL::RenderStageFragment);";

bool indexedDrawOk(const std::string& code) {
    const std::string body = bodyAfter(code, DRAW_HEAD);
    if (body.empty() || !startsWith(body, R16_STMT)) return false;
    if (countOf(code, "indexedTable_->setAddress(") != 1 || countOf(code, "TF_COUNTERS") != 1) return false;
    return inOrderOnce(body, {R16_STMT, BIND_STMT, PARAMS_STMT, ENCODE_ICB, REBIND});
}

bool headerFlagsOk(const std::string& header) {
    return eachOnce(header, {"voidsetIndexedOverflowAllowed(boolallowed){indexedOverflowAllowed_=allowed;}",
                             "boolindexedOverflowAllowed_=true;"});
}

const char* const DRAWS_HEAD =
    "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{";
const char* const INDEXED_CALL = "encodeIndexedDraw(enc);";
const char* const CW_RESTORE   = "enc->setFrontFacingWinding(MTL::WindingClockwise);";

bool drawsBracketOk(const std::string& code) {
    const std::string body = bodyAfter(code, DRAWS_HEAD);
    if (body.empty() || countOf(code, INDEXED_CALL) != 1 || countOf(code, "executeCommandsInBuffer") != 0) return false;
    return inOrderOnce(body, {"if(!indexedEveryFrame_){enc->setRenderPipelineState(lit);", "enc->drawMeshThreadgroups(args,",
                              INDEXED_CALL, CW_RESTORE});
}

bool readinessOk(const std::string& code) {
    const std::string ready   = bodyAfter(code, "boolTransparencyPasses::drawReady()const{");
    const std::string indexed = bodyAfter(code, "boolTransparencyPasses::indexedReady()const{");
    if (ready.empty() || indexed.empty() || !endsWith(ready, "&&indexedReady();")) return false;
    return indexed.find("scene_->icbReady(indexedEveryFrame_)") != std::string::npos &&
           indexed.find("litIndexedHandle()") != std::string::npos && // F16 ticket 14a: the drawn lit pair's indexed pipeline
           indexed.find("returnpipelines_.isFinal(h)&&pipelines_.render(h)!=nullptr;") != std::string::npos;
}

const char* const TABLE_LINE = "indexedTable_=makeTable(context_,TF_BUFFER_BIND_COUNT,TF_TEXTURE_BIND_COUNT,);";

bool tableOk(const std::string& code, const std::string& raw) {
    const std::string request = bodyAfter(code, "voidTransparencyPasses::requestAll(boolloading){if(handles_.empty()){");
    const std::string dtor    = bodyAfter(code, "TransparencyPasses::~TransparencyPasses(){");
    if (request.empty() || dtor.empty()) return false;
    return countOf(request, TABLE_LINE) == 1 && countOf(raw, "\"Transparency indexed arguments\"") == 1 &&
           dtor.find("if(indexedTable_)indexedTable_->release();") != std::string::npos;
}

const char* const LANE_SOURCE   = "transparency_->setIndexedSource(renderer_.get());";
const char* const LANE_DRAW_SRC = "transparency_->setDrawSource(mesh_.get());";
const char* const LANE_LISTS    = "draw.sceneLists=renderer_->frameListsRef();";
const char* const LANE_ADD =
    "visibility_->replaceColor(transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw));";
const char* const LANE_PREPARE = "transparency_->prepareFrame(facts,params);";
const char* const LANE_SKIP =
    "constboolskip=mesh_&&visibility_&&overflowSkipRuns(mesh_->transparentListEnabled(),options_.debugMeshlets);";
const char* const LANE_CONTROL = "constboolcontrol=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;";
const char* const LANE_SERVED  = "constboolfallbackServed=visibility_&&visibility_->transparentOverflowServed();";
const char* const LANE_ALLOWED =
    "transparency_->setIndexedOverflowAllowed(transparencyIndexedOverflowAllowed(skip,control,fallbackServed));";

bool laneInitOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidEngine::initF16Oit(){");
    return !body.empty() && countOf(code, LANE_SOURCE) == 1 && inOrderOnce(body, {LANE_DRAW_SRC, LANE_SOURCE});
}

bool laneListsOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidEngine::addF16TransparencyPasses(){");
    return !body.empty() && countOf(code, LANE_LISTS) == 1 && inOrderOnce(body, {LANE_LISTS, LANE_ADD});
}

bool lanePrepareOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){");
    if (body.empty()) return false;
    if (body.find("shadows_->transparentOverflowServed()") != std::string::npos ||
        body.find("directLighting_->transparentOverflowServed()") != std::string::npos)
        return false;
    return inOrderOnce(body, {LANE_PREPARE, LANE_SKIP, LANE_CONTROL, LANE_SERVED, LANE_ALLOWED});
}

bool skipBodyOk(const std::string& code) {
    return bodyAfter(code, "booloverflowSkipRuns(boollistRan,u32debugMeshlets){") == "returnlistRan;";
}

const char* const DESC_ALLOC = "MTL::IndirectCommandBufferDescriptor*d=MTL::IndirectCommandBufferDescriptor::alloc()->init();";
const char* const TICB_IF    = "if(transparentIcb_&&tIcbCap_!=commandCap_){";

// The text of the `nth` (0-based) descriptor block: from its allocation to the first `d->release();` after it.
std::string descriptorBlock(const std::string& code, size_t nth) {
    size_t from = 0;
    size_t at   = std::string::npos;
    for (size_t i = 0; i <= nth; ++i) {
        at = code.find(DESC_ALLOC, from);
        if (at == std::string::npos) return {};
        from = at + std::string(DESC_ALLOC).size();
    }
    const size_t end = code.find("d->release();", at);
    if (end == std::string::npos) return {};
    return code.substr(at, end - at);
}

// The `d->set...` statements of a block, in order.
std::vector<std::string> setters(const std::string& block) {
    std::vector<std::string> out;
    std::istringstream in(block);
    std::string piece;
    while (std::getline(in, piece, ';')) {
        if (piece.rfind("d->set", 0) == 0) out.push_back(piece);
    }
    return out;
}

bool descriptorsOk(const std::string& code) {
    const std::string first  = descriptorBlock(code, 0);
    const std::string second = descriptorBlock(code, 1);
    if (first.empty() || second.empty()) return false;
    const std::vector<std::string> a = setters(first);
    const std::vector<std::string> b = setters(second);
    if (a.size() != 11 || a != b) return false;
    if (second.find("newIndirectCommandBuffer(d,commandCap_,MTL::ResourceStorageModePrivate,MemoryCategory::Scene,);") ==
        std::string::npos)
        return false;
    // The second block is guarded by the transparent-ICB condition and only the capacity update lies between them.
    const size_t secondAt = code.find(DESC_ALLOC, code.find(DESC_ALLOC) + 1);
    const size_t ifAt     = code.rfind(TICB_IF, secondAt);
    if (secondAt == std::string::npos || ifAt == std::string::npos) return false;
    if (code.substr(ifAt + std::string(TICB_IF).size(), secondAt - ifAt - std::string(TICB_IF).size()) != "tIcbCap_=commandCap_;")
        return false;
    return bodyAfter(code, "voidGpuSceneBuffers::releaseAll(){").find("m.release(f.tIcb,MemoryCategory::Scene);") != std::string::npos;
}

const char* const BUILD_HEAD = "voidSceneRenderer::encodeDrawBuild(MTL4::ComputeCommandEncoder*enc)const{";
const char* const DISPATCH   = "enc->dispatchThreads(threads1D(commandCount_),MTL::Size::Make(SCENE_DRAW_GROUP,1,1));";
const char* const GATE_STMT  = "t->setAddress(drawGateOpen_->gpuAddress(),SB_DRAW_GATE);";
const char* const T_ICB_STMT = "t->setAddress(fs.tContainer->gpuAddress(),SB_DRAW_ICB);";

bool drawBuildOk(const std::string& code) {
    const std::string body = bodyAfter(code, BUILD_HEAD);
    if (body.empty() || countOf(body, DISPATCH) != 2 || countOf(body, "count(0,3);") != 2 ||
        countOf(body, "enc->setArgumentTable(t);") != 2)
        return false;
    const std::string first = "count(0,3);";
    const std::string tail  = body.substr(body.find(first) + first.size());
    return inOrderOnce(tail, {"if(fs.tIcb){", "dispatchBarrier(enc);", T_ICB_STMT, "t->setAddress(fs.tDrawArgs->gpuAddress(),SB_DRAW_ARGS);",
                              "t->setAddress(fs.tCounters->gpuAddress(),SB_DRAW_COUNTERS);", GATE_STMT, "enc->setArgumentTable(t);",
                              DISPATCH, "count(0,3);"});
}

const char* const LANE_S7_IF = "if(transparency_&&renderer_&&options_.debugTransparencyIndexed){";

bool laneS7Ok(const std::string& code) {
    const std::string body = bodyAfter(code, "voidEngine::initF16Oit(){");
    return !body.empty() &&
           inOrderOnce(body, {LANE_S7_IF, "renderer_->setTransparentIcb(true);", "transparency_->setIndexedEveryFrame(true);"});
}

} // namespace

// ===== I1: the indexed pipeline descriptor ========================================================================================

TEST_CASE("F16 13b I1: the indexed pipeline descriptor and its request") {
    const pipe::PipelineDesc d = transparencyLitIndexedDesc(0u); // F16 ticket 14a: the lit fragment replaces the unlit one
    CHECK(d.kind == pipe::PipelineKind::Render);
    CHECK(d.label == "Transparency lit indexed");
    CHECK(d.functions[0] == "transparency_vs");
    CHECK(d.functions[1] == "transparency_lit_fs");
    CHECK(d.functions[2] == "");
    CHECK(d.indirectCommandBuffers);
    CHECK(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.imageblockSampleLength == 56u);
    CHECK(d.constantCount == 1u);
    CHECK(d.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK(d.mesh == pipe::MeshPipelineLimits{});
    CHECK_FALSE(d.allowsFlexibleFallback(true));
    CHECK(pipe::pipelineKey(d) != pipe::pipelineKey(transparencyLitMeshDesc(0u))); // F16 ticket 14a: two pipelines of one lit pair
    const std::vector<pipe::PipelineDesc> list = transparencyRequestList();
    REQUIRE(list.size() == 3); // F16 ticket 14a: the lit pair is requested per feature union and list bits by requestLit
    for (const pipe::PipelineDesc& entry : list) CHECK(pipe::pipelineKey(entry) != pipe::pipelineKey(d));
    CHECK(pipe::pipelineKey(list[2]) == pipe::pipelineKey(transparencyCompositeDesc()));
    // OVF-1's same-fragment argument: the indexed draw's fragment is the meshlet draw's.
    CHECK(transparencyLitIndexedDesc(0u).functions[1] == transparencyLitMeshDesc(0u).functions[2]);
    // Control (code under test): without the ICB flag the key differs ('|icb'); without the sample length a flexible fallback is allowed.
    pipe::PipelineDesc noIcb = transparencyLitIndexedDesc(0u);
    noIcb.indirectCommandBuffers = false;
    CHECK(pipe::pipelineKey(noIcb) != pipe::pipelineKey(d));
    pipe::PipelineDesc bare = transparencyLitIndexedDesc(0u);
    bare.imageblockSampleLength = 0;
    CHECK(bare.allowsFlexibleFallback(true));
}

// ===== I2: the unstaging through the real rules and SceneStore ====================================================================

TEST_CASE("F16 13b I2: the overflow skip runs on product and self-check frames of the blended rigs and nowhere else") {
    SUBCASE("rigs with an applied blended instance") {
        for (const char* scenario : {"oit-planes-1", "oit-planes-4", "oit-quads", "oit-occluded"}) {
            CAPTURE(scenario);
            World w;
            TransparencyValidation bench(scenario);
            bench.setup(w.ecs, w.scene, w.textures);
            w.store.sync(w.ecs, w.scene);
            const TransparentListFacts f = transparentListFacts(true, true, w.store);
            CHECK(overflowSkipRuns(transparentListRuns(f, 0), 0));
            CHECK(overflowSkipRuns(transparentListRuns(f, 1), 1));
        }
    }
    SUBCASE("identity half: no applied blended instance, the list does not run") {
        for (const char* scenario : {"oit-planes-4/bg=1", "oit-quads/bg=1", "oit-occluded/bg=1", "oit-backdrop"}) {
            CAPTURE(scenario);
            World w;
            TransparencyValidation bench(scenario);
            bench.setup(w.ecs, w.scene, w.textures);
            w.store.sync(w.ecs, w.scene);
            const TransparentListFacts f = transparentListFacts(true, true, w.store);
            CHECK_FALSE(overflowSkipRuns(transparentListRuns(f, 0), 0));
            CHECK_FALSE(overflowSkipRuns(transparentListRuns(f, 1), 1));
        }
    }
    SUBCASE("controls: a list that did not run never skips; transparency off gives false") {
        CHECK_FALSE(overflowSkipRuns(false, 0));
        CHECK_FALSE(overflowSkipRuns(false, 1));
        World w;
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        const TransparentListFacts off = transparentListFacts(true, false, w.store);
        CHECK_FALSE(overflowSkipRuns(transparentListRuns(off, 0), 0));
        CHECK_FALSE(overflowSkipRuns(transparentListRuns(off, 1), 1));
    }
}

// ===== I3: the graph reads of the indexed draw ====================================================================================

TEST_CASE("F16 13b I3: the Transparency pass reads the scene frame lists at the Vertex stage") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    SUBCASE("with the frame lists") {
        rg::RenderGraph g;
        const ListsGraph s = buildListsGraph(g, state, true);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 5);
        CHECK(t.reads[0].resource == s.depth.resource);
        CHECK(t.reads[0].usage == rg::Usage::DepthRead);
        CHECK(t.reads[1].resource == s.data.resource);
        CHECK(t.reads[1].version == s.data.version);
        CHECK(t.reads[1].usage == rg::Usage::ShaderRead);
        CHECK(t.reads[1].stages == (rg::StageObject | rg::StageMesh | rg::StageFragment | rg::StageVertex));
        CHECK(t.reads[2].resource == s.lists.resource);
        CHECK(t.reads[2].usage == rg::Usage::IndirectArgs);
        CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh | rg::StageVertex)); // F16 ticket 12: transparency_vs reads MB_T_ADMITTED
        CHECK(t.reads[3].resource == s.hiz.resource);
        CHECK(t.reads[3].usage == rg::Usage::ShaderRead);
        CHECK(t.reads[3].stages == rg::StageObject);
        CHECK(t.reads[4].resource == s.sceneLists.resource);
        CHECK(t.reads[4].version == s.sceneLists.version);
        CHECK(t.reads[4].usage == rg::Usage::IndirectArgs);
        CHECK(t.reads[4].stages == rg::StageVertex);
        CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_object", "transparency_mesh",
                                                           "transparency_lit_fs", "transparency_vs", "transparency_fullscreen_vs",
                                                           "transparency_resolve_fs"});
        const u32 pRaster = c.position(static_cast<u32>(raster));
        // F5 rule, spike S5: "Draw build" (compute) -> the ICB consumer waits at the Vertex stage.
        CHECK(hasQueueBarrier(c, pRaster, rg::StageDispatch, rg::StageVertex));
    }
    SUBCASE("control: without the frame lists nothing of 13b is declared") {
        rg::RenderGraph g;
        const ListsGraph s = buildListsGraph(g, state, false);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 4);
        CHECK(t.reads[1].stages == (rg::StageObject | rg::StageMesh | rg::StageFragment));
        bool readsSceneLists = false;
        for (const rg::Access& a : t.reads)
            if (a.resource == s.sceneLists.resource) readsSceneLists = true;
        CHECK_FALSE(readsSceneLists);
        CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_object", "transparency_mesh",
                                                           "transparency_lit_fs", "transparency_fullscreen_vs",
                                                           "transparency_resolve_fs"});
    }
}

TEST_CASE("F16 closure OIT5 R4 / second review item 3: the indexed draw's Vertex reads are tied to the draw, the F5 lists required with it") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    SUBCASE("the indexed draw declares all three Vertex reads and waits at Vertex for both compute producers") {
        rg::RenderGraph g;
        const ListsGraph s = buildListsGraph(g, state, true, true);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 5);
        CHECK(t.reads[1].resource == s.data.resource);
        CHECK(t.reads[1].stages == (rg::StageObject | rg::StageMesh | rg::StageFragment | rg::StageVertex));
        CHECK(t.reads[2].resource == s.lists.resource);
        CHECK(t.reads[2].usage == rg::Usage::IndirectArgs);
        CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh | rg::StageVertex));
        CHECK(t.reads[4].resource == s.sceneLists.resource);
        CHECK(t.reads[4].usage == rg::Usage::IndirectArgs);
        CHECK(t.reads[4].stages == rg::StageVertex);
        CHECK(hasQueueBarrier(c, c.position(static_cast<u32>(raster)), rg::StageDispatch, rg::StageVertex));
    }
    SUBCASE("refused: the indexed draw without the F5 lists, and the F5 lists without the indexed draw") {
        rg::RenderGraph g;
        CHECK_THROWS_AS((void)buildListsGraph(g, state, false, true), std::logic_error);
        rg::RenderGraph h;
        CHECK_THROWS_AS((void)buildListsGraph(h, state, true, false), std::logic_error);
        // Also refused while the state is not present (a caller error is never hidden by an absent pass).
        StateUnderTest absent;
        absent.update(facts(false, 0, true, true));
        REQUIRE_FALSE(absent.present());
        rg::RenderGraph k;
        CHECK_THROWS_AS((void)buildListsGraph(k, absent, false, true), std::logic_error);
    }
    SUBCASE("control: no indexed draw, no F5 lists -- no Vertex consumer and no Dispatch to Vertex barrier") {
        rg::RenderGraph g;
        (void)buildListsGraph(g, state, false, false);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 4);
        CHECK(t.reads[1].stages == (rg::StageObject | rg::StageMesh | rg::StageFragment));
        CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh));
        CHECK_FALSE(hasQueueBarrier(c, c.position(static_cast<u32>(raster)), rg::StageDispatch, rg::StageVertex));
    }
}

// ===== I4: the no-double-draw rule (R16) ==========================================================================================

TEST_CASE("F16 13b I4: the indexed overflow draw is held only when the skip runs, no control and the fallback twin is not served") {
    struct Row {
        bool skip, control, fallbackServed, expected;
    };
    const std::array<Row, 8> rows = {Row{false, false, false, true}, Row{false, false, true, true}, Row{false, true, false, true},
                                     Row{false, true, true, true},   Row{true, true, false, true},  Row{true, true, true, true},
                                     Row{true, false, true, true},   Row{true, false, false, false}};
    for (const Row& row : rows) {
        CAPTURE(row.skip);
        CAPTURE(row.control);
        CAPTURE(row.fallbackServed);
        CHECK(transparencyIndexedOverflowAllowed(row.skip, row.control, row.fallbackServed) == row.expected);
    }
    // Through the real skip rule.
    World w;
    TransparencyValidation bench("oit-planes-4");
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    const TransparentListFacts f = transparentListFacts(true, true, w.store);
    const bool skip              = overflowSkipRuns(transparentListRuns(f, 0), 0);
    CHECK_FALSE(transparencyIndexedOverflowAllowed(skip, false, false));
    CHECK(transparencyIndexedOverflowAllowed(skip, false, true));
    // Control: a scene without an applied blended instance has nothing to hold.
    World bg;
    TransparencyValidation bgBench("oit-planes-4/bg=1");
    bgBench.setup(bg.ecs, bg.scene, bg.textures);
    bg.store.sync(bg.ecs, bg.scene);
    const TransparentListFacts fbg = transparentListFacts(true, true, bg.store);
    CHECK(transparencyIndexedOverflowAllowed(overflowSkipRuns(transparentListRuns(fbg, 0), 0), false, false));
}

// ===== P0: preprocessor lines (RAW text) ==========================================================================================

TEST_CASE("F16 13b P0: the host files hold only #include preprocessor lines") {
    const char* const files[] = {"src/platform/metal/transparency_passes.cpp", "src/platform/metal/scene_renderer.cpp",
                                 "src/platform/metal/gpu_scene_buffers.cpp", "src/renderer/transparent_list.cpp",
                                 "src/app/engine_f16_oit.cpp"};
    for (const char* file : files) {
        CAPTURE(file);
        CHECK(onlyIncludes(repoText(file)));
    }
    // Canaries: a conditional-compilation line inside the new code of the two files that carry it.
    const std::string transparency = repoText("src/platform/metal/transparency_passes.cpp");
    const std::string rebind       = "    enc->setArgumentTable(rasterTable_, MTL::RenderStageFragment);";
    REQUIRE(countOf(transparency, rebind) == 1);
    CHECK_FALSE(onlyIncludes(replaceOnce(transparency, rebind, "#if 0\n" + rebind)));
    const std::string scene    = repoText("src/platform/metal/scene_renderer.cpp");
    const std::string viewport = "    if (metal_state::setViewport(enc, viewport)) ++n;";
    REQUIRE(countOf(scene, viewport) == 1);
    CHECK_FALSE(onlyIncludes(replaceOnce(scene, viewport, "#ifdef PHOSPHOR_ICB\n" + viewport)));
}

// ===== P1: SceneRenderer ==========================================================================================================

TEST_CASE("F16 13b P1: encodeIcb, bindIcbInputs and icbReady") {
    const std::string code = codeOf("src/platform/metal/scene_renderer.cpp");
    REQUIRE(code.find(ICB_HEAD) != std::string::npos);
    CHECK(encodeIcbOk(code));
    // Canaries: a cull mode, a winding, an off-by-one range, the viewport removed.
    CHECK_FALSE(encodeIcbOk(damage(code, ICB_DECL, std::string(ICB_DECL) + "enc->setCullMode(MTL::CullModeNone);")));
    CHECK_FALSE(encodeIcbOk(damage(code, ICB_DECL, std::string(ICB_DECL) + "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);")));
    CHECK_FALSE(encodeIcbOk(damage(code, ICB_EXECUTE, "enc->executeCommandsInBuffer(icb,NS::Range::Make(r.firstCommand,r.commandCount-1));")));
    CHECK_FALSE(encodeIcbOk(damage(code, ICB_VIEWPORT, "")));

    REQUIRE(code.find(BIND_HEAD) != std::string::npos);
    CHECK(bindInputsOk(code));
    CHECK_FALSE(bindInputsOk(damage(code, BIND_TEXTURES, "")));
    CHECK_FALSE(bindInputsOk(damage(code, BIND_TEXTURES, std::string(BIND_TEXTURES) + "table->setAddress(lightsAddress_,BindLights);")));

    REQUIRE(code.find(READY_HEAD) != std::string::npos);
    CHECK(icbReadyOk(code));
    CHECK_FALSE(icbReadyOk(damage(code, READY_GUARD, "frame_.mode!=GpuDrivenMode::On")));
}

// ===== P2: the Transparency module ================================================================================================

TEST_CASE("F16 13b P2 a: encodeIndexedDraw holds R16 first and rebinds the Transparency arguments after the ICB") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find(DRAW_HEAD) != std::string::npos);
    CHECK(indexedDrawOk(code));
    // Canaries: the rebind removed, at the Vertex stage, moved before the ICB execution.
    CHECK_FALSE(indexedDrawOk(damage(code, REBIND, "")));
    CHECK_FALSE(indexedDrawOk(damage(code, REBIND, "enc->setArgumentTable(rasterTable_,MTL::RenderStageVertex);")));
    CHECK_FALSE(indexedDrawOk(damage(damage(code, REBIND, ""), ENCODE_ICB, std::string(REBIND) + ENCODE_ICB)));
    // Canary: TF_COUNTERS bound on the indexed table.
    CHECK_FALSE(indexedDrawOk(
        damage(code, PARAMS_STMT, std::string(PARAMS_STMT) + "indexedTable_->setAddress(counters_[frameSlot_]->gpuAddress(),TF_COUNTERS);")));
    // Canaries: the R16 statement removed, without its S7 term, moved after the inputs are bound.
    CHECK_FALSE(indexedDrawOk(damage(code, R16_STMT, "")));
    CHECK_FALSE(indexedDrawOk(damage(code, R16_STMT, "if(!indexedOverflowAllowed_)return;")));
    CHECK_FALSE(indexedDrawOk(damage(damage(code, R16_STMT, ""), BIND_STMT, std::string(BIND_STMT) + R16_STMT)));
    // The flag in the header.
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(headerFlagsOk(header));
    CHECK_FALSE(headerFlagsOk(damage(header, "boolindexedOverflowAllowed_=true;", "boolindexedOverflowAllowed_=false;")));
}

TEST_CASE("F16 13b P2 b: encodeTransparentDraws encodes the indexed draw inside the winding bracket") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find(DRAWS_HEAD) != std::string::npos);
    CHECK(drawsBracketOk(code));
    // Canaries: the call after the clockwise restore, the call removed.
    CHECK_FALSE(drawsBracketOk(damage(damage(code, INDEXED_CALL, ""), CW_RESTORE, std::string(CW_RESTORE) + INDEXED_CALL)));
    CHECK_FALSE(drawsBracketOk(damage(code, INDEXED_CALL, "")));
}

TEST_CASE("F16 13b P2 c: a present frame encodes both draws or neither") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("boolTransparencyPasses::drawReady()const{") != std::string::npos);
    CHECK(readinessOk(code));
    CHECK_FALSE(readinessOk(damage(code, "&&indexedReady()", "")));
}

TEST_CASE("F16 13b P2 d: the indexed argument table is created with the first request and released by the destructor") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string raw  = repoText("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::requestAll(boolloading){if(handles_.empty()){") != std::string::npos);
    CHECK(tableOk(code, raw));
    // Canary: the table line moved out of the first-request block.
    CHECK_FALSE(tableOk(damage(damage(code, TABLE_LINE, ""), "if(loading){", std::string(TABLE_LINE) + "if(loading){"), raw));
}

// ===== P3: the lane and the unstaging =============================================================================================

TEST_CASE("F16 13b P3: the lane hands the scene, the lists and R16's flag over and the staged operand is gone") {
    const std::string lane = codeOf("src/app/engine_f16_oit.cpp");
    REQUIRE(lane.find("voidEngine::initF16Oit(){") != std::string::npos);
    REQUIRE(lane.find("voidEngine::addF16TransparencyPasses(){") != std::string::npos);
    REQUIRE(lane.find("voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){") != std::string::npos);
    CHECK(laneInitOk(lane));
    CHECK(laneListsOk(lane));
    CHECK(lanePrepareOk(lane));
    const std::string list = codeOf("src/renderer/transparent_list.cpp");
    REQUIRE(list.find("booloverflowSkipRuns(boollistRan,u32debugMeshlets){") != std::string::npos);
    CHECK(skipBodyOk(list));
    // Canaries: the base form of the skip, the lists statement after the call, the source statement removed, R16's statement removed,
    // the all-owners form of the served flag, the served flag read from the wrong owner.
    CHECK_FALSE(skipBodyOk(damage(list, "returnlistRan;", "returnlistRan&&debugMeshlets>0;")));
    CHECK_FALSE(laneListsOk(damage(damage(lane, LANE_LISTS, ""), LANE_ADD, std::string(LANE_ADD) + LANE_LISTS)));
    CHECK_FALSE(laneInitOk(damage(lane, LANE_SOURCE, "")));
    CHECK_FALSE(lanePrepareOk(damage(lane, LANE_ALLOWED, "")));
    CHECK_FALSE(lanePrepareOk(damage(
        lane, LANE_SERVED,
        "constboolfallbackServed=visibility_&&visibility_->transparentOverflowServed()&&(!shadows_||shadows_->transparentOverflowServed());")));
    CHECK_FALSE(lanePrepareOk(
        damage(lane, LANE_SERVED, "constboolfallbackServed=visibility_&&directLighting_->transparentOverflowServed();")));
}

// ===== P4: directive S7 ===========================================================================================================

TEST_CASE("F16 13b P4 a: the transparent ICB set has the Scene ICB's layout and follows the command capacity") {
    const std::string code = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    REQUIRE(code.find(DESC_ALLOC) != std::string::npos);
    CHECK(descriptorsOk(code));
    // Canaries: one setter removed from the second block only; the guard without its switch.
    CHECK_FALSE(descriptorsOk(replaceNth(code, "d->setInheritBuffers(true);", "", 1)));
    CHECK_FALSE(descriptorsOk(damage(code, TICB_IF, "if(tIcbCap_!=commandCap_){")));
}

TEST_CASE("F16 13b P4 b: Draw build dispatches the kernel a second time into the transparent set with the open gate") {
    const std::string code = codeOf("src/platform/metal/scene_renderer.cpp");
    REQUIRE(code.find(BUILD_HEAD) != std::string::npos);
    CHECK(drawBuildOk(code));
    // Canaries: the second table bind removed; the gate bound to the meshlet gate (the ticket's S7 negative control); the opaque
    // container bound for the second dispatch.
    CHECK_FALSE(drawBuildOk(damage(code, std::string(GATE_STMT) + "enc->setArgumentTable(t);", GATE_STMT)));
    CHECK_FALSE(drawBuildOk(damage(code, GATE_STMT, "t->setAddress(drawGate_,SB_DRAW_GATE);")));
    CHECK_FALSE(drawBuildOk(damage(code, T_ICB_STMT, "t->setAddress(fs.container->gpuAddress(),SB_DRAW_ICB);")));
}

TEST_CASE("F16 13b P4 c: --debug-transparency-indexed selects the every-frame ICB in the lane") {
    const std::string lane = codeOf("src/app/engine_f16_oit.cpp");
    REQUIRE(lane.find("voidEngine::initF16Oit(){") != std::string::npos);
    CHECK(laneS7Ok(lane));
    // Canary: the condition without the option.
    CHECK_FALSE(laneS7Ok(damage(lane, LANE_S7_IF, "if(transparency_&&renderer_){")));
}

// F16 battery triage 2026-12-03 (18.16.b3, OVF-1 at 0 ULP): the indexed twins of the transparent meshlet draws compute the clip position
// with the meshlet twin's expression, (viewProjection * model) * vertex; viewProjection * world rounds differently and moved the
// rasteriser's interpolants (21 px, one half-float step, on gi-room-alpha1@gi).
namespace {
constexpr const char* kTwinClip  = "loadMatrix(frame.viewProjection)*model*float4(v.px,v.py,v.pz,1.0)";
constexpr const char* kWorldClip = "loadMatrix(frame.viewProjection)*world";
bool twinClipOk(const std::string& code) { return countOf(code, kTwinClip) == 2 && countOf(code, kWorldClip) == 0; }
} // namespace

TEST_CASE("F16 battery triage: the indexed transparency twins take the meshlet twin's clip-position expression") {
    for (const char* module : {"shaders/transparency_draw.metal", "shaders/transparency_lit_vc.metal"}) {
        const std::string code = codeOf(module);
        REQUIRE_FALSE(code.empty());
        CHECK_MESSAGE(twinClipOk(code), module);
        // Canary: the pre-triage indexed expression.
        CHECK_FALSE(twinClipOk(damage(code, std::string("out.position=") + kTwinClip, std::string("out.position=") + kWorldClip)));
    }
}
