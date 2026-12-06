// F16 closure round (attempt 7, WP OIT5): OIT-5 on the indexed overflow path -- the transparent order ICB that
// transparent_order_write rewrites every frame (one command per scene-store slot: the instance of ordered pair i on an overflow
// frame, reset otherwise) and that the Transparency pass executes in place of the F5 ICB's (class, bucket, slot) order, plus the
// self-check dump of the transparent list (ticket 11's box "OIT-2 still varies the submission").  The command rule, the slots and
// the dump are portable; the shader, MeshRenderer, TransparencyPasses and engine wiring are source scans with canaries.  Every
// expected value is typed from the ticket (.scratch/f16/issues/11-back-to-front-instance-ordering.md), the plan of the closure
// round or computed by hand (the FNV-1a values); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_scene_layout.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_order_math.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparent_order.cpp) -----------------------------------------------------------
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

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

std::string codeOf(const char* relative) { return noWs(stripNonCode(readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative))); }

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

std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

std::string kernelBody(const std::string& code, const std::string& name) {
    const std::string head = "kernelvoid" + name + "(";
    const size_t at        = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open = code.find('{', at);
    if (open == std::string::npos) return {};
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
    const size_t at = code.find(from);
    return code.substr(0, at) + to + code.substr(at + from.size());
}

// A CPU stand-in of the command section of transparent_order_write: the slots the commands [0, commands) draw, in command order.
std::vector<u32> drawnSlots(u32 gate, u32 commands, const std::vector<u32>& orderedSlotList, const std::vector<u32>& admittedBySlot) {
    std::vector<u32> out;
    const u32 pairs = static_cast<u32>(orderedSlotList.size());
    for (u32 tid = 0; tid < commands; ++tid) {
        const u32 slot = tid < pairs ? orderedSlotList[tid] : 0u;
        if (transparentOrderCommandDraws(gate, tid, pairs, tid < pairs ? admittedBySlot[slot] : 0u, commands)) out.push_back(slot);
    }
    return out;
}

} // namespace

TEST_CASE("F16 closure OIT5: the order ICB command rule draws an admitted ordered pair on an overflow frame only") {
    CHECK(transparentOrderCommandDraws(1u, 0u, 3u, 1u, 3u));
    CHECK(transparentOrderCommandDraws(1u, 2u, 3u, 1u, 6u));
    CHECK_FALSE(transparentOrderCommandDraws(0u, 0u, 3u, 1u, 3u)); // a normal frame: every command is reset
    CHECK_FALSE(transparentOrderCommandDraws(1u, 3u, 3u, 1u, 6u)); // past the ordered pairs
    CHECK_FALSE(transparentOrderCommandDraws(1u, 1u, 3u, 0u, 3u)); // skipped by the 4 M triangle cap (ticket 12)
    CHECK_FALSE(transparentOrderCommandDraws(1u, 0u, 0u, 1u, 3u)); // no transparent slot
    CHECK_FALSE(transparentOrderCommandDraws(1u, 0u, 3u, 1u, 2u)); // review R1: the pairs exceed the commands (the guard)
    // The overflow frame submits the instances in the list's order (back to front), never in slot order; the cap removes entries.
    const std::vector<u32> backToFront = {4, 0, 3, 1};
    const std::vector<u32> admitted    = {1, 1, 1, 0, 1, 0}; // by slot: slot 3 is skipped
    CHECK(drawnSlots(1u, 6u, backToFront, admitted) == std::vector<u32>{4, 0, 1});
    CHECK(drawnSlots(0u, 6u, backToFront, admitted).empty());
    // Canary: the F5 order (slot order) differs from the list's order.
    CHECK(drawnSlots(1u, 6u, {0, 1, 3, 4}, admitted) != drawnSlots(1u, 6u, backToFront, admitted));
}

TEST_CASE("F16 closure OIT5: the order ICB's two slots follow ticket 02's transparent slots, inside Metal's 31 buffer bindings") {
    CHECK(MB_T_ORDER_ICB == 21u);
    CHECK(MB_T_INDICES == 22u);
    CHECK(MB_T_FALLBACK_ADMITTED == 23u); // review R1: the guard's fallback admission words
    CHECK(MB_T_ORDER_BIND_COUNT == 24u);
    CHECK(MB_T_BIND_COUNT == 21u); // ticket 02's count is unchanged (08's tables and the layout tests)
    CHECK(MB_T_ORDER_BIND_COUNT <= 31u);
    CHECK(FORWARD_BIND_VISIBLE == 6u); // the visible list transparency_vs reads (identity: base instance = slot)
}

TEST_CASE("F16 closure OIT5: the transparent list dump names each instance's slot and material in list order") {
    std::vector<GPUInstance> instances(6);
    instances[2].materialIndex = 7;
    instances[5].materialIndex = 3;
    const std::vector<GPUMeshletCandidate> list = {{5, 10}, {5, 11}, {2, 4}, {5, 12}};
    GPUMeshletDrawRange range{0, 3, 0, 0};
    MeshletCheckInput in;
    in.instances             = instances;
    in.transparentList       = true;
    in.transparentCandidates = list;
    in.transparentRange      = &range;
    // Entries [0, 3): slot 5 twice (one run), then slot 2; FNV-1a of the materials 3, 7 (bytes 03 00 00 00 07 00 00 00).
    CHECK(formatTransparentListDump(in) == "MESHLET transparent list | instances 2 | materials fnv1a 68659531 | 5:3,2:7");
    range.count = 4; // slot 5 again after slot 2: a new run
    CHECK(formatTransparentListDump(in, 1) == "MESHLET transparent list | instances 3 | materials fnv1a 330e3652 | 5:3,...");
    // Review R6: the hash is order-dependent -- the same two instances in the other order (materials 7, 3) hash differently.
    const std::vector<GPUMeshletCandidate> reversed = {{2, 4}, {5, 10}};
    in.transparentCandidates = reversed;
    range.count = 2;
    CHECK(formatTransparentListDump(in) == "MESHLET transparent list | instances 2 | materials fnv1a 339114f1 | 2:7,5:3");
    in.transparentCandidates = list;
    range.count = 0;
    CHECK(formatTransparentListDump(in) == "MESHLET transparent list | instances 0 | materials fnv1a 811c9dc5 | ");
    range.count = 3;
    in.gate = 1; // an overflow frame wrote no list
    CHECK(formatTransparentListDump(in).empty());
    in.gate = 0;
    in.transparentList = false;
    CHECK(formatTransparentListDump(in).empty());
}

TEST_CASE("F16 closure OIT5: transparent_order_write rewrites the frame's commands before its early returns, with the guard") {
    const std::string code = codeOf("shaders/meshlet_transparent_order.metal");
    const std::string body = kernelBody(code, "transparent_order_write");
    REQUIRE_FALSE(body.empty());
    const std::string draw = "cmd.draw_indexed_primitives(primitive_type::triangle,mesh.indexCount,indices+mesh.indexOffset,1u,"
                             "mesh.vertexOffset,slot);";
    // The mesh lookup also opens the candidate section below: it is pinned together with the command rule and the draw.
    const std::vector<std::string> needles = {
        "if((kTransparency&TRANSPARENCY_BLEND)==0u)return;",
        "constuintpairs=orderedSlots(p,groupSums);",
        "constuintcommands=p.transparentOrderCommands;",
        "if(tid<commands){",
        "constuintslot=tid<pairs?order[2u*tid+1u]:0u;",
        "render_commandcmd(orderIcb.icb,tid);",
        "if(transparentOrderCommandDraws(gate[0],tid,pairs,tid<pairs?admitted[slot]:0u,commands)){"
        "constdeviceGPUMeshInfo&mesh=meshes[instances[slot].meshIndex];" + draw,
        "}else{cmd.reset();}}",
        "if(tid<p.slotCount)fallbackAdmitted[tid]=transparentOrderFallbackAdmission(pairs,commands,admitted[tid]);",
        "if(tid==0u)tCounters->orderShortfall=transparentOrderShortfall(pairs,commands);",
        "if(tid>=pairs||gate[0]!=0u)return;"};
    CHECK(inOrderOnce(body, needles));
    CHECK(countOf(code, "constantGPUOrderIcbContainer&orderIcb[[buffer(21)]]") == 1u);
    CHECK(countOf(code, "constdeviceuint*indices[[buffer(22)]]") == 1u);
    CHECK(countOf(code, "deviceuint*fallbackAdmitted[[buffer(23)]]") == 1u);
    CHECK(countOf(code, "deviceGPUTransparentCounters*tCounters[[buffer(17)]]") >= 1u);
    CHECK(countOf(code, "structGPUOrderIcbContainer{command_buffericb[[id(0)]];};") == 1u);
    // Canaries: a dropped reset, the commands back to every slot, an instance count other than one, the fallback words dropped.
    CHECK_FALSE(inOrderOnce(damage(body, "}else{cmd.reset();}}", "}}"), needles));
    CHECK_FALSE(inOrderOnce(damage(body, "if(tid<commands){", "if(tid<p.slotCount){"), needles));
    CHECK_FALSE(inOrderOnce(damage(body, draw, damage(draw, ",1u,", ",2u,")), needles));
    CHECK_FALSE(inOrderOnce(damage(body, "if(tid<p.slotCount)fallbackAdmitted[tid]=transparentOrderFallbackAdmission(pairs,commands,admitted[tid]);", ""),
                            needles));
}

TEST_CASE("F16 closure OIT5: MeshRenderer sizes, binds and executes the transparent order ICB on the frame's commands") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const std::string ensure = bodyAfter(code, "boolMeshRenderer::ensureTransparentOrderIcbs(boolepisode){");
    REQUIRE_FALSE(ensure.empty());
    const std::vector<std::string> ensureNeedles = {
        "if(!tFrames_[0].candidates)returnfalse;",
        "constu32need=std::min(std::max(tOrderBound_.capacity,tOrderBound_.frame),std::max(slotCap_,1u));",
        "constu32orderCommands=transparentOrderIcbCommands(tOrderIcbCap_,need);",
        "if(orderCommands==tOrderIcbCap_&&tFrames_[0].orderIcb)returnfalse;",
        "orderIcbDesc->setCommandTypes(MTL::IndirectCommandTypeDrawIndexed);",
        "orderIcbDesc->setInheritPipelineState(true);",
        "orderIcbDesc->setInheritBuffers(true);",
        "orderIcbDesc->setMaxVertexBufferBindCount(0);",
        "orderIcbDesc->setMaxFragmentBufferBindCount(0);",
        "if(tOrderIcbRayTracing_)orderIcbDesc->setSupportRayTracing(true);",
        "if(f.orderIcb)m.release(f.orderIcb,MemoryCategory::Scene);",
        "f.orderIcb=m.newIndirectCommandBuffer(orderIcbDesc,orderCommands,MTL::ResourceStorageModePrivate,MemoryCategory::Scene,);",
        // Review R3: a failed allocation throws with the command count (never a null ICB dereferenced).
        "if(!f.orderIcb){orderIcbDesc->release();throwstd::runtime_error(+std::to_string(orderCommands)+);}",
        // Review R2: a new container per allocation, the old one released after the frames in flight (never rewritten in place).
        "if(f.orderIcbContainer)m.release(f.orderIcbContainer,MemoryCategory::Scene);"
        "f.orderIcbContainer=sharedBuffer(sizeof(MTL::ResourceID),);",
        "constMTL::ResourceIDorderIcbId=f.orderIcb->gpuResourceID();",
        "std::memcpy(f.orderIcbContainer->contents(),&orderIcbId,sizeof(orderIcbId));}orderIcbDesc->release();tOrderIcbCap_=orderCommands;"};
    CHECK(inOrderOnce(ensure, ensureNeedles));
    CHECK(countOf(ensure, "if(!f.orderIcbContainer)") == 0u); // canary of R2: the container reused and rewritten in place
    CHECK(countOf(ensure, "slotCap_") == 1u);                 // canary of R1: no command per scene-store slot (only the clamp)
    const std::string frames = bodyAfter(code, "voidMeshRenderer::ensureTransparentFrames(){");
    CHECK(inOrderOnce(frames, {"if(ensureTransparentOrderIcbs(false))++transparentAllocations_;",
                               "swap(f.fallbackAdmitted,u64{slotCap_}*sizeof(u32),);",
                               "ensureTransparentOrderIcbs(true);"}));
    const std::string release = bodyAfter(code, "voidMeshRenderer::releaseTransparentFrames(){");
    CHECK(inOrderOnce(release, {"if(f.orderIcb)m.release(f.orderIcb,MemoryCategory::Scene);f.orderIcb=nullptr;",
                                "if(f.orderIcbContainer)m.release(f.orderIcbContainer,MemoryCategory::Scene);f.orderIcbContainer=nullptr;",
                                "if(f.fallbackAdmitted)m.release(f.fallbackAdmitted,MemoryCategory::Scene);f.fallbackAdmitted=nullptr;",
                                "tOrderIcbCap_=0;", "tOrderCommands_=0;"}));
    const std::string encode = bodyAfter(code, "voidMeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder*enc)const{");
    CHECK(inOrderOnce(encode, {"if(!tf.orderIcb||!tf.orderIcbContainer||!tf.fallbackAdmitted||tOrderCommands_>tOrderIcbCap_||"
                               "tOrderCommands_>slotCount_||!scene_.indexBuffer())throwstd::logic_error();",
                               "t->setAddress(tf.orderIcbContainer->gpuAddress(),MB_T_ORDER_ICB);",
                               "t->setAddress(scene_.indexBuffer()->gpuAddress(),MB_T_INDICES);",
                               "t->setAddress(tf.fallbackAdmitted->gpuAddress(),MB_T_FALLBACK_ADMITTED);",
                               "enc->setComputePipelineState(kernel(kTOrderWrite_));"}));
    CHECK(countOf(code, "tCandTable_=lighting::table(context_,MB_T_ORDER_BIND_COUNT,1);") == 1u);

    const std::string ready = bodyAfter(code, "boolMeshRenderer::transparentOrderIcbReady()const{");
    CHECK(ready == "constTransparentFrameSet&t=tFrames_[frame_.slot];returntransparentDrawReady()&&t.orderIcb!=nullptr&&"
                   "t.fallbackAdmitted!=nullptr&&tOrderCommands_<=tOrderIcbCap_;");
    const std::string fallback = bodyAfter(code, "voidMeshRenderer::bindTransparentFallbackAdmission(MTL4::ArgumentTable*table)const{");
    CHECK(inOrderOnce(fallback, {"if(!table||!transparentOrderIcbReady())throwstd::logic_error();",
                                 "table->setAddress(tFrames_[frame_.slot].fallbackAdmitted->gpuAddress(),TF_INDEXED_ADMITTED);"}));
    const std::string draw = bodyAfter(code, "voidMeshRenderer::encodeTransparentOrderIcb(MTL4::RenderCommandEncoder*enc,MTL::RenderPipelineState*"
                                             "pipeline,MTL::DepthStencilState*depth,MTL4::ArgumentTable*table,MTL::Viewportviewport)const{");
    REQUIRE_FALSE(draw.empty());
    const std::string execute = "enc->executeCommandsInBuffer(tFrames_[frame_.slot].orderIcb,NS::Range::Make(0,tOrderCommands_));";
    const std::vector<std::string> drawNeedles = {
        "if(!enc||!pipeline||!table||!transparentOrderIcbReady()||!scene_.buffers().identity())throwstd::logic_error();",
        "table->setAddress(scene_.buffers().identity()->gpuAddress(),FORWARD_BIND_VISIBLE);",
        "enc->setRenderPipelineState(pipeline);",
        "if(depth&&metal_state::setDepthStencil(enc,depth))++n;",
        "enc->setArgumentTable(table,MTL::RenderStageVertex|MTL::RenderStageFragment);",
        "if(metal_state::setViewport(enc,viewport))++n;",
        "if(tOrderCommands_!=0u){",
        execute,
        "scene_.countCommands(n);"};
    CHECK(inOrderOnce(draw, drawNeedles));
    // Directive R10: no winding and no cull mode; one direct range, the only ICB execution of the file.
    CHECK(countOf(draw, "setFrontFacingWinding") == 0u);
    CHECK(countOf(draw, "setCullMode") == 0u);
    CHECK(countOf(code, "executeCommandsInBuffer(") == 1u);
    // Canaries: the identity bound after the table is set, an indirect execution range, and every scene-store slot executed again.
    CHECK_FALSE(inOrderOnce(damage(draw, "table->setAddress(scene_.buffers().identity()->gpuAddress(),FORWARD_BIND_VISIBLE);", ""), drawNeedles));
    CHECK_FALSE(inOrderOnce(damage(draw, execute, "enc->executeCommandsInBuffer(tFrames_[frame_.slot].orderIcb,rangeAddress);"), drawNeedles));
    CHECK_FALSE(inOrderOnce(damage(draw, execute, "enc->executeCommandsInBuffer(tFrames_[frame_.slot].orderIcb,NS::Range::Make(0,slotCount_));"),
                            drawNeedles));

    // The frame's commands: the engine's bound through transparentOrderFrameCommands, written into the parameters (prepareFrame).
    const std::string prepare = codeOf("src/platform/metal/mesh_renderer.cpp");
    CHECK(inOrderOnce(prepare, {"tOrderCommands_=frame_.transparentList?transparentOrderFrameCommands(tOrderBound_.frame,slotCount_,"
                                "params.corrupt==MeshletCorruption::OCount):0u;",
                                "if(tOrderCommands_>tOrderIcbCap_)throwstd::logic_error();",
                                "p.transparentOrderCommands=tOrderCommands_;",
                                "if(params.corrupt==MeshletCorruption::OCount)p.candidateCapacity=0;"}));
}

TEST_CASE("F16 closure OIT5: the Transparency pass executes the order ICB then the guard's fallback on overflow frames, S7's ICB every frame") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{");
    REQUIRE_FALSE(draw.empty());
    const std::string branch = "if(indexedEveryFrame_){scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,region,true);}"
                               "else{mesh_->encodeTransparentOrderIcb(enc,indexed,depthTest_,indexedTable_,region);"
                               "mesh_->bindTransparentFallbackAdmission(indexedTable_);"
                               "scene_->executeIcbClassRanges(enc,indexedTable_);}";
    CHECK(countOf(draw, branch) == 1u);
    CHECK(countOf(draw, "scene_->bindIcbInputs(indexedTable_);") == 1u); // the fallback's visible list comes from executeIcbClassRanges
    CHECK(countOf(draw, "if(!indexedOverflowAllowed_&&!indexedEveryFrame_)return;") == 1u);
    CHECK(draw.find("mesh_->bindTransparentAdmission(indexedTable_);") < draw.find(branch));
    CHECK(draw.find(branch) < draw.find("enc->setArgumentTable(rasterTable_,MTL::RenderStageFragment);"));
    const std::string ready = bodyAfter(code, "boolTransparencyPasses::indexedReady()const{");
    CHECK(inOrderOnce(ready, {"if(!indexedTable_||!scene_||!scene_->icbReady(indexedEveryFrame_))returnfalse;",
                              "if(!indexedEveryFrame_&&(!mesh_||!mesh_->transparentOrderIcbReady()))returnfalse;",
                              "returnpipelines_.isFinal(h)&&pipelines_.render(h)!=nullptr;"}));
    // Canary: the fallback dropped (a short order ICB would truncate the list).
    CHECK(countOf(damage(draw, "scene_->executeIcbClassRanges(enc,indexedTable_);", ""), branch) == 0u);

    // SceneRenderer::executeIcbClassRanges: the F5 ICB's class ranges in the caller's state (no pipeline, depth, viewport, winding, cull).
    const std::string scene = codeOf("src/platform/metal/scene_renderer.cpp");
    const std::string ranges = bodyAfter(scene, "voidSceneRenderer::executeIcbClassRanges(MTL4::RenderCommandEncoder*enc,MTL4::ArgumentTable*table)const{");
    REQUIRE_FALSE(ranges.empty());
    CHECK(inOrderOnce(ranges, {"if(!enc||!table||!icbReady(false))throwstd::logic_error();",
                               "table->setAddress(fs.visible->gpuAddress(),BindVisible);",
                               "enc->setArgumentTable(table,MTL::RenderStageVertex|MTL::RenderStageFragment);",
                               "enc->executeCommandsInBuffer(fs.icb,NS::Range::Make(r.firstCommand,r.commandCount));",
                               "count(0,n);"}));
    for (const char* forbidden : {"setRenderPipelineState", "setDepthStencil", "setViewport", "setFrontFacingWinding", "setCullMode"})
        CHECK(ranges.find(forbidden) == std::string::npos);

    const std::string engine = codeOf("src/app/engine_f16_oit.cpp");
    const std::string init   = bodyAfter(engine, "voidEngine::initF16Oit(){");
    CHECK(inOrderOnce(init, {"if(transparency_&&renderer_&&mesh_&&transparency_->sunRay())renderer_->setIcbRayTracing(true);",
                             "if(transparency_&&mesh_&&transparency_->sunRay())mesh_->setTransparentOrderIcbRayTracing(true);"}));
    // The engine's bound reaches the renderer before the frame's requests (a growth stays in the activation accounting).
    const std::string prepare = bodyAfter(engine, "boolEngine::prepareF16TransparentList(){");
    CHECK(inOrderOnce(prepare, {"mesh_->setTransparentOrderBound(transparentOrderBound(*store_));", "mesh_->requestTransparentKernels(false);"}));
    const std::string load = bodyAfter(engine, "voidEngine::loadF16TransparentList(){");
    CHECK(inOrderOnce(load, {"mesh_->setTransparentOrderBound(transparentOrderBound(*store_));", "mesh_->requestTransparentKernels(true);"}));
    const std::string header = codeOf("src/platform/metal/mesh_renderer.h");
    CHECK(countOf(header, "voidsetTransparentOrderIcbRayTracing(boolon){tOrderIcbRayTracing_=on;}") == 1u);
    CHECK(countOf(header, "MTL::IndirectCommandBuffer*orderIcb=nullptr;MTL::Buffer*orderIcbContainer=nullptr;MTL::Buffer*fallbackAdmitted=nullptr;") == 1u);
}
