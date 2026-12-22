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

#include <algorithm>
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
    CHECK(MB_T_ORDER_BIND_COUNT == 23u); // second review: guard = detection, no fallback admission words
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

TEST_CASE("F16 closure OIT5: transparent_order_write rewrites the frame's commands before its early returns, with the detection") {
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
        "if(tid==0u)tCounters->orderShortfall=transparentOrderShortfall(pairs,commands);",
        "if(tid>=pairs||gate[0]!=0u)return;"};
    CHECK(inOrderOnce(body, needles));
    CHECK(countOf(code, "constantGPUOrderIcbContainer&orderIcb[[buffer(21)]]") == 1u);
    CHECK(countOf(code, "constdeviceuint*indices[[buffer(22)]]") == 1u);
    CHECK(countOf(code, "fallbackAdmitted") == 0u); // second review: no fallback words (guard = detection, bound proven)
    CHECK(countOf(code, "[[buffer(23)]]") == 0u);
    CHECK(countOf(code, "deviceGPUTransparentCounters*tCounters[[buffer(17)]]") >= 1u);
    CHECK(countOf(code, "structGPUOrderIcbContainer{command_buffericb[[id(0)]];};") == 1u);
    // Canaries: a dropped reset, the commands back to every slot, an instance count other than one, the shortfall counter dropped.
    CHECK_FALSE(inOrderOnce(damage(body, "}else{cmd.reset();}}", "}}"), needles));
    CHECK_FALSE(inOrderOnce(damage(body, "if(tid<commands){", "if(tid<p.slotCount){"), needles));
    CHECK_FALSE(inOrderOnce(damage(body, draw, damage(draw, ",1u,", ",2u,")), needles));
    CHECK_FALSE(inOrderOnce(damage(body, "if(tid==0u)tCounters->orderShortfall=transparentOrderShortfall(pairs,commands);", ""), needles));
}

TEST_CASE("F16 closure OIT5: MeshRenderer sizes, binds and executes the transparent order ICB on the frame's commands") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const std::string ensure = bodyAfter(code, "boolMeshRenderer::ensureTransparentOrderIcbs(boolloading){");
    REQUIRE_FALSE(ensure.empty());
    const std::vector<std::string> ensureNeedles = {
        // Second review item 1(c): the need and the growth clamped to the bound's slot capacity (transparentOrderIcbCommands).
        "constu32orderCommands=transparentOrderIcbCommands(tOrderIcbCap_,std::max(tOrderBound_.capacity,tOrderBound_.frame),tOrderBound_.slots);",
        "if(orderCommands==tOrderIcbCap_&&tFrames_[0].orderIcb)returnfalse;",
        "orderIcbDesc->setCommandTypes(MTL::IndirectCommandTypeDrawIndexed);",
        "orderIcbDesc->setInheritPipelineState(true);",
        "orderIcbDesc->setInheritBuffers(true);",
        "orderIcbDesc->setMaxVertexBufferBindCount(0);",
        "orderIcbDesc->setMaxFragmentBufferBindCount(0);",
        "if(tOrderIcbRayTracing_)orderIcbDesc->setSupportRayTracing(true);",
        // Review R3 / second review item 4: every new ICB and container first; a failure releases the new ones and throws.
        "icbs[i]=m.newIndirectCommandBuffer(orderIcbDesc,orderCommands,MTL::ResourceStorageModePrivate,MemoryCategory::Scene,);",
        "if(icbs[i])containers[i]=m.newBuffer(std::max<u64>(sizeof(MTL::ResourceID),16),MTL::ResourceStorageModeShared,MemoryCategory::Scene,);",
        "if(!icbs[i]||!containers[i]){for(size_tk=0;k<=i;++k){if(icbs[k])m.release(icbs[k],MemoryCategory::Scene);"
        "if(containers[k])m.release(containers[k],MemoryCategory::Scene);}orderIcbDesc->release();"
        "throwstd::runtime_error(+std::to_string(orderCommands)+);}",
        "constMTL::ResourceIDorderIcbId=icbs[i]->gpuResourceID();",
        "std::memcpy(containers[i]->contents(),&orderIcbId,sizeof(orderIcbId));}orderIcbDesc->release();",
        // ... then the swap: the old ones released after the frames in flight (review R2: never rewritten in place).
        "if(f.orderIcb)m.release(f.orderIcb,MemoryCategory::Scene);if(f.orderIcbContainer)m.release(f.orderIcbContainer,MemoryCategory::Scene);"
        "f.orderIcb=icbs[i];f.orderIcbContainer=containers[i];}tOrderIcbCap_=orderCommands;"};
    CHECK(inOrderOnce(ensure, ensureNeedles));
    CHECK(countOf(ensure, "f.orderIcb=m.") == 0u);   // canary of R3: no slot's ICB replaced before every new one exists
    CHECK(countOf(ensure, "slotCap_") == 0u);         // canary of R1/1(c): no command per scene-store slot, the clamp is the bound's
    CHECK(countOf(ensure, "sharedBuffer(") == 0u);    // a failed container allocation is checked, never dereferenced
    // Canary of the all-or-nothing rule: the swap moved into the allocation loop is caught.
    CHECK_FALSE(inOrderOnce(damage(ensure, "std::memcpy(containers[i]->contents(),&orderIcbId,sizeof(orderIcbId));}orderIcbDesc->release();",
                                   "std::memcpy(containers[i]->contents(),&orderIcbId,sizeof(orderIcbId));tFrames_[i].orderIcb=icbs[i];}"
                                   "orderIcbDesc->release();"),
                            ensureNeedles));
    // Second review item 1(a): requestTransparentKernels is the only caller (the load, or the engine's request inside the activation
    // accounting); neither ensureTransparentFrames (08's structure episode) nor prepareTransparentList grows the order ICBs.
    CHECK(countOf(code, "ensureTransparentOrderIcbs(") == 2u); // the definition and the one call
    const std::string request = bodyAfter(code, "voidMeshRenderer::requestTransparentKernels(boolloading){");
    CHECK(inOrderOnce(request, {"ensureTransparentFrames();", "if(ensureTransparentOrderIcbs(loading))++transparentAllocations_;"}));
    const std::string frames = bodyAfter(code, "voidMeshRenderer::ensureTransparentFrames(){");
    CHECK(countOf(frames, "ensureTransparentOrderIcbs") == 0u);
    CHECK(countOf(frames, "fallbackAdmitted") == 0u);
    const std::string list = bodyAfter(code, "voidMeshRenderer::prepareTransparentList(constFrameParams&params){");
    CHECK(countOf(list, "ensureTransparentOrderIcbs") == 0u);
    CHECK(countOf(list, "tOrderFrame_[params.slot]=params.frameIndex;") == 1u);
    const std::string release = bodyAfter(code, "voidMeshRenderer::releaseTransparentFrames(){");
    CHECK(inOrderOnce(release, {"if(f.orderIcb)m.release(f.orderIcb,MemoryCategory::Scene);f.orderIcb=nullptr;",
                                "if(f.orderIcbContainer)m.release(f.orderIcbContainer,MemoryCategory::Scene);f.orderIcbContainer=nullptr;",
                                "tOrderIcbCap_=0;", "tOrderCommands_=0;",
                                "if(!tFrames_[0].candidates)return;"}));
    const std::string encode = bodyAfter(code, "voidMeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder*enc)const{");
    CHECK(inOrderOnce(encode, {"if(!tf.orderIcb||!tf.orderIcbContainer||tOrderCommands_>tOrderIcbCap_||tOrderCommands_>slotCount_||"
                               "!scene_.indexBuffer())throwstd::logic_error();",
                               "t->setAddress(tf.orderIcbContainer->gpuAddress(),MB_T_ORDER_ICB);",
                               "t->setAddress(scene_.indexBuffer()->gpuAddress(),MB_T_INDICES);",
                               "enc->setComputePipelineState(kernel(kTOrderWrite_));"}));
    CHECK(countOf(code, "fallbackAdmitted") == 0u);
    CHECK(countOf(code, "tCandTable_=lighting::table(context_,MB_T_ORDER_BIND_COUNT,1);") == 1u);

    const std::string ready = bodyAfter(code, "boolMeshRenderer::transparentOrderIcbReady()const{");
    CHECK(ready == "constTransparentFrameSet&t=tFrames_[frame_.slot];returntransparentDrawReady()&&t.orderIcb!=nullptr&&"
                   "tOrderCommands_<=tOrderIcbCap_;");
    CHECK(countOf(code, "bindTransparentFallbackAdmission") == 0u);
    // Detection (second review): the counted short frames, the first one's produced index, and the unconsumed slot's shortfall.
    const std::string consume = bodyAfter(code, "voidMeshRenderer::consumeTransparentOrder(u32slot){");
    CHECK(countOf(consume, "if(transparentOrderShortFrames_++==0u)tOrderShortFirstFrame_=tOrderFrame_[slot];") == 1u);
    const std::string shortfall = bodyAfter(code, "u32MeshRenderer::transparentOrderShortfall(u32slot)const{");
    CHECK(shortfall == "if(slot>=tOrderPending_.size()||!tOrderPending_[slot])return0u;returntransparentCounters(slot).orderShortfall;");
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
    CHECK(countOf(prepare, "ensureTransparentOrderIcbs") == 0u); // second review item 1(a): prepareFrame never allocates them
}

TEST_CASE("F16 closure OIT5 third review item 5: a run-time growth of the order ICB is a measured structure change, as F5's") {
    // The growth (ensureTransparentOrderIcbs true) bumps transparentAllocations_ inside requestTransparentKernels; the engine's only
    // run-time request is bracketed by that counter and adds a measured structure change (recorder_.scene.structureChanges, the
    // report's scene.structure_changes) exactly when it moved -- also for spawns of an already active blended material, which reach
    // the same request every frame the lane wants its kernels.  The load's request is not a measured frame.
    const std::string mesh = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const std::string request = bodyAfter(mesh, "voidMeshRenderer::requestTransparentKernels(boolloading){");
    CHECK(countOf(request, "if(ensureTransparentOrderIcbs(loading))++transparentAllocations_;") == 1u);
    const std::string header = codeOf("src/platform/metal/mesh_renderer.h");
    CHECK(countOf(header, "[[nodiscard]]u64transparentAllocations()const{returntransparentAllocations_;}") == 1u);

    const std::string lane = codeOf("src/app/engine_f16_oit.cpp");
    const std::string prepare = bodyAfter(lane, "boolEngine::prepareF16TransparentList(){");
    REQUIRE_FALSE(prepare.empty());
    const std::string counted = "if(mesh_->transparentAllocations()!=before&&measuring())++recorder_.scene.structureChanges;";
    const std::vector<std::string> needles = {"mesh_->setTransparentOrderBound(transparentOrderBound(*store_));",
                                              "if(transparentKernelsWanted(facts)){",
                                              "constu64before=mesh_->transparentAllocations();",
                                              "mesh_->requestTransparentKernels(false);",
                                              counted,
                                              "noteF16ActivationAllocations(allocationsBefore,false);"};
    CHECK(inOrderOnce(prepare, needles));
    // The one run-time request of the engine and the one load request (whose growth is the load's, before any measured frame).
    std::string engine = lane + codeOf("src/app/engine.cpp");
    CHECK(countOf(engine, "requestTransparentKernels(false)") == 1u);
    CHECK(countOf(engine, "requestTransparentKernels(true)") == 1u);
    CHECK(countOf(bodyAfter(lane, "voidEngine::loadF16TransparentList(){"), "mesh_->requestTransparentKernels(true);") == 1u);
    // Canaries: the count removed, or taken before the request.
    CHECK_FALSE(inOrderOnce(damage(prepare, counted, ""), needles));
    CHECK_FALSE(inOrderOnce(damage(damage(prepare, counted, ""), "constu64before=mesh_->transparentAllocations();",
                                   "constu64before=mesh_->transparentAllocations();" + counted),
                            needles));
}

TEST_CASE("F16 closure OIT5 fourth-sixth review item 1: a forced full, a reallocation or a past-threshold sync is loadAll alone, never the frame ring") {
    // The whole mirror (~300 MB at 1M instances) through the frame ring (<= 128 MiB) took a one-off "Upload overflow" buffer and
    // grew the ring for good.  stageFrame routes a forced full, a reallocation and (sixth review item 1) any sync whose frame-ring
    // bytes exceed a quarter of the ring to loadAll (after waitIdle: the frames in flight read the buffers) and returns before any
    // frame-ring copy (fifth review item 1: a reallocation used to fall through and stage the full buffers a second time); loadAll
    // stages every buffer in chunks no larger than the staging ring.
    const std::string code = codeOf("src/platform/metal/gpu_scene_buffers.cpp");
    const std::string stage = bodyAfter(code, "u64GpuSceneBuffers::stageFrame(constSceneStore&store){");
    REQUIRE_FALSE(stage.empty());
    const std::string decide =
        "constu32route=wholeGate_.route(++stagedSyncs_,st.forcedFull,reallocated,st.uploadBytes,ring.frameBytes,ring.capacity);";
    const std::string whole = "if(route!=WholeUploadNone){";
    const std::string tail = "lastWholeUpload_=route;context_.waitIdle();constu64whole=loadAll(store);defaultScatterDestinations();"
                             "returnwhole;";
    const auto wholeBodyOk = [&](const std::string& text) {
        const std::string body = bodyAfter(text, whole);
        return body.size() >= tail.size() && body.compare(body.size() - tail.size(), tail.size(), tail) == 0 &&
               body.rfind("if(reallocated)LOG_WARN();", 0) == 0 && countOf(body, "frameUploads().allocate") == 0u;
    };
    CHECK(wholeBodyOk(stage));
    // The whole-mirror block precedes the frame-ring staging (the stage lambda, the motion-parent and structure copies), which no
    // longer needs a reallocation exception; reserve runs once, before it.
    CHECK(inOrderOnce(stage, {"constboolreallocated=reserve(store);", "constSceneSyncStats&st=store.stats();", decide, whole,
                              "u64bytes=0;", "constautostage=[&]", "if(st.motionParentsChanged){", "if(st.structure){"}));
    CHECK(countOf(stage, "loadAll(store)") == 1u);
    CHECK(countOf(stage, "&&!reallocated") == 0u);
    CHECK(countOf(stage, "if(reallocated){") == 0u);
    const std::string load = bodyAfter(code, "u64GpuSceneBuffers::loadAll(constSceneStore&store){");
    REQUIRE_FALSE(load.empty());
    CHECK(inOrderOnce(load, {"constu64chunkMax=context_.staging().stats().capacity;", "for(u64offset=0;offset<size;){",
                             "constu64n=std::min(size-offset,chunkMax);", "context_.stagingAllocate(n);", "fill(staging.cpu,offset,n);",
                             "constu64at=dstBase+offset;", "enc->copyFromBuffer(staging.buffer,staging.offset,dst,at,n);", "offset+=n;",
                             "context_.flushUploads();", "returnbytes;"}));
    CHECK(countOf(code, "stagingAllocate(size)") == 0u);
    CHECK(countOf(code, "frameUploads().allocate") == 2u); // stageFull and the delta records only
    // The exit log of the rings' capacities and overflow buffers (the device evidence reads it).
    CHECK(countOf(readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "src/app/engine.cpp"),
                  "\"Upload rings at exit: frame ring %llu bytes (%u overflow buffers), staging ring %llu bytes (%u overflow buffers)\"") == 1u);
    // Canaries: the block removed (everything falls through to the frame ring); the fourth-review condition (a reallocation falls
    // through after its loadAll); no wait for the frames in flight; the fifth-review condition (no threshold).
    CHECK(bodyAfter(damage(stage, whole, "if(false){"), whole).empty());
    CHECK(bodyAfter(damage(stage, whole, "if(st.forcedFull&&!reallocated){"), whole).empty());
    CHECK_FALSE(wholeBodyOk(damage(stage, "context_.waitIdle();constu64whole", "constu64whole")));
    CHECK_FALSE(inOrderOnce(damage(stage, decide, "constu32route=(st.forcedFull||reallocated)?1u:0u;"), {decide}));
    CHECK_FALSE(inOrderOnce(damage(load, "constu64n=std::min(size-offset,chunkMax);", "constu64n=size-offset;"),
                            {"constu64n=std::min(size-offset,chunkMax);"}));
}

TEST_CASE("F16 closure OIT5: the Transparency pass executes the order ICB alone on overflow frames, S7's ICB every frame") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{");
    REQUIRE_FALSE(draw.empty());
    const std::string branch = "if(indexedEveryFrame_)scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,region,true);"
                               "elsemesh_->encodeTransparentOrderIcb(enc,indexed,depthTest_,indexedTable_,region);";
    const std::vector<std::string> needles = {"if(!indexedOverflowAllowed_&&!indexedEveryFrame_)return;",
                                              "scene_->bindIcbInputs(indexedTable_);",
                                              "mesh_->bindTransparentAdmission(indexedTable_);",
                                              "constMTL::Viewportregion{0.0,0.0,double(regionWidth_),double(regionHeight_),0.0,1.0};",
                                              branch,
                                              "enc->setArgumentTable(rasterTable_,MTL::RenderStageFragment);"};
    CHECK(inOrderOnce(draw, needles));
    const std::string ready = bodyAfter(code, "boolTransparencyPasses::indexedReady()const{");
    CHECK(inOrderOnce(ready, {"if(!indexedTable_||!scene_||!scene_->icbReady(indexedEveryFrame_))returnfalse;",
                              "if(!indexedEveryFrame_&&(!mesh_||!mesh_->transparentOrderIcbReady()))returnfalse;",
                              "returnpipelines_.isFinal(h)&&pipelines_.render(h)!=nullptr;"}));
    // Second review item 2 (guard = detection, bound proven): no F5-ICB fallback draw on overflow frames -- the whole visible scene
    // would go through transparency_vs again (13b's cost).
    CHECK(countOf(code, "executeIcbClassRanges") == 0u);
    CHECK(countOf(code, "bindTransparentFallbackAdmission") == 0u);
    CHECK(countOf(codeOf("src/platform/metal/scene_renderer.cpp"), "executeIcbClassRanges") == 0u);
    CHECK(countOf(codeOf("src/platform/metal/scene_renderer.h"), "executeIcbClassRanges") == 0u);
    // Canaries: the F5 ICB on overflow frames again, or the fallback appended after the order ICB.
    CHECK_FALSE(inOrderOnce(damage(draw, branch, "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,region,indexedEveryFrame_);"), needles));
    const std::string appended = damage(draw, branch, branch + "scene_->executeIcbClassRanges(enc,indexedTable_);");
    const bool appendedAccepted = inOrderOnce(appended, needles) && countOf(appended, "executeIcbClassRanges") == 0u;
    CHECK_FALSE(appendedAccepted);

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
    CHECK(countOf(header, "MTL::IndirectCommandBuffer*orderIcb=nullptr;MTL::Buffer*orderIcbContainer=nullptr;};") == 1u);
    CHECK(countOf(header, "fallbackAdmitted") == 0u);
}
