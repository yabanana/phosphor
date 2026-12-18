// F16 ticket 20b (engine side, brief 20b): the bench rig clip-blend-orbit (B1 scenario, B2 the ClipChecker texture, B3 the orbit camera,
// B4 the lit panes through a real ECS and GpuScene) and the --debug-transparency-corrupt lag switch (L1 the lag import, L2 the lag graph
// and its barriers, L3 the graph without the switch, L4 the identity row, L5 the pass name, L6 the module wiring as source scans).
// Every expected value is typed from the ticket or from brief 20b, none is produced by the code under test.  No GPU: portable doctests
// and source scans only; the lag switch on the device and the identity runs belong to the final battery.

#include <doctest/doctest.h>

#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/scene_extract.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_blend_gate.cpp) -----------------------------------------------------------------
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

// `code` with the one occurrence of `from` replaced by `to` (the anchor is required to exist exactly once).
std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- graph helpers (copies of tests/test_transparency_pass.cpp) ---------------------------------------------------------------------
struct StateUnderTest : TransparencyPassState {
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

StateUnderTest presentState() {
    StateUnderTest s;
    s.update(facts(true, 4, true, true));
    return s;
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

struct StandIn {
    rg::TextureRef depth;
    rg::TextureRef hdr;
    TransparencyGraphRefs refs;
};

// The 09a stand-in: an opaque raster pass that creates the depth (1280 x 720) and an ID target, a compute "fog" that reads the depth and
// creates the HDR (960 x 540), the Transparency passes (RGBA16Float HDR, Depth32Float depth) and a compute "post".
StandIn buildLagStandIn(rg::RenderGraph& g, const TransparencyPassState& state, const TransparencyDrawRefs& draw) {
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
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// A barrier at a position in [first, last] (Queue scope only when `queueOnly`) whose producer side includes `after`, whose consumer side
// includes `before` and whose causing resources include `resource`.
bool hasBarrierFor(const rg::CompiledGraph& c, u32 first, u32 last, bool queueOnly, rg::Stages after, rg::Stages before, u32 resource) {
    for (const rg::PassBarriers& pb : c.barriers) {
        if (pb.position < first || pb.position > last) continue;
        for (const rg::Barrier& b : pb.barriers) {
            if (queueOnly && b.scope != rg::BarrierScope::Queue) continue;
            if ((b.afterStages & after) == 0 || (b.beforeStages & before) == 0) continue;
            if (std::find(b.resources.begin(), b.resources.end(), resource) != b.resources.end()) return true;
        }
    }
    return false;
}

// Any barrier of the graph that names the Blit stage on either side.
bool anyBlitBarrier(const rg::CompiledGraph& c) {
    for (const rg::PassBarriers& pb : c.barriers)
        for (const rg::Barrier& b : pb.barriers)
            if (((b.afterStages | b.beforeStages) & rg::StageBlit) != 0) return true;
    return false;
}

// --- B4: the rig through a real ECS and GpuScene -----------------------------------------------------------------------------------
struct World20b {
    GpuScene                 scene;
    ECS                      ecs;
    test::NullTextureManager textures;
};

const TransformComponent& transformOf(const World20b& w, EntityID e) { return w.ecs.getComponent<TransformComponent>(e); }
const GPUMaterial& materialOf(const World20b& w, EntityID e) {
    return w.scene.materials()[w.ecs.getComponent<MeshInstanceComponent>(e).materialIndex];
}
u32 materialIndexOf(const World20b& w, const char* name) {
    const std::optional<u32> index = w.scene.findMaterial(name);
    REQUIRE_MESSAGE(index.has_value(), name);
    return index.value_or(0u);
}
bool sameVec(const glm::vec3& a, const glm::vec3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
bool nearVec(const glm::vec3& a, const glm::vec3& b, float tolerance) {
    return std::fabs(a.x - b.x) <= tolerance && std::fabs(a.y - b.y) <= tolerance && std::fabs(a.z - b.z) <= tolerance;
}

// --- L6: the module scans ----------------------------------------------------------------------------------------------------------
const char* const MODULE_PREPARE = "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){";
const char* const MODULE_ADD =
    "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,rg::TextureRefdepth,constTransparencyDrawRefs&draw){";
const char* const MODULE_COMPOSITE = "voidTransparencyPasses::encodeComposite(rg::PassContext&ctx)const{";
const char* const MODULE_BIND      = "voidTransparencyPasses::bindFrame(MetalGraphExecutor&executor,u32slot){";

const char* const LAG_BIND_LINE = "if(lagRef_.valid())executor.bindTexture(lagRef_,lag_);";
const char* const LAG_COMPOSITE = "ctx.texture(lagRef_.valid()?lagRef_:accumulation_)";

// F16 closure (20b lag-reset hazards, residue W10-R10; review of the reset): the rule's lines.
const char* const MODULE_DECLARE_LAG = "voidTransparencyPasses::declareLag(rg::RenderGraph&graph,rg::TextureRefdepth,TransparencyDrawRefs&reads){";
const char* const MODULE_UPDATE_LAG  = "voidTransparencyPasses::updateLag(constTransparencyFrameParams&params){";
const char* const LAG_RESET_RULE =
    "if(action==TransparencyLagAction::Reallocate||(action==TransparencyLagAction::Identity&&!lagResetDisabled_)){lagReset_=true;"
    "++lagResetCount_;if(lagResetFrames_.size()<LagResetListMax)lagResetFrames_.push_back(params.frameIndex);}";
const char* const LAG_RESET_CAP = "staticconstexprsize_tLagResetListMax=64;";
const char* const LAG_LAST = "lagLast_={true,params.regionWidth,params.regionHeight,params.sceneEpoch};";
const char* const LAG_ALLOC = "if(!lag_||static_cast<u32>(lag_->width())!=d.width||static_cast<u32>(lag_->height())!=d.height){";

bool lagModuleOk(const std::string& code) {
    const std::string declare = bodyAfter(code, MODULE_DECLARE_LAG);
    const std::string update  = bodyAfter(code, MODULE_UPDATE_LAG);
    return !declare.empty() && !update.empty() &&
           // prepareFrame: the rule runs before the parameter word is built, and the word carries the module's own decision.
           inOrderOnce(bodyAfter(code, MODULE_PREPARE), {"updateLag(params);", "TransparencyFrameParamsword=params;", "word.lagReset=lagReset_;", "prepareLights(word)"}) &&
           // updateLag: both launch kinds want the target, a frame without the import breaks the chain, the decision is the portable function's
           // with the frame's region and scene epoch, only a reallocation and (unless the control disables it) the identity reset are recorded,
           // and the frame becomes the last writer.
           inOrderOnce(update, {"lagWanted_=params.corrupt==TRANSPARENCY_CORRUPT_LAG||params.corrupt==TRANSPARENCY_CORRUPT_LAG_NO_RESET;",
                                "lagResetDisabled_=params.corrupt==TRANSPARENCY_CORRUPT_LAG_NO_RESET;", "lagReset_=false;",
                                "if(!lagWanted_||!present()){lagLast_.carried=false;return;}", "transparencyLagAction(lag_!=nullptr,",
                                "params.regionWidth,params.regionHeight,params.sceneEpoch);", LAG_RESET_RULE, LAG_LAST}) &&
           countOf(code, "transparencyLagAction(") == 1 && countOf(code, "lagLast_=") == 1 && countOf(code, "lagLast_.carried=") == 1 &&
           countOf(code, "lagReset_=") == 2 && countOf(code, "lagCarried_") == 0 && countOf(code, "invalidateLag") == 0 &&
           // declareLag: no allocation unless the target is missing or really resized (O7: a same-size reset allocates nothing), the import is
           // declared after it.
           inOrderOnce(declare, {"lagRef_={};", "if(!lagWanted_||!present())return;", LAG_ALLOC, "lagRef_=reads.lag;"}) &&
           inOrderOnce(bodyAfter(code, MODULE_ADD),
                       {"declareSunCsmReads(reads);", "declareLag(graph,depth,reads);", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);"}) &&
           countOf(bodyAfter(code, MODULE_COMPOSITE), LAG_COMPOSITE) == 1 &&
           inOrderOnce(bodyAfter(code, MODULE_BIND), {"prepareSunCsm(executor);", LAG_BIND_LINE}) && countOf(code, "declareLag(") == 2 &&
           countOf(code, "copyFromTexture(acc,lag);") == 1 && countOf(code, "replaceRegion(") == 1 && countOf(code, "release(lag_,") == 2;
}

// Review of the reset: the engine's side (the epoch and the frame index reach the module, no hook is left), the composite's side (the flag selects
// the identity) and the parameter word's side.
bool lagEpochWiringOk(const std::string& engine, const std::string& oit, const std::string& rules, const std::string& shader) {
    return countOf(engine, "++sceneEpoch_;") == 2 && countOf(engine, "invalidateLag") == 0 &&
           countOf(oit, "params.sceneEpoch=sceneEpoch_;") == 1 && countOf(oit, "params.frameIndex=presentedFrames_;") == 1 &&
           countOf(oit, "params.regionWidth=renderWidth;params.regionHeight=renderHeight;") == 1 &&
           countOf(rules, "if(f.lagReset)p.flags|=TRANSPARENCY_PARAM_LAG_RESET;") == 1 &&
           countOf(shader, "(params.flags&TRANSPARENCY_PARAM_LAG_RESET)!=0u?half4(0.0h,0.0h,0.0h,1.0h):acc.read(gid);") == 1;
}

} // namespace

TEST_CASE("F16 20b B1: clip-blend-orbit is a bench scene outside every rig list") {
    CHECK(TransparencyValidation::validScenario("clip-blend-orbit"));
    CHECK_FALSE(TransparencyValidation::validScenario("clip-blend-orbit/bg=1"));
    const TransparencyScenarioSpec orbit = TransparencyValidation::spec("clip-blend-orbit");
    CHECK(orbit.clipOrbit);
    CHECK(orbit.paneRoom);
    CHECK_FALSE(orbit.bg);
    CHECK(orbit.base == "clip-blend-orbit");
    CHECK(orbit.environment == 0.0f);
    CHECK_FALSE(TransparencyValidation::spec("pane-room").clipOrbit);
    CHECK_FALSE(TransparencyValidation::spec("pane-room/bg=1").clipOrbit);
    const std::array<std::span<const std::string_view>, 5> lists{TransparencyValidation::scenarios(), TransparencyValidation::litScenarios(),
                                                                  TransparencyValidation::litVariantScenarios(),
                                                                  TransparencyValidation::litShadowScenarios(),
                                                                  TransparencyValidation::rasterScenarios()};
    for (const std::span<const std::string_view>& list : lists)
        for (const std::string_view name : list) CHECK(name != "clip-blend-orbit");
}

TEST_CASE("F16 20b B2: the ClipChecker texture") {
    const std::vector<u8> rgba = TransparencyValidation::clipChecker();
    REQUIRE(rgba.size() == 196608u); // 256 x 192 x 4
    const auto red = [&](size_t x, size_t y) { return rgba[(y * 256u + x) * 4u]; };
    CHECK(red(0, 0) == 64);
    CHECK(red(15, 15) == 64);
    CHECK(red(16, 0) == 255);
    CHECK(red(0, 16) == 255);
    CHECK(red(16, 16) == 64);
    CHECK(red(255, 191) == 64);  // cells 15 + 11 = 26, even
    CHECK(red(240, 175) == 255); // cells 15 + 10 = 25, odd
    const size_t alphaAt = (static_cast<size_t>(33) * 256u + 17u) * 4u + 3u;
    CHECK(rgba[alphaAt] == 255);
    const size_t texel16 = (static_cast<size_t>(0) * 256u + 16u) * 4u;
    CHECK(rgba[texel16 + 1u] == rgba[texel16]);
    CHECK(rgba[texel16 + 2u] == rgba[texel16]);
}

TEST_CASE("F16 20b B3: the orbit camera and the bench's scripted camera") {
    glm::vec3 p{1.0f, 1.0f, 1.0f};
    glm::vec3 t{1.0f, 1.0f, 1.0f};
    TransparencyValidation::clipOrbitCamera(0.0, p, t);
    CHECK(sameVec(p, glm::vec3(0.0f, 1.6f, 4.5f)));
    CHECK(sameVec(t, glm::vec3(0.0f, 1.2f, -3.0f)));
    const glm::vec3 plus(1.5593377f, 1.6f, 4.3361070f);
    const glm::vec3 minus(-1.5593377f, 1.6f, 4.3361070f);
    TransparencyValidation::clipOrbitCamera(0.5, p, t);
    CHECK(nearVec(p, plus, 1e-5f));
    TransparencyValidation::clipOrbitCamera(1.5, p, t);
    CHECK(nearVec(p, minus, 1e-5f));
    TransparencyValidation::clipOrbitCamera(1.0, p, t);
    CHECK(std::fabs(p.x) <= 1e-5f);
    CHECK(std::fabs(p.z - 4.5f) <= 1e-5f);

    const TransparencyValidation bench("clip-blend-orbit");
    bool cut = true;
    glm::vec3 position{0.0f, 0.0f, 0.0f};
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    CHECK(bench.scriptedCamera(0.5, position, target, cut));
    CHECK_FALSE(cut);
    CHECK(nearVec(position, plus, 1e-5f));
    CHECK(sameVec(target, glm::vec3(0.0f, 1.2f, -3.0f)));
    CHECK_FALSE(bench.scriptedCamera(std::numeric_limits<double>::quiet_NaN(), position, target, cut));
    const TransparencyValidation room("pane-room");
    CHECK_FALSE(room.scriptedCamera(0.5, position, target, cut));

    const CameraSetup camera = bench.getDefaultCamera();
    CHECK(sameVec(camera.position, glm::vec3(0.0f, 1.6f, 4.5f)));
    CHECK(sameVec(camera.target, glm::vec3(0.0f, 1.2f, -3.0f)));
    CHECK(camera.distance == 7.511f);
    CHECK_FALSE(camera.orbit);
}

TEST_CASE("F16 20b B4: clip-blend-orbit builds pane-room with two lit panes, pane A textured") {
    REQUIRE(TransparencyValidation::validScenario("clip-blend-orbit"));
    World20b w;
    TransparencyValidation bench("clip-blend-orbit");
    bench.setup(w.ecs, w.scene, w.textures);
    CHECK(std::as_const(w.ecs).getArray<MeshInstanceComponent>().size() == 259u);
    REQUIRE(bench.blended().size() == 2u);
    CHECK(bench.backdrop().size() == 257u);
    std::vector<GPULight> lights;
    extractLights(w.ecs, lights);
    CHECK(lights.size() == 2u);

    // Pane A: (0, 1.2, 0), scale (2, 1.5, 1), lit, blended, single-sided, textured.
    const EntityID a = bench.blended()[0];
    CHECK(sameVec(transformOf(w, a).position, glm::vec3(0.0f, 1.2f, 0.0f)));
    CHECK(sameVec(transformOf(w, a).scale, glm::vec3(2.0f, 1.5f, 1.0f)));
    const u32 indexA = materialIndexOf(w, "clip-blend-orbit-pane-a");
    CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(a).materialIndex == indexA);
    const GPUMaterial& ma = materialOf(w, a);
    CHECK((ma.flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((ma.flags & MATERIAL_FLAG_UNLIT) == 0u);
    CHECK((ma.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
    CHECK(ma.baseColor[0] == 0.2f);
    CHECK(ma.baseColor[1] == 0.5f);
    CHECK(ma.baseColor[2] == 0.9f);
    CHECK(ma.baseColor[3] == 0.5f);
    const MaterialDescription& da = w.scene.materialDescriptions()[indexA];
    CHECK(da.base.roughness == 0.3f);
    CHECK(da.base.metallic == 0.0f);
    REQUIRE_FALSE(w.textures.uploads.empty());
    CHECK(da.base.baseColorTexture.index == static_cast<u32>(w.textures.uploads.size() - 1u));
    const test::NullTextureManager::Upload& upload = w.textures.uploads.back();
    CHECK(upload.width == 256u);
    CHECK(upload.height == 192u);
    CHECK_FALSE(upload.sRGB);
    CHECK(upload.rgba == TransparencyValidation::clipChecker());

    // Pane B: (1.2, 1.2, -1), lit, blended, double-sided, untextured.
    const EntityID b = bench.blended()[1];
    CHECK(sameVec(transformOf(w, b).position, glm::vec3(1.2f, 1.2f, -1.0f)));
    const u32 indexB = materialIndexOf(w, "clip-blend-orbit-pane-b");
    CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(b).materialIndex == indexB);
    const GPUMaterial& mb = materialOf(w, b);
    CHECK((mb.flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((mb.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    CHECK((mb.flags & MATERIAL_FLAG_UNLIT) == 0u);
    CHECK(mb.baseColor[0] == 0.9f);
    CHECK(mb.baseColor[1] == 0.4f);
    CHECK(mb.baseColor[2] == 0.1f);
    CHECK(mb.baseColor[3] == 0.8f);
    CHECK(w.scene.materialDescriptions()[indexB].base.baseColorTexture.index == INVALID_TEXTURE_INDEX);
    CHECK_FALSE(w.scene.findMaterial("pane-room-pane-a").has_value());

    // Control: pane-room in a fresh world keeps 20a's unlit panes and has no clip material.
    World20b v;
    TransparencyValidation room("pane-room");
    room.setup(v.ecs, v.scene, v.textures);
    REQUIRE(room.blended().size() == 2u);
    CHECK_FALSE(v.scene.findMaterial("clip-blend-orbit-pane-a").has_value());
    CHECK((materialOf(v, room.blended()[0]).flags & MATERIAL_FLAG_UNLIT) != 0u);
}

TEST_CASE("F16 20b L1: the lag import") {
    rg::RenderGraph g;
    const rg::TextureRef lag = importTransparencyLag(g, 1280, 720);
    REQUIRE(lag.valid());
    CHECK(lag.version == 0u);
    REQUIRE(lag.resource < g.resources().size());
    const rg::ResourceNode& node = g.resources()[lag.resource];
    CHECK(node.name == "Transparency lag");
    CHECK(node.imported);
    CHECK(node.texture.format == rg::Format::RGBA16Float);
    CHECK(node.texture.width == 1280u);
    CHECK(node.texture.height == 720u);
    CHECK((node.importFlags & rg::ImportContentsDefined) != 0u);
    CHECK((node.importFlags & rg::ImportOutput) != 0u);
    CHECK((node.importFlags & rg::ImportPerFrame) == 0u);
}

TEST_CASE("F16 20b L2: the lag graph") {
    const StateUnderTest state = presentState();
    REQUIRE(state.present());
    rg::RenderGraph g;
    TransparencyDrawRefs draw;
    draw.lag = importTransparencyLag(g, 1280, 720); // the depth size, which is the accumulation's (the stand-in's HDR is 960 x 540)
    REQUIRE(draw.lag.valid());
    const StandIn s = buildLagStandIn(g, state, draw);
    REQUIRE(s.refs.accumulation.valid());
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);

    const int copy      = passIndex(g, "Transparency lag copy");
    const int composite = passIndex(g, "Transparency composite");
    REQUIRE(copy >= 0);
    REQUIRE(composite >= 0);
    const rg::PassNode& copyPass = g.passes()[static_cast<size_t>(copy)];
    CHECK(copyPass.type == rg::PassType::Blit);
    REQUIRE(copyPass.reads.size() == 1u);
    CHECK(copyPass.reads[0].resource == s.refs.accumulation.resource);
    CHECK(copyPass.reads[0].version == s.refs.accumulation.version);
    CHECK(copyPass.reads[0].usage == rg::Usage::CopySrc);
    CHECK(copyPass.reads[0].stages == rg::StageBlit);
    REQUIRE(copyPass.writes.size() == 1u);
    CHECK(copyPass.writes[0].resource == draw.lag.resource);
    CHECK(copyPass.writes[0].version == 1u);
    CHECK(copyPass.writes[0].usage == rg::Usage::CopyDst);
    CHECK(copyPass.writes[0].stages == rg::StageBlit);

    const rg::PassNode& compositePass = g.passes()[static_cast<size_t>(composite)];
    REQUIRE_FALSE(compositePass.reads.empty());
    CHECK(compositePass.reads[0].resource == draw.lag.resource);
    CHECK(compositePass.reads[0].version == 0u);
    CHECK(compositePass.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(compositePass.reads[0].stages == rg::StageDispatch);
    for (const rg::Access& read : compositePass.reads) CHECK(read.resource != s.refs.accumulation.resource);
    CHECK(s.refs.lag == rg::TextureRef{draw.lag.resource, 1u});

    const u32 pCopy      = c.position(static_cast<u32>(copy));
    const u32 pComposite = c.position(static_cast<u32>(composite));
    CHECK(pCopy > pComposite);
    // The previous frame's copy before this frame's read: the import's first access, a Queue barrier.
    CHECK(hasBarrierFor(c, 0u, pComposite, true, rg::StageBlit, rg::StageDispatch, draw.lag.resource));
    // The WAR inside the frame: the composite's read before the copy's write, at the copy's position.
    REQUIRE(barriersAt(c, pCopy) != nullptr);
    CHECK(hasBarrierFor(c, pCopy, pCopy, false, rg::StageDispatch, rg::StageBlit, draw.lag.resource));

    // Control: the same graph without draw.lag has none of these.
    rg::RenderGraph plain;
    const StandIn p = buildLagStandIn(plain, state, TransparencyDrawRefs{});
    const rg::CompiledGraph pc = rg::compile(plain);
    REQUIRE(pc.ok);
    CHECK(passIndex(plain, "Transparency lag copy") == -1);
    CHECK_FALSE(p.refs.lag.valid());
    CHECK_FALSE(anyBlitBarrier(pc));
    for (const rg::ResourceNode& node : plain.resources()) CHECK(node.name != "Transparency lag");
}

TEST_CASE("F16 20b L3: without the switch nothing changes") {
    const StateUnderTest state = presentState();
    rg::RenderGraph g;
    const StandIn s = buildLagStandIn(g, state, TransparencyDrawRefs{});
    std::vector<std::string> names;
    names.reserve(g.passes().size());
    for (const rg::PassNode& pass : g.passes()) names.push_back(pass.name);
    const std::vector<std::string> expected{"Visibility opaque A", "fog", "Transparency", "Transparency composite", "post"};
    CHECK(names == expected);
    for (const rg::ResourceNode& node : g.resources()) CHECK(node.name != "Transparency lag");
    const int composite = passIndex(g, "Transparency composite");
    REQUIRE(composite >= 0);
    const rg::PassNode& compositePass = g.passes()[static_cast<size_t>(composite)];
    REQUIRE_FALSE(compositePass.reads.empty());
    CHECK(compositePass.reads[0].resource == s.refs.accumulation.resource);
    CHECK(compositePass.reads[0].version == s.refs.accumulation.version);
    CHECK_FALSE(s.refs.lag.valid());
}

TEST_CASE("F16 20b L4: the identity row") {
    const std::vector<u16> expected{0, 0, 0, 0x3C00, 0, 0, 0, 0x3C00, 0, 0, 0, 0x3C00};
    CHECK(transparencyLagIdentityRow(3) == expected);
    CHECK(transparencyLagIdentityRow(0).empty());
}

TEST_CASE("F16 20b L5: the pass name") {
    CHECK(std::string(f16::pass::kTransparencyLagCopy) == "Transparency lag copy");
    CHECK(std::find(f16::kPassNames.begin(), f16::kPassNames.end(), f16::pass::kTransparencyLagCopy) != f16::kPassNames.end());
    CHECK(f16::kPassNames.size() == 15u);
}

TEST_CASE("F16 20b L6: the module wiring (source scan)") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    CHECK(lagModuleOk(code));
    // Canaries: each damaged text must fail the check.
    const std::string noDeclare = damage(code, "declareLag(graph,depth,reads);", "");
    CHECK_FALSE(lagModuleOk(noDeclare));
    const std::string unbound = damage(code, LAG_BIND_LINE, "");
    std::string       movedLine = LAG_BIND_LINE;
    movedLine += "if(!present())return;";
    const std::string movedBind = damage(unbound, "if(!present())return;", movedLine);
    CHECK_FALSE(lagModuleOk(movedBind));
    const std::string plainComposite = damage(code, LAG_COMPOSITE, "ctx.texture(accumulation_)");
    CHECK_FALSE(lagModuleOk(plainComposite));
    // Closure canaries (residue W10-R10 and the review of the reset): each line of the rule is needed, the predicate fails on the damaged text.
    CHECK_FALSE(lagModuleOk(damage(code, "updateLag(params);", "")));
    CHECK_FALSE(lagModuleOk(damage(code, "word.lagReset=lagReset_;", "")));
    CHECK_FALSE(lagModuleOk(damage(code, "if(!lagWanted_||!present()){lagLast_.carried=false;return;}", "if(!lagWanted_||!present())return;")));
    CHECK_FALSE(lagModuleOk(damage(code, "params.regionWidth,params.regionHeight,params.sceneEpoch);", "params.width,params.height,params.sceneEpoch);"))); // the region dropped
    CHECK_FALSE(lagModuleOk(damage(code, "params.regionWidth,params.regionHeight,params.sceneEpoch);", "params.regionWidth,params.regionHeight,0);")));      // the epoch dropped
    CHECK_FALSE(lagModuleOk(damage(code, LAG_LAST, "lagLast_={true,0,0,0};")));
    CHECK_FALSE(lagModuleOk(damage(code, LAG_RESET_RULE, "if(action==TransparencyLagAction::Reallocate){lagReset_=true;++lagResetCount_;if(lagResetFrames_.size()<LagResetListMax)lagResetFrames_.push_back(params.frameIndex);}")));
    CHECK_FALSE(lagModuleOk(damage(code, LAG_RESET_RULE, "if(action!=TransparencyLagAction::Keep){lagReset_=true;++lagResetCount_;if(lagResetFrames_.size()<LagResetListMax)lagResetFrames_.push_back(params.frameIndex);}"))); // the control cannot disable it
    CHECK_FALSE(lagModuleOk(damage(code, "lagResetFrames_.push_back(params.frameIndex);", "")));                                                                   // the report cannot show it
    CHECK_FALSE(lagModuleOk(damage(code, "if(lagResetFrames_.size()<LagResetListMax)", "")));                                                                      // the list grows without bound
    CHECK_FALSE(lagModuleOk(damage(code, "++lagResetCount_;", "")));                                                                                               // the total cannot be told
    // The cap and the total's way into the report (the header): 64 frames listed, every reset counted.
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(countOf(header, LAG_RESET_CAP) == 1);
    CHECK(countOf(header, "report.lagResetCount=lagResetCount_;") == 1);
    CHECK(countOf(header, "report.lagResetFrames=lagResetFrames_;") == 1);
    CHECK(countOf(damage(header, "LagResetListMax=64;", "LagResetListMax=0;"), LAG_RESET_CAP) == 0);
    CHECK_FALSE(lagModuleOk(damage(code, LAG_ALLOC, "if(true){")));                                                                                                // an allocation at every reset (O7)
    CHECK_FALSE(lagModuleOk(damage(code, "transparencyLagAction(lag_!=nullptr,", "transparencyLagAction(true,")));
}

TEST_CASE("F16 20b L7: the lag target is reset after any gap, a region or an epoch change, and reallocated only on a real size change") {
    const TransparencyLagLast steady{true, 1280, 720, 5};
    using A = TransparencyLagAction;
    // (haveTarget, target w, target h, backing w, h, last frame, region w, h, epoch)
    CHECK(transparencyLagAction(false, 0, 0, 1280, 720, steady, 1280, 720, 5) == A::Reallocate);       // first allocation
    CHECK(transparencyLagAction(false, 0, 0, 1280, 720, TransparencyLagLast{}, 1280, 720, 5) == A::Reallocate);
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, steady, 1280, 720, 5) == A::Keep);         // steady state: the lag IS the previous frame
    CHECK(transparencyLagAction(true, 1280, 720, 1920, 1080, steady, 1920, 1080, 5) == A::Reallocate);  // resize
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 1080, steady, 1280, 720, 5) == A::Reallocate);   // height alone
    CHECK(transparencyLagAction(true, 1280, 720, 1920, 720, steady, 1280, 720, 5) == A::Reallocate);    // width alone
    // The hazards at EQUAL backing size replay a stale accumulation and are reset by the identity, never by an allocation.
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, TransparencyLagLast{false, 1280, 720, 5}, 1280, 720, 5) == A::Identity); // a presence gap
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, steady, 1280, 720, 6) == A::Identity);     // a new scene epoch (bench switch, shader generation, cut)
    // Review of the reset: the backing is max(output, render), so a render-scale change at a fixed output size moves the REGION, not the texture
    // (--upscaler temporal --resolution-script 30, --dynamic-resolution at 1280x720: 1280x720 -> 960x540 inside the same 1280x720 backing).
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, steady, 960, 540, 5) == A::Identity);
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, steady, 1280, 540, 5) == A::Identity);      // height of the region alone
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, steady, 960, 720, 5) == A::Identity);       // width of the region alone
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, TransparencyLagLast{true, 960, 540, 5}, 1280, 720, 5) == A::Identity); // and back
    CHECK(transparencyLagAction(true, 1280, 720, 1280, 720, TransparencyLagLast{true, 960, 540, 5}, 960, 540, 5) == A::Keep);      // the new region, steady
}

TEST_CASE("F16 20b L8: the scene epoch, the frame index and the region reach the lag rule, no bench-switch hook is left (source scan)") {
    const std::string engine = codeOf("src/app/engine.cpp"), oit = codeOf("src/app/engine_f16_oit.cpp");
    const std::string rules = codeOf("src/renderer/transparency_pass_rules.h"), shader = codeOf("shaders/transparency.metal");
    CHECK(lagEpochWiringOk(engine, oit, rules, shader));
    // Both epoch sites of the engine (a new scene at a bench switch, a shader generation swap) feed the rule through the frame parameters.
    CHECK(countOf(bodyAfter(engine, "voidEngine::switchTestBench(TestBenchTypetype){"), "++sceneEpoch_;") == 1);
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(countOf(header, "invalidateLag") == 0);
    CHECK(countOf(header, "lagCarried_") == 0);
    CHECK(countOf(header, "TransparencyLagLastlagLast_;") == 1);
    // Canaries applied to a mutated source: the predicate itself fails (review: the old canary only counted a text it had just removed).
    CHECK_FALSE(lagEpochWiringOk(replaceOnce(engine, "++sceneEpoch_;", ""), oit, rules, shader));
    CHECK_FALSE(lagEpochWiringOk(engine + "transparency_->invalidateLag();", oit, rules, shader));
    CHECK_FALSE(lagEpochWiringOk(engine, damage(oit, "params.sceneEpoch=sceneEpoch_;", ""), rules, shader));
    CHECK_FALSE(lagEpochWiringOk(engine, damage(oit, "params.frameIndex=presentedFrames_;", ""), rules, shader));
    CHECK_FALSE(lagEpochWiringOk(engine, damage(oit, "params.regionWidth=renderWidth;params.regionHeight=renderHeight;", "params.regionWidth=0;params.regionHeight=0;"), rules, shader));
    CHECK_FALSE(lagEpochWiringOk(engine, oit, damage(rules, "if(f.lagReset)p.flags|=TRANSPARENCY_PARAM_LAG_RESET;", ""), shader));
    CHECK_FALSE(lagEpochWiringOk(engine, oit, rules,
                                 damage(shader, "(params.flags&TRANSPARENCY_PARAM_LAG_RESET)!=0u?half4(0.0h,0.0h,0.0h,1.0h):acc.read(gid);", "acc.read(gid);")));
    // The module of the bench-switch test: a switch bumps the epoch and nothing else is needed (the predicate above pins the single site).
}

// F16 closure round, decision D10 (coverage gap): `lit-textured-tt` compares two captures that are both sampled on the transformed branch, so an error of
// that branch that does not depend on the offset (a derivative that is not carried through the matrix, a gradient that is dropped, an offset added to the
// derivatives) cancels between candidate and twin and the key cannot see it; the rig's transform is the identity matrix, so even a plain capture could
// not tell.  This is a source-level guard of the three statements that carry the gradients; the device half is the key `lit-textured-xf` (a scale of two
// and a quarter turn on a fine checker against a pre-baked twin, tools/f16_keys/14b.py) with its control `--debug-transparency-corrupt tt-gradient`,
// whose one injection point (the debug bit of the transform record, the guarded statements after texXfUvOn) this scan also pins.
TEST_CASE("F16 14b D10: the transformed sample form carries its gradients through the matrix (source scan)") {
    const std::string core = codeOf("shaders/texture_transform_core.h");
    const std::string shading = codeOf("shaders/material_shading.h");
    // 1. The derivative of a slot goes through the linear part only: no offset, both axes, the same function for dx and dy.
    const std::string linear = "returnfloat2(t.m[0]*d.x+t.m[1]*d.y,t.m[2]*d.x+t.m[3]*d.y);";
    CHECK(countOf(core, linear) == 1);
    const std::string linearBody = bodyAfter(core, "staticfloat2texXfLinear(GPUTextureTransformt,float2d){");
    CHECK(linearBody == linear);
    CHECK(countOf(linearBody, "t.o") == 0);
    // 2. texXfUvOn transforms the uv with the affine map and both derivatives with the linear one, in that statement order, once each.
    const std::string uvOn = bodyAfter(core, "staticvoidtexXfUvOn(TexXfx,uintslot,threadfloat2&uv,threadfloat2&dx,threadfloat2&dy){");
    REQUIRE_FALSE(uvOn.empty());
    const std::string statements = "uv=texXfApply(t,uv);dx=texXfLinear(t,dx);dy=texXfLinear(t,dy);";
    CHECK(countOf(uvOn, statements) == 1);
    // 3. The transformed branch of sampleSlot samples with the transformed uv and the transformed gradients (the plain branch keeps its own).
    const std::string slot = bodyAfter(shading, "statichalf4sampleSlot(constdeviceTextureHandle*table,uintindex,uintslot,TexXfxf,float2uv,half4fallback,float2dx,float2dy){");
    REQUIRE_FALSE(slot.empty());
    const std::string inject = "if((xf.mask&TT_DEBUG_GRADIENT_UNTRANSFORMED)!=0u){dx2=dx;dy2=dy;}";
    const std::string branch = "float2uv2=uv,dx2=dx,dy2=dy;texXfUvOn(xf,slot,uv2,dx2,dy2);" + inject + "returnhalf4(table[index].tex.sample(kMaterialSampler,uv2,gradient2d(dx2,dy2)));";
    CHECK(countOf(slot, branch) == 1);
    // The control is injected in that branch alone: the debug bit is read nowhere else in the shaders, and the plain branch is untouched.
    CHECK(countOf(shading, "TT_DEBUG_GRADIENT_UNTRANSFORMED") == 1);
    CHECK(countOf(core, "TT_DEBUG_GRADIENT_UNTRANSFORMED") == 0);
    CHECK(countOf(slot, "returnhalf4(table[index].tex.sample(kMaterialSampler,uv,gradient2d(dx,dy)));") == 1);
    // Canaries: each defect leaves the scan failing (the injected defects of the D10 blind spot, one per statement).
    CHECK(countOf(damage(uvOn, "dx=texXfLinear(t,dx);", "dx=texXfLinear(t,dx)+t.o;"), statements) == 0);     // an offset leaks into the derivative
    CHECK(countOf(damage(uvOn, "dy=texXfLinear(t,dy);", "dy=dy;"), statements) == 0);                            // a derivative left untransformed
    CHECK(countOf(damage(slot, "gradient2d(dx2,dy2)", "gradient2d(dx,dy)"), branch) == 0);                       // the untransformed gradients on the shifted uv
    CHECK(countOf(damage(slot, "texXfUvOn(xf,slot,uv2,dx2,dy2);", ""), branch) == 0);                            // the transform dropped
    CHECK(countOf(damage(slot, inject, ""), branch) == 0);                                                         // the control dropped: the key cannot fail
    CHECK(countOf(damage(slot, "dx2=dx;dy2=dy;}", "dx2=dx;}"), branch) == 0);                                      // a control that breaks one derivative only
    CHECK(countOf(damage(linearBody, "t.m[2]*d.x+t.m[3]*d.y", "t.m[2]*d.x+t.m[3]*d.y+t.o[1]"), linear) == 0);   // the offset on the second row
    // 4. The debug bit has one writer, and it is the control: the engine sets it for `tt-gradient` and for nothing else.
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string setter = "store_->setTextureTransformDebug(options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_TT_GRADIENT?TT_DEBUG_GRADIENT_UNTRANSFORMED:0u);";
    CHECK(countOf(engine, setter) == 1);
    CHECK(countOf(engine, "setTextureTransformDebug(") == 1);
    CHECK(countOf(damage(engine, "TRANSPARENCY_CORRUPT_TT_GRADIENT?TT_DEBUG_GRADIENT_UNTRANSFORMED:0u", "TRANSPARENCY_CORRUPT_TT_GRADIENT?TT_DEBUG_GRADIENT_UNTRANSFORMED:TT_DEBUG_GRADIENT_UNTRANSFORMED"), setter) == 0);
}
