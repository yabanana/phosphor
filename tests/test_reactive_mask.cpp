// F16 ticket 20a (engine side): the reactive-mask rules of the Transparency composite (decision 04, owner items B2 / B3), their parameter
// word, the render-graph declaration of "Reactive mask with transparents", the hand-over to the consumers and the pane-room rig.
// Every expected value is typed from the ticket or from brief 20a, none is produced by the code under test.  No GPU: portable doctests
// and source scans only; the device checks belong to the final battery.

#include <doctest/doctest.h>

#include "core/oit_order.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/scene_extract.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparent_order.cpp) ------------------------------------------------------------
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

// Every '#' line of `raw` is an #include or #pragma once (a conditional-compilation line would hide code from the build that the scans read).
bool onlyIncludesOrPragma(const std::string& raw) {
    std::istringstream in(raw);
    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] != '#') continue;
        if (line.compare(first, 8, "#include") != 0 && line.compare(first, 12, "#pragma once") != 0) return false;
    }
    return true;
}

// `text` with every run of whitespace replaced by one space (the documentation wraps its paragraphs).
std::string oneSpace(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    bool space = false;
    for (const char c : text) {
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            space = true;
            continue;
        }
        if (space && !out.empty()) out += ' ';
        space = false;
        out += c;
    }
    return out;
}

// --- M4: the stand-in graph -------------------------------------------------------------------------------------------------------
struct StateUnderTest20a : TransparencyPassState {
    using TransparencyPassState::update;
};

StateUnderTest20a stateOf(bool final) {
    TransparencyFrameFacts f;
    f.effective        = true;
    f.blendedInstances = 2;
    f.listRuns         = true;
    f.pipelinesFinal   = final;
    StateUnderTest20a s;
    s.update(f);
    return s;
}

struct ReactiveStandIn {
    rg::TextureRef        depth, hdr, motion, reactive;
    TransparencyGraphRefs refs;
};

// "Visibility opaque A" (creates "Depth"), "Material resolve" (creates "Linear HDR", "Motion pixels" and "Reactive mask", 1280 x 720), the
// Transparency passes (draw.reactive = the resolve's mask when `reactive`), "Temporal reconstruction" (reads what the composite returns).
ReactiveStandIn buildReactiveStandIn(rg::RenderGraph& g, const TransparencyPassState& state, bool reactive) {
    ReactiveStandIn s;
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
    }, {});
    g.addPass("Material resolve", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr      = b.write(b.createTexture("Linear HDR", {rg::Format::RGBA16Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
        s.motion   = b.write(b.createTexture("Motion pixels", {rg::Format::RG16Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
        s.reactive = b.write(b.createTexture("Reactive mask", {rg::Format::R8Unorm, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    if (reactive) draw.reactive = s.reactive;
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const std::array<rg::TextureRef, 4> consumed{s.refs.hdr.valid() ? s.refs.hdr : s.hdr, s.depth, s.motion,
                                                 s.refs.reactive.valid() ? s.refs.reactive : s.reactive};
    g.addPass("Temporal reconstruction", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        for (const rg::TextureRef& t : consumed) b.read(t, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

const rg::PassNode* passNamed(const rg::RenderGraph& g, const std::string& name) {
    for (const rg::PassNode& p : g.passes())
        if (p.name == name) return &p;
    return nullptr;
}

size_t resourcesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::ResourceNode& r : g.resources())
        if (r.name == name) ++n;
    return n;
}

// The first access of `accesses` to a resource named `name`, or nullptr.
const rg::Access* accessTo(const rg::RenderGraph& g, const std::vector<rg::Access>& accesses, const std::string& name) {
    for (const rg::Access& a : accesses)
        if (a.resource < g.resources().size() && g.resources()[a.resource].name == name) return &a;
    return nullptr;
}

// --- M6: the rig through a real ECS and GpuScene ---------------------------------------------------------------------------------
struct World20a {
    GpuScene                 scene;
    ECS                      ecs;
    test::NullTextureManager textures;
};

const TransformComponent& transformOf(const World20a& w, EntityID e) { return w.ecs.getComponent<TransformComponent>(e); }
const GPUMaterial& materialOf(const World20a& w, EntityID e) {
    return w.scene.materials()[w.ecs.getComponent<MeshInstanceComponent>(e).materialIndex];
}
u32 materialIndexOf(const World20a& w, const char* name) {
    const std::optional<u32> index = w.scene.findMaterial(name);
    REQUIRE_MESSAGE(index.has_value(), name);
    return index.value_or(0u);
}
bool sameQuat(const glm::quat& a, const glm::quat& b) { return a.w == b.w && a.x == b.x && a.y == b.y && a.z == b.z; }
bool sameVec(const glm::vec3& a, const glm::vec3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

// --- M7 - M9: source scans -----------------------------------------------------------------------------------------------------------
const char* const KERNEL_HEAD =
    "kernelvoidtransparency_composite(texture2d<float,access::read_write>hdr[[texture(0)]],texture2d<half,access::read>acc[[texture(1)]],"
    "texture2d<float,access::read>reactiveIn[[texture(3)]],texture2d<float,access::write>reactiveOut[[texture(4)]],"
    "constantGPUTransparencyParams&params[[buffer(17)]],texture2d<float,access::read>depth[[texture(2)]],constantGPUFogParams&fog[[buffer(23)]],"
    "constdeviceGPUFogIntegrated*fogIntegrated[[buffer(24)]],constdeviceGPUFogCell*fogCells[[buffer(25)]],"
    "uint2gid[[thread_position_in_grid]]){"; // F16 ticket 17: the depth and fog slots of the control
const char* const KERNEL_REACTIVE =
    "if((params.flags&TRANSPARENCY_PARAM_REACTIVE)!=0u&&gid.x<reactiveOut.get_width()&&gid.y<reactiveOut.get_height()){"
    "constboolcoverage=(params.flags&TRANSPARENCY_PARAM_REACTIVE_COVERAGE)!=0u;"
    "reactiveOut.write(float4(oitReactiveValue(reactiveIn.read(gid).r,t,params.reactiveLimit,coverage),0.0f,0.0f,0.0f),gid);}";
const char* const KERNEL_IDENTITY = "if(oitCompositeIdentity(r,g,b,t))return;";

bool compositeKernelOk(const std::string& code) {
    if (countOf(code, KERNEL_HEAD) != 1) return false;
    const std::string body = bodyAfter(code, KERNEL_HEAD);
    return inOrderOnce(body, {"constfloatt=float(c.a);", KERNEL_REACTIVE, KERNEL_IDENTITY, "hdr.write("}) &&
           countOf(code, "reactiveOut.write(") == 1 && countOf(code, "reactiveIn.read(") == 1 && countOf(code, "params.") == 5 &&
           countOf(code, "TF_COMPOSITE_REACTIVE_IN==3&&TF_COMPOSITE_REACTIVE_OUT==4") == 1;
}

const char* const MODULE_PREPARE = "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){";
const char* const MODULE_ADD =
    "rg::TextureRefTransparencyPasses::addToGraph(rg::RenderGraph&graph,rg::TextureRefhdr,rg::TextureRefdepth,constTransparencyDrawRefs&draw){";
const char* const MODULE_COMPOSITE = "voidTransparencyPasses::encodeComposite(rg::PassContext&ctx)const{";

bool moduleReactiveOk(const std::string& code, const std::string& header) {
    return inOrderOnce(bodyAfter(code, MODULE_PREPARE), {"regionHeight_=params.regionHeight;", "reactive_=params.reactive;", "paramsAddress_=present()?"}) &&
           inOrderOnce(bodyAfter(code, MODULE_ADD), {"TransparencyDrawRefsreads=draw;", "reads.reactive=reactiveWritten()?draw.reactive:rg::TextureRef{};",
                                                     "reactiveIn_=reads.reactive;", "[this](rg::PassContext&ctx){encodeComposite(ctx);},reads);",
                                                     "accumulation_=refs.accumulation;", "reactiveOut_=refs.reactive;"}) &&
           inOrderOnce(bodyAfter(code, MODULE_COMPOSITE),
                       {"compositeTable_->setTexture(acc->gpuResourceID(),TF_COMPOSITE_ACC);", "if(reactiveWritten()!=reactiveOut_.valid())throwstd::logic_error();",
                        "auto*reactiveIn=reactiveOut_.valid()?static_cast<MTL::Texture*>(ctx.texture(reactiveIn_)):acc;",
                        "auto*reactiveOut=reactiveOut_.valid()?static_cast<MTL::Texture*>(ctx.texture(reactiveOut_)):hdr;",
                        "if(!reactiveIn||!reactiveOut||paramsAddress_==0)throwstd::logic_error();",
                        "compositeTable_->setAddress(paramsAddress_,TF_PARAMS);",
                        "compositeTable_->setTexture(reactiveIn->gpuResourceID(),TF_COMPOSITE_REACTIVE_IN);",
                        "compositeTable_->setTexture(reactiveOut->gpuResourceID(),TF_COMPOSITE_REACTIVE_OUT);", "lighting::dispatch("}) &&
           countOf(code, "reactive_=") == 1 && countOf(code, "reactiveOut_=") == 1 && countOf(code, "reactiveIn_=") == 1 &&
           countOf(header, "[[nodiscard]]boolreactiveWritten()const{returnpresent()&&reactive_!=TransparencyReactive::Off;}") == 1 &&
           countOf(header, "[[nodiscard]]rg::TextureRefreactiveOut()const{returnreactiveOut_;}") == 1 &&
           countOf(header, "rg::TextureRefreactiveIn_,reactiveOut_;") == 1 &&
           countOf(header, "TransparencyReactivereactive_=TransparencyReactive::Off;") == 1;
}

const char* const LANE_PASSES = "voidEngine::addF16TransparencyPasses(){";
const char* const LANE_PREPARE = "voidEngine::prepareF16Transparency(u32renderWidth,u32renderHeight,floatmipBias){";
const char* const LANE_MODE =
    "params.reactive=transparencyReactiveMode(options_.temporalUpscale,denoised_&&denoised_->ready(),options_.debugTransparencyCorrupt);";
const char* const LANE_IN = "draw.reactive=visibility_->reactiveMask();";
const char* const LANE_ADD_20A =
    "visibility_->replaceColor(transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw));";
const char* const LANE_REPLACE = "if(transparency_->reactiveOut().valid())visibility_->replaceReactive(transparency_->reactiveOut());";

bool laneReactiveOk(const std::string& code, const std::string& raw) {
    return inOrderOnce(bodyAfter(code, LANE_PREPARE), {LANE_MODE, "transparency_->prepareFrame(facts,params);"}) &&
           inOrderOnce(bodyAfter(code, LANE_PASSES), {LANE_IN, LANE_ADD_20A, LANE_REPLACE}) && countOf(code, "replaceReactive(") == 1 &&
           countOf(code, "transparencyReactiveMode(") == 1 && countOf(raw, "#include \"platform/metal/metalfx_denoise.h\"") == 1;
}

const char* const VIS_REPLACE = "voidreplaceReactive(rg::TextureRefvalue){composedReactive_=value;}";
const char* const VIS_MASK = "[[nodiscard]]rg::TextureRefreactiveMask()const{returncomposedReactive_.valid()?composedReactive_:outputs_[5];}";
const char* const VIS_RESET = "voidresetGraphRefs(){poses_={};composedColor_={};composedReactive_={};}";

bool visibilityReactiveOk(const std::string& header) {
    return countOf(header, VIS_REPLACE) == 1 && countOf(header, VIS_MASK) == 1 && countOf(header, VIS_RESET) == 1 &&
           countOf(header, "rg::TextureRefcomposedReactive_;") == 1 && countOf(header, "composedReactive_=") == 2;
}

} // namespace

TEST_CASE("F16 20a M1: the reactive rule under blended coverage (shared C++ / MSL)") {
    const float limit = TRANSPARENCY_REACTIVE_LIMIT;
    // The MetalFX temporal scaler: max(existing, min(1 - T, 0.9)); T of pane-room's panes in half precision: A 0.5, B half(0.2), A over B.
    CHECK(oitReactiveValue(0.0f, 0.5f, limit, false) == 0.5f);
    CHECK(oitReactiveValue(0.0f, 0.199951171875f, limit, false) == 0.800048828125f);
    CHECK(oitReactiveValue(0.0f, 0.0999755859375f, limit, false) == 0.9f);
    CHECK(oitReactiveValue(0.75f, 0.5f, limit, false) == 0.75f);
    CHECK(oitReactiveValue(1.0f, 0.5f, limit, false) == 1.0f);
    CHECK(oitReactiveValue(0.25f, 1.0f, limit, false) == 0.25f);
    // Ticket 03's reactive-limit-1: min(1 - T, 1).
    CHECK(oitReactiveValue(0.0f, 0.0999755859375f, 1.0f, false) == 0.9000244140625f);
    // The MetalFX temporal denoised scaler (owner item B3): 1 wherever 1 - T > 0, else `existing`.
    CHECK(oitReactiveValue(0.0f, 0.5f, 1.0f, true) == 1.0f);
    CHECK(oitReactiveValue(0.0f, 0.99951171875f, 1.0f, true) == 1.0f);
    CHECK(oitReactiveValue(0.75f, 1.0f, 1.0f, true) == 0.75f);
    CHECK(oitReactiveValue(0.0f, 1.0f, 1.0f, true) == 0.0f);
    // The product the resolve stores for A over B (09a's oitResolveStep in float of the rows' half transmittances) is exact.
    CHECK(oitResolveStep(oitResolveStep(oitResolveBegin(), 0.0f, 0.0f, 0.0f, 0.5f), 0.0f, 0.0f, 0.0f, 0.199951171875f).t == 0.0999755859375f);
}

TEST_CASE("F16 20a M2: the frame's reactive rule") {
    using R = TransparencyReactive;
    CHECK(transparencyReactiveMode(true, false, TRANSPARENCY_CORRUPT_NONE) == R::Temporal);
    CHECK(transparencyReactiveMode(false, true, TRANSPARENCY_CORRUPT_NONE) == R::Denoised);
    CHECK(transparencyReactiveMode(false, false, TRANSPARENCY_CORRUPT_NONE) == R::Off);
    CHECK(transparencyReactiveMode(true, false, TRANSPARENCY_CORRUPT_REACTIVE_OFF) == R::Off);
    CHECK(transparencyReactiveMode(false, true, TRANSPARENCY_CORRUPT_REACTIVE_OFF) == R::Off);
    CHECK(transparencyReactiveMode(true, false, TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1) == R::Temporal);
    CHECK(transparencyReactiveMode(true, true, TRANSPARENCY_CORRUPT_NONE) == R::Temporal);
    CHECK(transparencyReactiveMode(false, false, TRANSPARENCY_CORRUPT_LAG) == R::Off);
}

TEST_CASE("F16 20a M3: the parameter word carries the flag, the coverage bit and the limit") {
    CHECK(TRANSPARENCY_PARAM_REACTIVE_COVERAGE == 256u);
    CHECK((TRANSPARENCY_PARAM_REACTIVE_COVERAGE & 255u) == 0u);
    TransparencyFrameParams f;
    f.width = f.regionWidth = 1280;
    f.height = f.regionHeight = 720;
    const u32 both = TRANSPARENCY_PARAM_REACTIVE | TRANSPARENCY_PARAM_REACTIVE_COVERAGE;
    {
        const GPUTransparencyParams p = transparencyParams(f); // Off: nothing of 20a
        CHECK((p.flags & both) == 0u);
        CHECK(p.reactiveLimit == 0.0f);
        f.corrupt = TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1;
        CHECK(transparencyParams(f).reactiveLimit == 0.0f);
        f.corrupt = TRANSPARENCY_CORRUPT_NONE;
    }
    f.reactive = TransparencyReactive::Temporal;
    CHECK((transparencyParams(f).flags & both) == 16u);
    CHECK(transparencyParams(f).reactiveLimit == 0.9f);
    f.corrupt = TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1;
    CHECK(transparencyParams(f).reactiveLimit == 1.0f);
    CHECK((transparencyParams(f).flags & both) == 16u);
    f.corrupt  = TRANSPARENCY_CORRUPT_NONE;
    f.reactive = TransparencyReactive::Denoised;
    CHECK((transparencyParams(f).flags & both) == 272u);
    CHECK(transparencyParams(f).reactiveLimit == 1.0f);
    // The lit fields (14a) keep the reactive bits: the module uploads transparencyLitParams(transparencyParams(params), ...).
    CHECK((transparencyLitParams(transparencyParams(f), f, 0u).flags & both) == 272u);
    CHECK(transparencyParams(f).width == 1280u);
    CHECK(transparencyParams(f).rows == OIT_ROWS);
}

TEST_CASE("F16 20a M4: the composite reads the incoming mask and writes \"Reactive mask with transparents\"; no depth, no motion") {
    SUBCASE("present, with the incoming mask") {
        rg::RenderGraph g;
        const StateUnderTest20a state = stateOf(true);
        const ReactiveStandIn s = buildReactiveStandIn(g, state, true);
        const rg::PassNode* composite = passNamed(g, "Transparency composite");
        REQUIRE(composite != nullptr);
        CHECK(composite->reads.size() == 3u);
        CHECK(composite->writes.size() == 2u);
        REQUIRE(s.refs.reactive.valid());
        const rg::ResourceNode& out = g.resources()[s.refs.reactive.resource];
        CHECK(out.name == "Reactive mask with transparents");
        CHECK(out.texture.format == rg::Format::R8Unorm);
        CHECK(out.texture.width == 1280u);
        CHECK(out.texture.height == 720u);
        CHECK(resourcesNamed(g, "Reactive mask with transparents") == 1u);
        const rg::Access* in = accessTo(g, composite->reads, "Reactive mask");
        REQUIRE(in != nullptr);
        CHECK(in->usage == rg::Usage::ShaderRead);
        CHECK(in->stages == rg::StageDispatch);
        const rg::Access* written = accessTo(g, composite->writes, "Reactive mask with transparents");
        REQUIRE(written != nullptr);
        CHECK(written->usage == rg::Usage::ShaderWrite);
        CHECK(written->stages == rg::StageDispatch);
        CHECK(rg::compile(g).ok);
        // No depth and no motion write by either pass; the Transparency pass binds the depth read-only.
        const rg::PassNode* raster = passNamed(g, "Transparency");
        REQUIRE(raster != nullptr);
        const rg::Access* depth = accessTo(g, raster->reads, "Depth");
        REQUIRE(depth != nullptr);
        CHECK(depth->usage == rg::Usage::DepthRead);
        CHECK(accessTo(g, raster->writes, "Depth") == nullptr);
        CHECK(accessTo(g, raster->writes, "Motion pixels") == nullptr);
        CHECK(accessTo(g, composite->writes, "Depth") == nullptr);
        CHECK(accessTo(g, composite->writes, "Motion pixels") == nullptr);
        // Control: the same predicate sees the opaque raster pass write the depth.
        const rg::PassNode* opaque = passNamed(g, "Visibility opaque A");
        REQUIRE(opaque != nullptr);
        CHECK(accessTo(g, opaque->writes, "Depth") != nullptr);
    }
    SUBCASE("present, without the incoming mask: 09a's composite") {
        rg::RenderGraph g;
        const StateUnderTest20a state = stateOf(true);
        const ReactiveStandIn s = buildReactiveStandIn(g, state, false);
        const rg::PassNode* composite = passNamed(g, "Transparency composite");
        REQUIRE(composite != nullptr);
        CHECK(composite->reads.size() == 2u);
        CHECK(composite->writes.size() == 1u);
        CHECK_FALSE(s.refs.reactive.valid());
        CHECK(resourcesNamed(g, "Reactive mask with transparents") == 0u);
        CHECK(accessTo(g, composite->reads, "Reactive mask") == nullptr);
        CHECK(rg::compile(g).ok);
    }
    SUBCASE("not present: no pass and no texture") {
        rg::RenderGraph g;
        const StateUnderTest20a state = stateOf(false);
        const ReactiveStandIn s = buildReactiveStandIn(g, state, true);
        CHECK(passNamed(g, "Transparency composite") == nullptr);
        CHECK_FALSE(s.refs.reactive.valid());
        CHECK(resourcesNamed(g, "Reactive mask with transparents") == 0u);
    }
}

TEST_CASE("F16 20a M5: pane-room is a bench scene outside every rig list, with /bg=1 only") {
    CHECK(TransparencyValidation::validScenario("pane-room"));
    CHECK(TransparencyValidation::validScenario("pane-room/bg=1"));
    const std::array<const char*, 6> refused{"pane-room/bg=2", "pane-room/bg=1/bg=1", "pane-room/light=1", "pane-room/", "pane-rooms", "pane-room/dup=1"};
    for (const char* name : refused) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
    }
    const TransparencyScenarioSpec plain = TransparencyValidation::spec("pane-room");
    CHECK(plain.paneRoom);
    CHECK_FALSE(plain.bg);
    CHECK(plain.base == "pane-room");
    CHECK(plain.planes == 0u);
    CHECK(plain.quads == 0u);
    CHECK(plain.lit == TransparencyScenarioSpec::Lit::None);
    CHECK(plain.environment == 0.0f);
    CHECK(plain.toggleTarget.empty());
    const TransparencyScenarioSpec bg = TransparencyValidation::spec("pane-room/bg=1");
    CHECK(bg.paneRoom);
    CHECK(bg.bg);
    CHECK(bg.base == "pane-room");
    const std::array<std::span<const std::string_view>, 5> lists{TransparencyValidation::scenarios(), TransparencyValidation::litScenarios(),
                                                                  TransparencyValidation::litVariantScenarios(),
                                                                  TransparencyValidation::litShadowScenarios(),
                                                                  TransparencyValidation::rasterScenarios()};
    for (const std::span<const std::string_view>& list : lists)
        for (const std::string_view name : list) CHECK(name != "pane-room");
    CHECK(TransparencyValidation::environmentRadiance("pane-room") == 0.0f);
    CHECK_THROWS_AS(TransparencyValidation("pane-room", OitOrder{}, 1u), std::invalid_argument);
    const CameraSetup camera = TransparencyValidation("pane-room").getDefaultCamera();
    CHECK(sameVec(camera.position, glm::vec3(0.0f, 1.6f, 4.5f)));
    CHECK(sameVec(camera.target, glm::vec3(0.0f, 1.2f, 0.0f)));
    CHECK(camera.distance == 4.518f);
    CHECK_FALSE(camera.orbit);
    // Controls: the other rigs do not take the flag.
    CHECK_FALSE(TransparencyValidation::spec("oit-backdrop").paneRoom);
    CHECK_FALSE(TransparencyValidation::spec("lit-shadow-half/bg=1").paneRoom);
    CHECK_FALSE(TransparencyValidation::spec("ras-budget-pane/bg=1").paneRoom);
    CHECK(TransparencyValidation::spec("oit-backdrop").base == "oit-backdrop");
}

TEST_CASE("F16 20a M6: pane-room builds the floor checks, the wall, the two panes, the sun and the point light") {
    REQUIRE(TransparencyValidation::validScenario("pane-room"));
    World20a w;
    TransparencyValidation bench("pane-room");
    bench.setup(w.ecs, w.scene, w.textures);
    CHECK(std::as_const(w.ecs).getArray<MeshInstanceComponent>().size() == 259u);
    REQUIRE(bench.blended().size() == 2u);
    REQUIRE(bench.backdrop().size() == 257u);
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    // Pane A: 2 x 1.5 m at (0, 1.2, 0), facing +z, unlit, blended, alpha 0.5, single-sided.
    const EntityID a = bench.blended()[0];
    CHECK(sameVec(transformOf(w, a).position, glm::vec3(0.0f, 1.2f, 0.0f)));
    CHECK(sameVec(transformOf(w, a).scale, glm::vec3(2.0f, 1.5f, 1.0f)));
    CHECK(sameQuat(transformOf(w, a).rotation, identity));
    CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(a).meshHandle == bench.meshHandle());
    const GPUMaterial& ma = materialOf(w, a);
    CHECK(ma.baseColor[3] == 0.5f);
    CHECK(ma.emissive[0] == 0.2f);
    CHECK(ma.emissive[1] == 0.5f);
    CHECK(ma.emissive[2] == 0.9f);
    CHECK((ma.flags & MATERIAL_FLAG_UNLIT) != 0u);
    CHECK((ma.flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((ma.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
    CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(a).materialIndex == materialIndexOf(w, "pane-room-pane-a"));
    // Pane B: 1.5 x 1.5 m at (1.2, 1.2, -1), yaw -30 degrees, unlit, blended, alpha 0.8, double-sided.
    const EntityID b = bench.blended()[1];
    CHECK(sameVec(transformOf(w, b).position, glm::vec3(1.2f, 1.2f, -1.0f)));
    CHECK(sameVec(transformOf(w, b).scale, glm::vec3(1.5f, 1.5f, 1.0f)));
    CHECK(sameQuat(transformOf(w, b).rotation, glm::angleAxis(glm::radians(-30.0f), glm::vec3(0.0f, 1.0f, 0.0f))));
    const GPUMaterial& mb = materialOf(w, b);
    CHECK(mb.baseColor[3] == 0.8f);
    CHECK(mb.emissive[0] == 0.9f);
    CHECK(mb.emissive[1] == 0.4f);
    CHECK(mb.emissive[2] == 0.1f);
    CHECK((mb.flags & MATERIAL_FLAG_UNLIT) != 0u);
    CHECK((mb.flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((mb.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    // The floor: check (column, row) at (-7.5 + column, 0, -7.5 + row), dark (0.3) when column + row is even, facing +Y.
    const u32 dark = materialIndexOf(w, "pane-room-check-dark"), bright = materialIndexOf(w, "pane-room-check-bright");
    const std::array<std::pair<size_t, glm::vec3>, 4> checks{{{0u, {-7.5f, 0.0f, -7.5f}}, {1u, {-6.5f, 0.0f, -7.5f}}, {16u, {-7.5f, 0.0f, -6.5f}},
                                                             {255u, {7.5f, 0.0f, 7.5f}}}};
    const std::array<bool, 4> darkCheck{true, false, false, true};
    for (size_t i = 0; i < checks.size(); ++i) {
        CAPTURE(checks[i].first);
        const EntityID e = bench.backdrop()[checks[i].first];
        CHECK(sameVec(transformOf(w, e).position, checks[i].second));
        CHECK(sameVec(transformOf(w, e).scale, glm::vec3(1.0f, 1.0f, 1.0f)));
        CHECK(sameQuat(transformOf(w, e).rotation, up));
        CHECK(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(e).materialIndex == (darkCheck[i] ? dark : bright));
    }
    const GPUMaterial& md = w.scene.materials()[dark];
    CHECK(md.baseColor[0] == 0.3f);
    CHECK(md.baseColor[3] == 1.0f);
    CHECK((md.flags & (MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED)) == 0u);
    CHECK(w.scene.materialDescriptions()[dark].base.roughness == 0.8f);
    CHECK(w.scene.materials()[bright].baseColor[0] == 0.7f);
    // The wall: 16 x 6 m from the floor up at z = -3, facing +z, base 0.5.
    const EntityID wall = bench.backdrop()[256];
    CHECK(sameVec(transformOf(w, wall).position, glm::vec3(0.0f, 3.0f, -3.0f)));
    CHECK(sameVec(transformOf(w, wall).scale, glm::vec3(16.0f, 6.0f, 1.0f)));
    CHECK(sameQuat(transformOf(w, wall).rotation, identity));
    CHECK(materialOf(w, wall).baseColor[0] == 0.5f);
    CHECK((materialOf(w, wall).flags & (MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_BLEND)) == 0u);
    // The sun (irradiance 3 towards normalize(0.4, 0.7, 0.6)) and the point light ((-2, 2.5, 2), 20, range 12).
    std::vector<GPULight> lights;
    extractLights(w.ecs, lights);
    REQUIRE(lights.size() == 2u);
    CHECK(lights[0].type == LIGHT_DIRECTIONAL);
    CHECK(lights[0].intensity == 3.0f);
    const glm::vec3 travel = -glm::normalize(glm::vec3(0.4f, 0.7f, 0.6f));
    for (int k = 0; k < 3; ++k) CHECK(std::fabs(lights[0].direction[k] - travel[k]) <= 1e-6f);
    CHECK(lights[1].type == LIGHT_POINT);
    CHECK(lights[1].position[0] == -2.0f);
    CHECK(lights[1].position[1] == 2.5f);
    CHECK(lights[1].position[2] == 2.0f);
    CHECK(lights[1].intensity == 20.0f);
    CHECK(lights[1].range == 12.0f);
    bench.teardown(w.ecs, w.scene);
    CHECK(std::as_const(w.ecs).getArray<MeshInstanceComponent>().size() == 0u);
    lights.clear();
    extractLights(w.ecs, lights);
    CHECK(lights.empty());
    // /bg=1: the same room without the panes.
    World20a v;
    TransparencyValidation background("pane-room/bg=1");
    background.setup(v.ecs, v.scene, v.textures);
    CHECK(std::as_const(v.ecs).getArray<MeshInstanceComponent>().size() == 257u);
    CHECK(background.blended().empty());
    CHECK_FALSE(v.scene.findMaterial("pane-room-pane-a").has_value());
    std::vector<GPULight> bgLights;
    extractLights(v.ecs, bgLights);
    CHECK(bgLights.size() == 2u);
}

TEST_CASE("F16 20a M7: the composite kernel raises the mask before its identity test, only under the flag") {
    const std::string code = codeOf("shaders/transparency.metal");
    CHECK(compositeKernelOk(code));
    // Canaries: the reactive block after the identity return (uncovered pixels never copied); the flag test removed; the wrong bit.
    CHECK_FALSE(compositeKernelOk(replaceOnce(damage(code, KERNEL_REACTIVE, ""), KERNEL_IDENTITY, std::string(KERNEL_IDENTITY) + KERNEL_REACTIVE)));
    CHECK_FALSE(compositeKernelOk(damage(code, "if((params.flags&TRANSPARENCY_PARAM_REACTIVE)!=0u&&gid.x<", "if(gid.x<")));
    CHECK_FALSE(compositeKernelOk(damage(code, "constboolcoverage=(params.flags&TRANSPARENCY_PARAM_REACTIVE_COVERAGE)!=0u;",
                                         "constboolcoverage=(params.flags&TRANSPARENCY_PARAM_REACTIVE)!=0u;")));
}

TEST_CASE("F16 20a M8: the module, the lane and the visibility renderer hand the new mask to every consumer") {
    const std::string module = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(moduleReactiveOk(module, header));
    CHECK_FALSE(moduleReactiveOk(damage(module, "compositeTable_->setAddress(paramsAddress_,TF_PARAMS);", ""), header));
    CHECK_FALSE(moduleReactiveOk(damage(module, "compositeTable_->setTexture(reactiveOut->gpuResourceID(),TF_COMPOSITE_REACTIVE_OUT);",
                                        "compositeTable_->setTexture(reactiveOut->gpuResourceID(),TF_COMPOSITE_REACTIVE_IN);"), header));
    CHECK_FALSE(moduleReactiveOk(damage(module, "reads.reactive=reactiveWritten()?draw.reactive:rg::TextureRef{};", "reads.reactive=draw.reactive;"), header));
    const std::string laneRaw = repoText("src/app/engine_f16_oit.cpp");
    const std::string lane    = codeOf("src/app/engine_f16_oit.cpp");
    CHECK(laneReactiveOk(lane, laneRaw));
    CHECK_FALSE(laneReactiveOk(replaceOnce(damage(lane, LANE_REPLACE, ""), LANE_ADD_20A, std::string(LANE_REPLACE) + LANE_ADD_20A), laneRaw));
    CHECK_FALSE(laneReactiveOk(damage(lane, "denoised_&&denoised_->ready()", "false"), laneRaw));
    const std::string visibility = codeOf("src/platform/metal/visibility_renderer.h");
    CHECK(visibilityReactiveOk(visibility));
    CHECK_FALSE(visibilityReactiveOk(damage(visibility, VIS_MASK, "[[nodiscard]]rg::TextureRefreactiveMask()const{returnoutputs_[5];}")));
    CHECK_FALSE(visibilityReactiveOk(damage(visibility, VIS_RESET, "voidresetGraphRefs(){poses_={};composedColor_={};}")));
}

TEST_CASE("F16 20a M9: the documentation and the preprocessor lines of the edited files") {
    const std::string docs = oneSpace(repoText("docs/RENDERING_F7_F8.md"));
    CHECK(countOf(docs, "| Reactive | R8Unorm | 1 invalid history or background; 0.75 alpha-tested or transmissive; under blended coverage raised to "
                        "max(existing, min(1 ") == 1);
    CHECK(countOf(docs, "0.9)) with the MetalFX temporal scaler and to 1 with the MetalFX temporal denoised scaler (excluded mode, B3); additive "
                        "coverage does not raise it; 0 stable opaque. |") == 1);
    CHECK(countOf(docs, "F16 draws blended surfaces after both phases in the Transparency pass; its composite writes no depth and no motion and "
                        "rewrites the reactive mask only with the MetalFX temporal or temporal denoised scaler, never natively.") == 1);
    CHECK(countOf(docs, "0.75 for alpha-tested materials; 0 for stable opaque surfaces") == 0);
    CHECK(countOf(docs, "Future translucent rendering (F16)") == 0);
    const std::array<const char*, 5> files{"src/renderer/transparency_pass_rules.h", "src/platform/metal/transparency_passes.h",
                                           "src/platform/metal/visibility_renderer.h", "src/testbench/transparency_validation.h",
                                           "src/testbench/transparency_validation.cpp"};
    for (const char* file : files) {
        CAPTURE(file);
        CHECK(onlyIncludesOrPragma(repoText(file)));
    }
    const std::string rules = repoText("src/renderer/transparency_pass_rules.h");
    const std::string anchor = "    const bool denoised = f.reactive == TransparencyReactive::Denoised;";
    REQUIRE(countOf(rules, anchor) == 1);
    CHECK_FALSE(onlyIncludesOrPragma(replaceOnce(rules, anchor, "#if 0\n" + anchor)));
}
