// F16 ticket 09a: the Transparency pass core -- the shared resolve / composite arithmetic (A), the two shader entry points emulated
// statement for statement (B), the pipeline descriptors (C), the R20 presence accounting (D), the parameter word (E), the graph shape
// of the two passes (F), the request and presence rules through the real SceneStore (G) and a source scan of
// shaders/transparency.metal (H).  Every literal is typed from the ticket (.scratch/f16/issues/09a-*.md), decisions 01 / 02 or the
// brief (.scratch/f16/briefs/09a.md), never produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_list.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"
#include "support/bench_clock.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// --- source scan helpers (copies of tests/test_transparent_candidates.cpp) ------------------------------------------------------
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

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// The identifiers of `code`, in order.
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

std::string replaceAll(std::string text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
    return text;
}

bool contains(const std::vector<std::string>& list, const std::string& item) {
    return std::find(list.begin(), list.end(), item) != list.end();
}

// Test-local copy of the 04 test world.
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

// --- A / B helpers ---------------------------------------------------------------------------------------------------------------
float fromBits(u32 bits) { return std::bit_cast<float>(bits); }
u32 bitsOf(float v) { return std::bit_cast<u32>(v); }

OitAccum stepRow(const OitAccum& a, float r, float g, float b, float t) { return oitResolveStep(a, r, g, b, t); }

// A blending array as the fragment reads it: four rows of (c.rgb, c.a = transmittance) and four depths.
struct Rows {
    std::array<std::array<float, 4>, 4> c{};
    std::array<float, 4> z{};
};

Rows clearedRows() {
    Rows rows;
    for (auto& row : rows.c) row = {0.0f, 0.0f, 0.0f, 1.0f};
    rows.z = {0.0f, 0.0f, 0.0f, 0.0f};
    return rows;
}

// The fragment transparency_resolve_fs, statement for statement (the accumulation output as floats: every value of the fixtures is
// exact in half, so there is no rounding to emulate).
std::array<float, 4> resolvePixel(const Rows& rows, u32 debugMode) {
    if (debugMode == OIT_DEBUG_ROWS) {
        const float n = oitDebugRows(rows.z[0], rows.z[1], rows.z[2], rows.z[3]);
        return {n, n, n, 0.0f};
    }
    OitAccum a = oitResolveBegin();
    for (size_t i = 0; i < 4; ++i) a = oitResolveStep(a, rows.c[i][0], rows.c[i][1], rows.c[i][2], rows.c[i][3]);
    return {a.r, a.g, a.b, a.t};
}

// The kernel transparency_composite for one pixel: not written when the accumulation is the identity.
std::array<float, 4> compositePixel(const std::array<float, 4>& hdr, const std::array<float, 4>& acc, bool& written) {
    if (oitCompositeIdentity(acc[0], acc[1], acc[2], acc[3])) {
        written = false;
        return hdr;
    }
    written = true;
    return {oitCompositeChannel(hdr[0], acc[3], acc[0]), oitCompositeChannel(hdr[1], acc[3], acc[1]),
            oitCompositeChannel(hdr[2], acc[3], acc[2]), hdr[3]};
}

// --- D helpers ---------------------------------------------------------------------------------------------------------------------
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

// --- F helpers -----------------------------------------------------------------------------------------------------------------------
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

struct StandIn {
    rg::TextureRef depth;
    rg::TextureRef hdr;
    TransparencyGraphRefs refs;
};

// The stand-in graph of the brief: an opaque raster pass that creates the depth and an ID target, a compute "fog" that reads the depth
// and creates the HDR (960 x 540), the Transparency passes, and a compute "post" that reads the returned HDR and the depth.
StandIn buildStandIn(rg::RenderGraph& g, const TransparencyPassState& state, rg::Format hdrFormat, rg::Format depthFormat) {
    StandIn s;
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {depthFormat, 1280, 720});
        rg::ClearValue depthClear;
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, depthClear);
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {hdrFormat, 960, 540}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {});
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// --- G helpers -----------------------------------------------------------------------------------------------------------------------
bool passWantedFor(const SceneStore& store, bool effective, u32 debugMeshlets) {
    const TransparentListFacts list = transparentListFacts(true, true, store);
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = store.blendedInstanceCount();
    f.listRuns         = transparentListRuns(list, debugMeshlets);
    f.pipelinesFinal   = true;
    return transparencyPassWanted(f);
}

// --- H helpers -----------------------------------------------------------------------------------------------------------------------
// The required texts of the shader, their counts and their order; one finding per breach.
std::vector<std::string> missingOrMisordered(const std::string& stripped) {
    std::vector<std::string> found;
    const auto once = [&](const std::string& text) {
        if (countOf(stripped, text) != 1) found.push_back(text);
    };
    once("kernel void transparency_clear_rows(");
    once("imageblock<OitBlendingArray, imageblock_layout_explicit> ib");
    once("threadgroup_imageblock OitBlendingArray* row = ib.data(tid);");
    for (int i = 0; i < 4; ++i) {
        once("row->c" + std::to_string(i) + " = half4(0.0h, 0.0h, 0.0h, 1.0h);");
        once("row->z" + std::to_string(i) + " = 0.0f;");
    }
    once("vertex TransparencyFullscreenOut transparency_fullscreen_vs(");
    once("fragment half4 transparency_resolve_fs(");
    once("OitBlendingArray ib [[imageblock_data]]");
    once("constant GPUTransparencyParams& p [[buffer(17)]]");
    once("if (p.debugMode == OIT_DEBUG_ROWS) {");
    once("oitDebugRows(ib.z0, ib.z1, ib.z2, ib.z3)");
    once("OitAccum a = oitResolveBegin();");
    size_t previous = 0;
    bool ordered    = true;
    for (int i = 0; i < 4; ++i) {
        const std::string c = "ib.c" + std::to_string(i);
        std::string step = "a = oitResolveStep(a, float(";
        step += c;
        step += ".r), float(";
        step += c;
        step += ".g), float(";
        step += c;
        step += ".b), float(";
        step += c;
        step += ".a));";
        once(step);
        const size_t at = stripped.find(step);
        if (at == std::string::npos || (i > 0 && at <= previous)) ordered = false;
        previous = at;
    }
    if (!ordered) found.push_back("order of the resolve steps");
    once("return half4(half(oitResolveHalfRange(a.r)), half(oitResolveHalfRange(a.g)), half(oitResolveHalfRange(a.b)), half(a.t));");
    once("kernel void transparency_composite(");
    once("texture2d<float, access::read_write> hdr [[texture(0)]]");
    once("texture2d<half, access::read> acc [[texture(1)]]");
    const std::string identity = "if (oitCompositeIdentity(r, g, b, t)) return;";
    once(identity);
    if (countOf(stripped, "hdr.write(") != 1) found.push_back("hdr.write( count");
    if (stripped.find(identity) == std::string::npos || stripped.find("hdr.write(") == std::string::npos ||
        stripped.find(identity) > stripped.find("hdr.write("))
        found.push_back("identity test before hdr.write(");
    once("oitCompositeChannel(v.r, t, r)");
    once("oitCompositeChannel(v.g, t, g)");
    once("oitCompositeChannel(v.b, t, b)");
    once("v.a), gid);");
    if (countOf(stripped, "access::read_write") != 1) found.push_back("access::read_write count");
    if (countOf(stripped, "static_assert(") != 3) found.push_back("static_assert( count");
    return found;
}

std::vector<std::string> forbiddenTokens(const std::string& stripped) {
    std::vector<std::string> found;
    for (const std::string& id : identifiers(stripped))
        if ((id == "for" || id == "while" || id == "do") && !contains(found, id)) found.push_back(id);
    for (const char* text : {"fma(", "max(", "raster_order_group"})
        if (stripped.find(text) != std::string::npos) found.push_back(text);
    return found;
}

std::string shaderText() { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders" / "transparency.metal"); }

} // namespace

// ===== A: the shared maths ========================================================================================================

TEST_CASE("F16 09a A: the resolve begins at (0, 0, 0, 1) and four cleared rows keep it, the composite identity holds") {
    const OitAccum begin = oitResolveBegin();
    CHECK(begin.r == 0.0f);
    CHECK(begin.g == 0.0f);
    CHECK(begin.b == 0.0f);
    CHECK(begin.t == 1.0f);
    CHECK_FALSE(std::signbit(begin.r));
    CHECK_FALSE(std::signbit(begin.g));
    CHECK_FALSE(std::signbit(begin.b));
    OitAccum a = oitResolveBegin();
    for (int i = 0; i < 4; ++i) a = oitResolveStep(a, 0.0f, 0.0f, 0.0f, 1.0f);
    CHECK(a.r == 0.0f);
    CHECK(a.g == 0.0f);
    CHECK(a.b == 0.0f);
    CHECK(a.t == 1.0f);
    CHECK(oitCompositeIdentity(a.r, a.g, a.b, a.t));
}

TEST_CASE("F16 09a A: two rows front to back, and the order matters") {
    OitAccum a = oitResolveBegin();
    a          = stepRow(a, 0.5f, 0.25f, 0.0f, 0.5f);
    a          = stepRow(a, 0.25f, 0.5f, 0.125f, 0.5f);
    a          = stepRow(a, 0.0f, 0.0f, 0.0f, 1.0f);
    a          = stepRow(a, 0.0f, 0.0f, 0.0f, 1.0f);
    CHECK(a.r == 0.625f);
    CHECK(a.g == 0.5f);
    CHECK(a.b == 0.0625f);
    CHECK(a.t == 0.25f);
    OitAccum o = oitResolveBegin();
    o          = stepRow(o, 0.25f, 0.5f, 0.125f, 0.5f);
    o          = stepRow(o, 0.5f, 0.25f, 0.0f, 0.5f);
    o          = stepRow(o, 0.0f, 0.0f, 0.0f, 1.0f);
    o          = stepRow(o, 0.0f, 0.0f, 0.0f, 1.0f);
    CHECK(o.r == 0.5f);
    CHECK(o.g == 0.625f);
    CHECK(o.b == 0.125f);
    CHECK(o.t == 0.25f);
    CHECK(o.r != a.r);
}

TEST_CASE("F16 09a A: contraction is off (each equality fails under a fused multiply-add, which gives 0x1.ffcp-24)") {
    const float k = 1.0f - 0x1p-11f;
    const float u = 1.0f + 0x1p-23f;
    CHECK(oitResolveStep(OitAccum{-k, 0.0f, 0.0f, u}, k, 0.0f, 0.0f, 1.0f).r == 0x1p-23f);
    CHECK(oitCompositeChannel(u, k, -k) == 0x1p-23f);
    CHECK(std::fmaf(u, k, -k) == 0x1.ffcp-24f);
    CHECK(std::fmaf(u, k, -k) != 0x1p-23f);
}

TEST_CASE("F16 09a A: the rows debug value and the row occupancy") {
    CHECK(oitDebugRows(0.0f, 0.0f, 0.0f, 0.0f) == 0.0f);
    CHECK(oitDebugRows(0.5f, 0.25f, 0.0f, 0.0f) == 0.5f);
    CHECK(oitDebugRows(0.75f, 0.5f, 0.25f, -0.125f) == 1.0f); // a negative depth (ticket 10's overflow mark) is occupied
    CHECK(oitDebugRows(-0.0f, 0.0f, 0.0f, 0.0f) == 0.0f);
    CHECK(oitRowOccupied(0.5f) == 1u);
    CHECK(oitRowOccupied(0.0f) == 0u);
    CHECK(oitRowOccupied(-0.0f) == 0u);
    CHECK(OIT_DEBUG_ROWS == 1u);
    CHECK(OIT_DEBUG_ROWS == static_cast<u32>(OitDebug::Rows));
}

TEST_CASE("F16 09a A: the composite identity is exactly C == 0 and T == 1") {
    CHECK(oitCompositeIdentity(0.0f, 0.0f, 0.0f, 1.0f));
    CHECK(oitCompositeIdentity(-0.0f, -0.0f, -0.0f, 1.0f));
    CHECK_FALSE(oitCompositeIdentity(0.0f, 0.0f, 0.0f, 1.0f - 0x1p-11f));
    CHECK_FALSE(oitCompositeIdentity(0x1p-24f, 0.0f, 0.0f, 1.0f));
    CHECK_FALSE(oitCompositeIdentity(0.0f, 0.0f, -0x1p-24f, 1.0f));
    CHECK_FALSE(oitCompositeIdentity(0.0f, 0.0f, 0.0f, 1.0f + 0x1p-10f));
}

TEST_CASE("F16 09a A: the composite channel is max(in * T + C, 0) as a select") {
    CHECK(oitCompositeChannel(2.0f, 0.25f, 0.625f) == 1.125f);
    CHECK(oitCompositeChannel(4.0f, 0.25f, 0.0625f) == 1.0625f);
    for (const float c : {-0.75f, -0.5f}) {
        const float v = oitCompositeChannel(1.0f, 0.5f, c);
        CHECK(v == 0.0f);
        CHECK_FALSE(std::signbit(v));
    }
    // The sum -0 * 1 + -0 is -0: std::max(v, 0.0f) would return -0, the select returns +0.
    const float z = oitCompositeChannel(-0.0f, 1.0f, -0.0f);
    CHECK(z == 0.0f);
    CHECK_FALSE(std::signbit(z));
}

// ===== B: the fragment and the kernel, emulated ===================================================================================

TEST_CASE("F16 09a B: cleared rows resolve to (0, 0, 0, 1) and the composite writes no pixel, whatever the HDR holds") {
    std::mt19937 rng = seededRng(9);
    std::vector<float> channels;
    channels.reserve(4096 * 4 + 4);
    for (int i = 0; i < 4096 * 4; ++i) channels.push_back(fromBits(static_cast<u32>(rng())));
    for (const float literal : {-0.0f, 65504.0f, FLT_MAX, std::numeric_limits<float>::quiet_NaN()}) channels.push_back(literal);
    const Rows cleared = clearedRows();
    const std::array<float, 4> acc = resolvePixel(cleared, 0u);
    CHECK(acc[0] == 0.0f);
    CHECK(acc[1] == 0.0f);
    CHECK(acc[2] == 0.0f);
    CHECK(acc[3] == 1.0f);
    size_t checked  = 0;
    size_t anyWrite = 0;
    for (size_t at = 0; at + 4 <= channels.size(); at += 4) {
        const std::array<float, 4> hdr = {channels[at], channels[at + 1], channels[at + 2], channels[at + 3]};
        bool written                   = true;
        (void)compositePixel(hdr, resolvePixel(cleared, 0u), written);
        if (written) ++anyWrite;
        ++checked;
    }
    CHECK(checked == 4096 + 1);
    CHECK(anyWrite == 0u);
    // Control (code under test): what an unconditional write would store differs in bits from the incoming -0 and quiet NaN.
    for (const float x : {-0.0f, std::numeric_limits<float>::quiet_NaN()}) CHECK(bitsOf(oitCompositeChannel(x, 1.0f, 0.0f)) != bitsOf(x));
}

TEST_CASE("F16 09a B: the negative control, --oit-debug rows over cleared rows writes the background as black") {
    const std::array<float, 4> background = {0.02f, 0.025f, 0.035f, 1.0f};
    bool written                          = false;
    const std::array<float, 4> acc        = resolvePixel(clearedRows(), OIT_DEBUG_ROWS);
    CHECK(acc[0] == 0.0f);
    CHECK(acc[1] == 0.0f);
    CHECK(acc[2] == 0.0f);
    CHECK(acc[3] == 0.0f);
    const std::array<float, 4> out = compositePixel(background, acc, written);
    CHECK(written);
    CHECK(out[0] == 0.0f);
    CHECK(out[1] == 0.0f);
    CHECK(out[2] == 0.0f);
    CHECK(out[3] == 1.0f);
    bool writtenPlain = true;
    (void)compositePixel(background, resolvePixel(clearedRows(), 0u), writtenPlain);
    CHECK_FALSE(writtenPlain);
}

TEST_CASE("F16 09a B: two occupied rows over an HDR pixel") {
    Rows rows = clearedRows();
    rows.c[0] = {0.5f, 0.25f, 0.0f, 0.5f};
    rows.z[0] = 0.5f;
    rows.c[1] = {0.25f, 0.5f, 0.125f, 0.5f};
    rows.z[1] = 0.25f;
    bool written                   = false;
    const std::array<float, 4> out = compositePixel({2.0f, 1.0f, 4.0f, 1.0f}, resolvePixel(rows, 0u), written);
    CHECK(written);
    CHECK(out[0] == 1.125f);
    CHECK(out[1] == 0.75f);
    CHECK(out[2] == 1.0625f);
    CHECK(out[3] == 1.0f);
}

// ===== C: the descriptors =========================================================================================================

TEST_CASE("F16 09a C: the three pipeline descriptors") {
    const pipe::FunctionConstant constant28{28, pipe::ConstantType::UInt, 8};
    CHECK(pipe::forward::gen::kTransparencyConstantIndex == 28);
    CHECK(TRANSPARENCY_BASE_PIPELINES == 3u);

    const pipe::PipelineDesc clear = transparencyClearRowsDesc();
    CHECK(clear.kind == pipe::PipelineKind::Tile);
    CHECK(clear.label == "Transparency clear rows");
    CHECK(clear.functions[0] == "transparency_clear_rows");
    CHECK(clear.functions[1].empty());
    CHECK(clear.functions[2].empty());
    CHECK(clear.colorCount == 1u);
    CHECK(clear.color[0].format == rg::Format::RGBA16Float);
    CHECK(clear.imageblockSampleLength == 56u);
    CHECK(clear.constantCount == 1u);
    CHECK(clear.constants[0] == constant28);
    CHECK_FALSE(clear.allowsFlexibleFallback());

    const pipe::PipelineDesc resolve = transparencyResolveDesc();
    CHECK(resolve.kind == pipe::PipelineKind::Render);
    CHECK(resolve.label == "Transparency resolve");
    CHECK(resolve.functions[0] == "transparency_fullscreen_vs");
    CHECK(resolve.functions[1] == "transparency_resolve_fs");
    CHECK(resolve.functions[2].empty());
    CHECK(resolve.colorCount == 1u);
    CHECK(resolve.color[0].format == rg::Format::RGBA16Float);
    CHECK(resolve.imageblockSampleLength == 56u);
    CHECK(resolve.constantCount == 1u);
    CHECK(resolve.constants[0] == constant28);
    CHECK_FALSE(resolve.allowsFlexibleFallback());

    const pipe::PipelineDesc composite = transparencyCompositeDesc();
    CHECK(composite.kind == pipe::PipelineKind::Compute);
    CHECK(composite.label == "Transparency composite");
    CHECK(composite.functions[0] == "transparency_composite");
    CHECK(composite.functions[1].empty());
    CHECK(composite.functions[2].empty());
    CHECK(composite.colorCount == 0u);
    CHECK(composite.imageblockSampleLength == 0u);
    CHECK(composite.constantCount == 1u);
    CHECK(composite.constants[0] == constant28);

    const std::vector<pipe::PipelineDesc> list = transparencyRequestList();
    REQUIRE(list.size() == 3); // F16 ticket 14a: the lit pair is requested per feature union and list bits by requestLit (doctest D1b)
    CHECK(pipe::pipelineKey(list[0]) == pipe::pipelineKey(clear));
    CHECK(pipe::pipelineKey(list[1]) == pipe::pipelineKey(resolve));
    CHECK(pipe::pipelineKey(list[2]) == pipe::pipelineKey(composite));
    CHECK(pipe::pipelineKey(clear) != pipe::pipelineKey(resolve));
    CHECK(pipe::pipelineKey(resolve) != pipe::pipelineKey(composite));

    // Control: without the constant the resolve is another pipeline.
    pipe::PipelineDesc bare = transparencyResolveDesc();
    bare.constantCount      = 0;
    CHECK(pipe::pipelineKey(bare) != pipe::pipelineKey(resolve));
}

// ===== D: presence (R20) ==========================================================================================================

TEST_CASE("F16 09a D: absence, 100 updates of each content-less frame create nothing") {
    const std::array<TransparencyFrameFacts, 3> none = {facts(false, 4, true, true), facts(true, 0, true, true),
                                                        facts(true, 4, false, true)};
    for (const TransparencyFrameFacts& f : none) {
        StateUnderTest s;
        for (int i = 0; i < 100; ++i) s.update(f);
        CHECK_FALSE(s.present());
        CHECK_FALSE(s.wanted());
        CHECK(s.version() == 0u);
        CHECK(s.deferredFrames() == 0u);
        CHECK(s.presentFrames() == 0u);
        TransparencyReport report;
        s.fill(report);
        CHECK_FALSE(report.passPresent);
        CHECK(report.deferredFramesTotal == 0u);
        CHECK(report.rows == 0u);
        CHECK(report.tileWidth == 0u);
        CHECK(report.tileHeight == 0u);
    }
}

TEST_CASE("F16 09a D: acceptance, three deferred frames then one flip, and the pipeline-sync twin") {
    StateUnderTest s;
    for (int frame = 0; frame < 60; ++frame) {
        s.update(facts(true, 4, true, frame >= 3));
        if (frame < 3) {
            CHECK_FALSE(s.present());
            CHECK(s.wanted());
            CHECK_FALSE(s.ready());
            CHECK(s.version() == 0u);
        } else {
            CHECK(s.present());
            CHECK(s.ready());
            CHECK(s.version() == 1u);
        }
    }
    CHECK(s.deferredFrames() == 3u);
    CHECK(s.presentFrames() == 57u);
    TransparencyReport report;
    s.fill(report);
    CHECK(report.passPresent);
    CHECK(report.deferredFramesTotal == 3u);
    CHECK(report.rows == 4u);
    CHECK(report.tileWidth == 32u);
    CHECK(report.tileHeight == 16u);

    StateUnderTest twin;
    for (int frame = 0; frame < 60; ++frame) twin.update(facts(true, 4, true, true));
    CHECK(twin.deferredFrames() == 0u);
    CHECK(twin.version() == 1u);
    CHECK(twin.present());

    // The list stops running on frame 60: the pass goes, the version flips again, the run keeps what it had.
    s.update(facts(true, 4, false, true));
    CHECK_FALSE(s.present());
    CHECK(s.version() == 2u);
    CHECK(s.deferredFrames() == 3u);
    TransparencyReport after;
    s.fill(after);
    CHECK_FALSE(after.passPresent);
    CHECK(after.deferredFramesTotal == 3u);
    CHECK(after.rows == 4u);
}

TEST_CASE("F16 09a D: the content rule needs all three operands") {
    CHECK(transparencyPassWanted(facts(true, 4, true, false)));
    CHECK(transparencyPassWanted(facts(true, 4, true, true)));
    CHECK_FALSE(transparencyPassWanted(facts(false, 4, true, true)));
    CHECK_FALSE(transparencyPassWanted(facts(true, 0, true, true)));
    CHECK_FALSE(transparencyPassWanted(facts(true, 4, false, true)));
}

// ===== E: the parameter word ======================================================================================================

TEST_CASE("F16 09a E: the parameter word") {
    GPUTransparencyParams e{};
    e.width       = 1920;
    e.height      = 1080;
    e.regionWidth = 1280;
    e.regionHeight = 720;
    e.debugMode   = 1;
    e.rows        = 4;
    e.corrupt     = 0;
    e.sunIndex    = 0xFFFFFFFFu;
    TransparencyFrameParams f;
    f.width        = 1920;
    f.height       = 1080;
    f.regionWidth  = 1280;
    f.regionHeight = 720;
    f.debugMode    = 1;
    f.corrupt      = 0;
    const GPUTransparencyParams p = transparencyParams(f);
    CHECK(sizeof(GPUTransparencyParams) == 144);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);

    f.corrupt = 7;
    e.corrupt = 7;
    const GPUTransparencyParams withCorrupt = transparencyParams(f);
    CHECK(std::memcmp(&withCorrupt, &e, sizeof e) == 0);

    // Control: the call with debugMode 0 differs from the expectation.
    f.debugMode = 0;
    const GPUTransparencyParams plain = transparencyParams(f);
    CHECK(std::memcmp(&plain, &e, sizeof e) != 0);
}

// ===== F: the graph shape =========================================================================================================

TEST_CASE("F16 09a F: a state that is not present adds no pass and no resource") {
    const StateUnderTest absent;
    rg::RenderGraph g;
    const StandIn s = buildStandIn(g, absent, rg::Format::RGBA32Float, rg::Format::Depth32Float);
    CHECK_FALSE(s.refs.accumulation.valid());
    CHECK_FALSE(s.refs.hdr.valid());
    CHECK(g.passes().size() == 3);
    CHECK(passIndex(g, "Transparency") == -1);
    CHECK(passIndex(g, "Transparency composite") == -1);
    CHECK(g.resources().size() == 3); // Depth, Visibility IDs, HDR
}

TEST_CASE("F16 09a F: the two passes, their accesses, the render group and the barriers") {
    const StateUnderTest state = presentState();
    REQUIRE(state.present());
    rg::RenderGraph g;
    const StandIn s = buildStandIn(g, state, rg::Format::RGBA32Float, rg::Format::Depth32Float);
    REQUIRE(s.refs.accumulation.valid());
    REQUIRE(s.refs.hdr.valid());
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);

    const int opaque    = passIndex(g, "Visibility opaque A");
    const int fog       = passIndex(g, "fog");
    const int raster    = passIndex(g, "Transparency");
    const int composite = passIndex(g, "Transparency composite");
    const int post      = passIndex(g, "post");
    REQUIRE(opaque >= 0);
    REQUIRE(fog >= 0);
    REQUIRE(raster >= 0);
    REQUIRE(composite >= 0);
    REQUIRE(post >= 0);
    CHECK(std::string(f16::pass::kTransparency) == "Transparency");
    CHECK(std::string(f16::pass::kTransparencyComposite) == "Transparency composite");
    const u32 pOpaque    = c.position(static_cast<u32>(opaque));
    const u32 pFog       = c.position(static_cast<u32>(fog));
    const u32 pRaster    = c.position(static_cast<u32>(raster));
    const u32 pComposite = c.position(static_cast<u32>(composite));
    const u32 pPost      = c.position(static_cast<u32>(post));
    CHECK(pOpaque < pFog);
    CHECK(pFog < pRaster);
    CHECK(pRaster < pComposite);
    CHECK(pComposite < pPost);

    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    CHECK(t.type == rg::PassType::Raster);
    CHECK(t.standalone);
    CHECK(t.tileWidth == 32u);
    CHECK(t.tileHeight == 16u);
    CHECK(t.imageblockBytes == 48u);
    CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_fullscreen_vs", "transparency_resolve_fs"});
    REQUIRE(t.writes.size() == 1);
    CHECK(t.writes[0].resource == s.refs.accumulation.resource);
    CHECK(t.writes[0].version == s.refs.accumulation.version);
    CHECK(t.writes[0].usage == rg::Usage::ColorAttachment);
    CHECK(t.writes[0].stages == rg::StageFragment);
    CHECK(t.writes[0].slot == 0u);
    CHECK(t.writes[0].load == rg::LoadIntent::Clear);
    CHECK(t.writes[0].clear.color[0] == 0.0f);
    CHECK(t.writes[0].clear.color[1] == 0.0f);
    CHECK(t.writes[0].clear.color[2] == 0.0f);
    CHECK(t.writes[0].clear.color[3] == 1.0f);
    REQUIRE(t.reads.size() == 1);
    CHECK(t.reads[0].resource == s.depth.resource);
    CHECK(t.reads[0].version == s.depth.version);
    CHECK(t.reads[0].usage == rg::Usage::DepthRead);
    CHECK(t.reads[0].stages == rg::StageFragment);

    const rg::TextureDesc& accDesc = g.resources()[s.refs.accumulation.resource].texture;
    CHECK(accDesc.format == rg::Format::RGBA16Float);
    CHECK(accDesc.width == 1280u); // the depth's size, not the HDR's 960 x 540
    CHECK(accDesc.height == 720u);
    CHECK_FALSE(c.memoryless[s.refs.accumulation.resource]);

    const u32 groupIndex = c.groupOfPosition[pRaster];
    REQUIRE(groupIndex < c.renderGroups.size());
    const rg::RenderGroup& group = c.renderGroups[groupIndex];
    CHECK(group.firstPosition == pRaster);
    CHECK(group.lastPosition == pRaster);
    CHECK(group.width == 1280u);
    CHECK(group.height == 720u);
    CHECK(group.tileWidth == 32u);
    CHECK(group.tileHeight == 16u);
    CHECK(group.sampleLength == 56u);
    CHECK(group.sampleLength == transparencyResolveDesc().imageblockSampleLength);
    CHECK(group.sampleLength == transparencyClearRowsDesc().imageblockSampleLength);
    REQUIRE(group.attachments.size() == 2);
    bool sawColour = false;
    bool sawDepth  = false;
    for (const rg::AttachmentPlan& a : group.attachments) {
        if (a.depth) {
            sawDepth = true;
            CHECK(a.resource == s.depth.resource);
            CHECK(a.readOnly);
            CHECK(a.load == rg::LoadIntent::Preserve);
            CHECK(a.store == rg::StoreAction::Store);
        } else {
            sawColour = true;
            CHECK(a.resource == s.refs.accumulation.resource);
            CHECK(a.load == rg::LoadIntent::Clear);
            CHECK(a.store == rg::StoreAction::Store);
        }
    }
    CHECK(sawColour);
    CHECK(sawDepth);
    CHECK(hasQueueBarrier(c, pRaster, rg::StageFragment, rg::StageFragment));

    const rg::PassNode& k = g.passes()[static_cast<size_t>(composite)];
    CHECK(k.type == rg::PassType::Compute);
    REQUIRE(k.reads.size() == 2);
    CHECK(k.reads[0].resource == s.refs.accumulation.resource);
    CHECK(k.reads[0].version == s.refs.accumulation.version);
    CHECK(k.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(k.reads[0].stages == rg::StageDispatch);
    CHECK(k.reads[1].resource == s.hdr.resource);
    CHECK(k.reads[1].version == s.hdr.version);
    CHECK(k.reads[1].usage == rg::Usage::ShaderRead);
    CHECK(k.reads[1].stages == rg::StageDispatch);
    REQUIRE(k.writes.size() == 1);
    CHECK(k.writes[0].resource == s.hdr.resource);
    CHECK(k.writes[0].version == s.hdr.version + 1);
    CHECK(k.writes[0].usage == rg::Usage::ShaderWrite);
    CHECK(k.writes[0].stages == rg::StageDispatch);
    CHECK(k.profileShaders == std::vector<std::string>{"transparency_composite"});
    CHECK(s.refs.hdr == rg::TextureRef{s.hdr.resource, s.hdr.version + 1});
    CHECK(hasQueueBarrier(c, pComposite, rg::StageFragment, rg::StageDispatch));
}

TEST_CASE("F16 09a F: the unlit chain (RGBA16Float HDR) compiles and the accumulation stays RGBA16Float") {
    const StateUnderTest state = presentState();
    rg::RenderGraph g;
    const StandIn s = buildStandIn(g, state, rg::Format::RGBA16Float, rg::Format::Depth32Float);
    const rg::CompiledGraph c = rg::compile(g);
    CHECK(c.ok);
    CHECK(g.resources()[s.refs.accumulation.resource].texture.format == rg::Format::RGBA16Float);
    CHECK(g.resources()[s.refs.hdr.resource].texture.format == rg::Format::RGBA16Float);
}

TEST_CASE("F16 09a F: control, a Depth32FloatStencil8 depth is refused by the compiler") {
    const StateUnderTest state = presentState();
    rg::RenderGraph g;
    (void)buildStandIn(g, state, rg::Format::RGBA32Float, rg::Format::Depth32FloatStencil8);
    const rg::CompiledGraph c = rg::compile(g);
    CHECK_FALSE(c.ok);
    bool found = false;
    for (const std::string& error : c.errors) found = found || error.find("not measured for explicit imageblocks") != std::string::npos;
    CHECK(found);
}

// ===== G: the rules through the real SceneStore ==================================================================================

TEST_CASE("F16 09a G: the 04 rigs, request and presence rules") {
    for (const char* name : {"oit-planes-4", "oit-quads"}) {
        CAPTURE(name);
        World w;
        TransparencyValidation bench(name);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(transparentKernelsWanted(transparentListFacts(true, true, w.store)));
        CHECK(w.store.blendedInstanceCount() > 0);
        CHECK(passWantedFor(w.store, true, 1));
        CHECK(passWantedFor(w.store, true, 1000));
        CHECK(passWantedFor(w.store, true, 0)); // F16 ticket 09b deleted 08's staging operand: product frames have the pass
        CHECK_FALSE(passWantedFor(w.store, false, 1));
        CHECK_FALSE(passWantedFor(w.store, false, 1000));
    }
    for (const char* name : {"oit-planes-4/bg=1", "oit-quads/bg=1", "oit-backdrop"}) {
        CAPTURE(name);
        World w;
        TransparencyValidation bench(name);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK_FALSE(transparentKernelsWanted(transparentListFacts(true, true, w.store)));
        CHECK_FALSE(passWantedFor(w.store, true, 0));
        CHECK_FALSE(passWantedFor(w.store, true, 1));
    }
    {
        World w;
        w.store.setBlendGate(false);
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(w.store.blendedInstanceCount() == 0);
        CHECK(transparentKernelsWanted(transparentListFacts(true, true, w.store)));
        CHECK_FALSE(passWantedFor(w.store, true, 1));
    }
}

TEST_CASE("F16 09a G: no procedural bench requests the kernels or wants the pass, on any frame") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        TestBenchParams params;
        params.million.instances = 1000;
        std::unique_ptr<TestBench> bench = createTestBench(type, params);
        BenchClock clock;
        REQUIRE(bench);
        ECS ecs;
        GpuScene scene;
        test::NullTextureManager textures;
        SceneStore store;
        bench->setup(ecs, scene, textures);
        store.sync(ecs, scene);
        ecs.endFrame();
        for (int f = 0; f < 4; ++f) {
            if (f > 0) {
                bench->update(clock.advance(1.0f / 60.0f), ecs);
                store.sync(ecs, scene);
            }
            CHECK_FALSE(transparentKernelsWanted(transparentListFacts(true, true, store)));
            CHECK_FALSE(passWantedFor(store, true, 1));
            if (f > 0) ecs.endFrame();
        }
    }
}

// ===== H: the source scan of shaders/transparency.metal ===========================================================================

TEST_CASE("F16 09a H: the shader has every required text once and in order, and no forbidden token") {
    const std::string text = shaderText();
    REQUIRE_FALSE(text.empty());
    const std::string stripped = stripNonCode(text);
    CHECK(missingOrMisordered(stripped).empty());
    CHECK(forbiddenTokens(stripped).empty());
}

TEST_CASE("F16 09a H: canaries on edited copies of the real shader") {
    const std::string text = shaderText();
    REQUIRE_FALSE(text.empty());
    {
        // The c1 and c2 resolve lines swapped.
        const std::string l1 = "a = oitResolveStep(a, float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a));";
        const std::string l2 = "a = oitResolveStep(a, float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a));";
        std::string swapped  = replaceAll(text, l1, "@@");
        swapped              = replaceAll(swapped, l2, l1);
        swapped              = replaceAll(swapped, "@@", l2);
        const std::vector<std::string> found = missingOrMisordered(stripNonCode(swapped));
        CHECK(contains(found, "order of the resolve steps"));
        CHECK(found.size() == 1);
    }
    {
        // The identity line replaced by a no-op statement.
        const std::string edited = replaceAll(text, "if (oitCompositeIdentity(r, g, b, t)) return;", "(void)oitCompositeIdentity(r, g, b, t);");
        const std::vector<std::string> found = missingOrMisordered(stripNonCode(edited));
        CHECK(contains(found, "if (oitCompositeIdentity(r, g, b, t)) return;"));
    }
    {
        // A loop appended.
        const std::string edited = text + "\nuint appended() { for (uint i = 0u; i < 4u; ++i) {} return 0u; }\n";
        const std::string stripped = stripNonCode(edited);
        CHECK(contains(forbiddenTokens(stripped), "for"));
        CHECK(missingOrMisordered(stripped).empty());
    }
    CHECK(forbiddenTokens(stripNonCode("// for while fma(\nuint x = 0u;")).empty());
    const std::vector<std::string> code = forbiddenTokens(stripNonCode("for while fma(\nuint x = 0u;"));
    CHECK(contains(code, "for"));
    CHECK(contains(code, "while"));
    CHECK(contains(code, "fma("));
}
