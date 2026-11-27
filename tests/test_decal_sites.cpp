// F16 ticket 38b1: the DECALS descriptors and the site rules.  Portable doctests (no GPU).  Every literal is typed from the ticket or the
// brief, never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_scene.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// The shape VisibilityRenderer's compute() and lighting::kernel() give: kind Compute, functions {name, "", ""}.
pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

// ---- A10: the truth table ----------------------------------------------------------------------------------------------------------

DecalSiteFacts supportedFacts() {
    DecalSiteFacts f;
    f.rows = true;
    f.featureUnion = 0u;
    f.materialBinning = false;
    f.exactModuleAll = false;
    f.guides = true;
    f.afterGuides = false;
    return f;
}

} // namespace

// ---- A9: descriptors ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: withDecals maps the three kernels into the decal module and sets constant 29") {
    CHECK(pipe::forward::decalsConstantIndex() == 29);
    CHECK(pipe::forward::kDecalModulePrefix.size() == 11);
    for (const char* name : {"visibility_resolve", "visibility_lit_resolve", "material_lighting_guides"}) {
        CAPTURE(name);
        const pipe::PipelineDesc base = computeDesc(name);
        const pipe::PipelineDesc out = pipe::forward::withDecals(base);
        CHECK(out.functions[0] == "phx_decal::" + std::string(name));
        CHECK(out.functions[1].empty());
        CHECK(out.functions[2].empty());
        CHECK(out.label == base.label);
        REQUIRE(out.constantCount == base.constantCount + 1);
        const pipe::FunctionConstant last = out.constants[out.constantCount - 1];
        CHECK(last.index == 29);
        CHECK(last.type == pipe::ConstantType::UInt);
        CHECK(last.bits == 1u);
        CHECK(pipe::pipelineKey(out) != pipe::pipelineKey(base));
    }
}

TEST_CASE("F16 38b1: withDecals keeps the order of the other constants and replaces an existing constant 29 in place") {
    {
        pipe::PipelineDesc d = computeDesc("visibility_lit_resolve");
        d.constant(26, pipe::ConstantType::UInt, 1u);
        d.constant(27, pipe::ConstantType::UInt, 1u);
        const pipe::PipelineDesc out = pipe::forward::withDecals(d);
        REQUIRE(out.constantCount == 3);
        CHECK(out.constants[0].index == 26);
        CHECK(out.constants[1].index == 27);
        CHECK(out.constants[2].index == 29);
        CHECK(out.constants[2].bits == 1u);
    }
    {
        pipe::PipelineDesc d = computeDesc("material_lighting_guides");
        d.constant(25, pipe::ConstantType::UInt, 1u);
        d.constant(29, pipe::ConstantType::UInt, 0x100u);
        d.constant(26, pipe::ConstantType::UInt, 1u);
        const pipe::PipelineDesc out = pipe::forward::withDecals(d);
        REQUIRE(out.constantCount == 3);
        CHECK(out.constants[0].index == 25);
        CHECK(out.constants[1].index == 29);
        CHECK(out.constants[1].bits == 1u);
        CHECK(out.constants[2].index == 26);
    }
}

TEST_CASE("F16 38b1: the decal module takes no other kernel") {
    for (const char* name : {"phx_exact_decal::visibility_resolve", "phx_decal::visibility_resolve", "visibility_adaptive", "visibility_tile",
                             "forward_surface_fs"}) {
        CAPTURE(name);
        CHECK_THROWS_AS((void)pipe::forward::withDecals(computeDesc(name)), std::logic_error);
        CHECK_THROWS_AS((void)pipe::forward::decalModuleKernel(name), std::logic_error);
    }
    CHECK(pipe::forward::decalModuleKernel("visibility_resolve") == "phx_decal::visibility_resolve");
    CHECK(pipe::forward::decalModuleKernel("visibility_lit_resolve") == "phx_decal::visibility_lit_resolve");
    CHECK(pipe::forward::decalModuleKernel("material_lighting_guides") == "phx_decal::material_lighting_guides");
}

// ---- A10: the site rules -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: decalSitePlan, decalSitesReady and decalSiteUnsupportedReason truth table") {
    {
        const DecalSiteFacts f = supportedFacts();
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // no row: not supported, nothing requested, no reason
        DecalSiteFacts f = supportedFacts();
        f.rows = false;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK_FALSE(p.supported);
        CHECK_FALSE(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // material features: decorated since ticket 38b2 (the exact-decal module)
        DecalSiteFacts f = supportedFacts();
        f.featureUnion = 1u;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // binning: decorated since ticket 38b2 (the legacy class twins join the readiness list)
        DecalSiteFacts f = supportedFacts();
        f.materialBinning = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // exact-all: decorated since ticket 38b2 (the exact-decal module)
        DecalSiteFacts f = supportedFacts();
        f.exactModuleAll = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // no guides kernel: the resolve alone
        DecalSiteFacts f = supportedFacts();
        f.guides = false;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // the after-guides negative control: the resolve is decorated, the guides kernel is not requested
        DecalSiteFacts f = supportedFacts();
        f.afterGuides = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // decorated since ticket 38b2: no reason remains
        DecalSiteFacts f = supportedFacts();
        f.featureUnion = 4u;
        f.materialBinning = true;
        f.exactModuleAll = true;
        CHECK(decalSitePlan(f).supported);
        CHECK(decalSitePlan(f).requestResolve);
        CHECK(decalSitePlan(f).requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
        f.rows = false;
        CHECK_FALSE(decalSitePlan(f).supported);
        CHECK_FALSE(decalSitePlan(f).requestResolve);
        CHECK_FALSE(decalSitePlan(f).requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
}

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The frozen R command of brief 38b3 for `decal-footprint` (mode R, guide-albedo at frame 127) plus extra tokens before the report.
std::vector<std::string> footprintRCommand(const std::vector<std::string>& extra) {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-footprint", "--render-path", "visibility",
                                  "--geometry-path", "mesh", "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep",
                                  "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--rt", "on",
                                  "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
                                  "off", "--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", "guide-albedo"};
    a.insert(a.end(), extra.begin(), extra.end());
    a.push_back("--report");
    a.push_back("out/report.json");
    return a;
}

} // namespace

TEST_CASE("F16 38b1: decalSiteFacts through a real SceneStore of decal-footprint and the frozen R command") {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    DecalValidation bench("decal-footprint");
    bench.setup(ecs, scene, textures);
    store.sync(ecs, scene);
    REQUIRE(store.featureUnion() == 0u);

    const auto plan = [&](const std::vector<std::string>& extra, DecalSiteFacts& facts) {
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(footprintRCommand(extra), o, error);
        CAPTURE(error);
        REQUIRE(ok);
        facts = decalSiteFacts(true, store, o, true);
        return decalSitePlan(facts);
    };
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({}, f);
        CHECK(f.rows);
        CHECK(f.featureUnion == 0u);
        CHECK_FALSE(f.materialBinning);
        CHECK_FALSE(f.exactModuleAll);
        CHECK(f.guides);
        CHECK_FALSE(f.afterGuides);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--material-binning", "on"}, f);
        CHECK(f.materialBinning);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--debug-decals-corrupt", "after-guides"}, f);
        CHECK(f.afterGuides);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--debug-material-module", "exact-all"}, f);
        CHECK(f.exactModuleAll);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // the engine without a guides kernel (an unlit run) and without rows
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs(footprintRCommand({}), o, error));
        const DecalSiteFacts noGuides = decalSiteFacts(true, store, o, false);
        CHECK_FALSE(noGuides.guides);
        CHECK_FALSE(decalSitePlan(noGuides).requestGuides);
        CHECK(decalSitePlan(noGuides).requestResolve);
        const DecalSiteFacts noRows = decalSiteFacts(false, store, o, true);
        CHECK_FALSE(decalSitePlan(noRows).supported);
    }
}

TEST_CASE("F16 38b1: decalSitesReady needs every requested handle final") {
    DecalSitePlan both;
    both.supported = true;
    both.requestResolve = true;
    both.requestGuides = true;
    CHECK(decalSitesReady(both, true, true));
    CHECK_FALSE(decalSitesReady(both, true, false));
    CHECK_FALSE(decalSitesReady(both, false, true));
    CHECK_FALSE(decalSitesReady(both, false, false));
    DecalSitePlan resolveOnly = both;
    resolveOnly.requestGuides = false;
    CHECK(decalSitesReady(resolveOnly, true, false));
    CHECK(decalSitesReady(resolveOnly, true, true));
    CHECK_FALSE(decalSitesReady(resolveOnly, false, true));
    DecalSitePlan none;
    none.supported = true;
    CHECK(decalSitesReady(none, false, false));
    DecalSitePlan unsupported = both;
    unsupported.supported = false;
    CHECK_FALSE(decalSitesReady(unsupported, true, true));
    CHECK_FALSE(decalSitesReady(DecalSitePlan{}, true, true));
}

// ---- A11: source scans ----------------------------------------------------------------------------------------------------------------

namespace {

constexpr u32 kShadingDecalBlocks = 6; // material_shading.h: 38b1's three, 42's ShadingResult member, 40's normal and emission blocks
constexpr u32 kResolveDecalBlocks = 4; // visibility_resolve.metal: 38b1's two sites, 42's guide line, 39's quad-derivative control

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else {
            line += c;
        }
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

std::string trimRight(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}

std::string trimLeft(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : s.substr(first);
}

bool startsWith(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// A whole-word occurrence count.
size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

size_t countOf(const std::string& text, std::string_view part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash continuations).
// Newlines are kept.  (The stripper of tests/test_decal_mask.cpp.)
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

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed.
std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    bool inString = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            stripped += c;
            if (c == '"') inString = false;
        } else if (c == '"') {
            inString = true;
            stripped += c;
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            stripped += '\n';
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            ++i;
            stripped += ' ';
        } else {
            stripped += c;
        }
    }
    std::vector<std::string> out;
    for (const std::string& line : splitLines(stripped)) {
        const std::string t = trimRight(trimLeft(line));
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

// A block runs from an `#ifdef PHOSPHOR_DECAL_MODULE` line to its `#endif` (an `#else` inside belongs to it, a nested #if is counted).
struct DecalBlocks {
    std::vector<std::string> blocks;  // the lines of each block joined by '\n', trailing blanks trimmed
    std::vector<std::string> outside; // every line outside the blocks
    bool                     balanced = true;
};

DecalBlocks scanDecalBlocks(const std::string& text) {
    DecalBlocks out;
    std::string current;
    int depth = 0;
    bool inside = false;
    for (const std::string& raw : splitLines(text)) {
        const std::string line = trimRight(raw);
        const std::string t = trimLeft(line);
        if (!inside) {
            if (startsWith(t, "#ifdef PHOSPHOR_DECAL_MODULE")) {
                inside = true;
                depth = 1;
                current = line;
            } else {
                out.outside.push_back(line);
            }
            continue;
        }
        current += '\n';
        current += line;
        if (startsWith(t, "#if")) {
            ++depth;
        } else if (startsWith(t, "#endif")) {
            --depth;
            if (depth == 0) {
                out.blocks.push_back(current);
                inside = false;
            }
        }
    }
    out.balanced = !inside;
    return out;
}

// The code lines (comments removed, preprocessor lines kept) outside every block.
std::vector<std::string> outsideCode(const DecalBlocks& scan) {
    std::string joined;
    for (const std::string& line : scan.outside) {
        joined += line;
        joined += '\n';
    }
    return codeLines(joined);
}

bool outsideNames(const DecalBlocks& scan, const std::vector<std::string>& words) {
    for (const std::string& line : outsideCode(scan))
        for (const std::string& word : words)
            if (wordCount(line, word) != 0) return true;
    return false;
}

bool hasBlock(const DecalBlocks& scan, std::string_view text) {
    return std::any_of(scan.blocks.begin(), scan.blocks.end(), [&](const std::string& block) { return std::string_view(block) == text; });
}

// The text of the pieces, joined (no operator+ chains: performance-inefficient-string-concatenation).
std::string cat(std::initializer_list<std::string_view> parts) {
    std::string out;
    for (const std::string_view part : parts) out.append(part);
    return out;
}

// The blocks item 3 and item 4 of the brief give, exactly (adjacent literals: a constant expression).
constexpr std::string_view kBlockInclude =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: the decal module only (shaders/material_passes_decals.metal)\n"
    "#include \"renderer/decal_apply.h\"\n"
    "#endif";
constexpr std::string_view kBlockHookInclude =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: the parameter hook of shadeSurface (decal module only)\n"
    "#include \"decal_hook.h\"\n"
    "#endif";
constexpr std::string_view kBlockHookCall =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: constant decals change the base parameters (decal module only)\n"
    "    DecalShade decalShade = decalNoShade(); // F16 ticket 40: the decals' normal gradient and emission sums (zero without such a row)\n"
    "    if (kDecals != 0u && in.instanceSlot != ~0u) out.decalKey = applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);\n"
    "#endif";
constexpr std::string_view kBlockSite =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: the decal inputs of SurfaceInput (decal module only)\n"
    "    if (kDecals != 0u) {\n"
    "        surface.pixel = pixel;\n"
    "        surface.instanceSlot = candidate.slot;\n"
    "        surface.geometricNormal = cross(w1.xyz - w0.xyz, w2.xyz - w0.xyz);\n"
    "    }\n"
    "#endif";
constexpr std::string_view kBlockShadingKey =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 42: the decal history key of the pixel (decal module only; 0 without a keyed row)\n"
    "    uint decalKey = 0u;\n"
    "#endif";
constexpr std::string_view kBlockGuideRevision =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 42: the guide's material revision carries the decal key (decal module only)\n"
    "    guide.materialRevision=decalMaterialRevision(di.historyEpoch,value.decalKey);guide.instanceSlot=candidate.slot;"
    "guide.instanceGeneration=instance.generation;guide.valid=1;guide.pad[0]=as_type<uint>(value.occlusion);\n"
    "#else\n"
    "    guide.materialRevision=di.historyEpoch;guide.instanceSlot=candidate.slot;guide.instanceGeneration=instance.generation;"
    "guide.valid=1;guide.pad[0]=as_type<uint>(value.occlusion);\n"
    "#endif";
constexpr std::string_view kBlockQuadControl =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 39: --debug-decals-corrupt quad-derivatives (DECALS bit 9, test only): 2x2-quad UV differences\n"
    "    if ((kDecals & DECALS_DEBUG_QUAD_DERIVATIVES) != 0u && frame.decalFrame != nullptr) {\n"
    "        const device GPUDecalFrame& qf = frame.decalFrame[0];\n"
    "        const uint2 quadX = uint2(min(pixel.x ^ 1u, p.width - 1u), pixel.y);\n"
    "        const uint2 quadY = uint2(pixel.x, min(pixel.y ^ 1u, p.height - 1u));\n"
    "        const GPUShadowSurface sx = geometry[quadX.y * p.width + quadX.x];\n"
    "        const GPUShadowSurface sy = geometry[quadY.y * p.width + quadY.x];\n"
    "        const DecalVec3 qp = {surface.worldPos.x, surface.worldPos.y, surface.worldPos.z};\n"
    "        const DecalVec3 qx = {sx.position[0], sx.position[1], sx.position[2]};\n"
    "        const DecalVec3 qy = {sy.position[0], sy.position[1], sy.position[2]};\n"
    "        const DecalPositionGradients qg = decalQuadGradients(qp, qx, sx.valid, qy, sy.valid);\n"
    "        DecalTextureFetch qfetch;\n"
    "        qfetch.table = textures;\n"
    "        const DecalApplyResult qr = decalApply(qf.decals, qf.count, decalMaskAt(qf.tileMasks, qf.tilesX, qf.tilesY, pixel.x, pixel.y), qp,\n"
    "                                               decalFactorSurface(materials[instance.materialIndex]), false, qg, qf.mipScale, qfetch);\n"
    "        if (qr.applied != 0u) {\n"
    "            guide.albedo[0] = qr.surface.r;\n"
    "            guide.albedo[1] = qr.surface.g;\n"
    "            guide.albedo[2] = qr.surface.b;\n"
    "            guide.roughness = qr.surface.roughness;\n"
    "            guide.metallic = qr.surface.metallic;\n"
    "            guide.pad[0] = as_type<uint>(qr.surface.occlusion);\n"
    "            output[index] = guide;\n"
    "        }\n"
    "    }\n"
    "#endif";
constexpr std::string_view kBlockNormalStep =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 40: the decals' volume gradient bends the shading normal after the material's (decal module only)\n"
    "    if (kDecals != 0u) N = applyDecalNormal(decalShade, N0, N, (kDecals & DECALS_DEBUG_NORMAL_LERP) != 0u);\n"
    "#endif";
constexpr std::string_view kBlockEmission =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 40: the decals' emission joins the colour, never the DI emission (decal module only)\n"
    "    if (kDecals != 0u) out.color = applyDecalEmission(decalShade, out.color);\n"
    "    if ((kDecals & DECALS_DEBUG_EMISSION_GUIDE) != 0u) out.emission = applyDecalEmission(decalShade, out.emission); // test only: E2's control\n"
    "#endif";

// (a): the problems of a material_shading.h text; empty = fine.
std::vector<std::string> shadingProblems(const std::string& text) {
    std::vector<std::string> found;
    const DecalBlocks scan = scanDecalBlocks(text);
    if (!scan.balanced) found.push_back("a block has no #endif");
    if (scan.blocks.size() != kShadingDecalBlocks) found.push_back("block count");
    const std::array<std::string_view, 3> required = {kBlockInclude, kBlockHookInclude, kBlockHookCall};
    for (const std::string_view block : required)
        if (!hasBlock(scan, block)) found.push_back(cat({"missing block: ", block.substr(0, 60)}));
    if (outsideNames(scan, {"kDecals", "applyDecalParameters", "decal_apply.h", "decal_hook.h"})) found.push_back("a decal name outside the blocks");
    return found;
}

bool assignsSurfaceInput(const std::string& line) {
    for (const char* member : {"surface.pixel", "surface.instanceSlot", "surface.geometricNormal"}) {
        const size_t at = line.find(member);
        if (at == std::string::npos) continue;
        const std::string rest = trimLeft(line.substr(at + std::string(member).size()));
        if (startsWith(rest, "=") && !startsWith(rest, "==")) return true;
    }
    return false;
}

// (b): the problems of a visibility_resolve.metal text.
std::vector<std::string> resolveProblems(const std::string& text) {
    std::vector<std::string> found;
    const DecalBlocks scan = scanDecalBlocks(text);
    if (!scan.balanced) found.push_back("a block has no #endif");
    if (scan.blocks.size() != kResolveDecalBlocks) found.push_back("block count");
    if (scan.blocks.size() >= 2 && (std::string_view(scan.blocks[0]) != kBlockSite || std::string_view(scan.blocks[1]) != kBlockSite))
        found.push_back("the sites differ from item 4");
    if (outsideNames(scan, {"kDecals"})) found.push_back("kDecals outside the blocks");
    for (const std::string& line : outsideCode(scan))
        if (assignsSurfaceInput(line)) found.push_back("a decal input assigned outside the blocks");
    return found;
}

// (c): the problems of a decal_hook.h text: it copies, it does not compute.
std::vector<std::string> hookProblems(const std::string& text) {
    std::vector<std::string> found;
    const std::string code = stripNonCode(text);
    for (const char op : {'+', '-', '*', '/'})
        if (code.find(op) != std::string::npos) found.push_back(std::string("operator ") + op);
    for (const char* word : {"mix", "clamp", "saturate", "fma", "select"})
        if (wordCount(code, word) != 0) found.push_back(word);
    if (countOf(code, "decalMaskAt(") != 1) found.push_back("decalMaskAt count");
    if (countOf(code, "decalApply(") != 1 || countOf(code, "decalApplyConstant(") != 0) found.push_back("decalApply count");
    return found;
}

// (d): the code lines of the decal module.
constexpr std::array<std::string_view, 22> kModuleCode = {"#pragma clang diagnostic ignored \"-Wmodules-import-nested-redundant\"",
                                                          "#define PHOSPHOR_DECAL_MODULE 1",
                                                          "#include <metal_stdlib>",
                                                          "namespace phx_decal {",
                                                          "#include \"forward.metal\"",
                                                          "#include \"renderer/transparent_candidates.h\"",
                                                          "#define SFV_VC 0",
                                                          "#define SFV_OUT SurfaceVertexOutTskip",
                                                          "#define SFV_NAME(x) x",
                                                          "#include \"forward_overflow_skip.inc\"",
                                                          "#undef SFV_VC",
                                                          "#undef SFV_OUT",
                                                          "#undef SFV_NAME",
                                                          "#define SFV_VC 1",
                                                          "#define SFV_OUT SurfaceVertexOutVCTskip",
                                                          "#define SFV_NAME(x) x##_vc",
                                                          "#include \"forward_overflow_skip.inc\"",
                                                          "#undef SFV_VC",
                                                          "#undef SFV_OUT",
                                                          "#undef SFV_NAME",
                                                          "#include \"visibility_resolve.metal\"",
                                                          "}"};

bool isModuleCode(const std::vector<std::string>& lines) {
    return lines.size() == kModuleCode.size() &&
           std::equal(lines.begin(), lines.end(), kModuleCode.begin(), [](const std::string& line, std::string_view expected) { return std::string_view(line) == expected; });
}

// (e): item 7's line is in the body of runsShadeSurface, and only there.
constexpr std::string_view kSpecularLine = "if (f.rfind(\"phx_decal::\", 0) == 0) f = f.substr(11);";

bool specularLineInside(const std::string& text) {
    const size_t signature = text.find("static bool runsShadeSurface(");
    if (signature == std::string::npos) return false;
    const size_t open = text.find('{', text.find(')', signature));
    if (open == std::string::npos) return false;
    int depth = 0;
    size_t close = std::string::npos;
    for (size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        if (text[i] == '}' && --depth == 0) {
            close = i;
            break;
        }
    }
    if (close == std::string::npos) return false;
    const size_t line = text.find(kSpecularLine);
    return line != std::string::npos && line > open && line < close && countOf(text, kSpecularLine) == 1;
}

} // namespace

TEST_CASE("F16 38b1: material_shading.h has exactly the three decal blocks and no decal statement outside them") {
    const std::vector<std::string> problems = shadingProblems(readSource("shaders/material_shading.h"));
    CHECK(problems.empty());
    for (const std::string& p : problems) MESSAGE(p);
}

TEST_CASE("F16 38b1: visibility_resolve.metal has exactly the two decal site blocks and no decal input outside them") {
    const std::vector<std::string> problems = resolveProblems(readSource("shaders/visibility_resolve.metal"));
    CHECK(problems.empty());
    for (const std::string& p : problems) MESSAGE(p);
}

TEST_CASE("F16 38b1: decal_hook.h copies values and calls the shared maths once") {
    const std::vector<std::string> problems = hookProblems(readSource("shaders/decal_hook.h"));
    CHECK(problems.empty());
    for (const std::string& p : problems) MESSAGE(p);
}

TEST_CASE("F16 38b1: the decal module has exactly the twenty-two code lines (38c: forward.metal and the skip stage before the resolve)") {
    CHECK(isModuleCode(codeLines(readSource("shaders/material_passes_decals.metal"))));
}

TEST_CASE("F16 38b1: the pipeline cache gives the decal-module kernels SPECULAR_MS (item 7's line sits in runsShadeSurface)") {
    CHECK(specularLineInside(readSource("src/platform/metal/pipeline_cache.cpp")));
}

TEST_CASE("F16 38b1: no build file or tool defines PHOSPHOR_DECAL_MODULE (the define lives in the module file only)") {
    for (const char* file : {"cmake/App.cmake", "CMakeLists.txt", "src/platform/metal/shader_reloader.cpp", "tools/archive_check.sh"}) {
        CAPTURE(file);
        CHECK(readSource(file).find("PHOSPHOR_DECAL_MODULE") == std::string::npos);
    }
}

TEST_CASE("F16 38b1: the scanners flag their canaries") {
    // (a): a block without its #endif; a kDecals line outside every block.
    const std::string good = cat({"x\n", kBlockInclude, "\nv\n", kBlockShadingKey, "\ny\n", kBlockHookInclude, "\nz\n", kBlockHookCall, "\nw\n", kBlockNormalStep, "\nq\n",
                                  kBlockEmission, "\nr\n"});
    CHECK(shadingProblems(good).empty());
    const std::string unterminated = cat({"x\n#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: the decal module only (shaders/material_passes_decals.metal)\n",
                                          "#include \"renderer/decal_apply.h\"\ny\n", kBlockHookInclude, "\nz\n", kBlockHookCall, "\n"});
    CHECK_FALSE(shadingProblems(unterminated).empty());
    CHECK_FALSE(shadingProblems(cat({good, "if (kDecals != 0u) x();\n"})).empty());
    const std::string oneBlockMissing = cat({"x\n", kBlockInclude, "\n", kBlockHookInclude, "\n"});
    CHECK_FALSE(shadingProblems(oneBlockMissing).empty());
    CHECK_FALSE(shadingProblems(cat({good, "#include \"decal_hook.h\"\n"})).empty());
    // (b): the two sites; a decal input assigned outside the blocks.
    const std::string sites = cat({"a\n", kBlockSite, "\nb\n", kBlockSite, "\nc\n", kBlockGuideRevision, "\nd\n", kBlockQuadControl, "\ne\n"});
    CHECK(resolveProblems(sites).empty());
    CHECK_FALSE(resolveProblems(cat({sites, "    surface.pixel = pixel;\n"})).empty());
    const std::string oneSite = cat({"a\n", kBlockSite, "\nb\n"});
    CHECK_FALSE(resolveProblems(oneSite).empty());
    CHECK(resolveProblems(cat({sites, "    if (surface.pixel == pixel) {}\n"})).empty()); // a comparison is not an assignment
    // (c): arithmetic in the hook.
    CHECK(hookProblems("void f() { decalMaskAt(a); decalApply(b); }").empty());
    CHECK_FALSE(hookProblems("void f() { decalMaskAt(a); decalApply(b); int c = a + b; }").empty());
    CHECK_FALSE(hookProblems("void f() { decalMaskAt(a); decalApply(b); x = mix(a, b, c); }").empty());
    CHECK_FALSE(hookProblems("void f() { decalMaskAt(a); }").empty());
    CHECK(hookProblems("void f() { decalMaskAt(a); decalApply(b); } // a + b / c").empty()); // a comment is not code
    CHECK_FALSE(hookProblems("void f() { decalMaskAt(a); decalApplyConstant(b); }").empty()); // F16 ticket 39: the hook calls the textured loop
    // (e): the specular line outside runsShadeSurface.
    const std::string inside = cat({"static bool runsShadeSurface(const D& d) {\n    for (;;) {\n        ", kSpecularLine, "\n    }\n    return false;\n}\n"});
    CHECK(specularLineInside(inside));
    const std::string outside = cat({"static bool runsShadeSurface(const D& d) {\n    return false;\n}\n", kSpecularLine, "\n"});
    CHECK_FALSE(specularLineInside(outside));
    CHECK_FALSE(specularLineInside("static bool other() {\n}\n"));
    // (d): a code line added to the module is a difference.
    std::vector<std::string> extra;
    extra.reserve(kModuleCode.size() + 1);
    for (const std::string_view line : kModuleCode) extra.emplace_back(line);
    CHECK(isModuleCode(extra));
    extra.insert(extra.begin() + 1, "#define OTHER 1");
    CHECK_FALSE(isModuleCode(extra));
    const std::vector<std::string> lines = codeLines("// comment\n#define PHOSPHOR_DECAL_MODULE 1 // note\n\n/* block */ namespace phx_decal {\n}\n");
    CHECK(lines == std::vector<std::string>({"#define PHOSPHOR_DECAL_MODULE 1", "namespace phx_decal {", "}"}));
}
