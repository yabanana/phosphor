// F16 ticket 14b: the COLOR_0 and texture-transform variants of the lit Transparency pipelines.  V1-V4 the portable pieces (the
// pipeline union of the lit pair, the descriptors per marker, the identity of unions without a marker, the vertex-colour twins of the
// two transparent pairs), P1-P6 the source scans of the _vc module (shaders/transparency_lit_vc.metal) against the stages and the
// fragment it copies, and of the host lines.  Every expected value is typed from the ticket or the brief (.scratch/f16/briefs/14b.md);
// none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_layout.h"
#include "renderer/transparency_pass_rules.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_lit.cpp) -------------------------------------------------------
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

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// --- 14b helpers -----------------------------------------------------------------------------------------------------------------
// The whitespace-free text of a function from `head` (whose first `{` after it opens the body) to the closing brace; empty when absent
// or not exactly once.
std::string functionText(const std::string& code, const std::string& head) {
    if (countOf(code, head) != 1) return {};
    const size_t at   = code.find(head);
    const size_t open = code.find('{', at + head.size());
    if (open == std::string::npos) return {};
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(at, close - at + 1);
}

using Edits = std::vector<std::pair<std::string, std::string>>;

// `base` with every (from, to) applied once, in order; empty when a `from` does not occur exactly once at its turn.
std::string edited(std::string base, const Edits& edits) {
    for (const auto& [from, to] : edits) {
        if (countOf(base, from) != 1) return {};
        base = replaceOnce(base, from, to);
    }
    return base;
}

// The twin equals its base function with exactly the stated edits (both whitespace-free, comments and strings stripped).
bool twinOk(const std::string& twinCode, const std::string& twinHead, const std::string& baseCode, const std::string& baseHead,
            const Edits& edits) {
    const std::string base = functionText(baseCode, baseHead);
    const std::string twin = functionText(twinCode, twinHead);
    const std::string expected = edited(base, edits);
    return !base.empty() && !expected.empty() && twin == expected;
}

Edits meshEdits() {
    return {{"[[mesh]]voidtransparency_mesh(TransparencyMeshout,", "[[mesh]]voidtransparency_mesh_vc(TransparencyMeshVCout,"},
            {"TransparencyVertexOuto;", "TransparencyVertexOutVCo;"},
            {"out.set_vertex(tid,o);", "o.color=frame.vertexColors[meshletVertices[m.vertexOffset+tid]];out.set_vertex(tid,o);"}};
}

Edits vertexEdits() {
    return {{"vertexTransparencyVertexOuttransparency_vs(", "vertexTransparencyVertexOutVCtransparency_vs_vc("},
            {"TransparencyVertexOutout;", "TransparencyVertexOutVCout;"},
            {"out.volumeScale=min(length(model[0].xyz),min(length(model[1].xyz),length(model[2].xyz)));",
             "out.volumeScale=min(length(model[0].xyz),min(length(model[1].xyz),length(model[2].xyz)));out.color=frame.vertexColors[vertexId];"}};
}

Edits fragmentEdits() {
    return {{"fragmentOitOuttransparency_lit_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)){",
             "fragmentOitOuttransparency_lit_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)){"},
            {"constSurfaceInputsurface{", "SurfaceInputsurface{"},
            {"ShadingResultvalue=", "surface.vertexColor=in.color;ShadingResultvalue="},
            // F16.43 decision C: the legacy coverage takes the vertex colour's alpha, as visibility_alpha_vc_fs tests it.
            {"value.alpha=transparencyCoverage(footprint,value.alpha);", "value.alpha=transparencyCoverage(footprint,value.alpha,in.color.a);"}};
}

// P1: the _vc stage interface is 14a's stage-in plus the colour (last); the payload and the two matrix loaders are 09b's.
bool interfaceOk(const std::string& vc, const std::string& shading, const std::string& draw) {
    const std::string stageIn = bodyAfter(shading, "structTransparencyVertexOut{");
    const std::string payload = bodyAfter(draw, "structMeshletPayload{");
    const std::string loaders = functionText(draw, "staticfloat4x4loadMatrix(constdevicefloat*m)") +
                                functionText(draw, "staticfloat4x4loadMatrix(constantfloat*m)");
    return !stageIn.empty() && bodyAfter(vc, "structTransparencyVertexOutVC{") == stageIn + "float4color;" && !payload.empty() &&
           bodyAfter(vc, "structMeshletPayload{") == payload &&
           countOf(vc, "usingTransparencyMeshVC=metal::mesh<TransparencyVertexOutVC,void,MESHLET_MESH_GROUP,MESHLET_MESH_GROUP,"
                       "topology::triangle>;") == 1 &&
           !loaders.empty() &&
           functionText(vc, "staticfloat4x4loadMatrix(constdevicefloat*m)") + functionText(vc, "staticfloat4x4loadMatrix(constantfloat*m)") ==
               loaders;
}

// P5: preprocessor lines and counted tokens of the module.
bool moduleScanOk(const std::string& rawModule) {
    const std::vector<std::string> expected = {"#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1", // F16 ticket 26
                                               "#pragma clang diagnostic push", "#pragma clang diagnostic ignored \"-Wunused-function\"",
                                               "#include \"material_shading.h\"", "#pragma clang diagnostic pop",
                                               "#include \"transparency_shading.h\"", "#include \"renderer/transparent_candidates.h\""};
    if (directiveLines(rawModule, false) != expected) return false;
    const std::string stripped = stripNonCode(rawModule);
    if (countIdent(stripped, "fragment") != 1 || countIdent(stripped, "vertex") != 1 || countIdent(stripped, "kernel") != 0) return false;
    if (countOf(stripped, "[[object]]") != 0 || countOf(stripped, "[[mesh]]") != 1) return false;
    if (countIdent(stripped, "for") != 1 || countIdent(stripped, "while") != 0 || countIdent(stripped, "do") != 0) return false;
    if (countOf(stripped, "discard_fragment()") != 3 || countOf(stripped, "oitInsert(") != 1) return false;
    if (countIdent(stripped, "constant") != 4 || countOf(noWs(stripped), "constantuintOIT_SKEW_MAX=100000u;") != 1) return false;
    const std::vector<const char*> banned{"MATERIAL_FLAG_BLEND", "TRANSPARENCY_BLEND", "PHOSPHOR_ANISO_TABLE_DATA", "PHOSPHOR_EXACT_MODULE",
                                          "PHOSPHOR_DECAL_MODULE", "raster_order_group", "threadgroup_barrier"};
    for (const char* token : banned)
        if (rawModule.find(token) != std::string::npos) return false;
    return true;
}

// P6: the host hands the pipeline union to the lit pair AND to 22's gate: prewarmLit and litReadyFor key their pair with requestLit's
// mask (a different mask lets the gate open on a pair the frame does not draw, or never open), the lane passes the same union at its
// four sites; the cache's _vc rule reaches transparency_lit_fs_vc.
bool hostOk(const std::string& litCode, const std::string& lane, const std::string& rawCache) {
    const std::string request = bodyAfter(litCode, "voidTransparencyPasses::requestLit(boolloading,u32featureUnion){");
    const std::string prewarm = bodyAfter(litCode, "voidTransparencyPasses::prewarmLit(u32featureUnion,u32listBits){");
    const std::string ready   = bodyAfter(litCode, "boolTransparencyPasses::litReadyFor(u32featureUnion,u32listBits)const{");
    if (countOf(request, "litMask_=transparencyLitMask(featureUnion);") != 1 ||
        countOf(prewarm, "constu32mask=transparencyLitMask(featureUnion);") != 1 ||
        countOf(ready, "constu32mask=transparencyLitMask(featureUnion);") != 1 || countOf(litCode, "MATERIAL_FEATURES_ALL") != 0)
        return false;
    if (countOf(lane, "store_->featureUnion()") != 0 || countOf(lane, "transparency_->requestLit(true,store_->pipelineFeatureUnion());") != 1 ||
        countOf(lane, "transparency_->requestLit(false,store_->pipelineFeatureUnion());") != 1 ||
        countOf(lane, "transparency_->prewarmLit(targetUnion,transparentGateBits(list));") != 1 || // F16 R7 residual: the target union (held deltas)
        countOf(lane, "constu32targetUnion=transparentTargetUnion(list,store_->pipelineFeatureUnion());") != 1 || // R7 residual review 1
        // F16.46 (WP UNION) review round 3 (LIT): the pass term reads passGateReady (final, failed or usable; the frame keeps passReady).
        countOf(lane, "constu32featureUnion=transparentTargetUnion(facts,store_->pipelineFeatureUnion());r.pass=transparency_->passGateReady();"
                      "r.lit=transparency_->litReadyFor(featureUnion,bits);") != 1)
        return false;
    return countOf(rawCache, "if (f.size() > 3 && f.compare(f.size() - 3, 3, \"_vc\") == 0) f.resize(f.size() - 3);") == 1 &&
           countOf(rawCache, "\"transparency_lit_fs\"") == 1;
}

pipe::FunctionConstant uintConstant(u16 index, u32 value) { return pipe::FunctionConstant{index, pipe::ConstantType::UInt, value}; }

// 14a's lit mesh descriptor rebuilt by hand (brief 14a S/H1: label, stages, meshlet limits, output, imageblock, constant 28), then the
// F15 lobe specialisation: what a union without a marker must still give.
pipe::PipelineDesc litMesh14a(u32 lobes, u32 listBits) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Mesh;
    d.label     = "Transparency lit";
    d.functions = {"transparency_object", "transparency_mesh", "transparency_lit_fs"};
    d.mesh      = {MESHLET_OBJECT_GROUP, MESHLET_MESH_GROUP, MESHLET_PAYLOAD_BYTES, MESHLET_OBJECT_GROUP};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(28, pipe::ConstantType::UInt, listBits | 8u);
    return pipe::forward::withMaterialFeatures(d, lobes);
}

pipe::PipelineDesc litIndexed14a(u32 lobes, u32 listBits) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Render;
    d.label     = "Transparency lit indexed";
    d.functions = {"transparency_vs", "transparency_lit_fs", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.indirectCommandBuffers = true;
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(28, pipe::ConstantType::UInt, listBits | 8u);
    return pipe::forward::withMaterialFeatures(d, lobes);
}

pipe::PipelineDesc renderDesc(const char* a, const char* b, const char* c) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Render;
    d.functions = {a, b, c};
    return d;
}

} // namespace

// ===== V: the portable pieces =====================================================================================================

TEST_CASE("F16 14b V1: the lit pair's union keeps the lobe bits and the TEXTURE_TRANSFORM / VERTEX_COLOR markers, never DECALS") {
    CHECK(transparencyLitMask(0u) == 0u);
    CHECK(transparencyLitMask(3u) == 3u);
    CHECK(transparencyLitMask(0x1FFu) == 0x1FFu);
    CHECK(transparencyLitMask(0x80000000u) == 0x80000000u);
    CHECK(transparencyLitMask(0x40000000u) == 0x40000000u);
    CHECK(transparencyLitMask(0x20000000u) == 0u);
    CHECK(transparencyLitMask(0x60000002u) == 0x40000002u);
    CHECK(transparencyLitMask(0xFFFFFFFFu) == 0xC00001FFu);
    // The typed bit values are the markers of gpu_types.h (02 / F15): the test stops if they move.
    REQUIRE(FEATURE_UNION_TEXTURE_TRANSFORM == 0x80000000u);
    REQUIRE(FEATURE_UNION_VERTEX_COLOR == 0x40000000u);
    REQUIRE(FEATURE_UNION_DECALS == 0x20000000u);
    REQUIRE(MATERIAL_FEATURES_ALL == 0x1FFu);
}

TEST_CASE("F16 14b V2: the lit descriptors take TEXTURE_TRANSFORM (26) and VERTEX_COLOR (27, the _vc twins) from the markers") {
    const pipe::PipelineDesc tt = transparencyLitMeshDesc(0x80000000u);
    CHECK(tt.functions[0] == "transparency_object");
    CHECK(tt.functions[1] == "transparency_mesh");
    CHECK(tt.functions[2] == "transparency_lit_fs");
    REQUIRE(tt.constantCount == 2u);
    CHECK(tt.constants[0] == uintConstant(28, 9));
    CHECK(tt.constants[1] == uintConstant(26, 1));

    const pipe::PipelineDesc vc = transparencyLitMeshDesc(0x40000000u);
    CHECK(vc.kind == pipe::PipelineKind::Mesh);
    CHECK(vc.label == "Transparency lit");
    CHECK(vc.functions[0] == "transparency_object");
    CHECK(vc.functions[1] == "transparency_mesh_vc");
    CHECK(vc.functions[2] == "transparency_lit_fs_vc");
    CHECK(vc.mesh == pipe::MeshPipelineLimits{32, 128, 384, 32});
    CHECK(vc.imageblockSampleLength == 56u);
    CHECK_FALSE(vc.allowsFlexibleFallback(true));
    REQUIRE(vc.constantCount == 2u);
    CHECK(vc.constants[0] == uintConstant(28, 9));
    CHECK(vc.constants[1] == uintConstant(27, 1));

    const pipe::PipelineDesc all = transparencyLitMeshDesc(MATERIAL_FEATURE_CLEARCOAT | 0x80000000u | 0x40000000u, 3u);
    CHECK(all.functions[1] == "transparency_mesh_vc");
    CHECK(all.functions[2] == "transparency_lit_fs_vc");
    REQUIRE(all.constantCount == 4u);
    CHECK(all.constants[0] == uintConstant(28, 11));
    CHECK(all.constants[1] == uintConstant(22, 2));
    CHECK(all.constants[2] == uintConstant(26, 1));
    CHECK(all.constants[3] == uintConstant(27, 1));

    const pipe::PipelineDesc indexed = transparencyLitIndexedDesc(0x40000000u);
    CHECK(indexed.label == "Transparency lit indexed");
    CHECK(indexed.functions[0] == "transparency_vs_vc");
    CHECK(indexed.functions[1] == "transparency_lit_fs_vc");
    CHECK(indexed.functions[2].empty());
    CHECK(indexed.indirectCommandBuffers);
    REQUIRE(indexed.constantCount == 2u);
    CHECK(indexed.constants[0] == uintConstant(28, 9));
    CHECK(indexed.constants[1] == uintConstant(27, 1));

    const pipe::PipelineDesc indexedTt = transparencyLitIndexedDesc(MATERIAL_FEATURE_SPECULAR_IOR | 0x80000000u, 7u);
    CHECK(indexedTt.functions[0] == "transparency_vs");
    CHECK(indexedTt.functions[1] == "transparency_lit_fs");
    REQUIRE(indexedTt.constantCount == 3u);
    CHECK(indexedTt.constants[0] == uintConstant(28, 15));
    CHECK(indexedTt.constants[1] == uintConstant(22, 1));
    CHECK(indexedTt.constants[2] == uintConstant(26, 1));

    // The DECALS marker never reaches the lit pair (no transparent decal module, decision: no decals on blended surfaces): the
    // descriptor is the VERTEX_COLOR one, no throw, no phx_decal:: stage, no constant 29.
    const pipe::PipelineDesc decals = transparencyLitMeshDesc(0x20000000u | 0x40000000u);
    CHECK(pipe::pipelineKey(decals) == pipe::pipelineKey(vc));
    CHECK(decals.functions[1] == "transparency_mesh_vc");
    // Controls (code under test): each marker is part of the key.
    CHECK(pipe::pipelineKey(tt) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    CHECK(pipe::pipelineKey(vc) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    CHECK(pipe::pipelineKey(transparencyLitMeshDesc(0x80000000u | 0x40000000u)) != pipe::pipelineKey(vc));
    CHECK(pipe::pipelineKey(indexed) != pipe::pipelineKey(transparencyLitIndexedDesc(0u)));
}

TEST_CASE("F16 14b V3: a union without a marker gives 14a's descriptors byte for byte (identity of blended scenes without COLOR_0 / KHR_texture_transform)") {
    const std::vector<u32> lobeSets{0u, 1u, 3u, 0x1FFu};
    const std::vector<u32> bitSets{1u, 3u, 7u};
    for (const u32 lobes : lobeSets) {
        for (const u32 bits : bitSets) {
            CAPTURE(lobes);
            CAPTURE(bits);
            CHECK(pipe::canonicalString(transparencyLitMeshDesc(lobes, bits)) == pipe::canonicalString(litMesh14a(lobes, bits)));
            CHECK(pipe::canonicalString(transparencyLitIndexedDesc(lobes, bits)) == pipe::canonicalString(litIndexed14a(lobes, bits)));
        }
    }
    // Control (code under test): a marker breaks the equality.
    CHECK(pipe::canonicalString(transparencyLitMeshDesc(0x40000000u, 1u)) != pipe::canonicalString(litMesh14a(0u, 1u)));
    CHECK(pipe::canonicalString(transparencyLitIndexedDesc(0x80000000u, 1u)) != pipe::canonicalString(litIndexed14a(0u, 1u)));
}

TEST_CASE("F16 14b V4: withVertexColor renames both stages of the two transparent lit pairs and nothing else") {
    const pipe::PipelineDesc mesh = pipe::forward::withVertexColor(
        renderDesc("transparency_object", "transparency_mesh", "transparency_lit_fs"));
    CHECK(mesh.functions[0] == "transparency_object");
    CHECK(mesh.functions[1] == "transparency_mesh_vc");
    CHECK(mesh.functions[2] == "transparency_lit_fs_vc");
    REQUIRE(mesh.constantCount == 1u);
    CHECK(mesh.constants[0] == uintConstant(27, 1));
    const pipe::PipelineDesc indexed = pipe::forward::withVertexColor(renderDesc("transparency_vs", "transparency_lit_fs", ""));
    CHECK(indexed.functions[0] == "transparency_vs_vc");
    CHECK(indexed.functions[1] == "transparency_lit_fs_vc");
    CHECK(indexed.functions[2].empty());
    // Applied twice: the twins are not renamed again.
    const pipe::PipelineDesc twice = pipe::forward::withVertexColor(mesh);
    CHECK(twice.functions[1] == "transparency_mesh_vc");
    CHECK(twice.functions[2] == "transparency_lit_fs_vc");
    // Pairs without a twin keep their names (09b's unlit fragment, 12's burst stages, 09a's kernels), the constant is still set.
    const pipe::PipelineDesc unlit = pipe::forward::withVertexColor(renderDesc("transparency_object", "transparency_mesh", "transparency_unlit_fs"));
    CHECK(unlit.functions[1] == "transparency_mesh");
    CHECK(unlit.functions[2] == "transparency_unlit_fs");
    REQUIRE(unlit.constantCount == 1u);
    CHECK(pipe::forward::withVertexColor(renderDesc("transparency_vs", "transparency_unlit_fs", "")).functions[0] == "transparency_vs");
    CHECK(pipe::forward::withVertexColor(renderDesc("transparency_object", "transparency_mesh_burst", "transparency_burst_fs")).functions[1] ==
          "transparency_mesh_burst");
    CHECK(pipe::forward::withVertexColor(renderDesc("transparency_composite", "", "")).functions[0] == "transparency_composite");
    // Control: the existing F15 pairs are still renamed (the twins of the indexed and meshlet forward paths).
    const pipe::PipelineDesc surface = pipe::forward::withVertexColor(renderDesc("forward_surface_vs", "forward_surface_fs", ""));
    CHECK(surface.functions[0] == "forward_surface_vs_vc");
    CHECK(surface.functions[1] == "forward_surface_fs_vc");
    const pipe::PipelineDesc meshForward = pipe::forward::withVertexColor(renderDesc("meshlet_object", "meshlet_mesh", "forward_fs"));
    CHECK(meshForward.functions[1] == "meshlet_mesh_vc");
    CHECK(meshForward.functions[2] == "forward_fs_vc");
}

// ===== P: the source scans ========================================================================================================

TEST_CASE("F16 14b P1: the _vc stage interface, the payload and the matrix loaders") {
    const std::string vc      = codeOf("shaders/transparency_lit_vc.metal");
    const std::string shading = codeOf("shaders/transparency_shading.h");
    const std::string draw    = codeOf("shaders/transparency_draw.metal");
    REQUIRE_FALSE(vc.empty());
    CHECK(interfaceOk(vc, shading, draw));
    CHECK_FALSE(interfaceOk(damage(vc, "floatvolumeScale[[flat]];float4color;}", "float4color;floatvolumeScale[[flat]];}"), shading, draw));
    CHECK_FALSE(interfaceOk(damage(vc, "uintdecision[MESHLET_OBJECT_GROUP];", ""), shading, draw));
    CHECK_FALSE(interfaceOk(vc, damage(shading, "uintmirrored[[flat]];", "uintmirrored;"), draw));
}

TEST_CASE("F16 14b P2: transparency_mesh_vc is transparency_mesh plus the vertex colour") {
    const std::string vc   = codeOf("shaders/transparency_lit_vc.metal");
    const std::string draw = codeOf("shaders/transparency_draw.metal");
    REQUIRE_FALSE(vc.empty());
    CHECK(twinOk(vc, "[[mesh]]voidtransparency_mesh_vc(", draw, "[[mesh]]voidtransparency_mesh(", meshEdits()));
    // Canaries: the colour of the meshlet-local vertex instead of the global one; 09b's base edited without its twin.
    CHECK_FALSE(twinOk(damage(vc, "frame.vertexColors[meshletVertices[m.vertexOffset+tid]]", "frame.vertexColors[tid]"),
                       "[[mesh]]voidtransparency_mesh_vc(", draw, "[[mesh]]voidtransparency_mesh(", meshEdits()));
    CHECK_FALSE(twinOk(vc, "[[mesh]]voidtransparency_mesh_vc(", damage(draw, "o.uv=float2(v.u,v.v);", "o.uv=float2(v.v,v.u);"),
                       "[[mesh]]voidtransparency_mesh(", meshEdits()));
}

TEST_CASE("F16 14b P3: transparency_vs_vc is transparency_vs plus the vertex colour") {
    const std::string vc   = codeOf("shaders/transparency_lit_vc.metal");
    const std::string draw = codeOf("shaders/transparency_draw.metal");
    REQUIRE_FALSE(vc.empty());
    CHECK(twinOk(vc, "vertexTransparencyVertexOutVCtransparency_vs_vc(", draw, "vertexTransparencyVertexOuttransparency_vs(", vertexEdits()));
    CHECK_FALSE(twinOk(damage(vc, "out.color=frame.vertexColors[vertexId];", ""), "vertexTransparencyVertexOutVCtransparency_vs_vc(", draw,
                       "vertexTransparencyVertexOuttransparency_vs(", vertexEdits()));
    CHECK_FALSE(twinOk(damage(vc, "if(!candidateTransparent(materials[gi.materialIndex].flags,kTransparency))",
                              "if(candidateTransparent(materials[gi.materialIndex].flags,kTransparency))"),
                       "vertexTransparencyVertexOutVCtransparency_vs_vc(", draw, "vertexTransparencyVertexOuttransparency_vs(", vertexEdits()));
}

TEST_CASE("F16 14b P4: transparency_lit_fs_vc is transparency_lit_fs on the _vc stage-in, the colour handed to shadeSurface") {
    const std::string vc  = codeOf("shaders/transparency_lit_vc.metal");
    const std::string lit = codeOf("shaders/transparency_lit.metal");
    REQUIRE_FALSE(vc.empty());
    const char* const twinHead = "fragmentOitOuttransparency_lit_fs_vc(";
    const char* const baseHead = "fragmentOitOuttransparency_lit_fs(";
    CHECK(twinOk(vc, twinHead, lit, baseHead, fragmentEdits()));
    CHECK_FALSE(twinOk(damage(vc, ",p.sunAngularRadius);", ",0.0f);"), twinHead, lit, baseHead, fragmentEdits()));
    CHECK_FALSE(twinOk(vc, twinHead, damage(lit, "skew=skew*1.0001f+0.25f;", "skew=skew*1.0002f+0.25f;"), baseHead, fragmentEdits()));
}

TEST_CASE("F16 14b P5: the _vc module's preprocessor lines and counted tokens") {
    const std::string module = repoText("shaders/transparency_lit_vc.metal");
    REQUIRE_FALSE(module.empty());
    CHECK(moduleScanOk(module));
    REQUIRE(countOf(module, "    rows = oitInsert(rows, f);") == 1);
    CHECK_FALSE(moduleScanOk(replaceOnce(module, "    rows = oitInsert(rows, f);", "#ifdef VC_GUARD\n    rows = oitInsert(rows, f);\n#endif")));
    CHECK_FALSE(moduleScanOk(replaceOnce(module, "    rows = oitInsert(rows, f);", "    for (uint j = 0u; j < 2u; ++j) {}\n    rows = oitInsert(rows, f);")));
    CHECK_FALSE(moduleScanOk(module + "\nconstant float kVcTable[2] = {0.0f, 1.0f};\n"));
}

TEST_CASE("F16 14b P6: the host hands the pipeline union to the lit pair and to 22's gate; the cache's _vc rule reaches the lit fragment twin") {
    const std::string lit   = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    const std::string lane  = codeOf("src/app/engine_f16_oit.cpp");
    const std::string cache = repoText("src/platform/metal/pipeline_cache.cpp");
    REQUIRE(lit.find("voidTransparencyPasses::requestLit(") != std::string::npos);
    CHECK(hostOk(lit, lane, cache));
    CHECK_FALSE(hostOk(damage(lit, "litMask_=transparencyLitMask(featureUnion);", "litMask_=featureUnion&MATERIAL_FEATURES_ALL;"), lane, cache));
    // Canaries of 22's gate: the prewarm with 22's lobe mask (the gate would open on a markerless pair), the readiness unmasked.
    CHECK_FALSE(hostOk(damage(lit, "burstPrewarmBits_=listBits;}constu32mask=transparencyLitMask(featureUnion);",
                              "burstPrewarmBits_=listBits;}constu32mask=featureUnion&MATERIAL_FEATURES_ALL;"),
                       lane, cache));
    CHECK_FALSE(hostOk(damage(lit, "returnfalse;}constu32mask=transparencyLitMask(featureUnion);", "returnfalse;}constu32mask=featureUnion;"),
                       lane, cache));
    CHECK_FALSE(hostOk(lit, damage(lane, "transparency_->requestLit(false,store_->pipelineFeatureUnion());",
                                   "transparency_->requestLit(false,store_->featureUnion());"),
                       cache));
    CHECK_FALSE(hostOk(lit, damage(lane, "constu32featureUnion=transparentTargetUnion(facts,store_->pipelineFeatureUnion());",
                                   "constu32featureUnion=transparentTargetUnion(facts,store_->featureUnion());"),
                       cache));
    CHECK_FALSE(hostOk(lit, lane, damage(cache, "f.compare(f.size() - 3, 3, \"_vc\") == 0", "f.compare(f.size() - 3, 3, \"_xx\") == 0")));
}
