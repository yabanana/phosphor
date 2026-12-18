// F16 ticket 09b part A: the unlit mesh pipeline descriptor and its request (D1, D1b), the parameter word (D2), the draw accounting (D3),
// the graph reads of the transparent draw (D4), the request and presence rules through the real SceneStore (D5) and the source scans of
// shaders/transparency_draw.metal and src/renderer/oit_rows.h against the base functions they copy (D6).  Every expected value is typed
// from the ticket, decisions 01 / 02 / 12 or the brief (.scratch/f16/briefs/09b.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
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

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_overflow_skip.cpp) ----------------------------------------------------------------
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

// Words of every line joined by single spaces, lines joined by single spaces, empty lines dropped.
std::string normalise(const std::string& text) {
    std::istringstream lines(text);
    std::string line;
    std::string out;
    while (std::getline(lines, line)) {
        std::istringstream words(line);
        std::string word;
        std::string trimmedLine;
        while (words >> word) trimmedLine += (trimmedLine.empty() ? "" : " ") + word;
        if (trimmedLine.empty()) continue;
        out += (out.empty() ? "" : " ") + trimmedLine;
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

size_t countIdent(const std::string& code, const std::string& name) {
    const std::vector<std::string> ids = identifiers(code);
    return static_cast<size_t>(std::count(ids.begin(), ids.end(), name));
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

// The trimmed lines of `text` whose first non-blank character is '#', or that start with `using namespace` when `withUsing`.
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

// Body of `head` (a struct head ending in '{'), normalised and stripped; empty when absent.
std::string structBody(const std::string& stripped, const std::string& head) {
    const size_t at = stripped.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(stripped, open);
    if (close == std::string::npos) return {};
    return normalise(stripped.substr(open + 1, close - open - 1));
}

struct FnParts {
    std::string params, body;
};

// Parameter list and body of the function whose head (ending in '(') occurs in `stripped`; empty parts when absent.
FnParts functionParts(const std::string& stripped, const std::string& head) {
    const size_t at = stripped.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(stripped, open);
    if (close == std::string::npos) return {};
    const size_t brace = stripped.find('{', close);
    if (brace == std::string::npos) return {};
    const size_t end = matching(stripped, brace);
    if (end == std::string::npos) return {};
    return {normalise(stripped.substr(open + 1, close - open - 1)), normalise(stripped.substr(brace + 1, end - brace - 1))};
}

// Every definition (head through the closing brace of the body, normalised) whose head occurs in `stripped`, in order.
std::vector<std::string> definitions(const std::string& stripped, const std::string& head) {
    std::vector<std::string> found;
    for (size_t at = stripped.find(head); at != std::string::npos; at = stripped.find(head, at + head.size())) {
        const size_t open  = at + head.size() - 1;
        const size_t close = matching(stripped, open);
        if (close == std::string::npos) break;
        const size_t brace = stripped.find('{', close);
        if (brace == std::string::npos) break;
        const size_t end = matching(stripped, brace);
        if (end == std::string::npos) break;
        found.push_back(normalise(stripped.substr(at, end + 1 - at)));
    }
    return found;
}

// `text` with `from` replaced by `to` once; the empty string when `from` does not occur exactly once (the predicate then fails).
std::string replaceExactlyOnce(const std::string& text, const std::string& from, const std::string& to) {
    if (countOf(text, from) != 1) return {};
    return replaceOnce(text, from, to);
}

// --- the predicates of D6: each takes the texts; the canaries call the same predicate on a damaged copy ----------------------------
// (a) the whole-text pin: from `constant uint OIT_SKEW_MAX` to the end.
bool wholeTextOk(const std::string& module, const std::string& expected) {
    const std::string stripped = stripNonCode(module);
    const size_t at            = stripped.find("constant uint OIT_SKEW_MAX");
    if (at == std::string::npos) return false;
    return normalise(stripped.substr(at)) == normalise(stripNonCode(expected));
}

// (b) TransparencyVertexOut = VertexOut + volumeScale.
bool vertexOutOk(const std::string& module, const std::string& base) {
    const std::string m = structBody(stripNonCode(module), "struct TransparencyVertexOut {");
    const std::string b = structBody(stripNonCode(base), "struct VertexOut {");
    return !m.empty() && !b.empty() && m == b + " float volumeScale [[flat]];";
}

// (c) the payload.
bool payloadOk(const std::string& module, const std::string& base) {
    const std::string m = structBody(stripNonCode(module), "struct MeshletPayload {");
    const std::string b = structBody(stripNonCode(base), "struct MeshletPayload {");
    return !m.empty() && m == b;
}

// (d) the two loadMatrix definitions and hizMin.
bool helpersOk(const std::string& module, const std::string& base) {
    const std::string m = stripNonCode(module);
    const std::string b = stripNonCode(base);
    const std::vector<std::string> ml = definitions(m, "static float4x4 loadMatrix(");
    const std::vector<std::string> bl = definitions(b, "static float4x4 loadMatrix(");
    const std::vector<std::string> mh = definitions(m, "static float hizMin(");
    const std::vector<std::string> bh = definitions(b, "static float hizMin(");
    return ml.size() == 2 && ml == bl && mh.size() == 1 && mh == bh;
}

// (e) transparency_mesh = meshlet_mesh with three replacements.
bool meshOk(const std::string& module, const std::string& base) {
    const FnParts m = functionParts(stripNonCode(module), "void transparency_mesh(");
    FnParts b       = functionParts(stripNonCode(base), "void meshlet_mesh(");
    if (m.params.empty() || m.body.empty() || b.params.empty() || b.body.empty()) return false;
    b.params = replaceExactlyOnce(b.params, "MeshletMesh out,", "TransparencyMesh out,");
    b.body   = replaceExactlyOnce(b.body, "VertexOut o;", "TransparencyVertexOut o;");
    b.body   = replaceExactlyOnce(b.body, "o.position = loadMatrix(frame.viewProjection) * world;",
                                  "o.position = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);");
    b.body   = replaceExactlyOnce(b.body, "out.set_vertex(tid, o);",
                                  "o.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz))); "
                                  "out.set_vertex(tid, o);");
    return !b.params.empty() && !b.body.empty() && m.params == b.params && m.body == b.body;
}

// (g') the clip position of the transparent mesh stage is the product the visibility mesh stage writes its depth with.
std::string withoutSpaces(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text)
        if (c != ' ') out += c;
    return out;
}

bool positionOk(const std::string& module, const std::string& base) {
    const FnParts m = functionParts(stripNonCode(module), "void transparency_mesh(");
    const FnParts v = functionParts(stripNonCode(base), "visibility_mesh(");
    if (m.body.empty() || v.body.empty()) return false;
    const std::string product = "loadMatrix(frame.viewProjection)*model*float4(v.px,v.py,v.pz,";
    return withoutSpaces(m.body).find(product + "1.0)") != std::string::npos &&
           withoutSpaces(v.body).find(product + "1)") != std::string::npos;
}

// (f) transparency_vs = forward_vs with materials, the volume scale and the keep test.
bool vsOk(const std::string& module, const std::string& base) {
    const FnParts m = functionParts(stripNonCode(module), "vertex TransparencyVertexOut transparency_vs(");
    FnParts b       = functionParts(stripNonCode(base), "vertex PLN_OUT PLN_NAME(forward_vs)(");
    if (m.params.empty() || m.body.empty() || b.params.empty() || b.body.empty()) return false;
    b.params = replaceExactlyOnce(b.params, "const device GPUInstance* instances [[buffer(2)]],",
                                  "const device GPUInstance* instances [[buffer(2)]], const device GPUMaterial* materials [[buffer(3)]],");
    b.body   = replaceExactlyOnce(b.body, "PLN_OUT out;", "TransparencyVertexOut out;");
    b.body   = replaceExactlyOnce(b.body, "out.color = frame.vertexColors[vertexId]; ", "");
    // F16 battery triage 2026-12-03 (18.16.b3, OVF-1): the clip position is transparency_mesh's product (D6 g'), not viewProjection * world.
    b.body   = replaceExactlyOnce(b.body, "out.position = loadMatrix(frame.viewProjection) * world;",
                                  "out.position = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);");
    b.body   = replaceExactlyOnce(
        b.body, "return out;",
        "out.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz))); "
        "if (!candidateTransparent(materials[gi.materialIndex].flags, kTransparency)) out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); "
        "return out;");
    // F16 ticket 12: the admission word of TF_INDEXED_ADMITTED and the reject of a skipped transparent instance.
    b.params = replaceExactlyOnce(b.params, "const device GPUMaterial* materials [[buffer(3)]],",
                                  "const device GPUMaterial* materials [[buffer(3)]], const device uint* admitted [[buffer(8)]],");
    b.body   = replaceExactlyOnce(b.body, "out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); return out;",
                                  "out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); else if (admitted[visible[instanceId]] == 0u) "
                                  "out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); return out;");
    return !b.params.empty() && !b.body.empty() && m.params == b.params && m.body == b.body;
}

// (g) the emulated statements of the fragment, each once and in order.
bool fragmentStatementsOk(const std::string& module) {
    const std::string code = normalise(stripNonCode(module));
    const std::vector<std::string> statements = {
        "const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, in.uv, materials[in.materialIndex], textures);", // F16.43 C
        "const float2 uvDx = footprint.uvDx;",
        "const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);",
        "if ((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u && !front) discard_fragment();",
        "const float a = saturate(transparencyCoverage(footprint, m.baseColor[3] * float(baseTex.a)));", // F16.43 decision C
        "if (a == 0.0f) discard_fragment();",
        "for (uint i = 0u; i < n; ++i)",
        "if (skew < 0.0f) discard_fragment();",
        "float(half(1.0f - a))",
        "rows.r0 = OitRow{float(ib.c0.r)",
        "rows = oitInsert(rows, f);",
        "out.ib.z3 = rows.r3.z;"};
    size_t previous = 0;
    for (const std::string& s : statements) {
        if (countOf(code, s) != 1) return false;
        const size_t at = code.find(s);
        if (at < previous) return false;
        previous = at;
    }
    return true;
}

// (h) preprocessor lines, include order and the counted tokens of the module.
bool moduleScanOk(const std::string& module) {
    const std::vector<std::string> expected = {
        "#include <metal_stdlib>",
        "#include \"renderer/gpu_types.h\"",
        "#include \"renderer/meshlet_layout.h\"",
        "#include \"renderer/meshlet_cull_math.h\"",
        "#include \"renderer/oit_layout.h\"",
        "#include \"renderer/transparency_bindings.h\"",
        "#include \"renderer/transparent_candidates.h\"",
        "#include \"renderer/oit_rows.h\"",
        "#include \"pipeline/forward_variants.generated.metal.h\" // kTransparency (function constant 28)",
        "using namespace metal;",
        "using namespace phosphor;",
        "#include \"surface_geometry.h\"",
        "#include \"transparency_footprint.h\" // F16.43 decision C: the footprint and coverage of the opaque alpha test"};
    if (directiveLines(module, true) != expected) return false;
    const std::string stripped = stripNonCode(module);
    if (countOf(stripped, "[[object]]") != 1 || countOf(stripped, "[[mesh]]") != 1) return false;
    if (countIdent(stripped, "vertex") != 1 || countIdent(stripped, "fragment") != 1 || countIdent(stripped, "kernel") != 0) return false;
    if (countOf(stripped, "for (") != 3) return false;
    if (stripped.find("threadgroup_barrier") != std::string::npos || stripped.find("raster_order_group") != std::string::npos) return false;
    return module.find("MATERIAL_FLAG_BLEND") == std::string::npos && module.find("TRANSPARENCY_BLEND") == std::string::npos;
}

// The half conversions of the fragment: every colour channel goes through oitHalfRange (3 for the fragment row, 12 for the write-back),
// the four transmittances do not.
bool halfRangeOk(const std::string& module) {
    const std::string stripped = stripNonCode(module);
    if (countOf(stripped, "half(oitHalfRange(") != 15 || countOf(stripped, "half(premul") != 0) return false;
    if (countOf(stripped, "half(rows.r") != 4) return false;
    for (int k = 0; k < 4; ++k)
        if (countOf(stripped, "half(rows.r" + std::to_string(k) + ".t)") != 1) return false;
    return true;
}

// The row-maths header: no loop, no array, one comparison, the nine preprocessor lines, no blend token.
bool rowsHeaderOk(const std::string& header) {
    const std::vector<std::string> expected = {"#pragma once",
                                               "#include \"renderer/fp_strict.h\"",
                                               "#include \"renderer/gpu_types.h\"",
                                               "#ifdef __METAL_VERSION__",
                                               "#define PHOSPHOR_OIT_ROWS_FN static __attribute__((unused))",
                                               "#else",
                                               "#define PHOSPHOR_OIT_ROWS_FN [[nodiscard]] inline",
                                               "#endif",
                                               "#undef PHOSPHOR_OIT_ROWS_FN"};
    if (directiveLines(header, false) != expected) return false;
    const std::string stripped = stripNonCode(header);
    for (const char* word : {"for", "while", "do"})
        if (countIdent(stripped, word) != 0) return false;
    if (stripped.find('[') != std::string::npos) return false;
    if (countOf(stripped, "return z >= rowZ;") != 1) return false;
    return header.find("MATERIAL_FLAG_BLEND") == std::string::npos && header.find("TRANSPARENCY_BLEND") == std::string::npos;
}

// The module text of the brief's item 2, from `constant uint OIT_SKEW_MAX` to the end.
const char* const kExpectedFromSkew = R"msl(constant uint OIT_SKEW_MAX = 100000u; // --debug-oit-skew range of ticket 03 (the loop's hard bound)

struct MeshletPayload {
    uint slot[MESHLET_OBJECT_GROUP];
    uint meshlet[MESHLET_OBJECT_GROUP];
    uint decision[MESHLET_OBJECT_GROUP];
};

struct TransparencyVertexOut {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
};

using TransparencyMesh =
    metal::mesh<TransparencyVertexOut, void, MESHLET_MESH_GROUP, MESHLET_MESH_GROUP, topology::triangle>;

static float4x4 loadMatrix(const device float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

static float4x4 loadMatrix(constant float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

// Minimum of the pyramid texels of a footprint (at most HIZ_TEST_SPAN^2 reads).
static float hizMin(texture2d<float, access::read> hiz, HiZFootprint f) {
    float m = 1.0f;
    for (uint y = f.y0; y <= f.y1 && y < f.y0 + HIZ_TEST_SPAN; ++y) {
        for (uint x = f.x0; x <= f.x1 && x < f.x0 + HIZ_TEST_SPAN; ++x) m = min(m, hiz.read(uint2(x, y), f.level).x);
    }
    return m;
}

[[object]] void transparency_object(object_data MeshletPayload &payload [[payload]], mesh_grid_properties grid,
                                    constant GPUMeshletCullParams &p [[buffer(10)]],
                                    const device GPUMeshletDrawRange &range [[buffer(11)]],
                                    const device GPUMeshletCandidate *list [[buffer(12)]],
                                    const device GPUInstance *instances [[buffer(2)]],
                                    const device GPUMaterial *materials [[buffer(3)]],
                                    const device GPUMeshletBounds *bounds [[buffer(9)]],
                                    texture2d<float, access::read> hiz [[texture(0)]],
                                    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint idx   = group * MESHLET_OBJECT_GROUP + lane;
    const bool valid = idx < range.count;
    uint decision    = MESHLET_DECISION_DRAWN_A;
    GPUMeshletCandidate cand{0u, 0u};
    if (valid) {
        cand                             = list[range.first + idx];
        const device GPUInstance& in     = instances[cand.slot];
        const device GPUMeshletBounds& b = bounds[cand.meshlet];
        const GPUWorldSphere w           = meshletWorldSphere(in.modelMatrix, b);
        const uint cls                   = candidateCullClass(in.flags, materials[in.materialIndex].flags);
        if ((p.flags & MESHLET_CULL_FRUSTUM) != 0u && meshletFrustumCulled(p, w)) {
            decision = MESHLET_DECISION_FRUSTUM;
        } else if ((p.flags & MESHLET_CULL_CONE) != 0u && cls != 2u &&
                   meshletConeCulled(in.modelMatrix, b, p.cameraPosition)) {
            decision = MESHLET_DECISION_CONE;
        } else {
            const HiZFootprint cur = hizFootprint(p.viewProj, w, p);
            if ((p.flags & MESHLET_CULL_SIZE) != 0u && cur.usable != 0u && cur.area < p.minPixels * p.minPixels) {
                decision = MESHLET_DECISION_SIZE;
            } else if ((p.flags & MESHLET_CULL_OCCLUSION) != 0u && cur.usable != 0u &&
                       hizOccluded(cur.nearestDepth, hizMin(hiz, cur))) {
                decision = MESHLET_DECISION_OCCLUDED;
            }
        }
    }
    const bool emit = valid && decision == MESHLET_DECISION_DRAWN_A;
    const uint pos  = simd_prefix_exclusive_sum(emit ? 1u : 0u);
    if (emit) {
        payload.slot[pos]     = cand.slot;
        payload.meshlet[pos]  = cand.meshlet;
        payload.decision[pos] = decision;
    }
    const uint total = simd_sum(emit ? 1u : 0u);
    if (lane == 0u) grid.set_threadgroups_per_grid(uint3(total, 1u, 1u));
}

[[mesh]] void transparency_mesh(TransparencyMesh out, const object_data MeshletPayload& payload [[payload]],
                           uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
                           constant FrameConstants& frame [[buffer(0)]], const device GPUVertex* vertices [[buffer(1)]],
                           const device GPUInstance* instances [[buffer(2)]],
                           const device GPUMeshlet* meshlets [[buffer(6)]],
                           const device uint* meshletVertices [[buffer(7)]],
                           const device uchar* meshletTriangles [[buffer(8)]]) {
    const GPUMeshlet m           = meshlets[payload.meshlet[gid]];
    const device GPUInstance& gi = instances[payload.slot[gid]];
    if (tid == 0u) out.set_primitive_count(m.triangleCount);
    if (tid < m.vertexCount) {
        const device GPUVertex& v = vertices[meshletVertices[m.vertexOffset + tid]];
        const float4x4 model       = loadMatrix(gi.modelMatrix);
        const float3x3 normalMatrix = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
        const float4 world         = model * float4(v.px, v.py, v.pz, 1.0);
        TransparencyVertexOut o;
        o.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
        o.worldPos      = world.xyz;
        o.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
        o.tangent = float4(normalMatrix * float3(v.tx, v.ty, v.tz),
                           v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
        o.uv            = float2(v.u, v.v);
        o.materialIndex = gi.materialIndex;
        o.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
        o.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
        out.set_vertex(tid, o);
    }
    if (tid < m.triangleCount) {
        const uint base = m.triangleOffset + tid * 3u;
        out.set_index(tid * 3u + 0u, meshletTriangles[base + 0u]);
        out.set_index(tid * 3u + 1u, meshletTriangles[base + 1u]);
        out.set_index(tid * 3u + 2u, meshletTriangles[base + 2u]);
    }
}

vertex TransparencyVertexOut transparency_vs(uint vertexId                          [[vertex_id]],
                            uint instanceId                        [[instance_id]],
                            constant FrameConstants& frame         [[buffer(0)]],
                            const device GPUVertex* vertices       [[buffer(1)]],
                            const device GPUInstance* instances    [[buffer(2)]],
                            const device GPUMaterial* materials    [[buffer(3)]],
                            const device uint* admitted            [[buffer(8)]], // F16 ticket 12: TF_INDEXED_ADMITTED
                            const device uint* visible             [[buffer(6)]])
{
    // vertex_id includes the draw's base vertex and instance_id includes the
    // base instance: instance_id indexes the visible list, which names the slot.
    const device GPUVertex& v    = vertices[vertexId];
    const device GPUInstance& gi = instances[visible[instanceId]];

    const float4x4 model = loadMatrix(gi.modelMatrix);
    const float3x3 normalMatrix = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);

    const float4 world = model * float4(v.px, v.py, v.pz, 1.0);

    TransparencyVertexOut out;
    // F16 battery triage 2026-12-03 (OVF-1, 18.16.b3: 21 px differed by one half-float step between this path and the meshlet path
    // on gi-room-alpha1@gi): the clip position is the meshlet twin's expression, (viewProjection * model) * vertex, not
    // viewProjection * world; both round differently, so the rasteriser's interpolants differed.  worldPos stays model * vertex.
    out.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
    out.worldPos      = world.xyz;
    // Inverse-transpose direction, normalized after interpolation in the FS.
    out.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
    out.tangent =
        float4(normalMatrix * float3(v.tx, v.ty, v.tz), v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
    out.uv            = float2(v.u, v.v);
    out.materialIndex = gi.materialIndex;
    out.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
    out.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
    // Every vertex of an instance that is NOT transparent lands on one point outside the clip volume (x > w): its triangles
    // are rejected before rasterisation (the inverse of 13a's opaque skip).
    if (!candidateTransparent(materials[gi.materialIndex].flags, kTransparency))
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    // F16 ticket 12: so does every vertex of a transparent instance the counted cap skipped this frame (its admission word, by
    // scene-store slot, is 0), so the cap also holds when the transparent instances are drawn indexed.
    else if (admitted[visible[instanceId]] == 0u)
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    return out;
}

struct TransparencyTextureHandle {
    texture2d<float> tex;
};

struct OitOut {
    OitBlendingArray ib [[imageblock_data]];
};

constexpr sampler kTransparencySampler(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));

fragment OitOut transparency_unlit_fs(TransparencyVertexOut in [[stage_in]], bool frontFacing [[front_facing]],
                                      OitBlendingArray ib [[imageblock_data]],
                                      const device GPUMaterial* materials [[buffer(3)]],
                                      const device TransparencyTextureHandle* textures [[buffer(5)]],
                                      constant GPUTransparencyParams& p [[buffer(17)]]) {
    // Raster derivatives first, in uniform control flow: both samples below use them.  F16.43 decision C: the footprint and coverage
    // of this frame's opaque alpha test (shaders/transparency_footprint.h), before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, in.uv, materials[in.materialIndex], textures);
    const float2 uvDx = footprint.uvDx;
    const float2 uvDy = footprint.uvDy;
    // Facing (A2; ticket 19 verifies): the F5 mirrored rule decides the back face of a single-sided material.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    const device GPUMaterial& m = materials[in.materialIndex];
    if ((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u && !front) discard_fragment();
    const half4 baseTex =
        m.baseColorTex == INVALID_TEXTURE_INDEX
            ? half4(1.0h)
            : half4(textures[m.baseColorTex].tex.sample(kTransparencySampler, in.uv, gradient2d(uvDx, uvDy)));
    const float a = saturate(transparencyCoverage(footprint, m.baseColor[3] * float(baseTex.a))); // F16.43 decision C
    if (a == 0.0f) discard_fragment();
    const half4 emTex =
        m.emissiveTex == INVALID_TEXTURE_INDEX
            ? half4(1.0h)
            : half4(textures[m.emissiveTex].tex.sample(kTransparencySampler, in.uv, gradient2d(uvDx, uvDy)));
    const float3 colour = float3(m.emissive[0], m.emissive[1], m.emissive[2]) * float3(emTex.rgb);
    // --debug-oit-skew N (decision 02 answer 2): N dummy iterations before the imageblock access, on materials of even
    // index.
    float skew = in.position.x;
    if ((in.materialIndex & 1u) == 0u) {
        const uint n = min(p.skewIterations, OIT_SKEW_MAX);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (skew >= position.x >= 0): keeps the dummy loop alive
    // The fragment's row in the row format: colour and transmittance rounded to half, depth float.
    const float3 premul = a * colour;
    const OitRow f =
        OitRow{float(half(oitHalfRange(premul.r))), float(half(oitHalfRange(premul.g))), float(half(oitHalfRange(premul.b))),
               float(half(1.0f - a)), in.position.z};
    OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    rows = oitInsert(rows, f);
    OitOut out;
    out.ib.c0 = half4(half(oitHalfRange(rows.r0.r)), half(oitHalfRange(rows.r0.g)), half(oitHalfRange(rows.r0.b)), half(rows.r0.t));
    out.ib.c1 = half4(half(oitHalfRange(rows.r1.r)), half(oitHalfRange(rows.r1.g)), half(oitHalfRange(rows.r1.b)), half(rows.r1.t));
    out.ib.c2 = half4(half(oitHalfRange(rows.r2.r)), half(oitHalfRange(rows.r2.g)), half(oitHalfRange(rows.r2.b)), half(rows.r2.t));
    out.ib.c3 = half4(half(oitHalfRange(rows.r3.r)), half(oitHalfRange(rows.r3.g)), half(oitHalfRange(rows.r3.b)), half(rows.r3.t));
    out.ib.z0 = rows.r0.z;
    out.ib.z1 = rows.r1.z;
    out.ib.z2 = rows.r2.z;
    out.ib.z3 = rows.r3.z;
    return out;
}
)msl";

// --- D3 / D4 helpers -------------------------------------------------------------------------------------------------------------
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

// The stand-in frame of D4: scene update and candidates (compute), the opaque visibility raster pass that reads both buffers, Hi-Z
// final, a fog compute pass that creates the HDR, the Transparency passes with the given draw refs, and a post pass.
enum class DrawRefsMode { Full, None, NoHiz };

struct DrawGraph {
    rg::BufferRef data, lists;
    rg::TextureRef depth, hiz, hdr;
    TransparencyGraphRefs refs;
};

DrawGraph buildDrawGraph(rg::RenderGraph& g, const TransparencyPassState& state, DrawRefsMode mode) {
    DrawGraph s;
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
    g.addPass("Hi-Z final", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hiz = b.write(b.createTexture("Hi-Z history", {rg::Format::R32Float, 640, 360}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    if (mode == DrawRefsMode::Full || mode == DrawRefsMode::NoHiz) {
        draw.sceneData  = s.data;
        draw.frameLists = s.lists;
    }
    if (mode == DrawRefsMode::Full) draw.hiz = s.hiz;
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

} // namespace

// ===== D1: the unlit mesh pipeline descriptor =====================================================================================

TEST_CASE("F16 09b D1 (ticket 14a: lit replaces unlit): the transparent mesh pipeline descriptor") {
    const pipe::PipelineDesc d = transparencyLitMeshDesc(0u);
    CHECK(d.kind == pipe::PipelineKind::Mesh);
    CHECK(d.label == "Transparency lit");
    CHECK(d.functions[0] == "transparency_object");
    CHECK(d.functions[1] == "transparency_mesh");
    CHECK(d.functions[2] == "transparency_lit_fs");
    CHECK(d.mesh == pipe::MeshPipelineLimits{32, 128, 384, 32});
    CHECK(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.imageblockSampleLength == 56u);
    CHECK(d.constantCount == 1u);
    CHECK(d.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(d.allowsFlexibleFallback(true));
    CHECK_FALSE(d.indirectCommandBuffers); // F16 ticket 14a: TRANSPARENCY_UNLIT_PIPELINE is gone (the lit pair is requested per union and bits)
    // Control (code under test): without the explicit sample length the pipeline is another one and may fall back.
    pipe::PipelineDesc bare    = transparencyLitMeshDesc(0u);
    bare.imageblockSampleLength = 0;
    CHECK(pipe::pipelineKey(bare) != pipe::pipelineKey(d));
    CHECK(bare.allowsFlexibleFallback(true));
}

// ===== D3: the draw accounting ====================================================================================================

TEST_CASE("F16 09b D3: the draw is encoded on present frames only and a present frame without it counts one skipped draw") {
    StateUnderTest s;
    s.update(facts(true, 4, true, true));
    REQUIRE(s.present());
    for (int i = 0; i < 5; ++i) s.updateDraw(true);
    CHECK(s.drawEncoded());
    CHECK(s.skippedDraws() == 0u);
    TransparencyReport report;
    s.fill(report);
    CHECK(report.deferredDraws == 0u);
    for (int i = 0; i < 3; ++i) s.updateDraw(false);
    CHECK_FALSE(s.drawEncoded());
    CHECK(s.skippedDraws() == 3u);
    s.fill(report);
    CHECK(report.deferredDraws == 3u);
    s.updateDraw(true);
    CHECK(s.drawEncoded());
    CHECK(s.skippedDraws() == 3u);

    // Control (code under test): a state that is not present never counts a skipped draw and never encodes.
    StateUnderTest absent;
    absent.update(facts(true, 0, true, true));
    REQUIRE_FALSE(absent.present());
    for (int i = 0; i < 10; ++i) absent.updateDraw(false);
    CHECK(absent.skippedDraws() == 0u);
    CHECK_FALSE(absent.drawEncoded());
    absent.updateDraw(true);
    CHECK_FALSE(absent.drawEncoded());
}

// ===== D4: the graph reads of the draw ============================================================================================

TEST_CASE("F16 09b D4: the Transparency pass reads the scene data, the lists and the Hi-Z history") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    rg::RenderGraph g;
    const DrawGraph s = buildDrawGraph(g, state, DrawRefsMode::Full);
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int raster = passIndex(g, "Transparency");
    REQUIRE(raster >= 0);
    const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
    REQUIRE(t.reads.size() == 4);
    CHECK(t.reads[0].resource == s.depth.resource);
    CHECK(t.reads[0].version == s.depth.version);
    CHECK(t.reads[0].usage == rg::Usage::DepthRead);
    CHECK(t.reads[0].stages == rg::StageFragment);
    CHECK(t.reads[1].resource == s.data.resource);
    CHECK(t.reads[1].version == s.data.version);
    CHECK(t.reads[1].usage == rg::Usage::ShaderRead);
    CHECK(t.reads[1].stages == (rg::StageObject | rg::StageMesh | rg::StageFragment));
    CHECK(t.reads[2].resource == s.lists.resource);
    CHECK(t.reads[2].version == s.lists.version);
    CHECK(t.reads[2].usage == rg::Usage::IndirectArgs);
    CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh));
    CHECK(t.reads[3].resource == s.hiz.resource);
    CHECK(t.reads[3].version == s.hiz.version);
    CHECK(t.reads[3].usage == rg::Usage::ShaderRead);
    CHECK(t.reads[3].stages == rg::StageObject);
    CHECK(t.profileShaders == std::vector<std::string>{"transparency_clear_rows", "transparency_object", "transparency_mesh",
                                                       "transparency_lit_fs", "transparency_fullscreen_vs", "transparency_resolve_fs"});
    const u32 pRaster = c.position(static_cast<u32>(raster));
    CHECK(hasQueueBarrier(c, pRaster, rg::StageDispatch, rg::StageObject));

    SUBCASE("control: no draw refs keep 09a's single read and its three shader names") {
        rg::RenderGraph g2;
        const DrawGraph none = buildDrawGraph(g2, state, DrawRefsMode::None);
        const rg::CompiledGraph c2 = rg::compile(g2);
        REQUIRE(c2.ok);
        const int r2 = passIndex(g2, "Transparency");
        REQUIRE(r2 >= 0);
        const rg::PassNode& t2 = g2.passes()[static_cast<size_t>(r2)];
        REQUIRE(t2.reads.size() == 1);
        CHECK(t2.reads[0].resource == none.depth.resource);
        CHECK(t2.profileShaders ==
              std::vector<std::string>{"transparency_clear_rows", "transparency_fullscreen_vs", "transparency_resolve_fs"});
    }
    SUBCASE("control: an invalid Hi-Z ref declares no Hi-Z read") {
        rg::RenderGraph g3;
        const DrawGraph noHiz = buildDrawGraph(g3, state, DrawRefsMode::NoHiz);
        const rg::CompiledGraph c3 = rg::compile(g3);
        REQUIRE(c3.ok);
        const int r3 = passIndex(g3, "Transparency");
        REQUIRE(r3 >= 0);
        const rg::PassNode& t3 = g3.passes()[static_cast<size_t>(r3)];
        CHECK(t3.reads.size() == 3);
        bool readsHiz = false;
        for (const rg::Access& a : t3.reads)
            if (a.resource == noHiz.hiz.resource) readsHiz = true;
        CHECK_FALSE(readsHiz);
    }
}

// ===== D6: the source scans =======================================================================================================

TEST_CASE("F16 09b D6 a: the module equals the brief's text from OIT_SKEW_MAX on") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    REQUIRE_FALSE(text.empty());
    const std::string expected = kExpectedFromSkew;
    CHECK(wholeTextOk(text, expected));
    CHECK_FALSE(wholeTextOk(replaceOnce(text, "skew * 1.0001f", "skew * 1.0002f"), expected));
}

TEST_CASE("F16 09b D6 b-d: the vertex interface, the payload and the helpers equal their bases") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    const std::string base = repoText("shaders/meshlet.metal");
    REQUIRE_FALSE(text.empty());
    REQUIRE_FALSE(base.empty());
    CHECK(vertexOutOk(text, base));
    CHECK_FALSE(vertexOutOk(replaceOnce(text, "uint   mirrored [[flat]];", ""), base));
    CHECK(payloadOk(text, base));
    CHECK_FALSE(payloadOk(replaceOnce(text, "uint decision[MESHLET_OBJECT_GROUP];", "uint decision[1];"), base));
    CHECK(helpersOk(text, base));
    CHECK_FALSE(helpersOk(replaceOnce(text, "    return m;\n}", "    return 1.0f;\n}"), base));
}

TEST_CASE("F16 09b D6 e: transparency_mesh equals meshlet_mesh with the three stated replacements") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    const std::string base = repoText("shaders/meshlet.metal");
    REQUIRE_FALSE(text.empty());
    REQUIRE_FALSE(base.empty());
    CHECK(meshOk(text, base));
    CHECK_FALSE(meshOk(replaceOnce(text, "meshletTriangles[base + 1u]", "meshletTriangles[base + 2u]"), base));
}

TEST_CASE("F16 09b D6 g': transparency_mesh positions its vertices with the product the visibility pass wrote the depth with") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    const std::string base = repoText("shaders/meshlet.metal");
    REQUIRE_FALSE(text.empty());
    REQUIRE_FALSE(base.empty());
    CHECK(positionOk(text, base));
    CHECK_FALSE(positionOk(replaceOnce(text, "loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);",
                                       "loadMatrix(frame.viewProjection) * world;"),
                           base));
}

TEST_CASE("F16 09b D6 f: transparency_vs equals forward_vs with materials, the volume scale and the keep test") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    const std::string base = repoText("shaders/forward_plain.inc");
    REQUIRE_FALSE(text.empty());
    REQUIRE_FALSE(base.empty());
    CHECK(vsOk(text, base));
    CHECK_FALSE(vsOk(replaceOnce(text, "instances[visible[instanceId]]", "instances[instanceId]"), base));
}

TEST_CASE("F16 09b D6 g: the fragment's emulated statements, each once and in order") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    REQUIRE_FALSE(text.empty());
    CHECK(fragmentStatementsOk(text));
    const std::string loop  = "for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;";
    const std::string moved = replaceOnce(replaceOnce(text, loop, ""), "rows = oitInsert(rows, f);", "rows = oitInsert(rows, f); " + loop);
    CHECK_FALSE(fragmentStatementsOk(moved));
}

TEST_CASE("F16 09b D6 i: every colour channel the fragment converts to half is clamped to the half range") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    REQUIRE_FALSE(text.empty());
    CHECK(halfRangeOk(text));
    CHECK_FALSE(halfRangeOk(replaceOnce(text, "half(oitHalfRange(rows.r3.b))", "half(rows.r3.b)")));
    CHECK_FALSE(halfRangeOk(replaceOnce(text, "half(oitHalfRange(premul.r))", "half(premul.r)")));
}

TEST_CASE("F16 09b D6 h: preprocessor lines, token counts and the row-maths header") {
    const std::string text = repoText("shaders/transparency_draw.metal");
    REQUIRE_FALSE(text.empty());
    CHECK(moduleScanOk(text));
    CHECK_FALSE(moduleScanOk(
        replaceOnce(text, "rows = oitInsert(rows, f);", "#ifdef SKEW_GUARD\nrows = oitInsert(rows, f);\n#endif")));
    CHECK_FALSE(moduleScanOk(text + "\n// TRANSPARENCY_BLEND\n"));

    const std::string header = repoText("src/renderer/oit_rows.h");
    REQUIRE_FALSE(header.empty());
    CHECK(rowsHeaderOk(header));
    CHECK_FALSE(rowsHeaderOk(replaceOnce(header, "return z >= rowZ;", "return z > rowZ;")));
    CHECK_FALSE(rowsHeaderOk(replaceOnce(header, "out.r3 = oitMergeRows(out.r3, carry);",
                                         "#ifdef __METAL_VERSION__\nout.r3 = oitMergeRows(out.r3, carry);\n#endif")));
    CHECK_FALSE(rowsHeaderOk(header + "\n// TRANSPARENCY_BLEND\n"));
}

// ===== D2: the parameter word with the skew count =================================================================================

TEST_CASE("F16 09b D2: the parameter word carries the skew iteration count") {
    GPUTransparencyParams e{};
    e.width          = 1920;
    e.height         = 1080;
    e.regionWidth    = 1280;
    e.regionHeight   = 720;
    e.debugMode      = 1;
    e.rows           = 4;
    e.corrupt        = 0;
    e.sunIndex       = 0xFFFFFFFFu;
    e.skewIterations = 2000;
    TransparencyFrameParams f;
    f.width          = 1920;
    f.height         = 1080;
    f.regionWidth    = 1280;
    f.regionHeight   = 720;
    f.debugMode      = 1;
    f.corrupt        = 0;
    f.skewIterations = 2000;
    const GPUTransparencyParams p = transparencyParams(f);
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // Control (code under test): without the skew count the word differs from that expectation.
    f.skewIterations = 0;
    const GPUTransparencyParams plain = transparencyParams(f);
    CHECK(std::memcmp(&plain, &e, sizeof e) != 0);
}

// ===== D1b: the request list ======================================================================================================

TEST_CASE("F16 09b D1b (ticket 14a): the request list is 09a's three; the lit pair is requested per feature union and bits") {
    const std::vector<pipe::PipelineDesc> list = transparencyRequestList();
    REQUIRE(list.size() == 3);
    CHECK(pipe::pipelineKey(list[2]) == pipe::pipelineKey(transparencyCompositeDesc()));
    CHECK(pipe::pipelineKey(list[2]) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
}

// ===== D5: the rules through the real SceneStore ==================================================================================

namespace {

struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

bool passWantedFor(const SceneStore& store, bool visibility, bool transparency, u32 debugMeshlets, bool* listRunsOut = nullptr) {
    const TransparentListFacts list = transparentListFacts(visibility, transparency, store);
    TransparencyFrameFacts f;
    f.effective        = visibility && transparency;
    f.blendedInstances = store.blendedInstanceCount();
    f.listRuns         = transparentListRuns(list, debugMeshlets);
    f.pipelinesFinal   = true;
    if (listRunsOut) *listRunsOut = f.listRuns;
    return transparencyPassWanted(f);
}

} // namespace

TEST_CASE("F16 09b D5: no scene without an applied blended material runs the list, requests the kernels or wants the pass") {
    SUBCASE("every procedural bench, on every frame") {
        for (int i = 0; i < testBenchCount(); ++i) {
            const auto type = static_cast<TestBenchType>(i);
            CAPTURE(testBenchName(type));
            TestBenchParams params;
            params.instances = 1000;
            std::unique_ptr<TestBench> bench = createTestBench(type, params);
            REQUIRE(bench);
            ECS ecs;
            GpuScene scene;
            test::NullTextureManager textures;
            SceneStore store;
            bench->setup(ecs, scene, textures);
            store.sync(ecs, scene);
            ecs.endFrame();
            for (int frame = 0; frame < 4; ++frame) {
                if (frame > 0) {
                    bench->update(1.0f / 60.0f, ecs);
                    store.sync(ecs, scene);
                }
                CHECK_FALSE(transparentKernelsWanted(transparentListFacts(true, true, store)));
                for (const u32 d : {0u, 1u}) {
                    bool runs = true;
                    CHECK_FALSE(passWantedFor(store, true, true, d, &runs));
                    CHECK_FALSE(runs);
                }
                if (frame > 0) ecs.endFrame();
            }
            bench->teardown(ecs, scene);
        }
    }
    SUBCASE("the rigs without a blended primitive") {
        for (const char* scenario : {"oit-backdrop", "oit-planes-4/bg=1", "oit-quads/bg=1", "oit-occluded/bg=1"}) {
            CAPTURE(scenario);
            World w;
            TransparencyValidation bench(scenario);
            bench.setup(w.ecs, w.scene, w.textures);
            w.store.sync(w.ecs, w.scene);
            CHECK_FALSE(transparentKernelsWanted(transparentListFacts(true, true, w.store)));
            for (const u32 d : {0u, 1u}) {
                bool runs = true;
                CHECK_FALSE(passWantedFor(w.store, true, true, d, &runs));
                CHECK_FALSE(runs);
            }
        }
    }
    SUBCASE("oit-planes-4 with the blend gate closed holds its materials: kernels requested, nothing applied") {
        World w;
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.setBlendGate(false);
        w.store.sync(w.ecs, w.scene);
        CHECK(w.store.blendedInstanceCount() == 0u);
        CHECK(w.store.heldBlendMaterialCount() == 4u);
        CHECK(w.store.heldBlendInstanceCount() == 4u);
        CHECK(transparentKernelsWanted(transparentListFacts(true, true, w.store)));
        for (const u32 d : {0u, 1u}) {
            bool runs = true;
            CHECK_FALSE(passWantedFor(w.store, true, true, d, &runs));
            CHECK_FALSE(runs);
        }
    }
    SUBCASE("oit-planes-4 with transparency off or without the visibility path never runs the list") {
        World w;
        TransparencyValidation bench("oit-planes-4");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        REQUIRE(w.store.blendedInstanceCount() == 4u);
        for (const u32 d : {0u, 1u, 1000u}) {
            bool runs = true;
            CHECK_FALSE(passWantedFor(w.store, true, false, d, &runs));
            CHECK_FALSE(runs);
            runs = true;
            CHECK_FALSE(passWantedFor(w.store, false, true, d, &runs));
            CHECK_FALSE(runs);
        }
    }
}

// ===== 09b1 (part B): the unstaging, the host scans and the warning rule ==========================================================

// D5c: the unstaging through the real SceneStore (red on the staged rule).
TEST_CASE("F16 09b1 D5c: product frames of the blended rigs run the list and want the pass; since 13b they also skip on overflow frames") {
    for (const char* scenario : {"oit-planes-1", "oit-planes-4", "oit-quads", "oit-occluded"}) {
        CAPTURE(scenario);
        World w;
        TransparencyValidation bench(scenario);
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        REQUIRE(w.store.blendedInstanceCount() > 0u);
        const TransparentListFacts f = transparentListFacts(true, true, w.store);
        CHECK(transparentListRuns(f, 0));
        TransparencyFrameFacts pass;
        pass.effective        = true;
        pass.blendedInstances = w.store.blendedInstanceCount();
        pass.listRuns         = transparentListRuns(f, 0);
        pass.pipelinesFinal   = true;
        CHECK(transparencyPassWanted(pass));
        // Since ticket 13b the overflow skip runs on product and self-check frames alike.
        CHECK(overflowSkipRuns(transparentListRuns(f, 0), 0));
        CHECK(overflowSkipRuns(transparentListRuns(f, 1), 1));
        // Control: with --transparency off the facts still decide.
        const TransparentListFacts off = transparentListFacts(true, false, w.store);
        CHECK_FALSE(transparentListRuns(off, 0));
        CHECK_FALSE(transparentListRuns(off, 1));
    }
}

namespace {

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

const char* const DRAW_CALL = "if(drawEncoded())encodeTransparentDraws(enc);";

bool encodeRasterOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidTransparencyPasses::encodeRaster(rg::PassContext&ctx)const{");
    if (body.empty() || countOf(code, DRAW_CALL) != 1) return false;
    return inOrderOnce(body, {"dispatchThreadsPerTile(", DRAW_CALL, "setRenderPipelineState(pipelines_.render(handles_[1]))"});
}

std::vector<std::string> drawSequence() {
    return {"mesh_->bindTransparentDraw(rasterTable_);",
            "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);",
            "metal_state::setDepthStencil(enc,depthTest_);",
            "enc->setArgumentTable(rasterTable_,MTL::RenderStageObject|MTL::RenderStageMesh|MTL::RenderStageFragment);",
            "enc->drawMeshThreadgroups(args,",
            "enc->setFrontFacingWinding(MTL::WindingClockwise);"};
}

bool encodeDrawsOk(const std::string& code) {
    const std::string body =
        bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{");
    if (body.empty() || countOf(code, "setCullMode") != 0) return false;
    const std::vector<std::string> sequence = drawSequence();
    return eachOnce(code, sequence) && inOrderOnce(body, sequence);
}

bool prepareFrameOk(const std::string& code) {
    const std::string body = bodyAfter(
        code, "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){");
    return !body.empty() && inOrderOnce(body, {"update(facts);", "updateDraw(drawReady());",
                                               "if(transparencySkipWarning(wanted(),drawEncoded(),skipWarned_))"});
}

bool drawReadyOk(const std::string& code) {
    const std::string body = bodyAfter(code, "boolTransparencyPasses::drawReady()const{");
    return !body.empty() && body.find("mesh_->transparentDrawReady()") != std::string::npos;
}

const char* const SKIP_WARNING =
    "Transparent draw skipped: the Transparency pass or its draw is not ready; blended instances are not drawn";

bool warningTextOk(const std::string& raw) { return countOf(raw, SKIP_WARNING) == 1; }

bool meshReadyOk(const std::string& code) {
    const std::string body = bodyAfter(code, "boolMeshRenderer::transparentDrawReady()const{");
    return !body.empty() && body.find("ready()&&scene_.kernelsReady()") != std::string::npos;
}

std::vector<std::string> slotLines() {
    return {",MR_FRAME);",
            ",MR_VERTICES);",
            ",MR_INSTANCES);",
            ",MR_MATERIALS);",
            ",MR_TEXTURES);",
            ",MR_MESHLETS);",
            ",MR_MESHLET_VERTICES);",
            ",MR_MESHLET_TRIANGLES);",
            ",MR_BOUNDS);",
            ",MR_PARAMS);",
            "t.range->gpuAddress(),MR_RANGE);",
            "t.candidates->gpuAddress(),MR_LIST);",
            "hiz_->history()->gpuResourceID(),MR_TEX_HIZ);"};
}

bool bindOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidMeshRenderer::bindTransparentDraw(MTL4::ArgumentTable*table)const{");
    return !body.empty() && eachOnce(body, slotLines());
}

bool argsAddressOk(const std::string& code) {
    const std::string body = bodyAfter(code, "MTL::GPUAddressMeshRenderer::transparentArgsAddress()const{");
    return !body.empty() && body.find("returntransparentDrawReady()?") != std::string::npos;
}

bool laneOk(const std::string& code) {
    return eachOnce(code, {"returntransparentListRuns(facts,options_.debugMeshlets);", "params.skewIterations=options_.debugOitSkew;",
                           "transparency_->setDrawSource(mesh_.get());",
                           "transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw)"});
}

} // namespace

TEST_CASE("F16 09b1 D7 a: encodeRaster encodes the draw once, between the clear and the resolve") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::encodeRaster(") != std::string::npos);
    CHECK(encodeRasterOk(code));
    // Canary: the call moved after the resolve's pipeline state.
    const std::string moved = damage(damage(code, DRAW_CALL, ""), "enc->drawPrimitives(", std::string(DRAW_CALL) + "enc->drawPrimitives(");
    CHECK_FALSE(encodeRasterOk(moved));
    // Canary: the call twice.
    CHECK_FALSE(encodeRasterOk(damage(code, DRAW_CALL, std::string(DRAW_CALL) + DRAW_CALL)));
}

TEST_CASE("F16 09b1 D7 b: encodeTransparentDraws binds, sets the winding once, the depth state, the table and draws") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::encodeTransparentDraws(") != std::string::npos);
    CHECK(encodeDrawsOk(code));
    // Canary: the clockwise restore moved before the draw.
    const std::string restore = "enc->setFrontFacingWinding(MTL::WindingClockwise);";
    const std::string early   = damage(damage(code, restore, ""), "enc->drawMeshThreadgroups(args,", restore + "enc->drawMeshThreadgroups(args,");
    CHECK_FALSE(encodeDrawsOk(early));
    // Canary (the ticket's R10 control, on the CPU): a cull-mode call after the bind.
    const std::string bind = "mesh_->bindTransparentDraw(rasterTable_);";
    CHECK_FALSE(encodeDrawsOk(damage(code, bind, bind + "enc->setCullMode(MTL::CullModeNone);")));
    // Canary: the depth state call removed.
    CHECK_FALSE(encodeDrawsOk(damage(code, "metal_state::setDepthStencil(enc,depthTest_);", "")));
}

TEST_CASE("F16 09b1 D7 c: prepareFrame updates, then the draw accounting, then the warning; drawReady asks the mesh renderer") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::prepareFrame(") != std::string::npos);
    CHECK(prepareFrameOk(code));
    // Canary: updateDraw before update.
    const std::string early = damage(damage(code, "updateDraw(drawReady());", ""), "update(facts);", "updateDraw(drawReady());update(facts);");
    CHECK_FALSE(prepareFrameOk(early));
    REQUIRE(code.find("boolTransparencyPasses::drawReady()const{") != std::string::npos);
    CHECK(drawReadyOk(code));
    // Canary: the mesh renderer's operand removed.
    CHECK_FALSE(drawReadyOk(damage(code, "mesh_->transparentDrawReady()", "true")));
    // The warning text, once, on the raw file (the stripper empties strings).
    const std::string raw = repoText("src/platform/metal/transparency_passes.cpp");
    CHECK(warningTextOk(raw));
    CHECK_FALSE(warningTextOk(replaceOnce(raw, "Transparent draw skipped:", "Transparent draw skippd:")));
}

TEST_CASE("F16 09b1 D7 d: the MeshRenderer accessors") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    REQUIRE(code.find("boolMeshRenderer::transparentDrawReady()const{") != std::string::npos);
    CHECK(meshReadyOk(code));
    // Canary: encodeCandidates' own condition (the scene kernels) removed.
    CHECK_FALSE(meshReadyOk(damage(code, "ready()&&scene_.kernelsReady()", "ready()")));
    REQUIRE(code.find("voidMeshRenderer::bindTransparentDraw(") != std::string::npos);
    CHECK(bindOk(code));
    // Canary: one of the thirteen slot lines removed.
    CHECK_FALSE(bindOk(damage(code, "table->setAddress(bounds_->gpuAddress(),MR_BOUNDS);", "")));
    REQUIRE(code.find("MTL::GPUAddressMeshRenderer::transparentArgsAddress()const{") != std::string::npos);
    CHECK(argsAddressOk(code));
    CHECK_FALSE(argsAddressOk(damage(code, "returntransparentDrawReady()?", "return")));
}

TEST_CASE("F16 09b1 D7 e: the lane hands the draw source, the skew count and the draw refs over") {
    const std::string code = codeOf("src/app/engine_f16_oit.cpp");
    CHECK(laneOk(code));
    // Canary: the skew line removed.
    CHECK_FALSE(laneOk(damage(code, "params.skewIterations=options_.debugOitSkew;", "")));
}

// D8: the warning rule.
TEST_CASE("F16 09b1 D8: the skipped-draw warning fires once per episode") {
    const std::array<bool, 7> wanted      = {true, true, true, true, true, false, true};
    const std::array<bool, 7> encoded     = {false, false, false, true, false, false, false};
    const std::array<bool, 7> expectedWarn = {true, false, false, false, true, false, true};
    bool warned = false;
    for (size_t i = 0; i < wanted.size(); ++i) {
        CAPTURE(i);
        CHECK(transparencySkipWarning(wanted[i], encoded[i], warned) == expectedWarn[i]);
    }
    // Controls (code under test): a frame that skips nothing never warns from a fresh flag; an episode in progress stays quiet.
    bool fresh = false;
    CHECK_FALSE(transparencySkipWarning(false, false, fresh));
    CHECK_FALSE(fresh);
    CHECK_FALSE(transparencySkipWarning(true, true, fresh));
    CHECK_FALSE(fresh);
    bool inEpisode = true;
    CHECK_FALSE(transparencySkipWarning(true, false, inEpisode));
    CHECK(inEpisode);
}

// --- F16 brief 09b2: D7 e' and D7 b', the lines D7 e and D7 b do not pin (review of brief 09b1, residue W9-R3) ---------------
namespace {

const char* const LANE_REF_SCENE = "draw.sceneData=renderer_->dataRef();";
const char* const LANE_REF_LISTS = "draw.frameLists=mesh_?mesh_->frameListsRef():rg::BufferRef{};";
const char* const LANE_REF_HIZ   = "draw.hiz=mesh_?mesh_->hizFinalRef():rg::TextureRef{};";
const char* const LANE_ADD =
    "visibility_->replaceColor(transparency_->addToGraph(frameGraph_,visibility_->color(),visibility_->depth(),draw));";

// The three draw refs, each once in the file and each member written once, between the declaration and the call that hands
// them over (an invalid ref declares no read: without the Hi-Z ref the Transparency pass has no barrier after "Hi-Z final").
bool laneRefsOk(const std::string& code) {
    const std::string body = bodyAfter(code, "voidEngine::addF16TransparencyPasses(){");
    if (body.empty()) return false;
    const std::vector<std::string> sequence = {"TransparencyDrawRefsdraw;", LANE_REF_SCENE, LANE_REF_LISTS, LANE_REF_HIZ,
                                               LANE_ADD};
    return eachOnce(code, sequence) && inOrderOnce(body, sequence) &&
           eachOnce(body, {"draw.sceneData=", "draw.frameLists=", "draw.hiz="});
}

const char* const DRAW_UNLIT_DECL  = "MTL::RenderPipelineState*lit=pipelines_.render(litMeshHandle());"; // F16 ticket 14a: the lit pipeline
const char* const DRAW_UNLIT_STATE = "enc->setRenderPipelineState(lit);";
const char* const DRAW_VIEWPORT =
    "metal_state::setViewport(enc,MTL::Viewport{0.0,0.0,double(regionWidth_),double(regionHeight_),0.0,1.0});";
const char* const DRAW_MESH = "enc->drawMeshThreadgroups(args,";

// No `needle` in `body` between the end of the first `from` and the start of the first `to`; false when either is absent or
// `to` starts before `from` ends.
bool noneBetween(const std::string& body, const std::string& from, const std::string& to, const std::string& needle) {
    const size_t a = body.find(from);
    const size_t b = body.find(to);
    if (a == std::string::npos || b == std::string::npos || b < a + from.size()) return false;
    return body.substr(a + from.size(), b - a - from.size()).find(needle) == std::string::npos;
}

// encodeTransparentDraws sets the unlit pipeline (declared from its own handle) and the region viewport once each, before the
// mesh draw, and nothing replaces either between its call and the draw.  The viewport text is also 09a's resolve viewport in
// encodeRaster, so it is checked in the function body, never counted in the file.
bool drawStateOk(const std::string& code) {
    const std::string body =
        bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{");
    if (body.empty() || countOf(code, DRAW_UNLIT_DECL) != 1 || countOf(code, DRAW_UNLIT_STATE) != 1) return false;
    return inOrderOnce(body, {DRAW_UNLIT_DECL, DRAW_UNLIT_STATE, DRAW_MESH}) && inOrderOnce(body, {DRAW_VIEWPORT, DRAW_MESH}) &&
           noneBetween(body, DRAW_UNLIT_STATE, DRAW_MESH, "setRenderPipelineState(") &&
           noneBetween(body, DRAW_VIEWPORT, DRAW_MESH, "setViewport(");
}

} // namespace

TEST_CASE("F16 09b2 D7 e': the lane sets the three draw refs once each before it hands them to the Transparency pass") {
    const std::string code = codeOf("src/app/engine_f16_oit.cpp");
    REQUIRE(code.find("voidEngine::addF16TransparencyPasses(){") != std::string::npos);
    CHECK(laneRefsOk(code));
    // Canaries: each ref removed (dropping the Hi-Z ref removes the only Dispatch -> Object barrier after "Hi-Z final").
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_SCENE, "")));
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_LISTS, "")));
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_HIZ, "")));
    // Canaries: each ref replaced by an invalid handle while its line stays.
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_SCENE, "draw.sceneData=rg::BufferRef{};")));
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_LISTS, "draw.frameLists=rg::BufferRef{};")));
    CHECK_FALSE(laneRefsOk(damage(code, LANE_REF_HIZ, "draw.hiz=rg::TextureRef{};")));
    // Canary: the Hi-Z ref set after the call that hands the refs over.
    const std::string late = damage(damage(code, LANE_REF_HIZ, ""), LANE_ADD, std::string(LANE_ADD) + LANE_REF_HIZ);
    CHECK_FALSE(laneRefsOk(late));
    // Canary: the Hi-Z ref overwritten before the call.
    CHECK_FALSE(laneRefsOk(damage(code, LANE_ADD, std::string("draw.hiz=rg::TextureRef{};") + LANE_ADD)));
}

TEST_CASE("F16 09b2 D7 b': encodeTransparentDraws sets the unlit pipeline and the region viewport before the mesh draw") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::encodeTransparentDraws(") != std::string::npos);
    CHECK(drawStateOk(code));
    const std::string depth   = "metal_state::setDepthStencil(enc,depthTest_);";
    const std::string restore = "enc->setFrontFacingWinding(MTL::WindingClockwise);";
    // Canaries: the unlit pipeline state removed, replaced by the clear pipeline, set after the draw, replaced before the draw.
    CHECK_FALSE(drawStateOk(damage(code, DRAW_UNLIT_STATE, "")));
    CHECK_FALSE(drawStateOk(damage(code, DRAW_UNLIT_STATE, "enc->setRenderPipelineState(pipelines_.render(handles_[0]));")));
    CHECK_FALSE(drawStateOk(damage(damage(code, DRAW_UNLIT_STATE, ""), restore, std::string(DRAW_UNLIT_STATE) + restore)));
    CHECK_FALSE(drawStateOk(damage(code, DRAW_MESH, "enc->setRenderPipelineState(pipelines_.render(handles_[1]));" + std::string(DRAW_MESH))));
    // Canary: the unlit declaration takes the clear pipeline's handle.
    CHECK_FALSE(drawStateOk(damage(code, DRAW_UNLIT_DECL, "MTL::RenderPipelineState*lit=pipelines_.render(handles_[0]);")));
    // Canaries: the region viewport removed, transposed, set after the draw, replaced before the draw (anchored on the depth
    // state: the same viewport text is the resolve's in encodeRaster).
    CHECK_FALSE(drawStateOk(damage(code, depth + DRAW_VIEWPORT, depth)));
    CHECK_FALSE(drawStateOk(damage(code, depth + DRAW_VIEWPORT,
                                   depth + "metal_state::setViewport(enc,MTL::Viewport{0.0,0.0,double(regionHeight_),double(regionWidth_),0.0,1.0});")));
    CHECK_FALSE(drawStateOk(damage(damage(code, depth + DRAW_VIEWPORT, depth), restore, DRAW_VIEWPORT + restore)));
    CHECK_FALSE(drawStateOk(damage(code, DRAW_MESH, "metal_state::setViewport(enc,MTL::Viewport{0.0,0.0,1.0,1.0,0.0,1.0});" + std::string(DRAW_MESH))));
}
