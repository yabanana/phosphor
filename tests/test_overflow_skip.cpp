// F16 ticket 13a: indexed overflow, part a -- the three opaque overflow passes skip transparent instances.  The staging rule, the
// skip twin descriptors, the truth tables, the meshlet-check reason, the CPU reference of the drawn slots (property test and the 04
// rigs), the identity on every bench, source scans of the new shader module against forward_surface.inc / forward.metal, the host
// hooks, and the per-pass twin state machine.  Every expected value is typed from the ticket, the rigs' constants or the brief
// (.scratch/f16/briefs/13a.md); none is produced by the code under test.
#include <doctest/doctest.h>

#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/cull_reference.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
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
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (the stripper of tests/test_transparent_candidates.cpp) ---------------------------------------------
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
        std::string trimmed;
        while (words >> word) trimmed += (trimmed.empty() ? "" : " ") + word;
        if (trimmed.empty()) continue;
        out += (out.empty() ? "" : " ") + trimmed;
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

bool startsWith(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

std::string trimmed(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r");
    return line.substr(first, last - first + 1);
}

std::vector<std::string> trimmedLines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(trimmed(line));
    return lines;
}

// --- the S8 predicates: each takes the four source texts; the canaries call the same predicate on a damaged copy ----------------
struct Sources {
    std::string baseInc, copyInc, baseMetal, copyMetal;
};

Sources loadSources() {
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    Sources s;
    s.baseInc   = readFile(root / "shaders/forward_surface.inc");
    s.copyInc   = readFile(root / "shaders/forward_overflow_skip.inc");
    s.baseMetal = readFile(root / "shaders/forward.metal");
    s.copyMetal = readFile(root / "shaders/forward_overflow_skip.metal");
    return s;
}

std::string structBody(const std::string& text) {
    const std::string code = stripNonCode(text);
    const size_t at        = code.find("struct SFV_OUT");
    if (at == std::string::npos) return {};
    const size_t open = code.find('{', at);
    if (open == std::string::npos) return {};
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return normalise(code.substr(open + 1, close - open - 1));
}

// (a) the stage interface structs are equal.
bool structsEqual(const Sources& s) {
    const std::string base = structBody(s.baseInc);
    return !base.empty() && base == structBody(s.copyInc);
}

struct VertexParts {
    std::string params, body; // normalised, comments stripped
};

VertexParts vertexParts(const std::string& text, const std::string& name) {
    VertexParts parts;
    const std::string code = stripNonCode(text);
    const std::string head = "vertex SFV_OUT SFV_NAME(" + name + ")";
    const size_t at        = code.find(head);
    if (at == std::string::npos || at + head.size() >= code.size() || code[at + head.size()] != '(') return parts;
    const size_t open  = at + head.size();
    const size_t close = matching(code, open);
    if (close == std::string::npos) return parts;
    const size_t bodyOpen = code.find('{', close);
    if (bodyOpen == std::string::npos) return parts;
    const size_t bodyClose = matching(code, bodyOpen);
    if (bodyClose == std::string::npos) return parts;
    parts.params = normalise(code.substr(open + 1, close - open - 1));
    parts.body   = normalise(code.substr(bodyOpen + 1, bodyClose - bodyOpen - 1));
    return parts;
}

const char* const kInstancesParam = "const device GPUInstance *instances [[buffer(2)]],";
const char* const kMaterialsParam = "const device GPUMaterial *materials [[buffer(3)]],";
const char* const kSkipStatement =
    "if (candidateTransparent(materials[gi.materialIndex].flags, kTransparency)) out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);";

// (b) the skip function is the base function plus exactly one parameter and one statement.
bool vertexFunctionIsBasePlusSkip(const Sources& s) {
    const VertexParts base = vertexParts(s.baseInc, "forward_surface_vs");
    const VertexParts copy = vertexParts(s.copyInc, "forward_surface_tskip_vs");
    if (base.params.empty() || base.body.empty() || copy.params.empty() || copy.body.empty()) return false;
    const std::string wantParams =
        replaceOnce(base.params, kInstancesParam, std::string(kInstancesParam) + " " + kMaterialsParam);
    const std::string wantBody = replaceOnce(base.body, "return out;", std::string(kSkipStatement) + " return out;");
    return wantParams != base.params && wantBody != base.body && copy.params == wantParams && copy.body == wantBody;
}

std::vector<std::string> loadMatrixDefinitions(const std::string& text) {
    const std::string code = stripNonCode(text);
    const std::string head = "static float4x4 loadMatrix(";
    std::vector<std::string> out;
    for (size_t at = code.find(head); at != std::string::npos; at = code.find(head, at + head.size())) {
        const size_t close = matching(code, at + head.size() - 1);
        if (close == std::string::npos) break;
        const size_t bodyOpen = code.find('{', close);
        if (bodyOpen == std::string::npos) break;
        const size_t bodyClose = matching(code, bodyOpen);
        if (bodyClose == std::string::npos) break;
        out.push_back(normalise(code.substr(at, bodyClose + 1 - at)));
    }
    return out;
}

// (c) both modules carry the two loadMatrix definitions of forward.metal, in order.
bool loadMatricesEqual(const Sources& s) {
    const std::vector<std::string> base = loadMatrixDefinitions(s.baseMetal);
    return base.size() == 2 && base == loadMatrixDefinitions(s.copyMetal);
}

std::vector<std::string> instantiationLines(const std::string& raw) {
    std::vector<std::string> out;
    for (const std::string& line : trimmedLines(raw)) {
        if (startsWith(line, "#define SFV_") || startsWith(line, "#undef SFV_")) out.push_back(line);
        else if (line == "#include \"forward_surface.inc\"" || line == "#include \"forward_overflow_skip.inc\"")
            out.emplace_back("#include \"forward_surface.inc\""); // mapped: the copy's include name reads as the base's
    }
    return out;
}

// (d) the preprocessor lines of the two instantiations (and the include of the one inc) are equal in order.
bool instantiationsEqual(const Sources& s) {
    const std::vector<std::string> base = instantiationLines(s.baseMetal);
    return !base.empty() && base == instantiationLines(s.copyMetal);
}

// (e) the raw .metal holds the prologue lines in order (as a subsequence of its trimmed lines).
bool prologueInOrder(const Sources& s) {
    const std::array<const char*, 11> want = {"#include <metal_stdlib>",
                                              "#include \"renderer/gpu_types.h\"",
                                              "#include \"renderer/transparent_candidates.h\"",
                                              "#include \"pipeline/forward_variants.generated.metal.h\" // kTransparency (function constant 28)",
                                              "using namespace metal;",
                                              "using namespace phosphor;",
                                              "#include \"surface_geometry.h\"",
                                              "#pragma clang diagnostic push",
                                              "#pragma clang diagnostic ignored \"-Wunused-function\" // temporalMotion and the device temporalMatrix are unused here",
                                              "#include \"temporal_motion.h\"",
                                              "#pragma clang diagnostic pop"};
    const std::vector<std::string> lines = trimmedLines(s.copyMetal);
    size_t next = 0;
    for (const std::string& line : lines)
        if (next < want.size() && line == want[next]) ++next;
    return next == want.size();
}

// (f) exactly one vertex declaration in the inc, no fragment / kernel; none of the three in the module file.
bool entryPointsOnly(const Sources& s) {
    const std::string inc   = stripNonCode(s.copyInc);
    const std::string metal = stripNonCode(s.copyMetal);
    return countIdent(inc, "vertex") == 1 && countIdent(inc, "fragment") == 0 && countIdent(inc, "kernel") == 0 &&
           countIdent(metal, "vertex") == 0 && countIdent(metal, "fragment") == 0 && countIdent(metal, "kernel") == 0;
}

// (g) the rule is candidateTransparent: neither raw file names its ingredients, the stripped inc calls it and reads the
// constant once.
bool ruleOnlyThroughHelper(const Sources& s) {
    for (const std::string* text : {&s.copyInc, &s.copyMetal})
        if (text->find("MATERIAL_FLAG_") != std::string::npos || text->find("TRANSPARENCY_BLEND") != std::string::npos) return false;
    const std::string inc = stripNonCode(s.copyInc);
    return countOf(inc, "candidateTransparent(") == 1 && countOf(inc, "kTransparency") == 1;
}

// The raw '#' lines between `struct SFV_OUT {` and the `}` that closes the vertex function (column 0).
std::vector<std::string> guardLines(const std::string& raw) {
    std::vector<std::string> out;
    std::vector<std::string> lines;
    std::istringstream in(raw);
    std::string text;
    while (std::getline(in, text)) lines.push_back(text); // untrimmed: the function's own brace is at column 0
    size_t i = 0;
    while (i < lines.size() && trimmed(lines[i]) != "struct SFV_OUT {") ++i;
    bool inFunction = false;
    for (; i < lines.size(); ++i) {
        if (startsWith(lines[i], "vertex SFV_OUT SFV_NAME(")) inFunction = true;
        if (inFunction && startsWith(lines[i], "}")) break; // column 0: not the nested block braces
        if (startsWith(trimmed(lines[i]), "#")) out.push_back(trimmed(lines[i]));
    }
    return out;
}

// (h) the preprocessor guards of the struct and the function are the base's (the stripper drops them: (a) and (b) cannot see them).
bool guardsEqual(const Sources& s) {
    const std::vector<std::string> base = guardLines(s.baseInc);
    const std::vector<std::string> want = {"#if SFV_VC", "#endif", "#if SFV_VC", "#endif"};
    return base == want && guardLines(s.copyInc) == want;
}

// The line of a result as the runner reads it (tools/f16_check.py overflow_problems): the reasons after `| FAIL`.
std::vector<std::string> runnerReasons(const std::string& line) {
    std::vector<std::string> reasons;
    const size_t at = line.find("| FAIL");
    if (at == std::string::npos) return reasons;
    const std::string after = line.substr(at + 6);
    const size_t first      = after.find_first_not_of(" |");
    if (first == std::string::npos) return reasons;
    std::stringstream parts(after.substr(first));
    std::string part;
    while (std::getline(parts, part, ';')) {
        const std::string reason = trimmed(part);
        if (!reason.empty()) reasons.push_back(reason);
    }
    return reasons;
}

bool runnerAccepts(const std::string& line) {
    const std::vector<std::string> reasons = runnerReasons(line);
    if (reasons.empty()) return false;
    return std::all_of(reasons.begin(), reasons.end(), [](const std::string& r) { return startsWith(r, "overflow"); });
}

pipe::PipelineDesc typedBase() {
    pipe::PipelineDesc d;
    d.kind                  = pipe::PipelineKind::Render;
    d.label                 = "Visibility overflow fallback";
    d.functions             = {"forward_surface_vs", "forward_surface_lit_fs", ""};
    d.indirectCommandBuffers = true;
    d.imageblockSampleLength = 16;
    d.linkedFunctions       = {"linkedA", "linkedB"};
    d.output(0, rg::Format::RGBA16Float).output(1, rg::Format::RGBA16Float);
    d.constant(22, pipe::ConstantType::UInt, 5);
    return d;
}

bool sameFields(const pipe::PipelineDesc& twin, const pipe::PipelineDesc& base) {
    return twin.kind == base.kind && twin.functions[1] == base.functions[1] && twin.functions[2] == base.functions[2] &&
           twin.linkedFunctions == base.linkedFunctions && twin.mesh == base.mesh && twin.color == base.color &&
           twin.colorCount == base.colorCount && twin.indirectCommandBuffers == base.indirectCommandBuffers &&
           twin.imageblockSampleLength == base.imageblockSampleLength;
}

// The skip twin of `base`; a missing twin fails the check and yields an empty descriptor (the assertions after it fail too).
pipe::PipelineDesc twinOrFail(const pipe::PipelineDesc& base) {
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(base);
    if (!twin) {
        FAIL_CHECK("no skip twin for " << base.functions[0]);
        return {};
    }
    return *twin;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 13a S1: since ticket 13b the overflow skip runs whenever the list ran, on product and self-check runs") {
    struct Row {
        bool listRan;
        u32 meshlets;
        bool expected;
    };
    const std::array<Row, 6> rows = {Row{false, 0, false}, Row{false, 1, false}, Row{false, 1000, false},
                                     Row{true, 0, true},   Row{true, 1, true},   Row{true, 1000, true}};
    for (const Row& row : rows) {
        CAPTURE(row.listRan);
        CAPTURE(row.meshlets);
        CHECK(overflowSkipRuns(row.listRan, row.meshlets) == row.expected);
    }
    TransparentListFacts f;
    f.visibility         = true;
    f.transparency       = true;
    f.blendMaterials     = 1;
    f.heldBlendMaterials = 0;
    f.blendedInstances   = 1;
    // Through 08's real rules (08's and 13a's operands deleted): self-check and product runs skip alike.
    CHECK(overflowSkipRuns(transparentListRuns(f, 1), 1));
    CHECK(overflowSkipRuns(transparentListRuns(f, 0), 0));
    // Ticket 13b deleted 13a's operand: product overflow frames skip (the Transparency pass draws them indexed).
    CHECK(overflowSkipRuns(transparentListWanted(f), 0));
    CHECK(overflowSkipRuns(transparentListWanted(f), 1));
    // No blended instance: nothing to skip.
    f.blendedInstances = 0;
    CHECK_FALSE(overflowSkipRuns(transparentListRuns(f, 0), 0));
    CHECK_FALSE(overflowSkipRuns(transparentListRuns(f, 1), 1));
    CHECK_FALSE(overflowSkipRuns(transparentListWanted(f), 1));
}

TEST_CASE("F16 13a S2: overflowSkipDesc derives the skip twin from the served descriptor") {
    const pipe::PipelineDesc base = typedBase();
    SUBCASE("a: the unlit-lit fallback descriptor") {
        const pipe::PipelineDesc twin = twinOrFail(base);
        CHECK(twin.functions[0] == "forward_surface_tskip_vs");
        CHECK(sameFields(twin, base));
        REQUIRE(twin.constantCount == 2);
        CHECK(twin.constants[0].index == 22);
        CHECK(twin.constants[0].type == pipe::ConstantType::UInt);
        CHECK(twin.constants[0].bits == 5);
        CHECK(twin.constants[1].index == 28);
        CHECK(twin.constants[1].type == pipe::ConstantType::UInt);
        CHECK(twin.constants[1].bits == 1); // bits 0-2 only: TRANSPARENCY_FRAGMENT absent
        CHECK(twin.label.ends_with(" (overflow skip)"));
        CHECK(pipe::pipelineKey(twin) != pipe::pipelineKey(base)); // control: the twin is a different pipeline
    }
    SUBCASE("b: the vertex-colour chain") {
        const pipe::PipelineDesc vc   = pipe::forward::withVertexColor(base);
        const pipe::PipelineDesc twin = twinOrFail(vc);
        CHECK(twin.functions[0] == "forward_surface_tskip_vs_vc");
        CHECK(twin.functions[1] == "forward_surface_lit_fs_vc");
    }
    SUBCASE("c: the material feature constant is kept") {
        pipe::PipelineDesc plain;
        plain.kind      = pipe::PipelineKind::Render;
        plain.functions = {"forward_surface_vs", "forward_di_receiver_fs", ""};
        const pipe::PipelineDesc twin = twinOrFail(pipe::forward::withMaterialFeatures(plain, 3u));
        REQUIRE(twin.constantCount == 2);
        CHECK(twin.constants[0].index == 22);
        CHECK(twin.constants[0].bits == 3);
        CHECK(twin.constants[1].index == 28);
        CHECK(twin.constants[1].bits == 1);
    }
    SUBCASE("d: a base already carrying constant 28 keeps one, set to the list bits") {
        pipe::PipelineDesc withBits = base;
        withBits.constant(28, pipe::ConstantType::UInt, 8);
        const pipe::PipelineDesc twin = twinOrFail(withBits);
        CHECK(twin.constantCount == 2); // the base's two constants (22, 28): the count does not grow
        size_t found = 0;
        for (u32 i = 0; i < twin.constantCount; ++i) {
            if (twin.constants[i].index == 28) {
                ++found;
                CHECK(twin.constants[i].bits == 1);
            }
        }
        CHECK(found == 1);
    }
    SUBCASE("e: no twin for anything but the two indexed surface vertex stages of a Render pipeline") {
        pipe::PipelineDesc plainVs = base;
        plainVs.functions[0] = "forward_vs";
        CHECK_FALSE(overflowSkipDesc(plainVs).has_value());
        pipe::PipelineDesc mesh;
        mesh.kind      = pipe::PipelineKind::Mesh;
        mesh.functions = {"", "visibility_mesh", "visibility_opaque_fs"};
        CHECK_FALSE(overflowSkipDesc(mesh).has_value());
        pipe::PipelineDesc computeNamed = base;
        computeNamed.kind = pipe::PipelineKind::Compute;
        CHECK_FALSE(overflowSkipDesc(computeNamed).has_value());
        pipe::PipelineDesc meshNamed = base;
        meshNamed.kind = pipe::PipelineKind::Mesh;
        CHECK_FALSE(overflowSkipDesc(meshNamed).has_value());
        pipe::PipelineDesc twinned = base;
        twinned.functions[0] = "forward_surface_tskip_vs";
        CHECK_FALSE(overflowSkipDesc(twinned).has_value());
    }
    SUBCASE("f: the twin constant fits the 12-constant limit or throws") {
        pipe::PipelineDesc eleven = base;
        eleven.constantCount = 0;
        for (u16 i = 0; i < 11; ++i) eleven.constant(i, pipe::ConstantType::UInt, i);
        const pipe::PipelineDesc twin = twinOrFail(eleven);
        CHECK(twin.constantCount == 12);
        pipe::PipelineDesc twelve = base;
        twelve.constantCount = 0;
        for (u16 i = 0; i < 12; ++i) twelve.constant(i, pipe::ConstantType::UInt, i);
        CHECK_THROWS_AS((void)overflowSkipDesc(twelve), std::logic_error);
    }
}

TEST_CASE("F16 13a S3: the truth tables") {
    struct ServeRow {
        bool skip, valid, final;
        OverflowSkipServe expected;
    };
    const std::array<ServeRow, 8> serve = {
        ServeRow{false, false, false, OverflowSkipServe::Base}, ServeRow{false, false, true, OverflowSkipServe::Base},
        ServeRow{false, true, false, OverflowSkipServe::Base},  ServeRow{false, true, true, OverflowSkipServe::Base},
        ServeRow{true, false, false, OverflowSkipServe::Miss},  ServeRow{true, false, true, OverflowSkipServe::Miss},
        ServeRow{true, true, false, OverflowSkipServe::Miss},   ServeRow{true, true, true, OverflowSkipServe::Twin}};
    for (const ServeRow& row : serve) {
        CAPTURE(row.skip);
        CAPTURE(row.valid);
        CAPTURE(row.final);
        CHECK(overflowSkipServe(row.skip, row.valid, row.final) == row.expected);
    }
    struct ReadyRow {
        bool control, valid, final, expected;
    };
    const std::array<ReadyRow, 8> ready = {ReadyRow{true, false, false, true},  ReadyRow{true, false, true, true},
                                           ReadyRow{true, true, false, true},   ReadyRow{true, true, true, true},
                                           ReadyRow{false, false, false, false}, ReadyRow{false, false, true, false},
                                           ReadyRow{false, true, false, false},  ReadyRow{false, true, true, true}};
    for (const ReadyRow& row : ready) {
        CAPTURE(row.control);
        CAPTURE(row.valid);
        CAPTURE(row.final);
        CHECK(overflowSkipReady(row.control, row.valid, row.final) == row.expected);
    }
    struct WarnRow {
        bool control, valid;
        const char* reason;
    };
    const std::array<WarnRow, 3> warn = {WarnRow{true, false, "--debug-transparency-corrupt overflow-opaque"},
                                         WarnRow{false, true, "skip pipeline not final"}, WarnRow{false, false, "no skip pipeline"}};
    for (const WarnRow& row : warn) {
        const std::string text = overflowSkipWarning("Indexed overflow receiver prepass", row.control, row.valid);
        CAPTURE(text);
        CHECK(text.find("overflow skip not served") != std::string::npos);
        CHECK(text.find("Indexed overflow receiver prepass") != std::string::npos);
        CHECK(text.find(row.reason) != std::string::npos);
        CHECK(text.find("FAIL") == std::string::npos);
        CHECK(text.find("ERROR") == std::string::npos);
    }
    // The control wins over a valid twin.
    CHECK(overflowSkipWarning("p", true, true).find("--debug-transparency-corrupt overflow-opaque") != std::string::npos);
}

TEST_CASE("F16 13a S4: the meshlet-check reason of a pass that did not serve its twin") {
    MeshletCheckResult pass;
    pass.pass                  = true;
    pass.candidates            = 2;
    pass.transparentList       = true;
    pass.transparentCandidates = 6;
    const std::string passLine = "candidates 2 | transparent 6 | ambiguous A 0 B 0 | occluded B 0 | PASS";
    SUBCASE("a: every pass served its twin") {
        CHECK(formatMeshletCheck(withOverflowSkipCheck(pass, OverflowSkipFrame{true, 3, 3, ""})) == passLine);
    }
    SUBCASE("b: one pass missed") {
        const MeshletCheckResult r = withOverflowSkipCheck(pass, OverflowSkipFrame{true, 3, 2, "Indexed overflow material receivers"});
        CHECK_FALSE(r.pass);
        CHECK(formatMeshletCheck(r) == "candidates 2 | transparent 6 | ambiguous A 0 B 0 | occluded B 0 | FAIL | overflow skip: not "
                                       "served by 1 of 3 passes (Indexed overflow material receivers); ");
    }
    SUBCASE("c: the skip did not run") {
        const MeshletCheckResult r = withOverflowSkipCheck(pass, OverflowSkipFrame{false, 3, 0, "x"});
        CHECK(r.pass);
        CHECK(formatMeshletCheck(r) == passLine);
    }
    SUBCASE("d: no pass") {
        const MeshletCheckResult r = withOverflowSkipCheck(pass, OverflowSkipFrame{true, 0, 0, ""});
        CHECK(r.pass);
        CHECK(formatMeshletCheck(r) == passLine);
    }
    SUBCASE("e: the forced-overflow result keeps the runner's validity rule") {
        MeshletCheckResult overflow;
        overflow.pass     = false;
        overflow.failures = "overflow: overflow 1 gate 1 (capacity 0); overflow: transparent overflow 1 candidates 0/0; ";
        const std::string names = "Visibility overflow fallback, Indexed overflow receiver prepass, Indexed overflow material receivers";
        const std::string line  = formatMeshletCheck(withOverflowSkipCheck(overflow, OverflowSkipFrame{true, 3, 0, names}));
        CAPTURE(line);
        CHECK(runnerReasons(line).size() == 3);
        CHECK(line.find("overflow skip: not served by 3 of 3 passes (" + names + "); ") != std::string::npos);
        CHECK(runnerAccepts(line));
        CHECK_FALSE(runnerAccepts(line + "transparent: x; ")); // control: the rule can reject
    }
}

TEST_CASE("F16 13a S8: the skip vertex stages are the base text plus one parameter and one statement") {
    const Sources s = loadSources();
    REQUIRE_FALSE(s.baseInc.empty());
    REQUIRE_FALSE(s.baseMetal.empty());
    REQUIRE_FALSE(s.copyInc.empty());
    REQUIRE_FALSE(s.copyMetal.empty());
    CHECK(structsEqual(s));
    CHECK(vertexFunctionIsBasePlusSkip(s));
    CHECK(loadMatricesEqual(s));
    CHECK(instantiationsEqual(s));
    CHECK(prologueInOrder(s));
    CHECK(entryPointsOnly(s));
    CHECK(ruleOnlyThroughHelper(s));
    CHECK(guardsEqual(s));
    SUBCASE("canaries: every predicate fails on a damaged copy") {
        Sources c = s;
        c.copyInc = replaceOnce(s.copyInc, "float volumeScale [[flat]];", "");
        CHECK_FALSE(structsEqual(c));
        c.copyInc = replaceOnce(s.copyInc, "out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);", "");
        CHECK_FALSE(vertexFunctionIsBasePlusSkip(c));
        c.copyInc = replaceOnce(s.copyInc, "instances[visible[instanceId]]", "instances[instanceId]");
        CHECK_FALSE(vertexFunctionIsBasePlusSkip(c));
        c.copyInc = replaceOnce(s.copyInc, "materials[gi.materialIndex]", "materials[visible[instanceId]]");
        CHECK_FALSE(vertexFunctionIsBasePlusSkip(c));
        c.copyInc = replaceOnce(s.copyInc, "out.historyValid = 0;", "out.historyValid = 1;");
        CHECK_FALSE(vertexFunctionIsBasePlusSkip(c));
        c.copyInc = s.copyInc;
        c.copyMetal = replaceOnce(s.copyMetal, "m[3]", "m[2]");
        CHECK_FALSE(loadMatricesEqual(c));
        c.copyMetal = replaceOnce(s.copyMetal, "#define SFV_VC 0", "#define SFV_VC 1");
        CHECK_FALSE(instantiationsEqual(c));
        c.copyMetal = replaceOnce(s.copyMetal, "using namespace metal;", "");
        CHECK_FALSE(prologueInOrder(c));
        c.copyMetal = s.copyMetal;
        c.copyInc   = s.copyInc + "\nvertex float4 extraStage();\n";
        CHECK_FALSE(entryPointsOnly(c));
        c.copyInc = s.copyInc + "\n// MATERIAL_FLAG_BLEND\n";
        CHECK_FALSE(ruleOnlyThroughHelper(c));
        c.copyInc = replaceOnce(s.copyInc, "#if SFV_VC\n    out.color = frame.vertexColors[vertexId];\n#endif\n",
                                "    out.color = frame.vertexColors[vertexId];\n");
        CHECK_FALSE(guardsEqual(c));
        // A guard around the skip statement (the plain twin would not skip) is seen by (h): the scan reaches the function's own brace.
        const std::string skipStatement =
            "    if (candidateTransparent(materials[gi.materialIndex].flags, kTransparency))\n"
            "        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);\n";
        REQUIRE(s.copyInc.find(skipStatement) != std::string::npos);
        c.copyInc = replaceOnce(s.copyInc, skipStatement, "#if SFV_VC\n" + skipStatement + "#endif\n");
        CHECK_FALSE(guardsEqual(c));
        c.copyInc = replaceOnce(s.copyInc, skipStatement, "#if 0\n" + skipStatement + "#endif\n");
        CHECK_FALSE(guardsEqual(c));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// --- S5: random scenes --------------------------------------------------------------------------------------------------------
struct RandomScene {
    std::vector<GPUInstance> instances;
    std::vector<GPUMaterial> materials;
    std::vector<u32> visible, args;
};

RandomScene randomScene(std::mt19937& rng) {
    RandomScene s;
    const u32 n = 1u + rng() % 64u;
    s.materials.assign(4, GPUMaterial{});
    s.materials[0].flags = 0u;
    s.materials[1].flags = MATERIAL_FLAG_BLEND;
    s.materials[2].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
    s.materials[3].flags = MATERIAL_FLAG_DOUBLE_SIDED;
    s.instances.assign(n, GPUInstance{});
    std::vector<u8> result(n, 0);
    for (u32 i = 0; i < n; ++i) {
        const bool valid = rng() % 100u < 80u;
        const bool shown = rng() % 100u < 70u;
        GPUInstance& in  = s.instances[i];
        in.materialIndex = rng() % 4u;
        in.flags         = valid ? INSTANCE_FLAG_VALID : 0u;
        result[i]        = !valid ? CULL_RESULT_INVALID : (shown ? u8{0} : u8{1});
    }
    std::vector<GPUDrawBucket> buckets;
    for (u32 first = 0; first < n;) {
        GPUDrawBucket b{};
        b.firstSlot = first;
        b.capacity  = std::min(static_cast<u32>(1u + rng() % 8u), n - first); // mt19937::result_type is unsigned long in libstdc++
        b.cullClass = rng() % 3u;
        b.command   = static_cast<u32>(buckets.size());
        buckets.push_back(b);
        first += b.capacity;
    }
    std::vector<u32> commandBuckets;
    for (u32 cls = 0; cls < 3; ++cls) {
        for (u32 b = 0; b < buckets.size(); ++b)
            if (buckets[b].cullClass == cls) commandBuckets.push_back(b);
        commandBuckets.push_back(DRAW_COMMAND_SENTINEL);
    }
    std::vector<u32> prefix;
    compactReference(result, s.visible, prefix);
    drawArgsReference(buckets, commandBuckets, prefix, s.args);
    return s;
}

// The ICB's drawn list: per command, visible[base + i].
std::vector<u32> todayList(const RandomScene& s) {
    std::vector<u32> out;
    for (size_t c = 0; c < s.args.size() / 2; ++c) {
        const size_t at    = c * 2;
        const u32 count    = s.args[at];
        const size_t first = s.args[at + 1];
        for (u32 i = 0; i < count; ++i) out.push_back(s.visible[first + i]);
    }
    return out;
}

bool blendedFlag(const RandomScene& s, u32 slot) { return (s.materials[s.instances[slot].materialIndex].flags & MATERIAL_FLAG_BLEND) != 0u; }

// --- S6 / S7: the store ------------------------------------------------------------------------------------------------------
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

std::vector<u32> drawnOf(const SceneStore& store, u32 bits) {
    const std::span<const GPUInstance> instances = store.instances();
    std::vector<u8> result(store.slotCapacity(), 0);
    for (size_t i = 0; i < result.size(); ++i) result[i] = (instances[i].flags & INSTANCE_FLAG_VALID) != 0u ? u8{0} : CULL_RESULT_INVALID;
    std::vector<u32> visible, prefix, args;
    compactReference(result, visible, prefix);
    drawArgsReference(store.gpuBuckets(), store.commandBuckets(), prefix, args);
    return overflowDrawnSlots(args, visible, instances, store.materials(), bits);
}

// The drawn record of a slot: model matrix bytes, mesh index and the material record bytes.
std::string recordOf(const SceneStore& store, u32 slot) {
    const GPUInstance& in  = store.instances()[slot];
    const GPUMaterial& mat = store.materials()[in.materialIndex];
    std::string rec(sizeof in.modelMatrix + sizeof in.meshIndex + sizeof mat, '\0');
    size_t offset = 0;
    std::memcpy(&rec[offset], in.modelMatrix, sizeof in.modelMatrix);
    offset += sizeof in.modelMatrix;
    std::memcpy(&rec[offset], &in.meshIndex, sizeof in.meshIndex);
    offset += sizeof in.meshIndex;
    std::memcpy(&rec[offset], &mat, sizeof mat);
    return rec;
}

struct RigResult {
    std::vector<u32> drawn0, drawnList, blendedSlots, validSlots;
    std::vector<std::string> records0, recordsList;
};

RigResult runRig(const std::string& name, bool gateOpen) {
    World w;
    w.store.setBlendGate(gateOpen);
    TransparencyValidation bench(name);
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    RigResult r;
    r.drawn0    = drawnOf(w.store, 0u);
    r.drawnList = drawnOf(w.store, TRANSPARENT_LIST_BITS);
    for (u32 s : r.drawn0) r.records0.push_back(recordOf(w.store, s));
    for (u32 s : r.drawnList) r.recordsList.push_back(recordOf(w.store, s));
    const std::span<const EntityID> blended = bench.blended();
    for (EntityID e : blended) r.blendedSlots.push_back(w.store.slotOf(e));
    const std::span<const GPUInstance> instances = w.store.instances();
    for (u32 i = 0; i < w.store.slotCapacity(); ++i)
        if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) r.validSlots.push_back(i);
    return r;
}

struct IdentityParts {
    bool kernelsFalse = true, runsFalse = true, drawnEqual = true;
};

IdentityParts identityParts(std::unique_ptr<TestBench> bench) {
    World w;
    bench->setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    w.ecs.endFrame();
    IdentityParts parts;
    for (int f = 0; f < 4; ++f) {
        if (f > 0) {
            bench->update(1.0f / 60.0f, w.ecs);
            w.store.sync(w.ecs, w.scene);
        }
        const TransparentListFacts facts = transparentListFacts(true, true, w.store);
        parts.kernelsFalse               = parts.kernelsFalse && !transparentKernelsWanted(facts);
        parts.runsFalse                  = parts.runsFalse && !overflowSkipRuns(transparentListRuns(facts, 1), 1);
        parts.drawnEqual                 = parts.drawnEqual && drawnOf(w.store, TRANSPARENT_LIST_BITS) == drawnOf(w.store, 0u);
        if (f > 0) w.ecs.endFrame();
    }
    bench->teardown(w.ecs, w.scene);
    return parts;
}

// --- S10: the fake cache -----------------------------------------------------------------------------------------------------
class FakeCache final : public OverflowSkipCache {
public:
    std::vector<pipe::PipelineDesc> descs;
    std::set<pipe::PipelineHandle> finals;
    std::unordered_map<pipe::PipelineKey, pipe::PipelineHandle> byKey;
    std::vector<pipe::PipelineDesc> asked;
    u32 requests = 0, waits = 0;
    pipe::PipelineHandle lastRequested = pipe::INVALID_PIPELINE;

    pipe::PipelineHandle addBase(const pipe::PipelineDesc& d) {
        descs.push_back(d);
        return static_cast<pipe::PipelineHandle>(descs.size() - 1);
    }
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return descs.at(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override {
        ++requests;
        asked.push_back(desc);
        const pipe::PipelineKey key = pipe::pipelineKey(desc);
        const auto known            = byKey.find(key);
        if (known != byKey.end()) {
            lastRequested = known->second;
            return known->second;
        }
        const pipe::PipelineHandle h = addBase(desc);
        byKey.emplace(key, h);
        lastRequested = h;
        return h;
    }
    void waitReady(pipe::PipelineHandle h) override {
        ++waits;
        finals.insert(h);
    }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return finals.count(h) != 0; }
};

pipe::PipelineDesc secondBase() {
    pipe::PipelineDesc d = typedBase();
    d.constantCount      = 0;
    d.constant(22, pipe::ConstantType::UInt, 9);
    return d;
}

} // namespace

TEST_CASE("F16 13a S5: the drawn list loses exactly the blended entries, order kept") {
    std::mt19937 rng = seededRng(13);
    bool bits0Equal = true, listEqual = true, countMatches = true, rasterEqual = true;
    size_t removedTotal = 0;
    for (int scene = 0; scene < 10000; ++scene) {
        const RandomScene s       = randomScene(rng);
        const std::vector<u32> today = todayList(s);
        std::vector<u32> expected;
        size_t blendedEntries = 0;
        for (u32 slot : today) {
            if (blendedFlag(s, slot)) ++blendedEntries;
            else expected.push_back(slot);
        }
        const std::vector<u32> bits0   = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, 0u);
        const std::vector<u32> list    = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, TRANSPARENT_LIST_BITS);
        const std::vector<u32> raster  = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, TRANSPARENCY_RASTER_TRANSPORT);
        bits0Equal   = bits0Equal && bits0 == today;
        listEqual    = listEqual && list == expected;
        countMatches = countMatches && today.size() - list.size() == blendedEntries;
        rasterEqual  = rasterEqual && raster == today; // F16 ticket 24: TRANSPARENT_LIST_BITS stays 1 (the frame's bits come from transparentListBits); no material here is transmissive, so bit 1 alone keeps every slot
        removedTotal += blendedEntries;
    }
    CHECK(bits0Equal);
    CHECK(listEqual);
    CHECK(countMatches);
    CHECK(rasterEqual);
    CHECK(removedTotal > 0); // the property is not vacuous
    // Control: a fixed scene with two blended visible slots loses exactly two.
    RandomScene fixed;
    fixed.materials.assign(2, GPUMaterial{});
    fixed.materials[1].flags = MATERIAL_FLAG_BLEND;
    fixed.instances.assign(4, GPUInstance{});
    const std::array<u32, 4> materialOf = {0, 1, 0, 1};
    for (u32 i = 0; i < 4; ++i) {
        fixed.instances[i].flags         = INSTANCE_FLAG_VALID;
        fixed.instances[i].materialIndex = materialOf[i];
        fixed.visible.push_back(i);
    }
    fixed.args = {4, 0};
    CHECK(overflowDrawnSlots(fixed.args, fixed.visible, fixed.instances, fixed.materials, 0u).size() == 4);
    CHECK(overflowDrawnSlots(fixed.args, fixed.visible, fixed.instances, fixed.materials, TRANSPARENT_LIST_BITS).size() == 2);
}

TEST_CASE("F16 13a S6: the 04 rigs through the real store draw exactly their /bg=1 twin with the skip") {
    struct Rig {
        const char* name;
        size_t total0, totalList;
    };
    const std::array<Rig, 4> rigs = {Rig{"oit-planes-4", 1060, 1056}, Rig{"oit-quads", 1120, 1056}, Rig{"oit-occluded", 1061, 1057},
                                     Rig{"oit-planes-4/light=1", 1060, 1056}};
    for (const Rig& rig : rigs) {
        CAPTURE(rig.name);
        const RigResult open   = runRig(rig.name, true);
        const RigResult twin   = runRig(std::string(rig.name) + "/bg=1", true);
        const RigResult closed = runRig(rig.name, false);
        // (i) bits 0: every valid slot exactly once (never truncated).
        CHECK(open.drawn0.size() == rig.total0);
        std::vector<u32> sorted = open.drawn0;
        std::sort(sorted.begin(), sorted.end());
        CHECK(sorted == open.validSlots);
        // (ii) the skip removes exactly the blended entities, order kept.
        CHECK(open.drawnList.size() == rig.totalList);
        std::vector<u32> expected;
        for (u32 s : open.drawn0)
            if (std::find(open.blendedSlots.begin(), open.blendedSlots.end(), s) == open.blendedSlots.end()) expected.push_back(s);
        CHECK(open.drawnList == expected);
        // (iii) the drawn records equal the /bg=1 twin's, position by position; control: without the skip they do not.
        CHECK_FALSE(open.recordsList.empty());
        CHECK(open.recordsList == twin.recordsList);
        CHECK(open.records0 != twin.records0);
        // (iv) gate closed: a held material has no applied bit, nothing is lost.
        CHECK(closed.drawnList == open.drawn0);
        MESSAGE(std::string(rig.name) << ": bits 0 " << open.drawn0.size() << " skip " << open.drawnList.size() << " twin " << twin.drawnList.size());
    }
}

TEST_CASE("F16 13a S7: identity, no bench arms an owner, skips a frame or loses a slot") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        TestBenchParams params;
        params.instances = 1000;
        std::unique_ptr<TestBench> bench = createTestBench(type, params);
        REQUIRE(bench);
        const IdentityParts parts = identityParts(std::move(bench));
        CHECK(parts.kernelsFalse);
        CHECK(parts.runsFalse);
        CHECK(parts.drawnEqual);
    }
    // Control, each part on its own: one referenced blended plane arms the owners, runs the skip and loses its slot.
    const IdentityParts plane = identityParts(std::make_unique<TransparencyValidation>("oit-planes-1"));
    CHECK_FALSE(plane.kernelsFalse);
    CHECK_FALSE(plane.runsFalse);
    CHECK_FALSE(plane.drawnEqual);
}

TEST_CASE("F16 13a S10: the per-pass twin state machine") {
    SUBCASE("a: not armed requests nothing; arming makes one request") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setFrame(false, false, true);
        CHECK(owner.serve(cache, base) == base);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, base) == base);
        CHECK(cache.requests == 0);
        CHECK(owner.lookups() == 0);
        CHECK(owner.misses() == 1);
        CHECK(owner.warnings() == 1);
        owner.request(cache, base, false);
        CHECK(owner.serve(cache, base) == base);
        REQUIRE(cache.requests == 1);
        CHECK(cache.asked[0].functions[0] == "forward_surface_tskip_vs");
        bool has28 = false;
        for (u32 i = 0; i < cache.asked[0].constantCount; ++i)
            if (cache.asked[0].constants[i].index == 28 && cache.asked[0].constants[i].bits == 1) has28 = true;
        CHECK(has28);
    }
    SUBCASE("b: armed, the skip runs, the twin becomes final and then is lost") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Indexed overflow receiver prepass");
        owner.request(cache, base, false);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, base) == base);
        CHECK(owner.misses() == 1);
        CHECK(owner.warnings() == 1);
        CHECK(owner.serve(cache, base) == base);
        CHECK(owner.misses() == 2);
        CHECK(owner.warnings() == 1);
        const pipe::PipelineHandle twin = cache.lastRequested;
        cache.finals.insert(twin);
        CHECK(owner.serve(cache, base) == twin);
        CHECK(owner.served());
        cache.finals.erase(twin);
        CHECK(owner.serve(cache, base) == base);
        CHECK_FALSE(owner.served());
        CHECK(owner.warnings() == 2);
    }
    SUBCASE("c: skip false while armed serves the base and requests the twin") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Indexed overflow material receivers");
        owner.request(cache, base, false);
        owner.setFrame(false, false, true);
        CHECK(owner.serve(cache, base) == base);
        CHECK_FALSE(owner.served());
        CHECK(cache.requests == 1);
    }
    SUBCASE("d: the loading request waits and is ready") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, base, true);
        CHECK(cache.requests == 1);
        CHECK(cache.waits == 1);
        CHECK(owner.ready(cache));
    }
    SUBCASE("e: the control serves the base, requests nothing more and is ready") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, base, false);
        owner.setFrame(true, true, false);
        const u32 before = cache.requests;
        CHECK(owner.serve(cache, base) == base);
        CHECK(cache.requests == before);
        CHECK(owner.ready(cache));
    }
    SUBCASE("f: a vertex stage without a twin requests nothing and is never ready") {
        FakeCache cache;
        pipe::PipelineDesc plainVs = typedBase();
        plainVs.functions[0]       = "forward_vs";
        const pipe::PipelineHandle base = cache.addBase(plainVs);
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, base, false);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, base) == base);
        CHECK(cache.requests == 0);
        CHECK_FALSE(owner.served());
        CHECK_FALSE(owner.ready(cache));
    }
    SUBCASE("g: the bench switch disarms the owner") {
        FakeCache cache;
        const pipe::PipelineHandle first  = cache.addBase(typedBase());
        const pipe::PipelineHandle second = cache.addBase(secondBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, first, false);
        owner.setFrame(false, false, true);
        CHECK(owner.serve(cache, first) == first);
        CHECK(cache.requests == 1);
        CHECK(owner.lookups() == 1);
        owner.setFrame(false, false, false);
        const u32 before = cache.requests;
        CHECK(owner.serve(cache, second) == second);
        CHECK(cache.requests == before);
        CHECK(owner.lookups() == 1);
    }
    SUBCASE("h: ready is false until the twin is final") {
        FakeCache cache;
        const pipe::PipelineHandle base = cache.addBase(typedBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, base, false);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, base) == base);
        CHECK_FALSE(owner.ready(cache));
        cache.finals.insert(cache.lastRequested);
        CHECK(owner.ready(cache));
    }
    // F16 battery attempt 5 (18.09a.d1): FeaturePipelines::serve switches from the load's base (vs | fs[25=1]) to the specialised one
    // (fs[22=1,25=1]) the frame it becomes final, one frame before that base's twin: the owner holds the last final twin.
    SUBCASE("i: a miss holds the last final twin of a base that differs only in constants, until the new twin is final") {
        FakeCache cache;
        const pipe::PipelineHandle first  = cache.addBase(typedBase());
        const pipe::PipelineHandle second = cache.addBase(secondBase());
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.request(cache, first, true);
        const pipe::PipelineHandle firstTwin = cache.lastRequested;
        REQUIRE(cache.isFinal(firstTwin));
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, first) == firstTwin);
        CHECK(owner.serve(cache, second) == firstTwin);
        CHECK(owner.served());
        CHECK(owner.holds() == 1);
        CHECK(owner.misses() == 0);
        CHECK(owner.warnings() == 0);
        const pipe::PipelineHandle secondTwin = cache.lastRequested;
        CHECK(secondTwin != firstTwin);
        CHECK_FALSE(owner.ready(cache)); // the gate still waits for the twin of the base it was given
        cache.finals.insert(secondTwin);
        CHECK(owner.serve(cache, second) == secondTwin);
        CHECK(owner.holds() == 1);
        CHECK(owner.ready(cache));
    }
    SUBCASE("j: no hold across attachments, list bits, the control, a disarmed owner or a lost twin") {
        const auto prewarmed = [](FakeCache& cache, OverflowSkipPipelines& owner) {
            const pipe::PipelineHandle first = cache.addBase(typedBase());
            owner.request(cache, first, true);
            owner.setFrame(true, false, true);
            return cache.lastRequested;
        };
        {
            FakeCache cache;
            OverflowSkipPipelines owner("Visibility overflow fallback");
            (void)prewarmed(cache, owner);
            pipe::PipelineDesc wider = typedBase();
            wider.output(1, rg::Format::RGBA32Float);
            const pipe::PipelineHandle other = cache.addBase(wider);
            CHECK(owner.serve(cache, other) == other);
            CHECK_FALSE(owner.served());
            CHECK(owner.misses() == 1);
            CHECK(owner.holds() == 0);
        }
        {
            FakeCache cache;
            OverflowSkipPipelines owner("Visibility overflow fallback");
            (void)prewarmed(cache, owner);
            const pipe::PipelineHandle second = cache.addBase(secondBase());
            owner.setListBits(TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT);
            CHECK(owner.serve(cache, second) == second);
            CHECK(owner.misses() == 1);
            CHECK(owner.holds() == 0);
        }
        {
            FakeCache cache;
            OverflowSkipPipelines owner("Visibility overflow fallback");
            (void)prewarmed(cache, owner);
            const pipe::PipelineHandle second = cache.addBase(secondBase());
            owner.setFrame(true, true, true);
            CHECK(owner.serve(cache, second) == second);
            CHECK(owner.holds() == 0);
            owner.setFrame(true, false, false);
            const pipe::PipelineHandle third = cache.addBase(secondBase());
            CHECK(owner.serve(cache, third) == third);
            CHECK(owner.holds() == 0);
        }
        {
            FakeCache cache;
            OverflowSkipPipelines owner("Visibility overflow fallback");
            const pipe::PipelineHandle firstTwin = prewarmed(cache, owner);
            const pipe::PipelineHandle second = cache.addBase(secondBase());
            cache.finals.erase(firstTwin);
            CHECK(owner.serve(cache, second) == second);
            CHECK(owner.misses() == 1);
            CHECK(owner.holds() == 0);
        }
    }
}

namespace {

std::string withoutSpaces(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}

// The serve call sits after the owner's own choice (`before`) and before the graph encodes (`after`); exactly one call.
bool hookOrder(const std::string& stripped, const std::string& before, const std::string& after) {
    const std::string call = "serveOverflowSkip(";
    const size_t a         = stripped.find(before);
    const size_t b         = stripped.find(after);
    const size_t s         = stripped.find(call);
    return countOf(stripped, call) == 1 && a != std::string::npos && b != std::string::npos && a < s && s < b;
}

// The statement of the file's only `encodeOverlay(` reads `member`.
bool encodeReads(const std::string& stripped, const std::string& member) {
    const std::string call = "encodeOverlay(";
    if (countOf(stripped, call) != 1) return false;
    const size_t at  = stripped.find(call);
    const size_t end = stripped.find(';', at);
    return end != std::string::npos && stripped.substr(at, end - at).find(member) != std::string::npos;
}

struct HookFile {
    const char* path;
    const char* passName;
    const char* before;
    const char* after;
    const char* member;
};

} // namespace

TEST_CASE("F16 13a S9: the three owners serve the skip twin between their own choice and the encode") {
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    const std::array<HookFile, 3> files = {
        HookFile{"src/platform/metal/visibility_renderer.cpp", OVERFLOW_PASS_FALLBACK, "servedFallback_=features_.serve(",
                 "featureBins_=binning_", "servedFallback_"},
        HookFile{"src/platform/metal/shadow_passes.cpp", OVERFLOW_PASS_RECEIVER_PREPASS,
                 "if(pipelines.isFinal(receiverVariants[k]))receiverServed=receiverVariants[k];", "constboolglassScene=", "receiverServed"},
        HookFile{"src/platform/metal/direct_lighting_passes.cpp", OVERFLOW_PASS_MATERIAL_RECEIVERS, "guideValid=featureUnion!=0",
                 "slot.readbackWidth=f.width;", "receiverServed"}};
    for (const HookFile& file : files) {
        CAPTURE(file.path);
        const std::string raw = readFile(root / file.path);
        REQUIRE_FALSE(raw.empty());
        const std::string stripped = withoutSpaces(raw);
        CHECK(hookOrder(stripped, file.before, file.after));
        CHECK(encodeReads(stripped, file.member));
        CHECK(raw.find(std::string("\"") + file.passName + "\"") != std::string::npos);
    }
    // Canary: the serve line moved before the owner's own choice fails the order predicate.
    {
        const std::string raw      = readFile(root / "src/platform/metal/visibility_renderer.cpp");
        const std::string stripped = withoutSpaces(raw);
        const std::string line     = "servedFallback_=serveOverflowSkip(overflowSkip_,pipelines_,servedFallback_,fallbackShade==0u||servedFallback_!=fallbackBase);";
        REQUIRE(countOf(stripped, line) == 1);
        const std::string removed = replaceOnce(stripped, line, "");
        const std::string moved   = replaceOnce(removed, "servedFallback_=features_.serve(", line + "servedFallback_=features_.serve(");
        CHECK_FALSE(hookOrder(moved, "servedFallback_=features_.serve(", "featureBins_=binning_"));
    }
    // The adapter requests with loading = true (no flexible fallback object for a twin); canary: false is not accepted.
    {
        const std::string cache = withoutSpaces(readFile(root / "src/platform/metal/overflow_skip_cache.h"));
        CHECK(countOf(cache, "cache_.request(desc,true)") == 1);
        CHECK(countOf(replaceOnce(cache, "cache_.request(desc,true)", "cache_.request(desc,false)"), "cache_.request(desc,true)") == 0);
    }
    // The engine hook wraps the meshlet check call.
    {
        const std::string checks = withoutSpaces(readFile(root / "src/app/self_checks.cpp"));
        CHECK(countOf(checks, "constMeshletCheckResultr=checkOverflowSkip(meshletChecker_->check(") == 1);
    }
}
