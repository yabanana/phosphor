// F16 ticket 13a: indexed overflow, part a -- the three opaque overflow passes skip transparent instances.  The staging rule, the
// skip twin descriptors, the truth tables, the meshlet-check reason, the CPU reference of the drawn slots (property test and the 04
// rigs), the identity on every bench, source scans of the new shader module against forward_surface.inc / forward.metal, the host
// hooks, and the per-pass twin state machine.  Every expected value is typed from the ticket, the rigs' constants or the brief
// (.scratch/f16/briefs/13a.md); none is produced by the code under test.
#include <doctest/doctest.h>

#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/overflow_skip.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"

#include <algorithm>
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
    const std::vector<std::string> lines = trimmedLines(raw);
    size_t i = 0;
    while (i < lines.size() && lines[i] != "struct SFV_OUT {") ++i;
    bool inFunction = false;
    for (; i < lines.size(); ++i) {
        if (startsWith(lines[i], "vertex SFV_OUT SFV_NAME(")) inFunction = true;
        if (inFunction && lines[i] == "}") break;
        if (startsWith(lines[i], "#")) out.push_back(lines[i]);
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

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 13a S1: the staging rule keeps product overflow frames opaque until 13b") {
    struct Row {
        bool listRan;
        u32 meshlets;
        bool expected;
    };
    const std::array<Row, 6> rows = {Row{false, 0, false}, Row{false, 1, false}, Row{false, 1000, false},
                                     Row{true, 0, false},  Row{true, 1, true},   Row{true, 1000, true}};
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
    // Through 08's real rules: a self-check run skips, a product run does not.
    CHECK(overflowSkipRuns(transparentListRuns(f, 1), 1));
    CHECK_FALSE(overflowSkipRuns(transparentListRuns(f, 0), 0));
    // After 09b deletes 08's operand the list runs on product frames: this ticket's operand is what keeps the overflow opaque.
    CHECK_FALSE(overflowSkipRuns(transparentListWanted(f), 0));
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
        const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(base);
        REQUIRE(twin.has_value());
        CHECK(twin->functions[0] == "forward_surface_tskip_vs");
        CHECK(sameFields(*twin, base));
        REQUIRE(twin->constantCount == 2);
        CHECK(twin->constants[0].index == 22);
        CHECK(twin->constants[0].type == pipe::ConstantType::UInt);
        CHECK(twin->constants[0].bits == 5);
        CHECK(twin->constants[1].index == 28);
        CHECK(twin->constants[1].type == pipe::ConstantType::UInt);
        CHECK(twin->constants[1].bits == 1); // bits 0-2 only: TRANSPARENCY_FRAGMENT absent
        CHECK(twin->label.ends_with(" (overflow skip)"));
        CHECK(pipe::pipelineKey(*twin) != pipe::pipelineKey(base)); // control: the twin is a different pipeline
    }
    SUBCASE("b: the vertex-colour chain") {
        const pipe::PipelineDesc vc = pipe::forward::withVertexColor(base);
        const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(vc);
        REQUIRE(twin.has_value());
        CHECK(twin->functions[0] == "forward_surface_tskip_vs_vc");
        CHECK(twin->functions[1] == "forward_surface_lit_fs_vc");
    }
    SUBCASE("c: the material feature constant is kept") {
        pipe::PipelineDesc plain;
        plain.kind      = pipe::PipelineKind::Render;
        plain.functions = {"forward_surface_vs", "forward_di_receiver_fs", ""};
        const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(pipe::forward::withMaterialFeatures(plain, 3u));
        REQUIRE(twin.has_value());
        REQUIRE(twin->constantCount == 2);
        CHECK(twin->constants[0].index == 22);
        CHECK(twin->constants[0].bits == 3);
        CHECK(twin->constants[1].index == 28);
        CHECK(twin->constants[1].bits == 1);
    }
    SUBCASE("d: a base already carrying constant 28 keeps one, set to the list bits") {
        pipe::PipelineDesc withBits = base;
        withBits.constant(28, pipe::ConstantType::UInt, 8);
        const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(withBits);
        REQUIRE(twin.has_value());
        CHECK(twin->constantCount == 2); // the base's two constants (22, 28): the count does not grow
        size_t found = 0;
        for (u32 i = 0; i < twin->constantCount; ++i) {
            if (twin->constants[i].index == 28) {
                ++found;
                CHECK(twin->constants[i].bits == 1);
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
        const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(eleven);
        REQUIRE(twin.has_value());
        CHECK(twin->constantCount == 12);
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
    }
}
