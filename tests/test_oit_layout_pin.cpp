// F16 ticket 09b1 (closure round, attempt 7, WP CTRL decision of 2026-12-06): a source pin of the OIT imageblock layout.
//
// The Transparency pass keeps its blending rows in an explicit imageblock whose members each carry `raster_order_group(0)`
// (src/renderer/oit_layout.h, the MSL branch of OitBlendingArray).  F16-S1 measured that a group on a NESTED struct member (or on
// an array) does not order draws on this hardware: the resolve reads the pre-update value on 75-100 % of the pixels.  The engine's
// own gate for the layout (the --debug-oit-skew capture of 09b1.d2) cannot see that failure on this OS: the control patch
// tools/f16_battery/patches/09b1.d3.patch (nested struct with arrays) with a strengthened fixture still renders identically, so the
// rule is guarded here, independently of OS behaviour, by a scan of the sources.
//
// A: the MSL struct OitBlendingArray is exactly eight scalar members c0..c3 (half4) and z0..z3 (float), each `[[raster_order_group(0)]]`,
//    and the MSL branch of the header defines no other struct and no array member.
// B: the shaders define no second imageblock layout: `raster_order_group` appears only as a buffer-argument attribute, every explicit
//    `imageblock<T, ...>` and every `[[imageblock_data]]` parameter has the type OitBlendingArray, and the rows are never indexed.
// C: negative controls: the same predicates applied to mutated copies of the REAL texts (an array member `half4 c[4]`, a nested struct
//    member, a member without the group, a dropped member, a second layout in a shader, an indexed row access) and to the real
//    09b1.d3 control patch applied to the header must all fail, each for its own reason.
// No GPU, no engine objects.
#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::string readFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

fs::path sourceDir() { return fs::path(PHOSPHOR_SOURCE_DIR); }

/// Removes `//` and `/* */` comments (newlines kept).  The scanned sources have no string literal that contains `//`.
std::string stripComments(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "//") == 0) {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (s.compare(i, 2, "/*") == 0) {
            const size_t end = s.find("*/", i + 2);
            for (size_t k = i; k < (end == std::string::npos ? s.size() : end + 2); ++k)
                if (s[k] == '\n') out += '\n';
            i = end == std::string::npos ? s.size() : end + 2;
        } else {
            out += s[i++];
        }
    }
    return out;
}

std::string trim(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

/// Removes every `[[ ... ]]` attribute list (a member's `[[raster_order_group(0)]]`) so that a remaining `[` is an array subscript.
std::string withoutAttributes(const std::string& s) {
    static const std::regex attribute(R"(\[\[[^\]]*\]\])");
    return std::regex_replace(s, attribute, "");
}

bool hasViolation(const std::vector<std::string>& v, const std::string& needle) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.find(needle) != std::string::npos; });
}

// --- A: the layout header -------------------------------------------------------------------------------------------------------

/// The text of the MSL branch of oit_layout.h: from `#ifdef __METAL_VERSION__` to the following `#else` (comments stripped).
std::string mslBranch(const std::string& header, std::vector<std::string>& violations) {
    const std::string code = stripComments(header);
    const size_t begin = code.find("#ifdef __METAL_VERSION__");
    const size_t end = begin == std::string::npos ? std::string::npos : code.find("#else", begin);
    if (begin == std::string::npos || end == std::string::npos) {
        violations.push_back("no MSL branch (#ifdef __METAL_VERSION__ ... #else) in the layout header");
        return "";
    }
    return code.substr(begin, end - begin);
}

/// Scans the layout header; every violation of the F16-S1 rule is one text line.  Empty = the layout is the eight-scalar-member form.
std::vector<std::string> layoutViolations(const std::string& header) {
    std::vector<std::string> v;
    const std::string region = mslBranch(header, v);
    if (region.empty()) return v;
    static const std::regex structHead(R"(\bstruct\s+(\w+)\s*\{)");
    std::vector<std::pair<std::string, size_t>> structs; // name, offset of the `{`
    for (auto it = std::sregex_iterator(region.begin(), region.end(), structHead); it != std::sregex_iterator(); ++it)
        structs.emplace_back((*it)[1].str(), size_t(it->position(0) + it->length(0) - 1));
    bool found = false;
    for (const auto& [name, open] : structs) {
        if (name != "OitBlendingArray") v.push_back("extra struct " + name + " in the MSL layout branch (a nested group struct)");
        // the body of the struct, brace-balanced (a nested definition raises the depth)
        int depth = 0;
        size_t close = open;
        for (size_t i = open; i < region.size(); ++i) {
            if (region[i] == '{') ++depth;
            if (region[i] == '}' && --depth == 0) {
                close = i;
                break;
            }
        }
        const std::string body = region.substr(open + 1, close - open - 1);
        std::vector<std::string> statements;
        std::stringstream stream(body);
        for (std::string statement; std::getline(stream, statement, ';');)
            if (!trim(statement).empty()) statements.push_back(trim(statement));
        for (const std::string& statement : statements)
            if (withoutAttributes(statement).find('[') != std::string::npos) v.push_back("array member in " + name + ": " + statement);
        if (name != "OitBlendingArray") continue;
        found = true;
        static const std::regex member(R"(^(\w+)\s+(\w+)\s*\[\[\s*raster_order_group\(0\)\s*\]\]$)");
        static const std::set<std::string> okTypes = {"half4", "float"};
        std::vector<std::pair<std::string, std::string>> seen; // type, name
        for (const std::string& statement : statements) {
            std::smatch m;
            if (std::regex_match(statement, m, member)) {
                if (!okTypes.count(m[1].str())) v.push_back("member type " + m[1].str() + " is a struct, not half4/float: " + statement);
                seen.emplace_back(m[1].str(), m[2].str());
                continue;
            }
            if (statement.find("raster_order_group(0)") == std::string::npos) v.push_back("member without raster_order_group(0): " + statement);
            else v.push_back("unexpected member: " + statement);
            static const std::regex declaration(R"(^(\w+)\s+(\w+))");
            if (std::smatch d; std::regex_search(statement, d, declaration)) seen.emplace_back(d[1].str(), d[2].str());
        }
        const std::vector<std::pair<std::string, std::string>> expected = {{"half4", "c0"}, {"half4", "c1"}, {"half4", "c2"}, {"half4", "c3"},
                                                                          {"float", "z0"}, {"float", "z1"}, {"float", "z2"}, {"float", "z3"}};
        if (seen != expected) v.push_back("member set of OitBlendingArray is not c0..c3 (half4), z0..z3 (float) in this order");
    }
    if (!found) v.push_back("struct OitBlendingArray is not defined in the MSL branch");
    return v;
}

// --- B: the shaders -------------------------------------------------------------------------------------------------------------

using Sources = std::map<std::string, std::string>; // file name -> text

Sources readShaders() {
    Sources out;
    for (const auto& entry : fs::recursive_directory_iterator(sourceDir() / "shaders")) {
        if (!entry.is_regular_file()) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".metal" || ext == ".h" || ext == ".inc") out[entry.path().filename().string()] = readFile(entry.path());
    }
    return out;
}

/// No second imageblock layout: see the header comment, B.
std::vector<std::string> shaderViolations(const Sources& shaders) {
    std::vector<std::string> v;
    static const std::regex bufferGroup(R"(\[\[\s*buffer\(\d+\)\s*,\s*raster_order_group\(\d+\)\s*\]\])");
    static const std::regex group(R"(raster_order_group)");
    static const std::regex explicitBlock(R"(\bimageblock\s*<\s*(\w+)\s*,\s*imageblock_layout_explicit\s*>)");
    static const std::regex blockData(R"((\w+)\s+\w+\s*\[\[\s*imageblock_data\s*\]\])");
    static const std::regex indexedRow(R"(\.\s*[cz]\s*\[\s*\w+\s*\])");
    auto count = [](const std::string& text, const std::regex& rx) { return std::distance(std::sregex_iterator(text.begin(), text.end(), rx), std::sregex_iterator()); };
    for (const auto& [name, raw] : shaders) {
        const std::string text = stripComments(raw);
        if (count(text, group) != count(text, bufferGroup)) v.push_back(name + ": raster_order_group outside a buffer argument (a second imageblock layout)");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), explicitBlock); it != std::sregex_iterator(); ++it)
            if ((*it)[1].str() != "OitBlendingArray") v.push_back(name + ": explicit imageblock of type " + (*it)[1].str() + ", not OitBlendingArray");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), blockData); it != std::sregex_iterator(); ++it)
            if ((*it)[1].str() != "OitBlendingArray") v.push_back(name + ": [[imageblock_data]] of type " + (*it)[1].str() + ", not OitBlendingArray");
        if (std::regex_search(text, indexedRow)) v.push_back(name + ": an indexed row access (.c[i] / .z[i])");
    }
    return v;
}

/// The text of the real header with `from` replaced by `to` (exactly once); the mutation must take effect or the control is vacuous.
std::string mutated(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE_MESSAGE(at != std::string::npos, "the mutation target is absent: " << from);
    return text.substr(0, at) + to + text.substr(at + from.size());
}

const std::string kMembers =
    "    half4 c0 [[raster_order_group(0)]];\n    half4 c1 [[raster_order_group(0)]];\n    half4 c2 [[raster_order_group(0)]];\n"
    "    half4 c3 [[raster_order_group(0)]];\n    float z0 [[raster_order_group(0)]];\n    float z1 [[raster_order_group(0)]];\n"
    "    float z2 [[raster_order_group(0)]];\n    float z3 [[raster_order_group(0)]];\n";

/// Applies the hunks of one file of a unified diff (old text = context + removed lines, new text = context + added lines).
std::string applyPatchFile(std::string text, const std::string& patch, const std::string& file) {
    const size_t start = patch.find("+++ b/" + file);
    REQUIRE_MESSAGE(start != std::string::npos, "the patch has no section for " << file);
    const size_t next = patch.find("\ndiff --git", start);
    std::stringstream section(patch.substr(start, next == std::string::npos ? std::string::npos : next - start));
    std::string line, oldText, newText;
    bool inHunk = false;
    auto flush = [&] {
        if (!inHunk) return;
        const size_t at = text.find(oldText);
        REQUIRE_MESSAGE(at != std::string::npos, "a hunk of the patch does not apply to " << file);
        text = text.substr(0, at) + newText + text.substr(at + oldText.size());
        oldText.clear();
        newText.clear();
    };
    while (std::getline(section, line)) {
        if (line.rfind("@@", 0) == 0) {
            flush();
            inHunk = true;
        } else if (inHunk && !line.empty() && line[0] == '-') {
            oldText += line.substr(1) + "\n";
        } else if (inHunk && !line.empty() && line[0] == '+') {
            newText += line.substr(1) + "\n";
        } else if (inHunk) {
            const std::string body = line.empty() ? "" : line.substr(1);
            oldText += body + "\n";
            newText += body + "\n";
        }
    }
    flush();
    return text;
}

} // namespace

TEST_CASE("oit layout pin: the committed header is the eight-scalar-member form") {
    const std::string header = readFile(sourceDir() / "src/renderer/oit_layout.h");
    REQUIRE(!header.empty());
    const std::vector<std::string> v = layoutViolations(header);
    INFO("violations: " << (v.empty() ? std::string("none") : v.front()));
    CHECK(v.empty());
    // the positive control of the predicate: the real MSL branch holds exactly the eight members (counted, not derived from the scan)
    const std::string region = stripComments(header);
    const std::regex groupAttribute(R"(\[\[raster_order_group\(0\)\]\])");
    CHECK(std::distance(std::sregex_iterator(region.begin(), region.end(), groupAttribute), std::sregex_iterator()) == 8);
}

TEST_CASE("oit layout pin: the shaders define no second imageblock layout") {
    const Sources shaders = readShaders();
    REQUIRE(shaders.size() > 20);
    REQUIRE(shaders.count("transparency_draw.metal") == 1);
    REQUIRE(shaders.count("transparency.metal") == 1);
    const std::vector<std::string> v = shaderViolations(shaders);
    INFO("violations: " << (v.empty() ? std::string("none") : v.front()));
    CHECK(v.empty());
}

TEST_CASE("oit layout pin: negative controls, the F16-S1 failing forms are caught in the header") {
    const std::string header = readFile(sourceDir() / "src/renderer/oit_layout.h");
    REQUIRE(layoutViolations(header).empty());

    SUBCASE("array members (half4 c[4], float z[4])") {
        const std::string text = mutated(mutated(header, kMembers.substr(0, kMembers.find("    float z0")), "    half4 c[4] [[raster_order_group(0)]];\n"),
                                         kMembers.substr(kMembers.find("    float z0")), "    float z[4] [[raster_order_group(0)]];\n");
        const std::vector<std::string> v = layoutViolations(text);
        CHECK(hasViolation(v, "array member"));
        CHECK(hasViolation(v, "member set"));
    }
    SUBCASE("a nested struct member that carries the group") {
        const std::string text = mutated(header, "struct OitBlendingArray {\n" + kMembers + "};\n#else",
                                         "struct OitBlendingInner {\n    half4 c0;\n    half4 c1;\n    half4 c2;\n    half4 c3;\n    float z0;\n    float z1;\n"
                                         "    float z2;\n    float z3;\n};\nstruct OitBlendingArray {\n    OitBlendingInner n [[raster_order_group(0)]];\n};\n#else");
        const std::vector<std::string> v = layoutViolations(text);
        CHECK(hasViolation(v, "extra struct OitBlendingInner"));
        CHECK(hasViolation(v, "is a struct, not half4/float"));
        CHECK(hasViolation(v, "member set"));
    }
    SUBCASE("a struct defined inside the layout struct") {
        const std::string text = mutated(header, "struct OitBlendingArray {\n" + kMembers + "};\n#else",
                                         "struct OitBlendingArray {\n    struct Rows {\n        half4 c0;\n        float z0;\n    } rows [[raster_order_group(0)]];\n};\n#else");
        const std::vector<std::string> v = layoutViolations(text);
        CHECK(hasViolation(v, "extra struct Rows"));
        CHECK(!v.empty());
    }
    SUBCASE("a member without raster_order_group(0)") {
        const std::vector<std::string> v = layoutViolations(mutated(header, "float z3 [[raster_order_group(0)]];", "float z3;"));
        CHECK(hasViolation(v, "member without raster_order_group(0)"));
    }
    SUBCASE("a member in another raster order group") {
        const std::vector<std::string> v = layoutViolations(mutated(header, "float z2 [[raster_order_group(0)]];", "float z2 [[raster_order_group(1)]];"));
        CHECK(hasViolation(v, "member without raster_order_group(0)"));
    }
    SUBCASE("a dropped member") {
        const std::vector<std::string> v = layoutViolations(mutated(header, "    float z3 [[raster_order_group(0)]];\n", ""));
        CHECK(hasViolation(v, "member set"));
    }
    SUBCASE("a ninth member") {
        const std::vector<std::string> v = layoutViolations(mutated(header, "    float z3 [[raster_order_group(0)]];\n", "    float z3 [[raster_order_group(0)]];\n    float z4 [[raster_order_group(0)]];\n"));
        CHECK(hasViolation(v, "member set"));
    }
    SUBCASE("the real 09b1.d3 control patch (nested struct with arrays) applied to the header") {
        const std::string patch = readFile(sourceDir() / "tools/f16_battery/patches/09b1.d3.patch");
        REQUIRE(!patch.empty());
        const std::vector<std::string> v = layoutViolations(applyPatchFile(header, patch, "src/renderer/oit_layout.h"));
        CHECK(hasViolation(v, "array member in OitBlendingInner"));
        CHECK(hasViolation(v, "extra struct OitBlendingInner"));
        CHECK(hasViolation(v, "is a struct, not half4/float"));
    }
}

TEST_CASE("oit layout pin: negative controls, a second layout or an indexed row in a shader is caught") {
    const Sources real = readShaders();
    REQUIRE(shaderViolations(real).empty());
    const std::string draw = real.at("transparency_draw.metal");

    SUBCASE("a second explicit layout with groups") {
        Sources s = real;
        s["transparency_draw.metal"] = draw + "\nstruct MyBlock {\n    half4 c[4] [[raster_order_group(0)]];\n};\n";
        CHECK(hasViolation(shaderViolations(s), "raster_order_group outside a buffer argument"));
    }
    SUBCASE("an explicit imageblock of another type") {
        Sources s = real;
        s["transparency_draw.metal"] = draw + "\nkernel void k(imageblock<MyBlock, imageblock_layout_explicit> ib) {}\n";
        CHECK(hasViolation(shaderViolations(s), "explicit imageblock of type MyBlock"));
    }
    SUBCASE("an imageblock_data parameter of another type") {
        Sources s = real;
        s["transparency_draw.metal"] = draw + "\nfragment half4 f(MyBlock ib [[imageblock_data]]) { return half4(0.0h); }\n";
        CHECK(hasViolation(shaderViolations(s), "[[imageblock_data]] of type MyBlock"));
    }
    SUBCASE("an indexed row access (the nested array form)") {
        Sources s = real;
        s["transparency_draw.metal"] = draw + "\nhalf4 g(OitBlendingArray ib) { return ib.n.c[0]; }\n";
        CHECK(hasViolation(shaderViolations(s), "an indexed row access"));
    }
    SUBCASE("every shader of the real 09b1.d3 control patch is caught") {
        const std::string patch = readFile(sourceDir() / "tools/f16_battery/patches/09b1.d3.patch");
        REQUIRE(!patch.empty());
        Sources s = real;
        std::vector<std::string> patched;
        static const std::regex section(R"(\+\+\+ b/shaders/(\S+))");
        for (auto it = std::sregex_iterator(patch.begin(), patch.end(), section); it != std::sregex_iterator(); ++it) {
            const std::string file = (*it)[1].str();
            s[file]                = applyPatchFile(real.at(file), patch, "shaders/" + file);
            patched.push_back(file);
        }
        REQUIRE(patched.size() >= 2);
        const std::vector<std::string> v = shaderViolations(s);
        for (const std::string& file : patched) {
            INFO(file);
            CHECK(hasViolation(v, file + ": an indexed row access"));
        }
    }
}
