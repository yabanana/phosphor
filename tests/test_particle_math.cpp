// F16 ticket 30: the shared particle maths (renderer/particle_math.h) -- source-text rules first.
//
// The step contract restricts particle arithmetic to + - *, comparisons, integer operations, exact u32 -> float
// conversion and the correctly rounded square root, and every function of the header must switch floating-point
// contraction off (PHOSPHOR_FP_STRICT is the first statement of its body): on one build two runs are byte-identical even
// with FMA contraction, so only this text check and the MSL compile keep the CPU path strict.

#include <doctest/doctest.h>

#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace std::string_literals;

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash
// continuations).  Newlines are kept, so the code that remains has its original line structure.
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

// The forbidden tokens of the particle path in the CODE of `source`: a `/` operator, and the identifiers exp, pow,
// sin, cos, normalize, length followed by `(`.
std::vector<std::string> forbiddenTokens(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    for (size_t i = 0; i < code.size(); ++i)
        if (code[i] == '/') found.push_back("operator /");
    for (const char* name : {"exp", "pow", "sin", "cos", "normalize", "length"}) {
        const std::string id = name;
        for (size_t at = code.find(id); at != std::string::npos; at = code.find(id, at + 1)) {
            if (at > 0 && isIdentChar(code[at - 1])) continue;
            size_t end = at + id.size();
            if (end < code.size() && isIdentChar(code[end])) continue;
            while (end < code.size() && std::isspace(static_cast<unsigned char>(code[end]))) ++end;
            if (end < code.size() && code[end] == '(') found.push_back(id + "(");
        }
    }
    return found;
}

// Function bodies of `source` (a `{` after a `)` outside any function body) whose first statement is not
// PHOSPHOR_FP_STRICT; `bodies` counts the bodies found.
std::vector<std::string> bodiesWithoutStrict(const std::string& source, size_t& bodies) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> bad;
    bodies = 0;
    int depth = 0;       // braces open inside the current function body (0 = outside any function)
    for (size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '{') {
            if (depth > 0) {
                ++depth;
                continue;
            }
            size_t p = i;
            while (p > 0 && std::isspace(static_cast<unsigned char>(code[p - 1]))) --p;
            if (p == 0 || code[p - 1] != ')') continue; // namespace, struct, initialiser
            ++bodies;
            depth = 1;
            size_t q = i + 1;
            while (q < code.size() && std::isspace(static_cast<unsigned char>(code[q]))) ++q;
            if (code.compare(q, 18, "PHOSPHOR_FP_STRICT") != 0 || (q + 18 < code.size() && isIdentChar(code[q + 18]))) {
                size_t nameEnd = p - 1, open = 1;
                while (nameEnd > 0 && open > 0) {
                    --nameEnd;
                    if (code[nameEnd] == ')') ++open;
                    if (code[nameEnd] == '(') --open;
                }
                size_t nameStart = nameEnd;
                while (nameStart > 0 && isIdentChar(code[nameStart - 1])) --nameStart;
                bad.push_back(code.substr(nameStart, nameEnd - nameStart));
            }
        } else if (code[i] == '}' && depth > 0) {
            --depth;
        }
    }
    return bad;
}

} // namespace

TEST_CASE("F16.3 particle_math.h has no division, exp, pow, sin, cos, normalize or length in its code") {
    // The scanner itself, on test-local strings (the ticket's division-canary, asserted here, not only recorded).
    CHECK_FALSE(forbiddenTokens("float f(float x) { x = x / 2.0f; return x; }").empty());
    CHECK(forbiddenTokens("float f(float x) { // a/b and sin(x) in a comment\n return x; }").empty());
    CHECK(forbiddenTokens("/* a/b, exp(1), pow(2, 3) */ float f(float x) { return x; }").empty());
    CHECK(forbiddenTokens("#include \"renderer/cull_math.h\"\nfloat f(float x) { return x; }").empty());
    CHECK(forbiddenTokens("const char* s = \"a/b\"; float sinSpread(float x) { return x; }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return std::sqrt(x) + sin (x); }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return normalize(x); }").empty());
    CHECK_FALSE(forbiddenTokens("float f(float x) { return std::pow(x, 2.0f); }").empty());

    const auto found = forbiddenTokens(readSource("src/renderer/particle_math.h"));
    CHECK(found.empty());
    for (const auto& token : found) MESSAGE("forbidden token in particle_math.h: " << token);
}

TEST_CASE("F16.3 every function body of particle_math.h starts with PHOSPHOR_FP_STRICT") {
    size_t bodies = 0;
    CHECK(bodiesWithoutStrict("inline float f(float x) { return x * x; }", bodies).size() == 1);
    CHECK(bodies == 1);
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT\n return x * x; }", bodies).empty());
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT_OFF\n return x; }", bodies).size() == 1);
    CHECK(bodiesWithoutStrict("struct S { float a; }; inline float f(float x) { PHOSPHOR_FP_STRICT\n if (x > 0.0f) { x = x * 2.0f; }\n return x; }", bodies).empty());
    CHECK(bodies == 1);
    CHECK(bodiesWithoutStrict("inline float f(float x) { PHOSPHOR_FP_STRICT\n return x; }\ninline float g(float x) { return x; }", bodies) ==
          std::vector<std::string>{"g"});
    CHECK(bodies == 2);

    const auto bad = bodiesWithoutStrict(readSource("src/renderer/particle_math.h"), bodies);
    CHECK(bodies >= 6);
    CHECK(bad.empty());
    for (const auto& name : bad) MESSAGE("function without PHOSPHOR_FP_STRICT in particle_math.h: " << name);
}
