// L02: order dependence of the REAL parser (parseLaunchOptions, phase/f17 81d38a9ce6b9).  CPU only.
// Domain: the tokens of L02-parser-order.tokens.tsv (every option; flags once, enumerations by all accepted values up to 12,
// otherwise 4 sampled values) taken in pairs of different options, parsed in both orders.
// Property: same state dump and same refusal text.  A trailing unknown option stops the parser right after the loop, so the
// comparison sees the state BEFORE the post-loop implications and refusals, which are a function of that state.
// Negative control: the same option given twice with different values must differ (last one wins).
// Build: compile with -std=c++20 -I<repo>/src against src/core/launch_options*.cpp, src/testbench/*_validation.cpp and
// *_fixture.cpp.  The state dump is a hash of every LaunchOptions member (generated: L02-parser-order.dump.inc).
#include "core/launch_options.h"
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>
using namespace phosphor;
static void P(std::string& s, const std::string& v) { s += v; s += '|'; }
static void P(std::string& s, float v) { char b[32]; std::snprintf(b, 32, "%a|", (double)v); s += b; }
template <class T> requires(std::is_integral_v<T> || std::is_enum_v<T>) void P(std::string& s, T v) { s += std::to_string((long long)v); s += '|'; }
template <class T> void P(std::string& s, const std::optional<T>& v) { if (v) P(s, *v); else s += "-|"; }
template <class T> void P(std::string& s, const std::vector<T>& v) { for (auto& x : v) P(s, x); s += '|'; }
template <class T, size_t N> void P(std::string& s, const T (&v)[N]) { for (auto& x : v) P(s, x); }
static std::string dump(const LaunchOptions& o) {
    std::string s;
#include "L02-parser-order.dump.inc"
    return s;
}
using Token = std::vector<std::string>;
static std::string run(const Token& a, const Token& b) {
    std::vector<const char*> v{"phosphor"};
    for (auto* t : {&a, &b}) for (auto& x : *t) v.push_back(x.c_str());
    v.push_back("--zzz");
    LaunchOptions o; std::string e;
    parseLaunchOptions((int)v.size(), v.data(), 8, o, e);
    return e + "#" + dump(o);
}
int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "L02-parser-order.tokens.tsv");
    std::vector<Token> t;
    for (std::string line; std::getline(in, line);) { Token k; size_t p = line.find('\t'); k.push_back(line.substr(0, p)); if (p != std::string::npos) k.push_back(line.substr(p + 1)); t.push_back(k); }
    size_t pairs = 0; std::set<std::string> bad; size_t ctl = 0, ctlDiffer = 0;
    for (size_t i = 0; i < t.size(); ++i) for (size_t j = i + 1; j < t.size(); ++j) {
        const bool differ = run(t[i], t[j]) != run(t[j], t[i]);
        if (t[i][0] == t[j][0]) { ++ctl; ctlDiffer += differ; continue; }
        ++pairs;
        if (differ) bad.insert(t[i][0] + (t[i].size() > 1 ? " " + t[i][1] : "") + "  x  " + t[j][0] + (t[j].size() > 1 ? " " + t[j][1] : ""));
    }
    std::printf("tokens %zu, pairs %zu, order-dependent %zu\n", t.size(), pairs, bad.size());
    for (auto& b : bad) std::printf("  %s\n", b.c_str());
    std::printf("negative control: %zu of %zu same-option pairs differ\n", ctlDiffer, ctl);
    return ctlDiffer > 0 ? 0 : 1;
}
