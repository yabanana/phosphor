// Parity of a candidate option parser with the parser of a start commit: bool, error text and every member of LaunchOptions,
// also after a refusal.  Each parser is a dylib (build.sh) loaded RTLD_LOCAL; see README.md.
//
// usage: parity base.dylib candidate.dylib oracle.dylib facts.tsv cases.tsv tests.argv
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using Line = std::vector<std::string>;
using Obs  = bool (*)(int, const char* const*, std::string*, std::string*);

static Obs load(const char* path) {
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "%s\n", dlerror()); std::exit(2); }
    return reinterpret_cast<Obs>(dlsym(h, "phos_obs"));
}
static Obs g_base, g_cand, g_oracle;

struct Result { bool ok; std::string error, state; };
static Result run(Obs f, const Line& line) {
    std::vector<const char*> argv{"phosphor"};
    for (const auto& a : line) argv.push_back(a.c_str());
    Result r;
    r.ok = f(int(argv.size()), argv.data(), &r.error, &r.state);
    return r;
}

struct Count { long lines = 0, accepted = 0, refused = 0, outcome = 0, stateOnly = 0; std::string example; };
static std::map<std::string, Count> g_counts;
static std::vector<std::string> g_order;

static std::string joined(const Line& l) { std::string s; for (const auto& a : l) s += (a.empty() ? "''" : a) + " "; return s; }

static void compare(const std::string& cls, const Line& line) {
    if (!g_counts.count(cls)) g_order.push_back(cls);
    Count& c = g_counts[cls];
    const Result b = run(g_base, line), n = run(g_cand, line);
    ++c.lines;
    ++(b.ok ? c.accepted : c.refused);
    const bool outcome = b.ok != n.ok || b.error != n.error;
    if (!outcome && b.state == n.state) return;
    ++(outcome ? c.outcome : c.stateOnly);
    if (c.example.empty()) c.example = joined(line) + "\n      base: " + (b.ok ? "accepted" : b.error) + "\n      cand: " + (n.ok ? "accepted" : n.error);
}

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> v;
    size_t at = 0, next;
    while ((next = s.find(sep, at)) != std::string::npos) { v.push_back(s.substr(at, next - at)); at = next + 1; }
    v.push_back(s.substr(at));
    return v;
}

int main(int argc, char** argv) {
    if (argc != 7) { std::fputs("usage: parity base cand oracle facts.tsv cases.tsv tests.argv\n", stderr); return 2; }
    g_base = load(argv[1]); g_cand = load(argv[2]); g_oracle = load(argv[3]);

    // 1. the command lines of the existing tests (recorded by logger.cpp)
    {
        std::ifstream in(argv[6], std::ios::binary);
        std::string record;
        while (std::getline(in, record, '\x1e')) {
            Line l = split(record, '\x1f');
            l.pop_back();
            compare("tests", l);
        }
    }

    // The counterexample: the two captures and --offscreen without --frames, in the six orders, refuse the
    // pair of captures first.
    long counterexampleWrong = 0;
    {
        const Line parts[3] = {{"--capture", "a.png"}, {"--capture-sequence", "out"}, {"--offscreen"}};
        const int orders[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        for (const auto& order : orders) {
            Line l;
            for (int i : order) l.insert(l.end(), parts[i].begin(), parts[i].end());
            compare("captures-offscreen", l);
            const Result n = run(g_cand, l);
            if (n.ok || n.error != "Choose --capture or --capture-sequence, not both") ++counterexampleWrong;
        }
    }

    // 2. the lines of model.py, and the check of the model against the oracle
    std::vector<Line> words; // one written option each
    long modelChecked = 0, modelWrong = 0, parseStage = 0, unfaithful = 0, tableRows = 0;
    std::string modelExample;
    {
        std::ifstream in(argv[5], std::ios::binary);
        std::string record;
        while (std::getline(in, record, '\x1e')) {
            Line f = split(record, '\x1f');
            const std::string cls = f[0], tag = f[1];
            const Line line(f.begin() + 2, f.end());
            compare(cls, line);
            if (cls == "domain") words.push_back(line);
            if (cls == "named-source") continue;
            const Result o = run(g_oracle, line);
            if (cls == "domain") { // every word of the model is one the parser reads
                if (!o.ok && o.state.empty()) { ++parseStage; std::printf("model word not read: %s\n", joined(line).c_str()); }
                continue;
            }
            std::multiset<long> hit, said;
            std::string first; // the oracle's first record must be the refusal of the parser itself
            for (const auto& h : split(o.state, '\x1f')) if (!h.empty()) { hit.insert(std::stol(h)); if (first.empty()) first = h.substr(h.find(':') + 1); }
            const Result base = run(g_base, line);
            if (base.ok != first.empty() && (o.ok || !o.state.empty())) ++unfaithful;
            else if (!first.empty() && base.error != first) ++unfaithful;
            if (!tag.empty()) for (const auto& k : split(tag, ',')) said.insert(std::stol(k));
            if (cls == "truth-table") { // the tag says whether this one rule holds
                if (tag.empty()) continue;
                const auto at = tag.find(':');
                ++tableRows;
                if ((hit.count(std::stol(tag.substr(0, at))) != 0) != (tag.substr(at + 1) == "1")) {
                    ++modelWrong;
                    if (modelWrong <= 5) modelExample += "  " + joined(line) + "table " + tag + " oracle " + o.state + "\n";
                }
                continue;
            }
            ++modelChecked;
            if (hit != said || (!o.ok && o.state.empty())) {
                ++modelWrong;
                if (modelWrong <= 5) modelExample += "  " + joined(line) + "model {" + tag + "} oracle " + o.state + "\n";
            }
        }
    }

    // 3. every row: the words it accepts, every word of a pool (parse errors), and a missing value
    std::vector<std::string> pool{"", "0", "1", "2", "3", "4", "5", "8", "16", "24", "64", "100", "128", "255", "256", "1024", "8193", "65536", "1048576",
                                  "16777217", "4294967295", "4294967296", "-1", "+1", " 1", "1x", "0.5", "1.5", "-0.5", "1e99", "nan", "inf", "x", "off",
                                  "on", "--frames", "-x", "file", "scene.gltf", "a,b", "64x64", "640x480", "4x4x4", "1,2,3", "30,20", "shuffle:0", "shuffle:7"};
    std::vector<std::string> rowNames;
    std::map<std::string, std::string> value;
    {
        std::ifstream in(argv[4]);
        std::string record;
        while (std::getline(in, record)) {
            const auto f = split(record, '\t');
            if (f[0] == "row") { rowNames.push_back(f[1]); value[f[1]] = f[2]; for (const auto& w : split(f[2], '|')) if (!w.empty()) pool.push_back(w); }
            else if (f[0] == "signal" || f[0] == "material" || f[0] == "reflection" || f[0] == "lighting") pool.push_back(f[1]);
        }
    }
    {
        const std::set<std::string> once(pool.begin(), pool.end());
        pool.assign(once.begin(), once.end());
    }
    std::set<Line> known(words.begin(), words.end());
    std::vector<std::string> noWord;
    for (const auto& name : rowNames) {
        int taken = 0;
        for (const auto& w : words) taken += w[0] == name;
        if (value[name].empty()) {
            compare("row-words", {name});
            if (!taken && known.insert({name}).second) words.push_back({name});
            continue;
        }
        compare("row-words", {name}); // the value is missing
        for (const auto& w : pool) {
            const Line l{name, w};
            compare("row-words", l);
            const Result o = run(g_oracle, l);
            if (taken < 2 && (o.ok || !o.state.empty()) && known.insert(l).second) { words.push_back(l); ++taken; }
        }
        if (!taken) noWord.push_back(name);
    }
    compare("row-words", {"--no-such-option"});
    compare("row-words", {"-NSDocumentRevisionsDebugMode", "YES"});

    // 4. ordered pairs of accepted options (an option with itself included), and a refused word before and after a broken rule
    for (const auto& a : words)
        for (const auto& b : words) {
            Line l = a;
            l.insert(l.end(), b.begin(), b.end());
            compare("ordered-pairs", l);
        }
    for (const auto& name : rowNames) {
        if (value[name].empty()) continue;
        compare("parse-before-rule", {"--offscreen", name, "1x"});
        compare("parse-before-rule", {name, "1x", "--offscreen"});
    }

    long differences = 0;
    std::printf("%-20s %10s %10s %10s %10s %10s\n", "class", "lines", "accepted", "refused", "outcome!=", "state!=");
    for (const auto& cls : g_order) {
        const Count& c = g_counts[cls];
        std::printf("%-20s %10ld %10ld %10ld %10ld %10ld\n", cls.c_str(), c.lines, c.accepted, c.refused, c.outcome, c.stateOnly);
        differences += c.outcome + c.stateOnly;
    }
    for (const auto& cls : g_order)
        if (!g_counts[cls].example.empty()) std::printf("first difference in %s:\n  %s\n", cls.c_str(), g_counts[cls].example.c_str());
    std::printf("rows %zu, accepted words for the ordered pairs %zu, rows without a word in the pool: %zu", rowNames.size(), words.size(), noWord.size());
    for (const auto& n : noWord) std::printf(" %s", n.c_str());
    std::printf("\nmodel against oracle: %ld lines, %ld wrong, %ld model words not read\n%s", modelChecked, modelWrong, parseStage, modelExample.c_str());
    std::printf("lines where the oracle's first record is not the refusal of the base parser: %ld\n", unfaithful);
    std::printf("truth-table rows checked against the oracle: %ld\n", tableRows);
    std::printf("captures-offscreen orders where the candidate does not refuse the two captures first: %ld\n", counterexampleWrong);
    if (!modelChecked || !tableRows || !g_counts["tests"].lines) {
        std::fputs("no result: the cases or the command lines of the tests are missing\n", stderr);
        return 2;
    }
    std::printf("DIFFERENCES %ld\n", differences);
    return differences || modelWrong || parseStage || unfaithful || counterexampleWrong ? 1 : 0;
}
