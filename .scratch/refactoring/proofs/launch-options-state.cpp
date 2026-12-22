// Prints what parseLaunchOptions does with each command line of the given files (one per line, arguments separated by tabs):
// the line, OK or REFUSED <text>, then every LaunchOptions member that differs from its default.  Temporary tool (refactoring 04).
// --check-options instead lists every option of a token file that changes no member, which means the member list misses one.
// members.inc is a copy of L02-parser-order.dump.inc holding only members of the tree under test.
#include "core/launch_options.h"

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

template <class T> std::string text(const T& value) {
    if constexpr (std::is_same_v<T, std::string>) {
        return value;
    } else if constexpr (std::is_floating_point_v<T>) {
        char hex[32];
        std::snprintf(hex, sizeof hex, "%a", static_cast<double>(value));
        return hex;
    } else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
        return std::to_string(static_cast<long long>(value));
    } else if constexpr (requires { value.has_value(); }) {
        return value ? text(*value) : "-";
    } else {
        std::string list;
        for (const auto& item : value) list += text(item) + ',';
        return list;
    }
}

using State = std::vector<std::pair<const char*, std::string>>;

State state([[maybe_unused]] const LaunchOptions& o) {
    State s;
#define P(s, member) s.emplace_back(#member, text(member))
#include "members.inc"
#undef P
    return s;
}

struct Run {
    std::string error; // empty: accepted
    std::string changed;
};

Run parse(const std::string& line) {
    std::vector<std::string> args{"phosphor"};
    size_t begin = 0;
    for (size_t tab; (tab = line.find('\t', begin)) != std::string::npos; begin = tab + 1) args.push_back(line.substr(begin, tab - begin));
    args.push_back(line.substr(begin));
    std::vector<const char*> argv;
    for (const std::string& arg : args) argv.push_back(arg.c_str());

    LaunchOptions options;
    Run run;
    if (parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, options, run.error)) run.error.clear();
    static const State defaults = state(LaunchOptions{});
    const State now = state(options);
    for (size_t i = 0; i < now.size(); ++i)
        if (now[i].second != defaults[i].second) run.changed += std::string(now[i].first) + '=' + now[i].second + '\n';
    return run;
}

} // namespace

int main(int argc, char** argv) {
    const bool check = argc > 1 && std::string_view(argv[1]) == "--check-options";
    std::map<std::string, bool> changes; // --check-options: option -> one of its tokens changed a member
    for (int i = check ? 2 : 1; i < argc; ++i) {
        std::ifstream file(argv[i]);
        if (!file) {
            std::fprintf(stderr, "cannot read %s\n", argv[i]);
            return 2;
        }
        for (std::string line; std::getline(file, line);) {
            const Run run = parse(line);
            if (!check) {
                std::printf("%s\n%s%s\n%s", line.c_str(), run.error.empty() ? "OK" : "REFUSED ", run.error.c_str(), run.changed.c_str());
                continue;
            }
            const std::string option = line.substr(0, line.find('\t'));
            if (run.error != "unknown option " + option) changes[option] |= !run.changed.empty();
        }
    }
    if (!check) return 0;
    int silent = 0;
    for (const auto& [option, changed] : changes) {
        if (!changed) {
            std::printf("%s changes nothing\n", option.c_str());
            ++silent;
        }
    }
    std::printf("%zu options known to the parser, %d change nothing\n", changes.size(), silent);
    return silent ? 1 : 0;
}
