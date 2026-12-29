// Observer of one parser tree, built into a dylib that exports only phos_obs (two trees can then live in one process:
// every other symbol, weak inline ones included, stays private to its dylib).
#include "options/launch_options.h"
#include "options/option_table.h"
#include "core/capture_signals.h"
#include <bit>
#include <cstdio>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using namespace phosphor;

#ifdef ORACLE
std::string g_hits; // "line:text\x1f" for every rule whose condition held
#endif

namespace {
std::string show(bool v) { return v ? "1" : "0"; }
std::string show(u32 v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(float v) { char b[16]; std::snprintf(b, sizeof b, "%08x", std::bit_cast<u32>(v)); return b; }
std::string show(const std::string& v) { return "'" + v + "'"; }
std::string show(const OitOrder& v) { return std::to_string(int(v.kind)) + "/" + std::to_string(v.seed); }
template <class T> requires std::is_enum_v<T> std::string show(T v) { return std::to_string(int(v)); }
template <class T> std::string show(const std::vector<T>& v) { std::string s = "["; for (const auto& x : v) s += show(x) + ","; return s + "]"; }
template <class T, size_t N> std::string show(const T (&v)[N]) { std::string s = "["; for (const auto& x : v) s += show(x) + ","; return s + "]"; }
template <class T> std::string show(const std::optional<T>& v) { return v ? show(*v) : "none"; }
std::string dump(const LaunchOptions& o) {
    std::string s;
#include FIELDS
    return s;
}
} // namespace

extern "C" __attribute__((visibility("default"))) bool phos_obs(int argc, const char* const* argv, std::string* error,
                                                                std::string* state) {
    static LaunchOptions o; // the parser resets it
    error->clear();
#ifdef ORACLE
    g_hits.clear();
    const bool ok = parseLaunchOptions(argc, argv, o, *error);
    *state = g_hits; // ok == false with an empty list: the line was refused while it was read
#else
    const bool ok = parseLaunchOptions(argc, argv, o, *error);
    if (state) *state = dump(o);
#endif
    return ok;
}
