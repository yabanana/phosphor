// F16 ticket 31a: particle pool kernels, step control, particle rigs and the CLI (portable doctests, no GPU).

#include <doctest/doctest.h>

#include "core/launch_options.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Whether `text` defines the macro `name` (`#define NAME`, any spacing).
bool definesMacro(const std::string& text, const std::string& name) {
    const std::regex pattern("^[ \\t]*#[ \\t]*define[ \\t]+" + name + "\\b");
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line))
        if (std::regex_search(line, pattern)) return true;
    return false;
}

// Files of src/ and shaders/ (headers, sources, shaders) that define `name`, as paths relative to the source directory.
std::vector<std::string> definitionSites(const std::string& name) {
    std::vector<std::string> sites;
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    for (const char* dir : {"src", "shaders"}) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root / dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string ext = entry.path().extension().string();
            if (ext != ".h" && ext != ".hpp" && ext != ".inc" && ext != ".cpp" && ext != ".mm" && ext != ".metal") continue;
            if (definesMacro(readFile(entry.path()), name)) sites.push_back(std::filesystem::relative(entry.path(), root).generic_string());
        }
    }
    std::sort(sites.begin(), sites.end());
    return sites;
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

} // namespace

TEST_CASE("F31a W4-R4: PHOSPHOR_FP_STRICT and PHOSPHOR_FP_CONTRACT_OFF are defined in renderer/fp_strict.h only") {
    // The scanner can fail: a canary definition is found, a mention in a comment or a use is not.
    CHECK(definesMacro("#define PHOSPHOR_FP_STRICT _Pragma(\"x\")\n", "PHOSPHOR_FP_STRICT"));
    CHECK(definesMacro("  #  define PHOSPHOR_FP_CONTRACT_OFF\n", "PHOSPHOR_FP_CONTRACT_OFF"));
    CHECK_FALSE(definesMacro("// #define PHOSPHOR_FP_STRICT\n    PHOSPHOR_FP_STRICT\n", "PHOSPHOR_FP_STRICT"));
    CHECK_FALSE(definesMacro("#define PHOSPHOR_FP_STRICT_OFF 1\n", "PHOSPHOR_FP_STRICT"));

    CHECK(definitionSites("PHOSPHOR_FP_STRICT") == std::vector<std::string>{"src/renderer/fp_strict.h"});
    CHECK(definitionSites("PHOSPHOR_FP_CONTRACT_OFF") == std::vector<std::string>{"src/renderer/fp_strict.h"});

    // transform_math.h uses the contraction-only macro (the pragma it has had since F5) and never names the strict one.
    const std::string transform = readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "src/renderer/transform_math.h");
    REQUIRE_FALSE(transform.empty());
    CHECK(transform.find("PHOSPHOR_FP_STRICT") == std::string::npos);
    CHECK(transform.find("PHOSPHOR_FP_CONTRACT_OFF") != std::string::npos);
    CHECK(transform.find("renderer/fp_strict.h") != std::string::npos);
}

TEST_CASE("F31a the launcher accepts the particle rigs") {
    for (const char* rig : {"particles-pool", "particles-pool-late", "particles-budget/n=1048576"}) {
        CAPTURE(rig);
        LaunchOptions options;
        std::string error;
        const bool ok = parseArgs({"--scene", "procedural", "--bench", "2", "--material-scenario", rig, "--render-path", "visibility",
                                   "--geometry-path", "mesh", "--frames", "8"},
                                  options, error);
        CHECK_MESSAGE(ok, error);
    }
}
