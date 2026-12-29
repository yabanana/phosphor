// Records the command line of every parseLaunchOptions call of the existing tests, then runs the parser.
#include "options/launch_options.h"
#include <cstdio>
#include <cstdlib>

namespace phosphor {
bool parseLaunchOptionsReal(int argc, const char* const* argv, LaunchOptions& out, std::string& error);
bool parseLaunchOptions(int argc, const char* const* argv, LaunchOptions& out, std::string& error) {
    static std::FILE* log = std::fopen(std::getenv("PARSER_LOG"), "wb");
    for (int i = 1; i < argc; ++i) { std::fputs(argv[i], log); std::fputc('\x1f', log); }
    std::fputc('\x1e', log);
    std::fflush(log);
    return parseLaunchOptionsReal(argc, argv, out, error);
}
} // namespace phosphor
