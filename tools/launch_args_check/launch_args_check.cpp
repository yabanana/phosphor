// launch_args_check -- feeds argv lists from a JSON file to the real parseLaunchOptions.
//
//   launch_args_check FILE
//
// FILE is {"entries": [{"id": "<text>", "argv": ["<token>", ...]}, ...]}; `argv` holds the application arguments without
// the program name.  For each entry the tool prints `ACCEPT <id>` or `REFUSED <id>: <message>`, preceded by one
// `NOTE <id>: <token> occurs <n> times` line per `--` token that appears more than once, then a summary line.
// Exit 0: nothing refused, 1: at least one refusal, 2: usage error (one line on standard error, nothing on standard
// output).  Portable (no Apple headers).

#include "core/launch_options.h"
#include "testbench/testbench.h"

#include <json.hpp> // nlohmann/json, shipped with tinygltf

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;
using json = nlohmann::json;

namespace {

struct Entry {
    std::string id;
    std::vector<std::string> argv;
};

int usageError(const std::string& file, const std::string& what) {
    std::fprintf(stderr, "launch_args_check: %s: %s\n", file.c_str(), what.c_str());
    return 2;
}

void printUsage() {
    std::fputs(
        "usage: launch_args_check FILE\n"
        "FILE is {\"entries\": [{\"id\": \"<text>\", \"argv\": [\"<token>\", ...]}, ...]}.\n"
        "`argv` holds the application arguments without the program name.\n"
        "Each argv list goes to the real parseLaunchOptions; the tool prints ACCEPT or REFUSED per entry (and a NOTE\n"
        "for a `--` token that occurs more than once). Exit 0: nothing refused, 1: a refusal, 2: usage error.\n"
        "Limit: the tool only reports what the parser does. The parser skips a token that does not start with `--`\n"
        "(so a stray token is accepted), and only the parser is checked: a combination that the engine refuses later,\n"
        "from the capabilities of the device, is not seen.\n",
        stderr);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        printUsage();
        return 2;
    }
    const std::string file = argv[1];
    std::ifstream in(file, std::ios::binary);
    if (!in) return usageError(file, "cannot open");
    std::ostringstream ss;
    ss << in.rdbuf();

    json doc;
    try {
        doc = json::parse(ss.str());
    } catch (const json::exception&) {
        return usageError(file, "not JSON");
    }
    if (!doc.is_object() || !doc.contains("entries") || !doc["entries"].is_array())
        return usageError(file, "no array \"entries\"");

    std::vector<Entry> entries;
    for (size_t i = 0; i < doc["entries"].size(); ++i) {
        const json& e = doc["entries"][i];
        if (!e.is_object() || !e.contains("id") || !e["id"].is_string())
            return usageError(file, "entry " + std::to_string(i) + ": id must be a string");
        bool ok = e.contains("argv") && e["argv"].is_array();
        if (ok)
            for (const json& t : e["argv"])
                if (!t.is_string()) ok = false;
        if (!ok) return usageError(file, "entry " + std::to_string(i) + ": argv must be an array of strings");
        Entry entry;
        entry.id = e["id"].get<std::string>();
        for (const json& t : e["argv"]) entry.argv.push_back(t.get<std::string>());
        entries.push_back(std::move(entry));
    }

    int refused = 0;
    for (const Entry& entry : entries) {
        // Repeated `--` tokens, in order of first occurrence.
        std::vector<std::pair<std::string, int>> counts;
        for (const std::string& t : entry.argv) {
            if (!t.starts_with("--")) continue;
            bool found = false;
            for (auto& c : counts)
                if (c.first == t) {
                    ++c.second;
                    found = true;
                    break;
                }
            if (!found) counts.emplace_back(t, 1);
        }
        for (const auto& c : counts)
            if (c.second > 1) std::printf("NOTE %s: %s occurs %d times\n", entry.id.c_str(), c.first.c_str(), c.second);

        std::vector<const char*> args;
        args.push_back("phosphor");
        for (const std::string& t : entry.argv) args.push_back(t.c_str());
        std::string error;
        LaunchOptions options;
        const bool ok = parseLaunchOptions(static_cast<int>(args.size()), args.data(), testBenchCount(), options, error);
        if (ok) {
            std::printf("ACCEPT %s\n", entry.id.c_str());
        } else {
            ++refused;
            std::printf("REFUSED %s: %s\n", entry.id.c_str(), error.empty() ? "no message from the parser" : error.c_str());
        }
    }
    std::printf("launch args: %zu entries, %d refused\n", entries.size(), refused);
    return refused == 0 ? 0 : 1;
}
