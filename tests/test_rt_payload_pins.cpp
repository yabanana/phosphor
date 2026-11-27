// F16 ticket 44b (inherited defect D03): portable doctests of the RT payload size claims.  No shader or source text calls a payload
// "124-byte" any more, and ticket 02's two MSL size pins stay in shaders/rt_common.h (MSL headers compile only on macOS, so the pins are
// checked here as text).  Standard C++ and doctest only.
#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

size_t lineCount(const std::string& text, const std::string& line) {
    size_t n = 0;
    const std::vector<std::string> lines = linesOf(text);
    for (const std::string& l : lines)
        if (l == line) ++n;
    return n;
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    std::string out = text;
    out.replace(at, from.size(), to);
    return out;
}

// Removes the first line that starts with `prefix`, with its line end.
std::string eraseLineStartingWith(const std::string& text, const std::string& prefix) {
    const std::string needle = "\n" + prefix;
    const size_t found = text.find(needle);
    REQUIRE(found != std::string::npos);
    const size_t begin = found + 1u;
    size_t end = text.find('\n', begin);
    end = end == std::string::npos ? text.size() : end + 1u;
    std::string out = text;
    out.erase(begin, end - begin);
    return out;
}

bool mentions(const std::string& text) {
    return text.find("124-byte") != std::string::npos;
}

size_t linesStartingWith(const std::string& text, const std::string& prefix) {
    size_t n = 0;
    const std::vector<std::string> lines = linesOf(text);
    for (const std::string& l : lines)
        if (l.compare(0, prefix.size(), prefix) == 0) ++n;
    return n;
}

bool payloadPinsHold(const std::string& text) {
    return lineCount(text, "static_assert(sizeof(RtPayloadLite) == 16, \"RtPayloadLite layout\");") == 1u &&
           linesStartingWith(text, "static_assert(sizeof(RtPayload) == 128, ") == 1u;
}

} // namespace

TEST_CASE("F16 44b: no file under shaders/ or src/ calls a payload 124-byte") {
    const std::filesystem::path root(PHOSPHOR_SOURCE_DIR);
    size_t scanned = 0;
    std::vector<std::string> recorded;
    std::vector<std::string> offenders;
    for (const char* tree : {"shaders", "src"}) {
        const std::filesystem::path top = root / tree;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(top)) {
            if (!entry.is_regular_file()) continue;
            ++scanned;
            const std::string relative = entry.path().lexically_relative(root).generic_string();
            recorded.push_back(relative);
            std::ifstream in(entry.path(), std::ios::binary);
            std::stringstream text;
            text << in.rdbuf();
            if (mentions(text.str())) offenders.push_back(relative);
        }
    }
    std::string joined;
    for (const std::string& path : offenders) {
        joined.append(path);
        joined.push_back(' ');
    }
    CAPTURE(joined);
    CHECK(offenders.empty());
    CHECK(scanned >= 500u);
    CHECK(std::find(recorded.begin(), recorded.end(), "shaders/rt_common.h") != recorded.end());
    CHECK(std::find(recorded.begin(), recorded.end(), "src/renderer/material_support.cpp") != recorded.end());

    // Canaries through the same predicate.
    const std::string reflections = readSource("shaders/reflections.metal");
    CHECK(mentions(reflections + "\n// a 124-byte payload\n"));
    CHECK(mentions("#define PAYLOAD_NOTE \"124-byte\"\n"));
    CHECK_FALSE(mentions(reflections));
}

TEST_CASE("F16 44b: ticket 02's RT payload size pins stay in shaders/rt_common.h") {
    const std::string header = readSource("shaders/rt_common.h");
    CHECK(payloadPinsHold(header));
    const std::string liteChanged = replaceOnce(header, "sizeof(RtPayloadLite) == 16", "sizeof(RtPayloadLite) == 20");
    CHECK_FALSE(payloadPinsHold(liteChanged));
    const std::string withoutFull = eraseLineStartingWith(header, "static_assert(sizeof(RtPayload) == 128, ");
    CHECK_FALSE(payloadPinsHold(withoutFull));
}
