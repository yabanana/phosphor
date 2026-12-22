#include "core/write_text_file.h"

#include <doctest/doctest.h>

#include <csignal>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/resource.h>

using phosphor::writeTextFile;

namespace {

std::string contentOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

} // namespace

TEST_CASE("RF 33: a file in a missing directory is not written") {
    const auto missing = std::filesystem::temp_directory_path() / "phosphor-rf33-missing";
    std::filesystem::remove_all(missing);
    CHECK_FALSE(writeTextFile(missing / "report.json", "{}"));
}

TEST_CASE("RF 33: the file holds exactly the new text") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor-rf33-complete";
    const std::string longer(6000, 'a');
    CHECK(writeTextFile(path, longer));
    CHECK(contentOf(path) == longer);
    CHECK(writeTextFile(path, "b\n"));
    CHECK(contentOf(path) == "b\n");
    std::filesystem::remove(path);
}

TEST_CASE("RF 33: a file cut short by the size limit is a failure") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor-rf33-short";
    rlimit saved{};
    REQUIRE(getrlimit(RLIMIT_FSIZE, &saved) == 0);
    const rlimit limited{4096, saved.rlim_max};
    const auto handler = std::signal(SIGXFSZ, SIG_IGN);
    REQUIRE(setrlimit(RLIMIT_FSIZE, &limited) == 0);
    // Restore before any assertion: the test output may itself go to a file above the limit.
    const bool written = writeTextFile(path, std::string(6000, 'a'));
    const bool restored = setrlimit(RLIMIT_FSIZE, &saved) == 0;
    std::signal(SIGXFSZ, handler);
    REQUIRE(restored);
    CHECK(std::filesystem::file_size(path) == 4096);
    CHECK_FALSE(written);
    std::filesystem::remove(path);
}
