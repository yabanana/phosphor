#include "core/write_file.h"

#include <doctest/doctest.h>

#include <csignal>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace phosphor;

namespace {

std::string contentOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

/// Runs `write` with the file size limited to 4096 bytes, as on a full disk.
template <class Write>
bool writeWithSizeLimit(Write write) {
    rlimit saved{};
    REQUIRE(getrlimit(RLIMIT_FSIZE, &saved) == 0);
    const rlimit limited{4096, saved.rlim_max};
    const auto handler = std::signal(SIGXFSZ, SIG_IGN);
    REQUIRE(setrlimit(RLIMIT_FSIZE, &limited) == 0);
    // Restore before any assertion: the test output may itself go to a file above the limit.
    const bool written = write();
    const bool restored = setrlimit(RLIMIT_FSIZE, &saved) == 0;
    std::signal(SIGXFSZ, handler);
    REQUIRE(restored);
    return written;
}

} // namespace

TEST_CASE("RF 33: a file in a missing directory is not written") {
    const auto missing = std::filesystem::temp_directory_path() / "phosphor-rf33-missing";
    std::filesystem::remove_all(missing);
    CHECK_FALSE(writeFile(missing / "report.json", "{}"));
}

TEST_CASE("RF 33: the file holds exactly the new bytes") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor-rf33-complete";
    const std::string longer(6000, 'a');
    CHECK(writeFile(path, longer));
    CHECK(contentOf(path) == longer);
    CHECK(writeFile(path, "b\n"));
    CHECK(contentOf(path) == "b\n");
    std::filesystem::remove(path);
}

TEST_CASE("RF 33: a file cut short by the size limit is a failure") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor-rf33-short";
    CHECK_FALSE(writeWithSizeLimit([&] { return writeFile(path, std::string(6000, 'a')); }));
    CHECK(std::filesystem::file_size(path) == 4096);
    std::filesystem::remove(path);
}

TEST_CASE("RF 33: a PNG cut short by the size limit is a failure") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor-rf33-short.png";
    std::vector<u8> noise(64 * 64 * 4); // does not compress below the limit
    u32 state = 1;
    for (u8& byte : noise) byte = static_cast<u8>((state = state * 1664525u + 1013904223u) >> 24);
    CHECK(writePng(path, 64, 64, noise.data()));
    CHECK(contentOf(path).starts_with("\x89PNG"));
    CHECK_FALSE(writeWithSizeLimit([&] { return writePng(path, 64, 64, noise.data()); }));
    CHECK(std::filesystem::file_size(path) == 4096);
    std::filesystem::remove(path);
}
