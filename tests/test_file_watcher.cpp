#include "core/file_watcher.h"
#include "core/process.h"

#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace phosphor;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(bool create = true) {
        static int counter = 0;
        path = fs::temp_directory_path() /
               ("phosphor_fw_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
        std::error_code ec;
        fs::remove_all(path, ec);
        if (create) fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&)            = delete;
    TempDir& operator=(const TempDir&) = delete;
    [[nodiscard]] std::string str() const { return path.string(); }
};

void writeFile(const fs::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << content;
}

using Names = std::vector<std::string>;

} // namespace

TEST_CASE("FileWatcher: the files present at the start are no change") {
    TempDir d;
    writeFile(d.path / "a.metal", "x");
    FileWatcher w(d.str(), {".metal"});
    CHECK(w.poll().empty());
}

TEST_CASE("FileWatcher: added, modified (size), modified (mtime), removed") {
    TempDir d;
    FileWatcher w(d.str(), {".metal", ".h"});

    writeFile(d.path / "b.metal", "1");
    writeFile(d.path / "a.h", "1");
    CHECK(w.poll() == Names{"a.h", "b.metal"}); // sorted
    CHECK(w.poll().empty());

    writeFile(d.path / "b.metal", "12345"); // size change
    CHECK(w.poll() == Names{"b.metal"});
    CHECK(w.poll().empty());

    // Same size, explicit mtime bump.
    const auto t = fs::last_write_time(d.path / "a.h");
    fs::last_write_time(d.path / "a.h", t + std::chrono::seconds(10));
    CHECK(w.poll() == Names{"a.h"});
    CHECK(w.poll().empty());

    fs::remove(d.path / "b.metal");
    CHECK(w.poll() == Names{"b.metal"});
    CHECK(w.poll().empty());
}

TEST_CASE("FileWatcher: extension filter, only regular files") {
    TempDir d;
    FileWatcher w(d.str(), {".metal"});

    writeFile(d.path / "x.txt", "1");
    writeFile(d.path / "y.METAL", "1"); // case-sensitive
    writeFile(d.path / "metal", "1");
    fs::create_directories(d.path / "sub.metal"); // directory with matching name
    CHECK(w.poll().empty());

    writeFile(d.path / "ok.metal", "1");
    CHECK(w.poll() == Names{"ok.metal"});
}

TEST_CASE("rf.62.watcher_sees_subdirectories") {
    TempDir d;
    fs::create_directories(d.path / "sub");
    FileWatcher w(d.str(), {".metal"});

    writeFile(d.path / "sub" / "z.metal", "1");
    CHECK(w.poll() == Names{"sub/z.metal"});

    // An editor's save: a temporary file renamed over the source is one change.
    writeFile(d.path / "sub" / "z.metal.tmp", "12");
    fs::rename(d.path / "sub" / "z.metal.tmp", d.path / "sub" / "z.metal");
    CHECK(w.poll() == Names{"sub/z.metal"});
    CHECK(w.poll().empty());
}

TEST_CASE("FileWatcher: an unreadable subdirectory is no change") {
    TempDir d;
    fs::create_directories(d.path / "sub");
    writeFile(d.path / "a.metal", "1");
    writeFile(d.path / "sub" / "b.metal", "1");
    FileWatcher w(d.str(), {".metal"});

    fs::permissions(d.path / "sub", fs::perms::none);
    CHECK(w.poll().empty());
    FileWatcher late(d.str(), {".metal"}); // no baseline: the files count as added when they can be read
    fs::permissions(d.path / "sub", fs::perms::owner_all);
    CHECK(w.poll().empty());
    CHECK(late.poll() == Names{"a.metal", "sub/b.metal"});
}

TEST_CASE("FileWatcher: missing directory") {
    TempDir d(false); // not created
    FileWatcher w(d.str(), {".metal"});
    CHECK(w.poll().empty());

    fs::create_directories(d.path);
    writeFile(d.path / "late.metal", "1");
    CHECK(w.poll() == Names{"late.metal"});
}

TEST_CASE("runProcess: output and exit code") {
    const ProcessResult r = runProcess({"/bin/sh", "-c", "echo out; echo err 1>&2; exit 3"});
    CHECK(r.exitCode == 3);
    CHECK(r.output.find("out") != std::string::npos);
    CHECK(r.output.find("err") != std::string::npos);
}

TEST_CASE("runProcess: success, PATH lookup, no shell") {
    CHECK(runProcess({"true"}).exitCode == 0);
    const ProcessResult r = runProcess({"echo", "a;b $HOME"});
    CHECK(r.exitCode == 0);
    CHECK(r.output == "a;b $HOME\n");
}

TEST_CASE("runProcess: nonexistent program fails") {
    // -1 (spawn failed) or 127 (child exec failed) depending on the libc.
    const ProcessResult r = runProcess({"phosphor-no-such-program-xyz"});
    CHECK(r.exitCode != 0);
    CHECK(runProcess({}).exitCode == -1);
}

TEST_CASE("runProcess: killed by signal") {
    const ProcessResult r = runProcess({"/bin/sh", "-c", "kill -9 $$"});
    CHECK(r.exitCode == 128 + 9);
}

TEST_CASE("runProcess: large output does not deadlock") {
    const ProcessResult r = runProcess({"/bin/sh", "-c", "yes 0123456789abcdef 2>/dev/null | head -n 200000"});
    CHECK(r.exitCode == 0);
    CHECK(r.output.size() == 200000u * 17u);
}
