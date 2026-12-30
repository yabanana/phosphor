// F17 ticket 07: source-sites checks of the stage interface header and the five stub stages.  Portable doctests (no GPU).
// Every literal is typed from the ticket, never produced by the code under test.
#include <doctest/doctest.h>

#include <array>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string readSource(const std::string &relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

int countOf(const std::string &text, const std::string &needle) {
    int count = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) {
        ++count;
    }
    return count;
}

const char *const kHeader = "src/platform/metal/post_f17_chain.h";

struct StubFile {
    const char *name;   // N of makePost<N>Stage
    const char *path;
};
const std::array<StubFile, 5> kStubs = {{
    {"Dof", "src/platform/metal/post_f17_dof.cpp"},
    {"MotionBlur", "src/platform/metal/post_f17_motion_blur.cpp"},
    {"Bloom", "src/platform/metal/post_f17_bloom.cpp"},
    {"DisplayOps", "src/platform/metal/post_f17_display_ops.cpp"},
    {"Fixture", "src/platform/metal/post_f17_fixture.cpp"},
}};

} // namespace

TEST_CASE("F17 07: the interface header declares the stage contract of rule R1") {
    const std::string header = readSource(kHeader);
    REQUIRE(!header.empty());
    CHECK(countOf(header, "class PostStage {") == 1);
    CHECK(countOf(header, "virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0;") == 1);
    CHECK(countOf(header, "virtual rg::TextureRef captureSource(u32 signal) const = 0;") == 1);
    CHECK(countOf(header, "u64 temporalParams = 0;") == 2);
    for (const StubFile &stub : kStubs) {
        const std::string decl = std::string("std::unique_ptr<PostStage> makePost") + stub.name +
                                 "Stage(MetalContext &, PipelineCache &, const PostSettings &);";
        CHECK_MESSAGE(countOf(header, decl) == 1, stub.name);
    }
    CHECK(countOf(header, "PostFixtureOutputs *fixtureOut = nullptr;") == 1);
    CHECK(countOf(header, "bool debugViewOnScreen = false;") == 1);
    CHECK(countOf(header, "rg::FrameGraph") == 0);
}

TEST_CASE("F17 07: each stub file defines its own factory once and is never present") {
    std::array<std::string, 5> text;
    for (size_t i = 0; i < kStubs.size(); ++i) {
        text[i] = readSource(kStubs[i].path);
        REQUIRE_MESSAGE(!text[i].empty(), kStubs[i].path);
    }
    int stubFiles = 0;
    for (size_t i = 0; i < kStubs.size(); ++i) {
        const std::string &file = text[i];
        const std::string own = std::string("makePost") + kStubs[i].name + "Stage(MetalContext &";
        CHECK_MESSAGE(countOf(file, own) == 1, kStubs[i].path);
        if (file.find("stub stage, never present") == std::string::npos) {
            continue;
        }
        ++stubFiles;
        CHECK_MESSAGE(countOf(file, "#include \"platform/metal/post_f17_chain.h\"") == 1, kStubs[i].path);
        CHECK_MESSAGE(countOf(file, "return false;") == 1, kStubs[i].path);
        CHECK_MESSAGE(countOf(file, "addPass(") == 0, kStubs[i].path);
        CHECK_MESSAGE(countOf(file, "request(") == 0, kStubs[i].path);
        for (size_t j = 0; j < kStubs.size(); ++j) {
            if (j != i) {
                CHECK_MESSAGE(countOf(file, std::string("makePost") + kStubs[j].name + "Stage(") == 0, kStubs[i].path);
            }
        }
        const std::string name = kStubs[i].name;
        const int throws = (name == "Bloom" || name == "DisplayOps") ? 1 : 0;
        CHECK_MESSAGE(countOf(file, "throw std::runtime_error(") == throws, kStubs[i].path);
        if (name == "Bloom") {
            CHECK(countOf(file, "\"--bloom-dirt: cannot read \"") == 1);
        }
        if (name == "DisplayOps") {
            CHECK(countOf(file, "\"--grade-lut: cannot read \"") == 1);
        }
    }
    MESSAGE("stub files: " << stubFiles);
}
