// F17 ticket 07a: source-sites checks of the chain host and its pre-exposure kernel.  Portable doctests (no GPU).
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

const char *const kKernel = "shaders/post_chain.metal";
const char *const kHost = "src/platform/metal/post_f17_chain.cpp";

} // namespace

TEST_CASE("F17 07a: the pre-exposure kernel holds no arithmetic of its own") {
    const std::string text = readSource(kKernel);
    REQUIRE(!text.empty());
    CHECK(countOf(text, "#include \"renderer/post/post_chain_math.h\"") == 1);
    CHECK(countOf(text, "kernel void post_pre_exposure(") == 1);
    CHECK(countOf(text, "postChainPreExposed(") == 1);
    CHECK(countOf(text, "65504") == 0);
    CHECK(countOf(text, "255") == 0);
    CHECK(countOf(text, "clamp(") == 0);
    CHECK(countOf(text, "isnan(") == 0);
}

TEST_CASE("F17 07a: the host goes through the portable rules and the project allocators") {
    const std::string text = readSource(kHost);
    REQUIRE(!text.empty());
    CHECK(countOf(text, "addPostPreExposurePass(") == 1);
    CHECK(countOf(text, "planPostChain(") == 1);
    CHECK(countOf(text, "fillPostChainBlocks(") == 1);
    CHECK(countOf(text, "\"post_pre_exposure\"") == 1);
    CHECK(countOf(text, "dispatchThreadgroups(") == 1);
    CHECK(countOf(text, "frameUploads().allocate(") >= 1);
    CHECK(countOf(text, "addPass(") == 0);
    CHECK(countOf(text, "newTexture(") == 0);
    CHECK(countOf(text, "newBuffer(") == 0);
    CHECK(countOf(text, "MTL4::Compiler") == 0);
    CHECK(countOf(text, "\"Post ") == 0);
}

TEST_CASE("F17 07a: the host wires the five stages and the temporal block") {
    const std::string text = readSource(kHost);
    REQUIRE(!text.empty());
    for (const char *name : {"Dof", "MotionBlur", "Bloom", "DisplayOps", "Fixture"}) {
        INFO(name);
        CHECK(countOf(text, std::string("makePost") + name + "Stage(context_, pipelines_, ") == 1);
    }
    CHECK(countOf(text, "frameBlocks_.temporalParams = ") == 2);
    CHECK(countOf(text, "captureSource(kPostDebugViewQuery)") == 1);
    CHECK(countOf(text, "f17EffectiveDebugView(") == 1);
}
