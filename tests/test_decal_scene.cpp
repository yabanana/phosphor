#include <doctest/doctest.h>
#include <fstream>
#include <sstream>
#include <string>

// F16 ticket 36: registration check.  The decal table source must be part of phosphor_core and the shared maths header must exist.
TEST_CASE("36 decal_scene.cpp is in the phosphor_core list and decal_math.h exists") {
    const std::string root = PHOSPHOR_SOURCE_DIR;
    std::ifstream cmake(root + "/CMakeLists.txt");
    REQUIRE(cmake.good());
    std::stringstream text;
    text << cmake.rdbuf();
    CHECK(text.str().find("src/renderer/decal_scene.cpp") != std::string::npos);
    std::ifstream header(root + "/src/renderer/decal_math.h");
    CHECK(header.good());
}
