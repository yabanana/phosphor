#include <doctest/doctest.h>

#include "support/source_text.h"

#include <stdexcept>

using namespace phosphor::test::source;

TEST_CASE("rf.02.strip_reference: comments, literals and preprocessor lines are removed, newlines of comments stay") {
    const std::string sample = "#include <x>\n"
                               "#define TWICE(a) \\\n    ((a) * 2)\n"
                               "int a; // tail \"q\"\n"
                               "/* block\n   two */int b;\n"
                               "const char* s = \"// not a comment \\\" still\";\n"
                               "char c = '\\'';\n"
                               "  #pragma once\n"
                               "int d;\n";
    const std::string expected = "\n\nint a; \n\n int b;\nconst char* s =  ;\nchar c =  ;\n  \nint d;\n";
    CHECK(stripNonCode(sample) == expected);
}

TEST_CASE("rf.02.missing_file: a missing or empty file throws, so that a negative scan cannot pass on nothing") {
    CHECK_THROWS_AS((void)read("tests/support/no_such_file.h"), std::runtime_error);
    CHECK_THROWS_AS((void)read("/dev/null"), std::runtime_error);
}
