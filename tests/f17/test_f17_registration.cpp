#include <doctest/doctest.h>

TEST_CASE("F17 02: the registration glob counts its files") {
    CHECK(PHOSPHOR_F17_REGISTRATIONS >= 1);
}
