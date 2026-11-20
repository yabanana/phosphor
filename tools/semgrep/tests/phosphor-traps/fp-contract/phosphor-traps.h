// Shared with MSL, uses the raw pragma without the strict macro.
#pragma once
inline float f(float a, float b, float c) {
    // ruleid: msl-header-fp-contract-without-strict-macro
    #pragma clang fp contract(off)
    return a * b + c;
}
