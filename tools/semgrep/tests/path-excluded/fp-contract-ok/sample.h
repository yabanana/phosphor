// Same header but routed through the macro: no finding anywhere in the file.
#pragma once
#if defined(__METAL_VERSION__)
#define PHOSPHOR_FP_STRICT _Pragma("METAL fp contract(off)")
#else
#define PHOSPHOR_FP_STRICT _Pragma("clang fp contract(off)")
#endif
inline float f(float a, float b, float c) {
    PHOSPHOR_FP_STRICT
    // (semgrep --test cannot annotate an ok-only file; tools/test_f16_trap_lint.py scans this file and requires zero findings.)
    #pragma clang fp contract(off)
    return a * b + c;
}
