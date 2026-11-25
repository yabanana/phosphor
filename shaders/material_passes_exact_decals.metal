// F16 ticket 38b2: the exact-decal module.  It compiles shaders/visibility_resolve.metal a fourth time with BOTH the exact maths regions of
// F15.2 (PHOSPHOR_EXACT_MODULE: safe maths, contraction off, precise builtins) AND the decal blocks of ticket 38b1 (PHOSPHOR_DECAL_MODULE),
// in namespace phx_exact_decal, so the kernels are "phx_exact_decal::visibility_resolve" and "phx_exact_decal::visibility_lit_resolve" (the
// copy of material_lighting_guides is unused: the guides kernel runs the fast decal module in every scene).  Feature scenes and every
// material-binning class pipeline resolve here once decals are applied (pipe::forward::withDecals, after inExactModule).
//
// The three other material modules (material_passes, material_passes_exact, material_passes_decals) contain none of this (gate
// 38B2-BASE-AIR).  -fmetal-math-mode=safe is a compiler FLAG (the source pragmas alone are not enough, F15.2): cmake/App.cmake, the
// per-file table of tools/archive_check.sh and the hot-reload builder (src/platform/metal/shader_reloader.cpp) pass it, and the #error
// below turns a forgotten table entry into a build failure instead of a silent fast-maths copy.  The defines and the diagnostic pragma live
// in this file, as in the decal module (tools that recompile every shaders/*.metal pass only the per-file flag).
#if defined(__FAST_MATH__) || defined(__RELAXED_MATH__)
#error "needs -fmetal-math-mode=safe (cmake/App.cmake PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals)"
#endif
#pragma clang diagnostic ignored "-Wmodules-import-nested-redundant"
#define PHOSPHOR_EXACT_MODULE 1
#define PHOSPHOR_DECAL_MODULE 1
#include <metal_stdlib>
namespace phx_exact_decal {
#include "visibility_resolve.metal"
}
