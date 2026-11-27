// F16 tickets 38b1 / 38c: the decal module.  It compiles shaders/visibility_resolve.metal a second time, with PHOSPHOR_DECAL_MODULE defined, in
// namespace phx_decal, so the kernels are "phx_decal::visibility_resolve", "phx_decal::visibility_lit_resolve" and
// "phx_decal::material_lighting_guides" (the module also holds unused copies of the other kernels of the file: library bytes only, as
// the exact module).  The namespace keeps the inline functions of this copy apart from the base module's same-named, differently
// compiled copies at link time (the pattern of material_passes_exact.metal).
//
// Since ticket 38c it also compiles shaders/forward.metal (the indexed forward reference, whose forward_surface.inc stages carry the
// ticket's site blocks) so the overflow fallback and the DI receivers take vertex AND fragment from this module
// (phx_decal::forward_surface_vs, phx_decal::forward_surface_[lit_]fs, phx_decal::forward_di_receiver_*, and their _vc twins; F7 / F8: one
// module per pipeline), and a copy of ticket 13a's skip vertex stage (shaders/forward_overflow_skip.inc, instantiated twice:
// phx_decal::forward_surface_tskip_vs[_vc] with the stage structs SurfaceVertexOutTskip / SurfaceVertexOutVCTskip, the interface is matched
// by member) so the overflow-skip twin of a decorated pipeline is a one-module pipeline too.  The other forward entry points (forward_vs,
// forward_fs, the shadow receivers) are unused copies (library bytes only).  The exact-decal module does not change: the overflow
// fragments are fast-maths code in every scene.
//
// The base module (material_passes.metal) and the exact module (material_passes_exact.metal) contain NO decal code: every decal
// statement of material_shading.h, visibility_resolve.metal and forward_surface.inc sits in an `#ifdef PHOSPHOR_DECAL_MODULE` block that
// only this file enables, so their token stream, and their AIR, is byte-identical to the tree without decals (gate 38B1-BASE-AIR).  The
// pipelines of this module are requested through pipe::forward::withDecals only, with the function constant DECALS = 1 (reserved 29).
//
// Compiled by cmake/App.cmake with the common flags (fast maths), like the base module; no per-module flag exists.  The define and the
// diagnostic pragma live in this file because tools/archive_check.sh and the hot-reload library builder recompile every shaders/*.metal
// with the common flags only: a module that needed extra flags would fail there (without the pragma the nested #include <metal_stdlib>
// is an error by default).
#pragma clang diagnostic ignored "-Wmodules-import-nested-redundant"
#define PHOSPHOR_DECAL_MODULE 1
#include <metal_stdlib>
namespace phx_decal {
#include "forward.metal"
#include "renderer/transparent_candidates.h"
#define SFV_VC 0
#define SFV_OUT SurfaceVertexOutTskip
#define SFV_NAME(x) x
#include "forward_overflow_skip.inc"
#undef SFV_VC
#undef SFV_OUT
#undef SFV_NAME
#define SFV_VC 1
#define SFV_OUT SurfaceVertexOutVCTskip
#define SFV_NAME(x) x##_vc
#include "forward_overflow_skip.inc"
#undef SFV_VC
#undef SFV_OUT
#undef SFV_NAME
#include "visibility_resolve.metal"
}
