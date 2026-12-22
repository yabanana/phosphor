// transparency_lit_fs, the lit fragment of the "Transparency" pass without a sun shadow: the fragment of the mesh draw
// (transparency_object / transparency_mesh, shaders/transparency_draw.metal) and of the indexed draw (transparency_vs).
// shadeSurface hands the transmitted weight of a Transparency-pass fragment to the row (material_shading.h).
#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "material_shading.h"
#pragma clang diagnostic pop
#include "transparency_shading.h"

#define TL_ENTRY transparency_lit_fs
#include "transparency_lit_body.inc"
