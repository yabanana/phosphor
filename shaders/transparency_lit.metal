// transparency_lit_fs, the lit fragment of the "Transparency" pass without a sun shadow: the fragment of the mesh draw
// (transparency_object / transparency_mesh, shaders/transparency_draw.metal) and of the indexed draw (transparency_vs).
#include "transparency_shading.h"

#define TL_ENTRY transparency_lit_fs
#include "transparency_lit_body.inc"
