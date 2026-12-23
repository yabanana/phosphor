// transparency_lit_csm_fs and its COLOR_0 twin, the lit fragments when the shadow mode is CSM without RT: the sun term
// takes the hard comparison with the cascade depth maps, under the opaque receiver's cascade choice, normal offset and
// bias (no PCSS filter, no cascade blend, no transmittance map).
#include "transparency_shading.h"
#include "shadow_csm_lookup.h"

#define TL_SUN_CSM
#define TL_ENTRY transparency_lit_csm_fs
#include "transparency_lit_body.inc"

#define TL_SUN_CSM
#define TL_VERTEX_COLOR
#define TL_ENTRY transparency_lit_csm_fs_vc
#include "transparency_lit_body.inc"
