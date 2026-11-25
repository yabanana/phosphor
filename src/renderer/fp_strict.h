#pragma once
// F16 ticket 31a (residue W4-R4): the ONE place that defines the per-function pragmas of the C++ / MSL maths that must
// match bit for bit.  PHOSPHOR_FP_STRICT (cull_math.h, particle_math.h, decal_math.h): contraction off on both sides, and
// in MSL also reassociation off (the Metal library is built with fast math).  PHOSPHOR_FP_CONTRACT_OFF (transform_math.h):
// contraction off only, the pragma that header has had since F5 (its output is measured bit-exact as it is; not changed
// here).  Every header that uses a macro includes this file; a definition anywhere else is an error, never a guarded skip.
#if defined(PHOSPHOR_FP_STRICT) || defined(PHOSPHOR_FP_CONTRACT_OFF)
#error "PHOSPHOR_FP_STRICT / PHOSPHOR_FP_CONTRACT_OFF are defined only in renderer/fp_strict.h"
#endif
#ifdef __METAL_VERSION__
#define PHOSPHOR_FP_STRICT _Pragma("METAL fp contract(off)") _Pragma("clang fp reassociate(off)")
#define PHOSPHOR_FP_CONTRACT_OFF _Pragma("METAL fp contract(off)")
#else
#define PHOSPHOR_FP_STRICT _Pragma("clang fp contract(off)")
#define PHOSPHOR_FP_CONTRACT_OFF _Pragma("clang fp contract(off)")
#endif
