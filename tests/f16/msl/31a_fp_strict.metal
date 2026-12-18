// F16 ticket 31a (W4-R4): every shared C++/MSL maths header in one translation unit.  Syntax check only (ctest
// f16_31a_msl_fp_strict, -Werror); this file is never part of the metallib.  Before 31a transform_math.h and cull_math.h
// both defined PHOSPHOR_FP_STRICT with different bodies: "macro redefined".
#include <metal_stdlib>

#include "renderer/transform_math.h"
#include "renderer/cull_math.h"
#include "renderer/particle_math.h"
#include "renderer/decal_math.h"
