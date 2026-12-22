#include <metal_stdlib>
using namespace metal;
#include "renderer/gpu_types.h"
#include "renderer/meshlet_cull_math.h"
using namespace phosphor;
kernel void probe(constant float* vp [[buffer(0)]], device GPUWorldSphere* w [[buffer(1)]], constant GPUMeshletCullParams& p [[buffer(2)]], device uint* o [[buffer(3)]], uint i [[thread_position_in_grid]]) { o[i] = hizFootprint(vp, w[i], p).usable; }
// RESULT (phase/f17 81d38a9ce6b9)
// Every fcmp of hizFootprint in the AIR carries nnan ninf, also under PHOSPHOR_FP_STRICT; the four isfinite calls become integer exponent tests. metal 32023.928; the GPU back end was not inspected.
