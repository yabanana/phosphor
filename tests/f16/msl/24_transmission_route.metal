// F16 ticket 24: the routing header and the predicate that includes it in one MSL translation unit.  Syntax check only (ctest
// f16_24_msl_route, -Wall -Werror); this file is never part of the metallib.  One kernel calls every function of renderer/
// transmission_route.h and candidateTransparent with run-time inputs.
#include <metal_stdlib>

#include "renderer/transmission_route.h"
#include "renderer/transparent_candidates.h"

using namespace metal;
using namespace phosphor;

kernel void test_transmission_route(device uint* out [[buffer(0)]], constant uint4& in [[buffer(1)]]) {
    out[0] = (transmissiveFeature(in.x) ? 1u : 0u) | (transmissiveMaterial(in.x, in.y) ? 2u : 0u) |
             (rasterTransportMaterial(in.x, in.y, in.z != 0u) ? 4u : 0u) | (rasterTransportCandidate(in.x, in.w) ? 8u : 0u);
    out[1] = transparencyListBits(in.z != 0u, in.y, in.w != 0u);
    out[2] = candidateTransparent(in.x, in.w) ? 1u : 0u;
}
