// Test samples for the MSL rules (the path contains "shaders/"). Never compiled.
#include <metal_stdlib>
using namespace metal;

// ruleid: msl-program-scope-constant-array
constant float kWeights[4] = {0.1f, 0.2f, 0.3f, 0.4f};
// ruleid: msl-program-scope-constant-array
constant const uint kTable[2][2] = {{1, 2}, {3, 4}};
// ok: msl-program-scope-constant-array
constant float kScalar = 1.0f;

kernel void k(device float* out [[buffer(0)]],
              constant float* in [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
    // ok: msl-program-scope-constant-array
    constant float local[2] = {1.0f, 2.0f};
    // ruleid: msl-unbounded-loop
    while (true) { if (tid > 3) break; }
    // ruleid: msl-unbounded-loop
    for (;;) { break; }
    // ruleid: msl-unbounded-loop
    while (1) { break; }
    // ok: msl-unbounded-loop
    for (uint i = 0; i < 16; ++i) { out[i] = in[i]; }
    // ok: msl-unbounded-loop
    while (tid < 8u) { tid += 1; }
}
