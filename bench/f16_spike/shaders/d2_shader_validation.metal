// F16-D2: per-pipeline shader validation.  Offline check:
//   xcrun -sdk macosx metal -std=metal4.0 -fsyntax-only d2_shader_validation.metal
#include <metal_stdlib>
using namespace metal;

struct D2Params {
    uint count; // number of threads that store
    uint pad0, pad1, pad2;
};

// d2_oob: thread t stores out[t] for t < p.count.  The CPU passes a count larger than the bound buffer's length for
// the faulty case, so the compiler cannot prove the access in or out of bounds.
kernel void d2_oob(device uint* out [[buffer(0)]], constant D2Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid < p.count) out[tid] = 0xD2000000u | tid;
}

// d2_ok: identical body, a different function (= a different pipeline); only ever dispatched in bounds.
kernel void d2_ok(device uint* out [[buffer(0)]], constant D2Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid < p.count) out[tid] = 0xD2000000u | tid;
}

// d2_const: program-scope constant array read with a data-dependent index (the project has seen the GLOBAL
// MTL_SHADER_VALIDATION corrupt such reads in fragment functions; this is the compute counterpart).
constant uint kTable[16] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u, 0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u,
                            0x99999999u, 0xAAAAAAAAu, 0xBBBBBBBBu, 0xCCCCCCCCu, 0xDDDDDDDDu, 0xEEEEEEEEu, 0x01234567u, 0x89ABCDEFu};

kernel void d2_const(device const uint* idx [[buffer(0)]], device uint* out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = kTable[idx[tid] & 15u] ^ tid;
}
