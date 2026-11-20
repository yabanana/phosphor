// F16-D1: MSL logging (metal_logging) from a compute kernel.  Compiled at run time by d1_shader_log.cpp, once with
// MTL::CompileOptions::setEnableLogging(true) and once without.  Offline check:
//   xcrun -sdk macosx metal -std=metal4.0 [-fmetal-enable-logging] -fsyntax-only d1_shader_log.metal
#include <metal_stdlib>
#include <metal_logging>
using namespace metal;

// d1_log: 64 threads; the first `count` threads log "thread %u value %u" with the value read from `in`.
// `out[tid]` = in[tid] + 1 proves the kernel ran when no message arrives.
kernel void d1_log(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& count [[buffer(2)]],
                   uint tid [[thread_position_in_grid]]) {
    const uint v = in[tid];
    if (tid < count) os_log_default.log_info("thread %u value %u", tid, v);
    out[tid] = v + 1u;
}

constant os_log custom("f16.d1", "levels");

// d1_levels: thread 0 logs at debug, 1 at info, 2 at default, 3 at error, 4 at fault, in a named subsystem/category.
kernel void d1_levels(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0) custom.log_debug("level debug %u", tid);
    if (tid == 1) custom.log_info("level info %u", tid);
    if (tid == 2) custom.log("level default %u", tid);
    if (tid == 3) custom.log_error("level error %u", tid);
    if (tid == 4) custom.log_fault("level fault %u", tid);
    out[tid] = tid + 1u;
}
