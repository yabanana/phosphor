// shader_log.h -- F16-B0: MSL logging for the diagnostic library.
//
// The default library is built without PHOSPHOR_SHADER_LOG: the macro expands to
// nothing and no shader changes.  The diagnostic library
// (shaders/phosphor-shader-log.metallib, CMake target phosphor_shader_log_shaders)
// is compiled with -fmetal-enable-logging -DPHOSPHOR_SHADER_LOG=1 and used by
// `phosphor --debug-shader-log`.  os_log_default is used (no program-scope os_log
// object) because several .metal files include this header and are linked into
// one library.
#pragma once

#if PHOSPHOR_SHADER_LOG
#include <metal_logging>
#define PHOSPHOR_SHADER_LOG_MSG(...) os_log_default.log(__VA_ARGS__)
#else
#define PHOSPHOR_SHADER_LOG_MSG(...) ((void)0)
#endif
