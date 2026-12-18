// F16-B0 (.scratch/f16/b0-spec.md §3.3): linked into every GPU executable only when the
// PHOSPHOR_NO_GPU_RUN CMake option is ON (the writer presets).  It runs before main() and
// before every static initialiser with a later priority, so a writer build can never create a
// Metal device: the process prints one line and exits with 97.
#include <unistd.h>

namespace {

__attribute__((constructor(101))) void phosphorNoGpuRunGuard() {
    static const char kMessage[] = "writer build: GPU runs forbidden (PHOSPHOR_NO_GPU_RUN)\n";
    (void)!write(STDERR_FILENO, kMessage, sizeof kMessage - 1);
    _exit(97);
}

} // namespace
