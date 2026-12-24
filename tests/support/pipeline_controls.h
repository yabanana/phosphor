#pragma once
// The process-wide test controls of pipeline/forward_variants.h, set for one scope; the product's value comes back when it ends.

#include "pipeline/forward_variants.h"
#include "renderer/render_modes.h"

namespace phosphor::test {

struct ModuleGuard {
    explicit ModuleGuard(pipe::forward::MaterialModule module) { pipe::forward::setMaterialModule(module); }
    ModuleGuard(const ModuleGuard&) = delete;
    ModuleGuard& operator=(const ModuleGuard&) = delete;
    ~ModuleGuard() { pipe::forward::setMaterialModule(pipe::forward::MaterialModule::Exact); }
};

struct DecalCorruptionGuard {
    explicit DecalCorruptionGuard(u32 corrupt) { pipe::forward::setDecalCorruption(corrupt); }
    DecalCorruptionGuard(const DecalCorruptionGuard&) = delete;
    DecalCorruptionGuard& operator=(const DecalCorruptionGuard&) = delete;
    ~DecalCorruptionGuard() { pipe::forward::setDecalCorruption(DECAL_CORRUPT_NONE); }
};

} // namespace phosphor::test
