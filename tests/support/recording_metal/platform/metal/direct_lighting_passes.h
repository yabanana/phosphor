#pragma once
#include "recording_metal.h"

namespace phosphor {
class DirectLightingPasses {
  public:
    MTL::Buffer   lights{std::vector<unsigned char>(64)}, emitters{std::vector<unsigned char>(64)};
    rg::BufferRef lightsInGraph, emittersInGraph; // of the graph being built
    u32           revision = 1, count = 1;
    [[nodiscard]] rg::BufferRef lightsRef() const { return lightsInGraph; }
    [[nodiscard]] rg::BufferRef emittersRef() const { return emittersInGraph; }
    [[nodiscard]] MTL::Buffer*  lightsBuffer() { return &lights; }
    [[nodiscard]] MTL::Buffer*  emittersBuffer() { return &emitters; }
    [[nodiscard]] u32           lightCount() const { return count; }
    [[nodiscard]] u32           lightRevision() const { return revision; }
};
} // namespace phosphor
