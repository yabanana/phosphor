#pragma once
#include "recording_metal.h"

namespace phosphor {
class GiPasses {
  public:
    struct ReadResources {
        MTL::Buffer*    states = nullptr;
        MTL::GPUAddress params = 0;
        rg::BufferRef   stateRef;
        rg::TextureRef  irradiance, moments;
    } resources;
    [[nodiscard]] ReadResources readResources() const { return resources; }
};
} // namespace phosphor
