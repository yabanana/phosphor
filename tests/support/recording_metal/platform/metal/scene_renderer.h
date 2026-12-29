#pragma once
#include "recording_metal.h"

namespace phosphor {
class SceneRenderer {
  public:
    struct Buffers {
        MTL::Buffer buffer{std::vector<unsigned char>(64)};
        [[nodiscard]] u32          slotCapacity() const { return 1; }
        [[nodiscard]] const MTL::Buffer* materials() const { return &buffer; }
        [[nodiscard]] const MTL::Buffer* instances() const { return &buffer; }
    };
    rg::BufferRef data; // of the graph being built
    [[nodiscard]] const Buffers&  buffers() const { return buffers_; }
    [[nodiscard]] rg::BufferRef   dataRef() const { return data; }
    [[nodiscard]] MTL::GPUAddress materialExtensionsAddress() const { return 0; }
    [[nodiscard]] MTL::GPUAddress vertexColorsAddress() const { return 0; }
    [[nodiscard]] MTL::GPUAddress textureTableAddress() const { return 0; }

  private:
    Buffers buffers_;
};
} // namespace phosphor
