#pragma once
#include "options/launch_options.h"
#include "recording_metal.h"
#include "renderer/render_view.h"
#include "renderer/history_registry.h"

namespace phosphor {
class ShadowPasses {
  public:
    struct ReadResources {
        std::array<rg::TextureRef, 4> maps;
        MTL::GPUAddress               params = 0;
        GPUShadowParams               parameters{};
    } resources;
    [[nodiscard]] ReadResources readResources() const { return resources; }
};
class SceneRenderer;
class AccelerationStructures;
class RtConsumer {
  public:
    RtConsumer(MetalContext&, PipelineCache&, AccelerationStructures&) {}
    void prepare(u32, pipe::PipelineHandle) {}
    void bind(MTL4::ArgumentTable*, u32, u32) const {}
};
} // namespace phosphor
