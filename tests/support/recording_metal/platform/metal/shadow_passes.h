#pragma once
#include "options/launch_options.h"
#include "recording_metal.h"
#include "renderer/gpu_types.h"
#include "renderer/history_registry.h"

namespace phosphor {
class ShadowPasses {
  public:
    struct Frame {
        u32 slot = 0, view = 0, width = 0, height = 0, backingWidth = 0, backingHeight = 0;
        u64 index = 0, scene = 0;
        bool cut = false, reset = false, explicitCut = false;
        FrameConstants constants{};
        float unjitteredVP[16]{};
    };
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
