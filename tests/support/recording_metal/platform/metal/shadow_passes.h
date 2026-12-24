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
        u64 index = 0;
        bool cut = false, reset = false;
        FrameConstants constants{};
        float unjitteredVP[16]{};
    };
};
} // namespace phosphor
