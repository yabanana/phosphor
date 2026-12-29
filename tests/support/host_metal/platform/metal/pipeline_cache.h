#pragma once
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_registry.h"

#include <Metal/Metal.hpp>

namespace phosphor {
class PipelineCache {
  public:
    pipe::PipelineHandle request(const pipe::PipelineDesc&) { return 0; }
    [[nodiscard]] MTL::ComputePipelineState* compute(pipe::PipelineHandle) const { return nullptr; }
};
} // namespace phosphor
