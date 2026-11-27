#pragma once
// F16 ticket 35a: STUB of the portable particle lighting rules (red step: inert bodies; the real text lands with the portable step).
#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <array>
#include <functional>
#include <span>
#include <string>

namespace phosphor {

[[nodiscard]] inline bool particleSceneLit(const ECS&) { return false; }

[[nodiscard]] constexpr bool particleLightReady(bool, bool) { return true; }

[[nodiscard]] constexpr u32 particleLightKey(bool, bool, bool) { return 0u; }

[[nodiscard]] inline pipe::PipelineDesc particleLightKernelDesc(bool) { return pipe::PipelineDesc{}; }

inline void fillParticleLightParams(GPUParticleParams&, std::span<const GPULight>, const std::array<float, 3>&, bool, bool) {}

[[nodiscard]] inline rg::BufferRef importParticleLitRecords(rg::RenderGraph& graph, u64 bytes) {
    return graph.importBuffer("Particle lit records", rg::BufferDesc{bytes}, rg::ImportOutput);
}

struct ParticleLightGraphInputs {
    rg::BufferRef  pool;
    rg::BufferRef  state;
    rg::BufferRef  lit;
    rg::BufferRef  probeStates;
    rg::TextureRef irradiance;
    rg::TextureRef moments;
    std::function<void(rg::PassBuilder&)> traceReads;
};

[[nodiscard]] inline rg::BufferRef declareParticleLightPass(rg::RenderGraph&, const ParticleLightGraphInputs& in, rg::ExecuteFn) {
    return in.lit;
}

[[nodiscard]] inline bool writeParticleLitDump(const std::string&, const std::string&, std::span<const GPUParticleLit>, std::string&) {
    return false;
}

} // namespace phosphor
