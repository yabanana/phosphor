#include "renderer/particle_order_reference.h"

#include "renderer/f16_names.h"
#include "renderer/particle_order_math.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <system_error>

namespace phosphor {

// RED STUB (ticket 32 step 1): inert bodies, replaced in step 2.

ParticleOrderMode particleOrderMode(const LaunchOptions&) { return ParticleOrderMode::None; }

void fillParticleOrderParams(GPUParticleParams&, const float[16], float) {}

ParticleOrderReference particleOrderReference(std::span<const GPUParticle>, const GPUParticleParams&, ParticleOrderDirection) { return {}; }

ParticleOrderLayout particleOrderLayout(u32) { return {}; }

ParticleOrderCheck compareParticleOrder(std::span<const u32>, u32, u32, std::span<const GPUParticle>, const GPUParticleParams&,
                                        ParticleOrderMode) {
    return {};
}

std::string formatParticleSortField(const ParticleOrderCheck&) { return {}; }

std::string formatParticleCheckLine(const ParticleCheckResult&, const ParticleOrderCheck&) { return {}; }

bool writeParticleOrderDump(const std::string&, const std::string&, std::span<const u32>, std::string&) { return false; }

rg::BufferRef declareParticleOrderPass(rg::RenderGraph&, rg::BufferRef, rg::BufferRef, rg::BufferRef orderLists, rg::ExecuteFn) {
    return orderLists;
}

} // namespace phosphor
