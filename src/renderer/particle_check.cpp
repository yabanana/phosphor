#include "renderer/particle_check.h"

namespace phosphor {

// Red commit of ticket 31b: inert bodies.
ParticleCheckResult compareParticlePool(const ParticleCheckInput&, std::span<const GPUParticle>, std::span<const u64>) { return {}; }
std::string formatParticleCheck(const ParticleCheckResult&) { return {}; }
std::string formatParticleSummary(u64, u64) { return {}; }
std::vector<u64> particleSlotSpawns(const ParticleResim&) { return {}; }
std::vector<u64> particleSlotDrops(const ParticleResim&) { return {}; }
std::vector<i64> particleDiedBySlot(std::span<const u64>, std::span<const u64>, std::span<const GPUParticle>) { return {}; }
u32 particleStepCorrupt(u32) { return PARTICLE_CORRUPT_NONE; }
const char* particleKernelName(const char* kernel, u32) { return kernel; }
void corruptParticleSeeds(std::span<GPUEmitter>) {}
std::string particleDumpJson(const ParticleDumpInfo&) { return {}; }
bool writeParticleDump(const std::string&, const std::string&, std::span<const GPUParticle>, const ParticleDumpInfo&, std::string&) {
    return false;
}

} // namespace phosphor
