#pragma once

// F16.3 (ticket 31b): the portable part of the particle readback check (`--debug-particles N`), of the pool dump
// (`--debug-particles-dump DIR`) and of the corruption switches (`--debug-particles-corrupt order|seed|drop`).  No Metal header: the
// comparison, the lines and the dump are tested through the real code (tests/test_particle_check.cpp); the readback itself is in
// platform/metal/particle_passes.cpp.
//
// The check compares the GPU pool, read back after a frame, with the CPU re-simulation of ticket 30 stepped with the same emitter
// table and the same dt in every frame in which the "Particle step" pass was encoded (ParticleStepControl::enableTwin).  Four fields:
//   count   the persistent alive word equals the CPU pool's size
//   order   emitter word and birthIndex of every position
//   drops   cumulative drops per emitter slot (GPU: counters of the consumed frames + the frames still recorded)
//   state   the 48 bytes of every position, skipped for EMITTER_FLAG_COLLIDE_DEPTH emitters (the CPU has no depth: decision 08)
//
// Dump format (frozen, read by tickets 32, 33a, 33b, 34, 35a, 35b and by brief 31c's backend): `<dir>/<stem>.bin` holds the alive
// records in pool order, raw 48-byte GPUParticle, little-endian; `<dir>/<stem>.json` holds
//   {"step": S, "alive": A, "capacity": C, "spawned": [..], "dropped": [..], "died": [..]}
// and, for the engine's dump (`engine = true`), `, "frame": F, "emitter_words": [[w0, ..., w51], ...], "params_words": [w0, ..., w63]}`
// (each GPUEmitter and the GPUParticleParams as u32 words in struct order), then a newline.  particle_resim_cli writes the first six
// keys only.

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_resim.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

struct ParticleCheckInput {                 // the GPU side, read back after the frame (GPU idle)
    u64                          frame = 0;    // presented frame index
    u64                          step = 0;     // ParticleStepControl::stepIndex()
    u32                          gpuAlive = 0; // the persistent alive word (PARTICLE_STATE_ALIVE), raw
    std::span<const GPUParticle> gpuPool;      // the read-back records [0, min(gpuAlive, capacity)), pool order
    std::span<const u64>         gpuDropped;   // per emitter slot, cumulative over the scene
    std::span<const GPUEmitter>  emitters;     // the table of the step (EMITTER_FLAG_COLLIDE_DEPTH: state skipped)
};

struct ParticleCheckResult {
    u64 frame = 0, step = 0;
    u32 gpuAlive = 0, cpuAlive = 0;
    u64 compared = 0;                                // min(gpuPool.size(), cpuPool.size())
    u64 orderMismatches = 0, firstOrderMismatch = 0;
    u64 dropMismatches = 0, firstDropGpu = 0, firstDropCpu = 0;
    u32 firstDropSlot = 0;
    u64 stateMismatches = 0, firstStateMismatch = 0, stateSkipped = 0;
    [[nodiscard]] bool countOk() const { return gpuAlive == cpuAlive; }
    [[nodiscard]] bool orderOk() const { return orderMismatches == 0; }
    [[nodiscard]] bool dropsOk() const { return dropMismatches == 0; }
    [[nodiscard]] bool stateOk() const { return stateMismatches == 0; }
    [[nodiscard]] bool pass() const { return countOk() && orderOk() && dropsOk() && stateOk(); }
};

/// Compares the read-back pool with the CPU pool and the cumulative per-slot drops (see the file comment).
[[nodiscard]] ParticleCheckResult compareParticlePool(const ParticleCheckInput& gpu, std::span<const GPUParticle> cpuPool,
                                                      std::span<const u64> cpuDropped);
/// `PARTICLES frame F step S | count ok | order ok | drops ok | state ok | PASS` (FAIL fields carry their detail).
[[nodiscard]] std::string formatParticleCheck(const ParticleCheckResult& r);
/// `PARTICLES checks N | failures M | PASS|FAIL`.
[[nodiscard]] std::string formatParticleSummary(u64 checks, u64 failures);
[[nodiscard]] std::vector<u64> particleSlotSpawns(const ParticleResim& sim); // counters(s).spawned, s < counterSlots()
[[nodiscard]] std::vector<u64> particleSlotDrops(const ParticleResim& sim);  // counters(s).dropped
/// Per slot: spawned - dropped - (records of `pool` whose slot is that slot); the CLI's `died` when the GPU equals the re-simulation.
[[nodiscard]] std::vector<i64> particleDiedBySlot(std::span<const u64> spawned, std::span<const u64> dropped,
                                                  std::span<const GPUParticle> pool);
/// The corruption the step itself acts on: ORDER, SEED and DROP return themselves, every other option PARTICLE_CORRUPT_NONE.
[[nodiscard]] u32 particleStepCorrupt(u32 option);
/// The kernel to request: `particle_compact_write_reversed` for (`particle_compact_write`, ORDER), `particle_spawn_uncounted` for
/// (`particle_spawn`, DROP), else `kernel` itself (shaders/particles_corrupt.metal).
[[nodiscard]] const char* particleKernelName(const char* kernel, u32 corrupt);
/// The `seed` switch: seed += 1 on every record of the table uploaded to the GPU (the CPU table and the twin keep the seed).
void corruptParticleSeeds(std::span<GPUEmitter> uploaded);

struct ParticleDumpInfo {
    u64                         step = 0;    // ParticleStepControl::stepIndex() (= particles.steps_total, one scene)
    u32                         alive = 0;
    u32                         capacity = 0;
    std::vector<u64>            spawned, dropped; // per emitter slot, cumulative (particle_resim_cli's keys)
    std::vector<i64>            died;
    bool                        engine = false;   // the engine's keys below (the CLI writes none)
    u64                         frame = 0;
    std::span<const GPUEmitter> emitters;         // the table of the step
    GPUParticleParams           params{};         // the constants of the step
};

[[nodiscard]] std::string particleDumpJson(const ParticleDumpInfo& info);
/// Writes `<directory>/<stem>.bin` and `<stem>.json`; on failure `error` names the path and the result is false.
[[nodiscard]] bool writeParticleDump(const std::string& directory, const std::string& stem, std::span<const GPUParticle> pool,
                                     const ParticleDumpInfo& info, std::string& error);

} // namespace phosphor
