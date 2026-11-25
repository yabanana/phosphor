#include "renderer/particle_check.h"

#include "renderer/particle_math.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace phosphor {

static_assert(std::endian::native == std::endian::little, "the particle dump is little-endian: records are written as they are in memory");

namespace {

// `, "frame"` / `"emitter_words"` / `"params_words"` helpers: the arrays of the dump.
void appendU64Array(std::string& out, std::span<const u64> values) {
    out += '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(values[i]);
    }
    out += ']';
}

void appendI64Array(std::string& out, std::span<const i64> values) {
    out += '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(values[i]);
    }
    out += ']';
}

// A struct as u32 words in struct order (every field of the particle structs is a 4-byte scalar).
template <size_t Words>
void appendWords(std::string& out, const void* object) {
    std::array<u32, Words> words{};
    std::memcpy(words.data(), object, sizeof(u32) * Words);
    out += '[';
    for (size_t i = 0; i < Words; ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(words[i]);
    }
    out += ']';
}

} // namespace

ParticleCheckResult compareParticlePool(const ParticleCheckInput& gpu, std::span<const GPUParticle> cpuPool, std::span<const u64> cpuDropped) {
    ParticleCheckResult r;
    r.frame = gpu.frame;
    r.step = gpu.step;
    r.gpuAlive = gpu.gpuAlive;
    r.cpuAlive = static_cast<u32>(cpuPool.size());
    r.compared = std::min<u64>(gpu.gpuPool.size(), cpuPool.size());
    for (u64 i = 0; i < r.compared; ++i) {
        const GPUParticle& g = gpu.gpuPool[static_cast<size_t>(i)];
        const GPUParticle& c = cpuPool[static_cast<size_t>(i)];
        if (g.emitter != c.emitter || g.birthIndex != c.birthIndex) {
            if (r.orderMismatches == 0) r.firstOrderMismatch = i;
            ++r.orderMismatches;
        }
        const u32 slot = particleEmitterSlot(c.emitter);
        if (slot < gpu.emitters.size() && (gpu.emitters[slot].flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) {
            ++r.stateSkipped; // the CPU has no depth (decision 08)
            continue;
        }
        if (std::memcmp(&g, &c, sizeof(GPUParticle)) != 0) {
            if (r.stateMismatches == 0) r.firstStateMismatch = i;
            ++r.stateMismatches;
        }
    }
    const size_t slots = std::max(gpu.gpuDropped.size(), cpuDropped.size());
    for (size_t s = 0; s < slots; ++s) {
        const u64 g = s < gpu.gpuDropped.size() ? gpu.gpuDropped[s] : 0;
        const u64 c = s < cpuDropped.size() ? cpuDropped[s] : 0;
        if (g == c) continue;
        if (r.dropMismatches == 0) {
            r.firstDropSlot = static_cast<u32>(s);
            r.firstDropGpu = g;
            r.firstDropCpu = c;
        }
        ++r.dropMismatches;
    }
    return r;
}

std::string formatParticleCheck(const ParticleCheckResult& r) {
    std::string out = "PARTICLES frame " + std::to_string(r.frame) + " step " + std::to_string(r.step) + " | count ";
    out += r.countOk() ? "ok" : "FAIL (gpu " + std::to_string(r.gpuAlive) + " cpu " + std::to_string(r.cpuAlive) + ")";
    out += " | order ";
    out += r.orderOk() ? "ok"
                       : "FAIL (" + std::to_string(r.orderMismatches) + " of " + std::to_string(r.compared) + ", first " +
                             std::to_string(r.firstOrderMismatch) + ")";
    out += " | drops ";
    out += r.dropsOk() ? "ok"
                       : "FAIL (slot " + std::to_string(r.firstDropSlot) + ": gpu " + std::to_string(r.firstDropGpu) + " cpu " +
                             std::to_string(r.firstDropCpu) + ")";
    out += " | state ";
    const std::string skipped = std::to_string(r.stateSkipped) + " skipped: depth collision";
    if (r.stateOk()) {
        out += "ok";
        if (r.stateSkipped != 0) out += " (" + skipped + ")";
    } else {
        out += "FAIL (" + std::to_string(r.stateMismatches) + " of " + std::to_string(r.compared) + ", first " +
               std::to_string(r.firstStateMismatch);
        if (r.stateSkipped != 0) out += "; " + skipped;
        out += ')';
    }
    out += r.pass() ? " | PASS" : " | FAIL";
    return out;
}

std::string formatParticleSummary(u64 checks, u64 failures) {
    return "PARTICLES checks " + std::to_string(checks) + " | failures " + std::to_string(failures) + (failures == 0 ? " | PASS" : " | FAIL");
}

std::vector<u64> particleSlotSpawns(const ParticleResim& sim) {
    std::vector<u64> out;
    out.reserve(sim.counterSlots());
    for (u32 s = 0; s < sim.counterSlots(); ++s) out.push_back(sim.counters(s).spawned);
    return out;
}

std::vector<u64> particleSlotDrops(const ParticleResim& sim) {
    std::vector<u64> out;
    out.reserve(sim.counterSlots());
    for (u32 s = 0; s < sim.counterSlots(); ++s) out.push_back(sim.counters(s).dropped);
    return out;
}

std::vector<i64> particleDiedBySlot(std::span<const u64> spawned, std::span<const u64> dropped, std::span<const GPUParticle> pool) {
    size_t slots = std::max(spawned.size(), dropped.size());
    for (const GPUParticle& p : pool) slots = std::max<size_t>(slots, static_cast<size_t>(particleEmitterSlot(p.emitter)) + 1u);
    std::vector<i64> died(slots, 0);
    for (size_t s = 0; s < slots; ++s) {
        const i64 sp = s < spawned.size() ? static_cast<i64>(spawned[s]) : 0;
        const i64 dr = s < dropped.size() ? static_cast<i64>(dropped[s]) : 0;
        died[s] = sp - dr;
    }
    for (const GPUParticle& p : pool) --died[particleEmitterSlot(p.emitter)];
    return died;
}

u32 particleStepCorrupt(u32 option) {
    switch (option) {
    case PARTICLE_CORRUPT_ORDER:
    case PARTICLE_CORRUPT_SEED:
    case PARTICLE_CORRUPT_DROP: return option;
    default: return PARTICLE_CORRUPT_NONE; // skip-group and reseed act in 33b's and 35b's kernels, not in the step
    }
}

const char* particleKernelName(const char* kernel, u32 corrupt) {
    const std::string_view name = kernel;
    if (name == "particle_compact_write" && corrupt == PARTICLE_CORRUPT_ORDER) return "particle_compact_write_reversed";
    if (name == "particle_spawn" && corrupt == PARTICLE_CORRUPT_DROP) return "particle_spawn_uncounted";
    return kernel;
}

void corruptParticleSeeds(std::span<GPUEmitter> uploaded) {
    for (GPUEmitter& e : uploaded) e.seed += 1u;
}

std::string particleDumpJson(const ParticleDumpInfo& info) {
    std::string out = "{\"step\": " + std::to_string(info.step) + ", \"alive\": " + std::to_string(info.alive) +
                      ", \"capacity\": " + std::to_string(info.capacity) + ", \"spawned\": ";
    appendU64Array(out, info.spawned);
    out += ", \"dropped\": ";
    appendU64Array(out, info.dropped);
    out += ", \"died\": ";
    appendI64Array(out, info.died);
    if (info.engine) {
        out += ", \"frame\": " + std::to_string(info.frame) + ", \"emitter_words\": [";
        for (size_t e = 0; e < info.emitters.size(); ++e) {
            if (e != 0) out += ", ";
            appendWords<sizeof(GPUEmitter) / sizeof(u32)>(out, &info.emitters[e]);
        }
        out += "], \"params_words\": ";
        appendWords<sizeof(GPUParticleParams) / sizeof(u32)>(out, &info.params);
    }
    out += "}\n";
    return out;
}

bool writeParticleDump(const std::string& directory, const std::string& stem, std::span<const GPUParticle> pool, const ParticleDumpInfo& info,
                       std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        error = "cannot create " + directory + ": " + ec.message();
        return false;
    }
    const std::string base = directory + "/" + stem;
    {
        const std::string path = base + ".bin";
        std::ofstream bin(path, std::ios::binary); // opened in every case: an empty pool is an empty file
        if (!pool.empty()) bin.write(reinterpret_cast<const char*>(pool.data()), static_cast<std::streamsize>(pool.size() * sizeof(GPUParticle)));
        bin.close();
        if (!bin) {
            error = "cannot write " + path;
            return false;
        }
    }
    const std::string path = base + ".json";
    std::ofstream json(path);
    json << particleDumpJson(info);
    json.close();
    if (!json) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

} // namespace phosphor
