// F16 ticket 31a: the CPU reference of the particle step.  Runs ticket 30's ParticleResim on the emitter script of a particle bench
// scenario (src/testbench/particle_validation.h) for N steps and prints the counts the engine reports, so that the runner
// (tools/f16_keys/31a.py) and tickets 31b, 33a and 34 compare the GPU to it at the same step index.  CPU only, no GPU.
//
//   particle_resim_cli --scenario NAME --steps N [--seed-offset K] [--dump DIR]
//
// Per step:  STEP <n> alive <A> spawned <S> dropped <D> died <X> | <slot>:<spawned>/<dropped>/<died> ...   (cumulative)
// Last line: TOTALS steps <N> capacity <C> alive <A> spawned <S> dropped <D> died <X>
// --dump DIR writes pool-s<N>.bin (the alive particles, 48-byte records, pool order) and pool-s<N>.json.
// Exit 2 with a usage line for an unknown scenario or a missing --steps.

#include "renderer/particle_resim.h"
#include "testbench/particle_validation.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

int usage(const char* why) {
    std::fprintf(stderr, "particle_resim_cli: %s\nusage: particle_resim_cli --scenario NAME --steps N [--seed-offset K] [--dump DIR]\n", why);
    return 2;
}

bool parseU64(const char* text, u64& out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text, &end, 10);
    if (*end != 0) return false;
    out = v;
    return true;
}

int run(int argc, char** argv) {
    std::string scenario, dump;
    u64 steps = 0, seedOffset = 0;
    bool haveSteps = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (arg == "--scenario" && value) {
            scenario = value;
            ++i;
        } else if (arg == "--steps" && value) {
            if (!parseU64(value, steps)) return usage("--steps expects a non-negative integer");
            haveSteps = true;
            ++i;
        } else if (arg == "--seed-offset" && value) {
            if (!parseU64(value, seedOffset) || seedOffset > 0xffffffffull) return usage("--seed-offset expects an integer below 2^32");
            ++i;
        } else if (arg == "--dump" && value) {
            dump = value;
            ++i;
        } else {
            return usage("unknown or incomplete argument");
        }
    }
    if (scenario.empty() || !ParticleValidation::validScenario(scenario)) return usage("unknown scenario");
    if (!haveSteps) return usage("--steps is required");

    try {
        ParticleRigRun run;
        run = runParticleRig(scenario, steps, static_cast<u32>(seedOffset), [&](u64 n, const ParticleResim& sim) {
            u64 spawned = 0, dropped = 0, died = 0;
            for (u32 s = 0; s < sim.counterSlots(); ++s) {
                const ParticleResim::Counters c = sim.counters(s);
                spawned += c.spawned;
                dropped += c.dropped;
                died += c.died;
            }
            std::printf("STEP %llu alive %u spawned %llu dropped %llu died %llu |", static_cast<unsigned long long>(n), sim.alive(),
                        static_cast<unsigned long long>(spawned), static_cast<unsigned long long>(dropped),
                        static_cast<unsigned long long>(died));
            for (u32 s = 0; s < sim.counterSlots(); ++s) {
                const ParticleResim::Counters c = sim.counters(s);
                std::printf(" %u:%llu/%llu/%llu", s, static_cast<unsigned long long>(c.spawned), static_cast<unsigned long long>(c.dropped),
                            static_cast<unsigned long long>(c.died));
            }
            std::printf("\n");
        });
        std::printf("TOTALS steps %llu capacity %u alive %u spawned %llu dropped %llu died %llu\n", static_cast<unsigned long long>(run.steps),
                    run.capacity, run.alive, static_cast<unsigned long long>(run.spawned), static_cast<unsigned long long>(run.dropped),
                    static_cast<unsigned long long>(run.died));
        if (!dump.empty()) {
            std::filesystem::create_directories(dump);
            const std::string stem = dump + "/pool-s" + std::to_string(run.steps);
            {
                std::ofstream bin(stem + ".bin", std::ios::binary);
                bin.write(reinterpret_cast<const char*>(run.pool.data()), static_cast<std::streamsize>(run.pool.size() * sizeof(GPUParticle)));
                if (!bin) {
                    std::fprintf(stderr, "particle_resim_cli: cannot write %s.bin\n", stem.c_str());
                    return 1;
                }
            }
            std::ofstream json(stem + ".json");
            json << "{\"step\": " << run.steps << ", \"alive\": " << run.alive << ", \"capacity\": " << run.capacity << ", \"spawned\": [";
            for (size_t s = 0; s < run.counters.size(); ++s) json << (s ? ", " : "") << run.counters[s].spawned;
            json << "], \"dropped\": [";
            for (size_t s = 0; s < run.counters.size(); ++s) json << (s ? ", " : "") << run.counters[s].dropped;
            json << "], \"died\": [";
            for (size_t s = 0; s < run.counters.size(); ++s) json << (s ? ", " : "") << run.counters[s].died;
            json << "]}\n";
            if (!json) {
                std::fprintf(stderr, "particle_resim_cli: cannot write %s.json\n", stem.c_str());
                return 1;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "particle_resim_cli: %s\n", e.what());
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) { // an allocation failure while parsing the arguments
        std::fprintf(stderr, "particle_resim_cli: %s\n", e.what());
        return 1;
    } catch (...) {
        return 1;
    }
}
