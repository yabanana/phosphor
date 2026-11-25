// F16 ticket 31a: the CPU reference of the particle step.  Runs ticket 30's ParticleResim on the emitter script of a particle bench
// scenario (src/testbench/particle_validation.h) for N steps and prints the counts the engine reports, so that the runner
// (tools/f16_keys/31a.py) and tickets 31b, 33a and 34 compare the GPU to it at the same step index.  CPU only, no GPU.
//
//   particle_resim_cli --scenario NAME --steps N [--seed-offset K] [--plane-collider Y] [--restitution E] [--dump DIR [--dump-steps]]
//
// Ticket 34: --plane-collider Y runs the analytic plane y = Y (normal (0, 1, 0)) as the collider of the emitters with
// EMITTER_FLAG_COLLIDE_DEPTH (the reference of PAR-3), --restitution E sets every emitter's restitution (the control restitution-1),
// --dump-steps (needs --dump) also writes DIR/pool-s<n>.bin / .json after every step n in [1, N].
//
// Per step:  STEP <n> alive <A> spawned <S> dropped <D> died <X> | <slot>:<spawned>/<dropped>/<died> ...   (cumulative)
// Last line: TOTALS steps <N> capacity <C> alive <A> spawned <S> dropped <D> died <X>
// --dump DIR writes pool-s<N>.bin (the alive particles, 48-byte records, pool order) and pool-s<N>.json (the format of
// renderer/particle_check.h, ticket 31b).
// Exit 2 with a usage line for an unknown scenario or a missing --steps.

#include "renderer/particle_check.h"
#include "renderer/particle_resim.h"
#include "testbench/particle_validation.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

int usage(const char* why) {
    std::fprintf(stderr,
                 "particle_resim_cli: %s\nusage: particle_resim_cli --scenario NAME --steps N [--seed-offset K] [--plane-collider Y] "
                 "[--restitution E] [--dump DIR [--dump-steps]]\n",
                 why);
    return 2;
}

// Ticket 34: a finite float.
bool parseFloat(const char* text, float& out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    const float v = std::strtof(text, &end);
    if (*end != 0 || !std::isfinite(v)) return false;
    out = v;
    return true;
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
    ParticleRigRunOptions options; // ticket 34
    PlaneCollider plane;
    bool dumpSteps = false;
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
        } else if (arg == "--plane-collider" && value) {
            if (!parseFloat(value, plane.height)) return usage("--plane-collider expects a finite number");
            options.collider = &plane;
            ++i;
        } else if (arg == "--restitution" && value) {
            if (!parseFloat(value, options.restitution) || options.restitution < 0.0f) return usage("--restitution expects a number >= 0");
            ++i;
        } else if (arg == "--dump-steps") {
            dumpSteps = true;
        } else {
            return usage("unknown or incomplete argument");
        }
    }
    if (scenario.empty() || !ParticleValidation::validScenario(scenario)) return usage("unknown scenario");
    if (!haveSteps) return usage("--steps is required");
    if (dumpSteps && dump.empty()) return usage("--dump-steps needs --dump");
    options.seedOffset = static_cast<u32>(seedOffset);

    try {
        ParticleRigRun run;
        run = runParticleRigWith(scenario, steps, options, [&](u64 n, const ParticleResim& sim) {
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
            if (dumpSteps) { // ticket 34: the per-step reference dumps of PAR-3 (31b's writer and info fields)
                ParticleDumpInfo info;
                info.step = sim.stepIndex();
                info.alive = sim.alive();
                info.capacity = sim.capacity();
                for (u32 s = 0; s < sim.counterSlots(); ++s) {
                    const ParticleResim::Counters c = sim.counters(s);
                    info.spawned.push_back(c.spawned);
                    info.dropped.push_back(c.dropped);
                    info.died.push_back(static_cast<i64>(c.died));
                }
                std::string error;
                if (!writeParticleDump(dump, "pool-s" + std::to_string(sim.stepIndex()), sim.pool(), info, error)) throw std::runtime_error(error);
            }
        });
        std::printf("TOTALS steps %llu capacity %u alive %u spawned %llu dropped %llu died %llu\n", static_cast<unsigned long long>(run.steps),
                    run.capacity, run.alive, static_cast<unsigned long long>(run.spawned), static_cast<unsigned long long>(run.dropped),
                    static_cast<unsigned long long>(run.died));
        if (!dump.empty()) {
            ParticleDumpInfo info;
            info.step = run.steps;
            info.alive = run.alive;
            info.capacity = run.capacity;
            for (const ParticleResim::Counters& c : run.counters) {
                info.spawned.push_back(c.spawned);
                info.dropped.push_back(c.dropped);
                info.died.push_back(static_cast<i64>(c.died));
            }
            std::string error;
            if (!writeParticleDump(dump, "pool-s" + std::to_string(run.steps), run.pool, info, error)) {
                std::fprintf(stderr, "particle_resim_cli: %s\n", error.c_str());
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
