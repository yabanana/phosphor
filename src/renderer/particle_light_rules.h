#pragma once
// F16 ticket 35a: the portable rules of the particle lighting (phosphor_core: no Metal or Apple header), so that the doctests
// (tests/test_particle_light.cpp) run the code the engine runs: whether the scene holds a lit emitter, the readiness term and the graph-key
// word of the lighting, the two kernel descriptors, the lighting words of the step constants, the "Particle lighting" declaration and the
// lit dump.  The Metal side: platform/metal/particle_passes.cpp; the shaders: shaders/particles_light.metal (the lit records) and
// shaders/particles_raster.metal (the shaded colour); the model: renderer/particle_light_math.h.
#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <string>
#include <system_error>
#include <utility>

namespace phosphor {

/// The (const) ECS holds a ParticleEmitterComponent with EMITTER_FLAG_LIT (const access registers nothing; ticket 34's pattern).
[[nodiscard]] inline bool particleSceneLit(const ECS& ecs) {
    const std::span<const ParticleEmitterComponent> all = ecs.getArray<ParticleEmitterComponent>().data();
    for (const ParticleEmitterComponent& e : all)
        if ((e.flags & EMITTER_FLAG_LIT) != 0u) return true;
    return false;
}

/// Directive R20: while a lit emitter exists, a step needs the served lighting kernel (particle_light_rt while RT is active, else
/// particle_light) final.
[[nodiscard]] constexpr bool particleLightReady(bool lit, bool servedKernelFinal) { return !lit || servedKernelFinal; }

/// The lighting's share of ParticlePasses::version(): 0 without a lit emitter, else 1 | RT served << 1 | GI << 2 (every flip of it is a
/// graph change: "Particle lighting" appears, disappears or changes its reads).
[[nodiscard]] constexpr u32 particleLightKey(bool lit, bool rtServed, bool gi) {
    return lit ? (1u | (rtServed ? 2u : 0u) | (gi ? 4u : 0u)) : 0u;
}

/// The two lighting kernels: lighting::kernel("particle_light") and lighting::kernel("particle_light_rt", true, true) (a compute
/// pipeline, the kernel alone, rt_alpha_lite linked to the RT one: its payload is RtPayloadLite).
[[nodiscard]] inline pipe::PipelineDesc particleLightKernelDesc(bool rt) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = rt ? "particle_light_rt" : "particle_light";
    d.functions = {d.label, "", ""};
    if (rt) d.linkedFunctions = {"rt_alpha_lite"};
    return d;
}

/// The lighting words of the step constants, written only while a lit emitter exists (every other scene's constants stay
/// byte-identical): sunDirection = minus the normalised direction of the FIRST LIGHT_DIRECTIONAL of `lights` (towards the sun; the shadow
/// module's sunIndex rule, shadow_passes.cpp), sunIrradiance = its colour x intensity; both 0 0 0 without one (or with a zero direction);
/// environment = the declared environment radiance; flags |= PARTICLE_PARAM_SUN_RT with `sunRay`, | PARTICLE_PARAM_GI with `gi`.  Every
/// other word is unchanged.
inline void fillParticleLightParams(GPUParticleParams& params, std::span<const GPULight> lights, const std::array<float, 3>& environment,
                                    bool sunRay, bool gi) {
    for (int i = 0; i < 3; ++i) {
        params.sunDirection[i]  = 0.0f;
        params.sunIrradiance[i] = 0.0f;
        params.environment[i]   = environment[static_cast<size_t>(i)];
    }
    for (const GPULight& l : lights) {
        if (l.type != LIGHT_DIRECTIONAL) continue;
        const float x = -l.direction[0], y = -l.direction[1], z = -l.direction[2];
        const float length = std::sqrt(x * x + y * y + z * z);
        if (length > 0.0f) {
            params.sunDirection[0] = x / length;
            params.sunDirection[1] = y / length;
            params.sunDirection[2] = z / length;
            for (int i = 0; i < 3; ++i) params.sunIrradiance[i] = l.color[i] * l.intensity;
        }
        break;
    }
    params.flags |= (sunRay ? PARTICLE_PARAM_SUN_RT : 0u) | (gi ? PARTICLE_PARAM_GI : 0u);
}

/// "Particle lit records" as a graph import: GPUParticleLit[capacity], persistent (written by the graph every lit frame: its first access
/// waits for the previous frame's readers), never read before this frame's "Particle lighting" writes it.
[[nodiscard]] inline rg::BufferRef importParticleLitRecords(rg::RenderGraph& graph, u64 bytes) {
    return graph.importBuffer("Particle lit records", rg::BufferDesc{bytes}, rg::ImportOutput);
}

/// What "Particle lighting" reads and writes in the graph under construction.
struct ParticleLightGraphInputs {
    rg::BufferRef  pool;        // "Particle pool current" as this graph's "Particle step" wrote it
    rg::BufferRef  state;       // "Particle state" as this graph's "Particle step" wrote it (the alive word)
    rg::BufferRef  lit;         // importParticleLitRecords
    rg::BufferRef  probeStates; // GI on: GiPasses::readResources().stateRef; invalid declares nothing
    rg::TextureRef irradiance;  // GI on: this frame's irradiance atlas; invalid declares nothing
    rg::TextureRef moments;     // GI on: this frame's moments atlas; invalid declares nothing
    std::function<void(rg::PassBuilder&)> traceReads; // RT served: AccelerationStructures::declareTraceReads; empty declares nothing
};

/// "Particle lighting" (compute): every read at StageDispatch, the lit records written at StageDispatch; returns the written version.
[[nodiscard]] inline rg::BufferRef declareParticleLightPass(rg::RenderGraph& graph, const ParticleLightGraphInputs& in, rg::ExecuteFn encode) {
    rg::BufferRef out = in.lit;
    graph.addPass(
        std::string(f16::pass::kParticleLighting), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(in.pool, rg::Usage::ShaderRead, rg::StageDispatch);
            b.read(in.state, rg::Usage::ShaderRead, rg::StageDispatch);
            if (in.probeStates.valid()) b.read(in.probeStates, rg::Usage::ShaderRead, rg::StageDispatch);
            if (in.irradiance.valid()) b.read(in.irradiance, rg::Usage::ShaderRead, rg::StageDispatch);
            if (in.moments.valid()) b.read(in.moments, rg::Usage::ShaderRead, rg::StageDispatch);
            if (in.traceReads) in.traceReads(b);
            out = b.write(in.lit, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.setProfileShaders(in.traceReads ? "particle_light_rt" : "particle_light");
        },
        std::move(encode));
    return out;
}

/// `<directory>/<stem>.bin` = the records, raw 16-byte GPUParticleLit little-endian in pool order (0 bytes when empty); on failure
/// `error` names the path and the result is false (writeParticleOrderDump's pattern).
[[nodiscard]] inline bool writeParticleLitDump(const std::string& directory, const std::string& stem, std::span<const GPUParticleLit> records,
                                               std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        error = "cannot create " + directory + ": " + ec.message();
        return false;
    }
    const std::filesystem::path path = std::filesystem::path(directory) / (stem + ".bin");
    std::ofstream               out(path, std::ios::binary | std::ios::trunc);
    if (!records.empty())
        out.write(reinterpret_cast<const char*>(records.data()), static_cast<std::streamsize>(records.size() * sizeof(GPUParticleLit)));
    out.flush();
    if (!out) {
        error = "cannot write " + path.string();
        return false;
    }
    return true;
}

} // namespace phosphor
