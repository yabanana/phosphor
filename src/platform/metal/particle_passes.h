#pragma once

#include "core/types.h"
#include "platform/metal/metal_context.h"
#include "renderer/particle_step_control.h"
#include "rendergraph/render_graph.h"

#include <memory>

namespace phosphor {

class ECS;
struct LaunchOptions;
class MetalGraphExecutor;
class PipelineCache;

// ---------------------------------------------------------------------------
// ParticlePasses -- the particle pool and its "Particle step" pass (F16 ticket 31a).
//
// With an emitter in the scene the GPU advances the pool every executed step: update (integrate in place, flag survivors),
// stable compaction (reduce-then-scan, as the F5 instance cull), spawn (bounded binary search over GPUEmitter::spawnFirst, drops
// counted per emitter) -- shaders/particles.metal, contract renderer/particle_layout.h, step contract of ticket 30.  The CPU side
// of the module (clocks, held frames, pool ping-pong, totals) is the portable ParticleStepControl.
//
// Nothing is allocated, requested or added to the graph until the scene holds an emitter.  Activation (the first emitter, at scene
// load or at run time as a counted structure change) allocates the pools, the scratch, the state and the counters through
// GpuMemory and requests the four kernels.  Directive R20: the pass is in the graph only while present(), i.e. when every
// pipeline of the readiness list is final and the table is non-empty; a frame with an emitter and a pipeline that is not final is
// a counted held frame (the step clock does not move).
// ---------------------------------------------------------------------------

class ParticlePasses {
public:
    /// Allocates and requests nothing.
    ParticlePasses(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options);
    ~ParticlePasses();

    ParticlePasses(const ParticlePasses&) = delete;
    ParticlePasses& operator=(const ParticlePasses&) = delete;

    /// Scene load (GPU idle): the table, the clocks and the state words restart; the module activates when the scene holds an emitter.
    void loadScene(const ECS& ecs);
    /// Once per frame after the scene sync: activates on the first emitter, then ParticleStepControl::sync.  False = a lost step.
    [[nodiscard]] bool sync(const ECS& ecs, float dt, u32 frameIndex);
    /// Only while present(): the slot's counters header, the emitter table and the step constants.
    void prepareFrame(u32 slot, u64 frameIndex);
    /// Only while present(): the persistent imports and the "Particle step" pass.
    void addToGraph(rg::RenderGraph& graph);
    /// Only while present(): the physical buffers of this frame (a per-frame bind: compile resets the executor's bindings).
    void bindFrame(MetalGraphExecutor& executor);
    /// The counters of `slot`'s previous frame (the frame completed).  False = the GPU did not write the step.
    [[nodiscard]] bool consumeCounters(u32 slot);

    /// Every pipeline of the readiness list is final (a null compute pipeline must never be bound).
    [[nodiscard]] bool ready() const;
    [[nodiscard]] bool present() const;
    /// The graph key member: changes when the module activates and whenever present() flips.
    [[nodiscard]] u64 version() const;
    [[nodiscard]] u64 stepIndex() const;
    [[nodiscard]] ParticleStepControl::Totals totals() const;

    /// For the consumers (31b, 32, 33b, 34): "Particle pool current" and "Particle state" of the graph under construction.
    [[nodiscard]] rg::BufferRef poolRef() const;
    [[nodiscard]] rg::BufferRef stateRef() const;
    [[nodiscard]] u32 capacity() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace phosphor
