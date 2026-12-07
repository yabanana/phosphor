#pragma once

#include "core/types.h"
#include "platform/metal/metal_context.h"
#include "renderer/particle_check.h"
#include "renderer/particle_order_reference.h"
#include "renderer/particle_step_control.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <memory>
#include <span>
#include <string>

namespace phosphor {

class ECS;
struct LaunchOptions;
class AccelerationStructures; // F16 ticket 35a
class GiPasses;               // F16 ticket 35a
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
//
// Ticket 34 (depth collision): while a ParticleEmitterComponent with EMITTER_FLAG_COLLIDE_DEPTH exists (`collidesWithDepth()`, evaluated
// at sync from the const ECS) the step encodes particle_update_depth (shaders/particles_collide.metal: the base update plus rules 2-5
// of renderer/particle_collide.h) instead of particle_update, reads 23b's opaque depth copy (and the geometric-normal guide while the
// shadow module exists) and sets the consumer bit OpaqueDepthCopy::ParticleCollision (the glass lane).  Readiness (R20) adds the depth
// kernel's pipeline and the copy's presence (`setDepthCopyReady`); every flip of the collision state moves version().  The camera
// (`setCollisionCamera`) and the graph refs (`setCollisionInputs`) are handed over once per frame.  Nothing of it is requested,
// uploaded or declared while no emitter collides.
//
// Ticket 31b (--debug-particles N, --debug-particles-dump DIR, --debug-particles-corrupt order|seed|drop): check() reads the pool
// back after a frame (the GPU idle) and compares it with the CPU twin of ParticleStepControl (renderer/particle_check.h); the dump
// writes the alive records and the step constants.  The switches act on every encoded step: `order` and `drop` request the copies
// of two kernels (shaders/particles_corrupt.metal), `seed` uploads the emitter table with seed + 1.  Nothing of it exists without
// the flags.
//
// Ticket 32 (depth ordering; on by default since ticket 33b, owner decision E3, see particleOrderMode): with `--particle-sort on` a
// "Particle order" pass follows the step and writes the draw-order list (pool indices, back to front by view-depth slice) into the
// private buffer "Particle order lists" (renderer/particle_order_reference.h, five kernels in shaders/particle_order.metal); the view
// comes from setOrderView (FrameConstants::view and the near plane) through GPUParticleParams::viewRow.  With `--particle-sort off`
// the buffer holds the identity list and no pass exists.  --debug-particles N adds a sort field to the check line (the list read back
// and compared with particleOrderReference) and --debug-particles-dump DIR writes `order-<frame>.bin`.
//
// Ticket 33b (the particle raster): "Particle order lists" ends with "Particle draw arguments" (renderer/particle_draw_layout.h, zeroed at
// activation), written by the one-thread kernel particle_draw_args (shaders/particles_raster.metal, in the readiness list) as the last
// dispatch of "Particle order" (--particle-sort on) or of "Particle step" (--particle-sort off, which then imports the identity list); the
// near cull's view words reach the step constants in every mode.  The Transparency pass draws the pool while present() (drawRefs(),
// drawBindings()); no pass of this module has a side effect any more (the Transparency pass reads their outputs).
//
// F16 ticket 35a (particle lighting, PAR-5): while the scene holds an EMITTER_FLAG_LIT emitter a compute pass "Particle lighting" follows
// the order (or the step) and writes "Particle lit records" (GPUParticleLit per pool index: E_sun V / (4 pi) + Lbar, renderer/
// particle_light_math.h) with particle_light, or particle_light_rt (one lite sun ray, rt_alpha_lite linked, an RtConsumer) while RT is
// active; Lbar is the six-axis DDGI mean with a GI mode, else the declared environment.  The served kernel joins the readiness list (R20),
// the step constants carry the sun and the environment, the Transparency pass reads the records at Object|Mesh (drawRefs().lit,
// drawBindings().lit) and --debug-particles-dump writes `lit-<frame>.bin`.  Nothing of it is allocated, requested, uploaded or declared
// before the first lit emitter.
//
// F16 ticket 35b (soft fade, PAR-7): while an emitter has GPUEmitter::softDistance > 0 (`softFade()`, evaluated at sync) the glass lane sets
// the consumer bit OpaqueDepthCopy::SoftParticles, readiness (R20) adds the copy's readiness at its last update (setDepthCopyReady, ticket
// 34's input) and the Transparency pass's particle fragment reads the copy of this graph (softDepthRef()); every flip moves version().  The
// module allocates, requests and declares nothing for it (the copy, its pass and its kernel are ticket 23b's).  The fog of the particle
// draw is the Transparency module's (ticket 17's froxel buffers); this module knows nothing of it.
// ---------------------------------------------------------------------------

class ParticlePasses {
public:
    /// Allocates and requests nothing, except with `--debug-particles N` the check's readback buffer (ticket 31b: created here, so no
    /// check allocates in measured frames).
    ParticlePasses(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options);
    ~ParticlePasses();

    ParticlePasses(const ParticlePasses&) = delete;
    ParticlePasses& operator=(const ParticlePasses&) = delete;

    /// Scene load (GPU idle): the table, the clocks and the state words restart; the module activates when the scene holds an emitter.
    void loadScene(const ECS& ecs);
    /// Once per frame after the scene sync: activates on the first emitter, then ParticleStepControl::sync.  False = a lost step.
    [[nodiscard]] bool sync(const ECS& ecs, float dt, u32 frameIndex);
    /// F16 closure (OIT5, third review item 1): the frame of the last sync was never produced: ParticleStepControl::dropUnsubmittedSync.
    void dropUnsubmittedSync();
    /// Only while present(): the slot's counters header, the emitter table and the step constants.
    void prepareFrame(u32 slot, u64 frameIndex);
    /// Ticket 32: the frame's FrameConstants::view and the camera near plane, before prepareFrame; stored, used only in mode Sorted.
    void setOrderView(const float view[16], float nearPlane);
    /// Only while present(): the persistent imports and the "Particle step" pass.
    void addToGraph(rg::RenderGraph& graph);
    /// Only while present(): the physical buffers of this frame (a per-frame bind: compile resets the executor's bindings).
    void bindFrame(MetalGraphExecutor& executor);
    /// The counters of `slot`'s previous frame (the frame completed).  False = the GPU did not write the step.
    [[nodiscard]] bool consumeCounters(u32 slot);

    /// Ticket 34: the opaque depth copy's pipeline was final at its last update (directive R20); call before sync().
    void setDepthCopyReady(bool ready);
    /// Ticket 34: the scene holds an emitter with EMITTER_FLAG_COLLIDE_DEPTH (the consumer bit of the opaque depth copy), valid after sync().
    [[nodiscard]] bool collidesWithDepth() const;
    /// Ticket 34: the matrix the depth was rendered with (jitter included), the active region and whether the guide normal exists; before prepareFrame().
    void setCollisionCamera(const float viewProjection[16], u32 width, u32 height, bool guide);
    /// Ticket 34: the opaque depth copy and the geometric-normal guide of the graph under construction (invalid when absent); before addToGraph().
    void setCollisionInputs(rg::TextureRef depthCopy, rg::TextureRef guide);
    /// F16 ticket 35a: the run-constant sources of the lighting: the acceleration structures (--rt on: particle_light_rt while active())
    /// and the GI passes (a GI mode: the six-axis DDGI mean).  Null = absent.  Once, before the first loadScene / sync.
    void setLightingSources(AccelerationStructures* rt, const GiPasses* gi);
    /// F16 ticket 35a: the frame's lights (the sun is the first LIGHT_DIRECTIONAL), the declared environment radiance and
    /// SceneStore::slotCapacity() (the sun ray's rtTrace), every frame before prepareFrame; returns at once without a lit emitter.
    void setLightingFrame(std::span<const GPULight> lights, const std::array<float, 3>& environment, u32 slotCapacity);
    /// F16 ticket 35a: "Particle lighting" is in the graph built while present() (a lit emitter, the served kernel final).
    [[nodiscard]] bool lit() const;
    /// F16 ticket 35b: the scene holds an EMITTER_FLAG_LIT emitter (this frame's sync): the engine evaluates the declared environment for
    /// setLightingFrame only then (the 35a review's item 2).
    [[nodiscard]] bool litScene() const;
    /// F16 ticket 35b: the scene holds an emitter with GPUEmitter::softDistance > 0 (this frame's sync): the consumer bit
    /// OpaqueDepthCopy::SoftParticles, the readiness term and the particle draw's copy.
    [[nodiscard]] bool softFade() const;
    /// F16 ticket 35b: the opaque depth copy the particle draw of the graph under construction fades against (setCollisionInputs' copy while a
    /// soft emitter exists; invalid otherwise).  Valid only in a graph built while present().
    [[nodiscard]] rg::TextureRef softDepthRef() const;

    /// F16 ticket 31b (--debug-particles N): the outcome of one check frame.  `checked` false: nothing was stepped this frame (no
    /// emitter, a held frame): no line, not counted.  `dumpError` non-empty: the dump could not be written.
    struct CheckOutcome {
        bool                checked = false;
        ParticleCheckResult result;
        ParticleOrderCheck  order; // ticket 32: the sort field
        std::string         dumpError;
    };
    /// Waits for the GPU, copies the current pool into the readback buffer through the upload queue, compares it with the twin and
    /// writes the dump.  Call on check frames only, after the frame's submit.
    [[nodiscard]] CheckOutcome check(u64 frame);
    [[nodiscard]] u64 checks() const;
    [[nodiscard]] u64 checkFailures() const;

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
    /// The order lists written in the graph under construction ("Particle order" with --particle-sort on, "Particle step" with off: ticket
    /// 33b).  Never reset: valid only in a graph built while present(); every consumer gates on present() (ticket 33b, orchestrator note 2).
    [[nodiscard]] rg::BufferRef orderRef() const;
    /// The last encoded step ran the order pass: report `particles.sorted`.
    [[nodiscard]] bool orderRan() const;
    [[nodiscard]] u32 capacity() const;

    /// F16 ticket 33b: what the particle draw reads in the graph under construction ("Particle pool current" and "Particle order lists" as
    /// this graph's step / order pass wrote them).  Valid only in a graph built while present().
    struct DrawRefs {
        rg::BufferRef pool;
        rg::BufferRef lists;
        rg::BufferRef lit; // F16 ticket 35a: "Particle lit records" as this graph's "Particle lighting" wrote them (invalid without it)
    };
    [[nodiscard]] DrawRefs drawRefs() const;
    /// F16 ticket 33b: the GPU addresses of this frame's particle draw, set by prepareFrame while present() (all 0 otherwise).
    struct DrawBindings {
        MTL::GPUAddress pool     = 0; // the pool this frame's step writes
        MTL::GPUAddress order    = 0; // the draw-order list (ticket 32; the identity list with --particle-sort off)
        MTL::GPUAddress args     = 0; // "Particle draw arguments": the indirect mesh arguments
        MTL::GPUAddress range    = 0; // GPUParticleDrawRange
        MTL::GPUAddress params   = 0; // this frame's GPUParticleParams upload (viewRow, nearPlane, emitterCount, corrupt)
        MTL::GPUAddress emitters = 0; // this frame's GPUEmitter upload
        MTL::GPUAddress lit      = 0; // F16 ticket 35a: "Particle lit records" while this frame's "Particle lighting" writes them
    };
    [[nodiscard]] DrawBindings drawBindings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace phosphor
