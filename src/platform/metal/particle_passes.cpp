#include "platform/metal/particle_passes.h"

#include "core/launch_options.h"
#include "core/log.h"
#include "platform/metal/acceleration_structures.h" // F16 ticket 35a
#include "platform/metal/gi_passes.h"               // F16 ticket 35a
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/rt_consumer.h" // F16 ticket 35a
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_check.h"
#include "renderer/particle_collide.h"
#include "renderer/particle_collision_rules.h"
#include "renderer/particle_draw_layout.h" // F16 ticket 33b
#include "renderer/particle_draw_rules.h"  // F16 ticket 33b
#include "renderer/particle_layout.h"
#include "renderer/particle_light_layout.h" // F16 ticket 35a
#include "renderer/particle_light_rules.h"  // F16 ticket 35a
#include "renderer/particle_fog_rules.h"    // F16 ticket 35b
#include "renderer/particle_order_math.h"
#include "renderer/particle_order_reference.h"
#include "rendergraph/pass_context.h"
#include "scene/ecs.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace phosphor {

namespace {

constexpr u64 alignUp(u64 value, u64 alignment) { return (value + alignment - 1u) / alignment * alignment; }

void dispatchBarrier(MTL4::ComputeCommandEncoder* encoder) {
    encoder->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
}

} // namespace

struct ParticlePasses::Impl {
    MetalContext&  context;
    PipelineCache& pipelines;
    u32            requestedCapacity = 0;

    ParticleStepControl control{METAL_FRAMES_IN_FLIGHT};

    // Created at activation.
    bool                                                active = false;
    u32                                                 capacity = 0;
    u32                                                 groupCount = 0;
    u64                                                 groupsOffset = 0; // bytes, in the scratch buffer
    std::array<MTL::Buffer*, 2>                         pools{};
    MTL::Buffer*                                        scratch = nullptr;
    MTL::Buffer*                                        state = nullptr;
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT>    counters{};
    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> tables{};
    pipe::PipelineHandle                                update{}, scan{}, write{}, spawn{};
    std::vector<pipe::PipelineHandle>                   readiness; // 32, 34 and 35a append to it

    // The frame being recorded (prepareFrame): bindFrame and the encode use these, never control.sourcePool().
    u32             frameSlot = 0;
    u32             frameSource = 0;
    MTL::GPUAddress paramsAddress = 0;
    MTL::GPUAddress emittersAddress = 0;

    rg::BufferRef previousRef{}, currentRef{}, scratchRef{}, stateRef{}, countersRef{};
    ParticleOrderMode                                        orderMode = ParticleOrderMode::None;
    ParticleOrderLayout                                      orderLayout{};
    MTL::Buffer*                                             orderLists = nullptr;
    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> orderTables{};
    pipe::PipelineHandle                                     orderClear{}, orderKeys{}, orderCount{}, orderScan{}, orderWrite{};
    std::array<float, 16>                                    orderView{};
    float                                                    orderNear = 0.0f;
    bool                                                     orderRanLast = false;
    rg::BufferRef                                            orderRef{};
    MTL::Buffer*                                             orderCheck = nullptr; // ticket 32
    // F16 ticket 33b: "Particle draw arguments" and its kernel (renderer/particle_draw_layout.h).
    pipe::PipelineHandle                                     drawArgs = pipe::INVALID_PIPELINE;
    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> drawTables{};
    u64                                                      drawOffset = 0; // bytes, in "Particle order lists"
    MTL::GPUAddress                                          drawPool = 0;   // the pool this frame's step writes

    // Ticket 31b: the check, the dump and the corruption switches (all off without --debug-particles*).
    bool              checkEnabled = false;
    u32               corrupt = PARTICLE_CORRUPT_NONE;       // the part of the option a step kernel acts on (order, seed, drop)
    u32               corruptOption = PARTICLE_CORRUPT_NONE; // the option's index, written to GPUParticleParams::corrupt
    std::string       dumpDirectory;
    MTL::Buffer*      checkPool = nullptr; // shared readback copy of the current pool
    GPUParticleParams lastParams{};
    u64               checkCount = 0, checkFailureCount = 0;

    // Ticket 34
    bool                                                     collides = false;
    bool                                                     graphCollides = false;
    bool                                                     depthCopyReady = false;
    u64                                                      collideVersion = 0;
    pipe::PipelineHandle                                     updateDepth = pipe::INVALID_PIPELINE;
    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> collisionTables{};
    std::array<float, 16>                                    collisionViewProjection{};
    u32                                                      collisionWidth = 0, collisionHeight = 0;
    bool                                                     collisionGuide = false;
    rg::TextureRef                                           depthCopyRef{}, guideRef{};

    // F16 ticket 35a: the particle lighting (renderer/particle_light_layout.h, shaders/particles_light.metal).  Nothing of it is allocated,
    // requested, uploaded or declared before the scene holds an EMITTER_FLAG_LIT emitter.
    AccelerationStructures*                                  lightRt = nullptr; // run-constant (setLightingSources): --rt on
    const GiPasses*                                          lightGi = nullptr; // run-constant (setLightingSources): a GI mode
    std::vector<GPULight>                                    lightLights;       // the frame's lights (setLightingFrame)
    std::array<float, 3>                                     lightEnvironment{};
    u32                                                      lightSlotCount = 0;
    bool                                                     lit = false;           // the scene holds a lit emitter (sync, loadScene)
    bool                                                     litAllocated = false;  // the records, the tables and the requests exist
    bool                                                     lightRtServed = false; // particle_light_rt is the served kernel
    bool                                                     graphLit = false;      // "Particle lighting" is in the graph under construction
    bool                                                     graphLightRt = false, graphLightGi = false;
    u32                                                      lightKey = 0;
    u64                                                      lightVersion = 0;
    pipe::PipelineHandle                                     lightPlain = pipe::INVALID_PIPELINE, lightTraced = pipe::INVALID_PIPELINE;
    std::unique_ptr<RtConsumer>                              lightConsumer;          // with particle_light_rt's request
    MTL::Buffer*                                             litRecords = nullptr;   // capacity x 16 B, Scene
    MTL::Buffer*                                             checkLit = nullptr;     // --debug-particles: the shared readback, Other
    MTL::Texture*                                            lightDummy = nullptr;   // without GI: the atlas stand-in (never read)
    std::array<MTL4::ArgumentTable*, METAL_FRAMES_IN_FLIGHT> lightTables{};
    MTL::GPUAddress                                          dummyProbeAddress = 0, slotCountAddress = 0;
    rg::BufferRef                                            litRef{};

    // F16 ticket 35b: the soft fade (renderer/particle_fog_rules.h).  The module allocates, requests and declares nothing for it: the copy, its
    // pass and its kernel are ticket 23b's (consumer bit set by the glass lane), the read is the Transparency pass's.
    bool                                                     soft = false;      // an emitter has softDistance > 0 (sync)
    bool                                                     graphSoft = false; // the particle draw of the graph under construction fades
    u64                                                      softVersion = 0;

    Impl(MetalContext& c, PipelineCache& p, const LaunchOptions& o) : context(c), pipelines(p), requestedCapacity(o.particleCapacity) {
        corruptOption = o.debugParticlesCorrupt;
        corrupt = particleStepCorrupt(corruptOption);
        orderMode = particleOrderMode(o);
        if (o.debugParticles != 0) {
            checkEnabled = true;
            dumpDirectory = o.debugParticlesDump;
            // Created here, so that no check allocates in a measured frame (O7).
            checkPool = newBuffer(static_cast<u64>(requestedCapacity) * sizeof(GPUParticle), MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                  "Particle check pool");
            control.enableTwin(requestedCapacity);
            if (orderMode != ParticleOrderMode::None)
                orderCheck = newBuffer((static_cast<u64>(requestedCapacity) + 2u) * sizeof(u32), MTL::ResourceStorageModeShared,
                                       MemoryCategory::Other, "Particle order check");
        }
    }

    ~Impl() {
        context.waitIdle();
        release();
        context.memory().release(checkPool, MemoryCategory::Other);
        context.memory().release(orderCheck, MemoryCategory::Other);
    }

    void release() {
        for (MTL4::ArgumentTable*& t : tables) {
            if (t) t->release();
            t = nullptr;
        }
        for (MTL4::ArgumentTable*& t : collisionTables) {
            if (t) t->release();
            t = nullptr;
        }
        for (MTL::Buffer* b : pools) context.memory().release(b, MemoryCategory::Scene);
        context.memory().release(scratch, MemoryCategory::Scene);
        context.memory().release(state, MemoryCategory::Scene);
        for (MTL::Buffer* b : counters) context.memory().release(b, MemoryCategory::Other);
        for (MTL4::ArgumentTable*& t : orderTables) {
            if (t) t->release();
            t = nullptr;
        }
        for (MTL4::ArgumentTable*& t : drawTables) { // F16 ticket 33b
            if (t) t->release();
            t = nullptr;
        }
        context.memory().release(orderLists, MemoryCategory::Scene);
        orderLists = nullptr;
        pools = {};
        scratch = state = nullptr;
        counters = {};
        for (MTL4::ArgumentTable*& t : lightTables) { // F16 ticket 35a
            if (t) t->release();
            t = nullptr;
        }
        context.memory().release(litRecords, MemoryCategory::Scene);
        context.memory().release(checkLit, MemoryCategory::Other);
        context.memory().release(lightDummy, MemoryCategory::RayTracing);
        litRecords = checkLit = nullptr;
        lightDummy = nullptr;
        lightConsumer.reset();
        litAllocated = false;
        active = false;
    }

    [[nodiscard]] MTL::Buffer* newBuffer(u64 bytes, MTL::ResourceOptions options, MemoryCategory category, const char* label) {
        MTL::Buffer* b = context.memory().newBuffer(bytes, options, category, label);
        if (!b) throw std::runtime_error(std::string("Particle buffer allocation failed: ") + label);
        return b;
    }

    // First emitter: through GpuMemory only, then the four pipeline requests (after PipelineCache::startupDone: waitAllReady never
    // waits for them).  A counted structure change: version() moves.
    void activate() {
        if (active) return;
        capacity = requestedCapacity;
        groupCount = (capacity + PARTICLE_STEP_GROUP - 1u) >> PARTICLE_STEP_GROUP_SHIFT;
        const u64 poolBytes = static_cast<u64>(capacity) * sizeof(GPUParticle);
        pools[0] = newBuffer(poolBytes, MTL::ResourceStorageModePrivate, MemoryCategory::Scene, "Particle pool A");
        pools[1] = newBuffer(poolBytes, MTL::ResourceStorageModePrivate, MemoryCategory::Scene, "Particle pool B");
        groupsOffset = alignUp(static_cast<u64>(capacity) * sizeof(u32), 256);
        scratch = newBuffer(groupsOffset + static_cast<u64>(groupCount) * sizeof(u32), MTL::ResourceStorageModePrivate,
                            MemoryCategory::Scene, "Particle scratch");
        state = newBuffer(static_cast<u64>(PARTICLE_STATE_WORDS) * sizeof(u32), MTL::ResourceStorageModeShared, MemoryCategory::Scene,
                          "Particle state");
        std::memset(state->contents(), 0, state->length());
        for (MTL::Buffer*& b : counters) {
            b = newBuffer(static_cast<u64>(PARTICLE_COUNTER_WORDS) * sizeof(u32), MTL::ResourceStorageModeShared, MemoryCategory::Other,
                          "Particle counters");
            std::memset(b->contents(), 0, b->length());
        }
        for (MTL4::ArgumentTable*& t : tables) t = lighting::table(context, PS_BUFFER_BIND_COUNT, 1);
        // Ticket 31b: with --debug-particles-corrupt order|drop two names are the copies of shaders/particles_corrupt.metal; without the
        // switch every name, hence every descriptor, is the base's.
        update = pipelines.request(lighting::kernel(particleKernelName("particle_update", corrupt)));
        scan = pipelines.request(lighting::kernel(particleKernelName("particle_compact_scan", corrupt)));
        write = pipelines.request(lighting::kernel(particleKernelName("particle_compact_write", corrupt)));
        spawn = pipelines.request(lighting::kernel(particleKernelName("particle_spawn", corrupt)));
        readiness = {update, scan, write, spawn};
        if (orderMode == ParticleOrderMode::Sorted) {
            // Ticket 32: the order lists, one table per frame slot and the five pipelines (they join the readiness list: R20).
            orderLayout = particleOrderLayout(capacity);
            orderLists = newBuffer(particleDrawRegionOffset(capacity, true) + PARTICLE_DRAW_REGION_BYTES, MTL::ResourceStorageModePrivate,
                                   MemoryCategory::Scene, "Particle order lists"); // F16 ticket 33b: + "Particle draw arguments"
            for (MTL4::ArgumentTable*& t : orderTables) t = lighting::table(context, PO_BUFFER_BIND_COUNT, 1);
            orderClear = pipelines.request(lighting::kernel("particle_order_clear"));
            orderKeys = pipelines.request(lighting::kernel("particle_order_keys"));
            orderCount = pipelines.request(lighting::kernel("particle_order_count"));
            orderScan = pipelines.request(lighting::kernel("particle_order_scan"));
            orderWrite = pipelines.request(lighting::kernel("particle_order_write"));
            for (const pipe::PipelineHandle h : {orderClear, orderKeys, orderCount, orderScan, orderWrite}) readiness.push_back(h);
        } else if (orderMode == ParticleOrderMode::Identity) {
            // Ticket 32: the identity list, written once; F16 ticket 33b: "Particle draw arguments" follows it ("Particle step" writes it).
            const u64 bytes = static_cast<u64>(capacity) * sizeof(u32);
            orderLists = newBuffer(particleDrawRegionOffset(capacity, false) + PARTICLE_DRAW_REGION_BYTES, MTL::ResourceStorageModePrivate,
                                   MemoryCategory::Scene, "Particle order lists"); // F16 ticket 33b: + "Particle draw arguments"
            const UploadRing::Slice staging = context.stagingAllocate(bytes);
            std::vector<u32> identity(capacity, 0u);
            for (u32 i = 0; i < capacity; ++i) identity[i] = i;
            std::memcpy(staging.cpu, identity.data(), static_cast<size_t>(bytes));
            MTL::Buffer* const dst = orderLists;
            context.commitResidency();
            context.enqueueUpload([staging, dst, bytes](MTL4::ComputeCommandEncoder* encoder) {
                encoder->copyFromBuffer(staging.buffer, staging.offset, dst, 0, bytes);
            });
            context.flushUploads();
        }
        // F16 ticket 33b: "Particle draw arguments" zeroed (a frame before the first step draws nothing), one table per frame slot and the
        // argument kernel, which joins the readiness list (directive R20).
        drawOffset = particleDrawRegionOffset(capacity, orderMode == ParticleOrderMode::Sorted);
        zeroDrawRegion();
        for (MTL4::ArgumentTable*& t : drawTables) t = lighting::table(context, PD_BUFFER_BIND_COUNT, 1);
        drawArgs = pipelines.request(lighting::kernel("particle_draw_args"));
        readiness.push_back(drawArgs);
        active = true;
        control.noteActivated();
    }

    // F16 ticket 33b: "Particle draw arguments" = 0 through the upload queue (the identity list's pattern above): no threadgroup, count 0.
    void zeroDrawRegion() {
        if (!orderLists) throw std::logic_error("Particle draw arguments without the order lists (F16 ticket 33b)");
        const UploadRing::Slice staging = context.stagingAllocate(PARTICLE_DRAW_REGION_BYTES);
        std::memset(staging.cpu, 0, PARTICLE_DRAW_REGION_BYTES);
        MTL::Buffer* const dst = orderLists;
        const u64          offset = drawOffset;
        context.commitResidency();
        context.enqueueUpload([staging, dst, offset](MTL4::ComputeCommandEncoder* encoder) {
            encoder->copyFromBuffer(staging.buffer, staging.offset, dst, offset, PARTICLE_DRAW_REGION_BYTES);
        });
        context.flushUploads();
    }

    [[nodiscard]] bool ready() const {
        if (!active) return false;
        for (const pipe::PipelineHandle h : readiness)
            if (h == pipe::INVALID_PIPELINE || !pipelines.isFinal(h)) return false;
        if (!particleCollisionReady(collides, updateDepth != pipe::INVALID_PIPELINE && pipelines.isFinal(updateDepth), depthCopyReady))
            return false; // ticket 34 (R20)
        if (!particleLightReady(lit, lightServedFinal())) return false; // F16 ticket 35a (R20): the served lighting kernel while a lit emitter exists
        if (!particleSoftReady(soft, depthCopyReady)) return false; // F16 ticket 35b (R20): the opaque depth copy while a soft emitter exists
        return true;
    }

    void loadScene(const ECS& ecs) {
        if (active) context.waitIdle();
        control.reset();
        if (active) std::memset(state->contents(), 0, state->length());
        if (ParticleStepControl::wantsActivation(ecs)) activate();
        updateLighting(ecs); // F16 ticket 35a: a scene loaded with a lit emitter requests its lighting kernels and waits (decision 11 R7)
        if (lit) waitLighting();
    }

    [[nodiscard]] bool sync(const ECS& ecs, float dt, u32 frameIndex) {
        if (!active && ParticleStepControl::wantsActivation(ecs)) activate();
        updateCollision(ecs); // ticket 34
        updateLighting(ecs);  // F16 ticket 35a
        updateSoft(ecs);      // F16 ticket 35b
        return control.sync(ecs, active, ready(), dt, frameIndex);
    }

    void prepareFrame(u32 slot, u64 frameIndex) {
        if (!control.present()) return;
        // The slot's previous frame has completed (MetalContext::beginFrame) and its counters were consumed.
        std::memset(counters[slot]->contents(), 0, static_cast<size_t>(PARTICLE_COUNTER_HEADER) * sizeof(u32));
        const auto emitters = control.table().emitters();
        const u64 bytes = emitters.size() * sizeof(GPUEmitter);
        auto slice = context.frameUploads().allocate(bytes);
        std::memcpy(slice.cpu, emitters.data(), static_cast<size_t>(bytes));
        // Ticket 31b `seed`: the uploaded table only; the CPU table and the twin keep the seed.
        if (corrupt == PARTICLE_CORRUPT_SEED) corruptParticleSeeds({reinterpret_cast<GPUEmitter*>(slice.cpu), emitters.size()});
        emittersAddress = slice.gpu;
        GPUParticleParams params = control.params(capacity, static_cast<u32>(frameIndex));
        if (collides) fillParticleCollisionParams(params, collisionViewProjection.data(), collisionWidth, collisionHeight, collisionGuide); // ticket 34
        params.corrupt = corruptOption; // 0 without the switch: the upload is the base's; no step kernel reads it (33b and 35b do)
        if (orderMode == ParticleOrderMode::Sorted) fillParticleOrderParams(params, orderView.data(), orderNear);
        if (orderMode != ParticleOrderMode::Sorted) fillParticleViewParams(params, orderView.data(), orderNear); // F16 ticket 33b (33a R4)
        if (lit) fillParticleLightParams(params, lightLights, lightEnvironment, lightRtServed, lightGi != nullptr); // F16 ticket 35a
        orderRanLast = orderMode == ParticleOrderMode::Sorted; // ticket 32
        if (checkEnabled) lastParams = params;
        paramsAddress = lighting::upload(context, params);
        frameSlot = slot;
        frameSource = control.sourcePool();
        drawPool = pools[frameSource ^ 1u]->gpuAddress(); // F16 ticket 33b: the pool this frame's step writes, which the draw reads
        control.recordSlot(slot); // flips the pool for the next step
        if (lit) prepareLighting(slot); // F16 ticket 35a
    }

    void addToGraph(rg::RenderGraph& graph) {
        using namespace rg;
        if (!active || !control.present()) return;
        const u64 poolBytes = pools[0]->length();
        previousRef = graph.importBuffer("Particle pool previous", {poolBytes}, ImportContentsDefined | ImportOutput);
        currentRef = graph.importBuffer("Particle pool current", {poolBytes}, ImportContentsDefined | ImportOutput);
        scratchRef = graph.importBuffer("Particle scratch", {scratch->length()}, ImportOutput);
        stateRef = graph.importBuffer("Particle state", {state->length()}, ImportContentsDefined | ImportOutput);
        countersRef = graph.importBuffer("Particle counters", {counters[0]->length()}, ImportPerFrame | ImportOutput);
        // F16 ticket 33b: with --particle-sort off "Particle step" writes "Particle draw arguments" after the persistent identity list (its
        // first access waits for the previous frame, barrier_plan.h); with --particle-sort on "Particle order" writes them.
        const BufferRef identityLists =
            orderMode == ParticleOrderMode::Identity
                ? graph.importBuffer("Particle order lists", {orderLists->length()}, ImportContentsDefined | ImportOutput)
                : BufferRef{};
        graph.addPass(
            std::string(f16::pass::kParticleStep), PassType::Compute,
            [&](PassBuilder& b) {
                b.read(previousRef, Usage::ShaderRead, StageDispatch);
                previousRef = b.write(previousRef, Usage::ShaderWrite, StageDispatch);
                currentRef = b.write(currentRef, Usage::ShaderWrite, StageDispatch);
                scratchRef = b.write(scratchRef, Usage::ShaderWrite, StageDispatch);
                b.read(stateRef, Usage::ShaderRead, StageDispatch);
                stateRef = b.write(stateRef, Usage::ShaderWrite, StageDispatch);
                countersRef = b.write(countersRef, Usage::ShaderWrite, StageDispatch);
                graphCollides = collides;
                if (collides) {
                    // Ticket 34: the copy is present whenever the module is ready with a colliding scene (R7); the guide exists with the shadow module.
                    if (!depthCopyRef.valid() || collisionGuide != guideRef.valid())
                        throw std::logic_error("Particle step: the depth collision has no opaque depth copy or the guide does not match the step constants");
                    declareParticleCollisionReads(b, depthCopyRef, collisionGuide ? guideRef : rg::TextureRef{});
                }
                if (identityLists.valid()) orderRef = b.write(identityLists, Usage::ShaderWrite, StageDispatch); // F16 ticket 33b: the args
                b.setProfileShaders("particle_update,particle_compact_scan,particle_compact_write,particle_spawn");
                if (collides) b.setProfileShaders("particle_update_depth,particle_compact_scan,particle_compact_write,particle_spawn"); // ticket 34
            },
            [this](PassContext& ctx) { encode(ctx); });
        if (orderMode == ParticleOrderMode::Sorted) {
            // Ticket 32: persistent, written by the graph (its first access waits for the previous frame, barrier_plan.h).
            const rg::BufferRef lists = graph.importBuffer("Particle order lists", {orderLists->length()}, ImportContentsDefined | ImportOutput);
            orderRef = declareParticleOrderPass(graph, currentRef, stateRef, lists, [this](PassContext& ctx) { encodeOrder(ctx); });
        }
        // F16 ticket 35a: "Particle lighting" after the order (or the step) while a lit emitter exists (present() implies its served kernel is
        // final, R20): the pool and the state this graph's step wrote, the DDGI states and both atlases with GI, the RT trace resources while
        // particle_light_rt is served; it writes the persistent "Particle lit records".
        graphLit     = lit && litAllocated;
        graphLightRt = graphLit && lightRtServed;
        graphLightGi = graphLit && lightGi != nullptr;
        litRef       = BufferRef{};
        if (graphLit) {
            ParticleLightGraphInputs in;
            in.pool  = currentRef;
            in.state = stateRef;
            in.lit   = importParticleLitRecords(graph, litRecords->length());
            if (graphLightGi) {
                const GiPasses::ReadResources gi = lightGi->readResources();
                if (!gi.stateRef.valid() || !gi.irradiance.valid() || !gi.moments.valid())
                    throw std::logic_error("Particle lighting: the DDGI graph producer must be declared first (F16 ticket 35a)");
                in.probeStates = gi.stateRef;
                in.irradiance  = gi.irradiance;
                in.moments     = gi.moments;
            }
            if (graphLightRt) in.traceReads = [rt = lightRt](PassBuilder& b) { rt->declareTraceReads(b); };
            litRef = declareParticleLightPass(graph, in, [this](PassContext& ctx) { encodeLight(ctx); });
        }
        // F16 ticket 35b: the soft fade of this graph's particle draw.  present() implies the copy was ready at its last update, and the glass
        // lane's consumer bit (set from softFade() before the key) puts "Opaque depth copy" into this graph: ticket 34's rule.
        graphSoft = soft;
        if (graphSoft && !depthCopyRef.valid())
            throw std::logic_error("Particle draw: a soft emitter without this graph's opaque depth copy (F16 ticket 35b)");
    }

    void bindFrame(MetalGraphExecutor& executor) {
        if (!active || !control.present()) return;
        executor.bindBuffer(previousRef, pools[frameSource]);
        executor.bindBuffer(currentRef, pools[frameSource ^ 1u]);
        executor.bindBuffer(scratchRef, scratch);
        executor.bindBuffer(stateRef, state);
        executor.bindBuffer(countersRef, counters[frameSlot]);
        if (orderMode != ParticleOrderMode::None) executor.bindBuffer(orderRef, orderLists); // ticket 32; F16 ticket 33b: the identity list too
        if (graphLit) executor.bindBuffer(litRef, litRecords); // F16 ticket 35a
        // F16 ticket 35b (the 35a review's item 1): the RT consumer's slot table for the pipeline object this frame encodes, prepared here,
        // after every pipeline drain of the frame (the capture's PipelineCache::waitAllFinal runs after prepareF16Particles, engine.cpp), as
        // TransparencyPasses::prepareSunRay does in its bindFrame; RtConsumer::prepare remakes the table when the object or the generation changed.
        if (graphLightRt) lightConsumer->prepare(frameSlot, lightTraced);
    }

    // A kernel dispatched with a full group needs a pipeline that allows that many threads (the F5 cull kernels assume 1024).
    MTL::ComputePipelineState* kernelState(pipe::PipelineHandle handle, u32 group, const char* name) const {
        MTL::ComputePipelineState* pso = pipelines.compute(handle);
        if (!pso) throw std::logic_error(std::string("Particle step: no pipeline for ") + name);
        if (pso->maxTotalThreadsPerThreadgroup() < group)
            throw std::logic_error(std::string("Particle step: ") + name + " allows fewer threads per threadgroup than " + std::to_string(group));
        return pso;
    }

    void encode(rg::PassContext& ctx) {
        auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        MTL::ComputePipelineState* updateState = kernelState(update, PARTICLE_STEP_GROUP, "particle_update");
        MTL::ComputePipelineState* scanState = kernelState(scan, PARTICLE_STEP_GROUP, "particle_compact_scan");
        MTL::ComputePipelineState* writeState = kernelState(write, PARTICLE_STEP_GROUP, "particle_compact_write");
        MTL::ComputePipelineState* spawnState = kernelState(spawn, PARTICLE_SPAWN_GROUP, "particle_spawn");

        MTL4::ArgumentTable* t = tables[frameSlot];
        t->setAddress(paramsAddress, PS_PARAMS);
        t->setAddress(emittersAddress, PS_EMITTERS);
        t->setAddress(pools[frameSource]->gpuAddress(), PS_SOURCE);
        t->setAddress(pools[frameSource ^ 1u]->gpuAddress(), PS_DEST);
        t->setAddress(scratch->gpuAddress(), PS_FLAGS);
        t->setAddress(scratch->gpuAddress() + groupsOffset, PS_GROUPS);
        t->setAddress(state->gpuAddress(), PS_STATE);
        t->setAddress(counters[frameSlot]->gpuAddress(), PS_COUNTERS);
        encoder->setArgumentTable(t);
        if (graphCollides) {
            // Ticket 34: the slot's collision table carries the same eight addresses and the copy and the guide (the copy itself without a
            // guide: a valid texture the kernel never reads, its flag is off).
            MTL4::ArgumentTable* c = collisionTables[frameSlot];
            c->setAddress(paramsAddress, PS_PARAMS);
            c->setAddress(emittersAddress, PS_EMITTERS);
            c->setAddress(pools[frameSource]->gpuAddress(), PS_SOURCE);
            c->setAddress(pools[frameSource ^ 1u]->gpuAddress(), PS_DEST);
            c->setAddress(scratch->gpuAddress(), PS_FLAGS);
            c->setAddress(scratch->gpuAddress() + groupsOffset, PS_GROUPS);
            c->setAddress(state->gpuAddress(), PS_STATE);
            c->setAddress(counters[frameSlot]->gpuAddress(), PS_COUNTERS);
            auto* depth = static_cast<MTL::Texture*>(ctx.texture(depthCopyRef));
            auto* guide = static_cast<MTL::Texture*>(ctx.texture(guideRef.valid() ? guideRef : depthCopyRef));
            if (!depth || !guide) throw std::logic_error("Particle step: the depth collision has a missing texture");
            c->setTexture(depth->gpuResourceID(), PS_DEPTH_COPY);
            c->setTexture(guide->gpuResourceID(), PS_NORMAL_GUIDE);
            encoder->setArgumentTable(c);
            updateState = kernelState(updateDepth, PARTICLE_STEP_GROUP, "particle_update_depth");
        }

        // The update always dispatches `capacity` threads: the encoder is never empty and the command count is constant (O8).
        const MTL::Size group = MTL::Size::Make(PARTICLE_STEP_GROUP, 1, 1);
        encoder->setComputePipelineState(updateState);
        encoder->dispatchThreadgroups(MTL::Size::Make(groupCount, 1, 1), group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(scanState);
        encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(writeState);
        encoder->dispatchThreadgroups(MTL::Size::Make(groupCount, 1, 1), group);
        dispatchBarrier(encoder);
        const u32 spawnThreads = std::max(capacity, static_cast<u32>(control.table().emitters().size()));
        const u32 spawnGroups = (spawnThreads + PARTICLE_SPAWN_GROUP - 1u) / PARTICLE_SPAWN_GROUP;
        encoder->setComputePipelineState(spawnState);
        encoder->dispatchThreadgroups(MTL::Size::Make(spawnGroups, 1, 1), MTL::Size::Make(PARTICLE_SPAWN_GROUP, 1, 1));
        if (orderMode == ParticleOrderMode::Identity) encodeDrawArgs(encoder); // F16 ticket 33b: --particle-sort off: the kernel ends the step
    }

    // F16 ticket 33b: particle_draw_args (one thread) after a Dispatch -> Dispatch barrier: it reads PARTICLE_STATE_ALIVE (the spawn wrote
    // it) and writes the indirect mesh arguments and the range record of the draw.
    void encodeDrawArgs(MTL4::ComputeCommandEncoder* encoder) {
        MTL::ComputePipelineState* argsState = kernelState(drawArgs, 1u, "particle_draw_args");
        MTL4::ArgumentTable*       t = drawTables[frameSlot];
        const MTL::GPUAddress      lists = orderLists->gpuAddress();
        t->setAddress(state->gpuAddress(), PD_STATE);
        t->setAddress(lists + drawOffset, PD_ARGS);
        t->setAddress(lists + drawOffset + PARTICLE_DRAW_RANGE_OFFSET, PD_RANGE);
        t->setAddress(paramsAddress, PD_PARAMS);
        dispatchBarrier(encoder);
        encoder->setArgumentTable(t);
        encoder->setComputePipelineState(argsState);
        encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), MTL::Size::Make(1, 1, 1));
    }

    // F16 ticket 35a: whether the scene holds a lit emitter (the const ECS), the served kernel (particle_light_rt while RT is active) and,
    // at the first lit emitter, the records and the requests (a counted structure change); every flip of particleLightKey moves version().
    void updateLighting(const ECS& ecs) {
        const bool want = active && particleSceneLit(ecs);
        if (want && !litAllocated) activateLighting();
        lit           = want;
        lightRtServed = want && lightRt != nullptr && lightRt->active();
        const u32 key = particleLightKey(lit, lightRtServed, lit && lightGi != nullptr);
        if (key != lightKey) {
            lightKey = key;
            ++lightVersion;
        }
    }

    // F16 ticket 35a: the first lit emitter: "Particle lit records" (with --debug-particles also their readback), the dummy atlas without GI,
    // one table per frame slot and the requests (particle_light; with --rt on also particle_light_rt and its RT consumer).
    void activateLighting() {
        const u64 bytes = static_cast<u64>(capacity) * sizeof(GPUParticleLit);
        litRecords = newBuffer(bytes, MTL::ResourceStorageModePrivate, MemoryCategory::Scene, "Particle lit records");
        if (checkEnabled) checkLit = newBuffer(bytes, MTL::ResourceStorageModeShared, MemoryCategory::Other, "Particle check lit");
        if (!lightGi) lightDummy = lighting::texture(context, 1, 1, MTL::PixelFormatRGBA32Float, "Particle lighting dummy atlas");
        for (MTL4::ArgumentTable*& t : lightTables) t = lighting::table(context, PL_BUFFER_BIND_COUNT, PL_TEXTURE_BIND_COUNT);
        lightPlain = pipelines.request(particleLightKernelDesc(false));
        if (lightRt) {
            lightTraced   = pipelines.request(particleLightKernelDesc(true));
            lightConsumer = std::make_unique<RtConsumer>(context, pipelines, *lightRt);
        }
        litAllocated = true;
    }

    // F16 ticket 35a: the load of a scene with a lit emitter waits for both requested kernels (decision 11 R7: a declared scene never defers).
    void waitLighting() {
        pipelines.waitReady(lightPlain);
        if (lightTraced != pipe::INVALID_PIPELINE) pipelines.waitReady(lightTraced);
    }

    [[nodiscard]] bool lightServedFinal() const {
        const pipe::PipelineHandle served = lightRtServed ? lightTraced : lightPlain;
        return litAllocated && served != pipe::INVALID_PIPELINE && pipelines.isFinal(served);
    }

    // F16 ticket 35a: the frame's lighting uploads (a lit emitter, the pass present): the zero probe record without GI; the slot capacity
    // while particle_light_rt is served (F16 ticket 35b: the RT consumer's slot table is prepared in bindFrame).
    void prepareLighting(u32 slot) {
        if (!lightGi) dummyProbeAddress = lighting::upload(context, GPUProbeGridParams{});
        if (!lightRtServed) return;
        slotCountAddress = lighting::upload(context, lightSlotCount);
    }

    // F16 ticket 35a: "Particle lighting": one dispatch of ceil(capacity / PARTICLE_LIGHT_GROUP) threadgroups (the alive count is on the GPU:
    // the kernel skips the indices at or beyond it) with the served kernel and the slot's table.
    void encodeLight(rg::PassContext& ctx) {
        auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        MTL::ComputePipelineState* lightState =
            kernelState(graphLightRt ? lightTraced : lightPlain, PARTICLE_LIGHT_GROUP, graphLightRt ? "particle_light_rt" : "particle_light");
        MTL4::ArgumentTable* t = lightTables[frameSlot];
        t->setAddress(paramsAddress, PL_PARAMS);
        t->setAddress(emittersAddress, PL_EMITTERS);
        t->setAddress(pools[frameSource ^ 1u]->gpuAddress(), PL_POOL);
        t->setAddress(state->gpuAddress(), PL_STATE);
        t->setAddress(litRecords->gpuAddress(), PL_LIT);
        if (graphLightGi) {
            const GiPasses::ReadResources gi = lightGi->readResources();
            auto* irradiance = static_cast<MTL::Texture*>(ctx.texture(gi.irradiance));
            auto* moments    = static_cast<MTL::Texture*>(ctx.texture(gi.moments));
            if (gi.params == 0 || !gi.states || !irradiance || !moments)
                throw std::logic_error("Particle lighting: GI without its probe parameters, states or atlases (F16 ticket 35a)");
            t->setAddress(gi.params, PL_PROBE_GRID);
            t->setAddress(gi.states->gpuAddress(), PL_PROBE_STATES);
            t->setTexture(irradiance->gpuResourceID(), PL_TEX_IRRADIANCE);
            t->setTexture(moments->gpuResourceID(), PL_TEX_MOMENTS);
        } else {
            t->setAddress(dummyProbeAddress, PL_PROBE_GRID);
            t->setAddress(litRecords->gpuAddress(), PL_PROBE_STATES); // never read: PARTICLE_PARAM_GI is clear
            t->setTexture(lightDummy->gpuResourceID(), PL_TEX_IRRADIANCE);
            t->setTexture(lightDummy->gpuResourceID(), PL_TEX_MOMENTS);
        }
        if (graphLightRt) {
            const AccelerationStructures::TraceResources r = lightRt->traceResources(frameSlot);
            if (!r.instances) throw std::logic_error("Particle lighting: particle_light_rt without the instance buffer (F16 ticket 35a)");
            t->setAddress(slotCountAddress, PL_SLOT_COUNT);
            t->setAddress(r.instances->gpuAddress(), PL_INSTANCES);
            lightConsumer->bind(t, PL_TLAS, PL_IFT);
        }
        encoder->setArgumentTable(t);
        encoder->setComputePipelineState(lightState);
        encoder->dispatchThreadgroups(MTL::Size::Make((capacity + PARTICLE_LIGHT_GROUP - 1u) / PARTICLE_LIGHT_GROUP, 1, 1),
                                      MTL::Size::Make(PARTICLE_LIGHT_GROUP, 1, 1));
    }

    [[nodiscard]] bool consumeCounters(u32 slot) {
        if (!active || slot >= counters.size()) return true;
        const std::span<const u32> words(static_cast<const u32*>(counters[slot]->contents()), PARTICLE_COUNTER_WORDS);
        return control.consume(slot, words);
    }

    // Ticket 34: whether the scene collides with the depth.  The depth kernel is requested at the first colliding scene (never at start-up:
    // sync runs after startupDone) and the slot tables are created with it; every flip of `collides` moves version() (the graph key).
    void updateCollision(const ECS& ecs) {
        const bool want = active && particleSceneCollides(ecs);
        if (want && updateDepth == pipe::INVALID_PIPELINE) updateDepth = pipelines.request(lighting::kernel("particle_update_depth"));
        if (want && collisionTables[0] == nullptr)
            for (MTL4::ArgumentTable*& t : collisionTables) t = lighting::table(context, PS_BUFFER_BIND_COUNT, PS_TEXTURE_BIND_COUNT);
        if (want != collides) {
            collides = want;
            ++collideVersion;
        }
    }

    // F16 ticket 35b: whether an emitter has a soft-fade distance (the const ECS); every flip moves version() (the Transparency pass gains or
    // loses its read of the opaque depth copy).
    void updateSoft(const ECS& ecs) {
        const bool want = active && particleSceneSoft(ecs);
        if (want != soft) {
            soft = want;
            ++softVersion;
        }
    }

    // Ticket 31b: after the frame's submit.  Waits for the GPU, copies the pool this frame's step wrote into the shared readback buffer
    // through the upload queue (the checkGpuScene pattern), compares it with the twin and writes the dump.
    [[nodiscard]] CheckOutcome check(u64 frame) {
        CheckOutcome outcome;
        if (!checkEnabled || !active || !control.present()) return outcome; // nothing was stepped this frame: no line, not counted
        context.waitIdle();
        const u32 aliveWord = static_cast<const u32*>(state->contents())[PARTICLE_STATE_ALIVE];
        const u32 copied = std::min(aliveWord, capacity);
        if (copied != 0) {
            MTL::Buffer* current = pools[frameSource ^ 1u]; // the pool this frame's step wrote (never control.sourcePool(): it flipped)
            context.commitResidency();
            context.enqueueUpload([&](MTL4::ComputeCommandEncoder* encoder) {
                encoder->copyFromBuffer(current, 0, checkPool, 0, static_cast<u64>(copied) * sizeof(GPUParticle));
                if (graphLit && checkLit) // F16 ticket 35a: this frame's lit records, pool order
                    encoder->copyFromBuffer(litRecords, 0, checkLit, 0, static_cast<u64>(copied) * sizeof(GPUParticleLit));
            });
            context.flushUploads();
        }
        std::array<std::span<const u32>, METAL_FRAMES_IN_FLIGHT> words;
        for (u32 s = 0; s < METAL_FRAMES_IN_FLIGHT; ++s)
            words[s] = std::span<const u32>(static_cast<const u32*>(counters[s]->contents()), PARTICLE_COUNTER_WORDS);
        const std::vector<u64> gpuDropped = control.droppedBySlot(words);
        const std::span<const GPUParticle> pool(static_cast<const GPUParticle*>(checkPool->contents()), copied);
        const ParticleResim& twin = *control.twin();
        ParticleCheckInput input;
        input.frame = frame;
        input.step = control.stepIndex();
        input.gpuAlive = aliveWord;
        input.gpuPool = pool;
        input.gpuDropped = gpuDropped;
        input.emitters = control.table().emitters();
        outcome.result = compareParticlePool(input, twin.pool(), particleSlotDrops(twin));
        outcome.order = checkOrder(pool, copied); // ticket 32
        outcome.checked = true;
        ++checkCount;
        if (!outcome.result.pass() || !outcome.order.pass()) ++checkFailureCount;
        if (!dumpDirectory.empty()) {
            ParticleDumpInfo info;
            info.step = control.stepIndex();
            info.alive = aliveWord;
            info.capacity = capacity;
            info.spawned = particleSlotSpawns(twin); // the uploaded spawn counts: the same table
            info.dropped = gpuDropped;
            info.died = particleDiedBySlot(info.spawned, gpuDropped, pool);
            info.engine = true;
            info.frame = frame;
            info.emitters = control.table().emitters();
            info.params = lastParams;
            (void)writeParticleDump(dumpDirectory, "pool-" + std::to_string(frame), pool, info, outcome.dumpError);
            if (outcome.order.checked && outcome.dumpError.empty())
                (void)writeParticleOrderDump(dumpDirectory, "order-" + std::to_string(frame),
                                             {static_cast<const u32*>(orderCheck->contents()), copied}, outcome.dumpError);
            if (graphLit && checkLit && outcome.dumpError.empty()) // F16 ticket 35a: `lit-<frame>.bin`
                (void)writeParticleLitDump(dumpDirectory, "lit-" + std::to_string(frame),
                                           {static_cast<const GPUParticleLit*>(checkLit->contents()), copied}, outcome.dumpError);
        }
        return outcome;
    }

    // Ticket 32: the "Particle order" pass, five dispatches with a Dispatch -> Dispatch barrier between consecutive ones.
    void encodeOrder(rg::PassContext& ctx) {
        auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
        MTL::ComputePipelineState* clearState = kernelState(orderClear, PARTICLE_STEP_GROUP, "particle_order_clear");
        MTL::ComputePipelineState* keysState = kernelState(orderKeys, PARTICLE_STEP_GROUP, "particle_order_keys");
        MTL::ComputePipelineState* countState = kernelState(orderCount, PARTICLE_STEP_GROUP, "particle_order_count");
        MTL::ComputePipelineState* scanState = kernelState(orderScan, PARTICLE_STEP_GROUP, "particle_order_scan");
        MTL::ComputePipelineState* writeState = kernelState(orderWrite, PARTICLE_STEP_GROUP, "particle_order_write");

        MTL4::ArgumentTable*  t = orderTables[frameSlot];
        const MTL::GPUAddress lists = orderLists->gpuAddress();
        t->setAddress(paramsAddress, PO_PARAMS);
        t->setAddress(pools[frameSource ^ 1u]->gpuAddress(), PO_POOL);
        t->setAddress(state->gpuAddress(), PO_STATE);
        t->setAddress(lists + orderLayout.order, PO_ORDER);
        t->setAddress(lists + orderLayout.keys, PO_KEYS);
        t->setAddress(lists + orderLayout.rank, PO_RANK);
        t->setAddress(lists + orderLayout.hist, PO_HIST);
        t->setAddress(lists + orderLayout.header, PO_HEADER);
        encoder->setArgumentTable(t);

        const MTL::Size group = MTL::Size::Make(PARTICLE_STEP_GROUP, 1, 1);
        const MTL::Size groups = MTL::Size::Make(groupCount, 1, 1);
        encoder->setComputePipelineState(clearState);
        encoder->dispatchThreadgroups(groups, group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(keysState);
        encoder->dispatchThreadgroups(groups, group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(countState);
        encoder->dispatchThreadgroups(groups, group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(scanState);
        encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
        dispatchBarrier(encoder);
        encoder->setComputePipelineState(writeState);
        encoder->dispatchThreadgroups(groups, group);
        encodeDrawArgs(encoder); // F16 ticket 33b: the argument kernel ends "Particle order"
    }

    // Ticket 32: reads the list (and, Sorted, the two bound words) back after check()'s waitIdle, through the upload queue like the pool.
    [[nodiscard]] ParticleOrderCheck checkOrder(std::span<const GPUParticle> pool, u32 copied) {
        if (orderMode == ParticleOrderMode::None) return {};
        const bool sorted = orderMode == ParticleOrderMode::Sorted;
        const u64  headerOffset = static_cast<u64>(capacity) * sizeof(u32);
        if (copied != 0) {
            context.commitResidency();
            context.enqueueUpload([&](MTL4::ComputeCommandEncoder* encoder) {
                encoder->copyFromBuffer(orderLists, 0, orderCheck, 0, static_cast<u64>(copied) * sizeof(u32));
                if (sorted) encoder->copyFromBuffer(orderLists, orderLayout.header, orderCheck, headerOffset, 2u * sizeof(u32));
            });
            context.flushUploads();
        }
        const u32* words = static_cast<const u32*>(orderCheck->contents());
        u32        keyMin = 0xffffffffu;
        u32        keyMax = 0u;
        if (sorted && copied != 0) {
            keyMin = words[capacity];
            keyMax = words[capacity + 1u];
        }
        return compareParticleOrder({words, copied}, keyMin, keyMax, pool, lastParams, orderMode);
    }
};

ParticlePasses::ParticlePasses(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options)
    : impl_(std::make_unique<Impl>(context, pipelines, options)) {}
ParticlePasses::~ParticlePasses() = default;

void ParticlePasses::loadScene(const ECS& ecs) { impl_->loadScene(ecs); }
bool ParticlePasses::sync(const ECS& ecs, float dt, u32 frameIndex) { return impl_->sync(ecs, dt, frameIndex); }
void ParticlePasses::dropUnsubmittedSync() { impl_->control.dropUnsubmittedSync(); }
void ParticlePasses::prepareFrame(u32 slot, u64 frameIndex) { impl_->prepareFrame(slot, frameIndex); }
void ParticlePasses::setOrderView(const float view[16], float nearPlane) {
    std::copy(view, view + 16, impl_->orderView.begin());
    impl_->orderNear = nearPlane;
}
void ParticlePasses::addToGraph(rg::RenderGraph& graph) { impl_->addToGraph(graph); }
void ParticlePasses::bindFrame(MetalGraphExecutor& executor) { impl_->bindFrame(executor); }
bool ParticlePasses::consumeCounters(u32 slot) { return impl_->consumeCounters(slot); }
void ParticlePasses::setDepthCopyReady(bool ready) { impl_->depthCopyReady = ready; }
bool ParticlePasses::collidesWithDepth() const { return impl_->collides; }
void ParticlePasses::setCollisionCamera(const float viewProjection[16], u32 width, u32 height, bool guide) {
    std::memcpy(impl_->collisionViewProjection.data(), viewProjection, sizeof(float) * 16);
    impl_->collisionWidth = width;
    impl_->collisionHeight = height;
    impl_->collisionGuide = guide;
}
void ParticlePasses::setCollisionInputs(rg::TextureRef depthCopy, rg::TextureRef guide) {
    impl_->depthCopyRef = depthCopy;
    impl_->guideRef = guide;
}
void ParticlePasses::setLightingSources(AccelerationStructures* rt, const GiPasses* gi) { // F16 ticket 35a
    impl_->lightRt = rt;
    impl_->lightGi = gi;
}
void ParticlePasses::setLightingFrame(std::span<const GPULight> lights, const std::array<float, 3>& environment, u32 slotCapacity) { // F16 ticket 35a
    if (!impl_->lit) return; // no per-frame CPU work without a lit emitter (sync's updateLighting ran earlier in the frame)
    impl_->lightLights.assign(lights.begin(), lights.end());
    impl_->lightEnvironment = environment;
    impl_->lightSlotCount   = slotCapacity;
}
bool ParticlePasses::lit() const { return present() && impl_->graphLit; } // F16 ticket 35a
bool ParticlePasses::litScene() const { return impl_->lit; }   // F16 ticket 35b
bool ParticlePasses::softFade() const { return impl_->soft; }  // F16 ticket 35b
rg::TextureRef ParticlePasses::softDepthRef() const { return impl_->graphSoft ? impl_->depthCopyRef : rg::TextureRef{}; } // F16 ticket 35b
ParticlePasses::CheckOutcome ParticlePasses::check(u64 frame) { return impl_->check(frame); }
u64 ParticlePasses::checks() const { return impl_->checkCount; }
u64 ParticlePasses::checkFailures() const { return impl_->checkFailureCount; }
bool ParticlePasses::ready() const { return impl_->ready(); }
bool ParticlePasses::present() const { return impl_->active && impl_->control.present(); }
u64 ParticlePasses::version() const { return impl_->control.version() + impl_->collideVersion + impl_->lightVersion + impl_->softVersion; } // ticket 34: the step pass gains / loses its depth reads; F16 ticket 35a: the lighting pass; 35b: the copy read of the particle draw
u64 ParticlePasses::stepIndex() const { return impl_->control.stepIndex(); }
ParticleStepControl::Totals ParticlePasses::totals() const { return impl_->control.totals(); }
rg::BufferRef ParticlePasses::poolRef() const { return impl_->currentRef; }
rg::BufferRef ParticlePasses::stateRef() const { return impl_->stateRef; }
rg::BufferRef ParticlePasses::orderRef() const { return impl_->orderRef; }
bool ParticlePasses::orderRan() const { return impl_->orderRanLast; }
u32 ParticlePasses::capacity() const { return impl_->capacity; }
ParticlePasses::DrawRefs ParticlePasses::drawRefs() const { // F16 ticket 33b; 35a: the lit records
    return DrawRefs{impl_->currentRef, impl_->orderRef, impl_->graphLit ? impl_->litRef : rg::BufferRef{}};
}

ParticlePasses::DrawBindings ParticlePasses::drawBindings() const { // F16 ticket 33b
    const Impl&  m = *impl_;
    DrawBindings b;
    if (!present() || m.orderLists == nullptr) return b;
    const MTL::GPUAddress lists = m.orderLists->gpuAddress();
    b.pool     = m.drawPool;
    b.order    = lists + m.orderLayout.order; // ticket 32's order region (0); the identity list starts the buffer too
    b.args     = lists + m.drawOffset;
    b.range    = lists + m.drawOffset + PARTICLE_DRAW_RANGE_OFFSET;
    b.params   = m.paramsAddress;
    b.emitters = m.emittersAddress;
    b.lit      = m.graphLit && m.litRecords ? m.litRecords->gpuAddress() : 0; // F16 ticket 35a
    return b;
}

} // namespace phosphor
