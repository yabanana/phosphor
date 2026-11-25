#include "platform/metal/particle_passes.h"

#include "core/launch_options.h"
#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_check.h"
#include "renderer/particle_layout.h"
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

    // Ticket 31b: the check, the dump and the corruption switches (all off without --debug-particles*).
    bool              checkEnabled = false;
    u32               corrupt = PARTICLE_CORRUPT_NONE;       // the part of the option a step kernel acts on (order, seed, drop)
    u32               corruptOption = PARTICLE_CORRUPT_NONE; // the option's index, written to GPUParticleParams::corrupt
    std::string       dumpDirectory;
    MTL::Buffer*      checkPool = nullptr; // shared readback copy of the current pool
    GPUParticleParams lastParams{};
    u64               checkCount = 0, checkFailureCount = 0;

    Impl(MetalContext& c, PipelineCache& p, const LaunchOptions& o) : context(c), pipelines(p), requestedCapacity(o.particleCapacity) {
        corruptOption = o.debugParticlesCorrupt;
        corrupt = particleStepCorrupt(corruptOption);
        if (o.debugParticles != 0) {
            checkEnabled = true;
            dumpDirectory = o.debugParticlesDump;
            // Created here, so that no check allocates in a measured frame (O7).
            checkPool = newBuffer(static_cast<u64>(requestedCapacity) * sizeof(GPUParticle), MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                  "Particle check pool");
            control.enableTwin(requestedCapacity);
        }
    }

    ~Impl() {
        context.waitIdle();
        release();
        context.memory().release(checkPool, MemoryCategory::Other);
    }

    void release() {
        for (MTL4::ArgumentTable*& t : tables) {
            if (t) t->release();
            t = nullptr;
        }
        for (MTL::Buffer* b : pools) context.memory().release(b, MemoryCategory::Scene);
        context.memory().release(scratch, MemoryCategory::Scene);
        context.memory().release(state, MemoryCategory::Scene);
        for (MTL::Buffer* b : counters) context.memory().release(b, MemoryCategory::Other);
        pools = {};
        scratch = state = nullptr;
        counters = {};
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
        active = true;
        control.noteActivated();
    }

    [[nodiscard]] bool ready() const {
        if (!active) return false;
        for (const pipe::PipelineHandle h : readiness)
            if (h == pipe::INVALID_PIPELINE || !pipelines.isFinal(h)) return false;
        return true;
    }

    void loadScene(const ECS& ecs) {
        if (active) context.waitIdle();
        control.reset();
        if (active) std::memset(state->contents(), 0, state->length());
        if (ParticleStepControl::wantsActivation(ecs)) activate();
    }

    [[nodiscard]] bool sync(const ECS& ecs, float dt, u32 frameIndex) {
        if (!active && ParticleStepControl::wantsActivation(ecs)) activate();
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
        params.corrupt = corruptOption; // 0 without the switch: the upload is the base's; no step kernel reads it (33b and 35b do)
        if (checkEnabled) lastParams = params;
        paramsAddress = lighting::upload(context, params);
        frameSlot = slot;
        frameSource = control.sourcePool();
        control.recordSlot(slot); // flips the pool for the next step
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
                b.setSideEffect(); // until 33b reads the pool
                b.setProfileShaders("particle_update,particle_compact_scan,particle_compact_write,particle_spawn");
            },
            [this](PassContext& ctx) { encode(ctx); });
    }

    void bindFrame(MetalGraphExecutor& executor) {
        if (!active || !control.present()) return;
        executor.bindBuffer(previousRef, pools[frameSource]);
        executor.bindBuffer(currentRef, pools[frameSource ^ 1u]);
        executor.bindBuffer(scratchRef, scratch);
        executor.bindBuffer(stateRef, state);
        executor.bindBuffer(countersRef, counters[frameSlot]);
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
    }

    [[nodiscard]] bool consumeCounters(u32 slot) {
        if (!active || slot >= counters.size()) return true;
        const std::span<const u32> words(static_cast<const u32*>(counters[slot]->contents()), PARTICLE_COUNTER_WORDS);
        return control.consume(slot, words);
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
        outcome.checked = true;
        ++checkCount;
        if (!outcome.result.pass()) ++checkFailureCount;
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
        }
        return outcome;
    }
};

ParticlePasses::ParticlePasses(MetalContext& context, PipelineCache& pipelines, const LaunchOptions& options)
    : impl_(std::make_unique<Impl>(context, pipelines, options)) {}
ParticlePasses::~ParticlePasses() = default;

void ParticlePasses::loadScene(const ECS& ecs) { impl_->loadScene(ecs); }
bool ParticlePasses::sync(const ECS& ecs, float dt, u32 frameIndex) { return impl_->sync(ecs, dt, frameIndex); }
void ParticlePasses::prepareFrame(u32 slot, u64 frameIndex) { impl_->prepareFrame(slot, frameIndex); }
void ParticlePasses::addToGraph(rg::RenderGraph& graph) { impl_->addToGraph(graph); }
void ParticlePasses::bindFrame(MetalGraphExecutor& executor) { impl_->bindFrame(executor); }
bool ParticlePasses::consumeCounters(u32 slot) { return impl_->consumeCounters(slot); }
ParticlePasses::CheckOutcome ParticlePasses::check(u64 frame) { return impl_->check(frame); }
u64 ParticlePasses::checks() const { return impl_->checkCount; }
u64 ParticlePasses::checkFailures() const { return impl_->checkFailureCount; }
bool ParticlePasses::ready() const { return impl_->ready(); }
bool ParticlePasses::present() const { return impl_->active && impl_->control.present(); }
u64 ParticlePasses::version() const { return impl_->control.version(); }
u64 ParticlePasses::stepIndex() const { return impl_->control.stepIndex(); }
ParticleStepControl::Totals ParticlePasses::totals() const { return impl_->control.totals(); }
rg::BufferRef ParticlePasses::poolRef() const { return impl_->currentRef; }
rg::BufferRef ParticlePasses::stateRef() const { return impl_->stateRef; }
u32 ParticlePasses::capacity() const { return impl_->capacity; }

} // namespace phosphor
