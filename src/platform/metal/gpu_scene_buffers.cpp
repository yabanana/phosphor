#include "platform/metal/gpu_scene_buffers.h"

#include "core/log.h"
#include "core/log_pacing.h"
#include "core/profile.h"
#include "platform/metal/gpu_memory.h"
#include "renderer/gpu_queue.h"
#include "renderer/scene_store.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace phosphor {

namespace {

constexpr u32 kQueues = SCENE_MAX_LEVELS - 1; // queues 1..7 (queue 0 is CPU-written)

u32 grow(u32 current, u32 needed) {
    if (needed <= current) return current;
    return std::max(needed, current + current / 2);
}

template <typename T>
u64 bytesOf(std::span<const T> s) {
    return static_cast<u64>(s.size()) * sizeof(T);
}

template <typename T>
T* required(T* resource, const char* label) {
    if (!resource) throw std::runtime_error(std::string("Allocation failed: ") + label);
    return resource;
}

} // namespace

GpuSceneBuffers::GpuSceneBuffers(MetalContext& context) : context_(context) {}

GpuSceneBuffers::~GpuSceneBuffers() { releaseAll(); }

MTL::Buffer* GpuSceneBuffers::privateBuffer(u64 size, const char* label) {
    return required(context_.memory().newBuffer(std::max<u64>(size, 16), MTL::ResourceStorageModePrivate,
                                                MemoryCategory::Scene, label),
                    label);
}

MTL::Buffer* GpuSceneBuffers::sharedBuffer(u64 size, const char* label) {
    return required(context_.memory().newBuffer(std::max<u64>(size, 16), MTL::ResourceStorageModeShared,
                                                MemoryCategory::Scene, label),
                    label);
}

void GpuSceneBuffers::releaseAll() {
    GpuMemory& m = context_.memory();
    for (MTL::Buffer** b : {&instances_, &materials_, &extensions_, &nodes_, &motions_, &identity_, &buckets_, &commandBuckets_,
                            &childOffsets_, &childSlots_, &motionSlots_, &queues_, &motionParents_}) {
        m.release(*b, MemoryCategory::Scene);
        *b = nullptr;
    }
    for (FrameSet& f : frames_) {
        for (MTL::Buffer** b : {&f.flags, &f.groups, &f.visible, &f.prefix, &f.drawArgs, &f.counters, &f.container}) {
            m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
        m.release(f.icb, MemoryCategory::Scene);
        f.icb = nullptr;
        for (MTL::Buffer** b : {&f.tContainer, &f.tDrawArgs, &f.tCounters}) { // F16 ticket 13b (directive S7)
            m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
        m.release(f.tIcb, MemoryCategory::Scene);
        f.tIcb = nullptr;
    }
    slotCap_ = materialCap_ = extensionCap_ = bucketCap_ = commandCap_ = childCap_ = motionCap_ = queueStride_ = motionParentCap_ = 0;
    tIcbCap_ = 0; // F16 ticket 13b
    identitySlots_ = 0; // sixth review item 7: the next loadAll writes the identity and the queue headers of the new buffers
}

void GpuSceneBuffers::clear() {
    releaseAll();
    wholeMirrorPending_ = false; // nothing uploaded: the next loadAll() sets it
    ++version_;
    // Eighth review: a bench switch restarts the paced logs' counts, so the new bench's first candidate and staging are logged
    // (the threshold window itself continues: loadScene's loadAll notes the load).
    thresholdUploads_ = 0;
    wholeGate_.resetFrameRingCandidates();
}

bool GpuSceneBuffers::reserve(const SceneStore& store) {
    GpuMemory& m = context_.memory();
    bool changed = false;
    const auto swap = [&](MTL::Buffer*& b, MTL::Buffer* fresh) {
        m.release(b, MemoryCategory::Scene);
        b = fresh;
        changed = true;
    };

    const u32 slots = grow(slotCap_, std::max(store.slotCapacity(), 1u));
    if (slots != slotCap_) {
        slotCap_ = slots;
        swap(instances_, privateBuffer(u64(slots) * sizeof(GPUInstance), "Scene instances"));
        swap(nodes_, privateBuffer(u64(slots) * sizeof(GPUTransformNode), "Scene nodes"));
        swap(motions_, privateBuffer(u64(slots) * sizeof(GPUMotion), "Scene motion"));
        swap(identity_, privateBuffer(u64(slots) * sizeof(u32), "Scene identity list"));
        swap(childOffsets_, privateBuffer(u64(slots + 1) * sizeof(u32), "Scene child offsets"));
        queueStride_ = static_cast<u32>((gpuQueueBytes(slots) + 255) & ~u64{255});
        swap(queues_, privateBuffer(u64(queueStride_) * kQueues, "Scene queues"));
        for (u32 s = 0; s < METAL_FRAMES_IN_FLIGHT; ++s) {
            FrameSet& f = frames_[s];
            swap(f.flags, privateBuffer(u64(slots) * sizeof(u32), "Scene cull flags"));
            swap(f.groups, privateBuffer(u64(cullGroups(slots)) * sizeof(u32), "Scene cull groups"));
            swap(f.visible, privateBuffer(u64(slots) * sizeof(u32), "Scene visible list"));
            swap(f.prefix, privateBuffer(u64(slots + 1) * sizeof(u32), "Scene visible prefix"));
            if (!f.counters) swap(f.counters, sharedBuffer(sizeof(GPUSceneCounters), "Scene counters"));
        }
    }
    const u32 materials = grow(materialCap_, std::max<u32>(static_cast<u32>(store.materials().size()), 1u));
    if (materials != materialCap_) {
        materialCap_ = materials;
        swap(materials_, privateBuffer(u64(materials) * sizeof(GPUMaterial), "Scene materials"));
    }
    // F15.1: only scenes with extended materials own the buffer (Sponza allocates nothing).
    if (!store.extensions().empty()) {
        const u32 records = grow(extensionCap_, static_cast<u32>(store.extensions().size()));
        if (records != extensionCap_) {
            extensionCap_ = records;
            swap(extensions_, privateBuffer(u64(records) * sizeof(GPUMaterialExtRecord), "Scene material extensions"));
        }
    }
    const u32 buckets = grow(bucketCap_, std::max<u32>(static_cast<u32>(store.gpuBuckets().size()), 1u));
    if (buckets != bucketCap_) {
        bucketCap_ = buckets;
        swap(buckets_, privateBuffer(u64(buckets) * sizeof(GPUDrawBucket), "Scene buckets"));
    }
    const u32 commands = grow(commandCap_, std::max(store.commandCount(), SCENE_CULL_CLASSES));
    if (commands != commandCap_) {
        commandCap_ = commands;
        swap(commandBuckets_, privateBuffer(u64(commands) * sizeof(u32), "Scene command buckets"));
        MTL::IndirectCommandBufferDescriptor* d = MTL::IndirectCommandBufferDescriptor::alloc()->init();
        const auto owner = NS::TransferPtr(d);
        d->setCommandTypes(MTL::IndirectCommandTypeDrawIndexed);
        // Everything comes from the render encoder (D2): pipeline, argument
        // table, depth state and the cull state of the class range.
        d->setInheritPipelineState(true);
        d->setInheritBuffers(true);
        d->setInheritDepthStencilState(true);
        d->setInheritCullMode(true);
        d->setInheritFrontFacingWinding(true);
        d->setInheritDepthBias(true);
        d->setInheritDepthClipMode(true);
        d->setInheritTriangleFillMode(true);
        d->setMaxVertexBufferBindCount(0);
        d->setMaxFragmentBufferBindCount(0);
        // F16 ticket 15a2: 13b's indexed overflow draw executes 15a's RT indexed pipeline (transparency_lit_rt_fs: a TLAS and an
        // intersection function table) inside this ICB; only runs with the sun ray set it (Metal's default is NO).
        if (icbRayTracing_) d->setSupportRayTracing(true);
        for (u32 s = 0; s < METAL_FRAMES_IN_FLIGHT; ++s) {
            FrameSet& f = frames_[s];
            swap(f.drawArgs, sharedBuffer(u64(commands) * 2 * sizeof(u32), "Scene draw arguments"));
            m.release(f.icb, MemoryCategory::Scene);
            f.icb = m.newIndirectCommandBuffer(d, commands, MTL::ResourceStorageModePrivate, MemoryCategory::Scene,
                                               "Scene ICB");
            required(f.icb, "Scene ICB");
            if (!f.container) f.container = sharedBuffer(sizeof(MTL::ResourceID), "Scene ICB container");
            const MTL::ResourceID id = f.icb->gpuResourceID();
            std::memcpy(f.container->contents(), &id, sizeof(id));
        }
    }
    // F16 ticket 13b (directive S7): the every-frame transparent ICB set, the Scene ICB's descriptor, only while selected;
    // it follows the command capacity (allocated at structure time, never in a measured frame: O7).
    if (transparentIcb_ && tIcbCap_ != commandCap_) {
        tIcbCap_ = commandCap_;
        MTL::IndirectCommandBufferDescriptor* d = MTL::IndirectCommandBufferDescriptor::alloc()->init();
        const auto owner = NS::TransferPtr(d);
        d->setCommandTypes(MTL::IndirectCommandTypeDrawIndexed);
        d->setInheritPipelineState(true);
        d->setInheritBuffers(true);
        d->setInheritDepthStencilState(true);
        d->setInheritCullMode(true);
        d->setInheritFrontFacingWinding(true);
        d->setInheritDepthBias(true);
        d->setInheritDepthClipMode(true);
        d->setInheritTriangleFillMode(true);
        d->setMaxVertexBufferBindCount(0);
        d->setMaxFragmentBufferBindCount(0);
        // F16 ticket 15a2: directive S7's every-frame draw executes the same RT indexed pipeline inside this set.
        if (icbRayTracing_) d->setSupportRayTracing(true);
        for (u32 s = 0; s < METAL_FRAMES_IN_FLIGHT; ++s) {
            FrameSet& f = frames_[s];
            swap(f.tDrawArgs, sharedBuffer(u64(commandCap_) * 2 * sizeof(u32), "Transparent ICB draw arguments"));
            if (!f.tCounters) swap(f.tCounters, sharedBuffer(sizeof(GPUSceneCounters), "Transparent ICB counters"));
            m.release(f.tIcb, MemoryCategory::Scene);
            f.tIcb = m.newIndirectCommandBuffer(d, commandCap_, MTL::ResourceStorageModePrivate, MemoryCategory::Scene,
                                                "Transparent ICB");
            required(f.tIcb, "Transparent ICB");
            if (!f.tContainer) f.tContainer = sharedBuffer(sizeof(MTL::ResourceID), "Transparent ICB container");
            const MTL::ResourceID id = f.tIcb->gpuResourceID();
            std::memcpy(f.tContainer->contents(), &id, sizeof(id));
        }
    }
    const u32 children = grow(childCap_, std::max<u32>(static_cast<u32>(store.childSlots().size()), 1u));
    if (children != childCap_) {
        childCap_ = children;
        swap(childSlots_, privateBuffer(u64(children) * sizeof(u32), "Scene child slots"));
    }
    const u32 motion = grow(motionCap_, std::max<u32>(static_cast<u32>(store.motionSlots().size()), 1u));
    if (motion != motionCap_) {
        motionCap_ = motion;
        swap(motionSlots_, privateBuffer(u64(motion) * sizeof(u32), "Scene motion slots"));
    }
    const u32 parents = grow(motionParentCap_, std::max<u32>(static_cast<u32>(store.motionParentSlots().size()), 1u));
    if (parents != motionParentCap_) {
        motionParentCap_ = parents;
        swap(motionParents_, privateBuffer(gpuQueueBytes(parents), "Scene motion parent queue"));
    }
    if (changed) {
        ++version_;
        LOG_INFO("GPU scene buffers: %u slots, %u materials, %u buckets, %u commands, %u children, %u motion slots",
                 slotCap_, materialCap_, bucketCap_, commandCap_, childCap_, motionCap_);
    }
    return changed;
}

u64 GpuSceneBuffers::loadAll(const SceneStore& store) {
    PH_ZONE("Scene load");
    reserve(store);
    // F16 closure (OIT5, fourth review item 1): chunks no larger than the staging ring, so a buffer larger than the ring never
    // takes a one-off upload buffer (an allocation, O7): stagingAllocate flushes the queued copies and reuses the ring instead.
    const u64 chunkMax = context_.staging().stats().capacity;
    u64 bytes = 0;
    // fill(cpu, offset, n) writes bytes [offset, offset + n) of the source straight into the staging chunk (no CPU copy of the
    // whole buffer); dstBase: where the source starts in dst.
    const auto uploadWith = [&](MTL::Buffer* dst, u64 dstBase, u64 size, const auto& fill) {
        bytes += size;
        for (u64 offset = 0; offset < size;) {
            const u64 n = std::min(size - offset, chunkMax);
            const UploadRing::Slice staging = context_.stagingAllocate(n);
            fill(staging.cpu, offset, n);
            const u64 at = dstBase + offset;
            context_.enqueueUpload([staging, dst, at, n](MTL4::ComputeCommandEncoder* enc) {
                enc->copyFromBuffer(staging.buffer, staging.offset, dst, at, n);
            });
            offset += n;
        }
    };
    const auto upload = [&](MTL::Buffer* dst, const void* data, u64 size, u64 dstBase = 0) {
        uploadWith(dst, dstBase, size, [data](u8* cpu, u64 offset, u64 n) { std::memcpy(cpu, static_cast<const u8*>(data) + offset, n); });
    };
    upload(instances_, store.instances().data(), bytesOf(store.instances()));
    upload(materials_, store.materials().data(), bytesOf(store.materials()));
    if (extensions_) upload(extensions_, store.extensions().data(), bytesOf(store.extensions()));
    upload(nodes_, store.nodes().data(), bytesOf(store.nodes()));
    upload(motions_, store.motions().data(), bytesOf(store.motions()));
    upload(buckets_, store.gpuBuckets().data(), bytesOf(store.gpuBuckets()));
    upload(commandBuckets_, store.commandBuckets().data(), bytesOf(store.commandBuckets()));
    upload(childOffsets_, store.childOffsets().data(), bytesOf(store.childOffsets()));
    upload(childSlots_, store.childSlots().data(), bytesOf(store.childSlots()));
    upload(motionSlots_, store.motionSlots().data(), bytesOf(store.motionSlots()));
    {
        const std::vector<u8>& q = motionParentQueue(store);
        upload(motionParents_, q.data(), q.size());
    }
    // F16 closure (OIT5, sixth review item 7): the identity list and the queue headers depend on the slot capacity alone (the GPU
    // clears each header's counts every frame, the capacity stays), so they are written once per slot-buffer allocation, not on
    // every loadAll: a forced full or a non-slot reallocation re-sent the identity and all seven queue buffers whole (~60 MB at
    // 1.9M slots) from two CPU vectors of that size.  The identity is generated straight into the staging chunks; of the queues
    // only the seven headers are written (no entry is read past its header's count).
    if (identitySlots_ != slotCap_) {
        identitySlots_ = slotCap_;
        uploadWith(identity_, 0, u64(slotCap_) * sizeof(u32), [](u8* cpu, u64 offset, u64 n) {
            u32* ids = reinterpret_cast<u32*>(cpu);
            const u32 first = static_cast<u32>(offset / sizeof(u32));
            for (u64 i = 0; i < n / sizeof(u32); ++i) ids[i] = first + static_cast<u32>(i);
        });
        GPUQueueHeader h{};
        h.capacity = slotCap_;
        for (u32 q = 0; q < kQueues; ++q) upload(queues_, &h, sizeof(h), u64(q) * queueStride_);
    }
    context_.flushUploads();
    // Sixth review item 2: the whole instance buffer now holds the CPU placeholders of every child's world matrix (a bench switch,
    // a reallocation of any buffer -- materials, buckets, commands, CSR, motion -- or a forced full); the next queue 0 lists every
    // root with children, as after a full instance copy, so the children of static roots are recomputed.
    wholeMirrorPending_ = true;
    wholeGate_.noteLoad(stagedSyncs_); // seventh review: a staging-route load restarts the threshold window (switch, forced, realloc)
    return bytes;
}

const std::vector<u8>& GpuSceneBuffers::motionParentQueue(const SceneStore& store) {
    const std::span<const u32> slots = store.motionParentSlots();
    queueScratch_.resize(gpuQueueBytes(static_cast<u32>(slots.size())));
    GPUQueueHeader h{};
    h.count     = static_cast<u32>(slots.size());
    h.capacity  = h.count;
    h.groups[0] = gpuQueueGroups(h.count, h.capacity, SCENE_HIER_GROUP);
    h.groups[1] = 1;
    h.groups[2] = 1;
    std::memcpy(queueScratch_.data(), &h, sizeof(h));
    if (!slots.empty()) std::memcpy(queueScratch_.data() + sizeof(h), slots.data(), slots.size_bytes());
    return queueScratch_;
}

void GpuSceneBuffers::stageFull(MTL::Buffer* dst, const void* data, u64 size) {
    if (size == 0) return;
    const UploadRing::Slice slice = context_.frameUploads().allocate(size);
    std::memcpy(slice.cpu, data, size);
    copies_.push_back({slice.buffer, slice.offset, dst, size});
}

u64 GpuSceneBuffers::stageFrame(const SceneStore& store) {
    PH_ZONE("Scene stage");
    copies_.clear();
    scatters_ = {};
    lastWholeUpload_ = WholeUploadNone;
    const bool reallocated = reserve(store);
    const SceneSyncStats& st = store.stats();
    // Scatters without records keep a harmless destination (count 0).
    const auto defaultScatterDestinations = [&] {
        for (u32 i = 0; i < kScatters; ++i) {
            // (no extension buffer: the empty extension scatter points at a harmless destination, count 0)
            if (!scatters_[i].dst) scatters_[i].dst = i == 0 ? instances_ : i == 1 ? materials_ : i == 2 ? nodes_ : i == 3 ? motions_ : materials_;
        }
    };
    // Sixth review item 1, seventh review rule (WholeUploadGate, renderer/scene_upload_route.h): besides a forced full or a
    // reallocation, a sync that would stage more than a quarter of the frame ring (full instance / node / motion copies without a
    // reallocation: a relocation inside the GPU's 1.5x slot slack, a rebuild, a dirty spike -- ~300 MB at 1M through the 128 MiB
    // ring: overflow buffers, a permanent growth) takes the staging route, but only when no other such sync and no staging-route
    // load happened in the previous 60 stageFrame syncs; heavy traffic that recurs stays in the frame ring, which grows a bounded
    // number of times (each growth logged and counted; never a waitIdle per frame).  uploadBytes is exactly what the frame-ring
    // route below writes (test_scene_store.cpp checks it).
    const LinearRing::Stats ring = context_.frameUploads().stats();
    const u32 route = wholeGate_.route(++stagedSyncs_, st.forcedFull, reallocated, st.uploadBytes, ring.frameBytes, ring.capacity);
    if (route == WholeUploadNone && st.uploadBytes + ring.frameBytes > wholeUploadThresholdBytes(ring.capacity)) {
        const u32 n = wholeGate_.frameRingCandidates();
        if (logOccurrence(n, 3))
            LOG_INFO("GPU scene buffers: %llu bytes to stage, over a quarter of the frame upload ring (%llu bytes), within %llu "
                     "stageFrame syncs of the last candidate or whole upload: they stay in the frame ring (%u such frames)",
                     static_cast<unsigned long long>(st.uploadBytes + ring.frameBytes), static_cast<unsigned long long>(ring.capacity),
                     static_cast<unsigned long long>(kWholeUploadWindowSyncs), n);
    }
    if (route != WholeUploadNone) {
        // The whole mirror, through loadAll's staging path: a buffer was replaced mid-run (structure growth: identity and queue
        // headers are rebuilt there too), or the forced full after an unacquired iteration (F16 closure, OIT5, fourth review
        // item 1; ~310 B per slot: ~300 MB at 1M instances).  The frames in flight read these buffers, so wait for them, then
        // copy blocking (the staging ring is reused chunk by chunk, no allocation).  The copies complete before this frame is
        // committed, so the frame's "Scene update" has nothing to apply: no scatter, no copy.  Fifth review item 1: this returns
        // for a reallocation too -- falling through staged the full instance / node / motion buffers (all of them on a forced
        // full) a second time through the frame ring (<= 128 MiB, every in-flight frame's bytes must fit): a one-off "Upload
        // overflow" buffer, a permanent ring growth and a hitch.
        if (reallocated) LOG_WARN("GPU scene buffers reallocated during the frame loop: full re-upload");
        if (route == WholeUploadThreshold && logOccurrence(++thresholdUploads_, 3))
            LOG_INFO("GPU scene buffers: %llu bytes to stage exceed a quarter of the frame upload ring (%llu bytes): whole mirror "
                     "through the staging ring (%u such frames)",
                     static_cast<unsigned long long>(st.uploadBytes + ring.frameBytes), static_cast<unsigned long long>(ring.capacity),
                     thresholdUploads_);
        lastWholeUpload_ = route;
        context_.waitIdle();
        const u64 whole = loadAll(store);
        defaultScatterDestinations();
        return whole;
    }
    u64 bytes = 0;
    const auto stage = [&](u32 index, std::span<const GPUDeltaRecord> records, bool full, MTL::Buffer* dst,
                           const void* data, u64 size) {
        if (full) {
            stageFull(dst, data, size);
            bytes += size;
            return;
        }
        Scatter& s = scatters_[index];
        s.dst   = dst;
        s.count = static_cast<u32>(records.size());
        if (s.count == 0) return;
        const u64 recordBytes = bytesOf(records);
        const UploadRing::Slice slice = context_.frameUploads().allocate(recordBytes);
        std::memcpy(slice.cpu, records.data(), recordBytes);
        s.records = slice.gpu;
        bytes += recordBytes;
    };
    stage(0, store.instanceDeltas(), st.fullInstances, instances_, store.instances().data(), bytesOf(store.instances()));
    stage(1, store.materialDeltas(), st.fullMaterials, materials_, store.materials().data(), bytesOf(store.materials()));
    stage(2, store.nodeDeltas(), st.fullNodes, nodes_, store.nodes().data(), bytesOf(store.nodes()));
    stage(3, store.motionDeltas(), st.fullMotions, motions_, store.motions().data(), bytesOf(store.motions()));
    if (extensions_)
        stage(4, store.extensionDeltas(), st.fullExtensions, extensions_, store.extensions().data(), bytesOf(store.extensions()));
    defaultScatterDestinations();
    if (st.motionParentsChanged) {
        const std::vector<u8>& q = motionParentQueue(store);
        stageFull(motionParents_, q.data(), q.size());
        bytes += q.size();
    }
    if (st.structure) {
        stageFull(buckets_, store.gpuBuckets().data(), bytesOf(store.gpuBuckets()));
        stageFull(commandBuckets_, store.commandBuckets().data(), bytesOf(store.commandBuckets()));
        stageFull(childOffsets_, store.childOffsets().data(), bytesOf(store.childOffsets()));
        stageFull(childSlots_, store.childSlots().data(), bytesOf(store.childSlots()));
        stageFull(motionSlots_, store.motionSlots().data(), bytesOf(store.motionSlots()));
        bytes += bytesOf(store.gpuBuckets()) + bytesOf(store.commandBuckets()) + bytesOf(store.childOffsets()) +
                 bytesOf(store.childSlots()) + bytesOf(store.motionSlots());
    }
    return bytes;
}

} // namespace phosphor
