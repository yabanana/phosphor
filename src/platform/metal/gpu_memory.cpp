#include <cstdlib>
#include <stdexcept>
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_context.h"
#include "core/log.h"
#include "core/profile.h"

#include <algorithm>

namespace phosphor {

namespace {

NS::String* str(const char* s) {
    return NS::String::string(s, NS::UTF8StringEncoding);
}

// Storage mode bits of MTLResourceOptions (MTLResourceStorageModeShift = 4);
// metal-cpp exposes the values but no mask.
constexpr MTL::ResourceOptions kStorageModeMask = 0xF0;

// F16 battery attempt 4 (O7 re-runs with 1-3 allocations after the warm-up): PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 logs every counted GPU
// allocation (INFO: no check reads it) with its ordinal, the frame index it happens in (F16 closure a7: the MetalContext frame being
// recorded; 0 before the first frame), category, label and size, so a measured-frame allocation can be named.
bool traceGpuAllocations() {
    static const bool on = [] { const char* v = std::getenv("PHOSPHOR_TRACE_GPU_ALLOCATIONS"); return v && v[0] == '1' && v[1] == '\0'; }();
    return on;
}
} // namespace

GpuMemory::GpuMemory(MetalContext& context) : context_(context) {}

ResidencyClass GpuMemory::residencyClass(MemoryCategory category) {
    // Level content: Geometry, Textures and the F5 GPU scene (rebuilt per bench).
    return category == MemoryCategory::Geometry || category == MemoryCategory::Textures ||
                   category == MemoryCategory::Scene || category == MemoryCategory::RayTracing
               ? ResidencyClass::Streaming
               : ResidencyClass::Static;
}

GpuMemory::~GpuMemory() {
    releaseCompleted(~u64{0});
    for (u32 c = 0; c < MEMORY_CATEGORY_COUNT; ++c) {
        if (stats_[c].count != 0) {
            LOG_WARN("GpuMemory: %u %s allocations (%llu bytes) still alive at shutdown", stats_[c].count,
                     memoryCategoryInfo(static_cast<MemoryCategory>(c)).name,
                     static_cast<unsigned long long>(stats_[c].bytes));
        }
    }
    for (Heap& h : heaps_) {
        if (!h.heap) continue;
        PH_FREE(h.heap, "GPU heap pages");
        context_.release(h.heap);
    }
}

MTL::Heap* GpuMemory::createHeap(u64 size, ResidencyClass cls, const char* label) {
    MTL::HeapDescriptor* desc = MTL::HeapDescriptor::alloc()->init();
    desc->setType(MTL::HeapTypePlacement);
    desc->setStorageMode(MTL::StorageModePrivate);
    desc->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    desc->setSize(size);
    MTL::Heap* heap = context_.device()->newHeap(desc);
    desc->release();
    if (!heap) {
        LOG_ERROR("GpuMemory: failed to create a %llu-byte placement heap '%s'",
                  static_cast<unsigned long long>(size), label);
        return nullptr;
    }
    heap->setLabel(str(label));
    context_.makeResident(heap, cls); // one residency entry for everything placed in it
    ++allocationCount_;
    return heap;
}

TlsfAllocator::Allocation GpuMemory::reserve(const MTL::SizeAndAlign& footprint, ResidencyClass cls, u32& index) {
    for (index = 0; index < heaps_.size(); ++index) {
        Heap& h = heaps_[index];
        if (h.cls != cls) continue;
        const bool wasEmpty = h.tlsf.allocationCount() == 0;
        const TlsfAllocator::Allocation range = h.tlsf.allocate(footprint.size, footprint.align);
        if (!range.valid()) continue;
        // A spare heap may have been left volatile by trimEmptyHeaps():
        // take it back before placing anything in it.
        if (wasEmpty) h.heap->setPurgeableState(MTL::PurgeableStateNonVolatile);
        return range;
    }

    // Reserve before creating the heap: a request that an empty page cannot
    // hold stays standalone instead of leaving an unused heap behind.
    TlsfAllocator tlsf(context_.budget().heapPageSize());
    const TlsfAllocator::Allocation range = tlsf.allocate(footprint.size, footprint.align);
    if (!range.valid()) return range;
    MTL::Heap* heap = createHeap(tlsf.capacity(), cls, "Placement heap");
    if (!heap) return {};
    if (traceGpuAllocations())
        LOG_INFO("GPU allocation %llu (frame %llu): placement heap %llu bytes", static_cast<unsigned long long>(allocationCount_),
                 static_cast<unsigned long long>(context_.frameIndex()), static_cast<unsigned long long>(heap->size()));
    PH_ALLOC(heap, heap->size(), "GPU heap pages");

    // Reuse a slot left by a trimmed heap so indices stay small.
    index = static_cast<u32>(std::ranges::find(heaps_, nullptr, &Heap::heap) - heaps_.begin());
    if (index == heaps_.size()) heaps_.emplace_back();
    heaps_[index] = {heap, std::move(tlsf), cls};
    return range;
}

template <class Create>
auto GpuMemory::place(const MTL::SizeAndAlign& footprint, MemoryCategory category, Create create) -> decltype(create(nullptr, 0)) {
    u32 heap = 0;
    const TlsfAllocator::Allocation range = reserve(footprint, residencyClass(category), heap);
    if (!range.valid()) return nullptr;
    auto* resource = create(heaps_[heap].heap, range.offset);
    if (resource) {
        placements_[resource] = {heap, range.handle};
    } else {
        heaps_[heap].tlsf.free(range.handle);
    }
    return resource;
}

MTL::Texture* GpuMemory::newPlacedTexture(MTL::Heap* heap, const MTL::TextureDescriptor* descriptor, u64 offset,
                                          MemoryCategory category) {
    MTL::Texture* texture = heap->newTexture(descriptor, offset);
    // The heap makes its textures resident, but the Metal 4 validation layer
    // rejects a heap-backed render target that is later bound through an
    // argument table in a render pass ("attachment texture ... is not added to
    // any residency set") unless the texture is in a residency set itself.
    if (texture && (descriptor->usage() & MTL::TextureUsageRenderTarget))
        context_.makeResident(texture, residencyClass(category));
    return texture;
}

u64 GpuMemory::countedBytes(const MTL::Resource* resource) const {
    return viewParents_.contains(resource) ? 0 : resource->allocatedSize();
}

void GpuMemory::count(MemoryCategory category, i64 bytes, i32 allocations) {
    const MemoryBudget& budget = context_.budget();
    CategoryStats& s = stats_[static_cast<u32>(category)];
    const MemoryBudget::Level before = budget.level(category, s.bytes);
    s.bytes += bytes;
    s.count += allocations;
    const MemoryBudget::Level level = budget.level(category, s.bytes);
    if (level > before) {
        LOG_WARN("GPU memory budget: %s at %.1f of %.1f MiB (%s)", memoryCategoryInfo(category).name,
                 static_cast<double>(s.bytes) / (1 << 20), static_cast<double>(budget.limit(category)) / (1 << 20),
                 level == MemoryBudget::Level::Over ? "over budget" : "warning");
    }
}

// Tracy: every resource (standalone or placed in a heap page) is reported by its pointer and size in its category pool. Heaps are
// reported in separate pools (caller-owned heaps per category, internal pages in "GPU heap pages"), so a page and the resources
// placed in it are never counted in one pool.
void GpuMemory::adopt(MTL::Resource* resource, MemoryCategory category, const char* label) {
    // What is placed is resident with its heap, and memoryless textures live in tile memory only.
    if (!placements_.contains(resource) && resource->storageMode() != MTL::StorageModeMemoryless)
        context_.makeResident(resource, residencyClass(category));
    resource->setLabel(str(label));
    const u64 bytes = countedBytes(resource);
    ++allocationCount_;
    if (traceGpuAllocations())
        LOG_INFO("GPU allocation %llu (frame %llu): %s '%s' %llu bytes", static_cast<unsigned long long>(allocationCount_),
                 static_cast<unsigned long long>(context_.frameIndex()), memoryCategoryInfo(category).name, label,
                 static_cast<unsigned long long>(bytes));
    PH_ALLOC(resource, bytes, memoryCategoryInfo(category).tracyPool);
    count(category, bytes, 1);
}

MTL::Buffer* GpuMemory::newBuffer(u64 length, MTL::ResourceOptions options, MemoryCategory category,
                                  const char* label) {
    MTL::Buffer* buffer = nullptr;
    if ((options & kStorageModeMask) == MTL::ResourceStorageModePrivate) {
        buffer = place(context_.device()->heapBufferSizeAndAlign(length, options), category,
                       [&](MTL::Heap* heap, u64 offset) { return heap->newBuffer(length, options, offset); });
    }
    if (!buffer) buffer = context_.device()->newBuffer(length, options);
    if (!buffer) {
        LOG_ERROR("GpuMemory: failed to allocate %llu-byte buffer '%s'", static_cast<unsigned long long>(length), label);
        return nullptr;
    }
    adopt(buffer, category, label);
    return buffer;
}

MTL::AccelerationStructure* GpuMemory::newAccelerationStructure(u64 size, MemoryCategory category,
                                                                const char* label) {
    if (!size) return nullptr;
    MTL::AccelerationStructure* structure =
        place(context_.device()->heapAccelerationStructureSizeAndAlign(size), category,
              [&](MTL::Heap* heap, u64 offset) { return heap->newAccelerationStructure(size, offset); });
    if (!structure) structure = context_.device()->newAccelerationStructure(size);
    if (!structure) {
        LOG_ERROR("GpuMemory: failed to allocate %llu-byte acceleration structure '%s'",
                  static_cast<unsigned long long>(size), label);
        return nullptr;
    }
    adopt(structure, category, label);
    return structure;
}

template <class Create>
MTL::IntersectionFunctionTable* GpuMemory::newTable(u32 count, MemoryCategory category, const char* label, Create create) {
    auto* descriptor = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
    descriptor->setFunctionCount(count);
    MTL::IntersectionFunctionTable* table = create(descriptor);
    descriptor->release();
    if (table) adopt(table, category, label);
    return table;
}

MTL::IntersectionFunctionTable* GpuMemory::newIntersectionFunctionTable(MTL::ComputePipelineState* pipeline,
                                                                       u32 count, MemoryCategory category,
                                                                       const char* label) {
    return newTable(count, category, label, [&](const auto* d) { return pipeline->newIntersectionFunctionTable(d); });
}

MTL::IntersectionFunctionTable* GpuMemory::newIntersectionFunctionTable(MTL::RenderPipelineState* pipeline, MTL::RenderStages stage,
                                                                       u32 count, MemoryCategory category, const char* label) {
    return newTable(count, category, label, [&](const auto* d) { return pipeline->newIntersectionFunctionTable(d, stage); });
}

MTL::Buffer *GpuMemory::newSharedBuffer(void *mapping, u64 length, void (^deallocator)(void *, NS::UInteger),
                                        MemoryCategory category, const char *label) {
    auto *buffer = context_.device()->newBuffer(mapping, length, MTL::ResourceStorageModeShared, deallocator);
    if (!buffer)
        throw std::runtime_error("Failed to import GPU shared mapping");
    adopt(buffer, category, label);
    return buffer;
}

MTL::Texture* GpuMemory::newTextureView(MTL::Texture* source, MTL::PixelFormat format, MTL::TextureType type,
                                        NS::Range levels, NS::Range slices, MemoryCategory category, const char* label) {
    if (!source || !levels.length || !slices.length) return nullptr;
    MTL::Texture* view = source->newTextureView(format, type, levels, slices);
    if (!view) {
        LOG_ERROR("GpuMemory: failed texture view '%s'", label);
        return nullptr;
    }
    viewParents_.emplace(view, source->retain());
    adopt(view, category, label);
    return view;
}

MTL::Texture* GpuMemory::newTexture(const MTL::TextureDescriptor* descriptor, MemoryCategory category,
                                    const char* label) {
    MTL::Texture* texture = nullptr;
    if (descriptor->storageMode() == MTL::StorageModePrivate) {
        texture = place(context_.device()->heapTextureSizeAndAlign(descriptor), category,
                        [&](MTL::Heap* heap, u64 offset) { return newPlacedTexture(heap, descriptor, offset, category); });
    }
    if (!texture) texture = context_.device()->newTexture(descriptor);
    if (!texture) {
        LOG_ERROR("GpuMemory: failed to allocate %lux%lu texture '%s'",
                  static_cast<unsigned long>(descriptor->width()),
                  static_cast<unsigned long>(descriptor->height()), label);
        return nullptr;
    }
    adopt(texture, category, label);
    return texture;
}

MTL::IndirectCommandBuffer* GpuMemory::newIndirectCommandBuffer(const MTL::IndirectCommandBufferDescriptor* descriptor,
                                                               u32 maxCommands, MTL::ResourceOptions options,
                                                               MemoryCategory category, const char* label) {
    MTL::IndirectCommandBuffer* icb = context_.device()->newIndirectCommandBuffer(descriptor, maxCommands, options);
    if (!icb) {
        LOG_ERROR("GpuMemory: failed to create a %u-command indirect command buffer '%s'", maxCommands, label);
        return nullptr;
    }
    adopt(icb, category, label);
    return icb;
}

void GpuMemory::release(MTL::Resource* resource, MemoryCategory category) {
    if (!resource) return;
    PH_FREE(resource, memoryCategoryInfo(category).tracyPool);
    count(category, -i64(countedBytes(resource)), -1);
    pending_.push_back({resource, context_.frameIndex()});
}

MTL::Heap* GpuMemory::newPlacementHeap(u64 size, MemoryCategory category, const char* label) {
    MTL::Heap* heap = createHeap(size, residencyClass(category), label);
    if (!heap) return nullptr;
    if (traceGpuAllocations())
        LOG_INFO("GPU allocation %llu (frame %llu): %s heap '%s' %llu bytes", static_cast<unsigned long long>(allocationCount_),
                 static_cast<unsigned long long>(context_.frameIndex()), memoryCategoryInfo(category).name, label,
                 static_cast<unsigned long long>(heap->size()));
    PH_ALLOC(heap, heap->size(), memoryCategoryInfo(category).tracyHeapPool);
    count(category, heap->size(), 1);
    return heap;
}

void GpuMemory::releaseHeap(MTL::Heap* heap, MemoryCategory category) {
    if (!heap) return;
    PH_FREE(heap, memoryCategoryInfo(category).tracyHeapPool);
    count(category, -i64(heap->size()), -1);
    context_.deferRelease(heap);
}

void GpuMemory::releaseCompleted(u64 completedFrame) {
    const auto destroyed = [&](const Pending& p) {
        // A parent owns storage used by its live views, including views that
        // outlive the frame in which the caller retired the parent handle.
        if (p.afterFrame > completedFrame ||
            std::ranges::any_of(viewParents_, [&](const auto& view) { return view.second == p.resource; }))
            return false;
        context_.release(p.resource);
        // What it used is free only once the object is gone: its range in a page, the parent of a view.
        if (const auto placed = placements_.extract(p.resource)) heaps_[placed.mapped().heap].tlsf.free(placed.mapped().handle);
        if (const auto view = viewParents_.extract(p.resource)) view.mapped()->release();
        return true;
    };
    // Repeat while a pass destroys something: a retired parent may precede its
    // last view in the list and becomes destroyable only after it.
    while (std::erase_if(pending_, destroyed) != 0) {}
}

u64 GpuMemory::trimEmptyHeaps(bool keepSpare) {
    u64 freed = 0;
    std::array<bool, static_cast<size_t>(ResidencyClass::COUNT)> keptSpare{};
    for (Heap& h : heaps_) {
        if (!h.heap) continue;
        bool& spare = keptSpare[static_cast<size_t>(h.cls)];
        if (h.tlsf.allocationCount() != 0) continue;
        if (keepSpare && !spare) { // keep one empty heap per class for the next level
            spare = true;
            // Empty and cheap to lose: let the OS reclaim it under memory
            // pressure (F1.5); place() makes it non-volatile before reuse.
            h.heap->setPurgeableState(MTL::PurgeableStateVolatile);
            continue;
        }
        freed += h.heap->size();
        PH_FREE(h.heap, "GPU heap pages");
        context_.release(h.heap);
        h = {};
    }
    if (freed > 0) {
        LOG_INFO("GpuMemory: trimmed %llu MiB of empty heaps", static_cast<unsigned long long>(freed >> 20));
    }
    return freed;
}

u64 GpuMemory::totalBytes() const {
    u64 total = 0;
    for (const CategoryStats& s : stats_) total += s.bytes;
    return total;
}

void GpuMemory::heapStats(std::vector<HeapStats>& out) const {
    out.clear();
    for (const Heap& h : heaps_) {
        if (h.heap) out.push_back({h.heap->size(), h.cls, h.tlsf.stats()});
    }
}

} // namespace phosphor
