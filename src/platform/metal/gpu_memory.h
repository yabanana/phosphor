#pragma once

#include "core/memory/memory_budget.h"
#include "core/memory/tlsf_allocator.h"
#include "core/types.h"
#include "platform/metal/residency_manager.h"

#include <Metal/Metal.hpp>

#include <array>
#include <unordered_map>
#include <vector>

namespace phosphor {

class MetalContext;

// ---------------------------------------------------------------------------
// GpuMemory -- the only place where the backend creates GPU buffers and
// textures.
//
// Private resources that fit a heap page are placed in MTLHeapTypePlacement
// heaps and suballocated with a TLSF allocator (sizes/alignments from
// heap*SizeAndAlign): the residency set holds one entry per heap instead of
// one per resource, and creating a resource costs no kernel allocation once
// a heap has room.  Larger private, shared and memoryless resources are
// standalone.
//
// Level content (Geometry, Textures) and engine-lifetime data use separate
// heaps and residency sets (ResidencyClass), so a level change empties and
// trims whole heaps without touching the rest.
//
// Every allocation is labelled, made resident (except memoryless textures)
// and accounted per MemoryCategory.  allocationCount() is monotonic: the
// engine samples it around a benchmark run to prove that no GPU allocation
// happens once the frame loop is warm (rule O7).
//
// release() is deferred: the resource stays resident, alive and its heap
// range reserved until every frame in flight at release time has completed.
// ---------------------------------------------------------------------------

class GpuMemory {
public:
    struct CategoryStats {
        u64 bytes = 0;
        u32 count = 0;
    };

    struct HeapStats {
        u64            size = 0;
        ResidencyClass cls  = ResidencyClass::Static;
        TlsfAllocator::Stats tlsf;
    };

    /// Residency class of a category's allocations.
    [[nodiscard]] static ResidencyClass residencyClass(MemoryCategory category);

    explicit GpuMemory(MetalContext& context);
    ~GpuMemory();

    GpuMemory(const GpuMemory&) = delete;
    GpuMemory& operator=(const GpuMemory&) = delete;

    [[nodiscard]] MTL::Buffer* newBuffer(u64 length, MTL::ResourceOptions options, MemoryCategory category,
                                         const char* label);
    [[nodiscard]] MTL::Texture* newTexture(const MTL::TextureDescriptor* descriptor, MemoryCategory category,
                                           const char* label);
    // A view owns no new storage; its parent texture must remain owned through
    // all readers. Residency/accounting and deferred release still belong here.
    [[nodiscard]] MTL::Texture* newTextureView(MTL::Texture* source,MTL::PixelFormat format,MTL::TextureType type,
                                              NS::Range levels,NS::Range slices,MemoryCategory category,const char* label);
    /// Placed or standalone like a private buffer, with the device-reported AS
    /// alignment; release() owns retirement.
    [[nodiscard]] MTL::AccelerationStructure* newAccelerationStructure(u64 size, MemoryCategory category,
                                                                       const char* label);
    [[nodiscard]] MTL::IntersectionFunctionTable* newIntersectionFunctionTable(MTL::ComputePipelineState* pipeline,
                                                                              u32 count, MemoryCategory category,
                                                                              const char* label);
    /// F16 ticket 15a: the table of one stage of a render pipeline (MTL::RenderPipelineState::newIntersectionFunctionTable), as the
    /// compute overload: labelled, made resident, accounted, released with release().
    [[nodiscard]] MTL::IntersectionFunctionTable* newIntersectionFunctionTable(MTL::RenderPipelineState* pipeline,
                                                                              MTL::RenderStages stage, u32 count,
                                                                              MemoryCategory category, const char* label);

    /// Import a page-aligned shared mapping. The callback owns its lifetime
    /// until the completed GPU buffer is actually destroyed.
    [[nodiscard]] MTL::Buffer *newSharedBuffer(void *mapping, u64 length, void (^deallocator)(void *, NS::UInteger),
                                               MemoryCategory category, const char *label);

    /// F5.3: an indirect command buffer (a device object, never placed in a
    /// heap): labelled, made resident and accounted like a standalone buffer;
    /// released with release().
    [[nodiscard]] MTL::IndirectCommandBuffer* newIndirectCommandBuffer(const MTL::IndirectCommandBufferDescriptor* descriptor,
                                                                       u32 maxCommands, MTL::ResourceOptions options,
                                                                       MemoryCategory category, const char* label);

    /// Release after the frames currently in flight complete.  Null is ignored.
    void release(MTL::Resource* resource, MemoryCategory category);

    /// A private placement heap owned by the caller (e.g. TransientHeap, which
    /// places aliasing resources at offsets it chooses).  Made resident as one
    /// allocation and accounted under `category` with its full size.
    [[nodiscard]] MTL::Heap* newPlacementHeap(u64 size, MemoryCategory category, const char* label);
    /// A texture at `offset` of a placement heap, without a label and not
    /// counted.  Null on failure.
    [[nodiscard]] MTL::Texture* newPlacedTexture(MTL::Heap* heap, const MTL::TextureDescriptor* descriptor, u64 offset,
                                                 MemoryCategory category);
    /// Deferred release of a heap from newPlacementHeap().
    void releaseHeap(MTL::Heap* heap, MemoryCategory category);

    /// Called by MetalContext once frame `completedFrame` has finished on the
    /// GPU (~0 = everything, at shutdown).
    void releaseCompleted(u64 completedFrame);

    /// Release placement heaps that hold no resources, keeping one empty
    /// spare per residency class unless `keepSpare` is false.  GPU must be
    /// idle.  Returns the bytes given back.
    u64 trimEmptyHeaps(bool keepSpare = true);

    /// Allocations made since the GpuMemory was created (monotonic).
    [[nodiscard]] u64 allocationCount() const { return allocationCount_; }
    [[nodiscard]] const CategoryStats& stats(MemoryCategory category) const {
        return stats_[static_cast<u32>(category)];
    }
    [[nodiscard]] u64 totalBytes() const;
    /// Fill `out` (cleared first; reuse it to avoid per-frame allocations).
    void heapStats(std::vector<HeapStats>& out) const;

private:
    struct Placement {
        u32                   heap   = 0;
        TlsfAllocator::Handle handle = TlsfAllocator::INVALID_HANDLE;
    };
    struct Heap { // a trimmed one is null and has no room
        MTL::Heap*     heap = nullptr;
        TlsfAllocator  tlsf{0};
        ResidencyClass cls = ResidencyClass::Static;
    };
    struct Pending {
        MTL::Resource* resource   = nullptr;
        u64            afterFrame = 0;
    };

    /// A labelled, resident heap counted as an allocation but in no category.
    MTL::Heap* createHeap(u64 size, ResidencyClass cls, const char* label);
    /// A range for `footprint` in heap page `index`, created if needed.  Invalid:
    /// larger than a page, or no heap could be created.
    TlsfAllocator::Allocation reserve(const MTL::SizeAndAlign& footprint, ResidencyClass cls, u32& index);
    /// What `create(heap, offset)` makes in a heap page.  Null: the caller
    /// creates a standalone resource.
    template <class Create>
    auto place(const MTL::SizeAndAlign& footprint, MemoryCategory category, Create create) -> decltype(create(nullptr, 0));
    template <class Create>
    MTL::IntersectionFunctionTable* newTable(u32 count, MemoryCategory category, const char* label, Create create);
    /// The end of every creation: residency, label and accounting.
    void adopt(MTL::Resource* resource, MemoryCategory category, const char* label);
    /// A view has no storage of its own.
    [[nodiscard]] u64 countedBytes(const MTL::Resource* resource) const;
    /// The only change of a category's bytes and count.  Logs when the category
    /// crosses into Warning or Over (once per crossing).
    void count(MemoryCategory category, i64 bytes, i32 allocations);

    MetalContext& context_;
    std::array<CategoryStats, MEMORY_CATEGORY_COUNT> stats_{};
    u64 allocationCount_ = 0;
    std::vector<Heap> heaps_; // released heaps leave a null entry (indices stay stable)
    std::unordered_map<const MTL::Resource*, Placement> placements_;
    std::vector<Pending> pending_;
    std::unordered_map<const MTL::Resource*, MTL::Texture*> viewParents_; // each view keeps its parent alive
};

} // namespace phosphor
