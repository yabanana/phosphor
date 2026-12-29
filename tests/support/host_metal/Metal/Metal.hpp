#pragma once
// The Foundation, Metal and QuartzCore objects behind GpuMemory, MetalContext, TransientHeap and GpuTimestamps, on the host.  An object lives
// as long as it has an owner, and everything that happens to an allocation is a line of host_metal::trace.  The GPU is as late as it may be:
// an event reaches a value only when the CPU waits for it.  Their directory precedes src/ on the include path of the test.

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using CGFloat = double;
struct CGSize {
    CGFloat width, height;
};

namespace host_metal {
inline std::vector<std::string> trace;
inline unsigned allocations = 0;                                  // ever created: an allocation is named by its ordinal
inline int objects = 0;                                           // alive
inline std::unordered_map<const void*, unsigned> resident;        // ordinals of the allocations in a residency set
inline bool failHeaps = false, failPlaced = false, failStandalone = false;
inline int failAfter = -1; // creations outside a heap before one that fails; -1: none fails
inline std::function<void(unsigned)> beforeFree = [](unsigned) {}; // the ordinal of an allocation about to disappear
inline std::function<std::uint64_t()> clock = [] { return std::uint64_t{0}; }; // of each timestamp; 0: the GPU drops it

template <class... Args>
void record(const char* format, Args... args) {
    char line[512];
    std::snprintf(line, sizeof line, format, args...);
    trace.emplace_back(line);
}
inline void record(const char* line) { trace.emplace_back(line); }
} // namespace host_metal

namespace NS {
inline namespace host {
using UInteger = unsigned long;
enum StringEncoding { UTF8StringEncoding = 4 };
struct Range {
    UInteger location, length;
    static Range Make(UInteger location, UInteger length) { return {location, length}; }
};

class Object {
  public:
    Object() { ++host_metal::objects; }
    Object(const Object&) = delete;
    virtual ~Object() { --host_metal::objects; }
    void release() {
        if (--owners_ == 0) delete this;
    }

  protected:
    int owners_ = 1;
};
inline std::vector<Object*> pool; // the autorelease pool, drained by the test
inline void drainPool() {
    for (Object* o : std::exchange(pool, {})) o->release();
}

template <class T>
class SharedPtr {
  public:
    explicit SharedPtr(T* object) : object_(object) {}
    SharedPtr(const SharedPtr&) = delete;
    SharedPtr& operator=(const SharedPtr&) = delete;
    ~SharedPtr() { object_->release(); }

  private:
    T* object_;
};

template <class T>
SharedPtr<T> TransferPtr(T* object) {
    return SharedPtr<T>(object);
}

template <class T, class Base = Object>
struct Class : Base {
    static T* alloc() { return new T; }
    static T* autoreleased() { return static_cast<T*>(pool.emplace_back(new T)); }
    T* init() { return static_cast<T*>(this); }
    T* retain() {
        ++this->owners_;
        return init();
    }
};
struct String : Class<String> {
    std::string text;
    static String* string(const char* text, StringEncoding) {
        String* s = autoreleased();
        s->text = text;
        return s;
    }
    [[nodiscard]] const char* utf8String() const { return text.c_str(); }
};
struct Error : Class<Error> {
    [[nodiscard]] String* localizedDescription() const { return String::string("host error", UTF8StringEncoding); }
};
struct Data : Class<Data> {
    std::vector<std::uint64_t> values;
    [[nodiscard]] const void* bytes() const { return values.data(); }
    [[nodiscard]] UInteger length() const { return values.size() * sizeof(std::uint64_t); }
};
} // namespace host
} // namespace NS

namespace MTL {
inline namespace host {
using GPUAddress = std::uint64_t;
using ResourceOptions = NS::UInteger;
using TextureUsage = NS::UInteger;
using Stages = NS::UInteger;
using RenderStages = NS::UInteger;
enum : ResourceOptions {
    ResourceStorageModeShared = 0, ResourceCPUCacheModeWriteCombined = 1, ResourceStorageModePrivate = 32,
    ResourceHazardTrackingModeUntracked = 256,
};
enum StorageMode { StorageModeShared, StorageModeManaged, StorageModePrivate, StorageModeMemoryless };
enum : TextureUsage { TextureUsageShaderRead = 1, TextureUsageShaderWrite = 2, TextureUsageRenderTarget = 4 };
enum : Stages {
    StageVertex = 1, StageFragment = 2, StageObject = 8, StageMesh = 16, StageDispatch = 1 << 27, StageBlit = 1 << 28,
    StageAccelerationStructure = 1 << 29,
};
enum : RenderStages { RenderStageFragment = 2 };
enum HeapType { HeapTypePlacement };
enum HazardTrackingMode { HazardTrackingModeUntracked };
enum PurgeableState { PurgeableStateNonVolatile, PurgeableStateVolatile };
enum PixelFormat { PixelFormatRGBA8Unorm, PixelFormatBGRA8Unorm_sRGB };
enum TextureType { TextureType2D };
enum GPUFamily { GPUFamilyApple7, GPUFamilyApple9, GPUFamilyApple10, GPUFamilyMetal4 };
enum LogLevel { LogLevelDebug };
struct SizeAndAlign {
    NS::UInteger size, align;
};
struct ResourceID { std::uint64_t value; };
enum IndirectCommandType { IndirectCommandTypeDrawIndexed };
struct Size {
    NS::UInteger width, height, depth;
    static Size Make(NS::UInteger w, NS::UInteger h, NS::UInteger d) { return {w, h, d}; }
};

struct Allocation : NS::Object {
    const unsigned id = ++host_metal::allocations;
    NS::UInteger bytes = 0;
    ~Allocation() override {
        host_metal::beforeFree(id);
        host_metal::record(host_metal::resident.contains(this) ? "#%u freed while resident" : "#%u freed", id);
    }
    [[nodiscard]] NS::UInteger allocatedSize() const { return bytes; }
    void setLabel(const NS::String* s) {
        name = s->text;
        host_metal::record("#%u labelled %s", id, name.c_str());
    }
    std::string name;
};
struct Resource : Allocation {
    StorageMode mode = StorageModePrivate;
    const Allocation* heap = nullptr; // that it is placed in
    [[nodiscard]] StorageMode storageMode() const { return mode; }
};
struct Buffer : NS::Class<Buffer, Resource> {
    std::unique_ptr<unsigned char[]> memory;
    void* contents() { return memory.get(); }
    [[nodiscard]] GPUAddress gpuAddress() const { return GPUAddress{id} << 40; }
    [[nodiscard]] NS::UInteger length() const { return bytes; }
};
struct TextureDescriptor : NS::Class<TextureDescriptor> {
    PixelFormat format = PixelFormatRGBA8Unorm;
    NS::UInteger w = 1, h = 1;
    StorageMode mode = StorageModeShared;
    TextureUsage use = TextureUsageShaderRead;
    static TextureDescriptor* texture2DDescriptor(PixelFormat format, NS::UInteger w, NS::UInteger h, bool) {
        TextureDescriptor* d = autoreleased();
        d->format = format, d->w = w, d->h = h;
        return d;
    }
    void setStorageMode(StorageMode m) { mode = m; }
    void setUsage(TextureUsage u) { use = u; }
    [[nodiscard]] StorageMode storageMode() const { return mode; }
    [[nodiscard]] TextureUsage usage() const { return use; }
    [[nodiscard]] NS::UInteger width() const { return w; }
    [[nodiscard]] NS::UInteger height() const { return h; }
};
struct Texture : NS::Class<Texture, Resource> {
    PixelFormat format = PixelFormatRGBA8Unorm;
    NS::UInteger w = 0, h = 0;
    [[nodiscard]] NS::UInteger width() const { return w; }
    [[nodiscard]] NS::UInteger height() const { return h; }
    [[nodiscard]] PixelFormat pixelFormat() const { return format; }
    Texture* newTextureView(PixelFormat, TextureType, NS::Range, NS::Range) {
        if (host_metal::failStandalone) return nullptr;
        auto* view = new Texture;
        view->bytes = bytes; // the driver reports the storage of the parent
        view->mode = mode;
        host_metal::record("#%u is a view of #%u", view->id, id);
        return view;
    }
};
struct AccelerationStructure : NS::Class<AccelerationStructure, Resource> {};
struct IndirectCommandBuffer : NS::Class<IndirectCommandBuffer, Resource> {
    [[nodiscard]] ResourceID gpuResourceID() const { return {}; }
};
struct IndirectCommandBufferDescriptor : NS::Class<IndirectCommandBufferDescriptor> {
    static inline int alive = 0;
    IndirectCommandBufferDescriptor() { ++alive; }
    ~IndirectCommandBufferDescriptor() override { --alive; }

    void setCommandTypes(IndirectCommandType) {}
    void setInheritPipelineState(bool) {}
    void setInheritBuffers(bool) {}
    void setInheritDepthStencilState(bool) {}
    void setInheritCullMode(bool) {}
    void setInheritFrontFacingWinding(bool) {}
    void setInheritDepthBias(bool) {}
    void setInheritDepthClipMode(bool) {}
    void setInheritTriangleFillMode(bool) {}
    void setSupportRayTracing(bool) {}
    void setMaxVertexBufferBindCount(NS::UInteger) {}
    void setMaxFragmentBufferBindCount(NS::UInteger) {}
};
struct IntersectionFunctionTable : NS::Class<IntersectionFunctionTable, Resource> {};
struct IntersectionFunctionTableDescriptor : NS::Class<IntersectionFunctionTableDescriptor> {
    NS::UInteger count = 0;
    void setFunctionCount(NS::UInteger n) { count = n; }
};
struct PipelineState : NS::Object {
    IntersectionFunctionTable* newTable(const IntersectionFunctionTableDescriptor* d, RenderStages stage) {
        if (host_metal::failStandalone) return nullptr;
        auto* table = new IntersectionFunctionTable;
        table->bytes = d->count * 64;
        host_metal::record("#%u is a table of %lu functions for stage %lu", table->id, d->count, stage);
        return table;
    }
};
struct ComputePipelineState : NS::Class<ComputePipelineState, PipelineState> {
    IntersectionFunctionTable* newIntersectionFunctionTable(const IntersectionFunctionTableDescriptor* d) { return newTable(d, 0); }
};
struct RenderPipelineState : NS::Class<RenderPipelineState, PipelineState> {
    IntersectionFunctionTable* newIntersectionFunctionTable(const IntersectionFunctionTableDescriptor* d, RenderStages stage) {
        return newTable(d, stage);
    }
};

// What the device and a heap both create.
inline SizeAndAlign footprint(NS::UInteger bytes, NS::UInteger align) { return {(bytes + align - 1) / align * align, align}; }
template <class T>
T* created(const char* kind, SizeAndAlign sa, StorageMode mode, const Allocation* heap = nullptr, NS::UInteger offset = 0) {
    if (heap ? host_metal::failPlaced : host_metal::failStandalone) return nullptr;
    if (!heap && host_metal::failAfter >= 0 && host_metal::failAfter-- == 0) return nullptr;
    T* t = new T;
    t->bytes = sa.size;
    t->mode = mode;
    t->heap = heap;
    if (heap)
        host_metal::record("#%u is a %s of %lu bytes at %lu of #%u", t->id, kind, sa.size, offset, heap->id);
    else
        host_metal::record("#%u is a %s of %lu bytes", t->id, kind, sa.size);
    return t;
}
inline SizeAndAlign bufferFootprint(NS::UInteger length) { return footprint(length, 256); }
inline SizeAndAlign structureFootprint(NS::UInteger size) { return footprint(size, 1024); }
inline SizeAndAlign textureFootprint(const TextureDescriptor* d) { return footprint(d->w * d->h * 4, 4096); }
inline Texture* shaped(Texture* t, const TextureDescriptor* d) {
    if (t) t->format = d->format, t->w = d->w, t->h = d->h;
    return t;
}

struct HeapDescriptor : NS::Class<HeapDescriptor> {
    NS::UInteger size = 0;
    void setType(HeapType) {}
    void setStorageMode(StorageMode) {}
    void setHazardTrackingMode(HazardTrackingMode) {}
    void setSize(NS::UInteger s) { size = s; }
};
struct Heap : NS::Class<Heap, Allocation> {
    [[nodiscard]] NS::UInteger size() const { return bytes; }
    void setPurgeableState(PurgeableState s) {
        host_metal::record("#%u %s", id, s == PurgeableStateVolatile ? "volatile" : "not volatile");
    }
    Buffer* newBuffer(NS::UInteger length, ResourceOptions, NS::UInteger offset) {
        return created<Buffer>("buffer", bufferFootprint(length), StorageModePrivate, this, offset);
    }
    Texture* newTexture(const TextureDescriptor* d, NS::UInteger offset) {
        return shaped(created<Texture>("texture", textureFootprint(d), d->mode, this, offset), d);
    }
    AccelerationStructure* newAccelerationStructure(NS::UInteger size, NS::UInteger offset) {
        return created<AccelerationStructure>("structure", structureFootprint(size), StorageModePrivate, this, offset);
    }
};

struct ResidencySetDescriptor : NS::Class<ResidencySetDescriptor> {
    void setLabel(const NS::String*) {}
    void setInitialCapacity(NS::UInteger) {}
};
struct ResidencySet : NS::Class<ResidencySet> {
    std::unordered_map<const void*, NS::UInteger> bytes;
    void addAllocation(const Allocation* a) {
        host_metal::record("#%u resident", a->id);
        host_metal::resident[a] = a->id;
        bytes[a] = a->bytes;
    }
    void removeAllocation(const Allocation* a) {
        const auto it = host_metal::resident.find(a); // by address: a wrong caller may have freed it
        host_metal::record("#%u evicted", it == host_metal::resident.end() ? 0 : it->second);
        host_metal::resident.erase(a);
        bytes.erase(a);
    }
    void commit() { host_metal::record("residency committed"); }
    [[nodiscard]] NS::UInteger allocationCount() const { return bytes.size(); }
    [[nodiscard]] NS::UInteger allocatedSize() const {
        NS::UInteger sum = 0;
        for (const auto& [a, n] : bytes) sum += n;
        return sum;
    }
};
struct SharedEvent : NS::Class<SharedEvent> {
    std::uint64_t value = 0;
    [[nodiscard]] std::uint64_t signaledValue() const { return value; }
    bool waitUntilSignaledValue(std::uint64_t v, std::uint64_t) {
        value = v;
        return true;
    }
};
struct Library : NS::Class<Library> {};
struct LogStateDescriptor : NS::Class<LogStateDescriptor> {
    void setLevel(LogLevel) {}
    void setBufferSize(NS::UInteger) {}
};
struct LogState : NS::Class<LogState> {
    void addLogHandler(const std::function<void(NS::String*, NS::String*, LogLevel, NS::String*)>&) {}
};
} // namespace host
} // namespace MTL

namespace CA {
inline namespace host {
struct MetalDrawable : NS::Class<MetalDrawable> {
    MTL::Texture* texture() { return nullptr; }
    void present() {}
};
} // namespace host
} // namespace CA

namespace MTL4 {
inline namespace host {
enum TimestampGranularity { TimestampGranularityRelaxed, TimestampGranularityPrecise };
enum VisibilityOptions { VisibilityOptionNone };
enum CounterHeapType { CounterHeapTypeTimestamp };
struct CounterHeapDescriptor : NS::Class<CounterHeapDescriptor> {
    NS::UInteger count = 0;
    void setType(CounterHeapType) {}
    void setCount(NS::UInteger n) { count = n; }
};
struct CounterHeap : NS::Class<CounterHeap> {
    std::vector<std::uint64_t> ticks;
    void setLabel(const NS::String*) {}
    void invalidateCounterRange(NS::Range r) { std::fill_n(ticks.begin() + long(r.location), r.length, 0); }
    [[nodiscard]] NS::Data* resolveCounterRange(NS::Range r) const {
        NS::Data* data = NS::Data::autoreleased();
        data->values.assign(ticks.begin() + long(r.location), ticks.begin() + long(r.location + r.length));
        return data;
    }
    void write(const char* encoder, TimestampGranularity g, NS::UInteger index) {
        host_metal::record("%s timestamp %lu %s", encoder, index, g == TimestampGranularityPrecise ? "precise" : "relaxed");
        if (const std::uint64_t tick = host_metal::clock()) ticks.at(index) = tick;
    }
};
struct RenderCommandEncoder : NS::Class<RenderCommandEncoder> {
    void writeTimestamp(TimestampGranularity g, MTL::RenderStages, CounterHeap* heap, NS::UInteger index) { heap->write("render", g, index); }
};
struct ComputeCommandEncoder : NS::Class<ComputeCommandEncoder> {
    void setLabel(const NS::String*) {}
    void setComputePipelineState(const MTL::ComputePipelineState*) {}
    void copyFromBuffer(const MTL::Buffer*, NS::UInteger, const MTL::Buffer*, NS::UInteger, NS::UInteger) {}
    void dispatchThreads(MTL::Size, MTL::Size) { host_metal::record("dispatch"); }
    void writeTimestamp(TimestampGranularity g, CounterHeap* heap, NS::UInteger index) { heap->write("compute", g, index); }
    void barrierAfterStages(MTL::Stages after, MTL::Stages before, VisibilityOptions) { host_metal::record("barrier %lu %lu", after, before); }
    void barrierAfterEncoderStages(MTL::Stages after, MTL::Stages before, VisibilityOptions) {
        host_metal::record("encoder barrier %lu %lu", after, before);
    }
    void endEncoding() {}
};
struct CommandAllocator : NS::Class<CommandAllocator> {
    void reset() {}
};
struct CommandBufferOptions : NS::Class<CommandBufferOptions> {
    void setLogState(const MTL::LogState*) {}
};
struct CommandBuffer : NS::Class<CommandBuffer> {
    ComputeCommandEncoder encoder;
    void setLabel(const NS::String*) {}
    [[nodiscard]] NS::String* label() const { return nullptr; }
    void beginCommandBuffer(const CommandAllocator*) {}
    void beginCommandBuffer(const CommandAllocator*, const CommandBufferOptions*) {}
    void endCommandBuffer() {}
    ComputeCommandEncoder* computeCommandEncoder() { return &encoder; }
};
struct CommitFeedback {
    [[nodiscard]] NS::Error* error() const { return nullptr; }
    [[nodiscard]] double GPUStartTime() const { return 1; }
    [[nodiscard]] double GPUEndTime() const { return 2; }
};
struct CommitOptions : NS::Class<CommitOptions> {
    std::function<void(CommitFeedback*)> handler = [](CommitFeedback*) {};
    void addFeedbackHandler(std::function<void(CommitFeedback*)> h) { handler = std::move(h); }
};
struct CommandQueueDescriptor : NS::Class<CommandQueueDescriptor> {
    void setLabel(const NS::String*) {}
};
struct CommandQueue : NS::Class<CommandQueue> {
    std::vector<const MTL::ResidencySet*> sets;
    void addResidencySet(const MTL::ResidencySet* set) { sets.push_back(set); }
    void removeResidencySet(const MTL::ResidencySet* set) { std::erase(sets, set); }
    void commit(const CommandBuffer* const*, NS::UInteger) {}
    void commit(const CommandBuffer* const*, NS::UInteger, const CommitOptions* options) {
        CommitFeedback feedback;
        options->handler(&feedback);
    }
    void wait(const MTL::SharedEvent*, std::uint64_t) {}
    void wait(const CA::MetalDrawable*) {}
    void signalEvent(const MTL::SharedEvent*, std::uint64_t) {}
    void signalDrawable(const CA::MetalDrawable*) {}
};
} // namespace host
} // namespace MTL4

namespace MTL {
inline namespace host {
struct Device : NS::Class<Device> {
    [[nodiscard]] NS::String* name() const { return NS::String::string("Host GPU", NS::UTF8StringEncoding); }
    [[nodiscard]] bool supportsFamily(GPUFamily) const { return true; }
    [[nodiscard]] std::uint64_t recommendedMaxWorkingSetSize() const { return std::uint64_t{64} << 30; }
    [[nodiscard]] std::uint64_t queryTimestampFrequency() const { return 1'000'000; } // a tick is a microsecond

    SizeAndAlign heapBufferSizeAndAlign(NS::UInteger length, ResourceOptions) const { return bufferFootprint(length); }
    SizeAndAlign heapAccelerationStructureSizeAndAlign(NS::UInteger size) const { return structureFootprint(size); }
    SizeAndAlign heapTextureSizeAndAlign(const TextureDescriptor* d) const { return textureFootprint(d); }
    Buffer* newBuffer(NS::UInteger length, ResourceOptions options) {
        const auto mode = StorageMode(options >> 4 & 15);
        Buffer* b = created<Buffer>("buffer", bufferFootprint(length), mode);
        if (b && mode == StorageModeShared) b->memory.reset(new unsigned char[b->bytes]);
        return b;
    }
    Buffer* newBuffer(void*, NS::UInteger length, ResourceOptions, void (^)(void*, NS::UInteger)) {
        return created<Buffer>("mapping", {length, 1}, StorageModeShared);
    }
    Texture* newTexture(const TextureDescriptor* d) {
        const SizeAndAlign sa = d->mode == StorageModeMemoryless ? SizeAndAlign{0, 1} : textureFootprint(d);
        return shaped(created<Texture>("texture", sa, d->mode), d);
    }
    AccelerationStructure* newAccelerationStructure(NS::UInteger size) {
        return created<AccelerationStructure>("structure", structureFootprint(size), StorageModePrivate);
    }
    IndirectCommandBuffer* newIndirectCommandBuffer(const IndirectCommandBufferDescriptor*, NS::UInteger commands, ResourceOptions) {
        return created<IndirectCommandBuffer>("command list", {commands * 16, 1}, StorageModePrivate);
    }
    Heap* newHeap(const HeapDescriptor* d) {
        if (host_metal::failHeaps) return nullptr;
        auto* heap = new Heap;
        heap->bytes = d->size;
        host_metal::record("#%u is a heap of %lu bytes", heap->id, d->size);
        return heap;
    }
    ResidencySet* newResidencySet(const ResidencySetDescriptor*, NS::Error**) { return new ResidencySet; }
    MTL4::CommandQueue* newMTL4CommandQueue(const MTL4::CommandQueueDescriptor*, NS::Error**) { return new MTL4::CommandQueue; }
    MTL4::CommandAllocator* newCommandAllocator() { return new MTL4::CommandAllocator; }
    MTL4::CommandBuffer* newCommandBuffer() { return new MTL4::CommandBuffer; }
    MTL4::CounterHeap* newCounterHeap(const MTL4::CounterHeapDescriptor* d, NS::Error**) {
        if (host_metal::failStandalone) return nullptr;
        auto* heap = new MTL4::CounterHeap;
        heap->ticks.resize(d->count, 0xDEAD);
        return heap;
    }
    SharedEvent* newSharedEvent() { return new SharedEvent; }
    Library* newLibrary(const NS::String*, NS::Error**) { return new Library; }
    LogState* newLogState(const LogStateDescriptor*, NS::Error**) { return new LogState; }
};
inline Device* CreateSystemDefaultDevice() { return new Device; }
} // namespace host
} // namespace MTL

namespace CA {
inline namespace host {
struct MetalLayer {
    MTL::ResidencySet drawables;
    void setDevice(MTL::Device*) {}
    void setPixelFormat(MTL::PixelFormat) {}
    [[nodiscard]] MTL::PixelFormat pixelFormat() const { return MTL::PixelFormatBGRA8Unorm_sRGB; }
    void setFramebufferOnly(bool) {}
    void setMaximumDrawableCount(NS::UInteger) {}
    void setDrawableSize(CGSize) {}
    [[nodiscard]] const MTL::ResidencySet* residencySet() const { return &drawables; }
    MetalDrawable* nextDrawable() { return nullptr; }
};
} // namespace host
} // namespace CA
