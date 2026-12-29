// MetalContext, GpuMemory, TransientHeap and GpuTimestamps as they are, on host stand-ins for the Metal objects (support/host_metal).
#include "core/log.h"

#include <Metal/Metal.hpp>

// Logs are part of what the tests observe.
#undef LOG_INFO
#undef LOG_WARN
#undef LOG_ERROR
#define LOG_INFO(...) host_metal::record("info " __VA_ARGS__)
#define LOG_WARN(...) host_metal::record("warning " __VA_ARGS__)
#define LOG_ERROR(...) host_metal::record("error " __VA_ARGS__)

#include "../src/platform/metal/gpu_memory.cpp"
#include "../src/platform/metal/gpu_timestamps.cpp"
#include "../src/platform/metal/residency_manager.cpp"
#include "../src/platform/metal/upload_ring.cpp"
#define str contextStr // each file has its own in the unnamed namespace
#include "../src/platform/metal/metal_context.cpp"
#undef str
#define str heapStr
#include "../src/platform/metal/transient_heap.cpp"
#undef str
#include "../src/platform/metal/gpu_scene_buffers.cpp"
#include "renderer/gpu_scene.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <doctest/doctest.h>

#include <numeric>
#include <random>
#include <stdexcept>

using namespace phosphor;

namespace {

[[maybe_unused]] const int traced = setenv("PHOSPHOR_TRACE_GPU_ALLOCATIONS", "1", 1); // read once, by the first allocation

using Category = MemoryCategory;

// A context that draws offscreen, after its first frame.
struct Rig {
    CA::MetalLayer layer;
    MetalContext   context{&layer, "library"};
    GpuMemory&     memory = context.memory();

    Rig() {
        context.setOffscreen(true);
        context.resize(64, 64);
        frame();
    }
    ~Rig() { NS::drainPool(); }

    void frame() {
        MetalContext::Frame f;
        REQUIRE(context.beginFrame(f));
        context.submitFrame(f);
    }
    [[nodiscard]] u64 usedInHeaps() const {
        std::vector<GpuMemory::HeapStats> heaps;
        memory.heapStats(heaps);
        u64 used = 0;
        for (const auto& h : heaps) used += h.tlsf.usedBytes;
        return used;
    }
};

std::vector<std::string> taken() { return std::exchange(host_metal::trace, {}); }

u32 countOf(const std::vector<std::string>& lines, const std::string& text) {
    return u32(std::count_if(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(text) != std::string::npos; }));
}

// What happened to allocation `id`, one sentence each.
std::string storyOf(const std::vector<std::string>& lines, unsigned id) {
    const std::string name = "#" + std::to_string(id) + " ";
    std::string story;
    for (const std::string& l : lines)
        if (l.starts_with(name)) story += l.substr(name.size()) + ". ";
    return story;
}

MTL::TextureDescriptor* textureOf(u32 side, MTL::StorageMode mode, MTL::TextureUsage usage) {
    auto* d = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA8Unorm, side, side, false);
    d->setStorageMode(mode);
    d->setUsage(usage);
    return d;
}

constexpr NS::Range ONE{0, 1};
constexpr u64 LARGE = u64{200} << 20; // no heap page holds it

} // namespace

TEST_CASE("GpuMemory: what happens to each kind of resource from its creation to its release") {
    Rig rig;
    GpuMemory& m = rig.memory;
    MTL::ComputePipelineState compute;
    MTL::RenderPipelineState render;
    MTL::Texture* parent = m.newTexture(textureOf(64, MTL::StorageModePrivate, MTL::TextureUsageShaderRead), Category::Other, "Parent");
    struct Kind {
        const char* created;    // without the creation itself
        const char* released;
        u64 bytes;              // counted
        std::function<MTL::Resource*()> create;
    };
    const auto usage = MTL::TextureUsageShaderRead;
    const Kind kinds[] = {
        {"labelled A. ", "freed. ", 1024, [&] { return m.newBuffer(1000, MTL::ResourceStorageModePrivate, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", LARGE,
         [&] { return m.newBuffer(LARGE, MTL::ResourceStorageModePrivate, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 1024,
         [&] { return m.newBuffer(1000, MTL::ResourceStorageModeShared, Category::Other, "A"); }},
        {"labelled A. ", "freed. ", 3072, [&] { return m.newAccelerationStructure(3000, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", LARGE, [&] { return m.newAccelerationStructure(LARGE, Category::Other, "A"); }},
        {"labelled A. ", "freed. ", 16384, [&] { return m.newTexture(textureOf(64, MTL::StorageModePrivate, usage), Category::Other, "A"); }},
        // Metal 4 validation can reject a heap-backed attachment that is not itself in a residency set.
        {"resident. labelled A. ", "evicted. freed. ", 16384,
         [&] { return m.newTexture(textureOf(64, MTL::StorageModePrivate, MTL::TextureUsageRenderTarget), Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", LARGE * 2 / 25 * 16, // 8192 x 8192
         [&] { return m.newTexture(textureOf(8192, MTL::StorageModePrivate, MTL::TextureUsageRenderTarget), Category::Other, "A"); }},
        {"labelled A. ", "freed. ", 0,
         [&] { return m.newTexture(textureOf(64, MTL::StorageModeMemoryless, MTL::TextureUsageRenderTarget), Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 0,
         [&] { return m.newTextureView(parent, MTL::PixelFormatRGBA8Unorm, MTL::TextureType2D, ONE, ONE, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 192, [&] { return m.newIntersectionFunctionTable(&compute, 3, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 192,
         [&] { return m.newIntersectionFunctionTable(&render, MTL::RenderStageFragment, 3, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 77, [&] { return m.newSharedBuffer(&rig, 77, nullptr, Category::Other, "A"); }},
        {"resident. labelled A. ", "evicted. freed. ", 160,
         [&] { return m.newIndirectCommandBuffer(nullptr, 10, MTL::ResourceStorageModePrivate, Category::Other, "A"); }},
    };
    for (const Kind& kind : kinds) {
        CAPTURE(&kind - kinds);
        const GpuMemory::CategoryStats before = m.stats(Category::Other);
        const u64 made = m.allocationCount(), used = rig.usedInHeaps();
        taken();
        MTL::Resource* r = kind.create();
        REQUIRE(r);
        const unsigned id = r->id;
        auto lines = taken();
        std::string story = storyOf(lines, id);
        story.erase(0, story.find(". ") + 2); // its creation
        CHECK(story == kind.created);
        CHECK(m.stats(Category::Other).bytes - before.bytes == kind.bytes);
        CHECK(m.stats(Category::Other).count == before.count + 1);
        CHECK(m.allocationCount() == made + 1);
        CHECK(lines.back() == "info GPU allocation " + std::to_string(made + 1) + " (frame " + std::to_string(rig.context.frameIndex()) +
                                  "): Other 'A' " + std::to_string(kind.bytes) + " bytes");

        // Its heap range is free again only once the resource is gone, after the frames in flight.
        const u64 usedWithIt = rig.usedInHeaps();
        u64 usedAtTheEnd = 0;
        host_metal::beforeFree = [&](unsigned freed) {
            if (freed == id) usedAtTheEnd = rig.usedInHeaps();
        };
        m.release(r, Category::Other);
        CHECK(m.stats(Category::Other).bytes == before.bytes);
        CHECK(m.stats(Category::Other).count == before.count);
        for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) rig.frame();
        CHECK(storyOf(taken(), id) == "");
        rig.frame();
        CHECK(storyOf(taken(), id) == kind.released);
        CHECK(usedAtTheEnd == usedWithIt);
        CHECK(rig.usedInHeaps() == used);
        host_metal::beforeFree = [](unsigned) {};
    }
    m.release(parent, Category::Other);

    m.release(m.newIntersectionFunctionTable(&compute, 5, Category::Other, "T"), Category::Other);
    CHECK(countOf(taken(), "is a table of 5 functions for stage 0") == 1);
    m.release(m.newIntersectionFunctionTable(&render, MTL::RenderStageFragment, 7, Category::Other, "T"), Category::Other);
    CHECK(countOf(taken(), "is a table of 7 functions for stage " + std::to_string(MTL::RenderStageFragment)) == 1);
}

TEST_CASE("GpuMemory: heaps are resident as one allocation, an owner's heap is counted in its category") {
    Rig rig;
    taken();
    const u64 made = rig.memory.allocationCount();
    const std::string frame = " (frame " + std::to_string(rig.context.frameIndex()) + "): ";
    const u32 engineEntries = rig.context.residency().stats(ResidencyClass::Static).allocations;
    MTL::Heap* heap = rig.memory.newPlacementHeap(4096, "Owned");
    REQUIRE(heap);
    CHECK(rig.context.residency().stats(ResidencyClass::Static).allocations == engineEntries + 1);
    const unsigned owned = heap->id;
    auto lines = taken();
    CHECK(storyOf(lines, owned) == "is a heap of 4096 bytes. labelled Owned. resident. ");
    CHECK(lines.back() == "info GPU allocation " + std::to_string(made + 1) + frame + "Transient heap 'Owned' 4096 bytes");
    CHECK(rig.memory.stats(Category::Transient).bytes == 4096);
    rig.memory.releaseHeap(heap);
    CHECK(rig.memory.stats(Category::Transient).bytes == 0);
    CHECK(rig.memory.stats(Category::Transient).count == 0);

    // The first streaming resource needs a page, counted in no category.
    MTL::Buffer* b = rig.memory.newBuffer(1000, MTL::ResourceStorageModePrivate, Category::Geometry, "B");
    lines = taken();
    const std::string page = std::to_string(rig.context.budget().heapPageSize());
    CHECK(storyOf(lines, owned + 1) == "is a heap of " + page + " bytes. labelled Placement heap. resident. ");
    CHECK(countOf(lines, "info GPU allocation " + std::to_string(made + 2) + frame + "placement heap " + page + " bytes") == 1);
    CHECK(rig.memory.stats(Category::Geometry).bytes == 1024);
    rig.memory.release(b, Category::Geometry);
    rig.context.collectGarbage();
    CHECK(rig.memory.trimEmptyHeaps() == 0); // one spare
    lines = taken();
    CHECK(storyOf(lines, owned) == "evicted. freed. ");
    CHECK(storyOf(lines, owned + 1) == "volatile. ");
    b = rig.memory.newBuffer(1000, MTL::ResourceStorageModePrivate, Category::Geometry, "B");
    CHECK(storyOf(taken(), owned + 1) == "not volatile. ");
    rig.memory.release(b, Category::Geometry);
    rig.context.collectGarbage();
    CHECK(rig.memory.trimEmptyHeaps(false) == rig.context.budget().heapPageSize());
    CHECK(storyOf(taken(), owned + 1) == "evicted. freed. ");
}

TEST_CASE("GpuMemory: level content and engine data have residency sets and spare heaps of their own") {
    Rig rig;
    const auto entries = [&](ResidencyClass c) { return rig.context.residency().stats(c).allocations; };
    for (u32 c = 0; c < MEMORY_CATEGORY_COUNT; ++c) {
        const auto category = Category(c);
        CAPTURE(memoryCategoryInfo(category).name);
        const bool level = category == Category::Geometry || category == Category::Textures || category == Category::Scene ||
                           category == Category::RayTracing;
        const auto own = level ? ResidencyClass::Streaming : ResidencyClass::Static;
        const auto other = level ? ResidencyClass::Static : ResidencyClass::Streaming;
        // A page of the class exists before the entries are counted.
        MTL::Buffer* placed = rig.memory.newBuffer(1000, MTL::ResourceStorageModePrivate, category, "Placed");
        const u32 before = entries(own), others = entries(other);
        MTL::Buffer* standalone = rig.memory.newBuffer(LARGE, MTL::ResourceStorageModePrivate, category, "Standalone");
        MTL::Texture* target =
            rig.memory.newTexture(textureOf(64, MTL::StorageModePrivate, MTL::TextureUsageRenderTarget), category, "Attachment");
        CHECK(entries(own) == before + 2);
        CHECK(entries(other) == others);
        for (MTL::Resource* r : {static_cast<MTL::Resource*>(placed), static_cast<MTL::Resource*>(standalone), static_cast<MTL::Resource*>(target)})
            rig.memory.release(r, category);
    }
    rig.context.collectGarbage();
    rig.memory.trimEmptyHeaps(false);

    // Two buffers that no page holds together: at least one page of each class is empty at the end.
    const u64 page = rig.context.budget().heapPageSize();
    for (const Category category : {Category::Geometry, Category::Other}) {
        MTL::Buffer* first = rig.memory.newBuffer(page * 5 / 8, MTL::ResourceStorageModePrivate, category, "First");
        MTL::Buffer* second = rig.memory.newBuffer(page * 5 / 8, MTL::ResourceStorageModePrivate, category, "Second");
        REQUIRE((first->heap && second->heap && first->heap != second->heap));
        rig.memory.release(first, category);
        rig.memory.release(second, category);
    }
    rig.context.collectGarbage();
    taken();
    rig.memory.trimEmptyHeaps();
    CHECK(countOf(taken(), " volatile") == 2); // one spare page of each class
}

TEST_CASE("GpuMemory: a creation that fails costs nothing") {
    Rig rig;
    const auto stats = rig.memory.stats(Category::Other);
    const u64 used = rig.usedInHeaps(), made = rig.memory.allocationCount();
    const auto createAll = [&] {
        return std::array<MTL::Resource*, 3>{
            rig.memory.newBuffer(1000, MTL::ResourceStorageModePrivate, Category::Other, "B"),
            rig.memory.newTexture(textureOf(64, MTL::StorageModePrivate, MTL::TextureUsageShaderRead), Category::Other, "T"),
            rig.memory.newAccelerationStructure(1000, Category::Other, "A")};
    };
    host_metal::failPlaced = true; // the heap refuses: standalone instead, and the range is free
    taken();
    for (MTL::Resource* r : createAll()) {
        REQUIRE(r);
        CHECK(storyOf(host_metal::trace, r->id).find("bytes. resident. labelled") != std::string::npos);
        rig.memory.release(r, Category::Other);
    }
    CHECK(rig.usedInHeaps() == used);
    host_metal::failStandalone = true;
    taken();
    for (MTL::Resource* r : createAll()) CHECK(r == nullptr);
    CHECK(countOf(taken(), "error GpuMemory: failed to allocate") == 3);
    CHECK(rig.usedInHeaps() == used);
    CHECK(rig.memory.allocationCount() == made + 3);
    host_metal::failPlaced = host_metal::failStandalone = false;

    host_metal::failHeaps = true;
    MTL::Buffer* b = rig.memory.newBuffer(1000, MTL::ResourceStorageModePrivate, Category::Geometry, "B");
    REQUIRE(b);
    CHECK(rig.memory.newPlacementHeap(4096, "Owned") == nullptr);
    CHECK(countOf(taken(), "error GpuMemory: failed to create a") == 2);
    host_metal::failHeaps = false;
    rig.memory.release(b, Category::Geometry);
    CHECK(rig.memory.stats(Category::Other).bytes == stats.bytes);
    CHECK(rig.memory.stats(Category::Other).count == stats.count);
    CHECK(rig.memory.totalBytes() == rig.memory.stats(Category::Upload).bytes + rig.memory.stats(Category::RenderTargets).bytes);
}

TEST_CASE("GpuMemory: a category that crosses a level of its budget warns once, whatever it holds") {
    for (const bool heaps : {false, true}) {
        CAPTURE(heaps);
        Rig rig;
        const u64 limit = rig.context.budget().limit(Category::Transient);
        const auto grow = [&](u32 percent) -> NS::Object* {
            const u64 bytes = limit / 100 * percent;
            if (heaps) return rig.memory.newPlacementHeap(bytes, "Heap");
            return rig.memory.newBuffer(bytes, MTL::ResourceStorageModePrivate, Category::Transient, "Buffer");
        };
        const auto warned = [] { // the levels, in order
            std::string levels;
            for (const std::string& l : taken())
                if (l.starts_with("warning GPU memory budget: Transient at ")) levels += l.substr(l.rfind('('));
            return levels;
        };
        taken();
        std::vector<NS::Object*> held{grow(50)};
        CHECK(warned() == "");
        held.push_back(grow(40)); // 90 %
        CHECK(warned() == "(warning)");
        held.push_back(grow(5));
        CHECK(warned() == "");
        for (u32 again = 0; again < 2; ++again) {
            NS::Object* last = grow(10); // 105 %
            CHECK(warned() == "(over budget)");
            if (heaps) rig.memory.releaseHeap(static_cast<MTL::Heap*>(last));
            else rig.memory.release(static_cast<MTL::Buffer*>(last), Category::Transient);
            CHECK(warned() == "");
        }
        for (NS::Object* o : held) {
            if (heaps) rig.memory.releaseHeap(static_cast<MTL::Heap*>(o));
            else rig.memory.release(static_cast<MTL::Buffer*>(o), Category::Transient);
        }
    }
}

TEST_CASE("GpuMemory: a parent released before its view keeps its memory until the view is gone") {
    Rig rig;
    const u64 used = rig.usedInHeaps();
    MTL::Texture* parent = rig.memory.newTexture(textureOf(64, MTL::StorageModePrivate, MTL::TextureUsageShaderRead), Category::Other, "Parent");
    MTL::Texture* view = rig.memory.newTextureView(parent, MTL::PixelFormatRGBA8Unorm, MTL::TextureType2D, ONE, ONE, Category::Other, "View");
    const u64 usedWithIt = rig.usedInHeaps();
    REQUIRE(usedWithIt > used);
    rig.memory.release(parent, Category::Other);
    rig.context.collectGarbage();
    CHECK(rig.usedInHeaps() == usedWithIt);
    rig.memory.release(view, Category::Other);
    rig.context.collectGarbage();
    CHECK(rig.usedInHeaps() == used);
}

TEST_CASE("GpuMemory: any sequence of creations and releases ends with no byte, no object and no entry left") {
    const int objects = host_metal::objects;
    for (u32 seed = 0; seed < 40; ++seed) {
        CAPTURE(seed);
        {
            Rig rig;
            GpuMemory& m = rig.memory;
            const size_t resident = host_metal::resident.size();
            taken();
            MTL::ComputePipelineState pipeline;
            std::mt19937 random(seed);
            const auto pick = [&](u32 n) { return u32(random() % n); };
            struct Held {
                MTL::Resource* resource;
                Category category;
                u64 bytes;
                bool attachment;
            };
            std::vector<Held> held;
            std::array<GpuMemory::CategoryStats, MEMORY_CATEGORY_COUNT> expected;
            for (u32 c = 0; c < MEMORY_CATEGORY_COUNT; ++c) expected[c] = m.stats(Category(c));
            for (u32 step = 0; step < 300; ++step) {
                host_metal::failHeaps = pick(20) == 0, host_metal::failPlaced = pick(20) == 0;
                const Category category = Category(pick(MEMORY_CATEGORY_COUNT));
                const u64 size = pick(8) == 0 ? LARGE : 1 + pick(5u << 20);
                const auto options = pick(3) == 0 ? MTL::ResourceStorageModeShared : MTL::ResourceStorageModePrivate;
                const auto mode = pick(4) == 0 ? MTL::StorageModeMemoryless : MTL::StorageModePrivate;
                const auto usage = pick(2) ? MTL::TextureUsageRenderTarget : MTL::TextureUsageShaderRead;
                MTL::Resource* r = nullptr;
                MTL::Texture* parent = nullptr;
                const u32 action = pick(10);
                if (action == 0) r = m.newBuffer(size, options, category, "Buffer");
                if (action == 1) r = m.newAccelerationStructure(size, category, "Structure");
                if (action == 2 || action == 3) r = m.newTexture(textureOf(1 + pick(900), mode, usage), category, "Texture");
                if (action == 4) r = m.newIntersectionFunctionTable(&pipeline, 1 + pick(9), category, "Table");
                if (action == 5 && !held.empty()) {
                    parent = dynamic_cast<MTL::Texture*>(held[pick(u32(held.size()))].resource);
                    r = m.newTextureView(parent, MTL::PixelFormatRGBA8Unorm, MTL::TextureType2D, ONE, ONE, category, "View");
                }
                if (r) {
                    held.push_back({r, category, parent ? 0 : r->allocatedSize(), (action == 2 || action == 3) && usage == MTL::TextureUsageRenderTarget});
                    expected[u32(category)].bytes += held.back().bytes;
                    ++expected[u32(category)].count;
                }
                if (action >= 6 && action <= 8 && !held.empty()) {
                    std::swap(held[pick(u32(held.size()))], held.back());
                    const Held h = held.back();
                    held.pop_back();
                    m.release(h.resource, h.category);
                    expected[u32(h.category)].bytes -= h.bytes;
                    --expected[u32(h.category)].count;
                }
                if (action == 9) rig.frame();
                if (pick(50) == 0) {
                    rig.context.collectGarbage();
                    m.trimEmptyHeaps(pick(2) == 0);
                }
                for (u32 c = 0; c < MEMORY_CATEGORY_COUNT; ++c) {
                    REQUIRE(m.stats(Category(c)).bytes == expected[c].bytes);
                    REQUIRE(m.stats(Category(c)).count == expected[c].count);
                }
                for (const Held& h : held) { // resident through its heap or, without one and as an attachment, itself
                    const MTL::Allocation* heap = h.resource->heap;
                    REQUIRE((!heap || host_metal::resident.contains(heap)));
                    REQUIRE(host_metal::resident.contains(h.resource) ==
                            (h.resource->mode != MTL::StorageModeMemoryless && (!heap || h.attachment)));
                }
            }
            host_metal::failHeaps = host_metal::failPlaced = false;
            for (const Held& h : held) m.release(h.resource, h.category);
            rig.context.collectGarbage();
            m.trimEmptyHeaps(false);
            CHECK(host_metal::resident.size() == resident); // with the page of the offscreen targets
            const auto lines = taken();
            CHECK(countOf(lines, "while resident") == 0);
            CHECK(countOf(lines, "#0 evicted") == 0); // an object that is in no set
        }
        CHECK(host_metal::objects == objects);
        CHECK(host_metal::resident.empty());
    }
}

TEST_CASE("MetalContext: a released object first leaves the residency set, if it is in one") {
    Rig rig;
    TransientHeap heap(rig.context);
    REQUIRE(heap.reserve(1 << 20));
    MTL::Buffer* plain = heap.createBuffer(1000, 0, "Plain");
    MTL::Texture* sampled = heap.createTexture(textureOf(16, MTL::StorageModePrivate, MTL::TextureUsageShaderRead), 4096, "Sampled");
    MTL::Texture* target = heap.createTexture(textureOf(16, MTL::StorageModePrivate, MTL::TextureUsageRenderTarget), 8192, "Target");
    REQUIRE((plain && sampled && target));
    CHECK_FALSE(host_metal::resident.contains(sampled)); // but its heap is
    CHECK(host_metal::resident.contains(target));
    const unsigned plainId = plain->id, targetId = target->id;
    for (u32 f = 0; f < 4; ++f) rig.frame();
    const u64 generation = rig.context.residency().generation(), rebuilds = rig.context.commandBufferRebuilds();
    const u32 resident = rig.context.residency().stats(ResidencyClass::Static).allocations;

    // The command buffers are rebuilt when the residency set shrinks, and only then.
    taken();
    rig.context.deferRelease(plain);
    rig.context.deferRelease(sampled);
    struct Watched : MTL::Library {
        bool& gone;
        explicit Watched(bool& g) : gone(g) {}
        ~Watched() override { gone = true; }
    };
    bool libraryGone = false;
    rig.context.deferRelease(new Watched(libraryGone));
    for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) rig.frame();
    CHECK_FALSE(libraryGone); // the frames in flight may use it
    CHECK(storyOf(taken(), plainId) == "");
    for (u32 f = 0; f < 4; ++f) rig.frame();
    CHECK(storyOf(taken(), plainId) == "freed. ");
    CHECK(libraryGone);
    CHECK(rig.context.residency().generation() == generation);
    CHECK(rig.context.commandBufferRebuilds() == rebuilds);

    rig.context.deferRelease(target);
    for (u32 f = 0; f < 4; ++f) rig.frame();
    const auto lines = taken();
    CHECK(storyOf(lines, targetId) == "evicted. freed. ");
    CHECK(countOf(lines, "residency committed") == 1); // the set keeps the object alive until then
    CHECK(rig.context.residency().stats(ResidencyClass::Static).allocations == resident - 1);
    CHECK(rig.context.residency().generation() == generation + 1);
    for (u32 f = 0; f < 2 * METAL_FRAMES_IN_FLIGHT; ++f) rig.frame();
    CHECK(rig.context.commandBufferRebuilds() == rebuilds + METAL_FRAMES_IN_FLIGHT); // each buffer once
}

TEST_CASE("MetalContext: a deferred call runs once the frames in flight are over and may defer again") {
    u32 calls = 0;
    {
        Rig rig;
        rig.context.deferCall([&] {
            ++calls;
            rig.context.deferCall([&] { ++calls; });
        });
        for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) rig.frame();
        CHECK(calls == 0);
        rig.frame();
        CHECK(calls == 1);
        for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) rig.frame();
        CHECK(calls == 2);
        rig.context.deferCall([&] { ++calls; });
    }
    CHECK(calls == 3);
}

TEST_CASE("MetalContext: a staging request that does not fit first runs the queued uploads, one larger than the ring gets its own buffer") {
    Rig rig;
    const u64 ring = rig.context.budget().stagingRingSize();
    bool uploaded = false;
    const auto first = rig.context.stagingAllocate(ring - 1000);
    rig.context.enqueueUpload([&](MTL4::ComputeCommandEncoder*) { uploaded = true; });
    REQUIRE(first.cpu);
    CHECK(rig.context.stagingAllocate(100).buffer == first.buffer);
    CHECK_FALSE(uploaded);
    const auto second = rig.context.stagingAllocate(5000);
    CHECK(uploaded);
    CHECK(second.cpu == first.cpu); // the ring is free again
    CHECK(second.buffer == first.buffer);
    const auto larger = rig.context.stagingAllocate(ring + 1);
    REQUIRE(larger.cpu);
    CHECK(larger.buffer != first.buffer);
    CHECK(larger.buffer->length() > ring);
}

namespace {

constexpr auto GFX = rg::Queue::Graphics;
constexpr auto ASYNC = rg::Queue::AsyncCompute;

rg::TimedUnit unitOn(rg::Queue queue, rg::TimestampKind kind = rg::TimestampKind::RenderEnd, bool anchor = false) {
    rg::TimedUnit u;
    u.queue = queue;
    u.kind = kind;
    u.needsAccelerationStructureAnchor = anchor;
    return u;
}

// A commit start (unit < 0) or the end of a unit, and the tick the GPU writes for it (0: none).
struct Mark {
    int unit;
    rg::Queue queue;
    u64 tick;
};

struct TimingRig : Rig {
    PipelineCache pipelines;
    GpuTimestamps timestamps{context, pipelines};
    MTL4::CommandBuffer commands;
    MTL4::RenderCommandEncoder render;
    rg::TimingPlan plan;

    ~TimingRig() { host_metal::clock = [] { return u64{0}; }; }
    void configure(std::vector<rg::TimedUnit> units) {
        plan.units = std::move(units);
        plan.unitOfPosition.resize(plan.units.size()); // one pass per unit
        std::iota(plan.unitOfPosition.begin(), plan.unitOfPosition.end(), 0u);
        timestamps.configure(plan);
    }
    // Records a frame and returns the times of the one that was in its slot.
    GpuTimestamps::Resolved record(u64 frame, const std::vector<Mark>& marks) {
        const auto previous = timestamps.beginFrame(u32(frame % METAL_FRAMES_IN_FLIGHT), frame);
        for (const Mark& mark : marks) {
            host_metal::clock = [&] { return mark.tick; };
            if (mark.unit < 0) timestamps.commitStart(&commands, mark.queue);
            else if (plan.units[u32(mark.unit)].kind == rg::TimestampKind::RenderEnd) timestamps.endUnit(&render, u32(mark.unit));
            else timestamps.endUnit(&commands.encoder, u32(mark.unit));
        }
        return previous;
    }
};

std::vector<float> timesOf(const GpuTimestamps::Resolved& r) { return {r.ms, r.ms + r.units}; }

} // namespace

TEST_CASE("GpuTimestamps: a unit that the frame does not close starts at its first commit start") {
    TimingRig rig;
    const std::vector<rg::TimedUnit> units{unitOn(GFX), unitOn(GFX, rg::TimestampKind::ComputeEnd), unitOn(GFX)};
    rig.configure(units);
    rig.record(0, {{-1, GFX, 1000}, {0, GFX, 2000}, {1, GFX, 3000}, {2, GFX, 4000}});
    rig.configure(units); // nothing of the frame above is left
    taken();
    rig.record(1, {{-1, GFX, 5000}, {0, GFX, 6000}, {1, GFX, 7000}});
    // Before resolve(): it follows the start queries, and a unit closed twice would be its own start.
    const std::vector<std::string> commands = taken();
    REQUIRE(!commands.empty());
    REQUIRE(commands.back() == "compute timestamp 65 relaxed"); // slot 1 of 64 queries
    const auto r = rig.timestamps.resolve(1);
    REQUIRE(r.valid);
    CHECK(r.startTicks[2] == 5000);
    CHECK_FALSE(r.unitValid[2]);
}

TEST_CASE("GpuTimestamps: a unit lasts from the latest end on its queue, in every frame of the same graph") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(ASYNC, rg::TimestampKind::ComputeEnd), unitOn(GFX), unitOn(GFX)});
    const auto frameAt = [](u64 t) {
        return std::vector<Mark>{{-1, GFX, t + 1000}, {0, GFX, t + 3000}, {-1, ASYNC, t + 1500}, {1, ASYNC, t + 2000},
                                 {-1, GFX, t + 5000}, {2, GFX, t + 9000}, {3, GFX, t + 8000}};
    };
    for (u64 f = 0; f < 7; ++f) { // a tick is a microsecond
        const auto r = rig.record(f, frameAt(f * 10000));
        REQUIRE(r.valid == (f >= METAL_FRAMES_IN_FLIGHT));
        if (!r.valid) continue;
        CHECK(r.frame == f - METAL_FRAMES_IN_FLIGHT);
        CHECK(timesOf(r) == std::vector<float>{2.0f, 0.5f, 4.0f, 0.0f}); // the last one ended inside the one before
        CHECK(r.unitValid[2]);
        CHECK_FALSE(r.unitValid[3]);
        CHECK(r.sumMs == 6.5f);
        CHECK(r.spanMs == 8.0f); // from the first commit of the graphics queue
        CHECK(r.startTicks[2] == r.frame * 10000 + 5000);
        CHECK(r.endTicks[2] == r.frame * 10000 + 9000);
    }
}

TEST_CASE("GpuTimestamps: a commit that starts before the last frame's end on its queue starts there") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(ASYNC, rg::TimestampKind::ComputeEnd)});
    rig.record(0, {{-1, GFX, 1000}, {0, GFX, 3000}, {-1, ASYNC, 1000}, {1, ASYNC, 7000}});
    rig.record(1, {{-1, GFX, 2000}, {0, GFX, 4000}, {-1, ASYNC, 6000}, {1, ASYNC, 8000}});
    const std::vector<Mark> dropped{{-1, GFX, 0}, {0, GFX, 0}, {-1, ASYNC, 0}, {1, ASYNC, 0}};
    rig.record(2, dropped);
    CHECK(timesOf(rig.record(3, dropped)) == std::vector<float>{2.0f, 6.0f});
    const auto r = rig.record(4, dropped);
    CHECK(timesOf(r) == std::vector<float>{1.0f, 1.0f});
    CHECK(r.spanMs == 1.0f);
}

TEST_CASE("GpuTimestamps: an entry that the GPU did not write is not a time") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(GFX)});
    const auto resolved = [&](u64 frame, const std::vector<Mark>& marks) { // of that very frame
        rig.record(frame, marks);
        for (u64 f = frame + 1; f < frame + METAL_FRAMES_IN_FLIGHT; ++f) rig.record(f, {{-1, GFX, 1}, {0, GFX, 0}, {1, GFX, 0}});
        return rig.record(frame + METAL_FRAMES_IN_FLIGHT, {{-1, GFX, 0}, {0, GFX, 0}, {1, GFX, 0}});
    };
    CHECK(timesOf(resolved(0, {{-1, GFX, 1000}, {0, GFX, 2000}, {1, GFX, 3000}})) == std::vector<float>{1.0f, 1.0f});
    // The end that frame 3 left in the slot is older than the commit start of frame 6.
    const auto r = resolved(6, {{-1, GFX, 5000}, {0, GFX, 7000}, {1, GFX, 0}});
    CHECK(timesOf(r) == std::vector<float>{2.0f, 0.0f});
    CHECK_FALSE(r.unitValid[1]);
    CHECK(r.sumMs == 2.0f);
    CHECK(r.spanMs == 2.0f);
}

TEST_CASE("GpuTimestamps: without a commit start on its queue no unit has a time") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(GFX)});
    rig.record(0, {{-1, GFX, 0}, {0, GFX, 8000}, {1, GFX, 9000}});
    const auto r = rig.timestamps.resolve(0);
    REQUIRE(r.valid);
    CHECK(timesOf(r) == std::vector<float>{0.0f, 0.0f});
    CHECK(r.spanMs == -1.0f);
}

TEST_CASE("GpuTimestamps: a frame recorded with a plan that was replaced is never resolved") {
    TimingRig rig;
    const std::vector<Mark> marks{{-1, GFX, 1000}, {0, GFX, 2000}};
    rig.configure({unitOn(GFX)});
    rig.record(0, marks);
    rig.record(1, marks);
    rig.configure({unitOn(GFX)});
    CHECK_FALSE(rig.timestamps.resolve(1).valid);
    CHECK_FALSE(rig.record(3, marks).valid);
    CHECK(rig.timestamps.resolve(0).frame == 3);
    CHECK_FALSE(rig.timestamps.resolve(0).valid); // resolved once
    host_metal::failStandalone = true; // no room for the timestamps of a larger graph
    rig.configure(std::vector<rg::TimedUnit>(100, unitOn(GFX)));
    host_metal::failStandalone = false;
    CHECK_FALSE(rig.timestamps.enabled());
    taken();
    CHECK_FALSE(rig.record(4, marks).valid);
    CHECK_FALSE(rig.record(7, marks).valid); // the frame before it in the slot had no timestamps
    CHECK(taken().empty());
}

TEST_CASE("GpuTimestamps: the counter heap that a larger graph replaces outlives the frames in flight") {
    TimingRig rig;
    rig.configure({unitOn(GFX)});
    const auto objectsAfterFrame = [&] {
        rig.frame();
        NS::drainPool();
        return host_metal::objects;
    };
    for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) objectsAfterFrame();
    const int objects = objectsAfterFrame();
    rig.configure(std::vector<rg::TimedUnit>(100, unitOn(GFX)));
    for (u32 f = 0; f < METAL_FRAMES_IN_FLIGHT; ++f) CHECK(objectsAfterFrame() == objects + 1);
    CHECK(objectsAfterFrame() == objects);
}

TEST_CASE("GpuTimestamps: a frame that was begun and never encoded has no times") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(GFX)});
    rig.record(0, {});
    const auto r = rig.timestamps.resolve(0);
    REQUIRE(r.valid);
    CHECK(timesOf(r) == std::vector<float>{0.0f, 0.0f});
    CHECK_FALSE(r.unitValid[0]);
    CHECK_FALSE(r.unitValid[1]);
}

TEST_CASE("GpuTimestamps: the end of a unit without a time does not delay the next frame") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(GFX)});
    rig.record(0, {{-1, GFX, 1000}, {0, GFX, 0}, {1, GFX, 9000}}); // the GPU dropped the end that unit 1 starts from
    rig.record(1, {{-1, GFX, 8000}, {0, GFX, 10000}, {1, GFX, 11000}});
    CHECK_FALSE(rig.timestamps.resolve(0).unitValid[1]);
    CHECK(timesOf(rig.timestamps.resolve(1)) == std::vector<float>{2.0f, 1.0f});
}

TEST_CASE("GpuTimestamps: before the first graph no slot holds a frame") {
    TimingRig rig;
    for (u32 slot = 0; slot < METAL_FRAMES_IN_FLIGHT; ++slot) CHECK_FALSE(rig.timestamps.resolve(slot).valid);
}

TEST_CASE("GpuTimestamps: a frame slot has room for every commit start beside its units") {
    TimingRig rig;
    rig.configure(std::vector<rg::TimedUnit>(60, unitOn(GFX)));
    taken();
    rig.record(1, {{-1, GFX, 1}});
    const std::vector<std::string> commands = taken();
    CHECK(std::ranges::count(commands, "compute timestamp 188 relaxed") == 1); // slot 1 of 128 queries
}

TEST_CASE("GpuTimestamps: the commands of a commit start and of each kind of unit") {
    TimingRig rig;
    rig.configure({unitOn(GFX), unitOn(GFX, rg::TimestampKind::ComputeEnd), unitOn(GFX, rg::TimestampKind::ComputePassEnd),
                   unitOn(GFX, rg::TimestampKind::ComputeEnd, true)});
    taken();
    rig.record(1, {{-1, GFX, 1}, {0, GFX, 2}, {1, GFX, 3}, {2, GFX, 4}, {3, GFX, 5}}); // slot 1 of 64 queries
    const std::string barrier = "barrier " + std::to_string(MTL::StageDispatch) + " " +
                                std::to_string(NS::UInteger(MTL::StageVertex | MTL::StageObject | MTL::StageMesh | MTL::StageFragment |
                                                            MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure));
    CHECK(taken() == std::vector<std::string>{
                         "dispatch", "compute timestamp 68 relaxed", barrier, "render timestamp 64 relaxed", "compute timestamp 65 relaxed",
                         "compute timestamp 66 precise",
                         "encoder barrier " + std::to_string(MTL::StageAccelerationStructure) + " " + std::to_string(MTL::StageDispatch),
                         "dispatch", "compute timestamp 67 precise"});
}

TEST_CASE("Scene buffers: a missing buffer stops the run with its name") {
    ECS ecs;
    GpuScene scene;
    SceneStore store;
    const u32 mesh = scene.uploadMesh(ProceduralMeshes::generateCube(1.0f));
    MaterialDescription coat;
    coat.clearcoat = ClearcoatBlock{1.0f};
    GPUMaterial base{};
    base.extensionIndex = MATERIAL_EXTENSION_INVALID;
    scene.addMaterial(base, coat, "coat", MaterialSupportReport{});
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{});
    MeshInstanceComponent mi{};
    mi.meshHandle = mesh;
    mi.setVisible(true);
    ecs.addComponent(e, MeshInstanceComponent(mi));
    store.sync(ecs, scene);

    u32 creations = 0;
    for (;; ++creations) {
        CA::MetalLayer layer;
        MetalContext context{&layer, "library"};
        context.setOffscreen(true);
        context.resize(64, 64);
        MetalContext::Frame f;
        REQUIRE(context.beginFrame(f));
        context.submitFrame(f);
        GpuSceneBuffers buffers(context);
        buffers.setTransparentIcb(true);
        host_metal::failHeaps = true;
        host_metal::trace.clear();
        host_metal::failAfter = int(creations);
        std::string what = "no exception";

        try {
            buffers.loadAll(store);
        } catch (const std::runtime_error& x) {
            what = x.what();
        }
        CAPTURE(creations);
        CHECK(MTL::IndirectCommandBufferDescriptor::alive == 0);
        const bool failed = host_metal::failAfter == -1;
        host_metal::failAfter = -1;
        host_metal::failHeaps = false;

        std::string logged;
        for (const auto& l : host_metal::trace)
            if (logged.empty() && l.find("error GpuMemory: failed") == 0 && l.find("placement heap") == std::string::npos) logged = l;
        if (!failed) {
            REQUIRE(what == "no exception");
            break;
        }
        const auto quote = logged.find('\'');
        REQUIRE(quote != std::string::npos);
        const std::string label = logged.substr(quote + 1, logged.rfind('\'') - quote - 1);
        CAPTURE(label);
        REQUIRE(what.find(label) != std::string::npos);
    }
    CHECK(creations == 49u);
}
