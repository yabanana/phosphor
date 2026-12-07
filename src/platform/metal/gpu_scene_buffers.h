#pragma once

#include "core/types.h"
#include "platform/metal/metal_context.h"
#include "renderer/gpu_scene_layout.h"
#include "renderer/scene_upload_route.h"

#include <array>
#include <vector>

namespace phosphor {

class SceneStore;

// ---------------------------------------------------------------------------
// GpuSceneBuffers -- GPU memory of the persistent scene (F5.1).
//
// Persistent buffers (private, MemoryCategory::Scene, one copy: the
// cross-frame wait on them costs 0.2% per spike S2) mirror SceneStore:
// instances, materials, nodes, motion records by slot, the identity list
// (gpu-driven off), bucket table, command -> bucket table, CSR, motion slot
// list, GPU queues 1..7.  Per frame slot (METAL_FRAMES_IN_FLIGHT copies:
// the forward pass of frame n may still read them while frame n+1 culls):
// cull flags, group counts, visible list, prefix, the ICB and its container,
// draw arguments and counters (shared: read back by the CPU).
//
// Capacities only grow (x1.5), at structure changes: an allocation is an
// event, never expected in measured frames (O7), and a (re)allocated
// persistent buffer is re-sent in full.
//
// Data flow (D1): loadAll() copies the whole mirror through the staging ring
// (bench switch, blocking; in chunks no larger than the ring, so never a
// one-off upload buffer).  stageFrame() writes the frame's delta records,
// full copies and structure buffers into the frame upload ring and lists
// what the "Scene update" pass must encode (scatters and copies); a forced
// full (SceneSyncStats::forcedFull, after an unacquired iteration), a
// reallocation, or a sync whose frame-ring bytes exceed a quarter of the ring
// (renderer/scene_upload_route.h) is the whole mirror and goes through
// loadAll() instead, with nothing staged in the frame ring (F16 closure,
// OIT5, fourth/fifth/sixth review).
// ---------------------------------------------------------------------------

class GpuSceneBuffers {
public:
    struct Scatter {
        MTL::GPUAddress records = 0; // GPUDeltaRecord[] in the frame ring (0: none)
        u32             count   = 0;
        MTL::Buffer*    dst     = nullptr;
    };
    struct Copy {
        MTL::Buffer* src       = nullptr;
        u64          srcOffset = 0;
        MTL::Buffer* dst       = nullptr;
        u64          size      = 0;
    };
    /// Per-slot buffers of one frame.
    struct FrameSet {
        MTL::Buffer*                flags     = nullptr;
        MTL::Buffer*                groups    = nullptr;
        MTL::Buffer*                visible   = nullptr;
        MTL::Buffer*                prefix    = nullptr;
        MTL::Buffer*                drawArgs  = nullptr; // shared (self-check readback)
        MTL::Buffer*                counters  = nullptr; // shared GPUSceneCounters
        MTL::IndirectCommandBuffer* icb       = nullptr;
        MTL::Buffer*                container = nullptr; // shared, the ICB's resource ID
        // F16 ticket 13b (directive S7): the every-frame transparent ICB set (the Scene ICB's layout), only while
        // setTransparentIcb(true); its draw arguments and counters are written by Draw build and read by nobody.
        MTL::IndirectCommandBuffer* tIcb       = nullptr;
        MTL::Buffer*                tContainer = nullptr; // shared, tIcb's resource ID
        MTL::Buffer*                tDrawArgs  = nullptr; // shared
        MTL::Buffer*                tCounters  = nullptr; // shared GPUSceneCounters (never cleared: unread)
    };

    explicit GpuSceneBuffers(MetalContext& context);
    ~GpuSceneBuffers();
    GpuSceneBuffers(const GpuSceneBuffers&) = delete;
    GpuSceneBuffers& operator=(const GpuSceneBuffers&) = delete;

    /// Drop everything (bench switch; GPU idle).
    void clear();
    /// Size every buffer for `store` and upload the whole mirror through the
    /// staging ring (blocking; load time, structure changes, and a forced full
    /// with the GPU idle).  Returns the bytes copied.
    u64 loadAll(const SceneStore& store);
    /// Frame: (re)size if the structure grew, then write the frame's deltas,
    /// full copies and structure buffers into the frame upload ring.  Fills
    /// scatters() and copies(); returns the bytes written by the CPU.  A
    /// reallocation or a forced full is loadAll() alone (no scatter, no copy).
    u64 stageFrame(const SceneStore& store);
    /// F16 closure (OIT5, sixth review item 2): true once after every loadAll() -- the instance buffer then holds the
    /// placeholders of every child's world matrix, so the next frame's queue 0 must be SceneStore::wholeUploadRoots(), not
    /// dirtyRoots() (which lists every root only after a full instance copy).  Consumed by SceneRenderer::prepareFrame.
    /// F16 closure (OIT5, sixth review item 5): WholeUploadReason bits of the last stageFrame() (0: the frame ring route).
    [[nodiscard]] u32 lastWholeUpload() const { return lastWholeUpload_; }
    [[nodiscard]] bool takeWholeMirrorPending() {
        const bool pending = wholeMirrorPending_;
        wholeMirrorPending_ = false;
        return pending;
    }

    /// Scatters: 0 instances, 1 materials, 2 nodes, 3 motion, 4 material extensions (F15.1).
    static constexpr u32 kScatters = 5;
    [[nodiscard]] const std::array<Scatter, kScatters>& scatters() const { return scatters_; }
    [[nodiscard]] const std::vector<Copy>& copies() const { return copies_; }

    // --- Persistent ----------------------------------------------------------------
    [[nodiscard]] MTL::Buffer* instances() const { return instances_; }
    [[nodiscard]] MTL::Buffer* materials() const { return materials_; }
    /// F15.1: the extension records (null while no material of the scene is extended).
    [[nodiscard]] MTL::Buffer* extensions() const { return extensions_; }
    [[nodiscard]] MTL::Buffer* nodes() const { return nodes_; }
    [[nodiscard]] MTL::Buffer* motions() const { return motions_; }
    [[nodiscard]] MTL::Buffer* identity() const { return identity_; }
    [[nodiscard]] MTL::Buffer* buckets() const { return buckets_; }
    [[nodiscard]] MTL::Buffer* commandBuckets() const { return commandBuckets_; }
    [[nodiscard]] MTL::Buffer* childOffsets() const { return childOffsets_; }
    [[nodiscard]] MTL::Buffer* childSlots() const { return childSlots_; }
    [[nodiscard]] MTL::Buffer* motionSlots() const { return motionSlots_; }
    [[nodiscard]] MTL::Buffer* queues() const { return queues_; }
    /// Persistent GPU queue of the motion roots with children (expanded every frame).
    [[nodiscard]] MTL::Buffer* motionParents() const { return motionParents_; }
    [[nodiscard]] u32 queueStride() const { return queueStride_; }
    [[nodiscard]] const FrameSet& frame(u32 slot) const { return frames_[slot]; }

    [[nodiscard]] u32 slotCapacity() const { return slotCap_; }
    [[nodiscard]] u32 commandCapacity() const { return commandCap_; }
    [[nodiscard]] u32 cullGroups(u32 slots) const { return (slots + SCENE_CULL_GROUP - 1) / SCENE_CULL_GROUP; }
    /// Incremented when a buffer is (re)allocated (render graph key, bindings).
    [[nodiscard]] u64 version() const { return version_; }
    [[nodiscard]] bool empty() const { return instances_ == nullptr; }
    /// F16 ticket 13b (directive S7): the every-frame transparent ICB set follows the command capacity from the next
    /// reserve() on (structure time: never in a measured frame, O7); false (the default) allocates nothing.
    void setTransparentIcb(bool on) { transparentIcb_ = on; }
    [[nodiscard]] bool transparentIcb() const { return transparentIcb_; }
    /// F16 ticket 15a2: the Scene ICB and the transparent ICB set are created with supportRayTracing from the next reserve()
    /// on, for runs whose indexed transparent draw executes ticket 15a's RT indexed pipeline inside them; false (the default)
    /// leaves both descriptors as they were.  Run-constant: set once before the first scene load, kept across clear().
    void setIcbRayTracing(bool on) { icbRayTracing_ = on; }

private:
    /// Grow every buffer to fit `store`; true if anything was (re)allocated.
    bool reserve(const SceneStore& store);
    void releaseAll();
    MTL::Buffer* privateBuffer(u64 size, const char* label);
    MTL::Buffer* sharedBuffer(u64 size, const char* label);
    void stageFull(MTL::Buffer* dst, const void* data, u64 size);
    /// The motion parent queue (header with its dispatch groups + entries).
    const std::vector<u8>& motionParentQueue(const SceneStore& store);

    MetalContext& context_;
    MTL::Buffer* instances_      = nullptr;
    MTL::Buffer* materials_      = nullptr;
    MTL::Buffer* extensions_     = nullptr;
    MTL::Buffer* nodes_          = nullptr;
    MTL::Buffer* motions_        = nullptr;
    MTL::Buffer* identity_       = nullptr;
    MTL::Buffer* buckets_        = nullptr;
    MTL::Buffer* commandBuckets_ = nullptr;
    MTL::Buffer* childOffsets_   = nullptr;
    MTL::Buffer* childSlots_     = nullptr;
    MTL::Buffer* motionSlots_    = nullptr;
    MTL::Buffer* queues_         = nullptr;
    MTL::Buffer* motionParents_  = nullptr;
    std::array<FrameSet, METAL_FRAMES_IN_FLIGHT> frames_{};

    u32 slotCap_     = 0;
    u32 materialCap_ = 0;
    u32 extensionCap_ = 0; // records
    u32 bucketCap_   = 0;
    u32 commandCap_  = 0;
    u32 childCap_    = 0;
    u32 motionCap_   = 0;
    u32 motionParentCap_ = 0;
    std::vector<u8> queueScratch_; // header + entries of the motion parent queue
    u32 queueStride_ = 0;
    u32 identitySlots_ = 0; // slot capacity whose identity list and queue headers are on the GPU (sixth review item 7)
    u64 version_     = 0;
    bool forceFull_  = false; // a persistent buffer was reallocated: next stageFrame() re-sends everything
    bool wholeMirrorPending_ = false; // loadAll() ran since the last takeWholeMirrorPending() (sixth review item 2)
    u32  lastWholeUpload_ = 0;        // WholeUploadReason bits of the last stageFrame() (sixth review item 5)
    u32  thresholdUploads_ = 0;       // stageFrame()s that took the whole-mirror route for the threshold alone (log pacing)
    WholeUploadGate wholeGate_;       // seventh review: at most one threshold staging per kWholeUploadWindowSyncs syncs
    u64  stagedSyncs_ = 0;            // stageFrame() calls (the gate's sync numbers; loadAll notes the current one)
    bool transparentIcb_ = false; // F16 ticket 13b (directive S7)
    u32  tIcbCap_ = 0;         // F16 ticket 13b: the command capacity the transparent ICB set was sized for
    bool icbRayTracing_ = false; // F16 ticket 15a2: supportRayTracing on both ICB descriptors (setIcbRayTracing)

    std::array<Scatter, kScatters> scatters_{};
    std::vector<Copy>      copies_;
};

} // namespace phosphor
