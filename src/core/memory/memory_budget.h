#pragma once

#include "core/types.h"

#include <string_view>

namespace phosphor {

// ---------------------------------------------------------------------------
// GPU memory categories, tracked by the backend's single allocation point
// (GpuMemory) and budgeted per hardware tier (F1.4).
// ---------------------------------------------------------------------------

enum class MemoryCategory : u8 {
    Geometry,      // vertex / index / meshlet data
    Textures,      // material textures and texture tables
    Upload,        // CPU-written rings (per-frame data, staging)
    Transient,     // render-graph transient heap (F2.2)
    RenderTargets, // persistent attachments (depth, history buffers)
    Scene,         // F5 persistent GPU scene: instances, materials, nodes, lists, ICBs
    RayTracing,    // F9 acceleration structures, scratch and RT scene tables
    Other,         // diagnostics, capture readback, ...
    COUNT
};

constexpr u32 MEMORY_CATEGORY_COUNT = static_cast<u32>(MemoryCategory::COUNT);

struct MemoryCategoryInfo {
    const char* name;          // for people
    const char* key;           // in the JSON report
    const char* tracyPool;     // resources, in Tracy
    const char* tracyHeapPool; // heaps of one owner, in Tracy
    float share;               // of the engine budget; the shares sum to 1
};
[[nodiscard]] MemoryCategoryInfo memoryCategoryInfo(MemoryCategory category);

/// Tier of docs/ROADMAP.md ("Tier hardware") for the Metal device name ("Apple M5 Max") and GPU family. An unknown name is T0, the floor
/// that must always work. T3 (neural features, path tracing) needs Apple10 on a Pro, Max or Ultra.
[[nodiscard]] const char* hardwareTierName(std::string_view gpuName, bool apple10);

/// GPU memory limits, as fractions of the working set that the device recommends at run time: the same split serves a 16 GB T0 and a
/// 128 GB M5 Max. The fractions are hypotheses to recalibrate with measurements.
class MemoryBudget {
public:
    enum class Level : u8 { Ok, Warning, Over };

    /// Share of the working set the engine plans to use at most.
    static constexpr float ENGINE_SHARE = 0.75f;
    /// Fraction of a category's limit that triggers a warning.
    static constexpr float WARNING_THRESHOLD = 0.85f;

    explicit MemoryBudget(u64 workingSetBytes = 0) : workingSet_(workingSetBytes) {}

    [[nodiscard]] u64 workingSet() const { return workingSet_; }
    [[nodiscard]] u64 engineLimit() const;
    [[nodiscard]] u64 limit(MemoryCategory category) const;
    [[nodiscard]] Level level(MemoryCategory category, u64 bytes) const;

    /// Frame upload ring: a quarter of the Upload budget, 16-128 MiB.
    [[nodiscard]] u64 frameUploadRingSize() const;
    /// Staging ring for loading-time copies: a quarter of Upload, 16-256 MiB.
    [[nodiscard]] u64 stagingRingSize() const;
    /// Size of a placement-heap page: engine budget / 512, rounded down to a
    /// power of two, 16-128 MiB.  Larger pages mean fewer heaps and residency
    /// entries; smaller ones waste less on small machines.
    [[nodiscard]] u64 heapPageSize() const;

private:
    u64 workingSet_;
};

} // namespace phosphor
