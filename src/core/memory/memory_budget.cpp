#include "core/memory/memory_budget.h"

#include <algorithm>
#include <bit>

namespace phosphor {

MemoryCategoryInfo memoryCategoryInfo(MemoryCategory category) {
    // Shares (F1.4): textures dominate a game's footprint, geometry follows; rings and diagnostics are small.
    switch (category) {
    case MemoryCategory::Geometry:      return {"Geometry", "Geometry", "GPU Geometry", "GPU heap Geometry", 0.20f};
    case MemoryCategory::Textures:      return {"Textures", "Textures", "GPU Textures", "GPU heap Textures", 0.35f};
    case MemoryCategory::Upload:        return {"Upload", "Upload", "GPU Upload", "GPU heap Upload", 0.03f};
    case MemoryCategory::Transient:     return {"Transient", "Transient", "GPU Transient", "GPU heap Transient", 0.12f};
    case MemoryCategory::RenderTargets: return {"Render targets", "RenderTargets", "GPU Render targets", "GPU heap Render targets", 0.12f};
    case MemoryCategory::Scene:         return {"Scene", "Scene", "GPU Scene", "GPU heap Scene", 0.05f}; // ~0.2 GiB per million instances
    case MemoryCategory::RayTracing:    return {"Ray tracing", "RayTracing", "GPU Ray tracing", "GPU heap Ray tracing", 0.10f};
    case MemoryCategory::Other:         return {"Other", "Other", "GPU Other", "GPU heap Other", 0.03f};
    case MemoryCategory::COUNT:         break;
    }
    return {"?", "?", "GPU ?", "GPU heap ?", 0.0f};
}

const char* hardwareTierName(std::string_view gpuName, bool apple10) {
    // Match whole words so "Max" does not match inside other names.
    auto hasWord = [&](std::string_view word) {
        for (size_t pos = gpuName.find(word); pos != std::string_view::npos; pos = gpuName.find(word, pos + 1)) {
            const bool startOk = pos == 0 || gpuName[pos - 1] == ' ';
            const size_t end = pos + word.size();
            const bool endOk = end == gpuName.size() || gpuName[end] == ' ';
            if (startOk && endOk) return true;
        }
        return false;
    };
    // A-series (iPhone) chips are T0 whatever their suffix: "A18 Pro" is the floor.
    const size_t a = gpuName.find("Apple A");
    const bool aSeries = a != std::string_view::npos && a + 7 < gpuName.size() && gpuName[a + 7] >= '0' && gpuName[a + 7] <= '9';
    if (aSeries) return "T0 Base";
    if (hasWord("Max") || hasWord("Ultra")) return apple10 ? "T2 Max + T3 Neural" : "T2 Max";
    if (hasWord("Pro")) return apple10 ? "T1 Pro + T3 Neural" : "T1 Pro";
    return "T0 Base";
}

namespace {

constexpr u64 MiB = 1ull << 20;

u64 fraction(u64 bytes, float share) { return static_cast<u64>(static_cast<double>(bytes) * share); }

u64 ringSize(const MemoryBudget& budget, u64 maximum) {
    return std::clamp(budget.limit(MemoryCategory::Upload) / 4, 16 * MiB, maximum) / MiB * MiB;
}

} // namespace

u64 MemoryBudget::engineLimit() const { return fraction(workingSet_, ENGINE_SHARE); }

u64 MemoryBudget::limit(MemoryCategory category) const { return fraction(engineLimit(), memoryCategoryInfo(category).share); }

u64 MemoryBudget::frameUploadRingSize() const { return ringSize(*this, 128 * MiB); }

u64 MemoryBudget::stagingRingSize() const { return ringSize(*this, 256 * MiB); }

u64 MemoryBudget::heapPageSize() const { return std::clamp(std::bit_floor(engineLimit() / 512), 16 * MiB, 128 * MiB); }

MemoryBudget::Level MemoryBudget::level(MemoryCategory category, u64 bytes) const {
    const u64 lim = limit(category);
    if (bytes > lim) return Level::Over;
    if (static_cast<double>(bytes) > static_cast<double>(lim) * WARNING_THRESHOLD) return Level::Warning;
    return Level::Ok;
}

} // namespace phosphor
