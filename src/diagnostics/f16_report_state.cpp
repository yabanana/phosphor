#include "diagnostics/f16_report_state.h"

#include "renderer/material_support.h"

#include <algorithm>

namespace phosphor {

namespace {

// In MemoryCategory order (checked below and by a doctest): the report's JSON keys.
constexpr std::array<const char*, MEMORY_CATEGORY_COUNT> kMemoryCategoryKeys{
    "Geometry", "Textures", "Upload", "Transient", "RenderTargets", "Scene", "RayTracing", "Other",
};
// The reason of the transparency object: "" (effective), "forward path" or "off" (precedence: the option first).
const char* transparencyReason(const LaunchOptions& o, bool visibilityPath) {
    return !o.transparency ? "off" : !visibilityPath ? "forward path" : "";
}

static_assert(MEMORY_CATEGORY_COUNT == 8, "a new MemoryCategory needs a report key in f16_report_state.cpp");
static_assert(static_cast<u32>(MemoryCategory::Geometry) == 0 && static_cast<u32>(MemoryCategory::RenderTargets) == 4 &&
                  static_cast<u32>(MemoryCategory::RayTracing) == 6 && static_cast<u32>(MemoryCategory::Other) == 7,
              "kMemoryCategoryKeys follows the MemoryCategory order");

} // namespace

F16SceneFacts f16FactsFromOptions(const LaunchOptions& options) {
    F16SceneFacts facts;
    facts.visibilityPath = options.visibility;
    facts.rtActive = options.rtEnabled;
    return facts;
}

void fillF16ReportState(const LaunchOptions& o, const F16SceneFacts& facts, BenchReport& report) {
    {
        TransparencyReport& t = report.transparency;
        t.present = true;
        t.requested = o.transparency;
        t.reason = transparencyReason(o, facts.visibilityPath);
        t.effective = t.reason.empty();
        t.blendedInstancesLast = facts.blendedInstances;     // F16 ticket 06: SceneStore::blendedInstanceCount()
        t.heldBlendMaterialsLast = facts.heldBlendMaterials; // SceneStore::heldBlendMaterialCount() + strippedBlendMaterialCount()
        t.transmissionRequested = transmissionTransportName(o.transmission);
        t.transmissionEffective = transmissionTransportName(effectiveTransmission(o.transmission, facts.rtActive));
    }
    {
        // Glass review m10: with --transparency off emitters are neither simulated nor drawn (F15 had no particles).
        ParticlesReport& p = report.particles;
        p.present = true;
        p.requested = o.particles;
        p.reason = !o.particles ? "off" : !o.transparency ? "transparency off" : !facts.visibilityPath ? "forward path" : "";
        p.effective = p.reason.empty();
        p.sort = o.particleSort;
        p.capacity = o.particleCapacity;
        const FeatureSupportEntry& entry = currentSupportTable().systems.particles;
        p.support = supportLevelName(entry.level); // the string of the materials JSON systems[].support
        p.approximation = entry.approximation;
    }
    {
        DecalsReport& d = report.decals;
        d.present = true;
        d.requested = o.decals;
        d.inactiveReason = !o.decals ? "off" : !facts.visibilityPath ? "forward path" : o.tileResolve ? "tile resolve"
                           : o.adaptiveShading ? "adaptive shading" : "";
        d.effective = d.inactiveReason.empty();
        const FeatureSupportEntry& entry = currentSupportTable().systems.decals;
        d.support = supportLevelName(entry.level); // the string of the materials JSON systems[].support
        d.approximation = entry.approximation;
    }
}

std::string f16OpaqueBlendWarning(const LaunchOptions& options, bool visibilityPath, u32 instances) {
    if (instances == 0) return {};
    const std::string reason = transparencyReason(options, visibilityPath);
    if (reason.empty()) return {};
    const char* cause = reason == "off" ? "--transparency off" : "legacy forward path";
    return "blended materials rendered opaque: " + std::to_string(instances) + " instance(s) (" + cause + ")";
}

const char* f16MemoryCategoryKey(MemoryCategory category) {
    const u32 index = static_cast<u32>(category);
    return index < MEMORY_CATEGORY_COUNT ? kMemoryCategoryKeys[index] : "?";
}

void F16MemorySamples::sample(MemoryCategory category, u64 bytes, u32 count) {
    const u32 index = static_cast<u32>(category);
    if (index >= MEMORY_CATEGORY_COUNT) return;
    MemoryCategoryReport& c = categories[index];
    c.bytesLast = bytes;
    c.countLast = count;
    c.bytesMax = std::max(c.bytesMax, bytes);
}

} // namespace phosphor
