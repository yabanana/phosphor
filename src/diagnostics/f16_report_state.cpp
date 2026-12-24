#include "diagnostics/f16_report_state.h"

#include "renderer/material_support.h"

#include <algorithm>

namespace phosphor {

namespace {

// The reason of the transparency object: "" (effective), "forward path" or "off" (precedence: the option first).
const char* transparencyReason(const LaunchOptions& o) {
    return !o.transparency ? "off" : !o.visibility ? "forward path" : "";
}

} // namespace

std::string_view decalsInactiveReason(const LaunchOptions& o) {
    if (!o.decals) return "off";
    if (!o.visibility) return "forward path";
    if (o.tileResolve) return "tile resolve";
    if (o.adaptiveShading) return "adaptive shading";
    return "";
}

void fillF16ReportState(const LaunchOptions& o, const F16SceneFacts& facts, BenchReport& report) {
    {
        TransparencyReport& t = report.transparency;
        t.present = true;
        t.requested = o.transparency;
        t.reason = transparencyReason(o);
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
        p.reason = !o.particles ? "off" : !o.transparency ? "transparency off" : !o.visibility ? "forward path" : "";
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
        d.inactiveReason = decalsInactiveReason(o);
        d.effective = d.inactiveReason.empty();
        const FeatureSupportEntry& entry = currentSupportTable().systems.decals;
        d.support = supportLevelName(entry.level); // the string of the materials JSON systems[].support
        d.approximation = entry.approximation;
    }
}

std::string f16OpaqueBlendWarning(const LaunchOptions& options, u32 instances) {
    if (instances == 0) return {};
    const std::string reason = transparencyReason(options);
    if (reason.empty()) return {};
    const char* cause = reason == "off" ? "--transparency off" : "legacy forward path";
    return "blended materials rendered opaque: " + std::to_string(instances) + " instance(s) (" + cause + ")";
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
